import datetime
import math
import os
from pathlib import Path
import random
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from config import TrainConfig, parse_args
from data import create_dataloaders, get_fixed_val_batch
from losses import AudioWorldModelLoss
from model import AudioWorldModel
from planning import run_planning_eval

try:
    import wandb
except ImportError:
    wandb = None


def init_distributed() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            timeout=datetime.timedelta(minutes=60),
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, total_steps: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    progress = float(step - cfg.warmup_steps) / float(max(1, total_steps - cfg.warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def prune_old_checkpoints(ckpt_dir: Path, max_keep: int) -> None:
    if max_keep <= 0:
        return
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    for old_ckpt in ckpts[:-max_keep]:
        old_ckpt.unlink(missing_ok=True)


def save_checkpoint(
    path: Path,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    epoch: int,
    cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "epoch": epoch,
            "config": vars(cfg),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if "scaler" in ckpt and ckpt["scaler"]:
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("step", 0)), int(ckpt.get("epoch", 0))


def train(cfg: TrainConfig) -> None:
    rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0
    seed_everything(cfg.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_loader, train_sampler, val_ds = create_dataloaders(cfg, rank, world_size)
    fixed_val_wavs = get_fixed_val_batch(val_ds, cfg.plan_num_samples) if is_main else None

    model = AudioWorldModel(
        latent_dim=cfg.latent_dim,
        action_dim=cfg.action_dim,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        mlp_ratio=cfg.mlp_ratio,
        idm_hidden=cfg.idm_hidden,
    ).to(device)

    if world_size > 1 and device.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    raw_model = model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)

    criterion = AudioWorldModelLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.98),
        weight_decay=cfg.weight_decay,
    )

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    steps_per_epoch = len(train_loader)
    total_steps = cfg.max_steps if cfg.max_steps > 0 else cfg.epochs * steps_per_epoch

    step = 0
    start_epoch = 0
    ckpt_dir = Path(cfg.checkpoint_dir)
    resume_file = Path(cfg.resume_path) if cfg.resume_path else ckpt_dir / "latest.pt"
    if (cfg.resume or cfg.resume_path) and resume_file.exists():
        step, start_epoch = load_checkpoint(resume_file, raw_model, optimizer, scaler, device)
        if is_main:
            print(f"Resumed from {resume_file} at step={step}, epoch={start_epoch}")

    wandb_run = None
    if is_main and wandb is not None and cfg.wandb_mode != "disabled":
        wandb_run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name or None,
            config=vars(cfg),
            mode=cfg.wandb_mode,
            resume="allow",
        )
        total_params = sum(p.numel() for p in raw_model.parameters())
        wandb_run.summary["total_params"] = total_params

    if is_main:
        total_params = sum(p.numel() for p in raw_model.parameters())
        print(
            f"World size: {world_size} | Device: {device} | AMP: {amp_dtype if use_amp else 'off'} | "
            f"Parameters: {total_params:,}"
        )

    model.train()
    stop_training = False

    for epoch in range(start_epoch, cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_sums: Dict[str, float] = {"total": 0.0, "pred": 0.0, "sigreg": 0.0, "kl": 0.0, "recon": 0.0}
        epoch_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            disable=not is_main,
            dynamic_ncols=True,
        )
        for wav in pbar:
            if cfg.max_steps > 0 and step >= cfg.max_steps:
                stop_training = True
                break

            wav = wav.to(device, non_blocking=True)
            lr = get_lr(step, total_steps, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(wav)
                loss, metrics = criterion(outputs, wav, step)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()

            step += 1
            epoch_batches += 1
            for k in epoch_sums:
                epoch_sums[k] += metrics[k]

            if is_main:
                pbar.set_postfix(
                    step=step,
                    total=f"{metrics['total']:.3f}",
                    pred=f"{metrics['pred']:.3f}",
                    sigreg=f"{metrics['sigreg']:.3f}",
                    kl=f"{metrics['kl']:.3f}",
                    recon=f"{metrics['recon']:.3f}",
                )
                if wandb_run is not None and (step % cfg.log_every == 0 or step == 1):
                    wandb_run.log(
                        {
                            "train/total": metrics["total"],
                            "train/pred": metrics["pred"],
                            "train/sigreg": metrics["sigreg"],
                            "train/kl": metrics["kl"],
                            "train/kl_weight": metrics["kl_weight"],
                            "train/recon": metrics["recon"],
                            "train/stft": metrics["stft"],
                            "train/mel": metrics["mel"],
                            "train/lr": lr,
                            "train/grad_norm": grad_norm,
                            "train/epoch": epoch + epoch_batches / max(1, steps_per_epoch),
                        },
                        step=step,
                    )

            if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                if is_main:
                    plan_metrics = run_planning_eval(
                        raw_model,
                        fixed_val_wavs,
                        cfg,
                        step,
                        device,
                        wandb_run=wandb_run,
                    )
                    tqdm.write(
                        f"[Step {step}] Plan goal_mse={plan_metrics['plan/goal_mse']:.4f} "
                        f"traj_mse={plan_metrics['plan/traj_mse']:.4f} "
                        f"action_norm={plan_metrics['plan/action_norm']:.4f}"
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if world_size > 1:
                    dist.barrier()

            if cfg.save_every > 0 and step % cfg.save_every == 0:
                if is_main:
                    save_checkpoint(ckpt_dir / "latest.pt", raw_model, optimizer, scaler, step, epoch, cfg)
                    save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", raw_model, optimizer, scaler, step, epoch, cfg)
                    prune_old_checkpoints(ckpt_dir, cfg.max_checkpoints)
                if world_size > 1:
                    dist.barrier()

        if is_main and epoch_batches > 0:
            avg = {k: v / epoch_batches for k, v in epoch_sums.items()}
            print(
                f"Epoch {epoch + 1}/{cfg.epochs} summary | "
                f"total={avg['total']:.4f} pred={avg['pred']:.4f} "
                f"sigreg={avg['sigreg']:.4f} kl={avg['kl']:.4f} recon={avg['recon']:.4f}"
            )
            save_checkpoint(ckpt_dir / "latest.pt", raw_model, optimizer, scaler, step, epoch + 1, cfg)

        if world_size > 1:
            dist.barrier()

        if stop_training:
            break

    if is_main:
        save_checkpoint(ckpt_dir / "latest.pt", raw_model, optimizer, scaler, step, cfg.epochs, cfg)
        if wandb_run is not None:
            wandb_run.finish()

    cleanup_distributed()


if __name__ == "__main__":
    train(parse_args())
