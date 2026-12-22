import contextlib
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
from losses import AudioWorldModelLoss, MultiScaleSTFTDiscriminator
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
    raw_disc: nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scaler_d: torch.amp.GradScaler,
    step: int,
    epoch: int,
    cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": raw_model.state_dict(),
            "discriminator": raw_disc.state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "scaler": scaler.state_dict(),
            "scaler_d": scaler_d.state_dict(),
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
    raw_disc: nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scaler_d: torch.amp.GradScaler,
    device: torch.device,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if "discriminator" in ckpt and ckpt["discriminator"]:
        raw_disc.load_state_dict(ckpt["discriminator"])
    if "optimizer_d" in ckpt and ckpt["optimizer_d"]:
        optimizer_d.load_state_dict(ckpt["optimizer_d"])
    if "scaler" in ckpt and ckpt["scaler"]:
        scaler.load_state_dict(ckpt["scaler"])
    if "scaler_d" in ckpt and ckpt["scaler_d"]:
        scaler_d.load_state_dict(ckpt["scaler_d"])
    return int(ckpt.get("step", 0)), int(ckpt.get("epoch", 0))


def train(cfg: TrainConfig) -> None:
    rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0
    seed_everything(cfg.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    train_loader, train_sampler, val_ds = create_dataloaders(cfg, rank, world_size)
    fixed_val_wavs = get_fixed_val_batch(val_ds, cfg.plan_num_samples) if is_main else None

    model = AudioWorldModel(
        latent_dim=cfg.latent_dim,
        frame_group=cfg.frame_group,
        action_dim=cfg.action_dim,
        sample_rate=cfg.sample_rate,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        mlp_ratio=cfg.mlp_ratio,
        cond_dim=cfg.cond_dim,
        idm_hidden=cfg.idm_hidden,
        vae_d_model=cfg.vae_d_model,
        vae_n_layers=cfg.vae_n_layers,
        vae_n_heads=cfg.vae_n_heads,
        vae_mlp_ratio=cfg.vae_mlp_ratio,
        grad_checkpoint=cfg.grad_checkpoint,
    ).to(device)

    discriminator = MultiScaleSTFTDiscriminator(
        filters=cfg.disc_filters,
    ).to(device)
    if device.type == "cuda":
        discriminator = discriminator.to(memory_format=torch.channels_last)

    if world_size > 1 and device.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    raw_model = model
    raw_disc = discriminator
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)
        discriminator = DDP(discriminator, find_unused_parameters=False, **ddp_kwargs)

    criterion = AudioWorldModelLoss(cfg).to(device)
    adamw_kwargs = {"fused": True} if device.type == "cuda" else {}
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.98),
        weight_decay=cfg.weight_decay,
        **adamw_kwargs,
    )
    optimizer_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=cfg.disc_lr,
        betas=(0.5, 0.9),
        weight_decay=cfg.weight_decay,
        **adamw_kwargs,
    )

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    grad_accum_steps = max(1, cfg.grad_accum_steps)
    effective_accum = min(grad_accum_steps, max(1, len(train_loader)))
    num_usable_batches = (len(train_loader) // effective_accum) * effective_accum
    steps_per_epoch = max(1, num_usable_batches // effective_accum)
    total_steps = cfg.max_steps if cfg.max_steps > 0 else cfg.epochs * steps_per_epoch

    step = 0
    start_epoch = 0
    ckpt_dir = Path(cfg.checkpoint_dir)
    resume_file = Path(cfg.resume_path) if cfg.resume_path else ckpt_dir / "latest.pt"
    if (cfg.resume or cfg.resume_path) and resume_file.exists():
        step, start_epoch = load_checkpoint(
            resume_file,
            raw_model,
            raw_disc,
            optimizer,
            optimizer_d,
            scaler,
            scaler_d,
            device,
        )
        if is_main:
            print(f"Resumed from {resume_file} at step={step}, epoch={start_epoch}")

    if cfg.compile and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
        raw_model.encoder.compile()
        raw_model.idm.compile()
        raw_model.predictor.compile(dynamic=True)
        raw_model.decoder.compile(dynamic=True)
        for disc_scale in raw_disc.discriminators:
            disc_scale._forward_convs = torch.compile(disc_scale._forward_convs, dynamic=True)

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
        disc_params = sum(p.numel() for p in raw_disc.parameters())
        wandb_run.summary["total_params"] = total_params
        wandb_run.summary["disc_params"] = disc_params

    if is_main:
        total_params = sum(p.numel() for p in raw_model.parameters())
        disc_params = sum(p.numel() for p in raw_disc.parameters())
        eff_batch = cfg.batch_size * effective_accum * world_size
        print(
            f"World size: {world_size} | Device: {device} | AMP: {amp_dtype if use_amp else 'off'} | "
            f"Compile: {cfg.compile and device.type == 'cuda'} | GradCkpt: {cfg.grad_checkpoint} | "
            f"Batch: {cfg.batch_size} x {effective_accum} accum x {world_size} GPU = {eff_batch} | "
            f"Steps/epoch: {steps_per_epoch:,} ({num_usable_batches:,} micro-batches) | "
            f"Decode frames: {cfg.decode_frames or 'full'} | "
            f"Model params: {total_params:,} | MS-STFTD params: {disc_params:,}"
        )

    asr_probe = None
    if is_main and cfg.asr_probe_path:
        from asr_probe import QwenAudioProbe

        asr_probe = QwenAudioProbe.from_checkpoint(
            cfg.asr_probe_path,
            device=device,
            llm_dtype=amp_dtype if use_amp else torch.float32,
        )
        print(
            f"[ASR Probe] Loaded {cfg.asr_probe_path} "
            f"(model={asr_probe.probe_cfg.qwen_model}, mode={asr_probe.probe_cfg.latent_mode})",
            flush=True,
        )

    model.train()
    discriminator.train()
    stop_training = False
    zero_scalar = torch.zeros((), device=device, dtype=torch.float32)
    last_disc_loss = zero_scalar
    last_disc_grad_norm = zero_scalar

    for epoch in range(start_epoch, cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_sums: Dict[str, torch.Tensor] = {
            k: torch.zeros((), device=device, dtype=torch.float32)
            for k in ("total", "pred", "sigreg", "kl", "recon", "stft", "mel", "adv", "feat", "disc")
        }
        epoch_steps = 0

        pbar = tqdm(
            total=steps_per_epoch,
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            unit="step",
            disable=not is_main,
            dynamic_ncols=True,
        )
        micro_idx = 0
        accum_metrics: Dict[str, torch.Tensor] = {}
        accum_disc_loss = zero_scalar
        last_postfix: Dict[str, object] = {}
        lr = cfg.lr
        disc_lr = cfg.disc_lr
        gan_active = False
        gan_scale = 0.0
        do_disc_step = False
        inv_accum = 1.0 / float(effective_accum)

        for batch_idx, wav in enumerate(train_loader):
            if batch_idx >= num_usable_batches:
                break
            if cfg.max_steps > 0 and step >= cfg.max_steps:
                stop_training = True
                break

            if micro_idx == 0:
                lr = get_lr(step, total_steps, cfg)
                disc_lr = cfg.disc_lr * (lr / max(cfg.lr, 1e-12))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                for pg in optimizer_d.param_groups:
                    pg["lr"] = disc_lr

                gan_active = step >= cfg.disc_start_step and (cfg.adv_weight > 0.0 or cfg.feat_weight > 0.0)
                if gan_active:
                    gan_scale = (
                        1.0
                        if cfg.disc_warmup_steps <= 0
                        else min(1.0, float(step - cfg.disc_start_step + 1) / float(cfg.disc_warmup_steps))
                    )
                else:
                    gan_scale = 0.0
                do_disc_step = gan_active and ((step - cfg.disc_start_step) % max(1, cfg.disc_update_every) == 0)

                optimizer.zero_grad(set_to_none=True)
                if do_disc_step:
                    optimizer_d.zero_grad(set_to_none=True)
                accum_metrics = {
                    k: torch.zeros((), device=device, dtype=torch.float32)
                    for k in ("total", "pred", "sigreg", "kl", "kl_weight", "gan_scale", "recon", "stft", "mel", "adv", "feat")
                }
                accum_disc_loss = torch.zeros((), device=device, dtype=torch.float32)

            is_last_micro = micro_idx == effective_accum - 1
            sync_model = contextlib.nullcontext() if (world_size == 1 or is_last_micro) else model.no_sync()
            sync_disc = contextlib.nullcontext() if (world_size == 1 or is_last_micro) else discriminator.no_sync()

            wav = wav.to(device, non_blocking=True)

            # 1. Generator forward (encoder -> IDM -> predictor -> windowed decoder on [u_0, u_pred])
            with sync_model:
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(wav, decode_frames=cfg.decode_frames)
                    wav_fake = outputs["wav_recon"]
                    wav_target = outputs["wav_target"]

            # 2. Discriminator (MS-STFTD) micro-batch backward
            if do_disc_step:
                with sync_disc:
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        b = wav_target.size(0)
                        wav_both = torch.cat([wav_target, wav_fake.detach()], dim=0)
                        logits_both, _ = discriminator(wav_both)
                        logits_real = [l[:b] for l in logits_both]
                        logits_fake_d = [l[b:] for l in logits_both]
                        disc_loss = criterion.discriminator_loss(logits_real, logits_fake_d)
                    scaler_d.scale(disc_loss * inv_accum).backward()
                accum_disc_loss = accum_disc_loss + disc_loss.detach() * inv_accum

            # 3. Generator micro-batch backward (freeze discriminator params; bypass DDP reducer on frozen raw_disc)
            if gan_active:
                for p in raw_disc.parameters():
                    p.requires_grad_(False)
            with sync_model:
                if gan_active:
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        with torch.no_grad():
                            _, fmaps_real = raw_disc(wav_target)
                        logits_fake_g, fmaps_fake = raw_disc(wav_fake)
                        loss, metrics = criterion(
                            outputs,
                            wav_target,
                            logits_fake_g,
                            fmaps_real,
                            fmaps_fake,
                            step,
                            gan_scale=gan_scale,
                        )
                else:
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        loss, metrics = criterion(
                            outputs,
                            wav_target,
                            None,
                            None,
                            None,
                            step,
                            gan_scale=0.0,
                        )
                scaler.scale(loss * inv_accum).backward()
            if gan_active:
                for p in raw_disc.parameters():
                    p.requires_grad_(True)

            for k in accum_metrics:
                accum_metrics[k] = accum_metrics[k] + metrics[k] * inv_accum

            micro_idx += 1
            if not is_last_micro:
                continue

            # 4. Optimizer steps after effective_accum micro-batches
            if do_disc_step:
                scaler_d.unscale_(optimizer_d)
                disc_grad_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), cfg.grad_clip)
                scaler_d.step(optimizer_d)
                scaler_d.update()
                last_disc_loss = accum_disc_loss.detach()
                last_disc_grad_norm = disc_grad_norm.detach()
            elif not gan_active:
                last_disc_loss = zero_scalar
                last_disc_grad_norm = zero_scalar

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            step_metrics = accum_metrics
            step_metrics["disc"] = last_disc_loss
            disc_grad_norm = last_disc_grad_norm
            micro_idx = 0

            step += 1
            epoch_steps += 1
            for k in epoch_sums:
                epoch_sums[k] = epoch_sums[k] + step_metrics[k]

            if is_main:
                if step % cfg.log_every == 0 or step == 1:
                    m_val = {k: float(v.item()) for k, v in step_metrics.items()}
                    g_norm = float(grad_norm.item())
                    dg_norm = float(disc_grad_norm.item())
                    last_postfix = {
                        "step": step,
                        "total": f"{m_val['total']:.3f}",
                        "pred": f"{m_val['pred']:.3f}",
                        "sigreg": f"{m_val['sigreg']:.3f}",
                        "kl": f"{m_val['kl']:.3f}",
                        "recon": f"{m_val['recon']:.3f}",
                        "adv": f"{m_val['adv']:.3f}",
                        "feat": f"{m_val['feat']:.3f}",
                        "disc": f"{m_val['disc']:.3f}",
                    }
                    pbar.set_postfix(last_postfix, refresh=False)
                    pbar.update(1)
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train/total": m_val["total"],
                                "train/pred": m_val["pred"],
                                "train/sigreg": m_val["sigreg"],
                                "train/kl": m_val["kl"],
                                "train/kl_weight": m_val["kl_weight"],
                                "train/gan_scale": m_val["gan_scale"],
                                "train/recon": m_val["recon"],
                                "train/stft": m_val["stft"],
                                "train/mel": m_val["mel"],
                                "train/adv": m_val["adv"],
                                "train/feat": m_val["feat"],
                                "train/disc": m_val["disc"],
                                "train/lr": lr,
                                "train/disc_lr": disc_lr,
                                "train/grad_norm": g_norm,
                                "train/disc_grad_norm": dg_norm,
                                "train/epoch": epoch + epoch_steps / max(1, steps_per_epoch),
                            },
                            step=step,
                        )
                else:
                    last_postfix["step"] = step
                    pbar.set_postfix(last_postfix, refresh=False)
                    pbar.update(1)

            if cfg.save_every > 0 and step % cfg.save_every == 0:
                if is_main:
                    save_checkpoint(
                        ckpt_dir / "latest.pt",
                        raw_model,
                        raw_disc,
                        optimizer,
                        optimizer_d,
                        scaler,
                        scaler_d,
                        step,
                        epoch,
                        cfg,
                    )
                    save_checkpoint(
                        ckpt_dir / f"step_{step:07d}.pt",
                        raw_model,
                        raw_disc,
                        optimizer,
                        optimizer_d,
                        scaler,
                        scaler_d,
                        step,
                        epoch,
                        cfg,
                    )
                    prune_old_checkpoints(ckpt_dir, cfg.max_checkpoints)
                if world_size > 1:
                    dist.barrier()

            if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                if is_main:
                    plan_metrics = run_planning_eval(
                        raw_model,
                        fixed_val_wavs,
                        cfg,
                        step,
                        device,
                        wandb_run=wandb_run,
                        save_dir=ckpt_dir,
                        asr_probe=asr_probe,
                    )
                    asr_str = ""
                    if "plan/asr_wer_vs_gt" in plan_metrics:
                        asr_str = (
                            f" | PlanASR wer={plan_metrics['plan/asr_wer_vs_gt'] * 100:.1f}% "
                            f"cer={plan_metrics['plan/asr_cer_vs_gt'] * 100:.1f}%"
                        )
                    tqdm.write(
                        f"[Step {step}] Plan goal_mse={plan_metrics['plan/goal_mse']:.4f} "
                        f"traj_mse={plan_metrics['plan/traj_mse']:.4f} "
                        f"action_norm={plan_metrics['plan/action_norm']:.4f} | "
                        f"Latents eff_rank={plan_metrics['latents/effective_rank']:.1f}/{cfg.latent_dim} "
                        f"sil_k40={plan_metrics['latents/silhouette_k40']:.3f} "
                        f"cross_clip_mix={plan_metrics['latents/cross_batch_mix']:.2f}{asr_str}"
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if world_size > 1:
                    dist.barrier()

        pbar.close()
        if is_main and epoch_steps > 0:
            avg = {k: float(v.item()) / epoch_steps for k, v in epoch_sums.items()}
            print(
                f"Epoch {epoch + 1}/{cfg.epochs} summary | "
                f"total={avg['total']:.4f} pred={avg['pred']:.4f} "
                f"sigreg={avg['sigreg']:.4f} kl={avg['kl']:.4f} recon={avg['recon']:.4f} "
                f"adv={avg['adv']:.4f} feat={avg['feat']:.4f} disc={avg['disc']:.4f}"
            )
            save_checkpoint(
                ckpt_dir / "latest.pt",
                raw_model,
                raw_disc,
                optimizer,
                optimizer_d,
                scaler,
                scaler_d,
                step,
                epoch + 1,
                cfg,
            )

        if world_size > 1:
            dist.barrier()

        if stop_training:
            break

    if is_main:
        save_checkpoint(
            ckpt_dir / "latest.pt",
            raw_model,
            raw_disc,
            optimizer,
            optimizer_d,
            scaler,
            scaler_d,
            step,
            cfg.epochs,
            cfg,
        )
        if wandb_run is not None:
            wandb_run.finish()

    cleanup_distributed()


if __name__ == "__main__":
    train(parse_args())
