from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import wandb
except ImportError:
    wandb = None


def rollout_predictor(
    predictor,
    u_context: torch.Tensor,
    a_context: torch.Tensor,
    a_plan: torch.Tensor,
) -> torch.Tensor:
    b, k, _ = u_context.shape
    num_plan_steps = a_plan.size(1)
    kv_caches = None
    if k > 1:
        _, kv_caches = predictor(u_context[:, :-1, :], a_context, kv_caches=None, return_caches=True)
    curr_u = u_context[:, -1:, :]
    preds = []
    for t in range(num_plan_steps):
        curr_a = a_plan[:, t : t + 1, :]
        next_u, kv_caches = predictor(curr_u, curr_a, kv_caches=kv_caches, return_caches=True)
        preds.append(next_u)
        curr_u = next_u
    return torch.cat([u_context] + preds, dim=1)


def run_planning_eval(
    model,
    val_wavs: torch.Tensor,
    cfg,
    step: int,
    device: torch.device,
    wandb_run: Optional[object] = None,
) -> Dict[str, float]:
    was_training = model.training
    prev_requires_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    val_wavs = val_wavs.to(device, dtype=torch.float32)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.no_grad():
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
            u_true = model.encoder(val_wavs)
            wav_recon = model.decoder(u_true).clamp(-1.0, 1.0)
            k = cfg.plan_context_frames
            g = cfg.plan_goal_frames
            u_context = u_true[:, :k, :].float()
            u_goal = u_true[:, -g:, :].float()
            if k > 1:
                a_context, _, _ = model.idm(u_context[:, :-1, :], u_context[:, 1:, :], deterministic=True)
                a_context = a_context.float()
            else:
                a_context = torch.empty(val_wavs.size(0), 0, cfg.action_dim, device=device, dtype=torch.float32)

    num_plan_steps = u_true.size(1) - k
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    a_init = torch.randn(
        val_wavs.size(0),
        num_plan_steps,
        cfg.action_dim,
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    a_plan = torch.nn.Parameter(a_init)
    opt = torch.optim.Adam([a_plan], lr=cfg.plan_lr)

    with torch.enable_grad():
        for _ in range(cfg.plan_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
                u_traj = rollout_predictor(model.predictor, u_context, a_context, a_plan)
            goal_mse = F.mse_loss(u_traj[:, -g:, :].float(), u_goal)
            prior_loss = a_plan.pow(2).mean()
            loss = goal_mse + cfg.plan_prior_weight * prior_loss
            loss.backward()
            opt.step()

    with torch.inference_mode():
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
            # Use zero-copy StaticKVCache for final rollout + decode
            kv_caches = model.predictor.allocate_kv_caches(
                batch_size=val_wavs.size(0),
                max_len=u_true.size(1),
                device=device,
                dtype=amp_dtype if use_bf16 else torch.float32,
            )
            if k > 1:
                model.predictor(u_context[:, :-1, :], a_context, kv_caches=kv_caches, return_caches=False)
            curr_u = u_context[:, -1:, :]
            preds = []
            a_plan_det = a_plan.detach()
            for t in range(num_plan_steps):
                curr_a = a_plan_det[:, t : t + 1, :]
                next_u = model.predictor(curr_u, curr_a, kv_caches=kv_caches, return_caches=False)
                preds.append(next_u)
                curr_u = next_u
            u_planned = torch.cat([u_context.to(preds[0].dtype), *preds], dim=1) if preds else u_context
            wav_planned = model.decoder(u_planned).clamp(-1.0, 1.0)
        final_goal_mse = float(F.mse_loss(u_planned[:, -g:, :].float(), u_goal).item())
        final_traj_mse = float(F.mse_loss(u_planned[:, k:, :].float(), u_true[:, k:, :].float()).item())
        mean_action_norm = float(a_plan.detach().norm(dim=-1).mean().item())

    metrics = {
        "plan/goal_mse": final_goal_mse,
        "plan/traj_mse": final_traj_mse,
        "plan/action_norm": mean_action_norm,
    }

    if wandb_run is not None and wandb is not None:
        log_payload = dict(metrics)
        gt_np = val_wavs.detach().cpu().numpy()
        recon_np = wav_recon.detach().cpu().numpy()
        planned_np = wav_planned.detach().cpu().numpy()
        for i in range(gt_np.shape[0]):
            log_payload[f"plan/sample_{i}/gt"] = wandb.Audio(
                np.clip(gt_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
            )
            log_payload[f"plan/sample_{i}/recon"] = wandb.Audio(
                np.clip(recon_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
            )
            log_payload[f"plan/sample_{i}/planned"] = wandb.Audio(
                np.clip(planned_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
            )
        wandb_run.log(log_payload, step=step)

    for p, req in zip(model.parameters(), prev_requires_grad):
        p.requires_grad_(req)
    model.train(was_training)
    return metrics
