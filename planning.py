import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import wandb
except ImportError:
    wandb = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
except ImportError:
    KMeans = None
    TSNE = None
    silhouette_score = None


def _pca_2d_and_spectrum(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute 2D PCA projection, explained variance ratios, and spectral effective rank."""
    z_centered = z - z.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(z_centered, full_matrices=False)
    eigvals = (s ** 2) / max(1, z.shape[0] - 1)
    total_var = float(eigvals.sum()) + 1e-12
    var_ratio = eigvals / total_var
    p = np.clip(var_ratio, 1e-12, 1.0)
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    proj_2d = z_centered @ vt[:2].T
    return proj_2d, var_ratio, eff_rank


def _cross_batch_neighbor_mix(z: np.ndarray, batch_ids: np.ndarray, k: int = 10) -> float:
    """Fraction of each point's k nearest neighbors in 32D coming from different clips in the batch."""
    n = z.shape[0]
    if n <= k + 1 or len(np.unique(batch_ids)) <= 1:
        return 0.0
    # Subsample if huge to keep O(N^2) fast
    if n > 2000:
        rng = np.random.default_rng(42)
        sel = rng.choice(n, size=2000, replace=False)
        z = z[sel]
        batch_ids = batch_ids[sel]
        n = z.shape[0]
    sq_norms = np.sum(z ** 2, axis=1, keepdims=True)
    dists = sq_norms + sq_norms.T - 2.0 * (z @ z.T)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argpartition(dists, kth=k, axis=1)[:, :k]
    diff_clip = batch_ids[nn_idx] != batch_ids[:, None]
    return float(diff_clip.mean())


def analyze_and_plot_latents(
    u_true: torch.Tensor,
    latent_dim: int,
    step: int,
    save_path: Optional[Path] = None,
) -> Tuple[Dict[str, float], Optional[object]]:
    """Analyze & plot the 32-dim 12.5 Hz phoneme latents across batch and sequence length."""
    # Unpack word-grouped (B, T_word, frame_group * latent_dim) -> (B, T_sub, latent_dim)
    u_np = u_true.detach().float().cpu().numpy()
    b, t_word, d_word = u_np.shape
    frame_group = max(1, d_word // latent_dim)
    z_seq = u_np.reshape(b, t_word * frame_group, latent_dim)  # (B, T_12_5, 32)
    t_sub = z_seq.shape[1]
    z_flat = z_seq.reshape(-1, latent_dim)  # (B * T_12_5, 32)
    n_pts = z_flat.shape[0]

    batch_ids = np.repeat(np.arange(b), t_sub)
    time_ids = np.tile(np.arange(t_sub), b)

    # Cap points for fast t-SNE / K-Means on long 60s batches while preserving all clips & Clip 0 trajectory
    max_pts = 2000
    if n_pts > max_pts:
        per_clip = max(20, max_pts // max(1, b))
        stride = max(1, t_sub // per_clip)
        keep_t = np.arange(0, t_sub, stride)[:per_clip]
        z_seq_sub = z_seq[:, keep_t, :]
        t_plot = z_seq_sub.shape[1]
        z_plot = z_seq_sub.reshape(-1, latent_dim)
        batch_ids_plot = np.repeat(np.arange(b), t_plot)
        time_ids_plot = np.tile(keep_t, b)
    else:
        z_plot = z_flat
        t_plot = t_sub
        batch_ids_plot = batch_ids
        time_ids_plot = time_ids

    pca_2d_full, var_ratio, eff_rank = _pca_2d_and_spectrum(z_flat)
    per_dim_std = z_flat.std(axis=0)
    active_dims = float((per_dim_std > 0.1).sum())
    cross_batch_mix = _cross_batch_neighbor_mix(z_plot, batch_ids_plot, k=min(10, max(1, z_plot.shape[0] - 2)))

    # 2D embedding (t-SNE when sklearn is available, else PCA)
    embed_name = "PCA"
    pca_2d_plot, _, _ = _pca_2d_and_spectrum(z_plot)
    embed_2d = pca_2d_plot
    if TSNE is not None and z_plot.shape[0] >= 30:
        perp = min(30.0, max(5.0, (z_plot.shape[0] - 1) / 4.0))
        try:
            tsne = TSNE(
                n_components=2,
                perplexity=perp,
                init="pca",
                learning_rate="auto",
                random_state=42,
            )
            embed_2d = tsne.fit_transform(z_plot)
            embed_name = "t-SNE"
        except Exception:
            embed_2d = pca_2d_plot
            embed_name = "PCA"

    # Unsupervised K-Means clustering (K ~ 40 English phonemes)
    k_clusters = min(40, max(2, z_plot.shape[0] // 10))
    cluster_labels = np.zeros(z_plot.shape[0], dtype=np.int64)
    sil_score = 0.0
    if KMeans is not None and z_plot.shape[0] > k_clusters:
        km = KMeans(n_clusters=k_clusters, n_init=10, random_state=42)
        cluster_labels = km.fit_predict(z_plot)
        if silhouette_score is not None and len(np.unique(cluster_labels)) > 1:
            sil_score = float(silhouette_score(z_plot, cluster_labels))

    metrics = {
        "latents/effective_rank": eff_rank,
        "latents/active_dims": active_dims,
        "latents/pca_top2_var": float(var_ratio[:2].sum()),
        "latents/silhouette_k40": sil_score,
        "latents/cross_batch_mix": cross_batch_mix,
    }

    fig = None
    if plt is not None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=130)
        fig.suptitle(
            f"Step {step:,} | {latent_dim}D 12.5Hz Latents (B={b}, T={t_sub}, N={n_pts}) | "
            f"EffRank={eff_rank:.1f}/{latent_dim} | Sil(K={k_clusters})={sil_score:.3f} | "
            f"CrossClipMix={cross_batch_mix:.2f}",
            fontsize=12,
            fontweight="bold",
        )

        # Panel 1: Across Batch (colored by clip index)
        ax = axes[0, 0]
        sc1 = ax.scatter(
            embed_2d[:, 0], embed_2d[:, 1],
            c=batch_ids_plot, cmap="tab20", s=10, alpha=0.75, linewidths=0,
        )
        ax.set_title(f"{embed_name} Colored by Clip / Speaker (Cross-Batch Mix={cross_batch_mix:.2f})")
        ax.set_xlabel(f"{embed_name} 1")
        ax.set_ylabel(f"{embed_name} 2")
        fig.colorbar(sc1, ax=ax, label="Batch Clip Index")

        # Panel 2: Unsupervised K-Means Clusters (K=40)
        ax = axes[0, 1]
        sc2 = ax.scatter(
            embed_2d[:, 0], embed_2d[:, 1],
            c=cluster_labels, cmap="gist_ncar", s=10, alpha=0.75, linewidths=0,
        )
        ax.set_title(f"{embed_name} K-Means Clusters (K={k_clusters}, Silhouette={sil_score:.3f})")
        ax.set_xlabel(f"{embed_name} 1")
        ax.set_ylabel(f"{embed_name} 2")
        fig.colorbar(sc2, ax=ax, label="Cluster ID")

        # Panel 3: Across Sequence Length (colored by time step + Clip 0 trajectory)
        ax = axes[1, 0]
        sc3 = ax.scatter(
            embed_2d[:, 0], embed_2d[:, 1],
            c=time_ids_plot, cmap="viridis", s=10, alpha=0.7, linewidths=0,
        )
        clip0 = embed_2d[:t_plot]
        ax.plot(clip0[:, 0], clip0[:, 1], color="red", alpha=0.35, linewidth=0.9, label="Clip 0 trajectory")
        ax.scatter(clip0[0, 0], clip0[0, 1], color="lime", edgecolor="black", s=45, zorder=5, label="t=0")
        ax.scatter(clip0[-1, 0], clip0[-1, 1], color="red", edgecolor="black", s=45, zorder=5, label=f"t={time_ids_plot[t_plot-1]}")
        ax.set_title(f"{embed_name} Colored by Sequence Position (0..{t_sub - 1})")
        ax.set_xlabel(f"{embed_name} 1")
        ax.set_ylabel(f"{embed_name} 2")
        ax.legend(loc="best", fontsize=8)
        fig.colorbar(sc3, ax=ax, label="12.5 Hz Frame Index")

        # Panel 4: PCA Variance Spectrum & Per-Dim Std
        ax = axes[1, 1]
        dims = np.arange(1, len(var_ratio) + 1)
        cum_var = np.cumsum(var_ratio)
        ax.bar(dims, var_ratio, alpha=0.65, color="steelblue", label="PC Var Ratio")
        ax.plot(dims, cum_var, color="darkorange", marker="o", markersize=3, label="Cumulative Var")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlim(0.5, len(var_ratio) + 0.5)
        ax.set_title(f"PCA Spectrum (EffRank={eff_rank:.1f}/{latent_dim}, ActiveDims={int(active_dims)})")
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Explained Variance Ratio")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="center right", fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=130)

    return metrics, fig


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
    save_dir: Optional[Path] = None,
    asr_probe: Optional[object] = None,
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
            u_true_full = model.encoder(val_wavs)
            plan_max = getattr(cfg, "plan_max_frames", 0)
            if plan_max > 0 and u_true_full.size(1) > plan_max:
                u_true = u_true_full[:, :plan_max, :]
                val_wavs_eval = val_wavs[:, :, : plan_max * model.decoder.frame_stride]
            else:
                u_true = u_true_full
                val_wavs_eval = val_wavs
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

    plot_path = (save_dir / f"latent_clusters_step_{step:07d}.png") if save_dir is not None else None
    latent_metrics, latent_fig = analyze_and_plot_latents(
        u_true=u_true_full,
        latent_dim=cfg.latent_dim,
        step=step,
        save_path=plot_path,
    )

    metrics = {
        "plan/goal_mse": final_goal_mse,
        "plan/traj_mse": final_traj_mse,
        "plan/action_norm": mean_action_norm,
        **latent_metrics,
    }

    gt_texts: Optional[List[str]] = None
    planned_texts: Optional[List[str]] = None
    planned_reenc_texts: Optional[List[str]] = None
    if asr_probe is not None:
        from asr_probe import compute_wer_cer

        max_new_tokens = int(getattr(cfg, "asr_probe_max_new_tokens", 128))
        decode_reencoded = bool(getattr(cfg, "asr_probe_decode_reencoded", False))
        gt_texts = asr_probe.transcribe_latents(u_true, max_new_tokens=max_new_tokens)
        planned_texts = asr_probe.transcribe_latents(u_planned, max_new_tokens=max_new_tokens)
        if decode_reencoded:
            with torch.inference_mode():
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
                    u_planned_reenc = model.encoder(wav_planned)
            planned_reenc_texts = asr_probe.transcribe_latents(
                u_planned_reenc, max_new_tokens=max_new_tokens
            )

        plan_wer, plan_cer = compute_wer_cer(gt_texts, planned_texts)
        metrics["plan/asr_wer_vs_gt"] = plan_wer
        metrics["plan/asr_cer_vs_gt"] = plan_cer
        if planned_reenc_texts is not None:
            reenc_wer, reenc_cer = compute_wer_cer(gt_texts, planned_reenc_texts)
            metrics["plan/asr_reenc_wer_vs_gt"] = reenc_wer
            metrics["plan/asr_reenc_cer_vs_gt"] = reenc_cer

        transcript_records = []
        print(
            f"[Step {step}] Planning Audio-to-Text (WER vs GT latents={plan_wer * 100:.2f}%, "
            f"CER={plan_cer * 100:.2f}%):",
            flush=True,
        )
        for i, (gt_t, pl_t) in enumerate(zip(gt_texts, planned_texts)):
            rec = {
                "sample": i,
                "gt_latent_text": gt_t,
                "planned_latent_text": pl_t,
            }
            line = f"  [Sample {i}] GT: {gt_t!r} | PLANNED: {pl_t!r}"
            if planned_reenc_texts is not None:
                rec["planned_audio_text"] = planned_reenc_texts[i]
                line += f" | PLANNED_WAV: {planned_reenc_texts[i]!r}"
            transcript_records.append(rec)
            print(line, flush=True)

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            json_path = save_dir / f"planning_transcripts_step_{step:07d}.json"
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(
                    {
                        "step": step,
                        "plan_wer_vs_gt": plan_wer,
                        "plan_cer_vs_gt": plan_cer,
                        "samples": transcript_records,
                    },
                    jf,
                    indent=2,
                )

    if wandb_run is not None and wandb is not None:
        log_payload = dict(metrics)
        if latent_fig is not None:
            log_payload["latents/clusters_32d"] = wandb.Image(latent_fig)
        gt_np = val_wavs_eval.detach().float().cpu().numpy()
        recon_np = wav_recon.detach().float().cpu().numpy()
        planned_np = wav_planned.detach().float().cpu().numpy()
        for i in range(gt_np.shape[0]):
            gt_cap = f"GT latent ASR: {gt_texts[i]}" if gt_texts is not None else None
            pl_cap = f"Planned latent ASR: {planned_texts[i]}" if planned_texts is not None else None
            log_payload[f"plan/sample_{i}/gt"] = wandb.Audio(
                np.clip(gt_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
                caption=gt_cap,
            )
            log_payload[f"plan/sample_{i}/recon"] = wandb.Audio(
                np.clip(recon_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
                caption=gt_cap,
            )
            log_payload[f"plan/sample_{i}/planned"] = wandb.Audio(
                np.clip(planned_np[i, 0], -1.0, 1.0),
                sample_rate=cfg.sample_rate,
                caption=pl_cap,
            )
        if gt_texts is not None and planned_texts is not None:
            cols = ["sample", "gt_latent_text", "planned_latent_text"]
            if planned_reenc_texts is not None:
                cols.append("planned_audio_text")
            table = wandb.Table(columns=cols)
            for i in range(len(gt_texts)):
                row = [i, gt_texts[i], planned_texts[i]]
                if planned_reenc_texts is not None:
                    row.append(planned_reenc_texts[i])
                table.add_data(*row)
            log_payload["plan/transcripts"] = table
        wandb_run.log(log_payload, step=step)

    if latent_fig is not None and plt is not None:
        plt.close(latent_fig)

    for p, req in zip(model.parameters(), prev_requires_grad):
        p.requires_grad_(req)
    model.train(was_training)
    return metrics
