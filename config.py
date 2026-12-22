import argparse
from dataclasses import dataclass, fields


@dataclass
class TrainConfig:
    dataset: str = "hifitts2"
    data_root: str = "./hifitts2"
    subset: str = "train-clean-360"
    hifitts2_subset: str = "22khz"
    target_hours: float = 1500.0
    download_workers: int = 32
    download: bool = False
    checkpoint_dir: str = "./checkpoints"
    max_checkpoints: int = 3
    sample_rate: int = 16000
    crop_samples: int = 962560  # 60.16s (752 frames @ 12.5 Hz = 188 word steps @ 3.125 Hz)
    decode_frames: int = 6
    val_size: int = 16
    split_seed: int = 42
    latent_dim: int = 32
    frame_group: int = 4
    action_dim: int = 32
    d_model: int = 1024
    n_layers: int = 9
    n_heads: int = 16
    mlp_ratio: float = 4.0
    cond_dim: int = 256
    idm_hidden: int = 768
    vae_d_model: int = 512
    vae_n_layers: int = 8
    vae_n_heads: int = 8
    vae_mlp_ratio: float = 4.0
    batch_size: int = 4
    grad_accum_steps: int = 8
    grad_checkpoint: bool = True
    num_workers: int = 4
    epochs: int = 400
    max_steps: int = 0
    lr: float = 2e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    grad_clip: float = 1.0
    pred_weight: float = 1.0
    sigreg_weight: float = 0.05
    sigreg_num_slices: int = 1024
    sigreg_num_knots: int = 17
    sigreg_t_max: float = 3.0
    kl_target_weight: float = 2e-3
    kl_warmup_steps: int = 500
    kl_free_bits: float = 0.1
    recon_weight: float = 0.0
    adv_weight: float = 1.0
    feat_weight: float = 4.0
    disc_lr: float = 1e-4
    disc_filters: int = 32
    disc_start_step: int = 0
    disc_warmup_steps: int = 0
    disc_update_every: int = 2
    compile: bool = True
    eval_every: int = 1000
    save_every: int = 1000
    log_every: int = 10
    plan_num_samples: int = 10
    plan_max_frames: int = 25
    plan_context_frames: int = 3
    plan_goal_frames: int = 2
    plan_steps: int = 150
    plan_lr: float = 0.05
    plan_prior_weight: float = 1e-3
    asr_probe_path: str = ""
    asr_probe_max_new_tokens: int = 128
    asr_probe_decode_reencoded: bool = False
    seed: int = 42
    resume: bool = False
    resume_path: str = ""
    wandb_project: str = "audio-world-model-5hz"
    wandb_run_name: str = ""
    wandb_mode: str = "online"


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        val = getattr(defaults, f.name)
        if f.type is bool:
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=val)
        else:
            parser.add_argument(f"--{f.name}", type=f.type, default=val)
    ns = parser.parse_args()
    return TrainConfig(**vars(ns))
