import os
from pathlib import Path
import subprocess
import sys

import torch

from data import fast_download_hifitts2, fast_download_librispeech


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    dataset = os.environ.get("DATASET", "hifitts2")
    data_root = os.environ.get("DATA_ROOT", str(project_dir / dataset))
    hifitts2_subset = os.environ.get("HIFITTS2_SUBSET", "22khz")
    target_hours = float(os.environ.get("TARGET_HOURS", "1500"))
    sample_rate = int(os.environ.get("SAMPLE_RATE", "16000"))
    download_workers = int(os.environ.get("DOWNLOAD_WORKERS", "32"))
    subset = os.environ.get("SUBSET", "train-clean-360")
    checkpoint_dir = os.environ.get("CHECKPOINT_DIR", str(project_dir / "checkpoints"))
    wandb_project = os.environ.get("WANDB_PROJECT", "audio-world-model-5hz")
    batch_size = os.environ.get("BATCH_SIZE", "4")
    grad_accum_steps = os.environ.get("GRAD_ACCUM_STEPS", "8")
    crop_samples = os.environ.get("CROP_SAMPLES", "962560")

    num_gpus = int(os.environ.get("NUM_GPUS", torch.cuda.device_count()))
    if num_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected.")

    if dataset.lower() in ("hifitts2", "hifitts-2", "nvidia/hifitts-2"):
        fast_download_hifitts2(
            data_root=data_root,
            subset=hifitts2_subset,
            target_hours=target_hours,
            sample_rate=sample_rate,
            download_workers=download_workers,
        )
    else:
        fast_download_librispeech(data_root, subset)

    train_script = str(project_dir / "train.py")
    launcher = (
        [sys.executable, train_script]
        if num_gpus == 1
        else ["torchrun", "--standalone", f"--nproc_per_node={num_gpus}", train_script]
    )

    cmd = [
        *launcher,
        "--dataset", dataset,
        "--data_root", data_root,
        "--hifitts2_subset", hifitts2_subset,
        "--target_hours", str(target_hours),
        "--sample_rate", str(sample_rate),
        "--download_workers", str(download_workers),
        "--subset", subset,
        "--checkpoint_dir", checkpoint_dir,
        "--max_checkpoints", "3",
        "--crop_samples", crop_samples,
        "--batch_size", batch_size,
        "--grad_accum_steps", grad_accum_steps,
        "--grad_checkpoint",
        "--kl_target_weight", "2e-3",
        "--num_workers", "8",
        "--epochs", "400",
        "--lr", "2e-4",
        "--eval_every", "60000",
        "--save_every", "60000",
        "--log_every", "10",
        "--wandb_project", wandb_project,
        "--resume",
        *sys.argv[1:],
    ]

    print("Running:", " ".join(cmd), flush=True)
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
