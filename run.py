import os
from pathlib import Path
import subprocess
import sys

import torch

from data import fast_download_librispeech


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_root = os.environ.get("DATA_ROOT", str(project_dir / "librispeech"))
    subset = os.environ.get("SUBSET", "train-clean-360")
    checkpoint_dir = os.environ.get("CHECKPOINT_DIR", str(project_dir / "checkpoints"))
    wandb_project = os.environ.get("WANDB_PROJECT", "audio-world-model-5hz")

    num_gpus = int(os.environ.get("NUM_GPUS", torch.cuda.device_count()))
    if num_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected.")

    fast_download_librispeech(data_root, subset)

    train_script = str(project_dir / "train.py")
    launcher = (
        [sys.executable, train_script]
        if num_gpus == 1
        else ["torchrun", "--standalone", f"--nproc_per_node={num_gpus}", train_script]
    )

    cmd = [
        *launcher,
        "--data_root", data_root,
        "--subset", subset,
        "--checkpoint_dir", checkpoint_dir,
        "--max_checkpoints", "3",
        "--batch_size", "16",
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
