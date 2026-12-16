import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
from typing import List, Optional, Tuple
import urllib.request

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torchaudio
from tqdm import tqdm

try:
    import soundfile as sf
except ImportError:
    sf = None


OPENSLR_BASE_URL = "https://www.openslr.org/resources/12"
ELDA_BASE_URL = "https://openslr.elda.org/resources/12"


class ProgressStream:
    def __init__(self, stream, pbar: tqdm):
        self.stream = stream
        self.pbar = pbar

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        if chunk:
            self.pbar.update(len(chunk))
        return chunk


def has_audio_files(data_root: str) -> bool:
    root = Path(data_root)
    if not root.exists():
        return False
    return next(root.rglob("*.flac"), None) is not None


def download_librispeech(data_root: str, subset: str = "train-clean-360") -> None:
    root = Path(data_root)
    subset_dir = root / "LibriSpeech" / subset
    if has_audio_files(str(subset_dir)) or has_audio_files(data_root):
        return
    root.mkdir(parents=True, exist_ok=True)
    url = f"{OPENSLR_BASE_URL}/{subset}.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        total_bytes = int(resp.headers.get("Content-Length", 0))
        with tqdm(
            total=total_bytes or None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading & extracting {subset}",
            dynamic_ncols=True,
        ) as pbar:
            stream = ProgressStream(resp, pbar)
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                tar.extractall(path=root)


def fast_download_librispeech(data_root: str, subset: str = "train-clean-360") -> None:
    root = Path(data_root)
    subset_dir = root / "LibriSpeech" / subset
    if has_audio_files(str(subset_dir)) or has_audio_files(data_root):
        return
    root.mkdir(parents=True, exist_ok=True)

    if shutil.which("aria2c") is None or shutil.which("pigz") is None:
        try:
            subprocess.run(
                ["apt-get", "update", "-qq"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "aria2", "pigz"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            download_librispeech(data_root, subset)
            return

    archive_name = f"{subset}.tar.gz"
    archive_path = root / archive_name
    urls = [
        f"{OPENSLR_BASE_URL}/{archive_name}",
        f"{ELDA_BASE_URL}/{archive_name}",
    ]
    subprocess.run(
        [
            "aria2c",
            "-x", "16",
            "-s", "16",
            "-k", "4M",
            "--file-allocation=none",
            "--continue=true",
            "--summary-interval=10",
            "-d", str(root),
            "-o", archive_name,
            *urls,
        ],
        check=True,
    )
    subprocess.run(
        ["tar", "-I", "pigz", "-xf", str(archive_path), "-C", str(root)],
        check=True,
    )
    if archive_path.exists():
        os.remove(archive_path)


def discover_audio_files(data_root: str, subset: str = "") -> List[str]:
    root = Path(data_root)
    if subset and (root / "LibriSpeech" / subset).exists():
        root = root / "LibriSpeech" / subset
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")
    files = sorted(str(p) for p in root.rglob("*.flac"))
    if not files:
        raise FileNotFoundError(f"No .flac files found under: {root}")
    return files


def split_files(files: List[str], val_size: int, seed: int) -> Tuple[List[str], List[str]]:
    val_count = max(10, val_size)
    if len(files) <= val_count:
        raise ValueError(f"Found {len(files)} files, need more than {val_count} for train/val split")
    indices = list(range(len(files)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_idx = set(indices[:val_count])
    val_files = [files[i] for i in indices[:val_count]]
    train_files = [files[i] for i in range(len(files)) if i not in val_idx]
    return train_files, val_files


def load_waveform(path: str, target_sr: int) -> torch.Tensor:
    if sf is not None:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
    else:
        wav, sr = torchaudio.load(path)
        wav = wav.float()
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0)


def load_waveform_crop(
    path: str,
    target_sr: int,
    crop_samples: int,
    is_train: bool,
) -> torch.Tensor:
    if sf is not None:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            total_frames = f.frames
            if sr == target_sr:
                needed = crop_samples
            else:
                needed = int(math.ceil(crop_samples * sr / target_sr)) + 16
            if total_frames > needed:
                if is_train:
                    start = torch.randint(0, total_frames - needed + 1, (1,)).item()
                else:
                    start = (total_frames - needed) // 2
                f.seek(start)
                data = f.read(needed, dtype="float32", always_2d=True)
            else:
                data = f.read(dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
    else:
        wav, sr = torchaudio.load(path)
        wav = wav.float()
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav.squeeze(0)
    length = wav.size(0)
    if length > crop_samples:
        if is_train:
            start = torch.randint(0, length - crop_samples + 1, (1,)).item()
        else:
            start = (length - crop_samples) // 2
        wav = wav[start : start + crop_samples]
    elif length < crop_samples:
        wav = F.pad(wav, (0, crop_samples - length))
    return wav


class LibriSpeechCropDataset(Dataset):
    def __init__(
        self,
        files: List[str],
        sample_rate: int = 16000,
        crop_samples: int = 128000,
        is_train: bool = True,
    ):
        self.files = files
        self.sample_rate = sample_rate
        self.crop_samples = crop_samples
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav = load_waveform_crop(
            self.files[idx],
            self.sample_rate,
            self.crop_samples,
            self.is_train,
        )
        peak = wav.abs().max()
        if peak > 1e-6:
            wav = wav / peak
        return wav.unsqueeze(0)


def create_dataloaders(
    cfg,
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Optional[DistributedSampler], LibriSpeechCropDataset]:
    if cfg.download:
        if rank == 0:
            fast_download_librispeech(cfg.data_root, cfg.subset)
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.barrier()
    all_files = discover_audio_files(cfg.data_root, cfg.subset)
    train_files, val_files = split_files(all_files, cfg.val_size, cfg.split_seed)
    train_ds = LibriSpeechCropDataset(
        files=train_files,
        sample_rate=cfg.sample_rate,
        crop_samples=cfg.crop_samples,
        is_train=True,
    )
    val_ds = LibriSpeechCropDataset(
        files=val_files,
        sample_rate=cfg.sample_rate,
        crop_samples=cfg.crop_samples,
        is_train=False,
    )
    train_sampler = (
        DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        if world_size > 1
        else None
    )
    loader_kwargs = {}
    if cfg.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(cfg.num_workers > 0),
        **loader_kwargs,
    )
    return train_loader, train_sampler, val_ds


def get_fixed_val_batch(val_ds: LibriSpeechCropDataset, num_samples: int) -> torch.Tensor:
    count = min(num_samples, len(val_ds))
    return torch.stack([val_ds[i] for i in range(count)], dim=0)
