from typing import Dict, Tuple

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    def __init__(self, num_slices: int = 1024, num_knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / (num_knots - 1)
        weights = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t.pow(2))
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(u.device.type, enabled=False):
            z = u.float().reshape(-1, u.size(-1))
            n_local, dim = z.shape
            directions = torch.randn(dim, self.num_slices, device=z.device, dtype=torch.float32)
            world_size = 1
            if dist.is_available() and dist.is_initialized():
                world_size = dist.get_world_size()
                if world_size > 1:
                    dist.broadcast(directions, src=0)
            directions = directions / directions.norm(p=2, dim=0, keepdim=True).clamp(min=1e-8)
            proj = z @ directions
            x_t = proj.unsqueeze(-1) * self.t
            cos_mean = torch.cos(x_t).mean(dim=0)
            sin_mean = torch.sin(x_t).mean(dim=0)
            if world_size > 1:
                cos_mean = dist_fn.all_reduce(cos_mean, op=dist.ReduceOp.AVG)
                sin_mean = dist_fn.all_reduce(sin_mean, op=dist.ReduceOp.AVG)
            err = (cos_mean - self.phi).pow(2) + sin_mean.pow(2)
            stat = (err @ self.weights) * (n_local * world_size)
            return stat.mean()


class KLFreeBitsLoss(nn.Module):
    def __init__(self, free_bits: float = 0.1, target_weight: float = 2e-3, warmup_steps: int = 3000):
        super().__init__()
        self.free_bits = free_bits
        self.target_weight = target_weight
        self.warmup_steps = max(1, warmup_steps)

    def get_weight(self, step: int) -> float:
        return self.target_weight * min(1.0, float(step) / float(self.warmup_steps))

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(mu.device.type, enabled=False):
            mu_f = mu.float()
            logvar_f = logvar.float()
            kl_per_dim = -0.5 * (1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp())
            kl_dim_mean = kl_per_dim.mean(dim=(0, 1))
            return torch.clamp(kl_dim_mean, min=self.free_bits).sum()


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> torch.Tensor:
    def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = hz_to_mel(torch.tensor(f_min))
    m_max = hz_to_mel(torch.tensor(min(f_max, sample_rate / 2.0)))
    m_pts = torch.linspace(m_min.item(), m_max.item(), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].clamp(min=1e-8).unsqueeze(0)
    up_slopes = slopes[:, 2:] / f_diff[1:].clamp(min=1e-8).unsqueeze(0)
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp(min=1e-8)
    fb = fb * enorm.unsqueeze(0)
    return fb.transpose(0, 1).contiguous()


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = tuple(n // 4 for n in fft_sizes)
        self.win_lengths = fft_sizes
        for i, win_len in enumerate(self.win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(win_len), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(pred.device.type, enabled=False):
            x = pred.float().squeeze(1)
            y = target.float().squeeze(1)
            total = x.new_tensor(0.0)
            for i, (n_fft, hop, win_len) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                window = getattr(self, f"window_{i}")
                x_stft = torch.stft(x, n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
                y_stft = torch.stft(y, n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
                x_mag = torch.sqrt(x_stft.real.pow(2) + x_stft.imag.pow(2) + 1e-7)
                y_mag = torch.sqrt(y_stft.real.pow(2) + y_stft.imag.pow(2) + 1e-7)
                sc = (
                    torch.norm(y_mag - x_mag, p="fro", dim=(-2, -1))
                    / torch.norm(y_mag, p="fro", dim=(-2, -1)).clamp(min=1e-7)
                ).mean()
                mag_l1 = F.l1_loss(torch.log(x_mag + 1e-7), torch.log(y_mag + 1e-7))
                total = total + sc + mag_l1
            return total / len(self.fft_sizes)


class MultiScaleMelLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        scales: Tuple[Tuple[int, int], ...] = ((512, 40), (1024, 80), (2048, 128)),
    ):
        super().__init__()
        self.scales = scales
        for i, (n_fft, n_mels) in enumerate(scales):
            self.register_buffer(f"window_{i}", torch.hann_window(n_fft), persistent=False)
            self.register_buffer(
                f"mel_fb_{i}",
                build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=0.0, f_max=sample_rate / 2.0),
                persistent=False,
            )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(pred.device.type, enabled=False):
            x = pred.float().squeeze(1)
            y = target.float().squeeze(1)
            total = x.new_tensor(0.0)
            for i, (n_fft, _) in enumerate(self.scales):
                window = getattr(self, f"window_{i}")
                mel_fb = getattr(self, f"mel_fb_{i}")
                hop = n_fft // 4
                x_stft = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
                y_stft = torch.stft(y, n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
                x_mag = torch.sqrt(x_stft.real.pow(2) + x_stft.imag.pow(2) + 1e-7)
                y_mag = torch.sqrt(y_stft.real.pow(2) + y_stft.imag.pow(2) + 1e-7)
                x_mel = torch.matmul(mel_fb, x_mag)
                y_mel = torch.matmul(mel_fb, y_mag)
                total = total + F.l1_loss(torch.log(x_mel + 1e-5), torch.log(y_mel + 1e-5))
            return total / len(self.scales)


class AudioWorldModelLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pred_weight = cfg.pred_weight
        self.sigreg_weight = cfg.sigreg_weight
        self.recon_weight = cfg.recon_weight
        self.sigreg = SIGRegLoss(
            num_slices=cfg.sigreg_num_slices,
            num_knots=cfg.sigreg_num_knots,
            t_max=cfg.sigreg_t_max,
        )
        self.kl = KLFreeBitsLoss(
            free_bits=cfg.kl_free_bits,
            target_weight=cfg.kl_target_weight,
            warmup_steps=cfg.kl_warmup_steps,
        )
        self.stft = MultiResolutionSTFTLoss(fft_sizes=(256, 512, 1024, 2048))
        self.mel = MultiScaleMelLoss(sample_rate=cfg.sample_rate)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        wav_target: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_loss = F.mse_loss(outputs["u_pred"].float(), outputs["u_next"].float())
        sigreg_loss = self.sigreg(outputs["u"])
        kl_loss = self.kl(outputs["mu"], outputs["logvar"])
        kl_weight = self.kl.get_weight(step)
        stft_loss = self.stft(outputs["wav_recon"], wav_target)
        mel_loss = self.mel(outputs["wav_recon"], wav_target)
        recon_loss = stft_loss + mel_loss
        total_loss = (
            self.pred_weight * pred_loss
            + self.sigreg_weight * sigreg_loss
            + kl_weight * kl_loss
            + self.recon_weight * recon_loss
        )
        metrics = {
            "total": float(total_loss.detach().item()),
            "pred": float(pred_loss.detach().item()),
            "sigreg": float(sigreg_loss.detach().item()),
            "kl": float(kl_loss.detach().item()),
            "kl_weight": float(kl_weight),
            "recon": float(recon_loss.detach().item()),
            "stft": float(stft_loss.detach().item()),
            "mel": float(mel_loss.detach().item()),
        }
        return total_loss, metrics
