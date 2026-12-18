from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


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
            b = x.size(0)
            xy = torch.cat([x, y], dim=0)
            total = x.new_tensor(0.0)
            for i, (n_fft, hop, win_len) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                window = getattr(self, f"window_{i}")
                xy_stft = torch.stft(xy, n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
                xy_mag = torch.sqrt(xy_stft.real.pow(2) + xy_stft.imag.pow(2) + 1e-7)
                x_mag, y_mag = xy_mag[:b], xy_mag[b:]
                sc = torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro").clamp(min=1e-5)
                mag_l1 = F.l1_loss(torch.log(x_mag.clamp(min=1e-5)), torch.log(y_mag.clamp(min=1e-5)))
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
            b = x.size(0)
            xy = torch.cat([x, y], dim=0)
            total = x.new_tensor(0.0)
            for i, (n_fft, _) in enumerate(self.scales):
                window = getattr(self, f"window_{i}")
                mel_fb = getattr(self, f"mel_fb_{i}")
                hop = n_fft // 4
                xy_stft = torch.stft(xy, n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
                xy_mag = torch.sqrt(xy_stft.real.pow(2) + xy_stft.imag.pow(2) + 1e-7)
                xy_mel = torch.matmul(mel_fb, xy_mag)
                x_mel, y_mel = xy_mel[:b], xy_mel[b:]
                total = total + F.l1_loss(torch.log(x_mel + 1e-5), torch.log(y_mel + 1e-5))
            return total / len(self.scales)


class SpectrogramReconstructionLoss(nn.Module):
    """Combined Multi-Resolution STFT + Multi-Scale Mel loss sharing STFTs across overlapping FFT sizes."""

    def __init__(
        self,
        sample_rate: int = 16000,
        stft_fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        mel_scales: Tuple[Tuple[int, int], ...] = ((512, 40), (1024, 80), (2048, 128)),
    ):
        super().__init__()
        self.stft_fft_sizes = stft_fft_sizes
        self.mel_scales = mel_scales
        self.mel_map = {n_fft: idx for idx, (n_fft, _) in enumerate(mel_scales)}
        all_ffts = tuple(dict.fromkeys((*stft_fft_sizes, *(n for n, _ in mel_scales))))
        self.all_ffts = all_ffts
        self.stft_fft_set = set(stft_fft_sizes)
        for n_fft in all_ffts:
            self.register_buffer(f"window_{n_fft}", torch.hann_window(n_fft), persistent=False)
        for idx, (n_fft, n_mels) in enumerate(mel_scales):
            self.register_buffer(
                f"mel_fb_{idx}",
                build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=0.0, f_max=sample_rate / 2.0),
                persistent=False,
            )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(pred.device.type, enabled=False):
            x = pred.float().squeeze(1)
            y = target.float().squeeze(1)
            b = x.size(0)
            xy = torch.cat([x, y], dim=0)
            stft_total = x.new_tensor(0.0)
            mel_total = x.new_tensor(0.0)
            for n_fft in self.all_ffts:
                window = getattr(self, f"window_{n_fft}")
                hop = n_fft // 4
                xy_stft = torch.stft(xy, n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
                xy_mag = torch.sqrt(xy_stft.real.pow(2) + xy_stft.imag.pow(2) + 1e-7)
                x_mag, y_mag = xy_mag[:b], xy_mag[b:]
                if n_fft in self.stft_fft_set:
                    sc = torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro").clamp(min=1e-5)
                    mag_l1 = F.l1_loss(torch.log(x_mag.clamp(min=1e-5)), torch.log(y_mag.clamp(min=1e-5)))
                    stft_total = stft_total + sc + mag_l1
                if n_fft in self.mel_map:
                    mel_fb = getattr(self, f"mel_fb_{self.mel_map[n_fft]}")
                    xy_mel = torch.matmul(mel_fb, xy_mag)
                    x_mel, y_mel = xy_mel[:b], xy_mel[b:]
                    mel_total = mel_total + F.l1_loss(torch.log(x_mel + 1e-5), torch.log(y_mel + 1e-5))
            return stft_total / len(self.stft_fft_sizes), mel_total / len(self.mel_scales)


class DiscriminatorSTFT(nn.Module):
    """Single-scale complex STFT 2D convolutional discriminator (EnCodec / Mimi MS-STFTD)."""

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int,
        filters: int = 32,
        dilations: Tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        self.act = nn.LeakyReLU(0.2, inplace=True)
        convs: List[nn.Module] = [
            weight_norm(nn.Conv2d(2, filters, kernel_size=(3, 9), padding=(1, 4)))
        ]
        for dilation in dilations:
            convs.append(
                weight_norm(
                    nn.Conv2d(
                        filters,
                        filters,
                        kernel_size=(3, 9),
                        stride=(1, 2),
                        dilation=(dilation, 1),
                        padding=(dilation, 4),
                    )
                )
            )
        convs.append(
            weight_norm(nn.Conv2d(filters, filters, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)))
        )
        convs.append(
            weight_norm(nn.Conv2d(filters, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)))
        )
        self.convs = nn.ModuleList(convs)

    def _forward_convs(self, z: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmaps: List[torch.Tensor] = []
        last_idx = len(self.convs) - 1
        for idx, conv in enumerate(self.convs):
            z = conv(z)
            if idx < last_idx:
                z = self.act(z)
                fmaps.append(z)
        return z, fmaps

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        with torch.amp.autocast(wav.device.type, enabled=False):
            x = wav.float().squeeze(1)
            spec = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                normalized=True,
                return_complex=True,
            )
            # Stack real and imaginary parts -> (B, 2, T, F)
            z = torch.stack([spec.real, spec.imag], dim=1).transpose(-2, -1)
            if z.is_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            else:
                z = z.contiguous()

        return self._forward_convs(z)


class MultiScaleSTFTDiscriminator(nn.Module):
    """Multi-Scale STFT Discriminator (MS-STFTD) from EnCodec / Mimi / CALM."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (2048, 1024, 512, 256, 128),
        filters: int = 32,
        dilations: Tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                DiscriminatorSTFT(
                    n_fft=n_fft,
                    hop_length=n_fft // 4,
                    win_length=n_fft,
                    filters=filters,
                    dilations=dilations,
                )
                for n_fft in fft_sizes
            ]
        )

    def forward(
        self, wav: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        logits_list: List[torch.Tensor] = []
        fmaps_list: List[List[torch.Tensor]] = []
        for disc in self.discriminators:
            logits, fmaps = disc(wav)
            logits_list.append(logits)
            fmaps_list.append(fmaps)
        return logits_list, fmaps_list


def discriminator_hinge_loss(
    logits_real: List[torch.Tensor],
    logits_fake: List[torch.Tensor],
) -> torch.Tensor:
    device = logits_real[0].device
    with torch.amp.autocast(device.type, enabled=False):
        total = torch.zeros((), device=device, dtype=torch.float32)
        for lr, lf in zip(logits_real, logits_fake):
            total = total + F.relu(1.0 - lr.float()).mean() + F.relu(1.0 + lf.float()).mean()
        return total / len(logits_real)


def generator_hinge_loss(logits_fake: List[torch.Tensor]) -> torch.Tensor:
    device = logits_fake[0].device
    with torch.amp.autocast(device.type, enabled=False):
        total = torch.zeros((), device=device, dtype=torch.float32)
        for lf in logits_fake:
            total = total + F.relu(1.0 - lf.float()).mean()
        return total / len(logits_fake)


def feature_matching_loss(
    fmaps_real: List[List[torch.Tensor]],
    fmaps_fake: List[List[torch.Tensor]],
) -> torch.Tensor:
    device = fmaps_fake[0][0].device
    total = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    for scale_real, scale_fake in zip(fmaps_real, fmaps_fake):
        for fr, ff in zip(scale_real, scale_fake):
            fr_d = fr.detach()
            denom = fr_d.abs().mean().float().clamp(min=1e-5)
            total = total + F.l1_loss(ff, fr_d).float() / denom
            count += 1
    return total / max(1, count)


class AudioWorldModelLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pred_weight = cfg.pred_weight
        self.sigreg_weight = cfg.sigreg_weight
        self.recon_weight = cfg.recon_weight
        self.adv_weight = cfg.adv_weight
        self.feat_weight = cfg.feat_weight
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
        self.spec_recon = SpectrogramReconstructionLoss(sample_rate=cfg.sample_rate)

    def discriminator_loss(
        self,
        logits_real: List[torch.Tensor],
        logits_fake: List[torch.Tensor],
    ) -> torch.Tensor:
        return discriminator_hinge_loss(logits_real, logits_fake)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        wav_target: torch.Tensor,
        logits_fake: Optional[List[torch.Tensor]],
        fmaps_real: Optional[List[List[torch.Tensor]]],
        fmaps_fake: Optional[List[List[torch.Tensor]]],
        step: int,
        gan_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred_loss = F.mse_loss(outputs["u_pred"].float(), outputs["u_next"].float())
        sigreg_loss = self.sigreg(outputs["u"])
        kl_loss = self.kl(outputs["mu"], outputs["logvar"])
        kl_weight = self.kl.get_weight(step)
        if self.recon_weight > 0.0:
            stft_loss, mel_loss = self.spec_recon(outputs["wav_recon"], wav_target)
            recon_loss = stft_loss + mel_loss
        else:
            with torch.no_grad():
                stft_loss, mel_loss = self.spec_recon(outputs["wav_recon"].detach(), wav_target)
                recon_loss = stft_loss + mel_loss
        if gan_scale > 0.0 and logits_fake is not None and fmaps_real is not None and fmaps_fake is not None:
            adv_loss = generator_hinge_loss(logits_fake)
            feat_loss = feature_matching_loss(fmaps_real, fmaps_fake)
        else:
            adv_loss = torch.zeros((), device=pred_loss.device, dtype=torch.float32)
            feat_loss = torch.zeros((), device=pred_loss.device, dtype=torch.float32)
        total_loss = (
            self.pred_weight * pred_loss
            + self.sigreg_weight * sigreg_loss
            + kl_weight * kl_loss
            + (self.adv_weight * gan_scale) * adv_loss
            + (self.feat_weight * gan_scale) * feat_loss
        )
        if self.recon_weight > 0.0:
            total_loss = total_loss + self.recon_weight * recon_loss
        elif gan_scale <= 0.0:
            # Keep decoder parameters attached to the autograd graph for DDP if both recon and GAN are off.
            total_loss = total_loss + 0.0 * outputs["wav_recon"].float().sum()
        metrics = {
            "total": total_loss.detach(),
            "pred": pred_loss.detach(),
            "sigreg": sigreg_loss.detach(),
            "kl": kl_loss.detach(),
            "kl_weight": total_loss.new_tensor(kl_weight),
            "gan_scale": total_loss.new_tensor(gan_scale),
            "recon": recon_loss.detach(),
            "stft": stft_loss.detach(),
            "mel": mel_loss.detach(),
            "adv": adv_loss.detach(),
            "feat": feat_loss.detach(),
        }
        return total_loss, metrics
