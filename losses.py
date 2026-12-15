from typing import Dict, List, Tuple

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
            z = torch.stack([spec.real, spec.imag], dim=1).transpose(-2, -1).contiguous()

        z = z.to(self.convs[0].weight.dtype)
        fmaps: List[torch.Tensor] = []
        for idx, conv in enumerate(self.convs):
            z = conv(z)
            if idx < len(self.convs) - 1:
                z = self.act(z)
                fmaps.append(z)
        return z, fmaps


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
    with torch.amp.autocast(device.type, enabled=False):
        total = torch.zeros((), device=device, dtype=torch.float32)
        count = 0
        for scale_real, scale_fake in zip(fmaps_real, fmaps_fake):
            for fr, ff in zip(scale_real, scale_fake):
                fr_f = fr.detach().float()
                ff_f = ff.float()
                denom = fr_f.abs().mean().clamp(min=1e-5)
                total = total + F.l1_loss(ff_f, fr_f) / denom
                count += 1
        return total / max(1, count)


class AudioWorldModelLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pred_weight = cfg.pred_weight
        self.sigreg_weight = cfg.sigreg_weight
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

    def discriminator_loss(
        self,
        logits_real: List[torch.Tensor],
        logits_fake: List[torch.Tensor],
    ) -> torch.Tensor:
        return discriminator_hinge_loss(logits_real, logits_fake)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        logits_fake: List[torch.Tensor],
        fmaps_real: List[List[torch.Tensor]],
        fmaps_fake: List[List[torch.Tensor]],
        step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_loss = F.mse_loss(outputs["u_pred"].float(), outputs["u_next"].float())
        sigreg_loss = self.sigreg(outputs["u"])
        kl_loss = self.kl(outputs["mu"], outputs["logvar"])
        kl_weight = self.kl.get_weight(step)
        adv_loss = generator_hinge_loss(logits_fake)
        feat_loss = feature_matching_loss(fmaps_real, fmaps_fake)
        total_loss = (
            self.pred_weight * pred_loss
            + self.sigreg_weight * sigreg_loss
            + kl_weight * kl_loss
            + self.adv_weight * adv_loss
            + self.feat_weight * feat_loss
        )
        metrics = {
            "total": float(total_loss.detach().item()),
            "pred": float(pred_loss.detach().item()),
            "sigreg": float(sigreg_loss.detach().item()),
            "kl": float(kl_loss.detach().item()),
            "kl_weight": float(kl_weight),
            "adv": float(adv_loss.detach().item()),
            "feat": float(feat_loss.detach().item()),
        }
        return total_loss, metrics
