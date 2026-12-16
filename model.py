from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        alpha = self.log_alpha.float().exp().clamp(min=1e-2, max=1e2)
        out = x_f + (1.0 / alpha) * torch.sin(alpha * x_f).pow(2)
        return out.to(x.dtype)


class AudioEncoder(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        specs = [
            (1, 128, 10, 5, 3),
            (128, 192, 3, 2, 1),
            (192, 256, 3, 2, 1),
            (256, 256, 3, 2, 1),
            (256, 384, 3, 2, 1),
            (384, 384, 2, 2, 0),
            (384, 256, 2, 2, 0),
        ]
        layers = []
        for in_c, out_c, k, s, p in specs:
            layers.append(
                nn.Sequential(
                    nn.Conv1d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False),
                    nn.GroupNorm(8, out_c),
                    nn.GELU(),
                )
            )
        self.conv_stack = nn.ModuleList(layers)
        self.frame_group = 10
        self.proj_mlp = nn.Sequential(
            nn.Linear(256 * self.frame_group, 1024),
            nn.GELU(),
            nn.Linear(1024, latent_dim, bias=False),
        )
        self.out_bn = nn.BatchNorm1d(latent_dim)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav
        for layer in self.conv_stack:
            x = layer(x)
        b, c, t_50 = x.shape
        t_5 = t_50 // self.frame_group
        x = x[:, :, : t_5 * self.frame_group]
        x = x.view(b, c, t_5, self.frame_group).permute(0, 2, 3, 1).reshape(b, t_5, self.frame_group * c)
        u = self.proj_mlp(x)
        u = self.out_bn(u.transpose(1, 2)).transpose(1, 2)
        return u


class VariationalIDM(nn.Module):
    def __init__(self, latent_dim: int = 256, action_dim: int = 32, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )

    def forward(
        self,
        u_curr: torch.Tensor,
        u_next: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pair = torch.cat([u_curr.detach(), u_next.detach()], dim=-1)
        mu, logvar = self.net(pair).chunk(2, dim=-1)
        logvar = logvar.clamp(min=-10.0, max=4.0)
        if self.training and not deterministic:
            std = torch.exp(0.5 * logvar)
            action = mu + std * torch.randn_like(std)
        else:
            action = mu
        return action, mu, logvar


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    inv_freq: torch.Tensor,
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.size(2)
    pos = torch.arange(offset, offset + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        offset = 0 if kv_cache is None else kv_cache[0].size(2)
        q, k = apply_rope(q, k, self.inv_freq, offset=offset)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)
        if kv_cache is None and t > 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        elif t == 1:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        else:
            t_k = k.size(2)
            q_pos = torch.arange(offset, offset + t, device=x.device)[:, None]
            k_pos = torch.arange(t_k, device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out), new_cache


class AdaLNZeroBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        attn_out, new_cache = self.attn(modulate(self.norm1(x), shift_msa, scale_msa), kv_cache=kv_cache)
        x = x + gate_msa * attn_out
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, new_cache


class ActionConditionedPredictor(nn.Module):
    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 32,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, d_model)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [AdaLNZeroBlock(d_model, n_heads, mlp_ratio=mlp_ratio) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)

    def forward(
        self,
        u: torch.Tensor,
        a: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_caches: bool = False,
    ):
        x = self.in_proj(u)
        c = self.action_mlp(a)
        new_caches = []
        for idx, block in enumerate(self.blocks):
            cache = None if kv_caches is None else kv_caches[idx]
            x, new_cache = block(x, c, kv_cache=cache)
            new_caches.append(new_cache)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        out = self.out_proj(x)
        if return_caches:
            return out, new_caches
        return out


class ResBlock1d(nn.Module):
    def __init__(self, channels: int, dilations: Tuple[int, int] = (1, 3)):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    Snake1d(channels),
                    nn.Conv1d(channels, channels, kernel_size=3, dilation=d, padding=d),
                    Snake1d(channels),
                    nn.Conv1d(channels, channels, kernel_size=3, dilation=1, padding=1),
                )
                for d in dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


class WaveformDecoder(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.frame_group = 10
        self.base_channels = 256
        self.up_5_to_50 = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, self.frame_group * self.base_channels),
        )
        stages = [
            (256, 256, 4, 2, 1),
            (256, 192, 4, 2, 1),
            (192, 192, 4, 2, 1),
            (192, 128, 4, 2, 1),
            (128, 96, 4, 2, 1),
            (96, 64, 4, 2, 1),
            (64, 32, 15, 5, 5),
        ]
        stride_prod = self.frame_group
        for _, _, _, s, _ in stages:
            stride_prod *= s
        self.frame_stride = stride_prod
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for in_c, out_c, k, s, p in stages:
            self.ups.append(
                nn.Sequential(
                    Snake1d(in_c),
                    nn.ConvTranspose1d(in_c, out_c, kernel_size=k, stride=s, padding=p),
                )
            )
            self.resblocks.append(ResBlock1d(out_c))
        self.out_head = nn.Sequential(
            Snake1d(32),
            nn.Conv1d(32, 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, t_5, _ = u.shape
        x = self.up_5_to_50(u)
        x = x.view(b, t_5, self.frame_group, self.base_channels)
        x = x.permute(0, 3, 1, 2).reshape(b, self.base_channels, t_5 * self.frame_group)
        for up, res in zip(self.ups, self.resblocks):
            x = res(up(x))
        return self.out_head(x)


class AudioWorldModel(nn.Module):
    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 32,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        idm_hidden: int = 512,
    ):
        super().__init__()
        self.encoder = AudioEncoder(latent_dim=latent_dim)
        self.idm = VariationalIDM(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=idm_hidden,
        )
        self.predictor = ActionConditionedPredictor(
            latent_dim=latent_dim,
            action_dim=action_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
        )
        self.decoder = WaveformDecoder(latent_dim=latent_dim)

    def forward(self, wav: torch.Tensor, decode_frames: int = 0) -> Dict[str, torch.Tensor]:
        u = self.encoder(wav)
        u_curr = u[:, :-1, :]
        u_next = u[:, 1:, :]
        action, mu, logvar = self.idm(u_curr, u_next)
        u_pred = self.predictor(u_curr, action)
        u_dec = torch.cat([u[:, :1, :], u_pred], dim=1)
        b, t_5, _ = u_dec.shape
        frame_stride = self.decoder.frame_stride
        if decode_frames > 0 and decode_frames < t_5:
            frame_energy = (
                wav[:, :, : t_5 * frame_stride]
                .view(b, t_5, frame_stride)
                .abs()
                .amax(dim=-1)
            )
            frame_pos = torch.arange(1, t_5 + 1, device=u.device)[None, :]
            valid_frames = ((frame_energy > 1e-5) * frame_pos).amax(dim=-1)
            max_start = (valid_frames - decode_frames).clamp(min=0, max=t_5 - decode_frames)
            if self.training:
                starts = (torch.rand(b, device=u.device) * (max_start + 1).float()).long()
            else:
                starts = max_start // 2
            batch_idx = torch.arange(b, device=u.device)[:, None]
            frame_idx = starts[:, None] + torch.arange(decode_frames, device=u.device)[None, :]
            u_dec_slice = u_dec[batch_idx, frame_idx]
            wav_len = decode_frames * frame_stride
            sample_idx = (
                starts[:, None] * frame_stride
                + torch.arange(wav_len, device=u.device)[None, :]
            )
            wav_target = wav.squeeze(1)[batch_idx, sample_idx].unsqueeze(1)
            wav_recon = self.decoder(u_dec_slice)
        else:
            wav_recon = self.decoder(u_dec)
            wav_target = wav[:, :, : wav_recon.size(-1)]
        return {
            "u": u,
            "u_next": u_next,
            "u_pred": u_pred,
            "u_dec": u_dec,
            "action": action,
            "mu": mu,
            "logvar": logvar,
            "wav_recon": wav_recon,
            "wav_target": wav_target,
        }
