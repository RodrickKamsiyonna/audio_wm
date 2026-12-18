from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint as grad_ckpt


def _round_up_multiple(val: int, multiple: int = 64) -> int:
    return ((val + multiple - 1) // multiple) * multiple


class RMSNorm(nn.Module):
    """RMSNorm as used in CALM / Moshi backbone Transformers (Mimi VAE uses LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(x.dtype)
        if self.weight is not None:
            out = out * self.weight
        return out


class LayerScale(nn.Module):
    """Per-channel LayerScale used in Mimi / CALM VAE bottleneck Transformers."""

    def __init__(self, dim: int, init_scale: float = 1e-2):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class SwiGLUFFN(nn.Module):
    """SiLU-gated MLP (SwiGLU) matching CALM backbone Transformer FFN blocks."""

    def __init__(self, d_model: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden_dim = _round_up_multiple(int(2 * d_model * mlp_ratio / 3), 64)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class StaticKVCache:
    """Preallocated zero-copy KV-cache for fast autoregressive inference (inference_mode only)."""

    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.k_buf = torch.empty((batch_size, n_heads, max_len, head_dim), device=device, dtype=dtype)
        self.v_buf = torch.empty((batch_size, n_heads, max_len, head_dim), device=device, dtype=dtype)
        self.pos = 0
        self.max_len = max_len

    def reset(self) -> None:
        self.pos = 0

    def update(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = k.size(2)
        new_pos = self.pos + t
        if new_pos > self.max_len:
            raise ValueError(f"StaticKVCache overflow: {new_pos} > max_len={self.max_len}")
        self.k_buf[:, :, self.pos : new_pos, :] = k
        self.v_buf[:, :, self.pos : new_pos, :] = v
        self.pos = new_pos
        return self.k_buf[:, :, :new_pos, :], self.v_buf[:, :, :new_pos, :]


KVCacheType = Union[Tuple[torch.Tensor, torch.Tensor], StaticKVCache]


def _apply_rope_cached(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: Optional[int] = None,
        rope_init_len: int = 256,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)
        self._build_rope_cache(rope_init_len, device=inv_freq.device)

    def _build_rope_cache(self, seq_len: int, device: torch.device) -> None:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        self._rope_cos = freqs.cos()[None, None, :, :]
        self._rope_sin = freqs.sin()[None, None, :, :]

    def _get_rope_cos_sin(
        self,
        offset: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if self._rope_cos.size(2) < needed or self._rope_cos.device != device:
            new_len = max(needed, self._rope_cos.size(2) * 2 if self._rope_cos.numel() > 0 else 256)
            self._build_rope_cache(new_len, device=device)
        cos = self._rope_cos[:, :, offset:needed, :].to(dtype)
        sin = self._rope_sin[:, :, offset:needed, :].to(dtype)
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCacheType] = None,
    ) -> Tuple[torch.Tensor, KVCacheType]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        if isinstance(kv_cache, StaticKVCache):
            offset = kv_cache.pos
        elif kv_cache is not None:
            offset = kv_cache[0].size(2)
        else:
            offset = 0

        cos, sin = self._get_rope_cos_sin(offset, t, x.device, q.dtype)
        q, k = _apply_rope_cached(q, k, cos, sin)

        if isinstance(kv_cache, StaticKVCache):
            k, v = kv_cache.update(k, v)
            new_cache: KVCacheType = kv_cache
            had_past = offset > 0
        elif kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            had_past = True
        else:
            new_cache = (k, v)
            had_past = False

        if not had_past and t > 1:
            if self.window_size is None or t <= self.window_size:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
            else:
                pos = torch.arange(t, device=x.device)
                diff = pos[:, None] - pos[None, :]
                attn_mask = (diff >= 0) & (diff < self.window_size)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        elif t == 1:
            if self.window_size is not None and k.size(2) > self.window_size:
                out = F.scaled_dot_product_attention(
                    q, k[:, :, -self.window_size :, :], v[:, :, -self.window_size :, :], attn_mask=None, dropout_p=0.0
                )
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        else:
            t_k = k.size(2)
            q_pos = torch.arange(offset, offset + t, device=x.device)[:, None]
            k_pos = torch.arange(t_k, device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            if self.window_size is not None:
                attn_mask = attn_mask & ((q_pos - k_pos) < self.window_size)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out), new_cache


class CausalTransformerBlock(nn.Module):
    """Mimi / CALM-inspired causal Transformer block (RMSNorm + RoPE + SwiGLU + LayerScale; Mimi uses LayerNorm + GELU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-2,
        window_size: Optional[int] = 125,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, window_size=window_size)
        self.ls1 = LayerScale(d_model, init_scale=layer_scale_init)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUFFN(d_model, mlp_ratio=mlp_ratio)
        self.ls2 = LayerScale(d_model, init_scale=layer_scale_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), kv_cache=None)
        x = x + self.ls1(attn_out)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x

    def forward_streaming(
        self, x: torch.Tensor, kv_cache: Optional[KVCacheType] = None
    ) -> Tuple[torch.Tensor, KVCacheType]:
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.ls1(attn_out)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x, new_cache


class CausalConv1d(nn.Module):
    """Left-padded causal 1D convolution with weight normalization (SEANet / Mimi)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.stride = stride
        effective_k = (kernel_size - 1) * dilation + 1
        self.pad_left = effective_k - stride
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation,
                bias=bias,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)

    def forward_streaming(
        self, x: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.pad_left == 0:
            return self.conv(x), None
        if state is None:
            state = x.new_zeros((x.size(0), x.size(1), self.pad_left))
        x_cat = torch.cat([state, x], dim=-1)
        y = self.conv(x_cat)
        return y, x_cat[..., -self.pad_left :].contiguous()


class CausalConvTranspose1d(nn.Module):
    """Causal transposed 1D convolution trimming right overhang (SEANet / Mimi)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.trim_right = kernel_size - stride
        self.conv_t = weight_norm(
            nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                bias=bias,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv_t(x)
        if self.trim_right > 0:
            y = y[..., : -self.trim_right]
        return y

    def forward_streaming(
        self, x: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        y = self.conv_t(x)
        if self.trim_right == 0:
            return y, None
        pt = self.trim_right
        if state is not None:
            y = y.clone()
            y[..., :pt] = y[..., :pt] + state
        for_partial = y[..., -pt:].clone()
        if self.conv_t.bias is not None:
            for_partial = for_partial - self.conv_t.bias[:, None]
        return y[..., :-pt], for_partial


class SEANetResBlock1d(nn.Module):
    """Causal dilated residual unit from SEANet / Mimi VAE."""

    def __init__(self, channels: int, dilations: Tuple[int, ...] = (1, 3), compress: int = 2):
        super().__init__()
        hidden = max(1, channels // compress)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ELU(alpha=1.0),
                    CausalConv1d(channels, hidden, kernel_size=3, stride=1, dilation=d),
                    nn.ELU(alpha=1.0),
                    CausalConv1d(hidden, channels, kernel_size=1, stride=1, dilation=1),
                )
                for d in dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x

    def forward_streaming(
        self, x: torch.Tensor, states: Optional[List[Optional[torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        new_states: List[Optional[torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            st = None if states is None else states[idx]
            h = block[0](x)
            h, new_st = block[1].forward_streaming(h, st)
            h = block[2](h)
            h = block[3](h)
            x = x + h
            new_states.append(new_st)
        return x, new_states


def _seanet_strides_for_12_5hz(sample_rate: int) -> Tuple[int, ...]:
    """Return 5 SEANet encoder strides yielding an exact 12.5 Hz latent frame rate."""
    if sample_rate == 16000:
        return (4, 4, 4, 4, 5)  # product = 1280 -> 16000 / 1280 = 12.5 Hz
    if sample_rate == 24000:
        return (4, 4, 4, 5, 6)  # product = 1920 -> 24000 / 1920 = 12.5 Hz (CALM Table 10)
    raise ValueError(
        f"Unsupported sample_rate={sample_rate} for 12.5 Hz CALM VAE (expected 16000 or 24000)."
    )


class AudioEncoder(nn.Module):
    """CALM / Pocket TTS-style causal Audio Encoder (12.5 Hz x 32) grouped into n-frame word-level latents."""

    def __init__(
        self,
        latent_dim: int = 32,
        frame_group: int = 4,
        sample_rate: int = 16000,
        vae_d_model: int = 512,
        vae_n_layers: int = 8,
        vae_n_heads: int = 8,
        vae_mlp_ratio: float = 4.0,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.frame_group = frame_group
        self.grad_checkpoint = grad_checkpoint
        strides = _seanet_strides_for_12_5hz(sample_rate)
        channels = (64, 128, 256, 384, 512, 512)
        stages = [
            (channels[i], channels[i + 1], strides[i])
            for i in range(len(strides))
        ]
        stride_prod = 1
        for _, _, s in stages:
            stride_prod *= s
        self.subframe_stride = stride_prod
        self.frame_stride = stride_prod * frame_group

        self.init_conv = CausalConv1d(1, stages[0][0], kernel_size=7, stride=1)
        self.resblocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for in_c, out_c, s in stages:
            self.resblocks.append(SEANetResBlock1d(in_c, dilations=(1, 3), compress=2))
            self.downs.append(
                nn.Sequential(
                    nn.ELU(alpha=1.0),
                    CausalConv1d(in_c, out_c, kernel_size=2 * s, stride=s),
                )
            )
        self.final_conv = nn.Sequential(
            nn.ELU(alpha=1.0),
            CausalConv1d(stages[-1][1], vae_d_model, kernel_size=3, stride=1),
        )
        self.transformer = nn.ModuleList(
            [
                CausalTransformerBlock(vae_d_model, vae_n_heads, mlp_ratio=vae_mlp_ratio)
                for _ in range(vae_n_layers)
            ]
        )
        self.post_norm = RMSNorm(vae_d_model)
        self.out_proj = nn.Linear(vae_d_model, latent_dim, bias=False)
        self.out_bn = nn.BatchNorm1d(latent_dim)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        b = wav.size(0)
        t_word = wav.size(-1) // self.frame_stride
        x = wav[:, :, : t_word * self.frame_stride]
        x = self.init_conv(x)
        for res, down in zip(self.resblocks, self.downs):
            if self.grad_checkpoint and self.training:
                x = grad_ckpt(lambda inp, r=res, d=down: d(r(inp)), x, use_reentrant=False)
            else:
                x = down(res(x))
        x = self.final_conv(x)
        x = x.transpose(1, 2)  # (B, T_word * frame_group, vae_d_model)
        for block in self.transformer:
            if self.grad_checkpoint and self.training:
                x = grad_ckpt(block, x, use_reentrant=False)
            else:
                x = block(x)
        z_12_5 = self.out_proj(self.post_norm(x))  # (B, T_word * frame_group, latent_dim)
        z_12_5 = self.out_bn(z_12_5.transpose(1, 2)).transpose(1, 2)
        u = z_12_5.reshape(b, t_word, self.frame_group * self.latent_dim)
        return u


class VariationalIDM(nn.Module):
    def __init__(self, latent_dim: int = 128, action_dim: int = 32, hidden_dim: int = 768):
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


class AdaLNZeroBlock(nn.Module):
    """CALM-style Backbone Transformer block (RMSNorm + RoPE + SwiGLU) with AdaLN-Zero action conditioning."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        cond_dim: int = 256,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model, elementwise_affine=False)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model, elementwise_affine=False)
        self.mlp = SwiGLUFFN(d_model, mlp_ratio=mlp_ratio)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        kv_cache: Optional[KVCacheType] = None,
    ) -> Tuple[torch.Tensor, KVCacheType]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        attn_out, new_cache = self.attn(modulate(self.norm1(x), shift_msa, scale_msa), kv_cache=kv_cache)
        x = x + gate_msa * attn_out
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, new_cache


class ActionConditionedPredictor(nn.Module):
    """CALM-style Causal Backbone Transformer conditioned on continuous IDM actions via AdaLN-Zero."""

    def __init__(
        self,
        latent_dim: int = 128,
        action_dim: int = 32,
        d_model: int = 1024,
        n_layers: int = 9,
        n_heads: int = 16,
        mlp_ratio: float = 4.0,
        cond_dim: int = 256,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.grad_checkpoint = grad_checkpoint
        self.in_proj = nn.Linear(latent_dim, d_model, bias=False)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(d_model, n_heads, mlp_ratio=mlp_ratio, cond_dim=cond_dim)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, elementwise_affine=False)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * d_model),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)

    def allocate_kv_caches(
        self,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[StaticKVCache]:
        return [
            StaticKVCache(batch_size, self.n_heads, max_len, self.head_dim, device=device, dtype=dtype)
            for _ in range(self.n_layers)
        ]

    def forward(
        self,
        u: torch.Tensor,
        a: torch.Tensor,
        kv_caches: Optional[List[KVCacheType]] = None,
        return_caches: bool = False,
    ):
        x = self.in_proj(u)
        c = self.action_mlp(a)
        new_caches = []
        for idx, block in enumerate(self.blocks):
            cache = None if kv_caches is None else kv_caches[idx]
            if self.grad_checkpoint and self.training and cache is None and not return_caches:
                x = grad_ckpt(lambda inp, cond, blk=block: blk(inp, cond, kv_cache=None)[0], x, c, use_reentrant=False)
                new_cache = None
            else:
                x, new_cache = block(x, c, kv_cache=cache)
            new_caches.append(new_cache)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        out = self.out_proj(x)
        if return_caches:
            return out, new_caches
        return out


class WaveformDecoder(nn.Module):
    """CALM / Pocket TTS-style causal Audio Decoder: unpacks n-frame word latents to 12.5 Hz x 32 -> 8L Transformer -> SEANet."""

    def __init__(
        self,
        latent_dim: int = 32,
        frame_group: int = 4,
        sample_rate: int = 16000,
        vae_d_model: int = 512,
        vae_n_layers: int = 8,
        vae_n_heads: int = 8,
        vae_mlp_ratio: float = 4.0,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.frame_group = frame_group
        self.grad_checkpoint = grad_checkpoint
        self.in_proj = nn.Linear(latent_dim, vae_d_model, bias=False)
        self.transformer = nn.ModuleList(
            [
                CausalTransformerBlock(vae_d_model, vae_n_heads, mlp_ratio=vae_mlp_ratio)
                for _ in range(vae_n_layers)
            ]
        )
        self.post_norm = RMSNorm(vae_d_model)

        # Exact reverse of encoder stages (12.5 Hz -> sample_rate)
        dec_strides = tuple(reversed(_seanet_strides_for_12_5hz(sample_rate)))
        dec_channels = (512, 512, 384, 256, 128, 64)
        stages = [
            (dec_channels[i], dec_channels[i + 1], dec_strides[i])
            for i in range(len(dec_strides))
        ]
        stride_prod = 1
        for _, _, s in stages:
            stride_prod *= s
        self.subframe_stride = stride_prod
        self.frame_stride = stride_prod * frame_group

        self.init_conv = CausalConv1d(vae_d_model, stages[0][0], kernel_size=3, stride=1)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for in_c, out_c, s in stages:
            self.ups.append(
                nn.Sequential(
                    nn.ELU(alpha=1.0),
                    CausalConvTranspose1d(in_c, out_c, kernel_size=2 * s, stride=s),
                )
            )
            self.resblocks.append(SEANetResBlock1d(out_c, dilations=(1, 3), compress=2))

        self.out_head = nn.Sequential(
            nn.ELU(alpha=1.0),
            CausalConv1d(stages[-1][1], 1, kernel_size=7, stride=1),
        )
        # Exact causal past receptive field (in 12.5 Hz subframes) of the SEANet stack.
        # Used as a left halo during windowed training so SEANet avoids cold-start artifacts.
        rf = 6  # out_head (k=7)
        for _, _, s in reversed(stages):
            rf += sum(2 * d for d in (1, 3))  # SEANetResBlock1d (k=3, dilations=(1, 3))
            rf = (rf + 2 * s - 1) // s  # CausalConvTranspose1d (k=2*s, stride=s)
        self.seanet_halo = rf + 2  # init_conv (k=3)

    def init_streaming_state(self) -> Dict[str, object]:
        return {
            "kv_caches": [None] * len(self.transformer),
            "init_conv": None,
            "ups": [None] * len(self.ups),
            "resblocks": [None] * len(self.resblocks),
            "out_head": None,
        }

    def decode_streaming(
        self,
        u_chunk: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Causally decode a chunk of either word-level (B, T_word, frame_group*D) or
        subframe-level (B, T_sub, D) latents, maintaining exact KV and SEANet overlap state.
        """
        if state is None:
            state = self.init_streaming_state()
        b, t_in, c_in = u_chunk.shape
        if c_in == self.latent_dim:
            x = u_chunk
        elif c_in == self.frame_group * self.latent_dim:
            x = u_chunk.reshape(b, t_in * self.frame_group, self.latent_dim)
        else:
            raise ValueError(
                f"Expected last dim {self.latent_dim} or {self.frame_group * self.latent_dim}, got {c_in}."
            )
        x = self.in_proj(x)
        new_kv_caches: List[KVCacheType] = []
        kv_caches = state["kv_caches"]  # type: ignore[assignment]
        for idx, block in enumerate(self.transformer):
            x, new_cache = block.forward_streaming(x, kv_cache=kv_caches[idx])  # type: ignore[index]
            new_kv_caches.append(new_cache)
        x = self.post_norm(x).transpose(1, 2)
        x, init_state = self.init_conv.forward_streaming(x, state["init_conv"])  # type: ignore[arg-type]
        new_up_states: List[Optional[torch.Tensor]] = []
        new_res_states: List[List[Optional[torch.Tensor]]] = []
        up_states = state["ups"]  # type: ignore[assignment]
        res_states = state["resblocks"]  # type: ignore[assignment]
        for idx, (up, res) in enumerate(zip(self.ups, self.resblocks)):
            x = up[0](x)
            x, up_st = up[1].forward_streaming(x, up_states[idx])  # type: ignore[index]
            x, res_st = res.forward_streaming(x, res_states[idx])  # type: ignore[index]
            new_up_states.append(up_st)
            new_res_states.append(res_st)
        x = self.out_head[0](x)
        wav, out_state = self.out_head[1].forward_streaming(x, state["out_head"])  # type: ignore[arg-type]
        return wav, {
            "kv_caches": new_kv_caches,
            "init_conv": init_state,
            "ups": new_up_states,
            "resblocks": new_res_states,
            "out_head": out_state,
        }

    def forward(
        self,
        u: torch.Tensor,
        frame_starts: Optional[torch.Tensor] = None,
        decode_frames: int = 0,
    ) -> torch.Tensor:
        b, t_word, _ = u.shape
        x = u.reshape(b, t_word * self.frame_group, self.latent_dim)
        x = self.in_proj(x)
        for block in self.transformer:
            if self.grad_checkpoint and self.training:
                x = grad_ckpt(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.post_norm(x)  # (B, T_word * frame_group, vae_d_model)
        trim_samples = 0
        if frame_starts is not None and 0 < decode_frames < t_word:
            halo = self.seanet_halo
            x_pad = F.pad(x, (0, 0, halo, 0))  # (B, halo + T_sub, vae_d_model)
            batch_idx = torch.arange(b, device=u.device)[:, None]
            sub_len = decode_frames * self.frame_group
            sub_idx = (
                frame_starts[:, None] * self.frame_group
                + torch.arange(halo + sub_len, device=u.device)[None, :]
            )
            x = x_pad[batch_idx, sub_idx]
            trim_samples = halo * self.subframe_stride
        x = x.transpose(1, 2)  # (B, vae_d_model, (halo + sub_len) or T_word * frame_group)
        x = self.init_conv(x)
        for up, res in zip(self.ups, self.resblocks):
            if self.grad_checkpoint and self.training:
                x = grad_ckpt(lambda inp, u_fn=up, r_fn=res: r_fn(u_fn(inp)), x, use_reentrant=False)
            else:
                x = res(up(x))
        wav = self.out_head(x)
        if trim_samples > 0:
            wav = wav[..., trim_samples:]
        return wav


class AudioWorldModel(nn.Module):
    def __init__(
        self,
        latent_dim: int = 32,
        frame_group: int = 4,
        action_dim: int = 32,
        sample_rate: int = 16000,
        d_model: int = 1024,
        n_layers: int = 9,
        n_heads: int = 16,
        mlp_ratio: float = 4.0,
        cond_dim: int = 256,
        idm_hidden: int = 768,
        vae_d_model: int = 512,
        vae_n_layers: int = 8,
        vae_n_heads: int = 8,
        vae_mlp_ratio: float = 4.0,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.action_dim = action_dim
        word_latent_dim = latent_dim * frame_group
        self.encoder = AudioEncoder(
            latent_dim=latent_dim,
            frame_group=frame_group,
            sample_rate=sample_rate,
            vae_d_model=vae_d_model,
            vae_n_layers=vae_n_layers,
            vae_n_heads=vae_n_heads,
            vae_mlp_ratio=vae_mlp_ratio,
            grad_checkpoint=grad_checkpoint,
        )
        self.idm = VariationalIDM(
            latent_dim=word_latent_dim,
            action_dim=action_dim,
            hidden_dim=idm_hidden,
        )
        self.predictor = ActionConditionedPredictor(
            latent_dim=word_latent_dim,
            action_dim=action_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            cond_dim=cond_dim,
            grad_checkpoint=grad_checkpoint,
        )
        self.decoder = WaveformDecoder(
            latent_dim=latent_dim,
            frame_group=frame_group,
            sample_rate=sample_rate,
            vae_d_model=vae_d_model,
            vae_n_layers=vae_n_layers,
            vae_n_heads=vae_n_heads,
            vae_mlp_ratio=vae_mlp_ratio,
            grad_checkpoint=grad_checkpoint,
        )

    def fuse_for_inference(self) -> "AudioWorldModel":
        """Remove weight_norm parametrizations to fuse conv weights for faster inference."""
        for module in self.modules():
            if is_parametrized(module, "weight"):
                remove_parametrizations(module, "weight", leave_parametrized=True)
        return self

    @torch.inference_mode()
    def generate(
        self,
        prompt_wav: torch.Tensor,
        num_new_steps: int,
        actions: Optional[torch.Tensor] = None,
        action_std: float = 1.0,
        use_amp: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast autoregressive generation using preallocated StaticKVCache + AMP.

        Args:
            prompt_wav: (B, 1, L) prompt waveform (at least 1 word frame long).
            num_new_steps: number of new word-level latent steps to predict.
            actions: optional (B, num_new_steps, action_dim) planned/sampled actions.
                     If None, samples from N(0, action_std^2 I).
        Returns:
            (wav_gen, u_full): generated full waveform clamped to [-1, 1], and full latent sequence.
        """
        device = prompt_wav.device
        amp_enabled = use_amp and device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (amp_enabled and torch.cuda.is_bf16_supported())
            else (torch.float16 if amp_enabled else torch.float32)
        )
        b = prompt_wav.size(0)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            u_prompt = self.encoder(prompt_wav)
            k = u_prompt.size(1)
            if actions is None:
                actions = torch.randn(
                    b, num_new_steps, self.action_dim, device=device, dtype=u_prompt.dtype
                ) * action_std
            max_len = k + num_new_steps
            kv_caches = self.predictor.allocate_kv_caches(
                batch_size=b, max_len=max_len, device=device, dtype=amp_dtype if amp_enabled else u_prompt.dtype
            )
            if k > 1:
                a_prompt, _, _ = self.idm(u_prompt[:, :-1, :], u_prompt[:, 1:, :], deterministic=True)
                self.predictor(u_prompt[:, :-1, :], a_prompt, kv_caches=kv_caches, return_caches=False)
            curr_u = u_prompt[:, -1:, :]
            preds: List[torch.Tensor] = []
            for t in range(num_new_steps):
                curr_a = actions[:, t : t + 1, :]
                next_u = self.predictor(curr_u, curr_a, kv_caches=kv_caches, return_caches=False)
                preds.append(next_u)
                curr_u = next_u
            u_full = torch.cat([u_prompt, *preds], dim=1)
            wav_gen = self.decoder(u_full).clamp(-1.0, 1.0)
        return wav_gen, u_full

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
            wav_len = decode_frames * frame_stride
            sample_idx = (
                starts[:, None] * frame_stride
                + torch.arange(wav_len, device=u.device)[None, :]
            )
            wav_target = wav.squeeze(1)[batch_idx, sample_idx].unsqueeze(1)
            wav_recon = self.decoder(u_dec, frame_starts=starts, decode_frames=decode_frames)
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
