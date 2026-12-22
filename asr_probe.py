import argparse
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import TrainConfig
from data import create_asr_datasets, create_dataloaders, get_fixed_val_batch
from model import AudioWorldModel

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None

try:
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
except ImportError:
    LoraConfig = None
    TaskType = None
    get_peft_model = None
    get_peft_model_state_dict = None
    set_peft_model_state_dict = None

try:
    import wandb
except ImportError:
    wandb = None


_PUNCT_RE = re.compile(r"[^\w\s']")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for standard WER/CER scoring."""
    t = text.lower().strip()
    t = _PUNCT_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t


def _edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> Tuple[float, float]:
    """Compute corpus-level WER and CER in [0, inf)."""
    total_word_err = 0
    total_words = 0
    total_char_err = 0
    total_chars = 0
    for r, h in zip(refs, hyps):
        rn = normalize_text(r)
        hn = normalize_text(h)
        r_words = rn.split()
        h_words = hn.split()
        total_word_err += _edit_distance(r_words, h_words)
        total_words += max(1, len(r_words))
        r_chars = list(rn)
        h_chars = list(hn)
        total_char_err += _edit_distance(r_chars, h_chars)
        total_chars += max(1, len(r_chars))
    wer = float(total_word_err) / float(max(1, total_words))
    cer = float(total_char_err) / float(max(1, total_chars))
    return wer, cer


@dataclass
class ProbeConfig:
    qwen_model: str = "Qwen/Qwen2.5-1.5B"
    latent_dim: int = 32
    frame_group: int = 4
    latent_mode: str = "subframe"  # "subframe" (12.5 Hz x 32) or "word" (3.125 Hz x 128)
    proj_hidden: int = 2048
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    prompt_prefix: str = "Audio: "
    prompt_suffix: str = "\nTranscript: "


class AudioLatentProjector(nn.Module):
    """Maps continuous AudioEncoder latents into Qwen's token embedding space."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        target_embed_std: float = 0.02,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Match Qwen's token embedding std at init so audio prefixes don't saturate attention
        out_linear: nn.Linear = self.net[-1]  # type: ignore[assignment]
        w_std = target_embed_std / math.sqrt(max(1.0, 0.5 * float(hidden_dim)))
        nn.init.normal_(out_linear.weight, mean=0.0, std=w_std)
        nn.init.zeros_(out_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _load_hf_causal_lm(model_name: str, torch_dtype: torch.dtype):
    if AutoModelForCausalLM is None or AutoTokenizer is None:
        raise ImportError(
            "transformers is required for QwenAudioProbe. Run `pip install transformers peft accelerate`."
        )
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)


class QwenAudioProbe(nn.Module):
    """Qwen (~1.5B) + MLP projector + LoRA probe that decodes AudioEncoder latents to text.

    Designed to:
      1. Benchmark AudioEncoder representation quality (ASR WER/CER with a frozen encoder).
      2. Decode planned world-model latent trajectories (`u_planned`) directly into text during evals.
    """

    def __init__(
        self,
        probe_cfg: ProbeConfig,
        llm: Optional[nn.Module] = None,
        tokenizer=None,
        llm_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if probe_cfg.latent_mode not in ("subframe", "word"):
            raise ValueError(f"Unsupported latent_mode={probe_cfg.latent_mode!r}; expected 'subframe' or 'word'.")
        self.probe_cfg = probe_cfg
        self.llm_dtype = llm_dtype

        if tokenizer is None:
            if AutoTokenizer is None:
                raise ImportError("transformers is required for QwenAudioProbe.")
            tokenizer = AutoTokenizer.from_pretrained(probe_cfg.qwen_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        if llm is None:
            llm = _load_hf_causal_lm(probe_cfg.qwen_model, torch_dtype=llm_dtype)

        if probe_cfg.lora_r > 0:
            if LoraConfig is None or get_peft_model is None:
                raise ImportError("peft is required when lora_r > 0. Run `pip install peft`.")
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=probe_cfg.lora_r,
                lora_alpha=probe_cfg.lora_alpha,
                lora_dropout=probe_cfg.lora_dropout,
                target_modules=list(probe_cfg.lora_target_modules),
                bias="none",
            )
            llm = get_peft_model(llm, lora_cfg)
        else:
            for p in llm.parameters():
                p.requires_grad_(False)

        self.llm = llm
        embed_layer = self.llm.get_input_embeddings()
        self.llm_hidden_size = int(embed_layer.weight.shape[1])
        embed_std = float(embed_layer.weight.detach().float().std().item())
        embed_std = min(max(embed_std, 1e-3), 0.1)

        in_dim = (
            probe_cfg.latent_dim
            if probe_cfg.latent_mode == "subframe"
            else probe_cfg.latent_dim * probe_cfg.frame_group
        )
        self.in_dim = in_dim
        self.projector = AudioLatentProjector(
            in_dim=in_dim,
            hidden_dim=probe_cfg.proj_hidden,
            out_dim=self.llm_hidden_size,
            target_embed_std=embed_std,
        )

        prefix_ids = self.tokenizer.encode(probe_cfg.prompt_prefix, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(probe_cfg.prompt_suffix, add_special_tokens=False)
        self.register_buffer("prefix_ids", torch.tensor(prefix_ids, dtype=torch.long), persistent=False)
        self.register_buffer("suffix_ids", torch.tensor(suffix_ids, dtype=torch.long), persistent=False)

    def format_latents(self, u: torch.Tensor) -> torch.Tensor:
        """Convert either word-level (B, T_w, G*D) or subframe-level (B, T_s, D) latents to probe tokens."""
        b, t, d = u.shape
        ld = self.probe_cfg.latent_dim
        fg = self.probe_cfg.frame_group
        if self.probe_cfg.latent_mode == "subframe":
            if d == ld:
                return u
            if d == fg * ld:
                return u.reshape(b, t * fg, ld)
            raise ValueError(f"Expected latent last dim {ld} or {fg * ld}, got {d}.")
        # latent_mode == "word"
        if d == fg * ld:
            return u
        if d == ld:
            t_word = t // fg
            if t_word == 0:
                raise ValueError(f"Need at least {fg} subframes to form a word latent, got {t}.")
            return u[:, : t_word * fg, :].reshape(b, t_word, fg * ld)
        raise ValueError(f"Expected latent last dim {fg * ld} or {ld}, got {d}.")

    def wav_lengths_to_token_counts(
        self,
        wav_lengths: torch.Tensor,
        frame_stride: int,
        subframe_stride: int,
    ) -> torch.Tensor:
        """Compute valid probe token counts from raw waveform sample lengths."""
        if self.probe_cfg.latent_mode == "subframe":
            counts = torch.div(wav_lengths, subframe_stride, rounding_mode="floor")
            return counts.clamp(min=1)
        counts = torch.div(wav_lengths, frame_stride, rounding_mode="floor")
        return counts.clamp(min=1)

    def trainable_parameters(self) -> List[nn.Parameter]:
        params = list(self.projector.parameters())
        params.extend(p for p in self.llm.parameters() if p.requires_grad)
        return params

    def _embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        embed_layer = self.llm.get_input_embeddings()
        return embed_layer(token_ids)

    def forward(
        self,
        u: torch.Tensor,
        texts: Sequence[str],
        token_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute causal LM cross-entropy loss on target transcripts given encoder latents."""
        tokens = self.format_latents(u)
        b, t_max, _ = tokens.shape
        device = tokens.device

        proj_dtype = self.projector.net[0].weight.dtype
        audio_embeds = self.projector(tokens.to(dtype=proj_dtype))
        embed_dtype = self.llm.get_input_embeddings().weight.dtype
        audio_embeds = audio_embeds.to(dtype=embed_dtype)

        prefix_emb = self._embed_tokens(self.prefix_ids.to(device))  # (P, H)
        suffix_emb = self._embed_tokens(self.suffix_ids.to(device))  # (S, H)
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id
        pad_emb = self._embed_tokens(torch.tensor([pad_id], device=device, dtype=torch.long))[0]

        seqs_emb: List[torch.Tensor] = []
        seqs_lbl: List[torch.Tensor] = []
        for i in range(b):
            n_aud = int(token_lengths[i].item()) if token_lengths is not None else t_max
            n_aud = max(1, min(n_aud, t_max))
            aud_i = audio_embeds[i, :n_aud, :]  # (n_aud, H)

            tgt_ids = self.tokenizer.encode(texts[i].strip(), add_special_tokens=False)
            if eos_id is not None:
                tgt_ids = tgt_ids + [eos_id]
            tgt_tensor = torch.tensor(tgt_ids, device=device, dtype=torch.long)
            tgt_emb = self._embed_tokens(tgt_tensor)  # (M, H)

            seq_emb = torch.cat([prefix_emb, aud_i, suffix_emb, tgt_emb], dim=0)
            ignore_len = prefix_emb.size(0) + n_aud + suffix_emb.size(0)
            seq_lbl = torch.cat(
                [
                    torch.full((ignore_len,), -100, device=device, dtype=torch.long),
                    tgt_tensor,
                ],
                dim=0,
            )
            seqs_emb.append(seq_emb)
            seqs_lbl.append(seq_lbl)

        max_len = max(s.size(0) for s in seqs_emb)
        batch_emb = pad_emb.view(1, 1, -1).expand(b, max_len, -1).clone()
        batch_mask = torch.zeros((b, max_len), device=device, dtype=torch.long)
        batch_lbl = torch.full((b, max_len), -100, device=device, dtype=torch.long)
        for i, (se, sl) in enumerate(zip(seqs_emb, seqs_lbl)):
            L = se.size(0)
            batch_emb[i, :L, :] = se
            batch_mask[i, :L] = 1
            batch_lbl[i, :L] = sl

        outputs = self.llm(
            inputs_embeds=batch_emb,
            attention_mask=batch_mask,
            labels=batch_lbl,
            use_cache=False,
        )
        return outputs.loss

    @torch.inference_mode()
    def transcribe_latents(
        self,
        u: torch.Tensor,
        token_lengths: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        num_beams: int = 1,
    ) -> List[str]:
        """Autoregressively decode encoder or planned latents directly into text."""
        was_training = self.training
        self.eval()
        tokens = self.format_latents(u)
        b, t_max, _ = tokens.shape
        device = next(self.projector.parameters()).device
        tokens = tokens.to(device=device)

        proj_dtype = self.projector.net[0].weight.dtype
        audio_embeds = self.projector(tokens.to(dtype=proj_dtype))
        embed_dtype = self.llm.get_input_embeddings().weight.dtype
        audio_embeds = audio_embeds.to(dtype=embed_dtype)

        prefix_emb = self._embed_tokens(self.prefix_ids.to(device))
        suffix_emb = self._embed_tokens(self.suffix_ids.to(device))
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id
        pad_emb = self._embed_tokens(torch.tensor([pad_id], device=device, dtype=torch.long))[0]

        prompts: List[torch.Tensor] = []
        for i in range(b):
            n_aud = int(token_lengths[i].item()) if token_lengths is not None else t_max
            n_aud = max(1, min(n_aud, t_max))
            prompts.append(torch.cat([prefix_emb, audio_embeds[i, :n_aud, :], suffix_emb], dim=0))

        # Left-pad prompts so batched generation starts at the aligned final position
        max_prompt = max(p.size(0) for p in prompts)
        batch_emb = pad_emb.view(1, 1, -1).expand(b, max_prompt, -1).clone()
        batch_mask = torch.zeros((b, max_prompt), device=device, dtype=torch.long)
        for i, p in enumerate(prompts):
            L = p.size(0)
            batch_emb[i, max_prompt - L :, :] = p
            batch_mask[i, max_prompt - L :] = 1

        gen_ids = self.llm.generate(
            inputs_embeds=batch_emb,
            attention_mask=batch_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        texts = [
            self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            for ids in gen_ids
        ]
        if was_training:
            self.train()
        return texts

    def save_checkpoint(self, path: Path, extra_meta: Optional[Dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "probe_config": asdict(self.probe_cfg),
            "projector": self.projector.state_dict(),
            "meta": extra_meta or {},
        }
        if self.probe_cfg.lora_r > 0:
            if get_peft_model_state_dict is None:
                raise ImportError("peft is required to save LoRA weights.")
            payload["lora_state_dict"] = get_peft_model_state_dict(self.llm)
        tmp_path = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: torch.device,
        llm_dtype: Optional[torch.dtype] = None,
        qwen_model_override: Optional[str] = None,
    ) -> "QwenAudioProbe":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        raw_cfg = dict(ckpt["probe_config"])
        if "lora_target_modules" in raw_cfg:
            raw_cfg["lora_target_modules"] = tuple(raw_cfg["lora_target_modules"])
        if qwen_model_override:
            raw_cfg["qwen_model"] = qwen_model_override
        probe_cfg = ProbeConfig(**raw_cfg)
        if llm_dtype is None:
            llm_dtype = (
                torch.bfloat16
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float32
            )
        probe = cls(probe_cfg=probe_cfg, llm_dtype=llm_dtype)
        probe.projector.load_state_dict(ckpt["projector"])
        if probe_cfg.lora_r > 0 and "lora_state_dict" in ckpt:
            if set_peft_model_state_dict is None:
                raise ImportError("peft is required to load LoRA weights.")
            set_peft_model_state_dict(probe.llm, ckpt["lora_state_dict"])
        probe.to(device)
        probe.eval()
        return probe


def collate_audio_text(
    batch: List[Tuple[torch.Tensor, str]],
    frame_stride: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Pad variable-length waveforms to a multiple of AudioEncoder.frame_stride."""
    wavs = [item[0] for item in batch]  # each (1, T_i)
    texts = [item[1] for item in batch]
    lengths = torch.tensor([w.size(-1) for w in wavs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded_len = max(frame_stride, ((max_len + frame_stride - 1) // frame_stride) * frame_stride)
    out = torch.zeros((len(wavs), 1, padded_len), dtype=torch.float32)
    for i, w in enumerate(wavs):
        out[i, :, : w.size(-1)] = w
    return out, lengths, texts


def load_world_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
) -> Tuple[AudioWorldModel, TrainConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("config", {})
    valid_keys = set(TrainConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in saved_cfg.items() if k in valid_keys}
    cfg = TrainConfig(**filtered)
    model = AudioWorldModel(
        latent_dim=cfg.latent_dim,
        frame_group=cfg.frame_group,
        action_dim=cfg.action_dim,
        sample_rate=cfg.sample_rate,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        mlp_ratio=cfg.mlp_ratio,
        cond_dim=cfg.cond_dim,
        idm_hidden=cfg.idm_hidden,
        vae_d_model=cfg.vae_d_model,
        vae_n_layers=cfg.vae_n_layers,
        vae_n_heads=cfg.vae_n_heads,
        vae_mlp_ratio=cfg.vae_mlp_ratio,
        grad_checkpoint=False,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


@torch.inference_mode()
def evaluate_asr_probe(
    encoder: nn.Module,
    probe: QwenAudioProbe,
    val_loader: DataLoader,
    device: torch.device,
    max_samples: int = 128,
    max_new_tokens: int = 128,
    print_examples: int = 5,
    split_name: str = "val",
) -> Tuple[Dict[str, float], List[Dict[str, str]]]:
    """Evaluate frozen AudioEncoder + QwenAudioProbe on utterances (WER / CER)."""
    encoder.eval()
    probe.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    refs: List[str] = []
    hyps: List[str] = []
    examples: List[Dict[str, str]] = []

    for wavs, wav_lengths, texts in val_loader:
        wavs = wavs.to(device, non_blocking=True)
        wav_lengths = wav_lengths.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
            u = encoder(wavs)
        tok_lens = probe.wav_lengths_to_token_counts(
            wav_lengths,
            frame_stride=encoder.frame_stride,
            subframe_stride=encoder.subframe_stride,
        )
        preds = probe.transcribe_latents(u, token_lengths=tok_lens, max_new_tokens=max_new_tokens)
        for ref, hyp in zip(texts, preds):
            refs.append(ref)
            hyps.append(hyp)
            examples.append({"ref": ref, "hyp": hyp})
            if max_samples > 0 and len(refs) >= max_samples:
                break
        if max_samples > 0 and len(refs) >= max_samples:
            break

    wer, cer = compute_wer_cer(refs, hyps)
    prefix = "asr_probe/" if split_name == "val" else f"asr_probe/{split_name}_"
    metrics = {
        f"{prefix}wer": wer,
        f"{prefix}cer": cer,
        f"{prefix}num_samples": float(len(refs)),
    }
    if print_examples > 0:
        tag = "Eval" if split_name == "val" else f"{split_name.capitalize()} Sanity"
        tqdm.write(f"[ASR Probe {tag}] N={len(refs)} | WER={wer * 100:.2f}% | CER={cer * 100:.2f}%")
        for idx, ex in enumerate(examples[:print_examples]):
            tqdm.write(f"  [{idx}] REF: {ex['ref']}")
            tqdm.write(f"  [{idx}] HYP: {ex['hyp']}")
    return metrics, examples


def parse_probe_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Finetune & evaluate a Qwen2.5-1.5B LoRA audio-to-text probe on frozen AudioEncoder latents."
    )
    p.add_argument("--world_model_ckpt", type=str, required=True, help="Path to AudioWorldModel checkpoint (.pt).")
    p.add_argument("--output_dir", type=str, default="./asr_probe_checkpoints")
    p.add_argument("--probe_ckpt", type=str, default="", help="Optional probe checkpoint to resume or evaluate.")
    p.add_argument("--eval_only", action="store_true", help="Skip probe training and run eval only.")
    p.add_argument("--eval_planning", action="store_true", help="Run planning-to-text evaluation after training/eval.")

    # Dataset overrides (defaults inherited from world_model_ckpt config when empty/None)
    p.add_argument("--dataset", type=str, default="")
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--subset", type=str, default="")
    p.add_argument("--hifitts2_subset", type=str, default="")
    p.add_argument("--target_hours", type=float, default=-1.0)
    p.add_argument("--val_size", type=int, default=-1)
    p.add_argument("--split_seed", type=int, default=-1)
    p.add_argument("--min_audio_sec", type=float, default=0.5)
    p.add_argument("--max_audio_sec", type=float, default=20.0)
    p.add_argument("--download_transcripts", action="store_true")

    # Qwen probe model hyperparameters
    p.add_argument("--qwen_model", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--latent_mode", type=str, choices=["subframe", "word"], default="subframe")
    p.add_argument("--proj_hidden", type=int, default=2048)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # Optimization
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--proj_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument(
        "--proj_warmup_steps",
        type=int,
        default=200,
        help="Steps to train projector-only with Qwen LoRA frozen before unfreezing LoRA (0 to disable).",
    )
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_max_samples", type=int, default=128)
    p.add_argument(
        "--eval_train_samples",
        type=int,
        default=16,
        help="Fixed train subset size evaluated alongside val to diagnose audio conditioning vs overfitting.",
    )
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)

    # W&B
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_mode", type=str, default="disabled")
    return p.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_probe_args()
    _seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model, wm_cfg = load_world_model_from_checkpoint(args.world_model_ckpt, device=device)
    encoder = model.encoder
    encoder.eval()

    dataset = args.dataset or wm_cfg.dataset
    data_root = args.data_root or wm_cfg.data_root
    subset = args.subset or wm_cfg.subset
    hifitts2_subset = args.hifitts2_subset or wm_cfg.hifitts2_subset
    target_hours = args.target_hours if args.target_hours > 0 else wm_cfg.target_hours
    val_size = args.val_size if args.val_size > 0 else max(wm_cfg.val_size, 64)
    split_seed = args.split_seed if args.split_seed >= 0 else wm_cfg.split_seed

    train_ds, val_ds = create_asr_datasets(
        dataset=dataset,
        data_root=data_root,
        subset=subset,
        hifitts2_subset=hifitts2_subset,
        target_hours=target_hours,
        sample_rate=wm_cfg.sample_rate,
        val_size=val_size,
        split_seed=split_seed,
        min_audio_sec=args.min_audio_sec,
        max_audio_sec=args.max_audio_sec,
        download_transcripts=args.download_transcripts,
    )
    print(f"[ASR Probe] Dataset={dataset} | train={len(train_ds):,} | val={len(val_ds):,}", flush=True)

    collate_fn = partial(collate_audio_text, frame_stride=encoder.frame_stride)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )
    train_eval_loader = None
    if args.eval_train_samples > 0 and len(train_ds) > 0:
        n_tr_eval = min(args.eval_train_samples, len(train_ds))
        train_eval_loader = DataLoader(
            Subset(train_ds, list(range(n_tr_eval))),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
            drop_last=False,
        )

    if args.probe_ckpt:
        probe = QwenAudioProbe.from_checkpoint(
            args.probe_ckpt,
            device=device,
            llm_dtype=amp_dtype,
        )
        print(f"[ASR Probe] Loaded probe checkpoint from {args.probe_ckpt}", flush=True)
    else:
        probe_cfg = ProbeConfig(
            qwen_model=args.qwen_model,
            latent_dim=wm_cfg.latent_dim,
            frame_group=wm_cfg.frame_group,
            latent_mode=args.latent_mode,
            proj_hidden=args.proj_hidden,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        probe = QwenAudioProbe(probe_cfg=probe_cfg, llm_dtype=amp_dtype).to(device)

    n_trainable = sum(p.numel() for p in probe.trainable_parameters())
    n_total = sum(p.numel() for p in probe.parameters())
    print(
        f"[ASR Probe] Qwen={probe.probe_cfg.qwen_model} | latent_mode={probe.probe_cfg.latent_mode} "
        f"| trainable={n_trainable / 1e6:.2f}M / {n_total / 1e6:.2f}M",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = None
    if wandb is not None and args.wandb_mode != "disabled" and args.wandb_project:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or None,
            config=vars(args),
            mode=args.wandb_mode,
        )

    if not args.eval_only:
        proj_params = list(probe.projector.parameters())
        lora_params = [p for p in probe.llm.parameters() if p.requires_grad]
        param_groups = [{"params": proj_params, "lr": args.proj_lr}]
        if lora_params:
            param_groups.append({"params": lora_params, "lr": args.lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

        grad_accum = max(1, args.grad_accum_steps)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
        proj_warmup = max(0, args.proj_warmup_steps) if lora_params else 0

        lora_frozen = False
        if proj_warmup > 0 and lora_params:
            for p in lora_params:
                p.requires_grad_(False)
            lora_frozen = True
            print(
                f"[ASR Probe] Stage-1 projector warmup: freezing Qwen LoRA for first {proj_warmup} steps "
                f"(total planned steps={total_steps})",
                flush=True,
            )

        def _cosine_lr_scale(curr_step: int, start_step: int, warmup: int) -> float:
            rel = curr_step - start_step
            if rel < 0:
                return 0.0
            eff_warmup = min(max(1, warmup), max(1, (total_steps - start_step) // 2))
            if rel < eff_warmup:
                return float(rel + 1) / float(eff_warmup)
            denom = max(1, total_steps - start_step - eff_warmup)
            prog = min(max(float(rel - eff_warmup) / float(denom), 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        def _run_eval(curr_step: int, tag_suffix: str) -> Dict[str, float]:
            val_metrics, examples = evaluate_asr_probe(
                encoder=encoder,
                probe=probe,
                val_loader=val_loader,
                device=device,
                max_samples=args.eval_max_samples,
                max_new_tokens=args.max_new_tokens,
                split_name="val",
            )
            all_metrics = dict(val_metrics)
            train_examples: List[Dict[str, str]] = []
            if train_eval_loader is not None:
                tr_metrics, train_examples = evaluate_asr_probe(
                    encoder=encoder,
                    probe=probe,
                    val_loader=train_eval_loader,
                    device=device,
                    max_samples=args.eval_train_samples,
                    max_new_tokens=args.max_new_tokens,
                    print_examples=2,
                    split_name="train",
                )
                all_metrics.update(tr_metrics)
            if wandb_run is not None:
                wandb_run.log(all_metrics, step=curr_step)
            with open(out_dir / f"val_examples_{tag_suffix}.json", "w", encoding="utf-8") as ef:
                json.dump(
                    {"metrics": all_metrics, "val_examples": examples, "train_examples": train_examples},
                    ef,
                    indent=2,
                )
            return all_metrics

        step = 0
        best_wer = float("inf")
        stop = False
        for epoch in range(args.epochs):
            probe.train()
            encoder.eval()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            micro = 0
            pbar = tqdm(train_loader, desc=f"ASR Probe Epoch {epoch + 1}/{args.epochs}", dynamic_ncols=True)
            num_batches = len(train_loader)
            for batch_idx, (wavs, wav_lengths, texts) in enumerate(pbar):
                if lora_frozen and step >= proj_warmup:
                    for p in lora_params:
                        p.requires_grad_(True)
                    lora_frozen = False
                    tqdm.write(f"[ASR Probe] Step {step}: projector warmup complete — unfreezing Qwen LoRA")

                wavs = wavs.to(device, non_blocking=True)
                wav_lengths = wav_lengths.to(device, non_blocking=True)
                with torch.no_grad():
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
                        u = encoder(wavs)
                tok_lens = probe.wav_lengths_to_token_counts(
                    wav_lengths,
                    frame_stride=encoder.frame_stride,
                    subframe_stride=encoder.subframe_stride,
                )
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
                    loss = probe(u.detach(), texts, token_lengths=tok_lens)
                is_last_in_epoch = batch_idx == num_batches - 1
                group_start = (batch_idx // grad_accum) * grad_accum
                curr_accum = min(grad_accum, num_batches - group_start)
                (loss / float(curr_accum)).backward()
                accum_loss += float(loss.item()) / float(curr_accum)
                micro += 1

                if micro == grad_accum or is_last_in_epoch:
                    proj_scale = _cosine_lr_scale(step, start_step=0, warmup=args.warmup_steps)
                    proj_lr_curr = args.proj_lr * proj_scale
                    optimizer.param_groups[0]["lr"] = proj_lr_curr
                    lora_lr_curr = 0.0
                    if len(optimizer.param_groups) > 1:
                        if lora_frozen:
                            optimizer.param_groups[1]["lr"] = 0.0
                        else:
                            lora_scale = _cosine_lr_scale(step, start_step=proj_warmup, warmup=args.warmup_steps)
                            lora_lr_curr = args.lr * lora_scale
                            optimizer.param_groups[1]["lr"] = lora_lr_curr
                    torch.nn.utils.clip_grad_norm_(probe.trainable_parameters(), args.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

                    if step % args.log_every == 0 or step == 1:
                        stage = "proj" if lora_frozen else "full"
                        pbar.set_postfix(
                            step=step,
                            stage=stage,
                            loss=f"{accum_loss:.3f}",
                            plr=f"{proj_lr_curr:.2e}",
                            llr=f"{lora_lr_curr:.2e}",
                        )
                        if wandb_run is not None:
                            wandb_run.log(
                                {
                                    "asr_probe/train_loss": accum_loss,
                                    "asr_probe/proj_lr": proj_lr_curr,
                                    "asr_probe/lora_lr": lora_lr_curr,
                                },
                                step=step,
                            )
                    accum_loss = 0.0
                    micro = 0

                    if args.eval_every > 0 and step % args.eval_every == 0:
                        val_metrics = _run_eval(step, f"step_{step:07d}")
                        meta = {
                            "step": step,
                            "epoch": epoch,
                            "wer": val_metrics["asr_probe/wer"],
                            "cer": val_metrics["asr_probe/cer"],
                            "world_model_ckpt": str(args.world_model_ckpt),
                        }
                        probe.save_checkpoint(out_dir / "latest.pt", extra_meta=meta)
                        if val_metrics["asr_probe/wer"] < best_wer:
                            best_wer = val_metrics["asr_probe/wer"]
                            probe.save_checkpoint(out_dir / "best.pt", extra_meta=meta)
                        probe.train()

                    if args.max_steps > 0 and step >= args.max_steps:
                        stop = True
                        break
            pbar.close()
            if stop:
                break

        # Final eval + save
        val_metrics = _run_eval(step, "final")
        meta = {
            "step": step,
            "wer": val_metrics["asr_probe/wer"],
            "cer": val_metrics["asr_probe/cer"],
            "world_model_ckpt": str(args.world_model_ckpt),
        }
        probe.save_checkpoint(out_dir / "latest.pt", extra_meta=meta)
        if val_metrics["asr_probe/wer"] < best_wer:
            best_wer = val_metrics["asr_probe/wer"]
            probe.save_checkpoint(out_dir / "best.pt", extra_meta=meta)
    else:
        val_metrics, examples = evaluate_asr_probe(
            encoder=encoder,
            probe=probe,
            val_loader=val_loader,
            device=device,
            max_samples=args.eval_max_samples,
            max_new_tokens=args.max_new_tokens,
            split_name="val",
        )
        all_metrics = dict(val_metrics)
        train_examples = []
        if train_eval_loader is not None:
            tr_metrics, train_examples = evaluate_asr_probe(
                encoder=encoder,
                probe=probe,
                val_loader=train_eval_loader,
                device=device,
                max_samples=args.eval_train_samples,
                max_new_tokens=args.max_new_tokens,
                print_examples=2,
                split_name="train",
            )
            all_metrics.update(tr_metrics)
        with open(out_dir / "val_examples_eval.json", "w", encoding="utf-8") as ef:
            json.dump(
                {"metrics": all_metrics, "val_examples": examples, "train_examples": train_examples},
                ef,
                indent=2,
            )

    if args.eval_planning:
        from planning import run_planning_eval

        wm_cfg.dataset = dataset
        wm_cfg.data_root = data_root
        wm_cfg.subset = subset
        wm_cfg.hifitts2_subset = hifitts2_subset
        wm_cfg.target_hours = target_hours
        wm_cfg.download = False
        _, _, plan_val_ds = create_dataloaders(wm_cfg, rank=0, world_size=1)
        fixed_val_wavs = get_fixed_val_batch(plan_val_ds, wm_cfg.plan_num_samples)
        plan_metrics = run_planning_eval(
            model=model,
            val_wavs=fixed_val_wavs,
            cfg=wm_cfg,
            step=0,
            device=device,
            wandb_run=wandb_run,
            save_dir=out_dir,
            asr_probe=probe,
        )
        print(f"[Planning-to-Text Eval] Metrics: {plan_metrics}", flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
