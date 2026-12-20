"""Audio special token registration, embedding injection, and waveform resampling utilities."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

AUDIO_START_TOKEN = "<|audio_start|>"
AUDIO_PAD_TOKEN = "<|audio_pad|>"
AUDIO_END_TOKEN = "<|audio_end|>"
AUDIO_SPECIAL_TOKENS: tuple[str, ...] = (
    AUDIO_START_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_END_TOKEN,
)
QWEN4_LLM_HIDDEN_SIZE: int = 2048


def resample_waveform(
    pcm: np.ndarray | torch.Tensor,
    src_sr: int,
    dst_sr: int = 24000,
) -> torch.Tensor:
    """Resample 1D/2D/3D mono PCM waveform from ``src_sr`` to ``dst_sr`` as ``[B, 1, N]``."""
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got src_sr={src_sr}, dst_sr={dst_sr}")

    if isinstance(pcm, np.ndarray):
        wav = torch.from_numpy(np.asarray(pcm, dtype=np.float32))
    elif isinstance(pcm, torch.Tensor):
        wav = pcm.to(dtype=torch.float32)
    else:
        wav = torch.tensor(pcm, dtype=torch.float32)

    if wav.ndim == 1:
        wav = wav.unsqueeze(0).unsqueeze(0)
    elif wav.ndim == 2:
        wav = wav.unsqueeze(1)
    elif wav.ndim == 3:
        if wav.shape[1] != 1:
            wav = wav.mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"Expected 1D/2D/3D PCM tensor, got shape {tuple(wav.shape)}")

    if src_sr == dst_sr or wav.shape[-1] == 0:
        return wav.clamp(-1.0, 1.0)

    if not wav.is_cuda:
        try:
            from scipy.signal import resample_poly  # type: ignore

            g = math.gcd(int(src_sr), int(dst_sr))
            up = int(dst_sr) // g
            down = int(src_sr) // g
            arr = wav.squeeze(1).cpu().numpy()
            resampled = np.stack(
                [resample_poly(row, up, down).astype(np.float32) for row in arr],
                axis=0,
            )
            return torch.from_numpy(resampled).unsqueeze(1).clamp(-1.0, 1.0)
        except Exception:
            pass

    target_len = max(1, int(round(wav.shape[-1] * float(dst_sr) / float(src_sr))))
    out = F.interpolate(wav, size=target_len, mode="linear", align_corners=False)
    return out.clamp(-1.0, 1.0)


def register_audio_special_tokens(tokenizer: Any, model: Any | None = None) -> dict[str, int]:
    """Register ``<|audio_start|>``, ``<|audio_pad|>``, ``<|audio_end|>`` on ``tokenizer`` (and resize model embeddings)."""
    existing = set(tokenizer.get_vocab().keys())
    to_add = [tok for tok in AUDIO_SPECIAL_TOKENS if tok not in existing]
    if to_add:
        current_extra = list(getattr(tokenizer, "additional_special_tokens", []) or [])
        tokenizer.add_special_tokens({"additional_special_tokens": current_extra + to_add})
        if model is not None:
            model.resize_token_embeddings(len(tokenizer))
    return {tok: int(tokenizer.convert_tokens_to_ids(tok)) for tok in AUDIO_SPECIAL_TOKENS}


def inject_audio_embeds(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    audio_embeds: torch.Tensor | Sequence[torch.Tensor | None],
    audio_pad_token_id: int,
) -> torch.Tensor:
    """Replace ``<|audio_pad|>`` positions in ``inputs_embeds`` with continuous audio embeddings."""
    out = inputs_embeds.clone()
    bsz = input_ids.shape[0]

    if isinstance(audio_embeds, torch.Tensor):
        if audio_embeds.ndim == 2:
            audio_seq_list: list[torch.Tensor | None] = [audio_embeds for _ in range(bsz)]
        elif audio_embeds.ndim == 3:
            audio_seq_list = [audio_embeds[b] for b in range(bsz)]
        else:
            raise ValueError(f"Expected 2D/3D audio_embeds tensor, got {tuple(audio_embeds.shape)}")
    else:
        audio_seq_list = list(audio_embeds)

    if len(audio_seq_list) != bsz:
        raise ValueError(f"Batch size mismatch: input_ids B={bsz} vs audio_embeds len={len(audio_seq_list)}")

    for b in range(bsz):
        mask = input_ids[b] == audio_pad_token_id
        n_pad = int(mask.sum().item())
        if n_pad == 0:
            continue
        aud = audio_seq_list[b]
        if aud is None:
            raise ValueError(f"Batch item {b} has {n_pad} <|audio_pad|> tokens but audio_embeds[{b}] is None")
        aud = aud.to(device=out.device, dtype=out.dtype)
        if aud.shape[0] != n_pad:
            raise ValueError(
                f"Audio token count mismatch at batch {b}: prompt has {n_pad} <|audio_pad|> tokens, "
                f"got audio_embeds with {aud.shape[0]} frames"
            )
        out[b, mask] = aud

    return out
