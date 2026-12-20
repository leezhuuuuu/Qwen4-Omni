"""Native Streaming Qwen3-Omni AuT Frontend & AuT-to-Qwen4 Projector.

Loads the standalone extracted ``qwen3_omni_aut_encoder.safetensors`` (647.9M params,
32 layers, 12.5 Hz native dynamic window, ``output_dim=2048``) directly into
``transformers``'s ``Qwen3OmniMoeAudioEncoder`` with ``strict=True`` verification.

Pairs AuT with ``AuTToQwen4Projector``:
  - Input RMSNorm + 2-layer GELU Residual MLP (2048 -> 4096 -> 2048)
  - Output RMSNorm * exp(log_scale) calibrated to Qwen4's ViT embedding RMS
  - Built-in 260K-param ``acoustic_gate`` for weight-level zero-VAD speech/silence gating
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class AuTToQwen4Projector(nn.Module):
    """Maps Qwen3-Omni AuT 12.5 Hz features (2048-d) into Qwen4-35B's 2048-d embedding space."""

    def __init__(
        self,
        in_dim: int = 2048,
        out_dim: int = 2048,
        hidden_dim: int = 4096,
        init_rms_scale: float = 0.14,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

        self.in_norm = RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        self.res_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.out_norm = RMSNorm(out_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_rms_scale, 1e-3)), dtype=torch.float32))

        self.acoustic_gate = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.zeros_(self.fc2.bias)

    def acoustic_gate_logits(self, aut_feats: torch.Tensor) -> torch.Tensor:
        """Return per-frame speech logits of shape ``(..., T)``."""
        h = self.in_norm(aut_feats.float())
        return self.acoustic_gate(h).squeeze(-1)

    def forward(
        self,
        aut_feats: torch.Tensor,
        *,
        apply_energy_gate: bool = False,
        gate_floor: float = 0.02,
    ) -> torch.Tensor:
        x_in = aut_feats.float()
        xn = self.in_norm(x_in)
        delta = self.fc2(self.drop(self.act(self.fc1(xn))))
        h = self.res_alpha * self.res_proj(xn) + delta
        h = self.out_norm(h) * torch.exp(self.log_scale.clamp(-5.0, 2.0))
        if apply_energy_gate:
            prob = torch.sigmoid(self.acoustic_gate(xn))
            gate = gate_floor + (1.0 - gate_floor) * prob
            h = h * gate
        return h.to(aut_feats.dtype)

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "hidden_dim": self.hidden_dim,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "learned_rms_scale": float(torch.exp(self.log_scale.detach().float()).item()),
        }
        if extra_meta:
            payload.update(extra_meta)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple["AuTToQwen4Projector", dict[str, Any]]:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        mod = cls(
            in_dim=int(ck.get("in_dim", 2048)),
            out_dim=int(ck.get("out_dim", 2048)),
            hidden_dim=int(ck.get("hidden_dim", 4096)),
        )
        mod.load_state_dict(ck["state_dict"], strict=True)
        mod = mod.to(device=device, dtype=dtype)
        meta = {k: v for k, v in ck.items() if k != "state_dict"}
        return mod, meta


def _aut_output_lengths(feature_lens: torch.Tensor, n_window: int = 50) -> torch.Tensor:
    """Exact Qwen3-Omni AuT 8x conv output length formula (chunk = 2 * n_window = 100 mel frames)."""
    fl = feature_lens.long()
    chunk = int(2 * n_window)

    def _conv3(x: torch.Tensor) -> torch.Tensor:
        x = (x - 1) // 2 + 1
        x = (x - 1) // 2 + 1
        x = (x - 1) // 2 + 1
        return x

    per_chunk = _conv3(torch.tensor(chunk, device=fl.device, dtype=torch.long))
    n_chunk = fl // chunk
    rem = fl % chunk
    rem_out = torch.where(rem > 0, _conv3(rem.clamp(min=1)), torch.zeros_like(rem))
    return n_chunk * per_chunk + rem_out


class Qwen3OmniAuTFrontend:
    """Standalone wrapper around Qwen3-Omni's native 12.5 Hz AuT audio encoder."""

    def __init__(
        self,
        components_dir: str | Path = "./weights/qwen3_omni_components",
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        enable_causal_agc: bool = False,
    ) -> None:
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        self.components_dir = Path(components_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.enable_causal_agc = enable_causal_agc

        cfg_dir = self.components_dir / "tokenizer_and_configs"
        full_cfg = Qwen3OmniMoeConfig.from_json_file(str(cfg_dir / "config.json"))
        self.audio_cfg = full_cfg.thinker_config.audio_config
        self.n_window = int(getattr(self.audio_cfg, "n_window", 50))

        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=128,
            sampling_rate=16000,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
            padding_value=0.0,
            return_attention_mask=True,
        )

        self.encoder = Qwen3OmniMoeAudioEncoder(self.audio_cfg).to(dtype=dtype)
        sd = load_file(str(self.components_dir / "qwen3_omni_aut_encoder.safetensors"))
        self.encoder.load_state_dict(sd, strict=True)
        self.encoder = self.encoder.to(device=self.device, dtype=dtype).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def _preprocess_pcm_16k(self, pcm_16k: np.ndarray) -> np.ndarray:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size < 400:
            arr = np.pad(arr, (0, 400 - arr.size))
        if self.enable_causal_agc:
            from qwen4_omni.agc_utils import CausalSoftKneeAGC

            arr = CausalSoftKneeAGC(sr=16000).process_chunk(arr)
        return arr

    def extract_mel_16k(self, pcm_16k: np.ndarray) -> torch.Tensor:
        """Compute exact unpadded 128-bin log-mel spectrogram of shape ``(128, T_mel)``."""
        arr = self._preprocess_pcm_16k(pcm_16k)
        chunk_len = max(30, int(math.ceil(arr.size / 16000.0)))
        fe = self.feature_extractor(
            [arr],
            sampling_rate=16000,
            padding=False,
            truncation=False,
            chunk_length=chunk_len,
            return_attention_mask=True,
            return_tensors="np",
        )
        mel = fe["input_features"][0]
        attn = fe.get("attention_mask")
        if attn is not None:
            valid = max(1, int(np.asarray(attn[0]).sum()))
            mel = mel[:, :valid]
        return torch.from_numpy(np.ascontiguousarray(mel))

    @torch.inference_mode()
    def encode_waveform_16k(self, pcm_16k: np.ndarray) -> torch.Tensor:
        """Encode a single 16 kHz float32 waveform into AuT features of shape ``(T_12_5Hz, 2048)``."""
        mel = self.extract_mel_16k(pcm_16k).to(device=self.device, dtype=self.dtype)
        flens = torch.tensor([mel.shape[1]], device=self.device, dtype=torch.long)
        out = self.encoder(input_features=mel, feature_lens=flens)
        return out.last_hidden_state

    @torch.inference_mode()
    def encode_batch_16k(self, waveforms_16k: list[np.ndarray]) -> list[torch.Tensor]:
        """Batched variable-length AuT encoding without padding waste across clips."""
        if not waveforms_16k:
            return []
        mels = [self.extract_mel_16k(w) for w in waveforms_16k]
        lens = [m.shape[1] for m in mels]
        mel_cat = torch.cat(mels, dim=1).to(device=self.device, dtype=self.dtype)
        flens = torch.tensor(lens, device=self.device, dtype=torch.long)
        out = self.encoder(input_features=mel_cat, feature_lens=flens)
        hs = out.last_hidden_state
        out_lens = _aut_output_lengths(flens, n_window=self.n_window).tolist()
        if sum(out_lens) != hs.shape[0]:
            return [self.encode_waveform_16k(w) for w in waveforms_16k]
        return list(torch.split(hs, out_lens, dim=0))

    def encode_batch_with_grad(self, waveforms_16k: list[np.ndarray]) -> list[torch.Tensor]:
        """Differentiable batched encoding when fine-tuning AuT layers."""
        if not waveforms_16k:
            return []
        mels = [self.extract_mel_16k(w) for w in waveforms_16k]
        lens = [m.shape[1] for m in mels]
        mel_cat = torch.cat(mels, dim=1).to(device=self.device, dtype=self.dtype)
        flens = torch.tensor(lens, device=self.device, dtype=torch.long)
        out = self.encoder(input_features=mel_cat, feature_lens=flens)
        hs = out.last_hidden_state
        out_lens = _aut_output_lengths(flens, n_window=self.n_window).tolist()
        if sum(out_lens) != hs.shape[0]:
            res = []
            for m in mels:
                mc = m.to(device=self.device, dtype=self.dtype)
                res.append(
                    self.encoder(
                        input_features=mc,
                        feature_lens=torch.tensor([mc.shape[1]], device=self.device),
                    ).last_hidden_state
                )
            return res
        return list(torch.split(hs, out_lens, dim=0))
