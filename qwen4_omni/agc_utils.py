"""Strictly causal soft-knee AGC and 16 kHz resampling helpers."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _to_mono_2d_tensor(pcm: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(pcm, np.ndarray):
        t = torch.from_numpy(np.asarray(pcm, dtype=np.float32))
    else:
        t = pcm.detach().float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim == 3:
        t = t.mean(dim=1)
    elif t.ndim == 2 and t.shape[0] > 1 and t.shape[1] <= 2:
        t = t.mean(dim=1, keepdim=True).transpose(0, 1)
    return t.contiguous()


def _make_causal_lowpass_kernel(num_taps: int = 25, cutoff_ratio: float = 0.31) -> torch.Tensor:
    """Strictly causal windowed-sinc lowpass FIR kernel (normalized DC gain = 1.0)."""
    n = torch.arange(num_taps, dtype=torch.float32)
    center = (num_taps - 1) / 2.0
    x = n - center
    h = torch.where(
        x.abs() < 1e-8,
        torch.full_like(x, 2.0 * cutoff_ratio),
        torch.sin(2.0 * math.pi * cutoff_ratio * x) / (math.pi * x),
    )
    window = torch.hann_window(num_taps, periodic=False, dtype=torch.float32)
    h = h * window
    h = h / h.sum().clamp_min(1e-8)
    return h.flip(0).view(1, 1, num_taps)


_CAUSAL_LP_24_TO_16: torch.Tensor = _make_causal_lowpass_kernel(num_taps=25, cutoff_ratio=0.31)


def causal_resample_to_16k(pcm: np.ndarray | torch.Tensor, src_sr: int = 24000) -> torch.Tensor:
    """Strictly causal resampling to 16 kHz ``[B, 1, N_16k]`` with zero future sample leakage.

    For 24 kHz -> 16 kHz (exact rational 2/3):
      1. Zero-stuff 2x to 48 kHz (scaled by 2.0 to preserve DC energy).
      2. Apply left-only padded 25-tap windowed-sinc anti-aliasing FIR filter.
      3. Decimate by 3 (``[::3]``).
    For other sample rates, resamples block-wise on independent 80 ms chunks.
    """
    if src_sr <= 0:
        raise ValueError(f"src_sr must be positive, got {src_sr}")
    wav = _to_mono_2d_tensor(pcm)
    if wav.shape[-1] == 0:
        return wav.new_zeros((wav.shape[0], 1, 0))
    if src_sr == 16000:
        return wav.unsqueeze(1)
    if src_sr == 24000:
        bsz, n = wav.shape
        up = torch.zeros((bsz, 1, n * 2), device=wav.device, dtype=torch.float32)
        up[:, 0, 0::2] = wav * 2.0
        kernel = _CAUSAL_LP_24_TO_16.to(device=wav.device, dtype=torch.float32)
        padded = F.pad(up, (kernel.shape[-1] - 1, 0))
        filtered = F.conv1d(padded, kernel, stride=1, padding=0)
        return filtered[:, :, ::3].contiguous()

    blk_src = max(1, int(round(src_sr * 0.08)))
    blk_dst = 1280
    n = wav.shape[-1]
    n_blks = max(1, math.ceil(n / blk_src))
    pad_n = n_blks * blk_src - n
    if pad_n > 0:
        wav = F.pad(wav, (0, pad_n))
    blocks = wav.reshape(wav.shape[0] * n_blks, 1, blk_src)
    res_blocks = F.interpolate(blocks, size=blk_dst, mode="linear", align_corners=False)
    return res_blocks.reshape(wav.shape[0], 1, n_blks * blk_dst).contiguous()


def resample_to_16k(pcm: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample 1D/2D audio array to 16 kHz mono float32 (uses scipy if available, else torch)."""
    if orig_sr <= 0:
        raise ValueError(f"orig_sr must be positive, got {orig_sr}")
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    else:
        arr = arr.reshape(-1)
    if arr.size == 0 or int(orig_sr) == 16000:
        return np.ascontiguousarray(arr, dtype=np.float32)

    try:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(orig_sr), 16000)
        up = 16000 // g
        down = int(orig_sr) // g
        out = resample_poly(arr, up, down).astype(np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        t = torch.from_numpy(arr).view(1, 1, -1)
        target_len = max(1, int(round(arr.size * 16000.0 / float(orig_sr))))
        out_t = F.interpolate(t, size=target_len, mode="linear", align_corners=False)
        return np.ascontiguousarray(out_t.view(-1).numpy(), dtype=np.float32)


class CausalSoftKneeAGC:
    """Strictly causal soft-knee RMS AGC with transient spike capping (zero future leakage).

    Tracks a 20 ms causal exponential RMS envelope with instantaneous soft-knee gating
    so low-level room floor stays unamplified while quiet microphone speech lifts smoothly
    toward ``target_dbfs``.
    """

    def __init__(
        self,
        *,
        sr: int = 16000,
        target_dbfs: float = -20.0,
        max_gain_db: float = 16.0,
        knee_dbfs: float = -46.0,
        knee_temp: float = 2.5,
        frame_ms: int = 20,
        attack_ms: float = 20.0,
        release_ms: float = 80.0,
        spike_cap: float = 0.35,
    ) -> None:
        self.sr = int(sr)
        self.target_dbfs = float(target_dbfs)
        self.max_gain_db = float(max_gain_db)
        self.knee_dbfs = float(knee_dbfs)
        self.knee_temp = float(knee_temp)
        self.spike_cap = float(spike_cap)
        self.hop = max(1, int(round(self.sr * frame_ms / 1000.0)))
        self.a_att = 1.0 - math.exp(-frame_ms / max(1.0, float(attack_ms)))
        self.a_rel = 1.0 - math.exp(-frame_ms / max(1.0, float(release_ms)))
        self.reset()

    def reset(self) -> None:
        self._env_p: float = 1e-10
        self._prev_gain: float = 1.0

    def process_chunk(self, wav_16k: np.ndarray) -> np.ndarray:
        """Process 16 kHz mono PCM strictly causally with chunk-vs-utterance parity."""
        x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x.copy()
        out = np.empty_like(x)
        n_frames = (x.size + self.hop - 1) // self.hop
        cap = self.spike_cap
        for fi in range(n_frames):
            s0 = fi * self.hop
            s1 = min(x.size, s0 + self.hop)
            blk = x[s0:s1]
            blk_cap = np.clip(blk, -cap, cap)
            p = float(np.mean(blk_cap * blk_cap)) + 1e-12
            inst_db = 10.0 * math.log10(max(p, 1e-12))
            alpha = self.a_att if p > self._env_p else self.a_rel
            self._env_p = (1.0 - alpha) * self._env_p + alpha * p
            env_db = 10.0 * math.log10(max(self._env_p, 1e-12))
            z = max(-30.0, min(30.0, (inst_db - self.knee_dbfs) / self.knee_temp))
            speech_w = 1.0 / (1.0 + math.exp(-z))
            needed_db = max(0.0, min(self.max_gain_db, self.target_dbfs - env_db))
            gain = 10.0 ** ((speech_w * needed_db) / 20.0)
            ramp = np.linspace(self._prev_gain, gain, s1 - s0, dtype=np.float32)
            self._prev_gain = gain
            out[s0:s1] = 0.95 * np.tanh((blk * ramp) / 0.95)
        return out
