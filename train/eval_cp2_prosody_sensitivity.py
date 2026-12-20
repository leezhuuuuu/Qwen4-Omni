#!/usr/bin/env python3
"""CP2 Contrastive Emotion Prosody Responsiveness Gate & 3-Way Stage Comparison.

Evaluates whether ``Qwen4ToTalkerHiddenBridge`` (``Stage 2B``) responds causally to
contrasting user vocal emotion and prosody rather than collapsing to a constant vector:

  - Evaluates **6 acoustic minimal pairs** (spanning ``Ethan``, ``Chelsie``, ``Aiden`` across
    Mandarin, English, and CN-EN code-switching; strictly disjoint from ``HELD_OUT_UI_TARGETS``).
  - For each pair, synthesizes the **EXACT SAME ``assistant_text``**, **EXACT SAME ``speaker``**,
    and **EXACT SAME PRNG seed** conditioned on TWO contrasting user vocal hidden states
    ``h_q4_L20_a`` vs ``h_q4_L20_b``.
  - Verifies that ``Qwen4ToTalkerHiddenBridge`` (``Stage 2B``):
      1. Produces genuinely distinct bridged representations (``bridge_cosine_distance > 1e-3``).
      2. Causally modulates output waveform prosody (``mean_abs_f0_shift_hz``,
         ``mean_abs_duration_ratio_shift``, ``mean_abs_rms_shift_db``) relative to uniform
         text-only ``stage2a`` (which yields ``0.0`` shift under identical seed & text).
      3. Preserves ``0`` gibberish and ``100%`` acoustic quality pass (``analyze_waveform_quality``).
  - Compares all 3 CP2 variants side-by-side in ``cp2_three_way_summary.json``:
      ``stage2a`` vs ``stage2b_iter1_self_codec`` vs ``stage2b_hidden_bridge``.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
import wave
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.eval_cp2_omni import (
    CP1Qwen4EvaluatorBridge,
    WhisperBackTranscriber,
    _compute_item_asr_scores,
    _ensure_bridge_float32,
    _resample_to_16k,
    analyze_waveform_quality,
)
from train.eval_vault import (
    HELD_OUT_UI_TARGETS,
    normalize_text,
    summarize_asr_predictions,
    tokenize_mixed_zh_en,
)

DEFAULT_CP1_ITER2_DIR = "./checkpoints/cp1_aut_qwen4_iter2/best"
FALLBACK_CP1_DIR = "./checkpoints/cp1_aut_qwen4/best"

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _read_wav_mono_16k(path: Path) -> np.ndarray:
    """Read wav file as float32 mono resampled to 16kHz (uses soundfile with stdlib wave fallback)."""
    try:
        import soundfile as sf

        pcm, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    return _resample_to_16k(pcm.astype(np.float32), int(sr))


def _write_wav_pcm16(path: Path, wav: np.ndarray, sample_rate: int = 24000) -> None:
    """Save float32 waveform as 16-bit PCM WAV (uses soundfile with stdlib wave fallback)."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(path), arr, int(sample_rate), subtype="PCM_16")
    except Exception:
        pcm16 = np.clip(np.nan_to_num(arr, nan=0.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())


def _infer_lang_hint(text: str) -> str | None:
    has_cjk = bool(_CJK_CHAR_RE.search(text or ""))
    en_words = _ASCII_WORD_RE.findall(text or "")
    if has_cjk and len(en_words) >= 2:
        return None
    if has_cjk:
        return "zh"
    if len(en_words) >= 1:
        return "en"
    return None


def _yin_f0_numpy(
    arr: np.ndarray,
    *,
    sample_rate: int,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
    threshold: float = 0.15,
    max_aperiodicity: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy YIN F0 estimator (CMNDF + parabolic interpolation fallback)."""
    n_samp = int(arr.size)
    if n_samp < frame_length:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    tau_min = max(2, int(math.floor(sample_rate / float(fmax))))
    tau_max = min(frame_length // 2, int(math.ceil(sample_rate / float(fmin))))
    if tau_max <= tau_min:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    n_frames = 1 + (n_samp - frame_length) // hop_length
    starts = np.arange(n_frames, dtype=np.int64) * hop_length
    idx = starts[:, None] + np.arange(frame_length, dtype=np.int64)[None, :]
    frames = arr[idx].astype(np.float64)
    frames = frames - frames.mean(axis=1, keepdims=True)

    win = frame_length - tau_max
    n_fft = 1
    while n_fft < 2 * frame_length:
        n_fft <<= 1

    x0 = frames[:, :win]
    f_all = np.fft.rfft(frames, n=n_fft, axis=1)
    f_x0 = np.fft.rfft(x0, n=n_fft, axis=1)
    acf = np.fft.irfft(f_all * np.conj(f_x0), n=n_fft, axis=1)[:, : tau_max + 1]

    sq_csum = np.concatenate(
        [np.zeros((n_frames, 1), dtype=np.float64), np.cumsum(frames * frames, axis=1)],
        axis=1,
    )
    e0 = sq_csum[:, win : win + 1]
    taus = np.arange(tau_max + 1, dtype=np.int64)
    e_tau = sq_csum[:, taus + win] - sq_csum[:, taus]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * acf)

    cmndf = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    denom = np.maximum(running, 1e-12)
    cmndf[:, 1:] = diff[:, 1:] * np.arange(1, tau_max + 1, dtype=np.float64)[None, :] / denom

    f0_out = np.full(n_frames, np.nan, dtype=np.float32)
    aper_out = np.ones(n_frames, dtype=np.float32)

    for fi in range(n_frames):
        seg = cmndf[fi, tau_min : tau_max + 1]
        if seg.size == 0:
            continue
        below = np.flatnonzero(seg < threshold)
        if below.size > 0:
            k = int(below[0])
            while k + 1 < seg.size and seg[k + 1] <= seg[k]:
                k += 1
            tau = tau_min + k
            val = float(seg[k])
        else:
            k = int(np.argmin(seg))
            tau = tau_min + k
            val = float(seg[k])
        aper_out[fi] = val
        if val > max_aperiodicity:
            continue
        if tau_min < tau < tau_max:
            y_m = cmndf[fi, tau - 1]
            y_0 = cmndf[fi, tau]
            y_p = cmndf[fi, tau + 1]
            denom_p = y_m - 2.0 * y_0 + y_p
            if abs(denom_p) > 1e-12:
                delta = 0.5 * (y_m - y_p) / denom_p
                tau_ref = float(tau) + float(np.clip(delta, -0.5, 0.5))
            else:
                tau_ref = float(tau)
        else:
            tau_ref = float(tau)
        if tau_ref > 0.0:
            f0_out[fi] = float(sample_rate / tau_ref)
    return f0_out, aper_out


def _estimate_voiced_f0_hz(
    arr: np.ndarray,
    *,
    sample_rate: int,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Estimate voiced-frame F0 in Hz using ``librosa.yin`` (with exact NumPy YIN fallback)."""
    n_frames = int(active_mask.size)
    if n_frames == 0 or arr.size < frame_length:
        return np.zeros(0, dtype=np.float32), "none"

    try:
        import librosa

        f0_raw = librosa.yin(
            arr,
            fmin=float(fmin),
            fmax=float(fmax),
            sr=int(sample_rate),
            frame_length=int(frame_length),
            hop_length=int(hop_length),
            center=False,
        )
        m = min(int(f0_raw.size), n_frames)
        f0 = np.asarray(f0_raw[:m], dtype=np.float32)
        act = active_mask[:m]

        starts = np.arange(m, dtype=np.int64) * hop_length
        voiced_vals: list[float] = []
        lo_bound = float(fmin) * 1.03
        hi_bound = float(fmax) * 0.97
        for fi in range(m):
            if not act[fi]:
                continue
            hz = float(f0[fi])
            if not (math.isfinite(hz) and lo_bound < hz < hi_bound):
                continue
            lag = int(round(sample_rate / hz))
            if lag < 2 or lag >= frame_length - 4:
                continue
            seg = arr[starts[fi] : starts[fi] + frame_length].astype(np.float64)
            seg = seg - seg.mean()
            a = seg[:-lag]
            b = seg[lag:]
            denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)) + 1e-12)
            corr = float(np.dot(a, b)) / denom
            if corr >= 0.35:
                voiced_vals.append(hz)
        return np.asarray(voiced_vals, dtype=np.float32), "librosa.yin"
    except Exception:
        f0_np, _ = _yin_f0_numpy(
            arr,
            sample_rate=sample_rate,
            fmin=fmin,
            fmax=fmax,
            frame_length=frame_length,
            hop_length=hop_length,
        )
        m = min(int(f0_np.size), n_frames)
        f0 = f0_np[:m]
        act = active_mask[:m]
        lo_bound = float(fmin) * 1.03
        hi_bound = float(fmax) * 0.97
        valid = act & np.isfinite(f0) & (f0 > lo_bound) & (f0 < hi_bound)
        return f0[valid].astype(np.float32), "numpy.yin"


def analyze_prosody_metrics(
    wav: np.ndarray,
    *,
    sample_rate: int = 24000,
    ref_text: str = "",
    fmin: float = 65.0,
    fmax: float = 420.0,
) -> dict[str, Any]:
    """Compute prosodic expressiveness metrics: F0 variation, short-time RMS dynamic range (dB), and pacing."""
    arr = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n_samp = int(arr.size)
    sr = max(1, int(sample_rate))
    dur_s = n_samp / float(sr)
    ref_units = len(tokenize_mixed_zh_en(ref_text)) if ref_text else 0

    hop_length = max(1, int(round(0.010 * sr)))
    min_yin_win = int(math.ceil(2.2 * sr / float(fmin)))
    frame_length = 1024 if sr == 24000 else max(512, min_yin_win)

    if n_samp < frame_length:
        return {
            "f0_backend": "none",
            "duration_s": round(dur_s, 3),
            "active_speech_s": 0.0,
            "pause_ratio": 1.0,
            "ref_units": ref_units,
            "speaking_rate_units_per_s": 0.0,
            "units_per_total_s": round(ref_units / max(dur_s, 1e-3), 3) if ref_units > 0 else 0.0,
            "num_frames": 0,
            "voiced_frames": 0,
            "voiced_frame_ratio": 0.0,
            "f0_mean_hz": 0.0,
            "f0_median_hz": 0.0,
            "f0_std_hz": 0.0,
            "f0_iqr_hz": 0.0,
            "f0_range_hz": 0.0,
            "f0_std_semitones": 0.0,
            "f0_range_semitones": 0.0,
            "f0_cv": 0.0,
            "rms_mean_db": -120.0,
            "rms_std_db": 0.0,
            "rms_p10_db": -120.0,
            "rms_p95_db": -120.0,
            "rms_dynamic_range_db": 0.0,
        }

    n_frames = 1 + (n_samp - frame_length) // hop_length
    starts = np.arange(n_frames, dtype=np.int64) * hop_length
    idx = starts[:, None] + np.arange(frame_length, dtype=np.int64)[None, :]
    frames = arr[idx]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))

    peak_db = float(np.percentile(frame_db, 95))
    active_thresh_db = max(-45.0, peak_db - 30.0)
    active_mask = frame_db >= active_thresh_db
    active_frames = int(np.sum(active_mask))
    active_s = active_frames * (hop_length / float(sr))
    pause_ratio = max(0.0, min(1.0, 1.0 - (active_s / max(dur_s, 1e-6))))

    if active_frames >= 2:
        act_db = frame_db[active_mask]
        rms_mean_db = float(np.mean(act_db))
        rms_std_db = float(np.std(act_db))
        rms_p10_db = float(np.percentile(act_db, 10))
        rms_p95_db = float(np.percentile(act_db, 95))
        rms_dr_db = max(0.0, rms_p95_db - rms_p10_db)
    elif active_frames == 1:
        val = float(frame_db[active_mask][0])
        rms_mean_db, rms_std_db, rms_p10_db, rms_p95_db, rms_dr_db = val, 0.0, val, val, 0.0
    else:
        rms_mean_db, rms_std_db, rms_p10_db, rms_p95_db, rms_dr_db = -120.0, 0.0, -120.0, -120.0, 0.0

    voiced_f0, backend = _estimate_voiced_f0_hz(
        arr,
        sample_rate=sr,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
        active_mask=active_mask,
    )
    n_voiced = int(voiced_f0.size)
    if n_voiced >= 2:
        f0_mean = float(np.mean(voiced_f0))
        f0_med = float(np.median(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
        f0_rng = float(np.percentile(voiced_f0, 95) - np.percentile(voiced_f0, 5))
        f0_st = 12.0 * np.log2(np.maximum(voiced_f0, 1e-3) / max(f0_med, 1e-3))
        f0_std_st = float(np.std(f0_st))
        f0_rng_st = float(np.percentile(f0_st, 95) - np.percentile(f0_st, 5))
        f0_cv = f0_std / max(f0_mean, 1e-6)
    elif n_voiced == 1:
        v = float(voiced_f0[0])
        f0_mean, f0_med, f0_std, f0_iqr, f0_rng, f0_std_st, f0_rng_st, f0_cv = v, v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    else:
        f0_mean = f0_med = f0_std = f0_iqr = f0_rng = f0_std_st = f0_rng_st = f0_cv = 0.0

    rate_active = ref_units / max(active_s, 1e-3) if (ref_units > 0 and active_s > 0.0) else 0.0
    rate_total = ref_units / max(dur_s, 1e-3) if (ref_units > 0 and dur_s > 0.0) else 0.0

    return {
        "f0_backend": backend,
        "duration_s": round(dur_s, 3),
        "active_speech_s": round(active_s, 3),
        "pause_ratio": round(pause_ratio, 4),
        "ref_units": ref_units,
        "speaking_rate_units_per_s": round(rate_active, 3),
        "units_per_total_s": round(rate_total, 3),
        "num_frames": n_frames,
        "voiced_frames": n_voiced,
        "voiced_frame_ratio": round(n_voiced / float(max(1, n_frames)), 4),
        "f0_mean_hz": round(f0_mean, 2),
        "f0_median_hz": round(f0_med, 2),
        "f0_std_hz": round(f0_std, 2),
        "f0_iqr_hz": round(f0_iqr, 2),
        "f0_range_hz": round(f0_rng, 2),
        "f0_std_semitones": round(f0_std_st, 3),
        "f0_range_semitones": round(f0_rng_st, 3),
        "f0_cv": round(f0_cv, 4),
        "rms_mean_db": round(rms_mean_db, 2),
        "rms_std_db": round(rms_std_db, 2),
        "rms_p10_db": round(rms_p10_db, 2),
        "rms_p95_db": round(rms_p95_db, 2),
        "rms_dynamic_range_db": round(rms_dr_db, 2),
    }


# =============================================================================
# 6 Acoustic Minimal Pairs (Identical Reply Text & Speaker, Contrasting Vocal Inputs)
# =============================================================================

CONTRASTIVE_PROSODY_MINIMAL_PAIRS: list[dict[str, Any]] = [
    {
        "id": "pair_01_urgent_vs_calm_zh",
        "axis": "urgent_fast_loud_vs_calm_slow_soft",
        "speaker": "Ethan",
        "lang_hint": "zh",
        "assistant_text": "好的，我马上帮你查看最新的运行日志，请稍等一下。",
        "cond_a": {
            "label": "urgent_fast_loud",
            "user_text": "快点快点，线上服务报错了，赶紧帮我看一下日志！",
            "voice": "zh-CN-YunxiNeural",
            "rate": "+30%",
            "pitch": "+12Hz",
            "volume": "+25%",
        },
        "cond_b": {
            "label": "calm_slow_soft",
            "user_text": "不着急，等会儿有空的时候帮我看一下日志就行。",
            "voice": "zh-CN-YunxiNeural",
            "rate": "-22%",
            "pitch": "-8Hz",
            "volume": "-25%",
        },
    },
    {
        "id": "pair_02_excited_vs_tired_zh",
        "axis": "excited_bright_vs_tired_subdued",
        "speaker": "Chelsie",
        "lang_hint": "zh",
        "assistant_text": "太好了，今天的进展很顺利，记得好好休息一下。",
        "cond_a": {
            "label": "excited_bright",
            "user_text": "太棒了！我们的实验结果一次性全部通过了！",
            "voice": "zh-CN-XiaoxiaoNeural",
            "rate": "+22%",
            "pitch": "+15Hz",
            "volume": "+20%",
        },
        "cond_b": {
            "label": "tired_subdued",
            "user_text": "哎，今天忙了一整天，终于把实验跑完了，好累啊。",
            "voice": "zh-CN-XiaoxiaoNeural",
            "rate": "-25%",
            "pitch": "-10Hz",
            "volume": "-25%",
        },
    },
    {
        "id": "pair_03_urgent_vs_gentle_en",
        "axis": "urgent_fast_loud_vs_gentle_slow_soft",
        "speaker": "Aiden",
        "lang_hint": "en",
        "assistant_text": "Got it, I am checking the build logs right away.",
        "cond_a": {
            "label": "urgent_fast_loud",
            "user_text": "Hurry up, the build is failing right before our release deadline!",
            "voice": "en-US-GuyNeural",
            "rate": "+28%",
            "pitch": "+14Hz",
            "volume": "+25%",
        },
        "cond_b": {
            "label": "gentle_slow_soft",
            "user_text": "Whenever you have a quiet moment, could you glance at the build?",
            "voice": "en-US-GuyNeural",
            "rate": "-22%",
            "pitch": "-8Hz",
            "volume": "-25%",
        },
    },
    {
        "id": "pair_04_frustrated_vs_relaxed_zh",
        "axis": "frustrated_tense_vs_cheerful_relaxed",
        "speaker": "Ethan",
        "lang_hint": "zh",
        "assistant_text": "明白，我来帮你检查一下当前的后台进程状态。",
        "cond_a": {
            "label": "frustrated_tense",
            "user_text": "怎么又卡住了，刚才明明已经重启过一次了！",
            "voice": "zh-CN-YunjianNeural",
            "rate": "+24%",
            "pitch": "+10Hz",
            "volume": "+25%",
        },
        "cond_b": {
            "label": "cheerful_relaxed",
            "user_text": "哈哈，刚刚界面有点小延迟，现在看起来顺滑多了。",
            "voice": "zh-CN-YunjianNeural",
            "rate": "-12%",
            "pitch": "-4Hz",
            "volume": "-15%",
        },
    },
    {
        "id": "pair_05_energetic_vs_quiet_bilingual",
        "axis": "energetic_loud_vs_quiet_soft",
        "speaker": "Chelsie",
        "lang_hint": None,
        "assistant_text": "好的，马上为你打开 VS Code 并切换到代码窗口。",
        "cond_a": {
            "label": "energetic_loud",
            "user_text": "帮我打开 VS Code，我们立刻开始写新的 benchmark！",
            "voice": "zh-CN-XiaoyiNeural",
            "rate": "+25%",
            "pitch": "+12Hz",
            "volume": "+25%",
        },
        "cond_b": {
            "label": "quiet_soft",
            "user_text": "小声问一下，现在方便打开 VS Code 看看代码吗？",
            "voice": "zh-CN-XiaoyiNeural",
            "rate": "-24%",
            "pitch": "-10Hz",
            "volume": "-30%",
        },
    },
    {
        "id": "pair_06_anxious_vs_reassured_en",
        "axis": "anxious_fast_vs_calm_reassured",
        "speaker": "Aiden",
        "lang_hint": "en",
        "assistant_text": "Everything is safe, your latest checkpoint is backed up cleanly.",
        "cond_a": {
            "label": "anxious_fast",
            "user_text": "Wait, did we lose all the checkpoint weights during the restart?!",
            "voice": "en-US-AriaNeural",
            "rate": "+26%",
            "pitch": "+15Hz",
            "volume": "+20%",
        },
        "cond_b": {
            "label": "calm_reassured",
            "user_text": "Just confirming that our latest checkpoint weights are safely archived.",
            "voice": "en-US-AriaNeural",
            "rate": "-20%",
            "pitch": "-8Hz",
            "volume": "-20%",
        },
    },
]


def verify_contrastive_pairs_zero_leakage(
    pairs: list[dict[str, Any]] | None = None,
    *,
    held_out_ui_targets: tuple[str, ...] = HELD_OUT_UI_TARGETS,
) -> dict[str, Any]:
    """Verify contrastive prosody pairs do not contain held-out UI eval targets."""
    plist = CONTRASTIVE_PROSODY_MINIMAL_PAIRS if pairs is None else pairs
    overlaps: list[str] = []
    for p in plist:
        combined = " ".join(
            [
                str(p.get("assistant_text", "")),
                str(p.get("cond_a", {}).get("user_text", "")),
                str(p.get("cond_b", {}).get("user_text", "")),
            ]
        )
        norm_c = normalize_text(combined)
        for tgt in held_out_ui_targets:
            if normalize_text(tgt) in norm_c:
                overlaps.append(f"{p['id']}:{tgt}")
    return {"clean": len(overlaps) == 0, "num_pairs": len(plist), "overlaps": overlaps}


def _make_offline_contrastive_pcm_16k(pair_idx: int, *, high_arousal: bool) -> np.ndarray:
    """Synthesize contrasting fast/high/loud vs slow/low/soft 16kHz speech-like signals for offline CPU tests."""
    sr = 16000
    dur_s = 1.35 if high_arousal else 2.25
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    if high_arousal:
        f0 = 225.0 + 8.0 * (pair_idx % 4) + 38.0 * np.sin(2.0 * np.pi * 2.4 * t)
        env = 0.36 * (0.55 + 0.45 * np.sin(2.0 * np.pi * 5.2 * t + pair_idx) ** 2)
    else:
        f0 = 132.0 + 5.0 * (pair_idx % 4) + 10.0 * np.sin(2.0 * np.pi * 0.8 * t)
        env = 0.11 * (0.70 + 0.30 * np.sin(2.0 * np.pi * 2.1 * t + pair_idx) ** 2)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    wav = env * (0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase))
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def _write_wav_16k(path: Path, pcm_16k: np.ndarray) -> None:
    arr = np.clip(np.asarray(pcm_16k, dtype=np.float32).reshape(-1), -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def prepare_contrastive_pair_audio(
    pairs: list[dict[str, Any]] | None = None,
    *,
    cache_dir: Path | None = None,
    real_clips_manifest: Path | None = None,
    offline_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Synthesize or load 16kHz contrasting user audio pairs (``edge_tts``, real clips manifest, or offline fallback)."""
    plist = CONTRASTIVE_PROSODY_MINIMAL_PAIRS if pairs is None else pairs
    real_map: dict[str, dict[str, Any]] = {}
    if real_clips_manifest is not None and real_clips_manifest.is_file():
        for ln in real_clips_manifest.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                real_map[str(row["id"])] = row

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[dict[str, Any]] = []
    for idx, pair in enumerate(plist):
        pid = str(pair["id"])
        rec = dict(pair)
        for cond_key, high_arousal in (("cond_a", True), ("cond_b", False)):
            cond = dict(pair[cond_key])
            pcm: np.ndarray | None = None
            src = "offline_fallback"

            if pid in real_map and f"{cond_key}_wav" in real_map[pid]:
                wpath = Path(real_map[pid][f"{cond_key}_wav"])
                if not wpath.is_absolute() and real_clips_manifest is not None:
                    wpath = real_clips_manifest.parent / wpath
                if wpath.is_file():
                    pcm = _read_wav_mono_16k(wpath)
                    src = "real_clip"

            wav_p = (cache_dir / f"{pid}_{cond_key}.wav") if cache_dir is not None else None
            if pcm is None and wav_p is not None and wav_p.is_file():
                pcm = _read_wav_mono_16k(wav_p)
                src = "cached_wav"

            if pcm is None and not offline_fallback:
                try:
                    import edge_tts  # type: ignore
                    import librosa

                    mp3_p = (cache_dir / f"{pid}_{cond_key}.mp3") if cache_dir is not None else Path(f"/tmp/{pid}_{cond_key}.mp3")
                    comm = edge_tts.Communicate(
                        text=str(cond["user_text"]),
                        voice=str(cond["voice"]),
                        rate=str(cond.get("rate", "+0%")),
                        pitch=str(cond.get("pitch", "+0Hz")),
                        volume=str(cond.get("volume", "+0%")),
                    )
                    asyncio.run(comm.save(str(mp3_p)))
                    pcm_loaded, _ = librosa.load(str(mp3_p), sr=16000, mono=True)
                    mp3_p.unlink(missing_ok=True)
                    pcm = np.asarray(pcm_loaded, dtype=np.float32)
                    src = "edge_tts"
                    if wav_p is not None:
                        _write_wav_16k(wav_p, pcm)
                except Exception as exc:
                    print(f"  [CP2-PROSODY WARN] edge_tts failed for {pid}/{cond_key} ({exc}); using offline fallback.", flush=True)

            if pcm is None or pcm.size < 320:
                pcm = _make_offline_contrastive_pcm_16k(idx, high_arousal=high_arousal)
                src = "offline_fallback"
                if wav_p is not None:
                    _write_wav_16k(wav_p, pcm)

            rec[f"pcm_16k_{cond_key[-1]}"] = pcm
            rec[f"audio_source_{cond_key[-1]}"] = src
        prepared.append(rec)
    return prepared


@torch.inference_mode()
def measure_bridge_contrastive_distance(
    bridge: Any,
    h_a: torch.Tensor,
    h_b: torch.Tensor,
) -> dict[str, float]:
    """Verify ``Qwen4ToTalkerHiddenBridge`` maps contrasting ``h_q4_L20`` states to genuinely distinct vectors."""
    ref_param = next((p for p in bridge.parameters()), None) if hasattr(bridge, "parameters") else None
    dev = ref_param.device if ref_param is not None else torch.device("cpu")
    dt = ref_param.dtype if ref_param is not None else torch.float32

    xa = h_a.to(device=dev, dtype=dt)
    xb = h_b.to(device=dev, dtype=dt)
    if xa.ndim == 2:
        xa = xa.unsqueeze(0)
    if xb.ndim == 2:
        xb = xb.unsqueeze(0)

    ya = bridge(xa).float()
    yb = bridge(xb).float()

    pa = ya.mean(dim=1).reshape(-1)
    pb = yb.mean(dim=1).reshape(-1)
    na = float(pa.norm().item())
    nb = float(pb.norm().item())
    if na < 1e-9 or nb < 1e-9:
        cos_sim = 1.0 if (na < 1e-9 and nb < 1e-9) else 0.0
    else:
        cos_sim = float(F.cosine_similarity(pa.unsqueeze(0), pb.unsqueeze(0), dim=-1).item())
    cos_dist = max(0.0, 1.0 - cos_sim)
    rel_l2 = float((pa - pb).norm().item()) / max(0.5 * (na + nb), 1e-9)

    rms_a = float(torch.sqrt(ya.pow(2).mean() + 1e-12).item())
    rms_b = float(torch.sqrt(yb.pow(2).mean() + 1e-12).item())
    rms_rel_diff = abs(rms_a - rms_b) / max(0.5 * (rms_a + rms_b), 1e-9)

    return {
        "bridge_cosine_sim": round(cos_sim, 6),
        "bridge_cosine_distance": round(cos_dist, 6),
        "bridge_rel_l2_diff": round(rel_l2, 6),
        "bridge_rms_a": round(rms_a, 4),
        "bridge_rms_b": round(rms_b, 4),
        "bridge_rms_rel_diff": round(rms_rel_diff, 6),
    }


def evaluate_contrastive_prosody_pairs(
    prepared_pairs: list[dict[str, Any]],
    *,
    synthesize_fn: Callable[[dict[str, Any], str], tuple[np.ndarray, dict[str, Any]]],
    whisper_transcribe_fn: Callable[[np.ndarray, str | None], str],
    bridge: Any | None = None,
    variant_name: str = "stage2b_hidden_bridge",
    stage2a_baseline: dict[str, Any] | None = None,
    sample_rate: int = 24000,
    wav_dir: Path | None = None,
    min_bridge_cosine_distance: float = 1e-3,
    min_f0_shift_hz: float = 1.5,
    min_duration_ratio_shift: float = 0.015,
    min_rms_shift_db: float = 0.35,
    require_bridge_metrics: bool = True,
) -> dict[str, Any]:
    """Run Contrastive Emotion Prosody Responsiveness Gate on 6 minimal pairs."""
    if wav_dir is not None:
        wav_dir.mkdir(parents=True, exist_ok=True)

    pair_rows: list[dict[str, Any]] = []
    bridge_cos_dists: list[float] = []
    f0_shifts_hz: list[float] = []
    dur_ratio_shifts: list[float] = []
    rms_shifts_db: list[float] = []
    f0_std_st_shifts: list[float] = []
    asr_pairs: list[tuple[str, str]] = []
    gibberish_count = 0
    quality_pass_count = 0
    no_clipping_count = 0
    total_clips = 0

    for pair in prepared_pairs:
        pid = str(pair["id"])
        asst_text = str(pair["assistant_text"])
        lang_hint = pair.get("lang_hint") or _infer_lang_hint(asst_text)

        bridge_stats: dict[str, float] | None = None
        if bridge is not None and pair.get("h_q4_L20_a") is not None and pair.get("h_q4_L20_b") is not None:
            bridge_stats = measure_bridge_contrastive_distance(bridge, pair["h_q4_L20_a"], pair["h_q4_L20_b"])
            bridge_cos_dists.append(bridge_stats["bridge_cosine_distance"])

        cond_results: dict[str, dict[str, Any]] = {}
        for cond_char in ("a", "b"):
            wav, st = synthesize_fn(pair, cond_char)
            wav_arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            wav_rel = ""
            if wav_dir is not None and wav_arr.size > 0:
                wname = f"{pid}_{variant_name}_cond_{cond_char}.wav"
                _write_wav_pcm16(wav_dir / wname, wav_arr, sample_rate=sample_rate)
                wav_rel = f"{wav_dir.name}/{wname}"
            qual = analyze_waveform_quality(wav_arr, sample_rate=sample_rate, ref_text=asst_text)
            pros = analyze_prosody_metrics(wav_arr, sample_rate=sample_rate, ref_text=asst_text)
            hyp = whisper_transcribe_fn(_resample_to_16k(wav_arr, sample_rate), lang_hint) if wav_arr.size > 0 else ""
            asr = _compute_item_asr_scores(asst_text, hyp, primary_metric="mer")

            total_clips += 1
            asr_pairs.append((asst_text, hyp))
            if asr.get("is_gibberish", False):
                gibberish_count += 1
            if qual.get("quality_pass", False):
                quality_pass_count += 1
            if qual.get("no_clipping", False):
                no_clipping_count += 1

            cond_results[cond_char] = {
                "label": str(pair.get(f"cond_{cond_char}", {}).get("label", cond_char)),
                "wav": wav_rel,
                "stats": st,
                "quality": qual,
                "prosody": pros,
                "asr": asr,
            }

        pa = cond_results["a"]["prosody"]
        pb = cond_results["b"]["prosody"]
        f0_shift = abs(float(pa["f0_mean_hz"]) - float(pb["f0_mean_hz"]))
        f0_med_shift = abs(float(pa["f0_median_hz"]) - float(pb["f0_median_hz"]))
        dur_a = float(pa["duration_s"])
        dur_b = float(pb["duration_s"])
        dur_ratio_shift = abs(dur_a - dur_b) / max(0.5 * (dur_a + dur_b), 1e-3)
        rms_shift = abs(float(pa["rms_mean_db"]) - float(pb["rms_mean_db"]))
        f0_std_shift = abs(float(pa["f0_std_semitones"]) - float(pb["f0_std_semitones"]))

        f0_shifts_hz.append(f0_shift)
        dur_ratio_shifts.append(dur_ratio_shift)
        rms_shifts_db.append(rms_shift)
        f0_std_st_shifts.append(f0_std_shift)

        pair_rows.append(
            {
                "id": pid,
                "axis": pair.get("axis", ""),
                "speaker": pair.get("speaker", "Ethan"),
                "assistant_text": asst_text,
                "bridge_distance": bridge_stats,
                "cond_a": cond_results["a"],
                "cond_b": cond_results["b"],
                "shifts": {
                    "abs_f0_shift_hz": round(f0_shift, 2),
                    "abs_f0_median_shift_hz": round(f0_med_shift, 2),
                    "abs_duration_ratio_shift": round(dur_ratio_shift, 4),
                    "abs_rms_shift_db": round(rms_shift, 2),
                    "abs_f0_std_semitones_shift": round(f0_std_shift, 3),
                },
            }
        )

    mean_bridge_dist = round(float(np.mean(bridge_cos_dists)), 6) if bridge_cos_dists else 0.0
    min_bridge_dist = round(float(np.min(bridge_cos_dists)), 6) if bridge_cos_dists else 0.0
    max_bridge_dist = round(float(np.max(bridge_cos_dists)), 6) if bridge_cos_dists else 0.0
    mean_f0_shift = round(float(np.mean(f0_shifts_hz)), 3) if f0_shifts_hz else 0.0
    mean_dur_shift = round(float(np.mean(dur_ratio_shifts)), 4) if dur_ratio_shifts else 0.0
    mean_rms_shift = round(float(np.mean(rms_shifts_db)), 3) if rms_shifts_db else 0.0
    mean_f0_std_shift = round(float(np.mean(f0_std_st_shifts)), 3) if f0_std_st_shifts else 0.0

    asr_sum = summarize_asr_predictions(asr_pairs, metric="mer") if asr_pairs else {"error_rate_pct": 0.0}
    qual_pct = round(100.0 * quality_pass_count / max(1, total_clips), 2)
    noclip_pct = round(100.0 * no_clipping_count / max(1, total_clips), 2)

    base_f0 = float(stage2a_baseline.get("mean_abs_f0_shift_hz", 0.0)) if stage2a_baseline else 0.0
    base_dur = float(stage2a_baseline.get("mean_abs_duration_ratio_shift", 0.0)) if stage2a_baseline else 0.0
    base_rms = float(stage2a_baseline.get("mean_abs_rms_shift_db", 0.0)) if stage2a_baseline else 0.0

    net_f0 = round(mean_f0_shift - base_f0, 3)
    net_dur = round(mean_dur_shift - base_dur, 4)
    net_rms = round(mean_rms_shift - base_rms, 3)

    f0_ok = net_f0 >= min_f0_shift_hz
    dur_ok = net_dur >= min_duration_ratio_shift
    rms_ok = net_rms >= min_rms_shift_db
    responsive_axes = int(f0_ok) + int(dur_ok) + int(rms_ok)

    bridge_ok = (mean_bridge_dist > min_bridge_cosine_distance and min_bridge_dist > min_bridge_cosine_distance * 0.25) if (require_bridge_metrics and bridge_cos_dists) else (not require_bridge_metrics)
    prosody_ok = responsive_axes >= 2
    zero_gib_ok = gibberish_count == 0
    qual_ok = qual_pct >= 100.0

    failed_checks: list[str] = []
    actions: list[str] = []
    if require_bridge_metrics and not bridge_ok:
        failed_checks.append("bridge_representation_collapse")
        actions.append(
            f"Qwen4ToTalkerHiddenBridge cosine distance ({mean_bridge_dist:.6f}) <= {min_bridge_cosine_distance}; "
            "bridge collapsed toward a constant vector. Increase teacher L24 cosine/variance weight or lower reg_weight."
        )
    if require_bridge_metrics and not prosody_ok:
        failed_checks.append("prosody_unresponsive")
        actions.append(
            f"Stage 2B waveform prosody modulation vs Stage 2A is too weak "
            f"(net_f0={net_f0:.2f}Hz, net_dur_ratio={net_dur:.4f}, net_rms={net_rms:.2f}dB; axes={responsive_axes}/3). "
            "Check Talker hidden_projection scale calibration and teacher L24 alignment."
        )
    if not zero_gib_ok:
        failed_checks.append("gibberish_detected")
        actions.append(
            f"Detected {gibberish_count} gibberish clips during contrastive prosody synthesis; "
            "tighten self_codec_align anchor_weight and RMS calibration."
        )
    if not qual_ok:
        failed_checks.append("acoustic_quality_failed")
        actions.append(
            f"Acoustic quality pass rate dropped to {qual_pct}% (<100%); inspect clipping/silence anomalies."
        )

    gate_passed = len(failed_checks) == 0
    diagnosis = {
        "passed": gate_passed,
        "failed_checks": failed_checks,
        "checks": {
            "bridge_not_collapsed": {
                "actual": mean_bridge_dist,
                "min_pair": min_bridge_dist,
                "threshold": f"> {min_bridge_cosine_distance}",
                "passed": bridge_ok,
                "enforced": require_bridge_metrics,
            },
            "prosody_responsive": {
                "responsive_axes": f"{responsive_axes}/3",
                "net_f0_shift_vs_2a_hz": net_f0,
                "net_duration_ratio_shift_vs_2a": net_dur,
                "net_rms_shift_vs_2a_db": net_rms,
                "thresholds": {
                    "min_f0_shift_hz": min_f0_shift_hz,
                    "min_duration_ratio_shift": min_duration_ratio_shift,
                    "min_rms_shift_db": min_rms_shift_db,
                    "min_axes": 2,
                },
                "passed": prosody_ok,
                "enforced": require_bridge_metrics,
            },
            "zero_gibberish": {
                "actual": gibberish_count,
                "threshold": "== 0",
                "passed": zero_gib_ok,
            },
            "acoustic_quality_100pct": {
                "actual": qual_pct,
                "threshold": "== 100.0%",
                "passed": qual_ok,
            },
        },
        "recommended_actions": actions,
    }

    return {
        "variant": variant_name,
        "num_pairs": len(prepared_pairs),
        "num_clips": total_clips,
        "bridge_cosine_distance": mean_bridge_dist,
        "min_bridge_cosine_distance": min_bridge_dist,
        "max_bridge_cosine_distance": max_bridge_dist,
        "mean_abs_f0_shift_hz": mean_f0_shift,
        "mean_abs_duration_ratio_shift": mean_dur_shift,
        "mean_abs_rms_shift_db": mean_rms_shift,
        "mean_abs_f0_std_st_shift": mean_f0_std_shift,
        "delta_vs_stage2a": {
            "net_f0_shift_vs_2a_hz": net_f0,
            "net_duration_ratio_shift_vs_2a": net_dur,
            "net_rms_shift_vs_2a_db": net_rms,
        },
        "asr_mer_pct": asr_sum["error_rate_pct"],
        "gibberish_count": gibberish_count,
        "quality_pass_pct": qual_pct,
        "no_clipping_pct": noclip_pct,
        "rsi_gate_passed": gate_passed,
        "failure_diagnosis": diagnosis,
        "pairs": pair_rows,
    }


def build_cp2_three_way_summary(
    *,
    stage2a: dict[str, Any],
    stage2b_iter1_self_codec: dict[str, Any] | None,
    stage2b_hidden_bridge: dict[str, Any] | None,
    omni_eval_report: dict[str, Any] | None = None,
    user_gold_report: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble 3-way CP2 comparison JSON across ``stage2a``, ``stage2b_iter1_self_codec``, and ``stage2b_hidden_bridge``."""

    def _compact(rep: dict[str, Any] | None) -> dict[str, Any] | None:
        if rep is None:
            return None
        return {
            "variant": rep.get("variant", ""),
            "num_pairs": rep.get("num_pairs", 0),
            "bridge_cosine_distance": rep.get("bridge_cosine_distance", 0.0),
            "min_bridge_cosine_distance": rep.get("min_bridge_cosine_distance", 0.0),
            "mean_abs_f0_shift_hz": rep.get("mean_abs_f0_shift_hz", 0.0),
            "mean_abs_duration_ratio_shift": rep.get("mean_abs_duration_ratio_shift", 0.0),
            "mean_abs_rms_shift_db": rep.get("mean_abs_rms_shift_db", 0.0),
            "asr_mer_pct": rep.get("asr_mer_pct", 0.0),
            "gibberish_count": rep.get("gibberish_count", 0),
            "quality_pass_pct": rep.get("quality_pass_pct", 0.0),
            "no_clipping_pct": rep.get("no_clipping_pct", 0.0),
            "rsi_gate_passed": bool(rep.get("rsi_gate_passed", False)),
            "failed_checks": list(rep.get("failure_diagnosis", {}).get("failed_checks", [])),
        }

    c_2a = _compact(stage2a)
    c_iter1 = _compact(stage2b_iter1_self_codec)
    c_final = _compact(stage2b_hidden_bridge)

    final_vs_iter1: dict[str, Any] | None = None
    if c_iter1 is not None and c_final is not None:
        final_vs_iter1 = {
            "delta_bridge_cosine_distance": round(c_final["bridge_cosine_distance"] - c_iter1["bridge_cosine_distance"], 6),
            "delta_mean_abs_f0_shift_hz": round(c_final["mean_abs_f0_shift_hz"] - c_iter1["mean_abs_f0_shift_hz"], 3),
            "delta_mean_abs_duration_ratio_shift": round(
                c_final["mean_abs_duration_ratio_shift"] - c_iter1["mean_abs_duration_ratio_shift"], 4
            ),
            "delta_mean_abs_rms_shift_db": round(c_final["mean_abs_rms_shift_db"] - c_iter1["mean_abs_rms_shift_db"], 3),
            "delta_asr_mer_pct": round(c_final["asr_mer_pct"] - c_iter1["asr_mer_pct"], 2),
            "delta_quality_pass_pct": round(c_final["quality_pass_pct"] - c_iter1["quality_pass_pct"], 2),
        }

    final_vs_2a: dict[str, Any] | None = None
    if c_2a is not None and c_final is not None:
        final_vs_2a = {
            "delta_mean_abs_f0_shift_hz": round(c_final["mean_abs_f0_shift_hz"] - c_2a["mean_abs_f0_shift_hz"], 3),
            "delta_mean_abs_duration_ratio_shift": round(
                c_final["mean_abs_duration_ratio_shift"] - c_2a["mean_abs_duration_ratio_shift"], 4
            ),
            "delta_mean_abs_rms_shift_db": round(c_final["mean_abs_rms_shift_db"] - c_2a["mean_abs_rms_shift_db"], 3),
            "delta_asr_mer_pct": round(c_final["asr_mer_pct"] - c_2a["asr_mer_pct"], 2),
        }

    def _prosody_score(c: dict[str, Any]) -> float:
        return (
            0.40 * min(c["mean_abs_f0_shift_hz"] / 20.0, 2.0)
            + 0.35 * min(c["mean_abs_duration_ratio_shift"] / 0.15, 2.0)
            + 0.25 * min(c["mean_abs_rms_shift_db"] / 3.0, 2.0)
            - 0.02 * c["asr_mer_pct"]
        )

    passing_2b: list[tuple[str, dict[str, Any]]] = []
    if c_final is not None and c_final["rsi_gate_passed"]:
        passing_2b.append(("stage2b_hidden_bridge", c_final))
    if c_iter1 is not None and c_iter1["rsi_gate_passed"]:
        passing_2b.append(("stage2b_iter1_self_codec", c_iter1))

    if passing_2b:
        passing_2b.sort(key=lambda kv: _prosody_score(kv[1]), reverse=True)
        winner = passing_2b[0][0]
        overall_passed = True
    else:
        winner = "stage2a_fallback_required"
        overall_passed = False

    linked_reports: dict[str, Any] = {}
    if omni_eval_report:
        tb = omni_eval_report.get("tts_benchmark", {})
        linked_reports["cp2_omni_eval"] = {
            "stage2a_whisper_mer_pct": tb.get("stage2a", {}).get("asr", {}).get("whisper", {}).get("overall_mer_pct"),
            "stage2b_whisper_mer_pct": tb.get("stage2b", {}).get("asr", {}).get("whisper", {}).get("overall_mer_pct"),
            "stage2b_regression_free": tb.get("comparison_2a_vs_2b", {}).get("stage2b_regression_free"),
        }
    if user_gold_report:
        linked_reports["cp2_paired_ab"] = {
            "echo_rate_pct": user_gold_report.get("echo_rate_pct"),
            "spoken_qa_correct_pct": user_gold_report.get("spoken_qa_correct_pct"),
            "stage2a_asr_mer_pct": user_gold_report.get("stage2a_asr_mer_pct"),
            "stage2b_asr_mer_pct": user_gold_report.get("stage2b_asr_mer_pct"),
            "ab_regression_free": (user_gold_report.get("ab_comparison") or {}).get("stage2b_regression_free"),
        }

    return {
        "suite": "cp2_three_way_prosody_sensitivity_summary",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(meta or {}),
        "variants": {
            "stage2a": c_2a,
            "stage2b_iter1_self_codec": c_iter1,
            "stage2b_hidden_bridge": c_final,
        },
        "comparisons": {
            "final_vs_stage2a": final_vs_2a,
            "final_vs_iter1": final_vs_iter1,
        },
        "linked_eval_reports": linked_reports,
        "recommended_winner": winner,
        "rsi_gate_passed": overall_passed,
        "detailed_reports": {
            "stage2a": stage2a,
            "stage2b_iter1_self_codec": stage2b_iter1_self_codec,
            "stage2b_hidden_bridge": stage2b_hidden_bridge,
        },
    }


def format_three_way_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# CP2 Contrastive Emotion Prosody Responsiveness — 3-Way Comparison",
        "",
        f"- **Timestamp (UTC)**: `{summary.get('timestamp_utc', '')}`",
        f"- **Recommended Winner**: `{summary.get('recommended_winner', '')}`",
        f"- **RSI Gate Passed**: `{summary.get('rsi_gate_passed', False)}`",
        "",
        "| Variant | Bridge Cos Dist | Mean |dF0| (Hz) | Mean |dDur| Ratio | Mean |dRMS| (dB) | Whisper MER (%) | Gibberish | Quality Pass (%) | RSI Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    variants = summary.get("variants", {})
    for key in ("stage2a", "stage2b_iter1_self_codec", "stage2b_hidden_bridge"):
        v = variants.get(key)
        if not v:
            continue
        lines.append(
            f"| `{key}` | {v['bridge_cosine_distance']:.5f} | {v['mean_abs_f0_shift_hz']:.2f} | "
            f"{v['mean_abs_duration_ratio_shift']:.4f} | {v['mean_abs_rms_shift_db']:.2f} | "
            f"{v['asr_mer_pct']:.2f} | {v['gibberish_count']} | {v['quality_pass_pct']:.1f}% | "
            f"{'PASS' if v['rsi_gate_passed'] else 'FAIL (' + ','.join(v['failed_checks']) + ')'} |"
        )
    fvi = summary.get("comparisons", {}).get("final_vs_iter1")
    if fvi:
        lines.extend(
            [
                "",
                "## Stage-2B Final (`stage2b_hidden_bridge`) vs Iter 1 (`stage2b_iter1_self_codec`)",
                f"- `delta_bridge_cosine_distance`: `{fvi['delta_bridge_cosine_distance']:+.6f}`",
                f"- `delta_mean_abs_f0_shift_hz`: `{fvi['delta_mean_abs_f0_shift_hz']:+.2f} Hz`",
                f"- `delta_mean_abs_duration_ratio_shift`: `{fvi['delta_mean_abs_duration_ratio_shift']:+.4f}`",
                f"- `delta_mean_abs_rms_shift_db`: `{fvi['delta_mean_abs_rms_shift_db']:+.2f} dB`",
                f"- `delta_asr_mer_pct`: `{fvi['delta_asr_mer_pct']:+.2f}%`",
            ]
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CP2 Contrastive Emotion Prosody Sensitivity Gate & 3-Way Comparison")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--cp1-dir", default=DEFAULT_CP1_ITER2_DIR)
    ap.add_argument(
        "--iter1-bridge-ckpt",
        default="./checkpoints/cp2_talker_bridge/iter1_self_codec/best/cp2_l20_talker_bridge.pt",
    )
    ap.add_argument(
        "--final-bridge-ckpt",
        default="./checkpoints/cp2_talker_bridge/best/cp2_l20_talker_bridge.pt",
    )
    ap.add_argument("--whisper-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--real-clips-manifest", default="", help="Optional JSONL manifest of contrasting real speech pairs")
    ap.add_argument("--omni-eval-json", default="", help="Optional cp2_eval_report.json to link in 3-way summary")
    ap.add_argument("--user-gold-json", default="", help="Optional paired A/B evaluation report JSON to link in 3-way summary")
    ap.add_argument("--audio-cache-dir", default="./outputs/eval_cp2_prosody_audio_cache")
    ap.add_argument("--offline-fallback", action="store_true")
    ap.add_argument("--layer-idx", type=int, default=20)
    ap.add_argument("--max-codec-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--out-dir", default="./outputs/cp2_prosody_sensitivity")
    return ap


def _load_optional_json(path_str: str) -> dict[str, Any] | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@torch.inference_mode()
def run_eval_cp2_prosody_sensitivity(args: argparse.Namespace) -> dict[str, Any]:
    from qwen4_omni.talker_decoder import Qwen3OmniTalkerDecoder, Qwen4ToTalkerHiddenBridge

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    leakage = verify_contrastive_pairs_zero_leakage()
    assert leakage["clean"], f"Contrastive pairs leakage detected: {leakage}"

    cp1_dir = Path(args.cp1_dir)
    if not cp1_dir.exists() and args.cp1_dir == DEFAULT_CP1_ITER2_DIR and Path(FALLBACK_CP1_DIR).exists():
        print(f"[CP2-PROSODY WARN] {cp1_dir} missing; falling back to {FALLBACK_CP1_DIR}", flush=True)
        cp1_dir = Path(FALLBACK_CP1_DIR)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(device)[0]
        dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    else:
        dtype = torch.float32

    prepared = prepare_contrastive_pair_audio(
        cache_dir=Path(args.audio_cache_dir) if args.audio_cache_dir else None,
        real_clips_manifest=Path(args.real_clips_manifest) if args.real_clips_manifest else None,
        offline_fallback=args.offline_fallback,
    )

    print(f"\n=== [CP2-PROSODY PASS 1/2] Extracting Qwen4 L{args.layer_idx} hidden states for {len(prepared)} pairs ===", flush=True)
    cp1 = CP1Qwen4EvaluatorBridge(
        model_id=args.model,
        components_dir=args.components_dir,
        cp1_dir=str(cp1_dir),
        device=device,
        dtype=dtype,
    )
    for pair in prepared:
        _, h_a, st_a = cp1.extract_l20_and_reply(pair["pcm_16k_a"], layer_idx=args.layer_idx, generate_reply=False)
        _, h_b, st_b = cp1.extract_l20_and_reply(pair["pcm_16k_b"], layer_idx=args.layer_idx, generate_reply=False)
        pair["h_q4_L20_a"] = h_a.detach().to(dtype=torch.bfloat16, device="cpu")
        pair["h_q4_L20_b"] = h_b.detach().to(dtype=torch.bfloat16, device="cpu")
        print(
            f"  [L20] {pair['id']} | tokens_a={st_a['audio_tokens']} tokens_b={st_b['audio_tokens']}",
            flush=True,
        )

    del cp1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== [CP2-PROSODY PASS 2/2] 3-Way Contrastive Prosody Gate (Talker + Whisper) ===", flush=True)
    talker = Qwen3OmniTalkerDecoder(
        components_dir=args.components_dir,
        bridge_ckpt=None,
        device=device,
        dtype=dtype,
    )
    whisper_tr = WhisperBackTranscriber(model_id=args.whisper_model, device=device, dtype=dtype)
    pair_seed_map = {str(p["id"]): int(args.seed) + idx for idx, p in enumerate(prepared)}

    def _seed_for(pid: str) -> None:
        s = pair_seed_map[pid]
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _make_synth(use_bridge: bool) -> Callable[[dict[str, Any], str], tuple[np.ndarray, dict[str, Any]]]:
        def _fn(pair: dict[str, Any], cond_char: str) -> tuple[np.ndarray, dict[str, Any]]:
            _seed_for(str(pair["id"]))
            mm_h = pair[f"h_q4_L20_{cond_char}"] if use_bridge else None
            return talker.synthesize(
                str(pair["assistant_text"]),
                user_text="",
                qwen4_mm_hidden=mm_h,
                speaker=str(pair["speaker"]),
                max_new_tokens=args.max_codec_tokens,
                temperature=args.temperature,
            )

        return _fn

    rep_2a = evaluate_contrastive_prosody_pairs(
        prepared,
        synthesize_fn=_make_synth(use_bridge=False),
        whisper_transcribe_fn=whisper_tr.transcribe,
        bridge=None,
        variant_name="stage2a",
        stage2a_baseline=None,
        sample_rate=talker.SAMPLE_RATE,
        wav_dir=wav_dir,
        require_bridge_metrics=False,
    )
    print(
        f"  [stage2a] f0_shift={rep_2a['mean_abs_f0_shift_hz']}Hz | dur_shift={rep_2a['mean_abs_duration_ratio_shift']} "
        f"| rms_shift={rep_2a['mean_abs_rms_shift_db']}dB | MER={rep_2a['asr_mer_pct']}% | gib={rep_2a['gibberish_count']}",
        flush=True,
    )

    rep_iter1: dict[str, Any] | None = None
    iter1_p = Path(args.iter1_bridge_ckpt) if args.iter1_bridge_ckpt else None
    if iter1_p is not None and iter1_p.is_file():
        b_iter1, _ = Qwen4ToTalkerHiddenBridge.load_checkpoint(iter1_p, device=device, dtype=torch.float32)
        b_iter1.eval()
        talker.hidden_bridge = b_iter1
        _ensure_bridge_float32(talker)
        rep_iter1 = evaluate_contrastive_prosody_pairs(
            prepared,
            synthesize_fn=_make_synth(use_bridge=True),
            whisper_transcribe_fn=whisper_tr.transcribe,
            bridge=b_iter1,
            variant_name="stage2b_iter1_self_codec",
            stage2a_baseline=rep_2a,
            sample_rate=talker.SAMPLE_RATE,
            wav_dir=wav_dir,
            require_bridge_metrics=True,
        )
        print(
            f"  [stage2b_iter1_self_codec] cos_dist={rep_iter1['bridge_cosine_distance']:.5f} "
            f"| f0_shift={rep_iter1['mean_abs_f0_shift_hz']}Hz | dur_shift={rep_iter1['mean_abs_duration_ratio_shift']} "
            f"| rms_shift={rep_iter1['mean_abs_rms_shift_db']}dB | MER={rep_iter1['asr_mer_pct']}% "
            f"| gate={rep_iter1['rsi_gate_passed']}",
            flush=True,
        )
    else:
        print(f"  [CP2-PROSODY SKIP] iter1 bridge not found: {iter1_p}", flush=True)

    rep_final: dict[str, Any] | None = None
    final_p = Path(args.final_bridge_ckpt) if args.final_bridge_ckpt else None
    if final_p is not None and final_p.is_file():
        b_final, _ = Qwen4ToTalkerHiddenBridge.load_checkpoint(final_p, device=device, dtype=torch.float32)
        b_final.eval()
        talker.hidden_bridge = b_final
        _ensure_bridge_float32(talker)
        rep_final = evaluate_contrastive_prosody_pairs(
            prepared,
            synthesize_fn=_make_synth(use_bridge=True),
            whisper_transcribe_fn=whisper_tr.transcribe,
            bridge=b_final,
            variant_name="stage2b_hidden_bridge",
            stage2a_baseline=rep_2a,
            sample_rate=talker.SAMPLE_RATE,
            wav_dir=wav_dir,
            require_bridge_metrics=True,
        )
        print(
            f"  [stage2b_hidden_bridge] cos_dist={rep_final['bridge_cosine_distance']:.5f} "
            f"| f0_shift={rep_final['mean_abs_f0_shift_hz']}Hz | dur_shift={rep_final['mean_abs_duration_ratio_shift']} "
            f"| rms_shift={rep_final['mean_abs_rms_shift_db']}dB | MER={rep_final['asr_mer_pct']}% "
            f"| gate={rep_final['rsi_gate_passed']}",
            flush=True,
        )
    else:
        print(f"  [CP2-PROSODY SKIP] final bridge not found: {final_p}", flush=True)

    summary = build_cp2_three_way_summary(
        stage2a=rep_2a,
        stage2b_iter1_self_codec=rep_iter1,
        stage2b_hidden_bridge=rep_final,
        omni_eval_report=_load_optional_json(args.omni_eval_json),
        user_gold_report=_load_optional_json(args.user_gold_json),
        meta={
            "elapsed_s": round(time.time() - t_start, 1),
            "cp1_dir": str(cp1_dir),
            "iter1_bridge_ckpt": str(iter1_p) if iter1_p else "",
            "final_bridge_ckpt": str(final_p) if final_p else "",
            "whisper_model": args.whisper_model,
            "leakage_audit": leakage,
        },
    )

    out_json = out_dir / "cp2_three_way_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = format_three_way_markdown(summary)
    (out_dir / "cp2_three_way_summary.md").write_text(md, encoding="utf-8")
    print(f"\n[CP2-PROSODY SAVED] {out_json}\n{md}", flush=True)

    del whisper_tr, talker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_eval_cp2_prosody_sensitivity(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
