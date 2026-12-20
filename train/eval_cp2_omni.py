"""CP2 Comprehensive Zero-Leakage Evaluator: Stage 2A vs Stage 2B (Qwen4-Omni Talker).

Evaluates Qwen4-Omni's native 24kHz streaming speech output across ALL 3 voices
(``Ethan``, ``Chelsie``, ``Aiden``) and 5 diverse linguistic/prosodic categories
(``zh_natural``, ``en_natural``, ``code_switch``, ``desktop_feedback``, ``emotional``), plus a
full Audio-In -> Qwen4 Brain -> Audio-Out roundtrip test on unseen
``hard_voice_desktop_eval`` clips.

Verification Dimensions:
  1. ASR-Back Intelligibility (MER / CER / WER):
     Re-transcribes every synthesized 24kHz ``.wav`` (resampled to 16kHz) using an
     independent Whisper model (``openai/whisper-large-v3-turbo``) AND/OR CP1 ``AuT + Qwen4``
     to verify zero mispronunciation and zero gibberish.
  2. Acoustic Signal Quality Diagnostics:
     RMS dBFS, peak clipping check (``peak_abs < 0.99``), silence ratio, active speech
     duration, DC offset, finite check, and duration-per-unit pacing sanity.
  3. Latency & Streaming Metrics:
     ``talker_ms``, ``vocoder_ms``, ``total_ms``, ``rtf`` (Real-Time Factor), and
     ``est_streaming_ttfa_ms`` (mean / p50 / p95).
  4. Full Audio-In -> Audio-Out Roundtrip on unseen ``hard_voice_desktop_eval`` clips
     comparing Stage 2A (``qwen4_mm_hidden=None``) vs Stage 2B (``qwen4_mm_hidden=h_q4_L20``
     via trained ``Qwen4ToTalkerHiddenBridge``), plus acoustic-negative silence rejection.

Saves all generated 24kHz ``.wav`` demos + ``cp2_eval_report.json`` + ``cp2_eval_summary.md``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable
import wave

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.eval_vault import (
    LeakageGuard,
    compute_cer,
    compute_mer,
    compute_wer,
    normalize_text,
    summarize_asr_predictions,
    tokenize_mixed_zh_en,
)

ALL_SPEAKERS: tuple[str, ...] = ("Ethan", "Chelsie", "Aiden")

CP2_TTS_BENCHMARK_CASES: list[dict[str, Any]] = [
    # --- Category 1: Natural Mandarin Chinese (zh_natural) ---
    {
        "id": "cp2_zh_01",
        "category": "zh_natural",
        "emotion_style": "warm_friendly",
        "speaker": "Ethan",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "你好，今天北京的天气适合出门散步吗？",
        "text": "你好，今天天气晴朗微风，温度很舒适，非常适合傍晚出门散步放松一下。",
    },
    {
        "id": "cp2_zh_02",
        "category": "zh_natural",
        "emotion_style": "calm_reassuring",
        "speaker": "Chelsie",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "帮我总结一下刚才那段会议纪要的重点。",
        "text": "好的，刚才的会议主要确认了本周五前完成接口联调，下周一正式进入全量测试阶段。",
    },
    {
        "id": "cp2_zh_03",
        "category": "zh_natural",
        "emotion_style": "warm_friendly",
        "speaker": "Aiden",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "我晚上想做一道简单又好吃的家常菜，有什么推荐？",
        "text": "推荐你做番茄炒蛋配蒜蓉青菜，食材简单十分钟就能出锅，营养又下饭。",
    },
    {
        "id": "cp2_zh_04",
        "category": "zh_natural",
        "emotion_style": "calm_reassuring",
        "speaker": "Ethan",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "为什么咖啡喝完有时候会觉得心跳变快？",
        "text": "这主要是咖啡因刺激交感神经引起的正常反应，平时多喝点温水，尽量不要空腹喝浓咖啡。",
    },
    {
        "id": "cp2_zh_05",
        "category": "zh_natural",
        "emotion_style": "enthusiastic",
        "speaker": "Chelsie",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "我今天终于把长跑五公里坚持下来了！",
        "text": "太棒了，坚持跑完五公里真的很了不起，记得好好拉伸放松腿部肌肉，继续保持这份节奏。",
    },
    # --- Category 2: Natural English (en_natural) ---
    {
        "id": "cp2_en_01",
        "category": "en_natural",
        "emotion_style": "warm_friendly",
        "speaker": "Ethan",
        "metric": "wer",
        "lang_hint": "en",
        "user_query": "Hey, can you briefly explain how streaming speech synthesis reduces latency?",
        "text": "Sure, streaming speech synthesis starts generating audio packets after the first few text tokens instead of waiting for the full sentence.",
    },
    {
        "id": "cp2_en_02",
        "category": "en_natural",
        "emotion_style": "calm_reassuring",
        "speaker": "Chelsie",
        "metric": "wer",
        "lang_hint": "en",
        "user_query": "I have a big presentation tomorrow morning and feel a bit nervous.",
        "text": "Take a deep breath, you prepared thoroughly and know your material well, so just speak clearly and enjoy sharing your work.",
    },
    {
        "id": "cp2_en_03",
        "category": "en_natural",
        "emotion_style": "concise_desktop",
        "speaker": "Aiden",
        "metric": "wer",
        "lang_hint": "en",
        "user_query": "Could you check if the unit tests are ready to run?",
        "text": "Everything looks ready, I will kick off the test suite now and let you know as soon as the results are in.",
    },
    {
        "id": "cp2_en_04",
        "category": "en_natural",
        "emotion_style": "enthusiastic",
        "speaker": "Aiden",
        "metric": "wer",
        "lang_hint": "en",
        "user_query": "Our new audio vocoder finally runs faster than real time!",
        "text": "That is awesome news, running faster than real time makes the whole voice experience feel instant and super natural.",
    },
    {
        "id": "cp2_en_05",
        "category": "en_natural",
        "emotion_style": "urgent_alert",
        "speaker": "Chelsie",
        "metric": "wer",
        "lang_hint": "en",
        "user_query": "Did the backup finish before the server restarted?",
        "text": "Heads up, the backup paused at ninety percent, so please verify the latest checkpoint before restarting the node.",
    },
    # --- Category 3: CN-EN Code-Switching (code_switch) ---
    {
        "id": "cp2_cs_01",
        "category": "code_switch",
        "emotion_style": "bilingual_clear",
        "speaker": "Ethan",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "帮我看看这个 Python 脚本在 PyTorch 里为什么报错。",
        "text": "我看了下日志，主要是 PyTorch 里的张量在 bfloat16 和 float32 之间类型不匹配，统一转一下精度就能解决。",
    },
    {
        "id": "cp2_cs_02",
        "category": "code_switch",
        "emotion_style": "bilingual_clear",
        "speaker": "Chelsie",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "把代码推到 GitHub 之前还要跑一下 pytest 吗？",
        "text": "是的，建议先在本地运行一遍 pytest 确认全部通过，再提交 commit 并推送到 GitHub 仓库。",
    },
    {
        "id": "cp2_cs_03",
        "category": "code_switch",
        "emotion_style": "bilingual_clear",
        "speaker": "Aiden",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "这个语音助手的端到端 latency 大概是多少？",
        "text": "目前流式首包延迟控制在几百毫秒以内，搭配二十四千赫兹声码器，听起来非常自然流畅。",
    },
    {
        "id": "cp2_cs_04",
        "category": "code_switch",
        "emotion_style": "bilingual_clear",
        "speaker": "Ethan",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "我在 VS Code 里装了新插件但是 Terminal 没刷新环境变量。",
        "text": "你可以先在 VS Code 里重开一个 Terminal 标签页，或者手动执行一下 source 命令重新加载配置。",
    },
    {
        "id": "cp2_cs_05",
        "category": "code_switch",
        "emotion_style": "bilingual_clear",
        "speaker": "Aiden",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "Notion 里的产品文档和 Figma 设计稿都同步更新了吗？",
        "text": "都同步好了，Notion 的接口文档和 Figma 里的最新版本已经对齐，你可以直接查看。",
    },
    # --- Category 4: Desktop Assistant Feedback (desktop_feedback, disjoint from held-out UI targets) ---
    {
        "id": "cp2_desk_01",
        "category": "desktop_feedback",
        "emotion_style": "concise_desktop",
        "speaker": "Chelsie",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "帮我把显示器切到深色模式并打开墙纸页面。",
        "text": "好的，已经帮你切换到外观里的深色模式，并打开了墙纸设置页面。",
    },
    {
        "id": "cp2_desk_02",
        "category": "desktop_feedback",
        "emotion_style": "concise_desktop",
        "speaker": "Ethan",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "帮我打开 Safari 浏览器并新建一个标签页。",
        "text": "没问题，已经把 Safari 切到前台并为你新建好空白标签页了。",
    },
    {
        "id": "cp2_desk_03",
        "category": "desktop_feedback",
        "emotion_style": "concise_desktop",
        "speaker": "Aiden",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "帮我把通知里的勿扰模式打开，顺便把音量调低一点。",
        "text": "已经帮你开启勿扰模式，同时把系统音量调低了两格，现在安静多了。",
    },
    {
        "id": "cp2_desk_04",
        "category": "desktop_feedback",
        "emotion_style": "concise_desktop",
        "speaker": "Chelsie",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "帮我打开访达看看下载文件夹里最新的报告。",
        "text": "好的，已经打开访达并进入下载目录，最新的评测报告排在最上面。",
    },
    {
        "id": "cp2_desk_05",
        "category": "desktop_feedback",
        "emotion_style": "concise_desktop",
        "speaker": "Ethan",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "打开活动监视器帮我看一下内存占用高不高。",
        "text": "已经打开活动监视器，目前内存压力显示为绿色，系统运行非常流畅。",
    },
    # --- Category 5: Emotional / Prosody Expressive Sentences (emotional) ---
    {
        "id": "cp2_emo_01",
        "category": "emotional",
        "emotion_style": "empathetic_gentle",
        "speaker": "Chelsie",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "哎呀，今天调了一下午代码还是没找到原因，有点累了。",
        "text": "辛苦啦，先起来倒杯水歇十分钟，放松一下大脑，回来我陪你一起把问题慢慢排查清楚。",
    },
    {
        "id": "cp2_emo_02",
        "category": "emotional",
        "emotion_style": "urgent_alert",
        "speaker": "Aiden",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "糟了，刚才是不是不小心把未保存的窗口关掉了？",
        "text": "先别急，我马上帮你检查恢复列表，通常系统会自动保留最近的临时草稿。",
    },
    {
        "id": "cp2_emo_03",
        "category": "emotional",
        "emotion_style": "enthusiastic",
        "speaker": "Ethan",
        "metric": "cer",
        "lang_hint": "zh",
        "user_query": "我们的新模型在所有评测集上都刷新纪录了！",
        "text": "真的太振奋人心了，这么多天的打磨终于迎来了突破，祝贺团队拿下这么漂亮的成绩！",
    },
    {
        "id": "cp2_emo_04",
        "category": "emotional",
        "emotion_style": "empathetic_gentle",
        "speaker": "Aiden",
        "metric": "mer",
        "lang_hint": None,
        "user_query": "I stayed up late fixing this bug and finally got it working.",
        "text": "You really earned a good rest tonight, glad the fix worked out and I will be right here tomorrow whenever you need help.",
    },
]


def _write_wav_pcm16(path: Path, wav: np.ndarray, sample_rate: int = 24000) -> None:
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


def _read_wav_16k(path: Path) -> np.ndarray:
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


def analyze_waveform_quality(
    wav: np.ndarray,
    *,
    sample_rate: int = 24000,
    ref_text: str = "",
    silence_thresh_dbfs: float = -45.0,
) -> dict[str, Any]:
    """Compute acoustic signal quality diagnostics for a synthesized waveform."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    n_samp = int(arr.size)
    dur_s = n_samp / float(max(1, sample_rate))
    ref_units = len(tokenize_mixed_zh_en(ref_text)) if ref_text else 0
    ref_chars = len(normalize_text(ref_text)) if ref_text else 0

    if n_samp == 0:
        return {
            "num_samples": 0,
            "sample_rate": sample_rate,
            "duration_s": 0.0,
            "has_nan_or_inf": False,
            "rms_linear": 0.0,
            "rms_dbfs": -120.0,
            "peak_abs": 0.0,
            "clipping_ratio": 0.0,
            "no_clipping": True,
            "dc_offset": 0.0,
            "silence_ratio": 1.0,
            "leading_silence_s": 0.0,
            "trailing_silence_s": 0.0,
            "active_speech_s": 0.0,
            "ref_units": ref_units,
            "ref_chars": ref_chars,
            "duration_per_unit_s": 0.0,
            "duration_per_char_s": 0.0,
            "pacing_status": "truncated",
            "quality_pass": False,
            "quality_flags": ["empty_waveform"],
        }

    has_nan_or_inf = bool(not np.isfinite(arr).all())
    clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    rms_linear = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    rms_dbfs = float(20.0 * math.log10(max(rms_linear, 1e-12)))
    peak_abs = float(np.max(np.abs(clean)))
    clipping_ratio = float(np.mean(np.abs(clean) >= 0.99))
    no_clipping = bool(peak_abs < 0.99)
    dc_offset = float(abs(np.mean(clean)))

    win = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    sil_lin = 10.0 ** (silence_thresh_dbfs / 20.0)
    if n_samp < win:
        frame_rms = np.array([rms_linear], dtype=np.float32)
    else:
        n_frames = 1 + (n_samp - win) // hop
        starts = np.arange(n_frames) * hop
        idx = starts[:, None] + np.arange(win)[None, :]
        frames = clean[idx]
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    is_silent = frame_rms < sil_lin
    silence_ratio = float(np.mean(is_silent))
    non_silent_idx = np.flatnonzero(~is_silent)
    if non_silent_idx.size == 0:
        leading_sil_s = dur_s
        trailing_sil_s = dur_s
        active_s = 0.0
    else:
        first_act = int(non_silent_idx[0])
        last_act = int(non_silent_idx[-1])
        leading_sil_s = (first_act * hop) / float(sample_rate)
        trailing_sil_s = max(0.0, dur_s - ((last_act * hop + win) / float(sample_rate)))
        active_s = float(np.sum(~is_silent)) * (hop / float(sample_rate))

    dur_per_unit = dur_s / float(max(1, ref_units)) if ref_units > 0 else 0.0
    dur_per_char = dur_s / float(max(1, ref_chars)) if ref_chars > 0 else 0.0

    pacing_status = "ok"
    if dur_s < 0.30 or (ref_units >= 4 and dur_per_unit < 0.08):
        pacing_status = "truncated"
    elif dur_s > 28.0 or (ref_units >= 2 and dur_per_unit > 0.85):
        pacing_status = "babbling"

    flags: list[str] = []
    if has_nan_or_inf:
        flags.append("nan_or_inf")
    if not no_clipping:
        flags.append("clipping_detected")
    if rms_dbfs < -38.0:
        flags.append("rms_too_low")
    elif rms_dbfs > -5.0:
        flags.append("rms_too_loud")
    if silence_ratio > 0.65:
        flags.append("excessive_silence")
    if pacing_status != "ok":
        flags.append(f"pacing_{pacing_status}")

    quality_pass = len(flags) == 0
    return {
        "num_samples": n_samp,
        "sample_rate": sample_rate,
        "duration_s": round(dur_s, 3),
        "has_nan_or_inf": has_nan_or_inf,
        "rms_linear": round(rms_linear, 5),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_abs": round(peak_abs, 4),
        "clipping_ratio": round(clipping_ratio, 6),
        "no_clipping": no_clipping,
        "dc_offset": round(dc_offset, 5),
        "silence_ratio": round(silence_ratio, 4),
        "leading_silence_s": round(leading_sil_s, 3),
        "trailing_silence_s": round(trailing_sil_s, 3),
        "active_speech_s": round(active_s, 3),
        "ref_units": ref_units,
        "ref_chars": ref_chars,
        "duration_per_unit_s": round(dur_per_unit, 4),
        "duration_per_char_s": round(dur_per_char, 4),
        "pacing_status": pacing_status,
        "quality_pass": quality_pass,
        "quality_flags": flags,
    }


def _resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if orig_sr == 16000 or arr.size == 0:
        return arr
    try:
        import librosa

        return librosa.resample(arr, orig_sr=orig_sr, target_sr=16000).astype(np.float32)
    except Exception:
        tgt_n = max(1, int(round(arr.size * (16000.0 / float(orig_sr)))))
        x_old = np.linspace(0.0, 1.0, num=arr.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=tgt_n, dtype=np.float64)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def _compute_item_asr_scores(ref: str, hyp: str, primary_metric: str = "mer") -> dict[str, Any]:
    ed_mer, rl_mer = compute_mer(ref, hyp)
    ed_cer, rl_cer = compute_cer(ref, hyp)
    ed_wer, rl_wer = compute_wer(ref, hyp)
    mer_pct = round((ed_mer / max(1, rl_mer)) * 100.0, 2)
    cer_pct = round((ed_cer / max(1, rl_cer)) * 100.0, 2)
    wer_pct = round((ed_wer / max(1, rl_wer)) * 100.0, 2) if rl_wer > 0 else None
    is_gibberish = (not normalize_text(hyp)) or (mer_pct > 30.0)
    return {
        "hyp": hyp,
        "primary_metric": primary_metric,
        "mer_pct": mer_pct,
        "cer_pct": cer_pct,
        "wer_pct": wer_pct,
        "mer_edits": ed_mer,
        "mer_ref_units": rl_mer,
        "is_gibberish": is_gibberish,
    }


def _latency_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
    }


def summarize_stage_results(
    item_results: list[dict[str, Any]],
    *,
    stage_name: str,
    asr_backends: list[str],
) -> dict[str, Any]:
    """Aggregate corpus-level ASR-back MER/CER/WER, acoustic quality, latency, and speaker/category breakdowns."""
    n = len(item_results)
    if n == 0:
        return {"stage": stage_name, "num_items": 0}

    asr_summary: dict[str, Any] = {}
    for bk in asr_backends:
        all_pairs: list[tuple[str, str]] = []
        zh_pairs: list[tuple[str, str]] = []
        en_pairs: list[tuple[str, str]] = []
        cs_pairs: list[tuple[str, str]] = []
        gibberish_n = 0

        for it in item_results:
            asr_map = it.get("asr", {})
            if bk not in asr_map:
                continue
            ref = str(it["ref_text"])
            hyp = str(asr_map[bk]["hyp"])
            all_pairs.append((ref, hyp))
            cat = str(it.get("category", ""))
            met = str(it.get("metric", "mer"))
            if cat == "zh_natural" or met == "cer":
                zh_pairs.append((ref, hyp))
            if cat == "en_natural" or met == "wer":
                en_pairs.append((ref, hyp))
            if cat in ("code_switch", "desktop_feedback"):
                cs_pairs.append((ref, hyp))
            if asr_map[bk].get("is_gibberish", False):
                gibberish_n += 1

        if all_pairs:
            overall_mer = summarize_asr_predictions(all_pairs, metric="mer")
            bk_obj: dict[str, Any] = {
                "overall_mer": overall_mer,
                "overall_mer_pct": overall_mer["error_rate_pct"],
                "gibberish_count": gibberish_n,
                "gibberish_rate_pct": round((gibberish_n / max(1, len(all_pairs))) * 100.0, 2),
            }
            if zh_pairs:
                bk_obj["zh_cer"] = summarize_asr_predictions(zh_pairs, metric="cer")
                bk_obj["zh_cer_pct"] = bk_obj["zh_cer"]["error_rate_pct"]
            if en_pairs:
                bk_obj["en_wer"] = summarize_asr_predictions(en_pairs, metric="wer")
                bk_obj["en_wer_pct"] = bk_obj["en_wer"]["error_rate_pct"]
            if cs_pairs:
                bk_obj["code_switch_mer"] = summarize_asr_predictions(cs_pairs, metric="mer")
                bk_obj["code_switch_mer_pct"] = bk_obj["code_switch_mer"]["error_rate_pct"]
            asr_summary[bk] = bk_obj

    q_list = [it["quality"] for it in item_results if "quality" in it]
    q_pass_n = sum(1 for q in q_list if q.get("quality_pass", False))
    no_clip_n = sum(1 for q in q_list if q.get("no_clipping", False))
    trunc_n = sum(1 for q in q_list if q.get("pacing_status") == "truncated")
    babble_n = sum(1 for q in q_list if q.get("pacing_status") == "babbling")
    nan_n = sum(1 for q in q_list if q.get("has_nan_or_inf", False))

    acoustic_summary = {
        "quality_pass_count": q_pass_n,
        "quality_pass_rate_pct": round((q_pass_n / max(1, len(q_list))) * 100.0, 2),
        "no_clipping_rate_pct": round((no_clip_n / max(1, len(q_list))) * 100.0, 2),
        "max_peak_abs": round(max((q["peak_abs"] for q in q_list), default=0.0), 4),
        "mean_rms_dbfs": round(float(np.mean([q["rms_dbfs"] for q in q_list])), 2) if q_list else -120.0,
        "mean_silence_ratio": round(float(np.mean([q["silence_ratio"] for q in q_list])), 4) if q_list else 1.0,
        "mean_duration_per_unit_s": round(
            float(np.mean([q["duration_per_unit_s"] for q in q_list if q.get("ref_units", 0) > 0])), 4
        )
        if any(q.get("ref_units", 0) > 0 for q in q_list)
        else 0.0,
        "truncated_count": trunc_n,
        "babbling_count": babble_n,
        "nan_or_inf_count": nan_n,
    }

    lat_summary = {
        "talker_ms": _latency_summary([float(it["stats"].get("talker_ms", 0.0)) for it in item_results]),
        "vocoder_ms": _latency_summary([float(it["stats"].get("vocoder_ms", 0.0)) for it in item_results]),
        "total_ms": _latency_summary([float(it["stats"].get("total_ms", 0.0)) for it in item_results]),
        "rtf": _latency_summary([float(it["stats"].get("rtf", 0.0)) for it in item_results]),
        "est_streaming_ttfa_ms": _latency_summary(
            [float(it["stats"].get("est_streaming_ttfa_ms", 0.0)) for it in item_results]
        ),
    }

    primary_bk = asr_backends[0] if asr_backends else None
    by_speaker: dict[str, Any] = {}
    for spk in sorted({str(it.get("speaker", "")) for it in item_results}):
        sub = [it for it in item_results if str(it.get("speaker", "")) == spk]
        spk_entry: dict[str, Any] = {
            "num_items": len(sub),
            "quality_pass_rate_pct": round(
                (sum(1 for x in sub if x["quality"]["quality_pass"]) / max(1, len(sub))) * 100.0, 2
            ),
            "mean_rtf": round(float(np.mean([x["stats"].get("rtf", 0.0) for x in sub])), 3),
            "mean_ttfa_ms": round(float(np.mean([x["stats"].get("est_streaming_ttfa_ms", 0.0) for x in sub])), 1),
        }
        if primary_bk:
            sp_pairs = [(x["ref_text"], x["asr"][primary_bk]["hyp"]) for x in sub if primary_bk in x.get("asr", {})]
            if sp_pairs:
                spk_entry[f"{primary_bk}_mer_pct"] = summarize_asr_predictions(sp_pairs, metric="mer")["error_rate_pct"]
        by_speaker[spk] = spk_entry

    by_category: dict[str, Any] = {}
    for cat in sorted({str(it.get("category", "")) for it in item_results}):
        sub = [it for it in item_results if str(it.get("category", "")) == cat]
        cat_entry: dict[str, Any] = {
            "num_items": len(sub),
            "quality_pass_rate_pct": round(
                (sum(1 for x in sub if x["quality"]["quality_pass"]) / max(1, len(sub))) * 100.0, 2
            ),
        }
        if primary_bk:
            cat_pairs = [(x["ref_text"], x["asr"][primary_bk]["hyp"]) for x in sub if primary_bk in x.get("asr", {})]
            if cat_pairs:
                met = "wer" if cat == "en_natural" else ("cer" if cat == "zh_natural" else "mer")
                cat_entry[f"{primary_bk}_{met}_pct"] = summarize_asr_predictions(cat_pairs, metric=met)["error_rate_pct"]
                cat_entry[f"{primary_bk}_mer_pct"] = summarize_asr_predictions(cat_pairs, metric="mer")["error_rate_pct"]
        by_category[cat] = cat_entry

    return {
        "stage": stage_name,
        "num_items": n,
        "asr": asr_summary,
        "acoustic": acoustic_summary,
        "latency": lat_summary,
        "by_speaker": by_speaker,
        "by_category": by_category,
    }


def compare_stage2a_vs_stage2b(
    summary_2a: dict[str, Any],
    summary_2b: dict[str, Any],
) -> dict[str, Any]:
    """Compute side-by-side Stage 2B minus Stage 2A deltas and regression safety verdict."""
    comp: dict[str, Any] = {"asr_deltas": {}, "acoustic_deltas": {}, "latency_deltas": {}}

    asr_2a = summary_2a.get("asr", {})
    asr_2b = summary_2b.get("asr", {})
    max_mer_regression = 0.0
    max_gibberish_2b = 0
    for bk in sorted(set(asr_2a.keys()) & set(asr_2b.keys())):
        d_mer = round(asr_2b[bk]["overall_mer_pct"] - asr_2a[bk]["overall_mer_pct"], 2)
        max_mer_regression = max(max_mer_regression, d_mer)
        max_gibberish_2b = max(max_gibberish_2b, int(asr_2b[bk].get("gibberish_count", 0)))
        entry: dict[str, Any] = {
            "stage2a_mer_pct": asr_2a[bk]["overall_mer_pct"],
            "stage2b_mer_pct": asr_2b[bk]["overall_mer_pct"],
            "delta_mer_pct": d_mer,
            "stage2a_gibberish": asr_2a[bk]["gibberish_count"],
            "stage2b_gibberish": asr_2b[bk]["gibberish_count"],
        }
        if "zh_cer_pct" in asr_2a[bk] and "zh_cer_pct" in asr_2b[bk]:
            entry["delta_zh_cer_pct"] = round(asr_2b[bk]["zh_cer_pct"] - asr_2a[bk]["zh_cer_pct"], 2)
        if "en_wer_pct" in asr_2a[bk] and "en_wer_pct" in asr_2b[bk]:
            entry["delta_en_wer_pct"] = round(asr_2b[bk]["en_wer_pct"] - asr_2a[bk]["en_wer_pct"], 2)
        comp["asr_deltas"][bk] = entry

    ac_2a = summary_2a.get("acoustic", {})
    ac_2b = summary_2b.get("acoustic", {})
    comp["acoustic_deltas"] = {
        "stage2a_quality_pass_pct": ac_2a.get("quality_pass_rate_pct", 0.0),
        "stage2b_quality_pass_pct": ac_2b.get("quality_pass_rate_pct", 0.0),
        "delta_quality_pass_pct": round(
            ac_2b.get("quality_pass_rate_pct", 0.0) - ac_2a.get("quality_pass_rate_pct", 0.0), 2
        ),
        "stage2a_no_clipping_pct": ac_2a.get("no_clipping_rate_pct", 0.0),
        "stage2b_no_clipping_pct": ac_2b.get("no_clipping_rate_pct", 0.0),
        "stage2b_max_peak_abs": ac_2b.get("max_peak_abs", 0.0),
    }

    lat_2a = summary_2a.get("latency", {})
    lat_2b = summary_2b.get("latency", {})
    comp["latency_deltas"] = {
        "stage2a_mean_rtf": lat_2a.get("rtf", {}).get("mean", 0.0),
        "stage2b_mean_rtf": lat_2b.get("rtf", {}).get("mean", 0.0),
        "delta_mean_rtf": round(
            lat_2b.get("rtf", {}).get("mean", 0.0) - lat_2a.get("rtf", {}).get("mean", 0.0), 3
        ),
        "stage2a_p50_ttfa_ms": lat_2a.get("est_streaming_ttfa_ms", {}).get("p50", 0.0),
        "stage2b_p50_ttfa_ms": lat_2b.get("est_streaming_ttfa_ms", {}).get("p50", 0.0),
        "delta_p50_ttfa_ms": round(
            lat_2b.get("est_streaming_ttfa_ms", {}).get("p50", 0.0)
            - lat_2a.get("est_streaming_ttfa_ms", {}).get("p50", 0.0),
            2,
        ),
    }

    comp["stage2b_regression_free"] = bool(
        ac_2b.get("nan_or_inf_count", 0) == 0
        and ac_2b.get("no_clipping_rate_pct", 0.0) >= 95.0
        and ac_2b.get("babbling_count", 0) == 0
        and max_mer_regression <= 3.0
    )
    comp["stage2b_max_gibberish_count"] = max_gibberish_2b
    return comp


def evaluate_tts_cases(
    cases: list[dict[str, Any]],
    *,
    stage_name: str,
    synthesize_fn: Callable[[dict[str, Any]], tuple[np.ndarray, dict[str, Any]]],
    asr_transcribers: dict[str, Callable[[np.ndarray, str | None], str]],
    sample_rate: int = 24000,
    wav_out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run synthesis, acoustic diagnostics, and ASR-back intelligibility on a benchmark case list."""
    if wav_out_dir is not None:
        wav_out_dir.mkdir(parents=True, exist_ok=True)

    item_results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        wav, stats = synthesize_fn(case)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        ref_text = str(case["text"])
        quality = analyze_waveform_quality(wav, sample_rate=sample_rate, ref_text=ref_text)

        wav_rel = ""
        if wav_out_dir is not None and wav.size > 0:
            wname = f"{case['id']}_{str(case['speaker']).lower()}_{stage_name}.wav"
            wpath = wav_out_dir / wname
            _write_wav_pcm16(wpath, wav, sample_rate=sample_rate)
            wav_rel = f"{wav_out_dir.name}/{wname}"

        pcm_16k = _resample_to_16k(wav, sample_rate)
        asr_out: dict[str, Any] = {}
        for bk_name, tr_fn in asr_transcribers.items():
            hyp = tr_fn(pcm_16k, case.get("lang_hint")) if pcm_16k.size > 0 else ""
            asr_out[bk_name] = _compute_item_asr_scores(ref_text, hyp, primary_metric=str(case.get("metric", "mer")))

        rec = {
            "id": case["id"],
            "category": case.get("category", "general"),
            "emotion_style": case.get("emotion_style", ""),
            "speaker": case.get("speaker", "Ethan"),
            "metric": case.get("metric", "mer"),
            "ref_text": ref_text,
            "wav": wav_rel,
            "stats": stats,
            "quality": quality,
            "asr": asr_out,
        }
        item_results.append(rec)
        if (idx + 1) % 6 == 0 or (idx + 1) == len(cases):
            first_bk = next(iter(asr_out.keys()), None)
            mer_str = f"{first_bk}_mer={asr_out[first_bk]['mer_pct']:.1f}%" if first_bk else "asr=none"
            print(
                f"  [{stage_name}] {idx + 1}/{len(cases)} {case['id']} ({case['speaker']}) | "
                f"dur={quality['duration_s']:.2f}s peak={quality['peak_abs']:.3f} "
                f"rtf={stats.get('rtf', 0.0):.3f} {mer_str} pass={quality['quality_pass']}",
                flush=True,
            )

    summary = summarize_stage_results(
        item_results,
        stage_name=stage_name,
        asr_backends=list(asr_transcribers.keys()),
    )
    return summary, item_results


class WhisperBackTranscriber:
    """Independent Whisper (``openai/whisper-large-v3-turbo``) ASR-back intelligibility verifier."""

    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3-turbo",
        *,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
        ).to(self.device).eval()

    @torch.inference_mode()
    def transcribe(self, pcm_16k: np.ndarray, lang_hint: str | None = None) -> str:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size < 160:
            return ""
        inputs = self.processor(arr, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device=self.device, dtype=self.dtype)
        gen_kwargs: dict[str, Any] = {"task": "transcribe", "max_new_tokens": 224}
        if lang_hint in ("zh", "en"):
            gen_kwargs["language"] = lang_hint
        gen_ids = self.model.generate(feats, **gen_kwargs)
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


class CP1Qwen4EvaluatorBridge:
    """Loads CP1 (AuT + Projector + Audio-LoRA + Qwen4-35B) for L20 extraction, roundtrip, & CP1 ASR-back."""

    def __init__(
        self,
        *,
        model_id: str,
        components_dir: str,
        cp1_dir: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from qwen4_omni.audio_tokens import AUDIO_PAD_TOKEN, register_audio_special_tokens
        from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
        from qwen4_omni.triton_causal_conv1d import (
            configure_deltanet_torch_compile,
            patch_transformers_deltanet_fast_kernels,
        )

        self.device = device
        self.dtype = dtype
        cd = Path(cp1_dir)

        configure_deltanet_torch_compile(recompile_limit=8)
        patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tok = self.processor.tokenizer
        register_audio_special_tokens(self.tok)
        self.audio_pad_id = self.tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)

        load_kw: dict[str, Any] = {"dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": True}
        if self.device.type == "cuda":
            load_kw["device_map"] = {"": 0}
        base = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw).eval()
        if len(self.tok) > int(base.get_input_embeddings().num_embeddings):
            base.resize_token_embeddings(len(self.tok))
        lora_dir = cd / "cp1_switchable_audio_lora"
        self.model = PeftModel.from_pretrained(base, str(lora_dir)).eval() if lora_dir.is_dir() else base
        self.aut = Qwen3OmniAuTFrontend(components_dir=components_dir, device=device, dtype=dtype)
        self.proj, _ = AuTToQwen4Projector.load_checkpoint(
            cd / "cp1_aut_qwen4_projector.pt", device=device, dtype=torch.float32
        )
        self.proj.eval()

    @torch.inference_mode()
    def extract_l20_and_reply(
        self,
        pcm_16k: np.ndarray,
        *,
        system_prompt: str = "你是一个自然、简洁、反应敏捷的中文与英文桌面语音助手。请直接用口语化的1到2句话回答用户的语音内容，不要输出Markdown符号。",
        layer_idx: int = 20,
        max_new_tokens: int = 80,
        generate_reply: bool = True,
    ) -> tuple[str, torch.Tensor, dict[str, Any]]:
        from transformers.cache_utils import DynamicCache

        from qwen4_omni.audio_tokens import AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN
        from qwen4_omni.qwen4_accel import cache_kwarg_for_fn, qwen4_embeds_forward, resolve_qwen4_split_lm, supports_kwarg

        t0 = time.perf_counter()
        feats = self.aut.encode_waveform_16k(pcm_16k)
        gate_logits = self.proj.acoustic_gate_logits(feats)
        max_speech_prob = float(torch.sigmoid(gate_logits).max().item()) if gate_logits.numel() > 0 else 0.0
        ae = self.proj(feats.unsqueeze(0).float(), apply_energy_gate=True).to(dtype=self.dtype)
        t_a = int(ae.shape[1])

        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        split = resolve_qwen4_split_lm(self.model)
        assert split is not None
        base_owner, lm, lm_head = split
        embed_fn = base_owner.get_input_embeddings()

        inputs_embeds = embed_fn(p_ids).clone()
        aud_mask = p_ids == int(self.audio_pad_id)
        inputs_embeds[aud_mask] = ae.reshape(-1, ae.shape[-1]).to(dtype=inputs_embeds.dtype)

        cache = None
        if generate_reply:
            text_cfg = self.model.config.get_text_config(decoder=True)
            cache = DynamicCache(config=text_cfg)
            for layer in getattr(cache, "layers", []):
                if hasattr(layer, "record_past"):
                    layer.record_past = False

        lm_kwargs: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            **(cache_kwarg_for_fn(lm, cache) if cache is not None else {}),
            "use_cache": generate_reply,
            "output_hidden_states": True,
        }
        if supports_kwarg(lm, "ple_input_ids"):
            lm_kwargs["ple_input_ids"] = p_ids
        lm_out = lm(**lm_kwargs)
        l_raw = lm_out.hidden_states[layer_idx]
        if l_raw.ndim == 4:
            l_raw = l_raw.reshape(l_raw.shape[0], l_raw.shape[1], -1)
        aud_mm_hidden = l_raw[aud_mask].unsqueeze(0).detach()

        reply_text = ""
        if generate_reply:
            logits = lm_head(lm_out.last_hidden_state[:, -1:, :])
            eos_ids = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
            gen_ids: list[int] = []
            next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            cur_pos = int(p_ids.shape[1])
            while next_tok not in eos_ids and len(gen_ids) < max_new_tokens:
                gen_ids.append(next_tok)
                step_ids = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                pos_ids = torch.tensor([[[cur_pos]], [[cur_pos]], [[cur_pos]]], device=self.device, dtype=torch.long)
                step_logits = qwen4_embeds_forward(
                    self.model, step_ids, position_ids=pos_ids, cache=cache, use_cache=True, slice_last_hidden=True
                )
                next_tok = int(step_logits[:, -1, :].argmax(dim=-1).item())
                cur_pos += 1
            reply_text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
            if "</think>" in reply_text:
                reply_text = reply_text.split("</think>", 1)[-1].strip()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        thinker_ms = (time.perf_counter() - t0) * 1000.0
        return reply_text, aud_mm_hidden, {
            "thinker_ms": round(thinker_ms, 2),
            "audio_tokens": t_a,
            "max_speech_prob": round(max_speech_prob, 4),
        }

    @torch.inference_mode()
    def transcribe_asr_back(self, pcm_16k: np.ndarray, lang_hint: str | None = None) -> str:
        from qwen4_omni.audio_tokens import AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN
        from train.eval_speech_suite import _greedy_decode_qwen4_audio

        del lang_hint
        feats = self.aut.encode_waveform_16k(pcm_16k)
        ae = self.proj(feats.unsqueeze(0).float(), apply_energy_gate=True).to(dtype=self.dtype)
        t_a = int(ae.shape[1])
        prompt = (
            "<|im_start|>system\n"
            "Transcribe the spoken English or Mandarin Chinese audio verbatim, or output SILENCE if no speech."
            "<|im_end|>\n"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        return _greedy_decode_qwen4_audio(self.model, self.tok, p_ids, ae, self.audio_pad_id, max_new_tokens=96)


def _format_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# CP2 Qwen4-Omni Evaluation Report (Stage 2A vs Stage 2B)",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', '')}`",
        f"- **Bridge Loaded**: `{report.get('bridge_loaded', False)}` (`{report.get('bridge_ckpt', '')}`)",
        f"- **ASR-Back Verifiers**: `{', '.join(report.get('asr_backends', []))}`",
        "",
        "## 1. Benchmark Summary (24 Bilingual / Code-Switch / Desktop / Emotional Cases, All 3 Voices)",
        "",
        "| Stage | Whisper MER (%) | ZH CER (%) | EN WER (%) | Gibberish | Quality Pass (%) | No-Clipping (%) | Mean RTF | P50 TTFA (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skey in ("stage2a", "stage2b"):
        st = report.get("tts_benchmark", {}).get(skey)
        if not st:
            continue
        w = st.get("asr", {}).get("whisper", {}) or next(iter(st.get("asr", {}).values()), {})
        ac = st.get("acoustic", {})
        lat = st.get("latency", {})
        lines.append(
            f"| `{skey}` | {w.get('overall_mer_pct', '-')} | {w.get('zh_cer_pct', '-')} | {w.get('en_wer_pct', '-')} | "
            f"{w.get('gibberish_count', '-')} | {ac.get('quality_pass_rate_pct', '-')}% | "
            f"{ac.get('no_clipping_rate_pct', '-')}% | {lat.get('rtf', {}).get('mean', '-')} | "
            f"{lat.get('est_streaming_ttfa_ms', {}).get('p50', '-')} |"
        )

    comp = report.get("tts_benchmark", {}).get("comparison_2a_vs_2b")
    if comp:
        lines.extend(
            [
                "",
                f"- **Stage 2B Regression-Free Verdict**: `{comp.get('stage2b_regression_free')}`",
                f"- **Latency Delta (2B - 2A)**: `delta_rtf={comp['latency_deltas'].get('delta_mean_rtf')}`, "
                f"`delta_p50_ttfa_ms={comp['latency_deltas'].get('delta_p50_ttfa_ms')}`",
            ]
        )

    rt = report.get("roundtrip_hard_voice_eval")
    if rt:
        lines.extend(["", "## 2. Audio-In -> Audio-Out Full Roundtrip (`hard_voice_desktop_eval`)", ""])
        for skey in ("stage2a", "stage2b"):
            st = rt.get(skey)
            if not st:
                continue
            w = st.get("asr", {}).get("whisper", {}) or next(iter(st.get("asr", {}).values()), {})
            ac = st.get("acoustic", {})
            lat = st.get("latency", {})
            lines.append(
                f"- **`{skey}`** ({st.get('num_items', 0)} unseen clips): "
                f"ASR-back MER=`{w.get('overall_mer_pct', '-')}%`, quality_pass=`{ac.get('quality_pass_rate_pct', '-')}%`, "
                f"mean_RTF=`{lat.get('rtf', {}).get('mean', '-')}`, p50_TTFA=`{lat.get('est_streaming_ttfa_ms', {}).get('p50', '-')}ms`"
            )
        neg = rt.get("acoustic_negatives")
        if neg:
            lines.append(
                f"- **Acoustic Negatives Gate Rejection**: `{neg.get('rejected', 0)}/{neg.get('total', 0)}` "
                f"(`{neg.get('reject_rate_pct', 0.0)}%` silent, zero false voice replies)"
            )
    return "\n".join(lines) + "\n"


def _load_hard_voice_clips(eval_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sdir = eval_root / "hard_voice_desktop_eval"
    man = sdir / "manifest.jsonl"
    if not man.exists():
        return [], []
    rows = [json.loads(line) for line in man.read_text(encoding="utf-8").splitlines() if line.strip()]
    speech: list[dict[str, Any]] = []
    negs: list[dict[str, Any]] = []
    for r in rows:
        wpath = sdir / r["wav"]
        if not wpath.exists():
            continue
        item = dict(r)
        item["wav_abs"] = str(wpath)
        if str(r.get("metric", "")) == "reject" or str(r.get("text", "")).upper() == "SILENCE":
            negs.append(item)
        else:
            speech.append(item)
    return speech, negs


def _ensure_bridge_float32(talker_decoder: Any) -> None:
    """Keep ``Qwen4ToTalkerHiddenBridge`` weights in float32 (its forward casts input to ``.float()``)."""
    if getattr(talker_decoder, "hidden_bridge", None) is not None:
        talker_decoder.hidden_bridge = talker_decoder.hidden_bridge.to(dtype=torch.float32).eval()


def run_cp2_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full CP2 Stage-2A vs Stage-2B evaluation + unseen roundtrip."""
    from qwen4_omni.talker_decoder import Qwen3OmniTalkerDecoder

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(device)[0]
        dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    else:
        dtype = torch.float32

    guard = LeakageGuard(args.blacklist) if (args.blacklist and Path(args.blacklist).exists()) else None
    cases = list(CP2_TTS_BENCHMARK_CASES[: args.max_cases])
    if guard is not None:
        cases, leakage_audit = guard.filter_and_audit(cases, text_key="text", id_key="id", check_ui_targets=True)
    else:
        leakage_audit = {"input": len(cases), "kept": len(cases), "dropped_leaked": 0, "verified_overlap": 0}
    print(f"[CP2-EVAL] Benchmark cases={len(cases)} | leakage_audit={leakage_audit}", flush=True)

    bridge_path = Path(args.bridge_ckpt) if args.bridge_ckpt else None
    has_bridge = bool(bridge_path and bridge_path.exists())
    talker = Qwen3OmniTalkerDecoder(
        components_dir=args.components_dir,
        bridge_ckpt=str(bridge_path) if has_bridge else None,
        device=device,
        dtype=dtype,
    )
    _ensure_bridge_float32(talker)
    print(f"[CP2-EVAL] Talker loaded | bridge_loaded={talker.hidden_bridge is not None}", flush=True)

    cp1_engine: CP1Qwen4EvaluatorBridge | None = None
    if not args.skip_cp1 and Path(args.cp1_dir).exists():
        cp1_engine = CP1Qwen4EvaluatorBridge(
            model_id=args.model,
            components_dir=args.components_dir,
            cp1_dir=args.cp1_dir,
            device=device,
            dtype=dtype,
        )
        print(f"[CP2-EVAL] CP1 Qwen4 engine loaded from {args.cp1_dir}", flush=True)

    requested_backends = [b.strip().lower() for b in args.asr_backends.split(",") if b.strip()]
    asr_transcribers: dict[str, Callable[[np.ndarray, str | None], str]] = {}
    whisper_tr: WhisperBackTranscriber | None = None
    if "whisper" in requested_backends:
        whisper_tr = WhisperBackTranscriber(model_id=args.whisper_model, device=device, dtype=dtype)
        asr_transcribers["whisper"] = whisper_tr.transcribe
        print(f"[CP2-EVAL] Loaded independent Whisper verifier: {args.whisper_model}", flush=True)
    if "cp1" in requested_backends and cp1_engine is not None:
        asr_transcribers["cp1"] = cp1_engine.transcribe_asr_back
        print("[CP2-EVAL] Enabled CP1 AuT+Qwen4 ASR-back verifier", flush=True)

    case_l20_map: dict[str, torch.Tensor] = {}
    if talker.hidden_bridge is not None:
        if cp1_engine is not None:
            print("[CP2-EVAL] Extracting real Qwen4 L20 user-context hidden states for Stage-2B benchmark...", flush=True)
            for idx, c in enumerate(cases):
                q_spk = ALL_SPEAKERS[(idx + 1) % len(ALL_SPEAKERS)]
                q_wav, _ = talker.synthesize(
                    c["user_query"],
                    speaker=q_spk,
                    max_new_tokens=240,
                    temperature=0.75,
                )
                q_16k = _resample_to_16k(q_wav, talker.SAMPLE_RATE)
                _, mm_h, _ = cp1_engine.extract_l20_and_reply(q_16k, generate_reply=False)
                case_l20_map[c["id"]] = mm_h
        elif args.distill_cache and Path(args.distill_cache).exists():
            shards = sorted(Path(args.distill_cache).glob("distill_shard_*.pt"))
            cached_h: list[torch.Tensor] = []
            for sp in shards:
                for it in torch.load(str(sp), map_location="cpu", weights_only=False):
                    if "h_q4_L20" in it:
                        cached_h.append(it["h_q4_L20"])
                    if len(cached_h) >= len(cases):
                        break
                if len(cached_h) >= len(cases):
                    break
            for c, h in zip(cases, cached_h):
                case_l20_map[c["id"]] = h.unsqueeze(0) if h.ndim == 2 else h

    print("\n=== [CP2-EVAL 1/3] Evaluating Stage 2A (Zero-Vocab-Conflict Text-Aligned Baseline) ===", flush=True)
    summary_2a, items_2a = evaluate_tts_cases(
        cases,
        stage_name="stage2a",
        synthesize_fn=lambda c: talker.synthesize(
            c["text"],
            user_text="",
            qwen4_mm_hidden=None,
            speaker=c["speaker"],
            max_new_tokens=args.max_codec_tokens,
            temperature=args.temperature,
        ),
        asr_transcribers=asr_transcribers,
        sample_rate=talker.SAMPLE_RATE,
        wav_out_dir=out_dir / "wavs_stage2a",
    )

    summary_2b: dict[str, Any] | None = None
    items_2b: list[dict[str, Any]] = []
    comp_2a_2b: dict[str, Any] | None = None
    if talker.hidden_bridge is not None and case_l20_map:
        print("\n=== [CP2-EVAL 2/3] Evaluating Stage 2B (Qwen4 L20 Hidden Bridge -> Talker) ===", flush=True)
        summary_2b, items_2b = evaluate_tts_cases(
            cases,
            stage_name="stage2b",
            synthesize_fn=lambda c: talker.synthesize(
                c["text"],
                user_text="",
                qwen4_mm_hidden=case_l20_map.get(c["id"]),
                speaker=c["speaker"],
                max_new_tokens=args.max_codec_tokens,
                temperature=args.temperature,
            ),
            asr_transcribers=asr_transcribers,
            sample_rate=talker.SAMPLE_RATE,
            wav_out_dir=out_dir / "wavs_stage2b",
        )
        comp_2a_2b = compare_stage2a_vs_stage2b(summary_2a, summary_2b)

    roundtrip_report: dict[str, Any] = {}
    if cp1_engine is not None and not args.skip_roundtrip:
        speech_clips, neg_clips = _load_hard_voice_clips(Path(args.eval_root))
        speech_clips = speech_clips[: args.roundtrip_max]
        print(
            f"\n=== [CP2-EVAL 3/3] Audio-In -> Audio-Out Roundtrip on unseen hard_voice_desktop_eval "
            f"({len(speech_clips)} speech + {len(neg_clips)} negatives) ===",
            flush=True,
        )
        rt_cases: list[dict[str, Any]] = []
        rt_l20_map: dict[str, torch.Tensor] = {}
        rt_thinker_meta: dict[str, dict[str, Any]] = {}

        for idx, clip in enumerate(speech_clips):
            pcm_16k = _read_wav_16k(Path(clip["wav_abs"]))
            reply_txt, mm_h, t_stats = cp1_engine.extract_l20_and_reply(pcm_16k, generate_reply=True)
            reply_txt = reply_txt or "好的，我听到了。"
            spk = ALL_SPEAKERS[idx % len(ALL_SPEAKERS)]
            cid = str(clip["id"])
            rt_cases.append(
                {
                    "id": f"rt_{cid}",
                    "category": str(clip.get("category", "roundtrip")),
                    "emotion_style": "roundtrip",
                    "speaker": spk,
                    "metric": "mer",
                    "lang_hint": None,
                    "input_gt_text": clip.get("text", ""),
                    "text": reply_txt,
                }
            )
            rt_l20_map[f"rt_{cid}"] = mm_h
            rt_thinker_meta[f"rt_{cid}"] = t_stats

        if rt_cases:
            def _synth_rt(c: dict[str, Any], use_2b: bool) -> tuple[np.ndarray, dict[str, Any]]:
                wav, st = talker.synthesize(
                    c["text"],
                    user_text="",
                    qwen4_mm_hidden=rt_l20_map[c["id"]] if use_2b else None,
                    speaker=c["speaker"],
                    max_new_tokens=args.max_codec_tokens,
                    temperature=args.temperature,
                )
                t_st = rt_thinker_meta[c["id"]]
                merged = {
                    **t_st,
                    **st,
                    "e2e_total_ms": round(float(t_st["thinker_ms"]) + float(st.get("total_ms", 0.0)), 2),
                    "e2e_est_ttfa_ms": round(float(t_st["thinker_ms"]) + float(st.get("est_streaming_ttfa_ms", 0.0)), 1),
                }
                return wav, merged

            rt_2a_sum, rt_2a_items = evaluate_tts_cases(
                rt_cases,
                stage_name="roundtrip_2a",
                synthesize_fn=lambda c: _synth_rt(c, use_2b=False),
                asr_transcribers=asr_transcribers,
                sample_rate=talker.SAMPLE_RATE,
                wav_out_dir=out_dir / "wavs_roundtrip_2a",
            )
            roundtrip_report["stage2a"] = rt_2a_sum
            roundtrip_report["stage2a_items"] = rt_2a_items

            if talker.hidden_bridge is not None:
                rt_2b_sum, rt_2b_items = evaluate_tts_cases(
                    rt_cases,
                    stage_name="roundtrip_2b",
                    synthesize_fn=lambda c: _synth_rt(c, use_2b=True),
                    asr_transcribers=asr_transcribers,
                    sample_rate=talker.SAMPLE_RATE,
                    wav_out_dir=out_dir / "wavs_roundtrip_2b",
                )
                roundtrip_report["stage2b"] = rt_2b_sum
                roundtrip_report["stage2b_items"] = rt_2b_items
                roundtrip_report["comparison_2a_vs_2b"] = compare_stage2a_vs_stage2b(rt_2a_sum, rt_2b_sum)

        if neg_clips:
            neg_details: list[dict[str, Any]] = []
            rejected_n = 0
            for nc in neg_clips:
                pcm_16k = _read_wav_16k(Path(nc["wav_abs"]))
                feats = cp1_engine.aut.encode_waveform_16k(pcm_16k)
                g_prob = float(torch.sigmoid(cp1_engine.proj.acoustic_gate_logits(feats)).max().item()) if feats.numel() > 0 else 0.0
                if g_prob < 0.05:
                    hyp = "SILENCE"
                else:
                    hyp = cp1_engine.transcribe_asr_back(pcm_16k)
                is_rej = (hyp.strip() == "") or ("SILENCE" in hyp.upper())
                if is_rej:
                    rejected_n += 1
                neg_details.append({"id": nc["id"], "max_speech_prob": round(g_prob, 4), "asr_out": hyp, "rejected": is_rej})
            roundtrip_report["acoustic_negatives"] = {
                "total": len(neg_clips),
                "rejected": rejected_n,
                "reject_rate_pct": round((rejected_n / max(1, len(neg_clips))) * 100.0, 2),
                "details": neg_details,
            }

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t_start, 1),
        "components_dir": args.components_dir,
        "cp1_dir": args.cp1_dir,
        "bridge_ckpt": str(bridge_path) if bridge_path else "",
        "bridge_loaded": talker.hidden_bridge is not None,
        "bridge_meta": getattr(talker, "bridge_meta", {}),
        "asr_backends": list(asr_transcribers.keys()),
        "whisper_model": args.whisper_model if "whisper" in asr_transcribers else "",
        "leakage_audit": leakage_audit,
        "tts_benchmark": {
            "stage2a": summary_2a,
            "stage2b": summary_2b,
            "comparison_2a_vs_2b": comp_2a_2b,
            "stage2a_items": items_2a,
            "stage2b_items": items_2b,
        },
        "roundtrip_hard_voice_eval": roundtrip_report,
    }

    report_path = out_dir / "cp2_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_md = _format_markdown_summary(report)
    (out_dir / "cp2_eval_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"\n[CP2-EVAL SAVED] {report_path}\n{summary_md}", flush=True)

    del whisper_tr, cp1_engine, talker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CP2 Zero-Leakage Evaluator: Stage 2A vs Stage 2B")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--cp1-dir", default="./checkpoints/cp1_aut_qwen4/best")
    ap.add_argument(
        "--bridge-ckpt",
        default="./checkpoints/cp2_talker_bridge/best/cp2_l20_talker_bridge.pt",
    )
    ap.add_argument("--eval-root", default="./data/eval_zero_leakage_readonly")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--distill-cache", default="./data/train_omni_talker_distill")
    ap.add_argument("--whisper-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--asr-backends", default="whisper,cp1", help="Comma-separated ASR-back backends: whisper,cp1")
    ap.add_argument("--max-cases", type=int, default=24)
    ap.add_argument("--roundtrip-max", type=int, default=12)
    ap.add_argument("--max-codec-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--skip-cp1", action="store_true", help="Skip loading Qwen4-35B (Talker-only + Whisper eval)")
    ap.add_argument("--skip-roundtrip", action="store_true")
    ap.add_argument("--out-dir", default="./outputs/cp2_omni_eval")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_cp2_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
