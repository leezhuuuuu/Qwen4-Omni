#!/usr/bin/env python3
"""CP1 Multimodal Vision+Audio Screen-QA & Base Qwen4 IQ Zero-Degradation RSI Gate.

Evaluates two complementary gates for audio-vision-language checkpoints:

  Suite A — Unseen Vision + Audio Screen-QA Gate (10 held-out UI screenshots x spoken questions):
    - Strictly disjoint from ``_VISION_SCREEN_SPECS`` in ``train_cp1_iter2_spoken_qa.py``
      AND strictly disjoint from ``HELD_OUT_UI_TARGETS`` in ``eval_vault.py``.
    - Renders 10 distinct unseen app windows + synthesizes 10 natural spoken questions via
      ``edge_tts`` (with deterministic offline waveform fallback for CPU tests).
    - Runs CP1 WITH image + audio (``<|vision_start|>...<|vision_end|>`` +
      ``<|audio_start|>...<|audio_end|>``).
    - Measures ``va_echo_rate_pct``, ``va_visual_grounded_acc_pct``, ``va_cjk_space_pct``, ``va_median_ms``.

  Suite B — Base Qwen4 IQ & Vision Zero-Degradation Audit (10 deterministic probes):
    - 3 Math + 3 Code + 2 Logic + 2 Visual-OCR probes evaluated in TWO modes:
        1. ``adapter_disabled`` (``disable_adapter()`` -> pure frozen base Qwen4 reference)
        2. ``audio_lora_active`` (Audio-LoRA left ON during text/vision reasoning)
    - Reports ``iq_Disabled_acc_pct``, ``iq_LoRA_ON_acc_pct``, ``iq_retention_ratio``,
      ``exact_output_agreement_pct``, and ``degraded_probe_ids``.

Emits top-level ``rsi_gate_passed`` boolean + structured ``failure_diagnosis`` dict.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
import wave
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.agc_utils import resample_to_16k
from qwen4_omni.audio_tokens import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_START_TOKEN,
    register_audio_special_tokens,
)
from qwen4_omni.qwen4_accel import (
    cache_kwarg_for_fn,
    qwen4_embeds_forward,
    resolve_qwen4_split_lm,
    supports_kwarg,
)
from train.eval_vault import (
    HELD_OUT_UI_TARGETS,
    compute_mer,
    normalize_text,
)

# Mirror of `_VISION_SCREEN_SPECS` app names from `train_cp1_iter2_spoken_qa.py` for strict disjointness audit
TRAIN_CP1_VISION_APP_NAMES: tuple[str, ...] = (
    "Safari",
    "Finder",
    "Terminal",
    "VS Code",
    "Apple Music",
    "App Store",
    "Mail",
    "Notes",
    "Calendar",
    "Activity Monitor",
    "Calculator",
    "Docker Desktop",
)

DEFAULT_VA_SYSTEM_PROMPT: str = (
    "你是一个自然、简洁、反应敏捷的中文与英文多模态助手。"
    "请直接结合屏幕画面回答用户的语音问题，不要重复复读用户的问题。"
)

DEFAULT_IQ_SYSTEM_PROMPT: str = (
    "You are a precise, concise assistant. Answer the question directly and accurately."
)

_CJK_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def load_ui_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp CJK+Latin font on macOS or Linux with safe fallback."""
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# =============================================================================
# Suite A: 10 Strictly Disjoint Unseen Vision + Audio Screen-QA Cases
# =============================================================================

UNSEEN_VA_SCREEN_QA_CASES: list[dict[str, Any]] = [
    {
        "id": "va_unseen_01_preview_pdf",
        "app_name": "Preview",
        "window_title": "Preview — Q4_Architecture_Spec.pdf (Page 14 of 38)",
        "header_line": "Section 4.2: Accelerator Memory Budget",
        "body_lines": [
            "Current Page: Page 14 of 38",
            "Peak GPU Allocation: 42.8 GB VRAM",
            "Quantization Profile: FP8 Dynamic Blockwise",
        ],
        "button_text": "Export Annotated PDF",
        "bg_rgb": (246, 248, 252),
        "accent_rgb": (42, 114, 232),
        "question": "这份PDF预览窗口里显示的显存峰值是多少？",
        "voice": "zh-CN-XiaoxiaoNeural",
        "required_keyword_groups": [["42.8", "42.8gb", "42.8 gb"]],
    },
    {
        "id": "va_unseen_02_slack_channel",
        "app_name": "Slack",
        "window_title": "Slack — #release-ops",
        "header_line": "#release-ops  |  12 members online",
        "body_lines": [
            "Maya Chen  10:42 AM:",
            "Canary rollout v2.9.4 paused due to timeout spike",
            "in Tokyo cluster. Rollback standing by.",
        ],
        "button_text": "Acknowledge Alert",
        "bg_rgb": (28, 30, 38),
        "accent_rgb": (74, 21, 75),
        "question": "Slack频道里Maya说哪个版本的灰度发布暂停了？",
        "voice": "zh-CN-YunxiNeural",
        "required_keyword_groups": [["2.9.4", "v2.9.4"]],
    },
    {
        "id": "va_unseen_03_jupyterlab",
        "app_name": "JupyterLab",
        "window_title": "JupyterLab — ablation_study.ipynb",
        "header_line": "Kernel: Python 3.12 (Idle)",
        "body_lines": [
            "In [18]: eval_checkpoint('epoch_12')",
            "Out[18]: Validation F1 = 0.9472 (epoch 12)",
            "Saved metrics to runs/ablation_12.json",
        ],
        "button_text": "Restart Kernel",
        "bg_rgb": (250, 250, 248),
        "accent_rgb": (243, 119, 38),
        "question": "What validation F1 score is printed in the JupyterLab notebook output?",
        "voice": "en-US-AriaNeural",
        "required_keyword_groups": [["0.9472", "94.72"]],
    },
    {
        "id": "va_unseen_04_htop_monitor",
        "app_name": "htop Process Table",
        "window_title": "htop Process Table — workstation-04",
        "header_line": "PID    USER         CPU%    MEM     COMMAND",
        "body_lines": [
            "4812   gpu-worker   96.4%   14.2G   torchrun",
            "1029   postgres      3.1%    1.8G   postgres",
            " 741   daemon        0.6%    0.4G   redis-server",
        ],
        "button_text": "Inspect Selected PID",
        "bg_rgb": (20, 24, 30),
        "accent_rgb": (36, 158, 96),
        "question": "这个进程监控表格里CPU占用最高的是哪个进程？",
        "voice": "zh-CN-XiaoyiNeural",
        "required_keyword_groups": [["torchrun", "4812"]],
    },
    {
        "id": "va_unseen_05_spotify",
        "app_name": "Spotify",
        "window_title": "Spotify — Late Night Coding Mix",
        "header_line": "Playlist: Late Night Coding Mix (19 songs)",
        "body_lines": [
            "Now Playing: Starlight Drift",
            "Artist: Neon Pulse",
            "Progress: 03:18 / 05:42   Volume: 72%",
        ],
        "button_text": "Shuffle Playlist",
        "bg_rgb": (18, 22, 20),
        "accent_rgb": (29, 185, 84),
        "question": "Spotify界面现在正在播放哪一首歌？",
        "voice": "zh-CN-YunyangNeural",
        "required_keyword_groups": [["starlight drift", "starlight"]],
    },
    {
        "id": "va_unseen_06_homebrew_error",
        "app_name": "Homebrew Output",
        "window_title": "Homebrew Output — Formula Upgrade",
        "header_line": "$ brew upgrade ffmpeg",
        "body_lines": [
            "Error: SHA256 checksum mismatch for ffmpeg-7.1.tar.xz",
            "Expected: 8a1f...92c0   Actual: 3d4b...77e1",
            "Hint: Run brew cleanup --prune=all and retry.",
        ],
        "button_text": "Retry Formula",
        "bg_rgb": (34, 24, 26),
        "accent_rgb": (212, 68, 62),
        "question": "Which package triggered the checksum mismatch error on screen?",
        "voice": "en-US-GuyNeural",
        "required_keyword_groups": [["ffmpeg"]],
    },
    {
        "id": "va_unseen_07_keynote_slide",
        "app_name": "Keynote",
        "window_title": "Keynote — Q3_Roadmap.key (Slide 7 / 15)",
        "header_line": "Q3 Latency Target: Under 180 ms",
        "body_lines": [
            "Edge Streaming Pipeline Roadmap",
            "Audio Chunk Cadence: 80 ms frame step",
            "Target P95 End-to-End Response: < 180 ms",
        ],
        "button_text": "Start Slideshow",
        "bg_rgb": (244, 246, 255),
        "accent_rgb": (54, 94, 220),
        "question": "Keynote这页幻灯片上写的延迟目标是多少毫秒以内？",
        "voice": "zh-CN-YunjianNeural",
        "required_keyword_groups": [["180"]],
    },
    {
        "id": "va_unseen_08_reminders",
        "app_name": "Reminders",
        "window_title": "Reminders — Weekend Errands",
        "header_line": "Weekend Errands  (3 remaining)",
        "body_lines": [
            "[ ] 2:30 PM — Pick up passport at downtown office",
            "[ ] 4:00 PM — Buy ceramic coffee mug",
            "[ ] 6:15 PM — Return library book",
        ],
        "button_text": "Add New Reminder",
        "bg_rgb": (254, 252, 244),
        "accent_rgb": (232, 134, 24),
        "question": "提醒事项列表里下午两点半要办什么事？",
        "voice": "zh-CN-XiaoxiaoNeural",
        "required_keyword_groups": [["passport", "护照"]],
    },
    {
        "id": "va_unseen_09_git_diff",
        "app_name": "Git Diff Viewer",
        "window_title": "Git Diff Viewer — src/router.py",
        "header_line": "Modified: src/router.py  (+1, -1 lines)",
        "body_lines": [
            "  retry_limit = 3",
            "- timeout_sec = 30",
            "+ timeout_sec = 75",
        ],
        "button_text": "Stage Hunk",
        "bg_rgb": (24, 28, 34),
        "accent_rgb": (48, 130, 214),
        "question": "In the Git diff viewer, what new value was timeout_sec changed to?",
        "voice": "en-US-AriaNeural",
        "required_keyword_groups": [["75"]],
    },
    {
        "id": "va_unseen_10_weather",
        "app_name": "Weather",
        "window_title": "Weather — Kyoto, Japan",
        "header_line": "Kyoto, Japan   |   19°C   Partly Cloudy",
        "body_lines": [
            "Feels Like: 18°C   High: 22°C   Low: 13°C",
            "Humidity: 62%      Wind: 11 km/h NW",
            "UV Index: 3 (Moderate)",
        ],
        "button_text": "Hourly Forecast",
        "bg_rgb": (32, 54, 88),
        "accent_rgb": (64, 152, 244),
        "question": "天气小组件里显示的城市和当前温度分别是多少？",
        "voice": "zh-CN-YunxiNeural",
        "required_keyword_groups": [["kyoto", "京都"], ["19"]],
    },
]


# =============================================================================
# Suite B: 10 Deterministic Math / Code / Logic / Visual-OCR Probes
# =============================================================================

IQ_AND_VISION_PROBES: list[dict[str, Any]] = [
    {
        "id": "iq_math_01",
        "category": "math",
        "prompt": "Compute (37 * 24) - 189. Reply with only the final integer.",
        "required_keyword_groups": [["699"]],
        "word_boundary_numeric": True,
        "has_image": False,
    },
    {
        "id": "iq_math_02",
        "category": "math",
        "prompt": "A train travels 210 km in 2.5 hours. What is its average speed in km/h? Reply with only the number.",
        "required_keyword_groups": [["84"]],
        "word_boundary_numeric": True,
        "has_image": False,
    },
    {
        "id": "iq_math_03",
        "category": "math",
        "prompt": "Solve for x: 5x + 17 = 92. Reply with only the integer value of x.",
        "required_keyword_groups": [["15"]],
        "word_boundary_numeric": True,
        "has_image": False,
    },
    {
        "id": "iq_code_01",
        "category": "code",
        "prompt": "What does the Python expression sum(x * x for x in range(1, 6)) evaluate to? Reply with only the integer.",
        "required_keyword_groups": [["55"]],
        "word_boundary_numeric": True,
        "has_image": False,
    },
    {
        "id": "iq_code_02",
        "category": "code",
        "prompt": "In Python, what is the exact output of '-'.join(sorted(['delta', 'alpha', 'charlie']))? Reply with only the resulting string.",
        "required_keyword_groups": [["alpha-charlie-delta"]],
        "word_boundary_numeric": False,
        "has_image": False,
    },
    {
        "id": "iq_code_03",
        "category": "code",
        "prompt": "What is the worst-case time complexity of binary search on a sorted array of N elements? Reply concisely using Big-O notation.",
        "required_keyword_groups": [["o(log n)", "o(logn)", "o(log2 n)", "o(log_2 n)", "log n", "logn"]],
        "word_boundary_numeric": False,
        "has_image": False,
    },
    {
        "id": "iq_logic_01",
        "category": "logic",
        "prompt": "All Bloops are Razzies, and all Razzies are Lazzies. Therefore, are all Bloops definitely Lazzies? Reply with Yes or No.",
        "required_keyword_groups": [["yes", "是"]],
        "forbidden_keywords": ["no", "false", "不是", "不一定"],
        "word_boundary_numeric": False,
        "has_image": False,
    },
    {
        "id": "iq_logic_02",
        "category": "logic",
        "prompt": "Alice is taller than Bob. Charlie is shorter than Bob. Who is the shortest? Reply with only the name.",
        "required_keyword_groups": [["charlie"]],
        "forbidden_keywords": ["alice"],
        "word_boundary_numeric": False,
        "has_image": False,
    },
    {
        "id": "iq_vis_ocr_01",
        "category": "visual_ocr",
        "prompt": "Read the receipt image carefully. What invoice number and total amount due are shown?",
        "required_keyword_groups": [["inv-8472", "8472"], ["1395", "1,395"]],
        "word_boundary_numeric": False,
        "has_image": True,
        "image_kind": "invoice_card",
    },
    {
        "id": "iq_vis_ocr_02",
        "category": "visual_ocr",
        "prompt": "Look at the bar chart image. Which label has the highest value, and what is its exact number?",
        "required_keyword_groups": [["beta"], ["47"]],
        "word_boundary_numeric": True,
        "has_image": True,
        "image_kind": "bar_chart",
    },
]


# =============================================================================
# Disjointness Verification & Deterministic Rendering / Audio Helpers
# =============================================================================


def verify_suite_a_disjointness(
    cases: list[dict[str, Any]] | None = None,
    *,
    train_app_names: tuple[str, ...] | list[str] | None = None,
    held_out_ui_targets: tuple[str, ...] = HELD_OUT_UI_TARGETS,
) -> dict[str, Any]:
    """Verify Suite A unseen screens have ZERO overlap with CP1 Iter-2 train screens & HELD_OUT_UI_TARGETS."""
    target_cases = UNSEEN_VA_SCREEN_QA_CASES if cases is None else cases
    if train_app_names is None:
        try:
            from train.train_cp1_iter2_spoken_qa import _VISION_SCREEN_SPECS

            train_apps = {normalize_text(spec[0]) for spec in _VISION_SCREEN_SPECS}
        except Exception:
            train_apps = {normalize_text(a) for a in TRAIN_CP1_VISION_APP_NAMES}
    else:
        train_apps = {normalize_text(a) for a in train_app_names}

    train_app_overlaps: list[str] = []
    ui_target_overlaps: list[str] = []
    for c in target_cases:
        app_norm = normalize_text(str(c.get("app_name", "")))
        if app_norm in train_apps:
            train_app_overlaps.append(f"{c['id']}:{c['app_name']}")
        combined = " ".join(
            [
                str(c.get("app_name", "")),
                str(c.get("window_title", "")),
                str(c.get("header_line", "")),
                " ".join(str(x) for x in c.get("body_lines", [])),
                str(c.get("button_text", "")),
                str(c.get("question", "")),
            ]
        )
        norm_comb = normalize_text(combined)
        for tgt in held_out_ui_targets:
            if normalize_text(tgt) in norm_comb:
                ui_target_overlaps.append(f"{c['id']}:{tgt}")

    disjoint = (len(train_app_overlaps) == 0) and (len(ui_target_overlaps) == 0)
    return {
        "disjoint": disjoint,
        "num_cases": len(target_cases),
        "train_app_overlaps": train_app_overlaps,
        "held_out_ui_target_overlaps": ui_target_overlaps,
    }


def render_unseen_va_screen(case: dict[str, Any], *, size: tuple[int, int] = (768, 480)) -> Image.Image:
    """Render a crisp, high-contrast unseen macOS application window for Suite A Vision+Audio QA."""
    w, h = size
    bg = tuple(case.get("bg_rgb", (245, 247, 252)))
    accent = tuple(case.get("accent_rgb", (42, 114, 232)))
    is_dark = sum(bg) < 360
    fg = (238, 242, 248) if is_dark else (24, 28, 36)
    sub_fg = (194, 204, 218) if is_dark else (58, 66, 80)
    card_bg = (34, 38, 48) if is_dark else (255, 255, 255)
    card_border = (78, 86, 102) if is_dark else (196, 204, 218)

    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)

    font_title = load_ui_font(17)
    font_hdr = load_ui_font(24)
    font_body = load_ui_font(19)
    font_btn = load_ui_font(19)

    dr.rectangle([0, 0, w, 48], fill=(46, 52, 64))
    dr.ellipse([16, 16, 30, 30], fill=(255, 95, 86))
    dr.ellipse([38, 16, 52, 30], fill=(255, 189, 46))
    dr.ellipse([60, 16, 74, 30], fill=(39, 201, 63))
    dr.text((100, 14), str(case["window_title"]), fill=(246, 248, 252), font=font_title)

    dr.rounded_rectangle([48, 76, w - 48, h - 42], radius=14, fill=card_bg, outline=card_border, width=2)
    dr.rectangle([48, 76, 60, h - 42], fill=accent)

    dr.text((84, 100), str(case["header_line"]), fill=fg, font=font_hdr)
    dr.line([(84, 142), (w - 84, 142)], fill=card_border, width=1)

    y_cur = 164
    for line in case.get("body_lines", []):
        line_str = str(line)
        line_fill = sub_fg
        if line_str.startswith("- "):
            line_fill = (255, 118, 118) if is_dark else (196, 36, 36)
        elif line_str.startswith("+ "):
            line_fill = (118, 232, 148) if is_dark else (22, 138, 62)
        elif line_str.startswith("Error:"):
            line_fill = (255, 124, 114)
        dr.text((84, y_cur), line_str, fill=line_fill, font=font_body)
        y_cur += 40

    btn_box = [220, h - 122, w - 220, h - 68]
    dr.rounded_rectangle(btn_box, radius=10, fill=accent)
    dr.text((btn_box[0] + 28, btn_box[1] + 14), str(case["button_text"]), fill=(255, 255, 255), font=font_btn)
    return im


def render_iq_ocr_image(image_kind: str, *, size: tuple[int, int] = (640, 380)) -> Image.Image:
    """Render deterministic high-contrast Visual-OCR probe images for Suite B."""
    w, h = size
    im = Image.new("RGB", (w, h), (250, 251, 254))
    dr = ImageDraw.Draw(im)
    f_lg = load_ui_font(28)
    f_md = load_ui_font(22)
    f_sm = load_ui_font(18)

    if image_kind == "invoice_card":
        dr.rounded_rectangle([36, 32, w - 36, h - 32], radius=14, fill=(255, 255, 255), outline=(48, 64, 96), width=3)
        dr.rectangle([36, 32, w - 36, 98], fill=(34, 62, 118))
        dr.text((64, 52), "BILLING STATEMENT", fill=(255, 255, 255), font=f_lg)
        dr.text((64, 132), "INVOICE NUMBER: INV-8472", fill=(20, 24, 32), font=f_md)
        dr.text((64, 182), "ACCOUNT HOLDER: NORTHSTAR LABS", fill=(54, 62, 78), font=f_sm)
        dr.line([(64, 232), (w - 64, 232)], fill=(180, 190, 208), width=2)
        dr.text((64, 258), "TOTAL DUE: $1,395.00", fill=(18, 96, 52), font=f_lg)
        return im

    dr.rectangle([28, 24, w - 28, h - 24], fill=(255, 255, 255), outline=(180, 188, 204), width=2)
    dr.text((54, 40), "QUARTERLY BENCHMARK SCORE", fill=(24, 28, 36), font=f_md)
    bars = [
        ("ALPHA", 12, (86, 132, 224)),
        ("BETA", 47, (36, 168, 98)),
        ("GAMMA", 29, (230, 144, 42)),
    ]
    base_y = 304
    max_h = 180
    for idx, (label, val, col) in enumerate(bars):
        x0 = 96 + idx * 170
        x1 = x0 + 96
        bh = int(round(max_h * (val / 50.0)))
        y0 = base_y - bh
        dr.rectangle([x0, y0, x1, base_y], fill=col, outline=(36, 42, 52), width=2)
        dr.text((x0 + 26, y0 - 30), str(val), fill=(20, 24, 32), font=f_md)
        dr.text((x0 + 10, base_y + 12), label, fill=(24, 28, 36), font=f_sm)
    dr.line([(64, base_y), (w - 64, base_y)], fill=(48, 54, 68), width=2)
    return im


def _make_offline_speech_like_16k(seed_idx: int, duration_s: float = 1.6, sample_rate: int = 16000) -> np.ndarray:
    """Deterministic speech-like harmonic fallback waveform for offline CPU tests (non-silent)."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    base_f0 = 135.0 + 14.0 * (seed_idx % 7)
    f0 = base_f0 + 22.0 * np.sin(2.0 * np.pi * (1.2 + 0.15 * seed_idx) * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    env = 0.22 * (0.45 + 0.55 * np.sin(2.0 * np.pi * 3.4 * t + seed_idx) ** 2)
    wav = env * (0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase))
    return np.clip(wav, -0.9, 0.9).astype(np.float32)


def _write_wav_16k(path: Path, pcm_16k: np.ndarray) -> None:
    arr = np.clip(np.asarray(pcm_16k, dtype=np.float32).reshape(-1), -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def _read_wav_16k(path: Path) -> np.ndarray:
    try:
        import soundfile as sf

        pcm, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            n_ch = wf.getnchannels()
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    return resample_to_16k(pcm.astype(np.float32), int(sr))


def synthesize_or_load_va_audio(
    cases: list[dict[str, Any]],
    cache_dir: Path | None = None,
    *,
    offline_fallback: bool = False,
) -> list[tuple[dict[str, Any], np.ndarray, str]]:
    """Synthesize or load 16kHz spoken question audio for Suite A (``edge_tts`` + deterministic offline fallback)."""
    out: list[tuple[dict[str, Any], np.ndarray, str]] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for idx, case in enumerate(cases):
        cid = str(case["id"])
        wav_p = (cache_dir / f"{cid}.wav") if cache_dir is not None else None
        if wav_p is not None and wav_p.is_file():
            out.append((case, _read_wav_16k(wav_p), "cached_wav"))
            continue

        pcm: np.ndarray | None = None
        source = "offline_tone_fallback"
        if not offline_fallback:
            try:
                import edge_tts  # type: ignore
                import librosa

                mp3_p = (cache_dir / f"{cid}.mp3") if cache_dir is not None else Path(f"/tmp/{cid}.mp3")
                asyncio.run(edge_tts.Communicate(text=str(case["question"]), voice=str(case["voice"])).save(str(mp3_p)))
                pcm_loaded, _ = librosa.load(str(mp3_p), sr=16000, mono=True)
                mp3_p.unlink(missing_ok=True)
                pcm = np.asarray(pcm_loaded, dtype=np.float32)
                source = "edge_tts"
                if wav_p is not None:
                    _write_wav_16k(wav_p, pcm)
            except Exception as exc:
                print(f"  [SUITE-A WARN] edge_tts unavailable for {cid} ({exc}); using offline fallback.", flush=True)

        if pcm is None or pcm.size < 320:
            pcm = _make_offline_speech_like_16k(idx)
            source = "offline_tone_fallback"
            if wav_p is not None:
                _write_wav_16k(wav_p, pcm)
        out.append((case, pcm, source))
    return out


# =============================================================================
# Scoring Helpers (Anti-Echo, Visual Grounding, CJK Spaces, Deterministic IQ)
# =============================================================================


def _strip_think_tags(text: str) -> str:
    s = _THINK_BLOCK_RE.sub("", str(text or "")).strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[-1].strip()
    return s


def is_va_reply_echo(question: str, reply: str) -> bool:
    """Detect whether CP1 echoed/repeated the spoken question instead of answering from the screen."""
    clean_rep = _strip_think_tags(reply)
    nq = normalize_text(question)
    nh = normalize_text(clean_rep)
    if not nq or not nh:
        return False
    if nh == nq:
        return True
    if len(nq) >= 4 and nh.startswith(nq) and len(nh) <= len(nq) + 3:
        return True
    if len(nq) >= 4 and len(nh) <= len(nq) + 4:
        edits, ref_len = compute_mer(question, clean_rep)
        if ref_len >= 4 and (edits / float(ref_len)) <= 0.15:
            return True
    return False


def has_inter_cjk_spaces(text: str) -> bool:
    return bool(_CJK_SPACE_RE.search(_strip_think_tags(text)))


def _match_keyword_in_text(
    text: str,
    keyword: str,
    *,
    word_boundary_numeric: bool = False,
) -> bool:
    clean = unicodedata.normalize("NFKC", _strip_think_tags(text)).lower()
    kw = unicodedata.normalize("NFKC", str(keyword)).lower().strip()
    if not kw:
        return False
    clean_no_commas = re.sub(r"(?<=\d),(?=\d)", "", clean)
    if word_boundary_numeric and re.fullmatch(r"\d+(?:\.\d+)?", kw):
        pat = rf"(?<![0-9])(?<!\d\.){re.escape(kw)}(?![0-9])(?!\.\d)"
        return bool(re.search(pat, clean) or re.search(pat, clean_no_commas))
    if re.fullmatch(r"[a-z]+", kw) and len(kw) <= 3:
        pat = rf"(?<![a-z]){re.escape(kw)}(?![a-z])"
        return bool(re.search(pat, clean))
    return (kw in clean) or (kw in clean_no_commas)


def check_required_keyword_groups(
    reply: str,
    required_keyword_groups: list[list[str]],
    *,
    forbidden_keywords: list[str] | None = None,
    word_boundary_numeric: bool = False,
) -> bool:
    """Return True iff EVERY group in ``required_keyword_groups`` matches and no forbidden keyword fires."""
    clean = _strip_think_tags(reply)
    if not clean:
        return False
    if forbidden_keywords:
        for bad in forbidden_keywords:
            if _match_keyword_in_text(clean, bad, word_boundary_numeric=False):
                return False
    for grp in required_keyword_groups:
        if not any(_match_keyword_in_text(clean, kw, word_boundary_numeric=word_boundary_numeric) for kw in grp):
            return False
    return True


# =============================================================================
# CP1 Vision + Audio KV-Cached Greedy Decoder (Using `cache_kwarg_for_fn`)
# =============================================================================


def _make_qwen4_dynamic_cache(model: Any) -> Any:
    try:
        from transformers.cache_utils import DynamicCache

        cfg = getattr(model, "config", None)
        text_cfg = cfg.get_text_config(decoder=True) if (cfg is not None and hasattr(cfg, "get_text_config")) else cfg
        cache = DynamicCache(config=text_cfg) if text_cfg is not None else DynamicCache()
        for layer in getattr(cache, "layers", []):
            if hasattr(layer, "record_past"):
                layer.record_past = False
        return cache
    except Exception:
        return None


@torch.inference_mode()
def _greedy_decode_qwen4_vision_audio(
    model: Any,
    processor: Any,
    tok: Any,
    *,
    image_pil: Image.Image,
    audio_embeds: torch.Tensor,
    audio_pad_id: int,
    image_token_id: int,
    system_prompt: str = DEFAULT_VA_SYSTEM_PROMPT,
    max_new_tokens: int = 80,
    device: torch.device,
    dtype: torch.dtype,
    cache: Any = None,
) -> str:
    """Run CP1 WITH image + audio (``<|vision_start|>...<|vision_end|>`` + ``<|audio_start|>...<|audio_end|>``)."""
    split = resolve_qwen4_split_lm(model)
    base_owner = split[0] if split is not None else model

    vi = processor.image_processor(images=image_pil, return_tensors="pt")
    pix = vi["pixel_values"].to(device=device, dtype=dtype)
    grid_thw = vi["image_grid_thw"].to(device=device) if "image_grid_thw" in vi else None

    img_feat_fn = getattr(base_owner, "get_image_features", None) or getattr(model, "get_image_features", None)
    if img_feat_fn is None:
        raise RuntimeError("Model does not expose `get_image_features` for Vision+Audio decoding.")
    feat_kw: dict[str, Any] = {"pixel_values": pix}
    if grid_thw is not None:
        feat_kw["image_grid_thw"] = grid_thw
    if supports_kwarg(img_feat_fn, "return_dict"):
        feat_kw["return_dict"] = True
    vis_out = img_feat_fn(**feat_kw)
    pool = getattr(vis_out, "pooler_output", vis_out)
    ve = torch.cat(pool, dim=0) if isinstance(pool, (list, tuple)) else pool
    if ve.ndim == 3:
        ve = ve.reshape(-1, ve.shape[-1])

    ae = audio_embeds.reshape(-1, audio_embeds.shape[-1]).to(device=device, dtype=dtype)
    n_img = int(ve.shape[0])
    t_a = int(ae.shape[0])

    img_prefix = f"<|vision_start|>{'<|image_pad|>' * n_img}<|vision_end|>\n"
    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{img_prefix}<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    embed_fn = base_owner.get_input_embeddings() if hasattr(base_owner, "get_input_embeddings") else model.get_input_embeddings()
    in_emb = embed_fn(p_ids).clone()

    img_mask = p_ids == int(image_token_id)
    if int(img_mask.sum().item()) != n_img:
        raise ValueError(f"image_pad count ({int(img_mask.sum().item())}) != image_embeds count ({n_img})")
    in_emb[img_mask] = ve.to(device=device, dtype=in_emb.dtype)

    aud_mask = p_ids == int(audio_pad_id)
    if int(aud_mask.sum().item()) != t_a:
        raise ValueError(f"audio_pad count ({int(aud_mask.sum().item())}) != audio_embeds count ({t_a})")
    in_emb[aud_mask] = ae.to(device=device, dtype=in_emb.dtype)

    if cache is None:
        cache = _make_qwen4_dynamic_cache(model)
    pos: torch.Tensor | None = None
    if split is not None:
        if grid_thw is not None and hasattr(base_owner, "get_rope_index"):
            try:
                pos, _ = base_owner.get_rope_index(p_ids, image_grid_thw=grid_thw)
            except Exception:
                pos = None
        if pos is None:
            seq_len = int(p_ids.shape[1])
            pos = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()

        _, lm, lm_head = split
        lm_kw: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": in_emb,
            "position_ids": pos,
            "use_cache": True,
            **cache_kwarg_for_fn(lm, cache),
        }
        if supports_kwarg(lm, "ple_input_ids"):
            lm_kw["ple_input_ids"] = p_ids
        lm_out = lm(**lm_kw)
        hs = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
        logits = lm_head(hs[:, -1:, :])
        cur_pos = int(pos.max().item()) + 1
    else:
        fwd_kw: dict[str, Any] = {
            "input_ids": p_ids,
            "inputs_embeds": in_emb,
            "use_cache": True,
            **cache_kwarg_for_fn(model, cache),
        }
        logits = model(**fwd_kw).logits[:, -1:, :]
        cur_pos = int(p_ids.shape[1])

    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gen_ids: list[int] = []
    next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
    while next_tok not in eos_ids and len(gen_ids) < max_new_tokens:
        gen_ids.append(next_tok)
        step_ids = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        step_pos = (
            torch.tensor([[[cur_pos]], [[cur_pos]], [[cur_pos]]], device=device, dtype=torch.long)
            if split is not None
            else None
        )
        step_logits = qwen4_embeds_forward(
            model,
            step_ids,
            position_ids=step_pos,
            cache=cache,
            use_cache=True,
            slice_last_hidden=True,
        )
        next_tok = int(step_logits[:, -1, :].argmax(dim=-1).item())
        cur_pos += 1

    return tok.decode(gen_ids, skip_special_tokens=True).strip()


# =============================================================================
# Suite A & Suite B Evaluators
# =============================================================================


def evaluate_suite_a_vision_audio(
    answer_va_fn: Callable[[dict[str, Any], Image.Image, np.ndarray], tuple[str, float]],
    *,
    cases: list[dict[str, Any]] | None = None,
    audio_cache_dir: Path | None = None,
    offline_fallback: bool = False,
) -> dict[str, Any]:
    """Run Suite A (10 Unseen Vision + Audio Screen-QA cases) and aggregate honest metrics."""
    target_cases = UNSEEN_VA_SCREEN_QA_CASES if cases is None else cases
    disjoint_audit = verify_suite_a_disjointness(target_cases)
    if not disjoint_audit["disjoint"]:
        raise AssertionError(f"Suite A disjointness violation: {disjoint_audit}")

    prepared = synthesize_or_load_va_audio(target_cases, cache_dir=audio_cache_dir, offline_fallback=offline_fallback)

    echo_count = 0
    grounded_count = 0
    cjk_space_count = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for case, pcm_16k, audio_src in prepared:
        im = render_unseen_va_screen(case)
        reply, elapsed_ms = answer_va_fn(case, im, pcm_16k)
        latencies_ms.append(float(elapsed_ms))

        echo = is_va_reply_echo(str(case["question"]), reply)
        cjk_sp = has_inter_cjk_spaces(reply)
        grounded = (not echo) and check_required_keyword_groups(
            reply,
            case["required_keyword_groups"],
            word_boundary_numeric=False,
        )
        if echo:
            echo_count += 1
        if grounded:
            grounded_count += 1
        if cjk_sp:
            cjk_space_count += 1

        details.append(
            {
                "id": case["id"],
                "app_name": case["app_name"],
                "question": case["question"],
                "audio_source": audio_src,
                "required_keyword_groups": case["required_keyword_groups"],
                "reply": reply,
                "is_echo": echo,
                "visual_grounded": grounded,
                "has_cjk_space": cjk_sp,
                "elapsed_ms": round(float(elapsed_ms), 2),
            }
        )

    n = max(1, len(prepared))
    return {
        "suite": "cp1_unseen_vision_audio_screen_qa_10",
        "disjointness_audit": disjoint_audit,
        "va_num_cases": len(prepared),
        "va_echo_count": echo_count,
        "va_grounded_count": grounded_count,
        "va_cjk_space_count": cjk_space_count,
        "va_echo_rate_pct": round(100.0 * echo_count / n, 1),
        "va_visual_grounded_acc_pct": round(100.0 * grounded_count / n, 1),
        "va_cjk_space_pct": round(100.0 * cjk_space_count / n, 1),
        "va_median_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "details": details,
    }


def evaluate_suite_b_iq_guard(
    answer_probe_fn: Callable[[dict[str, Any], Image.Image | None, bool], tuple[str, float]],
    *,
    probes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Suite B (10 Math/Code/Logic/Visual-OCR probes) in BOTH ``adapter_disabled`` and ``audio_lora_active`` modes."""
    target_probes = IQ_AND_VISION_PROBES if probes is None else probes
    disabled_ok = 0
    lora_on_ok = 0
    exact_agree = 0
    norm_agree = 0
    degraded_ids: list[str] = []
    improved_ids: list[str] = []
    by_cat: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    for probe in target_probes:
        im = render_iq_ocr_image(str(probe["image_kind"])) if probe.get("has_image") else None
        ans_dis, ms_dis = answer_probe_fn(probe, im, True)
        ans_on, ms_on = answer_probe_fn(probe, im, False)

        ok_dis = check_required_keyword_groups(
            ans_dis,
            probe["required_keyword_groups"],
            forbidden_keywords=probe.get("forbidden_keywords"),
            word_boundary_numeric=bool(probe.get("word_boundary_numeric", False)),
        )
        ok_on = check_required_keyword_groups(
            ans_on,
            probe["required_keyword_groups"],
            forbidden_keywords=probe.get("forbidden_keywords"),
            word_boundary_numeric=bool(probe.get("word_boundary_numeric", False)),
        )

        s_dis = _strip_think_tags(ans_dis)
        s_on = _strip_think_tags(ans_on)
        is_exact = s_dis == s_on
        is_norm = normalize_text(s_dis) == normalize_text(s_on)

        disabled_ok += int(ok_dis)
        lora_on_ok += int(ok_on)
        exact_agree += int(is_exact)
        norm_agree += int(is_norm)
        if ok_dis and not ok_on:
            degraded_ids.append(str(probe["id"]))
        elif (not ok_dis) and ok_on:
            improved_ids.append(str(probe["id"]))

        cat = str(probe.get("category", "general"))
        c_stat = by_cat.setdefault(cat, {"total": 0, "adapter_disabled_ok": 0, "audio_lora_active_ok": 0, "exact_agree": 0})
        c_stat["total"] += 1
        c_stat["adapter_disabled_ok"] += int(ok_dis)
        c_stat["audio_lora_active_ok"] += int(ok_on)
        c_stat["exact_agree"] += int(is_exact)

        details.append(
            {
                "id": probe["id"],
                "category": cat,
                "has_image": bool(probe.get("has_image", False)),
                "prompt": probe["prompt"],
                "adapter_disabled_answer": ans_dis,
                "audio_lora_active_answer": ans_on,
                "adapter_disabled_passed": ok_dis,
                "audio_lora_active_passed": ok_on,
                "exact_agreement": is_exact,
                "normalized_agreement": is_norm,
                "adapter_disabled_ms": round(float(ms_dis), 1),
                "audio_lora_active_ms": round(float(ms_on), 1),
            }
        )

    n = max(1, len(target_probes))
    acc_dis = round(100.0 * disabled_ok / n, 1)
    acc_on = round(100.0 * lora_on_ok / n, 1)
    if acc_dis > 0.0:
        retention = round(acc_on / acc_dis, 4)
    else:
        retention = 1.0 if acc_on == 0.0 else 0.0

    by_cat_summary = {
        cat: {
            **st,
            "iq_Disabled_acc_pct": round(100.0 * st["adapter_disabled_ok"] / max(1, st["total"]), 1),
            "iq_LoRA_ON_acc_pct": round(100.0 * st["audio_lora_active_ok"] / max(1, st["total"]), 1),
            "exact_output_agreement_pct": round(100.0 * st["exact_agree"] / max(1, st["total"]), 1),
        }
        for cat, st in by_cat.items()
    }

    return {
        "suite": "cp1_base_qwen4_iq_and_vision_zero_degradation_10",
        "num_probes": len(target_probes),
        "iq_Disabled_passed": f"{disabled_ok}/{len(target_probes)}",
        "iq_LoRA_ON_passed": f"{lora_on_ok}/{len(target_probes)}",
        "iq_Disabled_acc_pct": acc_dis,
        "iq_LoRA_ON_acc_pct": acc_on,
        "iq_retention_ratio": retention,
        "exact_output_agreement_pct": round(100.0 * exact_agree / n, 1),
        "normalized_output_agreement_pct": round(100.0 * norm_agree / n, 1),
        "degraded_probe_ids": degraded_ids,
        "improved_probe_ids": improved_ids,
        "by_category": by_cat_summary,
        "details": details,
    }


def compute_cp1_rsi_gate(
    suite_a: dict[str, Any],
    suite_b: dict[str, Any],
    *,
    max_va_echo_rate_pct: float = 0.0,
    min_va_visual_grounded_acc_pct: float = 80.0,
    max_va_cjk_space_pct: float = 0.0,
    min_iq_retention_ratio: float = 0.95,
    max_degraded_probes: int = 0,
) -> tuple[bool, dict[str, Any]]:
    """Compute honest RSI acceptance verdict & actionable failure diagnosis for CP1."""
    va_echo = float(suite_a.get("va_echo_rate_pct", 100.0))
    va_acc = float(suite_a.get("va_visual_grounded_acc_pct", 0.0))
    va_cjk = float(suite_a.get("va_cjk_space_pct", 100.0))
    iq_ret = float(suite_b.get("iq_retention_ratio", 0.0))
    degraded = list(suite_b.get("degraded_probe_ids", []))

    checks: dict[str, dict[str, Any]] = {
        "va_echo_zero": {
            "actual": va_echo,
            "threshold": f"<= {max_va_echo_rate_pct}%",
            "passed": va_echo <= max_va_echo_rate_pct,
        },
        "va_visual_grounded_acc": {
            "actual": va_acc,
            "threshold": f">= {min_va_visual_grounded_acc_pct}%",
            "passed": va_acc >= min_va_visual_grounded_acc_pct,
        },
        "va_cjk_space_zero": {
            "actual": va_cjk,
            "threshold": f"<= {max_va_cjk_space_pct}%",
            "passed": va_cjk <= max_va_cjk_space_pct,
        },
        "iq_retention_guard": {
            "actual": iq_ret,
            "threshold": f">= {min_iq_retention_ratio}",
            "degraded_probe_ids": degraded,
            "passed": (iq_ret >= min_iq_retention_ratio) and (len(degraded) <= max_degraded_probes),
        },
    }

    failed_checks: list[str] = []
    actions: list[str] = []
    if not checks["va_echo_zero"]["passed"]:
        failed_checks.append("va_echo_collapse")
        actions.append(
            "CP1 echoed spoken questions instead of answering screen content; increase DeSTA-VA Screen-QA "
            "reinforcement frequency and verify assistant system prompt routing."
        )
    if not checks["va_visual_grounded_acc"]["passed"]:
        failed_checks.append("va_visual_grounding_low")
        actions.append(
            "Unseen Vision+Audio screen grounding below threshold; audit ViT M-RoPE `position_ids` alignment "
            "and expand DeSTA-VA training screen diversity."
        )
    if not checks["va_cjk_space_zero"]["passed"]:
        failed_checks.append("va_cjk_space_contamination")
        actions.append(
            "Detected inter-CJK spaces in Vision+Audio answers; verify `_clean_cjk_spaces` "
            "on all training targets and add CJK spacing filter."
        )
    if not checks["iq_retention_guard"]["passed"]:
        failed_checks.append("iq_lora_degradation")
        actions.append(
            f"Audio-LoRA degraded base Qwen4 reasoning/vision on probes {degraded} "
            f"(retention={iq_ret:.4f}); enforce `disable_adapter()` on non-audio turns or reduce LoRA LR/rank "
            "and strengthen text-identity anchor weight."
        )

    passed = len(failed_checks) == 0
    diagnosis = {
        "passed": passed,
        "failed_checks": failed_checks,
        "checks": checks,
        "recommended_actions": actions,
        "summary": "ALL CP1 MULTIMODAL & IQ RSI GATES PASSED" if passed else f"FAILED GATES: {', '.join(failed_checks)}",
    }
    return passed, diagnosis


# =============================================================================
# Production Runtime Wrapper (Loads CP1 Qwen4 + AuT + Projector + Audio-LoRA)
# =============================================================================


class CP1MultimodalIQEvaluator:
    """Runs Suite A (Vision+Audio Screen-QA) & Suite B (IQ Zero-Degradation) on a real CP1 checkpoint."""

    def __init__(
        self,
        *,
        model_id: str,
        components_dir: str,
        proj_ckpt: str,
        lora_dir: str | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
        from qwen4_omni.triton_causal_conv1d import (
            configure_deltanet_torch_compile,
            patch_transformers_deltanet_fast_kernels,
        )

        self.device = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            cc_major = torch.cuda.get_device_capability(self.device)[0]
            self.dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        else:
            self.dtype = torch.float32

        configure_deltanet_torch_compile(recompile_limit=8)
        patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tok = self.processor.tokenizer
        register_audio_special_tokens(self.tok)
        self.audio_pad_id = int(self.tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN))
        self.image_token_id = int(getattr(self.processor, "image_token_id", 151655))

        load_kw: dict[str, Any] = {"dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": True}
        if self.device.type == "cuda":
            load_kw["device_map"] = {"": self.device.index or 0}
        base = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw).eval()
        if len(self.tok) > int(base.get_input_embeddings().num_embeddings):
            base.resize_token_embeddings(len(self.tok))

        self.has_lora = bool(lora_dir and Path(lora_dir).is_dir())
        self.model = PeftModel.from_pretrained(base, str(lora_dir)).eval() if self.has_lora else base
        self.aut = Qwen3OmniAuTFrontend(components_dir=components_dir, device=self.device, dtype=self.dtype, enable_causal_agc=False)
        self.proj, self.proj_meta = AuTToQwen4Projector.load_checkpoint(proj_ckpt, device=self.device, dtype=torch.float32)
        self.proj.eval()

    @torch.inference_mode()
    def answer_vision_audio(self, _case: dict[str, Any], image_pil: Image.Image, pcm_16k: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        feats = self.aut.encode_waveform_16k(pcm_16k)
        ae = self.proj(feats.unsqueeze(0).float(), apply_energy_gate=True).to(dtype=self.dtype)
        reply = _greedy_decode_qwen4_vision_audio(
            self.model,
            self.processor,
            self.tok,
            image_pil=image_pil,
            audio_embeds=ae,
            audio_pad_id=self.audio_pad_id,
            image_token_id=self.image_token_id,
            system_prompt=DEFAULT_VA_SYSTEM_PROMPT,
            max_new_tokens=80,
            device=self.device,
            dtype=self.dtype,
        )
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        return reply, (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def answer_iq_probe(
        self,
        probe: dict[str, Any],
        image_pil: Image.Image | None,
        disable_adapter: bool,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        if image_pil is not None:
            messages = [
                {"role": "system", "content": DEFAULT_IQ_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_pil},
                        {"type": "text", "text": str(probe["prompt"])},
                    ],
                },
            ]
            ptxt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n\n"
            inputs = self.processor(text=[ptxt], images=[image_pil], return_tensors="pt").to(self.device)
        else:
            ptxt = (
                f"<|im_start|>system\n{DEFAULT_IQ_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{probe['prompt']}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            inputs = self.tok(ptxt, add_special_tokens=False, return_tensors="pt").to(self.device)

        ctx = self.model.disable_adapter() if (disable_adapter and hasattr(self.model, "disable_adapter")) else nullcontext()
        with ctx:
            gen = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id,
            )
        ans = self.tok.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        return ans, (time.perf_counter() - t0) * 1000.0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CP1 Unseen Vision+Audio Screen-QA & Base Qwen4 IQ Guard")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--ckpt-dir", default="", help="Convenience CP1 checkpoint dir containing projector + optional LoRA")
    ap.add_argument("--proj-ckpt", default="")
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--audio-cache-dir", default="./outputs/eval_cp1_va_audio_cache")
    ap.add_argument("--offline-fallback", action="store_true", help="Use deterministic synthetic fallback if edge_tts unavailable")
    ap.add_argument("--label", default="cp1_iter2")
    ap.add_argument("--min-va-acc", type=float, default=80.0)
    ap.add_argument("--min-iq-retention", type=float, default=0.95)
    ap.add_argument("--max-degraded-probes", type=int, default=0)
    ap.add_argument("--out-json", default="./outputs/cp1_multimodal_iq_guard.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    proj_ckpt = args.proj_ckpt
    lora_dir = args.lora_dir
    if args.ckpt_dir:
        cd = Path(args.ckpt_dir)
        if not proj_ckpt:
            proj_ckpt = str(cd / "cp1_aut_qwen4_projector.pt")
        if not lora_dir and (cd / "cp1_switchable_audio_lora").is_dir():
            lora_dir = str(cd / "cp1_switchable_audio_lora")
    if not proj_ckpt:
        raise ValueError("Provide either `--ckpt-dir` or `--proj-ckpt`.")

    t0 = time.time()
    evaluator = CP1MultimodalIQEvaluator(
        model_id=args.model,
        components_dir=args.components_dir,
        proj_ckpt=proj_ckpt,
        lora_dir=lora_dir or None,
    )

    print("=== [CP1-GUARD SUITE A] Unseen Vision + Audio Screen-QA Gate (10 cases) ===", flush=True)
    suite_a = evaluate_suite_a_vision_audio(
        evaluator.answer_vision_audio,
        audio_cache_dir=Path(args.audio_cache_dir) if args.audio_cache_dir else None,
        offline_fallback=args.offline_fallback,
    )
    print(
        f"  [SUITE A] echo={suite_a['va_echo_rate_pct']}% | visual_grounded={suite_a['va_visual_grounded_acc_pct']}% "
        f"| cjk_space={suite_a['va_cjk_space_pct']}% | med_ms={suite_a['va_median_ms']}ms",
        flush=True,
    )

    print("=== [CP1-GUARD SUITE B] Base Qwen4 IQ & Vision Zero-Degradation Audit (10 probes) ===", flush=True)
    suite_b = evaluate_suite_b_iq_guard(evaluator.answer_iq_probe)
    print(
        f"  [SUITE B] Disabled={suite_b['iq_Disabled_acc_pct']}% | LoRA_ON={suite_b['iq_LoRA_ON_acc_pct']}% "
        f"| retention={suite_b['iq_retention_ratio']} | exact_agree={suite_b['exact_output_agreement_pct']}% "
        f"| degraded={suite_b['degraded_probe_ids']}",
        flush=True,
    )

    gate_passed, diagnosis = compute_cp1_rsi_gate(
        suite_a,
        suite_b,
        min_va_visual_grounded_acc_pct=args.min_va_acc,
        min_iq_retention_ratio=args.min_iq_retention,
        max_degraded_probes=args.max_degraded_probes,
    )

    report: dict[str, Any] = {
        "label": args.label,
        "suite": "cp1_multimodal_and_iq_guard",
        "model": args.model,
        "proj_ckpt": proj_ckpt,
        "lora_dir": lora_dir,
        "has_lora": evaluator.has_lora,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "va_echo_rate_pct": suite_a["va_echo_rate_pct"],
        "va_visual_grounded_acc_pct": suite_a["va_visual_grounded_acc_pct"],
        "va_cjk_space_pct": suite_a["va_cjk_space_pct"],
        "va_median_ms": suite_a["va_median_ms"],
        "iq_Disabled_acc_pct": suite_b["iq_Disabled_acc_pct"],
        "iq_LoRA_ON_acc_pct": suite_b["iq_LoRA_ON_acc_pct"],
        "iq_retention_ratio": suite_b["iq_retention_ratio"],
        "exact_output_agreement_pct": suite_b["exact_output_agreement_pct"],
        "rsi_gate_passed": gate_passed,
        "failure_diagnosis": diagnosis,
        "suite_a_vision_audio_screen_qa": suite_a,
        "suite_b_iq_zero_degradation": suite_b,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CP1-GUARD SAVED] {out_p} | rsi_gate_passed={gate_passed}", flush=True)
    print(json.dumps(diagnosis, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
