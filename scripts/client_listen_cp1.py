#!/usr/bin/env python3
"""Mac Live Microphone + Screen Listening Client for Qwen4-Omni audio understanding & visual QA.

Connects to ``scripts/serve.py`` (default ``http://127.0.0.1:8767``):
  - [Enter]   : Speak naturally (CN / EN / Code-Switching) -> AuT->Qwen4 transcription
  - [ab]      : Side-by-side comparison of Audio-LoRA vs Zero-LoRA projector-only
  - [qa]      : Speak a direct question -> Qwen4 answers from audio directly
  - [s]       : Capture current Mac screen + speak -> Voice + Vision multimodal Q&A
  - [l:0/1]   : Toggle default model between Zero-LoRA projector-only (0) and Audio-LoRA (1)
  - [q]       : Quit
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _record_mic_16k(max_sec: float = 12.0, silence_sec: float = 1.1, sr: int = 16000) -> bytes:
    import sounddevice as sd

    block_ms = 50
    block_frames = int(sr * block_ms / 1000)
    chunks: list[np.ndarray] = []
    speech_started = False
    quiet_blocks = 0
    max_blocks = int(max_sec * 1000 / block_ms)
    stop_quiet_blocks = int(silence_sec * 1000 / block_ms)

    print(f"🎙️  请说话（说完停顿 ~{silence_sec:.1f} 秒自动结束，最长 {max_sec:.0f} 秒）...", flush=True)
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block_frames) as stream:
        for _ in range(max_blocks):
            data, _ = stream.read(block_frames)
            mono = data[:, 0].copy()
            chunks.append(mono)
            rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
            if rms > 0.005:
                speech_started = True
                quiet_blocks = 0
            elif speech_started:
                quiet_blocks += 1
                if quiet_blocks >= stop_quiet_blocks:
                    break

    pcm = np.concatenate(chunks) if chunks else np.zeros(sr // 2, dtype=np.float32)
    dur_s = len(pcm) / float(sr)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    print(f"⏹️  录音完成 ({dur_s:.1f}s)，正在发送至 Qwen4-Omni 服务端...", flush=True)
    return buf.getvalue()


def _capture_mac_screen_jpeg_b64(max_width: int = 1280) -> str:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        subprocess.run(["screencapture", "-x", "-t", "jpg", str(tmp_p)], check=True, timeout=5)
        subprocess.run(
            ["sips", "-Z", str(max_width), str(tmp_p)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return base64.b64encode(tmp_p.read_bytes()).decode("ascii")
    finally:
        tmp_p.unlink(missing_ok=True)


def _health(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _send(
    url: str,
    wav_bytes: bytes,
    *,
    mode: str = "asr",
    use_zero_lora: bool = False,
    compare_lora: bool = False,
    image_b64: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "mode": mode,
        "use_zero_lora": use_zero_lora,
        "compare_lora": compare_lora,
    }
    if image_b64:
        payload["image_b64"] = image_b64
    req = urllib.request.Request(
        f"{url.rstrip('/')}/transcribe",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Mac Live Mic Listening & Visual QA Client for Qwen4-Omni")
    ap.add_argument("--url", default="http://127.0.0.1:8767", help="Qwen4-Omni HTTP server URL")
    ap.add_argument("--max-sec", type=float, default=12.0, help="Maximum microphone recording duration (seconds)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=== Qwen4-Omni 实时听觉与多模态问答客户端 ===")
    try:
        h = _health(args.url)
        print(
            f"服务端状态: ✅ ok={h.get('ok')} | Audio-LoRA={h.get('has_lora')} | "
            f"无LoRA对比={h.get('has_stage1a_zero_lora')}"
        )
    except Exception as e:
        print(f"❌ 连接服务端失败 ({args.url}): {e}")
        return 1

    use_zero_lora = False
    print(
        "\n操作指南:\n"
        "  [直接回车]  = 麦克风说话 -> Qwen4 原生听写 (Audio-LoRA)\n"
        "  [ab]        = 同句对比「有 LoRA」vs「无 LoRA 纯投影桥」\n"
        "  [qa]        = 语音直接提问 -> 测试 Qwen4 直接回答\n"
        "  [s]         = 自动截屏 + 说话 -> 测试「看屏幕 + 听语音」联合理解\n"
        "  [l:0 / l:1] = 切换默认听写模式 (0=无LoRA纯投影桥 / 1=有LoRA)\n"
        "  [q]         = 退出\n"
    )

    while True:
        tag = "Zero-LoRA" if use_zero_lora else "Audio-LoRA"
        try:
            cmd = input(f"[Qwen4-Omni ({tag})]> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if cmd in ("q", "quit", "exit"):
            break
        if cmd in ("l:0", "l:1"):
            use_zero_lora = cmd == "l:0"
            print(
                f"✅ 已切换默认模式 -> {'Zero-LoRA (无 LoRA 纯投影桥)' if use_zero_lora else 'Audio-LoRA (可开关音频 LoRA)'}"
            )
            continue

        mode = "asr"
        compare_lora = False
        img_b64 = None
        if cmd == "ab":
            compare_lora = True
        elif cmd == "qa":
            mode = "qa"
        elif cmd == "s":
            mode = "qa"
            print("📸 正在截取当前 Mac 屏幕...")
            img_b64 = _capture_mac_screen_jpeg_b64()

        wav_bytes = _record_mic_16k(max_sec=args.max_sec)
        t0 = time.perf_counter()
        res = _send(
            args.url,
            wav_bytes,
            mode=mode,
            use_zero_lora=use_zero_lora,
            compare_lora=compare_lora,
            image_b64=img_b64,
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        if res.get("compare_lora"):
            r1b = res["stage1b_lora"]
            r1a = res["stage1a_zero_lora"]
            print(
                f"🎧 [Audio-LoRA] {r1b['text']}  (AuT={r1b['enc_ms']}ms, Dec={r1b['dec_ms']}ms, p={r1b['speech_prob']})\n"
                f"🎧 [Zero-LoRA ] {r1a['text']}  (AuT={r1a['enc_ms']}ms, Dec={r1a['dec_ms']}ms, p={r1a['speech_prob']})\n"
                f"⏱️  总往返 RTT={rtt_ms:.0f}ms\n",
                flush=True,
            )
        else:
            label = "💬 回答" if mode == "qa" else "🎧 听写"
            print(
                f"{label} [{res.get('variant')}]: {res.get('text')}\n"
                f"⏱️  RTT={rtt_ms:.0f}ms | AuT={res.get('enc_ms')}ms | Qwen4解码={res.get('dec_ms')}ms | 语音置信度={res.get('speech_prob')}\n",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
