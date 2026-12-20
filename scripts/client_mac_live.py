#!/usr/bin/env python3
"""Mac Real-Time Low-Latency Streaming Voice + Vision Client for Qwen4-Omni.

Connects via plain HTTP/NDJSON to ``scripts/serve.py`` (default ``http://127.0.0.1:8767``):
  - Real-time NDJSON clause + causal Code2Wav 24 kHz audio streaming (``POST /chat_stream``)
  - Continuous hands-free conversation mode (``--live`` or ``live`` + Enter)
  - Voice-band harmonic anti-click VAD
  - Optional macOS screen capture + voice Q&A (``s`` / ``sa``), and hidden-bridge A/B audition (``b:on/off/ab``)
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import io
import json
from pathlib import Path
import queue
import select
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_human_voice_frame(mono_16k: np.ndarray, rms_thresh: float = 0.008) -> bool:
    """Fast 40ms voice-band detector: rejects transient keyboard clicks and steady low-freq hum."""
    rms = float(np.sqrt(np.mean(mono_16k * mono_16k) + 1e-12))
    if rms < rms_thresh:
        return False
    spec = np.abs(np.fft.rfft(mono_16k * np.hanning(len(mono_16k))))
    freqs = np.fft.rfftfreq(len(mono_16k), d=1.0 / 16000.0)
    tot_e = float(np.sum(spec * spec) + 1e-12)
    voice_mask = (freqs >= 90.0) & (freqs <= 3600.0)
    voice_ratio = float(np.sum(spec[voice_mask] ** 2)) / tot_e
    crest = float(np.max(np.abs(mono_16k))) / max(rms, 1e-6)
    return voice_ratio >= 0.42 and crest < 11.5


def _record_mic_16k(
    max_sec: float = 12.0,
    silence_sec: float = 0.55,
    sr: int = 16000,
    wait_for_speech_sec: float | None = None,
    on_live_stdin_cmd: Any | None = None,
) -> bytes | None:
    """Record 16 kHz mono PCM16 WAV from microphone with fast anti-click VAD."""
    import sounddevice as sd

    block_ms = 40
    block_frames = int(sr * block_ms / 1000)
    preroll: deque[np.ndarray] = deque(maxlen=6)
    chunks: list[np.ndarray] = []
    speech_started = False
    consec_voice = 0
    quiet_blocks = 0
    max_speech_blocks = int(max_sec * 1000 / block_ms)
    stop_quiet_blocks = max(6, int(silence_sec * 1000 / block_ms))
    max_wait_blocks = (
        int(wait_for_speech_sec * 1000 / block_ms) if wait_for_speech_sec else int(15.0 * 1000 / block_ms)
    )
    waited_blocks = 0

    prompt_msg = (
        "🎙️  [实时对话监听中] 直接开口说话（随时输入 s+回车 截当前屏，sa+回车 开启每轮自动截屏，Ctrl+C 回菜单）..."
        if wait_for_speech_sec
        else f"🎙️  请说话（说完停顿 ~{silence_sec:.2f}s 自动发送）..."
    )
    print(prompt_msg, flush=True)
    stdin_tty = bool(wait_for_speech_sec and on_live_stdin_cmd is not None and sys.stdin and sys.stdin.isatty())

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block_frames) as stream:
        while True:
            if not speech_started and stdin_tty:
                rdy, _, _ = select.select([sys.stdin], [], [], 0.0)
                if rdy:
                    inline_cmd = sys.stdin.readline().strip()
                    if inline_cmd:
                        on_live_stdin_cmd(inline_cmd)
            data, _ = stream.read(block_frames)
            mono = data[:, 0].copy()
            is_voice = _is_human_voice_frame(mono)

            if not speech_started:
                preroll.append(mono)
                if is_voice:
                    consec_voice += 1
                    if consec_voice >= 3:
                        speech_started = True
                        chunks.extend(preroll)
                        quiet_blocks = 0
                else:
                    consec_voice = 0
                    waited_blocks += 1
                    if waited_blocks >= max_wait_blocks:
                        return None
            else:
                chunks.append(mono)
                if is_voice or float(np.sqrt(np.mean(mono * mono) + 1e-12)) > 0.007:
                    quiet_blocks = 0
                else:
                    quiet_blocks += 1
                    if quiet_blocks >= stop_quiet_blocks:
                        break
                if len(chunks) >= max_speech_blocks:
                    break

    if not chunks:
        return None
    keep_tail = max(1, stop_quiet_blocks - 3)
    if quiet_blocks > keep_tail and len(chunks) > keep_tail + 4:
        chunks = chunks[: -(quiet_blocks - keep_tail)]

    pcm = np.concatenate(chunks)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class StreamingPCMPlayer:
    """Zero-gap 24 kHz real-time streaming audio player over macOS CoreAudio (`sounddevice`)."""

    def __init__(self, sr: int = 24000, enabled: bool = True) -> None:
        self.sr = sr
        self.enabled = enabled
        self._q: queue.Queue[bytes | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._aborted = False

    def start(self) -> None:
        if not self.enabled:
            return
        self._aborted = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def push_pcm16_bytes(self, raw_pcm16: bytes) -> None:
        if self.enabled and not self._aborted and raw_pcm16:
            self._q.put(raw_pcm16)

    def finish_and_wait(self) -> None:
        if not self.enabled or self._thread is None:
            return
        self._q.put(None)
        self._thread.join(timeout=30.0)

    def abort(self) -> None:
        self._aborted = True
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._q.put(None)

    def _worker(self) -> None:
        import sounddevice as sd

        with sd.RawOutputStream(samplerate=self.sr, channels=1, dtype="int16", blocksize=1920) as out:
            while not self._aborted:
                item = self._q.get()
                if item is None:
                    break
                step_bytes = 3840
                for off in range(0, len(item), step_bytes):
                    if self._aborted:
                        break
                    out.write(item[off : off + step_bytes])


def _capture_mac_screen_jpeg_b64(max_width: int = 1280) -> str:
    """Capture current macOS main screen into compact <=1280px JPEG base64."""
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


def _play_wav_bytes_mac(wav_bytes: bytes) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_p = Path(tf.name)
        tf.write(wav_bytes)
    try:
        subprocess.run(["afplay", str(tmp_p)], check=False)
    finally:
        tmp_p.unlink(missing_ok=True)


def _health_check(base_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=6) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_turn(
    base_url: str,
    *,
    speaker: str,
    wav_bytes: bytes | None = None,
    text: str | None = None,
    image_b64: str | None = None,
    use_hidden_bridge: bool = True,
    play_audio: bool = True,
) -> dict[str, Any]:
    """Stream NDJSON `/chat_stream` response and play 24 kHz PCM chunks immediately as they arrive."""
    url = f"{base_url.rstrip('/')}/chat_stream"
    payload_obj: dict[str, Any] = {
        "speaker": speaker,
        "use_hidden_bridge": use_hidden_bridge,
    }
    if wav_bytes is not None:
        payload_obj["wav_b64"] = base64.b64encode(wav_bytes).decode("ascii")
    if text is not None:
        payload_obj["text"] = text
    if image_b64 is not None:
        payload_obj["image_b64"] = image_b64

    req = urllib.request.Request(
        url,
        data=json.dumps(payload_obj).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Speaker": speaker},
        method="POST",
    )
    t0 = time.perf_counter()
    player = StreamingPCMPlayer(sr=24000, enabled=play_audio)
    player.start()
    first_text_rtt: float | None = None
    first_audio_rtt: float | None = None
    done_event: dict[str, Any] = {}

    print("💬 回复: ", end="", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                ev = json.loads(line)
                etype = ev.get("type")
                if etype == "text_delta":
                    if first_text_rtt is None:
                        first_text_rtt = (time.perf_counter() - t0) * 1000.0
                    print(ev.get("text", ""), end="", flush=True)
                elif etype == "audio_chunk":
                    if first_audio_rtt is None:
                        first_audio_rtt = (time.perf_counter() - t0) * 1000.0
                    player.push_pcm16_bytes(base64.b64decode(ev["pcm16_b64"]))
                elif etype == "done":
                    done_event = ev
        print("", flush=True)
        print(
            f"⚡ 首字回传={(first_text_rtt or 0):.0f}ms (服务端TTFT={done_event.get('ttft_text_ms')}ms) | "
            f"🔊 首包出声={(first_audio_rtt or 0):.0f}ms (服务端TTFA={done_event.get('ttfa_audio_ms')}ms) | "
            f"语音时长={done_event.get('audio_duration_s')}s | 隐状态桥={done_event.get('used_hidden_bridge')}",
            flush=True,
        )
        player.finish_and_wait()
    except KeyboardInterrupt:
        print("\n⏹️  [已打断当前播报]", flush=True)
        player.abort()
    return done_event


def _send_chat_audio_ab(
    base_url: str,
    wav_bytes: bytes,
    *,
    speaker: str,
    image_b64: str | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat_audio"
    payload_obj: dict[str, Any] = {
        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "speaker": speaker,
        "use_hidden_bridge": True,
        "compare_ab": True,
    }
    if image_b64:
        payload_obj["image_b64"] = image_b64
    req = urllib.request.Request(
        url,
        data=json.dumps(payload_obj).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Speaker": speaker},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Mac Real-Time Streaming Voice+Vision Client for Qwen4-Omni")
    ap.add_argument("--url", default="http://127.0.0.1:8767", help="Qwen4-Omni HTTP server URL")
    ap.add_argument("--speaker", default="Chelsie", choices=["Ethan", "Chelsie", "Aiden"])
    ap.add_argument("--max-sec", type=float, default=12.0)
    ap.add_argument("--silence-sec", type=float, default=0.55)
    ap.add_argument("--live", action="store_true", help="Start directly in hands-free continuous conversation mode")
    ap.add_argument(
        "--auto-screen",
        action="store_true",
        help="Automatically attach live Mac screenshot on every spoken turn in --live mode",
    )
    ap.add_argument("--no-play", action="store_true", help="Disable speaker playback")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=== Qwen4-Omni Mac 实时流式语音对话客户端 ===")
    try:
        h = _health_check(args.url)
        print(f"服务端状态: ✅ {json.dumps(h, ensure_ascii=False)}")
    except Exception as e:
        print(f"服务端连接失败 ({args.url}): {e}")
        print("请确认 scripts/serve.py 已启动且 URL/端口转发可达。")
        return 1

    speaker = args.speaker
    bridge_mode = "on" if h.get("bridge") else "off"
    auto_screen = bool(args.auto_screen)

    def _run_live_loop() -> None:
        nonlocal auto_screen
        pending_img_b64: str | None = None

        def _handle_inline_cmd(icmd: str) -> None:
            nonlocal auto_screen, pending_img_b64
            low = icmd.strip().lower()
            if low == "s":
                print("📸 已截取当前 Mac 屏幕！现在直接开口问关于屏幕的问题即可...", flush=True)
                pending_img_b64 = _capture_mac_screen_jpeg_b64()
            elif low in ("sa", "screen", "auto"):
                auto_screen = not auto_screen
                state_s = (
                    "🟢 已开启【每句话自动截屏】模式（模型每轮都能看到你的实时屏幕）"
                    if auto_screen
                    else "⚪ 已关闭每轮自动截屏（回到纯语音极速模式）"
                )
                print(state_s, flush=True)

        mode_hint = " | 📸 每轮自动截屏: 开启" if auto_screen else ""
        print(
            f"\n🟢 已进入【免按键连续实时对话模式{mode_hint}】：直接开口说话，说完约 0.5 秒立即流式出声回复！\n"
            "   💡 监听中随时输入 `s` + 回车 = 截一次当前屏幕；输入 `sa` + 回车 = 开关【每轮说话自动截屏】；按 Ctrl+C 返回菜单。\n",
            flush=True,
        )
        while True:
            try:
                wav_b = _record_mic_16k(
                    max_sec=args.max_sec,
                    silence_sec=args.silence_sec,
                    wait_for_speech_sec=30.0,
                    on_live_stdin_cmd=_handle_inline_cmd,
                )
                if wav_b is None:
                    continue
                turn_img = pending_img_b64
                pending_img_b64 = None
                if turn_img is None and auto_screen:
                    print("📸 [自动同步截取当前屏幕...]", flush=True)
                    turn_img = _capture_mac_screen_jpeg_b64()
                _stream_turn(
                    args.url,
                    speaker=speaker,
                    wav_bytes=wav_b,
                    image_b64=turn_img,
                    use_hidden_bridge=(bridge_mode != "off"),
                    play_audio=(not args.no_play),
                )
                time.sleep(0.18)
            except KeyboardInterrupt:
                print("\n⏸️  已退出连续对话模式，回到主菜单。\n", flush=True)
                break

    print(
        f"当前音色: {speaker} | 合成模式: {'L20 隐状态桥' if bridge_mode == 'on' else '纯文本发声基线'} | 流式低延迟: 开启\n"
        "操作指南:\n"
        "  [live]                  = 进入【免按键连续实时语音对话模式】\n"
        "  [直接回车]              = 单轮说话 -> 实时流式语音回复\n"
        "  [s]                     = 自动截屏 + 说话 -> 看屏幕+流式语音回答\n"
        "  [t:<文字>]              = 直接文字提问 -> 实时流式语音回复\n"
        "  [v:Ethan/Chelsie/Aiden] = 实时切换音色\n"
        "  [b:on / b:off / b:ab]   = 切换 隐状态桥 / 纯文本基线 / A-B 同句双轨盲听对比\n"
        "  [q]                     = 退出\n"
    )

    if args.live:
        _run_live_loop()

    while True:
        try:
            tag = {"on": "Bridge", "off": "Text", "ab": "A/B"}[bridge_mode]
            cmd = input(f"[Qwen4-Omni ({speaker}|{tag})]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if cmd.lower() in ("q", "quit", "exit"):
            break
        if cmd.lower() == "live":
            _run_live_loop()
            continue
        if cmd.lower().startswith("v:"):
            cand = cmd.split(":", 1)[1].strip().capitalize()
            if cand in ("Ethan", "Chelsie", "Aiden"):
                speaker = cand
                print(f"✅ 已切换音色为 {speaker}")
            else:
                print("⚠️ 可选音色: Ethan / Chelsie / Aiden")
            continue
        if cmd.lower() in ("b:on", "b:off", "b:ab"):
            bridge_mode = cmd.lower().split(":", 1)[1]
            desc = {
                "on": "隐状态桥模式（Qwen4 Layer-20 隐状态桥接，流式输出）",
                "off": "纯文本基线模式（无隐状态桥，流式输出）",
                "ab": "A/B 同句双轨现场对比（先播纯文本基线，再播隐状态桥）",
            }[bridge_mode]
            print(f"✅ 已切换合成模式 -> {desc}")
            continue
        if cmd.lower().startswith("t:"):
            qtxt = cmd[2:].strip()
            if not qtxt:
                continue
            _stream_turn(
                args.url,
                speaker=speaker,
                text=qtxt,
                use_hidden_bridge=(bridge_mode != "off"),
                play_audio=(not args.no_play),
            )
            continue

        img_b64 = None
        if cmd.lower() == "s":
            print("📸 正在截取当前 Mac 屏幕...")
            img_b64 = _capture_mac_screen_jpeg_b64()

        wav_bytes = _record_mic_16k(max_sec=args.max_sec, silence_sec=args.silence_sec)
        if not wav_bytes:
            print("⚠️ 未检测到清晰人声，请重试。")
            continue

        if bridge_mode == "ab":
            t0 = time.perf_counter()
            print("🧠 正在生成 纯文本基线 vs Layer-20 隐状态桥 同句双轨对比音频...", flush=True)
            res = _send_chat_audio_ab(args.url, wav_bytes, speaker=speaker, image_b64=img_b64)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            print(f"💬 回复: {res.get('reply_text', '')} (总耗时={rtt_ms:.0f}ms)", flush=True)
            if not args.no_play:
                if res.get("wav_a_b64"):
                    print("🔊 [1/2] 播放 纯文本基线（无隐状态桥）...", flush=True)
                    _play_wav_bytes_mac(base64.b64decode(res["wav_a_b64"]))
                    time.sleep(0.3)
                if res.get("wav_b64"):
                    print("🔊 [2/2] 播放 Layer-20 隐状态桥输出...", flush=True)
                    _play_wav_bytes_mac(base64.b64decode(res["wav_b64"]))
        else:
            _stream_turn(
                args.url,
                speaker=speaker,
                wav_bytes=wav_bytes,
                image_b64=img_b64,
                use_hidden_bridge=(bridge_mode != "off"),
                play_audio=(not args.no_play),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
