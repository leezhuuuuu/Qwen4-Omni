#!/usr/bin/env python3
"""HTTP/NDJSON real-time streaming voice and multimodal server backed by Qwen4OmniPipeline."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
from typing import Any
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.agc_utils import resample_to_16k
from qwen4_omni.pipeline import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BRIDGE_REPO,
    Qwen4OmniPipeline,
)


class _BadRequestError(ValueError):
    """Raised when an HTTP client sends malformed JSON, missing fields, or invalid media payloads."""


def _decode_b64_bytes(val: Any, field_name: str) -> bytes:
    if not isinstance(val, str) or not val.strip():
        raise _BadRequestError(f"Field '{field_name}' must be a non-empty base64 string.")
    try:
        return base64.b64decode(val, validate=True)
    except Exception as exc:
        raise _BadRequestError(f"Invalid base64 in '{field_name}': {exc}") from exc


def _parse_json_object(raw: bytes) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        text = raw.decode("utf-8")
        obj = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _BadRequestError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(obj, dict):
        raise _BadRequestError("JSON request body must be a JSON object.")
    return obj


def _parse_max_new_tokens(val: Any, default: int = 96) -> int:
    if val is None:
        return default
    try:
        n = int(val)
    except (TypeError, ValueError) as exc:
        raise _BadRequestError(f"Invalid 'max_new_tokens': {val!r}") from exc
    if n < 1:
        raise _BadRequestError("'max_new_tokens' must be >= 1.")
    return n


def _decode_wav_bytes_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes into 16 kHz mono float32 PCM using soundfile with stdlib wave fallback."""
    if not wav_bytes:
        raise _BadRequestError("Empty audio payload.")
    try:
        try:
            import soundfile as sf  # type: ignore

            pcm, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        except Exception:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sr <= 0 or n_ch <= 0:
                raise _BadRequestError("Invalid WAV header parameters.")
            if sw == 2:
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sw == 1:
                pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise _BadRequestError(f"Unsupported WAV sample width: {sw} bytes.")
            if n_ch > 1:
                pcm = pcm.reshape(-1, n_ch)
        if pcm.ndim == 2:
            pcm = pcm.mean(axis=1)
        return resample_to_16k(pcm.astype(np.float32), int(sr))
    except _BadRequestError:
        raise
    except Exception as exc:
        raise _BadRequestError(f"Invalid WAV audio payload: {exc}") from exc


def _encode_wav_b64(wav: np.ndarray | None, sample_rate: int = 24000) -> str:
    """Encode float32 waveform into base64 PCM16 WAV bytes."""
    arr = np.asarray(wav if wav is not None else np.zeros(0, dtype=np.float32), dtype=np.float32).reshape(-1)
    buf = io.BytesIO()
    try:
        import soundfile as sf  # type: ignore

        sf.write(buf, arr, int(sample_rate), format="WAV", subtype="PCM_16")
    except Exception:
        pcm16 = np.clip(np.nan_to_num(arr, nan=0.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_image_b64(image_b64: Any) -> Any | None:
    if image_b64 is None or image_b64 == "":
        return None
    raw_img = _decode_b64_bytes(image_b64, "image_b64")
    try:
        from PIL import Image

        return Image.open(io.BytesIO(raw_img)).convert("RGB")
    except Exception as exc:
        raise _BadRequestError(f"Invalid image payload in 'image_b64': {exc}") from exc


def build_handler(pipeline: Qwen4OmniPipeline, *, default_speaker: str = "Chelsie"):
    """Construct the HTTP request handler bound to a Qwen4OmniPipeline instance."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt: str, *a: Any) -> None:
            print(f"[Qwen4-Omni-HTTP] {fmt % a}", flush=True)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except (TypeError, ValueError) as exc:
                raise _BadRequestError(f"Invalid Content-Length header: {raw_len!r}") from exc
            if length < 0:
                raise _BadRequestError(f"Negative Content-Length header: {length}")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "bridge": bool(
                            pipeline.talker is not None and getattr(pipeline.talker, "hidden_bridge", None) is not None
                        ),
                        "has_lora": bool(pipeline.has_lora),
                        "has_stage1a_zero_lora": bool(pipeline.projector_zero_lora is not None),
                        "streaming": True,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            stream_headers_sent = False
            try:
                if self.path == "/chat_stream":
                    raw = self._read_body()
                    body_j = _parse_json_object(raw)
                    spk = str(body_j.get("speaker") or self.headers.get("X-Speaker") or default_speaker)
                    use_bridge = body_j.get("use_hidden_bridge")
                    if use_bridge is not None:
                        use_bridge = bool(use_bridge)
                    zero_lora = body_j.get("use_zero_lora", body_j.get("zero_lora"))
                    if zero_lora is not None:
                        zero_lora = bool(zero_lora)
                    image_pil = _decode_image_b64(body_j.get("image_b64"))
                    pcm = (
                        _decode_wav_bytes_16k(_decode_b64_bytes(body_j["wav_b64"], "wav_b64"))
                        if ("wav_b64" in body_j and body_j["wav_b64"] is not None)
                        else None
                    )
                    user_text = body_j.get("text")
                    max_new_tokens = _parse_max_new_tokens(body_j.get("max_new_tokens"), default=96)
                    system_prompt = body_j.get("system_prompt")

                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    stream_headers_sent = True
                    try:
                        for event in pipeline.stream_chat(
                            audio=pcm,
                            audio_sr=16000,
                            image=image_pil,
                            text=user_text,
                            speaker=spk,
                            system_prompt=system_prompt,
                            zero_lora=zero_lora,
                            use_hidden_bridge=use_bridge,
                            max_new_tokens=max_new_tokens,
                        ):
                            line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                if self.path == "/chat_text":
                    raw = self._read_body()
                    body_j = _parse_json_object(raw)
                    spk = str(body_j.get("speaker") or self.headers.get("X-Speaker") or default_speaker)
                    use_bridge = body_j.get("use_hidden_bridge")
                    if use_bridge is None:
                        hdr = self.headers.get("X-Use-Bridge")
                        use_bridge = (hdr.lower() not in ("0", "false", "off", "no")) if hdr is not None else None
                    else:
                        use_bridge = bool(use_bridge)
                    zero_lora = body_j.get("use_zero_lora", body_j.get("zero_lora"))
                    if zero_lora is not None:
                        zero_lora = bool(zero_lora)
                    image_pil = _decode_image_b64(body_j.get("image_b64"))
                    max_new_tokens = _parse_max_new_tokens(body_j.get("max_new_tokens"), default=96)
                    out = pipeline.generate(
                        audio=None,
                        image=image_pil,
                        text=str(body_j.get("text", "")),
                        speaker=spk,
                        system_prompt=body_j.get("system_prompt"),
                        zero_lora=zero_lora,
                        use_hidden_bridge=use_bridge,
                        synthesize_audio=True,
                        max_new_tokens=max_new_tokens,
                    )
                    self._send_json(
                        200,
                        {
                            "reply_text": out.text,
                            "wav_b64": _encode_wav_b64(out.audio, out.sample_rate),
                            "sample_rate": out.sample_rate,
                            "ttft_ms": out.ttft_ms,
                            "ttfa_ms": out.ttfa_ms,
                            "total_ms": out.total_ms,
                            "rtf": out.rtf,
                            "used_hidden_bridge": out.used_hidden_bridge,
                            "zero_lora": out.zero_lora,
                            "speaker": spk,
                            **out.stats,
                        },
                    )
                    return

                if self.path == "/chat_audio":
                    raw = self._read_body()
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    spk = self.headers.get("X-Speaker") or default_speaker
                    hdr_bridge = self.headers.get("X-Use-Bridge")
                    use_bridge: bool | None = (
                        (hdr_bridge.lower() not in ("0", "false", "off", "no")) if hdr_bridge is not None else None
                    )
                    compare_ab = self.headers.get("X-Compare-AB", "false").lower() in ("1", "true", "on", "yes")
                    zero_lora: bool | None = None
                    image_pil = None
                    user_text = None
                    system_prompt = None
                    max_new_tokens = 96

                    if "application/json" in ctype:
                        body_j = _parse_json_object(raw)
                        if "wav_b64" not in body_j or body_j["wav_b64"] is None:
                            raise _BadRequestError("Missing required field: 'wav_b64'.")
                        wav_bytes = _decode_b64_bytes(body_j["wav_b64"], "wav_b64")
                        spk = str(body_j.get("speaker") or spk)
                        if "use_hidden_bridge" in body_j:
                            use_bridge = bool(body_j["use_hidden_bridge"])
                        if "compare_ab" in body_j:
                            compare_ab = bool(body_j["compare_ab"])
                        if "use_zero_lora" in body_j or "zero_lora" in body_j:
                            zero_lora = bool(body_j.get("use_zero_lora", body_j.get("zero_lora")))
                        image_pil = _decode_image_b64(body_j.get("image_b64"))
                        user_text = body_j.get("text")
                        system_prompt = body_j.get("system_prompt")
                        max_new_tokens = _parse_max_new_tokens(body_j.get("max_new_tokens"), default=96)
                    else:
                        wav_bytes = raw

                    pcm = _decode_wav_bytes_16k(wav_bytes)
                    if compare_ab:
                        cmp_res = pipeline.compare_hidden_bridge(
                            audio=pcm,
                            audio_sr=16000,
                            image=image_pil,
                            text=user_text,
                            speaker=spk,
                            zero_lora=zero_lora,
                        )
                        sr = int(cmp_res.get("sample_rate", 24000))
                        txt_meta = {k: v for k, v in cmp_res["text_only"].items() if k != "audio"}
                        br_meta = {k: v for k, v in cmp_res["hidden_bridge"].items() if k != "audio"}
                        self._send_json(
                            200,
                            {
                                "reply_text": cmp_res["reply_text"],
                                "wav_b64": _encode_wav_b64(cmp_res["hidden_bridge"]["audio"], sr),
                                "wav_a_b64": _encode_wav_b64(cmp_res["text_only"]["audio"], sr),
                                "sample_rate": sr,
                                "compare_ab": True,
                                "used_hidden_bridge": bool(cmp_res["hidden_bridge"].get("used_hidden_bridge", False)),
                                "zero_lora": bool(cmp_res.get("zero_lora", False)),
                                "speaker": spk,
                                "text_only_stats": txt_meta,
                                "hidden_bridge_stats": br_meta,
                                **cmp_res.get("thinker_stats", {}),
                                **br_meta,
                            },
                        )
                        return

                    out = pipeline.generate(
                        audio=pcm,
                        audio_sr=16000,
                        image=image_pil,
                        text=user_text,
                        speaker=spk,
                        system_prompt=system_prompt,
                        zero_lora=zero_lora,
                        use_hidden_bridge=use_bridge,
                        synthesize_audio=True,
                        max_new_tokens=max_new_tokens,
                    )
                    self._send_json(
                        200,
                        {
                            "reply_text": out.text,
                            "wav_b64": _encode_wav_b64(out.audio, out.sample_rate),
                            "sample_rate": out.sample_rate,
                            "ttft_ms": out.ttft_ms,
                            "ttfa_ms": out.ttfa_ms,
                            "total_ms": out.total_ms,
                            "rtf": out.rtf,
                            "used_hidden_bridge": out.used_hidden_bridge,
                            "zero_lora": out.zero_lora,
                            "speaker": spk,
                            **out.stats,
                        },
                    )
                    return

                if self.path == "/transcribe":
                    raw = self._read_body()
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    mode = "asr"
                    use_zero_lora: bool | None = None
                    compare_lora = False
                    image_pil = None
                    max_new_tokens = 96

                    if "application/json" in ctype:
                        body_j = _parse_json_object(raw)
                        if "wav_b64" not in body_j or body_j["wav_b64"] is None:
                            raise _BadRequestError("Missing required field: 'wav_b64'.")
                        wav_bytes = _decode_b64_bytes(body_j["wav_b64"], "wav_b64")
                        mode = str(body_j.get("mode", "asr"))
                        if "use_zero_lora" in body_j or "zero_lora" in body_j:
                            use_zero_lora = bool(body_j.get("use_zero_lora", body_j.get("zero_lora")))
                        compare_lora = bool(body_j.get("compare_lora", False))
                        image_pil = _decode_image_b64(body_j.get("image_b64"))
                        max_new_tokens = _parse_max_new_tokens(body_j.get("max_new_tokens"), default=96)
                    else:
                        wav_bytes = raw

                    pcm = _decode_wav_bytes_16k(wav_bytes)
                    res = pipeline.transcribe(
                        pcm,
                        audio_sr=16000,
                        mode=mode,
                        image=image_pil,
                        zero_lora=use_zero_lora,
                        compare_lora=compare_lora,
                        max_new_tokens=max_new_tokens,
                    )
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": "not_found"})
            except _BadRequestError as exc:
                if not stream_headers_sent:
                    self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                if not stream_headers_sent:
                    self._send_json(500, {"error": f"internal_error: {exc}"})

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Qwen4-Omni HTTP/NDJSON streaming voice & multimodal inference server."
    )
    ap.add_argument("--bridge-repo", default=DEFAULT_BRIDGE_REPO, help="HF repo ID or local dir for bridge weights")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="HF repo ID or local path for Qwen4 base model")
    ap.add_argument("--components-dir", default=None, help="Directory containing extracted Qwen3-Omni components")
    ap.add_argument("--cache-dir", default=None, help="Optional cache/weights directory")
    ap.add_argument("--host", default="0.0.0.0", help="Server bind host")
    ap.add_argument("--port", type=int, default=8767, help="Server listen port")
    ap.add_argument("--speaker", default="Chelsie", choices=["Ethan", "Chelsie", "Aiden"], help="Default output speaker")
    ap.add_argument("--zero-lora", action="store_true", help="Default to zero-LoRA projector-only audio branch")
    ap.add_argument("--no-hidden-bridge", action="store_true", help="Disable Layer-20 hidden bridge by default")
    ap.add_argument("--no-warmup", action="store_true", help="Skip kernel warmup on startup")
    ap.add_argument("--device", default="cuda:0", help="Target execution device (e.g. cuda:0, cpu)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pipeline = Qwen4OmniPipeline.from_pretrained(
        args.bridge_repo,
        base_model=args.base_model,
        components_dir=args.components_dir,
        cache_dir=args.cache_dir,
        device=args.device,
        zero_lora=args.zero_lora,
        use_hidden_bridge=not args.no_hidden_bridge,
        load_talker=True,
    )
    if not args.no_warmup:
        pipeline.warmup(speaker=args.speaker)

    handler_cls = build_handler(pipeline, default_speaker=args.speaker)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"[Qwen4-Omni] Listening on http://{args.host}:{args.port} (speaker={args.speaker})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
