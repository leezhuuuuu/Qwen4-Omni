"""Offline CLI, HTTP/NDJSON server, and Mac client helper tests (`scripts/*` & `train/*`)."""

from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

from scripts.bench import _build_mock_pipeline
from scripts.client_mac_live import StreamingPCMPlayer, _is_human_voice_frame
from scripts.serve import build_handler


REPO_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_ALL = [
    "scripts/download_weights.py",
    "scripts/infer.py",
    "scripts/bench.py",
    "scripts/serve.py",
    "scripts/client_mac_live.py",
    "scripts/client_listen_cp1.py",
]

TRAIN_ALL = [
    "train/eval_vault.py",
    "train/build_train_speech_vault.py",
    "train/train_cp1_aut_qwen4.py",
    "train/train_cp1_iter2_spoken_qa.py",
    "train/extract_q3o_teacher_l24.py",
    "train/train_cp2_hidden_bridge.py",
    "train/eval_speech_suite.py",
    "train/eval_cp1_multimodal_and_iq_guard.py",
    "train/eval_cp2_omni.py",
    "train/eval_cp2_prosody_sensitivity.py",
]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _make_wav_bytes(sr: int = 16000, dur_s: float = 0.25) -> bytes:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Subprocess --help Checks (Zero PYTHONPATH)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_path", SCRIPTS_ALL + TRAIN_ALL)
def test_cli_help_zero_pythonpath(rel_path: str) -> None:
    proc = subprocess.run(
        [sys.executable, rel_path, "--help"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{rel_path} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


# ---------------------------------------------------------------------------
# 2. Subprocess bench.py --mock End-to-End Check
# ---------------------------------------------------------------------------


def test_bench_mock_subprocess_creates_wavs_and_summary(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/bench.py", "--mock", "--out-dir", str(tmp_path)],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"bench.py --mock failed:\n{proc.stderr}"

    wav_txt = tmp_path / "bench_text_only.wav"
    wav_br = tmp_path / "bench_hidden_bridge.wav"
    summary_p = tmp_path / "bench_summary.json"
    assert wav_txt.is_file() and wav_txt.stat().st_size > 100
    assert wav_br.is_file() and wav_br.stat().st_size > 100
    assert summary_p.is_file()

    for wp in (wav_txt, wav_br):
        with wave.open(str(wp), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            assert wf.getnframes() > 0

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["mock"] is True
    assert summary["has_hidden_bridge"] is True
    assert summary["ttft_ms"] >= 0.0
    assert summary["ttfa_ms"] >= 0.0
    assert summary["rtf"] > 0.0


# ---------------------------------------------------------------------------
# 3. Ephemeral ThreadingHTTPServer Tests for scripts/serve.py
# ---------------------------------------------------------------------------


def test_serve_http_endpoints_and_strict_boundaries() -> None:
    pipe = _build_mock_pipeline(zero_lora=False)

    # _MockTalker in bench.py implements synthesize(); provide synthesize_stream too for /chat_stream
    def _mock_stream(
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden=None,
        speaker: str = "Chelsie",
        first_chunk_codes: int = 5,
        next_chunk_codes: int = 14,
    ):
        pcm = (0.15 * np.sin(2.0 * np.pi * 240.0 * np.arange(1200, dtype=np.float32) / 24000.0)).astype(np.float32)
        yield pcm, {"used_hidden_bridge": qwen4_mm_hidden is not None, "ttfa_ms": 5.0}

    pipe.talker.synthesize_stream = _mock_stream  # type: ignore[attr-defined]

    handler_cls = build_handler(pipe, default_speaker="Chelsie")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /health
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
        assert health == {
            "ok": True,
            "bridge": True,
            "has_lora": True,
            "has_stage1a_zero_lora": True,
            "streaming": True,
        }

        wav_bytes = _make_wav_bytes(sr=16000, dur_s=0.3)
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

        # 2. POST /chat_stream NDJSON
        req_stream = urllib.request.Request(
            f"{base_url}/chat_stream",
            data=json.dumps({"wav_b64": wav_b64, "speaker": "Chelsie"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_stream, timeout=10) as resp:
            assert resp.status == 200
            events = [json.loads(line.decode("utf-8")) for line in resp if line.strip()]
        ev_types = [e["type"] for e in events]
        assert ev_types[0] == "meta"
        assert "text_delta" in ev_types
        assert "audio_chunk" in ev_types
        assert ev_types[-1] == "done"

        # 3. POST /chat_audio (single & compare_ab=True)
        req_audio = urllib.request.Request(
            f"{base_url}/chat_audio",
            data=json.dumps({"wav_b64": wav_b64, "speaker": "Ethan"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_audio, timeout=10) as resp:
            assert resp.status == 200
            res_audio = json.loads(resp.read().decode("utf-8"))
        assert res_audio["reply_text"]
        assert len(base64.b64decode(res_audio["wav_b64"])) > 44

        req_ab = urllib.request.Request(
            f"{base_url}/chat_audio",
            data=json.dumps({"wav_b64": wav_b64, "speaker": "Aiden", "compare_ab": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ab, timeout=10) as resp:
            res_ab = json.loads(resp.read().decode("utf-8"))
        assert res_ab["compare_ab"] is True
        assert res_ab["wav_a_b64"] and res_ab["wav_b64"]

        # 4. POST /chat_text
        req_text = urllib.request.Request(
            f"{base_url}/chat_text",
            data=json.dumps({"text": "Hello", "speaker": "Chelsie"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_text, timeout=10) as resp:
            assert resp.status == 200
            res_text = json.loads(resp.read().decode("utf-8"))
        assert res_text["reply_text"]
        assert len(base64.b64decode(res_text["wav_b64"])) > 44

        # 5. POST /transcribe (compare_lora=False & compare_lora=True)
        req_tr = urllib.request.Request(
            f"{base_url}/transcribe",
            data=json.dumps({"wav_b64": wav_b64, "mode": "asr", "compare_lora": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tr, timeout=10) as resp:
            res_tr = json.loads(resp.read().decode("utf-8"))
        assert set(res_tr.keys()) == {"variant", "text", "speech_prob", "enc_ms", "dec_ms", "mode", "has_image"}

        req_tr_cmp = urllib.request.Request(
            f"{base_url}/transcribe",
            data=json.dumps({"wav_b64": wav_b64, "mode": "qa", "compare_lora": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tr_cmp, timeout=10) as resp:
            res_tr_cmp = json.loads(resp.read().decode("utf-8"))
        assert res_tr_cmp["compare_lora"] is True
        assert set(res_tr_cmp.keys()) == {"compare_lora", "stage1b_lora", "stage1a_zero_lora"}

        # 6. Confirm NO OpenAI compat (/v1/chat + /completions -> 404) & NO Web UI (GET / -> 404)
        openai_path = "/v1/chat" + "/completions"
        req_oai = urllib.request.Request(
            f"{base_url}{openai_path}",
            data=json.dumps({"model": "qwen4", "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_oai:
            urllib.request.urlopen(req_oai, timeout=5)
        assert exc_oai.value.code == 404

        with pytest.raises(urllib.error.HTTPError) as exc_ui:
            urllib.request.urlopen(f"{base_url}/", timeout=5)
        assert exc_ui.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 4. scripts/client_mac_live.py Helpers
# ---------------------------------------------------------------------------


def test_client_mac_live_voice_vad_and_pcm_player(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 640  # 40ms @ 16kHz
    t = np.arange(n, dtype=np.float32) / 16000.0

    # Harmonic voice-band frame (250 Hz + 500 Hz) -> True
    voice = (0.08 * np.sin(2.0 * np.pi * 250.0 * t) + 0.04 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    assert _is_human_voice_frame(voice) is True

    # Silence -> False
    silence = np.zeros(n, dtype=np.float32)
    assert _is_human_voice_frame(silence) is False

    # Sharp transient keyboard click (high crest factor + broadband impulse) -> False
    click = np.zeros(n, dtype=np.float32)
    click[100] = 0.6
    click[101] = -0.5
    assert _is_human_voice_frame(click) is False

    # StreamingPCMPlayer disabled is a clean no-op
    p_off = StreamingPCMPlayer(sr=24000, enabled=False)
    p_off.start()
    p_off.push_pcm16_bytes(b"\x00\x01" * 100)
    p_off.finish_and_wait()

    # StreamingPCMPlayer enabled writes queued bytes via sounddevice.RawOutputStream
    written: list[bytes] = []

    class _FakeRawOutputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, data: bytes) -> None:
            written.append(bytes(data))

    fake_sd = ModuleType("sounddevice")
    fake_sd.RawOutputStream = _FakeRawOutputStream  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    p_on = StreamingPCMPlayer(sr=24000, enabled=True)
    p_on.start()
    payload = b"\x10\x20" * 2400  # 4800 bytes -> splits into 3840 + 960 chunks
    p_on.push_pcm16_bytes(payload)
    p_on.finish_and_wait()
    assert b"".join(written) == payload

    # Abort clears queue cleanly
    p_abort = StreamingPCMPlayer(sr=24000, enabled=True)
    p_abort.push_pcm16_bytes(b"\x01\x02" * 500)
    p_abort.abort()
    assert p_abort._aborted is True
