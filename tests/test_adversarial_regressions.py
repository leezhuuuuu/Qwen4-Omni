"""Regression tests for empirically discovered boundary & server error-handling bugs."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import http.client
import threading

import numpy as np
import pytest

from qwen4_omni.agc_utils import causal_resample_to_16k
from scripts.bench import _build_mock_pipeline
from scripts.serve import build_handler


@pytest.mark.parametrize("src_sr", [8000, 16000, 24000, 44100, 48000])
def test_causal_resample_to_16k_empty_input_returns_zero_frames(src_sr: int) -> None:
    out = causal_resample_to_16k(np.zeros(0, dtype=np.float32), src_sr=src_sr)
    assert out.shape == (1, 1, 0)
    assert out.dtype == torch_float32()


def torch_float32():
    import torch

    return torch.float32


def test_serve_malformed_json_missing_fields_and_invalid_wav_return_4xx() -> None:
    pipe = _build_mock_pipeline(zero_lora=False)
    handler_cls = build_handler(pipe, default_speaker="Chelsie")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _post(path: str, body: bytes, content_type: str) -> tuple[int, str]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": content_type})
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8", errors="replace")
        finally:
            conn.close()

    try:
        for ep in ("/chat_text", "/chat_audio", "/transcribe", "/chat_stream"):
            status, _ = _post(ep, b"{bad json", "application/json")
            assert 400 <= status < 500, f"Expected 4xx for malformed JSON on {ep}, got {status}"

        for ep in ("/chat_audio", "/transcribe"):
            status, _ = _post(ep, b'{"mode":"asr"}', "application/json")
            assert 400 <= status < 500, f"Expected 4xx for missing wav_b64 on {ep}, got {status}"

        for ep in ("/chat_audio", "/transcribe"):
            status, _ = _post(ep, b"", "audio/wav")
            assert 400 <= status < 500, f"Expected 4xx for empty raw WAV on {ep}, got {status}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
