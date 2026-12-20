"""Offline CPU tests for Qwen4OmniPipeline and HuggingFace bridge path alignment."""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import wave

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from qwen4_omni.audio_tokens import AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN
import qwen4_omni.pipeline as pipeline_mod
from qwen4_omni.pipeline import (
    BRIDGE_SUBPATHS,
    DEFAULT_BASE_MODEL,
    DEFAULT_BRIDGE_REPO,
    Qwen4OmniOutput,
    Qwen4OmniPipeline,
    resolve_bridge_paths,
)


# ---------------------------------------------------------------------------
# Lightweight CPU Mock Components for Qwen4OmniPipeline
# ---------------------------------------------------------------------------


class _MockTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<unk>": 0,
            "<pad>": 1,
            "<|im_end|>": 2,
            AUDIO_START_TOKEN: 3,
            AUDIO_PAD_TOKEN: 4,
            AUDIO_END_TOKEN: 5,
            "<|image_pad|>": 6,
        }
        self._reply_map = {
            10: "Hello, ",
            11: "vision ",
            12: "and ",
            13: "audio ",
            14: "bridge ",
            15: "ready!",
        }

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids: list[int] = []
        i = 0
        specials = (AUDIO_START_TOKEN, AUDIO_PAD_TOKEN, AUDIO_END_TOKEN, "<|image_pad|>", "<|im_end|>")
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(16 + (ord(text[i]) % 20))
                i += 1
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._reply_map.get(int(t), "") for t in token_ids)


class _MockImageProcessor:
    def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        return {
            "pixel_values": torch.ones((4, 16), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
        }


class _MockPlainQwen4Model(nn.Module):
    """Mock model without split language_model (exercises qwen4_embeds_forward fallback)."""

    def __init__(self, dim: int = 32, vocab_size: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.config = SimpleNamespace(image_token_id=6)
        self._reply_seq = [10, 11, 12, 13, 14, 15, 2]
        self._init_len: int | None = None
        self.adapter_disabled = False
        self.disable_adapter_calls = 0
        self.seen_audio_in_forward = 0

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: Any = None, return_dict: bool = True):
        return SimpleNamespace(pooler_output=[torch.full((4, 32), 0.25, dtype=torch.float32)])

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disable_adapter_calls += 1
        prev = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = prev

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        seq_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(input_ids.shape[1])
        if self._init_len is None or seq_len <= self._init_len:
            self._init_len = seq_len
            step_idx = 0
        else:
            step_idx = min(seq_len - self._init_len, len(self._reply_seq) - 1)
        next_tok = self._reply_seq[step_idx]
        logits = torch.full((1, 1, 64), -10.0, dtype=torch.float32)
        logits[0, 0, next_tok] = 10.0
        return SimpleNamespace(logits=logits)


class _MockSplitQwen4Model(nn.Module):
    """Mock model WITH 20 layers (tests Layer-20 hook registration & hidden extraction)."""

    def __init__(self, dim: int = 32, vocab_size: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.config = SimpleNamespace(
            image_token_id=6,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            get_text_config=lambda decoder=True: SimpleNamespace(num_hidden_layers=20),
        )
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.adapter_disabled = False
        self.disable_adapter_calls = 0

        class _Layer(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.05

        class _SplitLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_Layer() for _ in range(20)])
                self.step = 0
                self.last_ple_ids: torch.Tensor | None = None

            def forward(
                self,
                input_ids=None,
                inputs_embeds=None,
                ple_input_ids=None,
                position_ids=None,
                cache=None,
                use_cache=True,
                output_hidden_states=False,
            ):
                self.last_ple_ids = ple_input_ids
                h = inputs_embeds
                for layer in self.layers:
                    h = layer(h)
                # Drive deterministic reply token via lm_head argmax
                seq = [10, 14, 15, 2]
                tok = seq[min(self.step, len(seq) - 1)]
                self.step += 1
                out = torch.zeros_like(h)
                out[:, -1, tok % h.shape[-1]] = 20.0
                if ple_input_ids is not None and ple_input_ids.shape[1] > 1:
                    self.step = 1
                return SimpleNamespace(last_hidden_state=out)

        class _Base(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab_size, dim)
                self.language_model = _SplitLM()

            def get_input_embeddings(self) -> nn.Embedding:
                return self.emb

            def get_image_features(self, pixel_values, image_grid_thw=None, return_dict=True):
                return SimpleNamespace(pooler_output=torch.full((4, dim), 0.3, dtype=torch.float32))

        self.model = _Base()
        with torch.no_grad():
            self.lm_head.weight.zero_()
            for t in (10, 14, 15, 2):
                self.lm_head.weight[t, t % dim] = 1.0

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disable_adapter_calls += 1
        prev = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = prev


class _MockAuT:
    def __init__(self) -> None:
        self.received_lengths: list[int] = []

    def encode_waveform_16k(self, pcm_16k: np.ndarray) -> torch.Tensor:
        self.received_lengths.append(int(len(pcm_16k)))
        n_frames = max(4, min(16, len(pcm_16k) // 1280))
        return torch.ones((n_frames, 32), dtype=torch.float32) * 0.5


class _RecordingProjector(nn.Module):
    def __init__(self, name: str, gate_logit: float = 4.0) -> None:
        super().__init__()
        self.name = name
        self.gate_logit = gate_logit
        self.calls = 0

    def acoustic_gate_logits(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.full((feats.shape[0],), self.gate_logit, dtype=torch.float32)

    def forward(self, feats: torch.Tensor, apply_energy_gate: bool = True) -> torch.Tensor:
        self.calls += 1
        return feats.float()


class _RecordingTalker:
    SAMPLE_RATE = 24000

    def __init__(self) -> None:
        self.hidden_bridge = object()
        self.seen_mm_hidden: list[bool] = []

    def synthesize(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Chelsie",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        used = qwen4_mm_hidden is not None
        self.seen_mm_hidden.append(used)
        n = 2400
        t = np.arange(n, dtype=np.float32) / float(self.SAMPLE_RATE)
        freq = 300.0 if used else 200.0
        wav = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return wav, {
            "speaker": speaker,
            "used_hidden_bridge": used,
            "num_codes": 4,
            "duration_s": round(n / float(self.SAMPLE_RATE), 3),
            "talker_ms": 5.0,
            "vocoder_ms": 2.0,
            "total_ms": 7.0,
            "rtf": 0.07,
            "est_streaming_ttfa_ms": 4.0,
        }

    def synthesize_stream(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Chelsie",
        first_chunk_codes: int = 5,
        next_chunk_codes: int = 14,
    ):
        used = qwen4_mm_hidden is not None
        self.seen_mm_hidden.append(used)
        chunk = (0.2 * np.sin(2.0 * np.pi * 240.0 * np.arange(1200, dtype=np.float32) / 24000.0)).astype(np.float32)
        yield chunk, {"used_hidden_bridge": used, "ttfa_ms": 3.5}


# ---------------------------------------------------------------------------
# 1. HuggingFace Bridge Constants & Local Resolution
# ---------------------------------------------------------------------------


def test_hf_bridge_constants_and_local_resolve(tmp_path: Path) -> None:
    assert DEFAULT_BRIDGE_REPO == "leezhuuu/Qwen4-Omni-35B-A3B-Bridge"
    assert DEFAULT_BASE_MODEL == "Qwen/Qwen4-35B-A3B-FP8"
    assert BRIDGE_SUBPATHS == {
        "cp1_projector": "cp1_aut_qwen4/cp1_aut_qwen4_projector.pt",
        "cp1_lora_dir": "cp1_aut_qwen4/cp1_switchable_audio_lora",
        "cp1_zero_lora_projector": "cp1_aut_qwen4/stage1a_proj_only/cp1_aut_qwen4_projector.pt",
        "cp2_hidden_bridge": "cp2_talker_bridge/cp2_l20_talker_bridge.pt",
    }

    # Materialize exact local HF layout
    for key, sub in BRIDGE_SUBPATHS.items():
        p = tmp_path / sub
        if key == "cp1_lora_dir":
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text("{}", encoding="utf-8")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

    res_all = resolve_bridge_paths(tmp_path, include_zero_lora=True)
    for key, sub in BRIDGE_SUBPATHS.items():
        assert res_all[key] == tmp_path / sub
        assert res_all[key] is not None and res_all[key].exists()

    res_no_zero = resolve_bridge_paths(tmp_path, include_zero_lora=False)
    assert res_no_zero["cp1_zero_lora_projector"] is None
    assert res_no_zero["cp1_projector"] == tmp_path / BRIDGE_SUBPATHS["cp1_projector"]

    # Non-existent repo with download_if_repo=False and cache_dir
    res_cached = resolve_bridge_paths("nonexistent/repo", cache_dir=tmp_path, download_if_repo=False)
    assert res_cached["cp1_projector"] == tmp_path / BRIDGE_SUBPATHS["cp1_projector"]


# ---------------------------------------------------------------------------
# 2. Qwen4OmniPipeline End-to-End CPU Tests
# ---------------------------------------------------------------------------


def _write_test_wav(path: Path, sr: int = 48000, duration_s: float = 0.5, channels: int = 2) -> None:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    mono = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    if channels > 1:
        data = np.stack([mono] * channels, axis=1)
    else:
        data = mono
    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def test_pipeline_generate_wav_image_text_adapter_and_bridge_controls(tmp_path: Path) -> None:
    model = _MockPlainQwen4Model()
    proj_lora = _RecordingProjector("lora")
    proj_zero = _RecordingProjector("zero_lora")
    aut = _MockAuT()
    talker = _RecordingTalker()

    pipe = Qwen4OmniPipeline(
        model=model,
        processor=SimpleNamespace(tokenizer=_MockTokenizer(), image_processor=_MockImageProcessor(), image_token_id=6),
        aut=aut,
        projector=proj_lora,
        projector_zero_lora=proj_zero,
        talker=talker,
        has_lora=True,
        zero_lora=False,
        use_hidden_bridge=True,
        device="cpu",
        dtype=torch.float32,
    )

    # 1. Audio WAV file (48 kHz stereo -> auto-resampled to 16 kHz) + PIL Image + text
    wav_in = tmp_path / "input_48k_stereo.wav"
    _write_test_wav(wav_in, sr=48000, duration_s=0.5, channels=2)
    img = Image.new("RGB", (64, 64), color=(12, 128, 240))

    out1 = pipe.generate(audio=wav_in, image=img, text="Describe screen", speaker="Chelsie")
    assert isinstance(out1, Qwen4OmniOutput)
    assert out1.text == "Hello, vision and audio bridge ready!"
    assert out1.sample_rate == 24000
    assert out1.audio is not None and out1.audio.size == 2400
    assert out1.used_hidden_bridge is True
    assert out1.zero_lora is False
    assert aut.received_lengths[-1] == 8000  # 0.5s * 16000 Hz
    assert proj_lora.calls == 1 and proj_zero.calls == 0
    assert model.disable_adapter_calls == 0
    assert talker.seen_mm_hidden[-1] is True

    # 2. zero_lora=True swaps projector to projector_zero_lora AND calls disable_adapter()
    out2 = pipe.generate(audio=wav_in, text="Zero lora test", zero_lora=True, use_hidden_bridge=False)
    assert out2.zero_lora is True
    assert out2.used_hidden_bridge is False
    assert proj_zero.calls == 1
    assert model.disable_adapter_calls == 1
    assert talker.seen_mm_hidden[-1] is False

    # 3. audio=None (pure text/vision turn) MUST disable adapter even when zero_lora=False
    out3 = pipe.generate(audio=None, image=img, text="Pure vision text turn", zero_lora=False)
    assert out3.audio is not None
    assert model.disable_adapter_calls == 2

    # Pure text turn (no audio, no image) disables adapter AND does not send mm_hidden
    out4 = pipe.generate(audio=None, image=None, text="Pure text turn", zero_lora=False)
    assert out4.audio is not None
    assert out4.used_hidden_bridge is False
    assert model.disable_adapter_calls == 3


def test_pipeline_stream_chat_transcribe_compare_and_save_wav(tmp_path: Path) -> None:
    model = _MockPlainQwen4Model()
    proj_lora = _RecordingProjector("lora")
    proj_zero = _RecordingProjector("zero_lora")
    aut = _MockAuT()
    talker = _RecordingTalker()

    pipe = Qwen4OmniPipeline(
        model=model,
        processor=SimpleNamespace(tokenizer=_MockTokenizer(), image_processor=_MockImageProcessor(), image_token_id=6),
        aut=aut,
        projector=proj_lora,
        projector_zero_lora=proj_zero,
        talker=talker,
        has_lora=True,
        zero_lora=False,
        use_hidden_bridge=True,
        device="cpu",
        dtype=torch.float32,
    )

    pcm_16k = (0.1 * np.sin(2.0 * np.pi * 220.0 * np.arange(8000, dtype=np.float32) / 16000.0)).astype(np.float32)

    # 1. stream_chat NDJSON event sequence
    events = list(pipe.stream_chat(audio=pcm_16k, audio_sr=16000, speaker="Ethan"))
    types = [e["type"] for e in events]
    assert types[0] == "meta"
    assert "text_delta" in types
    assert "audio_chunk" in types
    assert types[-1] == "done"
    done_ev = events[-1]
    assert done_ev["reply_text"] == "Hello,vision and audio bridge ready!"
    assert done_ev["used_hidden_bridge"] is True
    assert done_ev["speaker"] == "Ethan"

    # 2. transcribe(compare_lora=False) & transcribe(compare_lora=True)
    tr_single = pipe.transcribe(pcm_16k, mode="asr")
    assert set(tr_single.keys()) == {"variant", "text", "speech_prob", "enc_ms", "dec_ms", "mode", "has_image"}
    assert tr_single["variant"] == "audio_lora"
    assert tr_single["has_image"] is False

    tr_cmp = pipe.transcribe(pcm_16k, mode="qa", compare_lora=True)
    assert tr_cmp["compare_lora"] is True
    assert set(tr_cmp.keys()) == {"compare_lora", "stage1b_lora", "stage1a_zero_lora"}
    assert tr_cmp["stage1b_lora"]["variant"] == "audio_lora"
    assert tr_cmp["stage1a_zero_lora"]["variant"] == "stage1a_proj_only"
    assert tr_cmp["stage1a_zero_lora"]["mode"] == "qa"

    # 3. compare_hidden_bridge()
    cmp_res = pipe.compare_hidden_bridge(audio=pcm_16k, text="Check prosody", speaker="Aiden")
    assert cmp_res["has_hidden_bridge"] is True
    assert cmp_res["text_only"]["used_hidden_bridge"] is False
    assert cmp_res["hidden_bridge"]["used_hidden_bridge"] is True
    assert not np.allclose(cmp_res["text_only"]["audio"], cmp_res["hidden_bridge"]["audio"])

    # 4. save_wav() produces valid 24kHz PCM16 WAV readable by stdlib wave
    out_wav = pipe.save_wav(tmp_path / "nested" / "reply.wav", cmp_res["hidden_bridge"]["audio"], sample_rate=24000)
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == len(cmp_res["hidden_bridge"]["audio"])


def test_pipeline_with_split_20_layer_l20_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Layer-20 forward hook registers & captures L20 hidden states when split LM is present."""
    monkeypatch.setattr(
        pipeline_mod,
        "DynamicCache",
        lambda config=None: SimpleNamespace(layers=[]),
    )
    model = _MockSplitQwen4Model()
    talker = _RecordingTalker()
    pipe = Qwen4OmniPipeline(
        model=model,
        processor=SimpleNamespace(tokenizer=_MockTokenizer(), image_processor=_MockImageProcessor(), image_token_id=6),
        aut=_MockAuT(),
        projector=_RecordingProjector("lora"),
        talker=talker,
        has_lora=True,
        zero_lora=False,
        use_hidden_bridge=True,
        device="cpu",
        dtype=torch.float32,
    )
    assert pipe._has_l20_hook is True

    pcm_16k = np.ones(6400, dtype=np.float32) * 0.1
    out = pipe.generate(audio=pcm_16k, text="Hi", speaker="Chelsie")
    assert out.used_hidden_bridge is True
    assert talker.seen_mm_hidden[-1] is True
    assert model.model.language_model.last_ple_ids is not None
