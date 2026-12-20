"""Offline CPU unit tests for Qwen4-Omni core modules (`qwen4_omni/*`)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen4_omni.agc_utils import (
    CausalSoftKneeAGC,
    causal_resample_to_16k,
    resample_to_16k,
)
from qwen4_omni.audio_tokens import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_SPECIAL_TOKENS,
    AUDIO_START_TOKEN,
    QWEN4_LLM_HIDDEN_SIZE,
    inject_audio_embeds,
    register_audio_special_tokens,
    resample_waveform,
)
from qwen4_omni.aut_frontend import AuTToQwen4Projector, RMSNorm, _aut_output_lengths
from qwen4_omni.extract_qwen3_omni_components import (
    COMPONENT_FILES,
    REPO_ID,
    TARGET_SHARDS,
    ensure_qwen3_omni_components,
    fuse_talker_experts_in_state_dict,
)
from qwen4_omni.qwen4_accel import (
    Qwen4CacheInspector,
    build_incremental_mrope_position_ids,
    cache_kwarg_for_fn,
    qwen4_embeds_forward,
    resolve_qwen4_split_lm,
    supports_kwarg,
    verify_ple_inputs_embeds_parity,
)
from qwen4_omni.talker_decoder import Qwen3OmniTalkerDecoder, Qwen4ToTalkerHiddenBridge
from qwen4_omni.triton_causal_conv1d import (
    configure_deltanet_torch_compile,
    make_fast_gated_delta_rule_wrapper,
    patch_transformers_causal_conv1d,
    patch_transformers_deltanet_fast_kernels,
    pytorch_causal_conv1d_fn_ref,
    pytorch_causal_conv1d_update_ref,
    triton_causal_conv1d_fn,
    triton_causal_conv1d_update,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SimpleTokenizer:
    def __init__(self, initial: dict[str, int] | None = None) -> None:
        self._vocab = dict(initial or {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2})
        self._id2tok = {v: k for k, v in self._vocab.items()}
        self.additional_special_tokens: list[str] = []

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, spec: dict[str, list[str]]) -> int:
        added = 0
        for tok in spec.get("additional_special_tokens", []):
            if tok not in self._vocab:
                tid = len(self._vocab)
                self._vocab[tok] = tid
                self._id2tok[tid] = tok
                added += 1
            if tok not in self.additional_special_tokens:
                self.additional_special_tokens.append(tok)
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt") -> dict[str, Any]:
        ids = [1] + [((ord(ch) % 7) + 3) for ch in text[:12]] + [2]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


# ---------------------------------------------------------------------------
# 1. audio_tokens
# ---------------------------------------------------------------------------


def test_audio_tokens_constants_and_registration() -> None:
    assert AUDIO_START_TOKEN == "<|audio_start|>"
    assert AUDIO_PAD_TOKEN == "<|audio_pad|>"
    assert AUDIO_END_TOKEN == "<|audio_end|>"
    assert AUDIO_SPECIAL_TOKENS == (AUDIO_START_TOKEN, AUDIO_PAD_TOKEN, AUDIO_END_TOKEN)
    assert QWEN4_LLM_HIDDEN_SIZE == 2048

    tok = _SimpleTokenizer()
    resized: list[int] = []
    mock_model = SimpleNamespace(resize_token_embeddings=lambda n: resized.append(int(n)))

    id_map = register_audio_special_tokens(tok, model=mock_model)
    assert set(id_map.keys()) == set(AUDIO_SPECIAL_TOKENS)
    assert len(set(id_map.values())) == 3
    assert resized == [len(tok)]

    # Idempotent on repeat registration
    id_map2 = register_audio_special_tokens(tok, model=mock_model)
    assert id_map2 == id_map
    assert resized == [len(tok)]


def test_inject_audio_embeds_invariants_and_errors() -> None:
    pad_id = 99
    input_ids = torch.tensor(
        [
            [1, pad_id, pad_id, pad_id, 2],
            [1, 5, 6, 7, 2],
        ],
        dtype=torch.long,
    )
    base_embeds = torch.zeros((2, 5, 8), dtype=torch.float32)
    aud_0 = torch.full((3, 8), 3.5, dtype=torch.float32)

    out = inject_audio_embeds(input_ids, base_embeds, [aud_0, None], audio_pad_token_id=pad_id)
    assert out.shape == (2, 5, 8)
    assert torch.allclose(out[0, 1:4], aud_0)
    assert torch.allclose(out[0, 0], torch.zeros(8))
    assert torch.allclose(out[1], torch.zeros((5, 8)))
    # Input tensor must not be mutated in place
    assert torch.allclose(base_embeds, torch.zeros((2, 5, 8)))

    # 3D tensor audio_embeds path
    input_ids_2 = torch.tensor([[1, pad_id, pad_id, 2], [1, pad_id, pad_id, 2]], dtype=torch.long)
    aud_3d = torch.ones((2, 2, 8), dtype=torch.float32) * 2.0
    out_3d = inject_audio_embeds(input_ids_2, torch.zeros((2, 4, 8)), aud_3d, audio_pad_token_id=pad_id)
    assert torch.allclose(out_3d[:, 1:3, :], aud_3d)

    # Mismatch raises ValueError
    with pytest.raises(ValueError, match="mismatch"):
        inject_audio_embeds(input_ids, base_embeds, [torch.zeros((2, 8)), None], audio_pad_token_id=pad_id)
    with pytest.raises(ValueError, match="None"):
        inject_audio_embeds(input_ids, base_embeds, [None, None], audio_pad_token_id=pad_id)


def test_resample_waveform_shapes_and_clamping() -> None:
    pcm_1d = np.sin(2.0 * np.pi * 220.0 * np.arange(1600, dtype=np.float32) / 16000.0)
    out_24k = resample_waveform(pcm_1d, src_sr=16000, dst_sr=24000)
    assert out_24k.shape == (1, 1, 2400)
    assert out_24k.dtype == torch.float32
    assert float(out_24k.abs().max().item()) <= 1.0

    # 3D stereo averaging + identity sample rate
    pcm_3d = torch.full((2, 2, 800), 1.5, dtype=torch.float32)
    out_id = resample_waveform(pcm_3d, src_sr=24000, dst_sr=24000)
    assert out_id.shape == (2, 1, 800)
    assert torch.allclose(out_id, torch.ones((2, 1, 800)))

    with pytest.raises(ValueError):
        resample_waveform(pcm_1d, src_sr=0, dst_sr=24000)


# ---------------------------------------------------------------------------
# 2. qwen4_accel
# ---------------------------------------------------------------------------


def test_supports_kwarg_and_cache_kwarg_with_peft_wrapper() -> None:
    def fn_cache(x, cache=None):
        return x

    def fn_pkv(x, past_key_values=None):
        return x

    def fn_var(x, **kwargs):
        return x

    assert supports_kwarg(fn_cache, "cache") is True
    assert supports_kwarg(fn_pkv, "cache") is False
    assert supports_kwarg(fn_var, "cache") is True

    class _BaseMod(nn.Module):
        def forward(self, input_ids=None, cache=None):
            return input_ids

    class _PeftLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = SimpleNamespace(model=_BaseMod())

        def get_base_model(self):
            return self.base_model.model

        def forward(self, *args, **kwargs):
            return self.base_model.model(*args, **kwargs)

    wrapped = _PeftLike()
    sentinel = object()
    assert cache_kwarg_for_fn(wrapped, sentinel) == {"cache": sentinel}
    assert cache_kwarg_for_fn(fn_pkv, sentinel) == {"past_key_values": sentinel}
    assert cache_kwarg_for_fn(wrapped, None) == {}


def test_build_incremental_mrope_position_ids_monotonic() -> None:
    img_tok = 99
    # 2 text + 4 image tokens (grid [1, 4, 4] with spatial_merge_size=2 -> 1*2*2=4 tokens) + 3 text
    ids = torch.tensor([10, 11, img_tok, img_tok, img_tok, img_tok, 12, 13, 14], dtype=torch.long)
    pos, next_cur = build_incremental_mrope_position_ids(
        ids,
        image_grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.long),
        image_token_id=img_tok,
        spatial_merge_size=2,
        start_cursor=0,
    )
    assert pos.shape == (3, 1, 9)
    assert next_cur == int(pos.max().item()) + 1
    assert next_cur == 7  # text(0,1) -> vis(2,3) -> text(4,5,6) -> next=7

    with pytest.raises(ValueError, match="grid"):
        build_incremental_mrope_position_ids(
            ids,
            image_grid_thw=[[1, 2, 2]],
            image_token_id=img_tok,
            spatial_merge_size=2,
        )


def test_resolve_split_lm_ple_embeds_forward_and_parity() -> None:
    vocab_size, dim = 32, 16
    img_tok, aud_tok = 29, 30

    class _SplitLM(nn.Module):
        def __init__(self, ple_table: nn.Embedding) -> None:
            super().__init__()
            self.ple_table = ple_table
            self.proj = nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(dim))

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            ple_input_ids=None,
            position_ids=None,
            cache=None,
            use_cache=True,
        ):
            hs = inputs_embeds
            if ple_input_ids is not None:
                hs = hs + 0.5 * self.ple_table(ple_input_ids)
            elif input_ids is not None:
                hs = hs + 0.5 * self.ple_table(input_ids)
            return SimpleNamespace(last_hidden_state=self.proj(hs))

    class _BaseOwner(nn.Module):
        def __init__(self, emb: nn.Embedding, lm: _SplitLM) -> None:
            super().__init__()
            self.emb = emb
            self.language_model = lm

        def get_input_embeddings(self) -> nn.Embedding:
            return self.emb

        def get_image_features(self, pixel_values, image_grid_thw=None, return_dict=True):
            return SimpleNamespace(pooler_output=[torch.ones((2, dim), dtype=pixel_values.dtype)])

    class _MockQwen4PLE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(42)
            emb = nn.Embedding(vocab_size, dim)
            ple = nn.Embedding(vocab_size, dim)
            self.model = _BaseOwner(emb, _SplitLM(ple))
            self.lm_head = nn.Linear(dim, vocab_size, bias=False)
            self.config = SimpleNamespace(image_token_id=img_tok, vision_config=SimpleNamespace(spatial_merge_size=2))

        def forward(self, input_ids=None, inputs_embeds=None, use_cache=False, **kwargs):
            if inputs_embeds is None:
                inputs_embeds = self.model.emb(input_ids)
            lm_out = self.model.language_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                ple_input_ids=input_ids,
                use_cache=use_cache,
            )
            return SimpleNamespace(logits=self.lm_head(lm_out.last_hidden_state))

    m = _MockQwen4PLE().eval()
    split = resolve_qwen4_split_lm(m)
    assert split is not None
    assert split[0] is m.model and split[1] is m.model.language_model and split[2] is m.lm_head
    assert resolve_qwen4_split_lm(nn.Linear(4, 4)) is None

    tok = _SimpleTokenizer()
    parity = verify_ple_inputs_embeds_parity(m, tok, prompt_text="hello world", cosine_threshold=0.999, device="cpu")
    assert parity["passed"] is True
    assert parity["used_split_language_model"] is True
    assert parity["requires_input_ids_for_ple"] is True
    assert parity["cosine_sim"] >= 0.9999

    # Also test audio + vision scatter inside qwen4_embeds_forward
    ids = torch.tensor([[1, img_tok, img_tok, aud_tok, aud_tok, aud_tok, 2]], dtype=torch.long)
    aud_emb = torch.full((1, 3, dim), 0.75, dtype=torch.float32)
    pv = torch.zeros((2, 12), dtype=torch.float32)
    thw = torch.tensor([[1, 2, 4]], dtype=torch.long)
    logits = qwen4_embeds_forward(
        m,
        ids,
        pixel_values=pv,
        image_grid_thw=thw,
        audio_embeds=aud_emb,
        audio_pad_token_id=aud_tok,
        image_token_id=img_tok,
        slice_last_hidden=True,
    )
    assert logits.shape == (1, 1, vocab_size)


def test_qwen4_cache_inspector_30_plus_10() -> None:
    empty_info = Qwen4CacheInspector.inspect(None)
    assert empty_info["total_layers"] == 0

    layers = []
    for i in range(40):
        if (i + 1) % 4 == 0:
            layers.append(
                SimpleNamespace(
                    layer_type="full_attention",
                    keys=torch.zeros((1, 2, 8, 16), dtype=torch.float32),
                    values=torch.zeros((1, 2, 8, 16), dtype=torch.float32),
                    compressed_states=torch.zeros((1, 2, 4, 16), dtype=torch.float32),
                )
            )
        else:
            layers.append(
                SimpleNamespace(
                    layer_type="linear_attention",
                    conv_states=torch.zeros((1, 16, 4), dtype=torch.float32),
                    recurrent_states=torch.zeros((1, 4, 8, 8), dtype=torch.float32),
                )
            )
    cache = SimpleNamespace(layers=layers, get_seq_length=lambda: 8)
    info = Qwen4CacheInspector.inspect(cache)
    assert info["total_layers"] == 40
    assert info["deltanet_layers"] == 30
    assert info["qsa_attention_layers"] == 10
    assert info["seq_len"] == 8
    assert info["deltanet_state_mb"] > 0.0
    assert info["total_attention_mb"] > 0.0
    assert info["total_cache_mb"] == pytest.approx(
        info["deltanet_state_mb"] + info["total_attention_mb"], abs=1e-3
    )


# ---------------------------------------------------------------------------
# 3. triton_causal_conv1d
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_causal_conv1d_step_by_step_parity_and_cpu_fallbacks(
    activation: str | None,
    with_bias: bool,
) -> None:
    torch.manual_seed(123)
    bsz, dim, seq_len, width = 2, 12, 9, 4
    x = torch.randn(bsz, dim, seq_len, dtype=torch.float32)
    w = torch.randn(dim, 1, width, dtype=torch.float32)
    b = torch.randn(dim, dtype=torch.float32) if with_bias else None

    y_fn, final_state_fn = pytorch_causal_conv1d_fn_ref(
        x, w, bias=b, return_final_states=True, activation=activation
    )
    assert y_fn.shape == (bsz, dim, seq_len)
    assert final_state_fn.shape == (bsz, dim, width - 1)

    # Step-by-step update parity using state width=4 (matches Triton W=4 layout)
    state = torch.zeros(bsz, dim, width, dtype=torch.float32)
    step_outs = []
    for t in range(seq_len):
        y_t = triton_causal_conv1d_update(x[:, :, t], state, w, bias=b, activation=activation)
        assert y_t.shape == (bsz, dim)
        step_outs.append(y_t)
    y_steps = torch.stack(step_outs, dim=-1)
    assert torch.allclose(y_steps, y_fn, atol=1e-5)

    # Multi-step chunk update parity
    state_chunk = torch.zeros(bsz, dim, width, dtype=torch.float32)
    y_c1 = pytorch_causal_conv1d_update_ref(x[:, :, :4], state_chunk, w, bias=b, activation=activation)
    y_c2 = pytorch_causal_conv1d_update_ref(x[:, :, 4:], state_chunk, w, bias=b, activation=activation)
    assert torch.allclose(torch.cat([y_c1, y_c2], dim=-1), y_fn, atol=1e-5)

    # triton_causal_conv1d_fn CPU fallback
    y_wrap = triton_causal_conv1d_fn(x, w, bias=b, activation=activation)
    assert torch.allclose(y_wrap, y_fn, atol=1e-5)

    # DeltaNet wrapper falls back to orig_fn on CPU
    sentinel_out = (torch.ones(1), None)
    wrapped = make_fast_gated_delta_rule_wrapper(lambda *a, **kw: sentinel_out)
    q = torch.zeros(1, 8, 2, 4)
    assert wrapped(q, q, q, q[:, :, :, 0], q[:, :, :, 0]) is sentinel_out

    assert isinstance(configure_deltanet_torch_compile(8), dict)
    assert isinstance(patch_transformers_deltanet_fast_kernels(configure_dynamo=False), list)
    assert isinstance(patch_transformers_causal_conv1d(), list)


# ---------------------------------------------------------------------------
# 4. agc_utils
# ---------------------------------------------------------------------------


def test_causal_soft_knee_agc_causality_clamping_reset_and_spike_cap() -> None:
    agc = CausalSoftKneeAGC(sr=16000, target_dbfs=-20.0, max_gain_db=16.0, spike_cap=0.35)
    rng = np.random.default_rng(7)
    speech = (0.015 * np.sin(2.0 * np.pi * 240.0 * np.arange(6400) / 16000.0)).astype(np.float32)

    # Chunk-by-chunk vs full utterance parity
    out_full = agc.process_chunk(speech)
    agc.reset()
    chunk_sz = agc.hop
    out_chunks = np.concatenate([agc.process_chunk(speech[i : i + chunk_sz]) for i in range(0, len(speech), chunk_sz)])
    assert np.allclose(out_full, out_chunks, atol=1e-6)

    # Strict causality: perturbing future samples does not change past frame outputs
    agc.reset()
    speech_mod = speech.copy()
    speech_mod[3200:] += 0.5 * rng.standard_normal(3200).astype(np.float32)
    out_mod = agc.process_chunk(speech_mod)
    assert np.allclose(out_full[:3200], out_mod[:3200], atol=1e-7)

    # Gain clamping: max gain cannot exceed 10^(max_gain_db/20)
    max_lin_gain = 10.0 ** (16.0 / 20.0)
    ratio = np.max(np.abs(out_full)) / max(float(np.max(np.abs(speech))), 1e-8)
    assert ratio <= max_lin_gain + 0.05

    # Spike cap: single sample spike does not collapse or blow up subsequent speech
    agc.reset()
    with_spike = speech.copy()
    with_spike[500] = 0.99
    out_spike = agc.process_chunk(with_spike)
    assert np.isfinite(out_spike).all()
    assert np.max(np.abs(out_spike)) <= 0.95 + 1e-6


def test_causal_and_general_resample_to_16k() -> None:
    t = np.arange(2400, dtype=np.float32) / 24000.0
    sig_24k = (0.3 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    out_16k = causal_resample_to_16k(sig_24k, src_sr=24000)
    assert out_16k.shape == (1, 1, 1600)

    # Strict causality: modifying tail does not alter early resampled samples
    sig_mod = sig_24k.copy()
    sig_mod[1500:] = 0.9
    out_mod = causal_resample_to_16k(sig_mod, src_sr=24000)
    assert torch.allclose(out_16k[:, :, :950], out_mod[:, :, :950], atol=1e-6)

    # Identity 16k and arbitrary rate fallback
    assert causal_resample_to_16k(sig_24k[:1600], src_sr=16000).shape == (1, 1, 1600)
    assert causal_resample_to_16k(sig_24k[:480], src_sr=48000).shape[2] == 1280

    stereo = np.stack([sig_24k, sig_24k], axis=1)
    res_mono = resample_to_16k(stereo, orig_sr=24000)
    assert res_mono.ndim == 1 and res_mono.dtype == np.float32
    assert len(res_mono) == 1600


# ---------------------------------------------------------------------------
# 5. extract_qwen3_omni_components
# ---------------------------------------------------------------------------


def test_extract_qwen3_omni_components_constants_fusion_and_fast_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert REPO_ID == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert TARGET_SHARDS == [
        "model-00001-of-00015.safetensors",
        "model-00013-of-00015.safetensors",
        "model-00014-of-00015.safetensors",
        "model-00015-of-00015.safetensors",
    ]
    assert COMPONENT_FILES == (
        "qwen3_omni_aut_encoder.safetensors",
        "qwen3_omni_embed_tokens.safetensors",
        "qwen3_omni_talker.safetensors",
        "qwen3_omni_code2wav.safetensors",
    )

    # Expert fusion preserves exact values
    sd: dict[str, torch.Tensor] = {"model.norm.weight": torch.ones(4)}
    for e in range(3):
        sd[f"model.layers.2.mlp.experts.{e}.gate_proj.weight"] = torch.full((2, 4), float(e + 1))
        sd[f"model.layers.2.mlp.experts.{e}.up_proj.weight"] = torch.full((2, 4), float(e + 11))
        sd[f"model.layers.2.mlp.experts.{e}.down_proj.weight"] = torch.full((4, 2), float(e + 21))
    fused = fuse_talker_experts_in_state_dict(sd)
    assert fused["model.layers.2.mlp.experts.gate_up_proj"].shape == (3, 4, 4)
    assert fused["model.layers.2.mlp.experts.down_proj"].shape == (3, 4, 2)
    assert torch.all(fused["model.layers.2.mlp.experts.gate_up_proj"][1, :2] == 2.0)
    assert torch.all(fused["model.layers.2.mlp.experts.gate_up_proj"][1, 2:] == 12.0)
    assert torch.all(fused["model.layers.2.mlp.experts.down_proj"][1] == 22.0)

    # Fast-path skip when cached files already exist locally (zero network)
    comp_dir = tmp_path / "qwen3_omni_components"
    (comp_dir / "tokenizer_and_configs").mkdir(parents=True)
    (comp_dir / "tokenizer_and_configs" / "config.json").write_text("{}", encoding="utf-8")
    for fname in COMPONENT_FILES:
        (comp_dir / fname).write_bytes(b"cached")

    def _forbid_download(*_a, **_kw):
        raise AssertionError("Network download should be skipped when cached components exist")

    monkeypatch.setattr("qwen4_omni.extract_qwen3_omni_components._download_all", _forbid_download)
    out = ensure_qwen3_omni_components(comp_dir)
    assert out == comp_dir


# ---------------------------------------------------------------------------
# 6. aut_frontend
# ---------------------------------------------------------------------------


def test_aut_frontend_lengths_rmsnorm_and_projector(tmp_path: Path) -> None:
    assert _aut_output_lengths(torch.tensor([100, 200, 150, 32])).tolist() == [13, 26, 20, 4]

    rn = RMSNorm(16).to(torch.bfloat16)
    x_rn = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    y_rn = rn(x_rn)
    assert y_rn.shape == x_rn.shape and y_rn.dtype == torch.bfloat16
    expected = (x_rn.float() * torch.rsqrt(x_rn.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    assert torch.allclose(y_rn, expected, atol=1e-2)

    proj = AuTToQwen4Projector(in_dim=64, out_dim=64, hidden_dim=128, init_rms_scale=0.14, dropout=0.0)
    x = torch.randn(2, 13, 64, requires_grad=True)
    y_gated = proj(x, apply_energy_gate=True)
    assert y_gated.shape == (2, 13, 64)
    gate_logits = proj.acoustic_gate_logits(x)
    assert gate_logits.shape == (2, 13)

    # Gradient flow through all parameters when gate is active
    y_gated.pow(2).mean().backward()
    for name, param in proj.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all()

    ckpt = tmp_path / "proj.pt"
    proj.save_checkpoint(ckpt, extra_meta={"epoch": 3})
    loaded, meta = AuTToQwen4Projector.load_checkpoint(ckpt, device="cpu", dtype=torch.float32)
    assert meta["epoch"] == 3
    proj.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(proj(x), loaded(x), atol=1e-6)


# ---------------------------------------------------------------------------
# 7. talker_decoder
# ---------------------------------------------------------------------------


def test_hidden_bridge_4stream_mhc_token_gain_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(9)
    bridge = Qwen4ToTalkerHiddenBridge(dim=2048, hidden_dim=256, init_scale=0.9, dropout=0.0)
    x_4stream = torch.randn(1, 5, 8192, dtype=torch.float32, requires_grad=True)
    y = bridge(x_4stream)
    assert y.shape == (1, 5, 2048)
    assert y.dtype == torch.float32

    # token_gain modulates output
    with torch.no_grad():
        bridge.token_gain.bias.fill_(1.0)
    y_gained = bridge(x_4stream)
    assert not torch.allclose(y, y_gained)

    y_gained.pow(2).mean().backward()
    for name, p in bridge.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all()

    ckpt = tmp_path / "bridge.pt"
    bridge.save_checkpoint(ckpt, extra_meta={"layer": 20})
    loaded, meta = Qwen4ToTalkerHiddenBridge.load_checkpoint(ckpt, device="cpu", dtype=torch.float32)
    assert meta["layer"] == 20
    bridge.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(bridge(x_4stream), loaded(x_4stream), atol=1e-5)


def test_talker_decoder_mock_cpu_synthesize_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Qwen3OmniTalkerDecoder.SAMPLE_RATE == 24000

    dim = 16
    codec_vocab = 64
    num_code_groups = 16

    class _MockCodePred(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace()
            self.embs = nn.ModuleList([nn.Embedding(codec_vocab, dim) for _ in range(num_code_groups - 1)])
            self.lm_head = nn.ModuleList([nn.Linear(dim, codec_vocab, bias=False) for _ in range(num_code_groups - 1)])

            class _CPModel(nn.Module):
                def __init__(self, embs):
                    super().__init__()
                    self.embs = embs

                def get_input_embeddings(self):
                    return self.embs

                def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=True):
                    return SimpleNamespace(last_hidden_state=inputs_embeds)

            self.model = _CPModel(self.embs)

    class _MockTalkerModel(nn.Module):
        def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, use_cache=True):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class _MockTalker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_projection = nn.Linear(dim, dim, bias=False)
            self.hidden_projection = nn.Linear(dim, dim, bias=False)
            self.codec_emb = nn.Embedding(codec_vocab, dim)
            self.codec_head = nn.Linear(dim, codec_vocab, bias=False)
            self.code_predictor = _MockCodePred()
            self.model = _MockTalkerModel()
            self.rope_deltas = None
            with torch.no_grad():
                self.codec_head.weight.zero_()
                self.codec_head.weight[5, :] = 1.0  # emit valid codec id 5, then eos 60 on step >= 6
            self._gen_steps = 0

        def get_input_embeddings(self):
            return self.codec_emb

        def compute_3d_position_ids(self, inp_emb, talker_input_ids=None, attention_mask=None, cache=None):
            s = int(inp_emb.shape[1])
            return torch.arange(s, dtype=torch.long).view(1, 1, s).expand(3, 1, s)

        def generate(self, **kwargs):
            frames = [torch.full((1, num_code_groups), 5, dtype=torch.long) for _ in range(6)]
            return SimpleNamespace(hidden_states=[[f] for f in frames])

    class _MockCode2Wav(nn.Module):
        total_upsample = 1920

        def chunked_decode(self, codes, chunk_size=300, left_context_size=25):
            n_frames = int(codes.shape[-1])
            return torch.full((1, n_frames * self.total_upsample), 0.1, dtype=torch.float32)

        def forward(self, codes):
            n_frames = int(codes.shape[-1])
            return torch.full((1, n_frames * self.total_upsample), 0.1, dtype=torch.float32)

    dec = object.__new__(Qwen3OmniTalkerDecoder)
    dec.device = torch.device("cpu")
    dec.dtype = torch.float32
    dec.tokenizer = _SimpleTokenizer()
    dec.embed_tokens = nn.Embedding(32, dim)
    dec.talker = _MockTalker().eval()
    dec.code2wav = _MockCode2Wav().eval()
    dec.hidden_bridge = Qwen4ToTalkerHiddenBridge(dim=dim, hidden_dim=32, dropout=0.0).eval()
    dec.bridge_meta = {}
    tcfg = SimpleNamespace(
        speaker_id={"chelsie": 40, "ethan": 41, "aiden": 42},
        codec_nothink_id=30,
        codec_think_bos_id=31,
        codec_think_eos_id=32,
        codec_pad_id=33,
        codec_bos_id=34,
        codec_eos_token_id=60,
        num_code_groups=num_code_groups,
        text_config=SimpleNamespace(hidden_size=dim, vocab_size=codec_vocab),
    )
    dec.config = SimpleNamespace(
        talker_config=tcfg,
        code2wav_config=SimpleNamespace(codebook_size=64),
        tts_bos_token_id=1,
        tts_eos_token_id=2,
        tts_pad_token_id=3,
    )
    dec.suppressed_tokens = []
    dec._supp_mask = torch.zeros(codec_vocab, dtype=torch.bool)
    dec.tts_bos_embed = torch.zeros((1, 1, dim))
    dec.tts_eos_embed = torch.zeros((1, 1, dim))
    dec.tts_pad_embed = torch.zeros((1, 1, dim))

    mm_h = torch.randn(1, 4, 4 * dim, dtype=torch.float32)
    inp_emb, inp_ids, attn_mask, trailing = dec.build_talker_inputs(
        "你好世界",
        qwen4_mm_hidden=mm_h,
        speaker="Chelsie",
    )
    assert inp_emb.ndim == 3 and inp_ids.shape[:2] == inp_emb.shape[:2]
    assert attn_mask.shape == inp_ids.shape
    assert trailing.ndim == 3

    wav, stats = dec.synthesize("你好世界", qwen4_mm_hidden=mm_h, speaker="Chelsie", do_sample=False)
    assert wav.dtype == np.float32 and wav.size == 6 * 1920
    assert stats["used_hidden_bridge"] is True
    assert stats["num_codes"] == 6

    # Provide lightweight fake transformers.cache_utils.DynamicCache for offline synthesize_stream test
    fake_tf = ModuleType("transformers")
    fake_cu = ModuleType("transformers.cache_utils")
    fake_cu.DynamicCache = lambda config=None: SimpleNamespace(layers=[])  # type: ignore[attr-defined]
    fake_tf.cache_utils = fake_cu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.cache_utils", fake_cu)

    chunks = list(
        dec.synthesize_stream(
            "你好",
            qwen4_mm_hidden=mm_h,
            speaker="Chelsie",
            first_chunk_codes=3,
            next_chunk_codes=3,
            max_new_tokens=5,
            do_sample=False,
        )
    )
    assert len(chunks) >= 2
    assert chunks[0][0].size == 3 * 1920
    assert chunks[0][1]["used_hidden_bridge"] is True
    assert chunks[-1][1]["is_final"] is True
