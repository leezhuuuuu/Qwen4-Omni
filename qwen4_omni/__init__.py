"""Qwen4-Omni: Native streaming audio-vision-speech bridge for Qwen4-35B-A3B-FP8."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AUDIO_START_TOKEN",
    "AUDIO_PAD_TOKEN",
    "AUDIO_END_TOKEN",
    "AUDIO_SPECIAL_TOKENS",
    "QWEN4_LLM_HIDDEN_SIZE",
    "CausalSoftKneeAGC",
    "AuTToQwen4Projector",
    "Qwen3OmniAuTFrontend",
    "Qwen4ToTalkerHiddenBridge",
    "Qwen3OmniTalkerDecoder",
    "Qwen4OmniOutput",
    "Qwen4OmniPipeline",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "AUDIO_START_TOKEN": ("qwen4_omni.audio_tokens", "AUDIO_START_TOKEN"),
    "AUDIO_PAD_TOKEN": ("qwen4_omni.audio_tokens", "AUDIO_PAD_TOKEN"),
    "AUDIO_END_TOKEN": ("qwen4_omni.audio_tokens", "AUDIO_END_TOKEN"),
    "AUDIO_SPECIAL_TOKENS": ("qwen4_omni.audio_tokens", "AUDIO_SPECIAL_TOKENS"),
    "QWEN4_LLM_HIDDEN_SIZE": ("qwen4_omni.audio_tokens", "QWEN4_LLM_HIDDEN_SIZE"),
    "CausalSoftKneeAGC": ("qwen4_omni.agc_utils", "CausalSoftKneeAGC"),
    "AuTToQwen4Projector": ("qwen4_omni.aut_frontend", "AuTToQwen4Projector"),
    "Qwen3OmniAuTFrontend": ("qwen4_omni.aut_frontend", "Qwen3OmniAuTFrontend"),
    "Qwen4ToTalkerHiddenBridge": ("qwen4_omni.talker_decoder", "Qwen4ToTalkerHiddenBridge"),
    "Qwen3OmniTalkerDecoder": ("qwen4_omni.talker_decoder", "Qwen3OmniTalkerDecoder"),
    "Qwen4OmniOutput": ("qwen4_omni.pipeline", "Qwen4OmniOutput"),
    "Qwen4OmniPipeline": ("qwen4_omni.pipeline", "Qwen4OmniPipeline"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
