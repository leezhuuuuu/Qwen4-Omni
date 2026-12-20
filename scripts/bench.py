#!/usr/bin/env python3
"""Benchmark Qwen4-Omni inference latency and compare text-only vs Layer-20 hidden bridge speech output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.audio_tokens import AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN
from qwen4_omni.pipeline import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BRIDGE_REPO,
    Qwen4OmniPipeline,
)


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
        }
        self._reply_tokens = [10, 11, 12, 13, 14, 15]
        self._reply_map = {
            10: "Qwen4-Omni ",
            11: "mock ",
            12: "benchmark ",
            13: "bridge ",
            14: "verification ",
            15: "completed.",
        }

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids: list[int] = []
        i = 0
        specials = (AUDIO_START_TOKEN, AUDIO_PAD_TOKEN, AUDIO_END_TOKEN, "<|im_end|>")
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(6 + (ord(text[i]) % 24))
                i += 1
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._reply_map.get(int(t), "") for t in token_ids)


class _MockModel(nn.Module):
    def __init__(self, hidden_size: int = 32, vocab_size: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.config = SimpleNamespace(image_token_id=63)
        self._reply_seq = [10, 11, 12, 13, 14, 15, 2]
        self._init_len: int | None = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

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


class _MockAuT:
    def encode_waveform_16k(self, pcm_16k: np.ndarray) -> torch.Tensor:
        n_frames = max(4, min(32, int(len(pcm_16k) // 1280)))
        t = torch.linspace(0.0, 1.0, n_frames, dtype=torch.float32).unsqueeze(-1)
        d = torch.linspace(0.1, 1.0, 32, dtype=torch.float32).unsqueeze(0)
        return torch.sin(t * d * np.pi)


class _MockProjector(nn.Module):
    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.proj = nn.Linear(32, 32, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(32) * scale)

    def acoustic_gate_logits(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.full((feats.shape[0],), 3.0, dtype=torch.float32)

    def forward(self, feats: torch.Tensor, apply_energy_gate: bool = True) -> torch.Tensor:
        return self.proj(feats.float())


class _MockTalker:
    SAMPLE_RATE = 24000

    def __init__(self) -> None:
        self.hidden_bridge = object()

    def synthesize(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Chelsie",
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        dur_s = 0.65
        n_samples = int(self.SAMPLE_RATE * dur_s)
        t = np.linspace(0.0, dur_s, n_samples, endpoint=False, dtype=np.float32)
        base_f0 = {"Chelsie": 261.63, "Ethan": 146.83, "Aiden": 164.81}.get(speaker, 220.0)
        used_bridge = qwen4_mm_hidden is not None
        freq_shift = 1.06 if used_bridge else 1.0
        env = np.sin(np.pi * t / dur_s) ** 0.5
        wav = (0.25 * env * np.sin(2.0 * np.pi * base_f0 * freq_shift * t)).astype(np.float32)
        stats = {
            "speaker": speaker,
            "used_hidden_bridge": used_bridge,
            "num_codes": 8,
            "duration_s": round(dur_s, 3),
            "talker_ms": 18.0 if used_bridge else 16.0,
            "vocoder_ms": 6.0,
            "total_ms": 24.0 if used_bridge else 22.0,
            "rtf": 0.037 if used_bridge else 0.034,
            "est_streaming_ttfa_ms": 12.0,
        }
        return wav, stats


def _build_mock_pipeline(*, zero_lora: bool = False) -> Qwen4OmniPipeline:
    return Qwen4OmniPipeline(
        model=_MockModel(),
        processor=SimpleNamespace(tokenizer=_MockTokenizer(), image_token_id=63),
        aut=_MockAuT(),
        projector=_MockProjector(scale=1.0),
        projector_zero_lora=_MockProjector(scale=0.9),
        talker=_MockTalker(),
        has_lora=True,
        zero_lora=zero_lora,
        use_hidden_bridge=True,
        device="cpu",
        dtype=torch.float32,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Qwen4-Omni benchmark and save text-only vs Layer-20 hidden bridge comparison WAVs."
    )
    ap.add_argument("--mock", action="store_true", help="Run fully offline deterministic CPU mock benchmark")
    ap.add_argument("--bridge-repo", default=DEFAULT_BRIDGE_REPO, help="HF repo ID or local dir for bridge weights")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="HF repo ID or local path for Qwen4 base model")
    ap.add_argument("--components-dir", default=None, help="Directory containing extracted Qwen3-Omni components")
    ap.add_argument("--cache-dir", default=None, help="Optional cache/weights directory")
    ap.add_argument("--audio", default=None, help="Optional input audio file path")
    ap.add_argument("--image", default=None, help="Optional input image file path")
    ap.add_argument(
        "--text",
        default="Please briefly explain how Qwen4-Omni bridges audio understanding and speech generation.",
        help="Benchmark input prompt text",
    )
    ap.add_argument("--speaker", default="Chelsie", choices=["Chelsie", "Ethan", "Aiden"], help="Output speaker voice")
    ap.add_argument("--out-dir", default="./bench_outputs", help="Directory to write comparison WAVs and JSON summary")
    ap.add_argument("--zero-lora", action="store_true", help="Use zero-LoRA projector-only audio branch")
    ap.add_argument("--device", default="cuda:0", help="Target execution device (ignored under --mock)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_inp: Any = args.audio
    if args.mock:
        pipe = _build_mock_pipeline(zero_lora=args.zero_lora)
        if audio_inp is None and args.image is None:
            t = np.linspace(0.0, 0.8, 12800, endpoint=False, dtype=np.float32)
            audio_inp = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    else:
        pipe = Qwen4OmniPipeline.from_pretrained(
            args.bridge_repo,
            base_model=args.base_model,
            components_dir=args.components_dir,
            cache_dir=args.cache_dir,
            device=args.device,
            zero_lora=args.zero_lora,
            use_hidden_bridge=True,
            load_talker=True,
        )

    gen_out = pipe.generate(
        audio=audio_inp,
        image=args.image,
        text=args.text,
        speaker=args.speaker,
        zero_lora=args.zero_lora,
        use_hidden_bridge=True,
        synthesize_audio=True,
    )

    cmp_res = pipe.compare_hidden_bridge(
        audio=audio_inp,
        image=args.image,
        text=args.text,
        speaker=args.speaker,
        zero_lora=args.zero_lora,
    )

    sr = int(cmp_res.get("sample_rate", 24000))
    text_only_wav = np.asarray(cmp_res["text_only"]["audio"], dtype=np.float32)
    bridge_wav = np.asarray(cmp_res["hidden_bridge"]["audio"], dtype=np.float32)
    text_only_path = pipe.save_wav(out_dir / "bench_text_only.wav", text_only_wav, sample_rate=sr)
    bridge_path = pipe.save_wav(out_dir / "bench_hidden_bridge.wav", bridge_wav, sample_rate=sr)

    text_only_meta = {k: v for k, v in cmp_res["text_only"].items() if k != "audio"}
    bridge_meta = {k: v for k, v in cmp_res["hidden_bridge"].items() if k != "audio"}
    summary = {
        "mock": bool(args.mock),
        "reply_text": cmp_res["reply_text"],
        "speaker": args.speaker,
        "zero_lora": bool(args.zero_lora),
        "sample_rate": sr,
        "ttft_ms": gen_out.ttft_ms,
        "ttfa_ms": gen_out.ttfa_ms,
        "total_ms": gen_out.total_ms,
        "rtf": gen_out.rtf,
        "has_hidden_bridge": bool(cmp_res.get("has_hidden_bridge", False)),
        "thinker_stats": cmp_res.get("thinker_stats", {}),
        "text_only": {"wav": str(text_only_path), **text_only_meta},
        "hidden_bridge": {"wav": str(bridge_path), **bridge_meta},
    }

    (out_dir / "bench_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"TTFT: {gen_out.ttft_ms:.2f} ms | TTFA: {gen_out.ttfa_ms:.2f} ms | RTF: {gen_out.rtf:.3f}",
        flush=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
