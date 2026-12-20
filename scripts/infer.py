#!/usr/bin/env python3
"""Single-command inference CLI for Qwen4-Omni (audio, image, and/or text -> reply + 24 kHz WAV)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.pipeline import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BRIDGE_REPO,
    Qwen4OmniPipeline,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run single-turn Qwen4-Omni inference from audio, image, and/or text."
    )
    ap.add_argument("--bridge-repo", default=DEFAULT_BRIDGE_REPO, help="HF repo ID or local dir for bridge weights")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="HF repo ID or local path for Qwen4 base model")
    ap.add_argument("--components-dir", default=None, help="Directory containing extracted Qwen3-Omni components")
    ap.add_argument("--cache-dir", default=None, help="Optional cache/weights directory")
    ap.add_argument("--audio", default=None, help="Optional input audio file path (e.g. .wav)")
    ap.add_argument("--image", default=None, help="Optional input image file path")
    ap.add_argument("--text", default=None, help="Optional text prompt")
    ap.add_argument("--speaker", default="Chelsie", choices=["Chelsie", "Ethan", "Aiden"], help="Output speaker voice")
    ap.add_argument("--out-wav", default="output.wav", help="Output 24 kHz PCM16 WAV file path")
    ap.add_argument("--zero-lora", action="store_true", help="Use zero-LoRA projector-only audio branch")
    ap.add_argument("--no-hidden-bridge", action="store_true", help="Disable Layer-20 hidden bridge for Talker")
    ap.add_argument("--no-audio-out", action="store_true", help="Disable speech synthesis and output text only")
    ap.add_argument("--max-new-tokens", type=int, default=96, help="Maximum generated text tokens")
    ap.add_argument("--system-prompt", default=None, help="Optional custom system prompt")
    ap.add_argument("--device", default="cuda:0", help="Target execution device (e.g. cuda:0, cpu)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.audio is None and args.image is None and not args.text:
        raise SystemExit("At least one of --audio, --image, or --text must be provided.")

    pipe = Qwen4OmniPipeline.from_pretrained(
        args.bridge_repo,
        base_model=args.base_model,
        components_dir=args.components_dir,
        cache_dir=args.cache_dir,
        device=args.device,
        zero_lora=args.zero_lora,
        use_hidden_bridge=not args.no_hidden_bridge,
        load_talker=not args.no_audio_out,
    )

    out = pipe.generate(
        audio=args.audio,
        image=args.image,
        text=args.text,
        speaker=args.speaker,
        system_prompt=args.system_prompt,
        zero_lora=args.zero_lora,
        use_hidden_bridge=not args.no_hidden_bridge,
        synthesize_audio=not args.no_audio_out,
        max_new_tokens=args.max_new_tokens,
    )

    saved_wav: str | None = None
    if not args.no_audio_out and out.audio is not None and out.audio.size > 0:
        saved_path = pipe.save_wav(args.out_wav, out.audio, sample_rate=out.sample_rate)
        saved_wav = str(saved_path)

    print(f"Reply: {out.text}", flush=True)
    print(
        f"TTFT: {out.ttft_ms:.2f} ms | TTFA: {out.ttfa_ms:.2f} ms | RTF: {out.rtf:.3f}"
        + (f" | WAV: {saved_wav}" if saved_wav else ""),
        flush=True,
    )
    print(
        json.dumps(
            {
                "text": out.text,
                "out_wav": saved_wav,
                "sample_rate": out.sample_rate,
                "ttft_ms": out.ttft_ms,
                "ttfa_ms": out.ttfa_ms,
                "total_ms": out.total_ms,
                "rtf": out.rtf,
                "used_hidden_bridge": out.used_hidden_bridge,
                "zero_lora": out.zero_lora,
                "stats": out.stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
