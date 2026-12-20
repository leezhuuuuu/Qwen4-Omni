"""Unified Zero-Leakage 5-Dimension Speech & Acoustic Evaluator.

Runs the immutable ``eval_zero_leakage_readonly/`` suites across backends:
  - ``--backend qwen4_aut_cp1``: Qwen3-Omni AuT + Projector + Audio-LoRA + Qwen4-35B-A3B-FP8
  - ``--backend qwen3_omni_ceiling``: Native ``Qwen/Qwen3-Omni-30B-A3B-Instruct`` reference

Evaluates:
  Dim 1: Open-domain natural speech (``wenetspeech_test_meeting``, ``wenetspeech_test_net``,
         ``aishell1_test``, ``ascend_test``, ``librispeech_test_other``) -> CER / MER / WER
  Dim 2: Local replay pack (``mac_replay_pack_16``) + Hard-Voice Desktop pack
         (``hard_voice_desktop_eval``, including chitchat ASR + acoustic negative rejection)
  Dim 3: Acoustic stress (-40 dBFS soft mic + 1.2x fast speech) + per-chunk latency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import wave

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.agc_utils import resample_to_16k
from qwen4_omni.audio_tokens import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_START_TOKEN,
    register_audio_special_tokens,
)
from qwen4_omni.qwen4_accel import qwen4_embeds_forward, resolve_qwen4_split_lm
from train.eval_vault import summarize_asr_predictions


def _load_wav_16k(path: Path) -> np.ndarray:
    try:
        import soundfile as sf

        pcm, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    return resample_to_16k(pcm.astype(np.float32), int(sr))


def _apply_acoustic_stress(pcm_16k: np.ndarray, mode: str) -> np.ndarray:
    if mode == "soft_40dbfs":
        rms = float(np.sqrt(np.mean(pcm_16k * pcm_16k) + 1e-12))
        if rms > 1e-6:
            return np.clip(pcm_16k * ((10.0 ** (-40.0 / 20.0)) / rms), -0.99, 0.99).astype(np.float32)
        return pcm_16k
    if mode == "fast_1_2x":
        try:
            import librosa

            return librosa.effects.time_stretch(pcm_16k, rate=1.20).astype(np.float32)
        except Exception:
            arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
            tgt = max(1, int(round(arr.size / 1.20)))
            t = torch.from_numpy(arr).view(1, 1, -1)
            out = F.interpolate(t, size=tgt, mode="linear", align_corners=False)
            return out.view(-1).numpy().astype(np.float32)
    return pcm_16k


class Qwen4AuTCP1Transcriber:
    """Evaluates CP1 (``Qwen3-Omni AuT + AuTToQwen4Projector + Switchable Audio-LoRA + Qwen4-35B-A3B-FP8``)."""

    def __init__(
        self,
        model_id: str,
        components_dir: str,
        proj_ckpt: str,
        lora_dir: str | None = None,
        apply_energy_gate: bool = True,
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
        from qwen4_omni.triton_causal_conv1d import (
            configure_deltanet_torch_compile,
            patch_transformers_deltanet_fast_kernels,
        )

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.apply_energy_gate = apply_energy_gate

        configure_deltanet_torch_compile(recompile_limit=8)
        patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tok = self.processor.tokenizer
        register_audio_special_tokens(self.tok)
        self.audio_pad_id = self.tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)

        load_kw: dict[str, Any] = {
            "dtype": "auto",
            "attn_implementation": "sdpa",
            "trust_remote_code": True,
        }
        if self.device.type == "cuda":
            load_kw["device_map"] = {"": 0}
        base_model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw).eval()
        n_emb = int(base_model.get_input_embeddings().num_embeddings)
        if len(self.tok) > n_emb:
            base_model.resize_token_embeddings(len(self.tok))
        assert int(self.audio_pad_id) < int(base_model.get_input_embeddings().num_embeddings)
        if lora_dir and Path(lora_dir).exists():
            self.model = PeftModel.from_pretrained(base_model, str(lora_dir)).eval()
        else:
            self.model = base_model

        self.aut = Qwen3OmniAuTFrontend(components_dir=components_dir, device=self.device, dtype=self.dtype)
        self.proj, self.proj_meta = AuTToQwen4Projector.load_checkpoint(proj_ckpt, device=self.device, dtype=torch.float32)
        self.proj.eval()

    @torch.inference_mode()
    def transcribe_16k(self, pcm_16k: np.ndarray) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        feats = self.aut.encode_waveform_16k(pcm_16k)
        gate_logits = self.proj.acoustic_gate_logits(feats)
        max_speech_prob = float(torch.sigmoid(gate_logits).max().item()) if gate_logits.numel() > 0 else 0.0
        ae = self.proj(feats.unsqueeze(0), apply_energy_gate=self.apply_energy_gate).to(dtype=self.dtype)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t0) * 1000.0

        if self.apply_energy_gate and max_speech_prob < 0.05:
            return "SILENCE", enc_ms, 0.2

        t1 = time.perf_counter()
        t_a = int(ae.shape[1])
        prompt = (
            "<|im_start|>system\nTranscribe the spoken English or Mandarin Chinese audio verbatim, or output SILENCE if no speech.<|im_end|>\n"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        text = _greedy_decode_qwen4_audio(self.model, self.tok, p_ids, ae, self.audio_pad_id, max_new_tokens=96)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        return text, enc_ms, dec_ms


class Qwen3OmniCeilingTranscriber:
    """Evaluates native ``Qwen/Qwen3-Omni-30B-A3B-Instruct`` Thinker ceiling reference."""

    def __init__(self, model_id: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct") -> None:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
        load_kw: dict[str, Any] = {"torch_dtype": self.dtype}
        if self.device.type == "cuda":
            load_kw["device_map"] = {"": 0}
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(model_id, **load_kw).eval()

    @torch.inference_mode()
    def transcribe_16k(self, pcm_16k: np.ndarray) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": "Transcribe the spoken English or Mandarin Chinese audio verbatim, or output SILENCE if no speech.",
            },
            {
                "role": "user",
                "content": [{"type": "audio", "audio": np.asarray(pcm_16k, dtype=np.float32)}],
            },
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(
            text=prompt,
            audio=[np.asarray(pcm_16k, dtype=np.float32)],
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        ).to(self.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        gen_ids = self.model.generate(**inputs, return_audio=False, max_new_tokens=96, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        in_len = int(inputs["input_ids"].shape[1])
        text = self.processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0].strip()
        return text, enc_ms, dec_ms


@torch.inference_mode()
def _greedy_decode_qwen4_audio(
    model: Any,
    tok: Any,
    prompt_ids: torch.Tensor,
    audio_embeds: torch.Tensor,
    audio_pad_id: int,
    max_new_tokens: int = 96,
) -> str:
    """Fast KV-cached greedy decoding with continuous audio embeddings on Qwen4-35B."""
    split = resolve_qwen4_split_lm(model)
    cache = None
    try:
        from transformers.cache_utils import DynamicCache

        text_cfg = model.config.get_text_config(decoder=True)
        cache = DynamicCache(config=text_cfg)
        for layer in getattr(cache, "layers", []):
            if hasattr(layer, "record_past"):
                layer.record_past = False
    except Exception:
        cache = None

    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    logits = qwen4_embeds_forward(
        model,
        prompt_ids,
        audio_embeds=audio_embeds,
        audio_pad_token_id=audio_pad_id,
        cache=cache,
        use_cache=True,
        slice_last_hidden=True,
    )
    gen_ids: list[int] = []
    next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
    if next_tok in eos_ids:
        return ""
    gen_ids.append(next_tok)

    cur_pos = int(prompt_ids.shape[1])
    for _ in range(max_new_tokens - 1):
        step_ids = torch.tensor([[next_tok]], device=prompt_ids.device, dtype=torch.long)
        pos_ids = (
            torch.tensor([[[cur_pos]], [[cur_pos]], [[cur_pos]]], device=prompt_ids.device, dtype=torch.long)
            if split is not None
            else None
        )
        logits = qwen4_embeds_forward(
            model,
            step_ids,
            position_ids=pos_ids,
            cache=cache,
            use_cache=True,
            slice_last_hidden=True,
        )
        next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        cur_pos += 1
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)

    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_eval_suites(
    transcriber: Any,
    eval_root: Path,
    suites: list[str],
    max_per_suite: int = 200,
    run_stress: bool = True,
) -> dict[str, Any]:
    results: dict[str, Any] = {"suites": {}, "stress": {}, "samples_preview": {}}
    for sname in suites:
        sdir = eval_root / sname
        man_jsonl = sdir / "manifest.jsonl"
        man_json = sdir / "manifest.json"
        rows: list[dict[str, Any]] = []
        if man_jsonl.exists():
            rows = [json.loads(line) for line in man_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        elif man_json.exists():
            raw = json.loads(man_json.read_text(encoding="utf-8"))
            for c in raw.get("cases", []):
                rows.append(
                    {
                        "id": c["id"],
                        "wav": c["wav"],
                        "text": c.get("gt_text", "SILENCE"),
                        "metric": "reject" if str(c.get("gt_text", "")).upper() == "SILENCE" else "cer",
                        "category": c.get("kind", "replay"),
                    }
                )
        else:
            print(f"[SKIP] Missing manifest in {sdir}", flush=True)
            continue

        rows = rows[:max_per_suite]
        pos_pairs: list[tuple[str, str]] = []
        neg_total = 0
        neg_correct = 0
        enc_times: list[float] = []
        dec_times: list[float] = []
        previews: list[dict[str, Any]] = []
        metric_kind = "cer"

        t_suite = time.time()
        for idx, r in enumerate(rows):
            wpath = sdir / r["wav"]
            if not wpath.exists():
                continue
            pcm = _load_wav_16k(wpath)
            hyp, enc_ms, dec_ms = transcriber.transcribe_16k(pcm)
            enc_times.append(enc_ms)
            dec_times.append(dec_ms)
            ref = str(r.get("text", "")).strip()
            m = str(r.get("metric", "cer"))
            if m == "reject" or ref.upper() == "SILENCE":
                neg_total += 1
                is_sil = (hyp.strip() == "") or ("SILENCE" in hyp.upper())
                if is_sil:
                    neg_correct += 1
            else:
                metric_kind = m
                pos_pairs.append((ref, hyp))
            if idx < 10:
                previews.append({"id": r["id"], "ref": ref, "hyp": hyp, "enc_ms": round(enc_ms, 1), "dec_ms": round(dec_ms, 1)})
            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                cur_agg = summarize_asr_predictions(pos_pairs, metric=metric_kind) if pos_pairs else {}
                print(
                    f"  [{sname}] {idx+1}/{len(rows)} | {metric_kind.upper()}={cur_agg.get('error_rate_pct', 0.0):.2f}% "
                    f"| med_enc={np.median(enc_times):.1f}ms | med_dec={np.median(dec_times):.1f}ms",
                    flush=True,
                )

        agg = summarize_asr_predictions(pos_pairs, metric=metric_kind) if pos_pairs else {"num_samples": 0}
        agg["neg_total"] = neg_total
        agg["neg_reject_pct"] = round((neg_correct / neg_total) * 100.0, 2) if neg_total > 0 else None
        agg["false_trigger_pct"] = round(((neg_total - neg_correct) / neg_total) * 100.0, 2) if neg_total > 0 else None
        agg["median_enc_ms"] = round(float(np.median(enc_times)), 2) if enc_times else 0.0
        agg["median_dec_ms"] = round(float(np.median(dec_times)), 2) if dec_times else 0.0
        agg["elapsed_s"] = round(time.time() - t_suite, 1)
        results["suites"][sname] = agg
        results["samples_preview"][sname] = previews
        print(f"[DONE {sname}] {json.dumps(agg, ensure_ascii=False)}", flush=True)

    if run_stress and (eval_root / "wenetspeech_test_meeting" / "manifest.jsonl").exists():
        sdir = eval_root / "wenetspeech_test_meeting"
        srows = [json.loads(line) for line in (sdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()][:40]
        for smode in ("soft_40dbfs", "fast_1_2x"):
            spairs = []
            for r in srows:
                pcm = _apply_acoustic_stress(_load_wav_16k(sdir / r["wav"]), smode)
                hyp, _, _ = transcriber.transcribe_16k(pcm)
                spairs.append((r["text"], hyp))
            results["stress"][f"wenetspeech_meeting_{smode}"] = summarize_asr_predictions(spairs, metric="cer")
            print(f"[STRESS {smode}] {json.dumps(results['stress'][f'wenetspeech_meeting_{smode}'], ensure_ascii=False)}", flush=True)

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Leakage 5-Dimension Speech Suite Evaluator")
    ap.add_argument("--backend", choices=["qwen4_aut_cp1", "qwen3_omni_ceiling"], default="qwen4_aut_cp1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--q3o-model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    ap.add_argument("--eval-root", default="./data/eval_zero_leakage_readonly")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--proj-ckpt", default="./checkpoints/cp1_aut_qwen4/best/cp1_aut_qwen4_projector.pt")
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--disable-energy-gate", action="store_true")
    ap.add_argument(
        "--suites",
        default="wenetspeech_test_meeting,wenetspeech_test_net,aishell1_test,ascend_test,librispeech_test_other,mac_replay_pack_16,hard_voice_desktop_eval",
    )
    ap.add_argument("--max-per-suite", type=int, default=200)
    ap.add_argument("--no-stress", action="store_true")
    ap.add_argument("--out-json", default="./outputs/eval_speech_suite.json")
    args = ap.parse_args()

    if args.backend == "qwen3_omni_ceiling":
        tr: Any = Qwen3OmniCeilingTranscriber(model_id=args.q3o_model)
    else:
        tr = Qwen4AuTCP1Transcriber(
            model_id=args.model,
            components_dir=args.components_dir,
            proj_ckpt=args.proj_ckpt,
            lora_dir=args.lora_dir or None,
            apply_energy_gate=not args.disable_energy_gate,
        )

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    report = {
        "backend": args.backend,
        "model": args.q3o_model if args.backend == "qwen3_omni_ceiling" else args.model,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_root": args.eval_root,
        **run_eval_suites(tr, Path(args.eval_root), suites, max_per_suite=args.max_per_suite, run_stress=not args.no_stress),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED REPORT] {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
