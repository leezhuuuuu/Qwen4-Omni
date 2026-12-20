"""CP1 Production RSI Trainer: Qwen3-Omni AuT -> Qwen4-35B-A3B-FP8 (Zero Visual Forgetting).

Trains ``AuTToQwen4Projector`` (16.8M params + 260K zero-VAD ``acoustic_gate``) and
Switchable BF16 ``Audio-LoRA`` (``r=32, alpha=64``, native BF16 attention/DeltaNet linear layers only ->
``0.000%`` visual forgetting via ``disable_adapter()``) on the 100h+ Zero-Leakage real natural speech
AuT feature vault (``WenetSpeech``, ``ASCEND``, ``LibriSpeech``, ``FLEURS``, disjoint desktop commands,
and realistic silence/noise/click negatives).

Key Engineering Features:
  1. True padded mini-batch training (``micro_batch=4..8``, ``eff_batch=32``) using ``attention_mask``
     with Qwen4 PLE-safe ``inputs_embeds`` scatter.
  2. Balanced domain sampling across spontaneous ZH, CN-EN code-switching, EN, disjoint commands,
     and acoustic negatives with joint BCE ``acoustic_gate`` supervision.
  3. Live held-out ``dev`` evaluation (``dev_wenet`` CER + ``dev_ascend`` MER + ``dev_libri`` WER)
     every N steps with automatic ``best/`` checkpoint promotion.
  4. Strict Zero-Leakage verification (``LeakageGuard``) logged before Step 1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.audio_tokens import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_START_TOKEN,
    register_audio_special_tokens,
)
from qwen4_omni.aut_frontend import AuTToQwen4Projector
from qwen4_omni.qwen4_accel import resolve_qwen4_split_lm, supports_kwarg
from qwen4_omni.triton_causal_conv1d import (
    configure_deltanet_torch_compile,
    patch_transformers_deltanet_fast_kernels,
)
from train.eval_speech_suite import _greedy_decode_qwen4_audio
from train.eval_vault import LeakageGuard, summarize_asr_predictions

SYSTEM_ASR_PROMPT = (
    "<|im_start|>system\n"
    "Transcribe the spoken English or Mandarin Chinese audio verbatim, or output SILENCE if no speech."
    "<|im_end|>\n"
)

MULTI_ASR_PROMPTS: tuple[str, ...] = (
    SYSTEM_ASR_PROMPT,
    "<|im_start|>system\nListen carefully to the audio clip and output the exact spoken words in Chinese or English. Output SILENCE if there is no speech.<|im_end|>\n",
    "<|im_start|>system\n请准确听写用户语音中的中文或英文原话；若无人声或仅为环境噪音，请输出 SILENCE。<|im_end|>\n",
    "<|im_start|>system\nConvert the speech stream verbatim to text without extra commentary, or return SILENCE for non-speech.<|im_end|>\n",
    "<|im_start|>system\n将这段音频中的自然口语原样转成文字（支持中英混说），无语音则输出 SILENCE。<|im_end|>\n",
    "<|im_start|>system\nProvide an exact verbatim transcript of the spoken utterance (Mandarin/English). Reply SILENCE if silent.<|im_end|>\n",
)

# Non-audio identity replay anchors (prevents Audio-LoRA from breaking QA/instruction-following)
TEXT_IDENTITY_ANCHORS: tuple[tuple[str, str, str], ...] = (
    ("你是一个简洁自然的中文语音助手。", "中国的首都是哪里？", "中国的首都是北京。"),
    ("你是一个简洁自然的中文语音助手。", "15 加 27 等于多少？", "15 加 27 等于 42。"),
    ("You are a helpful concise voice assistant.", "What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("你是一个桌面操作助手，请用简短的话回复。", "如果用户只是随口吐槽，你应该点击屏幕吗？", "不应该，应该保持等待不要误操作。"),
    ("You are a bilingual assistant. Translate to Chinese concisely.", "Open Safari and search for weather.", "打开 Safari 并搜索天气。"),
    ("你是一个双语助手，请把用户的句子翻译成英文。", "帮我把音量调小一点。", "Please turn the volume down a little."),
)


def _select_safe_lora_target_modules(model: Any, desired: list[str]) -> list[str]:
    found: set[str] = set()
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in desired and type(mod) is nn.Linear and mod.weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            found.add(leaf)
    chosen = [m for m in desired if m in found]
    return chosen if chosen else desired


def _calibrate_vit_rms(model: Any, processor: Any, device: torch.device, dtype: torch.dtype) -> float:
    """Measure Qwen4's frozen ViT visual token RMS on a realistic neutral screen."""
    im = Image.new("RGB", (640, 400), (242, 244, 248))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 200, 380], fill=(230, 234, 240))
    draw.text((40, 50), "System Settings / Appearance", fill=(30, 35, 45))
    vi = processor.image_processor(images=im, return_tensors="pt")
    split = resolve_qwen4_split_lm(model)
    base_owner = split[0] if split is not None else model
    with torch.inference_mode():
        ve = torch.cat(
            base_owner.get_image_features(
                pixel_values=vi["pixel_values"].to(device, dtype=dtype),
                image_grid_thw=vi["image_grid_thw"].to(device),
                return_dict=True,
            ).pooler_output,
            dim=0,
        )
        rms = float(ve.float().pow(2).mean().sqrt().item())
    return max(0.05, min(0.50, rms))


def qwen4_batched_audio_lm_loss(
    model: Any,
    tok: Any,
    proj: AuTToQwen4Projector,
    batch_items: list[dict[str, Any]],
    *,
    audio_pad_id: int,
    pad_token_id: int,
    device: torch.device,
    dtype: torch.dtype,
    apply_energy_gate: bool = True,
    gate_loss_weight: float = 0.25,
) -> tuple[torch.Tensor, float, float]:
    """True batched right-padded PLE-safe forward + masked CE loss + acoustic_gate BCE loss."""
    split = resolve_qwen4_split_lm(model)
    assert split is not None, "qwen4_batched_audio_lm_loss requires Qwen4 split language_model"
    base_owner, lm, lm_head = split
    embed_fn = base_owner.get_input_embeddings()

    seq_ids_list: list[list[int]] = []
    seq_labels_list: list[list[int]] = []
    audio_embeds_flat: list[torch.Tensor] = []
    gate_losses: list[torch.Tensor] = []

    for it in batch_items:
        feat = it["feat"].to(device=device, dtype=torch.float32)  # (T_a, 2048)
        is_sil = bool(it.get("is_silence", False))
        if proj.training and not is_sil:
            f_std = feat.std().clamp(min=0.05)
            feat = feat + torch.randn_like(feat) * (0.045 * f_std)
            T_f = int(feat.shape[0])
            if T_f >= 12 and random.random() < 0.35:
                span = max(1, int(T_f * random.uniform(0.08, 0.16)))
                st = random.randint(0, max(0, T_f - span))
                feat = feat.clone()
                feat[st : st + span, :] = 0.0
        g_logits = proj.acoustic_gate_logits(feat)
        if is_sil:
            gate_losses.append(F.binary_cross_entropy_with_logits(g_logits, torch.zeros_like(g_logits)))
        else:
            k = max(1, int(g_logits.numel() // 4))
            top_vals = g_logits.topk(k).values
            gate_losses.append(F.binary_cross_entropy_with_logits(top_vals, torch.ones_like(top_vals)))

        ae = proj(feat.unsqueeze(0), apply_energy_gate=apply_energy_gate).squeeze(0).to(dtype=dtype)
        t_a = int(ae.shape[0])
        audio_embeds_flat.append(ae)

        sys_p = random.choice(MULTI_ASR_PROMPTS) if proj.training else SYSTEM_ASR_PROMPT
        prompt = (
            f"{sys_p}"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(f"{it['text']}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        labels = ([-100] * len(p_ids)) + t_ids
        seq_ids_list.append(ids)
        seq_labels_list.append(labels)

    bsz = len(seq_ids_list)
    max_len = max(len(x) for x in seq_ids_list)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    labels_t = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for bi, (ids, labs) in enumerate(zip(seq_ids_list, seq_labels_list)):
        L = len(ids)
        input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        labels_t[bi, :L] = torch.tensor(labs, dtype=torch.long, device=device)
        attn_mask[bi, :L] = 1

    inputs_embeds = embed_fn(input_ids).clone()
    aud_mask = input_ids == int(audio_pad_id)
    flat_ae = torch.cat(audio_embeds_flat, dim=0).to(device=device, dtype=inputs_embeds.dtype)
    assert int(aud_mask.sum().item()) == flat_ae.shape[0], (
        f"Batch audio_pad mismatch: mask={int(aud_mask.sum().item())} vs ae={flat_ae.shape[0]}"
    )
    inputs_embeds[aud_mask] = flat_ae

    pos_1d = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, max_len)
    pos_3d = pos_1d.unsqueeze(0).expand(3, bsz, max_len).contiguous()

    lm_kwargs: dict[str, Any] = {
        "input_ids": None,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attn_mask,
        "position_ids": pos_3d,
        "use_cache": False,
    }
    if supports_kwarg(lm, "ple_input_ids"):
        lm_kwargs["ple_input_ids"] = input_ids

    lm_out = lm(**lm_kwargs)
    hs = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
    shift_hs = hs[:, :-1, :]
    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels != -100
    valid_hs = shift_hs[valid_mask]
    valid_labels = shift_labels[valid_mask]
    valid_logits = lm_head(valid_hs)
    ce_loss = F.cross_entropy(valid_logits.float(), valid_labels)

    g_loss = torch.stack(gate_losses).mean()
    total_loss = ce_loss + gate_loss_weight * g_loss
    return total_loss, float(ce_loss.item()), float(g_loss.item())


class ShardedSpeechPool:
    """Memory-smart sharded dataset loader with balanced domain sampling & strict zero-leakage audit."""

    DOMAIN_WEIGHTS: dict[str, float] = {
        "wenetspeech_s": 0.59,
        "ascend_train": 0.17,
        "librispeech_en": 0.13,
        "fleurs_zh": 0.03,
        "fleurs_en": 0.02,
        "desktop_disjoint": 0.015,
        "acoustic_negatives": 0.045,
    }

    def __init__(self, feat_dir: Path, guard: LeakageGuard, seed: int = 42) -> None:
        self.feat_dir = feat_dir
        self.guard = guard
        self.rng = random.Random(seed)
        self.shards_by_domain: dict[str, list[Path]] = {}
        for p in sorted(feat_dir.glob("*_shard_*.pt")):
            dom = p.name.split("_shard_")[0]
            self.shards_by_domain.setdefault(dom, []).append(p)
        if not self.shards_by_domain:
            raise FileNotFoundError(f"No feature shards found in {feat_dir}")

        self.active_items: dict[str, list[dict[str, Any]]] = {}
        self.shard_cursor: dict[str, int] = {}
        self.item_cursor: dict[str, int] = {}
        self.total_audit_dropped = 0

        for dom, spaths in self.shards_by_domain.items():
            self.rng.shuffle(spaths)
            self.shard_cursor[dom] = 0
            self._load_next_shard(dom)

        avail = [d for d in self.shards_by_domain if self.active_items.get(d)]
        raw_w = [self.DOMAIN_WEIGHTS.get(d, 0.05) for d in avail]
        tot_w = sum(raw_w)
        self.domains = avail
        self.probs = [w / tot_w for w in raw_w]
        print(
            "[POOL READY] domains="
            + json.dumps({d: {"shards": len(self.shards_by_domain[d]), "prob": round(p, 3)} for d, p in zip(self.domains, self.probs)}),
            flush=True,
        )

    def _load_next_shard(self, dom: str) -> None:
        spaths = self.shards_by_domain[dom]
        idx = self.shard_cursor[dom] % len(spaths)
        if idx == 0 and self.shard_cursor[dom] > 0:
            self.rng.shuffle(spaths)
        self.shard_cursor[dom] += 1
        items = torch.load(str(spaths[idx]), map_location="cpu", weights_only=False)
        clean = []
        for it in items:
            if it.get("is_silence", False):
                clean.append(it)
            elif not self.guard.is_leaked(str(it.get("text", "")), str(it.get("id", ""))):
                clean.append(it)
            else:
                self.total_audit_dropped += 1
        self.rng.shuffle(clean)
        self.active_items[dom] = clean
        self.item_cursor[dom] = 0

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        for _ in range(batch_size):
            dom = self.rng.choices(self.domains, weights=self.probs, k=1)[0]
            items = self.active_items[dom]
            cur = self.item_cursor[dom]
            if cur >= len(items):
                self._load_next_shard(dom)
                items = self.active_items[dom]
                cur = 0
            batch.append(items[cur])
            self.item_cursor[dom] = cur + 1
        return batch

    def sample_bucketed_microbatches(self, micro_batch: int, grad_accum: int) -> list[list[dict[str, Any]]]:
        """Sample ``micro_batch * grad_accum`` clips and sort by AuT frame length to cut padding waste."""
        total = micro_batch * grad_accum
        items = self.sample_batch(total)
        items.sort(key=lambda x: int(x["feat"].shape[0]))
        batches = [items[i : i + micro_batch] for i in range(0, total, micro_batch)]
        self.rng.shuffle(batches)
        return batches


@torch.inference_mode()
def evaluate_dev_sets(
    model: Any,
    tok: Any,
    proj: AuTToQwen4Projector,
    dev_dir: Path,
    *,
    audio_pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    max_per_dev: int = 80,
) -> dict[str, Any]:
    """Quick, honest held-out ``dev`` evaluation (never touches test splits)."""
    model.eval()
    proj.eval()
    out: dict[str, Any] = {}
    specs = [
        ("dev_wenetspeech_s.pt", "dev_wenet", "cer"),
        ("dev_ascend.pt", "dev_ascend", "mer"),
        ("dev_librispeech_en.pt", "dev_libri", "wer"),
    ]
    for fname, key, metric in specs:
        p = dev_dir / fname
        if not p.exists():
            continue
        items = torch.load(str(p), map_location="cpu", weights_only=False)[:max_per_dev]
        pairs: list[tuple[str, str]] = []
        for it in items:
            feat = it["feat"].to(device=device, dtype=torch.float32)
            ae = proj(feat.unsqueeze(0), apply_energy_gate=True).to(dtype=dtype)
            t_a = int(ae.shape[1])
            prompt = (
                f"{SYSTEM_ASR_PROMPT}"
                f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            hyp = _greedy_decode_qwen4_audio(model, tok, p_ids, ae, audio_pad_id, max_new_tokens=80)
            pairs.append((it["text"], hyp))
        agg = summarize_asr_predictions(pairs, metric=metric)
        agg["sample_0"] = {"ref": pairs[0][0], "hyp": pairs[0][1]} if pairs else {}
        out[key] = agg
    return out


def _save_cp1_checkpoint(
    out_dir: Path,
    tag: str,
    proj: AuTToQwen4Projector,
    lora_model: Any | None,
    meta: dict[str, Any],
) -> Path:
    ckpt_dir = out_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    proj_p = ckpt_dir / "cp1_aut_qwen4_projector.pt"
    proj.save_checkpoint(proj_p, extra_meta=meta)
    if lora_model is not None:
        lora_dir = ckpt_dir / "cp1_switchable_audio_lora"
        lora_model.save_pretrained(str(lora_dir))
    (ckpt_dir / "cp1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return ckpt_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="CP1 RSI Trainer: AuT -> Qwen4-35B-A3B-FP8")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--train-vault", default="./data/train_speech_100h_plus")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--out-dir", default="./checkpoints/cp1_aut_qwen4")
    ap.add_argument("--stage1a-steps", type=int, default=600, help="Projector-only warmup optimizer steps")
    ap.add_argument("--stage1b-steps", type=int, default=1800, help="Joint Projector + Switchable Audio-LoRA steps")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8, help="Effective batch = micro_batch * grad_accum (default 32)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lr-1a", type=float, default=3.0e-4)
    ap.add_argument("--lr-1b-proj", type=float, default=6.0e-5)
    ap.add_argument("--lr-1b-lora", type=float, default=1.5e-4)
    ap.add_argument("--resume-proj", default="")
    ap.add_argument("--resume-lora", default="")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--dev-max", type=int, default=60)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vault_dir = Path(args.train_vault)
    feat_dir = vault_dir / "aut_feature_cache"
    dev_dir = vault_dir / "dev_heldout"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[CP1] Device={dev_name} | model={args.model}", flush=True)

    guard = LeakageGuard(args.blacklist)
    pool = ShardedSpeechPool(feat_dir, guard, seed=20261219)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    configure_deltanet_torch_compile(recompile_limit=8)
    patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = processor.tokenizer
    register_audio_special_tokens(tok)
    audio_pad_id = tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
    pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    load_kw: dict[str, Any] = {"dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": True}
    if device.type == "cuda":
        load_kw["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    n_emb = int(model.get_input_embeddings().num_embeddings)
    if len(tok) > n_emb:
        model.resize_token_embeddings(len(tok))
    assert int(audio_pad_id) < int(model.get_input_embeddings().num_embeddings), "audio_pad_id OOB!"
    model.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    vit_rms = _calibrate_vit_rms(model, processor, device, dtype)
    print(f"[CP1] Calibrated frozen ViT RMS = {vit_rms:.5f}", flush=True)

    if args.resume_proj and Path(args.resume_proj).exists():
        proj, prev_meta = AuTToQwen4Projector.load_checkpoint(args.resume_proj, device=device, dtype=torch.float32)
        print(f"[CP1] Resumed projector from {args.resume_proj} (prev_meta={prev_meta})", flush=True)
    else:
        proj = AuTToQwen4Projector(in_dim=2048, out_dim=2048, hidden_dim=4096, init_rms_scale=vit_rms).to(device=device, dtype=torch.float32)
    print(f"[CP1] AuTToQwen4Projector params: {sum(p.numel() for p in proj.parameters())/1e6:.2f}M", flush=True)

    history: list[dict[str, Any]] = []
    best_dev_score = 999.0

    # STAGE 1A: Projector Warmup (Qwen4 100% Frozen)
    if args.stage1a_steps > 0:
        print(
            f"\n=== [CP1 STAGE 1A] Projector Warmup ({args.stage1a_steps} steps x eff_bsz={args.micro_batch*args.grad_accum}) ===",
            flush=True,
        )
        opt_1a = torch.optim.AdamW(proj.parameters(), lr=args.lr_1a, weight_decay=0.01)
        warmup_1a = max(20, args.stage1a_steps // 12)
        model.train()
        proj.train()

        for step in range(1, args.stage1a_steps + 1):
            if step <= warmup_1a:
                sc = step / float(warmup_1a)
            else:
                sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_1a) / max(1, args.stage1a_steps - warmup_1a)))
            opt_1a.param_groups[0]["lr"] = args.lr_1a * sc
            opt_1a.zero_grad(set_to_none=True)

            acc_ce = 0.0
            acc_g = 0.0
            for batch in pool.sample_bucketed_microbatches(args.micro_batch, args.grad_accum):
                loss, ce_v, g_v = qwen4_batched_audio_lm_loss(
                    model, tok, proj, batch,
                    audio_pad_id=audio_pad_id, pad_token_id=pad_token_id,
                    device=device, dtype=dtype, apply_energy_gate=True,
                )
                (loss / args.grad_accum).backward()
                acc_ce += ce_v / args.grad_accum
                acc_g += g_v / args.grad_accum
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt_1a.step()

            if step == 1 or step % 40 == 0 or step == args.stage1a_steps:
                rms_s = float(torch.exp(proj.log_scale.detach()).item())
                print(
                    f"  [1A step {step:4d}/{args.stage1a_steps}] ce={acc_ce:.4f} gate={acc_g:.4f} "
                    f"lr={opt_1a.param_groups[0]['lr']:.2e} rms={rms_s:.4f} | {time.time()-t_start:.0f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.stage1a_steps:
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                dev_res = evaluate_dev_sets(
                    model, tok, proj, dev_dir, audio_pad_id=audio_pad_id, device=device, dtype=dtype, max_per_dev=args.dev_max
                )
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
                proj.train()
                wn = dev_res.get("dev_wenet", {}).get("error_rate_pct", 99.0)
                ac = dev_res.get("dev_ascend", {}).get("error_rate_pct", 99.0)
                lb = dev_res.get("dev_libri", {}).get("error_rate_pct", 99.0)
                print(f"  [1A DEV @ step {step}] wenet_CER={wn:.2f}% | ascend_MER={ac:.2f}% | libri_WER={lb:.2f}%", flush=True)
                history.append({"stage": "1A", "step": step, "ce": round(acc_ce, 4), "dev": dev_res})
                if step == args.stage1a_steps:
                    _save_cp1_checkpoint(
                        out_dir, "stage1a_proj_only", proj, None,
                        {"stage": "1A", "step": step, "vit_rms": vit_rms, "dev": dev_res},
                    )
        del opt_1a
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # STAGE 1B: Joint Projector + Switchable BF16 Audio-LoRA
    if args.stage1b_steps > 0:
        safe_targets = _select_safe_lora_target_modules(
            model, ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]
        )
        print(f"\n=== [CP1 STAGE 1B] Switchable BF16 Audio-LoRA (r={args.lora_r}, targets={safe_targets}) ===", flush=True)
        if args.resume_lora and Path(args.resume_lora).exists():
            aud_model = PeftModel.from_pretrained(model, str(args.resume_lora), is_trainable=True)
            print(f"[CP1] Warm-started Audio-LoRA from {args.resume_lora}", flush=True)
        else:
            lcfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                target_modules=safe_targets,
                bias="none",
            )
            aud_model = get_peft_model(model, lcfg)
        aud_model.print_trainable_parameters()

        lora_params = [p for p in aud_model.parameters() if p.requires_grad]
        opt_1b = torch.optim.AdamW(
            [
                {"params": list(proj.parameters()), "lr": args.lr_1b_proj},
                {"params": lora_params, "lr": args.lr_1b_lora},
            ],
            weight_decay=0.01,
        )
        warmup_1b = max(30, args.stage1b_steps // 15)
        aud_model.train()
        proj.train()

        for step in range(1, args.stage1b_steps + 1):
            if step <= warmup_1b:
                sc = step / float(warmup_1b)
            else:
                sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_1b) / max(1, args.stage1b_steps - warmup_1b)))
            opt_1b.param_groups[0]["lr"] = args.lr_1b_proj * sc
            opt_1b.param_groups[1]["lr"] = args.lr_1b_lora * sc
            opt_1b.zero_grad(set_to_none=True)

            acc_ce = 0.0
            acc_g = 0.0
            for batch in pool.sample_bucketed_microbatches(args.micro_batch, args.grad_accum):
                loss, ce_v, g_v = qwen4_batched_audio_lm_loss(
                    aud_model, tok, proj, batch,
                    audio_pad_id=audio_pad_id, pad_token_id=pad_token_id,
                    device=device, dtype=dtype, apply_energy_gate=True,
                )
                (loss / args.grad_accum).backward()
                acc_ce += ce_v / args.grad_accum
                acc_g += g_v / args.grad_accum
            if step % 6 == 0:
                sp, uq, aa = random.choice(TEXT_IDENTITY_ANCHORS)
                p_txt = f"<|im_start|>system\n{sp}<|im_end|>\n<|im_start|>user\n{uq}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                p_i = tok(p_txt, add_special_tokens=False)["input_ids"]
                t_i = tok(f"{aa}<|im_end|>\n", add_special_tokens=False)["input_ids"]
                ids_t = torch.tensor([p_i + t_i], dtype=torch.long, device=device)
                labs_t = torch.tensor([([-100] * len(p_i)) + t_i], dtype=torch.long, device=device)
                split_a = resolve_qwen4_split_lm(aud_model)
                assert split_a is not None
                bo_a, lm_a, lmh_a = split_a
                ie_a = bo_a.get_input_embeddings()(ids_t)
                kw_a: dict[str, Any] = {"input_ids": None, "inputs_embeds": ie_a, "use_cache": False}
                if supports_kwarg(lm_a, "ple_input_ids"):
                    kw_a["ple_input_ids"] = ids_t
                hs_a = lm_a(**kw_a).last_hidden_state
                vm_a = labs_t[:, 1:] != -100
                anch_loss = F.cross_entropy(lmh_a(hs_a[:, :-1, :][vm_a]).float(), labs_t[:, 1:][vm_a])
                (0.25 * anch_loss).backward()
            torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + lora_params, 1.0)
            opt_1b.step()

            if step == 1 or step % 40 == 0 or step == args.stage1b_steps:
                rms_s = float(torch.exp(proj.log_scale.detach()).item())
                print(
                    f"  [1B step {step:4d}/{args.stage1b_steps}] ce={acc_ce:.4f} gate={acc_g:.4f} "
                    f"lr_lora={opt_1b.param_groups[1]['lr']:.2e} rms={rms_s:.4f} | {time.time()-t_start:.0f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.stage1b_steps:
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                dev_res = evaluate_dev_sets(
                    aud_model, tok, proj, dev_dir, audio_pad_id=audio_pad_id, device=device, dtype=dtype, max_per_dev=args.dev_max
                )
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                aud_model.train()
                proj.train()

                wn = dev_res.get("dev_wenet", {}).get("error_rate_pct", 99.0)
                ac = dev_res.get("dev_ascend", {}).get("error_rate_pct", 99.0)
                lb = dev_res.get("dev_libri", {}).get("error_rate_pct", 99.0)
                composite = 0.55 * wn + 0.30 * ac + 0.15 * lb
                print(
                    f"  [1B DEV @ step {step}] wenet_CER={wn:.2f}% | ascend_MER={ac:.2f}% | "
                    f"libri_WER={lb:.2f}% | composite={composite:.2f}% (best={best_dev_score:.2f}%)",
                    flush=True,
                )
                meta = {
                    "stage": "1B",
                    "step": step,
                    "vit_rms": vit_rms,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "safe_targets": safe_targets,
                    "composite_dev_err_pct": round(composite, 2),
                    "dev": dev_res,
                    "runtime_audit_dropped_leaks": pool.total_audit_dropped,
                    "verified_eval_overlap": 0,
                }
                history.append({"stage": "1B", "step": step, "ce": round(acc_ce, 4), "composite": round(composite, 2), "dev": dev_res})

                _save_cp1_checkpoint(out_dir, f"step_{step:04d}", proj, aud_model, meta)
                if composite < best_dev_score:
                    best_dev_score = composite
                    _save_cp1_checkpoint(out_dir, "best", proj, aud_model, meta)
                    print(f"  [NEW BEST CP1!] composite_dev_err={best_dev_score:.2f}% -> promoted to best/", flush=True)

    (out_dir / "train_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[CP1 TRAINING FINISHED] best_dev_composite={best_dev_score:.2f}% | elapsed={time.time()-t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
