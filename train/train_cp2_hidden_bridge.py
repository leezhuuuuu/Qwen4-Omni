"""CP2 Stage-2B Trainer: Qwen4 Layer-20 -> Qwen3-Omni Talker Hidden Bridge.

Trains ``Qwen4ToTalkerHiddenBridge`` (2048 -> 4096 -> 2048 residual MLP, ~16.8M params)
with ``Qwen4-35B``, ``AuT``, ``Talker``, and ``Code2Wav`` 100% FROZEN so Stage 2B injects
Qwen4 Layer-20 multimodal hidden states (user vocal tone, emotion, pacing, and visual
context) natively into ``talker.hidden_projection`` without destabilizing speech quality.

Supports TWO clean training modes on a single GPU:
  1. Mode A (``--mode self_codec_align``, DEFAULT):
     - Zero-Leakage filtered via ``LeakageGuard`` before caching AND before training step 1.
     - Phase 1A: Extracts Qwen4-35B (CP1) Layer-20 audio hidden states ``h_q4_L20`` (and
       natural bilingual replies if not pre-supplied), then frees Qwen4 VRAM.
     - Phase 1B: Generates clean 16-group RVQ reference ``talker_codes`` via Stage 2A
       Talker using explicit emotion/style prompts in ``user_text``, measures empirical
       ``talker.text_projection`` RMS/distribution stats, and caches shards locally.
     - Phase 2: Trains ``Qwen4ToTalkerHiddenBridge`` with teacher-forced Talker Codec
       Cross-Entropy Loss + Distribution & Norm Regularization (+ optional anchor loss).
  2. Mode B (``--mode teacher_hidden_distill``):
     - Offline feature MSE + Cosine + RMS distillation when pre-extracted paired
       ``(h_q4_L20, h_q3o_L24)`` teacher hidden-state shards are provided.

Checkpoints save to ``<out-dir>/best/cp2_l20_talker_bridge.pt``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.agc_utils import resample_to_16k
from qwen4_omni.talker_decoder import Qwen4ToTalkerHiddenBridge
from train.eval_vault import LeakageGuard, normalize_text, tokenize_mixed_zh_en

AVAILABLE_SPEAKERS: tuple[str, ...] = ("Ethan", "Chelsie", "Aiden")

EMOTION_STYLE_BANK: dict[str, dict[str, str]] = {
    "warm_friendly": {
        "q4_system": (
            "你是一个温暖亲切、自然幽默的中英文语音助手。"
            "请用口语化、友好热情的1到2句话直接回复用户，不要使用列表或Markdown符号。"
        ),
        "talker_cue": "请用温暖亲切、自然带笑意的语气回复，语调柔和流畅。",
    },
    "concise_desktop": {
        "q4_system": (
            "你是一个干练敏捷的 macOS 桌面语音助手。"
            "请用简洁利落的1句话直接确认或回应用户，不要使用Markdown符号。"
        ),
        "talker_cue": "请用干练利落、清晰果断、像专业桌面语音助手一样的语气简短回复。",
    },
    "calm_reassuring": {
        "q4_system": (
            "你是一个沉稳冷静、令人安心的语音助手。"
            "请用平稳舒缓、条理清晰的1到2句话直接回答用户，不要使用Markdown符号。"
        ),
        "talker_cue": "请用沉稳冷静、语速舒缓、令人安心的语气清晰回复。",
    },
    "enthusiastic": {
        "q4_system": (
            "你是一个充满活力、积极鼓励用户的语音助手。"
            "请用轻快有感染力的1到2句话直接回应用户，不要使用Markdown符号。"
        ),
        "talker_cue": "请用轻快热情、充满活力和鼓励感的语气生动回复。",
    },
    "urgent_alert": {
        "q4_system": (
            "你是一个反应极快、重点突出的实时语音助手。"
            "请用简明紧迫、直奔主题的1句话回应用户，不要使用Markdown符号。"
        ),
        "talker_cue": "请用紧凑明快、专注提醒的语气快速清晰地回复。",
    },
    "bilingual_clear": {
        "q4_system": (
            "You are a fluent bilingual Mandarin-English voice assistant. "
            "Reply naturally in 1 to 2 spoken sentences matching the user's language or code-switching style, with no markdown."
        ),
        "talker_cue": "Please respond with natural, crisp bilingual Mandarin-English pronunciation and smooth rhythm.",
    },
    "empathetic_gentle": {
        "q4_system": (
            "你是一个温柔体贴、善解人意的语音助手。"
            "请用柔和共情的1到2句话回应用户的情绪和问题，不要使用Markdown符号。"
        ),
        "talker_cue": "请用温柔体贴、轻柔舒缓、富有共情力的语气回复。",
    },
}

DEFAULT_CALIBRATION_TEXTS: tuple[str, ...] = (
    "<|im_start|>user\n请用自然清晰的中文或英文回复。<|im_end|>\n",
    "<|im_start|>assistant\n好的，我已经帮你处理完成了，还有其他需要随时告诉我。",
    "<|im_start|>assistant\nSure thing! I have opened Safari and loaded the documentation page for you.",
    "<|im_start|>assistant\n没问题，马上帮你切换到 VS Code 查看刚才修改的 Python 脚本。",
    "<|im_start|>assistant\n别担心，我们一步一步来排查这个问题，很快就能解决。",
    "<|im_start|>assistant\n注意一下，当前电量偏低，建议先接上电源再继续运行任务。",
)


def _load_wav_16k(wpath: Path) -> np.ndarray:
    try:
        import soundfile as sf

        pcm, sr = sf.read(str(wpath), dtype="float32")
    except Exception:
        with wave.open(str(wpath), "rb") as wf:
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


def filter_distill_records_with_leakage_guard(
    records: list[dict[str, Any]],
    guard: LeakageGuard | None,
    *,
    check_ui_targets: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Enforce zero overlap between Stage-2B distillation tuples and protected eval splits."""
    if guard is None:
        return list(records), {
            "input": len(records),
            "kept": len(records),
            "dropped_leaked": 0,
            "verified_overlap": 0,
        }

    kept: list[dict[str, Any]] = []
    dropped = 0
    for rec in records:
        rec_id = str(rec.get("id", "")) if rec.get("id") is not None else None
        user_txt = str(rec.get("user_text", rec.get("text", "")) or "")
        asst_txt = str(rec.get("assistant_reply_text", "") or "")
        leaked_user = guard.is_leaked(user_txt, rec_id, check_ui_targets=check_ui_targets)
        leaked_asst = bool(asst_txt) and guard.is_leaked(asst_txt, None, check_ui_targets=check_ui_targets)
        if leaked_user or leaked_asst:
            dropped += 1
        else:
            kept.append(rec)

    overlap = sum(
        1
        for rec in kept
        if guard.is_leaked(
            str(rec.get("user_text", rec.get("text", "")) or ""),
            str(rec.get("id", "")) if rec.get("id") is not None else None,
            check_ui_targets=check_ui_targets,
        )
        or (
            bool(rec.get("assistant_reply_text"))
            and guard.is_leaked(
                str(rec.get("assistant_reply_text", "")),
                None,
                check_ui_targets=check_ui_targets,
            )
        )
    )
    assert overlap == 0, f"LeakageGuard post-filter violation in CP2 distill set: {overlap} leaked!"
    return kept, {
        "input": len(records),
        "kept": len(kept),
        "dropped_leaked": dropped,
        "verified_overlap": 0,
    }


def compute_distribution_norm_reg_loss(
    mm_proj: torch.Tensor,
    *,
    target_rms: float,
    target_mean: float = 0.0,
    target_std: float | None = None,
    max_rms_ratio: float = 1.45,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Distribution & RMS scale regularization matching ``talker.text_projection`` empirical stats."""
    xf = mm_proj.float()
    tgt_rms = max(float(target_rms), 1e-4)
    tgt_std = float(target_std) if target_std is not None else tgt_rms

    tok_rms = torch.sqrt(xf.pow(2).mean(dim=-1) + 1e-8)
    mean_rms = tok_rms.mean()
    max_rms = tok_rms.max()

    log_rms_loss = (torch.log(tok_rms + 1e-6) - math.log(tgt_rms + 1e-6)).pow(2).mean()
    global_rms_loss = ((mean_rms - tgt_rms) / tgt_rms).pow(2)
    tok_mean = xf.mean(dim=-1)
    mean_loss = ((tok_mean - float(target_mean)) / tgt_rms).pow(2).mean()
    tok_std = torch.sqrt(xf.var(dim=-1, unbiased=False) + 1e-8)
    std_loss = ((tok_std - max(tgt_std, 1e-4)) / max(tgt_std, 1e-4)).pow(2).mean()
    spike_excess = F.relu(tok_rms - max_rms_ratio * tgt_rms) / tgt_rms
    spike_loss = spike_excess.pow(2).mean()

    total_reg = (
        1.0 * log_rms_loss
        + 0.5 * global_rms_loss
        + 0.25 * mean_loss
        + 0.25 * std_loss
        + 2.0 * spike_loss
    )
    metrics = {
        "mm_proj_rms": float(mean_rms.detach().item()),
        "mm_proj_max_rms": float(max_rms.detach().item()),
        "rms_ratio": float((mean_rms / tgt_rms).detach().item()),
        "log_rms_loss": float(log_rms_loss.detach().item()),
        "spike_loss": float(spike_loss.detach().item()),
    }
    return total_reg, metrics


@torch.inference_mode()
def measure_talker_projection_stats(
    talker_bundle: Any,
    calibration_texts: tuple[str, ...] = DEFAULT_CALIBRATION_TEXTS,
) -> dict[str, float]:
    """Measure exact empirical distribution of ``talker.text_projection`` and ``hidden_projection`` gain."""
    device = talker_bundle.device
    dtype = talker_bundle.dtype
    talker = talker_bundle.talker
    embed_tokens = talker_bundle.embed_tokens
    tokenizer = talker_bundle.tokenizer

    proj_chunks: list[torch.Tensor] = []
    for txt in calibration_texts:
        ids = tokenizer(txt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        if ids.numel() == 0:
            continue
        emb = embed_tokens(ids).to(dtype=dtype)
        tp = talker.text_projection(emb).float().reshape(-1, talker_bundle.config.talker_config.text_config.hidden_size)
        proj_chunks.append(tp)

    all_tp = torch.cat(proj_chunks, dim=0)
    tok_rms = torch.sqrt(all_tp.pow(2).mean(dim=-1) + 1e-8)
    tok_mean = all_tp.mean(dim=-1)
    tok_std = torch.sqrt(all_tp.var(dim=-1, unbiased=False) + 1e-8)

    in_dim = int(getattr(talker_bundle.config.talker_config, "thinker_hidden_size", 2048))
    gen = torch.Generator(device="cpu").manual_seed(20261219)
    probe = torch.randn((1, 64, in_dim), generator=gen, dtype=torch.float32)
    probe = probe / torch.sqrt(probe.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    hp_out = talker.hidden_projection(probe.to(device=device, dtype=dtype)).float()
    hp_unit_rms = float(torch.sqrt(hp_out.pow(2).mean(dim=-1) + 1e-8).mean().item())

    target_rms = float(tok_rms.mean().item())
    recommended_init_scale = max(0.05, min(4.0, target_rms / max(hp_unit_rms, 1e-4)))
    stats = {
        "target_proj_rms": round(target_rms, 6),
        "target_proj_rms_p95": round(float(torch.quantile(tok_rms, 0.95).item()), 6),
        "target_proj_mean": round(float(tok_mean.mean().item()), 6),
        "target_proj_std": round(float(tok_std.mean().item()), 6),
        "hidden_proj_unit_rms": round(hp_unit_rms, 6),
        "recommended_bridge_init_scale": round(recommended_init_scale, 6),
        "num_calibration_tokens": int(all_tp.shape[0]),
    }
    return stats


@torch.inference_mode()
def measure_bridge_projection_stats(
    talker_bundle: Any,
    bridge: Qwen4ToTalkerHiddenBridge,
    items: list[dict[str, Any]],
    *,
    max_items: int = 64,
) -> dict[str, float]:
    """Measure empirical RMS/mean/std of ``talker.hidden_projection(bridge(h_q4_L20))`` on a resumed bridge manifold."""
    device = talker_bundle.device
    dtype = talker_bundle.dtype
    talker = talker_bundle.talker
    was_training = bridge.training
    bridge.eval()

    proj_chunks: list[torch.Tensor] = []
    for it in items[: max(1, int(max_items))]:
        h_mm = it.get("h_q4_L20")
        if h_mm is None or h_mm.numel() == 0:
            continue
        x = h_mm.to(device=device, dtype=torch.float32)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        mm_h = bridge(x).to(dtype=dtype)
        hp = talker.hidden_projection(mm_h).float()
        proj_chunks.append(hp.reshape(-1, hp.shape[-1]))

    if was_training:
        bridge.train()

    if not proj_chunks:
        raise ValueError("Cannot calibrate resumed bridge projection stats: no valid `h_q4_L20` tensors provided.")

    all_hp = torch.cat(proj_chunks, dim=0)
    tok_rms = torch.sqrt(all_hp.pow(2).mean(dim=-1) + 1e-8)
    tok_mean = all_hp.mean(dim=-1)
    tok_std = torch.sqrt(all_hp.var(dim=-1, unbiased=False) + 1e-8)
    return {
        "target_proj_rms": round(float(tok_rms.mean().item()), 6),
        "target_proj_rms_p95": round(float(torch.quantile(tok_rms, 0.95).item()), 6),
        "target_proj_mean": round(float(tok_mean.mean().item()), 6),
        "target_proj_std": round(float(tok_std.mean().item()), 6),
        "num_calibration_tokens": int(all_hp.shape[0]),
        "calibration_source": "resumed_anchor_bridge",
    }


def _get_code_predictor_embeddings(talker: Any) -> Any:
    """Return the 15 residual codebook embeddings (codebooks 1..15) from Talker's CodePredictor."""
    cp = talker.code_predictor
    if hasattr(cp, "get_input_embeddings"):
        return cp.get_input_embeddings()
    if hasattr(cp, "model") and hasattr(cp.model, "codec_embedding"):
        return cp.model.codec_embedding
    raise AttributeError("Talker code_predictor does not expose get_input_embeddings() or model.codec_embedding")


def build_talker_teacher_forced_sequence(
    talker_bundle: Any,
    bridge: Qwen4ToTalkerHiddenBridge | None,
    *,
    assistant_text: str,
    talker_codes: torch.Tensor,
    speaker: str = "Ethan",
    user_text: str = "",
    qwen4_mm_hidden: torch.Tensor | None = None,
    feature_noise_std: float = 0.0,
    return_mm_hidden: bool = False,
) -> tuple[Any, ...]:
    """Build exact differentiable Talker teacher-forced input embeddings & codebook-0 targets."""
    device = talker_bundle.device
    dtype = talker_bundle.dtype
    talker = talker_bundle.talker
    tcfg = talker_bundle.config.talker_config

    speaker_id = tcfg.speaker_id.get(speaker.lower())
    if speaker_id is None:
        raise ValueError(f"Unknown speaker {speaker!r}; available={list(tcfg.speaker_id.keys())}")

    u_hdr_ids = talker_bundle.tokenizer("<|im_start|>user\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    u_end_ids = talker_bundle.tokenizer("<|im_end|>\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    u_text_clean = (user_text or "").strip()
    with torch.no_grad():
        u_hdr_e = talker.text_projection(talker_bundle.embed_tokens(u_hdr_ids)).to(dtype=dtype)
        u_end_e = talker.text_projection(talker_bundle.embed_tokens(u_end_ids)).to(dtype=dtype)

    mm_proj: torch.Tensor | None = None
    mm_h: torch.Tensor | None = None
    if qwen4_mm_hidden is not None and qwen4_mm_hidden.numel() > 0:
        mm_in = qwen4_mm_hidden.to(device=device, dtype=torch.float32)
        if mm_in.ndim == 2:
            mm_in = mm_in.unsqueeze(0)
        if feature_noise_std > 0.0 and bridge is not None and bridge.training:
            mm_in = mm_in + torch.randn_like(mm_in) * feature_noise_std
        if bridge is not None:
            mm_h = bridge(mm_in).to(dtype=dtype)
        else:
            mm_h = mm_in.to(dtype=dtype)
        mm_proj = talker.hidden_projection(mm_h)
        if u_text_clean:
            u_body_ids = talker_bundle.tokenizer(u_text_clean, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            with torch.no_grad():
                u_body_e = talker.text_projection(talker_bundle.embed_tokens(u_body_ids)).to(dtype=dtype)
            talker_user_embeds = torch.cat([u_hdr_e, mm_proj, u_body_e, u_end_e], dim=1)
        else:
            talker_user_embeds = torch.cat([u_hdr_e, mm_proj, u_end_e], dim=1)
    else:
        u_body = u_text_clean or "请用自然清晰的中文或英文回复。"
        u_body_ids = talker_bundle.tokenizer(u_body, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            u_body_e = talker.text_projection(talker_bundle.embed_tokens(u_body_ids)).to(dtype=dtype)
        talker_user_embeds = torch.cat([u_hdr_e, u_body_e, u_end_e], dim=1)

    import re as _re

    with torch.no_grad():
        clean_asst = _re.sub(r"<think>.*?</think>", "", assistant_text or "", flags=_re.DOTALL)
        clean_asst = _re.sub(r"[`*_#]+", "", clean_asst).strip() or "好的。"
        a_hdr_ids = talker_bundle.tokenizer("<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        a_txt_ids = talker_bundle.tokenizer(clean_asst, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        a_hdr_h = talker.text_projection(talker_bundle.embed_tokens(a_hdr_ids)).to(dtype=dtype)
        a_txt_h = talker.text_projection(talker_bundle.embed_tokens(a_txt_ids)).to(dtype=dtype)
        if a_txt_h.shape[1] == 0:
            a_txt_h = talker_bundle.tts_pad_embed

        assistant_text_hidden = torch.cat(
            (
                a_hdr_h,
                talker_bundle.tts_pad_embed.expand(1, 4, -1),
                talker_bundle.tts_bos_embed,
                a_txt_h[:, :1, :],
            ),
            dim=1,
        )
        codec_special_tokens = torch.tensor(
            [[
                int(tcfg.codec_nothink_id),
                int(tcfg.codec_think_bos_id),
                int(tcfg.codec_think_eos_id),
                int(speaker_id),
                int(tcfg.codec_pad_id),
                int(tcfg.codec_bos_id),
            ]],
            device=device,
            dtype=torch.long,
        )
        hidden_sz = int(tcfg.text_config.hidden_size)
        assistant_codec_hidden = torch.cat(
            (
                torch.zeros((1, a_hdr_h.shape[1], hidden_sz), device=device, dtype=dtype),
                talker.get_input_embeddings()(codec_special_tokens).to(dtype=dtype),
            ),
            dim=1,
        )
        assistant_embeds = assistant_text_hidden + assistant_codec_hidden
        trailing_text_hidden = torch.cat((a_txt_h[:, 1:, :], talker_bundle.tts_eos_embed), dim=1)

    prefix_embeds = torch.cat((talker_user_embeds, assistant_embeds), dim=1)
    prefix_len = int(prefix_embeds.shape[1])

    codes = talker_codes.to(device=device, dtype=torch.long)
    if codes.ndim == 3:
        codes = codes[0]
    if codes.ndim != 2:
        raise ValueError(f"Expected talker_codes of shape (Q, T_codes), got {tuple(codes.shape)}")
    num_groups, t_codes = int(codes.shape[0]), int(codes.shape[1])
    if t_codes <= 0:
        raise ValueError("talker_codes must have T_codes >= 1")

    with torch.no_grad():
        c0 = codes[0].unsqueeze(0)
        codec_sum = talker.get_input_embeddings()(c0).to(dtype=dtype)
        cp_embs = _get_code_predictor_embeddings(talker)
        n_res = min(num_groups - 1, len(cp_embs))
        for q in range(n_res):
            cq = codes[q + 1].unsqueeze(0)
            codec_sum = codec_sum + cp_embs[q](cq).to(dtype=dtype)

        l_trail = int(trailing_text_hidden.shape[1])
        if t_codes <= l_trail:
            step_text = trailing_text_hidden[:, :t_codes, :]
        else:
            pad_n = t_codes - l_trail
            step_text = torch.cat(
                [trailing_text_hidden, talker_bundle.tts_pad_embed.expand(1, pad_n, -1)],
                dim=1,
            )
        codec_inputs_embeds = codec_sum + step_text

    full_embeds = torch.cat((prefix_embeds, codec_inputs_embeds), dim=1)
    eos_tok = torch.tensor([int(tcfg.codec_eos_token_id)], device=device, dtype=torch.long)
    target_c0 = torch.cat((codes[0], eos_tok), dim=0)
    if return_mm_hidden:
        return full_embeds, target_c0, prefix_len, mm_proj, mm_h
    return full_embeds, target_c0, prefix_len, mm_proj


def compute_stage2b_batch_loss(
    talker_bundle: Any,
    bridge: Qwen4ToTalkerHiddenBridge | None,
    batch_items: list[dict[str, Any]],
    *,
    target_proj_rms: float,
    target_proj_mean: float = 0.0,
    target_proj_std: float | None = None,
    reg_weight: float = 0.25,
    max_rms_ratio: float = 1.45,
    drop_user_text_prob: float = 0.70,
    feature_noise_std: float = 0.01,
    use_mm_hidden: bool = True,
    rng: random.Random | None = None,
    anchor_bridge: Qwen4ToTalkerHiddenBridge | None = None,
    anchor_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint (Codec Next-Token CE + Distribution/Norm Reg + optional Teacher Anchor) loss."""
    device = talker_bundle.device
    dtype = talker_bundle.dtype
    talker = talker_bundle.talker

    seq_embeds: list[torch.Tensor] = []
    seq_targets: list[torch.Tensor] = []
    seq_prefix_lens: list[int] = []
    reg_losses: list[torch.Tensor] = []
    anchor_losses: list[torch.Tensor] = []
    reg_rms_vals: list[float] = []
    reg_max_rms_vals: list[float] = []

    for it in batch_items:
        if rng is not None and rng.random() < drop_user_text_prob:
            u_txt = ""
        else:
            u_txt = str(it.get("neutral_user_text", it.get("user_text", "")) or "")

        h_mm = it.get("h_q4_L20") if use_mm_hidden else None
        full_emb, target_c0, pref_len, mm_proj, mm_h = build_talker_teacher_forced_sequence(
            talker_bundle,
            bridge if use_mm_hidden else None,
            assistant_text=str(it["assistant_reply_text"]),
            talker_codes=it["talker_codes"],
            speaker=str(it.get("speaker", "Ethan")),
            user_text=u_txt,
            qwen4_mm_hidden=h_mm,
            feature_noise_std=feature_noise_std if use_mm_hidden else 0.0,
            return_mm_hidden=True,
        )
        seq_embeds.append(full_emb.squeeze(0))
        seq_targets.append(target_c0)
        seq_prefix_lens.append(pref_len)
        if mm_proj is not None:
            r_loss, r_met = compute_distribution_norm_reg_loss(
                mm_proj,
                target_rms=target_proj_rms,
                target_mean=target_proj_mean,
                target_std=target_proj_std,
                max_rms_ratio=max_rms_ratio,
            )
            reg_losses.append(r_loss)
            reg_rms_vals.append(r_met["mm_proj_rms"])
            reg_max_rms_vals.append(r_met["mm_proj_max_rms"])
        if (
            use_mm_hidden
            and anchor_bridge is not None
            and float(anchor_weight) > 0.0
            and h_mm is not None
            and h_mm.numel() > 0
            and mm_h is not None
        ):
            with torch.no_grad():
                a_in = h_mm.to(device=device, dtype=torch.float32)
                if a_in.ndim == 2:
                    a_in = a_in.unsqueeze(0)
                anchor_h = anchor_bridge(a_in)
            anchor_losses.append(1.0 - F.cosine_similarity(mm_h.float(), anchor_h.float(), dim=-1).mean())

    bsz = len(seq_embeds)
    max_len = max(int(e.shape[0]) for e in seq_embeds)
    hidden_sz = int(seq_embeds[0].shape[-1])

    if bsz == 1:
        padded_embeds = seq_embeds[0].unsqueeze(0)
        attn_mask = torch.ones((1, max_len), device=device, dtype=torch.long)
    else:
        padded_embeds = torch.zeros((bsz, max_len, hidden_sz), device=device, dtype=dtype)
        attn_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
        for bi, e in enumerate(seq_embeds):
            L = int(e.shape[0])
            padded_embeds[bi, :L, :] = e
            attn_mask[bi, :L] = 1

    if hasattr(talker, "rope_deltas"):
        talker.rope_deltas = None

    pos_3d = (
        torch.arange(max_len, device=device, dtype=torch.long)
        .view(1, 1, max_len)
        .expand(3, bsz, max_len)
        .contiguous()
    )
    out = talker(
        inputs_embeds=padded_embeds,
        attention_mask=attn_mask,
        position_ids=pos_3d,
        use_cache=False,
    )
    logits = out.logits if hasattr(out, "logits") else out[0]

    ce_parts: list[torch.Tensor] = []
    tot_tokens = 0
    for bi in range(bsz):
        pref_len = seq_prefix_lens[bi]
        tgt = seq_targets[bi]
        n_pred = int(tgt.shape[0])
        pred_logits = logits[bi, pref_len - 1 : pref_len - 1 + n_pred, :].float()
        ce_parts.append(F.cross_entropy(pred_logits, tgt, reduction="sum"))
        tot_tokens += n_pred

    ce_loss = torch.stack(ce_parts).sum() / max(1, tot_tokens)
    if reg_losses:
        dist_reg_loss = torch.stack(reg_losses).mean()
        total_loss = ce_loss + float(reg_weight) * dist_reg_loss
    else:
        dist_reg_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_loss = ce_loss

    if anchor_losses:
        anchor_loss = torch.stack(anchor_losses).mean()
        total_loss = total_loss + float(anchor_weight) * anchor_loss
    else:
        anchor_loss = torch.zeros((), device=device, dtype=torch.float32)

    mean_rms = float(np.mean(reg_rms_vals)) if reg_rms_vals else 0.0
    max_rms = float(np.max(reg_max_rms_vals)) if reg_max_rms_vals else 0.0
    ce_val = float(ce_loss.detach().item())
    stats = {
        "total_loss": float(total_loss.detach().item()),
        "ce_loss": ce_val,
        "ppl": round(math.exp(min(ce_val, 20.0)), 3),
        "reg_loss": float(dist_reg_loss.detach().item()),
        "anchor_loss": float(anchor_loss.detach().item()),
        "mm_proj_rms": round(mean_rms, 5),
        "mm_proj_max_rms": round(max_rms, 5),
        "rms_ratio": round(mean_rms / max(target_proj_rms, 1e-6), 4) if reg_rms_vals else 0.0,
        "num_codec_tokens": tot_tokens,
    }
    return total_loss, stats


def compute_teacher_hidden_distill_loss(
    bridge: Qwen4ToTalkerHiddenBridge,
    h_q4_batch: list[torch.Tensor],
    h_q3o_batch: list[torch.Tensor],
    *,
    mse_weight: float = 1.0,
    cos_weight: float = 0.5,
    rms_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mode B offline feature distillation loss: MSE + (1 - Cosine) + RMS alignment."""
    mse_list: list[torch.Tensor] = []
    cos_list: list[torch.Tensor] = []
    rms_list: list[torch.Tensor] = []
    cos_vals: list[float] = []

    for h_q4, h_q3o in zip(h_q4_batch, h_q3o_batch):
        x = h_q4.float()
        y = h_q3o.float()
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if y.ndim == 2:
            y = y.unsqueeze(0)
        t_min = min(x.shape[1], y.shape[1])
        x = x[:, :t_min, :]
        y = y[:, :t_min, :]

        pred = bridge(x).float()
        mse_list.append(F.mse_loss(pred, y))
        cos_sim = F.cosine_similarity(pred, y, dim=-1).mean()
        cos_list.append(1.0 - cos_sim)
        cos_vals.append(float(cos_sim.detach().item()))

        pred_rms = torch.sqrt(pred.pow(2).mean(dim=-1) + 1e-8)
        tgt_rms = torch.sqrt(y.pow(2).mean(dim=-1) + 1e-8)
        rms_list.append((torch.log(pred_rms + 1e-6) - torch.log(tgt_rms + 1e-6)).pow(2).mean())

    mse_l = torch.stack(mse_list).mean()
    cos_l = torch.stack(cos_list).mean()
    rms_l = torch.stack(rms_list).mean()
    total = mse_weight * mse_l + cos_weight * cos_l + rms_weight * rms_l
    return total, {
        "total_loss": float(total.detach().item()),
        "mse_loss": float(mse_l.detach().item()),
        "cos_loss": float(cos_l.detach().item()),
        "cos_sim": float(np.mean(cos_vals)),
        "rms_loss": float(rms_l.detach().item()),
    }


def _clean_reply_text(text: str) -> str:
    s = str(text or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[-1].strip()
    s = s.replace("\n", " ").replace("**", "").replace("`", "").strip()
    while "  " in s:
        s = s.replace("  ", " ")
    return s


def _is_valid_reply_text(text: str) -> bool:
    if not text:
        return False
    norm = normalize_text(text)
    if len(norm) < 4 or len(norm) > 280:
        return False
    if "SILENCE" in text.upper() or "<think>" in text:
        return False
    return True


def _sample_tuples_from_speech_vault(
    train_vault: Path,
    guard: LeakageGuard | None,
    *,
    num_samples: int,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Sample diverse, zero-leakage AuT feature utterances across all CP1 training domains."""
    feat_dir = train_vault / "aut_feature_cache"
    shards_by_dom: dict[str, list[Path]] = {}
    for p in sorted(feat_dir.glob("*_shard_*.pt")):
        dom = p.name.split("_shard_")[0]
        if "negative" in dom or "silence" in dom:
            continue
        shards_by_dom.setdefault(dom, []).append(p)
    if not shards_by_dom:
        raise FileNotFoundError(f"No speech feature shards found in {feat_dir}")

    dom_weights = {
        "wenetspeech_s": 0.24,
        "wenetspeech_s_ext2": 0.14,
        "ascend_train": 0.22,
        "librispeech_en": 0.15,
        "fleurs_zh": 0.07,
        "fleurs_en": 0.06,
        "desktop_disjoint": 0.12,
    }
    rng = random.Random(seed)
    avail = sorted(shards_by_dom.keys())
    raw_w = [dom_weights.get(d, 0.08) for d in avail]
    tot_w = sum(raw_w)
    quotas = {d: max(1, int(round(num_samples * (w / tot_w)))) for d, w in zip(avail, raw_w)}

    styles = list(EMOTION_STYLE_BANK.keys())
    collected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _append_from_domain(dom: str, limit: int) -> int:
        if limit <= 0:
            return 0
        spaths = list(shards_by_dom[dom])
        rng.shuffle(spaths)
        added = 0
        for sp in spaths:
            if added >= limit:
                break
            items = torch.load(str(sp), map_location="cpu", weights_only=False)
            rng.shuffle(items)
            for it in items:
                if added >= limit:
                    break
                if it.get("is_silence", False):
                    continue
                txt = str(it.get("text", "") or "").strip()
                norm = normalize_text(txt)
                if len(norm) < 3 or len(norm) > 100 or norm in seen_hashes:
                    continue
                rec_id = str(it.get("id", f"{dom}_{len(collected):05d}"))
                if guard is not None and guard.is_leaked(txt, rec_id, check_ui_targets=(dom == "desktop_disjoint")):
                    continue
                feat = it.get("feat")
                if feat is None or feat.ndim != 2 or feat.shape[0] < 4 or feat.shape[0] > 320:
                    continue
                seen_hashes.add(norm)
                idx = len(collected)
                if dom == "desktop_disjoint":
                    style = rng.choice(["concise_desktop", "warm_friendly", "urgent_alert", "calm_reassuring"])
                elif dom in ("ascend_train", "librispeech_en", "fleurs_en"):
                    style = rng.choice(["bilingual_clear", "warm_friendly", "enthusiastic", "calm_reassuring"])
                else:
                    style = styles[idx % len(styles)]
                collected.append(
                    {
                        "id": f"cp2_{idx:05d}_{rec_id}",
                        "source_id": rec_id,
                        "domain": dom,
                        "user_text": txt,
                        "neutral_user_text": txt,
                        "emotion_style": style,
                        "speaker": AVAILABLE_SPEAKERS[idx % len(AVAILABLE_SPEAKERS)],
                        "aut_feat": feat.detach().to(dtype=torch.bfloat16, device="cpu"),
                    }
                )
                added += 1
        return added

    for dom in avail:
        _append_from_domain(dom, quotas[dom])

    if len(collected) < num_samples:
        backfill_order = sorted(
            avail,
            key=lambda d: (len(shards_by_dom[d]), dom_weights.get(d, 0.08)),
            reverse=True,
        )
        for dom in backfill_order:
            deficit = num_samples - len(collected)
            if deficit <= 0:
                break
            _append_from_domain(dom, deficit)

    collected, audit = filter_distill_records_with_leakage_guard(collected, guard, check_ui_targets=False)
    rng.shuffle(collected)
    collected = collected[:num_samples]
    print(f"[CP2-DATA] Sampled {len(collected)} zero-leakage utterances from {train_vault} | audit={audit}", flush=True)
    return collected


_STYLE_ALIAS_MAP: dict[str, str] = {
    "warm": "warm_friendly",
    "friendly": "warm_friendly",
    "calm": "calm_reassuring",
    "helpful": "concise_desktop",
    "brief": "concise_desktop",
    "cheerful": "enthusiastic",
    "happy": "enthusiastic",
    "reassuring": "empathetic_gentle",
    "gentle": "empathetic_gentle",
    "urgent": "urgent_alert",
    "bilingual": "bilingual_clear",
}


def load_pregen_codec_tuples(
    paths: list[Path],
    guard: LeakageGuard | None,
) -> list[dict[str, Any]]:
    """Load pre-generated ``(aut_feat, user_text, assistant_text, speaker, talker_codes)`` files."""
    records: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            print(f"  [CP2-PREGEN WARN] Missing pregen codec file: {p}", flush=True)
            continue
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        rows = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
        for idx, row in enumerate(rows):
            feat = row.get("aut_feat", row.get("feat"))
            codes = row.get("talker_codes")
            if feat is None or feat.ndim != 2 or feat.shape[0] < 4:
                continue
            if codes is None or codes.ndim != 2 or codes.shape[0] != 16 or codes.shape[1] < 5:
                continue
            raw_style = str(row.get("emotion_style", row.get("style", "warm_friendly"))).strip().lower()
            style = raw_style if raw_style in EMOTION_STYLE_BANK else _STYLE_ALIAS_MAP.get(raw_style, "warm_friendly")
            spk = str(row.get("speaker", AVAILABLE_SPEAKERS[idx % len(AVAILABLE_SPEAKERS)]))
            if spk not in AVAILABLE_SPEAKERS:
                spk = AVAILABLE_SPEAKERS[idx % len(AVAILABLE_SPEAKERS)]
            u_txt = str(row.get("user_text", row.get("text", "")) or "").strip()
            a_txt = str(row.get("assistant_reply_text", row.get("assistant_text", "")) or "").strip()
            if not u_txt or not a_txt:
                continue
            records.append(
                {
                    "id": str(row.get("id", f"pregen_{p.stem}_{idx:05d}")),
                    "domain": f"pregen_{row.get('lang', p.stem)}",
                    "user_text": u_txt,
                    "neutral_user_text": u_txt,
                    "assistant_reply_text": a_txt,
                    "emotion_style": style,
                    "speaker": spk,
                    "aut_feat": feat.detach().to(dtype=torch.bfloat16, device="cpu"),
                    "talker_codes": codes.detach().to(dtype=torch.int16, device="cpu"),
                }
            )
    kept, audit = filter_distill_records_with_leakage_guard(records, guard, check_ui_targets=False)
    print(f"[CP2-PREGEN] Loaded {len(kept)} verified pre-generated codec tuples from {len(paths)} file(s) | audit={audit}", flush=True)
    return kept


def _load_tuples_from_manifest(
    manifest_path: Path,
    guard: LeakageGuard | None,
    *,
    max_samples: int,
) -> list[dict[str, Any]]:
    """Load custom conversational ``(user_audio_wav, user_text, assistant_reply_text, emotion_style)`` JSONL."""
    raw_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    styles = list(EMOTION_STYLE_BANK.keys())
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        style = str(row.get("emotion_style", styles[idx % len(styles)]))
        if style not in EMOTION_STYLE_BANK:
            style = "warm_friendly"
        spk = str(row.get("speaker", AVAILABLE_SPEAKERS[idx % len(AVAILABLE_SPEAKERS)]))
        if spk not in AVAILABLE_SPEAKERS:
            spk = AVAILABLE_SPEAKERS[idx % len(AVAILABLE_SPEAKERS)]
        records.append(
            {
                "id": str(row.get("id", f"manifest_{idx:05d}")),
                "domain": str(row.get("domain", "custom_manifest")),
                "user_audio_wav": str(row.get("user_audio_wav", row.get("wav", ""))),
                "user_text": str(row.get("user_text", row.get("text", ""))).strip(),
                "neutral_user_text": str(row.get("user_text", row.get("text", ""))).strip(),
                "assistant_reply_text": str(row.get("assistant_reply_text", "")).strip(),
                "emotion_style": style,
                "speaker": spk,
            }
        )
    kept, audit = filter_distill_records_with_leakage_guard(records, guard, check_ui_targets=False)
    kept = kept[:max_samples]
    print(f"[CP2-DATA] Loaded {len(kept)} manifest tuples from {manifest_path} | audit={audit}", flush=True)
    return kept


@torch.inference_mode()
def _extract_qwen4_l20_phase1a(
    records: list[dict[str, Any]],
    *,
    model_id: str,
    components_dir: Path,
    cp1_dir: Path,
    guard: LeakageGuard | None,
    layer_idx: int = 20,
    max_reply_tokens: int = 72,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, Any]]:
    """Phase 1A: Extract CP1 Qwen4-35B Layer-20 audio hidden states (+ conversational replies if missing)."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.cache_utils import DynamicCache

    from qwen4_omni.audio_tokens import (
        AUDIO_END_TOKEN,
        AUDIO_PAD_TOKEN,
        AUDIO_START_TOKEN,
        register_audio_special_tokens,
    )
    from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
    from qwen4_omni.qwen4_accel import cache_kwarg_for_fn, qwen4_embeds_forward, resolve_qwen4_split_lm, supports_kwarg
    from qwen4_omni.triton_causal_conv1d import (
        configure_deltanet_torch_compile,
        patch_transformers_deltanet_fast_kernels,
    )

    t0 = time.time()
    print(f"\n=== [PHASE 1A] Extracting Qwen4-35B Layer-{layer_idx} Hidden States ({len(records)} items) ===", flush=True)
    configure_deltanet_torch_compile(recompile_limit=8)
    patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tok = processor.tokenizer
    register_audio_special_tokens(tok)
    audio_pad_id = tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    load_kw: dict[str, Any] = {"dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": True}
    if device.type == "cuda":
        load_kw["device_map"] = {"": 0}
    base = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw).eval()
    if len(tok) > int(base.get_input_embeddings().num_embeddings):
        base.resize_token_embeddings(len(tok))
    lora_dir = cp1_dir / "cp1_switchable_audio_lora"
    model = PeftModel.from_pretrained(base, str(lora_dir)).eval() if lora_dir.is_dir() else base
    proj, _ = AuTToQwen4Projector.load_checkpoint(
        cp1_dir / "cp1_aut_qwen4_projector.pt", device=device, dtype=torch.float32
    )
    proj.eval()

    need_aut = any(r.get("aut_feat") is None for r in records)
    aut = Qwen3OmniAuTFrontend(components_dir=components_dir, device=device, dtype=dtype) if need_aut else None

    split = resolve_qwen4_split_lm(model)
    assert split is not None
    base_owner, lm, lm_head = split
    embed_fn = base_owner.get_input_embeddings()
    text_cfg = model.config.get_text_config(decoder=True)

    enriched: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        feat = rec.get("aut_feat")
        if feat is None:
            wpath = Path(rec["user_audio_wav"])
            if not wpath.exists() or aut is None:
                continue
            pcm = _load_wav_16k(wpath)
            feat = aut.encode_waveform_16k(pcm)
        else:
            feat = feat.to(device=device, dtype=torch.float32)

        ae = proj(feat.unsqueeze(0).float(), apply_energy_gate=True).to(dtype=dtype)
        t_a = int(ae.shape[1])

        style_key = rec["emotion_style"]
        sys_prompt = EMOTION_STYLE_BANK[style_key]["q4_system"]
        prompt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        inputs_embeds = embed_fn(p_ids).clone()
        aud_mask = p_ids == int(audio_pad_id)
        inputs_embeds[aud_mask] = ae.reshape(-1, ae.shape[-1]).to(dtype=inputs_embeds.dtype)

        need_reply = not bool(rec.get("assistant_reply_text"))
        cache = DynamicCache(config=text_cfg) if need_reply else None
        if cache is not None:
            for layer in getattr(cache, "layers", []):
                if hasattr(layer, "record_past"):
                    layer.record_past = False

        lm_kwargs: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            **(cache_kwarg_for_fn(lm, cache) if cache is not None else {}),
            "use_cache": need_reply,
            "output_hidden_states": True,
        }
        if supports_kwarg(lm, "ple_input_ids"):
            lm_kwargs["ple_input_ids"] = p_ids
        lm_out = lm(**lm_kwargs)

        l_raw = lm_out.hidden_states[layer_idx]
        if l_raw.ndim == 4:
            l_raw = l_raw.reshape(l_raw.shape[0], l_raw.shape[1], -1)
        h_l20 = l_raw[aud_mask].detach().to(dtype=torch.bfloat16, device="cpu")

        reply_txt = str(rec.get("assistant_reply_text", "") or "").strip()
        if need_reply:
            logits = lm_head(lm_out.last_hidden_state[:, -1:, :])
            gen_ids: list[int] = []
            next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            cur_pos = int(p_ids.shape[1])
            while next_tok not in eos_ids and len(gen_ids) < max_reply_tokens:
                gen_ids.append(next_tok)
                step_ids = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                pos_ids = torch.tensor([[[cur_pos]], [[cur_pos]], [[cur_pos]]], device=device, dtype=torch.long)
                step_logits = qwen4_embeds_forward(
                    model, step_ids, position_ids=pos_ids, cache=cache, use_cache=True, slice_last_hidden=True
                )
                next_tok = int(step_logits[:, -1, :].argmax(dim=-1).item())
                cur_pos += 1
            reply_txt = _clean_reply_text(tok.decode(gen_ids, skip_special_tokens=True))

        if not _is_valid_reply_text(reply_txt):
            continue
        if guard is not None and guard.is_leaked(reply_txt, None, check_ui_targets=False):
            continue

        rec_out: dict[str, Any] = {
            "id": rec["id"],
            "domain": rec.get("domain", "speech"),
            "user_text": rec["user_text"],
            "neutral_user_text": rec.get("neutral_user_text", rec["user_text"]),
            "assistant_reply_text": reply_txt,
            "emotion_style": style_key,
            "speaker": rec["speaker"],
            "h_q4_L20": h_l20,
        }
        if rec.get("talker_codes") is not None:
            rec_out["talker_codes"] = rec["talker_codes"]
        enriched.append(rec_out)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(
                f"  [1A] {idx + 1}/{len(records)} | kept={len(enriched)} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    del model, base, proj, aut, processor, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[PHASE 1A DONE] Extracted {len(enriched)} Qwen4 L{layer_idx} items in {time.time() - t0:.1f}s", flush=True)
    return enriched


@torch.inference_mode()
def generate_reference_talker_codes(
    talker_bundle: Any,
    *,
    assistant_text: str,
    teacher_user_text: str,
    speaker: str,
    max_new_tokens: int = 384,
    temperature: float = 0.75,
    top_k: int = 50,
    top_p: float = 0.92,
    repetition_penalty: float = 1.05,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Run Stage-2A Talker with explicit emotion/style cue to produce clean 16-group target codes."""
    inp_emb, inp_ids, attn_mask, trailing = talker_bundle.build_talker_inputs(
        assistant_text=assistant_text,
        user_text=teacher_user_text,
        qwen4_mm_hidden=None,
        speaker=speaker,
    )
    tcfg = talker_bundle.config.talker_config
    if hasattr(talker_bundle.talker, "rope_deltas"):
        talker_bundle.talker.rope_deltas = None

    res = talker_bundle.talker.generate(
        inputs_embeds=inp_emb,
        trailing_text_hidden=trailing,
        tts_pad_embed=talker_bundle.tts_pad_embed,
        talker_input_ids=inp_ids,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        eos_token_id=int(tcfg.codec_eos_token_id),
        repetition_penalty=repetition_penalty,
        suppress_tokens=talker_bundle.suppressed_tokens,
        output_hidden_states=True,
        return_dict_in_generate=True,
    )
    eos_c = int(tcfg.codec_eos_token_id)
    cb_sz = int(getattr(talker_bundle.config.code2wav_config, "codebook_size", 2048))
    codes_list = [
        hid[-1]
        for hid in res.hidden_states
        if hid[-1] is not None
        and int(hid[-1][0, 0].item()) != eos_c
        and 0 <= int(hid[-1][0, 0].item()) < cb_sz
    ]
    ended_eos = bool(res.sequences.numel() > 0 and int(res.sequences[0, -1].item()) == eos_c)
    if not codes_list:
        return None, {"ok": False, "reason": "empty_codes"}

    talker_codes = torch.stack(codes_list, dim=1).transpose(1, 2)[0].to(dtype=torch.int16, device="cpu")
    t_codes = int(talker_codes.shape[-1])
    n_units = max(1, len(tokenize_mixed_zh_en(assistant_text)))
    frames_per_unit = t_codes / float(n_units)

    ok = ended_eos and (5 <= t_codes <= max_new_tokens - 2) and (0.8 <= frames_per_unit <= 15.0)
    return (talker_codes if ok else None), {
        "ok": ok,
        "ended_eos": ended_eos,
        "num_codes": t_codes,
        "frames_per_unit": round(frames_per_unit, 2),
    }


def _build_or_load_self_codec_cache(
    *,
    cache_dir: Path,
    talker_bundle: Any | None,
    args: argparse.Namespace,
    guard: LeakageGuard | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[dict[str, Any]], dict[str, float], Any]:
    """Load cached ``(h_q4_L20, talker_codes)`` dataset or build it via Phase 1A + Phase 1B."""
    from qwen4_omni.talker_decoder import Qwen3OmniTalkerDecoder

    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = sorted(cache_dir.glob("distill_shard_*.pt"))
    stats_path = cache_dir / "talker_dist_stats.json"

    if shard_paths and stats_path.exists() and not args.rebuild_cache:
        print(f"[CACHE HIT] Loading existing Stage-2B distill shards from {cache_dir} ({len(shard_paths)} shards)", flush=True)
        items: list[dict[str, Any]] = []
        for sp in shard_paths:
            items.extend(torch.load(str(sp), map_location="cpu", weights_only=False))
        items, audit = filter_distill_records_with_leakage_guard(items, guard, check_ui_targets=False)
        dist_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        print(f"  [CACHE READY] {len(items)} verified zero-leakage items | audit={audit}", flush=True)
        if talker_bundle is None:
            talker_bundle = Qwen3OmniTalkerDecoder(
                components_dir=args.components_dir, bridge_ckpt=None, device=device, dtype=dtype
            )
        return items, dist_stats, talker_bundle

    l20_tmp_path = cache_dir / "_phase1a_q4_l20_items.pt"
    if l20_tmp_path.exists() and not args.rebuild_cache:
        print(f"[PHASE 1A RESUME] Loading intermediate L20 cache {l20_tmp_path}", flush=True)
        l20_items = torch.load(str(l20_tmp_path), map_location="cpu", weights_only=False)
    else:
        source_records: list[dict[str, Any]] = []
        if getattr(args, "pregen_codecs", ""):
            pg_paths = [Path(x.strip()) for x in str(args.pregen_codecs).split(",") if x.strip()]
            source_records.extend(load_pregen_codec_tuples(pg_paths, guard))
        remaining = max(0, int(args.num_samples) - len(source_records))
        if args.manifest and remaining > 0:
            source_records.extend(_load_tuples_from_manifest(Path(args.manifest), guard, max_samples=remaining))
        elif remaining > 0:
            source_records.extend(
                _sample_tuples_from_speech_vault(
                    Path(args.train_vault), guard, num_samples=remaining, seed=args.seed
                )
            )
        l20_items = _extract_qwen4_l20_phase1a(
            source_records,
            model_id=args.model,
            components_dir=Path(args.components_dir),
            cp1_dir=Path(args.cp1_dir),
            guard=guard,
            layer_idx=args.layer_idx,
            max_reply_tokens=args.max_reply_tokens,
            device=device,
            dtype=dtype,
        )
        torch.save(l20_items, str(l20_tmp_path))

    t1 = time.time()
    print(f"\n=== [PHASE 1B] Generating Stage-2A Reference 16-Group Talker Codes ({len(l20_items)} items) ===", flush=True)
    if talker_bundle is None:
        talker_bundle = Qwen3OmniTalkerDecoder(
            components_dir=args.components_dir, bridge_ckpt=None, device=device, dtype=dtype
        )
    dist_stats = measure_talker_projection_stats(talker_bundle)
    stats_path.write_text(json.dumps(dist_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [TALKER STATS] {json.dumps(dist_stats)}", flush=True)

    final_items: list[dict[str, Any]] = []
    rejected = 0
    reused_pregen = 0
    for idx, it in enumerate(l20_items):
        if it.get("talker_codes") is not None:
            codes = it["talker_codes"].detach().to(dtype=torch.int16, device="cpu")
            t_codes = int(codes.shape[-1])
            n_units = max(1, len(tokenize_mixed_zh_en(it["assistant_reply_text"])))
            item_out = dict(it)
            item_out["talker_codes"] = codes
            item_out["num_codes"] = t_codes
            item_out["frames_per_unit"] = round(t_codes / float(n_units), 2)
            final_items.append(item_out)
            reused_pregen += 1
        else:
            style_cue = EMOTION_STYLE_BANK[it["emotion_style"]]["talker_cue"]
            teacher_user_text = f"{style_cue}\n用户说：{it['user_text']}"
            codes, meta = generate_reference_talker_codes(
                talker_bundle,
                assistant_text=it["assistant_reply_text"],
                teacher_user_text=teacher_user_text,
                speaker=it["speaker"],
                max_new_tokens=args.max_codec_tokens,
            )
            if codes is None:
                rejected += 1
                continue
            item_out = dict(it)
            item_out["talker_codes"] = codes
            item_out["num_codes"] = meta["num_codes"]
            item_out["frames_per_unit"] = meta["frames_per_unit"]
            final_items.append(item_out)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(l20_items):
            print(
                f"  [1B] {idx + 1}/{len(l20_items)} | accepted={len(final_items)} (reused_pregen={reused_pregen}) | rejected={rejected} "
                f"| elapsed={time.time() - t1:.1f}s",
                flush=True,
            )

    final_items, audit = filter_distill_records_with_leakage_guard(final_items, guard, check_ui_targets=False)
    shard_size = 400
    saved_shards: list[str] = []
    for s_idx in range(0, max(1, len(final_items)), shard_size):
        chunk = final_items[s_idx : s_idx + shard_size]
        if not chunk:
            continue
        sp = cache_dir / f"distill_shard_{s_idx // shard_size:03d}.pt"
        torch.save(chunk, str(sp))
        saved_shards.append(sp.name)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "layer_idx": args.layer_idx,
        "num_items": len(final_items),
        "rejected_targets": rejected,
        "shards": saved_shards,
        "leakage_audit": audit,
        "talker_dist_stats": dist_stats,
    }
    (cache_dir / "distill_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    l20_tmp_path.unlink(missing_ok=True)
    print(f"[PHASE 1B DONE] Cached {len(final_items)} clean distill tuples in {cache_dir}", flush=True)
    return final_items, dist_stats, talker_bundle


@torch.inference_mode()
def evaluate_stage2b_val(
    talker_bundle: Any,
    bridge: Qwen4ToTalkerHiddenBridge | None,
    val_items: list[dict[str, Any]],
    *,
    target_proj_rms: float,
    target_proj_mean: float,
    target_proj_std: float,
    reg_weight: float,
    use_mm_hidden: bool = True,
) -> dict[str, float]:
    """Evaluate exact Talker Codec NLL/PPL & RMS health on held-out validation split."""
    if bridge is not None:
        bridge.eval()
    tot_ce = 0.0
    tot_toks = 0
    reg_vals: list[float] = []
    rms_vals: list[float] = []
    max_rms_vals: list[float] = []

    for it in val_items:
        _, st = compute_stage2b_batch_loss(
            talker_bundle,
            bridge,
            [it],
            target_proj_rms=target_proj_rms,
            target_proj_mean=target_proj_mean,
            target_proj_std=target_proj_std,
            reg_weight=reg_weight,
            drop_user_text_prob=1.0,
            feature_noise_std=0.0,
            use_mm_hidden=use_mm_hidden,
            rng=random.Random(0),
        )
        n = int(st["num_codec_tokens"])
        tot_ce += st["ce_loss"] * n
        tot_toks += n
        if use_mm_hidden:
            reg_vals.append(st["reg_loss"])
            rms_vals.append(st["mm_proj_rms"])
            max_rms_vals.append(st["mm_proj_max_rms"])

    mean_ce = tot_ce / max(1, tot_toks)
    mean_rms = float(np.mean(rms_vals)) if rms_vals else 0.0
    return {
        "val_ce": round(mean_ce, 4),
        "val_ppl": round(math.exp(min(mean_ce, 20.0)), 3),
        "val_reg": round(float(np.mean(reg_vals)), 5) if reg_vals else 0.0,
        "val_mm_proj_rms": round(mean_rms, 5),
        "val_mm_proj_max_rms": round(float(np.max(max_rms_vals)), 5) if max_rms_vals else 0.0,
        "val_rms_ratio": round(mean_rms / max(target_proj_rms, 1e-6), 4) if rms_vals else 0.0,
        "val_samples": len(val_items),
        "val_codec_tokens": tot_toks,
    }


def run_stage2b_codec_training_loop(
    *,
    talker_bundle: Any,
    bridge: Qwen4ToTalkerHiddenBridge,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    dist_stats: dict[str, Any],
    out_dir: Path,
    steps: int,
    micro_batch: int = 2,
    grad_accum: int = 8,
    lr: float = 3.0e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    reg_weight: float = 0.35,
    max_rms_ratio: float = 1.45,
    drop_user_text_prob: float = 0.70,
    feature_noise_std: float = 0.01,
    eval_every: int = 50,
    log_every: int = 20,
    layer_idx: int = 20,
    seed: int = 20261219,
    resumed_from: str = "",
    anchor_weight: float = 0.20,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Core Stage-2B codec alignment loop with warm-start manifold calibration, anchor loss & non-regression floor."""
    t_start = time.time()
    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = best_dir / "cp2_l20_talker_bridge.pt"

    device = talker_bundle.device
    active_dist_stats = dict(dist_stats)
    target_rms = float(active_dist_stats["target_proj_rms"])
    target_mean = float(active_dist_stats.get("target_proj_mean", 0.0))
    target_std = float(active_dist_stats.get("target_proj_std", target_rms))

    anchor_bridge: Qwen4ToTalkerHiddenBridge | None = None
    active_anchor_weight = 0.0
    if resumed_from:
        anchor_bridge = copy.deepcopy(bridge).to(device=device, dtype=torch.float32).eval()
        for p in anchor_bridge.parameters():
            p.requires_grad_(False)
        active_anchor_weight = float(anchor_weight)
        resumed_stats = measure_bridge_projection_stats(talker_bundle, anchor_bridge, train_items, max_items=64)
        target_rms = float(resumed_stats["target_proj_rms"])
        target_mean = float(resumed_stats["target_proj_mean"])
        target_std = float(resumed_stats["target_proj_std"])
        active_dist_stats["resumed_bridge_stats"] = resumed_stats
        print(
            f"[CP2-STAGE2B] Warm-start manifold calibrated from anchor bridge: "
            f"target_proj_rms={target_rms:.4f} | anchor_weight={active_anchor_weight:.3f}",
            flush=True,
        )

    val_2a = evaluate_stage2b_val(
        talker_bundle, None, val_items,
        target_proj_rms=target_rms, target_proj_mean=target_mean, target_proj_std=target_std,
        reg_weight=reg_weight, use_mm_hidden=False,
    )
    val_0 = evaluate_stage2b_val(
        talker_bundle, bridge, val_items,
        target_proj_rms=target_rms, target_proj_mean=target_mean, target_proj_std=target_std,
        reg_weight=reg_weight, use_mm_hidden=True,
    )
    print(
        f"  [BASELINE VAL] Stage-2A (no bridge): CE={val_2a['val_ce']:.4f} (PPL={val_2a['val_ppl']:.2f}) | "
        f"Stage-2B step-0 init: CE={val_0['val_ce']:.4f} (PPL={val_0['val_ppl']:.2f}, rms_ratio={val_0['val_rms_ratio']:.3f})",
        flush=True,
    )

    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup_steps = max(1, min(10, steps // 10 if steps >= 10 else 1)) if steps < 100 else max(10, steps // 10)
    best_val_ce = float("inf")
    best_meta: dict[str, Any] = {}
    history: list[dict[str, Any]] = [
        {"step": 0, "stage2a_baseline": val_2a, "val": val_0},
    ]

    def _build_meta(step_idx: int, v_res: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": "self_codec_align",
            "resumed_from": resumed_from,
            "anchor_weight": active_anchor_weight,
            "layer_idx": layer_idx,
            "step": step_idx,
            "step0_val_ce": float(val_0["val_ce"]),
            "best_val_ce": float(v_res["val_ce"]),
            "stage2a_val_ce": val_2a["val_ce"],
            "delta_ce_vs_stage2a": round(float(v_res["val_ce"]) - float(val_2a["val_ce"]), 4),
            "val": v_res,
            "talker_dist_stats": active_dist_stats,
            "learned_scale": round(float(torch.exp(bridge.log_scale.detach().float()).item()), 5),
            "learned_res_alpha": round(float(bridge.res_alpha.detach().float().item()), 5),
            "learned_mhc_stream_weights": [
                round(float(x), 4) for x in torch.softmax(bridge.mhc_stream_logits.detach().float(), dim=0).tolist()
            ]
            if hasattr(bridge, "mhc_stream_logits")
            else None,
            "verified_eval_overlap": 0,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    if anchor_bridge is not None:
        best_val_ce = float(val_0["val_ce"])
        best_meta = _build_meta(0, val_0)
        bridge.save_checkpoint(best_ckpt_path, extra_meta=best_meta)
        (best_dir / "cp2_stage2b_meta.json").write_text(
            json.dumps(best_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"  [WARM-START FLOOR SAVED] step-0 best_val_ce={best_val_ce:.4f} -> {best_ckpt_path} "
            "(Phase 2 will ONLY promote strictly lower val_ce)",
            flush=True,
        )

    train_cursor = 0
    train_rng = random.Random(seed + 1337)
    bridge.train()

    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            progress = (step - warmup_steps) / float(max(1, steps - warmup_steps))
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = lr * lr_mult
        opt.zero_grad(set_to_none=True)

        acc_ce = 0.0
        acc_reg = 0.0
        acc_anchor = 0.0
        acc_rms_ratio = 0.0
        for _ in range(grad_accum):
            batch: list[dict[str, Any]] = []
            for _ in range(micro_batch):
                if train_cursor >= len(train_items):
                    train_rng.shuffle(train_items)
                    train_cursor = 0
                batch.append(train_items[train_cursor])
                train_cursor += 1

            loss, st = compute_stage2b_batch_loss(
                talker_bundle,
                bridge,
                batch,
                target_proj_rms=target_rms,
                target_proj_mean=target_mean,
                target_proj_std=target_std,
                reg_weight=reg_weight,
                max_rms_ratio=max_rms_ratio,
                drop_user_text_prob=drop_user_text_prob,
                feature_noise_std=feature_noise_std,
                use_mm_hidden=True,
                rng=train_rng,
                anchor_bridge=anchor_bridge,
                anchor_weight=active_anchor_weight,
            )
            (loss / float(grad_accum)).backward()
            acc_ce += st["ce_loss"] / float(grad_accum)
            acc_reg += st["reg_loss"] / float(grad_accum)
            acc_anchor += st["anchor_loss"] / float(grad_accum)
            acc_rms_ratio += st["rms_ratio"] / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(bridge.parameters(), grad_clip)
        opt.step()

        if step == 1 or (log_every > 0 and step % log_every == 0) or step == steps:
            scale_v = float(torch.exp(bridge.log_scale.detach().float()).item())
            alpha_v = float(bridge.res_alpha.detach().float().item())
            anc_s = f" anchor={acc_anchor:.5f}" if anchor_bridge is not None else ""
            print(
                f"  [2B step {step:4d}/{steps}] ce={acc_ce:.4f} reg={acc_reg:.5f}{anc_s} "
                f"rms_ratio={acc_rms_ratio:.3f} scale={scale_v:.3f} alpha={alpha_v:.3f} "
                f"lr={opt.param_groups[0]['lr']:.2e} | {time.time() - t_start:.0f}s",
                flush=True,
            )

        if (eval_every > 0 and step % eval_every == 0) or step == steps:
            val_res = evaluate_stage2b_val(
                talker_bundle, bridge, val_items,
                target_proj_rms=target_rms, target_proj_mean=target_mean, target_proj_std=target_std,
                reg_weight=reg_weight, use_mm_hidden=True,
            )
            bridge.train()
            delta_vs_2a = round(val_res["val_ce"] - val_2a["val_ce"], 4)
            healthy_rms = 0.70 <= val_res["val_rms_ratio"] <= 1.35
            print(
                f"  [2B VAL @ step {step}] val_ce={val_res['val_ce']:.4f} (PPL={val_res['val_ppl']:.2f}) | "
                f"delta_vs_2A={delta_vs_2a:+.4f} | rms_ratio={val_res['val_rms_ratio']:.3f} "
                f"(healthy={healthy_rms})",
                flush=True,
            )
            rec_entry = {
                "step": step,
                "train_ce": round(acc_ce, 4),
                "train_reg": round(acc_reg, 5),
                "train_anchor": round(acc_anchor, 5),
                "delta_ce_vs_stage2a": delta_vs_2a,
                "val": val_res,
            }
            history.append(rec_entry)

            should_promote = (val_res["val_ce"] < best_val_ce and healthy_rms) or (not best_ckpt_path.exists())
            if should_promote:
                best_val_ce = val_res["val_ce"]
                best_meta = _build_meta(step, val_res)
                bridge.save_checkpoint(best_ckpt_path, extra_meta=best_meta)
                (best_dir / "cp2_stage2b_meta.json").write_text(
                    json.dumps(best_meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"  [NEW BEST 2B!] val_ce={best_val_ce:.4f} (delta_vs_2A={delta_vs_2a:+.4f}) -> {best_ckpt_path}", flush=True)

    return best_meta, history


def run_self_codec_align_training(args: argparse.Namespace) -> dict[str, Any]:
    """Mode A: End-to-end Teacher-Free Self-Consistent Codec Alignment for Qwen4ToTalkerHiddenBridge."""
    t_start = time.time()
    out_dir = Path(args.out_dir)
    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    guard = LeakageGuard(args.blacklist) if (args.blacklist and Path(args.blacklist).exists()) else None
    print(f"[CP2-STAGE2B] mode=self_codec_align | device={device} | guard={'ACTIVE' if guard else 'NONE'}", flush=True)

    items, dist_stats, talker_bundle = _build_or_load_self_codec_cache(
        cache_dir=cache_dir,
        talker_bundle=None,
        args=args,
        guard=guard,
        device=device,
        dtype=dtype,
    )
    if len(items) < 4:
        raise RuntimeError(f"Insufficient distill items ({len(items)}); need at least 4 to split train/val.")

    talker_bundle.talker.eval()
    for p in talker_bundle.talker.parameters():
        p.requires_grad_(False)
    for p in talker_bundle.embed_tokens.parameters():
        p.requires_grad_(False)
    for p in talker_bundle.code2wav.parameters():
        p.requires_grad_(False)
    if args.grad_ckpt and hasattr(talker_bundle.talker, "gradient_checkpointing_enable"):
        talker_bundle.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = random.Random(args.seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    val_n = max(2, min(args.val_max, max(1, int(round(len(shuffled) * 0.10)))))
    val_items = shuffled[:val_n]
    train_items = shuffled[val_n:]

    init_scale = float(dist_stats.get("recommended_bridge_init_scale", 1.0))
    resumed_from = ""
    if args.resume_bridge and Path(args.resume_bridge).exists():
        resumed_from = str(args.resume_bridge)
        bridge, prev_meta = Qwen4ToTalkerHiddenBridge.load_checkpoint(
            args.resume_bridge, device=device, dtype=torch.float32
        )
        print(f"[CP2-STAGE2B] Resumed bridge from {args.resume_bridge} ({prev_meta})", flush=True)
    else:
        bridge = Qwen4ToTalkerHiddenBridge(
            dim=2048, hidden_dim=args.hidden_dim, init_scale=init_scale, dropout=args.dropout
        ).to(device=device, dtype=torch.float32)

    n_params = sum(p.numel() for p in bridge.parameters())
    print(
        f"[CP2-STAGE2B] Bridge params={n_params / 1e6:.2f}M (float32) | train={len(train_items)} | val={len(val_items)} | "
        f"init_scale={init_scale:.4f}",
        flush=True,
    )

    best_meta, history = run_stage2b_codec_training_loop(
        talker_bundle=talker_bundle,
        bridge=bridge,
        train_items=train_items,
        val_items=val_items,
        dist_stats=dist_stats,
        out_dir=out_dir,
        steps=args.steps,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        reg_weight=args.reg_weight,
        max_rms_ratio=args.max_rms_ratio,
        drop_user_text_prob=args.drop_user_text_prob,
        feature_noise_std=args.feature_noise_std,
        eval_every=args.eval_every,
        log_every=args.log_every,
        layer_idx=args.layer_idx,
        seed=args.seed,
        resumed_from=resumed_from,
        anchor_weight=float(getattr(args, "anchor_weight", 0.20)),
    )

    best_val_ce = float(best_meta.get("best_val_ce", 0.0))
    val_2a = {"val_ce": float(best_meta.get("stage2a_val_ce", 0.0))}

    hist_path = out_dir / "bridge_train_history.json"
    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[CP2 STAGE-2B COMPLETE] best_val_ce={best_val_ce:.4f} vs stage2a={val_2a['val_ce']:.4f} | "
        f"elapsed={time.time() - t_start:.1f}s",
        flush=True,
    )
    return best_meta


def run_teacher_hidden_distill_training(args: argparse.Namespace) -> dict[str, Any]:
    """Mode B: Offline paired ``(h_q4_L20, h_q3o_L24)`` MSE + Cosine + RMS feature distillation."""
    t_start = time.time()
    out_dir = Path(args.out_dir)
    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = Path(args.teacher_dir)
    shards = sorted(teacher_dir.glob("*.pt"))
    if not shards:
        raise FileNotFoundError(f"No teacher hidden-state .pt shards found in {teacher_dir}")

    guard = LeakageGuard(args.blacklist) if (args.blacklist and Path(args.blacklist).exists()) else None
    all_items: list[dict[str, Any]] = []
    for sp in shards:
        loaded = torch.load(str(sp), map_location="cpu", weights_only=False)
        if isinstance(loaded, list):
            all_items.extend(loaded)
        elif isinstance(loaded, dict) and "items" in loaded:
            all_items.extend(loaded["items"])
    all_items, audit = filter_distill_records_with_leakage_guard(all_items, guard, check_ui_targets=False)
    print(f"[CP2-TEACHER-DISTILL] Loaded {len(all_items)} paired items from {teacher_dir} | audit={audit}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(all_items)
    val_n = max(2, min(args.val_max, max(1, int(round(len(all_items) * 0.10)))))
    val_items = all_items[:val_n]
    train_items = all_items[val_n:]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tgt_rms_samples = [
        float(torch.sqrt(it["h_q3o_L24"].float().pow(2).mean(dim=-1) + 1e-8).mean().item())
        for it in train_items[: min(64, len(train_items))]
    ]
    init_scale = float(np.mean(tgt_rms_samples)) if tgt_rms_samples else 1.0
    bridge = Qwen4ToTalkerHiddenBridge(
        dim=2048, hidden_dim=args.hidden_dim, init_scale=init_scale, dropout=args.dropout
    ).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(10, args.steps // 10)
    best_val_loss = float("inf")
    best_meta: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    best_ckpt_path = best_dir / "cp2_l20_talker_bridge.pt"

    cursor = 0
    for step in range(1, args.steps + 1):
        bridge.train()
        lr_mult = (step / float(warmup)) if step <= warmup else (
            0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, args.steps - warmup))))
        )
        opt.param_groups[0]["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        batch_q4: list[torch.Tensor] = []
        batch_q3o: list[torch.Tensor] = []
        eff_bsz = max(1, args.micro_batch * args.grad_accum)
        for _ in range(eff_bsz):
            if cursor >= len(train_items):
                rng.shuffle(train_items)
                cursor = 0
            it = train_items[cursor]
            cursor += 1
            batch_q4.append(it["h_q4_L20"].to(device=device))
            batch_q3o.append(it["h_q3o_L24"].to(device=device))

        loss, st = compute_teacher_hidden_distill_loss(
            bridge, batch_q4, batch_q3o,
            mse_weight=args.mse_weight, cos_weight=args.cos_weight, rms_weight=args.reg_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), args.grad_clip)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"  [TEACHER step {step:4d}/{args.steps}] loss={st['total_loss']:.4f} "
                f"mse={st['mse_loss']:.4f} cos={st['cos_sim']:.4f} rms={st['rms_loss']:.5f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            bridge.eval()
            with torch.inference_mode():
                vq4 = [it["h_q4_L20"].to(device=device) for it in val_items]
                vq3 = [it["h_q3o_L24"].to(device=device) for it in val_items]
                _, vst = compute_teacher_hidden_distill_loss(
                    bridge, vq4, vq3,
                    mse_weight=args.mse_weight, cos_weight=args.cos_weight, rms_weight=args.reg_weight,
                )
            history.append({"step": step, "train": st, "val": vst})
            if vst["total_loss"] < best_val_loss:
                best_val_loss = vst["total_loss"]
                best_meta = {
                    "mode": "teacher_hidden_distill",
                    "layer_idx": args.layer_idx,
                    "step": step,
                    "best_val_loss": round(best_val_loss, 5),
                    "val": vst,
                    "verified_eval_overlap": 0,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bridge.save_checkpoint(best_ckpt_path, extra_meta=best_meta)
                (best_dir / "cp2_stage2b_meta.json").write_text(
                    json.dumps(best_meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    f"  [NEW BEST TEACHER-DISTILL!] val_loss={best_val_loss:.5f} val_cos={vst['cos_sim']:.4f}",
                    flush=True,
                )

    hist_path = out_dir / "bridge_train_history.json"
    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[CP2 TEACHER-DISTILL COMPLETE] best_val_loss={best_val_loss:.5f} | elapsed={time.time() - t_start:.1f}s", flush=True)
    return best_meta


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CP2 Stage-2B Trainer: Qwen4 L20 -> Talker Hidden Bridge")
    ap.add_argument("--mode", choices=["self_codec_align", "teacher_hidden_distill"], default="self_codec_align")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--cp1-dir", default="./checkpoints/cp1_aut_qwen4/best")
    ap.add_argument("--train-vault", default="./data/train_speech_100h_plus")
    ap.add_argument("--manifest", default="", help="Optional custom JSONL of conversational tuples")
    ap.add_argument("--pregen-codecs", default="", help="Comma-separated pre-generated codec .pt files to reuse")
    ap.add_argument("--cache-dir", default="./data/train_omni_talker_distill")
    ap.add_argument("--teacher-dir", default="", help="Mode B directory with paired (h_q4_L20, h_q3o_L24) .pt shards")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--out-dir", default="./checkpoints/cp2_talker_bridge")
    ap.add_argument("--resume-bridge", default="")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--num-samples", type=int, default=800, help="Number of diverse zero-leakage distill tuples")
    ap.add_argument("--layer-idx", type=int, default=20, help="Qwen4-35B layer index (50%% depth = 20)")
    ap.add_argument("--hidden-dim", type=int, default=4096)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--reg-weight", type=float, default=0.35, help="Weight for Talker distribution/norm regularization")
    ap.add_argument(
        "--anchor-weight",
        type=float,
        default=0.20,
        help="Cosine teacher-manifold anchor weight when --resume-bridge is loaded",
    )
    ap.add_argument("--max-rms-ratio", type=float, default=1.45)
    ap.add_argument("--drop-user-text-prob", type=float, default=0.70)
    ap.add_argument("--feature-noise-std", type=float, default=0.01)
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--cos-weight", type=float, default=0.5)
    ap.add_argument("--max-reply-tokens", type=int, default=72)
    ap.add_argument("--max-codec-tokens", type=int, default=360)
    ap.add_argument("--val-max", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=20261219)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "teacher_hidden_distill":
        run_teacher_hidden_distill_training(args)
    else:
        run_self_codec_align_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
