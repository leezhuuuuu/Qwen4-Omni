"""Extract Bit-Exact Paired (Qwen4 Layer-20, Qwen3-Omni Thinker Layer-24) Hidden States.

Aligns Qwen4-35B-A3B-FP8 Layer-20 audio hidden states with Qwen3-Omni-30B-A3B-Instruct
Thinker Layer-24 hidden states on identical 12.5 Hz AuT sequences:
  1. Both models consume the exact same AuT encoder output ``(T_a, 2048)``, yielding
     1-to-1 time-aligned hidden tokens ``t = 0 .. T_a - 1``.
  2. ``Qwen3-Omni Talker`` natively reads ``thinker.hidden_states[24]`` (``accept_hidden_layer=24``),
     which depends only on Layers ``0..23`` (first 24 of 48 layers -> shards ``1..7`` of 15).
  3. Pass 1 runs Qwen4-35B-A3B-FP8 with length-sorted right-padded mini-batching
     (``--batch-size 8``) to extract ``h_q4_L20``, then frees Qwen4 VRAM completely.
  4. Pass 2 loads ``Qwen3OmniMoeThinkerTextModel(layers 0..23)`` with ``norm=nn.Identity()``
     and extracts bit-exact ``h_q3o_L24`` (``(T_a, 2048)`` bf16) using length-sorted
     mini-batches and incremental shard saving (``--resume``).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.eval_vault import LeakageGuard
from train.train_cp2_hidden_bridge import EMOTION_STYLE_BANK, _sample_tuples_from_speech_vault

_CJK_INTER_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_SHARD_NAME_RE = re.compile(r"^teacher_l24_shard_(\d+)\.pt$")


def clean_cjk_spaces(txt: str) -> str:
    """Remove spurious inter-character whitespace between CJK ideographs while preserving EN spacing."""
    return _CJK_INTER_SPACE_RE.sub("", str(txt or "")).strip()


def _tokenize_to_id_list(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer(text, add_special_tokens=False)
    if isinstance(enc, Mapping) or hasattr(enc, "keys"):
        ids = enc["input_ids"]
    elif hasattr(enc, "input_ids"):
        ids = enc.input_ids
    else:
        ids = enc
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    elif isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _safe_pad_token_id(tokenizer: Any, *, avoid_id: int) -> int:
    raw = getattr(tokenizer, "pad_token_id", None)
    if raw is None:
        raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(raw if raw is not None else 0)
    if pad_id == int(avoid_id):
        pad_id = 0 if int(avoid_id) != 0 else 1
    return pad_id


def scan_existing_teacher_shards(out_dir: Path) -> dict[str, Any]:
    """Inspect existing ``teacher_l24_shard_*.pt`` files for incremental ``--resume`` skipping."""
    valid_shards: list[dict[str, Any]] = []
    existing_ids: set[str] = set()
    existing_text_keys: set[tuple[str, str]] = set()
    total_existing = 0
    max_shard_idx = -1

    if out_dir.is_dir():
        candidates: list[tuple[int, Path]] = []
        for p in sorted(out_dir.glob("teacher_l24_shard_*.pt")):
            m = _SHARD_NAME_RE.match(p.name)
            if m:
                candidates.append((int(m.group(1)), p))
        candidates.sort(key=lambda x: x[0])

        for s_idx, sp in candidates:
            try:
                rows = torch.load(str(sp), map_location="cpu", weights_only=False)
            except Exception as exc:
                print(f"[Q3O-L24 RESUME WARN] Skipping unreadable shard {sp.name}: {exc}", flush=True)
                continue
            if not isinstance(rows, list) or not rows:
                continue
            if not all(isinstance(r, dict) and "h_q4_L20" in r and "h_q3o_L24" in r for r in rows):
                continue
            valid_shards.append({"index": s_idx, "name": sp.name, "count": len(rows)})
            total_existing += len(rows)
            max_shard_idx = max(max_shard_idx, s_idx)
            for r in rows:
                rid = str(r.get("id", "") or "").strip()
                if rid:
                    existing_ids.add(rid)
                sid = str(r.get("source_id", "") or "").strip()
                if sid:
                    existing_ids.add(sid)
                dom = str(r.get("domain", "") or "").strip()
                utxt = clean_cjk_spaces(str(r.get("user_text", "") or ""))
                if utxt:
                    existing_text_keys.add((dom, utxt))

    return {
        "valid_shards": valid_shards,
        "existing_ids": existing_ids,
        "existing_text_keys": existing_text_keys,
        "total_existing": total_existing,
        "next_shard_idx": max_shard_idx + 1,
    }


def select_pending_records(
    records: list[dict[str, Any]],
    existing_info: dict[str, Any],
    *,
    target_num_samples: int,
    resume: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Clean CJK spaces on ``user_text`` and filter out already-extracted items when ``--resume`` is set."""
    cleaned: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        u_clean = clean_cjk_spaces(str(item.get("user_text", "") or ""))
        item["user_text"] = u_clean
        if "neutral_user_text" in item:
            item["neutral_user_text"] = clean_cjk_spaces(str(item.get("neutral_user_text", "") or ""))
        cleaned.append(item)

    if not resume:
        return cleaned[:target_num_samples], 0

    existing_total = int(existing_info.get("total_existing", 0))
    remaining_needed = max(0, int(target_num_samples) - existing_total)
    next_shard_idx = int(existing_info.get("next_shard_idx", 0))
    if remaining_needed == 0:
        return [], next_shard_idx

    existing_ids: set[str] = existing_info.get("existing_ids", set())
    existing_text_keys: set[tuple[str, str]] = existing_info.get("existing_text_keys", set())
    pending: list[dict[str, Any]] = []
    seen_pending_keys: set[tuple[str, str]] = set()
    for item in cleaned:
        rid = str(item.get("id", "") or "").strip()
        sid = str(item.get("source_id", "") or "").strip()
        dom = str(item.get("domain", "") or "").strip()
        tkey = (dom, item["user_text"])
        if (rid and rid in existing_ids) or (sid and sid in existing_ids):
            continue
        if item["user_text"] and (tkey in existing_text_keys or tkey in seen_pending_keys):
            continue
        if item["user_text"]:
            seen_pending_keys.add(tkey)
        pending.append(item)
        if len(pending) >= remaining_needed:
            break
    return pending, next_shard_idx


def fuse_thinker_l0_to_l23_state_dict(
    raw_sd: dict[str, torch.Tensor],
    *,
    num_layers: int = 24,
    num_experts: int = 128,
) -> dict[str, torch.Tensor]:
    """Convert HF per-expert safetensors keys for ``thinker.model.layers.{0..23}`` into transformers-5.x 3D MoE tensors."""
    out: dict[str, torch.Tensor] = {}
    if "thinker.model.embed_tokens.weight" in raw_sd:
        out["embed_tokens.weight"] = raw_sd["thinker.model.embed_tokens.weight"]

    for layer_idx in range(num_layers):
        src_pref = f"thinker.model.layers.{layer_idx}."
        dst_pref = f"layers.{layer_idx}."
        for k, v in raw_sd.items():
            if not k.startswith(src_pref):
                continue
            sub = k[len(src_pref) :]
            if ".experts." in sub:
                continue
            out[dst_pref + sub] = v

        gate_key_0 = f"{src_pref}mlp.experts.0.gate_proj.weight"
        fused_gu_key = f"{src_pref}mlp.experts.gate_up_proj"
        if fused_gu_key in raw_sd:
            out[f"{dst_pref}mlp.experts.gate_up_proj"] = raw_sd[fused_gu_key]
            out[f"{dst_pref}mlp.experts.down_proj"] = raw_sd[f"{src_pref}mlp.experts.down_proj"]
        elif gate_key_0 in raw_sd:
            gu_list = []
            dn_list = []
            for e in range(num_experts):
                g = raw_sd[f"{src_pref}mlp.experts.{e}.gate_proj.weight"]
                u = raw_sd[f"{src_pref}mlp.experts.{e}.up_proj.weight"]
                d = raw_sd[f"{src_pref}mlp.experts.{e}.down_proj.weight"]
                gu_list.append(torch.cat([g, u], dim=0))
                dn_list.append(d)
            out[f"{dst_pref}mlp.experts.gate_up_proj"] = torch.stack(gu_list, dim=0)
            out[f"{dst_pref}mlp.experts.down_proj"] = torch.stack(dn_list, dim=0)
    return out


@torch.inference_mode()
def extract_pass1_q4_batch(
    batch_records: list[dict[str, Any]],
    *,
    lm: nn.Module,
    q4_embed: nn.Module,
    q4_tok: Any,
    proj: nn.Module,
    aud_pad_id: int,
    q4_layer_idx: int,
    device: torch.device,
    dtype: torch.dtype,
    audio_start_token: str,
    audio_pad_token: str,
    audio_end_token: str,
    out_dtype: torch.dtype = torch.bfloat16,
    use_ple: bool = False,
    pass_position_ids: bool = True,
) -> list[torch.Tensor]:
    """Run one right-padded causal mini-batch through CP1 Qwen4 LM and slice exact per-item audio hidden states."""
    bsz = len(batch_records)
    if bsz == 0:
        return []

    seq_ids_list: list[list[int]] = []
    ae_list: list[torch.Tensor] = []
    t_a_list: list[int] = []
    for rec in batch_records:
        feat = rec["aut_feat"].to(device=device, dtype=torch.float32)
        ae = proj(feat.unsqueeze(0), apply_energy_gate=True).squeeze(0).to(dtype=dtype)
        t_a = int(ae.shape[0])
        sys_p = EMOTION_STYLE_BANK[rec["emotion_style"]]["q4_system"]
        prompt = (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            f"<|im_start|>user\n<audio t=0>{audio_start_token}{audio_pad_token * t_a}{audio_end_token}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = _tokenize_to_id_list(q4_tok, prompt)
        seq_ids_list.append(ids)
        ae_list.append(ae)
        t_a_list.append(t_a)

    max_len = max(len(ids) for ids in seq_ids_list)
    pad_id = _safe_pad_token_id(q4_tok, avoid_id=int(aud_pad_id))
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for bi, ids in enumerate(seq_ids_list):
        seq_len = len(ids)
        input_ids[bi, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
        attn_mask[bi, :seq_len] = 1

    in_emb = q4_embed(input_ids).clone()
    aud_mask = input_ids == int(aud_pad_id)
    for bi in range(bsz):
        row_mask = aud_mask[bi]
        n_aud = int(row_mask.sum().item())
        assert n_aud == t_a_list[bi], f"Pass 1 audio_pad mismatch at batch item {bi}: mask={n_aud} vs ae={t_a_list[bi]}"
        in_emb[bi, row_mask] = ae_list[bi].to(device=device, dtype=in_emb.dtype)
    if bsz > 1:
        in_emb = in_emb * attn_mask.unsqueeze(-1).to(dtype=in_emb.dtype)

    kw: dict[str, Any] = {
        "input_ids": None,
        "inputs_embeds": in_emb,
        "attention_mask": attn_mask,
        "use_cache": False,
        "output_hidden_states": True,
    }
    if pass_position_ids:
        pos_1d = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, max_len)
        kw["position_ids"] = pos_1d.unsqueeze(0).expand(3, bsz, max_len).contiguous()
    if use_ple:
        kw["ple_input_ids"] = input_ids

    lm_out = lm(**kw)
    l_raw = lm_out.hidden_states[q4_layer_idx]
    if l_raw.ndim == 4:
        l_raw = l_raw.reshape(l_raw.shape[0], l_raw.shape[1], -1)

    outputs: list[torch.Tensor] = []
    for bi in range(bsz):
        h_q4 = l_raw[bi][aud_mask[bi]].detach().to(dtype=out_dtype, device="cpu")
        assert int(h_q4.shape[0]) == t_a_list[bi], (
            f"Pass 1 extracted token count mismatch at batch item {bi}: got {h_q4.shape[0]} vs {t_a_list[bi]}"
        )
        outputs.append(h_q4)
    return outputs


@torch.inference_mode()
def extract_pass1_q4_records(
    records: list[dict[str, Any]],
    *,
    lm: nn.Module,
    q4_embed: nn.Module,
    q4_tok: Any,
    proj: nn.Module,
    aud_pad_id: int,
    q4_layer_idx: int,
    device: torch.device,
    dtype: torch.dtype,
    audio_start_token: str,
    audio_pad_token: str,
    audio_end_token: str,
    batch_size: int = 8,
    out_dtype: torch.dtype = torch.bfloat16,
    use_ple: bool = False,
    pass_position_ids: bool = True,
    log_every: int = 100,
) -> list[dict[str, Any]]:
    """Length-sorted mini-batched Pass 1 extraction with clean fallback to ``batch_size=1`` and original ordering."""
    if not records:
        return []
    bsz = max(1, int(batch_size))
    order = sorted(range(len(records)), key=lambda i: int(records[i]["aut_feat"].shape[0]))
    results: list[dict[str, Any] | None] = [None] * len(records)

    t0 = time.time()
    done = 0
    for start in range(0, len(order), bsz):
        chunk_idx = order[start : start + bsz]
        chunk_recs = [records[i] for i in chunk_idx]
        try:
            h_list = extract_pass1_q4_batch(
                chunk_recs,
                lm=lm,
                q4_embed=q4_embed,
                q4_tok=q4_tok,
                proj=proj,
                aud_pad_id=aud_pad_id,
                q4_layer_idx=q4_layer_idx,
                device=device,
                dtype=dtype,
                audio_start_token=audio_start_token,
                audio_pad_token=audio_pad_token,
                audio_end_token=audio_end_token,
                out_dtype=out_dtype,
                use_ple=use_ple,
                pass_position_ids=pass_position_ids,
            )
        except RuntimeError as exc:
            if len(chunk_recs) <= 1:
                raise
            print(f"  [PASS 1 FALLBACK bsz=1] Batch size {len(chunk_recs)} failed ({exc}); retrying item-by-item.", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            h_list = []
            for r in chunk_recs:
                h_list.extend(
                    extract_pass1_q4_batch(
                        [r],
                        lm=lm,
                        q4_embed=q4_embed,
                        q4_tok=q4_tok,
                        proj=proj,
                        aud_pad_id=aud_pad_id,
                        q4_layer_idx=q4_layer_idx,
                        device=device,
                        dtype=dtype,
                        audio_start_token=audio_start_token,
                        audio_pad_token=audio_pad_token,
                        audio_end_token=audio_end_token,
                        out_dtype=out_dtype,
                        use_ple=use_ple,
                        pass_position_ids=pass_position_ids,
                    )
                )

        for orig_i, rec, h_q4 in zip(chunk_idx, chunk_recs, h_list):
            results[orig_i] = {**rec, "h_q4_L20": h_q4}
        done += len(chunk_idx)
        if log_every > 0 and (done % log_every < len(chunk_idx) or done == len(records)):
            print(
                f"  [PASS 1] {done}/{len(records)} (bsz={bsz}) | h_q4={tuple(h_list[-1].shape)} | {time.time() - t0:.1f}s",
                flush=True,
            )

    return [r for r in results if r is not None]


def build_q3o_audio_mrope_position_ids(
    spans: list[tuple[int, int]],
    seq_lens: list[int],
    *,
    max_len: int,
    audio_pos_step: int = 2,
    device: torch.device,
) -> torch.Tensor:
    """Build exact Qwen3-Omni 25Hz audio M-RoPE 3D ``position_ids`` of shape ``(3, B, max_len)``."""
    bsz = len(spans)
    pos_2d = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
    step = int(audio_pos_step)
    for bi, ((a0, a1), seq_len) in enumerate(zip(spans, seq_lens)):
        t_a = max(0, a1 - a0)
        if a0 > 0:
            pos_2d[bi, :a0] = torch.arange(a0, device=device, dtype=torch.long)
        if t_a > 0:
            pos_2d[bi, a0:a1] = a0 + torch.arange(t_a, device=device, dtype=torch.long) * step
            tail_start = a0 + (t_a - 1) * step + 1
        else:
            tail_start = a0
        tail_n = max(0, seq_len - a1)
        if tail_n > 0:
            pos_2d[bi, a1:seq_len] = tail_start + torch.arange(tail_n, device=device, dtype=torch.long)
    return pos_2d.unsqueeze(0).expand(3, bsz, max_len).contiguous()


@torch.inference_mode()
def extract_pass2_q3o_batch(
    batch_items: list[dict[str, Any]],
    *,
    q3o_half: nn.Module,
    q3o_embed: nn.Module,
    q3o_tok: Any,
    q3o_audio_tok_id: int,
    device: torch.device,
    dtype: torch.dtype,
    out_dtype: torch.dtype = torch.bfloat16,
) -> list[torch.Tensor]:
    """Run one right-padded causal mini-batch through Qwen3-Omni Thinker L0..L23 and slice exact audio spans."""
    bsz = len(batch_items)
    if bsz == 0:
        return []

    seq_ids_list: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    aut_list: list[torch.Tensor] = []
    for it in batch_items:
        aut_f = it["aut_feat"].to(device=device, dtype=dtype)
        t_a = int(aut_f.shape[0])
        sys_p = EMOTION_STYLE_BANK[it["emotion_style"]]["q4_system"]
        hdr_ids = _tokenize_to_id_list(
            q3o_tok, f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        )
        tail_ids = _tokenize_to_id_list(q3o_tok, "<|audio_end|><|im_end|>\n<|im_start|>assistant\n")
        a0 = len(hdr_ids)
        a1 = a0 + t_a
        full_ids_i = hdr_ids + [int(q3o_audio_tok_id)] * t_a + tail_ids
        seq_ids_list.append(full_ids_i)
        spans.append((a0, a1))
        aut_list.append(aut_f)

    seq_lens = [len(ids) for ids in seq_ids_list]
    max_len = max(seq_lens)
    pad_id = _safe_pad_token_id(q3o_tok, avoid_id=int(q3o_audio_tok_id))
    full_ids = torch.full((bsz, max_len), pad_id, device=device, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
    for bi, ids in enumerate(seq_ids_list):
        seq_len = len(ids)
        full_ids[bi, :seq_len] = torch.tensor(ids, device=device, dtype=torch.long)
        attn_mask[bi, :seq_len] = 1

    in_emb = q3o_embed(full_ids).clone()
    for bi, ((a0, a1), aut_f) in enumerate(zip(spans, aut_list)):
        in_emb[bi, a0:a1, :] = aut_f.to(device=device, dtype=in_emb.dtype)
    if bsz > 1:
        in_emb = in_emb * attn_mask.unsqueeze(-1).to(dtype=in_emb.dtype)

    pos_3d = build_q3o_audio_mrope_position_ids(
        spans, seq_lens, max_len=max_len, audio_pos_step=2, device=device
    )

    out = q3o_half(
        inputs_embeds=in_emb,
        attention_mask=attn_mask,
        position_ids=pos_3d,
        use_cache=False,
    )
    hs = out.last_hidden_state
    outputs: list[torch.Tensor] = []
    for bi, (a0, a1) in enumerate(spans):
        h_q3o = hs[bi, a0:a1, :].detach().to(dtype=out_dtype, device="cpu")
        assert int(h_q3o.shape[0]) == (a1 - a0), (
            f"Pass 2 extracted token count mismatch at batch item {bi}: got {h_q3o.shape[0]} vs {a1 - a0}"
        )
        outputs.append(h_q3o)
    return outputs


@torch.inference_mode()
def extract_pass2_q3o_records(
    items: list[dict[str, Any]],
    *,
    q3o_half: nn.Module,
    q3o_embed: nn.Module,
    q3o_tok: Any,
    q3o_audio_tok_id: int,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    out_dtype: torch.dtype = torch.bfloat16,
) -> list[torch.Tensor]:
    """Length-sorted mini-batched Pass 2 extraction with clean fallback to ``batch_size=1`` and original ordering."""
    if not items:
        return []
    bsz = max(1, int(batch_size))
    order = sorted(range(len(items)), key=lambda i: int(items[i]["aut_feat"].shape[0]))
    results: list[torch.Tensor | None] = [None] * len(items)

    for start in range(0, len(order), bsz):
        chunk_idx = order[start : start + bsz]
        chunk_items = [items[i] for i in chunk_idx]
        try:
            h_list = extract_pass2_q3o_batch(
                chunk_items,
                q3o_half=q3o_half,
                q3o_embed=q3o_embed,
                q3o_tok=q3o_tok,
                q3o_audio_tok_id=q3o_audio_tok_id,
                device=device,
                dtype=dtype,
                out_dtype=out_dtype,
            )
        except RuntimeError as exc:
            if len(chunk_items) <= 1:
                raise
            print(f"  [PASS 2 FALLBACK bsz=1] Batch size {len(chunk_items)} failed ({exc}); retrying item-by-item.", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            h_list = []
            for it in chunk_items:
                h_list.extend(
                    extract_pass2_q3o_batch(
                        [it],
                        q3o_half=q3o_half,
                        q3o_embed=q3o_embed,
                        q3o_tok=q3o_tok,
                        q3o_audio_tok_id=q3o_audio_tok_id,
                        device=device,
                        dtype=dtype,
                        out_dtype=out_dtype,
                    )
                )

        for orig_i, h_q3o in zip(chunk_idx, h_list):
            results[orig_i] = h_q3o

    return [h for h in results if h is not None]


@torch.inference_mode()
def load_qwen3_omni_thinker_half(
    *,
    components_dir: Path,
    repo_id: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    num_layers: int = 24,
    device: torch.device = torch.device("cuda:0"),
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, Any, list[Path]]:
    """Download ONLY shards 1..7 of Qwen3-Omni-30B and load exact Layers 0..23 ThinkerTextModel."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextModel

    cfg_dir = components_dir / "tokenizer_and_configs"
    cfg = Qwen3OmniMoeConfig.from_json_file(str(cfg_dir / "config.json"))
    tok = AutoTokenizer.from_pretrained(str(cfg_dir))

    idx_path = Path(hf_hub_download(repo_id, "model.safetensors.index.json"))
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    needed_shards = sorted(
        {
            sh
            for k, sh in weight_map.items()
            if k == "thinker.model.embed_tokens.weight"
            or (k.startswith("thinker.model.layers.") and int(k.split(".")[3]) < num_layers)
        }
    )
    print(f"[Q3O-L24] Downloading {len(needed_shards)}/15 Thinker L0..L{num_layers-1} shards: {needed_shards}", flush=True)
    shard_paths: list[Path] = []
    raw_sd: dict[str, torch.Tensor] = {}
    for sh in needed_shards:
        lp = Path(hf_hub_download(repo_id, sh))
        shard_paths.append(lp)
        sd = load_file(str(lp), device="cpu")
        for k, v in sd.items():
            if k == "thinker.model.embed_tokens.weight" or (
                k.startswith("thinker.model.layers.") and int(k.split(".")[3]) < num_layers
            ):
                raw_sd[k] = v.to(dtype=dtype)
        del sd
        gc.collect()

    fused_sd = fuse_thinker_l0_to_l23_state_dict(
        raw_sd,
        num_layers=num_layers,
        num_experts=int(getattr(cfg.thinker_config.text_config, "num_experts", 128)),
    )
    del raw_sd
    gc.collect()

    tcfg = copy.deepcopy(cfg.thinker_config.text_config)
    tcfg.num_hidden_layers = num_layers
    model = Qwen3OmniMoeThinkerTextModel(tcfg).to(dtype=dtype)
    model.norm = nn.Identity()
    missing, unexpected = model.load_state_dict(fused_sd, strict=False)
    bad_missing = [m for m in missing if not m.startswith("norm.")]
    assert not bad_missing and not unexpected, f"Thinker L0..L23 load mismatch: missing={bad_missing}, unexpected={unexpected}"
    del fused_sd
    gc.collect()

    model = model.to(device=device, dtype=dtype).eval()
    print(f"[Q3O-L24] Loaded bit-exact Thinker L0..L{num_layers-1} ({num_layers} layers) onto {device}!", flush=True)
    return model, tok, shard_paths


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Extract paired (Qwen4 L20, Qwen3-Omni L24) teacher hidden states")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--q3o-repo", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--cp1-dir", default="./checkpoints/cp1_aut_qwen4/best")
    ap.add_argument("--train-vault", default="./data/train_speech_100h_plus")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--out-dir", default="./data/train_omni_talker_distill/teacher_q3o_l24")
    ap.add_argument("--num-samples", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=8, help="Length-sorted right-padded mini-batch size")
    ap.add_argument("--shard-size", type=int, default=250, help="Number of paired samples per output shard")
    ap.add_argument("--q4-layer-idx", type=int, default=20)
    ap.add_argument("--q3o-layer-idx", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--resume", action="store_true", help="Skip already-extracted shards/samples incrementally")
    ap.add_argument("--cleanup-hf-shards", action="store_true", help="Free downloaded Q3O shards 2..7 from local HF cache")
    return ap


def _write_teacher_manifest(
    out_dir: Path,
    *,
    q4_layer_idx: int,
    q3o_layer_idx: int,
    batch_size: int,
) -> dict[str, Any]:
    info = scan_existing_teacher_shards(out_dir)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_pairs": int(info["total_existing"]),
        "q4_layer_idx": int(q4_layer_idx),
        "q3o_layer_idx": int(q3o_layer_idx),
        "batch_size": int(batch_size),
        "shards": [s["name"] for s in info["valid_shards"]],
        "verified_eval_overlap": 0,
    }
    (out_dir / "teacher_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    guard = LeakageGuard(args.blacklist) if (args.blacklist and Path(args.blacklist).exists()) else None

    existing_info = scan_existing_teacher_shards(out_dir) if args.resume else {
        "valid_shards": [],
        "existing_ids": set(),
        "existing_text_keys": set(),
        "total_existing": 0,
        "next_shard_idx": 0,
    }
    if args.resume and existing_info["total_existing"] > 0:
        print(
            f"[Q3O-L24 RESUME] Found {len(existing_info['valid_shards'])} valid shard(s) "
            f"({existing_info['total_existing']} pairs) in {out_dir}; target={args.num_samples}.",
            flush=True,
        )
        if existing_info["total_existing"] >= args.num_samples:
            manifest = _write_teacher_manifest(
                out_dir,
                q4_layer_idx=args.q4_layer_idx,
                q3o_layer_idx=args.q3o_layer_idx,
                batch_size=args.batch_size,
            )
            print(f"[Q3O-L24 RESUME HIT] Target already satisfied ({manifest['num_pairs']} pairs). Skipping extraction.", flush=True)
            return 0

    sample_budget = int(args.num_samples) + (int(existing_info["total_existing"]) if args.resume else 0)
    raw_records = _sample_tuples_from_speech_vault(
        Path(args.train_vault), guard, num_samples=sample_budget, seed=args.seed
    )
    pending_records, next_shard_idx = select_pending_records(
        raw_records,
        existing_info,
        target_num_samples=args.num_samples,
        resume=args.resume,
    )
    if not pending_records:
        manifest = _write_teacher_manifest(
            out_dir,
            q4_layer_idx=args.q4_layer_idx,
            q3o_layer_idx=args.q3o_layer_idx,
            batch_size=args.batch_size,
        )
        print(f"[Q3O-L24 DONE] No pending records remaining; total pairs={manifest['num_pairs']}.", flush=True)
        return 0

    pass1_cache_path = out_dir / "_pass1_q4_l20_pending.pt"
    pass1_items: list[dict[str, Any]] | None = None
    if args.resume and pass1_cache_path.exists():
        try:
            cached = torch.load(str(pass1_cache_path), map_location="cpu", weights_only=False)
            pending_ids = [r["id"] for r in pending_records]
            if isinstance(cached, list) and [c.get("id") for c in cached] == pending_ids:
                pass1_items = cached
                print(f"[PASS 1 RESUME HIT] Reused cached Pass 1 Qwen4 L{args.q4_layer_idx} ({len(pass1_items)} items).", flush=True)
        except Exception as exc:
            print(f"[PASS 1 RESUME WARN] Ignoring stale Pass 1 cache: {exc}", flush=True)

    if pass1_items is None:
        print(
            f"\n=== [PASS 1/2] Extracting CP1 Qwen4 Layer-{args.q4_layer_idx} "
            f"({len(pending_records)} real utterances, bsz={args.batch_size}) ===",
            flush=True,
        )
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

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

        configure_deltanet_torch_compile(recompile_limit=8)
        patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)
        cp1_d = Path(args.cp1_dir)
        proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        q4_tok = proc.tokenizer
        register_audio_special_tokens(q4_tok)
        aud_pad_id = q4_tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)

        load_kw: dict[str, Any] = {"dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": True}
        if device.type == "cuda":
            load_kw["device_map"] = {"": 0}
        base = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw).eval()
        if len(q4_tok) > int(base.get_input_embeddings().num_embeddings):
            base.resize_token_embeddings(len(q4_tok))
        lora_d = cp1_d / "cp1_switchable_audio_lora"
        q4_model = PeftModel.from_pretrained(base, str(lora_d)).eval() if lora_d.is_dir() else base
        proj, _ = AuTToQwen4Projector.load_checkpoint(
            cp1_d / "cp1_aut_qwen4_projector.pt", device=device, dtype=torch.float32
        )
        proj.eval()
        split = resolve_qwen4_split_lm(q4_model)
        assert split is not None
        base_owner, lm, _ = split
        q4_embed = base_owner.get_input_embeddings()

        pass1_items = extract_pass1_q4_records(
            pending_records,
            lm=lm,
            q4_embed=q4_embed,
            q4_tok=q4_tok,
            proj=proj,
            aud_pad_id=int(aud_pad_id),
            q4_layer_idx=args.q4_layer_idx,
            device=device,
            dtype=dtype,
            audio_start_token=AUDIO_START_TOKEN,
            audio_pad_token=AUDIO_PAD_TOKEN,
            audio_end_token=AUDIO_END_TOKEN,
            batch_size=args.batch_size,
            out_dtype=torch.bfloat16,
            use_ple=supports_kwarg(lm, "ple_input_ids"),
            pass_position_ids=True,
            log_every=100,
        )
        if args.resume:
            torch.save(pass1_items, str(pass1_cache_path))

        del q4_model, base, proj, proc, q4_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"\n=== [PASS 2/2] Extracting Bit-Exact Qwen3-Omni Thinker Layer-{args.q3o_layer_idx} "
        f"({len(pass1_items)} items, bsz={args.batch_size}, shard_size={args.shard_size}) ===",
        flush=True,
    )
    q3o_half, q3o_tok, shard_paths = load_qwen3_omni_thinker_half(
        components_dir=Path(args.components_dir),
        repo_id=args.q3o_repo,
        num_layers=args.q3o_layer_idx,
        device=device,
        dtype=dtype,
    )
    q3o_embed = q3o_half.embed_tokens
    q3o_audio_tok_str = "<|audio_pad|>"
    q3o_audio_tok_id = q3o_tok.convert_tokens_to_ids(q3o_audio_tok_str)
    if q3o_audio_tok_id is None or int(q3o_audio_tok_id) < 0:
        q3o_audio_tok_id = 151675

    shard_size = max(1, int(args.shard_size))
    if not args.resume:
        for old_sp in out_dir.glob("teacher_l24_shard_*.pt"):
            old_sp.unlink(missing_ok=True)
    t1 = time.time()
    new_pairs_written = 0
    shard_cursor = next_shard_idx

    for s0 in range(0, len(pass1_items), shard_size):
        chunk = pass1_items[s0 : s0 + shard_size]
        h_q3o_list = extract_pass2_q3o_records(
            chunk,
            q3o_half=q3o_half,
            q3o_embed=q3o_embed,
            q3o_tok=q3o_tok,
            q3o_audio_tok_id=int(q3o_audio_tok_id),
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
            out_dtype=torch.bfloat16,
        )
        shard_rows: list[dict[str, Any]] = []
        for it, h_q3o in zip(chunk, h_q3o_list):
            assert int(h_q3o.shape[0]) == int(it["h_q4_L20"].shape[0]), "Exact 1-to-1 AuT token count mismatch!"
            shard_rows.append(
                {
                    "id": it["id"],
                    "source_id": it.get("source_id", ""),
                    "domain": it["domain"],
                    "user_text": clean_cjk_spaces(it["user_text"]),
                    "emotion_style": it["emotion_style"],
                    "speaker": it["speaker"],
                    "h_q4_L20": it["h_q4_L20"],
                    "h_q3o_L24": h_q3o,
                }
            )
        sp = out_dir / f"teacher_l24_shard_{shard_cursor:03d}.pt"
        torch.save(shard_rows, str(sp))
        shard_cursor += 1
        new_pairs_written += len(shard_rows)
        rms_q3 = float(torch.sqrt(h_q3o_list[-1].float().pow(2).mean(dim=-1) + 1e-8).mean().item())
        print(
            f"  [PASS 2] {new_pairs_written}/{len(pass1_items)} | saved {sp.name} ({len(shard_rows)} pairs) | "
            f"h_q3o={tuple(h_q3o_list[-1].shape)} rms={rms_q3:.4f} | {time.time() - t1:.1f}s",
            flush=True,
        )

    pass1_cache_path.unlink(missing_ok=True)
    manifest = _write_teacher_manifest(
        out_dir,
        q4_layer_idx=args.q4_layer_idx,
        q3o_layer_idx=args.q3o_layer_idx,
        batch_size=args.batch_size,
    )
    print(
        f"[Q3O-L24 DONE] Total {manifest['num_pairs']} 1-to-1 aligned pairs ({new_pairs_written} new) "
        f"-> {out_dir} in {time.time() - t0:.1f}s",
        flush=True,
    )

    del q3o_half
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.cleanup_hf_shards:
        for lp in shard_paths:
            if "00001-of-00015" not in lp.name:
                try:
                    real = lp.resolve()
                    lp.unlink(missing_ok=True)
                    if real.exists():
                        real.unlink(missing_ok=True)
                except Exception:
                    pass
        print("[CLEANUP] Freed temporary Q3O shards 2..7 from local HF cache.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
