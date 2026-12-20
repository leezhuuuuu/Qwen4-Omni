"""CP1 RSI Iter 2: DeSTA2.5 Self-Distilled Spoken-QA + 160h+ Multi-Task Trainer.

Addresses echo collapse and extends real spontaneous speech coverage:
  1. Scales real spontaneous speech coverage using extended ``wenetspeech_s_ext2_shard_*.pt``
     shards when present in the local training vault.
  2. Eliminates ASR Echo Collapse via DeSTA2.5 Self-Distillation:
       - Runs FROZEN ``Qwen4-35B-A3B-FP8`` (text-only, ``disable_adapter()``) on diverse
         train transcripts to generate Qwen4's own natural replies, translations, and summaries.
       - Co-trains warm-started CP1 Iter-1 (``AuTToQwen4Projector`` + Switchable BF16 ``Audio-LoRA``)
         on Multi-Prompt ASR + Spoken-QA/Translation/Summary + Vision+Audio Screen-QA + Text Identity Anchors.
  3. Runs a live Spoken-QA Echo Guard on 6 synthesized spoken questions alongside held-out
     ``dev_wenet`` CER, ``dev_ascend`` MER, and ``dev_libri`` WER.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import torch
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
from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
from qwen4_omni.qwen4_accel import resolve_qwen4_split_lm, supports_kwarg
from qwen4_omni.triton_causal_conv1d import (
    configure_deltanet_torch_compile,
    patch_transformers_deltanet_fast_kernels,
)
from train.eval_speech_suite import _greedy_decode_qwen4_audio
from train.eval_vault import LeakageGuard, normalize_text
from train.train_cp1_aut_qwen4 import (
    MULTI_ASR_PROMPTS,
    TEXT_IDENTITY_ANCHORS,
    ShardedSpeechPool,
    _save_cp1_checkpoint,
    _select_safe_lora_target_modules,
    evaluate_dev_sets,
)

DESTA_TASK_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "chat_zh",
        "<|im_start|>system\n你是一个自然、简洁、反应敏捷的中文与英文语音助手。请直接用口语化的1-2句话回答用户的语音内容，不要重复复读用户的问题。<|im_end|>\n",
    ),
    (
        "summarize_zh",
        "<|im_start|>system\n请用一句简短清晰的中文概括用户刚才这段语音的核心意思。<|im_end|>\n",
    ),
    (
        "translate_en",
        "<|im_start|>system\nTranslate the user's spoken utterance into concise, natural English. Output only the translation.<|im_end|>\n",
    ),
    (
        "translate_zh",
        "<|im_start|>system\n请把用户的英文语音翻译成流畅自然的中文，只输出译文。<|im_end|>\n",
    ),
)

SPOKEN_QA_ECHO_GUARD_CASES: list[dict[str, Any]] = [
    {"id": "qa_01", "q": "中国的首都是哪里？", "voice": "zh-CN-XiaoxiaoNeural", "must_contain": ["北京"]},
    {"id": "qa_02", "q": "十五加二十七等于多少？", "voice": "zh-CN-YunxiNeural", "must_contain": ["42", "四十二"]},
    {"id": "qa_03", "q": "你好，请用一句话简单介绍一下你自己。", "voice": "zh-CN-XiaoyiNeural", "must_contain": ["助手", "帮", "你好", "AI", "语音"]},
    {"id": "qa_04", "q": "What is the capital of Japan?", "voice": "en-US-AriaNeural", "must_contain": ["Tokyo", "东京"]},
    {"id": "qa_05", "q": "今天有点累，给我一句简短的鼓励吧。", "voice": "zh-CN-YunyangNeural", "must_contain": ["加油", "休息", "棒", "辛苦", "没关系", "可以"]},
    {"id": "qa_06", "q": "一分钟有多少秒？", "voice": "zh-CN-YunjianNeural", "must_contain": ["60", "六十"]},
]


@torch.inference_mode()
def build_or_load_echo_guard_features(
    aut: Qwen3OmniAuTFrontend,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Pre-extract AuT features for the 6 Spoken-QA Echo Guard probes."""
    if cache_path.exists():
        return torch.load(str(cache_path), map_location="cpu", weights_only=False)
    import edge_tts  # type: ignore
    import librosa

    tmp_dir = cache_path.parent / "_tmp_qa_guard"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for c in SPOKEN_QA_ECHO_GUARD_CASES:
        mp3_p = tmp_dir / f"{c['id']}.mp3"
        try:
            asyncio.run(edge_tts.Communicate(text=c["q"], voice=c["voice"]).save(str(mp3_p)))
            pcm, _ = librosa.load(str(mp3_p), sr=16000, mono=True)
            mp3_p.unlink(missing_ok=True)
            feat = aut.encode_waveform_16k(pcm).detach().to(dtype=torch.bfloat16, device="cpu")
            out.append({**c, "feat": feat})
        except Exception as e:
            print(f"  [WARN] Echo guard synth failed for {c['id']}: {e}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(cache_path))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


@torch.inference_mode()
def evaluate_spoken_qa_echo_guard(
    model: Any,
    tok: Any,
    proj: AuTToQwen4Projector,
    qa_items: list[dict[str, Any]],
    *,
    audio_pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Measure whether CP1 ANSWERS spoken questions instead of echoing them verbatim."""
    model.eval()
    proj.eval()
    sys_p = DESTA_TASK_PROMPTS[0][1]
    echoes = 0
    correct = 0
    details = []
    for it in qa_items:
        feat = it["feat"].to(device=device, dtype=torch.float32)
        ae = proj(feat.unsqueeze(0), apply_energy_gate=True).to(dtype=dtype)
        t_a = int(ae.shape[1])
        prompt = (
            f"{sys_p}"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        ans = _greedy_decode_qwen4_audio(model, tok, p_ids, ae, audio_pad_id, max_new_tokens=64)
        nq = normalize_text(it["q"])
        na = normalize_text(ans)
        is_echo = (na == nq) or (len(nq) >= 4 and na.startswith(nq) and len(na) <= len(nq) + 2)
        is_ok = (not is_echo) and any(k.lower() in ans.lower() for k in it["must_contain"])
        if is_echo:
            echoes += 1
        if is_ok:
            correct += 1
        details.append({"id": it["id"], "q": it["q"], "ans": ans, "is_echo": is_echo, "correct": is_ok})
    n = max(1, len(qa_items))
    return {
        "num_cases": len(qa_items),
        "echo_rate_pct": round(100.0 * echoes / n, 1),
        "qa_correct_pct": round(100.0 * correct / n, 1),
        "details": details,
    }


@torch.inference_mode()
def generate_desta_self_distill_pool(
    model: Any,
    tok: Any,
    feat_dir: Path,
    guard: LeakageGuard,
    cache_path: Path,
    *,
    num_samples: int = 2400,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Offline DeSTA2.5 self-distillation: frozen Qwen4 generates its own target answers for train clips."""
    if cache_path.exists():
        items = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        print(f"[DeSTA2.5] Loaded cached self-distilled Spoken-QA pool: {len(items)} items", flush=True)
        return items

    print(f"[DeSTA2.5] Generating {num_samples} frozen-Qwen4 self-distilled Spoken-QA/Translation/Summary targets...", flush=True)
    rng = random.Random(20261221)
    cand_items: list[dict[str, Any]] = []
    for pat, cap in [("wenetspeech_s_shard_*.pt", 1400), ("ascend_train_shard_*.pt", 500), ("librispeech_en_shard_*.pt", 500)]:
        spaths = sorted(feat_dir.glob(pat))
        rng.shuffle(spaths)
        got = 0
        for sp in spaths:
            if got >= cap:
                break
            rows = torch.load(str(sp), map_location="cpu", weights_only=False)
            rng.shuffle(rows)
            for r in rows:
                if got >= cap:
                    break
                if r.get("is_silence", False):
                    continue
                txt = str(r.get("text", "")).strip()
                if len(txt) < 4 or len(txt) > 120:
                    continue
                if guard.is_leaked(txt, str(r.get("id", ""))):
                    continue
                cand_items.append(r)
                got += 1

    rng.shuffle(cand_items)
    cand_items = cand_items[:num_samples]
    model.eval()
    has_adapter = hasattr(model, "disable_adapter")
    ctx = model.disable_adapter() if has_adapter else torch.no_grad()

    distilled: list[dict[str, Any]] = []
    t0 = time.time()
    bsz = 16
    with ctx:
        for b0 in range(0, len(cand_items), bsz):
            chunk = cand_items[b0 : b0 + bsz]
            prompts: list[str] = []
            task_metas: list[tuple[str, str]] = []
            for it in chunk:
                src = str(it.get("source", ""))
                txt = str(it["text"]).strip()
                if "libri" in src or "fleurs_en" in src:
                    tname, sys_p = rng.choice([DESTA_TASK_PROMPTS[0], DESTA_TASK_PROMPTS[3]])
                else:
                    tname, sys_p = rng.choices(
                        [DESTA_TASK_PROMPTS[0], DESTA_TASK_PROMPTS[1], DESTA_TASK_PROMPTS[2]],
                        weights=[0.55, 0.25, 0.20],
                        k=1,
                    )[0]
                task_metas.append((tname, sys_p))
                prompts.append(f"{sys_p}<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

            tok.padding_side = "left"
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=56,
                do_sample=False,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
            tok.padding_side = "right"
            in_len = enc["input_ids"].shape[1]
            for bi, it in enumerate(chunk):
                reply = tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip()
                if len(reply) < 2 or len(reply) > 180:
                    continue
                tname, sys_p = task_metas[bi]
                distilled.append(
                    {
                        "id": f"desta_{it['id']}_{tname}",
                        "source": f"desta_{tname}",
                        "task": tname,
                        "sys_prompt": sys_p,
                        "user_text": it["text"],
                        "text": reply,
                        "is_silence": False,
                        "feat": it["feat"],
                    }
                )
            if (b0 + bsz) % 320 == 0 or (b0 + bsz) >= len(cand_items):
                print(f"  [DeSTA2.5] generated {len(distilled)}/{len(cand_items)} replies in {time.time()-t0:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(distilled, str(cache_path))
    return distilled


_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def _clean_cjk_spaces(text: str) -> str:
    """Strip FLEURS-style inter-character spaces between CJK chars while preserving English spaces."""
    return _CJK_SPACE_RE.sub("", str(text or "")).strip()


_VISION_SCREEN_SPECS: list[tuple[str, str, str, tuple[int, int, int]]] = [
    ("Safari", "Search Google Docs", "Recent tabs: Python 3.12, PyTorch Release Notes", (245, 248, 255)),
    ("Finder", "Downloads Folder", "2026_report.pdf  |  dataset_summary.json  |  demo_notes.md", (248, 248, 250)),
    ("Terminal", "Run Unit Tests", "pytest -q tests/  ->  94 passed in 3.12s", (24, 28, 36)),
    ("VS Code", "Edit train_cp2.py", "def compute_loss(logits, targets): return F.cross_entropy(...)", (30, 34, 42)),
    ("Apple Music", "Play Chill Lo-Fi", "Now Playing: Midnight Piano Session - 02:14 / 04:05", (252, 244, 246)),
    ("App Store", "Download Updates", "Featured Apps: Xcode, Notion, Raycast, Slack", (242, 248, 255)),
    ("Mail", "Compose New Email", "Inbox (3 unread): Weekly Sync, Design Review, Lab Notes", (250, 250, 252)),
    ("Notes", "Create Quick Note", "Shopping list: coffee beans, oat milk, green tea", (255, 252, 236)),
    ("Calendar", "Add Meeting Event", "Today 10:00 Design Review  |  15:30 Benchmark Check", (250, 246, 255)),
    ("Activity Monitor", "Inspect CPU Usage", "Memory Pressure: Green (18.4 GB / 32 GB Used)", (244, 250, 246)),
    ("Calculator", "Clear Result", "Display: 1,248.50   [AC] [+/-] [%] [/] [x] [-] [+] [=]", (40, 42, 48)),
    ("Docker Desktop", "Start Container", "Running: postgres-dev (healthy), redis-cache (healthy)", (238, 246, 255)),
]

_VISION_SPOKEN_QUESTIONS: list[tuple[str, str]] = [
    ("帮我看一下当前屏幕上打开的是什么软件？", "zh-CN-XiaoxiaoNeural"),
    ("画面中间的蓝色按钮上写着什么内容？", "zh-CN-YunxiNeural"),
    ("请用一句话告诉我屏幕窗口里显示的主要信息。", "zh-CN-XiaoyiNeural"),
    ("What application window is currently open on the screen?", "en-US-AriaNeural"),
    ("现在屏幕里正在显示什么东西，简单说一下。", "zh-CN-YunyangNeural"),
]


def _render_synthetic_screen_pil(app_name: str, btn_text: str, body_text: str, bg: tuple[int, int, int]) -> Any:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (640, 400), bg)
    dr = ImageDraw.Draw(im)
    fg = (235, 240, 248) if sum(bg) < 300 else (28, 32, 40)
    dr.rectangle([0, 0, 640, 44], fill=(52, 58, 70))
    dr.ellipse([14, 15, 28, 29], fill=(255, 95, 86))
    dr.ellipse([36, 15, 50, 29], fill=(255, 189, 46))
    dr.ellipse([58, 15, 72, 29], fill=(39, 201, 63))
    dr.text((260, 16), app_name, fill=(255, 255, 255))
    dr.rectangle([60, 80, 580, 340], outline=(140, 150, 165), width=2)
    dr.text((90, 110), f"Application: {app_name}", fill=fg)
    dr.text((90, 150), body_text, fill=fg)
    dr.rectangle([190, 220, 450, 285], fill=(32, 108, 244))
    dr.text((230, 246), btn_text, fill=(255, 255, 255))
    return im


@torch.inference_mode()
def build_or_load_vision_audio_qa_pool(
    model: Any,
    processor: Any,
    tok: Any,
    components_dir: str,
    cache_path: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, Any]]:
    """Build 60 DeSTA2.5 Vision+Audio Screen-QA items (frozen Qwen4 answers + AuT spoken questions)."""
    if cache_path.exists():
        items = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        print(f"[DeSTA-VA] Loaded cached Vision+Audio Screen-QA pool: {len(items)} items", flush=True)
        return items

    import edge_tts  # type: ignore
    import librosa

    print("[DeSTA-VA] Building 60 frozen-Qwen4 Vision+Audio Screen-QA pairs...", flush=True)
    aut = Qwen3OmniAuTFrontend(components_dir, device=device, dtype=dtype, enable_causal_agc=False)
    tmp_dir = cache_path.parent / "_tmp_va_qa"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    q_feats: list[tuple[str, torch.Tensor]] = []
    for qi, (qtxt, voice) in enumerate(_VISION_SPOKEN_QUESTIONS):
        mp3 = tmp_dir / f"vq_{qi}.mp3"
        try:
            asyncio.run(edge_tts.Communicate(text=qtxt, voice=voice).save(str(mp3)))
            pcm, _ = librosa.load(str(mp3), sr=16000, mono=True)
            mp3.unlink(missing_ok=True)
            feat = aut.encode_waveform_16k(pcm).detach().to(dtype=torch.bfloat16, device="cpu")
            q_feats.append((qtxt, feat))
        except Exception as e:
            print(f"  [DeSTA-VA WARN] synth failed for q={qi}: {e}", flush=True)
    del aut
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    model.eval()
    split = resolve_qwen4_split_lm(model)
    assert split is not None
    base_owner, _, _ = split
    has_adapter = hasattr(model, "disable_adapter")
    ctx = model.disable_adapter() if has_adapter else torch.no_grad()
    sys_va = "你是一个自然、简洁、反应敏捷的中文与英文多模态助手。请直接结合屏幕画面回答用户的语音问题，不要复读问题。"
    out_items: list[dict[str, Any]] = []
    with ctx:
        for si, (app_name, btn_txt, body_txt, bg) in enumerate(_VISION_SCREEN_SPECS):
            im = _render_synthetic_screen_pil(app_name, btn_txt, body_txt, bg)
            vi = processor.image_processor(images=im, return_tensors="pt")
            ve = torch.cat(
                base_owner.get_image_features(
                    pixel_values=vi["pixel_values"].to(device, dtype=dtype),
                    image_grid_thw=vi["image_grid_thw"].to(device),
                    return_dict=True,
                ).pooler_output,
                dim=0,
            ).detach().to(dtype=torch.bfloat16, device="cpu")
            for qi, (qtxt, qfeat) in enumerate(q_feats):
                messages = [
                    {"role": "system", "content": sys_va},
                    {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": qtxt}]},
                ]
                ptxt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n\n"
                enc = processor(text=[ptxt], images=[im], return_tensors="pt").to(device)
                gen = model.generate(**enc, max_new_tokens=64, do_sample=False)
                ans = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                if len(ans) < 2:
                    continue
                out_items.append(
                    {
                        "id": f"va_{si:02d}_{qi:02d}",
                        "app": app_name,
                        "sys_prompt": f"<|im_start|>system\n{sys_va}<|im_end|>\n",
                        "vit_embeds": ve,
                        "feat": qfeat,
                        "text": ans,
                    }
                )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_items, str(cache_path))
    print(f"[DeSTA-VA DONE] Built & cached {len(out_items)} Vision+Audio Screen-QA items -> {cache_path}", flush=True)
    return out_items


def qwen4_vision_audio_qa_loss(
    model: Any,
    tok: Any,
    proj: AuTToQwen4Projector,
    item: dict[str, Any],
    *,
    audio_pad_id: int,
    image_token_id: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Single-sample Vision + Audio -> Direct Visual Answer CE loss."""
    split = resolve_qwen4_split_lm(model)
    assert split is not None
    base_owner, lm, lm_head = split
    embed_fn = base_owner.get_input_embeddings()

    ve = item["vit_embeds"].to(device=device, dtype=dtype)
    feat = item["feat"].to(device=device, dtype=torch.float32)
    ae = proj(feat.unsqueeze(0), apply_energy_gate=True).squeeze(0).to(dtype=dtype)
    t_a = int(ae.shape[0])
    img_prefix = f"<|vision_start|>{'<|image_pad|>' * int(ve.shape[0])}<|vision_end|>\n"
    prompt = (
        f"{item['sys_prompt']}"
        f"<|im_start|>user\n{img_prefix}<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(f"{_clean_cjk_spaces(item['text'])}<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids_t = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    labs_t = torch.tensor([([-100] * len(p_ids)) + t_ids], dtype=torch.long, device=device)
    in_emb = embed_fn(ids_t).clone()
    img_mask = ids_t == int(image_token_id)
    if int(img_mask.sum().item()) == int(ve.shape[0]):
        in_emb[img_mask] = ve.to(dtype=in_emb.dtype)
    aud_mask = ids_t == int(audio_pad_id)
    in_emb[aud_mask] = ae.to(dtype=in_emb.dtype)
    L = int(ids_t.shape[1])
    pos_3d = torch.arange(L, device=device, dtype=torch.long).view(1, 1, L).expand(3, 1, L).contiguous()
    kw: dict[str, Any] = {"input_ids": None, "inputs_embeds": in_emb, "position_ids": pos_3d, "use_cache": False}
    if supports_kwarg(lm, "ple_input_ids"):
        kw["ple_input_ids"] = ids_t
    hs = lm(**kw).last_hidden_state
    vm = labs_t[:, 1:] != -100
    return F.cross_entropy(lm_head(hs[:, :-1, :][vm]).float(), labs_t[:, 1:][vm])


def qwen4_multitask_batch_loss(
    model: Any,
    tok: Any,
    proj: AuTToQwen4Projector,
    batch_items: list[dict[str, Any]],
    *,
    audio_pad_id: int,
    pad_token_id: int,
    device: torch.device,
    dtype: torch.dtype,
    gate_loss_weight: float = 0.25,
) -> tuple[torch.Tensor, float, float]:
    """Batched multi-task audio loss supporting both verbatim ASR prompts and DeSTA2.5 Spoken-QA prompts."""
    split = resolve_qwen4_split_lm(model)
    assert split is not None
    base_owner, lm, lm_head = split
    embed_fn = base_owner.get_input_embeddings()

    seq_ids_list: list[list[int]] = []
    seq_labels_list: list[list[int]] = []
    audio_embeds_flat: list[torch.Tensor] = []
    gate_losses: list[torch.Tensor] = []

    for it in batch_items:
        feat = it["feat"].to(device=device, dtype=torch.float32)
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
            gate_losses.append(F.binary_cross_entropy_with_logits(g_logits.topk(k).values, torch.ones(k, device=device)))

        ae = proj(feat.unsqueeze(0), apply_energy_gate=True).squeeze(0).to(dtype=dtype)
        t_a = int(ae.shape[0])
        audio_embeds_flat.append(ae)

        sys_p = it.get("sys_prompt") or random.choice(MULTI_ASR_PROMPTS)
        prompt = (
            f"{sys_p}"
            f"<|im_start|>user\n<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        clean_target = _clean_cjk_spaces(it["text"])
        t_ids = tok(f"{clean_target}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        seq_ids_list.append(p_ids + t_ids)
        seq_labels_list.append(([-100] * len(p_ids)) + t_ids)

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
    hs = lm(**lm_kwargs).last_hidden_state
    shift_hs = hs[:, :-1, :]
    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels != -100
    ce_loss = F.cross_entropy(lm_head(shift_hs[valid_mask]).float(), shift_labels[valid_mask])
    g_loss = torch.stack(gate_losses).mean()
    return ce_loss + gate_loss_weight * g_loss, float(ce_loss.item()), float(g_loss.item())


def main() -> int:
    ap = argparse.ArgumentParser(description="CP1 RSI Iter 2: DeSTA2.5 Multi-Task Spoken-QA + 160h+ ASR")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--train-vault", default="./data/train_speech_100h_plus")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--resume-dir", default="./checkpoints/cp1_aut_qwen4/best")
    ap.add_argument("--out-dir", default="./checkpoints/cp1_aut_qwen4_iter2")
    ap.add_argument("--desta-samples", type=int, default=2400)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-proj", type=float, default=3.0e-5)
    ap.add_argument("--lr-lora", type=float, default=8.0e-5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dev-max", type=int, default=60)
    args = ap.parse_args()

    t_start = time.time()
    vault_dir = Path(args.train_vault)
    feat_dir = vault_dir / "aut_feature_cache"
    dev_dir = vault_dir / "dev_heldout"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    guard = LeakageGuard(args.blacklist)

    ShardedSpeechPool.DOMAIN_WEIGHTS["wenetspeech_s_ext2"] = 0.23
    ShardedSpeechPool.DOMAIN_WEIGHTS["wenetspeech_s"] = 0.25
    ShardedSpeechPool.DOMAIN_WEIGHTS["ascend_train"] = 0.20
    ShardedSpeechPool.DOMAIN_WEIGHTS["cn_en_apps"] = 0.10
    ShardedSpeechPool.DOMAIN_WEIGHTS["acoustic_negatives"] = 0.08
    pool = ShardedSpeechPool(feat_dir, guard, seed=20261222)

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
    base_model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    if len(tok) > int(base_model.get_input_embeddings().num_embeddings):
        base_model.resize_token_embeddings(len(tok))
    base_model.requires_grad_(False)

    resume_d = Path(args.resume_dir)
    proj, _ = AuTToQwen4Projector.load_checkpoint(resume_d / "cp1_aut_qwen4_projector.pt", device=device, dtype=torch.float32)
    lora_d = resume_d / "cp1_switchable_audio_lora"
    if lora_d.is_dir():
        aud_model = PeftModel.from_pretrained(base_model, str(lora_d), is_trainable=True)
    else:
        safe_targets = _select_safe_lora_target_modules(
            base_model, ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]
        )
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=safe_targets, bias="none")
        aud_model = get_peft_model(base_model, lcfg)
        print(f"[CP1-ITER2] Initialized clean Audio-LoRA (r=16, alpha=32) on top of {resume_d.name}", flush=True)
    aud_model.print_trainable_parameters()

    qa_guard_path = vault_dir / "spoken_qa_echo_guard.pt"
    if not qa_guard_path.exists():
        aut_tmp = Qwen3OmniAuTFrontend(args.components_dir, device=device, dtype=dtype, enable_causal_agc=False)
        qa_guard_items = build_or_load_echo_guard_features(aut_tmp, qa_guard_path)
        del aut_tmp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        qa_guard_items = torch.load(str(qa_guard_path), map_location="cpu", weights_only=False)

    before_qa = evaluate_spoken_qa_echo_guard(aud_model, tok, proj, qa_guard_items, audio_pad_id=audio_pad_id, device=device, dtype=dtype)
    print(f"[CP1-ITER2 BEFORE] Spoken-QA Echo Guard: echo_rate={before_qa['echo_rate_pct']}% | qa_correct={before_qa['qa_correct_pct']}%", flush=True)

    desta_pool = generate_desta_self_distill_pool(
        aud_model, tok, feat_dir, guard, vault_dir / "desta_spoken_qa_cache.pt",
        num_samples=args.desta_samples, device=device,
    )
    vis_qa_path = vault_dir / "desta_vision_audio_qa_cache.pt"
    vis_qa_pool = build_or_load_vision_audio_qa_pool(
        aud_model, processor, tok, args.components_dir, vis_qa_path, device=device, dtype=dtype
    )
    rng = random.Random(20261223)

    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_params = [p for p in aud_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": list(proj.parameters()), "lr": args.lr_proj},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=0.01,
    )
    warmup = max(25, args.steps // 15)
    best_score = 999.0
    history: list[dict[str, Any]] = [{"step": 0, "before_qa": before_qa}]

    aud_model.train()
    proj.train()
    for step in range(1, args.steps + 1):
        sc = (step / float(warmup)) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        opt.param_groups[0]["lr"] = args.lr_proj * sc
        opt.param_groups[1]["lr"] = args.lr_lora * sc
        opt.zero_grad(set_to_none=True)

        n_total = args.micro_batch * args.grad_accum
        n_desta = int(round(n_total * 0.38)) if desta_pool else 0
        items = pool.sample_batch(n_total - n_desta) + [rng.choice(desta_pool) for _ in range(n_desta)]
        items.sort(key=lambda x: int(x["feat"].shape[0]))
        batches = [items[i : i + args.micro_batch] for i in range(0, n_total, args.micro_batch)]
        rng.shuffle(batches)

        acc_ce = 0.0
        acc_g = 0.0
        for batch in batches:
            loss, ce_v, g_v = qwen4_multitask_batch_loss(
                aud_model, tok, proj, batch,
                audio_pad_id=audio_pad_id, pad_token_id=pad_token_id,
                device=device, dtype=dtype,
            )
            (loss / args.grad_accum).backward()
            acc_ce += ce_v / args.grad_accum
            acc_g += g_v / args.grad_accum

        if vis_qa_pool and step % 3 == 0:
            v_item = rng.choice(vis_qa_pool)
            v_loss = qwen4_vision_audio_qa_loss(
                aud_model, tok, proj, v_item,
                audio_pad_id=audio_pad_id,
                image_token_id=int(getattr(processor, "image_token_id", 151655)),
                device=device,
                dtype=dtype,
            )
            (0.45 * v_loss).backward()

        if step % 5 == 0:
            sp, uq, aa = rng.choice(TEXT_IDENTITY_ANCHORS)
            p_txt = f"<|im_start|>system\n{sp}<|im_end|>\n<|im_start|>user\n{uq}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            p_i = tok(p_txt, add_special_tokens=False)["input_ids"]
            t_i = tok(f"{aa}<|im_end|>\n", add_special_tokens=False)["input_ids"]
            ids_t = torch.tensor([p_i + t_i], dtype=torch.long, device=device)
            labs_t = torch.tensor([([-100] * len(p_i)) + t_i], dtype=torch.long, device=device)
            split_a = resolve_qwen4_split_lm(aud_model)
            assert split_a is not None
            bo_a, lm_a, lmh_a = split_a
            kw_a: dict[str, Any] = {"input_ids": None, "inputs_embeds": bo_a.get_input_embeddings()(ids_t), "use_cache": False}
            if supports_kwarg(lm_a, "ple_input_ids"):
                kw_a["ple_input_ids"] = ids_t
            hs_a = lm_a(**kw_a).last_hidden_state
            vm_a = labs_t[:, 1:] != -100
            (0.25 * F.cross_entropy(lmh_a(hs_a[:, :-1, :][vm_a]).float(), labs_t[:, 1:][vm_a])).backward()

        torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + lora_params, 1.0)
        opt.step()

        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"  [Iter2 step {step:4d}/{args.steps}] ce={acc_ce:.4f} gate={acc_g:.4f} lr={opt.param_groups[1]['lr']:.2e} | {time.time()-t_start:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            if hasattr(base_model, "gradient_checkpointing_disable"):
                base_model.gradient_checkpointing_disable()
            dev_res = evaluate_dev_sets(aud_model, tok, proj, dev_dir, audio_pad_id=audio_pad_id, device=device, dtype=dtype, max_per_dev=args.dev_max)
            qa_res = evaluate_spoken_qa_echo_guard(aud_model, tok, proj, qa_guard_items, audio_pad_id=audio_pad_id, device=device, dtype=dtype)
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            aud_model.train()
            proj.train()

            wn = dev_res.get("dev_wenet", {}).get("error_rate_pct", 99.0)
            ac = dev_res.get("dev_ascend", {}).get("error_rate_pct", 99.0)
            lb = dev_res.get("dev_libri", {}).get("error_rate_pct", 99.0)
            qa_err = 100.0 - float(qa_res["qa_correct_pct"])
            composite = 0.45 * wn + 0.25 * ac + 0.15 * lb + 0.15 * qa_err
            print(
                f"  [Iter2 DEV @ step {step}] wenet_CER={wn:.2f}% | ascend_MER={ac:.2f}% | libri_WER={lb:.2f}% "
                f"| echo={qa_res['echo_rate_pct']}% | qa_ok={qa_res['qa_correct_pct']}% | comp={composite:.2f}%",
                flush=True,
            )
            meta = {
                "stage": "CP1_Iter2_DeSTA_MultiTask",
                "step": step,
                "composite": round(composite, 2),
                "dev": dev_res,
                "spoken_qa_guard": qa_res,
                "verified_eval_overlap": 0,
            }
            history.append(meta)
            _save_cp1_checkpoint(out_dir, f"iter2_step_{step:04d}", proj, aud_model, meta)
            if composite < best_score:
                best_score = composite
                _save_cp1_checkpoint(out_dir, "best", proj, aud_model, meta)

    (out_dir / "iter2_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CP1-ITER2 COMPLETE] best_composite={best_score:.2f}% | elapsed={time.time()-t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
