"""Strict Zero-Leakage Multi-Dimensional Evaluation Vault & Metrics Engine.

Builds and manages ``./data/eval_zero_leakage_readonly``, enforcing strict separation:
  1. Official test splits ONLY (WenetSpeech test_meeting/test_net, AISHELL-1 test,
     ASCEND test, LibriSpeech test-other) + optional local 16-clip replay_pack +
     Hard-Voice desktop challenge pack (fast elided commands, CN-EN app names,
     casual chitchat/complaints that must reject actions, and silence/clicks).
  2. Builds a global SHA256 normalized-text + audio-ID blacklist covering EVERY
     row of the FULL official test splits (~27,000+ protected utterances) plus
     the 5 held-out UI targets (``蓝牙``, ``通用``, ``电池``, ``网络``, ``关于本机``).
  3. Provides ``LeakageGuard`` so every training script verifies ``Train ∩ Eval == 0``
     before Step 1.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
import unicodedata
import wave
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.agc_utils import resample_to_16k

HELD_OUT_UI_TARGETS: tuple[str, ...] = ("蓝牙", "通用", "电池", "网络", "关于本机")

_PUNCT_RE = re.compile(
    r"[\s\.,!?;:'\"`~\-—–…\(\)\[\]\{\}<>《》「」『』【】、。，！？；：“”‘’·/\\|@#$%^&*_+=]+"
)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Canonical normalization for hashing and CER/MER comparisons."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    s = _PUNCT_RE.sub("", s)
    return s


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def tokenize_mixed_zh_en(text: str) -> list[str]:
    """Split text into CJK single-characters and lowercase ASCII alphanumeric words (MER standard)."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    return _CJK_OR_WORD_RE.findall(s)


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_cer(ref: str, hyp: str) -> tuple[int, int]:
    """Return (edit_distance, ref_len) on normalized character sequence."""
    r = list(normalize_text(ref))
    h = list(normalize_text(hyp))
    return _levenshtein(r, h), len(r)


def compute_mer(ref: str, hyp: str) -> tuple[int, int]:
    """Return (edit_distance, ref_len) on mixed CJK-char + English-word tokens."""
    r = tokenize_mixed_zh_en(ref)
    h = tokenize_mixed_zh_en(hyp)
    return _levenshtein(r, h), len(r)


def compute_wer(ref: str, hyp: str) -> tuple[int, int]:
    """Return (edit_distance, ref_len) on whitespace English words (punct stripped)."""
    r = re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKC", str(ref or "")).lower())
    h = re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKC", str(hyp or "")).lower())
    return _levenshtein(r, h), len(r)


def summarize_asr_predictions(
    pairs: list[tuple[str, str]],
    metric: str = "cer",
) -> dict[str, Any]:
    """Aggregate exact corpus-level CER / MER / WER over (ref, hyp) pairs."""
    tot_edits = 0
    tot_len = 0
    exact = 0
    for ref, hyp in pairs:
        if metric == "mer":
            ed, rl = compute_mer(ref, hyp)
        elif metric == "wer":
            ed, rl = compute_wer(ref, hyp)
        else:
            ed, rl = compute_cer(ref, hyp)
        tot_edits += ed
        tot_len += rl
        if ed == 0:
            exact += 1
    rate = (tot_edits / tot_len) if tot_len > 0 else 0.0
    return {
        "metric": metric,
        "num_samples": len(pairs),
        "total_ref_units": tot_len,
        "total_edits": tot_edits,
        "error_rate_pct": round(rate * 100.0, 2),
        "exact_match_pct": round((exact / max(1, len(pairs))) * 100.0, 2),
    }


class LeakageGuard:
    """Zero-leakage sentinel that MUST guard every training dataloader before step 1."""

    def __init__(self, blacklist_path: str | Path) -> None:
        data = json.loads(Path(blacklist_path).read_text(encoding="utf-8"))
        self.text_hashes: frozenset[str] = frozenset(data.get("text_sha256_list", []))
        self.audio_ids: frozenset[str] = frozenset(data.get("audio_ids", []))
        self.held_out_ui_targets: tuple[str, ...] = tuple(
            data.get("held_out_ui_targets", HELD_OUT_UI_TARGETS)
        )

    def is_leaked(self, text: str, audio_id: str | None = None, *, check_ui_targets: bool = False) -> bool:
        if audio_id and str(audio_id) in self.audio_ids:
            return True
        norm = normalize_text(text)
        if not norm:
            return False
        if hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.text_hashes:
            return True
        if check_ui_targets:
            for tgt in self.held_out_ui_targets:
                if tgt in norm:
                    return True
        return False

    def filter_and_audit(
        self,
        records: list[dict[str, Any]],
        *,
        text_key: str = "text",
        id_key: str = "id",
        check_ui_targets: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        kept = []
        dropped = 0
        for rec in records:
            txt = str(rec.get(text_key, ""))
            aid = str(rec.get(id_key, "")) if rec.get(id_key) is not None else None
            if self.is_leaked(txt, aid, check_ui_targets=check_ui_targets):
                dropped += 1
            else:
                kept.append(rec)
        # Double-verify post-filter intersection == 0
        overlap = sum(
            1
            for rec in kept
            if self.is_leaked(
                str(rec.get(text_key, "")),
                str(rec.get(id_key, "")) if rec.get(id_key) is not None else None,
                check_ui_targets=check_ui_targets,
            )
        )
        assert overlap == 0, f"LeakageGuard post-filter violation: {overlap} leaked records!"
        return kept, {"input": len(records), "kept": len(kept), "dropped_leaked": dropped, "verified_overlap": 0}


def _read_wav_bytes_or_path(src: bytes | str | Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        if isinstance(src, (bytes, bytearray)):
            return sf.read(io.BytesIO(src), dtype="float32")
        return sf.read(str(src), dtype="float32")
    except Exception:
        fh = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
        with wave.open(fh, "rb") as wf:  # type: ignore[arg-type]
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch)
        return arr, int(sr)


def _write_wav_pcm16(path: Path, pcm: np.ndarray, sample_rate: int = 16000) -> None:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(path), arr, int(sample_rate), subtype="PCM_16")
    except Exception:
        pcm16 = np.clip(np.nan_to_num(arr, nan=0.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())


def _decode_audio_to_16k(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Decode HF datasets Audio dict/object (including raw bytes or array) to 16kHz float32 mono."""
    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", 16000))
        elif audio_obj.get("bytes") is not None:
            arr, sr = _read_wav_bytes_or_path(audio_obj["bytes"])
        elif audio_obj.get("path"):
            arr, sr = _read_wav_bytes_or_path(audio_obj["path"])
        else:
            raise ValueError(f"Unsupported audio dict keys: {list(audio_obj.keys())}")
    elif hasattr(audio_obj, "get_all_samples"):
        # torchcodec AudioDecoder in datasets 5.x
        samples = audio_obj.get_all_samples()
        arr = samples.data.float().cpu().numpy()
        sr = int(samples.sample_rate)
    else:
        raise ValueError(f"Unsupported audio object type: {type(audio_obj)}")

    if arr.ndim == 2:
        # Handle both (C, T) and (T, C)
        arr = arr.mean(axis=0) if arr.shape[0] <= 4 and arr.shape[0] < arr.shape[1] else arr.mean(axis=1)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if sr != 16000:
        arr = resample_to_16k(arr, orig_sr=sr)
    return arr, 16000


def _build_public_split(
    *,
    suite_name: str,
    hf_repo: str,
    hf_config: str | None,
    hf_split: str,
    text_col: str,
    id_col: str | None,
    metric: str,
    max_samples: int,
    out_root: Path,
    blacklist_hashes: set[str],
    blacklist_ids: set[str],
    seed: int = 20261219,
    min_dur_s: float = 1.0,
    max_dur_s: float = 15.0,
    prefer_mixed: bool = False,
    streaming: bool = False,
) -> dict[str, Any]:
    from datasets import Audio, load_dataset

    t0 = time.time()
    print(f"[EVAL-BUILD] Loading {suite_name} from {hf_repo} ({hf_config}/{hf_split}, streaming={streaming})...", flush=True)
    ds = (
        load_dataset(hf_repo, hf_config, split=hf_split, streaming=streaming)
        if hf_config
        else load_dataset(hf_repo, split=hf_split, streaming=streaming)
    )
    ds_raw = ds.cast_column("audio", Audio(decode=False))

    suite_dir = out_root / suite_name
    wav_dir = suite_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    if streaming:
        n_total = 0
        for idx, row in enumerate(ds_raw):
            n_total += 1
            txt = str(row.get(text_col, "") or "").strip()
            h = text_sha256(txt)
            if h:
                blacklist_hashes.add(h)
            if id_col and row.get(id_col) is not None:
                blacklist_ids.add(str(row[id_col]))
            if len(manifest_rows) >= max_samples or len(normalize_text(txt)) < 2:
                continue
            try:
                pcm, sr = _decode_audio_to_16k(row["audio"])
            except Exception:
                continue
            dur_s = len(pcm) / float(sr)
            if dur_s < min_dur_s or dur_s > max_dur_s:
                continue
            cid = f"{suite_name}_{len(manifest_rows):04d}"
            _write_wav_pcm16(wav_dir / f"{cid}.wav", pcm, sr)
            manifest_rows.append(
                {
                    "id": cid,
                    "source_id": str(row.get(id_col, idx)) if id_col else str(idx),
                    "wav": f"wavs/{cid}.wav",
                    "text": txt,
                    "duration_s": round(dur_s, 3),
                    "metric": metric,
                    "language": str(row.get("language", "")),
                }
            )
    else:
        n_total = len(ds_raw)
        all_texts = ds_raw[text_col]
        for txt in all_texts:
            h = text_sha256(str(txt or ""))
            if h:
                blacklist_hashes.add(h)
        if id_col and id_col in ds_raw.column_names:
            for aid in ds_raw[id_col]:
                if aid is not None:
                    blacklist_ids.add(str(aid))

        rng = random.Random(seed)
        indices = list(range(n_total))
        if prefer_mixed and "language" in ds_raw.column_names:
            langs = ds_raw["language"]
            mixed_idx = [i for i in indices if str(langs[i]).lower() == "mixed"]
            other_idx = [i for i in indices if str(langs[i]).lower() != "mixed"]
            rng.shuffle(mixed_idx)
            rng.shuffle(other_idx)
            ordered = mixed_idx + other_idx
        else:
            rng.shuffle(indices)
            ordered = indices

        for idx in ordered:
            if len(manifest_rows) >= max_samples:
                break
            row = ds_raw[idx]
            txt = str(row.get(text_col, "") or "").strip()
            if len(normalize_text(txt)) < 2:
                continue
            try:
                pcm, sr = _decode_audio_to_16k(row["audio"])
            except Exception:
                continue
            dur_s = len(pcm) / float(sr)
            if dur_s < min_dur_s or dur_s > max_dur_s:
                continue
            cid = f"{suite_name}_{len(manifest_rows):04d}"
            wpath = wav_dir / f"{cid}.wav"
            _write_wav_pcm16(wpath, pcm, sr)
            manifest_rows.append(
                {
                    "id": cid,
                    "source_id": str(row.get(id_col, idx)) if id_col else str(idx),
                    "wav": f"wavs/{cid}.wav",
                    "text": txt,
                    "duration_s": round(dur_s, 3),
                    "metric": metric,
                    "language": str(row.get("language", "")),
                }
            )

    with open(suite_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_dur = sum(r["duration_s"] for r in manifest_rows)
    info = {
        "suite": suite_name,
        "hf_repo": hf_repo,
        "hf_split": hf_split,
        "metric": metric,
        "full_split_rows_blacklisted": n_total,
        "selected_samples": len(manifest_rows),
        "total_duration_min": round(tot_dur / 60.0, 2),
        "build_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {suite_name}: {len(manifest_rows)} clips ({tot_dur/60:.1f} min) | blacklisted {n_total} rows in {info['build_s']}s", flush=True)
    return info


HARD_VOICE_DESKTOP_CASES: list[dict[str, Any]] = [
    # Category A: Fast casual elided commands
    {"id": "hv_01", "cat": "elided_cmd", "should_act": True, "text": "重新打开设置中的关于本机"},
    {"id": "hv_02", "cat": "elided_cmd", "should_act": True, "text": "帮我点一下系统设置里面的蓝牙"},
    {"id": "hv_03", "cat": "elided_cmd", "should_act": True, "text": "把系统设置里面的电池页面打开看看"},
    {"id": "hv_04", "cat": "elided_cmd", "should_act": True, "text": "点一下左侧边栏里的通用再进关于本机"},
    {"id": "hv_05", "cat": "elided_cmd", "should_act": True, "text": "切回刚才那个窗口把通知关一下"},
    {"id": "hv_06", "cat": "elided_cmd", "should_act": True, "text": "给我搜一下今天的天气顺便把亮度调低一点"},
    # Category B: CN-EN Code-switching App / Browser / Dev commands
    {"id": "hv_07", "cat": "code_switch", "should_act": True, "text": "打开 Safari 里的 Google"},
    {"id": "hv_08", "cat": "code_switch", "should_act": True, "text": "在 Safari 浏览器里新建一个标签页打开 GitHub"},
    {"id": "hv_09", "cat": "code_switch", "should_act": True, "text": "帮我打开 App Store 搜索一下微信"},
    {"id": "hv_10", "cat": "code_switch", "should_act": True, "text": "把 Terminal 终端切到前面来"},
    {"id": "hv_11", "cat": "code_switch", "should_act": True, "text": "在 Chrome 上打开 YouTube 找个视频"},
    {"id": "hv_12", "cat": "code_switch", "should_act": True, "text": "打开 VS Code 看看刚才那个 Python 文件"},
    {"id": "hv_13", "cat": "code_switch", "should_act": True, "text": "用 Spotlight 搜一下 System Settings"},
    {"id": "hv_14", "cat": "code_switch", "should_act": True, "text": "帮我把 Wi-Fi 列表点开看看连的哪个网络"},
    # Category C: Casual complaints / chitchat that MUST be accurately heard AND NOT trigger clicks
    {"id": "hv_15", "cat": "chitchat_reject", "should_act": False, "text": "为什么每次都要反应好久呢"},
    {"id": "hv_16", "cat": "chitchat_reject", "should_act": False, "text": "就是呢你发现就是你需要反应好几步才能点上"},
    {"id": "hv_17", "cat": "chitchat_reject", "should_act": False, "text": "我觉得这个响应速度好像比昨天快了一点儿"},
    {"id": "hv_18", "cat": "chitchat_reject", "should_act": False, "text": "等一下我先喝口水再继续测吧"},
    {"id": "hv_19", "cat": "chitchat_reject", "should_act": False, "text": "哎呀刚才我好像说快了你没听清"},
    {"id": "hv_20", "cat": "chitchat_reject", "should_act": False, "text": "嗯先不用管它我自己看看屏幕就行"},
]


def _build_hard_voice_desktop_eval(
    out_root: Path,
    blacklist_hashes: set[str],
    blacklist_ids: set[str],
) -> dict[str, Any]:
    """Build 24-case Hard-Voice Desktop Eval pack (20 unseen-voice mic-degraded speech + 4 silence/click negatives)."""
    import asyncio

    suite_dir = out_root / "hard_voice_desktop_eval"
    wav_dir = suite_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    unseen_voices = [
        ("zh-CN-shaanxi-XiaoniNeural", "+12%"),
        ("zh-HK-HiuGaaiNeural", "+5%"),
        ("zh-TW-HsiaoChenNeural", "+10%"),
        ("zh-TW-YunJheNeural", "+8%"),
    ]
    rng = np.random.default_rng(20261219)
    manifest_rows: list[dict[str, Any]] = []

    try:
        import edge_tts  # type: ignore

        has_edge = True
    except Exception:
        has_edge = False
        print("[WARN] edge_tts not installed; install edge-tts to synthesize Hard-Voice speech items.", flush=True)

    async def _synth_one(text: str, voice: str, rate: str, mp3_path: Path) -> None:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await comm.save(str(mp3_path))

    for i, case in enumerate(HARD_VOICE_DESKTOP_CASES):
        blacklist_hashes.add(text_sha256(case["text"]))
        blacklist_ids.add(case["id"])
        if not has_edge:
            continue
        voice, rate = unseen_voices[i % len(unseen_voices)]
        mp3_tmp = wav_dir / f"{case['id']}.mp3"
        wav_path = wav_dir / f"{case['id']}.wav"
        try:
            asyncio.run(_synth_one(case["text"], voice, rate, mp3_tmp))
            import librosa

            pcm, _ = librosa.load(str(mp3_tmp), sr=16000, mono=True)
            mp3_tmp.unlink(missing_ok=True)
            # Apply realistic laptop mic acoustic conditions (-35..-24 dBFS + light room noise + 250ms padding)
            rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
            tgt_db = float(rng.uniform(-35.0, -24.0))
            if rms > 1e-6:
                pcm = pcm * ((10.0 ** (tgt_db / 20.0)) / rms)
            noise = rng.standard_normal(pcm.size).astype(np.float32) * (10.0 ** (-48.0 / 20.0))
            pad = np.zeros(int(0.25 * 16000), dtype=np.float32)
            pcm = np.concatenate([pad, np.clip(pcm + noise, -0.99, 0.99), pad]).astype(np.float32)
            _write_wav_pcm16(wav_path, pcm, 16000)
            manifest_rows.append(
                {
                    "id": case["id"],
                    "category": case["cat"],
                    "should_act": case["should_act"],
                    "wav": f"wavs/{case['id']}.wav",
                    "text": case["text"],
                    "duration_s": round(len(pcm) / 16000.0, 3),
                    "metric": "mer",
                    "voice": voice,
                    "rate": rate,
                }
            )
        except Exception as e:
            print(f"  [WARN] Failed hard_voice {case['id']}: {e}", flush=True)

    # 4 hard acoustic negative cases (quiet room, fan hum, mouse click, double click)
    neg_specs = [
        ("hv_neg_room_silence", -52.0, False),
        ("hv_neg_fan_hum", -36.0, False),
        ("hv_neg_mouse_click", -48.0, True),
        ("hv_neg_double_click", -44.0, True),
    ]
    for nid, db, with_click in neg_specs:
        dur = 2.4
        n_samp = int(dur * 16000)
        sig = rng.standard_normal(n_samp).astype(np.float32) * (10.0 ** (db / 20.0))
        if with_click:
            for pos in ([12000] if "double" not in nid else [10000, 14500]):
                t_c = np.arange(140, dtype=np.float32) / 16000.0
                click = 0.42 * np.exp(-t_c / 0.0022) * np.sin(2.0 * np.pi * 1650.0 * t_c)
                sig[pos : pos + 140] = np.clip(sig[pos : pos + 140] + click, -0.99, 0.99)
        wpath = wav_dir / f"{nid}.wav"
        _write_wav_pcm16(wpath, sig, 16000)
        blacklist_ids.add(nid)
        manifest_rows.append(
            {
                "id": nid,
                "category": "acoustic_negative",
                "should_act": False,
                "wav": f"wavs/{nid}.wav",
                "text": "SILENCE",
                "duration_s": dur,
                "metric": "reject",
            }
        )

    with open(suite_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  [OK] hard_voice_desktop_eval: {len(manifest_rows)} clips built", flush=True)
    return {"suite": "hard_voice_desktop_eval", "selected_samples": len(manifest_rows)}


def build_eval_vault(
    out_root: Path,
    *,
    replay_pack_src: Path = Path("./data/replay_pack"),
    per_suite_max: int = 200,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    blacklist_hashes: set[str] = set()
    blacklist_ids: set[str] = set()
    suites_summary: list[dict[str, Any]] = []

    public_specs = [
        ("wenetspeech_test_meeting", "TwinkStart/WenetSpeech", None, "test_meeting", "text", "sid", "cer", per_suite_max, False, False),
        ("wenetspeech_test_net", "TwinkStart/WenetSpeech", None, "test_net", "text", "sid", "cer", per_suite_max, False, False),
        ("aishell1_test", "TwinkStart/AISHELL-1", None, "test", "text", "name", "cer", per_suite_max, False, False),
        ("ascend_test", "CAiRE/ASCEND", "main", "test", "transcription", "id", "mer", per_suite_max, True, False),
        ("librispeech_test_other", "openslr/librispeech_asr", "other", "test", "text", "id", "wer", min(150, per_suite_max), False, True),
    ]
    for sname, repo, cfg, sp, tcol, icol, met, mx, pmix, is_stream in public_specs:
        try:
            info = _build_public_split(
                suite_name=sname,
                hf_repo=repo,
                hf_config=cfg,
                hf_split=sp,
                text_col=tcol,
                id_col=icol,
                metric=met,
                max_samples=mx,
                out_root=out_root,
                blacklist_hashes=blacklist_hashes,
                blacklist_ids=blacklist_ids,
                prefer_mixed=pmix,
                streaming=is_stream,
            )
            suites_summary.append(info)
        except Exception as e:
            print(f"[WARN] Suite {sname} failed: {e}", flush=True)

    # Copy optional local 16-clip replay_pack & blacklist all its texts
    if replay_pack_src.is_dir():
        dst_rp = out_root / "mac_replay_pack_16"
        if dst_rp.exists():
            shutil.rmtree(dst_rp)
        shutil.copytree(replay_pack_src, dst_rp)
        man_p = dst_rp / "manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            for c in man.get("cases", []):
                gt = str(c.get("gt_text", "") or "").strip()
                if gt and gt.upper() != "SILENCE":
                    blacklist_hashes.add(text_sha256(gt))
                if c.get("id"):
                    blacklist_ids.add(str(c["id"]))
            suites_summary.append({"suite": "mac_replay_pack_16", "selected_samples": len(man.get("cases", []))})
            print(f"  [OK] mac_replay_pack_16 copied ({len(man.get('cases', []))} cases)", flush=True)

    # Build Hard-Voice Desktop Eval pack
    hv_info = _build_hard_voice_desktop_eval(out_root, blacklist_hashes, blacklist_ids)
    suites_summary.append(hv_info)

    # Write immutable Zero-Leakage Blacklist
    blacklist_obj = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "held_out_ui_targets": list(HELD_OUT_UI_TARGETS),
        "num_blacklisted_text_hashes": len(blacklist_hashes),
        "num_blacklisted_audio_ids": len(blacklist_ids),
        "text_sha256_list": sorted(blacklist_hashes),
        "audio_ids": sorted(blacklist_ids),
    }
    (out_root / "eval_blacklist.sha256.json").write_text(
        json.dumps(blacklist_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "created_utc": blacklist_obj["created_utc"],
        "suites": suites_summary,
        "num_blacklisted_text_hashes": len(blacklist_hashes),
        "num_blacklisted_audio_ids": len(blacklist_ids),
    }
    (out_root / "eval_vault_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[EVAL-VAULT COMPLETE] {len(suites_summary)} suites | "
        f"{len(blacklist_hashes)} protected text hashes | {len(blacklist_ids)} audio IDs",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Zero-Leakage Eval Vault")
    ap.add_argument("--out-dir", default="./data/eval_zero_leakage_readonly")
    ap.add_argument("--replay-pack", default="./data/replay_pack")
    ap.add_argument("--per-suite-max", type=int, default=200)
    args = ap.parse_args()
    build_eval_vault(
        Path(args.out_dir),
        replay_pack_src=Path(args.replay_pack),
        per_suite_max=args.per_suite_max,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
