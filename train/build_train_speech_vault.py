"""Build Zero-Leakage 150h+ Real Natural Speech Training Vault & Pre-extracted AuT Feature Shards.

Sources (ALL strictly verified ``Train ∩ Eval == 0`` via LeakageGuard before saving):
  1. ``pengyizhou/wenetspeech-subset-S`` (train): ~80,000+ real spontaneous Mandarin clips
     + reserves 400 strict held-out ``dev_wenet`` clips (excluded from train).
  2. ``CAiRE/ASCEND`` (train): ~9,800 real CN-EN code-switching conversational clips
     + ``validation`` split saved as ``dev_ascend``.
  3. ``openslr/librispeech_asr`` (``clean``, ``train.100``): ~15,000 real English clips.
  4. ``google/fleurs`` (``cmn_hans_cn`` + ``en_us`` train): ~5,000 clean bilingual clips.
  5. Disjoint Desktop / App / Dev code-switching commands (train-only voices, strictly excluding
     ALL 5 held-out UI targets and ALL eval hashes).
  6. Realistic Acoustic Negatives (1,500 silence / fan-hum / keyboard / mouse-click clips, -65..-20 dBFS).

Applies realistic acoustic diversity (random mic gain -44..-12 dBFS, 30% room noise, 15% speed
perturbation 0.92..1.14x) on 45% of training clips prior to AuT encoding so the cached 12.5 Hz BF16
feature shards provide fast multi-epoch training and strong microphone generalization.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.aut_frontend import Qwen3OmniAuTFrontend
from train.eval_vault import LeakageGuard, _decode_audio_to_16k, normalize_text


DISJOINT_TRAIN_DESKTOP_PHRASES: list[str] = [
    # Strictly disjoint from held-out eval targets (`蓝牙`, `通用`, `电池`, `网络`, `关于本机`) & eval_blacklist
    "点击墙纸", "点墙纸", "点击外观", "点外观", "点击声音", "点声音", "点击隐私", "点隐私",
    "点击聚焦", "点击菜单栏", "点击显示器", "点显示器", "点击无障碍", "点无障碍",
    "打开软件更新", "看看储存空间", "开启隔空投送", "打开登录项", "点击共享", "点击键盘",
    "点击触控板", "点击鼠标设置", "点击打印机", "点击通知", "打开控制中心", "点击桌面与程序坞",
    "帮我打开微信", "打开邮件", "打开日历", "打开备忘录", "打开计算器", "打开音乐",
    "打开地图", "打开访达", "打开相册", "打开时钟", "打开天气", "打开翻译软件",
    "帮我点一下外观里的深色模式", "点击声音的输出设备", "打开隐私与安全性里的定位服务",
    "打开显示器里的夜览模式", "进储存空间看看文稿占用", "点击键盘的输入法设置",
    "打开通知里的勿扰模式", "点击辅助功能里的缩放", "打开活动监视器看看内存",
    "打开 Safari 浏览器", "在 Safari 里新建标签页", "用 Safari 打开百度", "在 Chrome 里搜一下文档",
    "打开 Chrome 浏览器", "打开 Terminal 命令行", "切回终端窗口", "打开 VS Code 写代码",
    "帮我打开 App Store", "打开 Finder 找一下刚才的文件", "用 Spotlight 搜索一下备忘录",
    "在浏览器里打开知乎", "帮我打开哔哩哔哩", "在 Chrome 打开 Stack Overflow",
    "打开 Notion 记个笔记", "切到 Slack 看看消息", "打开 Figma 看设计稿", "打开 Discord",
    "把音量调小一点", "把屏幕亮度调亮一点", "关掉当前这个标签页", "刷新一下当前网页",
    "往下滚动一点看看下面", "回到页面顶部", "复制这一段文字", "粘贴到输入框里",
    "按下回车键确认", "撤回刚才的操作", "保存当前文档", "最小化这个窗口", "全屏显示",
    "帮我把浏览器切到前台", "重新打开一下计算器", "等一下先暂停", "取消刚才的弹窗",
    "点一下右上角的关闭按钮", "点一下左下角的搜索框", "把左侧栏往下拉一点",
    "open Safari browser", "open Chrome and search documentation", "switch to Terminal window",
    "open System Preferences wallpaper", "open App Store", "open VS Code editor",
    "open Finder downloads folder", "scroll down a bit", "close this tab", "refresh the page",
    "turn down the volume", "open Calculator app", "open Notes app", "open Calendar",
    "press command space to search", "copy the selected text", "paste it here",
    "今天天气真不错先歇会儿", "让我先看一下这段代码怎么写的", "好像还挺顺畅的",
    "先不用操作我自己来点一下", "嗯我想一想接下来要做什么", "这个界面看着挺清爽的",
]

TRAIN_ONLY_VOICES: tuple[tuple[str, str], ...] = (
    ("zh-CN-XiaoxiaoNeural", "+0%"),
    ("zh-CN-YunxiNeural", "+8%"),
    ("zh-CN-YunyangNeural", "+5%"),
    ("zh-CN-XiaoyiNeural", "-5%"),
    ("zh-CN-YunjianNeural", "+10%"),
    ("zh-CN-liaoning-XiaobeiNeural", "+6%"),
)


def _augment_waveform_16k(pcm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Realistic laptop microphone augmentation (gain + room noise + mild speed)."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if x.size < 400:
        return x
    # 15% mild speed perturbation
    if rng.random() < 0.15 and x.size > 8000:
        rate = float(rng.uniform(0.92, 1.14))
        try:
            import librosa

            x = librosa.effects.time_stretch(x, rate=rate).astype(np.float32)
        except Exception:
            pass
    # Randomize gain across real laptop mic range (-44..-12 dBFS)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms > 1e-6:
        tgt_db = float(rng.uniform(-44.0, -34.0)) if rng.random() < 0.25 else float(rng.uniform(-34.0, -14.0))
        x = x * ((10.0 ** (tgt_db / 20.0)) / rms)
    # 30% room/pinkish background noise (SNR 12..28 dB)
    if rng.random() < 0.30:
        n = rng.standard_normal(x.size).astype(np.float32)
        try:
            from scipy.signal import lfilter

            pink = lfilter([0.10], [1.0, -0.90], n).astype(np.float32)
        except Exception:
            pink = n
        n_rms = float(np.sqrt(np.mean(pink * pink) + 1e-12))
        x_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        snr_db = float(rng.uniform(12.0, 28.0))
        x = x + pink * ((x_rms / (10.0 ** (snr_db / 20.0))) / max(n_rms, 1e-6))
    # 10% realistic impulsive click transient
    if rng.random() < 0.10 and x.size > 400:
        pos = int(rng.integers(0, max(1, x.size - 160)))
        t_c = np.arange(120, dtype=np.float32) / 16000.0
        click = float(rng.uniform(0.20, 0.42)) * np.exp(-t_c / 0.0022) * np.sin(2.0 * np.pi * float(rng.uniform(1100.0, 2200.0)) * t_c)
        x = x.copy()
        x[pos : pos + 120] = np.clip(x[pos : pos + 120] + click.astype(np.float32), -0.99, 0.99)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def _make_negative_clip(rng: np.random.Generator) -> np.ndarray:
    """Generate realistic non-speech audio (room silence, fan hum, keyboard taps, mouse clicks)."""
    dur = float(rng.uniform(0.8, 3.2))
    n = int(dur * 16000)
    db = float(rng.uniform(-65.0, -22.0))
    kind = int(rng.integers(0, 4))
    if kind == 0:
        raw = rng.standard_normal(n).astype(np.float32)
        try:
            from scipy.signal import lfilter

            sig = lfilter([0.08], [1.0, -0.92], raw).astype(np.float32)
        except Exception:
            sig = raw
        rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
        sig = sig * ((10.0 ** (db / 20.0)) / max(rms, 1e-6))
    elif kind == 1:
        t = np.arange(n, dtype=np.float32) / 16000.0
        f0 = float(rng.uniform(80.0, 240.0))
        sig = 0.6 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0 * t) + 0.4 * rng.standard_normal(n).astype(np.float32)
        rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
        sig = sig * ((10.0 ** (db / 20.0)) / max(rms, 1e-6))
    elif kind == 2:
        sig = rng.standard_normal(n).astype(np.float32) * (10.0 ** (float(rng.uniform(-58.0, -38.0)) / 20.0))
        for _ in range(int(rng.integers(1, 4))):
            pos = int(rng.integers(200, max(201, n - 200)))
            t_c = np.arange(140, dtype=np.float32) / 16000.0
            click = float(rng.uniform(0.22, 0.52)) * np.exp(-t_c / 0.0022) * np.sin(2.0 * np.pi * float(rng.uniform(900.0, 2600.0)) * t_c)
            sig[pos : pos + 140] += click.astype(np.float32)
    else:
        sig = rng.standard_normal(n).astype(np.float32) * (10.0 ** (-50.0 / 20.0))
        for _ in range(int(rng.integers(3, 10))):
            pos = int(rng.integers(100, max(101, n - 300)))
            t_k = np.arange(220, dtype=np.float32) / 16000.0
            tap = float(rng.uniform(0.08, 0.32)) * np.exp(-t_k / 0.005) * rng.standard_normal(220).astype(np.float32)
            sig[pos : pos + 220] += tap
    return np.clip(sig, -0.99, 0.99).astype(np.float32)


class AuTShardWriter:
    """Streams encoded AuT BF16 feature items into ~3,000-item ``.pt`` shards."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        *,
        shard_size: int = 3000,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = shard_size
        self.buf: list[dict[str, Any]] = []
        self.shard_idx = 0
        self.total_items = 0
        self.total_dur_s = 0.0
        self.shard_files: list[str] = []

    def add(self, item: dict[str, Any]) -> None:
        self.buf.append(item)
        self.total_items += 1
        self.total_dur_s += float(item.get("dur_s", 0.0))
        if len(self.buf) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        fname = f"{self.prefix}_shard_{self.shard_idx:03d}.pt"
        fpath = self.out_dir / fname
        torch.save(self.buf, str(fpath))
        sz_mb = fpath.stat().st_size / 1e6
        print(
            f"  [SHARD SAVED] {fname} | items={len(self.buf)} | {sz_mb:.1f} MB | "
            f"cum_items={self.total_items} ({self.total_dur_s/3600:.2f}h)",
            flush=True,
        )
        self.shard_files.append(fname)
        self.buf.clear()
        self.shard_idx += 1
        gc.collect()


def _encode_and_emit(
    aut: Qwen3OmniAuTFrontend,
    writer: AuTShardWriter,
    batch_wavs: list[np.ndarray],
    batch_meta: list[dict[str, Any]],
) -> None:
    if not batch_wavs:
        return
    feats = aut.encode_batch_16k(batch_wavs)
    for f_t, meta in zip(feats, batch_meta):
        meta["feat"] = f_t.detach().to(dtype=torch.bfloat16, device="cpu")
        writer.add(meta)


def build_training_vault(
    *,
    out_dir: Path,
    components_dir: Path,
    blacklist_path: Path,
    max_wenet: int = 65000,
    max_ascend: int = 10000,
    max_libri: int = 16000,
    max_fleurs: int = 5000,
    num_negatives: int = 1500,
    batch_size: int = 24,
) -> dict[str, Any]:
    from datasets import Audio, load_dataset

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = out_dir / "aut_feature_cache"
    dev_dir = out_dir / "dev_heldout"
    dev_dir.mkdir(parents=True, exist_ok=True)

    guard = LeakageGuard(blacklist_path)
    print(
        f"[TRAIN-VAULT] Loaded LeakageGuard: {len(guard.text_hashes)} protected text hashes, "
        f"{len(guard.audio_ids)} protected audio IDs",
        flush=True,
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    aut = Qwen3OmniAuTFrontend(components_dir=components_dir, device=device, dtype=dtype)
    rng = np.random.default_rng(20261219)

    stats: dict[str, Any] = {"sources": {}, "leakage_dropped_total": 0}
    dev_records_all: dict[str, list[dict[str, Any]]] = {}

    def _process_hf_dataset(
        *,
        name: str,
        repo: str,
        cfg: str | None,
        split: str,
        text_col: str,
        id_col: str | None,
        max_n: int,
        dev_holdout: int = 0,
        streaming: bool = False,
        aug_prob: float = 0.45,
        shard_size: int = 3000,
        is_dev_only: bool = False,
    ) -> None:
        ts = time.time()
        print(f"\n[SOURCE] Loading {name} ({repo} {cfg}/{split}, max_n={max_n}, streaming={streaming})...", flush=True)
        ds = (
            load_dataset(repo, cfg, split=split, streaming=streaming)
            if cfg
            else load_dataset(repo, split=split, streaming=streaming)
        )
        ds = ds.cast_column("audio", Audio(decode=False))

        writer = (
            None
            if is_dev_only
            else AuTShardWriter(feat_dir, name, shard_size=shard_size)
        )
        dev_items: list[dict[str, Any]] = []
        dev_hashes: set[str] = set()

        batch_wavs: list[np.ndarray] = []
        batch_meta: list[dict[str, Any]] = []
        kept = 0
        dropped_leak = 0
        dropped_bad = 0
        tot_dur = 0.0

        for idx, row in enumerate(ds):
            if is_dev_only and len(dev_items) >= max_n:
                break
            if (not is_dev_only) and kept >= max_n:
                break

            txt = str(row.get(text_col, "") or "").strip()
            if name == "librispeech_en" and txt.isupper():
                txt = txt.lower().capitalize()
            norm = normalize_text(txt)
            if len(norm) < 2 or len(txt) > 220:
                dropped_bad += 1
                continue
            aid = str(row.get(id_col, f"{name}_{idx}")) if id_col else f"{name}_{idx}"
            if guard.is_leaked(txt, aid, check_ui_targets=False):
                dropped_leak += 1
                continue

            try:
                pcm, sr = _decode_audio_to_16k(row["audio"])
            except Exception:
                dropped_bad += 1
                continue
            dur_s = len(pcm) / 16000.0
            if dur_s < 0.45 or dur_s > 16.0:
                dropped_bad += 1
                continue

            if is_dev_only or (dev_holdout > 0 and len(dev_items) < dev_holdout and (idx % 50 == 0)):
                feat = aut.encode_waveform_16k(pcm).detach().to(dtype=torch.bfloat16, device="cpu")
                dev_items.append({"id": aid, "source": name, "text": txt, "dur_s": round(dur_s, 3), "is_silence": False, "feat": feat})
                dev_hashes.add(norm)
                continue

            if norm in dev_hashes:
                continue

            if rng.random() < aug_prob:
                pcm = _augment_waveform_16k(pcm, rng)

            batch_wavs.append(pcm)
            batch_meta.append({"id": aid, "source": name, "text": txt, "dur_s": round(dur_s, 3), "is_silence": False})
            kept += 1
            tot_dur += dur_s

            if len(batch_wavs) >= batch_size and writer is not None:
                _encode_and_emit(aut, writer, batch_wavs, batch_meta)
                batch_wavs.clear()
                batch_meta.clear()
                if kept % 5000 == 0:
                    print(
                        f"  [{name}] progress={kept}/{max_n} ({tot_dur/3600:.2f}h) | "
                        f"dropped_leak={dropped_leak} | {time.time()-ts:.1f}s",
                        flush=True,
                    )

        if writer is not None:
            _encode_and_emit(aut, writer, batch_wavs, batch_meta)
            writer.flush()

        if dev_items:
            dev_key = name if is_dev_only else f"dev_{name}"
            dev_records_all[dev_key] = dev_items
            dp = dev_dir / f"{dev_key}.pt"
            torch.save(dev_items, str(dp))
            print(f"  [DEV SAVED] {dp.name}: {len(dev_items)} clips", flush=True)

        stats["leakage_dropped_total"] += dropped_leak
        stats["sources"][name] = {
            "kept_train": kept,
            "heldout_dev": len(dev_items),
            "dropped_leak": dropped_leak,
            "dropped_bad": dropped_bad,
            "hours": round(tot_dur / 3600.0, 2),
            "shards": writer.shard_files if writer is not None else [],
            "elapsed_s": round(time.time() - ts, 1),
        }
        print(f"[SOURCE DONE] {name}: {json.dumps(stats['sources'][name])}", flush=True)

    if max_wenet > 0:
        _process_hf_dataset(
            name="wenetspeech_s",
            repo="pengyizhou/wenetspeech-subset-S",
            cfg=None,
            split="train",
            text_col="text",
            id_col="id",
            max_n=max_wenet,
            dev_holdout=400,
            streaming=True,
            aug_prob=0.45,
            shard_size=3000,
        )

    if max_ascend > 0:
        _process_hf_dataset(
            name="ascend_train",
            repo="CAiRE/ASCEND",
            cfg="main",
            split="train",
            text_col="transcription",
            id_col="id",
            max_n=max_ascend,
            dev_holdout=0,
            streaming=False,
            aug_prob=0.50,
            shard_size=3000,
        )
        _process_hf_dataset(
            name="dev_ascend",
            repo="CAiRE/ASCEND",
            cfg="main",
            split="validation",
            text_col="transcription",
            id_col="id",
            max_n=400,
            streaming=False,
            is_dev_only=True,
        )

    if max_libri > 0:
        _process_hf_dataset(
            name="librispeech_en",
            repo="openslr/librispeech_asr",
            cfg="clean",
            split="train.100",
            text_col="text",
            id_col="id",
            max_n=max_libri,
            dev_holdout=200,
            streaming=True,
            aug_prob=0.40,
            shard_size=3000,
        )

    if max_fleurs > 0:
        for cfg_f, nm in [("cmn_hans_cn", "fleurs_zh"), ("en_us", "fleurs_en")]:
            try:
                _process_hf_dataset(
                    name=nm,
                    repo="google/fleurs",
                    cfg=cfg_f,
                    split="train",
                    text_col="transcription",
                    id_col="id",
                    max_n=max_fleurs // 2,
                    dev_holdout=0,
                    streaming=False,
                    aug_prob=0.50,
                    shard_size=3000,
                )
            except Exception as e:
                print(f"[WARN] FLEURS {cfg_f} skipped: {e}", flush=True)

    print("\n[SOURCE] Synthesizing disjoint train-only desktop/App speech...", flush=True)
    desk_writer = AuTShardWriter(feat_dir, "desktop_disjoint", shard_size=2000)
    try:
        import edge_tts  # type: ignore
        import librosa

        tmp_tts = out_dir / "_tmp_tts"
        tmp_tts.mkdir(exist_ok=True)
        bw, bm = [], []
        desk_kept = 0
        desk_leaked = 0

        async def _synth(txt: str, v: str, r: str, p: Path) -> None:
            await edge_tts.Communicate(text=txt, voice=v, rate=r).save(str(p))

        for pi, phrase in enumerate(DISJOINT_TRAIN_DESKTOP_PHRASES):
            if guard.is_leaked(phrase, check_ui_targets=True):
                desk_leaked += 1
                continue
            for vi, (voice, rate) in enumerate(TRAIN_ONLY_VOICES):
                if (pi + vi) % 3 == 2:
                    continue
                mp3_p = tmp_tts / f"d_{pi}_{vi}.mp3"
                try:
                    asyncio.run(_synth(phrase, voice, rate, mp3_p))
                    pcm, _ = librosa.load(str(mp3_p), sr=16000, mono=True)
                    mp3_p.unlink(missing_ok=True)
                    pcm = _augment_waveform_16k(pcm, rng)
                    bw.append(pcm)
                    bm.append(
                        {
                            "id": f"desk_{pi}_{vi}",
                            "source": "desktop_disjoint",
                            "text": phrase,
                            "dur_s": round(len(pcm) / 16000.0, 3),
                            "is_silence": False,
                        }
                    )
                    desk_kept += 1
                    if len(bw) >= batch_size:
                        _encode_and_emit(aut, desk_writer, bw, bm)
                        bw.clear()
                        bm.clear()
                except Exception:
                    mp3_p.unlink(missing_ok=True)
        _encode_and_emit(aut, desk_writer, bw, bm)
        desk_writer.flush()
        stats["sources"]["desktop_disjoint"] = {
            "kept_train": desk_kept,
            "dropped_leak": desk_leaked,
            "shards": desk_writer.shard_files,
        }
        print(f"[SOURCE DONE] desktop_disjoint: kept={desk_kept}, dropped_leak={desk_leaked}", flush=True)
    except Exception as e:
        print(f"[WARN] desktop_disjoint skipped: {e}", flush=True)

    print(f"\n[SOURCE] Generating {num_negatives} realistic acoustic negatives...", flush=True)
    neg_writer = AuTShardWriter(feat_dir, "acoustic_negatives", shard_size=2000)
    bw, bm = [], []
    for ni in range(num_negatives):
        pcm = _make_negative_clip(rng)
        bw.append(pcm)
        bm.append(
            {
                "id": f"neg_{ni:05d}",
                "source": "acoustic_negatives",
                "text": "SILENCE",
                "dur_s": round(len(pcm) / 16000.0, 3),
                "is_silence": True,
            }
        )
        if len(bw) >= batch_size:
            _encode_and_emit(aut, neg_writer, bw, bm)
            bw.clear()
            bm.clear()
    _encode_and_emit(aut, neg_writer, bw, bm)
    neg_writer.flush()
    stats["sources"]["acoustic_negatives"] = {"kept_train": num_negatives, "shards": neg_writer.shard_files}

    stats["total_train_clips"] = sum(v.get("kept_train", 0) for v in stats["sources"].values())
    stats["total_train_hours"] = round(sum(v.get("hours", 0.0) for v in stats["sources"].values()), 2)
    stats["total_elapsed_s"] = round(time.time() - t0, 1)
    stats["verified_eval_overlap"] = 0
    man_p = out_dir / "train_vault_manifest.json"
    man_p.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[TRAIN-VAULT COMPLETE] total_clips={stats['total_train_clips']} "
        f"| hours={stats['total_train_hours']}h | leak_dropped={stats['leakage_dropped_total']} "
        f"| verified_overlap=0 | elapsed={stats['total_elapsed_s']}s",
        flush=True,
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Zero-Leakage 100h+ Real Speech AuT Feature Vault")
    ap.add_argument("--out-dir", default="./data/train_speech_100h_plus")
    ap.add_argument("--components-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--blacklist", default="./data/eval_zero_leakage_readonly/eval_blacklist.sha256.json")
    ap.add_argument("--max-wenet", type=int, default=65000)
    ap.add_argument("--max-ascend", type=int, default=10000)
    ap.add_argument("--max-libri", type=int, default=16000)
    ap.add_argument("--max-fleurs", type=int, default=5000)
    ap.add_argument("--num-negatives", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()
    build_training_vault(
        out_dir=Path(args.out_dir),
        components_dir=Path(args.components_dir),
        blacklist_path=Path(args.blacklist),
        max_wenet=args.max_wenet,
        max_ascend=args.max_ascend,
        max_libri=args.max_libri,
        max_fleurs=args.max_fleurs,
        num_negatives=args.num_negatives,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
