"""Offline CPU tests for training/eval utilities and repository hygiene & sanitization boundaries."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

from train.eval_cp1_multimodal_and_iq_guard import verify_suite_a_disjointness
from train.eval_cp2_omni import analyze_waveform_quality
from train.eval_cp2_prosody_sensitivity import (
    analyze_prosody_metrics,
    prepare_contrastive_pair_audio,
    verify_contrastive_pairs_zero_leakage,
)
from train.eval_vault import (
    LeakageGuard,
    compute_cer,
    compute_mer,
    compute_wer,
    normalize_text,
    summarize_asr_predictions,
    text_sha256,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. train/eval_vault.py & Disjointness Checks
# ---------------------------------------------------------------------------


def test_eval_vault_metrics_and_leakage_guard(tmp_path: Path) -> None:
    assert normalize_text("  打开 Safari 里的 Google！ ") == "打开safari里的google"
    assert compute_cer("关于本机", "关机") == (2, 4)
    assert compute_mer("打开 Safari 里的 Google", "打开 safari 里的 google") == (0, 6)
    assert compute_wer("Hello, world!", "hello world") == (0, 2)

    agg = summarize_asr_predictions([("关于本机", "关于本机"), ("关于本机", "关机")], metric="cer")
    assert agg["error_rate_pct"] == 25.0
    assert agg["exact_match_pct"] == 50.0

    bl_path = tmp_path / "eval_blacklist.sha256.json"
    bl_path.write_text(
        json.dumps(
            {
                "text_sha256_list": [text_sha256("重新打开设置中的关于本机")],
                "audio_ids": ["eval_clip_007"],
                "held_out_ui_targets": ["蓝牙", "关于本机"],
            }
        ),
        encoding="utf-8",
    )
    guard = LeakageGuard(bl_path)
    assert guard.is_leaked("重新打开设置中的关于本机！") is True
    assert guard.is_leaked("完全无关的句子", audio_id="eval_clip_007") is True
    assert guard.is_leaked("请打开蓝牙", check_ui_targets=True) is True
    assert guard.is_leaked("请打开墙纸设置", check_ui_targets=True) is False

    kept, audit = guard.filter_and_audit(
        [
            {"id": "ok_1", "text": "打开墙纸设置"},
            {"id": "bad_txt", "text": "重新打开设置中的关于本机"},
            {"id": "eval_clip_007", "text": "完全无关的句子"},
        ]
    )
    assert [r["id"] for r in kept] == ["ok_1"]
    assert audit == {"input": 3, "kept": 1, "dropped_leaked": 2, "verified_overlap": 0}


def test_suite_a_disjointness_checker() -> None:
    res = verify_suite_a_disjointness()
    assert res["disjoint"] is True
    assert res["train_app_overlaps"] == []
    assert res["held_out_ui_target_overlaps"] == []

    bad = verify_suite_a_disjointness(
        [
            {
                "id": "bad_case",
                "app_name": "Safari",
                "window_title": "蓝牙",
                "header_line": "",
                "body_lines": [],
                "button_text": "",
                "question": "q",
            }
        ]
    )
    assert bad["disjoint"] is False
    assert bad["train_app_overlaps"] == ["bad_case:Safari"]
    assert any("蓝牙" in x for x in bad["held_out_ui_target_overlaps"])


# ---------------------------------------------------------------------------
# 2. train/eval_cp2_prosody_sensitivity.py
# ---------------------------------------------------------------------------


def test_prosody_metrics_zero_leakage_and_offline_pairs(tmp_path: Path) -> None:
    leak_chk = verify_contrastive_pairs_zero_leakage()
    assert leak_chk["clean"] is True
    assert leak_chk["num_pairs"] == 6
    assert leak_chk["overlaps"] == []

    bad_chk = verify_contrastive_pairs_zero_leakage(
        [
            {
                "id": "bad_pair",
                "assistant_text": "请打开蓝牙设置",
                "cond_a": {"user_text": "hi"},
                "cond_b": {"user_text": "bye"},
            }
        ]
    )
    assert bad_chk["clean"] is False

    prepared = prepare_contrastive_pair_audio(cache_dir=tmp_path / "cache", offline_fallback=True)
    assert len(prepared) == 6
    for row in prepared:
        assert row["audio_source_a"] == "offline_fallback"
        assert row["audio_source_b"] == "offline_fallback"
        assert row["pcm_16k_a"].ndim == 1 and row["pcm_16k_a"].size > 16000
        assert row["pcm_16k_b"].ndim == 1 and row["pcm_16k_b"].size > 16000

    # High arousal (fast/high/loud) vs low arousal (slow/low/soft) produces higher F0 & RMS
    m_a = analyze_prosody_metrics(prepared[0]["pcm_16k_a"], sample_rate=16000, ref_text=prepared[0]["assistant_text"])
    m_b = analyze_prosody_metrics(prepared[0]["pcm_16k_b"], sample_rate=16000, ref_text=prepared[0]["assistant_text"])
    assert m_a["f0_mean_hz"] > m_b["f0_mean_hz"] + 40.0
    assert m_a["rms_mean_db"] > m_b["rms_mean_db"] + 5.0

    # Very short waveform edge case returns valid dict without crashing
    m_short = analyze_prosody_metrics(np.zeros(100, dtype=np.float32), sample_rate=24000)
    assert m_short["f0_backend"] == "none"


# ---------------------------------------------------------------------------
# 3. train/eval_cp2_omni.py
# ---------------------------------------------------------------------------


def test_analyze_waveform_quality_diagnostics() -> None:
    sr = 24000
    dur_s = 1.6
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    clean = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    q_ok = analyze_waveform_quality(clean, sample_rate=sr, ref_text="你好，今天的测试通过了。")
    assert q_ok["quality_pass"] is True
    assert q_ok["no_clipping"] is True
    assert q_ok["has_nan_or_inf"] is False
    assert q_ok["quality_flags"] == []

    q_empty = analyze_waveform_quality(np.zeros(0, dtype=np.float32), sample_rate=sr)
    assert q_empty["quality_pass"] is False
    assert "empty_waveform" in q_empty["quality_flags"]

    clipped = clean.copy()
    clipped[100] = 1.0
    q_clip = analyze_waveform_quality(clipped, sample_rate=sr, ref_text="你好，今天的测试通过了。")
    assert q_clip["quality_pass"] is False
    assert "clipping_detected" in q_clip["quality_flags"]

    nan_wav = clean.copy()
    nan_wav[50] = np.nan
    q_nan = analyze_waveform_quality(nan_wav, sample_rate=sr, ref_text="你好")
    assert q_nan["has_nan_or_inf"] is True
    assert "nan_or_inf" in q_nan["quality_flags"]

    q_silent = analyze_waveform_quality(np.zeros(sr, dtype=np.float32), sample_rate=sr, ref_text="你好")
    assert q_silent["quality_pass"] is False
    assert "rms_too_low" in q_silent["quality_flags"]


# ---------------------------------------------------------------------------
# 4. Repository Hygiene, LICENSE, README & Sanitization Audit
# ---------------------------------------------------------------------------


def test_license_and_readme_authoritative_specs() -> None:
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic
    assert "Version 2.0, January 2004" in lic

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # English summary near top
    top_chunk = readme[:2000]
    assert "English Summary" in top_chunk
    assert "Qwen4-Omni" in top_chunk

    # Authoritative HF repo & 4 subpaths
    for needle in [
        "leezhuuu/Qwen4-Omni-35B-A3B-Bridge",
        "cp1_aut_qwen4/cp1_aut_qwen4_projector.pt",
        "cp1_aut_qwen4/cp1_switchable_audio_lora/",
        "cp1_aut_qwen4/stage1a_proj_only/cp1_aut_qwen4_projector.pt",
        "cp2_talker_bridge/cp2_l20_talker_bridge.pt",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "Qwen/Qwen4-35B-A3B-FP8",
    ]:
        assert needle in readme

    # Authoritative VRAM & hardware figures
    for vram_needle in ["59.8 GB", "8.5 GB", "68–70 GB", "62 GB", "RTX PRO 6000", "H100"]:
        assert vram_needle in readme

    # Authoritative public & private metrics
    for metric_needle in [
        "9.49%",
        "12.73%",
        "7.44%",
        "19.56%",
        "8.44%",
        "100%",
        "2.70%",
        "11.87%",
        "3.59%",
        "1.71%",
        "9.60%",
        "2.07%",
        "88.08%",
        "0.65%",
        "6.47%",
        "14.05 Hz",
        "1.37 dB",
        "3.63%",
        "86–170 ms",
        "440 ms",
        "0.881",
        "3.16%",
        "5/5",
        "4.42%",
    ]:
        assert metric_needle in readme

    # No forbidden jargon headers or banned words in README
    assert not re.search(r"^#+\s+.*(CP1|CP2|Stage 1A|通道\s*[AB])", readme, flags=re.MULTILINE)
    for banned_word in ["主" + "干", "实" + "锤"]:
        assert banned_word not in readme


def test_sanitization_audit_zero_hits_across_repo() -> None:
    # Build patterns via concatenation so this test file never triggers a literal self-match.
    p_hf = "hf_" + "[A-Za-z0-9]{10,}"
    p_ghp = "ghp_" + "[A-Za-z0-9]{10,}"
    p_gho = "gho_" + "[A-Za-z0-9]{10,}"
    p_gpat = "github_pat_" + "[A-Za-z0-9_]+"
    p_ya29 = "ya29\\." + "[A-Za-z0-9_-]+"
    p_aiza = "AIza" + "[A-Za-z0-9_-]{10,}"
    p_oracle = "id_ed25519_" + "oracle"
    p_colab_rt = "colab-" + "runtime"
    p_gate_all = "gate_" + r"all\.json"
    p_grab = "grab" + "-g" + "4"
    p_email = "me@" + r"leezhu\.cn"
    p_cn_email = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.cn"
    p_home = "/Users/" + "leezhu/"
    p_content = "/con" + "tent/"
    p_cu = "colab_" + "utils"
    p_dv = "drive_" + "vault"
    p_gold = "user_live_mac_" + "gold_20"
    p_cgg = "colab-gpu-" + "grabber"
    p_exp = "native_av/" + "exp"
    p_hud = "mac_" + "hud"
    p_dcp = "demo_cp" + "[134]"
    p_tcp = "train_cp" + "[34]"
    p_sky = "sky" + "dive"
    p_cp4d = "cp" + "4_duplex_protocol"
    p_bcp3 = "build_cp" + "3_trajectories"
    p_ecp3 = "eval_cp" + "3_sky" + "dive"
    p_ecp4 = "eval_cp" + "4_duplex"
    p_cp34 = r"\bCP[3" + r"4]\b|\bcp[3" + r"4]_"
    p_oai = "/v1/chat" + "/completions"
    p_g4 = r"\bon G" + r"4\b|\bG" + r"4\b"

    pattern = re.compile(
        "|".join(
            [
                p_hf,
                p_ghp,
                p_gho,
                p_gpat,
                p_ya29,
                p_aiza,
                p_oracle,
                p_colab_rt,
                p_gate_all,
                p_grab,
                p_email,
                p_cn_email,
                p_home,
                p_content,
                p_cu,
                p_dv,
                p_gold,
                p_cgg,
                p_exp,
                p_hud,
                p_dcp,
                p_tcp,
                p_sky,
                p_cp4d,
                p_bcp3,
                p_ecp3,
                p_ecp4,
                p_cp34,
                p_oai,
            ]
        )
    )
    code_only_pattern = re.compile("|".join([p_sky, p_g4]), flags=re.IGNORECASE)

    scan_dirs = ["qwen4_omni", "scripts", "train", "tests"]
    scan_files = ["README.md", "pyproject.toml"]

    hits: list[str] = []
    for d in scan_dirs:
        for fpath in sorted((REPO_ROOT / d).rglob("*.py")):
            txt = fpath.read_text(encoding="utf-8")
            for m in pattern.finditer(txt):
                hits.append(f"{fpath.relative_to(REPO_ROOT)}: {m.group(0)}")
            for m in code_only_pattern.finditer(txt):
                hits.append(f"{fpath.relative_to(REPO_ROOT)}: {m.group(0)}")

    for fname in scan_files:
        fpath = REPO_ROOT / fname
        txt = fpath.read_text(encoding="utf-8")
        for m in pattern.finditer(txt):
            hits.append(f"{fname}: {m.group(0)}")

    assert hits == [], f"Sanitization violations found: {hits}"


def test_git_remote_and_local_email() -> None:
    rem = subprocess.run(
        ["git", "remote", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "leezhuuuuu/Qwen4-Omni" in rem.stdout

    email = subprocess.run(
        ["git", "config", "--local", "user.email"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert email.stdout.strip() == "leezhuuuuu@users.noreply.github.com"
