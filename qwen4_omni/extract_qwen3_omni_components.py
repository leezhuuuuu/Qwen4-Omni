"""Extract standalone AuT, Talker, Code2Wav, and embed_tokens from Qwen3-Omni-30B-A3B-Instruct.

Downloads ONLY 4 of 15 shards (00001, 00013, 00014, 00015) plus tokenizer/config files,
splits weights into standalone safetensors matching transformers' native Qwen3OmniMoe classes
with ``strict=True`` verification (0 missing / 0 unexpected keys), and caches them locally.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

import torch

REPO_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"

CONFIG_AND_TOKENIZER_FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
]

TARGET_SHARDS = [
    "model-00001-of-00015.safetensors",
    "model-00013-of-00015.safetensors",
    "model-00014-of-00015.safetensors",
    "model-00015-of-00015.safetensors",
]

COMPONENT_FILES = (
    "qwen3_omni_aut_encoder.safetensors",
    "qwen3_omni_embed_tokens.safetensors",
    "qwen3_omni_talker.safetensors",
    "qwen3_omni_code2wav.safetensors",
)


def _enable_hf_transfer_if_available() -> None:
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


def _download_all(tmp_dir: Path, *, repo_id: str = REPO_ID) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    _enable_hf_transfer_if_available()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in CONFIG_AND_TOKENIZER_FILES + TARGET_SHARDS:
        t0 = time.time()
        print(f"[DL] {repo_id}/{fname} ...", flush=True)
        local = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            local_dir=str(tmp_dir),
        )
        p = Path(local)
        print(f"  -> {p} ({p.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
        paths[fname] = p
    return paths


def fuse_talker_experts_in_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack unfused HF per-expert weights into transformers 5.x fused 3D MoE tensors.

    ``model.layers.{L}.mlp.experts.{E}.{gate,up}_proj.weight`` (384, 1024) ->
        ``model.layers.{L}.mlp.experts.gate_up_proj`` (128, 768, 1024)
    ``model.layers.{L}.mlp.experts.{E}.down_proj.weight`` (1024, 384) ->
        ``model.layers.{L}.mlp.experts.down_proj`` (128, 1024, 384)
    """
    import re

    pat = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    by_layer: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    out: dict[str, torch.Tensor] = {}

    for k, v in sd.items():
        m = pat.match(k)
        if m:
            layer_i = int(m.group(1))
            exp_i = int(m.group(2))
            kind = m.group(3)
            by_layer.setdefault(layer_i, {}).setdefault(exp_i, {})[kind] = v
        else:
            out[k] = v

    for layer_i in sorted(by_layer):
        exps = by_layer[layer_i]
        n_exp = len(exps)
        gate_up_list = []
        down_list = []
        for e in range(n_exp):
            g = exps[e]["gate_proj"]
            u = exps[e]["up_proj"]
            d = exps[e]["down_proj"]
            gate_up_list.append(torch.cat([g, u], dim=0))
            down_list.append(d)
        out[f"model.layers.{layer_i}.mlp.experts.gate_up_proj"] = torch.stack(gate_up_list, dim=0).contiguous()
        out[f"model.layers.{layer_i}.mlp.experts.down_proj"] = torch.stack(down_list, dim=0).contiguous()
    return out


def _extract_components(tmp_dir: Path, out_dir: Path) -> dict[str, dict]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_dir / "tokenizer_and_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for fname in CONFIG_AND_TOKENIZER_FILES:
        src = tmp_dir / fname
        if src.exists():
            shutil.copy2(src, cfg_dir / fname)

    index = json.loads((tmp_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = index["weight_map"]

    buckets: dict[str, dict[str, torch.Tensor]] = {
        "aut": {},
        "embed_tokens": {},
        "talker": {},
        "code2wav": {},
    }

    for shard_name in TARGET_SHARDS:
        shard_path = tmp_dir / shard_name
        keys_in_shard = [k for k, v in wm.items() if v == shard_name]
        print(f"[SCAN] {shard_name} ({len(keys_in_shard)} indexed keys)", flush=True)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys_in_shard:
                if k.startswith("thinker.audio_tower."):
                    buckets["aut"][k[len("thinker.audio_tower."):]] = f.get_tensor(k).clone()
                elif k == "thinker.model.embed_tokens.weight":
                    buckets["embed_tokens"]["weight"] = f.get_tensor(k).clone()
                elif k.startswith("talker."):
                    buckets["talker"][k[len("talker."):]] = f.get_tensor(k).clone()
                elif k.startswith("code2wav."):
                    buckets["code2wav"][k[len("code2wav."):]] = f.get_tensor(k).clone()

    mapping = {
        "aut": COMPONENT_FILES[0],
        "embed_tokens": COMPONENT_FILES[1],
        "talker": COMPONENT_FILES[2],
        "code2wav": COMPONENT_FILES[3],
    }
    manifest: dict[str, dict] = {}
    for bname, fname in mapping.items():
        tensors = buckets[bname]
        if bname == "talker":
            tensors = fuse_talker_experts_in_state_dict(tensors)
        dst = out_dir / fname
        save_file(tensors, str(dst))
        n_params = sum(t.numel() for t in tensors.values())
        manifest[bname] = {
            "file": fname,
            "num_tensors": len(tensors),
            "num_params": n_params,
            "size_mb": round(dst.stat().st_size / 1e6, 2),
        }
        print(
            f"[SAVED] {dst.name}: {len(tensors)} tensors, {n_params / 1e6:.2f}M params, {manifest[bname]['size_mb']} MB",
            flush=True,
        )
        buckets[bname].clear()
    gc.collect()
    (out_dir / "components_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _verify_components(out_dir: Path) -> dict[str, dict]:
    from safetensors.torch import load_file
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoder,
        Qwen3OmniMoeCode2Wav,
        Qwen3OmniMoeTalkerForConditionalGeneration,
    )

    cfg_path = out_dir / "tokenizer_and_configs" / "config.json"
    full_cfg = Qwen3OmniMoeConfig.from_json_file(str(cfg_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict[str, dict] = {}

    print("[VERIFY 1/4] Loading Qwen3OmniMoeAudioEncoder (strict=True)...", flush=True)
    aut_cfg = full_cfg.thinker_config.audio_config
    aut = Qwen3OmniMoeAudioEncoder(aut_cfg).to(dtype=torch.bfloat16)
    aut_sd = load_file(str(out_dir / "qwen3_omni_aut_encoder.safetensors"))
    aut.load_state_dict(aut_sd, strict=True)
    aut = aut.to(device).eval()
    with torch.no_grad():
        mel = torch.randn(128, 100, device=device, dtype=torch.bfloat16)
        flens = torch.tensor([100], device=device, dtype=torch.long)
        t0 = time.time()
        out = aut(input_features=mel, feature_lens=flens)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000
        hs = out.last_hidden_state
    print(f"  [OK] AuT output shape={tuple(hs.shape)}, dtype={hs.dtype}, latency={dt_ms:.2f}ms", flush=True)
    results["aut"] = {"strict_load": True, "out_shape": list(hs.shape), "smoke_ms": round(dt_ms, 2)}
    del aut, aut_sd, hs, out
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[VERIFY 2/4] Loading embed_tokens...", flush=True)
    emb_sd = load_file(str(out_dir / "qwen3_omni_embed_tokens.safetensors"))
    w = emb_sd["weight"]
    assert w.ndim == 2 and w.shape[1] == 2048, f"Unexpected embed_tokens shape: {w.shape}"
    print(f"  [OK] embed_tokens shape={tuple(w.shape)}, dtype={w.dtype}", flush=True)
    results["embed_tokens"] = {"shape": list(w.shape), "dtype": str(w.dtype)}
    del emb_sd, w

    print("[VERIFY 3/4] Loading Qwen3OmniMoeTalkerForConditionalGeneration (strict=True)...", flush=True)
    talker = Qwen3OmniMoeTalkerForConditionalGeneration(full_cfg.talker_config).to(dtype=torch.bfloat16)
    talker_sd = load_file(str(out_dir / "qwen3_omni_talker.safetensors"))
    missing, unexpected = talker.load_state_dict(talker_sd, strict=False)
    print(f"  [INFO] Talker missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        print("   missing sample:", missing[:10], flush=True)
    if unexpected:
        print("   unexpected sample:", unexpected[:10], flush=True)
    assert len(missing) == 0 and len(unexpected) == 0, (
        f"Talker mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
    )
    results["talker"] = {"strict_load": True, "missing": 0, "unexpected": 0}
    del talker, talker_sd
    gc.collect()

    print("[VERIFY 4/4] Loading Qwen3OmniMoeCode2Wav (strict=True)...", flush=True)
    c2w = Qwen3OmniMoeCode2Wav(full_cfg.code2wav_config).to(dtype=torch.bfloat16)
    c2w_sd = load_file(str(out_dir / "qwen3_omni_code2wav.safetensors"))
    missing_c, unexpected_c = c2w.load_state_dict(c2w_sd, strict=False)
    print(f"  [INFO] Code2Wav missing={len(missing_c)}, unexpected={len(unexpected_c)}", flush=True)
    assert len(missing_c) == 0 and len(unexpected_c) == 0, (
        f"Code2Wav mismatch: missing={missing_c[:5]}, unexpected={unexpected_c[:5]}"
    )
    c2w = c2w.to(device).eval()
    with torch.no_grad():
        codes = torch.randint(0, 1024, (1, 16, 12), device=device, dtype=torch.long)
        t0 = time.time()
        wav = c2w(codes)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000
        wav_tensor = wav[0] if isinstance(wav, (tuple, list)) else wav
    print(f"  [OK] Code2Wav output shape={tuple(wav_tensor.shape)}, latency={dt_ms:.2f}ms", flush=True)
    results["code2wav"] = {"strict_load": True, "out_shape": list(wav_tensor.shape), "smoke_ms": round(dt_ms, 2)}
    del c2w, c2w_sd, wav, wav_tensor
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    (out_dir / "verify_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[ALL 4 COMPONENTS VERIFIED 100% CLEAN]", flush=True)
    return results


def ensure_qwen3_omni_components(
    out_dir: str | Path = "./weights/qwen3_omni_components",
    *,
    repo_id: str = REPO_ID,
    tmp_dir: str | Path | None = None,
    verify: bool = True,
    keep_tmp: bool = False,
) -> Path:
    """Return ``out_dir`` if all 4 extracted component files already exist; otherwise download and extract."""
    out_path = Path(out_dir)
    cfg_file = out_path / "tokenizer_and_configs" / "config.json"
    if cfg_file.exists() and all((out_path / fname).exists() for fname in COMPONENT_FILES):
        return out_path

    resolved_tmp = Path(tmp_dir) if tmp_dir is not None else out_path.parent / "tmp_q3o_shards"
    _download_all(resolved_tmp, repo_id=repo_id)
    _extract_components(resolved_tmp, out_path)
    if verify:
        _verify_components(out_path)
    if not keep_tmp and resolved_tmp.exists():
        shutil.rmtree(resolved_tmp, ignore_errors=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extract AuT, embed_tokens, Talker, and Code2Wav from Qwen3-Omni shards."
    )
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--tmp-dir", default="./tmp_q3o_shards")
    ap.add_argument("--out-dir", default="./weights/qwen3_omni_components")
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument(
        "--repack-existing",
        action="store_true",
        help="Skip download/scan and fuse+verify existing extracted dir",
    )
    args = ap.parse_args()

    _enable_hf_transfer_if_available()
    tmp_dir = Path(args.tmp_dir)
    out_dir = Path(args.out_dir)

    if args.repack_existing:
        from safetensors.torch import load_file, save_file

        t_path = out_dir / "qwen3_omni_talker.safetensors"
        sd = load_file(str(t_path))
        if any(".mlp.experts.0.gate_proj.weight" in k for k in sd):
            print("[REPACK] Fusing Talker 128-expert tensors for transformers 5.x...", flush=True)
            sd = fuse_talker_experts_in_state_dict(sd)
            save_file(sd, str(t_path))
            print(f"[REPACK DONE] {t_path.name}: {len(sd)} fused tensors ({t_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        del sd
        gc.collect()
        if not args.skip_verify:
            _verify_components(out_dir)
    else:
        ensure_qwen3_omni_components(
            out_dir,
            repo_id=args.repo_id,
            tmp_dir=tmp_dir,
            verify=not args.skip_verify,
            keep_tmp=args.keep_tmp,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
