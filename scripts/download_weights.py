#!/usr/bin/env python3
"""Download Qwen4-Omni bridge weights, extract Qwen3-Omni audio components, and optionally cache the base LLM."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen4_omni.extract_qwen3_omni_components import (
    REPO_ID as DEFAULT_Q3O_MODEL,
    ensure_qwen3_omni_components,
)
from qwen4_omni.pipeline import (
    BRIDGE_SUBPATHS,
    DEFAULT_BASE_MODEL,
    DEFAULT_BRIDGE_REPO,
    resolve_bridge_paths,
)


def _enable_hf_transfer_if_available() -> None:
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


def _download_bridge_into_dir(
    bridge_repo: str,
    bridge_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, str | None]:
    src_path = Path(bridge_repo)
    bridge_dir.mkdir(parents=True, exist_ok=True)
    if src_path.is_dir():
        resolved = resolve_bridge_paths(src_path, download_if_repo=False, include_zero_lora=True)
        out: dict[str, str | None] = {}
        for key, subpath in BRIDGE_SUBPATHS.items():
            p = resolved.get(key)
            if p is None or not p.exists():
                out[key] = None
                continue
            dst = bridge_dir / subpath
            if p.resolve() != dst.resolve():
                if p.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(p, dst)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
            out[key] = str(dst)
        return out

    from huggingface_hub import hf_hub_download, snapshot_download

    dl_kwargs: dict[str, Any] = {"local_dir": str(bridge_dir)}
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)

    out = {key: None for key in BRIDGE_SUBPATHS}
    for key in ("cp1_projector", "cp1_zero_lora_projector", "cp2_hidden_bridge"):
        subpath = BRIDGE_SUBPATHS[key]
        try:
            local_p = hf_hub_download(repo_id=bridge_repo, filename=subpath, **dl_kwargs)
            out[key] = str(Path(local_p))
        except Exception:
            if key == "cp1_projector":
                raise
            out[key] = None

    lora_subpath = BRIDGE_SUBPATHS["cp1_lora_dir"]
    try:
        snap_root = snapshot_download(
            repo_id=bridge_repo,
            allow_patterns=[f"{lora_subpath}/*"],
            **dl_kwargs,
        )
        out["cp1_lora_dir"] = str(Path(snap_root) / lora_subpath)
    except Exception:
        out["cp1_lora_dir"] = None
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download Qwen4-Omni bridge weights and extract Qwen3-Omni audio/speech components."
    )
    ap.add_argument("--bridge-repo", default=DEFAULT_BRIDGE_REPO, help="HF repo ID or local dir for bridge weights")
    ap.add_argument("--q3o-repo", default=DEFAULT_Q3O_MODEL, help="HF repo ID for Qwen3-Omni-30B-A3B-Instruct")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="HF repo ID for frozen Qwen4 base LLM")
    ap.add_argument("--cache-dir", default="./weights", help="Root local cache/weights directory")
    ap.add_argument("--components-dir", default=None, help="Output directory for extracted Qwen3-Omni components")
    ap.add_argument("--bridge-dir", default=None, help="Optional directory to materialize the 4 bridge subpaths")
    ap.add_argument("--download-base-model", action="store_true", help="Also snapshot-download the Qwen4 base model")
    ap.add_argument("--skip-bridge", action="store_true", help="Skip downloading bridge weights")
    ap.add_argument("--skip-q3o", action="store_true", help="Skip downloading/extracting Qwen3-Omni components")
    ap.add_argument("--skip-verify", action="store_true", help="Skip strict verification of extracted components")
    ap.add_argument("--keep-tmp", action="store_true", help="Keep temporary downloaded Qwen3-Omni shards")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _enable_hf_transfer_if_available()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = (
        Path(args.components_dir)
        if args.components_dir is not None
        else cache_dir / "qwen3_omni_components"
    )

    summary: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "bridge": None,
        "components_dir": None,
        "base_model_dir": None,
    }

    if not args.skip_bridge:
        if args.bridge_dir is not None:
            summary["bridge"] = _download_bridge_into_dir(
                args.bridge_repo,
                Path(args.bridge_dir),
                cache_dir=cache_dir,
            )
        else:
            resolved = resolve_bridge_paths(
                args.bridge_repo,
                cache_dir=cache_dir,
                download_if_repo=True,
                include_zero_lora=True,
            )
            summary["bridge"] = {k: (str(v) if v is not None else None) for k, v in resolved.items()}

    if not args.skip_q3o:
        out_comp = ensure_qwen3_omni_components(
            comp_dir,
            repo_id=args.q3o_repo,
            tmp_dir=cache_dir / "tmp_q3o_shards",
            verify=not args.skip_verify,
            keep_tmp=args.keep_tmp,
        )
        summary["components_dir"] = str(out_comp)

    if args.download_base_model:
        from huggingface_hub import snapshot_download

        base_path = snapshot_download(repo_id=args.base_model, cache_dir=str(cache_dir))
        summary["base_model_dir"] = str(base_path)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
