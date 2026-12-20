"""High-level Qwen4OmniPipeline for audio/vision/text understanding and streaming speech."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator
import wave

import numpy as np
import torch

from qwen4_omni.agc_utils import resample_to_16k
from qwen4_omni.audio_tokens import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_START_TOKEN,
    register_audio_special_tokens,
)
from qwen4_omni.aut_frontend import AuTToQwen4Projector, Qwen3OmniAuTFrontend
from qwen4_omni.extract_qwen3_omni_components import REPO_ID as DEFAULT_Q3O_MODEL
from qwen4_omni.extract_qwen3_omni_components import ensure_qwen3_omni_components
from qwen4_omni.qwen4_accel import (
    build_incremental_mrope_position_ids,
    cache_kwarg_for_fn,
    qwen4_embeds_forward,
    resolve_qwen4_split_lm,
    supports_kwarg,
)
from qwen4_omni.talker_decoder import Qwen3OmniTalkerDecoder
from qwen4_omni.triton_causal_conv1d import (
    configure_deltanet_torch_compile,
    patch_transformers_deltanet_fast_kernels,
)

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover - optional dependency on CPU-only hosts
    DynamicCache = None  # type: ignore[assignment,misc]

DEFAULT_BRIDGE_REPO = "leezhuuu/Qwen4-Omni-35B-A3B-Bridge"
DEFAULT_BASE_MODEL = "Qwen/Qwen4-35B-A3B-FP8"

BRIDGE_SUBPATHS: dict[str, str] = {
    "cp1_projector": "cp1_aut_qwen4/cp1_aut_qwen4_projector.pt",
    "cp1_lora_dir": "cp1_aut_qwen4/cp1_switchable_audio_lora",
    "cp1_zero_lora_projector": "cp1_aut_qwen4/stage1a_proj_only/cp1_aut_qwen4_projector.pt",
    "cp2_hidden_bridge": "cp2_talker_bridge/cp2_l20_talker_bridge.pt",
}

DEFAULT_OMNI_SYSTEM_PROMPT = (
    "你是一个自然、亲切、反应敏捷的中文与英文实时语音助手。"
    "请直接用口语化、自然简短的1到2句话回应用户，不要使用列表或Markdown符号。"
)

DEFAULT_ASR_SYSTEM_PROMPT = (
    "Transcribe the spoken English or Mandarin Chinese audio verbatim, or output SILENCE if no speech."
)

DEFAULT_AUDIO_QA_SYSTEM_PROMPT = (
    "你是一个自然、简洁、反应敏捷的中文与英文多模态助手。"
    "请直接回答用户的语音问题（如有附带图片请结合画面内容回答），不要复读问题。"
)

_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；：,!?;:\n]")


def _should_flush_clause(buf: str, *, is_first_clause: bool) -> bool:
    s = buf.strip()
    if not s:
        return False
    min_punct_len = 4 if is_first_clause else 10
    max_hard_len = 18 if is_first_clause else 36
    if len(s) >= min_punct_len and _CLAUSE_SPLIT_RE.search(s[-1]):
        return True
    if len(s) >= max_hard_len and s[-1] in (" ", "，", ",", "、", "的", "了", "呢", "吧"):
        return True
    return False


def resolve_bridge_paths(
    bridge_repo_or_dir: str | Path = DEFAULT_BRIDGE_REPO,
    *,
    cache_dir: str | Path | None = None,
    download_if_repo: bool = True,
    include_zero_lora: bool = True,
) -> dict[str, Path | None]:
    """Resolve local or HuggingFace Hub paths for the 4 Qwen4-Omni bridge artifacts."""
    root = Path(bridge_repo_or_dir)
    if root.is_dir():
        resolved: dict[str, Path | None] = {}
        for key, subpath in BRIDGE_SUBPATHS.items():
            if key == "cp1_zero_lora_projector" and not include_zero_lora:
                resolved[key] = None
                continue
            cand = root / subpath
            resolved[key] = cand if cand.exists() else None
        return resolved

    if not download_if_repo:
        if cache_dir is not None:
            c_root = Path(cache_dir)
            out_local: dict[str, Path | None] = {}
            for key, subpath in BRIDGE_SUBPATHS.items():
                if key == "cp1_zero_lora_projector" and not include_zero_lora:
                    out_local[key] = None
                    continue
                cand = c_root / subpath
                out_local[key] = cand if cand.exists() else None
            return out_local
        return {key: None for key in BRIDGE_SUBPATHS}

    from huggingface_hub import hf_hub_download, snapshot_download

    repo_id = str(bridge_repo_or_dir)
    dl_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)

    resolved = {
        "cp1_projector": None,
        "cp1_lora_dir": None,
        "cp1_zero_lora_projector": None,
        "cp2_hidden_bridge": None,
    }

    for key in ("cp1_projector", "cp1_zero_lora_projector", "cp2_hidden_bridge"):
        if key == "cp1_zero_lora_projector" and not include_zero_lora:
            continue
        subpath = BRIDGE_SUBPATHS[key]
        try:
            local_p = hf_hub_download(repo_id=repo_id, filename=subpath, **dl_kwargs)
            resolved[key] = Path(local_p)
        except Exception:
            if key == "cp1_projector":
                raise
            resolved[key] = None

    lora_subpath = BRIDGE_SUBPATHS["cp1_lora_dir"]
    try:
        snap_root = snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{lora_subpath}/*"],
            **dl_kwargs,
        )
        resolved["cp1_lora_dir"] = Path(snap_root) / lora_subpath
    except Exception:
        resolved["cp1_lora_dir"] = None

    return resolved


@dataclass
class Qwen4OmniOutput:
    text: str
    audio: np.ndarray | None
    sample_rate: int = 24000
    ttft_ms: float = 0.0
    ttfa_ms: float = 0.0
    total_ms: float = 0.0
    rtf: float = 0.0
    used_hidden_bridge: bool = False
    zero_lora: bool = False
    stats: dict[str, Any] = field(default_factory=dict)


class Qwen4OmniPipeline:
    """Unified high-level pipeline for Qwen4-Omni audio/vision understanding and streaming speech."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        aut: Any,
        projector: Any,
        projector_zero_lora: Any | None = None,
        talker: Any | None = None,
        has_lora: bool = False,
        zero_lora: bool = False,
        use_hidden_bridge: bool = True,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        system_prompt: str = DEFAULT_OMNI_SYSTEM_PROMPT,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tok = getattr(processor, "tokenizer", processor)
        self.aut = aut
        self.projector = projector
        self.projector_zero_lora = projector_zero_lora
        self.talker = talker
        self.has_lora = bool(has_lora)
        self.zero_lora = bool(zero_lora)
        self.use_hidden_bridge = bool(use_hidden_bridge)
        self.device = torch.device(device)
        self.dtype = dtype
        self.system_prompt = system_prompt

        self.audio_pad_id: int = 0
        if self.tok is not None and hasattr(self.tok, "convert_tokens_to_ids"):
            if hasattr(self.tok, "get_vocab"):
                try:
                    vocab = self.tok.get_vocab()
                    if AUDIO_PAD_TOKEN not in vocab and hasattr(self.tok, "add_special_tokens"):
                        register_audio_special_tokens(self.tok, model=None)
                except Exception:
                    pass
            pad_id = self.tok.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
            if isinstance(pad_id, int) and pad_id >= 0:
                self.audio_pad_id = int(pad_id)

        self.image_token_id = int(
            getattr(
                self.processor,
                "image_token_id",
                getattr(getattr(self.model, "config", None), "image_token_id", 151655),
            )
        )

        self._gpu_lock = threading.Lock()
        self._capture_l20_active: bool = False
        self._captured_l20: torch.Tensor | None = None
        self._has_l20_hook: bool = False

        split = resolve_qwen4_split_lm(self.model)
        if split is not None:
            _, lm_init, _ = split
            layers = getattr(lm_init, "layers", None)
            if layers is not None and len(layers) >= 20:
                def _l20_hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self._capture_l20_active:
                        return
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    if isinstance(t, torch.Tensor):
                        if t.ndim == 4:
                            t = t.reshape(t.shape[0], t.shape[1], -1)
                        self._captured_l20 = t.detach()

                layers[19].register_forward_hook(_l20_hook)
                self._has_l20_hook = True

    @classmethod
    def from_pretrained(
        cls,
        bridge_repo_or_dir: str | Path = DEFAULT_BRIDGE_REPO,
        *,
        base_model: str = DEFAULT_BASE_MODEL,
        components_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        zero_lora: bool = False,
        use_hidden_bridge: bool = True,
        enable_causal_agc: bool = False,
        load_talker: bool = True,
        patch_deltanet: bool = True,
    ) -> "Qwen4OmniPipeline":
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True

        if patch_deltanet:
            configure_deltanet_torch_compile(recompile_limit=8)
            patch_transformers_deltanet_fast_kernels(short_prefill_threshold=128)

        comp_dir = (
            Path(components_dir)
            if components_dir is not None
            else Path(cache_dir or "./weights") / "qwen3_omni_components"
        )
        ensure_qwen3_omni_components(comp_dir, repo_id=DEFAULT_Q3O_MODEL)
        bridge_paths = resolve_bridge_paths(
            bridge_repo_or_dir,
            cache_dir=cache_dir,
            download_if_repo=True,
            include_zero_lora=True,
        )

        proc_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if cache_dir is not None:
            proc_kwargs["cache_dir"] = str(cache_dir)
        processor = AutoProcessor.from_pretrained(base_model, **proc_kwargs)
        tok = processor.tokenizer
        register_audio_special_tokens(tok)

        model_kwargs: dict[str, Any] = {
            "dtype": "auto" if dev.type == "cuda" else dtype,
            "attn_implementation": "sdpa",
            "trust_remote_code": True,
        }
        if cache_dir is not None:
            model_kwargs["cache_dir"] = str(cache_dir)
        if dev.type == "cuda":
            model_kwargs["device_map"] = {"": dev.index if dev.index is not None else 0}

        base = AutoModelForImageTextToText.from_pretrained(base_model, **model_kwargs).eval()
        if dev.type != "cuda":
            base = base.to(dev)
        if len(tok) > int(base.get_input_embeddings().num_embeddings):
            base.resize_token_embeddings(len(tok))

        lora_dir = bridge_paths.get("cp1_lora_dir")
        has_lora = lora_dir is not None and lora_dir.is_dir()
        model = PeftModel.from_pretrained(base, str(lora_dir)).eval() if has_lora else base

        aut = Qwen3OmniAuTFrontend(
            components_dir=comp_dir,
            device=dev,
            dtype=dtype,
            enable_causal_agc=enable_causal_agc,
        )

        proj_path = bridge_paths.get("cp1_projector")
        if proj_path is None:
            raise FileNotFoundError(
                f"Missing required projector weight {BRIDGE_SUBPATHS['cp1_projector']!r} from {bridge_repo_or_dir!r}"
            )
        projector, _ = AuTToQwen4Projector.load_checkpoint(proj_path, device=dev, dtype=torch.float32)
        projector.eval()

        projector_zero_lora = None
        zero_proj_path = bridge_paths.get("cp1_zero_lora_projector")
        if zero_proj_path is not None and zero_proj_path.exists():
            projector_zero_lora, _ = AuTToQwen4Projector.load_checkpoint(
                zero_proj_path, device=dev, dtype=torch.float32
            )
            projector_zero_lora.eval()

        talker = None
        if load_talker:
            bridge_ckpt = bridge_paths.get("cp2_hidden_bridge")
            talker = Qwen3OmniTalkerDecoder(
                components_dir=comp_dir,
                bridge_ckpt=bridge_ckpt if (bridge_ckpt is not None and bridge_ckpt.exists()) else None,
                device=dev,
                dtype=dtype,
            )

        return cls(
            model=model,
            processor=processor,
            aut=aut,
            projector=projector,
            projector_zero_lora=projector_zero_lora,
            talker=talker,
            has_lora=has_lora,
            zero_lora=zero_lora,
            use_hidden_bridge=use_hidden_bridge,
            device=dev,
            dtype=dtype,
        )

    def set_zero_lora(self, enabled: bool) -> None:
        self.zero_lora = bool(enabled)

    def set_use_hidden_bridge(self, enabled: bool) -> None:
        self.use_hidden_bridge = bool(enabled)

    def _sync_cuda(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _read_wav_file_16k(path: str | Path) -> np.ndarray:
        p = Path(path)
        try:
            import soundfile as sf  # type: ignore

            pcm, sr = sf.read(str(p), dtype="float32")
        except Exception:
            with wave.open(str(p), "rb") as wf:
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

    @classmethod
    def _load_audio_16k(
        cls,
        audio: np.ndarray | str | Path | None,
        audio_sr: int = 16000,
    ) -> np.ndarray | None:
        if audio is None:
            return None
        if isinstance(audio, (str, Path)):
            return cls._read_wav_file_16k(audio)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        else:
            arr = arr.reshape(-1)
        return resample_to_16k(arr, int(audio_sr))

    @staticmethod
    def _load_image(image: Any | str | Path | None) -> Any | None:
        if image is None:
            return None
        if isinstance(image, (str, Path)):
            from PIL import Image

            return Image.open(image).convert("RGB")
        return image

    def _adapter_ctx(self, *, has_audio: bool, use_zero_lora: bool):
        should_disable = bool(
            self.has_lora and (use_zero_lora or not has_audio) and hasattr(self.model, "disable_adapter")
        )
        return self.model.disable_adapter() if should_disable else contextlib.nullcontext()

    def _extract_image_embeds(
        self,
        image_pil: Any,
        base_owner: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        img_proc = getattr(self.processor, "image_processor", None) or self.processor
        vi = img_proc(images=image_pil, return_tensors="pt")
        pixel_values = vi["pixel_values"].to(self.device, dtype=self.dtype)
        image_grid_thw = vi.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(self.device)

        img_feat_fn = getattr(base_owner, "get_image_features", None) or getattr(
            self.model, "get_image_features", None
        )
        if img_feat_fn is None:
            raise RuntimeError("Model does not expose get_image_features for vision inputs")

        feat_kwargs: dict[str, Any] = {"pixel_values": pixel_values}
        if image_grid_thw is not None:
            feat_kwargs["image_grid_thw"] = image_grid_thw
        if supports_kwarg(img_feat_fn, "return_dict"):
            feat_kwargs["return_dict"] = True

        vis_out = img_feat_fn(**feat_kwargs)
        pool = getattr(vis_out, "pooler_output", vis_out)
        ve = torch.cat(pool, dim=0) if isinstance(pool, (list, tuple)) else pool
        if ve.ndim == 3 and ve.shape[0] == 1:
            ve = ve.squeeze(0)
        return ve, image_grid_thw

    @torch.inference_mode()
    def _prefill_thinker_and_iter_tokens(
        self,
        *,
        pcm_16k: np.ndarray | None = None,
        precomputed_feats: torch.Tensor | None = None,
        user_text: str | None = None,
        image_pil: Any | None = None,
        system_prompt: str = DEFAULT_OMNI_SYSTEM_PROMPT,
        use_zero_lora: bool = False,
        max_new_tokens: int = 96,
    ) -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        split = resolve_qwen4_split_lm(self.model)
        base_owner = split[0] if split is not None else self.model
        embed_fn = (
            base_owner.get_input_embeddings()
            if hasattr(base_owner, "get_input_embeddings")
            else self.model.get_input_embeddings()
        )

        active_proj = (
            self.projector_zero_lora
            if (use_zero_lora and self.projector_zero_lora is not None)
            else self.projector
        )

        ae: torch.Tensor | None = None
        t_a = 0
        speech_prob = 1.0
        aut_ms = 0.0
        if pcm_16k is not None or precomputed_feats is not None:
            t_aut = time.perf_counter()
            feats = (
                precomputed_feats
                if precomputed_feats is not None
                else self.aut.encode_waveform_16k(pcm_16k)
            )
            if feats.numel() == 0:
                yield {
                    "kind": "meta",
                    "audio_tokens": 0,
                    "speech_prob": 0.0,
                    "aut_ms": 0.0,
                    "prefill_ms": 0.0,
                    "mm_hidden": None,
                }
                return
            if hasattr(active_proj, "acoustic_gate_logits"):
                gate_logits = active_proj.acoustic_gate_logits(feats)
                speech_prob = float(torch.sigmoid(gate_logits).max().item())
            proj_in = feats.unsqueeze(0) if feats.ndim == 2 else feats
            if supports_kwarg(active_proj, "apply_energy_gate"):
                ae = active_proj(proj_in, apply_energy_gate=True)
            else:
                ae = active_proj(proj_in)
            if ae.ndim == 2:
                ae = ae.unsqueeze(0)
            ae = ae.to(device=self.device, dtype=self.dtype)
            t_a = int(ae.shape[1])
            self._sync_cuda()
            aut_ms = (time.perf_counter() - t_aut) * 1000.0

        ve: torch.Tensor | None = None
        image_grid_thw: torch.Tensor | None = None
        img_prefix = ""
        if image_pil is not None:
            ve, image_grid_thw = self._extract_image_embeds(image_pil, base_owner)
            img_prefix = f"<|vision_start|>{'<|image_pad|>' * int(ve.shape[0])}<|vision_end|>\n"

        if ae is not None:
            extra_txt = f"\n{user_text}" if user_text else ""
            user_body = f"{img_prefix}<audio t=0>{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * t_a}{AUDIO_END_TOKEN}{extra_txt}"
        else:
            user_body = f"{img_prefix}{user_text or ''}"

        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_body}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        inputs_embeds = embed_fn(p_ids).clone()

        if ve is not None:
            img_mask = p_ids == self.image_token_id
            if int(img_mask.sum().item()) == int(ve.shape[0]):
                inputs_embeds[img_mask] = ve.to(device=self.device, dtype=inputs_embeds.dtype)

        aud_mask: torch.Tensor | None = None
        if ae is not None:
            aud_mask = p_ids == int(self.audio_pad_id)
            if int(aud_mask.sum().item()) == int(ae.reshape(-1, ae.shape[-1]).shape[0]):
                inputs_embeds[aud_mask] = ae.reshape(-1, ae.shape[-1]).to(
                    device=self.device, dtype=inputs_embeds.dtype
                )

        use_split_cache = split is not None and DynamicCache is not None
        cache = None
        if use_split_cache:
            assert split is not None
            _, lm, lm_head = split
            text_cfg = self.model.config.get_text_config(decoder=True)
            cache = DynamicCache(config=text_cfg)
            for layer in getattr(cache, "layers", []):
                if hasattr(layer, "record_past"):
                    layer.record_past = False

        with self._adapter_ctx(has_audio=(ae is not None), use_zero_lora=use_zero_lora):
            mm_hidden: torch.Tensor | None = None
            if use_split_cache:
                assert split is not None
                base_owner, lm, lm_head = split
                pos = None
                if image_grid_thw is not None:
                    if hasattr(base_owner, "get_rope_index"):
                        try:
                            pos, _ = base_owner.get_rope_index(p_ids, image_grid_thw=image_grid_thw)
                        except Exception:
                            pos = None
                    if pos is None:
                        vis_cfg = getattr(getattr(self.model, "config", None), "vision_config", None)
                        sm = int(getattr(vis_cfg, "spatial_merge_size", 2))
                        pos, _ = build_incremental_mrope_position_ids(
                            p_ids[0],
                            image_grid_thw=image_grid_thw,
                            image_token_id=self.image_token_id,
                            spatial_merge_size=sm,
                            start_cursor=0,
                        )

                self._captured_l20 = None
                self._capture_l20_active = self._has_l20_hook
                lm_kwargs: dict[str, Any] = {
                    "input_ids": None,
                    "inputs_embeds": inputs_embeds,
                    **(cache_kwarg_for_fn(lm, cache) if cache is not None else {}),
                    "use_cache": True,
                    "output_hidden_states": (not self._has_l20_hook),
                }
                if supports_kwarg(lm, "ple_input_ids"):
                    lm_kwargs["ple_input_ids"] = p_ids
                if pos is not None:
                    lm_kwargs["position_ids"] = pos
                try:
                    lm_out = lm(**lm_kwargs)
                finally:
                    self._capture_l20_active = False

                l20 = self._captured_l20
                if l20 is None and getattr(lm_out, "hidden_states", None) is not None:
                    hs_tuple = lm_out.hidden_states
                    l20 = hs_tuple[20] if len(hs_tuple) > 20 else hs_tuple[-1]
                    if l20.ndim == 4:
                        l20 = l20.reshape(l20.shape[0], l20.shape[1], -1)

                if l20 is not None:
                    if aud_mask is not None and int(aud_mask.sum().item()) > 0:
                        mm_hidden = l20[aud_mask].unsqueeze(0).detach()
                    else:
                        mm_hidden = l20[:, -min(32, l20.shape[1]) :, :].detach()

                hs_last = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
                logits = lm_head(hs_last[:, -1:, :])
            else:
                logits = qwen4_embeds_forward(
                    self.model,
                    p_ids,
                    inputs_embeds=inputs_embeds,
                    image_embeds=ve,
                    audio_embeds=ae,
                    image_token_id=self.image_token_id,
                    audio_pad_token_id=self.audio_pad_id,
                    cache=None,
                    use_cache=False,
                    slice_last_hidden=True,
                )
                if aud_mask is not None and int(aud_mask.sum().item()) > 0:
                    mm_hidden = inputs_embeds[aud_mask].unsqueeze(0).detach()
                else:
                    mm_hidden = inputs_embeds[:, -min(32, inputs_embeds.shape[1]) :, :].detach()

            self._sync_cuda()
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            yield {
                "kind": "meta",
                "audio_tokens": t_a,
                "speech_prob": round(speech_prob, 4),
                "aut_ms": round(aut_ms, 2),
                "prefill_ms": round(prefill_ms, 2),
                "mm_hidden": mm_hidden,
            }

            eos_ids: set[int] = set()
            tok_eos = getattr(self.tok, "eos_token_id", None)
            if isinstance(tok_eos, int) and tok_eos >= 0:
                eos_ids.add(tok_eos)
            im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0:
                eos_ids.add(im_end)

            next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            cur_pos = int(p_ids.shape[1])
            cur_ids = p_ids
            emitted_toks = 0
            while next_tok not in eos_ids and emitted_toks < max_new_tokens:
                emitted_toks += 1
                yield {"kind": "token", "token_id": next_tok}
                step_ids = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                if use_split_cache:
                    pos_ids = torch.tensor(
                        [[[cur_pos]], [[cur_pos]], [[cur_pos]]],
                        device=self.device,
                        dtype=torch.long,
                    )
                    step_logits = qwen4_embeds_forward(
                        self.model,
                        step_ids,
                        position_ids=pos_ids,
                        cache=cache,
                        use_cache=True,
                        slice_last_hidden=True,
                    )
                else:
                    cur_ids = torch.cat([cur_ids, step_ids], dim=1)
                    step_logits = qwen4_embeds_forward(
                        self.model,
                        cur_ids,
                        image_embeds=ve,
                        audio_embeds=ae,
                        image_token_id=self.image_token_id,
                        audio_pad_token_id=self.audio_pad_id,
                        cache=None,
                        use_cache=False,
                        slice_last_hidden=True,
                    )
                next_tok = int(step_logits[:, -1, :].argmax(dim=-1).item())
                cur_pos += 1

    @torch.inference_mode()
    def generate(
        self,
        *,
        audio: np.ndarray | str | Path | None = None,
        audio_sr: int = 16000,
        image: Any | str | Path | None = None,
        text: str | None = None,
        speaker: str = "Chelsie",
        system_prompt: str | None = None,
        zero_lora: bool | None = None,
        use_hidden_bridge: bool | None = None,
        synthesize_audio: bool = True,
        max_new_tokens: int = 96,
    ) -> Qwen4OmniOutput:
        pcm_16k = self._load_audio_16k(audio, audio_sr=audio_sr)
        image_pil = self._load_image(image)
        active_zero_lora = self.zero_lora if zero_lora is None else bool(zero_lora)
        active_bridge = self.use_hidden_bridge if use_hidden_bridge is None else bool(use_hidden_bridge)
        sys_prompt = self.system_prompt if system_prompt is None else system_prompt

        with self._gpu_lock:
            t0 = time.perf_counter()
            toks: list[int] = []
            mm_hidden: torch.Tensor | None = None
            ttft_ms = 0.0
            meta_info: dict[str, Any] = {}

            for ev in self._prefill_thinker_and_iter_tokens(
                pcm_16k=pcm_16k,
                user_text=text,
                image_pil=image_pil,
                system_prompt=sys_prompt,
                use_zero_lora=active_zero_lora,
                max_new_tokens=max_new_tokens,
            ):
                if ev["kind"] == "meta":
                    mm_hidden = ev.pop("mm_hidden", None)
                    meta_info = ev
                    ttft_ms = float(ev.get("prefill_ms", 0.0))
                else:
                    if not toks:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    toks.append(int(ev["token_id"]))

            reply_text = self.tok.decode(toks, skip_special_tokens=True).strip()
            self._sync_cuda()
            thinker_ms = (time.perf_counter() - t0) * 1000.0

            audio_out: np.ndarray | None = None
            sr = int(getattr(self.talker, "SAMPLE_RATE", 24000)) if self.talker is not None else 24000
            ttfa_ms = 0.0
            used_bridge = False
            talker_stats: dict[str, Any] = {}

            if synthesize_audio and self.talker is not None:
                has_bridge = getattr(self.talker, "hidden_bridge", None) is not None
                mm_for_talker = (
                    mm_hidden
                    if (active_bridge and has_bridge and mm_hidden is not None and (pcm_16k is not None or image_pil is not None))
                    else None
                )
                t_talk = time.perf_counter()
                if hasattr(self.talker, "synthesize"):
                    audio_out, talker_stats = self.talker.synthesize(
                        reply_text or "好的。",
                        user_text=(text or "") if mm_for_talker is None else "",
                        qwen4_mm_hidden=mm_for_talker,
                        speaker=speaker,
                    )
                    used_bridge = bool(talker_stats.get("used_hidden_bridge", mm_for_talker is not None))
                    ttfa_ms = float(talker_stats.get("est_streaming_ttfa_ms", (time.perf_counter() - t0) * 1000.0))
                else:
                    chunks = []
                    first_chunk_ms = None
                    for pcm_c, cm in self.talker.synthesize_stream(
                        reply_text or "好的。",
                        user_text=(text or "") if mm_for_talker is None else "",
                        qwen4_mm_hidden=mm_for_talker,
                        speaker=speaker,
                    ):
                        chunks.append(pcm_c)
                        used_bridge = bool(cm.get("used_hidden_bridge", mm_for_talker is not None))
                        if first_chunk_ms is None:
                            first_chunk_ms = float(cm.get("ttfa_ms", (time.perf_counter() - t0) * 1000.0))
                    audio_out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
                    ttfa_ms = first_chunk_ms if first_chunk_ms is not None else ((time.perf_counter() - t0) * 1000.0)
                    talker_stats = {"talker_ms": round((time.perf_counter() - t_talk) * 1000.0, 2)}

            total_ms = (time.perf_counter() - t0) * 1000.0
            dur_s = (len(audio_out) / float(sr)) if audio_out is not None else 0.0
            rtf = round((total_ms / 1000.0) / max(dur_s, 1e-3), 3) if audio_out is not None and dur_s > 0 else 0.0

            return Qwen4OmniOutput(
                text=reply_text,
                audio=audio_out,
                sample_rate=sr,
                ttft_ms=round(ttft_ms, 2),
                ttfa_ms=round(ttfa_ms, 2),
                total_ms=round(total_ms, 2),
                rtf=rtf,
                used_hidden_bridge=used_bridge,
                zero_lora=active_zero_lora,
                stats={
                    "thinker_ms": round(thinker_ms, 2),
                    "speaker": speaker,
                    **meta_info,
                    **talker_stats,
                },
            )

    @torch.inference_mode()
    def stream_chat(
        self,
        *,
        audio: np.ndarray | str | Path | None = None,
        audio_sr: int = 16000,
        image: Any | str | Path | None = None,
        text: str | None = None,
        speaker: str = "Chelsie",
        system_prompt: str | None = None,
        zero_lora: bool | None = None,
        use_hidden_bridge: bool | None = None,
        max_new_tokens: int = 96,
    ) -> Iterator[dict[str, Any]]:
        pcm_16k = self._load_audio_16k(audio, audio_sr=audio_sr)
        image_pil = self._load_image(image)
        active_zero_lora = self.zero_lora if zero_lora is None else bool(zero_lora)
        active_bridge = self.use_hidden_bridge if use_hidden_bridge is None else bool(use_hidden_bridge)
        sys_prompt = self.system_prompt if system_prompt is None else system_prompt

        with self._gpu_lock:
            t0 = time.perf_counter()
            mm_hidden: torch.Tensor | None = None
            has_bridge = self.talker is not None and getattr(self.talker, "hidden_bridge", None) is not None
            use_bridge_now = bool(active_bridge and has_bridge)
            sr = int(getattr(self.talker, "SAMPLE_RATE", 24000)) if self.talker is not None else 24000

            tok_buf: list[int] = []
            prev_decoded = ""
            clause_buf = ""
            full_clauses: list[str] = []
            clause_idx = 0
            global_chunk_idx = 0
            ttft_text_ms: float | None = None
            ttfa_audio_ms: float | None = None
            total_audio_samples = 0
            meta_info: dict[str, Any] = {}

            def _synthesize_clause(c_text: str, c_idx: int) -> Iterator[dict[str, Any]]:
                nonlocal global_chunk_idx, ttfa_audio_ms, total_audio_samples
                clean_c = c_text.strip()
                if not clean_c or clean_c.upper() == "SILENCE":
                    return
                yield {
                    "type": "text_delta",
                    "clause_idx": c_idx,
                    "text": clean_c,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
                if self.talker is None:
                    return
                mm_for_talker = (
                    mm_hidden
                    if (use_bridge_now and mm_hidden is not None and (pcm_16k is not None or image_pil is not None))
                    else None
                )
                for pcm_chunk, c_meta in self.talker.synthesize_stream(
                    clean_c,
                    user_text=(text or "") if mm_for_talker is None else "",
                    qwen4_mm_hidden=mm_for_talker,
                    speaker=speaker,
                    first_chunk_codes=(5 if global_chunk_idx == 0 else 10),
                    next_chunk_codes=14,
                ):
                    if pcm_chunk.size == 0:
                        continue
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    if ttfa_audio_ms is None:
                        ttfa_audio_ms = now_ms
                    import base64

                    pcm16 = np.clip(pcm_chunk * 32767.0, -32768, 32767).astype(np.int16)
                    total_audio_samples += int(pcm16.size)
                    yield {
                        "type": "audio_chunk",
                        "chunk_idx": global_chunk_idx,
                        "clause_idx": c_idx,
                        "sr": sr,
                        "samples": int(pcm16.size),
                        "pcm16_b64": base64.b64encode(pcm16.tobytes()).decode("ascii"),
                        "ttfa_ms": round(ttfa_audio_ms, 1),
                        "elapsed_ms": round(now_ms, 1),
                        "used_hidden_bridge": bool(c_meta.get("used_hidden_bridge", mm_for_talker is not None)),
                    }
                    global_chunk_idx += 1

            for ev in self._prefill_thinker_and_iter_tokens(
                pcm_16k=pcm_16k,
                user_text=text,
                image_pil=image_pil,
                system_prompt=sys_prompt,
                use_zero_lora=active_zero_lora,
                max_new_tokens=max_new_tokens,
            ):
                if ev["kind"] == "meta":
                    mm_hidden = ev.pop("mm_hidden", None)
                    meta_info = ev
                    yield {"type": "meta", "zero_lora": active_zero_lora, **ev}
                    continue

                tok_buf.append(int(ev["token_id"]))
                if ttft_text_ms is None:
                    ttft_text_ms = (time.perf_counter() - t0) * 1000.0
                cur_decoded = self.tok.decode(tok_buf, skip_special_tokens=True)
                if cur_decoded.endswith("\ufffd"):
                    continue
                delta = cur_decoded[len(prev_decoded) :]
                prev_decoded = cur_decoded
                clause_buf += delta

                if _should_flush_clause(clause_buf, is_first_clause=(clause_idx == 0)):
                    flushed = clause_buf.strip()
                    clause_buf = ""
                    if flushed:
                        full_clauses.append(flushed)
                        yield from _synthesize_clause(flushed, clause_idx)
                        clause_idx += 1

            tail = clause_buf.strip()
            if tail:
                full_clauses.append(tail)
                yield from _synthesize_clause(tail, clause_idx)

            full_reply = "".join(full_clauses).strip()
            if not full_reply:
                full_reply = "好的，我在听。"
                yield from _synthesize_clause(full_reply, 0)

            tot_ms = (time.perf_counter() - t0) * 1000.0
            audio_dur_s = total_audio_samples / float(sr)
            yield {
                "type": "done",
                "reply_text": full_reply,
                "speaker": speaker,
                "zero_lora": active_zero_lora,
                "used_hidden_bridge": bool(
                    use_bridge_now and mm_hidden is not None and (pcm_16k is not None or image_pil is not None)
                ),
                "ttft_text_ms": round(ttft_text_ms or tot_ms, 1),
                "ttfa_audio_ms": round(ttfa_audio_ms or tot_ms, 1),
                "total_ms": round(tot_ms, 1),
                "audio_duration_s": round(audio_dur_s, 2),
                "effective_rtf": round((tot_ms / 1000.0) / max(audio_dur_s, 1e-3), 3) if audio_dur_s > 0 else 0.0,
                **meta_info,
            }

    @torch.inference_mode()
    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        *,
        audio_sr: int = 16000,
        mode: str = "asr",
        image: Any | str | Path | None = None,
        zero_lora: bool | None = None,
        compare_lora: bool = False,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        pcm_16k = self._load_audio_16k(audio, audio_sr=audio_sr)
        image_pil = self._load_image(image)
        if pcm_16k is None:
            raise ValueError("audio must not be None in transcribe()")

        if compare_lora:
            res_1b = self.transcribe(
                pcm_16k,
                audio_sr=16000,
                mode=mode,
                image=image_pil,
                zero_lora=False,
                compare_lora=False,
                max_new_tokens=max_new_tokens,
            )
            res_1a = self.transcribe(
                pcm_16k,
                audio_sr=16000,
                mode=mode,
                image=image_pil,
                zero_lora=True,
                compare_lora=False,
                max_new_tokens=max_new_tokens,
            )
            return {
                "compare_lora": True,
                "stage1b_lora": res_1b,
                "stage1a_zero_lora": res_1a,
            }

        active_zero_lora = self.zero_lora if zero_lora is None else bool(zero_lora)
        variant = "stage1a_proj_only" if active_zero_lora else "audio_lora"
        sys_txt = DEFAULT_AUDIO_QA_SYSTEM_PROMPT if mode == "qa" else DEFAULT_ASR_SYSTEM_PROMPT

        with self._gpu_lock:
            t_start = time.perf_counter()
            active_proj = (
                self.projector_zero_lora
                if (active_zero_lora and self.projector_zero_lora is not None)
                else self.projector
            )
            feats = self.aut.encode_waveform_16k(pcm_16k)
            speech_prob = 1.0
            if feats.numel() == 0:
                self._sync_cuda()
                return {
                    "variant": variant,
                    "text": "SILENCE",
                    "speech_prob": 0.0,
                    "enc_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "dec_ms": 0.0,
                    "mode": mode,
                    "has_image": image_pil is not None,
                }
            if hasattr(active_proj, "acoustic_gate_logits"):
                speech_prob = float(torch.sigmoid(active_proj.acoustic_gate_logits(feats)).max().item())
            self._sync_cuda()
            enc_ms = (time.perf_counter() - t_start) * 1000.0

            if speech_prob < 0.05:
                return {
                    "variant": variant,
                    "text": "SILENCE",
                    "speech_prob": round(speech_prob, 4),
                    "enc_ms": round(enc_ms, 2),
                    "dec_ms": 0.2,
                    "mode": mode,
                    "has_image": image_pil is not None,
                }

            t_dec = time.perf_counter()
            toks: list[int] = []
            for ev in self._prefill_thinker_and_iter_tokens(
                pcm_16k=pcm_16k,
                precomputed_feats=feats,
                image_pil=image_pil,
                system_prompt=sys_txt,
                use_zero_lora=active_zero_lora,
                max_new_tokens=max_new_tokens,
            ):
                if ev["kind"] == "meta":
                    speech_prob = float(ev.get("speech_prob", speech_prob))
                else:
                    toks.append(int(ev["token_id"]))

            txt = self.tok.decode(toks, skip_special_tokens=True).strip()
            self._sync_cuda()
            dec_ms = (time.perf_counter() - t_dec) * 1000.0

            return {
                "variant": variant,
                "text": txt,
                "speech_prob": round(speech_prob, 4),
                "enc_ms": round(enc_ms, 2),
                "dec_ms": round(dec_ms, 2),
                "mode": mode,
                "has_image": image_pil is not None,
            }

    @torch.inference_mode()
    def compare_hidden_bridge(
        self,
        *,
        audio: np.ndarray | str | Path | None = None,
        audio_sr: int = 16000,
        image: Any | str | Path | None = None,
        text: str | None = None,
        speaker: str = "Chelsie",
        zero_lora: bool | None = None,
    ) -> dict[str, Any]:
        pcm_16k = self._load_audio_16k(audio, audio_sr=audio_sr)
        image_pil = self._load_image(image)
        active_zero_lora = self.zero_lora if zero_lora is None else bool(zero_lora)

        with self._gpu_lock:
            t0 = time.perf_counter()
            toks: list[int] = []
            mm_hidden: torch.Tensor | None = None
            meta_info: dict[str, Any] = {}
            for ev in self._prefill_thinker_and_iter_tokens(
                pcm_16k=pcm_16k,
                user_text=text,
                image_pil=image_pil,
                system_prompt=self.system_prompt,
                use_zero_lora=active_zero_lora,
                max_new_tokens=96,
            ):
                if ev["kind"] == "meta":
                    mm_hidden = ev.pop("mm_hidden", None)
                    meta_info = ev
                else:
                    toks.append(int(ev["token_id"]))

            reply_text = self.tok.decode(toks, skip_special_tokens=True).strip() or "好的，我听到了。"
            self._sync_cuda()
            thinker_ms = (time.perf_counter() - t0) * 1000.0
            thinker_stats = {"thinker_ms": round(thinker_ms, 2), **meta_info}

            if self.talker is None:
                empty = np.zeros(0, dtype=np.float32)
                return {
                    "reply_text": reply_text,
                    "speaker": speaker,
                    "sample_rate": 24000,
                    "zero_lora": active_zero_lora,
                    "has_hidden_bridge": False,
                    "thinker_stats": thinker_stats,
                    "text_only": {"audio": empty, "used_hidden_bridge": False, "duration_s": 0.0},
                    "hidden_bridge": {"audio": empty, "used_hidden_bridge": False, "duration_s": 0.0},
                }

            sr = int(getattr(self.talker, "SAMPLE_RATE", 24000))
            has_bridge = getattr(self.talker, "hidden_bridge", None) is not None
            wav_a, st_a = self.talker.synthesize(
                reply_text,
                user_text=text or "",
                qwen4_mm_hidden=None,
                speaker=speaker,
            )
            if has_bridge and mm_hidden is not None:
                wav_b, st_b = self.talker.synthesize(
                    reply_text,
                    user_text="",
                    qwen4_mm_hidden=mm_hidden,
                    speaker=speaker,
                )
            else:
                wav_b, st_b = wav_a, dict(st_a)

            return {
                "reply_text": reply_text,
                "speaker": speaker,
                "sample_rate": sr,
                "zero_lora": active_zero_lora,
                "has_hidden_bridge": has_bridge,
                "thinker_stats": thinker_stats,
                "text_only": {"audio": wav_a, "used_hidden_bridge": False, **st_a},
                "hidden_bridge": {
                    "audio": wav_b,
                    "used_hidden_bridge": bool(has_bridge and mm_hidden is not None),
                    **st_b,
                },
            }

    @torch.inference_mode()
    def warmup(self, speaker: str = "Chelsie") -> None:
        """Warm up AuT, Qwen4, and Talker kernels."""
        dummy_pcm = np.zeros(16000, dtype=np.float32)
        dummy_pcm[1000:8000] = 0.03 * np.sin(
            2.0 * np.pi * 220.0 * np.arange(7000, dtype=np.float32) / 16000.0
        )
        for _ in self.stream_chat(audio=dummy_pcm, audio_sr=16000, speaker=speaker, max_new_tokens=10):
            pass
        if self.talker is not None and hasattr(self.talker, "warmup"):
            self.talker.warmup(speaker=speaker)
        self._sync_cuda()

    @staticmethod
    def save_wav(path: str | Path, wav: np.ndarray, sample_rate: int = 24000) -> Path:
        """Write float32 waveform to PCM-16 WAV using soundfile with stdlib wave fallback."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        try:
            import soundfile as sf  # type: ignore

            sf.write(str(out_path), arr, int(sample_rate), subtype="PCM_16")
        except Exception:
            pcm16 = np.clip(np.nan_to_num(arr, nan=0.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
        return out_path
