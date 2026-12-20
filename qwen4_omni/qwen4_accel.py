"""Qwen4-35B-A3B-FP8 PLE-safe embeds forward, cache inspection, and M-RoPE helpers."""

from __future__ import annotations

import inspect
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F


def _iter_tensors(obj: Any) -> Iterable[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_tensors(v)


def _attr_bytes(layer: Any, attr_names: Sequence[str]) -> tuple[bool, int]:
    """Return ``(has_populated_tensors, total_bytes)`` across candidate attribute names."""
    has_nonempty = False
    total = 0
    for name in attr_names:
        if not hasattr(layer, name):
            continue
        val = getattr(layer, name)
        if val is None:
            continue
        tensors = list(_iter_tensors(val))
        if tensors:
            has_nonempty = True
            for t in tensors:
                total += int(t.numel()) * int(t.element_size())
    return has_nonempty, total


class Qwen4CacheInspector:
    """Inspects Qwen4-35B-A3B-FP8 cache (30 DeltaNet O(1) layers + 10 QSA attention layers)."""

    @staticmethod
    def inspect(cache: Any) -> dict[str, Any]:
        if cache is None or not hasattr(cache, "layers"):
            return {
                "total_layers": 0,
                "deltanet_layers": 0,
                "qsa_attention_layers": 0,
                "attention_layers": 0,
                "deltanet_state_mb": 0.0,
                "attention_kv_mb": 0.0,
                "qsa_compressed_mb": 0.0,
                "total_attention_mb": 0.0,
                "total_cache_mb": 0.0,
                "seq_len": 0,
            }

        deltanet_layers = 0
        qsa_layers = 0
        deltanet_bytes = 0
        kv_bytes = 0
        qsa_comp_bytes = 0

        for layer in cache.layers:
            dn_pop, dn_b = _attr_bytes(layer, ("conv_states", "recurrent_states"))
            kv_pop, kv_b = _attr_bytes(layer, ("keys", "key_states", "values", "value_states"))
            comp_pop, comp_b = _attr_bytes(layer, ("compressed_states", "compression_tails"))
            qsa_pop = kv_pop or comp_pop

            layer_type = getattr(layer, "layer_type", None)
            if layer_type == "linear_attention":
                deltanet_layers += 1
                deltanet_bytes += dn_b
            elif layer_type in ("full_attention", "qsa", "sliding_attention"):
                qsa_layers += 1
                kv_bytes += kv_b
                qsa_comp_bytes += comp_b
            elif dn_pop and not qsa_pop:
                deltanet_layers += 1
                deltanet_bytes += dn_b
            elif qsa_pop and not dn_pop:
                qsa_layers += 1
                kv_bytes += kv_b
                qsa_comp_bytes += comp_b
            elif comp_pop:
                qsa_layers += 1
                kv_bytes += kv_b
                qsa_comp_bytes += comp_b
            elif dn_pop:
                deltanet_layers += 1
                deltanet_bytes += dn_b
            elif hasattr(layer, "recurrent_states") or hasattr(layer, "conv_states"):
                deltanet_layers += 1
            elif (
                hasattr(layer, "keys")
                or hasattr(layer, "key_states")
                or hasattr(layer, "compressed_states")
            ):
                qsa_layers += 1

        seq_len = int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else 0
        dn_mb = deltanet_bytes / (1024.0 * 1024.0)
        kv_mb = kv_bytes / (1024.0 * 1024.0)
        comp_mb = qsa_comp_bytes / (1024.0 * 1024.0)
        tot_att_mb = kv_mb + comp_mb
        return {
            "total_layers": len(cache.layers),
            "deltanet_layers": deltanet_layers,
            "qsa_attention_layers": qsa_layers,
            "attention_layers": qsa_layers,
            "deltanet_state_mb": round(dn_mb, 4),
            "attention_kv_mb": round(kv_mb, 4),
            "qsa_compressed_mb": round(comp_mb, 4),
            "total_attention_mb": round(tot_att_mb, 4),
            "total_cache_mb": round(dn_mb + tot_att_mb, 4),
            "seq_len": seq_len,
        }


def supports_kwarg(fn: Any, name: str) -> bool:
    """Return True if ``fn`` (or ``fn._orig_mod.forward``) explicitly accepts ``name`` or ``**kwargs``."""
    try:
        orig = getattr(fn, "_orig_mod", fn)
        target = getattr(orig, "forward", orig)
        params = inspect.signature(target).parameters
        if name in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def cache_kwarg_for_fn(fn: Any, cache_obj: Any) -> dict[str, Any]:
    """Return ``{'cache': cache_obj}`` when ``cache`` is in signature (including ``PeftModel`` wrappers), else ``{'past_key_values': cache_obj}``."""
    if cache_obj is None:
        return {}
    candidates = [fn]
    orig = getattr(fn, "_orig_mod", None)
    if orig is not None:
        candidates.append(orig)
    for base_src in list(candidates):
        if hasattr(base_src, "get_base_model"):
            try:
                candidates.append(base_src.get_base_model())
            except Exception:
                pass
        inner = getattr(base_src, "base_model", None)
        if inner is not None:
            candidates.append(inner)
            if hasattr(inner, "model"):
                candidates.append(inner.model)
    for cand in candidates:
        try:
            target = getattr(cand, "forward", cand)
            params = inspect.signature(target).parameters
            if "cache" in params:
                return {"cache": cache_obj}
        except (TypeError, ValueError):
            pass
    return {"past_key_values": cache_obj}


def resolve_qwen4_split_lm(model: Any) -> tuple[Any, Any, Any] | None:
    """Locate ``(base_model, language_model, lm_head)`` for Qwen4MoeForConditionalGeneration split forward."""
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            candidates.append(model.get_base_model())
        except Exception:
            pass
    for m in candidates:
        base = getattr(m, "model", None)
        lm = getattr(base, "language_model", None) if base is not None else None
        if lm is not None and hasattr(m, "lm_head") and hasattr(lm, "forward") and callable(lm):
            try:
                params = inspect.signature(lm.forward).parameters
            except (TypeError, ValueError):
                params = {}
            if "ple_input_ids" in params or "inputs_embeds" in params:
                return (base, lm, m.lm_head)
    return None


def build_incremental_mrope_position_ids(
    input_ids_1d: torch.Tensor,
    image_grid_thw: torch.Tensor | list[list[int]] | None,
    image_token_id: int,
    spatial_merge_size: int = 2,
    start_cursor: int = 0,
) -> tuple[torch.Tensor, int]:
    """Compute monotonic 3D M-RoPE ``position_ids`` ``(3, 1, seq_len)`` starting at ``start_cursor``."""
    ids = input_ids_1d.tolist()
    device = input_ids_1d.device
    thw_list: list[list[int]] = []
    if image_grid_thw is not None:
        thw_list = (
            image_grid_thw.tolist()
            if isinstance(image_grid_thw, torch.Tensor)
            else [list(row) for row in image_grid_thw]
        )

    img_iter = iter(thw_list)
    pos_chunks: list[torch.Tensor] = []
    cur = int(start_cursor)
    i = 0
    n = len(ids)

    while i < n:
        if ids[i] == image_token_id:
            j = i
            while j < n and ids[j] == image_token_id:
                j += 1
            try:
                thw = next(img_iter)
            except StopIteration as exc:
                raise ValueError("More <|image_pad|> spans than image_grid_thw entries") from exc
            t_g = int(thw[0])
            h_g = int(thw[1]) // spatial_merge_size
            w_g = int(thw[2]) // spatial_merge_size
            expected = t_g * h_g * w_g
            if (j - i) != expected:
                raise ValueError(
                    f"Image token span ({j - i}) != grid ({t_g}x{h_g}x{w_g}={expected})"
                )
            t_idx = torch.arange(t_g, device=device, dtype=torch.long) + cur
            h_idx = torch.arange(h_g, device=device, dtype=torch.long) + cur
            w_idx = torch.arange(w_g, device=device, dtype=torch.long) + cur
            grid_t, grid_h, grid_w = torch.meshgrid(t_idx, h_idx, w_idx, indexing="ij")
            vis_pos = torch.stack([grid_t, grid_h, grid_w], dim=0).reshape(3, -1)
            pos_chunks.append(vis_pos)
            cur += max(int(thw[1]), int(thw[2])) // spatial_merge_size
            i = j
        else:
            j = i
            while j < n and ids[j] != image_token_id:
                j += 1
            tlen = j - i
            txt_pos = (
                torch.arange(tlen, device=device, dtype=torch.long).view(1, -1).expand(3, -1) + cur
            )
            pos_chunks.append(txt_pos)
            cur += tlen
            i = j

    if not pos_chunks:
        empty = torch.zeros((3, 1, 0), device=device, dtype=torch.long)
        return empty, start_cursor

    position_ids = torch.cat(pos_chunks, dim=1).unsqueeze(1)
    next_cursor = int(position_ids.max().item()) + 1
    return position_ids, next_cursor


def qwen4_embeds_forward(
    model: Any,
    input_ids: torch.Tensor,
    *,
    inputs_embeds: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    image_embeds: torch.Tensor | None = None,
    audio_embeds: torch.Tensor | None = None,
    image_token_id: int | None = None,
    audio_pad_token_id: int | None = None,
    position_ids: torch.Tensor | None = None,
    cache: Any = None,
    use_cache: bool = True,
    slice_last_hidden: bool = True,
) -> torch.Tensor:
    """Execute PLE-preserving ``inputs_embeds`` forward on Qwen4MoeForConditionalGeneration or mocks.

    Scatters vision and audio embeddings into ``inputs_embeds``, calls
    ``language_model(input_ids=None, inputs_embeds=inputs_embeds, ple_input_ids=input_ids, ...)``,
    and projects via ``lm_head(...)``.
    """
    split = resolve_qwen4_split_lm(model)
    base_owner = split[0] if split is not None else model
    embed_fn = (
        base_owner.get_input_embeddings()
        if hasattr(base_owner, "get_input_embeddings")
        else model.get_input_embeddings()
    )

    if inputs_embeds is None:
        inputs_embeds = embed_fn(input_ids).clone()
    else:
        inputs_embeds = inputs_embeds.clone()

    resolved_img_tok_id = (
        int(image_token_id)
        if image_token_id is not None
        else int(getattr(getattr(model, "config", None), "image_token_id", 151655))
    )
    if image_embeds is None and pixel_values is not None:
        img_feat_fn = getattr(base_owner, "get_image_features", None) or getattr(
            model, "get_image_features", None
        )
        if img_feat_fn is not None:
            feat_kwargs: dict[str, Any] = {"pixel_values": pixel_values}
            if image_grid_thw is not None:
                feat_kwargs["image_grid_thw"] = image_grid_thw
            if supports_kwarg(img_feat_fn, "return_dict"):
                feat_kwargs["return_dict"] = True
            vis_out = img_feat_fn(**feat_kwargs)
            pool = getattr(vis_out, "pooler_output", vis_out)
            image_embeds = torch.cat(pool, dim=0) if isinstance(pool, (list, tuple)) else pool

    if image_embeds is not None:
        img_mask = input_ids == resolved_img_tok_id
        n_img = int(img_mask.sum().item())
        if n_img > 0 and n_img == int(image_embeds.shape[0]):
            inputs_embeds[img_mask] = image_embeds.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )

    if audio_embeds is not None and audio_pad_token_id is not None:
        aud_mask = input_ids == int(audio_pad_token_id)
        n_aud = int(aud_mask.sum().item())
        if n_aud > 0:
            flat_aud = audio_embeds.reshape(-1, audio_embeds.shape[-1]).to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            if flat_aud.shape[0] != n_aud:
                raise ValueError(
                    f"audio_pad count ({n_aud}) != audio_embeds count ({flat_aud.shape[0]})"
                )
            inputs_embeds[aud_mask] = flat_aud

    if split is not None:
        base_owner, lm, lm_head = split
        pos = position_ids
        if pos is None and pixel_values is not None and image_grid_thw is not None:
            if hasattr(base_owner, "get_rope_index"):
                try:
                    pos, _ = base_owner.get_rope_index(input_ids, image_grid_thw=image_grid_thw)
                except Exception:
                    pos = None
            if pos is None:
                vis_cfg = getattr(getattr(model, "config", None), "vision_config", None)
                sm = int(getattr(vis_cfg, "spatial_merge_size", 2))
                pos, _ = build_incremental_mrope_position_ids(
                    input_ids[0],
                    image_grid_thw=image_grid_thw,
                    image_token_id=resolved_img_tok_id,
                    spatial_merge_size=sm,
                    start_cursor=0,
                )

        lm_kwargs: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            **cache_kwarg_for_fn(lm, cache),
        }
        if supports_kwarg(lm, "ple_input_ids"):
            lm_kwargs["ple_input_ids"] = input_ids
        if pos is not None:
            lm_kwargs["position_ids"] = pos
        lm_out = lm(**lm_kwargs)
        hs = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
        if slice_last_hidden:
            hs = hs[:, -1:, :]
        return lm_head(hs)

    fwd_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "inputs_embeds": inputs_embeds,
        "use_cache": use_cache,
        **cache_kwarg_for_fn(model, cache),
    }
    if position_ids is not None:
        fwd_kwargs["position_ids"] = position_ids
    if pixel_values is not None and image_embeds is None:
        fwd_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None and image_embeds is None:
        fwd_kwargs["image_grid_thw"] = image_grid_thw
    if slice_last_hidden and supports_kwarg(model, "logits_to_keep"):
        fwd_kwargs["logits_to_keep"] = 1
    out = model(**fwd_kwargs)
    logits = out.logits
    return logits[:, -1:, :] if slice_last_hidden and logits.shape[1] > 1 else logits


@torch.no_grad()
def verify_ple_inputs_embeds_parity(
    model: Any,
    tokenizer: Any,
    *,
    prompt_text: str = "<|im_start|>user\nSummarize the audio and image context concisely.<|im_end|>\n<|im_start|>assistant\n",
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    audio_embeds: torch.Tensor | None = None,
    audio_pad_token_id: int | None = None,
    cosine_threshold: float = 0.999,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Verify Qwen4 PLE/N-gram logits parity between ``input_ids`` and split ``language_model + ple_input_ids``."""
    if device is None:
        ref_param = next((p for p in model.parameters()), None)
        target_dev = ref_param.device if ref_param is not None else torch.device("cpu")
    else:
        target_dev = torch.device(device)

    enc = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
    input_ids = enc["input_ids"].to(target_dev)
    pv_dev = pixel_values.to(target_dev) if pixel_values is not None else None
    thw_dev = image_grid_thw.to(target_dev) if image_grid_thw is not None else None

    kwargs_a: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if pv_dev is not None:
        kwargs_a["pixel_values"] = pv_dev
    if thw_dev is not None:
        kwargs_a["image_grid_thw"] = thw_dev

    out_a = model(**kwargs_a)
    logits_a = out_a.logits[:, -1, :].float()

    split = resolve_qwen4_split_lm(model)
    used_split_lm = split is not None
    both_accepted = True
    try:
        logits_b_3d = qwen4_embeds_forward(
            model,
            input_ids,
            pixel_values=pv_dev,
            image_grid_thw=thw_dev,
            audio_embeds=audio_embeds,
            audio_pad_token_id=audio_pad_token_id,
            cache=None,
            use_cache=False,
            slice_last_hidden=True,
        )
        logits_b = logits_b_3d[:, -1, :].float()
    except Exception as exc:
        both_accepted = False
        return {
            "passed": False,
            "both_ids_and_embeds_accepted": False,
            "used_split_language_model": used_split_lm,
            "error": str(exc),
            "cosine_sim": 0.0,
            "logits_mae": float("inf"),
            "cosine_threshold": float(cosine_threshold),
            "no_input_ids_cosine_sim": None,
            "requires_input_ids_for_ple": True,
        }

    cos_ab = float(F.cosine_similarity(logits_a, logits_b, dim=-1).mean().item())
    mae_ab = float((logits_a - logits_b).abs().mean().item())

    cos_ac: float | None = None
    requires_ids = False
    try:
        base_owner = split[0] if split is not None else model
        embed_layer = (
            base_owner.get_input_embeddings()
            if hasattr(base_owner, "get_input_embeddings")
            else model.get_input_embeddings()
        )
        raw_embeds = embed_layer(input_ids).clone()
        kwargs_c: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": raw_embeds,
            "use_cache": False,
        }
        if pv_dev is not None:
            kwargs_c["pixel_values"] = pv_dev
        if thw_dev is not None:
            kwargs_c["image_grid_thw"] = thw_dev
        out_c = model(**kwargs_c)
        logits_c = out_c.logits[:, -1, :].float()
        cos_ac = float(F.cosine_similarity(logits_a, logits_c, dim=-1).mean().item())
        requires_ids = cos_ac < float(cosine_threshold) and cos_ab >= float(cosine_threshold)
    except Exception:
        requires_ids = cos_ab >= float(cosine_threshold)

    return {
        "passed": bool(cos_ab >= float(cosine_threshold)),
        "both_ids_and_embeds_accepted": both_accepted,
        "used_split_language_model": used_split_lm,
        "cosine_sim": round(cos_ab, 6),
        "logits_mae": round(mae_ab, 6),
        "cosine_threshold": float(cosine_threshold),
        "no_input_ids_cosine_sim": round(cos_ac, 6) if cos_ac is not None else None,
        "requires_input_ids_for_ple": bool(requires_ids),
    }
