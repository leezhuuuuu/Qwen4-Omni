"""Zero-build pure-Triton causal Conv1D kernels and short-prefill DeltaNet dispatchers.

Provides CPU-safe reference fallbacks when Triton, CUDA, or flash-linear-attention
(``fla``) are unavailable, while accelerating Qwen4-35B (30 DeltaNet layers) on GPU:
  1. Fused Triton ``causal_conv1d_update`` (``W=4``, both ``L=1`` decode and ``L>1`` stateful prefill).
  2. Fused Triton ``causal_conv1d_fn`` (``W=4``, stateless prefill conv1d + bias + SiLU).
  3. Short-prefill-only ``fused_recurrent_gated_delta_rule`` dispatch for ``1 <= T <= 128``
     (leaving ``T=1`` compiled decode untouched).
"""

from __future__ import annotations

import importlib
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

try:
    from fla.ops.gated_delta_rule import (
        fused_recurrent_gated_delta_rule as _fla_fused_recurrent_gdr,
    )

    HAS_FLA_GDR = True
except Exception:
    _fla_fused_recurrent_gdr = None
    HAS_FLA_GDR = False


def pytorch_causal_conv1d_update_ref(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Reference matching HuggingFace ``torch_causal_conv1d_update``."""
    squeeze_l = x.ndim == 2
    x_3d = x.unsqueeze(-1) if squeeze_l else x  # [B, D, L]
    w = weight.squeeze(1) if weight.ndim == 3 else weight  # [D, W]
    dtype = x_3d.dtype
    seq_len = x_3d.shape[-1]
    state_len = conv_state.shape[-1]

    cat = torch.cat([conv_state, x_3d], dim=-1).to(w.dtype)
    conv_state.copy_(cat[:, :, -state_len:].to(conv_state.dtype))
    out = F.conv1d(
        cat,
        w.unsqueeze(1),
        bias=bias.to(w.dtype) if bias is not None else None,
        padding=0,
        groups=w.shape[0],
    )
    out = out[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    out = out.to(dtype)
    return out.squeeze(-1) if squeeze_l else out


def pytorch_causal_conv1d_fn_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference matching ``causal_conv1d.causal_conv1d_fn`` (``[B, D, L]``, causal left-pad)."""
    del seq_idx
    w = weight.squeeze(1) if weight.ndim == 3 else weight  # [D, W]
    k_w = int(w.shape[-1])
    seq_len = int(x.shape[-1])
    dtype = x.dtype
    if initial_states is not None:
        cat = torch.cat([initial_states.to(w.dtype), x.to(w.dtype)], dim=-1)
        out = F.conv1d(
            cat,
            w.unsqueeze(1),
            bias=bias.to(w.dtype) if bias is not None else None,
            padding=0,
            groups=w.shape[0],
        )
        out = out[:, :, -seq_len:]
    else:
        out = F.conv1d(
            x.to(w.dtype),
            w.unsqueeze(1),
            bias=bias.to(w.dtype) if bias is not None else None,
            padding=k_w - 1,
            groups=w.shape[0],
        )
        out = out[:, :, :seq_len]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    out = out.to(dtype)
    if return_final_states or final_states_out is not None:
        st_w = int(final_states_out.shape[-1]) if final_states_out is not None else (k_w - 1)
        src = (
            torch.cat([initial_states, x], dim=-1)
            if initial_states is not None
            else F.pad(x, (max(0, st_w - seq_len), 0))
        )
        fin = src[:, :, -st_w:]
        if final_states_out is not None:
            final_states_out.copy_(fin.to(final_states_out.dtype))
            fin = final_states_out
        if return_final_states:
            return out, fin
    return out


if HAS_TRITON:

    @triton.jit
    def _causal_conv1d_update_w4_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        D: tl.constexpr,
        stride_xb,
        stride_xd,
        stride_sb,
        stride_sd,
        stride_sw,
        stride_wd,
        stride_ww,
        stride_ob,
        stride_od,
        HAS_BIAS: tl.constexpr,
        DO_SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        s_base = state_ptr + pid_b * stride_sb + offs_d * stride_sd
        s1 = tl.load(s_base + 1 * stride_sw, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * stride_sw, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_base + 3 * stride_sw, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + pid_b * stride_xb + offs_d * stride_xd, mask=mask, other=0.0).to(tl.float32)

        tl.store(s_base + 0 * stride_sw, s1, mask=mask)
        tl.store(s_base + 1 * stride_sw, s2, mask=mask)
        tl.store(s_base + 2 * stride_sw, s3, mask=mask)
        tl.store(s_base + 3 * stride_sw, x0, mask=mask)

        w_base = w_ptr + offs_d * stride_wd
        w0 = tl.load(w_base + 0 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_ww, mask=mask, other=0.0).to(tl.float32)

        acc = s1 * w0 + s2 * w1 + s3 * w2 + x0 * w3
        if HAS_BIAS:
            acc = acc + tl.load(b_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
        if DO_SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(out_ptr + pid_b * stride_ob + offs_d * stride_od, acc, mask=mask)

    @triton.jit
    def _causal_conv1d_seq_w4_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        D: tl.constexpr,
        L,
        stride_xb,
        stride_xd,
        stride_xl,
        stride_sb,
        stride_sd,
        stride_sw,
        stride_wd,
        stride_ww,
        stride_ob,
        stride_od,
        stride_ol,
        HAS_STATE: tl.constexpr,
        UPDATE_STATE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        DO_SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-build single-kernel multi-step causal Conv1D (``W=4``, arbitrary ``L>=1``)."""
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        w_base = w_ptr + offs_d * stride_wd
        w0 = tl.load(w_base + 0 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_ww, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + offs_d, mask=mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

        if HAS_STATE:
            s_base = state_ptr + pid_b * stride_sb + offs_d * stride_sd
            s0 = tl.load(s_base + 0 * stride_sw, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + 1 * stride_sw, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(s_base + 2 * stride_sw, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(s_base + 3 * stride_sw, mask=mask, other=0.0).to(tl.float32)
        else:
            s0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            s1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            s2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            s3 = tl.zeros([BLOCK_D], dtype=tl.float32)

        x_base = x_ptr + pid_b * stride_xb + offs_d * stride_xd
        o_base = out_ptr + pid_b * stride_ob + offs_d * stride_od

        for t in range(0, L):
            xt = tl.load(x_base + t * stride_xl, mask=mask, other=0.0).to(tl.float32)
            acc = s1 * w0 + s2 * w1 + s3 * w2 + xt * w3
            if HAS_BIAS:
                acc = acc + b_val
            if DO_SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(o_base + t * stride_ol, acc, mask=mask)
            s0 = s1
            s1 = s2
            s2 = s3
            s3 = xt

        if UPDATE_STATE:
            s_base = state_ptr + pid_b * stride_sb + offs_d * stride_sd
            tl.store(s_base + 0 * stride_sw, s0, mask=mask)
            tl.store(s_base + 1 * stride_sw, s1, mask=mask)
            tl.store(s_base + 2 * stride_sw, s2, mask=mask)
            tl.store(s_base + 3 * stride_sw, s3, mask=mask)


def triton_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    cache_seqlens: torch.Tensor | None = None,
    conv_state_indices: torch.Tensor | None = None,
    **_kwargs: Any,
) -> torch.Tensor:
    """Fused Triton replacement for ``causal_conv1d_update`` (``B, D, L``, ``W=4``) with CPU fallback."""
    squeeze_l = x.ndim == 2
    w = weight.squeeze(1) if weight.ndim == 3 else weight

    if (
        not HAS_TRITON
        or not x.is_cuda
        or torch.is_grad_enabled()
        or conv_state.shape[-1] != 4
        or w.shape[-1] != 4
        or cache_seqlens is not None
        or conv_state_indices is not None
    ):
        return pytorch_causal_conv1d_update_ref(x, conv_state, weight, bias=bias, activation=activation)

    x_2d = x if squeeze_l else (x.squeeze(-1) if x.shape[-1] == 1 else None)
    if x_2d is not None:
        bsz, dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        out = torch.empty((bsz, dim), device=x_2d.device, dtype=x_2d.dtype)
        block_d = 256
        grid = (bsz, (dim + block_d - 1) // block_d)
        _causal_conv1d_update_w4_kernel[grid](
            x_2d,
            conv_state,
            w,
            bias if bias is not None else x_2d,
            out,
            D=dim,
            stride_xb=x_2d.stride(0),
            stride_xd=x_2d.stride(1),
            stride_sb=conv_state.stride(0),
            stride_sd=conv_state.stride(1),
            stride_sw=conv_state.stride(2),
            stride_wd=w.stride(0),
            stride_ww=w.stride(1),
            stride_ob=out.stride(0),
            stride_od=out.stride(1),
            HAS_BIAS=(bias is not None),
            DO_SILU=(activation in ("silu", "swish")),
            BLOCK_D=block_d,
        )
        return out if squeeze_l else out.unsqueeze(-1)

    bsz, dim, seq_len = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if x.stride(1) == 1:
        out = torch.empty((bsz, seq_len, dim), device=x.device, dtype=x.dtype).transpose(1, 2)
    else:
        out = torch.empty((bsz, dim, seq_len), device=x.device, dtype=x.dtype)
    block_d = 64
    grid = (bsz, (dim + block_d - 1) // block_d)
    _causal_conv1d_seq_w4_kernel[grid](
        x,
        conv_state,
        w,
        bias if bias is not None else x,
        out,
        D=dim,
        L=seq_len,
        stride_xb=x.stride(0),
        stride_xd=x.stride(1),
        stride_xl=x.stride(2),
        stride_sb=conv_state.stride(0),
        stride_sd=conv_state.stride(1),
        stride_sw=conv_state.stride(2),
        stride_wd=w.stride(0),
        stride_ww=w.stride(1),
        stride_ob=out.stride(0),
        stride_od=out.stride(1),
        stride_ol=out.stride(2),
        HAS_STATE=True,
        UPDATE_STATE=True,
        HAS_BIAS=(bias is not None),
        DO_SILU=(activation in ("silu", "swish")),
        BLOCK_D=block_d,
    )
    return out


def triton_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = None,
    max_seq_len: int = 192,
    **_kwargs: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton replacement for ``causal_conv1d_fn`` (``[B, D, L]``, ``W=4``) with CPU fallback."""
    w = weight.squeeze(1) if weight.ndim == 3 else weight
    if (
        not HAS_TRITON
        or not x.is_cuda
        or torch.is_grad_enabled()
        or x.ndim != 3
        or int(x.shape[-1]) > int(max_seq_len)
        or w.shape[-1] != 4
        or seq_idx is not None
        or initial_states is not None
        or return_final_states
        or final_states_out is not None
    ):
        return pytorch_causal_conv1d_fn_ref(
            x,
            weight,
            bias=bias,
            seq_idx=seq_idx,
            initial_states=initial_states,
            return_final_states=return_final_states,
            final_states_out=final_states_out,
            activation=activation,
        )

    bsz, dim, seq_len = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if x.stride(1) == 1:
        out = torch.empty((bsz, seq_len, dim), device=x.device, dtype=x.dtype).transpose(1, 2)
    else:
        out = torch.empty((bsz, dim, seq_len), device=x.device, dtype=x.dtype)
    block_d = 64
    grid = (bsz, (dim + block_d - 1) // block_d)
    _causal_conv1d_seq_w4_kernel[grid](
        x,
        x,
        w,
        bias if bias is not None else x,
        out,
        D=dim,
        L=seq_len,
        stride_xb=x.stride(0),
        stride_xd=x.stride(1),
        stride_xl=x.stride(2),
        stride_sb=0,
        stride_sd=0,
        stride_sw=0,
        stride_wd=w.stride(0),
        stride_ww=w.stride(1),
        stride_ob=out.stride(0),
        stride_od=out.stride(1),
        stride_ol=out.stride(2),
        HAS_STATE=False,
        UPDATE_STATE=False,
        HAS_BIAS=(bias is not None),
        DO_SILU=(activation in ("silu", "swish")),
        BLOCK_D=block_d,
    )
    return out


def make_fast_gated_delta_rule_wrapper(
    orig_fn: Any,
    *,
    short_prefill_threshold: int = 128,
) -> Any:
    """Wrap ``torch_chunk_gated_delta_rule`` to use FLA ``fused_recurrent_gated_delta_rule`` for short prefills."""

    def _wrapped_chunk_gdr(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_len = int(query.shape[1])
        if (
            HAS_FLA_GDR
            and _fla_fused_recurrent_gdr is not None
            and query.is_cuda
            and cu_seqlens is None
            and not torch.is_grad_enabled()
            and 1 <= seq_len <= int(short_prefill_threshold)
        ):
            h_k = int(query.shape[2])
            h_v = int(value.shape[2])
            q_in, k_in = query, key
            if h_k != h_v:
                rep = h_v // h_k
                q_in = query.repeat_interleave(rep, dim=2)
                k_in = key.repeat_interleave(rep, dim=2)
            st_in = initial_state.clone() if initial_state is not None else None
            out, st_out = _fla_fused_recurrent_gdr(
                q_in,
                k_in,
                value,
                g=g,
                beta=beta,
                initial_state=st_in,
                output_final_state=bool(output_final_state),
                use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
            )
            return out, (st_out if output_final_state else None)
        return orig_fn(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    return _wrapped_chunk_gdr


def configure_deltanet_torch_compile(recompile_limit: int = 8) -> dict[str, Any]:
    """Bound ``torch._dynamo.config.recompile_limit`` for multi-layer DeltaNet models."""
    applied: dict[str, Any] = {}
    try:
        dyn_cfg = torch._dynamo.config
        if hasattr(dyn_cfg, "recompile_limit"):
            dyn_cfg.recompile_limit = int(recompile_limit)
            applied["recompile_limit"] = int(dyn_cfg.recompile_limit)
    except Exception as exc:
        applied["error"] = str(exc)
    return applied


def patch_transformers_deltanet_fast_kernels(
    *,
    short_prefill_threshold: int = 128,
    patch_gdr: bool = True,
    patch_conv1d_fn: bool = True,
    enable_hf_fast_path: bool = False,
    configure_dynamo: bool = True,
) -> list[str]:
    """Runtime-patch Qwen3.5 / Qwen4 DeltaNet modules with Triton causal Conv1D and short-prefill FLA kernels."""
    if configure_dynamo:
        configure_deltanet_torch_compile(recompile_limit=8)

    patched: list[str] = []
    candidate_modules = (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.qwen3_next.modeling_qwen3_next",
    )
    for mod_name in candidate_modules:
        try:
            mod: Any = importlib.import_module(mod_name)
        except Exception:
            continue
        changed = False
        if hasattr(mod, "causal_conv1d_update"):
            mod.causal_conv1d_update = triton_causal_conv1d_update
            changed = True
        if patch_conv1d_fn and hasattr(mod, "causal_conv1d_fn"):
            mod.causal_conv1d_fn = triton_causal_conv1d_fn
            changed = True
        if enable_hf_fast_path and hasattr(mod, "is_fast_path_available"):
            mod.is_fast_path_available = True
        if patch_gdr and HAS_FLA_GDR and hasattr(mod, "torch_chunk_gated_delta_rule"):
            orig_fn = getattr(mod, "_orig_torch_chunk_gated_delta_rule", mod.torch_chunk_gated_delta_rule)
            setattr(mod, "_orig_torch_chunk_gated_delta_rule", orig_fn)
            mod.torch_chunk_gated_delta_rule = make_fast_gated_delta_rule_wrapper(
                orig_fn, short_prefill_threshold=short_prefill_threshold
            )
            changed = True
        if changed:
            patched.append(mod_name)
    return patched


def patch_transformers_causal_conv1d() -> list[str]:
    """Backwards-compatible alias applying DeltaNet fast kernels."""
    return patch_transformers_deltanet_fast_kernels(
        short_prefill_threshold=128,
        patch_gdr=True,
        configure_dynamo=True,
    )
