"""Public API for `mlx-photon`: dense, packed varlen, and batched doc-mask attention."""

from typing import Optional

import mlx.core as mx
import numpy as np

from .backends import (
    DispatchInfo,
    attention_flops,
    count_active_pairs_dense,
    count_active_pairs_varlen,
    run_dense_mlx_sdpa,
    run_dense_ref_fp32,
    run_docmask_block,
    run_varlen_block,
    run_varlen_ref_fp32,
)
from .nax_backend import (
    can_use_nax,
    run_dense_nax,
    run_docmask_nax,
    run_varlen_nax,
    try_doc_ids_to_varlen_tiles,
)


def _validate_dense_inputs(q: mx.array, k: mx.array, v: mx.array, window_size: int) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, T, D] inputs, got q={q.shape}, k={k.shape}, v={v.shape}")
    B, Hq, Tq, D = q.shape
    Bk, Hkv, Tk, Dk = k.shape
    Bv, Hvv, Tv, Dv = v.shape
    if B != Bk or B != Bv:
        raise ValueError(f"Batch mismatch: q={B}, k={Bk}, v={Bv}")
    if Tk != Tv:
        raise ValueError(f"KV sequence length mismatch: k={Tk}, v={Tv}")
    if D != Dk:
        raise ValueError(f"Head dim mismatch: q={D}, k={Dk}")
    if Hkv != Hvv:
        raise ValueError(f"KV head count mismatch: k={Hkv}, v={Hvv}")
    if Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"Dtype mismatch: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    if q.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"Unsupported dtype {q.dtype}; expected bfloat16, float16, or float32")
    if window_size == 0 or window_size < -1:
        raise ValueError(f"window_size must be -1 (disabled) or > 0, got {window_size}")
    return B, Hq, Hkv, Tq, Tk, D


def _validate_varlen_inputs(q: mx.array, k: mx.array, v: mx.array, cu_q, cu_k, window_size: int):
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D [total, H, D] inputs, got q={q.shape}, k={k.shape}, v={v.shape}")
    total_q, Hq, D = q.shape
    total_k, Hkv, Dk = k.shape
    total_v, Hvv, Dv = v.shape
    if total_k != total_v:
        raise ValueError(f"KV length mismatch: k={total_k}, v={total_v}")
    if D != Dk:
        raise ValueError(f"Head dim mismatch: q={D}, k={Dk}")
    if Hkv != Hvv:
        raise ValueError(f"KV head count mismatch: k={Hkv}, v={Hvv}")
    if Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"Dtype mismatch: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    if q.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"Unsupported dtype {q.dtype}; expected bfloat16, float16, or float32")
    if window_size == 0 or window_size < -1:
        raise ValueError(f"window_size must be -1 (disabled) or > 0, got {window_size}")

    cq = np.array(cu_q, dtype=np.int64).ravel()
    ck = cq if cu_k is None else np.array(cu_k, dtype=np.int64).ravel()
    if len(cq) < 2 or cq.shape != ck.shape:
        raise ValueError(f"cu_seqlens must be 1D with matching length >= 2, got {cq.shape} vs {ck.shape}")
    if cq[0] != 0 or ck[0] != 0:
        raise ValueError(f"cu_seqlens must start at 0, got q[0]={cq[0]}, k[0]={ck[0]}")
    if np.any(np.diff(cq) < 0) or np.any(np.diff(ck) < 0):
        raise ValueError("cu_seqlens must be monotonically non-decreasing")
    if cq[-1] > total_q or ck[-1] > total_k:
        raise ValueError(f"cu_seqlens endpoint ({cq[-1]}, {ck[-1]}) exceeds tensor lengths ({total_q}, {total_k})")
    return total_q, total_k, Hq, Hkv, D, Dv, cq, ck


def flash_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    mask: Optional[mx.array] = None,
    backend: str = "auto",
    return_lse: bool = False,
    return_info: bool = False,
):
    """Scaled dot-product attention `[B, Hq, Tq, D]` with pluggable Metal 4 NAX / MLX SDPA backends.

    Default `backend="auto"` routes through the active default path (currently upstream `mlx_sdpa`;
    will dispatch to fused Metal 4 NAX backward once implemented).
    """
    B, Hq, Hkv, Tq, Tk, D = _validate_dense_inputs(q, k, v, window_size)
    Dv = v.shape[-1]
    sc = (D ** -0.5) if scale is None else float(scale)

    if backend == "auto":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=mask)
        if ok_nax and D <= 96:
            chosen, reason = "nax", nax_reason
        elif ok_nax:
            chosen, reason = "mlx_sdpa", f"fallback to mlx_sdpa (dense head_dim={D} > 96; use backend='nax' to force)"
        else:
            chosen, reason = "mlx_sdpa", f"fallback to mlx_sdpa ({nax_reason})"
    elif backend in ("mlx_sdpa", "ref_fp32"):
        chosen, reason = backend, f"explicit backend='{backend}'"
    elif backend == "nax":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=mask)
        if not ok_nax:
            raise ValueError(f"backend='nax' cannot run this configuration: {nax_reason}")
        chosen, reason = "nax", f"explicit backend='nax' ({nax_reason})"
    else:
        raise ValueError(f"Unknown backend '{backend}'; expected 'auto', 'nax', 'mlx_sdpa', or 'ref_fp32'")

    if chosen == "nax":
        res = run_dense_nax(
            q, k, v, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )
    elif chosen == "mlx_sdpa":
        res = run_dense_mlx_sdpa(
            q, k, v, scale=sc, causal=causal, window_size=window_size, mask=mask, return_lse=return_lse
        )
    else:
        res = run_dense_ref_fp32(
            q, k, v, scale=sc, causal=causal, window_size=window_size, mask=mask, return_lse=return_lse
        )

    if not return_info:
        return res

    pairs = count_active_pairs_dense(B, Tq, Tk, causal=causal, window_size=window_size)
    f_fwd, f_bwd, f_flash = attention_flops(pairs, Hq, D, Dv)
    info = DispatchInfo(
        backend=chosen,
        reason=reason,
        is_varlen=False,
        causal=causal,
        window_size=window_size,
        head_dim=D,
        gqa_factor=Hq // Hkv,
        dtype=str(q.dtype),
        active_pairs=pairs,
        algo_flops_fwd=f_fwd,
        algo_flops_bwd=f_bwd,
        flash_flops_bwd=f_flash,
    )
    if return_lse:
        return res[0], res[1], info
    return res, info


def flash_attention_varlen(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    backend: str = "auto",
    return_lse: bool = False,
    return_info: bool = False,
):
    """Packed variable-length FlashAttention on `[total_q, Hq, D]`, `[total_k, Hkv, D]` tensors.

    Follows the FlashAttention-2 `cu_seqlens` interface (`cu_seqlens_q[0] == 0`, monotonic,
    `cu_seqlens_q[-1] <= total_q`). Positions in `[cu_seqlens_q[-1], total_q)` are treated as
    masked padding tail with zero output and zero gradient.
    """
    _, _, Hq, Hkv, D, Dv, cq, ck = _validate_varlen_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, window_size)
    _ = max_seqlen_q, max_seqlen_k  # reserved for NAX varlen grid sizing
    sc = (D ** -0.5) if scale is None else float(scale)

    if backend == "auto":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=None)
        if ok_nax:
            chosen, reason = "nax", f"{nax_reason} varlen"
        else:
            chosen, reason = "varlen_block", f"fallback to varlen_block ({nax_reason})"
    elif backend in ("varlen_block", "ref_fp32"):
        chosen, reason = backend, f"explicit backend='{backend}'"
    elif backend == "nax":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=None)
        if not ok_nax:
            raise ValueError(f"backend='nax' cannot run this varlen configuration: {nax_reason}")
        chosen, reason = "nax", f"explicit backend='nax' ({nax_reason} varlen)"
    else:
        raise ValueError(f"Unknown varlen backend '{backend}'; expected 'auto', 'nax', 'varlen_block', or 'ref_fp32'")

    if chosen == "nax":
        res = run_varlen_nax(
            q, k, v, cq, ck, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )
    elif chosen == "varlen_block":
        res = run_varlen_block(
            q, k, v, cq, ck, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )
    else:
        res = run_varlen_ref_fp32(
            q, k, v, cq, ck, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )

    if not return_info:
        return res

    pairs = count_active_pairs_varlen(cq, ck, causal=causal, window_size=window_size)
    f_fwd, f_bwd, f_flash = attention_flops(pairs, Hq, D, Dv)
    info = DispatchInfo(
        backend=chosen,
        reason=reason,
        is_varlen=True,
        causal=causal,
        window_size=window_size,
        head_dim=D,
        gqa_factor=Hq // Hkv,
        dtype=str(q.dtype),
        active_pairs=pairs,
        algo_flops_fwd=f_fwd,
        algo_flops_bwd=f_bwd,
        flash_flops_bwd=f_flash,
    )
    if return_lse:
        return res[0], res[1], info
    return res, info


def flash_attention_docmask(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    doc_ids: mx.array,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    backend: str = "auto",
    return_lse: bool = False,
    return_info: bool = False,
):
    """Batched `[B, H, T, D]` document-isolated attention via `doc_ids [B, T]` (`< 0` = padding)."""
    B, Hq, Hkv, Tq, Tk, D = _validate_dense_inputs(q, k, v, window_size)
    if Tq != Tk:
        raise ValueError(f"flash_attention_docmask requires Tq == Tk, got {Tq} vs {Tk}")
    if doc_ids.shape != (B, Tq):
        raise ValueError(f"doc_ids must have shape ({B}, {Tq}), got {doc_ids.shape}")
    sc = (D ** -0.5) if scale is None else float(scale)

    Dv = v.shape[-1]
    tiles_info = None
    if backend == "auto":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=None)
        if ok_nax:
            tiles_info = try_doc_ids_to_varlen_tiles(doc_ids)
        if ok_nax and tiles_info is not None:
            chosen, reason = "nax", f"{nax_reason} contiguous docmask"
        else:
            why = nax_reason if not ok_nax else "non-contiguous doc_ids"
            chosen, reason = "varlen_block", f"fallback to varlen_block ({why})"
    elif backend == "varlen_block":
        chosen, reason = "varlen_block", "explicit backend='varlen_block'"
    elif backend == "nax":
        ok_nax, nax_reason = can_use_nax(q.dtype, D, Dv, mask=None)
        if not ok_nax:
            raise ValueError(f"backend='nax' cannot run this docmask configuration: {nax_reason}")
        tiles_info = try_doc_ids_to_varlen_tiles(doc_ids)
        if tiles_info is None:
            raise ValueError("backend='nax' docmask requires contiguous document segments per batch row")
        chosen, reason = "nax", f"explicit backend='nax' ({nax_reason} contiguous docmask)"
    else:
        raise ValueError(f"Unknown docmask backend '{backend}'")

    if chosen == "nax":
        res = run_docmask_nax(
            q, k, v, tiles_info, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )
    else:
        res = run_docmask_block(
            q, k, v, doc_ids, scale=sc, causal=causal, window_size=window_size, return_lse=return_lse
        )
    if not return_info:
        return res

    # Count active pairs directly from doc_ids
    d_np = np.array(doc_ids, dtype=np.int64)
    pairs = 0
    for b in range(B):
        same = (d_np[b, :, None] >= 0) & (d_np[b, :, None] == d_np[b, None, :])
        if causal or (window_size is not None and window_size > 0):
            idx = np.arange(Tq)
            rel = idx[:, None] - idx[None, :]
            if causal:
                same &= rel >= 0
            if window_size is not None and window_size > 0:
                same &= rel < window_size
                if not causal:
                    same &= (-rel) < window_size
        pairs += int(same.sum())

    f_fwd, f_bwd, f_flash = attention_flops(pairs, Hq, D, v.shape[-1])
    info = DispatchInfo(
        backend=chosen,
        reason=reason,
        is_varlen=True,
        causal=causal,
        window_size=window_size,
        head_dim=D,
        gqa_factor=Hq // Hkv,
        dtype=str(q.dtype),
        active_pairs=pairs,
        algo_flops_fwd=f_fwd,
        algo_flops_bwd=f_bwd,
        flash_flops_bwd=f_flash,
    )
    if return_lse:
        return res[0], res[1], info
    return res, info
