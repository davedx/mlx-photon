"""Pluggable attention backends, dispatch metadata, and exact FLOP accounting.

Available backends:
- `"mlx_sdpa"`: Upstream `mx.fast.scaled_dot_product_attention` (current default for dense attention).
- `"varlen_block"`: Packed variable-length / document-mask attention via block-diagonal causal mask
  on MLX SDPA / masked attention (current default for `flash_attention_varlen` and `flash_attention_docmask`).
- `"ref_fp32"`: Explicit MLX `float32` reference attention (accurate oracle for large shapes).
- `"nax"`: Reserved hook for fused Metal 4 NAX FlashAttention-2 backward & varlen kernels.
"""

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import numpy as np

from .reference import reference_attention_mlx_fp32, reference_attention_varlen_mlx_fp32


@dataclass(frozen=True)
class DispatchInfo:
    """Telemetry returned when `return_info=True`."""

    backend: str
    reason: str
    is_varlen: bool
    causal: bool
    window_size: int
    head_dim: int
    gqa_factor: int
    dtype: str
    active_pairs: int
    algo_flops_fwd: int
    algo_flops_bwd: int
    flash_flops_bwd: int


def count_active_pairs_dense(B: int, Tq: int, Tk: int, causal: bool = True, window_size: int = -1) -> int:
    """Exact number of unmasked `(query, key)` pairs across batch `B`."""
    if not causal and (window_size is None or window_size <= 0):
        return int(B * Tq * Tk)
    q_off = Tk - Tq if causal else 0
    total_per_seq = 0
    w = window_size if (window_size is not None and window_size > 0) else None
    for i in range(Tq):
        pos = i + q_off
        hi = min(Tk - 1, pos) if causal else (min(Tk - 1, pos + w - 1) if w is not None else Tk - 1)
        lo = max(0, pos - w + 1) if w is not None else 0
        if hi >= lo:
            total_per_seq += hi - lo + 1
    return int(B * total_per_seq)


def count_active_pairs_varlen(
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    causal: bool = True,
    window_size: int = -1,
) -> int:
    """Exact number of unmasked `(query, key)` pairs across all packed documents."""
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    total = 0
    for i in range(len(cu_q) - 1):
        lq = int(cu_q[i + 1] - cu_q[i])
        lk = int(cu_k[i + 1] - cu_k[i])
        if lq > 0 and lk > 0:
            total += count_active_pairs_dense(1, lq, lk, causal=causal, window_size=window_size)
    return int(total)


def attention_flops(active_pairs: int, Hq: int, D: int, Dv: Optional[int] = None) -> tuple[int, int, int]:
    """Return `(algo_fwd, algo_bwd, flash_bwd)` FLOPs for `active_pairs` unmasked (q, k) pairs.

    - `algo_fwd`  = 2 * pairs * Hq * (D + Dv)   [QK^T + PV]
    - `algo_bwd`  = 2 * pairs * Hq * (2*D + 2*Dv) = 4 * pairs * Hq * (D + Dv)  [dV, dP, dQ, dK]
    - `flash_bwd` = algo_bwd + 2 * pairs * Hq * D  [includes 1x QK^T recomputation, = 2.5x fwd when D==Dv]
    """
    dv = D if Dv is None else Dv
    fwd = 2 * active_pairs * Hq * (D + dv)
    bwd_algo = 4 * active_pairs * Hq * (D + dv)
    bwd_flash = bwd_algo + 2 * active_pairs * Hq * D
    return int(fwd), int(bwd_algo), int(bwd_flash)


def available_backends() -> list[str]:
    """List backend identifiers currently usable for `flash_attention` / `flash_attention_varlen`."""
    from .hw import has_metal4_nax

    out = ["auto", "mlx_sdpa", "varlen_block", "ref_fp32"]
    if has_metal4_nax():
        out.insert(1, "nax")
    return out


def compute_lse_mlx(
    q: mx.array,
    k: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    mask: Optional[mx.array] = None,
) -> mx.array:
    """Compute exact fp32 natural log-sum-exp `[B, Hq, Tq]` (used when `return_lse=True` on mlx_sdpa)."""
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    _, Hq, Tq, _ = qf.shape
    Hkv = kf.shape[1]
    Tk = kf.shape[2]
    rep = Hq // Hkv
    if rep > 1:
        kf = mx.repeat(kf, rep, axis=1)
    s = (qf @ kf.transpose(0, 1, 3, 2)) * scale
    if causal or (window_size is not None and window_size > 0):
        q_off = Tk - Tq if causal else 0
        rows = mx.arange(Tq, dtype=mx.int32)[:, None] + q_off
        cols = mx.arange(Tk, dtype=mx.int32)[None, :]
        allow = mx.ones((Tq, Tk), dtype=mx.bool_)
        if causal:
            allow = allow & (rows >= cols)
        if window_size is not None and window_size > 0:
            allow = allow & ((rows - cols) < window_size)
            if not causal:
                allow = allow & ((cols - rows) < window_size)
        s = mx.where(allow, s, -mx.inf)
    if mask is not None:
        if mask.dtype == mx.bool_:
            s = mx.where(mask, s, -mx.inf)
        else:
            s = s + mask.astype(mx.float32)
    return mx.logsumexp(s, axis=-1)


def run_dense_mlx_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    mask: Optional[mx.array] = None,
    return_lse: bool = False,
):
    """Execute dense attention via upstream `mx.fast.scaled_dot_product_attention`."""
    B, Hq, Tq, _ = q.shape
    Tk = k.shape[2]
    Dv = v.shape[-1]
    if B == 0 or Tq == 0 or Tk == 0:
        out = mx.zeros((B, Hq, Tq, Dv), dtype=q.dtype)
        if return_lse:
            return out, mx.full((B, Hq, Tq), -mx.inf, dtype=mx.float32)
        return out

    has_win = window_size is not None and 0 < window_size < max(Tq, Tk)
    eff_win = int(window_size) if has_win else -1

    # Guard upstream MLX 0.32.5 bug: for very small Tq (<= 8), MLX's SDPA dispatches to its
    # decode vector kernel which does not save LSE and raises RuntimeError on backward VJP.
    if Tq <= 8:
        out = reference_attention_mlx_fp32(q, k, v, scale=scale, causal=causal, window_size=eff_win, mask=mask)
        if return_lse:
            lse = compute_lse_mlx(q, k, scale=scale, causal=causal, window_size=eff_win, mask=mask)
            return out, lse
        return out

    if mask is None and causal and not has_win:
        sdpa_mask = "causal"
    elif mask is None and not causal and not has_win:
        sdpa_mask = None
    elif mask is None and has_win and causal:
        # Build explicit bool mask when window_size > 0 so backward VJP works across MLX 0.32.x.
        q_off = Tk - Tq
        rows = mx.arange(Tq, dtype=mx.int32)[:, None] + q_off
        cols = mx.arange(Tk, dtype=mx.int32)[None, :]
        sdpa_mask = (rows >= cols) & ((rows - cols) < eff_win)
    elif mask is None and has_win and not causal:
        rows = mx.arange(Tq, dtype=mx.int32)[:, None]
        cols = mx.arange(Tk, dtype=mx.int32)[None, :]
        sdpa_mask = ((rows - cols) < eff_win) & ((cols - rows) < eff_win)
    else:
        # Explicit user mask combined with optional causal/window constraints
        if causal or has_win:
            q_off = Tk - Tq if causal else 0
            rows = mx.arange(Tq, dtype=mx.int32)[:, None] + q_off
            cols = mx.arange(Tk, dtype=mx.int32)[None, :]
            allow = mx.ones((Tq, Tk), dtype=mx.bool_)
            if causal:
                allow = allow & (rows >= cols)
            if has_win:
                allow = allow & ((rows - cols) < eff_win)
                if not causal:
                    allow = allow & ((cols - rows) < eff_win)
            if mask.dtype == mx.bool_:
                sdpa_mask = allow & mask
            else:
                sdpa_mask = mx.where(allow, mask.astype(q.dtype), mx.array(-mx.inf, dtype=q.dtype))
        else:
            sdpa_mask = mask

    # Guard rows with zero unmasked keys (e.g. Tq > Tk with causal=True) against softmax(-inf) NaN
    if isinstance(sdpa_mask, mx.array) and sdpa_mask.dtype == mx.bool_:
        row_has_key = mx.any(sdpa_mask, axis=-1, keepdims=True)
        col0 = mx.arange(Tk, dtype=mx.int32) == 0
        safe_mask = mx.where(row_has_key, sdpa_mask, col0)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=safe_mask)
        out = mx.where(row_has_key, out, mx.zeros_like(out))
    elif sdpa_mask == "causal" and Tq > Tk:
        q_off = Tk - Tq
        rows = mx.arange(Tq, dtype=mx.int32)[:, None] + q_off
        cols = mx.arange(Tk, dtype=mx.int32)[None, :]
        allow = rows >= cols
        row_has_key = mx.any(allow, axis=-1, keepdims=True)
        safe_mask = mx.where(row_has_key, allow, cols == 0)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=safe_mask)
        out = mx.where(row_has_key, out, mx.zeros_like(out))
    else:
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=sdpa_mask)
    if return_lse:
        lse = compute_lse_mlx(q, k, scale=scale, causal=causal, window_size=eff_win, mask=mask)
        return out, lse
    return out


def _cu_seqlens_to_doc_ids_and_pos(cu_seqlens: np.ndarray, total: int) -> tuple[np.ndarray, np.ndarray]:
    """Map `[total]` packed positions to `(doc_id, local_pos)` with `-1` for padding tail."""
    doc_ids = np.full((total,), -1, dtype=np.int32)
    local_pos = np.zeros((total,), dtype=np.int32)
    for d in range(len(cu_seqlens) - 1):
        s, e = int(cu_seqlens[d]), int(cu_seqlens[d + 1])
        if e > s:
            doc_ids[s:e] = d
            local_pos[s:e] = np.arange(e - s, dtype=np.int32)
    return doc_ids, local_pos


def run_varlen_block(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    """Default packed-varlen backend (block-diagonal mask over MLX SDPA) until NAX varlen lands.

    Guarantees exact zero cross-document leakage, supports arbitrary `cu_seqlens` (including
    1-token docs, empty docs, asymmetric `cu_q != cu_k`, and padding tails), and differentiates
    cleanly through `mx.value_and_grad` and `@mx.compile`.
    """
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    total_q, Hq, D = q.shape
    total_k = k.shape[0]
    Dv = v.shape[-1]

    doc_q, pos_q = _cu_seqlens_to_doc_ids_and_pos(cu_q, total_q)
    doc_k, pos_k = _cu_seqlens_to_doc_ids_and_pos(cu_k, total_k)

    # Per-sequence key-minus-query offset for lower-right causal alignment when lq != lk
    seq_off_q = np.zeros((total_q,), dtype=np.int32)
    for d in range(len(cu_q) - 1):
        qs, qe = int(cu_q[d]), int(cu_q[d + 1])
        ks, ke = int(cu_k[d]), int(cu_k[d + 1])
        if qe > qs and ke > ks and causal:
            seq_off_q[qs:qe] = (ke - ks) - (qe - qs)

    same_doc = (doc_q[:, None] >= 0) & (doc_q[:, None] == doc_k[None, :])
    rel = (pos_q + seq_off_q)[:, None] - pos_k[None, :]
    allow_np = same_doc
    if causal:
        allow_np = allow_np & (rel >= 0)
    if window_size is not None and window_size > 0:
        allow_np = allow_np & (rel < window_size)
        if not causal:
            allow_np = allow_np & ((-rel) < window_size)

    # Guard completely masked rows (padding tail or empty key seq): let row attend to dummy col 0
    # during SDPA to prevent NaN from softmax(-inf), then zero out its output & gradient via row mask!
    row_has_key = allow_np.any(axis=1)
    safe_allow_np = allow_np.copy()
    if total_k > 0 and not np.all(row_has_key):
        safe_allow_np[~row_has_key, 0] = True

    if total_q == 0 or total_k == 0:
        out = mx.zeros((total_q, Hq, Dv), dtype=q.dtype)
        if return_lse:
            return out, mx.full((Hq, total_q), -mx.inf, dtype=mx.float32)
        return out

    # [total, H, D] -> [1, H, total, D]
    q4 = q.transpose(1, 0, 2)[None, ...]
    k4 = k.transpose(1, 0, 2)[None, ...]
    v4 = v.transpose(1, 0, 2)[None, ...]
    mask_arr = mx.array(safe_allow_np)[None, None, :, :]

    out4 = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=scale, mask=mask_arr)
    row_keep = mx.array(row_has_key)[None, None, :, None]
    out4 = mx.where(row_keep, out4, mx.zeros_like(out4))
    out = out4[0].transpose(1, 0, 2)

    if return_lse:
        true_mask = mx.array(allow_np)[None, None, :, :]
        lse4 = compute_lse_mlx(q4, k4, scale=scale, causal=False, window_size=-1, mask=true_mask)
        return out, lse4[0]
    return out


def run_varlen_tiles_block(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    q_tiles: mx.array,
    k_tiles: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    """Pure-MLX, `@mx.compile`-safe packed varlen fallback consuming dynamic `(q_tiles, k_tiles)`.

    Reconstructs exact document boundaries strictly inside MLX (zero `np.array` calls, zero host
    syncs) from `q_tiles [Nt, 5]` rows `(qs, qe, ks, ke, local_tile_start)` where each active
    document has one `local_tile_start == 0` entry and padded dummy tiles have `qs == qe == 0`.
    """
    _ = k_tiles  # document spans are completely specified by q_tiles' (qs, qe, ks, ke)
    total_q, Hq, _ = q.shape
    total_k = k.shape[0]
    Dv = v.shape[-1]
    if total_q == 0 or total_k == 0:
        out = mx.zeros((total_q, Hq, Dv), dtype=q.dtype)
        if return_lse:
            return out, mx.full((Hq, total_q), -mx.inf, dtype=mx.float32)
        return out

    qt = q_tiles.reshape(-1, 5).astype(mx.int32)
    qs = qt[:, 0]
    qe = qt[:, 1]
    ks = qt[:, 2]
    ke = qt[:, 3]
    loc = qt[:, 4]

    # One canonical entry per active document (dummy rows have qs == qe == 0; pad tails have ks == ke == 0)
    active = (qe > qs) & (ke > ks) & (loc == 0)
    t_idx = mx.arange(total_q, dtype=mx.int32)
    s_idx = mx.arange(total_k, dtype=mx.int32)

    in_q = active[:, None] & (t_idx[None, :] >= qs[:, None]) & (t_idx[None, :] < qe[:, None])
    in_k = active[:, None] & (s_idx[None, :] >= ks[:, None]) & (s_idx[None, :] < ke[:, None])

    # Because documents are disjoint, every (t, s) dot product is exact 0.0 or 1.0
    same_doc = (in_q.astype(mx.float32).T @ in_k.astype(mx.float32)) > 0.5

    in_q_i = in_q.astype(mx.int32)
    in_k_i = in_k.astype(mx.int32)
    doc_qs = mx.sum(in_q_i * qs[:, None], axis=0)
    doc_qe = mx.sum(in_q_i * qe[:, None], axis=0)
    doc_ks_q = mx.sum(in_q_i * ks[:, None], axis=0)
    doc_ke_q = mx.sum(in_q_i * ke[:, None], axis=0)
    doc_ks_s = mx.sum(in_k_i * ks[:, None], axis=0)

    pos_q = t_idx - doc_qs
    pos_k = s_idx - doc_ks_s
    seq_off_q = ((doc_ke_q - doc_ks_q) - (doc_qe - doc_qs)) if causal else mx.zeros_like(pos_q)
    rel = (pos_q + seq_off_q)[:, None] - pos_k[None, :]

    allow = same_doc
    if causal:
        allow = allow & (rel >= 0)
    if window_size is not None and window_size > 0:
        allow = allow & (rel < window_size)
        if not causal:
            allow = allow & ((-rel) < window_size)

    row_has_key = mx.any(allow, axis=-1, keepdims=True)
    col0 = s_idx[None, :] == 0
    safe_allow = mx.where(row_has_key, allow, col0)

    q4 = q.transpose(1, 0, 2)[None, ...]
    k4 = k.transpose(1, 0, 2)[None, ...]
    v4 = v.transpose(1, 0, 2)[None, ...]
    mask4 = safe_allow[None, None, :, :]

    if total_q <= 8:
        out4 = reference_attention_mlx_fp32(q4, k4, v4, scale=scale, causal=False, window_size=-1, mask=mask4)
    else:
        out4 = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=scale, mask=mask4)
    out4 = mx.where(row_has_key[None, None, :, :], out4, mx.zeros_like(out4))
    out = out4[0].transpose(1, 0, 2)

    if return_lse:
        lse4 = compute_lse_mlx(q4, k4, scale=scale, causal=False, window_size=-1, mask=allow[None, None, :, :])
        return out, lse4[0]
    return out


def run_docmask_block(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    doc_ids: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    """Batched `[B, H, T, D]` document-masked attention via `doc_ids [B, T]` (`< 0` = padding)."""
    B, Hq, T, _ = q.shape
    Dv = v.shape[-1]
    if B == 0 or T == 0:
        out = mx.zeros((B, Hq, T, Dv), dtype=q.dtype)
        if return_lse:
            return out, mx.full((B, Hq, T), -mx.inf, dtype=mx.float32)
        return out

    eff_win = int(window_size) if (window_size is not None and 0 < window_size < T) else -1
    same_doc = (doc_ids[:, None, :, None] >= 0) & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
    rows = mx.arange(T, dtype=mx.int32)[None, None, :, None]
    cols = mx.arange(T, dtype=mx.int32)[None, None, None, :]
    allow = same_doc
    if causal:
        allow = allow & (rows >= cols)
    if eff_win > 0:
        allow = allow & ((rows - cols) < eff_win)
        if not causal:
            allow = allow & ((cols - rows) < eff_win)

    row_has_key = mx.any(allow, axis=-1, keepdims=True)
    # Guard all-masked pad rows against softmax(-inf) NaN
    col0 = cols == 0
    safe_allow = mx.where(row_has_key, allow, col0)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=safe_allow)
    out = mx.where(row_has_key, out, mx.zeros_like(out))
    if return_lse:
        lse = compute_lse_mlx(q, k, scale=scale, causal=False, window_size=-1, mask=allow)
        return out, lse
    return out


def run_dense_ref_fp32(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    mask: Optional[mx.array] = None,
    return_lse: bool = False,
):
    out = reference_attention_mlx_fp32(q, k, v, scale=scale, causal=causal, window_size=window_size, mask=mask)
    if return_lse:
        lse = compute_lse_mlx(q, k, scale=scale, causal=causal, window_size=window_size, mask=mask)
        return out, lse
    return out


def run_varlen_ref_fp32(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    out = reference_attention_varlen_mlx_fp32(
        q, k, v, cu_seqlens_q, cu_seqlens_k, scale=scale, causal=causal, window_size=window_size
    )
    if return_lse:
        _, lse = run_varlen_block(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            scale=scale, causal=causal, window_size=window_size, return_lse=True,
        )
        return out, lse
    return out
