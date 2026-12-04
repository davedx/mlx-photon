"""Independent ground-truth attention references (NumPy float64 analytical + MLX float32).

The NumPy float64 reference computes exact forward `(O, lse)` AND exact analytical backward
`(dQ, dK, dV)` directly in IEEE-754 double precision without invoking MLX autograd, providing
an independent oracle for catching softmax/LSE precision bugs, causal/window off-by-one errors,
GQA gradient reduction bugs, and cross-document leakage in varlen packing.
"""

from typing import Optional, Tuple

import mlx.core as mx
import numpy as np


def _to_f64(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    if x.dtype in (mx.bfloat16, mx.float16):
        return np.array(x.astype(mx.float32), copy=False).astype(np.float64)
    return np.array(x, copy=False).astype(np.float64)


def build_causal_window_mask_np(
    tq: int,
    tk: int,
    causal: bool = True,
    window_size: int = -1,
) -> np.ndarray:
    """Boolean allow-mask `[tq, tk]` matching MLX's lower-right causal & sliding-window convention."""
    q_off = tk - tq if causal else 0
    rows = np.arange(tq, dtype=np.int64)[:, None] + q_off
    cols = np.arange(tk, dtype=np.int64)[None, :]
    allow = np.ones((tq, tk), dtype=bool)
    if causal:
        allow &= rows >= cols
    if window_size is not None and window_size > 0:
        allow &= (rows - cols) < window_size
        if not causal:
            allow &= (cols - rows) < window_size
    return allow


def _sdpa_core_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float,
    allow_mask: Optional[np.ndarray] = None,
    add_mask: Optional[np.ndarray] = None,
    do: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Core float64 attention forward + optional analytical backward on `[B, Hq, Tq, D]` / `[B, Hkv, Tk, D]`."""
    B, Hq, Tq, D = q.shape
    _, Hkv, Tk, Dv = v.shape
    assert Hq % Hkv == 0, f"Hq={Hq} must be divisible by Hkv={Hkv}"
    gqa = Hq // Hkv

    k_exp = np.repeat(k, gqa, axis=1) if gqa > 1 else k
    v_exp = np.repeat(v, gqa, axis=1) if gqa > 1 else v

    # S: [B, Hq, Tq, Tk]
    s = np.matmul(q, np.swapaxes(k_exp, -2, -1)) * scale
    if allow_mask is not None:
        s = np.where(allow_mask, s, -np.inf)
    if add_mask is not None:
        s = s + add_mask

    # Numerically stable softmax + LSE, guarding all-masked rows (return O=0, LSE=-inf, grad=0)
    row_max = np.max(s, axis=-1, keepdims=True)
    all_masked = np.isneginf(row_max)
    safe_max = np.where(all_masked, 0.0, row_max)
    exp_s = np.where(all_masked, 0.0, np.exp(s - safe_max))
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    safe_sum = np.where(all_masked, 1.0, sum_exp)
    p = np.where(all_masked, 0.0, exp_s / safe_sum)
    lse = np.where(all_masked[..., 0], -np.inf, safe_max[..., 0] + np.log(safe_sum[..., 0]))
    out = np.matmul(p, v_exp)

    if do is None:
        return out, lse, None, None, None

    # Exact analytical FlashAttention backward equations in float64:
    #   D_i = sum_d (O_id * dO_id)
    #   dV  = P^T @ dO
    #   dP  = dO @ V^T
    #   dS  = scale * P * (dP - D_i)
    #   dQ  = dS @ K
    #   dK  = dS^T @ Q
    delta = np.sum(out * do, axis=-1, keepdims=True)
    dv_exp = np.matmul(np.swapaxes(p, -2, -1), do)
    dp = np.matmul(do, np.swapaxes(v_exp, -2, -1))
    ds = scale * p * (dp - delta)
    ds = np.where(all_masked, 0.0, ds)
    dq = np.matmul(ds, k_exp)
    dk_exp = np.matmul(np.swapaxes(ds, -2, -1), q)

    if gqa > 1:
        dk = dk_exp.reshape(B, Hkv, gqa, Tk, D).sum(axis=2)
        dv = dv_exp.reshape(B, Hkv, gqa, Tk, Dv).sum(axis=2)
    else:
        dk, dv = dk_exp, dv_exp
    return out, lse, dq, dk, dv


def reference_attention_fp64(
    q,
    k,
    v,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    mask=None,
    do=None,
):
    """Independent IEEE-754 float64 forward (+ analytical backward if `do` is provided).

    Shapes:
        q: `[B, Hq, Tq, D]`, k: `[B, Hkv, Tk, D]`, v: `[B, Hkv, Tk, Dv]`, do: `[B, Hq, Tq, Dv]`

    Returns:
        `(out, lse)` if `do is None`, else `(out, lse, dq, dk, dv)` as float64 numpy arrays.
    """
    q64, k64, v64 = _to_f64(q), _to_f64(k), _to_f64(v)
    do64 = _to_f64(do) if do is not None else None
    _, _, Tq, D = q64.shape
    Tk = k64.shape[2]
    sc = (D ** -0.5) if scale is None else float(scale)

    allow = build_causal_window_mask_np(Tq, Tk, causal=causal, window_size=window_size) if (
        causal or (window_size is not None and window_size > 0)
    ) else None
    add_mask = None
    if mask is not None:
        m_np = np.array(mask, copy=False) if isinstance(mask, np.ndarray) else np.array(
            mask.astype(mx.float32) if mask.dtype in (mx.bfloat16, mx.float16) else mask,
            copy=False,
        )
        if m_np.dtype == bool:
            allow = m_np if allow is None else (allow & m_np)
        else:
            add_mask = m_np.astype(np.float64)

    out, lse, dq, dk, dv = _sdpa_core_fp64(q64, k64, v64, sc, allow_mask=allow, add_mask=add_mask, do=do64)
    if do is None:
        return out, lse
    return out, lse, dq, dk, dv


def reference_attention_varlen_fp64(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    do=None,
):
    """Independent IEEE-754 float64 packed varlen forward (+ analytical backward if `do` is provided).

    Shapes (FlashAttention-2 packed convention):
        q: `[total_q, Hq, D]`
        k: `[total_k, Hkv, D]`
        v: `[total_k, Hkv, Dv]`
        cu_seqlens_q: `[num_seqs + 1]` cumulative int offsets starting at 0, ending at `<= total_q`
        cu_seqlens_k: optional `[num_seqs + 1]` (defaults to `cu_seqlens_q`)
        do: optional `[total_q, Hq, Dv]`

    Any trailing positions beyond `cu_seqlens[-1]` (padding tail) receive exact 0.0 output/grads.
    """
    q64, k64, v64 = _to_f64(q), _to_f64(k), _to_f64(v)
    do64 = _to_f64(do) if do is not None else None
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    assert cu_q.ndim == 1 and cu_q.shape == cu_k.shape and len(cu_q) >= 2
    assert cu_q[0] == 0 and cu_k[0] == 0

    total_q, Hq, D = q64.shape
    total_k, Hkv, Dv = v64.shape
    sc = (D ** -0.5) if scale is None else float(scale)

    out = np.zeros((total_q, Hq, Dv), dtype=np.float64)
    lse = np.full((Hq, total_q), -np.inf, dtype=np.float64)
    dq = np.zeros_like(q64) if do64 is not None else None
    dk = np.zeros_like(k64) if do64 is not None else None
    dv = np.zeros_like(v64) if do64 is not None else None

    for s_idx in range(len(cu_q) - 1):
        qs, qe = int(cu_q[s_idx]), int(cu_q[s_idx + 1])
        ks, ke = int(cu_k[s_idx]), int(cu_k[s_idx + 1])
        if qe <= qs or ke <= ks:
            continue
        # Transpose [L, H, D] -> [1, H, L, D]
        q_i = np.transpose(q64[qs:qe], (1, 0, 2))[None, ...]
        k_i = np.transpose(k64[ks:ke], (1, 0, 2))[None, ...]
        v_i = np.transpose(v64[ks:ke], (1, 0, 2))[None, ...]
        do_i = np.transpose(do64[qs:qe], (1, 0, 2))[None, ...] if do64 is not None else None
        allow = build_causal_window_mask_np(qe - qs, ke - ks, causal=causal, window_size=window_size) if (
            causal or (window_size is not None and window_size > 0)
        ) else None
        o_i, lse_i, dq_i, dk_i, dv_i = _sdpa_core_fp64(q_i, k_i, v_i, sc, allow_mask=allow, do=do_i)
        out[qs:qe] = np.transpose(o_i[0], (1, 0, 2))
        lse[:, qs:qe] = lse_i[0]
        if do64 is not None:
            dq[qs:qe] = np.transpose(dq_i[0], (1, 0, 2))
            dk[ks:ke] = np.transpose(dk_i[0], (1, 0, 2))
            dv[ks:ke] = np.transpose(dv_i[0], (1, 0, 2))

    if do is None:
        return out, lse
    return out, lse, dq, dk, dv


def reference_attention_mlx_fp32(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
    mask: Optional[mx.array] = None,
) -> mx.array:
    """Explicit MLX float32 attention (differentiable via `mx.grad`, casts back to `q.dtype`)."""
    dt = q.dtype
    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    _, Hq, Tq, D = qf.shape
    Hkv = kf.shape[1]
    Tk = kf.shape[2]
    sc = (D ** -0.5) if scale is None else float(scale)
    rep = Hq // Hkv
    if rep > 1:
        kf = mx.repeat(kf, rep, axis=1)
        vf = mx.repeat(vf, rep, axis=1)
    s = (qf @ kf.transpose(0, 1, 3, 2)) * sc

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

    # Guard all-masked rows so softmax produces 0 instead of NaN
    row_max = mx.max(s, axis=-1, keepdims=True)
    all_masked = row_max == -mx.inf
    safe_s = mx.where(all_masked, 0.0, s)
    probs = mx.where(all_masked, 0.0, mx.softmax(safe_s, axis=-1))
    return (probs @ vf).astype(dt)


def reference_attention_varlen_mlx_fp32(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    window_size: int = -1,
) -> mx.array:
    """Explicit MLX float32 packed varlen attention (differentiable via `mx.grad`)."""
    dt = q.dtype
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    total_q, Hq, D = q.shape
    Dv = v.shape[-1]
    sc = (D ** -0.5) if scale is None else float(scale)

    chunks = []
    pos = 0
    for s_idx in range(len(cu_q) - 1):
        qs, qe = int(cu_q[s_idx]), int(cu_q[s_idx + 1])
        ks, ke = int(cu_k[s_idx]), int(cu_k[s_idx + 1])
        if qs > pos:
            chunks.append(mx.zeros((qs - pos, Hq, Dv), dtype=dt))
        if qe > qs:
            if ke <= ks:
                chunks.append(mx.zeros((qe - qs, Hq, Dv), dtype=dt))
            else:
                qi = q[qs:qe].transpose(1, 0, 2)[None, ...]
                ki = k[ks:ke].transpose(1, 0, 2)[None, ...]
                vi = v[ks:ke].transpose(1, 0, 2)[None, ...]
                oi = reference_attention_mlx_fp32(
                    qi, ki, vi, scale=sc, causal=causal, window_size=window_size
                )
                chunks.append(oi[0].transpose(1, 0, 2))
            pos = qe
    if pos < total_q:
        chunks.append(mx.zeros((total_q - pos, Hq, Dv), dtype=dt))
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
