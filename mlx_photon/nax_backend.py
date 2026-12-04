"""Fused Metal 4 NAX FlashAttention-2 Forward + Backward (+ Packed Varlen) backend.

Implements custom Metal 4 NAX (`mpp::tensor_ops::matmul2d`) kernels for Apple Silicon GPUs:
  - `fa2_nax_fwd`      : Online-softmax FlashAttention-2 forward returning `(O, LSE2)`
  - `fa2_nax_bwd_pre`  : 1-pass `D_delta = sum_d(O * dO)` row dot-product
  - `fa2_nax_bwd_dkdv` : Atomic-free `dK, dV` kernel (`BK=64, BQ=32`, fused GQA reduction in fp32 regs)
  - `fa2_nax_bwd_dq`   : Atomic-free `dQ` kernel (`BQ=64, BK=32`)

All 4 kernels natively support both dense `[B, H, T, D]` and packed variable-length
`[total, H, D]` (`cu_seqlens`) layouts via a tiny int32 tile table with zero O(T^2) mask allocation.
"""

from functools import lru_cache
import math
from pathlib import Path
import struct
from typing import Optional

import mlx.core as mx
import numpy as np

from .hw import has_metal4_nax

_METAL_DIR = Path(__file__).parent / "metal"
_LOG2E = 1.4426950408889634
_LN2 = math.log(2.0)

SUPPORTED_NAX_HEAD_DIMS = frozenset({32, 64, 96, 128, 192, 256})
SUPPORTED_NAX_DTYPES = frozenset({mx.bfloat16, mx.float16})


@lru_cache(maxsize=1)
def _load_metal_sources() -> tuple[str, dict[str, str]]:
    """Read `nax_fa2_common.metal` header and split `nax_fa2_kernels.metal` by `// @KERNEL:` tags."""
    header = (_METAL_DIR / "nax_fa2_common.metal").read_text()
    raw = (_METAL_DIR / "nax_fa2_kernels.metal").read_text()
    kernels: dict[str, str] = {}
    cur_name: Optional[str] = None
    cur_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("// @KERNEL:"):
            if cur_name is not None:
                kernels[cur_name] = "\n".join(cur_lines).strip()
            cur_name = stripped.split(":", 1)[1].strip()
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)
    if cur_name is not None:
        kernels[cur_name] = "\n".join(cur_lines).strip()
    return header, kernels


@lru_cache(maxsize=1)
def _get_fwd_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_fwd",
        input_names=["Q", "K", "V", "params", "tiles"],
        output_names=["O", "LSE2"],
        header=header,
        source=kernels["fa2_nax_fwd"],
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _get_bwd_pre_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_bwd_pre",
        input_names=["O", "dO", "params"],
        output_names=["D_delta"],
        header=header,
        source=kernels["fa2_nax_bwd_pre"],
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _get_bwd_dkdv_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_bwd_dkdv",
        input_names=["Q", "K", "V", "dO", "LSE2", "D_delta", "params", "tiles"],
        output_names=["dK", "dV"],
        header=header,
        source=kernels["fa2_nax_bwd_dkdv"],
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _get_bwd_dv_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_bwd_dv",
        input_names=["Q", "K", "dO", "LSE2", "params", "tiles"],
        output_names=["dV"],
        header=header,
        source=kernels["fa2_nax_bwd_dv"],
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _get_bwd_dk_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_bwd_dk",
        input_names=["Q", "K", "V", "dO", "LSE2", "D_delta", "params", "tiles"],
        output_names=["dK"],
        header=header,
        source=kernels["fa2_nax_bwd_dk"],
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _get_bwd_dq_kernel():
    header, kernels = _load_metal_sources()
    return mx.fast.metal_kernel(
        name="fa2_nax_bwd_dq",
        input_names=["Q", "K", "V", "dO", "LSE2", "D_delta", "params", "tiles"],
        output_names=["dQ"],
        header=header,
        source=kernels["fa2_nax_bwd_dq"],
        ensure_row_contiguous=True,
    )


def can_use_nax(
    dtype,
    D: int,
    Dv: int,
    *,
    mask=None,
) -> tuple[bool, str]:
    """Return `(supported, reason)` for Metal 4 NAX FlashAttention-2 dispatch."""
    if mx.default_device().type != mx.DeviceType.gpu:
        return False, "CPU stream active (NAX requires Apple Silicon GPU)"
    if not has_metal4_nax():
        return False, "Metal 4 NAX unavailable on this GPU/macOS"
    if mask is not None:
        return False, "explicit attention mask provided (NAX supports causal/window/varlen without arbitrary mask)"
    if D != Dv:
        return False, f"asymmetric head_dim D={D} != Dv={Dv}"
    if D not in SUPPORTED_NAX_HEAD_DIMS:
        return False, f"head_dim={D} not in supported NAX set {sorted(SUPPORTED_NAX_HEAD_DIMS)}"
    if dtype not in SUPPORTED_NAX_DTYPES:
        return False, f"dtype={dtype} not supported by NAX"
    return True, "Metal 4 NAX FlashAttention-2"


def _pack_params(
    Hq: int,
    Hkv: int,
    Tq: int,
    Tk: int,
    window_size: int,
    scale: float,
    B_or_ntiles: int,
) -> mx.array:
    scale_bits = struct.unpack("<i", struct.pack("<f", float(scale)))[0]
    scale2_bits = struct.unpack("<i", struct.pack("<f", float(scale * _LOG2E)))[0]
    return mx.array(
        [Hq, Hkv, Tq, Tk, int(window_size), scale_bits, scale2_bits, int(B_or_ntiles)],
        dtype=mx.int32,
    )


def _dummy_tiles() -> mx.array:
    return mx.zeros((5,), dtype=mx.int32)


def _build_varlen_tiles(
    cu_q: np.ndarray,
    cu_k: np.ndarray,
    total_q: int,
    total_k: int,
    bq: int = 64,
    bk: int = 64,
) -> tuple[mx.array, int, mx.array, int]:
    """Build compact `[num_tiles * 5]` int32 tile tables for varlen Q-tiles and K-tiles.

    Each tile row is `(qs, qe, ks, ke, local_tile_start)`.
    Padding tails `[cu_q[-1], total_q)` and `[cu_k[-1], total_k)` are emitted as empty-partner
    tiles (`ks=ke=0` or `qs=qe=0`) so kernels write exact `0.0` (and `-inf` for LSE) with zero
    extra buffer fills.
    """
    q_rows: list[int] = []
    k_rows: list[int] = []
    n_docs = len(cu_q) - 1
    for d in range(n_docs):
        qs, qe = int(cu_q[d]), int(cu_q[d + 1])
        ks, ke = int(cu_k[d]), int(cu_k[d + 1])
        lq = qe - qs
        lk = ke - ks
        if lq > 0:
            for loc in range(0, lq, bq):
                q_rows.extend((qs, qe, ks, ke, loc))
        if lk > 0:
            for loc in range(0, lk, bk):
                k_rows.extend((qs, qe, ks, ke, loc))

    # Padding tail for Q -> writes O = 0, LSE2 = -inf, dQ = 0
    q_end = int(cu_q[-1])
    if q_end < total_q:
        pad_q = total_q - q_end
        for loc in range(0, pad_q, bq):
            q_rows.extend((q_end, total_q, 0, 0, loc))

    # Padding tail for K/V -> writes dK = 0, dV = 0
    k_end = int(cu_k[-1])
    if k_end < total_k:
        pad_k = total_k - k_end
        for loc in range(0, pad_k, bk):
            k_rows.extend((0, 0, k_end, total_k, loc))

    nq = len(q_rows) // 5
    nk = len(k_rows) // 5
    q_arr = mx.array(q_rows, dtype=mx.int32) if nq > 0 else _dummy_tiles()
    k_arr = mx.array(k_rows, dtype=mx.int32) if nk > 0 else _dummy_tiles()
    return q_arr, nq, k_arr, nk


def _launch_fwd(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    causal: bool,
    window_size: int,
    is_varlen: bool,
    q_tiles: Optional[mx.array] = None,
    num_q_tiles: int = 0,
) -> tuple[mx.array, mx.array]:
    dtype = q.dtype
    has_win = window_size is not None and window_size > 0
    win = int(window_size) if has_win else -1

    if is_varlen:
        total_q, Hq, D = q.shape
        total_k, Hkv, _ = k.shape
        params = _pack_params(Hq, Hkv, total_q, total_k, win, scale, num_q_tiles)
        out_shapes = [(total_q, Hq, D), (Hq, total_q)]
        grid = (num_q_tiles * 128, Hq, 1)
        tiles_arr = q_tiles
    else:
        B, Hq, Tq, D = q.shape
        _, Hkv, Tk, _ = k.shape
        nq_tiles = (Tq + 63) // 64
        params = _pack_params(Hq, Hkv, Tq, Tk, win, scale, B)
        out_shapes = [(B, Hq, Tq, D), (B, Hq, Tq)]
        grid = (nq_tiles * 128, Hq, B)
        tiles_arr = _dummy_tiles()

    kernel = _get_fwd_kernel()
    O, lse2 = kernel(
        inputs=[q, k, v, params, tiles_arr],
        template=[
            ("T", dtype),
            ("BD", D),
            ("IS_CAUSAL", bool(causal)),
            ("HAS_WINDOW", bool(has_win)),
            ("IS_VARLEN", bool(is_varlen)),
        ],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=[dtype, mx.float32],
    )
    return O, lse2


def _launch_bwd(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    O: mx.array,
    lse2: mx.array,
    dO: mx.array,
    *,
    scale: float,
    causal: bool,
    window_size: int,
    is_varlen: bool,
    q_tiles: Optional[mx.array] = None,
    num_q_tiles: int = 0,
    k_tiles: Optional[mx.array] = None,
    num_k_tiles: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    dtype = q.dtype
    has_win = window_size is not None and window_size > 0
    win = int(window_size) if has_win else -1

    if is_varlen:
        total_q, Hq, D = q.shape
        total_k, Hkv, _ = k.shape
        total_rows = total_q * Hq
        d_shape = (Hq, total_q)
        params_q = _pack_params(Hq, Hkv, total_q, total_k, win, scale, num_q_tiles)
        params_k = _pack_params(Hq, Hkv, total_q, total_k, win, scale, num_k_tiles)
        grid_dq = (num_q_tiles * 128, Hq, 1)
        grid_dkdv = (num_k_tiles * 128, Hkv, 1)
        q_tiles_arr = q_tiles
        k_tiles_arr = k_tiles
    else:
        B, Hq, Tq, D = q.shape
        _, Hkv, Tk, _ = k.shape
        total_rows = B * Hq * Tq
        d_shape = (B, Hq, Tq)
        nq_tiles = (Tq + 63) // 64
        nk_tiles = (Tk + 63) // 64
        params_q = _pack_params(Hq, Hkv, Tq, Tk, win, scale, B)
        params_k = params_q
        grid_dq = (nq_tiles * 128, Hq, B)
        grid_dkdv = (nk_tiles * 128, Hkv, B)
        q_tiles_arr = _dummy_tiles()
        k_tiles_arr = q_tiles_arr

    # 1. Pre-pass: D_delta = sum_d(O * dO)
    pre_tgs = (total_rows + 3) // 4
    (D_delta,) = _get_bwd_pre_kernel()(
        inputs=[O, dO, params_q],
        template=[("T", dtype), ("BD", D), ("IS_VARLEN", bool(is_varlen))],
        grid=(pre_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[d_shape],
        output_dtypes=[mx.float32],
    )

    tmpl = [
        ("T", dtype),
        ("BD", D),
        ("IS_CAUSAL", bool(causal)),
        ("HAS_WINDOW", bool(has_win)),
        ("IS_VARLEN", bool(is_varlen)),
    ]

    # 2. Atomic-free dK, dV: unified for D <= 64, split register-light dV + dK for D >= 96
    if is_varlen and num_k_tiles == 0:
        dK = mx.zeros_like(k)
        dV = mx.zeros_like(v)
    elif D <= 64:
        dK, dV = _get_bwd_dkdv_kernel()(
            inputs=[q, k, v, dO, lse2, D_delta, params_k, k_tiles_arr],
            template=tmpl,
            grid=grid_dkdv,
            threadgroup=(128, 1, 1),
            output_shapes=[k.shape, v.shape],
            output_dtypes=[dtype, dtype],
        )
    else:
        (dV,) = _get_bwd_dv_kernel()(
            inputs=[q, k, dO, lse2, params_k, k_tiles_arr],
            template=tmpl,
            grid=grid_dkdv,
            threadgroup=(128, 1, 1),
            output_shapes=[v.shape],
            output_dtypes=[dtype],
        )
        (dK,) = _get_bwd_dk_kernel()(
            inputs=[q, k, v, dO, lse2, D_delta, params_k, k_tiles_arr],
            template=tmpl,
            grid=grid_dkdv,
            threadgroup=(128, 1, 1),
            output_shapes=[k.shape],
            output_dtypes=[dtype],
        )

    # 3. Atomic-free dQ
    if is_varlen and num_q_tiles == 0:
        dQ = mx.zeros_like(q)
    else:
        (dQ,) = _get_bwd_dq_kernel()(
            inputs=[q, k, v, dO, lse2, D_delta, params_q, q_tiles_arr],
            template=tmpl,
            grid=grid_dq,
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[dtype],
        )

    return dQ, dK, dV


@lru_cache(maxsize=64)
def _make_dense_nax_op(scale: float, causal: bool, window_size: int):
    @mx.custom_function
    def _dense_nax(q: mx.array, k: mx.array, v: mx.array):
        return _launch_fwd(q, k, v, scale=scale, causal=causal, window_size=window_size, is_varlen=False)

    @_dense_nax.vjp
    def _dense_nax_vjp(primals, cotangents, outputs):
        q, k, v = primals
        dO = cotangents[0].astype(q.dtype)
        O, lse2 = outputs
        return _launch_bwd(
            q, k, v, O, lse2, dO,
            scale=scale, causal=causal, window_size=window_size, is_varlen=False,
        )

    return _dense_nax


def run_dense_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    """Execute dense FlashAttention-2 forward + custom NAX backward on Apple Metal 4 GPU."""
    B, Hq, Tq, D = q.shape
    Tk = k.shape[2]
    if B == 0 or Tq == 0 or Tk == 0:
        O = mx.zeros((B, Hq, Tq, D), dtype=q.dtype)
        if return_lse:
            return O, mx.full((B, Hq, Tq), -mx.inf, dtype=mx.float32)
        return O

    win = int(window_size) if (window_size is not None and window_size > 0) else -1
    op = _make_dense_nax_op(float(scale), bool(causal), win)
    O, lse2 = op(q, k, v)
    if return_lse:
        return O, lse2 * _LN2
    return O


def run_varlen_nax(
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
    """Execute packed variable-length FlashAttention-2 forward + backward with zero O(T^2) mask."""
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    total_q, Hq, D = q.shape
    total_k = k.shape[0]
    if total_q == 0 or total_k == 0:
        O = mx.zeros((total_q, Hq, D), dtype=q.dtype)
        if return_lse:
            return O, mx.full((Hq, total_q), -mx.inf, dtype=mx.float32)
        return O

    win = int(window_size) if (window_size is not None and window_size > 0) else -1
    q_tiles, nq, k_tiles, nk = _build_varlen_tiles(cu_q, cu_k, total_q, total_k)

    @mx.custom_function
    def _varlen_nax(q_: mx.array, k_: mx.array, v_: mx.array):
        return _launch_fwd(
            q_, k_, v_,
            scale=float(scale), causal=bool(causal), window_size=win,
            is_varlen=True, q_tiles=q_tiles, num_q_tiles=nq,
        )

    @_varlen_nax.vjp
    def _varlen_nax_vjp(primals, cotangents, outputs):
        q_, k_, v_ = primals
        dO = cotangents[0].astype(q_.dtype)
        O, lse2 = outputs
        return _launch_bwd(
            q_, k_, v_, O, lse2, dO,
            scale=float(scale), causal=bool(causal), window_size=win,
            is_varlen=True, q_tiles=q_tiles, num_q_tiles=nq, k_tiles=k_tiles, num_k_tiles=nk,
        )

    O, lse2 = _varlen_nax(q, k, v)
    if return_lse:
        return O, lse2 * _LN2
    return O


def try_doc_ids_to_varlen_tiles(doc_ids: mx.array, bq: int = 64, bk: int = 64):
    """Convert contiguous batched `doc_ids [B, T]` to varlen tile tables on flattened `[B*T, H, D]`.

    Returns `(q_tiles, nq, k_tiles, nk)` if every non-negative document ID appears as a single
    contiguous run per batch row; returns `None` if any document is interleaved/non-contiguous.
    """
    d_np = np.array(doc_ids, dtype=np.int64)
    B, T = d_np.shape
    q_rows: list[int] = []
    k_rows: list[int] = []

    for b in range(B):
        row = d_np[b]
        base = b * T
        seen_docs: set[int] = set()
        t = 0
        while t < T:
            doc = int(row[t])
            end = t + 1
            while end < T and int(row[end]) == doc:
                end += 1
            seg_len = end - t
            if doc < 0:
                # Padding segment: empty partner -> O=0, LSE=-inf, dQ=dK=dV=0
                for loc in range(0, seg_len, bq):
                    q_rows.extend((base + t, base + end, 0, 0, loc))
                for loc in range(0, seg_len, bk):
                    k_rows.extend((0, 0, base + t, base + end, loc))
            else:
                if doc in seen_docs:
                    return None
                seen_docs.add(doc)
                for loc in range(0, seg_len, bq):
                    q_rows.extend((base + t, base + end, base + t, base + end, loc))
                for loc in range(0, seg_len, bk):
                    k_rows.extend((base + t, base + end, base + t, base + end, loc))
            t = end

    nq = len(q_rows) // 5
    nk = len(k_rows) // 5
    q_arr = mx.array(q_rows, dtype=mx.int32) if nq > 0 else _dummy_tiles()
    k_arr = mx.array(k_rows, dtype=mx.int32) if nk > 0 else _dummy_tiles()
    return q_arr, nq, k_arr, nk


def run_docmask_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    tiles_info,
    *,
    scale: float,
    causal: bool = True,
    window_size: int = -1,
    return_lse: bool = False,
):
    """Execute batched `[B, H, T, D]` contiguous document-masked attention via NAX varlen kernels."""
    B, Hq, T, D = q.shape
    Hkv = k.shape[1]
    q_tiles, nq, k_tiles, nk = tiles_info
    win = int(window_size) if (window_size is not None and window_size > 0) else -1

    # [B, H, T, D] -> [B*T, H, D]
    qf = q.transpose(0, 2, 1, 3).reshape(B * T, Hq, D)
    kf = k.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)
    vf = v.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)

    @mx.custom_function
    def _doc_nax(q_: mx.array, k_: mx.array, v_: mx.array):
        return _launch_fwd(
            q_, k_, v_,
            scale=float(scale), causal=bool(causal), window_size=win,
            is_varlen=True, q_tiles=q_tiles, num_q_tiles=nq,
        )

    @_doc_nax.vjp
    def _doc_nax_vjp(primals, cotangents, outputs):
        q_, k_, v_ = primals
        dO = cotangents[0].astype(q_.dtype)
        O, lse2 = outputs
        return _launch_bwd(
            q_, k_, v_, O, lse2, dO,
            scale=float(scale), causal=bool(causal), window_size=win,
            is_varlen=True, q_tiles=q_tiles, num_q_tiles=nq, k_tiles=k_tiles, num_k_tiles=nk,
        )

    Of, lse2f = _doc_nax(qf, kf, vf)
    # [B*T, Hq, D] -> [B, Hq, T, D]
    O = Of.reshape(B, T, Hq, D).transpose(0, 2, 1, 3)
    if return_lse:
        # [Hq, B*T] -> [Hq, B, T] -> [B, Hq, T]
        lse = (lse2f * _LN2).reshape(Hq, B, T).transpose(1, 0, 2)
        return O, lse
    return O
