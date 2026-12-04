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


def _normalize_window_size(window_size: Optional[int], max_len: int) -> int:
    """Disable redundant sliding windows (`window_size >= max_len`) to eliminate mask overhead
    and guarantee signed 32-bit `int` overflow freedom in Metal kernels (FA-2 #3266 / FA-3 #3269)."""
    if window_size is None or window_size <= 0 or window_size >= max_len:
        return -1
    return int(window_size)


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

    win = _normalize_window_size(window_size, max(Tq, Tk))
    op = _make_dense_nax_op(float(scale), bool(causal), win)
    O, lse2 = op(q, k, v)
    if return_lse:
        return O, lse2 * _LN2
    return O


def build_varlen_tiles(
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    total_q: int,
    total_k: Optional[int] = None,
    max_q_tiles: Optional[int] = None,
    max_k_tiles: Optional[int] = None,
    bq: int = 64,
    bk: int = 64,
) -> tuple[mx.array, mx.array]:
    """Pre-build fixed-shape `(q_tiles [Nq, 5], k_tiles [Nk, 5])` int32 tile tables on CPU.

    Designed for `@mx.compile` training loops: call this in the dataloader (outside `@mx.compile`)
    with fixed `max_q_tiles` / `max_k_tiles` so every step reuses a single compiled graph while
    dynamically changing document boundaries. Unused rows are padded with `(0, 0, 0, 0, 0)` dummy
    tiles that all NAX kernels skip in one instruction without touching memory.
    """
    cu_q = np.array(cu_seqlens_q, dtype=np.int64).ravel()
    cu_k = cu_q if cu_seqlens_k is None else np.array(cu_seqlens_k, dtype=np.int64).ravel()
    tk = int(total_q) if total_k is None else int(total_k)
    tq = int(total_q)
    if len(cu_q) < 2 or cu_q.shape != cu_k.shape:
        raise ValueError(f"cu_seqlens must be 1D with matching length >= 2, got {cu_q.shape} vs {cu_k.shape}")
    if cu_q[0] != 0 or cu_k[0] != 0:
        raise ValueError(f"cu_seqlens must start at 0, got q[0]={cu_q[0]}, k[0]={cu_k[0]}")
    if np.any(np.diff(cu_q) < 0) or np.any(np.diff(cu_k) < 0):
        raise ValueError("cu_seqlens must be monotonically non-decreasing")
    if cu_q[-1] > tq or cu_k[-1] > tk:
        raise ValueError(f"cu_seqlens endpoint ({cu_q[-1]}, {cu_k[-1]}) exceeds tensor lengths ({tq}, {tk})")

    q_flat, nq, k_flat, nk = _build_varlen_tiles(cu_q, cu_k, tq, tk, bq=bq, bk=bk)
    q_np = np.array(q_flat, dtype=np.int32).reshape(-1, 5)[:nq] if nq > 0 else np.zeros((0, 5), dtype=np.int32)
    k_np = np.array(k_flat, dtype=np.int32).reshape(-1, 5)[:nk] if nk > 0 else np.zeros((0, 5), dtype=np.int32)

    if max_q_tiles is not None:
        if nq > max_q_tiles:
            raise ValueError(f"Packed batch requires {nq} Q-tiles, exceeding max_q_tiles={max_q_tiles}")
        pad_q = np.zeros((max_q_tiles, 5), dtype=np.int32)
        if nq > 0:
            pad_q[:nq] = q_np
        q_np = pad_q
    elif nq == 0:
        q_np = np.zeros((1, 5), dtype=np.int32)

    if max_k_tiles is not None:
        if nk > max_k_tiles:
            raise ValueError(f"Packed batch requires {nk} K-tiles, exceeding max_k_tiles={max_k_tiles}")
        pad_k = np.zeros((max_k_tiles, 5), dtype=np.int32)
        if nk > 0:
            pad_k[:nk] = k_np
        k_np = pad_k
    elif nk == 0:
        k_np = np.zeros((1, 5), dtype=np.int32)

    return mx.array(q_np, dtype=mx.int32), mx.array(k_np, dtype=mx.int32)


def build_docmask_tiles(
    doc_ids,
    *,
    max_q_tiles: Optional[int] = None,
    max_k_tiles: Optional[int] = None,
    bq: int = 64,
    bk: int = 64,
) -> Optional[tuple[mx.array, mx.array]]:
    """Pre-build fixed-shape `(q_tiles [Nq, 5], k_tiles [Nk, 5])` for contiguous batched `doc_ids [B, T]`.

    Returns `None` if any batch row has non-contiguous/interleaved document IDs.
    """
    info = try_doc_ids_to_varlen_tiles(doc_ids, bq=bq, bk=bk)
    if info is None:
        return None
    q_flat, nq, k_flat, nk = info
    q_np = np.array(q_flat, dtype=np.int32).reshape(-1, 5)[:nq] if nq > 0 else np.zeros((0, 5), dtype=np.int32)
    k_np = np.array(k_flat, dtype=np.int32).reshape(-1, 5)[:nk] if nk > 0 else np.zeros((0, 5), dtype=np.int32)

    if max_q_tiles is not None:
        if nq > max_q_tiles:
            raise ValueError(f"Docmask batch requires {nq} Q-tiles, exceeding max_q_tiles={max_q_tiles}")
        pad_q = np.zeros((max_q_tiles, 5), dtype=np.int32)
        if nq > 0:
            pad_q[:nq] = q_np
        q_np = pad_q
    elif nq == 0:
        q_np = np.zeros((1, 5), dtype=np.int32)

    if max_k_tiles is not None:
        if nk > max_k_tiles:
            raise ValueError(f"Docmask batch requires {nk} K-tiles, exceeding max_k_tiles={max_k_tiles}")
        pad_k = np.zeros((max_k_tiles, 5), dtype=np.int32)
        if nk > 0:
            pad_k[:nk] = k_np
        k_np = pad_k
    elif nk == 0:
        k_np = np.zeros((1, 5), dtype=np.int32)

    return mx.array(q_np, dtype=mx.int32), mx.array(k_np, dtype=mx.int32)


@lru_cache(maxsize=64)
def _make_varlen_tiles_nax_op(scale: float, causal: bool, window_size: int):
    """Cached `@mx.compile`-safe varlen NAX custom op accepting dynamic `(q_tiles, k_tiles)` arrays."""

    @mx.custom_function
    def _varlen_tiles_nax(q: mx.array, k: mx.array, v: mx.array, q_tiles: mx.array, k_tiles: mx.array):
        qt = q_tiles.reshape(-1, 5)
        nq = int(qt.shape[0])
        return _launch_fwd(
            q, k, v,
            scale=scale, causal=causal, window_size=window_size,
            is_varlen=True, q_tiles=qt.reshape(-1), num_q_tiles=nq,
        )

    @_varlen_tiles_nax.vjp
    def _varlen_tiles_nax_vjp(primals, cotangents, outputs):
        q, k, v, q_tiles, k_tiles = primals
        qt = q_tiles.reshape(-1, 5)
        kt = k_tiles.reshape(-1, 5)
        nq = int(qt.shape[0])
        nk = int(kt.shape[0])
        dO = cotangents[0].astype(q.dtype)
        O, lse2 = outputs
        dQ, dK, dV = _launch_bwd(
            q, k, v, O, lse2, dO,
            scale=scale, causal=causal, window_size=window_size,
            is_varlen=True, q_tiles=qt.reshape(-1), num_q_tiles=nq,
            k_tiles=kt.reshape(-1), num_k_tiles=nk,
        )
        return dQ, dK, dV, mx.zeros_like(q_tiles), mx.zeros_like(k_tiles)

    return _varlen_tiles_nax


def run_varlen_tiles_nax(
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
    """Execute `@mx.compile`-safe packed varlen NAX FlashAttention-2 with pre-built dynamic tile tables."""
    total_q, Hq, D = q.shape
    total_k = k.shape[0]
    if total_q == 0 or total_k == 0:
        O = mx.zeros((total_q, Hq, D), dtype=q.dtype)
        if return_lse:
            return O, mx.full((Hq, total_q), -mx.inf, dtype=mx.float32)
        return O

    win = _normalize_window_size(window_size, max(total_q, total_k))
    op = _make_varlen_tiles_nax_op(float(scale), bool(causal), win)
    O, lse2 = op(q, k, v, q_tiles, k_tiles)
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

    max_doc_q = int(np.max(np.diff(cu_q))) if len(cu_q) > 1 else 0
    max_doc_k = int(np.max(np.diff(cu_k))) if len(cu_k) > 1 else 0
    win = _normalize_window_size(window_size, max(1, max_doc_q, max_doc_k))
    q_tiles, nq, k_tiles, nk = _build_varlen_tiles(cu_q, cu_k, total_q, total_k)
    qt2 = q_tiles.reshape(-1, 5) if nq > 0 else mx.zeros((1, 5), dtype=mx.int32)
    kt2 = k_tiles.reshape(-1, 5) if nk > 0 else mx.zeros((1, 5), dtype=mx.int32)
    return run_varlen_tiles_nax(
        q, k, v, qt2, kt2,
        scale=float(scale), causal=bool(causal), window_size=win, return_lse=return_lse,
    )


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
    if B == 0 or T == 0:
        O = mx.zeros((B, Hq, T, D), dtype=q.dtype)
        if return_lse:
            return O, mx.full((B, Hq, T), -mx.inf, dtype=mx.float32)
        return O

    Hkv = k.shape[1]
    if len(tiles_info) == 2:
        qt2, kt2 = tiles_info
    else:
        q_tiles, nq, k_tiles, nk = tiles_info
        qt2 = q_tiles.reshape(-1, 5) if nq > 0 else mx.zeros((1, 5), dtype=mx.int32)
        kt2 = k_tiles.reshape(-1, 5) if nk > 0 else mx.zeros((1, 5), dtype=mx.int32)
    win = _normalize_window_size(window_size, T)

    # [B, H, T, D] -> [B*T, H, D]
    qf = q.transpose(0, 2, 1, 3).reshape(B * T, Hq, D)
    kf = k.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)
    vf = v.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)

    if return_lse:
        Of, lsef = run_varlen_tiles_nax(
            qf, kf, vf, qt2, kt2,
            scale=float(scale), causal=bool(causal), window_size=win, return_lse=True,
        )
        O = Of.reshape(B, T, Hq, D).transpose(0, 2, 1, 3)
        lse = lsef.reshape(Hq, B, T).transpose(1, 0, 2)
        return O, lse
    Of = run_varlen_tiles_nax(
        qf, kf, vf, qt2, kt2,
        scale=float(scale), causal=bool(causal), window_size=win, return_lse=False,
    )
    return Of.reshape(B, T, Hq, D).transpose(0, 2, 1, 3)
