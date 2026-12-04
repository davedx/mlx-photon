"""Full-tensor error statistics, multi-seed Student-t CIs, and raw spot-checks for attention fwd/bwd."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence

import mlx.core as mx
import numpy as np


@dataclass
class ErrorStats:
    """Exact elementwise error distribution over EVERY entry of a tensor."""

    n_elements: int
    all_finite: bool
    mean_err: float       # signed bias: mean(actual - ref)
    std_err: float        # stddev(actual - ref)
    ref_std: float        # stddev(ref)
    nsr: float            # noise-to-signal std ratio: std_err / ref_std
    mae: float            # mean(|actual - ref|)
    p50_abs: float        # median(|actual - ref|)
    p95_abs: float
    p99_abs: float
    p999_abs: float
    max_abs: float        # single worst element max(|actual - ref|)
    rel_l2: float         # ||actual - ref||_F / ||ref||_F
    cosine_sim: float     # <actual, ref> / (||actual||_F ||ref||_F)


@dataclass
class AttnErrorBundle:
    """Simultaneous error statistics for attention forward output and all backward gradients."""

    o: ErrorStats
    dq: ErrorStats
    dk: ErrorStats
    dv: ErrorStats
    lse: Optional[ErrorStats] = None

    def all_finite(self) -> bool:
        ok = self.o.all_finite and self.dq.all_finite and self.dk.all_finite and self.dv.all_finite
        return ok and (self.lse.all_finite if self.lse is not None else True)

    def worst_rel_l2(self) -> float:
        return max(self.o.rel_l2, self.dq.rel_l2, self.dk.rel_l2, self.dv.rel_l2)

    def min_cosine(self) -> float:
        return min(self.o.cosine_sim, self.dq.cosine_sim, self.dk.cosine_sim, self.dv.cosine_sim)


@dataclass
class CISummary:
    mean: float
    ci95: float
    lo: float
    hi: float


def _to_numpy(arr) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if arr.dtype in (mx.bfloat16, mx.float16):
        return np.array(arr.astype(mx.float32), copy=False)
    return np.array(arr, copy=False)


def compute_error_stats(actual, ref, ignore_neginf_both: bool = False) -> ErrorStats:
    """Compute exact full-tensor error distribution between `actual` and `ref`."""
    a_np = _to_numpy(actual)
    r_np = _to_numpy(ref)
    assert a_np.shape == r_np.shape, f"Shape mismatch: {a_np.shape} vs {r_np.shape}"

    n = int(a_np.size)
    work_dtype = np.float64 if n <= 16_777_216 else np.float32
    a = a_np.astype(work_dtype, copy=False).ravel()
    r = r_np.astype(work_dtype, copy=False).ravel()

    if ignore_neginf_both:
        both_neginf = np.isneginf(a) & np.isneginf(r)
        a = a[~both_neginf]
        r = r[~both_neginf]
        n = int(a.size)

    if n == 0:
        return ErrorStats(0, True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    all_finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(r)))
    diff = a - r
    abs_diff = np.abs(diff)

    mean_err = float(np.mean(diff, dtype=np.float64))
    std_err = float(np.std(diff, dtype=np.float64))
    ref_std = float(np.std(r, dtype=np.float64))
    nsr = std_err / ref_std if ref_std > 0 else (0.0 if std_err == 0 else float("inf"))
    mae = float(np.mean(abs_diff, dtype=np.float64))
    p50, p95, p99, p999 = [float(x) for x in np.percentile(abs_diff, [50.0, 95.0, 99.0, 99.9])]
    max_abs = float(np.max(abs_diff))

    diff_norm = float(np.sqrt(np.sum(diff.astype(np.float64) ** 2)))
    ref_norm = float(np.sqrt(np.sum(r.astype(np.float64) ** 2)))
    act_norm = float(np.sqrt(np.sum(a.astype(np.float64) ** 2)))
    ref_max = float(np.max(np.abs(r)))

    # Treat analytically-zero reference tensors (e.g. dQ/dK for window_size=1 where softmax is constant 1.0
    # and FP64 dust is ~1e-16) using absolute error so 1e-7 / 1e-16 does not produce a spurious rel_l2=1.0.
    if ref_max < 1e-12:
        rel_l2 = 0.0 if max_abs < 1e-5 else max_abs
        cosine_sim = 1.0 if max_abs < 1e-5 else 0.0
    else:
        rel_l2 = diff_norm / ref_norm
        denom = act_norm * ref_norm
        if denom == 0.0:
            cosine_sim = 0.0
        else:
            dot = float(np.sum(a.astype(np.float64) * r.astype(np.float64)))
            cosine_sim = max(-1.0, min(1.0, dot / denom))

    return ErrorStats(
        n_elements=n,
        all_finite=all_finite,
        mean_err=mean_err,
        std_err=std_err,
        ref_std=ref_std,
        nsr=nsr,
        mae=mae,
        p50_abs=p50,
        p95_abs=p95,
        p99_abs=p99,
        p999_abs=p999,
        max_abs=max_abs,
        rel_l2=rel_l2,
        cosine_sim=cosine_sim,
    )


def compute_attn_bundle(o, dq, dk, dv, o_ref, dq_ref, dk_ref, dv_ref, lse=None, lse_ref=None) -> AttnErrorBundle:
    return AttnErrorBundle(
        o=compute_error_stats(o, o_ref),
        dq=compute_error_stats(dq, dq_ref),
        dk=compute_error_stats(dk, dk_ref),
        dv=compute_error_stats(dv, dv_ref),
        lse=compute_error_stats(lse, lse_ref, ignore_neginf_both=True) if (lse is not None and lse_ref is not None) else None,
    )


# Exact two-sided 95% Student-t critical values for small sample counts (df = n - 1)
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def summarize_ci95(values: Sequence[float]) -> CISummary:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return CISummary(mean=mean, ci95=0.0, lo=mean, hi=mean)
    sd = float(np.std(arr, ddof=1))
    t_crit = _T95.get(n - 1, 1.96)
    ci = t_crit * sd / math.sqrt(n)
    return CISummary(mean=mean, ci95=ci, lo=float(np.min(arr)), hi=float(np.max(arr)))


def format_spot_check_table(actual, ref, label: str = "dQ", k: int = 5) -> str:
    """Format first/mid/last k raw values side-by-side for visual sanity inspection."""
    a = _to_numpy(actual).astype(np.float64).ravel()
    r = _to_numpy(ref).astype(np.float64).ravel()
    n = len(a)
    indices = []
    for i in range(min(k, n)):
        indices.append(("first", i))
    mid = max(0, n // 2 - k // 2)
    for i in range(mid, min(mid + k, n)):
        indices.append(("mid", i))
    for i in range(max(0, n - k), n):
        indices.append(("last", i))

    lines = [f"Spot-check [{label}] (n={n:,}):", f"{'Region':<6} {'Idx':>9} | {'Actual':>13} | {'FP64 Ref':>13} | {'Diff':>12}"]
    for reg, idx in indices:
        lines.append(f"{reg:<6} {idx:>9d} | {a[idx]:+13.6e} | {r[idx]:+13.6e} | {a[idx] - r[idx]:+12.4e}")
    return "\n".join(lines)


def bundle_to_dict(b: AttnErrorBundle) -> Dict[str, dict]:
    out = {}
    for name in ("o", "dq", "dk", "dv", "lse"):
        st = getattr(b, name)
        if st is not None:
            out[name] = {
                "all_finite": st.all_finite,
                "rel_l2": round(st.rel_l2, 6),
                "cos": round(st.cosine_sim, 6),
                "bias": float(f"{st.mean_err:.3e}"),
                "p99": float(f"{st.p99_abs:.3e}"),
                "max": float(f"{st.max_abs:.3e}"),
            }
    return out
