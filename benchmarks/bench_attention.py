"""Synchronized end-to-end attention benchmark harness (Forward, Backward, Fwd+Bwd, TFLOP/s, Memory).

Follows strict synchronized wall-clock timing (`mx.eval` + `mx.synchronize`, warmup, median + IQR +
p95 + min, DCE-proof output checksums, isolated peak-memory measurement, and true per-iteration
A-B-A-B interleaving in `--compare` mode to cancel thermal / background-load drift).

Usage:
    python3 -m benchmarks.bench_attention --suite gld --backend auto --json-out results/gld_auto.json
    python3 -m benchmarks.bench_attention --suite all --compare mlx_sdpa nax
    python3 -m benchmarks.bench_attention --suite smoke --cpu   # fast zero-GPU harness sanity check
"""

import argparse
import contextlib
import json
from pathlib import Path
import statistics
import time
from typing import Dict, List, Optional

import mlx.core as mx
import numpy as np

from benchmarks.workloads import Workload, dtype_from_str, generate_cu_seqlens, get_workloads
from mlx_photon import (
    attention_flops,
    count_active_pairs_dense,
    count_active_pairs_varlen,
    flash_attention,
    flash_attention_varlen,
    hardware_summary,
    reference_attention_mlx_fp32,
)
from tests.error_metrics import compute_error_stats


def _sync():
    mx.synchronize()


def _summarize_ms(times_ms: list[float], peak_mb: float, checksum: float) -> Dict[str, float]:
    s = sorted(times_ms)
    return {
        "median_ms": float(statistics.median(s)),
        "min_ms": float(s[0]),
        "iqr_ms": float(np.percentile(s, 75) - np.percentile(s, 25)),
        "p95_ms": float(np.percentile(s, 95)),
        "peak_mem_mb": round(peak_mb, 1),
        "checksum": checksum,
    }


def _measure_peak_mb(fn) -> float:
    mx.clear_cache()
    mx.reset_peak_memory()
    out = fn()
    mx.eval(out)
    _sync()
    return mx.get_peak_memory() / 1e6


def _time_callable(fn, warmup: int, iters: int) -> Dict[str, float]:
    """Run `warmup` unsampled calls + `iters` synchronized timed calls; return ms stats & peak MB."""
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
        _sync()

    times_ms = []
    checksum = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        _sync()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        first = out[0] if isinstance(out, (tuple, list)) else out
        checksum += float(first.reshape(-1)[0].item())

    peak_mb = _measure_peak_mb(fn)
    return _summarize_ms(times_ms, peak_mb, checksum)


def _time_interleaved_pair(fn_a, fn_b, warmup: int, iters: int) -> tuple[Dict[str, float], Dict[str, float]]:
    """True per-iteration A-B-A-B interleaved timing (cancels thermal / background-load drift)."""
    for _ in range(warmup):
        oa = fn_a()
        mx.eval(oa)
        _sync()
        ob = fn_b()
        mx.eval(ob)
        _sync()

    ta_ms, tb_ms = [], []
    chk_a, chk_b = 0.0, 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        oa = fn_a()
        mx.eval(oa)
        _sync()
        t1 = time.perf_counter()
        ta_ms.append((t1 - t0) * 1000.0)
        fa = oa[0] if isinstance(oa, (tuple, list)) else oa
        chk_a += float(fa.reshape(-1)[0].item())

        t0 = time.perf_counter()
        ob = fn_b()
        mx.eval(ob)
        _sync()
        t1 = time.perf_counter()
        tb_ms.append((t1 - t0) * 1000.0)
        fb = ob[0] if isinstance(ob, (tuple, list)) else ob
        chk_b += float(fb.reshape(-1)[0].item())

    peak_a = _measure_peak_mb(fn_a)
    peak_b = _measure_peak_mb(fn_b)
    return _summarize_ms(ta_ms, peak_a, chk_a), _summarize_ms(tb_ms, peak_b, chk_b)


def measure_peak_bf16_tflops(n: int = 4096, iters: int = 8) -> float:
    a = mx.random.normal((n, n)).astype(mx.bfloat16)
    b = mx.random.normal((n, n)).astype(mx.bfloat16)
    mx.eval(a, b)
    st = _time_callable(lambda: a @ b, warmup=3, iters=iters)
    return 2.0 * (n ** 3) / (st["median_ms"] * 1e-3) / 1e12


def _make_workload_tensors(w: Workload):
    dt = dtype_from_str(w.dtype)
    rng = np.random.default_rng(42)
    if w.is_varlen:
        cu = generate_cu_seqlens(w.Tq, w.mean_doc_len or 512, pattern=w.doc_pattern or "exp", seed=42)
        q = mx.array(rng.standard_normal((w.Tq, w.Hq, w.D)).astype(np.float32)).astype(dt)
        k = mx.array(rng.standard_normal((w.Tk, w.Hkv, w.D)).astype(np.float32)).astype(dt)
        v = mx.array(rng.standard_normal((w.Tk, w.Hkv, w.D)).astype(np.float32)).astype(dt)
        do = mx.array(rng.standard_normal((w.Tq, w.Hq, w.D)).astype(np.float32)).astype(dt)
        pairs = count_active_pairs_varlen(cu, cu, causal=w.causal, window_size=w.window_size)
        n_docs = len(cu) - 1
    else:
        cu = None
        n_docs = None
        q = mx.array(rng.standard_normal((w.B, w.Hq, w.Tq, w.D)).astype(np.float32)).astype(dt)
        k = mx.array(rng.standard_normal((w.B, w.Hkv, w.Tk, w.D)).astype(np.float32)).astype(dt)
        v = mx.array(rng.standard_normal((w.B, w.Hkv, w.Tk, w.D)).astype(np.float32)).astype(dt)
        do = mx.array(rng.standard_normal((w.B, w.Hq, w.Tq, w.D)).astype(np.float32)).astype(dt)
        pairs = count_active_pairs_dense(w.B, w.Tq, w.Tk, causal=w.causal, window_size=w.window_size)
    mx.eval(q, k, v, do)
    return q, k, v, do, cu, n_docs, pairs


def _make_callables(w: Workload, backend: str, q, k, v, do, cu):
    if w.is_varlen:
        def fwd_fn(q=q, k=k, v=v, cu=cu, b=backend):
            return flash_attention_varlen(
                q, k, v, cu, causal=w.causal, window_size=w.window_size, backend=b
            )

        def fwd_bwd_fn(q=q, k=k, v=v, do=do, cu=cu, b=backend):
            def loss_fn(q_, k_, v_):
                o_ = flash_attention_varlen(
                    q_, k_, v_, cu, causal=w.causal, window_size=w.window_size, backend=b
                )
                return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), o_
            (_, o_), (dq, dk, dv) = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)
            return o_, dq, dk, dv
    else:
        def fwd_fn(q=q, k=k, v=v, b=backend):
            return flash_attention(
                q, k, v, causal=w.causal, window_size=w.window_size, backend=b
            )

        def fwd_bwd_fn(q=q, k=k, v=v, do=do, b=backend):
            def loss_fn(q_, k_, v_):
                o_ = flash_attention(
                    q_, k_, v_, causal=w.causal, window_size=w.window_size, backend=b
                )
                return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), o_
            (_, o_), (dq, dk, dv) = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)
            return o_, dq, dk, dv
    return fwd_fn, fwd_bwd_fn


def _pack_row(
    w: Workload,
    backend: str,
    n_docs: Optional[int],
    pairs: int,
    st_fwd: Dict[str, float],
    st_fb: Dict[str, float],
    peak_tflops: Optional[float],
    err_check: Optional[dict],
) -> dict:
    f_fwd, f_bwd_algo, f_bwd_flash = attention_flops(pairs, w.Hq, w.D, w.D)
    bwd_ms = max(1e-6, st_fb["median_ms"] - st_fwd["median_ms"])

    tf_fwd = f_fwd / (st_fwd["median_ms"] * 1e-3) / 1e12
    tf_bwd_algo = f_bwd_algo / (bwd_ms * 1e-3) / 1e12
    tf_bwd_flash = f_bwd_flash / (bwd_ms * 1e-3) / 1e12
    tf_total_algo = (f_fwd + f_bwd_algo) / (st_fb["median_ms"] * 1e-3) / 1e12
    tf_total_flash = (f_fwd + f_bwd_flash) / (st_fb["median_ms"] * 1e-3) / 1e12

    return {
        "name": w.name,
        "suite": w.suite,
        "backend": backend,
        "shape": f"B={w.B} H={w.Hq}/{w.Hkv} T={w.Tq} D={w.D}",
        "dtype": w.dtype,
        "causal": w.causal,
        "window_size": w.window_size,
        "is_varlen": w.is_varlen,
        "n_docs": n_docs,
        "fwd_ms": round(st_fwd["median_ms"], 3),
        "bwd_ms": round(bwd_ms, 3),
        "fwd_bwd_ms": round(st_fb["median_ms"], 3),
        "fwd_bwd_iqr_ms": round(st_fb["iqr_ms"], 3),
        "fwd_tflops": round(tf_fwd, 2),
        "bwd_algo_tflops": round(tf_bwd_algo, 2),
        "bwd_flash_tflops": round(tf_bwd_flash, 2),
        "total_algo_tflops": round(tf_total_algo, 2),
        "total_flash_tflops": round(tf_total_flash, 2),
        "bwd_mfu_pct": round(100.0 * tf_bwd_flash / peak_tflops, 1) if peak_tflops else None,
        "fwd_mem_mb": st_fwd["peak_mem_mb"],
        "fwd_bwd_mem_mb": st_fb["peak_mem_mb"],
        "verify": err_check,
    }


def _maybe_verify(w: Workload, fwd_bwd_fn, q, k, v, do, verify: bool) -> Optional[dict]:
    if not (verify and not w.is_varlen and w.Tq <= 512):
        return None
    o, dq, dk, dv = fwd_bwd_fn()
    mx.eval(o, dq, dk, dv)

    def _ref_vg(q_in, k_in, v_in, do_in):
        def ref_loss(q_, k_, v_):
            o_ = reference_attention_mlx_fp32(q_, k_, v_, causal=w.causal, window_size=w.window_size)
            return (o_.astype(mx.float32) * do_in.astype(mx.float32)).sum(), o_
        return mx.value_and_grad(ref_loss, argnums=(0, 1, 2))(q_in, k_in, v_in)

    (_, ro), (rdq, rdk, rdv) = _ref_vg(q, k, v, do)
    mx.eval(ro, rdq, rdk, rdv)
    return {
        "o_rel": round(compute_error_stats(o, ro).rel_l2, 5),
        "dq_rel": round(compute_error_stats(dq, rdq).rel_l2, 5),
        "dk_rel": round(compute_error_stats(dk, rdk).rel_l2, 5),
        "dv_rel": round(compute_error_stats(dv, rdv).rel_l2, 5),
    }


def benchmark_workload(
    w: Workload,
    backend: str = "auto",
    warmup: int = 3,
    iters: int = 10,
    verify: bool = False,
    peak_tflops: Optional[float] = None,
) -> dict:
    """Measure Forward, Fwd+Bwd, implied Backward, Effective/Flash TFLOP/s, MFU, and Peak Memory."""
    q, k, v, do, cu, n_docs, pairs = _make_workload_tensors(w)
    fwd_fn, fwd_bwd_fn = _make_callables(w, backend, q, k, v, do, cu)
    st_fwd = _time_callable(fwd_fn, warmup=warmup, iters=iters)
    st_fb = _time_callable(fwd_bwd_fn, warmup=warmup, iters=iters)
    err_check = _maybe_verify(w, fwd_bwd_fn, q, k, v, do, verify)
    mx.clear_cache()
    return _pack_row(w, backend, n_docs, pairs, st_fwd, st_fb, peak_tflops, err_check)


def benchmark_compare_pair(
    w: Workload,
    backend_a: str,
    backend_b: str,
    warmup: int = 3,
    iters: int = 10,
    verify: bool = False,
    peak_tflops: Optional[float] = None,
) -> tuple[dict, dict]:
    """Compare two backends on identical tensors using true per-iteration A-B-A-B interleaving."""
    q, k, v, do, cu, n_docs, pairs = _make_workload_tensors(w)
    fwd_a, fb_a = _make_callables(w, backend_a, q, k, v, do, cu)
    fwd_b, fb_b = _make_callables(w, backend_b, q, k, v, do, cu)

    st_fwd_a, st_fwd_b = _time_interleaved_pair(fwd_a, fwd_b, warmup=warmup, iters=iters)
    st_fb_a, st_fb_b = _time_interleaved_pair(fb_a, fb_b, warmup=warmup, iters=iters)

    err_a = _maybe_verify(w, fb_a, q, k, v, do, verify)
    err_b = _maybe_verify(w, fb_b, q, k, v, do, verify)
    mx.clear_cache()

    ra = _pack_row(w, backend_a, n_docs, pairs, st_fwd_a, st_fb_a, peak_tflops, err_a)
    rb = _pack_row(w, backend_b, n_docs, pairs, st_fwd_b, st_fb_b, peak_tflops, err_b)
    rb["speedup_vs_a_bwd"] = round(ra["bwd_ms"] / max(1e-6, rb["bwd_ms"]), 3)
    rb["speedup_vs_a_tot"] = round(ra["fwd_bwd_ms"] / max(1e-6, rb["fwd_bwd_ms"]), 3)
    return ra, rb


def _print_table(rows: List[dict]):
    hdr = (
        f"{'Workload':<27} | {'Backend':<12} | {'Fwd ms':>7} | {'Bwd ms':>7} | {'Tot ms':>7} | "
        f"{'IQR':>5} | {'Fwd TF':>6} | {'Bwd TF*':>7} | {'Mem MB':>8}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<27} | {r['backend']:<12} | {r['fwd_ms']:7.2f} | {r['bwd_ms']:7.2f} | "
            f"{r['fwd_bwd_ms']:7.2f} | {r['fwd_bwd_iqr_ms']:5.2f} | "
            f"{r['fwd_tflops']:6.1f} | {r['bwd_flash_tflops']:7.1f} | {r['fwd_bwd_mem_mb']:8.1f}"
        )
    print("* Bwd TF uses FlashAttention 2.5x-fwd FLOP count (includes 1x QK^T recompute).")


def main():
    ap = argparse.ArgumentParser(description="Benchmark mlx-photon across workloads.")
    ap.add_argument("--suite", default="gld", choices=["smoke", "gld", "llm", "varlen", "edge", "all"])
    ap.add_argument("--backend", default="auto", help="Single backend to benchmark")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Per-iteration A-B-A-B interleaved comparison")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--verify", action="store_true", help="Inline fp32 reference accuracy check (for T<=512)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU stream (safe harness smoke test)")
    ap.add_argument("--json-out", help="Optional path to save JSON benchmark report")
    args = ap.parse_args()

    ctx = mx.stream(mx.cpu) if args.cpu else contextlib.nullcontext()
    with ctx:
        hw = hardware_summary(probe_gpu=not args.cpu)
        peak = None if args.cpu else measure_peak_bf16_tflops()
        print(
            f"mlx-photon Benchmark | device={hw['active_device']} ({hw['device_name']}) | "
            f"MLX {hw['mlx_version']} | NAX={hw['metal4_nax_supported']}"
            + (f" | Peak BF16={peak:.1f} TF" if peak else "")
        )

        workloads = get_workloads(args.suite)
        rows = []
        if args.compare:
            ba, bb = args.compare
            for w in workloads:
                ra, rb = benchmark_compare_pair(
                    w, ba, bb, warmup=args.warmup, iters=args.iters, verify=args.verify, peak_tflops=peak
                )
                rows.extend([ra, rb])
        else:
            for w in workloads:
                rows.append(
                    benchmark_workload(
                        w, backend=args.backend, warmup=args.warmup, iters=args.iters, verify=args.verify, peak_tflops=peak
                    )
                )

        _print_table(rows)
        if args.json_out:
            p = Path(args.json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"hw": hw, "peak_bf16_tflops": peak, "rows": rows}, indent=2))
            print(f"\nSaved JSON -> {p}")


if __name__ == "__main__":
    main()
