"""Memory-scaling sweep (T = 256 -> 8192) to verify O(T) Flash memory vs O(T^2) materialization.

Usage:
    python3 -m benchmarks.bench_memory_scaling --backend auto --json-out results/mem_scaling.json
    python3 -m benchmarks.bench_memory_scaling --cpu --seqs 32 64 128   # CPU smoke check
"""

import argparse
import contextlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_photon import flash_attention, flash_attention_varlen, hardware_summary
from benchmarks.workloads import generate_cu_seqlens


def measure_seq(T: int, B: int, Hq: int, Hkv: int, D: int, backend: str, varlen: bool) -> dict:
    rng = np.random.default_rng(7)
    if varlen:
        cu = generate_cu_seqlens(T, min(512, max(16, T // 4)), pattern="exp", seed=7)
        q = mx.array(rng.standard_normal((T, Hq, D)).astype(np.float32)).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((T, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((T, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
        do = mx.array(rng.standard_normal((T, Hq, D)).astype(np.float32)).astype(mx.bfloat16)
    else:
        q = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((B, Hkv, T, D)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((B, Hkv, T, D)).astype(np.float32)).astype(mx.bfloat16)
        do = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(q, k, v, do)
    base_mb = mx.get_active_memory() / 1e6

    mx.clear_cache()
    mx.reset_peak_memory()
    if varlen:
        o = flash_attention_varlen(q, k, v, cu, causal=True, backend=backend)
    else:
        o = flash_attention(q, k, v, causal=True, backend=backend)
    mx.eval(o)
    mx.synchronize()
    fwd_peak_mb = mx.get_peak_memory() / 1e6
    del o

    mx.clear_cache()
    mx.reset_peak_memory()

    def _run_vg(q_in, k_in, v_in, do_in):
        def loss_fn(q_, k_, v_):
            o_ = flash_attention_varlen(q_, k_, v_, cu, causal=True, backend=backend) if varlen else flash_attention(
                q_, k_, v_, causal=True, backend=backend
            )
            return (o_.astype(mx.float32) * do_in.astype(mx.float32)).sum()
        return mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(q_in, k_in, v_in)

    l, (dq, dk, dv) = _run_vg(q, k, v, do)
    mx.eval(l, dq, dk, dv)
    mx.synchronize()
    fb_peak_mb = mx.get_peak_memory() / 1e6
    mx.clear_cache()

    return {
        "T": T, "base_mb": round(base_mb, 2),
        "fwd_peak_mb": round(fwd_peak_mb, 2),
        "fb_peak_mb": round(fb_peak_mb, 2),
        "extra_fb_mb": round(max(0.0, fb_peak_mb - base_mb), 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Measure attention peak memory vs sequence length T.")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--varlen", action="store_true")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--Hq", type=int, default=12)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--seqs", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    ctx = mx.stream(mx.cpu) if args.cpu else contextlib.nullcontext()
    with ctx:
        hw = hardware_summary(probe_gpu=not args.cpu)
        rows = [measure_seq(T, args.B, args.Hq, args.Hkv, args.D, args.backend, args.varlen) for T in args.seqs]

        print(f"\nMemory Scaling ({'varlen' if args.varlen else 'dense'}, backend={args.backend}, H={args.Hq}/{args.Hkv}, D={args.D}):")
        print(f"{'T':>6} | {'Inputs MB':>10} | {'Fwd Peak MB':>12} | {'Fwd+Bwd MB':>11} | {'Extra Bwd MB':>13}")
        print("-" * 64)
        for r in rows:
            print(f"{r['T']:6d} | {r['base_mb']:10.2f} | {r['fwd_peak_mb']:12.2f} | {r['fb_peak_mb']:11.2f} | {r['extra_fb_mb']:13.2f}")

        # Log-log slope of extra_fb_mb vs T (O(T) -> ~1.0, O(T^2) -> ~2.0)
        valid = [(r["T"], r["extra_fb_mb"]) for r in rows if r["extra_fb_mb"] > 0.1]
        slope = None
        if len(valid) >= 2:
            xs = np.log([p[0] for p in valid])
            ys = np.log([p[1] for p in valid])
            slope = float(np.polyfit(xs, ys, 1)[0])
            print(f"\nEmpirical scaling exponent alpha (extra_mem ~ T^alpha): {slope:.2f} (O(T)=1.0, O(T^2)=2.0)")

        if args.json_out:
            p = Path(args.json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"hw": hw, "slope": slope, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
