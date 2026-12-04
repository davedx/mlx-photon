"""Subprocess sweep of MLX 0.32.5 `MLX_SDPA_VJP_BQ` x `MLX_SDPA_VJP_BK` tile env vars.

MLX reads `MLX_SDPA_VJP_BQ` and `MLX_SDPA_VJP_BK` once per process, so each tile combination
runs in a clean child process to measure the true SLC-fit sweet spot of upstream MLX SDPA backward.

Usage:
    python3 -m benchmarks.bench_vjp_tiles --T 2048 --B 8 --Hq 12 --Hkv 4 --D 64
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CHILD_CODE = r"""
import json, statistics, sys, time
import mlx.core as mx
import numpy as np

B, Hq, Hkv, T, D, iters = map(int, sys.argv[1:7])
rng = np.random.default_rng(0)
q = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
k = mx.array(rng.standard_normal((B, Hkv, T, D)).astype(np.float32)).astype(mx.bfloat16)
v = mx.array(rng.standard_normal((B, Hkv, T, D)).astype(np.float32)).astype(mx.bfloat16)
do = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
mx.eval(q, k, v, do)
scale = D ** -0.5

def fb():
    def loss(q_, k_, v_):
        o = mx.fast.scaled_dot_product_attention(q_, k_, v_, scale=scale, mask="causal")
        return (o.astype(mx.float32) * do.astype(mx.float32)).sum()
    return mx.value_and_grad(loss, argnums=(0, 1, 2))(q, k, v)

for _ in range(3):
    mx.eval(fb())
    mx.synchronize()
mx.reset_peak_memory()
ts = []
for _ in range(iters):
    t0 = time.perf_counter()
    mx.eval(fb())
    mx.synchronize()
    ts.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({
    "bq": os.environ.get("MLX_SDPA_VJP_BQ", "default"),
    "bk": os.environ.get("MLX_SDPA_VJP_BK", "default"),
    "median_ms": round(statistics.median(ts), 3),
    "min_ms": round(min(ts), 3),
    "peak_mem_mb": round(mx.get_peak_memory() / 1e6, 1),
}))
"""


def main():
    ap = argparse.ArgumentParser(description="Sweep MLX_SDPA_VJP_BQ x MLX_SDPA_VJP_BK in clean subprocesses.")
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--Hq", type=int, default=12)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--tiles", nargs="+", type=int, default=[64, 128, 256, 512])
    ap.add_argument("--json-out")
    args = ap.parse_args()

    combos = [(None, None)] + [(bq, bk) for bq in args.tiles for bk in args.tiles]
    rows = []
    print(f"MLX SDPA VJP tile sweep (B={args.B}, H={args.Hq}/{args.Hkv}, T={args.T}, D={args.D}):")
    print(f"{'BQ':>8} | {'BK':>8} | {'Median ms':>10} | {'Min ms':>8} | {'Peak MB':>9}")
    print("-" * 55)
    for bq, bk in combos:
        env = dict(os.environ)
        env.pop("MLX_SDPA_VJP_BQ", None)
        env.pop("MLX_SDPA_VJP_BK", None)
        if bq is not None:
            env["MLX_SDPA_VJP_BQ"] = str(bq)
        if bk is not None:
            env["MLX_SDPA_VJP_BK"] = str(bk)
        r = subprocess.run(
            [sys.executable, "-c", "import os\n" + CHILD_CODE,
             str(args.B), str(args.Hq), str(args.Hkv), str(args.T), str(args.D), str(args.iters)],
            env=env, capture_output=True, text=True, check=True,
        )
        rec = json.loads(r.stdout.strip().splitlines()[-1])
        rows.append(rec)
        print(f"{str(rec['bq']):>8} | {str(rec['bk']):>8} | {rec['median_ms']:10.2f} | {rec['min_ms']:8.2f} | {rec['peak_mem_mb']:9.1f}")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"shape": vars(args), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
