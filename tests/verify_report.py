"""One-command verification report runner for `mlx-photon`.

Usage:
    python3 -m tests.verify_report                      # default GPU/auto path
    python3 -m tests.verify_report --cpu                # safe CPU-only run (zero GPU usage)
    python3 -m tests.verify_report --seeds 5 --json-out results/verify_baseline.json
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import unittest

import mlx.core as mx
import numpy as np


def _print_diagnostic_tables(backend: str, seeds: int, device_mode: str, json_out: str | None):
    from mlx_photon import (
        flash_attention,
        flash_attention_varlen,
        hardware_summary,
        reference_attention_fp64,
        reference_attention_varlen_fp64,
    )
    from tests.error_metrics import (
        bundle_to_dict,
        compute_attn_bundle,
        format_spot_check_table,
        summarize_ci95,
    )
    from tests.test_correctness import _make_qkv_do, _run_dense_fwd_bwd, _run_varlen_fwd_bwd, device_ctx

    with device_ctx():
        hw = hardware_summary(probe_gpu=(device_mode != "cpu"))
        print("\n" + "=" * 96)
        print(f"mlx-photon Verification Report | backend={backend} | device={hw['active_device']} | MLX {hw['mlx_version']}")
        print(f"Hardware: {hw['device_name']} ({hw['architecture']}) | NAX={hw['metal4_nax_supported']} | macOS {hw['macos_version']}")
        print("=" * 96)

        # 1. Multi-seed CI summary on canonical training shapes
        shapes = [
            ("gld-125m (12/4 hd=64)", 2, 12, 4, 64, 64, mx.bfloat16),
            ("gld-350m (16/4 hd=64)", 1, 16, 4, 64, 64, mx.bfloat16),
            ("gld-760m (16/4 hd=96)", 1, 16, 4, 64, 96, mx.bfloat16),
            ("llama (8/2 hd=128)", 1, 8, 2, 64, 128, mx.bfloat16),
            ("mha-fp16 (8/8 hd=64)", 2, 8, 8, 64, 64, mx.float16),
        ]
        print(f"\n### 1. Multi-Seed Error Bars vs CPU FP64 ({seeds} seeds, causal, 95% Student-t CI)\n")
        print(f"{'Workload':<24} | {'O rel_L2':>18} | {'dQ rel_L2':>18} | {'dK rel_L2':>18} | {'dV rel_L2':>18} | {'min cos':>8}")
        print("-" * 116)
        ci_records = []
        last_spot = None
        for label, B, Hq, Hkv, T, D, dt in shapes:
            o_r, dq_r, dk_r, dv_r, c_min = [], [], [], [], 1.0
            for s in range(seeds):
                rng = np.random.default_rng(2000 + s)
                q, k, v, do = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, dt)
                o, lse, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True, backend=backend, return_lse=True)
                o64, lse64, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64, lse=lse, lse_ref=lse64)
                o_r.append(b.o.rel_l2)
                dq_r.append(b.dq.rel_l2)
                dk_r.append(b.dk.rel_l2)
                dv_r.append(b.dv.rel_l2)
                c_min = min(c_min, b.min_cosine())
                if label.startswith("gld-125m") and s == 0:
                    last_spot = (dq, dq64)
            co, cdq, cdk, cdv = (summarize_ci95(x) for x in (o_r, dq_r, dk_r, dv_r))
            print(
                f"{label:<24} | {co.mean:.3e}±{co.ci95:.1e} | {cdq.mean:.3e}±{cdq.ci95:.1e} | "
                f"{cdk.mean:.3e}±{cdk.ci95:.1e} | {cdv.mean:.3e}±{cdv.ci95:.1e} | {c_min:.6f}"
            )
            ci_records.append({
                "label": label, "o_rel_l2": co.mean, "dq_rel_l2": cdq.mean,
                "dk_rel_l2": cdk.mean, "dv_rel_l2": cdv.mean, "min_cos": c_min,
            })

        # 2. Large-logit MLX #4910 stress table
        print("\n### 2. Large-Logit Precision Stress Test (GQA 12/4, D=64, T=128, bf16 vs CPU FP64)\n")
        print(f"{'max |logit|':>11} | {'O rel_L2':>10} | {'dQ rel_L2':>10} | {'dK rel_L2':>10} | {'dV rel_L2':>10} | {'finite':>6}")
        print("-" * 72)
        rng = np.random.default_rng(4910)
        logit_records = []
        for target in (10.0, 25.0, 30.0, 45.0, 60.0):
            q_np = rng.standard_normal((2, 12, 128, 64)).astype(np.float32)
            k_np = rng.standard_normal((2, 4, 128, 64)).astype(np.float32)
            v_np = rng.standard_normal((2, 4, 128, 64)).astype(np.float32)
            do_np = rng.standard_normal((2, 12, 128, 64)).astype(np.float32)
            s0 = np.abs(np.einsum("bhtd,bhsd->bhts", q_np[:1, :4, :64], k_np[:1, :, :64])).max() / 8.0
            q_np *= target / s0
            q, k, v, do = (mx.array(t).astype(mx.bfloat16) for t in (q_np, k_np, v_np, do_np))
            o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True, backend=backend)
            o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
            b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
            print(f"{target:11.1f} | {b.o.rel_l2:10.5f} | {b.dq.rel_l2:10.5f} | {b.dk.rel_l2:10.5f} | {b.dv.rel_l2:10.5f} | {str(b.all_finite()):>6}")
            logit_records.append({"target_logit": target, **bundle_to_dict(b)})

        # 3. Packed varlen summary (dynamic @mx.compile tile tables + exact cross-doc isolation)
        from mlx_photon import build_varlen_tiles, flash_attention_varlen_tiles

        cu = np.array([0, 1, 8, 8, 21, 52, 85, 150], dtype=np.int32)
        total = 155
        qv = mx.array(rng.standard_normal((total, 12, 64)).astype(np.float32)).astype(mx.bfloat16)
        kv = mx.array(rng.standard_normal((total, 4, 64)).astype(np.float32)).astype(mx.bfloat16)
        vv = mx.array(rng.standard_normal((total, 4, 64)).astype(np.float32)).astype(mx.bfloat16)
        dov = mx.array(rng.standard_normal((total, 12, 64)).astype(np.float32)).astype(mx.bfloat16)
        ov, lsev, dqv, dkv, dvv = _run_varlen_fwd_bwd(qv, kv, vv, dov, cu, causal=True, backend=backend, return_lse=True)
        ov64, lsev64, dqv64, dkv64, dvv64 = reference_attention_varlen_fp64(qv, kv, vv, cu, causal=True, do=dov)
        bv = compute_attn_bundle(ov, dqv, dkv, dvv, ov64, dqv64, dkv64, dvv64, lse=lsev, lse_ref=lsev64)
        print(
            f"\n### 3. Packed Varlen (7 docs incl. len=1 & len=0 + 5 pad tail, GQA 12/4, D=64, bf16):\n"
            f"O={bv.o.rel_l2:.5f} | dQ={bv.dq.rel_l2:.5f} | dK={bv.dk.rel_l2:.5f} | dV={bv.dv.rel_l2:.5f} | "
            f"min_cos={bv.min_cosine():.6f} | all_finite={bv.all_finite()}"
        )

        # 4. Compiled dynamic tile-table check (padded max_tiles=16)
        qt, kt = build_varlen_tiles(cu, total_q=total, max_q_tiles=16, max_k_tiles=16)

        @mx.compile
        def _compiled_tiles_step(qq, kk, vv_, do_, qt_, kt_):
            def fn(q_, k_, v_):
                o_ = flash_attention_varlen_tiles(q_, k_, v_, qt_, kt_, causal=True, backend=backend)
                return (o_.astype(mx.float32) * do_.astype(mx.float32)).sum(), o_
            (_, o_), gs = mx.value_and_grad(fn, argnums=(0, 1, 2))(qq, kk, vv_)
            return o_, gs[0], gs[1], gs[2]

        ot, dqt, dkt, dvt = _compiled_tiles_step(qv, kv, vv, dov, qt, kt)
        mx.eval(ot, dqt, dkt, dvt)
        bt = compute_attn_bundle(ot, dqt, dkt, dvt, ov64, dqv64, dkv64, dvv64)
        print(
            f"\n### 4. Compiled Dynamic Varlen Tiles (max_tiles=16 padded, @mx.compile):\n"
            f"O={bt.o.rel_l2:.5f} | dQ={bt.dq.rel_l2:.5f} | dK={bt.dk.rel_l2:.5f} | dV={bt.dv.rel_l2:.5f} | "
            f"min_cos={bt.min_cosine():.6f} | all_finite={bt.all_finite()}"
        )

        if last_spot is not None:
            print("\n" + format_spot_check_table(last_spot[0], last_spot[1], label="gld-125m dQ (bf16 vs FP64)", k=4))

        if json_out:
            p = Path(json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({
                "hw": hw, "backend": backend, "seeds": seeds,
                "ci_table": ci_records, "large_logit": logit_records,
                "varlen": bundle_to_dict(bv),
            }, indent=2))
            print(f"\nSaved JSON report -> {p}")


def main():
    ap = argparse.ArgumentParser(description="Run full mlx-photon verification suite & error report.")
    ap.add_argument("--backend", default="auto", help="Backend to verify (default: auto)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU stream (zero GPU usage)")
    ap.add_argument("--seeds", type=int, default=3, help="Number of random seeds for CI error bars")
    ap.add_argument("--json-out", help="Optional path to save structured JSON verification report")
    ap.add_argument("--no-tables", action="store_true", help="Run unittest only without printing summary tables")
    args = ap.parse_args()

    os.environ["MLX_PHOTON_BACKEND"] = args.backend
    os.environ["MLX_PHOTON_DEVICE"] = "cpu" if args.cpu else "default"
    os.environ["MLX_PHOTON_SEEDS"] = str(args.seeds)

    t0 = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.discover(str(Path(__file__).resolve().parent), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    dt = time.perf_counter() - t0
    print(f"\nUnit test wall time: {dt:.2f}s | Passed={result.wasSuccessful()}")

    if not args.no_tables and result.wasSuccessful():
        _print_diagnostic_tables(args.backend, args.seeds, "cpu" if args.cpu else "default", args.json_out)

    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
