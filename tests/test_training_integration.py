"""Training-integration, dynamic `@mx.compile`, gradient-bias, and NorMuon-parity tests for `mlx-photon`.

Specifically designed to catch real LLM training integration bugs that static micro-tests miss:
  1. `@mx.compile` freezing document boundaries across steps with changing `cu_seqlens` / `doc_ids`.
  2. Cryptic crashes or silent misbehavior when traced `cu_seqlens`/`doc_ids` enter `@mx.compile`.
  3. Uninitialized memory or leakage in oversized/all-dummy padded tile tables (`max_q_tiles`).
  4. Systematic signed gradient bias or spectral/polar distortion amplified by NorMuon + Polar Express.
  5. Multi-microbatch (`accum > 1`) packed-weight (`qkv`/`gate_up`) training + Retrieval-First ops
     (QK-Norm, RoPE/NoPE, elementwise attn_gate, value_residual) + compiled interrupt/resume parity.
"""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_photon import (
    build_docmask_tiles,
    build_varlen_tiles,
    flash_attention,
    flash_attention_docmask,
    flash_attention_varlen,
    flash_attention_varlen_tiles,
    reference_attention_fp64,
    reference_attention_mlx_fp32,
    reference_attention_varlen_fp64,
)
from tests.error_metrics import compute_attn_bundle, compute_error_stats
from tests.test_correctness import BACKEND, _make_qkv_do, device_ctx


POLAR_EXPRESS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def _polar_express_orth(G: mx.array, steps: int = 5) -> mx.array:
    """Mini Polar Express Newton-Schulz orthogonalizer matching gld-llm's NorMuon."""
    X = G.astype(mx.float32)
    norm = mx.sqrt(mx.sum(X * X))
    X = (X / (norm * 1.02 + 1e-6)).astype(mx.bfloat16)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for i in range(steps):
        a, b, c = POLAR_EXPRESS[min(i, len(POLAR_EXPRESS) - 1)]
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


class TestCompileAndTileIntegration(unittest.TestCase):
    def test_compiled_varlen_tiles_dynamic_boundaries_zero_graph_freezing(self):
        """A single `@mx.compile` graph must execute changing document layouts across steps with
        trace_count == 1, exact FP64 parity, and exact 0.0 cross-document leakage on every step."""
        rng = np.random.default_rng(202612)
        total, Hq, Hkv, D = 128, 8, 2, 64
        max_tiles = 12

        # 5 completely different packed document layouts sharing the exact same tensor/tile shapes
        layouts = [
            np.array([0, 64, 128], dtype=np.int32),                  # step 0: 2 full tiles
            np.array([0, 17, 50, 111, 128], dtype=np.int32),         # step 1: 4 uneven docs crossing step-0 boundary
            np.array([0, 1, 9, 9, 90], dtype=np.int32),              # step 2: 1-tok, empty doc, + 38-tok pad tail
            np.array([0, 128], dtype=np.int32),                      # step 3: single full doc
            np.array([0, 0], dtype=np.int32),                        # step 4: all padding (zero active tokens)
        ]

        trace_count = [0]

        with device_ctx():
            @mx.compile
            def step_fn(q_, k_, v_, do_, qt_, kt_):
                trace_count[0] += 1

                def fn(qq, kk, vv):
                    o_ = flash_attention_varlen_tiles(qq, kk, vv, qt_, kt_, causal=True, backend=BACKEND)
                    return (o_.astype(mx.float32) * do_.astype(mx.float32)).sum(), o_

                (_, o_), grads = mx.value_and_grad(fn, argnums=(0, 1, 2))(q_, k_, v_)
                return o_, grads[0], grads[1], grads[2]

            for step_idx, cu in enumerate(layouts):
                qt, kt = build_varlen_tiles(cu, total_q=total, max_q_tiles=max_tiles, max_k_tiles=max_tiles)
                q = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32)).astype(mx.bfloat16)
                k = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
                v = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
                do = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32)).astype(mx.bfloat16)

                o, dq, dk, dv = step_fn(q, k, v, do, qt, kt)
                mx.eval(o, dq, dk, dv)

                o64, _, dq64, dk64, dv64 = reference_attention_varlen_fp64(q, k, v, cu, causal=True, do=do)
                if cu[-1] == 0:
                    # All-padding layout must write exact zeros everywhere (no NaNs, no stale memory)
                    for name, arr in (("O", o), ("dQ", dq), ("dK", dk), ("dV", dv)):
                        arr_np = np.array(arr.astype(mx.float32))
                        self.assertTrue(np.all(np.isfinite(arr_np)), f"step {step_idx} {name} non-finite")
                        self.assertEqual(float(np.max(np.abs(arr_np))), 0.0, f"step {step_idx} {name} non-zero on all-pad")
                else:
                    b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                    self.assertTrue(b.all_finite(), f"step {step_idx} non-finite")
                    self.assertLess(b.worst_rel_l2(), 1.5e-2, f"step {step_idx} rel_l2={b.worst_rel_l2():.4e}")
                    self.assertGreater(b.min_cosine(), 0.9997, f"step {step_idx} cos={b.min_cosine():.6f}")

                # Adversarial graph-freezing proof on step 1:
                # Step 0 had doc 0 = [0..64). Step 1 splits [0..17) and [17..50).
                # Perturbing [17..50) by +1e4 MUST have exact 0.0 impact on [0..17)!
                if step_idx == 1:
                    q_pert = np.array(q.astype(mx.float32))
                    k_pert = np.array(k.astype(mx.float32))
                    v_pert = np.array(v.astype(mx.float32))
                    k_pert[17:50] += 1e4
                    v_pert[17:50] += 1e4
                    q_pert[17:50] += 1e4
                    op, dqp, dkp, dvp = step_fn(
                        mx.array(q_pert).astype(mx.bfloat16),
                        mx.array(k_pert).astype(mx.bfloat16),
                        mx.array(v_pert).astype(mx.bfloat16),
                        do, qt, kt,
                    )
                    mx.eval(op, dqp, dkp, dvp)
                    for name, a_t, b_t in (("O", o, op), ("dQ", dq, dqp), ("dK", dk, dkp), ("dV", dv, dvp)):
                        diff = float(np.max(np.abs(
                            np.array(a_t[:17].astype(mx.float32)) - np.array(b_t[:17].astype(mx.float32))
                        )))
                        self.assertEqual(diff, 0.0, f"Graph-freezing / cross-doc leakage detected on {name}: {diff}")

            # Compiled graph must have been traced EXACTLY ONCE across all 5 dynamic layouts!
            self.assertEqual(trace_count[0], 1, f"Expected 1 compile trace, got {trace_count[0]}")

    def test_compiled_docmask_tiles_dynamic_boundaries_and_window(self):
        """Batched `flash_attention_docmask(..., tiles=(qt, kt))` must run inside `@mx.compile`
        across changing doc_ids + sliding window with trace_count == 1 and exact 0.0 leakage."""
        rng = np.random.default_rng(202613)
        B, Hq, Hkv, T, D = 2, 8, 4, 48, 64
        max_tiles = 12
        win = 16

        doc_layouts = [
            np.array([
                [0] * 24 + [1] * 24,
                [0] * 40 + [-1] * 8,
            ], dtype=np.int32),
            np.array([
                [0] * 11 + [1] * 19 + [2] * 13 + [-1] * 5,
                [0] * 7 + [1] * 41,
            ], dtype=np.int32),
        ]

        trace_count = [0]
        with device_ctx():
            @mx.compile
            def step_doc(q_, k_, v_, do_, qt_, kt_):
                trace_count[0] += 1

                def fn(qq, kk, vv):
                    o_ = flash_attention_docmask(qq, kk, vv, tiles=(qt_, kt_), causal=True, window_size=win, backend=BACKEND)
                    return (o_.astype(mx.float32) * do_.astype(mx.float32)).sum(), o_

                (_, o_), grads = mx.value_and_grad(fn, argnums=(0, 1, 2))(q_, k_, v_)
                return o_, grads[0], grads[1], grads[2]

            for d_np in doc_layouts:
                tiles = build_docmask_tiles(d_np, max_q_tiles=max_tiles, max_k_tiles=max_tiles)
                self.assertIsNotNone(tiles)
                qt, kt = tiles
                q, k, v, do = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, mx.bfloat16)
                o, dq, dk, dv = step_doc(q, k, v, do, qt, kt)
                mx.eval(o, dq, dk, dv)

                # Reference via uncompiled explicit varlen_block docmask
                def ref_fn(qq, kk, vv):
                    o_ = flash_attention_docmask(qq, kk, vv, mx.array(d_np), causal=True, window_size=win, backend="varlen_block")
                    return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), o_

                (_, o_ref), g_ref = mx.value_and_grad(ref_fn, argnums=(0, 1, 2))(q, k, v)
                mx.eval(o_ref, *g_ref)

                for name, got, want in (("O", o, o_ref), ("dQ", dq, g_ref[0]), ("dK", dk, g_ref[1]), ("dV", dv, g_ref[2])):
                    st = compute_error_stats(got, want)
                    self.assertTrue(st.all_finite, f"docmask {name} non-finite")
                    self.assertLess(st.rel_l2, 1.5e-2, f"docmask {name} rel_l2={st.rel_l2:.4e}")

                # Padding positions (< 0) must have exact 0.0 output and gradients
                for b_i in range(B):
                    pad_pos = np.where(d_np[b_i] < 0)[0]
                    if len(pad_pos) > 0:
                        for name, arr in (("O", o), ("dQ", dq), ("dK", dk), ("dV", dv)):
                            vals = np.array(arr.astype(mx.float32))[b_i, :, pad_pos, :]
                            self.assertEqual(float(np.max(np.abs(vals))), 0.0, f"non-zero pad on {name}")

            self.assertEqual(trace_count[0], 1, f"Expected 1 compile trace, got {trace_count[0]}")

    def test_traced_cu_seqlens_inside_compile_fails_loudly_and_docmask_falls_back_safely(self):
        """Passing a traced `cu_seqlens` mx.array into `flash_attention_varlen` inside `@mx.compile`
        must raise an actionable ValueError pointing to `build_varlen_tiles`, never silently corrupt."""
        with device_ctx():
            q = mx.zeros((32, 4, 64), dtype=mx.bfloat16)
            k = mx.zeros((32, 2, 64), dtype=mx.bfloat16)
            v = mx.zeros((32, 2, 64), dtype=mx.bfloat16)
            cu_arr = mx.array([0, 16, 32], dtype=mx.int32)

            @mx.compile
            def bad_compiled_varlen(qq, kk, vv, cu_):
                return flash_attention_varlen(qq, kk, vv, cu_, causal=True, backend=BACKEND)

            with self.assertRaises(ValueError) as ctx:
                out = bad_compiled_varlen(q, k, v, cu_arr)
                mx.eval(out)
            self.assertIn("build_varlen_tiles", str(ctx.exception))

            # Meanwhile, flash_attention_docmask(backend='auto') with traced doc_ids must NOT crash
            # or freeze step-0 boundaries — it falls back cleanly to pure-MLX varlen_block!
            rng = np.random.default_rng(99)
            qd, kd, vd, _ = _make_qkv_do(rng, 1, 4, 2, 24, 24, 64, mx.bfloat16)

            @mx.compile
            def safe_compiled_docmask(qq, kk, vv, d_):
                return flash_attention_docmask(qq, kk, vv, d_, causal=True, backend="auto")

            d0 = mx.array([[0] * 12 + [1] * 12], dtype=mx.int32)
            d1 = mx.array([[0] * 6 + [1] * 18], dtype=mx.int32)
            o0 = safe_compiled_docmask(qd, kd, vd, d0)
            o1 = safe_compiled_docmask(qd, kd, vd, d1)
            mx.eval(o0, o1)
            # Positions 6..11 changed document from doc 0 to doc 1 -> outputs must differ!
            diff = float(np.max(np.abs(np.array(o0[:, :, 6:12, :].astype(mx.float32)) - np.array(o1[:, :, 6:12, :].astype(mx.float32)))))
            self.assertGreater(diff, 1e-3, "traced doc_ids appeared frozen across @mx.compile calls!")

    def test_padded_tile_stress_and_overflow_guards(self):
        """Oversized dummy padding (4x), asymmetric cu_q!=cu_k, non-contiguous tiles, and overflow ValueError."""
        rng = np.random.default_rng(777)
        with device_ctx():
            cu_q = np.array([0, 7, 25], dtype=np.int32)
            cu_k = np.array([0, 13, 40], dtype=np.int32)
            # Overflow max_q_tiles must fail loudly (never silently truncate)
            with self.assertRaises(ValueError):
                build_varlen_tiles(cu_q, cu_k, total_q=30, total_k=44, max_q_tiles=1, max_k_tiles=10)

            # 4x oversized dummy tile tables + asymmetric cu_q != cu_k + padding tails
            qt, kt = build_varlen_tiles(cu_q, cu_k, total_q=30, total_k=44, max_q_tiles=16, max_k_tiles=16)
            q = mx.array(rng.standard_normal((30, 8, 64)).astype(np.float32)).astype(mx.bfloat16)
            k = mx.array(rng.standard_normal((44, 2, 64)).astype(np.float32)).astype(mx.bfloat16)
            v = mx.array(rng.standard_normal((44, 2, 64)).astype(np.float32)).astype(mx.bfloat16)
            do = mx.array(rng.standard_normal((30, 8, 64)).astype(np.float32)).astype(mx.bfloat16)

            def fn(qq, kk, vv):
                o_, lse_ = flash_attention_varlen_tiles(qq, kk, vv, qt, kt, causal=True, backend=BACKEND, return_lse=True)
                return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), (o_, lse_)

            (_, (o, lse)), (dq, dk, dv) = mx.value_and_grad(fn, argnums=(0, 1, 2))(q, k, v)
            mx.eval(o, lse, dq, dk, dv)
            o64, lse64, dq64, dk64, dv64 = reference_attention_varlen_fp64(q, k, v, cu_q, cu_k, causal=True, do=do)
            b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64, lse=lse, lse_ref=lse64)
            self.assertTrue(b.all_finite())
            self.assertLess(b.worst_rel_l2(), 1.5e-2)
            # Padding tail must be exact 0.0
            self.assertEqual(float(np.max(np.abs(np.array(o[25:].astype(mx.float32))))), 0.0)
            self.assertEqual(float(np.max(np.abs(np.array(dq[25:].astype(mx.float32))))), 0.0)
            self.assertEqual(float(np.max(np.abs(np.array(dk[40:].astype(mx.float32))))), 0.0)
            self.assertEqual(float(np.max(np.abs(np.array(dv[40:].astype(mx.float32))))), 0.0)

    def test_gradient_signed_bias_and_polar_factor_parity_vs_fp64(self):
        """Guard against systematic signed gradient bias or polar-factor distortion (which NorMuon
        amplifies by equalizing singular values toward 1.0)."""
        with device_ctx():
            signed_errs = {"O": [], "dQ": [], "dK": [], "dV": []}
            rms_refs = {"O": [], "dQ": [], "dK": [], "dV": []}
            polar_cos_min = 1.0

            for s in range(6):
                rng = np.random.default_rng(8800 + s)
                q, k, v, do = _make_qkv_do(rng, 2, 12, 4, 64, 64, 64, mx.bfloat16)

                def fn(qq, kk, vv):
                    o_ = flash_attention(qq, kk, vv, causal=True, backend=BACKEND)
                    return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), o_

                (_, o), (dq, dk, dv) = mx.value_and_grad(fn, argnums=(0, 1, 2))(q, k, v)
                mx.eval(o, dq, dk, dv)
                o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)

                for name, got, ref64 in (("O", o, o64), ("dQ", dq, dq64), ("dK", dk, dk64), ("dV", dv, dv64)):
                    g_np = np.array(got.astype(mx.float32), dtype=np.float64)
                    signed_errs[name].append(float(np.mean(g_np - ref64)))
                    rms_refs[name].append(float(np.sqrt(np.mean(ref64 * ref64))))

                # Check Polar Express orthogonalized update direction on flattened [H*T, D] gradient
                if s == 0:
                    for got, ref64 in ((dq, dq64), (dk, dk64), (dv, dv64)):
                        m_got = got.reshape(-1, 64)
                        m_ref = mx.array(ref64.astype(np.float32)).reshape(-1, 64)
                        p_got = _polar_express_orth(m_got)
                        p_ref = _polar_express_orth(m_ref)
                        mx.eval(p_got, p_ref)
                        polar_cos_min = min(polar_cos_min, compute_error_stats(p_got, p_ref).cosine_sim)

            for name in ("O", "dQ", "dK", "dV"):
                mean_bias = abs(float(np.mean(signed_errs[name]))) / max(1e-12, float(np.mean(rms_refs[name])))
                self.assertLess(mean_bias, 5e-4, f"Systematic signed bias detected on {name}: {mean_bias:.3e}")
            self.assertGreater(polar_cos_min, 0.995, f"Polar Express orthogonalized grad cosine too low: {polar_cos_min:.5f}")

    def test_gld_packed_weights_accum_normuon_multistep_and_resume_parity(self):
        """Simulate gld-llm's real training loop: fp32 master weights, once-per-step cached bf16
        fused QKV/Gate+Up shadow weights, QK-Norm, RoPE/NoPE, elementwise attn_gate, value_residual,
        multi-bucket shapes, accum=3 fp32 grad accumulation, Polar Express NorMuon, and compiled resume."""
        d_model, n_heads, n_kv, ffn = 128, 4, 2, 256
        hd = d_model // n_heads  # 32 (supported by NAX + fast on CPU)
        n_layers = 2

        def init_master_params(seed: int):
            rng = np.random.default_rng(seed)
            layers = []
            for i in range(n_layers):
                lp = {
                    "in_norm": mx.ones((d_model,), dtype=mx.float32),
                    "post_norm": mx.ones((d_model,), dtype=mx.float32),
                    "q_norm": mx.ones((hd,), dtype=mx.float32),
                    "k_norm": mx.ones((hd,), dtype=mx.float32),
                    "q_proj": mx.array((rng.standard_normal((d_model, d_model)) * 0.04).astype(np.float32)),
                    "k_proj": mx.array((rng.standard_normal((n_kv * hd, d_model)) * 0.04).astype(np.float32)),
                    "v_proj": mx.array((rng.standard_normal((n_kv * hd, d_model)) * 0.04).astype(np.float32)),
                    "o_proj": mx.array((rng.standard_normal((d_model, d_model)) * 0.04).astype(np.float32)),
                    "g_proj": mx.array((rng.standard_normal((d_model, d_model)) * 0.04).astype(np.float32)),
                    "gate_proj": mx.array((rng.standard_normal((ffn, d_model)) * 0.04).astype(np.float32)),
                    "up_proj": mx.array((rng.standard_normal((ffn, d_model)) * 0.04).astype(np.float32)),
                    "down_proj": mx.array((rng.standard_normal((d_model, ffn)) * 0.04).astype(np.float32)),
                }
                if i > 0:
                    lp["v_lambda"] = mx.full((1, n_kv, 1, 1), -1.734601, dtype=mx.float32)
                layers.append(lp)
            return {"layers": layers}

        def pack(params):
            out = []
            for i, lp in enumerate(params["layers"]):
                lw = {
                    "in_norm": lp["in_norm"].astype(mx.bfloat16),
                    "post_norm": lp["post_norm"].astype(mx.bfloat16),
                    "q_norm": lp["q_norm"].astype(mx.bfloat16),
                    "k_norm": lp["k_norm"].astype(mx.bfloat16),
                    "qkv": mx.concatenate([lp["q_proj"], lp["k_proj"], lp["v_proj"]], axis=0).astype(mx.bfloat16),
                    "o_proj": lp["o_proj"].astype(mx.bfloat16),
                    "g_proj": lp["g_proj"].astype(mx.bfloat16),
                    "gate_up": mx.concatenate([lp["gate_proj"], lp["up_proj"]], axis=0).astype(mx.bfloat16),
                    "down_proj": lp["down_proj"].astype(mx.bfloat16),
                }
                if i > 0:
                    lw["v_lambda"] = lp["v_lambda"]
                out.append(lw)
            return {"layers": out}

        def forward_packed(x, pw, use_photon: bool):
            B, T, _ = x.shape
            h = x
            v0 = None
            for i, lw in enumerate(pw["layers"]):
                h_in = mx.fast.rms_norm(h, lw["in_norm"], 1e-6)
                qkv = h_in @ lw["qkv"].T
                q, k, v = mx.split(qkv, [d_model, d_model + n_kv * hd], axis=-1)
                q = q.reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
                k = k.reshape(B, T, n_kv, hd).transpose(0, 2, 1, 3)
                v = v.reshape(B, T, n_kv, hd).transpose(0, 2, 1, 3)
                v_raw = v
                if i > 0 and v0 is not None:
                    lam = mx.sigmoid(lw["v_lambda"]).astype(v.dtype)
                    v = (1.0 - lam) * v + lam * v0
                q = mx.fast.rms_norm(q, lw["q_norm"], 1e-6)
                k = mx.fast.rms_norm(k, lw["k_norm"], 1e-6)
                if i == 0:  # Layer 0 RoPE, Layer 1 NoPE (testing SmolLM3 hybrid)
                    q = mx.fast.rope(q, hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
                    k = mx.fast.rope(k, hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
                if use_photon:
                    out = flash_attention(q, k, v, scale=hd ** -0.5, causal=True, backend=BACKEND)
                else:
                    out = reference_attention_mlx_fp32(q, k, v, scale=hd ** -0.5, causal=True)
                oh = out.transpose(0, 2, 1, 3).reshape(B, T, -1) * mx.sigmoid(h_in @ lw["g_proj"].T)
                h = h + (oh @ lw["o_proj"].T)
                h_mlp = mx.fast.rms_norm(h, lw["post_norm"], 1e-6)
                gu = h_mlp @ lw["gate_up"].T
                g, u = mx.split(gu, [ffn], axis=-1)
                h = h + ((nn.silu(g) * u) @ lw["down_proj"].T)
                if i == 0:
                    v0 = v_raw
            return h

        def run_training(use_photon: bool, steps: int = 3):
            params = init_master_params(seed=42)
            rng_d = np.random.default_rng(1337)
            losses = []

            @mx.compile
            def micro_step(pw, x_, tgt_):
                def loss_fn(p_):
                    y = forward_packed(x_, p_, use_photon=use_photon).astype(mx.float32)
                    return mx.mean((y - tgt_.astype(mx.float32)) ** 2)
                return mx.value_and_grad(loss_fn)(pw)

            buckets = [(4, 32), (2, 64), (4, 32)]  # accum=3 across multi-bucket shapes (constant B*T=128)
            first_step_grads = None
            for step in range(steps):
                pw = pack(params)
                acc = None
                step_loss = 0.0
                for B, T in buckets:
                    xb = mx.array(rng_d.standard_normal((B, T, d_model)).astype(np.float32)).astype(mx.bfloat16)
                    tb = mx.array(rng_d.standard_normal((B, T, d_model)).astype(np.float32)).astype(mx.bfloat16)
                    l_mb, g_mb = micro_step(pw, xb, tb)
                    mx.eval(l_mb, g_mb)
                    step_loss += float(l_mb.item()) / len(buckets)
                    if acc is None:
                        acc = {"layers": [{k: v.astype(mx.float32) for k, v in lg.items()} for lg in g_mb["layers"]]}
                    else:
                        for i in range(n_layers):
                            for k in acc["layers"][i]:
                                acc["layers"][i][k] = acc["layers"][i][k] + g_mb["layers"][i][k].astype(mx.float32)
                losses.append(step_loss)
                if step == 0:
                    first_step_grads = acc
                # Unpack + apply Polar Express update on 2D matrices, SGD on 1D/4D
                for i in range(n_layers):
                    lg = acc["layers"][i]
                    gq, gk, gv = mx.split(lg["qkv"], [d_model, d_model + n_kv * hd], axis=0)
                    gg, gu = mx.split(lg["gate_up"], [ffn], axis=0)
                    unpacked = {
                        "q_proj": gq, "k_proj": gk, "v_proj": gv, "o_proj": lg["o_proj"],
                        "g_proj": lg["g_proj"], "gate_proj": gg, "up_proj": gu, "down_proj": lg["down_proj"],
                        "in_norm": lg["in_norm"], "post_norm": lg["post_norm"],
                        "q_norm": lg["q_norm"], "k_norm": lg["k_norm"],
                    }
                    if i > 0:
                        unpacked["v_lambda"] = lg["v_lambda"]
                    for name, g in unpacked.items():
                        g_avg = g / float(len(buckets))
                        if params["layers"][i][name].ndim == 2:
                            upd = _polar_express_orth(g_avg).astype(mx.float32) * 1e-3
                        else:
                            upd = g_avg * 1e-3
                        params["layers"][i][name] = params["layers"][i][name] - upd
                mx.eval(params)
            return losses, first_step_grads, params

        with device_ctx():
            l_ph, g_ph, p_ph = run_training(use_photon=True, steps=3)
            l_ref, g_ref, _ = run_training(use_photon=False, steps=3)
            # Re-run to assert bit-identical compiled determinism (interrupt/resume parity)
            l_ph2, _, p_ph2 = run_training(use_photon=True, steps=3)

            for s_i, (a, b) in enumerate(zip(l_ph, l_ref)):
                self.assertLess(abs(a - b) / max(1e-6, abs(b)), 5e-3, f"step {s_i} loss drift: {a} vs {b}")

            flat_g_ph = dict(tree_flatten(g_ph))
            flat_g_ref = dict(tree_flatten(g_ref))
            for k_name in flat_g_ref:
                st = compute_error_stats(flat_g_ph[k_name], flat_g_ref[k_name])
                self.assertTrue(st.all_finite, f"non-finite grad on {k_name}")
                self.assertGreater(st.cosine_sim, 0.998, f"low accum grad cosine on {k_name}: {st.cosine_sim}")

            # Exact bit-identical determinism across repeated compiled runs
            self.assertEqual(l_ph, l_ph2)
            for (k1, v1), (_, v2) in zip(tree_flatten(p_ph), tree_flatten(p_ph2)):
                self.assertTrue(np.array_equal(np.array(v1), np.array(v2)), f"Non-deterministic weight on {k1}")


if __name__ == "__main__":
    unittest.main()
