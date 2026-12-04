"""Extensive forward + backward correctness verification suite for `mlx-photon`.

By default, every test routes through `backend="auto"` (the default user path). Override with:
  MLX_PHOTON_BACKEND=mlx_sdpa|ref_fp32|nax
  MLX_PHOTON_DEVICE=cpu|gpu
  MLX_PHOTON_SEEDS=5
"""

import contextlib
import os
import unittest

import mlx.core as mx
import numpy as np

from mlx_photon import (
    flash_attention,
    flash_attention_docmask,
    flash_attention_varlen,
    reference_attention_fp64,
    reference_attention_varlen_fp64,
)
from tests.error_metrics import compute_attn_bundle, compute_error_stats, summarize_ci95

BACKEND = os.environ.get("MLX_PHOTON_BACKEND", "auto")
DEVICE_MODE = os.environ.get("MLX_PHOTON_DEVICE", "default").lower()
N_SEEDS = int(os.environ.get("MLX_PHOTON_SEEDS", "3"))


def device_ctx():
    if DEVICE_MODE == "cpu":
        return mx.stream(mx.cpu)
    if DEVICE_MODE == "gpu":
        return mx.stream(mx.gpu)
    return contextlib.nullcontext()


def _run_dense_fwd_bwd(q, k, v, do, *, scale=None, causal=True, window_size=-1, mask=None, backend=None, return_lse=False):
    b = BACKEND if backend is None else backend

    def loss_fn(q_, k_, v_):
        res = flash_attention(
            q_, k_, v_, scale=scale, causal=causal, window_size=window_size, mask=mask,
            backend=b, return_lse=return_lse,
        )
        o = res[0] if return_lse else res
        loss = (o.astype(mx.float32) * do.astype(mx.float32)).sum()
        return loss, res

    (_, res), (dq, dk, dv) = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)
    if return_lse:
        o, lse = res
        mx.eval(o, lse, dq, dk, dv)
        return o, lse, dq, dk, dv
    mx.eval(res, dq, dk, dv)
    return res, None, dq, dk, dv


def _run_varlen_fwd_bwd(q, k, v, do, cu_q, cu_k=None, *, scale=None, causal=True, window_size=-1, backend=None, return_lse=False):
    b = BACKEND if backend is None else backend

    def loss_fn(q_, k_, v_):
        res = flash_attention_varlen(
            q_, k_, v_, cu_q, cu_k, scale=scale, causal=causal, window_size=window_size,
            backend=b, return_lse=return_lse,
        )
        o = res[0] if return_lse else res
        loss = (o.astype(mx.float32) * do.astype(mx.float32)).sum()
        return loss, res

    (_, res), (dq, dk, dv) = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)
    if return_lse:
        o, lse = res
        mx.eval(o, lse, dq, dk, dv)
        return o, lse, dq, dk, dv
    mx.eval(res, dq, dk, dv)
    return res, None, dq, dk, dv


def _make_qkv_do(rng, B, Hq, Hkv, Tq, Tk, D, dtype, scale_q=1.0, scale_do=1.0):
    q = mx.array((rng.standard_normal((B, Hq, Tq, D)) * scale_q).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal((B, Hkv, Tk, D)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.standard_normal((B, Hkv, Tk, D)).astype(np.float32)).astype(dtype)
    do = mx.array((rng.standard_normal((B, Hq, Tq, D)) * scale_do).astype(np.float32)).astype(dtype)
    return q, k, v, do


def _tol_for_dtype(dtype):
    """Strict rel_L2 & cosine tolerances vs CPU FP64 ground truth."""
    if dtype == mx.float32:
        # On Apple M5 GPU, Metal 4 NAX runs default float32 matmuls in 10-bit TF32 relaxed precision
        # (~7.7e-4 per matmul -> ~1.8e-3 across attention fwd+bwd). CPU uses strict IEEE fp32 (<1e-4).
        if mx.default_device().type == mx.DeviceType.gpu:
            return 3e-3, 0.99998
        return 1e-4, 0.999999
    if dtype == mx.float16:
        return 3e-3, 0.99995
    # bfloat16 has 7 mantissa bits (~0.4% ULP); typical rel_L2 is 0.2-0.6%
    return 1.2e-2, 0.9998


class TestAttentionCorrectness(unittest.TestCase):
    def test_fp64_reference_against_finite_differences(self):
        """Verify our independent float64 analytical backward matches central finite differences
        to < 1e-7 across dense causal GQA, bidirectional sliding window, and packed varlen."""
        rng = np.random.default_rng(1)
        eps = 1e-6

        # 1. Dense causal GQA + sliding window
        q = rng.standard_normal((2, 6, 9, 8))
        k = rng.standard_normal((2, 2, 11, 8))
        v = rng.standard_normal((2, 2, 11, 8))
        do = rng.standard_normal((2, 6, 9, 8))
        for causal, win in ((True, -1), (False, -1), (True, 5), (False, 4)):
            _, _, dq, dk, dv = reference_attention_fp64(q, k, v, causal=causal, window_size=win, do=do)
            for name, arr, grad in (("q", q, dq), ("k", k, dk), ("v", v, dv)):
                direction = rng.standard_normal(arr.shape)
                arr_p, arr_m = arr + eps * direction, arr - eps * direction
                kw = {"q": q, "k": k, "v": v}
                kw_p, kw_m = {**kw, name: arr_p}, {**kw, name: arr_m}
                o_p, _ = reference_attention_fp64(**kw_p, causal=causal, window_size=win)
                o_m, _ = reference_attention_fp64(**kw_m, causal=causal, window_size=win)
                fd = float(np.sum((o_p - o_m) * do) / (2.0 * eps))
                ana = float(np.sum(grad * direction))
                self.assertLess(abs(fd - ana) / max(1.0, abs(ana)), 1e-7, f"FD mismatch dense {name} causal={causal} win={win}")

        # 2. Packed varlen with empty seq and padding tail
        qv = rng.standard_normal((15, 6, 8))
        kv = rng.standard_normal((15, 2, 8))
        vv = rng.standard_normal((15, 2, 8))
        dov = rng.standard_normal((15, 6, 8))
        cu = np.array([0, 4, 4, 11, 13], dtype=np.int32)  # doc1 empty, tail [13:15] padded
        _, _, dqv, dkv, dvv = reference_attention_varlen_fp64(qv, kv, vv, cu, causal=True, do=dov)
        for name, arr, grad in (("q", qv, dqv), ("k", kv, dkv), ("v", vv, dvv)):
            direction = rng.standard_normal(arr.shape)
            kw = {"q": qv, "k": kv, "v": vv}
            o_p, _ = reference_attention_varlen_fp64(**{**kw, name: arr + eps * direction}, cu_seqlens_q=cu, causal=True)
            o_m, _ = reference_attention_varlen_fp64(**{**kw, name: arr - eps * direction}, cu_seqlens_q=cu, causal=True)
            fd = float(np.sum((o_p - o_m) * dov) / (2.0 * eps))
            ana = float(np.sum(grad * direction))
            self.assertLess(abs(fd - ana) / max(1.0, abs(ana)), 1e-7, f"FD mismatch varlen {name}")

    def test_canonical_training_shapes_multiseed_ci(self):
        """Multi-seed verification across GLD-LLM (125M/350M/760M), Llama/Qwen, MHA, and MQA shapes."""
        configs = [
            ("gld-125m-gqa", 2, 12, 4, 64, 64, mx.bfloat16),
            ("gld-350m-gqa", 1, 16, 4, 96, 64, mx.bfloat16),
            ("gld-760m-hd96", 1, 16, 4, 64, 96, mx.bfloat16),
            ("llama-hd128", 1, 8, 2, 64, 128, mx.bfloat16),
            ("mha-fp16", 2, 8, 8, 64, 64, mx.float16),
            ("mqa-fp32", 2, 8, 1, 48, 64, mx.float32),
        ]
        with device_ctx():
            for name, B, Hq, Hkv, T, D, dtype in configs:
                max_rel, min_cos = _tol_for_dtype(dtype)
                dq_rels, dk_rels, dv_rels, o_rels = [], [], [], []
                for seed in range(N_SEEDS):
                    rng = np.random.default_rng(1000 + seed)
                    q, k, v, do = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, dtype)
                    o, lse, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True, return_lse=True)
                    o64, lse64, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
                    b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64, lse=lse, lse_ref=lse64)
                    self.assertTrue(b.all_finite(), f"{name} seed={seed}: non-finite values")
                    self.assertLess(b.worst_rel_l2(), max_rel, f"{name} seed={seed}: rel_L2={b.worst_rel_l2():.4e}")
                    self.assertGreater(b.min_cosine(), min_cos, f"{name} seed={seed}: cos={b.min_cosine():.6f}")
                    lse_tol = 5e-3 if mx.default_device().type == mx.DeviceType.gpu else 1e-4
                    self.assertLess(b.lse.max_abs, lse_tol, f"{name} seed={seed}: lse max_abs={b.lse.max_abs}")
                    o_rels.append(b.o.rel_l2)
                    dq_rels.append(b.dq.rel_l2)
                    dk_rels.append(b.dk.rel_l2)
                    dv_rels.append(b.dv.rel_l2)
                ci = summarize_ci95(dq_rels)
                self.assertLess(ci.mean + ci.ci95, max_rel * 1.25, f"{name}: 95% CI upper bound exceeded")

    def test_large_logit_sharp_softmax_regime(self):
        """Regression suite for MLX #4910: large pre-softmax logits (up to |S| = 60) must NOT blow
        up dQ/dK/dV error in bf16 or fp16 (requires fp32 score computation in backward)."""
        rng = np.random.default_rng(4910)
        B, Hq, Hkv, T, D = 2, 12, 4, 128, 64
        with device_ctx():
            is_cpu = mx.default_device().type == mx.DeviceType.cpu
            for dtype, gpu_max_rel in ((mx.bfloat16, 1.5e-2), (mx.float16, 4e-3)):
                for target_logit in (10.0, 25.0, 30.0, 45.0, 60.0):
                    # On Metal GPU, fused SDPA keeps S in fp32 (strict 1.5% bf16 gate across all logits).
                    # On CPU fallback, MLX computes Q@K^T in input dtype (bf16 step = |S|/128), so allow
                    # input-dtype score rounding on CPU while keeping strict GPU gates.
                    max_rel = (
                        max(gpu_max_rel, 1.2e-3 * target_logit)
                        if (is_cpu and dtype == mx.bfloat16 and BACKEND in ("auto", "mlx_sdpa"))
                        else gpu_max_rel
                    )
                    q_np = rng.standard_normal((B, Hq, T, D)).astype(np.float32)
                    k_np = rng.standard_normal((B, Hkv, T, D)).astype(np.float32)
                    v_np = rng.standard_normal((B, Hkv, T, D)).astype(np.float32)
                    do_np = rng.standard_normal((B, Hq, T, D)).astype(np.float32)
                    s0 = np.abs(np.einsum("bhtd,bhsd->bhts", q_np[:1, :4, :64], k_np[:1, :, :64])).max() / (D ** 0.5)
                    q_np *= target_logit / max(s0, 1e-6)
                    q, k, v, do = (mx.array(t).astype(dtype) for t in (q_np, k_np, v_np, do_np))

                    o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True)
                    o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
                    b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                    self.assertTrue(b.all_finite(), f"non-finite at target_logit={target_logit}, dtype={dtype}")
                    self.assertLess(
                        b.worst_rel_l2(), max_rel,
                        f"large-logit blowup at |S|={target_logit}, dtype={dtype}: "
                        f"o={b.o.rel_l2:.4f} dq={b.dq.rel_l2:.4f} dk={b.dk.rel_l2:.4f} dv={b.dv.rel_l2:.4f}",
                    )

    def test_adversarial_distributions_and_small_cotangents(self):
        """All-zero, identical keys (uniform softmax), single-spike softmax, extreme magnitudes,
        small cotangents (MLX #5012), and zero-bias gradient check."""
        rng = np.random.default_rng(5012)
        B, Hq, Hkv, T, D = 2, 6, 2, 32, 64
        with device_ctx():
            # 1. All-zero Q/K/V
            z_q = mx.zeros((B, Hq, T, D), dtype=mx.bfloat16)
            z_k = mx.zeros((B, Hkv, T, D), dtype=mx.bfloat16)
            z_v = mx.zeros((B, Hkv, T, D), dtype=mx.bfloat16)
            do = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
            o, _, dq, dk, dv = _run_dense_fwd_bwd(z_q, z_k, z_v, do, causal=True)
            o64, _, dq64, dk64, dv64 = reference_attention_fp64(z_q, z_k, z_v, causal=True, do=do)
            b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
            self.assertTrue(b.all_finite())
            self.assertEqual(b.o.max_abs, 0.0)
            self.assertLess(b.dv.rel_l2, 1e-2)

            # 2. Identical keys (exact uniform causal attention 1/(t+1))
            q = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)
            k_one = mx.broadcast_to(mx.ones((B, Hkv, 1, D), dtype=mx.bfloat16), (B, Hkv, T, D))
            v = mx.array(rng.standard_normal((B, Hkv, T, D)).astype(np.float32)).astype(mx.bfloat16)
            o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k_one, v, do, causal=True)
            o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k_one, v, causal=True, do=do)
            b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
            self.assertTrue(b.all_finite())
            self.assertLess(b.o.rel_l2, 1e-2)
            self.assertLess(b.dv.rel_l2, 1e-2)

            # 3. Small cotangents (dO ~ 1e-4, MLX #5012) & large cotangents (dO ~ 1e2)
            for scale_do in (1e-4, 1e2):
                q, k, v, do_s = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, mx.bfloat16, scale_do=scale_do)
                o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do_s, causal=True)
                o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do_s)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                self.assertTrue(b.all_finite(), f"non-finite for scale_do={scale_do}")
                self.assertLess(b.worst_rel_l2(), 1.5e-2, f"scale_do={scale_do}: rel_l2={b.worst_rel_l2()}")

            # 4. Zero-bias check on gradients in bf16
            q, k, v, do_n = _make_qkv_do(rng, 2, 8, 4, 64, 64, 64, mx.bfloat16)
            o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do_n, causal=True)
            o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do_n)
            b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
            for name, st in (("o", b.o), ("dq", b.dq), ("dk", b.dk), ("dv", b.dv)):
                self.assertLess(abs(st.mean_err), max(1e-3, 0.25 * st.std_err), f"systematic bias in {name}: {st.mean_err}")

    def test_causal_isolation_and_zero_future_leakage(self):
        """Perturbing future keys/values/dO must produce EXACT 0.0 change in earlier outputs."""
        rng = np.random.default_rng(99)
        B, Hq, Hkv, T, D = 2, 8, 4, 48, 64
        cut = 23
        with device_ctx():
            q, k, v, do = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, mx.float32)
            o1, _, dq1, dk1, dv1 = _run_dense_fwd_bwd(q, k, v, do, causal=True)

            # Perturb K and V strictly after `cut` by +1e4
            k_np, v_np = np.array(k), np.array(v)
            k_np[:, :, cut + 1:, :] += 1e4
            v_np[:, :, cut + 1:, :] -= 1e4
            o2, _, dq2, _, _ = _run_dense_fwd_bwd(q, mx.array(k_np), mx.array(v_np), do, causal=True)

            # Outputs AND dQ at positions <= cut must be bit-identical (zero future leakage)
            self.assertEqual(float(mx.abs(o1[:, :, :cut + 1, :] - o2[:, :, :cut + 1, :]).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dq1[:, :, :cut + 1, :] - dq2[:, :, :cut + 1, :]).max().item()), 0.0)

            # Perturb Q and dO strictly BEFORE `cut` -> dK and dV at positions >= cut must be unchanged
            q_np, do_np = np.array(q), np.array(do)
            q_np[:, :, :cut, :] += 1e3
            do_np[:, :, :cut, :] -= 1e3
            _, _, _, dk3, dv3 = _run_dense_fwd_bwd(mx.array(q_np), k, v, mx.array(do_np), causal=True)
            self.assertEqual(float(mx.abs(dk1[:, :, cut:, :] - dk3[:, :, cut:, :]).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dv1[:, :, cut:, :] - dv3[:, :, cut:, :]).max().item()), 0.0)

    def test_non_causal_sliding_window_asymmetric_and_masks(self):
        """Non-causal, causal & bidirectional sliding windows, asymmetric Tq != Tk, custom scale,
        and explicit boolean / additive masks."""
        rng = np.random.default_rng(77)
        cases = [
            ("non_causal", 2, 8, 4, 48, 48, 64, False, -1, None, None),
            ("win_causal_1", 1, 4, 2, 32, 32, 64, True, 1, None, None),
            ("win_causal_16", 2, 8, 4, 48, 48, 64, True, 16, None, None),
            ("win_bidir_9", 1, 4, 2, 33, 33, 64, False, 9, None, None),
            ("asym_causal", 2, 6, 2, 16, 48, 64, True, -1, None, None),
            ("asym_win_causal", 1, 6, 2, 12, 36, 64, True, 10, None, None),
            ("custom_scale", 1, 4, 2, 32, 32, 64, True, -1, 0.25, None),
            ("bool_mask", 2, 4, 2, 24, 24, 64, False, -1, None, "bool"),
            ("add_mask", 2, 4, 2, 24, 24, 64, True, -1, None, "add"),
        ]
        with device_ctx():
            for name, B, Hq, Hkv, Tq, Tk, D, causal, win, sc, mkind in cases:
                q, k, v, do = _make_qkv_do(rng, B, Hq, Hkv, Tq, Tk, D, mx.float32)
                mask = None
                if mkind == "bool":
                    m = rng.random((B, 1, Tq, Tk)) > 0.3
                    m[:, :, :, 0] = True  # ensure every row has >= 1 valid key
                    mask = mx.array(m)
                elif mkind == "add":
                    mask = mx.array((rng.standard_normal((B, 1, Tq, Tk)) * 0.5).astype(np.float32))

                o, lse, dq, dk, dv = _run_dense_fwd_bwd(
                    q, k, v, do, scale=sc, causal=causal, window_size=win, mask=mask, return_lse=True
                )
                o64, lse64, dq64, dk64, dv64 = reference_attention_fp64(
                    q, k, v, scale=sc, causal=causal, window_size=win, mask=mask, do=do
                )
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64, lse=lse, lse_ref=lse64)
                self.assertTrue(b.all_finite(), f"{name}: non-finite")
                f32_tol, _ = _tol_for_dtype(mx.float32)
                self.assertLess(b.worst_rel_l2(), f32_tol, f"{name}: rel_l2={b.worst_rel_l2():.3e}")

    def test_varlen_exact_equivalence_and_zero_cross_doc_leakage(self):
        """Packed `flash_attention_varlen` (default path) must match both independent per-doc
        attention and float64 varlen reference, with EXACT 0.0 cross-document & tail leakage."""
        rng = np.random.default_rng(2026)
        # Pathological mix: 1-token doc, empty doc (0), odd/prime lengths, unaligned >64, plus 5-token padding tail
        doc_lens = [1, 7, 0, 13, 31, 33, 65]
        cu_np = np.concatenate([[0], np.cumsum(doc_lens)]).astype(np.int32)
        total = int(cu_np[-1]) + 5  # 5 trailing pad tokens
        Hq, Hkv, D = 12, 4, 64

        with device_ctx():
            for dtype in (mx.float32, mx.bfloat16):
                max_rel, min_cos = _tol_for_dtype(dtype)
                q = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32)).astype(dtype)
                k = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32)).astype(dtype)
                v = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32)).astype(dtype)
                do = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32)).astype(dtype)

                o, lse, dq, dk, dv = _run_varlen_fwd_bwd(q, k, v, do, cu_np, causal=True, return_lse=True)
                o64, lse64, dq64, dk64, dv64 = reference_attention_varlen_fp64(q, k, v, cu_np, causal=True, do=do)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64, lse=lse, lse_ref=lse64)
                self.assertTrue(b.all_finite(), f"varlen {dtype}: non-finite")
                self.assertLess(b.worst_rel_l2(), max_rel, f"varlen {dtype}: rel_l2={b.worst_rel_l2():.4e}")
                self.assertGreater(b.min_cosine(), min_cos)

                # Padding tail [cu[-1]:total] must have EXACT 0.0 output and gradients
                tail = int(cu_np[-1])
                for tname, tarr in (("O", o), ("dQ", dq), ("dK", dk), ("dV", dv)):
                    self.assertEqual(float(mx.abs(tarr[tail:]).max().item()), 0.0, f"varlen {dtype} non-zero pad tail {tname}")

            # Strict zero cross-document leakage test in fp32: perturb doc #3 and pad tail by +1e5
            q = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32))
            k = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32))
            v = mx.array(rng.standard_normal((total, Hkv, D)).astype(np.float32))
            do = mx.array(rng.standard_normal((total, Hq, D)).astype(np.float32))
            o0, _, dq0, dk0, dv0 = _run_varlen_fwd_bwd(q, k, v, do, cu_np, causal=True)

            s3, e3 = int(cu_np[3]), int(cu_np[4])
            tail = int(cu_np[-1])
            q_p, k_p, v_p, do_p = np.array(q), np.array(k), np.array(v), np.array(do)
            for arr in (q_p, k_p, v_p, do_p):
                arr[s3:e3] += 1e5
                arr[tail:] -= 1e5
            o1, _, dq1, dk1, dv1 = _run_varlen_fwd_bwd(
                mx.array(q_p), mx.array(k_p), mx.array(v_p), mx.array(do_p), cu_np, causal=True
            )

            # Every position outside doc #3 and outside tail must be EXACTLY unchanged (0.0 diff)
            keep = np.ones((total,), dtype=bool)
            keep[s3:e3] = False
            keep[tail:] = False
            for tname, a0, a1 in (("O", o0, o1), ("dQ", dq0, dq1), ("dK", dk0, dk1), ("dV", dv0, dv1)):
                diff = float(np.abs(np.array(a0)[keep] - np.array(a1)[keep]).max())
                self.assertEqual(diff, 0.0, f"CROSS-DOC LEAKAGE in {tname}: max diff {diff}")

    def test_varlen_asymmetric_window_and_batched_docmask(self):
        """Test asymmetric cu_seqlens_q != cu_seqlens_k, varlen sliding window, non-causal varlen,
        and batched `flash_attention_docmask(q, k, v, doc_ids)` with -1 pad tokens."""
        rng = np.random.default_rng(314)
        Hq, Hkv, D = 8, 2, 64
        with device_ctx():
            # Asymmetric varlen (e.g. chunked prefill per doc)
            cu_q = np.array([0, 5, 14, 14, 21], dtype=np.int32)
            cu_k = np.array([0, 12, 30, 35, 50], dtype=np.int32)
            q = mx.array(rng.standard_normal((24, Hq, D)).astype(np.float32))
            k = mx.array(rng.standard_normal((52, Hkv, D)).astype(np.float32))
            v = mx.array(rng.standard_normal((52, Hkv, D)).astype(np.float32))
            do = mx.array(rng.standard_normal((24, Hq, D)).astype(np.float32))
            f32_tol, _ = _tol_for_dtype(mx.float32)
            for causal, win in ((True, -1), (True, 8), (False, -1)):
                o, _, dq, dk, dv = _run_varlen_fwd_bwd(q, k, v, do, cu_q, cu_k, causal=causal, window_size=win)
                o64, _, dq64, dk64, dv64 = reference_attention_varlen_fp64(q, k, v, cu_q, cu_k, causal=causal, window_size=win, do=do)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                self.assertTrue(b.all_finite())
                self.assertLess(b.worst_rel_l2(), f32_tol, f"asym varlen causal={causal} win={win}: {b.worst_rel_l2()}")

            # Batched [B, H, T, D] docmask with -1 padding
            B, T = 2, 32
            doc_ids_np = np.array([
                [0] * 10 + [1] * 15 + [-1] * 7,
                [0] * 5 + [1] * 12 + [2] * 15,
            ], dtype=np.int32)
            qd, kd, vd, dod = _make_qkv_do(rng, B, Hq, Hkv, T, T, D, mx.float32)
            doc_ids = mx.array(doc_ids_np)

            def doc_loss(q_, k_, v_):
                o_ = flash_attention_docmask(q_, k_, v_, doc_ids, causal=True, backend=BACKEND)
                return (o_ * dod).sum(), o_

            (_, od), (dqd, dkd, dvd) = mx.value_and_grad(doc_loss, argnums=(0, 1, 2))(qd, kd, vd)
            mx.eval(od, dqd, dkd, dvd)

            # Compare each batch row against fp64 explicit docmask
            for b_i in range(B):
                ids_b = doc_ids_np[b_i]
                same = (ids_b[:, None] >= 0) & (ids_b[:, None] == ids_b[None, :])
                causal_m = np.tril(np.ones((T, T), dtype=bool))
                m_b = (same & causal_m)[None, None, :, :]
                o64, _, dq64, dk64, dv64 = reference_attention_fp64(
                    qd[b_i:b_i + 1], kd[b_i:b_i + 1], vd[b_i:b_i + 1], causal=False, mask=m_b, do=dod[b_i:b_i + 1]
                )
                b_stats = compute_attn_bundle(
                    od[b_i:b_i + 1], dqd[b_i:b_i + 1], dkd[b_i:b_i + 1], dvd[b_i:b_i + 1],
                    o64, dq64, dk64, dv64,
                )
                self.assertTrue(b_stats.all_finite())
                self.assertLess(b_stats.worst_rel_l2(), f32_tol)
            # Padding positions in batch 0 ([25:32]) must be exact 0.0
            self.assertEqual(float(mx.abs(od[0, :, 25:, :]).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dqd[0, :, 25:, :]).max().item()), 0.0)

    def test_non_contiguous_transposed_inputs_and_immutability(self):
        """LLM projection layout `[B, T, H, D].transpose(0, 2, 1, 3)` must match contiguous tensors
        and never mutate input buffers."""
        rng = np.random.default_rng(55)
        B, T, Hq, Hkv, D = 2, 40, 12, 4, 64
        with device_ctx():
            q_bthd = mx.array(rng.standard_normal((B, T, Hq, D)).astype(np.float32)).astype(mx.bfloat16)
            k_bthd = mx.array(rng.standard_normal((B, T, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
            v_bthd = mx.array(rng.standard_normal((B, T, Hkv, D)).astype(np.float32)).astype(mx.bfloat16)
            do = mx.array(rng.standard_normal((B, Hq, T, D)).astype(np.float32)).astype(mx.bfloat16)

            q_nc = q_bthd.transpose(0, 2, 1, 3)
            k_nc = k_bthd.transpose(0, 2, 1, 3)
            v_nc = v_bthd.transpose(0, 2, 1, 3)
            q_snap, k_snap, v_snap = np.array(q_nc.astype(mx.float32)), np.array(k_nc.astype(mx.float32)), np.array(v_nc.astype(mx.float32))

            o_nc, _, dq_nc, dk_nc, dv_nc = _run_dense_fwd_bwd(q_nc, k_nc, v_nc, do, causal=True)
            o_c, _, dq_c, dk_c, dv_c = _run_dense_fwd_bwd(mx.array(q_nc), mx.array(k_nc), mx.array(v_nc), do, causal=True)

            for name, a, b in (("O", o_nc, o_c), ("dQ", dq_nc, dq_c), ("dK", dk_nc, dk_c), ("dV", dv_nc, dv_c)):
                st = compute_error_stats(a, b)
                self.assertEqual(st.max_abs, 0.0, f"non-contiguous vs contiguous mismatch in {name}: {st.max_abs}")

            self.assertTrue(np.array_equal(np.array(q_nc.astype(mx.float32)), q_snap))
            self.assertTrue(np.array_equal(np.array(k_nc.astype(mx.float32)), k_snap))
            self.assertTrue(np.array_equal(np.array(v_nc.astype(mx.float32)), v_snap))


if __name__ == "__main__":
    unittest.main()
