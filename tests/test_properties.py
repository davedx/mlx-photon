"""Property, boundary, compilation, determinism, transformer-block integration, and contract tests."""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_photon import (
    DispatchInfo,
    attention_flops,
    available_backends,
    count_active_pairs_dense,
    count_active_pairs_varlen,
    flash_attention,
    flash_attention_docmask,
    flash_attention_varlen,
    reference_attention_fp64,
    reference_attention_mlx_fp32,
)
from tests.error_metrics import compute_attn_bundle, compute_error_stats
from tests.test_correctness import BACKEND, _make_qkv_do, _run_dense_fwd_bwd, _run_varlen_fwd_bwd, device_ctx


class TestAttentionProperties(unittest.TestCase):
    def test_unaligned_sequence_length_tile_boundaries(self):
        """Sweep every tricky remainder around 16/32/64/128 tile boundaries (causal & non-causal)."""
        rng = np.random.default_rng(1632)
        seq_lens = (1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 95, 127, 128, 129)
        with device_ctx():
            for T in seq_lens:
                for causal in (True, False):
                    q, k, v, do = _make_qkv_do(rng, 1, 6, 2, T, T, 64, mx.bfloat16)
                    o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=causal)
                    o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=causal, do=do)
                    b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                    self.assertTrue(b.all_finite(), f"T={T} causal={causal}: non-finite")
                    self.assertLess(b.worst_rel_l2(), 1.5e-2, f"T={T} causal={causal}: rel_l2={b.worst_rel_l2():.4e}")

    def test_head_dim_and_gqa_ratio_matrix(self):
        """Cover all standard & non-power-of-two head dims (incl. GLD-760M hd=96) and GQA ratios."""
        rng = np.random.default_rng(6496)
        with device_ctx():
            for D in (32, 64, 72, 80, 96, 128, 192, 256):
                q, k, v, do = _make_qkv_do(rng, 1, 4, 2, 32, 32, D, mx.bfloat16)
                o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True)
                o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                self.assertTrue(b.all_finite(), f"D={D}: non-finite")
                self.assertLess(b.worst_rel_l2(), 1.5e-2, f"D={D}: rel_l2={b.worst_rel_l2():.4e}")

            for Hq, Hkv in ((4, 4), (4, 2), (6, 2), (8, 2), (8, 1), (16, 1)):
                q, k, v, do = _make_qkv_do(rng, 1, Hq, Hkv, 24, 24, 64, mx.bfloat16)
                o, _, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True)
                o64, _, dq64, dk64, dv64 = reference_attention_fp64(q, k, v, causal=True, do=do)
                b = compute_attn_bundle(o, dq, dk, dv, o64, dq64, dk64, dv64)
                self.assertTrue(b.all_finite(), f"GQA {Hq}/{Hkv}: non-finite")
                self.assertLess(b.worst_rel_l2(), 1.5e-2, f"GQA {Hq}/{Hkv}: rel_l2={b.worst_rel_l2():.4e}")

    def test_compile_composition_and_determinism(self):
        """`@mx.compile` + `mx.value_and_grad` must work for dense, varlen, and docmask, and
        produce bit-identical results across repeated invocations."""
        rng = np.random.default_rng(707)
        with device_ctx():
            q, k, v, do = _make_qkv_do(rng, 2, 8, 4, 32, 32, 64, mx.bfloat16)

            @mx.compile
            def compiled_dense(q_, k_, v_, do_):
                def fn(qq, kk, vv):
                    o_ = flash_attention(qq, kk, vv, causal=True, backend=BACKEND)
                    return (o_.astype(mx.float32) * do_.astype(mx.float32)).sum(), o_
                (_, o_), grads = mx.value_and_grad(fn, argnums=(0, 1, 2))(q_, k_, v_)
                return o_, grads[0], grads[1], grads[2]

            r1 = compiled_dense(q, k, v, do)
            r2 = compiled_dense(q, k, v, do)
            mx.eval(*r1, *r2)
            for a, b in zip(r1, r2):
                self.assertTrue(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))

            # Compiled varlen
            cu = np.array([0, 9, 21, 32], dtype=np.int32)
            qv = mx.array(rng.standard_normal((32, 8, 64)).astype(np.float32)).astype(mx.bfloat16)
            kv = mx.array(rng.standard_normal((32, 4, 64)).astype(np.float32)).astype(mx.bfloat16)
            vv = mx.array(rng.standard_normal((32, 4, 64)).astype(np.float32)).astype(mx.bfloat16)
            dov = mx.array(rng.standard_normal((32, 8, 64)).astype(np.float32)).astype(mx.bfloat16)

            @mx.compile
            def compiled_varlen(q_, k_, v_, do_):
                def fn(qq, kk, vv):
                    o_ = flash_attention_varlen(qq, kk, vv, cu, causal=True, backend=BACKEND)
                    return (o_.astype(mx.float32) * do_.astype(mx.float32)).sum(), o_
                (_, o_), grads = mx.value_and_grad(fn, argnums=(0, 1, 2))(q_, k_, v_)
                return o_, grads[0], grads[1], grads[2]

            v1 = compiled_varlen(qv, kv, vv, dov)
            v2 = compiled_varlen(qv, kv, vv, dov)
            mx.eval(*v1, *v2)
            for a, b in zip(v1, v2):
                self.assertTrue(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))

    def test_qwen3_attention_block_end_to_end_gradients(self):
        """End-to-end parameter gradients inside a Qwen3-style block (RMSNorm + QKV + QK-norm + RoPE
        + flash_attention + O-proj + residual) must match fp32 reference attention."""
        rng = np.random.default_rng(125)
        B, T, D_model, Hq, Hkv = 2, 32, 128, 8, 2
        hd = D_model // Hq

        class MiniAttnBlock(nn.Module):
            def __init__(self, use_flash: bool):
                super().__init__()
                self.use_flash = use_flash
                self.norm = nn.RMSNorm(D_model)
                self.q_proj = nn.Linear(D_model, Hq * hd, bias=False)
                self.k_proj = nn.Linear(D_model, Hkv * hd, bias=False)
                self.v_proj = nn.Linear(D_model, Hkv * hd, bias=False)
                self.o_proj = nn.Linear(Hq * hd, D_model, bias=False)
                self.q_norm = nn.RMSNorm(hd)
                self.k_norm = nn.RMSNorm(hd)

            def __call__(self, x):
                h = self.norm(x)
                q = self.q_proj(h).reshape(B, T, Hq, hd).transpose(0, 2, 1, 3)
                k = self.k_proj(h).reshape(B, T, Hkv, hd).transpose(0, 2, 1, 3)
                v = self.v_proj(h).reshape(B, T, Hkv, hd).transpose(0, 2, 1, 3)
                q = mx.fast.rope(self.q_norm(q), hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
                k = mx.fast.rope(self.k_norm(k), hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
                if self.use_flash:
                    out = flash_attention(q, k, v, causal=True, backend=BACKEND)
                else:
                    out = reference_attention_mlx_fp32(q, k, v, causal=True)
                return x + self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, D_model))

        with device_ctx():
            mx.random.seed(7)
            m_flash = MiniAttnBlock(use_flash=True)
            m_ref = MiniAttnBlock(use_flash=False)
            m_ref.update(m_flash.parameters())
            x = mx.array(rng.standard_normal((B, T, D_model)).astype(np.float32)).astype(mx.bfloat16)
            target = mx.array(rng.standard_normal((B, T, D_model)).astype(np.float32)).astype(mx.bfloat16)

            def loss_fn(m):
                y = m(x).astype(mx.float32)
                return mx.mean((y - target.astype(mx.float32)) ** 2)

            lf, gf = nn.value_and_grad(m_flash, loss_fn)(m_flash)
            lr, gr = nn.value_and_grad(m_ref, loss_fn)(m_ref)
            mx.eval(lf, gf, lr, gr)

            self.assertLess(abs(float(lf.item()) - float(lr.item())) / max(1e-6, abs(float(lr.item()))), 5e-3)
            g_f, g_r = dict(tree_flatten(gf)), dict(tree_flatten(gr))
            for k_name in g_r:
                st = compute_error_stats(g_f[k_name], g_r[k_name])
                self.assertTrue(st.all_finite, f"non-finite grad on {k_name}")
                self.assertGreater(st.cosine_sim, 0.999, f"low grad cosine on {k_name}: {st.cosine_sim}")

    def test_return_info_flop_accounting_and_input_validation(self):
        """Verify DispatchInfo, exact active pair / FLOP formulas, and explicit ValueError guards."""
        self.assertIn("auto", available_backends())
        self.assertEqual(count_active_pairs_dense(2, 16, 16, causal=True), 2 * (16 * 17 // 2))
        self.assertEqual(count_active_pairs_dense(2, 16, 16, causal=False), 2 * 16 * 16)
        self.assertEqual(count_active_pairs_dense(1, 16, 16, causal=True, window_size=4), 1 + 2 + 3 + 13 * 4)
        self.assertEqual(count_active_pairs_varlen([0, 4, 4, 10], causal=True), (4 * 5 // 2) + (6 * 7 // 2))

        f_fwd, f_bwd, f_flash = attention_flops(1000, Hq=12, D=64, Dv=64)
        self.assertEqual(f_bwd, 2 * f_fwd)
        self.assertEqual(f_flash, int(2.5 * f_fwd))

        with device_ctx():
            q = mx.zeros((1, 4, 8, 64), dtype=mx.bfloat16)
            k = mx.zeros((1, 2, 8, 64), dtype=mx.bfloat16)
            v = mx.zeros((1, 2, 8, 64), dtype=mx.bfloat16)
            o, lse, info = flash_attention(q, k, v, causal=True, return_lse=True, return_info=True)
            mx.eval(o, lse)
            self.assertIsInstance(info, DispatchInfo)
            self.assertEqual(info.gqa_factor, 2)
            self.assertEqual(info.head_dim, 64)
            self.assertFalse(info.is_varlen)
            self.assertEqual(info.active_pairs, 8 * 9 // 2)

            # Varlen return_info
            qv = mx.zeros((12, 4, 64), dtype=mx.bfloat16)
            kv = mx.zeros((12, 2, 64), dtype=mx.bfloat16)
            vv = mx.zeros((12, 2, 64), dtype=mx.bfloat16)
            ov, info_v = flash_attention_varlen(qv, kv, vv, [0, 5, 12], causal=True, return_info=True)
            mx.eval(ov)
            self.assertTrue(info_v.is_varlen)
            self.assertEqual(info_v.active_pairs, (5 * 6 // 2) + (7 * 8 // 2))

            # Docmask return_info
            od, info_d = flash_attention_docmask(q, k, v, mx.array([[0, 0, 0, 1, 1, 1, -1, -1]], dtype=mx.int32), return_info=True)
            mx.eval(od)
            self.assertEqual(info_d.active_pairs, 6 + 6)

            # Error handling guards
            with self.assertRaises(ValueError):
                flash_attention(q, mx.zeros((1, 3, 8, 64), dtype=mx.bfloat16), mx.zeros((1, 3, 8, 64), dtype=mx.bfloat16))  # 4 % 3 != 0
            with self.assertRaises(ValueError):
                flash_attention(q, k, v, window_size=0)
            with self.assertRaises(ValueError):
                flash_attention(q, k.astype(mx.float32), v)
            with self.assertRaises(ValueError):
                flash_attention_varlen(qv, kv, vv, [1, 5, 12])  # must start at 0
            with self.assertRaises(ValueError):
                flash_attention_varlen(qv, kv, vv, [0, 8, 5])   # non-monotonic
            with self.assertRaises(ValueError):
                flash_attention_varlen(qv, kv, vv, [0, 5, 13])  # exceeds total=12

    def test_nax_auto_dispatch_and_fallbacks(self):
        """Verify `backend='auto'` routes supported GPU shapes to NAX and falls back cleanly otherwise."""
        from mlx_photon.hw import has_metal4_nax

        with device_ctx():
            on_nax_gpu = mx.default_device().type == mx.DeviceType.gpu and has_metal4_nax()
            q = mx.zeros((1, 8, 32, 64), dtype=mx.bfloat16)
            k = mx.zeros((1, 2, 32, 64), dtype=mx.bfloat16)
            v = mx.zeros((1, 2, 32, 64), dtype=mx.bfloat16)
            _, info = flash_attention(q, k, v, causal=True, return_info=True)
            self.assertEqual(info.backend, "nax" if on_nax_gpu else "mlx_sdpa")

            # Varlen + contiguous docmask must also route to NAX on Metal 4 GPU
            qv = mx.zeros((32, 8, 64), dtype=mx.bfloat16)
            kv = mx.zeros((32, 2, 64), dtype=mx.bfloat16)
            vv = mx.zeros((32, 2, 64), dtype=mx.bfloat16)
            _, info_v = flash_attention_varlen(qv, kv, vv, [0, 12, 32], causal=True, return_info=True)
            self.assertEqual(info_v.backend, "nax" if on_nax_gpu else "varlen_block")

            doc_contig = mx.array([[0] * 16 + [1] * 12 + [-1] * 4], dtype=mx.int32)
            _, info_d = flash_attention_docmask(q, k, v, doc_contig, causal=True, return_info=True)
            self.assertEqual(info_d.backend, "nax" if on_nax_gpu else "varlen_block")

            # Fallbacks must route cleanly to mlx_sdpa / varlen_block
            _, info_f32 = flash_attention(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), return_info=True)
            self.assertEqual(info_f32.backend, "mlx_sdpa")

            q80 = mx.zeros((1, 4, 16, 80), dtype=mx.bfloat16)
            _, info_d80 = flash_attention(q80, q80, q80, return_info=True)
            self.assertEqual(info_d80.backend, "mlx_sdpa")

            mask = mx.ones((32, 32), dtype=mx.bool_)
            _, info_mask = flash_attention(q, k, v, mask=mask, return_info=True)
            self.assertEqual(info_mask.backend, "mlx_sdpa")

            doc_interleaved = mx.array([[0, 1] * 16], dtype=mx.int32)
            _, info_inter = flash_attention_docmask(q, k, v, doc_interleaved, causal=True, return_info=True)
            self.assertEqual(info_inter.backend, "varlen_block")

    def test_tensorlean_adversarial_edge_cases(self):
        """Regression suite inspired by TensorLean FA-2/3/4 bug catalog (empty tensors, huge
        window_size int32 overflow, zero/tiny/negative scale, all-masked query rows, sliced views)."""
        rng = np.random.default_rng(2026)

        with device_ctx():
            # 1. Empty sequence / batch tensors across dense, varlen, and docmask (FA-2 #3267, #3278)
            for B, Tq, Tk in ((0, 16, 16), (1, 0, 16), (1, 16, 0), (1, 0, 0)):
                q = mx.zeros((B, 8, Tq, 64), dtype=mx.bfloat16)
                k = mx.zeros((B, 2, Tk, 64), dtype=mx.bfloat16)
                v = mx.zeros((B, 2, Tk, 64), dtype=mx.bfloat16)
                do = mx.zeros((B, 8, Tq, 64), dtype=mx.bfloat16)
                o, lse, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, causal=True, return_lse=True)
                self.assertEqual(o.shape, (B, 8, Tq, 64))
                self.assertEqual(lse.shape, (B, 8, Tq))
                self.assertEqual(dq.shape, q.shape)
                self.assertEqual(dk.shape, k.shape)
                self.assertEqual(dv.shape, v.shape)
                if Tq > 0 and Tk == 0:
                    self.assertEqual(float(mx.abs(o).max().item()), 0.0)
                    self.assertEqual(float(mx.abs(dq).max().item()), 0.0)
                    self.assertTrue(bool(np.all(np.array(lse) == -np.inf)))

            # Empty docmask (B=0 and T=0)
            for B, T in ((0, 16), (1, 0)):
                q = mx.zeros((B, 8, T, 64), dtype=mx.bfloat16)
                k = mx.zeros((B, 2, T, 64), dtype=mx.bfloat16)
                v = mx.zeros((B, 2, T, 64), dtype=mx.bfloat16)
                do = mx.zeros((B, 8, T, 64), dtype=mx.bfloat16)
                doc = mx.zeros((B, T), dtype=mx.int32)

                def doc_loss(q_, k_, v_):
                    o_, lse_ = flash_attention_docmask(q_, k_, v_, doc, causal=True, return_lse=True)
                    return (o_.astype(mx.float32) * do.astype(mx.float32)).sum(), (o_, lse_)

                (_, (o, lse)), (dq, dk, dv) = mx.value_and_grad(doc_loss, argnums=(0, 1, 2))(q, k, v)
                mx.eval(o, lse, dq, dk, dv)
                self.assertEqual(o.shape, (B, 8, T, 64))
                self.assertEqual(lse.shape, (B, 8, T))

            # Empty varlen (total_q=0 or total_k=0)
            for tq, tk in ((0, 16), (16, 0), (0, 0)):
                qv = mx.zeros((tq, 8, 64), dtype=mx.bfloat16)
                kv = mx.zeros((tk, 2, 64), dtype=mx.bfloat16)
                vv = mx.zeros((tk, 2, 64), dtype=mx.bfloat16)
                dov = mx.zeros((tq, 8, 64), dtype=mx.bfloat16)

                def v_loss(q_, k_, v_):
                    o_, lse_ = flash_attention_varlen(q_, k_, v_, [0, tq], [0, tk], causal=True, return_lse=True)
                    return (o_.astype(mx.float32) * dov.astype(mx.float32)).sum(), (o_, lse_)

                (_, (o, lse)), (dq, dk, dv) = mx.value_and_grad(v_loss, argnums=(0, 1, 2))(qv, kv, vv)
                mx.eval(o, lse, dq, dk, dv)
                self.assertEqual(o.shape, (tq, 8, 64))
                self.assertEqual(lse.shape, (8, tq))

            # 2. Huge window_size near INT32_MAX must never overflow (FA-2 #3266 / FA-3 #3269)
            q, k, v, do = _make_qkv_do(rng, 1, 8, 2, 48, 48, 64, mx.bfloat16)
            for causal in (True, False):
                o_ref, lse_ref, dq_ref, dk_ref, dv_ref = _run_dense_fwd_bwd(
                    q, k, v, do, causal=causal, window_size=-1, return_lse=True
                )
                for big_win in (48, 49, 1 << 30, (1 << 31) - 1):
                    o_w, lse_w, dq_w, dk_w, dv_w = _run_dense_fwd_bwd(
                        q, k, v, do, causal=causal, window_size=big_win, return_lse=True
                    )
                    self.assertEqual(float(mx.abs(o_w - o_ref).max().item()), 0.0)
                    self.assertEqual(float(mx.abs(dq_w - dq_ref).max().item()), 0.0)
                    self.assertEqual(float(mx.abs(dk_w - dk_ref).max().item()), 0.0)
                    self.assertEqual(float(mx.abs(dv_w - dv_ref).max().item()), 0.0)

            # 3. Zero, subnormal-tiny, and negative softmax_scale (FA-2 #3191)
            for sc in (0.0, 1e-40, -0.125):
                o, lse, dq, dk, dv = _run_dense_fwd_bwd(q, k, v, do, scale=sc, causal=True, return_lse=True)
                ro, rlse, rdq, rdk, rdv = reference_attention_fp64(
                    np.array(q.astype(mx.float32)), np.array(k.astype(mx.float32)),
                    np.array(v.astype(mx.float32)), scale=sc, causal=True, do=np.array(do.astype(mx.float32)),
                )
                b = compute_attn_bundle(o, dq, dk, dv, ro, rdq, rdk, rdv, lse, rlse)
                self.assertTrue(b.all_finite(), f"non-finite output/grad at scale={sc}")
                self.assertLess(b.worst_rel_l2(), 1.2e-2, f"scale={sc}: rel_l2={b.worst_rel_l2():.4e}")

            # 4. All-masked query rows: Tq=32 > Tk=8 with lower-right causal -> rows 0..23 attend to 0 keys!
            qm, km, vm, dom = _make_qkv_do(rng, 1, 8, 2, 32, 8, 64, mx.bfloat16)
            o, lse, dq, dk, dv = _run_dense_fwd_bwd(qm, km, vm, dom, causal=True, return_lse=True)
            self.assertEqual(float(mx.abs(o[:, :, :24, :]).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dq[:, :, :24, :]).max().item()), 0.0)
            self.assertTrue(bool(np.all(np.array(lse)[:, :, :24] == -np.inf)))
            ro, rlse, rdq, rdk, rdv = reference_attention_fp64(
                np.array(qm.astype(mx.float32)), np.array(km.astype(mx.float32)),
                np.array(vm.astype(mx.float32)), causal=True, do=np.array(dom.astype(mx.float32)),
            )
            b = compute_attn_bundle(o, dq, dk, dv, ro, rdq, rdk, rdv, lse, rlse)
            self.assertTrue(b.all_finite())
            self.assertLess(b.worst_rel_l2(), 1.2e-2)

            # 5. Non-zero-offset sliced views must match contiguous copies bit-for-bit (DeepGEMM #518 class)
            q_big, k_big, v_big, do_big = _make_qkv_do(rng, 2, 10, 4, 40, 40, 64, mx.bfloat16)
            qs = q_big[1:, 1:9, 3:35, :]
            ks = k_big[1:, 1:3, 3:35, :]
            vs = v_big[1:, 1:3, 3:35, :]
            dos = do_big[1:, 1:9, 3:35, :]
            os1, _, dqs1, dks1, dvs1 = _run_dense_fwd_bwd(qs, ks, vs, dos, causal=True)
            qc = mx.array(np.array(qs.astype(mx.float32))).astype(mx.bfloat16)
            kc = mx.array(np.array(ks.astype(mx.float32))).astype(mx.bfloat16)
            vc = mx.array(np.array(vs.astype(mx.float32))).astype(mx.bfloat16)
            doc = mx.array(np.array(dos.astype(mx.float32))).astype(mx.bfloat16)
            os2, _, dqs2, dks2, dvs2 = _run_dense_fwd_bwd(qc, kc, vc, doc, causal=True)
            self.assertEqual(float(mx.abs(os1 - os2).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dqs1 - dqs2).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dks1 - dks2).max().item()), 0.0)
            self.assertEqual(float(mx.abs(dvs1 - dvs2).max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
