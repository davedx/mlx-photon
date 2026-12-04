// Metal 4 NAX FlashAttention-2 Forward + Backward (+ Packed Varlen) Kernels
// Compiled on-demand via mx.fast.metal_kernel with nax_fa2_common.metal as header.
//
// Template constants supplied by Python loader:
//   T          : bfloat | half
//   BD         : head dimension in {32, 64, 96, 128, 192, 256}
//   IS_CAUSAL  : bool
//   HAS_WINDOW : bool
//   IS_VARLEN  : bool
//
// Architecture (Apple M5 / Metal 4 NAX):
//   - Branch-free interior fast paths (32-bit int local row strides, zero bounds branches in
//     head-dim inner loops) with exact guarded tail paths for unaligned lengths.
//   - `fa2_nax_fwd`: BQ=64, BK=32, WM=4 (caches Q in regs for BD<=64, streams from L1 for BD>=96).
//   - `fa2_nax_bwd_pre`: 1-pass D_delta = sum_d(O * dO).
//   - `fa2_nax_bwd_dkdv`: Unified atomic-free dK+dV for BD<=64 (BK=64, BQ=32, WM=4, reads dO once,
//     fuses GQA reduction in fp32 registers).
//   - `fa2_nax_bwd_dv` + `fa2_nax_bwd_dk`: Split register-light dV & dK kernels for BD>=96
//     (BK=64, BQ=32, WM=4; each holds only 1 accumulator tile -> zero register spilling up to D=256!).
//   - `fa2_nax_bwd_dq`: Atomic-free dQ kernel (BQ=64, BK=32, WM=4; caches Q/dO for BD<=64, streams
//     from L1 for BD>=96).

// @KERNEL: fa2_nax_fwd
{
    constexpr short BQ = 64;
    constexpr short BK = 32;
    constexpr short ND = BD / 16;
    constexpr bool CACHE_Q = (BD <= 128);

    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short2 sc = mfa::NAXFrag::get_coord(lane);

    const int Hq = params[0];
    const int Hkv = params[1];
    const int Tq_total = params[2];
    const int Tk_total = params[3];
    const int win_size = params[4];
    const float scale2 = as_type<float>(params[6]);
    const int gqa_factor = Hq / Hkv;

    const int hq = int(tgpig.y);
    const int hkv = hq / gqa_factor;

    int qs, qe, ks, ke, q_tile_base;
    int q_row_stride, k_row_stride;
    long q_head_base, k_head_base, lse_head_base;

    if constexpr (IS_VARLEN) {
        const int tid = int(tgpig.x) * 5;
        qs = tiles[tid + 0];
        qe = tiles[tid + 1];
        ks = tiles[tid + 2];
        ke = tiles[tid + 3];
        q_tile_base = tiles[tid + 4];
        q_row_stride = Hq * BD;
        k_row_stride = Hkv * BD;
        q_head_base = long(hq) * long(BD);
        k_head_base = long(hkv) * long(BD);
        lse_head_base = long(hq) * long(Tq_total);
    } else {
        const int b = int(tgpig.z);
        qs = 0;
        qe = Tq_total;
        ks = 0;
        ke = Tk_total;
        q_tile_base = int(tgpig.x) * BQ;
        q_row_stride = BD;
        k_row_stride = BD;
        q_head_base = long(b * Hq + hq) * long(Tq_total) * long(BD);
        k_head_base = long(b * Hkv + hkv) * long(Tk_total) * long(BD);
        lse_head_base = long(b * Hq + hq) * long(Tq_total);
    }

    const int lq = qe - qs;
    const int lk = ke - ks;
    const int q0 = q_tile_base + int(sg) * 16;
    const int valid_q = lq - q0;
    if (valid_q <= 0) {
        return;
    }

    auto Q_seq = Q + q_head_base + long(qs) * long(q_row_stride);
    auto K_seq = K + k_head_base + long(ks) * long(k_row_stride);
    auto V_seq = V + k_head_base + long(ks) * long(k_row_stride);
    device T* O_seq = O + q_head_base + long(qs) * long(q_row_stride);
    device float* LSE_seq = LSE2 + lse_head_base + long(qs);

    auto Q_sg = Q_seq + long(q0) * long(q_row_stride);
    device T* O_sg = O_seq + long(q0) * long(q_row_stride);
    const bool full_q = (valid_q >= 16);

    vec<T, 8> Q_reg[CACHE_Q ? ND : 1];
    if constexpr (CACHE_Q) {
        if (full_q) {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load(Q_reg[d], Q_sg + d * 16, q_row_stride, sc);
            }
        } else {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load_rows(Q_reg[d], Q_sg + d * 16, q_row_stride, valid_q, sc);
            }
        }
    }

    vec<float, 8> O_acc[ND];
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        O_acc[d] = vec<float, 8>(0.0f);
    }
    float2 max_score = float2(-INFINITY, -INFINITY);
    float2 sum_score = float2(0.0f, 0.0f);

    const int q_off = IS_CAUSAL ? (lk - lq) : 0;
    const int q_min = q0;
    const int q_max = min(q0 + 15, lq - 1);

    int k_hi = lk - 1;
    if constexpr (IS_CAUSAL) {
        k_hi = min(k_hi, q_max + q_off);
    } else if constexpr (HAS_WINDOW) {
        k_hi = min(k_hi, q_max + win_size - 1);
    }
    int k_lo = 0;
    if constexpr (HAS_WINDOW) {
        k_lo = max(0, q_min + q_off - win_size + 1);
    }

    if (lk > 0 && k_lo <= k_hi) {
        const int kb_start = k_lo / BK;
        const int kb_end = (k_hi / BK) + 1;
        const int r0 = q0 + int(sc.y);
        const int r1 = r0 + 8;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_start = kb * BK;
            const int valid_k0 = lk - k_start;
            const int valid_k1 = lk - (k_start + 16);
            const bool full_k = (valid_k1 >= 16);
            auto K_blk0 = K_seq + long(k_start) * long(k_row_stride);
            auto K_blk1 = K_blk0 + long(16) * long(k_row_stride);

            // 1. S = Q @ K^T ([16_q, 32_k])
            vec<float, 8> S0(0.0f);
            vec<float, 8> S1(0.0f);

            if (full_q && full_k) {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> qf, k0f, k1f;
                    if constexpr (CACHE_Q) {
                        qf = Q_reg[d];
                    } else {
                        mfa::NAXFrag::load(qf, Q_sg + d * 16, q_row_stride, sc);
                    }
                    mfa::NAXFrag::load(k0f, K_blk0 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(k1f, K_blk1 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(S0, S1, qf, k0f, k1f);
                }
            } else {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> qf, k0f, k1f;
                    if constexpr (CACHE_Q) {
                        qf = Q_reg[d];
                    } else if (full_q) {
                        mfa::NAXFrag::load(qf, Q_sg + d * 16, q_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(qf, Q_sg + d * 16, q_row_stride, valid_q, sc);
                    }
                    if (full_k) {
                        mfa::NAXFrag::load(k0f, K_blk0 + d * 16, k_row_stride, sc);
                        mfa::NAXFrag::load(k1f, K_blk1 + d * 16, k_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(k0f, K_blk0 + d * 16, k_row_stride, valid_k0, sc);
                        if (valid_k1 > 0) {
                            mfa::NAXFrag::load_rows(k1f, K_blk1 + d * 16, k_row_stride, valid_k1, sc);
                        } else {
                            k1f = vec<T, 8>(T(0));
                        }
                    }
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(S0, S1, qf, k0f, k1f);
                }
            }

            S0 *= scale2;
            S1 *= scale2;

            bool need_mask = !full_k;
            if constexpr (IS_CAUSAL) {
                need_mask = need_mask || ((q_min + q_off) < (k_start + BK - 1));
            }
            if constexpr (HAS_WINDOW) {
                need_mask = need_mask || ((q_max + q_off - k_start) >= win_size);
                if constexpr (!IS_CAUSAL) {
                    need_mask = need_mask || ((k_start + BK - 1 - q_min) >= win_size);
                }
            }

            if (need_mask) {
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int c0 = k_start + int(sc.x) + j;
                    const int c1 = c0 + 16;
                    bool ok00 = (c0 < lk);
                    bool ok10 = (c0 < lk);
                    bool ok01 = (c1 < lk);
                    bool ok11 = (c1 < lk);
                    if constexpr (IS_CAUSAL) {
                        ok00 = ok00 && ((r0 + q_off) >= c0);
                        ok10 = ok10 && ((r1 + q_off) >= c0);
                        ok01 = ok01 && ((r0 + q_off) >= c1);
                        ok11 = ok11 && ((r1 + q_off) >= c1);
                    }
                    if constexpr (HAS_WINDOW) {
                        ok00 = ok00 && ((r0 + q_off - c0) < win_size);
                        ok10 = ok10 && ((r1 + q_off - c0) < win_size);
                        ok01 = ok01 && ((r0 + q_off - c1) < win_size);
                        ok11 = ok11 && ((r1 + q_off - c1) < win_size);
                        if constexpr (!IS_CAUSAL) {
                            ok00 = ok00 && ((c0 - r0) < win_size);
                            ok10 = ok10 && ((c0 - r1) < win_size);
                            ok01 = ok01 && ((c1 - r0) < win_size);
                            ok11 = ok11 && ((c1 - r1) < win_size);
                        }
                    }
                    if (!ok00) S0[j] = -INFINITY;
                    if (!ok10) S0[4 + j] = -INFINITY;
                    if (!ok01) S1[j] = -INFINITY;
                    if (!ok11) S1[4 + j] = -INFINITY;
                }
            }

            // 2. Online softmax update (NaN-safe for all-masked rows)
            float2 new_max = max_score;
            mfa::NAXFrag::row_max(S0, new_max);
            mfa::NAXFrag::row_max(S1, new_max);

            float2 factor;
            factor[0] = (new_max[0] == -INFINITY) ? 0.0f : metal::fast::exp2(max_score[0] - new_max[0]);
            factor[1] = (new_max[1] == -INFINITY) ? 0.0f : metal::fast::exp2(max_score[1] - new_max[1]);
            max_score = new_max;
            sum_score *= factor;

            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    O_acc[d][j] *= factor[0];
                    O_acc[d][4 + j] *= factor[1];
                }
            }

            vec<float, 8> P0, P1;
            const bool fin0 = (max_score[0] != -INFINITY);
            const bool fin1 = (max_score[1] != -INFINITY);
            MFA_UNROLL
            for (short j = 0; j < 4; ++j) {
                P0[j]     = (fin0 && S0[j] != -INFINITY)     ? metal::fast::exp2(S0[j]     - max_score[0]) : 0.0f;
                P0[4 + j] = (fin1 && S0[4 + j] != -INFINITY) ? metal::fast::exp2(S0[4 + j] - max_score[1]) : 0.0f;
                P1[j]     = (fin0 && S1[j] != -INFINITY)     ? metal::fast::exp2(S1[j]     - max_score[0]) : 0.0f;
                P1[4 + j] = (fin1 && S1[4 + j] != -INFINITY) ? metal::fast::exp2(S1[4 + j] - max_score[1]) : 0.0f;
            }

            mfa::NAXFrag::row_sum(P0, sum_score);
            mfa::NAXFrag::row_sum(P1, sum_score);

            vec<T, 8> P0_t = vec<T, 8>(P0);
            vec<T, 8> P1_t = vec<T, 8>(P1);

            auto V_blk0 = V_seq + long(k_start) * long(k_row_stride);
            auto V_blk1 = V_blk0 + long(16) * long(k_row_stride);

            // 3. O_acc += P @ V
            if (full_k) {
                MFA_UNROLL
                for (short d = 0; d < ND; d += 2) {
                    vec<T, 8> v0, v1;
                    mfa::NAXFrag::load(v0, V_blk0 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(v1, V_blk0 + (d + 1) * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(O_acc[d], O_acc[d + 1], P0_t, v0, v1);
                    mfa::NAXFrag::load(v0, V_blk1 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(v1, V_blk1 + (d + 1) * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(O_acc[d], O_acc[d + 1], P1_t, v0, v1);
                }
            } else {
                MFA_UNROLL
                for (short d = 0; d < ND; d += 2) {
                    vec<T, 8> v0, v1;
                    mfa::NAXFrag::load_rows(v0, V_blk0 + d * 16, k_row_stride, valid_k0, sc);
                    mfa::NAXFrag::load_rows(v1, V_blk0 + (d + 1) * 16, k_row_stride, valid_k0, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(O_acc[d], O_acc[d + 1], P0_t, v0, v1);
                    if (valid_k1 > 0) {
                        mfa::NAXFrag::load_rows(v0, V_blk1 + d * 16, k_row_stride, valid_k1, sc);
                        mfa::NAXFrag::load_rows(v1, V_blk1 + (d + 1) * 16, k_row_stride, valid_k1, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(O_acc[d], O_acc[d + 1], P1_t, v0, v1);
                    }
                }
            }
        }
    }

    // Epilogue: normalize O and store O + LSE2
    float2 inv_sum;
    float2 lse2_out;
    inv_sum[0] = (sum_score[0] > 0.0f) ? (1.0f / sum_score[0]) : 0.0f;
    inv_sum[1] = (sum_score[1] > 0.0f) ? (1.0f / sum_score[1]) : 0.0f;
    lse2_out[0] = (sum_score[0] > 0.0f) ? (max_score[0] + metal::log2(sum_score[0])) : -INFINITY;
    lse2_out[1] = (sum_score[1] > 0.0f) ? (max_score[1] + metal::log2(sum_score[1])) : -INFINITY;

    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        MFA_UNROLL
        for (short j = 0; j < 4; ++j) {
            O_acc[d][j] *= inv_sum[0];
            O_acc[d][4 + j] *= inv_sum[1];
        }
        if (full_q) {
            mfa::NAXFrag::store(O_acc[d], O_sg + d * 16, q_row_stride, sc);
        } else {
            mfa::NAXFrag::store_rows(O_acc[d], O_sg + d * 16, q_row_stride, valid_q, sc);
        }
    }

    if (sc.x == 0) {
        const int r0 = q0 + int(sc.y);
        const int r1 = r0 + 8;
        if (r0 < lq) LSE_seq[r0] = lse2_out[0];
        if (r1 < lq) LSE_seq[r1] = lse2_out[1];
    }
}

// @KERNEL: fa2_nax_bwd_pre
{
    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;

    const int Hq = params[0];
    const int Tq_total = params[2];
    const int B_or_1 = params[7];
    const long total_rows = IS_VARLEN ? (long(Tq_total) * long(Hq)) : (long(B_or_1) * long(Hq) * long(Tq_total));

    const long row = long(tgpig.x) * 4 + long(sg);
    if (row >= total_rows) {
        return;
    }

    auto o_ptr = O + row * long(BD);
    auto do_ptr = dO + row * long(BD);

    float acc = 0.0f;
    for (int d = int(lane); d < BD; d += 32) {
        acc += float(o_ptr[d]) * float(do_ptr[d]);
    }
    acc = metal::simd_sum(acc);

    if (lane == 0) {
        if constexpr (IS_VARLEN) {
            const long t = row / long(Hq);
            const long h = row - t * long(Hq);
            D_delta[h * long(Tq_total) + t] = acc;
        } else {
            D_delta[row] = acc;
        }
    }
}

// @KERNEL: fa2_nax_bwd_dkdv
{
    // Unified atomic-free Metal 4 NAX dK/dV kernel (used for BD <= 64).
    // BK = 64 (4 simdgroups x 16 K/V rows), BQ = 32 inner loop, reads dO once per block.
    constexpr short BK = 64;
    constexpr short BQ = 32;
    constexpr short ND = BD / 16;

    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short2 sc = mfa::NAXFrag::get_coord(lane);

    const int Hq = params[0];
    const int Hkv = params[1];
    const int Tq_total = params[2];
    const int Tk_total = params[3];
    const int win_size = params[4];
    const float scale = as_type<float>(params[5]);
    const float scale2 = as_type<float>(params[6]);
    const int gqa_factor = Hq / Hkv;

    const int hkv = int(tgpig.y);
    const int hq_base = hkv * gqa_factor;

    int qs, qe, ks, ke, k_tile_base;
    int q_row_stride, k_row_stride;
    long q_head_stride, lse_head_stride;
    long q_group_base, k_head_base, lse_group_base;

    if constexpr (IS_VARLEN) {
        const int tid = int(tgpig.x) * 5;
        qs = tiles[tid + 0];
        qe = tiles[tid + 1];
        ks = tiles[tid + 2];
        ke = tiles[tid + 3];
        k_tile_base = tiles[tid + 4];
        q_row_stride = Hq * BD;
        k_row_stride = Hkv * BD;
        q_head_stride = long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(hq_base) * long(BD);
        k_head_base = long(hkv) * long(BD);
        lse_group_base = long(hq_base) * long(Tq_total);
    } else {
        const int b = int(tgpig.z);
        qs = 0;
        qe = Tq_total;
        ks = 0;
        ke = Tk_total;
        k_tile_base = int(tgpig.x) * BK;
        q_row_stride = BD;
        k_row_stride = BD;
        q_head_stride = long(Tq_total) * long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(b * Hq + hq_base) * q_head_stride;
        k_head_base = long(b * Hkv + hkv) * long(Tk_total) * long(BD);
        lse_group_base = long(b * Hq + hq_base) * lse_head_stride;
    }

    const int lq = qe - qs;
    const int lk = ke - ks;
    const int k0 = k_tile_base + int(sg) * 16;
    const int valid_k = lk - k0;
    if (valid_k <= 0) {
        return;
    }

    auto K_sg = K + k_head_base + long(ks + k0) * long(k_row_stride);
    auto V_sg = V + k_head_base + long(ks + k0) * long(k_row_stride);
    device T* dK_sg = dK + k_head_base + long(ks + k0) * long(k_row_stride);
    device T* dV_sg = dV + k_head_base + long(ks + k0) * long(k_row_stride);
    const bool full_k = (valid_k >= 16);

    vec<T, 8> K_reg[ND];
    vec<T, 8> V_reg[ND];
    if (full_k) {
        MFA_UNROLL
        for (short d = 0; d < ND; ++d) {
            mfa::NAXFrag::load(K_reg[d], K_sg + d * 16, k_row_stride, sc);
            mfa::NAXFrag::load(V_reg[d], V_sg + d * 16, k_row_stride, sc);
        }
    } else {
        MFA_UNROLL
        for (short d = 0; d < ND; ++d) {
            mfa::NAXFrag::load_rows(K_reg[d], K_sg + d * 16, k_row_stride, valid_k, sc);
            mfa::NAXFrag::load_rows(V_reg[d], V_sg + d * 16, k_row_stride, valid_k, sc);
        }
    }

    vec<float, 8> dK_acc[ND];
    vec<float, 8> dV_acc[ND];
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dK_acc[d] = vec<float, 8>(0.0f);
        dV_acc[d] = vec<float, 8>(0.0f);
    }

    const int q_off = IS_CAUSAL ? (lk - lq) : 0;
    const int k_min = k0;
    const int k_max = min(k0 + 15, lk - 1);

    int q_lo = 0;
    if constexpr (IS_CAUSAL) {
        q_lo = max(0, k_min - q_off);
    } else if constexpr (HAS_WINDOW) {
        q_lo = max(0, k_min - win_size + 1);
    }
    int q_hi = lq - 1;
    if constexpr (HAS_WINDOW) {
        q_hi = min(q_hi, k_max - q_off + win_size - 1);
    }

    const int k_r0 = k0 + int(sc.y);
    const int k_r1 = k_r0 + 8;
    constexpr float DS_PRESCALE = metal::is_same_v<T, half> ? 64.0f : 1.0f;
    constexpr float DS_INV_PRESCALE = metal::is_same_v<T, half> ? (1.0f / 64.0f) : 1.0f;

    if (lq > 0 && q_lo <= q_hi) {
        const int qb_start = q_lo / BQ;
        const int qb_end = (q_hi / BQ) + 1;

        for (int g = 0; g < gqa_factor; ++g) {
            auto Q_seq = Q + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto dO_seq = dO + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto LSE_seq = LSE2 + lse_group_base + long(g) * lse_head_stride + long(qs);
            auto D_seq = D_delta + lse_group_base + long(g) * lse_head_stride + long(qs);

            for (int qb = qb_start; qb < qb_end; ++qb) {
                const int q_start = qb * BQ;
                const int valid_q0 = lq - q_start;
                const int valid_q1 = lq - (q_start + 16);
                const bool full_q = (valid_q1 >= 16);
                auto Q_blk0 = Q_seq + long(q_start) * long(q_row_stride);
                auto Q_blk1 = Q_blk0 + long(16) * long(q_row_stride);
                auto dO_blk0 = dO_seq + long(q_start) * long(q_row_stride);
                auto dO_blk1 = dO_blk0 + long(16) * long(q_row_stride);

                // 1. S^T = K @ Q^T
                vec<float, 8> St0(0.0f);
                vec<float, 8> St1(0.0f);
                if (full_q) {
                    MFA_UNROLL_4
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> q0f, q1f;
                        mfa::NAXFrag::load(q0f, Q_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1f, Q_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, K_reg[d], q0f, q1f);
                    }
                } else {
                    MFA_UNROLL_4
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> q0f, q1f;
                        mfa::NAXFrag::load_rows(q0f, Q_blk0 + d * 16, q_row_stride, valid_q0, sc);
                        if (valid_q1 > 0) {
                            mfa::NAXFrag::load_rows(q1f, Q_blk1 + d * 16, q_row_stride, valid_q1, sc);
                        } else {
                            q1f = vec<T, 8>(T(0));
                        }
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, K_reg[d], q0f, q1f);
                    }
                }

                // 2. P^T = exp2(S^T * scale2 - LSE2[q])
                float4 lse0, lse1, dval0, dval1;
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int qc0 = q_start + int(sc.x) + j;
                    const int qc1 = qc0 + 16;
                    lse0[j]  = (qc0 < lq) ? LSE_seq[qc0] : 0.0f;
                    dval0[j] = (qc0 < lq) ? D_seq[qc0]   : 0.0f;
                    lse1[j]  = (qc1 < lq) ? LSE_seq[qc1] : 0.0f;
                    dval1[j] = (qc1 < lq) ? D_seq[qc1]   : 0.0f;
                }

                bool need_mask = !full_q || !full_k;
                if constexpr (IS_CAUSAL) {
                    need_mask = need_mask || ((q_start + q_off) < k_max);
                }
                if constexpr (HAS_WINDOW) {
                    need_mask = need_mask || ((q_start + BQ - 1 + q_off - k_min) >= win_size);
                    if constexpr (!IS_CAUSAL) {
                        need_mask = need_mask || ((k_max - q_start) >= win_size);
                    }
                }

                vec<T, 8> Pt0_t, Pt1_t;
                if (!need_mask) {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        Pt0_t[j]     = T(metal::fast::exp2(St0[j]     * scale2 - lse0[j]));
                        Pt0_t[4 + j] = T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j]));
                        Pt1_t[j]     = T(metal::fast::exp2(St1[j]     * scale2 - lse1[j]));
                        Pt1_t[4 + j] = T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j]));
                    }
                } else {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const int qc0 = q_start + int(sc.x) + j;
                        const int qc1 = qc0 + 16;
                        bool ok00 = (k_r0 < lk) && (qc0 < lq);
                        bool ok10 = (k_r1 < lk) && (qc0 < lq);
                        bool ok01 = (k_r0 < lk) && (qc1 < lq);
                        bool ok11 = (k_r1 < lk) && (qc1 < lq);
                        if constexpr (IS_CAUSAL) {
                            ok00 = ok00 && ((qc0 + q_off) >= k_r0);
                            ok10 = ok10 && ((qc0 + q_off) >= k_r1);
                            ok01 = ok01 && ((qc1 + q_off) >= k_r0);
                            ok11 = ok11 && ((qc1 + q_off) >= k_r1);
                        }
                        if constexpr (HAS_WINDOW) {
                            ok00 = ok00 && ((qc0 + q_off - k_r0) < win_size);
                            ok10 = ok10 && ((qc0 + q_off - k_r1) < win_size);
                            ok01 = ok01 && ((qc1 + q_off - k_r0) < win_size);
                            ok11 = ok11 && ((qc1 + q_off - k_r1) < win_size);
                            if constexpr (!IS_CAUSAL) {
                                ok00 = ok00 && ((k_r0 - qc0) < win_size);
                                ok10 = ok10 && ((k_r1 - qc0) < win_size);
                                ok01 = ok01 && ((k_r0 - qc1) < win_size);
                                ok11 = ok11 && ((k_r1 - qc1) < win_size);
                            }
                        }
                        Pt0_t[j]     = ok00 ? T(metal::fast::exp2(St0[j]     * scale2 - lse0[j])) : T(0);
                        Pt0_t[4 + j] = ok10 ? T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j])) : T(0);
                        Pt1_t[j]     = ok01 ? T(metal::fast::exp2(St1[j]     * scale2 - lse1[j])) : T(0);
                        Pt1_t[4 + j] = ok11 ? T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j])) : T(0);
                    }
                }

                // 3. Fused dV += P^T @ dO AND dP^T = V @ dO^T (reads dO once!)
                vec<float, 8> dPt0(0.0f);
                vec<float, 8> dPt1(0.0f);
                if (full_q) {
                    MFA_UNROLL_2
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> do00, do01, do10, do11;
                        mfa::NAXFrag::load(do00, dO_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do01, dO_blk0 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do10, dO_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do11, dO_blk1 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt0_t, do00, do01);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt1_t, do10, do11);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, V_reg[d], do00, do10);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, V_reg[d + 1], do01, do11);
                    }
                } else {
                    MFA_UNROLL_2
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> do00, do01, do10, do11;
                        mfa::NAXFrag::load_rows(do00, dO_blk0 + d * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::load_rows(do01, dO_blk0 + (d + 1) * 16, q_row_stride, valid_q0, sc);
                        if (valid_q1 > 0) {
                            mfa::NAXFrag::load_rows(do10, dO_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::load_rows(do11, dO_blk1 + (d + 1) * 16, q_row_stride, valid_q1, sc);
                        } else {
                            do10 = vec<T, 8>(T(0));
                            do11 = vec<T, 8>(T(0));
                        }
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt0_t, do00, do01);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt1_t, do10, do11);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, V_reg[d], do00, do10);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, V_reg[d + 1], do01, do11);
                    }
                }

                // 4. dS^T = P^T * (dP^T - D_delta[q]) * DS_PRESCALE
                vec<T, 8> dSt0_t, dSt1_t;
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    dSt0_t[j]     = T((float(Pt0_t[j])     * (dPt0[j]     - dval0[j])) * DS_PRESCALE);
                    dSt0_t[4 + j] = T((float(Pt0_t[4 + j]) * (dPt0[4 + j] - dval0[j])) * DS_PRESCALE);
                    dSt1_t[j]     = T((float(Pt1_t[j])     * (dPt1[j]     - dval1[j])) * DS_PRESCALE);
                    dSt1_t[4 + j] = T((float(Pt1_t[4 + j]) * (dPt1[4 + j] - dval1[j])) * DS_PRESCALE);
                }

                // 5. dK += dS^T @ Q (Q hits L1!)
                if (full_q) {
                    MFA_UNROLL_2
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> q0, q1;
                        mfa::NAXFrag::load(q0, Q_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1, Q_blk0 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt0_t, q0, q1);
                        mfa::NAXFrag::load(q0, Q_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1, Q_blk1 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt1_t, q0, q1);
                    }
                } else {
                    MFA_UNROLL_2
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> q0, q1;
                        mfa::NAXFrag::load_rows(q0, Q_blk0 + d * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::load_rows(q1, Q_blk0 + (d + 1) * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt0_t, q0, q1);
                        if (valid_q1 > 0) {
                            mfa::NAXFrag::load_rows(q0, Q_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::load_rows(q1, Q_blk1 + (d + 1) * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt1_t, q0, q1);
                        }
                    }
                }
            }
        }
    }

    const float dk_scale = scale * DS_INV_PRESCALE;
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dK_acc[d] *= dk_scale;
        if (full_k) {
            mfa::NAXFrag::store(dK_acc[d], dK_sg + d * 16, k_row_stride, sc);
            mfa::NAXFrag::store(dV_acc[d], dV_sg + d * 16, k_row_stride, sc);
        } else {
            mfa::NAXFrag::store_rows(dK_acc[d], dK_sg + d * 16, k_row_stride, valid_k, sc);
            mfa::NAXFrag::store_rows(dV_acc[d], dV_sg + d * 16, k_row_stride, valid_k, sc);
        }
    }
}

// @KERNEL: fa2_nax_bwd_dv
{
    constexpr short BK = 64;
    constexpr short BQ = 32;
    constexpr short ND = BD / 16;
    constexpr bool CACHE_K = (BD <= 128);

    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short2 sc = mfa::NAXFrag::get_coord(lane);

    const int Hq = params[0];
    const int Hkv = params[1];
    const int Tq_total = params[2];
    const int Tk_total = params[3];
    const int win_size = params[4];
    const float scale2 = as_type<float>(params[6]);
    const int gqa_factor = Hq / Hkv;

    const int hkv = int(tgpig.y);
    const int hq_base = hkv * gqa_factor;

    int qs, qe, ks, ke, k_tile_base;
    int q_row_stride, k_row_stride;
    long q_head_stride, lse_head_stride;
    long q_group_base, k_head_base, lse_group_base;

    if constexpr (IS_VARLEN) {
        const int tid = int(tgpig.x) * 5;
        qs = tiles[tid + 0];
        qe = tiles[tid + 1];
        ks = tiles[tid + 2];
        ke = tiles[tid + 3];
        k_tile_base = tiles[tid + 4];
        q_row_stride = Hq * BD;
        k_row_stride = Hkv * BD;
        q_head_stride = long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(hq_base) * long(BD);
        k_head_base = long(hkv) * long(BD);
        lse_group_base = long(hq_base) * long(Tq_total);
    } else {
        const int b = int(tgpig.z);
        qs = 0;
        qe = Tq_total;
        ks = 0;
        ke = Tk_total;
        k_tile_base = int(tgpig.x) * BK;
        q_row_stride = BD;
        k_row_stride = BD;
        q_head_stride = long(Tq_total) * long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(b * Hq + hq_base) * q_head_stride;
        k_head_base = long(b * Hkv + hkv) * long(Tk_total) * long(BD);
        lse_group_base = long(b * Hq + hq_base) * lse_head_stride;
    }

    const int lq = qe - qs;
    const int lk = ke - ks;
    const int k0 = k_tile_base + int(sg) * 16;
    const int valid_k = lk - k0;
    if (valid_k <= 0) {
        return;
    }

    auto K_sg = K + k_head_base + long(ks + k0) * long(k_row_stride);
    device T* dV_sg = dV + k_head_base + long(ks + k0) * long(k_row_stride);
    const bool full_k = (valid_k >= 16);

    vec<T, 8> K_reg[CACHE_K ? ND : 1];
    if constexpr (CACHE_K) {
        if (full_k) {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load(K_reg[d], K_sg + d * 16, k_row_stride, sc);
            }
        } else {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load_rows(K_reg[d], K_sg + d * 16, k_row_stride, valid_k, sc);
            }
        }
    }

    vec<float, 8> dV_acc[ND];
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dV_acc[d] = vec<float, 8>(0.0f);
    }

    const int q_off = IS_CAUSAL ? (lk - lq) : 0;
    const int k_min = k0;
    const int k_max = min(k0 + 15, lk - 1);

    int q_lo = 0;
    if constexpr (IS_CAUSAL) {
        q_lo = max(0, k_min - q_off);
    } else if constexpr (HAS_WINDOW) {
        q_lo = max(0, k_min - win_size + 1);
    }
    int q_hi = lq - 1;
    if constexpr (HAS_WINDOW) {
        q_hi = min(q_hi, k_max - q_off + win_size - 1);
    }

    const int k_r0 = k0 + int(sc.y);
    const int k_r1 = k_r0 + 8;

    if (lq > 0 && q_lo <= q_hi) {
        const int qb_start = q_lo / BQ;
        const int qb_end = (q_hi / BQ) + 1;

        for (int g = 0; g < gqa_factor; ++g) {
            auto Q_seq = Q + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto dO_seq = dO + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto LSE_seq = LSE2 + lse_group_base + long(g) * lse_head_stride + long(qs);

            for (int qb = qb_start; qb < qb_end; ++qb) {
                const int q_start = qb * BQ;
                const int valid_q0 = lq - q_start;
                const int valid_q1 = lq - (q_start + 16);
                const bool full_q = (valid_q1 >= 16);
                auto Q_blk0 = Q_seq + long(q_start) * long(q_row_stride);
                auto Q_blk1 = Q_blk0 + long(16) * long(q_row_stride);
                auto dO_blk0 = dO_seq + long(q_start) * long(q_row_stride);
                auto dO_blk1 = dO_blk0 + long(16) * long(q_row_stride);

                // 1. S^T = K @ Q^T
                vec<float, 8> St0(0.0f);
                vec<float, 8> St1(0.0f);
                if (full_k && full_q) {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> kf, q0f, q1f;
                        if constexpr (CACHE_K) {
                            kf = K_reg[d];
                        } else {
                            mfa::NAXFrag::load(kf, K_sg + d * 16, k_row_stride, sc);
                        }
                        mfa::NAXFrag::load(q0f, Q_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1f, Q_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, kf, q0f, q1f);
                    }
                } else {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> kf, q0f, q1f;
                        if constexpr (CACHE_K) {
                            kf = K_reg[d];
                        } else if (full_k) {
                            mfa::NAXFrag::load(kf, K_sg + d * 16, k_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(kf, K_sg + d * 16, k_row_stride, valid_k, sc);
                        }
                        if (full_q) {
                            mfa::NAXFrag::load(q0f, Q_blk0 + d * 16, q_row_stride, sc);
                            mfa::NAXFrag::load(q1f, Q_blk1 + d * 16, q_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(q0f, Q_blk0 + d * 16, q_row_stride, valid_q0, sc);
                            if (valid_q1 > 0) {
                                mfa::NAXFrag::load_rows(q1f, Q_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            } else {
                                q1f = vec<T, 8>(T(0));
                            }
                        }
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, kf, q0f, q1f);
                    }
                }

                // 2. P^T = exp2(S^T * scale2 - LSE2[q])
                float4 lse0, lse1;
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int qc0 = q_start + int(sc.x) + j;
                    const int qc1 = qc0 + 16;
                    lse0[j] = (qc0 < lq) ? LSE_seq[qc0] : 0.0f;
                    lse1[j] = (qc1 < lq) ? LSE_seq[qc1] : 0.0f;
                }

                bool need_mask = !full_q || !full_k;
                if constexpr (IS_CAUSAL) {
                    need_mask = need_mask || ((q_start + q_off) < k_max);
                }
                if constexpr (HAS_WINDOW) {
                    need_mask = need_mask || ((q_start + BQ - 1 + q_off - k_min) >= win_size);
                    if constexpr (!IS_CAUSAL) {
                        need_mask = need_mask || ((k_max - q_start) >= win_size);
                    }
                }

                vec<T, 8> Pt0_t, Pt1_t;
                if (!need_mask) {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        Pt0_t[j]     = T(metal::fast::exp2(St0[j]     * scale2 - lse0[j]));
                        Pt0_t[4 + j] = T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j]));
                        Pt1_t[j]     = T(metal::fast::exp2(St1[j]     * scale2 - lse1[j]));
                        Pt1_t[4 + j] = T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j]));
                    }
                } else {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const int qc0 = q_start + int(sc.x) + j;
                        const int qc1 = qc0 + 16;
                        bool ok00 = (k_r0 < lk) && (qc0 < lq);
                        bool ok10 = (k_r1 < lk) && (qc0 < lq);
                        bool ok01 = (k_r0 < lk) && (qc1 < lq);
                        bool ok11 = (k_r1 < lk) && (qc1 < lq);
                        if constexpr (IS_CAUSAL) {
                            ok00 = ok00 && ((qc0 + q_off) >= k_r0);
                            ok10 = ok10 && ((qc0 + q_off) >= k_r1);
                            ok01 = ok01 && ((qc1 + q_off) >= k_r0);
                            ok11 = ok11 && ((qc1 + q_off) >= k_r1);
                        }
                        if constexpr (HAS_WINDOW) {
                            ok00 = ok00 && ((qc0 + q_off - k_r0) < win_size);
                            ok10 = ok10 && ((qc0 + q_off - k_r1) < win_size);
                            ok01 = ok01 && ((qc1 + q_off - k_r0) < win_size);
                            ok11 = ok11 && ((qc1 + q_off - k_r1) < win_size);
                            if constexpr (!IS_CAUSAL) {
                                ok00 = ok00 && ((k_r0 - qc0) < win_size);
                                ok10 = ok10 && ((k_r1 - qc0) < win_size);
                                ok01 = ok01 && ((k_r0 - qc1) < win_size);
                                ok11 = ok11 && ((k_r1 - qc1) < win_size);
                            }
                        }
                        Pt0_t[j]     = ok00 ? T(metal::fast::exp2(St0[j]     * scale2 - lse0[j])) : T(0);
                        Pt0_t[4 + j] = ok10 ? T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j])) : T(0);
                        Pt1_t[j]     = ok01 ? T(metal::fast::exp2(St1[j]     * scale2 - lse1[j])) : T(0);
                        Pt1_t[4 + j] = ok11 ? T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j])) : T(0);
                    }
                }

                // 3. dV += P^T @ dO
                if (full_q) {
                    MFA_UNROLL
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> do0, do1;
                        mfa::NAXFrag::load(do0, dO_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do1, dO_blk0 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt0_t, do0, do1);
                        mfa::NAXFrag::load(do0, dO_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do1, dO_blk1 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt1_t, do0, do1);
                    }
                } else {
                    MFA_UNROLL
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> do0, do1;
                        mfa::NAXFrag::load_rows(do0, dO_blk0 + d * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::load_rows(do1, dO_blk0 + (d + 1) * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt0_t, do0, do1);
                        if (valid_q1 > 0) {
                            mfa::NAXFrag::load_rows(do0, dO_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::load_rows(do1, dO_blk1 + (d + 1) * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::mma_16x32x16<T, T, false>(dV_acc[d], dV_acc[d + 1], Pt1_t, do0, do1);
                        }
                    }
                }
            }
        }
    }

    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        if (full_k) {
            mfa::NAXFrag::store(dV_acc[d], dV_sg + d * 16, k_row_stride, sc);
        } else {
            mfa::NAXFrag::store_rows(dV_acc[d], dV_sg + d * 16, k_row_stride, valid_k, sc);
        }
    }
}

// @KERNEL: fa2_nax_bwd_dk
{
    // Register-light atomic-free dK kernel (used for BD >= 96).
    // Holds ONLY dK_acc[ND] + K_reg for BD<=128 (streams V with vec4 loads).
    constexpr short BK = 64;
    constexpr short BQ = 32;
    constexpr short ND = BD / 16;
    constexpr bool CACHE_K = (BD <= 128);

    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short2 sc = mfa::NAXFrag::get_coord(lane);

    const int Hq = params[0];
    const int Hkv = params[1];
    const int Tq_total = params[2];
    const int Tk_total = params[3];
    const int win_size = params[4];
    const float scale = as_type<float>(params[5]);
    const float scale2 = as_type<float>(params[6]);
    const int gqa_factor = Hq / Hkv;

    const int hkv = int(tgpig.y);
    const int hq_base = hkv * gqa_factor;

    int qs, qe, ks, ke, k_tile_base;
    int q_row_stride, k_row_stride;
    long q_head_stride, lse_head_stride;
    long q_group_base, k_head_base, lse_group_base;

    if constexpr (IS_VARLEN) {
        const int tid = int(tgpig.x) * 5;
        qs = tiles[tid + 0];
        qe = tiles[tid + 1];
        ks = tiles[tid + 2];
        ke = tiles[tid + 3];
        k_tile_base = tiles[tid + 4];
        q_row_stride = Hq * BD;
        k_row_stride = Hkv * BD;
        q_head_stride = long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(hq_base) * long(BD);
        k_head_base = long(hkv) * long(BD);
        lse_group_base = long(hq_base) * long(Tq_total);
    } else {
        const int b = int(tgpig.z);
        qs = 0;
        qe = Tq_total;
        ks = 0;
        ke = Tk_total;
        k_tile_base = int(tgpig.x) * BK;
        q_row_stride = BD;
        k_row_stride = BD;
        q_head_stride = long(Tq_total) * long(BD);
        lse_head_stride = long(Tq_total);
        q_group_base = long(b * Hq + hq_base) * q_head_stride;
        k_head_base = long(b * Hkv + hkv) * long(Tk_total) * long(BD);
        lse_group_base = long(b * Hq + hq_base) * lse_head_stride;
    }

    const int lq = qe - qs;
    const int lk = ke - ks;
    const int k0 = k_tile_base + int(sg) * 16;
    const int valid_k = lk - k0;
    if (valid_k <= 0) {
        return;
    }

    auto K_sg = K + k_head_base + long(ks + k0) * long(k_row_stride);
    auto V_sg = V + k_head_base + long(ks + k0) * long(k_row_stride);
    device T* dK_sg = dK + k_head_base + long(ks + k0) * long(k_row_stride);
    const bool full_k = (valid_k >= 16);

    vec<T, 8> K_reg[CACHE_K ? ND : 1];
    if constexpr (CACHE_K) {
        if (full_k) {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load(K_reg[d], K_sg + d * 16, k_row_stride, sc);
            }
        } else {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load_rows(K_reg[d], K_sg + d * 16, k_row_stride, valid_k, sc);
            }
        }
    }

    vec<float, 8> dK_acc[ND];
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dK_acc[d] = vec<float, 8>(0.0f);
    }

    const int q_off = IS_CAUSAL ? (lk - lq) : 0;
    const int k_min = k0;
    const int k_max = min(k0 + 15, lk - 1);

    int q_lo = 0;
    if constexpr (IS_CAUSAL) {
        q_lo = max(0, k_min - q_off);
    } else if constexpr (HAS_WINDOW) {
        q_lo = max(0, k_min - win_size + 1);
    }
    int q_hi = lq - 1;
    if constexpr (HAS_WINDOW) {
        q_hi = min(q_hi, k_max - q_off + win_size - 1);
    }

    const int k_r0 = k0 + int(sc.y);
    const int k_r1 = k_r0 + 8;
    constexpr float DS_PRESCALE = metal::is_same_v<T, half> ? 64.0f : 1.0f;
    constexpr float DS_INV_PRESCALE = metal::is_same_v<T, half> ? (1.0f / 64.0f) : 1.0f;

    if (lq > 0 && q_lo <= q_hi) {
        const int qb_start = q_lo / BQ;
        const int qb_end = (q_hi / BQ) + 1;

        for (int g = 0; g < gqa_factor; ++g) {
            auto Q_seq = Q + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto dO_seq = dO + q_group_base + long(g) * q_head_stride + long(qs) * long(q_row_stride);
            auto LSE_seq = LSE2 + lse_group_base + long(g) * lse_head_stride + long(qs);
            auto D_seq = D_delta + lse_group_base + long(g) * lse_head_stride + long(qs);

            for (int qb = qb_start; qb < qb_end; ++qb) {
                const int q_start = qb * BQ;
                const int valid_q0 = lq - q_start;
                const int valid_q1 = lq - (q_start + 16);
                const bool full_q = (valid_q1 >= 16);
                auto Q_blk0 = Q_seq + long(q_start) * long(q_row_stride);
                auto Q_blk1 = Q_blk0 + long(16) * long(q_row_stride);
                auto dO_blk0 = dO_seq + long(q_start) * long(q_row_stride);
                auto dO_blk1 = dO_blk0 + long(16) * long(q_row_stride);

                // 1a. S^T = K @ Q^T
                vec<float, 8> St0(0.0f);
                vec<float, 8> St1(0.0f);
                if (full_k && full_q) {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> kf, q0f, q1f;
                        if constexpr (CACHE_K) {
                            kf = K_reg[d];
                        } else {
                            mfa::NAXFrag::load(kf, K_sg + d * 16, k_row_stride, sc);
                        }
                        mfa::NAXFrag::load(q0f, Q_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1f, Q_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, kf, q0f, q1f);
                    }
                } else {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> kf, q0f, q1f;
                        if constexpr (CACHE_K) {
                            kf = K_reg[d];
                        } else if (full_k) {
                            mfa::NAXFrag::load(kf, K_sg + d * 16, k_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(kf, K_sg + d * 16, k_row_stride, valid_k, sc);
                        }
                        if (full_q) {
                            mfa::NAXFrag::load(q0f, Q_blk0 + d * 16, q_row_stride, sc);
                            mfa::NAXFrag::load(q1f, Q_blk1 + d * 16, q_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(q0f, Q_blk0 + d * 16, q_row_stride, valid_q0, sc);
                            if (valid_q1 > 0) {
                                mfa::NAXFrag::load_rows(q1f, Q_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            } else {
                                q1f = vec<T, 8>(T(0));
                            }
                        }
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(St0, St1, kf, q0f, q1f);
                    }
                }

                // 1b. Immediately compute Pt0_t, Pt1_t from S^T (frees St0, St1 16 fp32 regs before dP^T!)
                float4 lse0, lse1, dval0, dval1;
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int qc0 = q_start + int(sc.x) + j;
                    const int qc1 = qc0 + 16;
                    lse0[j]  = (qc0 < lq) ? LSE_seq[qc0] : 0.0f;
                    dval0[j] = (qc0 < lq) ? D_seq[qc0]   : 0.0f;
                    lse1[j]  = (qc1 < lq) ? LSE_seq[qc1] : 0.0f;
                    dval1[j] = (qc1 < lq) ? D_seq[qc1]   : 0.0f;
                }

                bool need_mask = !full_q || !full_k;
                if constexpr (IS_CAUSAL) {
                    need_mask = need_mask || ((q_start + q_off) < k_max);
                }
                if constexpr (HAS_WINDOW) {
                    need_mask = need_mask || ((q_start + BQ - 1 + q_off - k_min) >= win_size);
                    if constexpr (!IS_CAUSAL) {
                        need_mask = need_mask || ((k_max - q_start) >= win_size);
                    }
                }

                vec<T, 8> Pt0_t, Pt1_t;
                if (!need_mask) {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        Pt0_t[j]     = T(metal::fast::exp2(St0[j]     * scale2 - lse0[j]));
                        Pt0_t[4 + j] = T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j]));
                        Pt1_t[j]     = T(metal::fast::exp2(St1[j]     * scale2 - lse1[j]));
                        Pt1_t[4 + j] = T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j]));
                    }
                } else {
                    MFA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const int qc0 = q_start + int(sc.x) + j;
                        const int qc1 = qc0 + 16;
                        bool ok00 = (k_r0 < lk) && (qc0 < lq);
                        bool ok10 = (k_r1 < lk) && (qc0 < lq);
                        bool ok01 = (k_r0 < lk) && (qc1 < lq);
                        bool ok11 = (k_r1 < lk) && (qc1 < lq);
                        if constexpr (IS_CAUSAL) {
                            ok00 = ok00 && ((qc0 + q_off) >= k_r0);
                            ok10 = ok10 && ((qc0 + q_off) >= k_r1);
                            ok01 = ok01 && ((qc1 + q_off) >= k_r0);
                            ok11 = ok11 && ((qc1 + q_off) >= k_r1);
                        }
                        if constexpr (HAS_WINDOW) {
                            ok00 = ok00 && ((qc0 + q_off - k_r0) < win_size);
                            ok10 = ok10 && ((qc0 + q_off - k_r1) < win_size);
                            ok01 = ok01 && ((qc1 + q_off - k_r0) < win_size);
                            ok11 = ok11 && ((qc1 + q_off - k_r1) < win_size);
                            if constexpr (!IS_CAUSAL) {
                                ok00 = ok00 && ((k_r0 - qc0) < win_size);
                                ok10 = ok10 && ((k_r1 - qc0) < win_size);
                                ok01 = ok01 && ((k_r0 - qc1) < win_size);
                                ok11 = ok11 && ((k_r1 - qc1) < win_size);
                            }
                        }
                        Pt0_t[j]     = ok00 ? T(metal::fast::exp2(St0[j]     * scale2 - lse0[j])) : T(0);
                        Pt0_t[4 + j] = ok10 ? T(metal::fast::exp2(St0[4 + j] * scale2 - lse0[j])) : T(0);
                        Pt1_t[j]     = ok01 ? T(metal::fast::exp2(St1[j]     * scale2 - lse1[j])) : T(0);
                        Pt1_t[4 + j] = ok11 ? T(metal::fast::exp2(St1[4 + j] * scale2 - lse1[j])) : T(0);
                    }
                }

                // 2. dP^T = V @ dO^T (stream V with vec4 loads)
                vec<float, 8> dPt0(0.0f);
                vec<float, 8> dPt1(0.0f);
                if (full_k && full_q) {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> vf, do0f, do1f;
                        mfa::NAXFrag::load(vf, V_sg + d * 16, k_row_stride, sc);
                        mfa::NAXFrag::load(do0f, dO_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(do1f, dO_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, vf, do0f, do1f);
                    }
                } else {
                    MFA_UNROLL
                    for (short d = 0; d < ND; ++d) {
                        vec<T, 8> vf, do0f, do1f;
                        if (full_k) {
                            mfa::NAXFrag::load(vf, V_sg + d * 16, k_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(vf, V_sg + d * 16, k_row_stride, valid_k, sc);
                        }
                        if (full_q) {
                            mfa::NAXFrag::load(do0f, dO_blk0 + d * 16, q_row_stride, sc);
                            mfa::NAXFrag::load(do1f, dO_blk1 + d * 16, q_row_stride, sc);
                        } else {
                            mfa::NAXFrag::load_rows(do0f, dO_blk0 + d * 16, q_row_stride, valid_q0, sc);
                            if (valid_q1 > 0) {
                                mfa::NAXFrag::load_rows(do1f, dO_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            } else {
                                do1f = vec<T, 8>(T(0));
                            }
                        }
                        mfa::NAXFrag::mma_16x32x16<T, T, true>(dPt0, dPt1, vf, do0f, do1f);
                    }
                }

                // 2b. dS^T = P^T * (dP^T - D_delta[q]) * DS_PRESCALE
                vec<T, 8> dSt0_t, dSt1_t;
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    dSt0_t[j]     = T((float(Pt0_t[j])     * (dPt0[j]     - dval0[j])) * DS_PRESCALE);
                    dSt0_t[4 + j] = T((float(Pt0_t[4 + j]) * (dPt0[4 + j] - dval0[j])) * DS_PRESCALE);
                    dSt1_t[j]     = T((float(Pt1_t[j])     * (dPt1[j]     - dval1[j])) * DS_PRESCALE);
                    dSt1_t[4 + j] = T((float(Pt1_t[4 + j]) * (dPt1[4 + j] - dval1[j])) * DS_PRESCALE);
                }

                // 3. dK += dS^T @ Q
                if (full_q) {
                    MFA_UNROLL
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> q0, q1;
                        mfa::NAXFrag::load(q0, Q_blk0 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1, Q_blk0 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt0_t, q0, q1);
                        mfa::NAXFrag::load(q0, Q_blk1 + d * 16, q_row_stride, sc);
                        mfa::NAXFrag::load(q1, Q_blk1 + (d + 1) * 16, q_row_stride, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt1_t, q0, q1);
                    }
                } else {
                    MFA_UNROLL
                    for (short d = 0; d < ND; d += 2) {
                        vec<T, 8> q0, q1;
                        mfa::NAXFrag::load_rows(q0, Q_blk0 + d * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::load_rows(q1, Q_blk0 + (d + 1) * 16, q_row_stride, valid_q0, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt0_t, q0, q1);
                        if (valid_q1 > 0) {
                            mfa::NAXFrag::load_rows(q0, Q_blk1 + d * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::load_rows(q1, Q_blk1 + (d + 1) * 16, q_row_stride, valid_q1, sc);
                            mfa::NAXFrag::mma_16x32x16<T, T, false>(dK_acc[d], dK_acc[d + 1], dSt1_t, q0, q1);
                        }
                    }
                }
            }
        }
    }

    const float dk_scale = scale * DS_INV_PRESCALE;
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dK_acc[d] *= dk_scale;
        if (full_k) {
            mfa::NAXFrag::store(dK_acc[d], dK_sg + d * 16, k_row_stride, sc);
        } else {
            mfa::NAXFrag::store_rows(dK_acc[d], dK_sg + d * 16, k_row_stride, valid_k, sc);
        }
    }
}

// @KERNEL: fa2_nax_bwd_dq
{
    // Atomic-free Metal 4 NAX dQ kernel.
    // BQ = 64 (4 simdgroups x 16 Q rows), BK = 32 inner loop.
    // Caches Q and dO in regs for BD <= 64; streams from L1 for BD >= 96 to prevent spilling.
    constexpr short BQ = 64;
    constexpr short BK = 32;
    constexpr short ND = BD / 16;
    constexpr bool CACHE_Q = (BD <= 128);
    constexpr bool CACHE_DO = (BD <= 64);

    const uint3 tgpig = threadgroup_position_in_grid;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short2 sc = mfa::NAXFrag::get_coord(lane);

    const int Hq = params[0];
    const int Hkv = params[1];
    const int Tq_total = params[2];
    const int Tk_total = params[3];
    const int win_size = params[4];
    const float scale = as_type<float>(params[5]);
    const float scale2 = as_type<float>(params[6]);
    const int gqa_factor = Hq / Hkv;

    const int hq = int(tgpig.y);
    const int hkv = hq / gqa_factor;

    int qs, qe, ks, ke, q_tile_base;
    int q_row_stride, k_row_stride;
    long q_head_base, k_head_base, lse_head_base;

    if constexpr (IS_VARLEN) {
        const int tid = int(tgpig.x) * 5;
        qs = tiles[tid + 0];
        qe = tiles[tid + 1];
        ks = tiles[tid + 2];
        ke = tiles[tid + 3];
        q_tile_base = tiles[tid + 4];
        q_row_stride = Hq * BD;
        k_row_stride = Hkv * BD;
        q_head_base = long(hq) * long(BD);
        k_head_base = long(hkv) * long(BD);
        lse_head_base = long(hq) * long(Tq_total);
    } else {
        const int b = int(tgpig.z);
        qs = 0;
        qe = Tq_total;
        ks = 0;
        ke = Tk_total;
        q_tile_base = int(tgpig.x) * BQ;
        q_row_stride = BD;
        k_row_stride = BD;
        q_head_base = long(b * Hq + hq) * long(Tq_total) * long(BD);
        k_head_base = long(b * Hkv + hkv) * long(Tk_total) * long(BD);
        lse_head_base = long(b * Hq + hq) * long(Tq_total);
    }

    const int lq = qe - qs;
    const int lk = ke - ks;
    const int q0 = q_tile_base + int(sg) * 16;
    const int valid_q = lq - q0;
    if (valid_q <= 0) {
        return;
    }

    auto Q_sg = Q + q_head_base + long(qs + q0) * long(q_row_stride);
    auto dO_sg = dO + q_head_base + long(qs + q0) * long(q_row_stride);
    device T* dQ_sg = dQ + q_head_base + long(qs + q0) * long(q_row_stride);
    auto K_seq = K + k_head_base + long(ks) * long(k_row_stride);
    auto V_seq = V + k_head_base + long(ks) * long(k_row_stride);
    auto LSE_seq = LSE2 + lse_head_base + long(qs);
    auto D_seq = D_delta + lse_head_base + long(qs);
    const bool full_q = (valid_q >= 16);

    vec<T, 8> Q_reg[CACHE_Q ? ND : 1];
    vec<T, 8> dO_reg[CACHE_DO ? ND : 1];
    if constexpr (CACHE_Q) {
        if (full_q) {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load(Q_reg[d], Q_sg + d * 16, q_row_stride, sc);
            }
        } else {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load_rows(Q_reg[d], Q_sg + d * 16, q_row_stride, valid_q, sc);
            }
        }
    }
    if constexpr (CACHE_DO) {
        if (full_q) {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load(dO_reg[d], dO_sg + d * 16, q_row_stride, sc);
            }
        } else {
            MFA_UNROLL
            for (short d = 0; d < ND; ++d) {
                mfa::NAXFrag::load_rows(dO_reg[d], dO_sg + d * 16, q_row_stride, valid_q, sc);
            }
        }
    }

    const int r0 = q0 + int(sc.y);
    const int r1 = r0 + 8;
    const float2 lse_row = float2(
        (r0 < lq) ? LSE_seq[r0] : -INFINITY,
        (r1 < lq) ? LSE_seq[r1] : -INFINITY
    );
    const float2 d_row = float2(
        (r0 < lq) ? D_seq[r0] : 0.0f,
        (r1 < lq) ? D_seq[r1] : 0.0f
    );

    vec<float, 8> dQ_acc[ND];
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dQ_acc[d] = vec<float, 8>(0.0f);
    }

    const int q_off = IS_CAUSAL ? (lk - lq) : 0;
    const int q_min = q0;
    const int q_max = min(q0 + 15, lq - 1);

    int k_hi = lk - 1;
    if constexpr (IS_CAUSAL) {
        k_hi = min(k_hi, q_max + q_off);
    } else if constexpr (HAS_WINDOW) {
        k_hi = min(k_hi, q_max + win_size - 1);
    }
    int k_lo = 0;
    if constexpr (HAS_WINDOW) {
        k_lo = max(0, q_min + q_off - win_size + 1);
    }

    constexpr float DS_PRESCALE = metal::is_same_v<T, half> ? 64.0f : 1.0f;
    constexpr float DS_INV_PRESCALE = metal::is_same_v<T, half> ? (1.0f / 64.0f) : 1.0f;

    if (lk > 0 && k_lo <= k_hi) {
        const int kb_start = k_lo / BK;
        const int kb_end = (k_hi / BK) + 1;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_start = kb * BK;
            const int valid_k0 = lk - k_start;
            const int valid_k1 = lk - (k_start + 16);
            const bool full_k = (valid_k1 >= 16);
            auto K_blk0 = K_seq + long(k_start) * long(k_row_stride);
            auto K_blk1 = K_blk0 + long(16) * long(k_row_stride);
            auto V_blk0 = V_seq + long(k_start) * long(k_row_stride);
            auto V_blk1 = V_blk0 + long(16) * long(k_row_stride);

            // 1a. S = Q @ K^T
            vec<float, 8> S0(0.0f), S1(0.0f);
            if (full_q && full_k) {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> qf, k0f, k1f;
                    if constexpr (CACHE_Q) {
                        qf = Q_reg[d];
                    } else {
                        mfa::NAXFrag::load(qf, Q_sg + d * 16, q_row_stride, sc);
                    }
                    mfa::NAXFrag::load(k0f, K_blk0 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(k1f, K_blk1 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(S0, S1, qf, k0f, k1f);
                }
            } else {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> qf, k0f, k1f;
                    if constexpr (CACHE_Q) {
                        qf = Q_reg[d];
                    } else if (full_q) {
                        mfa::NAXFrag::load(qf, Q_sg + d * 16, q_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(qf, Q_sg + d * 16, q_row_stride, valid_q, sc);
                    }
                    if (full_k) {
                        mfa::NAXFrag::load(k0f, K_blk0 + d * 16, k_row_stride, sc);
                        mfa::NAXFrag::load(k1f, K_blk1 + d * 16, k_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(k0f, K_blk0 + d * 16, k_row_stride, valid_k0, sc);
                        if (valid_k1 > 0) {
                            mfa::NAXFrag::load_rows(k1f, K_blk1 + d * 16, k_row_stride, valid_k1, sc);
                        } else {
                            k1f = vec<T, 8>(T(0));
                        }
                    }
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(S0, S1, qf, k0f, k1f);
                }
            }

            // 1b. Immediately compute P0_t, P1_t from S (frees S0, S1 16 fp32 regs before dP!)
            bool need_mask = !full_k || !full_q;
            if constexpr (IS_CAUSAL) {
                need_mask = need_mask || ((q_min + q_off) < (k_start + BK - 1));
            }
            if constexpr (HAS_WINDOW) {
                need_mask = need_mask || ((q_max + q_off - k_start) >= win_size);
                if constexpr (!IS_CAUSAL) {
                    need_mask = need_mask || ((k_start + BK - 1 - q_min) >= win_size);
                }
            }

            vec<T, 8> P0_t, P1_t;
            if (!need_mask) {
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    P0_t[j]     = T(metal::fast::exp2(S0[j]     * scale2 - lse_row[0]));
                    P0_t[4 + j] = T(metal::fast::exp2(S0[4 + j] * scale2 - lse_row[1]));
                    P1_t[j]     = T(metal::fast::exp2(S1[j]     * scale2 - lse_row[0]));
                    P1_t[4 + j] = T(metal::fast::exp2(S1[4 + j] * scale2 - lse_row[1]));
                }
            } else {
                MFA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int c0 = k_start + int(sc.x) + j;
                    const int c1 = c0 + 16;
                    bool ok00 = (r0 < lq) && (c0 < lk);
                    bool ok10 = (r1 < lq) && (c0 < lk);
                    bool ok01 = (r0 < lq) && (c1 < lk);
                    bool ok11 = (r1 < lq) && (c1 < lk);
                    if constexpr (IS_CAUSAL) {
                        ok00 = ok00 && ((r0 + q_off) >= c0);
                        ok10 = ok10 && ((r1 + q_off) >= c0);
                        ok01 = ok01 && ((r0 + q_off) >= c1);
                        ok11 = ok11 && ((r1 + q_off) >= c1);
                    }
                    if constexpr (HAS_WINDOW) {
                        ok00 = ok00 && ((r0 + q_off - c0) < win_size);
                        ok10 = ok10 && ((r1 + q_off - c0) < win_size);
                        ok01 = ok01 && ((r0 + q_off - c1) < win_size);
                        ok11 = ok11 && ((r1 + q_off - c1) < win_size);
                        if constexpr (!IS_CAUSAL) {
                            ok00 = ok00 && ((c0 - r0) < win_size);
                            ok10 = ok10 && ((c0 - r1) < win_size);
                            ok01 = ok01 && ((c1 - r0) < win_size);
                            ok11 = ok11 && ((c1 - r1) < win_size);
                        }
                    }
                    P0_t[j]     = ok00 ? T(metal::fast::exp2(S0[j]     * scale2 - lse_row[0])) : T(0);
                    P0_t[4 + j] = ok10 ? T(metal::fast::exp2(S0[4 + j] * scale2 - lse_row[1])) : T(0);
                    P1_t[j]     = ok01 ? T(metal::fast::exp2(S1[j]     * scale2 - lse_row[0])) : T(0);
                    P1_t[4 + j] = ok11 ? T(metal::fast::exp2(S1[4 + j] * scale2 - lse_row[1])) : T(0);
                }
            }

            // 2. dP = dO @ V^T
            vec<float, 8> dP0(0.0f), dP1(0.0f);
            if (full_q && full_k) {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> dof, v0f, v1f;
                    if constexpr (CACHE_DO) {
                        dof = dO_reg[d];
                    } else {
                        mfa::NAXFrag::load(dof, dO_sg + d * 16, q_row_stride, sc);
                    }
                    mfa::NAXFrag::load(v0f, V_blk0 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(v1f, V_blk1 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(dP0, dP1, dof, v0f, v1f);
                }
            } else {
                MFA_UNROLL
                for (short d = 0; d < ND; ++d) {
                    vec<T, 8> dof, v0f, v1f;
                    if constexpr (CACHE_DO) {
                        dof = dO_reg[d];
                    } else if (full_q) {
                        mfa::NAXFrag::load(dof, dO_sg + d * 16, q_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(dof, dO_sg + d * 16, q_row_stride, valid_q, sc);
                    }
                    if (full_k) {
                        mfa::NAXFrag::load(v0f, V_blk0 + d * 16, k_row_stride, sc);
                        mfa::NAXFrag::load(v1f, V_blk1 + d * 16, k_row_stride, sc);
                    } else {
                        mfa::NAXFrag::load_rows(v0f, V_blk0 + d * 16, k_row_stride, valid_k0, sc);
                        if (valid_k1 > 0) {
                            mfa::NAXFrag::load_rows(v1f, V_blk1 + d * 16, k_row_stride, valid_k1, sc);
                        } else {
                            v1f = vec<T, 8>(T(0));
                        }
                    }
                    mfa::NAXFrag::mma_16x32x16<T, T, true>(dP0, dP1, dof, v0f, v1f);
                }
            }

            // 2b. dS = P * (dP - D_row) * DS_PRESCALE
            vec<T, 8> dS0_t, dS1_t;
            MFA_UNROLL
            for (short j = 0; j < 4; ++j) {
                dS0_t[j]     = T((float(P0_t[j])     * (dP0[j]     - d_row[0])) * DS_PRESCALE);
                dS0_t[4 + j] = T((float(P0_t[4 + j]) * (dP0[4 + j] - d_row[1])) * DS_PRESCALE);
                dS1_t[j]     = T((float(P1_t[j])     * (dP1[j]     - d_row[0])) * DS_PRESCALE);
                dS1_t[4 + j] = T((float(P1_t[4 + j]) * (dP1[4 + j] - d_row[1])) * DS_PRESCALE);
            }

            // 3. dQ += dS @ K
            if (full_k) {
                MFA_UNROLL
                for (short d = 0; d < ND; d += 2) {
                    vec<T, 8> k0, k1;
                    mfa::NAXFrag::load(k0, K_blk0 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(k1, K_blk0 + (d + 1) * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(dQ_acc[d], dQ_acc[d + 1], dS0_t, k0, k1);
                    mfa::NAXFrag::load(k0, K_blk1 + d * 16, k_row_stride, sc);
                    mfa::NAXFrag::load(k1, K_blk1 + (d + 1) * 16, k_row_stride, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(dQ_acc[d], dQ_acc[d + 1], dS1_t, k0, k1);
                }
            } else {
                MFA_UNROLL
                for (short d = 0; d < ND; d += 2) {
                    vec<T, 8> k0, k1;
                    mfa::NAXFrag::load_rows(k0, K_blk0 + d * 16, k_row_stride, valid_k0, sc);
                    mfa::NAXFrag::load_rows(k1, K_blk0 + (d + 1) * 16, k_row_stride, valid_k0, sc);
                    mfa::NAXFrag::mma_16x32x16<T, T, false>(dQ_acc[d], dQ_acc[d + 1], dS0_t, k0, k1);
                    if (valid_k1 > 0) {
                        mfa::NAXFrag::load_rows(k0, K_blk1 + d * 16, k_row_stride, valid_k1, sc);
                        mfa::NAXFrag::load_rows(k1, K_blk1 + (d + 1) * 16, k_row_stride, valid_k1, sc);
                        mfa::NAXFrag::mma_16x32x16<T, T, false>(dQ_acc[d], dQ_acc[d + 1], dS1_t, k0, k1);
                    }
                }
            }
        }
    }

    const float dq_scale = scale * DS_INV_PRESCALE;
    MFA_UNROLL
    for (short d = 0; d < ND; ++d) {
        dQ_acc[d] *= dq_scale;
        if (full_q) {
            mfa::NAXFrag::store(dQ_acc[d], dQ_sg + d * 16, q_row_stride, sc);
        } else {
            mfa::NAXFrag::store_rows(dQ_acc[d], dQ_sg + d * 16, q_row_stride, valid_q, sc);
        }
    }
}
