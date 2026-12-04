#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#define MFA_UNROLL _Pragma("clang loop unroll(full)")
#define MFA_UNROLL_2 _Pragma("clang loop unroll_count(2)")
#define MFA_UNROLL_4 _Pragma("clang loop unroll_count(4)")

namespace mfa {

// 16x16 register fragment distributed across 32 simdgroup lanes (8 elems/thread).
// Matches Metal 4 mpp::tensor_ops::matmul2d<16, 32, 16, execution_simdgroup> layout.
struct NAXFrag {
    static constant constexpr short kRows = 16;
    static constant constexpr short kCols = 16;
    static constant constexpr short kElems = 8;
    static constant constexpr short kElemRows = 2;
    static constant constexpr short kElemCols = 4;
    static constant constexpr short kRowJump = 8;

    static inline short2 get_coord(ushort lane_id) {
        short qid = short(lane_id >> 2);
        short fm = (qid & 4) | ((short(lane_id) >> 1) & 3);
        short fn = ((qid & 2) | (short(lane_id) & 1)) * 4;
        return short2(fn, fm); // x=col in {0,4,8,12}, y=row in [0..7]
    }

    template <typename T>
    static inline vec<T, 4> load4(const device T* p) {
        return *reinterpret_cast<const device vec<T, 4>*>(p);
    }

    template <typename T>
    static inline vec<T, 4> load4(const constant T* p) {
        return *reinterpret_cast<const constant vec<T, 4>*>(p);
    }

    template <typename T, typename PtrT>
    static inline void load(
        thread vec<T, 8>& dst,
        PtrT src,
        int row_stride,
        short2 sc
    ) {
        PtrT p0 = src + int(sc.y) * row_stride + sc.x;
        PtrT p1 = p0 + int(kRowJump) * row_stride;
        dst.lo = load4(p0);
        dst.hi = load4(p1);
    }

    template <typename T, typename PtrT>
    static inline void load_rows(
        thread vec<T, 8>& dst,
        PtrT src,
        int row_stride,
        int valid_rows,
        short2 sc
    ) {
        int r0 = int(sc.y);
        int r1 = r0 + kRowJump;
        dst.lo = (r0 < valid_rows) ? load4(src + r0 * row_stride + sc.x) : vec<T, 4>(T(0));
        dst.hi = (r1 < valid_rows) ? load4(src + r1 * row_stride + sc.x) : vec<T, 4>(T(0));
    }

    template <typename T, typename U>
    static inline void store(
        const thread vec<U, 8>& src,
        device T* dst,
        int row_stride,
        short2 sc
    ) {
        device T* p0 = dst + int(sc.y) * row_stride + sc.x;
        device T* p1 = p0 + int(kRowJump) * row_stride;
        *reinterpret_cast<device vec<T, 4>*>(p0) = vec<T, 4>(src.lo);
        *reinterpret_cast<device vec<T, 4>*>(p1) = vec<T, 4>(src.hi);
    }

    template <typename T, typename U>
    static inline void store_rows(
        const thread vec<U, 8>& src,
        device T* dst,
        int row_stride,
        int valid_rows,
        short2 sc
    ) {
        int r0 = int(sc.y);
        int r1 = r0 + kRowJump;
        if (r0 < valid_rows) {
            *reinterpret_cast<device vec<T, 4>*>(dst + r0 * row_stride + sc.x) = vec<T, 4>(src.lo);
        }
        if (r1 < valid_rows) {
            *reinterpret_cast<device vec<T, 4>*>(dst + r1 * row_stride + sc.x) = vec<T, 4>(src.hi);
        }
    }

    // Row-wise max reduction across the 16 columns of a 16x16 fragment (2 rows per lane).
    static inline void row_max(const thread vec<float, 8>& f, thread float2& out) {
        MFA_UNROLL
        for (short i = 0; i < 2; ++i) {
            float m = metal::max(
                metal::max(f[i * 4 + 0], f[i * 4 + 1]),
                metal::max(f[i * 4 + 2], f[i * 4 + 3])
            );
            m = metal::max(m, metal::simd_shuffle_xor(m, ushort(1)));
            m = metal::max(m, metal::simd_shuffle_xor(m, ushort(8)));
            out[i] = metal::max(out[i], m);
        }
    }

    // Row-wise sum reduction across the 16 columns of a 16x16 fragment (2 rows per lane).
    static inline void row_sum(const thread vec<float, 8>& f, thread float2& out) {
        MFA_UNROLL
        for (short i = 0; i < 2; ++i) {
            float s = (f[i * 4 + 0] + f[i * 4 + 1]) + (f[i * 4 + 2] + f[i * 4 + 3]);
            s += metal::simd_shuffle_xor(s, ushort(1));
            s += metal::simd_shuffle_xor(s, ushort(8));
            out[i] += s;
        }
    }

    // C[16x32] += A[16x16] @ B[16x32] (transpose_b=false) or A[16x16] @ B[32x16]^T (transpose_b=true)
    template <typename AType, typename BType, bool transpose_b>
    static inline void mma_16x32x16(
        thread vec<float, 8>& C0,
        thread vec<float, 8>& C1,
        const thread vec<AType, 8>& A,
        const thread vec<BType, 8>& B0,
        const thread vec<BType, 8>& B1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16,
            false,
            transpose_b,
            true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ct_a = op.template get_left_input_cooperative_tensor<AType, BType, float>();
        auto ct_b = op.template get_right_input_cooperative_tensor<AType, BType, float>();
        auto ct_c = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            float>();

        MFA_UNROLL
        for (short i = 0; i < 8; ++i) {
            ct_a[i] = A[i];
            ct_b[i] = B0[i];
            ct_b[8 + i] = B1[i];
            ct_c[i] = C0[i];
            ct_c[8 + i] = C1[i];
        }
        op.run(ct_a, ct_b, ct_c);
        MFA_UNROLL
        for (short i = 0; i < 8; ++i) {
            C0[i] = ct_c[i];
            C1[i] = ct_c[8 + i];
        }
    }
};

} // namespace mfa
