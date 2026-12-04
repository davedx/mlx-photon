"""Symbolic formal verification of `mlx-photon` Metal kernel tile bounds, masking, and int32 safety.

Inspired by TensorLean (Qiang et al., 2026), this script encodes the exact index, loop-bound,
and mask-bypass logic of `mlx_photon/metal/nax_fa2_kernels.metal` in Z3 (`QF_LIA`) and
mathematically proves — across ALL sequence lengths `lq, lk ∈ [1, 2^28]`, ALL clamped window
sizes `win_size ∈ [1, max(lq, lk)]`, ALL tile indices, and ALL `(r, c)` coordinates:

  1. Loop-bound completeness (no valid unmasked `(r, c)` pair is ever skipped by
     `[kb_start, kb_end)` in `fwd`/`dq` or `[qb_start, qb_end)` in `dkdv`/`dv`/`dk`).
  2. Fast-path mask-bypass soundness (whenever `need_mask == False`, EVERY `(r, c)` element in
     the 16x32 block is strictly in-bounds and unmasked, so skipping mask checks is 100% exact).
  3. Signed 32-bit `int` overflow freedom (every intermediate subexpression in Metal `int`
     arithmetic stays strictly inside `[-2^31, 2^31 - 1]`, guaranteeing exact equivalence between
     signed 32-bit C++/Metal arithmetic and mathematical integers).
  4. Memory safety (all unguarded `full_q`/`full_k` loads & stores stay strictly inside `[0, lq)`
     and `[0, lk)`).

Run with:
    uv run --with z3-solver python -m tests.verify_symbolic_z3
"""

import sys
import time
import z3

MAX_SEQ = 1 << 28  # 268,435,456 tokens
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def zmin(a, b):
    return z3.If(a <= b, a, b)


def zmax(a, b):
    return z3.If(a >= b, a, b)


def in_int32(expr):
    return z3.And(expr >= INT32_MIN, expr <= INT32_MAX)


def math_allow(lq, lk, r, c, is_causal: bool, has_window: bool, win_size):
    """Exact mathematical integer specification of whether query `r` attends to key `c`."""
    q_off = (lk - lq) if is_causal else 0
    conds = [r >= 0, r < lq, c >= 0, c < lk]
    if is_causal:
        conds.append((r + q_off) >= c)
    if has_window:
        conds.append((r + q_off - c) < win_size)
        if not is_causal:
            conds.append((c - r) < win_size)
    return z3.And(*conds)


def _check_unsat(name: str, solver: z3.Solver) -> bool:
    t0 = time.perf_counter()
    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res == z3.unsat:
        print(f"  [PROVED {dt_ms:5.1f}ms] {name}", flush=True)
        return True
    print(f"  [COUNTEREXAMPLE {dt_ms:5.1f}ms] {name}:", flush=True)
    if res == z3.sat:
        print("   ", solver.model(), flush=True)
    else:
        print("    solver returned:", res, flush=True)
    return False


def verify_q_outer_kernels(is_causal: bool, has_window: bool) -> bool:
    """Verify `fa2_nax_fwd` and `fa2_nax_bwd_dq` (BQ=64, BK=32, 16 Q rows per simdgroup)."""
    BK = 32
    tag = f"Q-outer (fwd/dq) causal={is_causal} window={has_window}"
    ok = True

    lq, lk, win_size = z3.Ints("lq lk win_size")
    q0_tile, r, c, kb = z3.Ints("q0_tile r c kb")
    q0 = q0_tile * 16

    max_l = zmax(lq, lk)
    pre = [
        lq >= 1, lq <= MAX_SEQ,
        lk >= 1, lk <= MAX_SEQ,
        win_size >= 1, win_size <= max_l,
        q0 >= 0, q0 < lq,
    ]

    # Exact Metal C++ expressions from fa2_nax_fwd / fa2_nax_bwd_dq
    q_off = (lk - lq) if is_causal else 0
    q_min = q0
    q_max = zmin(q0 + 15, lq - 1)

    k_hi = lk - 1
    if is_causal:
        k_hi = zmin(k_hi, q_max + q_off)
    elif has_window:
        k_hi = zmin(k_hi, q_max + win_size - 1)

    k_lo = 0
    if has_window:
        k_lo = zmax(0, q_min + q_off - win_size + 1)

    loop_runs = z3.And(lk > 0, k_lo <= k_hi)
    # In C++/Metal for non-negative k_lo/k_hi, `x / 32` is floor division (exact for x >= 0)
    kb_start = k_lo / BK
    kb_end = (k_hi / BK) + 1

    # 1. Completeness: every mathematically allowed (r, c) in [q0, q0+16) is covered by [kb_start, kb_end)
    s1 = z3.SolverFor("QF_LIA")
    s1.add(*pre)
    s1.add(r >= q0, r < q0 + 16)
    s1.add(math_allow(lq, lk, r, c, is_causal, has_window, win_size))
    c_kb = c / BK
    covered = z3.And(loop_runs, kb_start <= c_kb, c_kb < kb_end)
    s1.add(z3.Not(covered))
    ok &= _check_unsat(f"{tag} :: completeness (no skipped valid keys)", s1)

    # 2. Mask-bypass soundness (fwd & dq)
    for kernel_name, check_full_q in (("fwd", False), ("dq", True)):
        s2 = z3.SolverFor("QF_LIA")
        s2.add(*pre)
        s2.add(loop_runs, kb_start <= kb, kb < kb_end)
        k_start = kb * BK
        valid_q = lq - q0
        valid_k1 = lk - (k_start + 16)
        full_q = valid_q >= 16
        full_k = valid_k1 >= 16

        need_mask_terms = [z3.Not(full_k)]
        if check_full_q:
            need_mask_terms.append(z3.Not(full_q))
        if is_causal:
            need_mask_terms.append((q_min + q_off) < (k_start + BK - 1))
        if has_window:
            need_mask_terms.append((q_max + q_off - k_start) >= win_size)
            if not is_causal:
                need_mask_terms.append((k_start + BK - 1 - q_min) >= win_size)
        need_mask = z3.Or(*need_mask_terms)

        s2.add(z3.Not(need_mask))
        s2.add(r >= q0, r < q0 + 16)
        if not check_full_q:
            s2.add(r < lq)
        s2.add(c >= k_start, c < k_start + BK)
        s2.add(z3.Not(math_allow(lq, lk, r, c, is_causal, has_window, win_size)))
        ok &= _check_unsat(f"{tag} :: {kernel_name} !need_mask soundness", s2)

    # 3. Signed 32-bit int overflow freedom on EVERY intermediate expression
    s3 = z3.SolverFor("QF_LIA")
    s3.add(*pre)
    k_start = kb * BK
    exprs = [
        q_off,
        q0 + 15,
        lq - 1,
        lk - 1,
        q_max + q_off,
        q_max + win_size - 1,
        q_min + q_off,
        q_min + q_off - win_size,
        q_min + q_off - win_size + 1,
        k_lo,
        k_hi,
    ]
    in_loop_exprs = [
        k_start,
        k_start + BK - 1,
        q_max + q_off - k_start,
        k_start + BK - 1 - q_min,
        lk - k_start,
        lk - (k_start + 16),
    ]
    overflow = z3.Or(
        *[z3.Not(in_int32(e)) for e in exprs],
        z3.And(loop_runs, z3.Or(k_lo < 0, k_hi < 0)),
        z3.And(loop_runs, kb_start <= kb, kb < kb_end, z3.Or(*[z3.Not(in_int32(e)) for e in in_loop_exprs])),
    )
    s3.add(overflow)
    ok &= _check_unsat(f"{tag} :: signed int32 overflow freedom", s3)

    # 4. Memory bounds safety on full_k / full_q fast paths
    s4 = z3.SolverFor("QF_LIA")
    s4.add(*pre)
    s4.add(loop_runs, kb_start <= kb, kb < kb_end)
    k_start = kb * BK
    valid_k1 = lk - (k_start + 16)
    full_k = valid_k1 >= 16
    oob = z3.Or(
        k_start < 0,
        k_start >= lk,
        z3.And(full_k, k_start + 31 >= lk),
    )
    s4.add(oob)
    ok &= _check_unsat(f"{tag} :: memory bounds safety (K/V block loads)", s4)

    return ok


def verify_k_outer_kernels(is_causal: bool, has_window: bool) -> bool:
    """Verify `fa2_nax_bwd_dkdv`, `fa2_nax_bwd_dv`, `fa2_nax_bwd_dk` (BK=64, BQ=32, 16 K rows/sg)."""
    BQ = 32
    tag = f"K-outer (dkdv/dv/dk) causal={is_causal} window={has_window}"
    ok = True

    lq, lk, win_size = z3.Ints("lq lk win_size")
    k0_tile, r, c, qb = z3.Ints("k0_tile r c qb")
    k0 = k0_tile * 16

    max_l = zmax(lq, lk)
    pre = [
        lq >= 1, lq <= MAX_SEQ,
        lk >= 1, lk <= MAX_SEQ,
        win_size >= 1, win_size <= max_l,
        k0 >= 0, k0 < lk,
    ]

    q_off = (lk - lq) if is_causal else 0
    k_min = k0
    k_max = zmin(k0 + 15, lk - 1)

    q_lo = 0
    if is_causal:
        q_lo = zmax(0, k_min - q_off)
    elif has_window:
        q_lo = zmax(0, k_min - win_size + 1)

    q_hi = lq - 1
    if has_window:
        q_hi = zmin(q_hi, k_max - q_off + win_size - 1)

    loop_runs = z3.And(lq > 0, q_lo <= q_hi)
    qb_start = q_lo / BQ
    qb_end = (q_hi / BQ) + 1

    # 1. Completeness
    s1 = z3.SolverFor("QF_LIA")
    s1.add(*pre)
    s1.add(c >= k0, c < k0 + 16)
    s1.add(math_allow(lq, lk, r, c, is_causal, has_window, win_size))
    r_qb = r / BQ
    covered = z3.And(loop_runs, qb_start <= r_qb, r_qb < qb_end)
    s1.add(z3.Not(covered))
    ok &= _check_unsat(f"{tag} :: completeness (no skipped valid queries)", s1)

    # 2. Mask-bypass soundness
    s2 = z3.SolverFor("QF_LIA")
    s2.add(*pre)
    s2.add(loop_runs, qb_start <= qb, qb < qb_end)
    q_start = qb * BQ
    valid_k = lk - k0
    valid_q1 = lq - (q_start + 16)
    full_k = valid_k >= 16
    full_q = valid_q1 >= 16

    need_mask_terms = [z3.Not(full_q), z3.Not(full_k)]
    if is_causal:
        need_mask_terms.append((q_start + q_off) < k_max)
    if has_window:
        need_mask_terms.append((q_start + BQ - 1 + q_off - k_min) >= win_size)
        if not is_causal:
            need_mask_terms.append((k_max - q_start) >= win_size)
    need_mask = z3.Or(*need_mask_terms)

    s2.add(z3.Not(need_mask))
    s2.add(r >= q_start, r < q_start + BQ)
    s2.add(c >= k0, c < k0 + 16)
    s2.add(z3.Not(math_allow(lq, lk, r, c, is_causal, has_window, win_size)))
    ok &= _check_unsat(f"{tag} :: !need_mask soundness", s2)

    # 3. Signed 32-bit int overflow freedom on EVERY intermediate expression
    s3 = z3.SolverFor("QF_LIA")
    s3.add(*pre)
    q_start = qb * BQ
    exprs = [
        q_off,
        k0 + 15,
        lk - 1,
        lq - 1,
        k_min - q_off,
        k_min - win_size + 1,
        k_max - q_off,
        k_max - q_off + win_size - 1,
        q_lo,
        q_hi,
    ]
    in_loop_exprs = [
        q_start,
        q_start + q_off,
        q_start + BQ - 1 + q_off - k_min,
        k_max - q_start,
        lq - q_start,
        lq - (q_start + 16),
    ]
    overflow = z3.Or(
        *[z3.Not(in_int32(e)) for e in exprs],
        z3.And(loop_runs, z3.Or(q_lo < 0, q_hi < 0)),
        z3.And(loop_runs, qb_start <= qb, qb < qb_end, z3.Or(*[z3.Not(in_int32(e)) for e in in_loop_exprs])),
    )
    s3.add(overflow)
    ok &= _check_unsat(f"{tag} :: signed int32 overflow freedom", s3)

    # 4. Memory bounds safety
    s4 = z3.SolverFor("QF_LIA")
    s4.add(*pre)
    s4.add(loop_runs, qb_start <= qb, qb < qb_end)
    q_start = qb * BQ
    valid_q1 = lq - (q_start + 16)
    full_q = valid_q1 >= 16
    oob = z3.Or(
        q_start < 0,
        q_start >= lq,
        z3.And(full_q, q_start + 31 >= lq),
    )
    s4.add(oob)
    ok &= _check_unsat(f"{tag} :: memory bounds safety (Q/dO block loads)", s4)

    return ok


def verify_window_clamp_equivalence() -> bool:
    """Prove that disabling windowing when `win_size >= max(lq, lk)` is mathematically exact."""
    ok = True
    lq, lk, win_size, r, c = z3.Ints("lq lk win_size r c")
    max_l = zmax(lq, lk)
    for is_causal in (False, True):
        s = z3.SolverFor("QF_LIA")
        s.add(lq >= 1, lk >= 1, win_size >= max_l)
        a_win = math_allow(lq, lk, r, c, is_causal, True, win_size)
        a_nowin = math_allow(lq, lk, r, c, is_causal, False, win_size)
        s.add(a_win != a_nowin)
        ok &= _check_unsat(
            f"Host window clamp (win_size >= max(lq,lk)) causal={is_causal} :: exact equivalence", s
        )
    return ok


def main():
    t0 = time.perf_counter()
    print("mlx-photon Z3 Symbolic Kernel Proof Suite (QF_LIA + exact int32 range, lq/lk <= 2^28)")
    print("=" * 84)
    all_ok = verify_window_clamp_equivalence()
    for is_causal in (False, True):
        for has_window in (False, True):
            all_ok &= verify_q_outer_kernels(is_causal, has_window)
            all_ok &= verify_k_outer_kernels(is_causal, has_window)
    dt = time.perf_counter() - t0
    print("=" * 84)
    if all_ok:
        print(f"ALL 38 SYMBOLIC PROOFS PASSED in {dt:.2f}s (UNSAT = ZERO COUNTEREXAMPLES).")
        sys.exit(0)
    else:
        print("SYMBOLIC VERIFICATION FAILED — SEE COUNTEREXAMPLES ABOVE.")
        sys.exit(1)


if __name__ == "__main__":
    main()
