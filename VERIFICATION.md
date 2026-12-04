# Verification Methodology & Recorded Results

Every attention kernel—and the default `backend="auto"` path—is gated against an **independent IEEE-754 `float64` analytical forward + backward oracle** (`mlx_photon/reference.py`), verified itself against central finite differences to `< 1e-7`.

## What the Suite Covers (`16` test groups + `38` Z3 symbolic proofs)

Run with `python3 -m tests.verify_report` (or `--cpu` for CPU-only fallback) and `uv run --with z3-solver python3 -m tests.verify_symbolic_z3`:

1. **Oracle Self-Verification (`test_fp64_reference_against_finite_differences`)**:
   - Checks analytical `dQ, dK, dV` in `float64` against central finite differences (`< 1e-7` relative error) across dense causal GQA, bidirectional sliding window, and packed varlen with empty documents and padding tails.
2. **Multi-Seed 95% Student-$t$ Confidence Intervals (`test_canonical_training_shapes_multiseed_ci`)**:
   - Measures full-tensor `O, dQ, dK, dV, lse` error distributions (`all_finite`, `rel_L2`, `cosine_sim`, signed `bias`, `std`, `p50/p95/p99/p99.9/max`) across GLD-LLM (`125M 12/4 hd=64`, `350M 16/4 hd=64`, `760M 16/4 hd=96`), Llama (`hd=128`), MHA (`fp16`), and MQA (`fp32`).
3. **Large-Logit / Sharp-Softmax Stress Suite (`test_large_logit_sharp_softmax_regime`)**:
   - Scales `Q` so $\max |QK^T/\sqrt{d}| \in \{10, 25, 30, 45, 60\}$ in `bf16` and `fp16`, directly guarding against the MLX `0.32.4` (#4910) failure mode where low-precision score storage caused 4%+ backward error.
4. **Adversarial & Edge Distributions (`test_adversarial_distributions_and_small_cotangents`)**:
   - All-zero `Q/K/V`, identical keys (exact uniform causal attention), small cotangents `dO ~ 1e-4` (MLX #5012 `fp16` underflow guard via `DS_PRESCALE = 64.0f` for `half`), large cotangents `dO ~ 1e2`, and signed gradient bias checks.
5. **Causal & Cross-Document Isolation (`test_causal_isolation_and_zero_future_leakage`, `test_varlen_exact_equivalence_and_zero_cross_doc_leakage`)**:
   - Perturbs future keys/values (`t > cut`) or other packed documents and padding tails by `+1e5` and asserts **exact `0.0`** change in isolated outputs and gradients (`O, dQ, dK, dV`).
   - Exercises pathological varlen packing: 1-token docs, empty (`len=0`) docs, prime/odd lengths (`7, 13, 31, 33, 65`), asymmetric `cu_seqlens_q != cu_seqlens_k`, varlen sliding windows, and batched `flash_attention_docmask`.
6. **Tile Boundaries, Head Dims, GQA Ratios, Auto Dispatch, `@mx.compile`, Determinism & Qwen3 Block (`tests/test_properties.py`)**:
   - Sweeps every tricky remainder around 16/32/64/128 tile boundaries (`T ∈ {1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 95, 127, 128, 129}` — also catches tiny `< 4 KB` Metal `constant` address space buffer promotions!).
   - Covers `D ∈ {32, 64, 72, 80, 96, 128, 192, 256}`, GQA ratios `1..16`, non-contiguous `[B, T, H, D].transpose(0, 2, 1, 3)`, `@mx.compile` + `mx.value_and_grad` determinism, `test_nax_auto_dispatch_and_fallbacks`, and end-to-end gradients through a Qwen3 attention block.
7. **TensorLean-Inspired Adversarial Edge Cases (`test_tensorlean_adversarial_edge_cases`) & Z3 Symbolic Kernel Proofs (`tests/verify_symbolic_z3.py`)**:
   - Runtime contract tests covering FlashAttention-2/3/4 bug classes cataloged by TensorLean: empty tensors (`B=0`, `Tq=0`, `Tk=0` across dense, varlen, and docmask), huge `window_size` near `INT32_MAX`, `scale ∈ {0.0, 1e-40, -0.125}`, all-masked query rows (`Tq=32 > Tk=8` causal), and non-zero-offset sliced views.
   - `tests/verify_symbolic_z3.py` formally proves **38 `QF_LIA` theorems in ~0.07s** (`UNSAT = 0 counterexamples`) across all `lq, lk ∈ [1, 2^28]` and all 4 `(causal × window)` modes: host window-clamp equivalence, loop-bound completeness (`[kb_start, kb_end)` and `[qb_start, qb_end)`), `!need_mask` fast-path soundness, signed 32-bit `int` overflow freedom, and memory-load bounds safety.

## Acceptance Thresholds (vs CPU FP64)

| Dtype | Max `rel_L2` (`O, dQ, dK, dV`) | Min Cosine Sim | Large-Logit (`|S| <= 60`) `rel_L2` | Cross-Doc / Future Leakage |
|---|---:|---:|---:|---:|
| `float32` (CPU / GPU TF32 fallback) | `1.0e-4` / `3.0e-3` | `0.999999` / `0.99998` | — | `0.0` (exact) |
| `float16` (Metal 4 NAX) | `3.0e-3` | `0.99995` | `4.0e-3` | `0.0` (exact) |
| `bfloat16` (Metal 4 NAX) | `1.2e-2` | `0.9998` | `1.5e-2` | `0.0` (exact) |

## Recorded Verification Run — Apple M5 Max GPU (`backend=auto` → NAX)

Command: `python3 -m tests.verify_report --seeds 5 --json-out results/verify_gpu_nax.json`
Environment: `Apple M5 Max (applegpu_g17s)`, `NAX=True`, `macOS 27.2.1`, `MLX 0.32.5`
Result: **15/15 tests passed in 0.89s** (`CPU fallback`: **15/15 passed in 0.63s**; `ruff check .`: **All checks passed**).

### Multi-Seed Error Bars vs CPU FP64 (5 seeds, causal, 95% Student-$t$ CI)

| Workload | `O rel_L2` | `dQ rel_L2` | `dK rel_L2` | `dV rel_L2` | min cos |
|---|---:|---:|---:|---:|---:|
| `gld-125m (12/4 hd=64, bf16)` | `1.836e-3 ± 1.1e-5` | `3.126e-3 ± 5.4e-5` | `3.096e-3 ± 4.8e-5` | `2.279e-3 ± 4.3e-5` | `0.999995` |
| `gld-350m (16/4 hd=64, bf16)` | `1.842e-3 ± 1.5e-5` | `3.121e-3 ± 7.9e-5` | `3.095e-3 ± 5.7e-5` | `2.290e-3 ± 4.3e-5` | `0.999995` |
| `gld-760m (16/4 hd=96, bf16)` | `1.835e-3 ± 1.7e-5` | `3.105e-3 ± 6.0e-5` | `3.097e-3 ± 5.3e-5` | `2.267e-3 ± 3.2e-5` | `0.999995` |
| `llama (8/2 hd=128, bf16)` | `1.827e-3 ± 1.4e-5` | `3.153e-3 ± 1.1e-4` | `3.118e-3 ± 1.2e-4` | `2.267e-3 ± 5.9e-5` | `0.999995` |
| `mha-fp16 (8/8 hd=64, fp16)` | `2.299e-4 ± 2.1e-6` | `3.906e-4 ± 6.4e-6` | `3.858e-4 ± 4.3e-6` | `2.810e-4 ± 4.6e-6` | `1.000000` |

### Large-Logit Precision Stress Test (`bf16` vs CPU FP64, GQA 12/4, `D=64, T=128`)

| `max |logit|` | `O rel_L2` | `dQ rel_L2` | `dK rel_L2` | `dV rel_L2` | finite |
|---:|---:|---:|---:|---:|:---:|
| `10.0` | `0.00175` | `0.00362` | `0.00349` | `0.00229` | True |
| `25.0` | `0.00164` | `0.00521` | `0.00497` | `0.00213` | True |
| `30.0` | `0.00161` | `0.00537` | `0.00517` | `0.00211` | True |
| `45.0` | `0.00149` | `0.00616` | `0.00588` | `0.00206` | True |
| `60.0` | `0.00133` | `0.00615` | `0.00596` | `0.00196` | True |

### Packed Varlen (`7` docs incl. `len=1`, `len=0`, and `5`-token pad tail, `bf16` vs CPU FP64)
`O = 0.00171 | dQ = 0.00316 | dK = 0.00311 | dV = 0.00219 | min_cos = 0.999995 | all_finite = True | cross_doc_leak = 0.0`
