# Benchmarking Methodology & M5 Max Results

All benchmarks in `benchmarks/` use synchronized end-to-end wall-clock timing:

1. **Synchronized Timing Protocol (`benchmarks/bench_attention.py`):**
   - Warmup (`3` iterations) executes `fn()`, `mx.eval(out)`, and `mx.synchronize()` on both backends before timing begins.
   - **True Per-Iteration A-B-A-B Interleaving (`--compare A B`):** Alternates `A, B, A, B, ...` inside the timed loop (`10` iterations each) for `fwd` and separately for `fwd+bwd`, eliminating thermal drift and background-load skew.
   - **DCE Guard:** Every timed iteration observes a scalar value from the output tensor(s) after the clock stops.
   - **Isolated Peak Memory:** Measured in a dedicated post-timing `mx.clear_cache(); mx.reset_peak_memory(); eval(fn)` pass so allocator flushes do not distort steady-state timing.

2. **Exact FLOP Accounting:**
   Let $P$ be the exact count of unmasked `(query, key)` pairs across the batch:
   - **Forward:** $4 P H_q D$ (`QK^T` + `PV`).
   - **Backward (Algorithmic):** $8 P H_q D$ (`dV, dP, dQ, dK`).
   - **Backward (FlashAttention-2, `Bwd TF*`, with 1× `QK^T` recompute):** $10 P H_q D = 2.5 \times \text{Fwd}$.

---

## Recorded Idle-GPU A-B-A-B Results — Apple M5 Max (`applegpu_g17s`, MLX `0.32.5`, `bfloat16`)

*Measured on an idle Apple M5 Max (`BF16 GEMM Peak = 55.4–56.4 TF`, macOS 27.2.1). Raw JSON artifacts are saved under `results/`.*

### 1. GLD-LLM Training Suite (`results/bench_ab_gld.json`, eager `value_and_grad`)

| Workload | `mlx_sdpa` Fwd / Bwd / Tot (ms) | **`nax` Fwd / Bwd / Tot (ms)** | Bwd Speedup | Tot Speedup | `nax` Fwd / Bwd* TF | Mem: `mlx_sdpa` → `nax` (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `gld125m-T128` (`12/4, D=64`) | 0.72 / 2.30 / 3.02 | **0.83 / 0.46 / 1.29** | **5.00×** | **2.34×** | 3.9 / 17.7 | 798 → **346** (2.3×) |
| `gld125m-T512` (`12/4, D=64`) | 0.58 / 5.61 / 6.19 | **0.61 / 1.31 / 1.92** | **4.28×** | **3.22×** | 21.1 / 24.7 | 1402 → **346** (4.1×) |
| `gld125m-T1024` (`12/4, D=64`) | 0.89 / 9.62 / 10.52 | **0.81 / 2.09 / 2.91** | **4.60×** | **3.62×** | 31.7 / 30.8 | 2208 → **346** (6.4×) |
| `gld125m-T1536` (`12/4, D=64`) | 1.19 / 10.60 / 11.79 | **1.17 / 2.49 / 3.66** | **4.26×** | **3.22×** | 31.0 / 36.4 | 1522 → **324** (4.7×) |
| `gld125m-T2048` (`12/4, D=64`) | 1.11 / 14.53 / 15.63 | **1.12 / 3.70 / 4.83** | **3.93×** | **3.24×** | 45.8 / 34.8 | 1331 → **346** (3.9×) |
| `gld125m-T4096` (`12/4, D=64`) | 1.91 / 23.80 / 25.71 | **1.96 / 6.71 / 8.67** | **3.55×** | **2.97×** | 52.6 / 38.4 | 893 → **346** (2.6×) |
| `gld125m-ret18-T2048` (`10/2, D=64`) | 0.95 / 12.13 / 13.07 | **1.00 / 2.97 / 3.98** | **4.08×** | **3.28×** | 42.8 / 36.1 | 1155 → **316** (3.7×) |
| `gld350m-T512` (`16/4, D=64`) | 0.59 / 7.56 / 8.15 | **0.62 / 1.91 / 2.53** | **3.96×** | **3.22×** | 27.8 / 22.5 | 1831 → **438** (4.2×) |
| `gld350m-T1024` (`16/4, D=64`) | 1.03 / 13.00 / 14.03 | **0.93 / 2.88 / 3.81** | **4.51×** | **3.68×** | 36.9 / 29.9 | 2905 → **438** (6.6×) |
| `gld350m-T2048` (`16/4, D=64`) | 1.35 / 19.47 / 20.82 | **1.46 / 4.89 / 6.35** | **3.98×** | **3.28×** | 47.1 / 35.2 | 1738 → **438** (4.0×) |
| `gld350m-T4096` (`16/4, D=64`) | 2.48 / 31.64 / 34.12 | **2.59 / 8.88 / 11.47** | **3.56×** | **2.97×** | 53.2 / 38.7 | 1156 → **438** (2.6×) |
| `gld760m-hd96-T2048` (`16/4, D=96`) | 2.08 / 22.05 / 24.13 | **2.02 / 9.71 / 11.73** | **2.27×** | **2.06×** | 51.0 / 26.6 | 2070 → **656** (3.2×) |
| `gld760m-hd96-T4096` (`16/4, D=96`) | 4.00 / 35.84 / 39.84 | **3.79 / 21.20 / 24.99** | **1.69×** | **1.59×** | 54.4 / 24.3 | 1464 → **656** (2.2×) |
| `gld760m-hd64-T2048` (`24/4, D=64`) | 1.95 / 29.55 / 31.49 | **2.04 / 7.17 / 9.22** | **4.12×** | **3.42×** | 50.5 / 35.9 | 2608 → **658** (4.0×) |
| `gld760m-hd128-T2048` (`12/4, D=128`)* | 2.18 / 18.41 / 20.59 | **2.26 / 15.35 / 17.61** | **1.20×** | **1.17×** | 45.6 / 16.8 | 1856 → **689** (2.7×) |

*Under `@mx.compile` on `gld350m-T2048`, `mlx_sdpa` runs `1.38 / 19.08 / 20.47 ms` vs `nax` `1.43 / 4.31 / 5.75 ms` (**4.43× bwd / 3.56× total**, `39.9 TF*` bwd = 71% of peak BF16).*

### 2. Canonical LLM Suite (`results/bench_ab_llm.json`, Peak BF16 = 55.4 TF)

| Workload | `mlx_sdpa` Fwd / Bwd / Tot (ms) | **`nax` Fwd / Bwd / Tot (ms)** | Bwd Speedup | Tot Speedup | `nax` Fwd / Bwd* TF | Mem: `mlx_sdpa` → `nax` (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `mha-16h-T2048` (`16/16, D=64`) | 0.84 / 10.09 / 10.93 | **0.89 / 2.39 / 3.28** | **4.22×** | **3.33×** | 38.8 / 35.9 | 1033 → **320** (3.2×) |
| `mqa-16h-T2048` (`16/1, D=64`) | 0.80 / 9.31 / 10.11 | **0.85 / 2.84 / 3.69** | **3.28×** | **2.74×** | 40.5 / 30.3 | 828 → **194** (4.3×) |
| `llama3-8b-T1024` (`32/8, D=128`)* | 0.94 / 8.26 / 9.20 | **1.03 / 5.77 / 6.81** | **1.43×** | **1.35×** | 33.2 / 14.9 | 1830 → **437** (4.2×) |
| `llama3-8b-T2048` (`32/8, D=128`)* | 1.54 / 11.93 / 13.47 | **1.67 / 10.50 / 12.17** | **1.14×** | **1.11×** | 41.1 / 16.4 | 1201 → **437** (2.7×) |
| `llama3-8b-T4096` (`32/8, D=128`)* | 2.81 / 19.12 / 21.93 | 3.01 / 20.90 / 23.92 | 0.91× | 0.92× | 45.6 / 16.4 | 886 → **437** (2.0×) |
| `gemma2-hd256-T2048` (`16/8, D=256`)* | 1.24 / 4.22 / 5.46 | 3.63 / 16.18 / 19.81 | 0.26× | 0.28× | 9.5 / 5.3 | 520 → **252** (2.1×) |

*\*Because `D >= 128` approaches Apple GPU's 128-register occupancy cliff in `dk`/`dq` (leaving dense `D=128` at `0.91×–1.43×` vs `mlx_sdpa`'s GEMM backward), `backend="auto"` dispatches **dense** attention to `nax` for `D <= 96` (where NAX wins by `1.6×–4.6×` across every shape), while routing **all varlen** shapes `D <= 256` to `nax` to preserve $O(T)$ memory and skip cross-document tiles. Explicit `backend="nax"` remains available for dense `D=128/192/256` when 2×–4× lower peak memory is desired.*

### 3. Packed Variable-Length (`cu_seqlens`) Suite (`results/bench_ab_varlen.json`, Peak BF16 = 56.4 TF)

| Workload | `varlen_block` Fwd / Bwd / Tot (ms) | **`nax` Fwd / Bwd / Tot (ms)** | Bwd Speedup | Tot Speedup | `nax` Fwd / Bwd* TF | Mem: `varlen_block` → `nax` (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `varlen-125m-exp256-T2048` | 2.14 / 4.01 / 6.15 | **0.30 / 0.31 / 0.61** | **12.9×** | **10.1×** | 5.8 / 14.2 | 376 → **43.2** (8.7×) |
| `varlen-125m-exp512-T2048` | 2.10 / 4.06 / 6.15 | **0.30 / 0.47 / 0.77** | **8.64×** | **7.99×** | 11.1 / 18.1 | 376 → **43.2** (8.7×) |
| `varlen-125m-exp1100-T2048` | 2.06 / 4.07 / 6.13 | **0.37 / 0.69 / 1.06** | **5.90×** | **5.78×** | 17.6 / 23.3 | 376 → **43.2** (8.7×) |
| `varlen-125m-skewed-T2048` | 2.11 / 4.04 / 6.14 | **0.27 / 0.36 / 0.63** | **11.2×** | **9.75×** | 6.3 / 12.0 | 376 → **43.2** (8.7×) |
| `varlen-350m-exp1100-T2048` | 2.37 / 5.25 / 7.62 | **0.43 / 0.85 / 1.28** | **6.18×** | **5.95×** | 20.1 / 25.2 | 482 → **54.8** (8.8×) |
| `varlen-350m-exp1100-T4096` | 6.53 / 23.81 / 30.33 | **0.69 / 2.31 / 3.00** | **10.3×** | **10.1×** | 26.9 / 20.2 | 1795 → **109.6** (16.4×) |
| `varlen-760m-hd96-T2048` | 2.53 / 5.52 / 8.05 | **0.56 / 1.69 / 2.26** | **3.27×** | **3.56×** | 22.8 / 19.0 | 516 → **82.1** (6.3×) |

### 4. Empirical $O(T)$ Memory Scaling (`backend="auto"` → NAX)

| Mode | `T = 256` | `T = 512` | `T = 1024` | `T = 2048` | `T = 4096` | Empirical $\alpha$ ($\Delta\text{Mem} \propto T^\alpha$) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (`H=12/4, D=64`, extra bwd MB) | `3.47` | `6.91` | `13.83` | `27.66` | `55.31` | **`1.00`** ($O(T)$) |
| Packed Varlen (`H=12/4, D=64`, extra bwd MB) | `1.73` | `3.47` | `6.92` | `13.83` | `27.66` | **`1.00`** ($O(T)$) |

### 5. Architectural Tuning Insights Discovered on Apple M5 Max
1. **64-bit `vec<T, 4>` vector loads/stores** (`NAXFrag::load4`) cut load-issue pressure by 4× and lifted `dkdv` (`D=64`) to **~36–39 TF*** on backward.
2. **Full unrolling (`MFA_UNROLL`) on loops indexing thread arrays (`O_acc`, `dQ_acc`, `dK_acc`, `dV_acc`, `Q_reg`, `K_reg`)** is mandatory in Metal Shading Language: partial unrolling (`unroll_count(2/4)`) forces dynamic indexing for `ND > 4` (`D >= 96`), silently spilling accumulator tiles to thread-local device memory and cutting `D=96/128` throughput by > 2×.
3. **Splitting `dK/dV` into `fa2_nax_bwd_dv` + `fa2_nax_bwd_dk` for `D >= 96`** halves live `fp32` accumulator registers from 96–128 regs down to 48–64 regs, eliminating the M5 GPU register-spill cliff.
4. **Early `S → P` packing** before the `dP` matmul frees 16 `fp32` registers during the second matmul phase in `dk` and `dq`.
5. **Metal `constant` address-space promotion** on tiny `< 4 KB` buffers (`T=1`) requires templated `PtrT` / `auto` pointers rather than hardcoding `const device T*`.
