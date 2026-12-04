# mlx-photon

Fused **Metal 4 NAX FlashAttention-2 forward + backward** and **packed variable-length (`cu_seqlens` / doc-mask)** attention kernels for Apple Silicon (**MLX**), built as a standalone, upstreamable package with a rigorous ground-truth verification and benchmarking harness.

## Why This Exists

In MLX `0.32.5` on Apple M5 Max (`applegpu_g17s`, Metal 4):
- **Forward causal SDPA** already uses a single-kernel Metal 4 NAX FlashAttention implementation (`steel_attention_nax.h`).
- **Backward SDPA (`SDPA::vjp`)** has **no fused kernel**: MLX runs a host-looped block-tiled GEMM decomposition (`sdpa_vjp_odo_`, `sdpa_vjp_ds_`, `sdpa_vjp_reduce_*`) that materializes tiled `S` (`fp32`), `P`, `dP`, and `dS` through unified memory between GEMM dispatches, running at **~6–11 TFLOP/s** at `D=64` (~13× slower than forward) and consuming 3×–7× peak workspace memory.
- **Packed varlen / document-mask SDPA backward** requires an $O(T^2)$ boolean mask in MLX's unfused path, wasting compute on cross-document pairs and scaling memory quadratically.

`mlx-photon` implements fused **Metal 4 NAX (`mpp::tensor_ops::matmul2d`) FlashAttention-2** kernels (`mlx_photon/metal/nax_fa2_kernels.metal`):
- **`fa2_nax_fwd`**: Online-softmax FlashAttention-2 forward returning `(O, LSE2)` with 64-bit `vec<T, 4>` loads/stores (~50–54 TFLOP/s on M5 Max).
- **`fa2_nax_bwd_pre`**: 1-pass row dot-product $D_i = \sum_d O_{id}\,dO_{id}$.
- **`fa2_nax_bwd_dkdv`** (`D <= 64`) & register-light split **`fa2_nax_bwd_dv` + `fa2_nax_bwd_dk`** (`D >= 96`): Atomic-free `dK`/`dV` kernels with fused `fp32` GQA query-head reduction.
- **`fa2_nax_bwd_dq`**: Atomic-free `dQ` kernel with early `S → P` packing.
- **Unified Dense + Packed Varlen**: A tiny host-built `int32[num_tiles, 5]` tile table lets the exact same kernels execute packed variable-length (`cu_seqlens`) and contiguous `doc_ids` attention with **zero $O(T^2)$ mask allocation** and exact **$\alpha = 1.00$ linear memory scaling**.

## Headline M5 Max Results (Idle GPU, Per-Iteration A-B-A-B, MLX `0.32.5`, `bfloat16`)

Measured on an idle Apple M5 Max (`applegpu_g17s`, 40-core GPU, macOS 27.2.1, BF16 GEMM peak `55–56.5 TF`, per-iteration A-B-A-B interleaving, IQRs `0.01–0.16 ms`):

| Workload | Baseline (`mlx_sdpa` / `varlen_block`) | **`mlx-photon` (`nax`)** | Bwd Speedup | Total Speedup | Peak Mem Reduction |
|---|---:|---:|---:|---:|---:|
| `gld125m-T1024` (`B=16, 12/4, D=64`) | 9.62 ms bwd / 2,208 MB | **2.09 ms bwd / 346 MB** | **4.60×** | **3.62×** | **6.4×** |
| `gld125m-T2048` (`B=8, 12/4, D=64`) | 14.53 ms bwd / 1,331 MB | **3.70 ms bwd / 346 MB** | **3.93×** | **3.24×** | **3.9×** |
| `gld125m-ret18-T2048` (`B=8, 10/2, D=64`) | 12.13 ms bwd / 1,155 MB | **2.97 ms bwd / 316 MB** | **4.08×** | **3.28×** | **3.7×** |
| `gld350m-T2048` (`B=8, 16/4, D=64`) | 19.47 ms bwd / 1,738 MB | **4.89 ms bwd / 438 MB** | **3.98×** | **3.28×** | **4.0×** |
| `gld350m-T2048` (`@mx.compile`) | 19.08 ms bwd | **4.31 ms bwd** | **4.43×** | **3.56×** | — |
| `gld350m-T4096` (`B=4, 16/4, D=64`) | 31.64 ms bwd / 1,156 MB | **8.88 ms bwd / 438 MB** | **3.56×** | **2.97×** | **2.6×** |
| `gld760m-hd64-T2048` (`B=8, 24/4, D=64`) | 29.55 ms bwd / 2,608 MB | **7.17 ms bwd / 658 MB** | **4.12×** | **3.42×** | **4.0×** |
| `gld760m-hd96-T2048` (`B=8, 16/4, D=96`) | 22.05 ms bwd / 2,070 MB | **9.71 ms bwd / 656 MB** | **2.27×** | **2.06×** | **3.2×** |
| `mha-16h-T2048` (`B=4, 16/16, D=64`) | 10.09 ms bwd / 1,033 MB | **2.39 ms bwd / 320 MB** | **4.22×** | **3.33×** | **3.2×** |
| `varlen-125m-exp512-T2048` (`packed`) | 4.06 ms bwd / 376 MB | **0.47 ms bwd / 43 MB** | **8.64×** | **7.99×** | **8.7×** |
| `varlen-350m-exp1100-T2048` (`packed`) | 5.25 ms bwd / 482 MB | **0.85 ms bwd / 55 MB** | **6.18×** | **5.95×** | **8.8×** |
| `varlen-350m-exp1100-T4096` (`packed`) | 23.81 ms bwd / 1,795 MB | **2.31 ms bwd / 110 MB** | **10.3×** | **10.1×** | **16.4×** |

## Quick Start

```python
import mlx.core as mx
from mlx_photon import flash_attention, flash_attention_varlen, flash_attention_docmask

# Dense causal GQA attention (backend="auto" routes bf16/fp16 D<=96 on Metal 4 NAX GPU to nax)
out = flash_attention(q, k, v, causal=True)

# Packed variable-length document attention (zero O(T^2) mask, zero cross-document leakage)
out_v = flash_attention_varlen(q_pack, k_pack, v_pack, cu_seqlens_q, causal=True)

# Batched document-isolated attention (contiguous runs route directly to NAX varlen kernels)
out_d = flash_attention_docmask(q, k, v, doc_ids, causal=True)
```

## Verification & Benchmarks

```bash
# Full correctness + property verification suite & diagnostic error report (default path: backend="auto")
python3 -m tests.verify_report --seeds 5            # Metal 4 NAX GPU (15/15 pass in ~0.6s)
python3 -m tests.verify_report --cpu --seeds 3      # CPU fallback (15/15 pass in ~0.6s)

# Per-iteration A-B-A-B interleaved multi-workload benchmarks
python3 -m benchmarks.bench_attention --suite gld --compare mlx_sdpa nax
python3 -m benchmarks.bench_attention --suite llm --compare mlx_sdpa nax
python3 -m benchmarks.bench_attention --suite varlen --compare varlen_block nax

# Empirical O(T) vs O(T^2) memory scaling verification (dense and packed varlen)
python3 -m benchmarks.bench_memory_scaling --backend auto
python3 -m benchmarks.bench_memory_scaling --backend auto --varlen
```

See [VERIFICATION.md](VERIFICATION.md) and [BENCHMARKING.md](BENCHMARKING.md) for full methodology and recorded results.
