"""Curated attention benchmark workloads across GLD-LLM, open-weight LLMs, varlen packing, and edges."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Workload:
    name: str
    suite: str
    B: int
    Hq: int
    Hkv: int
    Tq: int
    Tk: int
    D: int
    dtype: str = "bfloat16"
    causal: bool = True
    window_size: int = -1
    is_varlen: bool = False
    mean_doc_len: Optional[int] = None
    doc_pattern: Optional[str] = None  # "exp" | "skewed" | "uniform"


def generate_cu_seqlens(total_tokens: int, mean_doc_len: int, pattern: str = "exp", seed: int = 0) -> np.ndarray:
    """Generate realistic cumulative document offsets `[0, ..., total_tokens]` for varlen benchmarks."""
    rng = np.random.default_rng(seed)
    lens = []
    pos = 0
    if pattern == "skewed":
        # Alternating burst of short docs (64 tokens) and one long doc (mean_doc_len)
        toggle = 0
        while pos < total_tokens:
            n = mean_doc_len if (toggle % 9 == 8) else 64
            n = min(n, total_tokens - pos)
            lens.append(n)
            pos += n
            toggle += 1
    elif pattern == "uniform":
        while pos < total_tokens:
            n = min(mean_doc_len, total_tokens - pos)
            lens.append(n)
            pos += n
    else:
        # Exponential doc lengths matching real web/book corpus (e.g. GLD-LLM mean ~1,100)
        while pos < total_tokens:
            n = max(16, int(rng.exponential(mean_doc_len)))
            n = min(n, total_tokens - pos)
            lens.append(n)
            pos += n
    return np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)


def get_workloads(suite: str = "gld") -> List[Workload]:
    smoke = [
        Workload("smoke-gqa-64", "smoke", 2, 8, 2, 64, 64, 64, "bfloat16", True),
        Workload("smoke-gqa-128", "smoke", 1, 12, 4, 128, 128, 64, "bfloat16", True),
        Workload("smoke-varlen-128", "smoke", 1, 8, 2, 128, 128, 64, "bfloat16", True, is_varlen=True, mean_doc_len=32),
    ]

    gld = [
        # GLD-LLM 125m-wide (12Q/4KV, hd=64) across bucket lengths at 16,384 tokens/microbatch
        Workload("gld125m-T128", "gld", 128, 12, 4, 128, 128, 64),
        Workload("gld125m-T512", "gld", 32, 12, 4, 512, 512, 64),
        Workload("gld125m-T1024", "gld", 16, 12, 4, 1024, 1024, 64),
        Workload("gld125m-T1536", "gld", 10, 12, 4, 1536, 1536, 64),
        Workload("gld125m-T2048", "gld", 8, 12, 4, 2048, 2048, 64),
        Workload("gld125m-T4096", "gld", 4, 12, 4, 4096, 4096, 64),
        # GLD-LLM 125m-ret18 (10Q/5KV, hd=64)
        Workload("gld125m-ret18-T2048", "gld", 8, 10, 5, 2048, 2048, 64),
        # GLD-LLM 350m-wide (16Q/4KV, hd=64)
        Workload("gld350m-T512", "gld", 32, 16, 4, 512, 512, 64),
        Workload("gld350m-T1024", "gld", 16, 16, 4, 1024, 1024, 64),
        Workload("gld350m-T2048", "gld", 8, 16, 4, 2048, 2048, 64),
        Workload("gld350m-T4096", "gld", 4, 16, 4, 4096, 4096, 64),
        # GLD-LLM 760m-wide (16Q/4KV, hd=96) + head_dim alignment comparison (hd=64 vs 96 vs 128)
        Workload("gld760m-hd96-T2048", "gld", 8, 16, 4, 2048, 2048, 96),
        Workload("gld760m-hd96-T4096", "gld", 4, 16, 4, 4096, 4096, 96),
        Workload("gld760m-hd64-T2048", "gld", 8, 24, 6, 2048, 2048, 64),
        Workload("gld760m-hd128-T2048", "gld", 8, 12, 4, 2048, 2048, 128),
    ]

    llm = [
        # Open-weight LLM reference shapes (Llama-3-8B, Qwen3-4B, Gemma-2, MHA, MQA)
        Workload("llama3-8b-T1024", "llm", 4, 32, 8, 1024, 1024, 128),
        Workload("llama3-8b-T2048", "llm", 2, 32, 8, 2048, 2048, 128),
        Workload("llama3-8b-T4096", "llm", 1, 32, 8, 4096, 4096, 128),
        Workload("gemma2-hd256-T1024", "llm", 2, 16, 8, 1024, 1024, 256),
        Workload("gemma2-hd256-T2048", "llm", 1, 16, 8, 2048, 2048, 256),
        Workload("mha-16h-T2048", "llm", 4, 16, 16, 2048, 2048, 64),
        Workload("mqa-16h-T2048", "llm", 4, 16, 1, 2048, 2048, 64),
    ]

    varlen = [
        # Packed variable-length document workloads (matching GLD-LLM corpus lengths & skewed packs)
        Workload("varlen-125m-exp256-T2048", "varlen", 1, 12, 4, 2048, 2048, 64, is_varlen=True, mean_doc_len=256, doc_pattern="exp"),
        Workload("varlen-125m-exp512-T2048", "varlen", 1, 12, 4, 2048, 2048, 64, is_varlen=True, mean_doc_len=512, doc_pattern="exp"),
        Workload("varlen-125m-exp1100-T2048", "varlen", 1, 12, 4, 2048, 2048, 64, is_varlen=True, mean_doc_len=1100, doc_pattern="exp"),
        Workload("varlen-125m-skewed-T2048", "varlen", 1, 12, 4, 2048, 2048, 64, is_varlen=True, mean_doc_len=1024, doc_pattern="skewed"),
        Workload("varlen-350m-exp1100-T2048", "varlen", 1, 16, 4, 2048, 2048, 64, is_varlen=True, mean_doc_len=1100, doc_pattern="exp"),
        Workload("varlen-350m-exp1100-T4096", "varlen", 1, 16, 4, 4096, 4096, 64, is_varlen=True, mean_doc_len=1100, doc_pattern="exp"),
        Workload("varlen-760m-hd96-T2048", "varlen", 1, 16, 4, 2048, 2048, 96, is_varlen=True, mean_doc_len=1100, doc_pattern="exp"),
    ]

    edge = [
        Workload("edge-unaligned-T384", "edge", 16, 12, 4, 384, 384, 64),
        Workload("edge-unaligned-T768", "edge", 16, 12, 4, 768, 768, 64),
        Workload("edge-unaligned-T2000", "edge", 4, 12, 4, 2000, 2000, 64),
        Workload("edge-noncausal-T1024", "edge", 8, 12, 4, 1024, 1024, 64, causal=False),
        Workload("edge-window512-T2048", "edge", 4, 12, 4, 2048, 2048, 64, causal=True, window_size=512),
        Workload("edge-fp16-T2048", "edge", 8, 12, 4, 2048, 2048, 64, dtype="float16"),
    ]

    suites = {"smoke": smoke, "gld": gld, "llm": llm, "varlen": varlen, "edge": edge}
    if suite == "all":
        return gld + llm + varlen + edge
    if suite not in suites:
        raise ValueError(f"Unknown suite '{suite}'; choose from {sorted(suites)} or 'all'")
    return suites[suite]


def dtype_from_str(name: str):
    import mlx.core as mx
    mapping = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
    return mapping[name]
