"""mlx-photon: Fused Metal 4 NAX FlashAttention-2 forward, backward, and varlen kernels for MLX."""

from .api import (
    build_docmask_tiles,
    build_varlen_tiles,
    flash_attention,
    flash_attention_docmask,
    flash_attention_varlen,
    flash_attention_varlen_tiles,
)
from .backends import (
    DispatchInfo,
    attention_flops,
    available_backends,
    count_active_pairs_dense,
    count_active_pairs_varlen,
)
from .hw import hardware_summary, has_metal4_nax
from .reference import (
    reference_attention_fp64,
    reference_attention_mlx_fp32,
    reference_attention_varlen_fp64,
    reference_attention_varlen_mlx_fp32,
)

__version__ = "0.2.0"
__all__ = [
    "DispatchInfo",
    "attention_flops",
    "available_backends",
    "build_docmask_tiles",
    "build_varlen_tiles",
    "count_active_pairs_dense",
    "count_active_pairs_varlen",
    "flash_attention",
    "flash_attention_docmask",
    "flash_attention_varlen",
    "flash_attention_varlen_tiles",
    "hardware_summary",
    "has_metal4_nax",
    "reference_attention_fp64",
    "reference_attention_mlx_fp32",
    "reference_attention_varlen_fp64",
    "reference_attention_varlen_mlx_fp32",
]
