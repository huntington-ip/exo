"""Bundled Apple Silicon Metal kernels for EXO's MLX inference engine."""

from .fp8_fast import (
    FastFP8Linear,
    bf16_head_logits,
    clamped_swiglu_fast,
    fake_quant_fp8_fast,
    hc_collapse_fast,
    hc_expand_fast,
)

__all__ = [
    "FastFP8Linear",
    "bf16_head_logits",
    "clamped_swiglu_fast",
    "fake_quant_fp8_fast",
    "hc_collapse_fast",
    "hc_expand_fast",
]
