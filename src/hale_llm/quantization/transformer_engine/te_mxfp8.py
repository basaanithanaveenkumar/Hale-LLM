"""``te_mxfp8``: MXFP8, FP8 values with one E8M0 scale per block of 32 (Blackwell)."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from hale_llm.quantization.registry import register_low_precision
from hale_llm.quantization.transformer_engine.capability_check import CapabilityCheck
from hale_llm.quantization.transformer_engine.transformer_engine_converter import (
    TransformerEngineConverter,
)


@register_low_precision("te_mxfp8")
class TeMxfp8(TransformerEngineConverter):
    """``MXFP8BlockScaling``: the OCP microscaling format in Blackwell's tensor cores."""

    alignment = 32  # one scale per 32 consecutive values

    def capability(self) -> CapabilityCheck:
        """Data-centre Blackwell (SM100); TE does not support SM120 for MXFP8 yet."""
        return CapabilityCheck("is_mxfp8_available", "te_mxfp8", "SM100 (B200 / GB200)")

    def build_recipe(self, recipes: ModuleType) -> Any:
        """TE's defaults: E4M3 everywhere, block size 32."""
        return recipes.MXFP8BlockScaling()
