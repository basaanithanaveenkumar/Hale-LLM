"""``te_nvfp4``: NVFP4 (E2M1 values, FP8 scale per 16 values), experimental FP4 training."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from loguru import logger

from hale_llm.quantization.registry import register_low_precision
from hale_llm.quantization.transformer_engine.capability_check import CapabilityCheck
from hale_llm.quantization.transformer_engine.transformer_engine_api import TransformerEngineApi
from hale_llm.quantization.transformer_engine.transformer_engine_converter import (
    TransformerEngineConverter,
)


@register_low_precision("te_nvfp4")
class TeNvfp4(TransformerEngineConverter):
    """``NVFP4BlockScaling`` with TE's defaults (random Hadamard transform, stochastic rounding, 2D weights).

    Experimental: 4-bit training is new in TE and loss curves should be compared with a
    bf16 run before trusting it.
    """

    # 32 is our conservative pick (NVFP4 blocks are 16 wide, 2D weight blocks 16x16).
    alignment = 32

    def __init__(
        self, skip_modules: list[str] | None = None, api: TransformerEngineApi | None = None
    ) -> None:
        super().__init__(skip_modules, api)
        logger.warning("te_nvfp4 is experimental: compare the loss with a bf16 run")

    def capability(self) -> CapabilityCheck:
        """Blackwell tensor cores (SM100+)."""
        return CapabilityCheck("is_nvfp4_available", "te_nvfp4", "SM100+ (Blackwell)")

    def build_recipe(self, recipes: ModuleType) -> Any:
        """TE's NVFP4 recipe; its knobs come from NVTE_NVFP4_* environment variables."""
        return recipes.NVFP4BlockScaling()
