"""``te_fp8``: FP8 (E4M3 forward / E5M2 backward) with delayed, current or block scaling."""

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

# scaling option -> (recipe class, TE probe, hardware, as reported by TE's own checks)
_SCALINGS = {
    "delayed": ("DelayedScaling", "is_fp8_available", "SM89+ (Ada / Hopper / Blackwell)"),
    "current": ("Float8CurrentScaling", "is_fp8_available", "SM89+ (Ada / Hopper / Blackwell)"),
    "block": ("Float8BlockScaling", "is_fp8_block_scaling_available", "SM90+ and CUDA 12.9+"),
}


@register_low_precision("te_fp8")
class TeFp8(TransformerEngineConverter):
    """Per-tensor (delayed / current) or 1x128 / 128x128 block-scaled FP8 GEMMs.

    ``current`` is the default: it computes the scale from this step's tensor, so it needs
    no amax history (nothing lost when ``_extra_state`` is left out of checkpoints) and it
    works with ``torch.compile``, which TE rejects for ``delayed``.
    """

    def __init__(
        self,
        skip_modules: list[str] | None = None,
        scaling: str = "current",
        api: TransformerEngineApi | None = None,
    ) -> None:
        if scaling not in _SCALINGS:
            raise ValueError(f"te_fp8 scaling must be one of {sorted(_SCALINGS)}, got {scaling!r}")
        super().__init__(skip_modules, api)
        self.scaling = scaling
        if scaling == "delayed":
            logger.warning(
                "te_fp8 scaling=delayed: Transformer Engine does not support it under torch.compile"
            )

    def capability(self) -> CapabilityCheck:
        """FP8 per-tensor needs SM89+; block scaling needs SM90+ (TE's probe has the details)."""
        _, probe, requirement = _SCALINGS[self.scaling]
        return CapabilityCheck(probe, f"te_fp8 ({self.scaling} scaling)", requirement)

    def build_recipe(self, recipes: ModuleType) -> Any:
        """HYBRID format for per-tensor (E4M3 forward, E5M2 gradients); block scaling uses TE's E4M3 default."""
        recipe_class = getattr(recipes, _SCALINGS[self.scaling][0])
        if self.scaling == "block":
            return recipe_class()
        return recipe_class(fp8_format=recipes.Format.HYBRID)
