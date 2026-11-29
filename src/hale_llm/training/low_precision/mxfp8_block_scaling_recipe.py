"""MXFP8: E4M3 values, one power-of-two scale per 32 elements (TE ``MXFP8BlockScaling``)."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.registry import register_low_precision_recipe


@register_low_precision_recipe("mxfp8")
class MXFP8BlockScalingRecipe(LowPrecisionRecipe):
    """Microscaling FP8 (Blackwell, compute capability 10.x).

    The block size is 32, and TE requires both the flattened rows and the last dimension of a
    quantized tensor to be multiples of 32, so rows are padded to 32 and only linears with
    32-divisible sizes are converted. Scales are computed per block of the current tensor, so
    repeated calls are safe.

    TE's own check (``check_mxfp8_support``) refuses compute capability 12.0 and newer (RTX 50,
    RTX Pro 6000, DGX Spark): "MXFP8 (for all gemm layouts) is not supported on 12.0+
    architectures yet". :meth:`check_supported` repeats that rule so the run fails before training
    instead of at the first forward pass.
    """

    te_class_name = "MXFP8BlockScaling"
    min_compute_capability = (10, 0)
    row_multiple = 32
    feature_multiple = 32
    allows_repeated_calls = True

    def check_supported(
        self, recipe_module: ModuleType, compute_capability: tuple[int, int]
    ) -> None:
        """The base checks, then TE's "not on 12.0+" rule."""
        super().check_supported(recipe_module, compute_capability)
        if tuple(compute_capability) >= (12, 0):
            have = ".".join(map(str, compute_capability))
            raise ValueError(
                f"low_precision.recipe='mxfp8' does not run on compute capability {have}: "
                "Transformer Engine supports MXFP8 on 10.x only (not on 12.0+); use recipe: "
                "current or delayed"
            )

    def build(self, recipe_module: ModuleType, settings, compute_capability=None) -> Any:
        return recipe_module.MXFP8BlockScaling(fp8_format=recipe_module.Format.E4M3)
