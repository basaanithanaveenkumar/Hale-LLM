"""FP8 with current scaling: each tensor is scaled by its own amax (``Float8CurrentScaling``)."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.registry import register_low_precision_recipe


@register_low_precision_recipe("current")
class CurrentScalingRecipe(LowPrecisionRecipe):
    """Per-tensor FP8 whose scale is measured on the tensor being cast, in the HYBRID format.

    It costs one amax reduction per cast but keeps no history between calls, so a module may run any
    number of times in one forward pass (looped blocks, shared modules, loops under
    ``torch.no_grad``).
    """

    te_class_name = "Float8CurrentScaling"
    min_compute_capability = (8, 9)
    row_multiple = 16
    feature_multiple = 16
    allows_repeated_calls = True

    def build(self, recipe_module: ModuleType, settings, compute_capability=None) -> Any:
        return recipe_module.Float8CurrentScaling(fp8_format=recipe_module.Format.HYBRID)
