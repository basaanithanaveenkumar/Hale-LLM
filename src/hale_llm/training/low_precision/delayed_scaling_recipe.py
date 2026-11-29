"""FP8 with delayed scaling: scales from the amax history of earlier steps (``DelayedScaling``)."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.registry import register_low_precision_recipe


@register_low_precision_recipe("delayed")
class DelayedScalingRecipe(LowPrecisionRecipe):
    """The recipe of the nanogpt-fp8 reference: ``DelayedScaling()`` with the HYBRID format.

    HYBRID = E4M3 (more mantissa) for weights and activations in the forward pass, E5M2 (more range)
    for the gradients in the backward pass. Each tensor's scale is computed from the largest
    absolute value (amax) seen over the last ``amax_history_len`` steps, so no extra reduction runs
    before a GEMM.

    Transformer Engine documents that with ``reduce_amax=True`` (the default) a module must not run
    more than once inside one autocast region: a second call overwrites the amax recorded by the
    first before it is reduced. ``allows_repeated_calls = False`` makes the trainer raise if that
    happens (the looped trunk does it on purpose; use ``current`` there).
    """

    te_class_name = "DelayedScaling"
    min_compute_capability = (8, 9)
    row_multiple = (
        16  # TE 2.x asserts rows % 8 and features % 16; 16 also meets the "both dims % 16" note
    )
    feature_multiple = 16
    allows_repeated_calls = False

    def build(self, recipe_module: ModuleType, settings, compute_capability=None) -> Any:
        return recipe_module.DelayedScaling(
            fp8_format=recipe_module.Format.HYBRID,
            amax_history_len=settings.amax_history_len,
            amax_compute_algo=settings.amax_compute_algo,
        )
