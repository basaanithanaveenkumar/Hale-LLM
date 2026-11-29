"""FP8 and FP4 training for the lean trainer (``train.lean.precision: fp8 | fp4``), on NVIDIA
Transformer Engine.

Extension point: a new format is a :class:`LowPrecisionRecipe` subclass in its own file, decorated
with ``@register_low_precision_recipe("<yaml name>")`` and imported below. See
docs/low_precision.md.
"""

# Importing a recipe module registers it.
from hale_llm.training.low_precision.current_scaling_recipe import CurrentScalingRecipe
from hale_llm.training.low_precision.delayed_scaling_recipe import DelayedScalingRecipe
from hale_llm.training.low_precision.fp8_precision import Fp8Precision
from hale_llm.training.low_precision.linear_conversion_report import LinearConversionReport
from hale_llm.training.low_precision.low_precision_backend import LowPrecisionBackend
from hale_llm.training.low_precision.low_precision_linear_converter import (
    LowPrecisionLinearConverter,
)
from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.mxfp8_block_scaling_recipe import MXFP8BlockScalingRecipe
from hale_llm.training.low_precision.nvfp4_block_scaling_recipe import NVFP4BlockScalingRecipe
from hale_llm.training.low_precision.registry import (
    LOW_PRECISION_RECIPES,
    get_low_precision_recipe,
    register_low_precision_recipe,
)
from hale_llm.training.low_precision.repeated_call_guard import RepeatedCallGuard
from hale_llm.training.low_precision.row_padded_linear import RowPaddedLinear, with_row_padding
from hale_llm.training.low_precision.transformer_engine_backend import TransformerEngineBackend

__all__ = [
    "LOW_PRECISION_RECIPES",
    "CurrentScalingRecipe",
    "DelayedScalingRecipe",
    "Fp8Precision",
    "LinearConversionReport",
    "LowPrecisionBackend",
    "LowPrecisionLinearConverter",
    "LowPrecisionRecipe",
    "MXFP8BlockScalingRecipe",
    "NVFP4BlockScalingRecipe",
    "RepeatedCallGuard",
    "RowPaddedLinear",
    "TransformerEngineBackend",
    "get_low_precision_recipe",
    "register_low_precision_recipe",
    "with_row_padding",
]
