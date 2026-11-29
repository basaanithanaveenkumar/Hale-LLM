"""NVFP4: E2M1 values, an E4M3 scale per 16 values and an fp32 scale per tensor
(TE ``NVFP4BlockScaling``)."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from loguru import logger

from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.registry import register_low_precision_recipe


@register_low_precision_recipe("nvfp4")
class NVFP4BlockScalingRecipe(LowPrecisionRecipe):
    """4-bit training with NVIDIA's NVFP4 recipe (``train.lean.precision: fp4``).

    Transformer Engine (>= 2.8, the first release with ``NVFP4BlockScaling``) quantizes the inputs,
    weights and output gradients of every converted linear to E2M1, with an E4M3 scale per 16
    values and an fp32 scale per tensor. Its default recipe adds three stabilisers, each of which
    can be switched off in ``train.lean.low_precision``:

    * 16x16 2D block scales for the weights (``disable_2d_quantization``),
    * a random Hadamard transform (16x16) on the inputs of the weight-gradient GEMM
      (``disable_rht``),
    * stochastic rounding of the gradients (``disable_stochastic_rounding``).

    Shape rules, as Transformer Engine and cuBLAS state them:

    * TE quantizes a tensor only if its last dimension and its flattened rows are multiples of 16
      (``NVFP4Quantizer.is_quantizable``);
    * cuBLAS needs every GEMM dimension that is read contiguously to span a multiple of 16 bytes,
      which is 32 FP4 values. The fprop GEMM reads ``in_features`` that way, dgrad reads
      ``out_features`` and wgrad reads the token rows, so the features must be multiples of 32;
    * TE pads grouped NVFP4 inputs to 128 rows (``get_align_size_for_quantization``), and its fast
      fused RHT and scale-swizzle kernels need rows that are multiples of 64 and 128. So the token
      rows are padded to 128: exact, and at most 127 zero rows per call.

    No state is kept between calls (each tensor gets its own scales), so a module may run many
    times in one forward pass (the looped trunk).

    Compute capability 12.x (RTX 50, RTX Pro 6000, DGX Spark): TE's ``check_nvfp4_support``
    accepts any GPU >= 10.0, but TE lists NVFP4 *training* as supported on 10.0 and 10.3 only, and
    TE 2.9 had neither the Hadamard transform nor stochastic rounding on 12.x. Like the
    nanogpt-fp8 reference (``NVFP4BlockScaling(disable_rht=is_rtx,
    disable_stochastic_rounding=is_rtx)``), both default to off on 12.x; newer TE releases (2.19
    software stochastic rounding, 2.21 an sm12x Hadamard path) let you turn them back on.
    """

    te_class_name = "NVFP4BlockScaling"
    family = "fp4"
    min_compute_capability = (10, 0)
    row_multiple = 128
    feature_multiple = 32
    allows_repeated_calls = True

    def check_supported(
        self, recipe_module: ModuleType, compute_capability: tuple[int, int]
    ) -> None:
        """The base checks (TE >= 2.8, GPU >= 10.0); a warning on the 12.x consumer GPUs."""
        super().check_supported(recipe_module, compute_capability)
        if self._is_sm12x(compute_capability):
            logger.warning(
                "low_precision.recipe=nvfp4 on compute capability {}: Transformer Engine lists "
                "NVFP4 training for 10.0 / 10.3 only; the Hadamard transform and stochastic "
                "rounding default to off here",
                ".".join(map(str, compute_capability)),
            )

    def build(
        self,
        recipe_module: ModuleType,
        settings,
        compute_capability: tuple[int, int] | None = None,
    ) -> Any:
        # Step 1: a setting left at None follows the GPU: off on 12.x (the reference), on elsewhere.
        sm12x = self._is_sm12x(compute_capability)
        disable_rht = sm12x if settings.disable_rht is None else settings.disable_rht
        disable_sr = (
            sm12x
            if settings.disable_stochastic_rounding is None
            else settings.disable_stochastic_rounding
        )
        # Step 2: TE's defaults otherwise (fp4_format=E2M1, fp8_format=E4M3 for the block scales).
        # Explicit arguments override TE's NVTE_NVFP4_DISABLE_* environment variables.
        logger.info(
            "nvfp4: random Hadamard transform {}, stochastic rounding {}, 2D weight scales {}",
            "off" if disable_rht else "on",
            "off" if disable_sr else "on",
            "off" if settings.disable_2d_quantization else "on",
        )
        return recipe_module.NVFP4BlockScaling(
            disable_rht=disable_rht,
            disable_stochastic_rounding=disable_sr,
            disable_2d_quantization=settings.disable_2d_quantization,
        )

    @staticmethod
    def _is_sm12x(compute_capability: tuple[int, int] | None) -> bool:
        """RTX 50 / RTX Pro 6000 (12.0) and DGX Spark (12.1)."""
        return compute_capability is not None and tuple(compute_capability)[0] == 12
