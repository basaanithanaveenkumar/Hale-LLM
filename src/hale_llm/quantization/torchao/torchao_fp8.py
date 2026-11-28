"""Recipe ``torchao_fp8``: torchao.float8 training (tensorwise or rowwise scaling)."""

from __future__ import annotations

import dataclasses

from loguru import logger
from torch import nn

from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.registry import register_low_precision
from hale_llm.quantization.torchao.linear_selector import LinearSelector
from hale_llm.quantization.torchao.torchao_requirements import TorchaoRequirements

#: torch._scaled_mm needs both matrix dimensions to be multiples of 16.
FP8_DIVISOR = 16
#: FP8 tensor cores: Ada (8.9) and Hopper (9.0) or newer.
FP8_MIN_CAPABILITY = (8, 9)
RECIPES = ("tensorwise", "rowwise")


@register_low_precision("torchao_fp8")
class TorchaoFloat8(LowPrecisionConverter):
    """Swap linears for torchao's ``Float8Linear`` (TorchTitan's ``float8`` converter).

    Each matmul casts its input, weight and output gradient to float8 (e4m3 forward, e5m2
    backward) with a scale per tensor (``tensorwise``, fastest) or per row (``rowwise``,
    more accurate), and accumulates in high precision. The weight stays an fp32 parameter.

    Options (``train.lean.low_precision.options``):
        recipe: ``tensorwise`` (default) or ``rowwise``.
        emulate: run the float8 maths with ordinary matmuls on any device. Only for testing:
            it is slower than bf16 and skips the GPU check.
    """

    def __init__(
        self,
        skip_modules: list[str] | None = None,
        recipe: str = "tensorwise",
        emulate: bool = False,
    ) -> None:
        if recipe not in RECIPES:
            raise ValueError(f"torchao_fp8 option recipe must be one of {RECIPES}, got {recipe!r}")
        self.skip_modules = list(skip_modules or [])
        self.recipe = recipe
        self.emulate = emulate

    def check_supported(self, device: str) -> None:
        """Need torchao.float8 and, unless emulating, an SM89+ GPU."""
        TorchaoRequirements.import_module("torchao.float8", self.name)
        if self.emulate:
            logger.warning(
                "torchao_fp8: emulate=true, float8 is simulated (testing only, slower than bf16)"
            )
            return
        TorchaoRequirements.require_cuda_capability(
            device,
            FP8_MIN_CAPABILITY,
            self.name,
            "Ada / Hopper / Blackwell: L4, L40S, RTX 4090, H100, B200",
        )

    def convert(self, model: nn.Module) -> nn.Module:
        """Swap the eligible linears for ``Float8Linear`` in place (same parameters, same keys)."""
        # Step 1: which linears qualify (not skipped, both dimensions multiples of 16).
        eligible = LinearSelector(self.skip_modules, FP8_DIVISOR, self.name).select(model)
        # Step 2: torchao's public entry point does the swap; our filter decides by identity,
        #         so a block shared by a looped backbone is converted on every path.
        float8 = TorchaoRequirements.import_module("torchao.float8", self.name)
        config = dataclasses.replace(
            float8.Float8LinearConfig.from_recipe_name(self.recipe), emulate=self.emulate
        )
        logger.info("torchao_fp8: recipe={} emulate={}", self.recipe, self.emulate)
        return float8.convert_to_float8_training(
            model,
            module_filter_fn=lambda module, _fqn: id(module) in eligible,
            config=config,
        )
