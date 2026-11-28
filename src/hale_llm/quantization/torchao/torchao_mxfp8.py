"""Recipe ``torchao_mxfp8``: MX block-scaled FP8 (TorchTitan's MXFP8Linear) on torchao kernels."""

from __future__ import annotations

from loguru import logger
from torch import nn

from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.registry import register_low_precision
from hale_llm.quantization.torchao.linear_selector import LinearSelector
from hale_llm.quantization.torchao.torchao_requirements import TorchaoRequirements

#: One e8m0 scale per 32 values, so both matrix dimensions must be multiples of 32.
MX_DIVISOR = 32
#: MX scaled matmuls exist only on Blackwell (SM100) tensor cores.
MX_MIN_CAPABILITY = (10, 0)
MX_MODULE = "torchao.prototype.moe_training.mxfp8_linear"


@register_low_precision("torchao_mxfp8")
class TorchaoMXFP8(LowPrecisionConverter):
    """Swap linears for an MXFP8 linear: every 32 values share a power-of-two scale.

    Mirrors TorchTitan's ``MXFP8LinearTransform``: all linears except ``skip_modules`` (the
    head) whose widths are multiples of 32, on SM100 only; activations, weights and gradients
    are quantized dynamically in each GEMM while the fp32 weight stays the parameter. Routed
    MoE experts work too: their varying token counts are padded to 32 rows.

    Options (``train.lean.low_precision.options``):
        emulate: use torchao's EMULATED kernels (dequantize, then an ordinary matmul) on any
            device. Only for testing: slower than bf16, and it skips the GPU check.
    """

    def __init__(self, skip_modules: list[str] | None = None, emulate: bool = False) -> None:
        self.skip_modules = list(skip_modules or [])
        self.emulate = emulate

    def check_supported(self, device: str) -> None:
        """Need torchao's MXFP8 linear and, unless emulating, an SM100 GPU."""
        TorchaoRequirements.import_module(MX_MODULE, self.name)
        if self.emulate:
            logger.warning(
                "torchao_mxfp8: emulate=true, MXFP8 is simulated (testing only, slower than bf16)"
            )
            return
        TorchaoRequirements.require_cuda_capability(
            device, MX_MIN_CAPABILITY, self.name, "Blackwell: B200, GB200, B300"
        )

    def convert(self, model: nn.Module) -> nn.Module:
        """Swap the eligible linears for MXFP8 ones in place (same parameters, same keys)."""
        # Step 1: which linears qualify (not skipped, both dimensions multiples of 32).
        eligible = LinearSelector(self.skip_modules, MX_DIVISOR, self.name).select(model)
        # Step 2: torchao is imported only now, so this package imports without it.
        TorchaoRequirements.import_module(MX_MODULE, self.name)
        from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

        from hale_llm.quantization.torchao.padded_mxfp8_linear import PaddedMXFP8Linear

        # Step 3: AUTO picks the SM100 kernels; EMULATED is torchao's hardware-agnostic path.
        preference = KernelPreference.EMULATED if self.emulate else KernelPreference.AUTO
        logger.info("torchao_mxfp8: kernel_preference={}", preference.value)
        return LinearSelector.swap(
            model, eligible, lambda linear: PaddedMXFP8Linear.from_linear(linear, preference)
        )
