"""Recipe ``torchao_nvfp4`` (experimental): NVFP4 training (TorchTitan's NVFP4Linear) on torchao."""

from __future__ import annotations

from loguru import logger
from torch import nn

from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.registry import register_low_precision
from hale_llm.quantization.torchao.linear_selector import LinearSelector
from hale_llm.quantization.torchao.torchao_requirements import TorchaoRequirements

#: torchao's NVFP4 Triton kernels tile by 128, so both widths must be multiples of 128
#: (TorchTitan rejects any other linear; the format's own scale block is 16).
NVFP4_DIVISOR = 128
#: FP4 tensor cores exist only on Blackwell (SM100).
NVFP4_MIN_CAPABILITY = (10, 0)
NVFP4_MODULE = "torchao.prototype.moe_training.nvfp4_training.nvfp4_training"


@register_low_precision("torchao_nvfp4")
class TorchaoNVFP4(LowPrecisionConverter):
    """Swap linears for NVFP4 ones: 4-bit e2m1 values, an fp8 scale per 16, a tensor scale on top.

    Mirrors TorchTitan's ``NVFP4LinearTransform``: SM100 only, widths multiples of 128, the head
    left in bf16. TorchTitan also recommends keeping the last ~15% of blocks in bf16; add their
    names to ``skip_modules`` for that. torchao has no emulated NVFP4 training path, so this recipe
    runs only on a Blackwell GPU. Experimental: torchao marks it a prototype.
    """

    def __init__(self, skip_modules: list[str] | None = None) -> None:
        self.skip_modules = list(skip_modules or [])

    def check_supported(self, device: str) -> None:
        """Need torchao's NVFP4 training prototype and an SM100 GPU."""
        TorchaoRequirements.import_module(NVFP4_MODULE, self.name)
        TorchaoRequirements.require_cuda_capability(
            device, NVFP4_MIN_CAPABILITY, self.name, "Blackwell: B200, GB200, B300"
        )
        logger.warning(
            "torchao_nvfp4 is experimental (a torchao prototype); compare its loss to a bf16 run"
        )

    def convert(self, model: nn.Module) -> nn.Module:
        """Swap the eligible linears for NVFP4 ones in place (same parameters, same keys)."""
        # Step 1: which linears qualify (not skipped, both dimensions multiples of 128).
        eligible = LinearSelector(self.skip_modules, NVFP4_DIVISOR, self.name).select(model)
        # Step 2: torchao is imported only now, so this package imports without it.
        TorchaoRequirements.import_module(NVFP4_MODULE, self.name)
        from hale_llm.quantization.torchao.padded_nvfp4_linear import PaddedNVFP4Linear

        return LinearSelector.swap(model, eligible, PaddedNVFP4Linear.wrap)
