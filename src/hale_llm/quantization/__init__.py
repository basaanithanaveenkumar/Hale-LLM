"""FP8 / FP4 training: converters that swap linear layers for low-precision ones.

Each backend lives in its own subpackage and registers its recipes on import:

    torchao/             TorchTitan's recipes on torchao kernels (fp8, mxfp8, nvfp4)
    transformer_engine/  NVIDIA Transformer Engine recipes
"""

from hale_llm.quantization import torchao, transformer_engine  # noqa: F401  (register recipes)
from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.low_precision_unavailable_error import LowPrecisionUnavailableError
from hale_llm.quantization.no_low_precision import NoLowPrecision
from hale_llm.quantization.registry import (
    LOW_PRECISION_REGISTRY,
    build_low_precision,
    register_low_precision,
)

__all__ = [
    "LOW_PRECISION_REGISTRY",
    "LowPrecisionConverter",
    "LowPrecisionUnavailableError",
    "NoLowPrecision",
    "build_low_precision",
    "register_low_precision",
]
