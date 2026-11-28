"""TorchTitan-style FP8 / FP4 recipes on torchao kernels. Imports its recipe modules here.

    torchao_fp8    torchao.float8, tensorwise or rowwise scaling   (SM89+)
    torchao_mxfp8  MX block-scaled FP8                             (SM100)
    torchao_nvfp4  NVFP4, experimental                             (SM100)

torchao itself is imported lazily inside the converters, so this package imports without it.
See docs/low_precision_torchao.md.
"""

from hale_llm.quantization.torchao.torchao_fp8 import TorchaoFloat8
from hale_llm.quantization.torchao.torchao_mxfp8 import TorchaoMXFP8
from hale_llm.quantization.torchao.torchao_nvfp4 import TorchaoNVFP4

__all__ = ["TorchaoFloat8", "TorchaoMXFP8", "TorchaoNVFP4"]
