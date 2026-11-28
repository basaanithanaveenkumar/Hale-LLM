"""NVIDIA Transformer Engine FP8 / FP4 recipes. Imports its recipe modules here.

    te_fp8     FP8, ``scaling: current | delayed | block``    SM89+ (block: SM90+)
    te_mxfp8   MXFP8 block scaling                             SM100
    te_nvfp4   NVFP4 block scaling (experimental FP4)          SM100+

TE itself is imported lazily, so this package imports on machines without CUDA.
See docs/low_precision_te.md.
"""

from hale_llm.quantization.transformer_engine.te_fp8 import TeFp8
from hale_llm.quantization.transformer_engine.te_mxfp8 import TeMxfp8
from hale_llm.quantization.transformer_engine.te_nvfp4 import TeNvfp4
from hale_llm.quantization.transformer_engine.transformer_engine_api import TransformerEngineApi
from hale_llm.quantization.transformer_engine.transformer_engine_converter import (
    TransformerEngineConverter,
)

__all__ = ["TeFp8", "TeMxfp8", "TeNvfp4", "TransformerEngineApi", "TransformerEngineConverter"]
