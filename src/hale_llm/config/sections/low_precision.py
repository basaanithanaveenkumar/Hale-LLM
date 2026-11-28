from typing import Any

from hale_llm.config.sections.common import StrictModel


class LowPrecisionConfig(StrictModel):
    """FP8 / FP4 training in the lean trainer (``train.lean.low_precision``).

    The recipe swaps ``nn.Linear`` layers for low-precision ones; the rest of the model
    still runs under ``train.lean.precision`` (use bf16). See docs/low_precision.md.
    """

    # A registered recipe, e.g. torchao_fp8 | torchao_mxfp8 | torchao_nvfp4 | te_fp8.
    recipe: str = "none"
    # Module-name substrings left in high precision; the output head is the usual one.
    skip_modules: list[str] = ["lm_head"]
    options: dict[str, Any] = {}  # extra keyword arguments for the recipe's converter
