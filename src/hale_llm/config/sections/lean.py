from typing import Literal

from pydantic import Field

from hale_llm.config.sections.common import StrictModel
from hale_llm.config.sections.low_precision import LowPrecisionConfig


class LeanConfig(StrictModel):
    """Settings of the lean single-file trainer (``train.trainer: lean``)."""

    accum_steps: int = 1  # micro-batches per optimizer step; effective batch = batch_size * this
    warmup_steps: int = 50  # lr ramps linearly from ~0 to its base value
    warmdown_frac: float = 0.2  # last fraction of steps in which lr decays linearly to 0
    eval_every: int = 250  # validation every N steps; 0 disables
    eval_batches: int = 20  # validation batches per evaluation
    save_every: int = 2000  # rolling resume checkpoint every N steps (resume.pt, overwritten); 0 disables
    keep_best: int = 5  # keep this many best checkpoints in <run>/checkpoints/best; 0 disables
    best_by: Literal["loss", "token_accuracy"] = "loss"  # validation score that ranks them
    precision: Literal["auto", "fp32", "bf16", "fp16"] = "auto"  # auto = bf16 on CUDA GPUs that support it, else fp32
    compile: bool = False  # wrap the model in torch.compile
    # FP8 / FP4 linear layers (docs/low_precision.md); the recipe "none" keeps them as they are.
    low_precision: LowPrecisionConfig = Field(default_factory=LowPrecisionConfig)
