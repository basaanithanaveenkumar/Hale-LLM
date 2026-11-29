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
    # auto = bf16 on CUDA GPUs that support it, else fp32. fp8 = bf16 autocast plus Transformer
    # Engine FP8 linears (CUDA compute capability >= 8.9); fp4 = the same with NVFP4 linears
    # (compute capability >= 10.0). Both are configured by `low_precision` below.
    precision: Literal["auto", "fp32", "bf16", "fp16", "fp8", "fp4"] = "auto"
    low_precision: LowPrecisionConfig = Field(default_factory=LowPrecisionConfig)
    compile: bool = False  # wrap the model in torch.compile
