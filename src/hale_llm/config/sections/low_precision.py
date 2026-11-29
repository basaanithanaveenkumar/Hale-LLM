from typing import Literal

from pydantic import Field

from hale_llm.config.sections.common import StrictModel


class LowPrecisionConfig(StrictModel):
    """FP8 / FP4 settings of the lean trainer, read only when ``train.lean.precision`` is ``fp8``
    or ``fp4``.

    The recipe names come from the low-precision recipe registry
    (``hale_llm.training.low_precision``); see docs/low_precision.md.
    """

    # fp8 recipes:
    #   delayed = DelayedScaling (scale from the amax history of earlier steps, the nanogpt-fp8
    #             reference)
    #   current = Float8CurrentScaling (scale from this tensor's own amax; safe when a module runs
    #             several times per step)
    #   mxfp8   = MXFP8BlockScaling (one scale per 32 values; compute capability 10.x)
    # fp4 recipes:
    #   nvfp4   = NVFP4BlockScaling (E2M1 values, an E4M3 scale per 16 values; compute capability
    #             >= 10.0)
    # null = the precision's default: delayed for fp8, nvfp4 for fp4. A recipe of the other family
    # is an error.
    recipe: str | None = None
    amax_history_len: int = Field(
        default=1024, ge=1
    )  # delayed only: steps of amax history (TE default 1024)
    amax_compute_algo: Literal["max", "most_recent"] = (
        "max"  # delayed only: how the history becomes one amax
    )
    # fnmatch patterns on full module names (e.g. "layers.0.ffn.router.gate"); a matching nn.Linear
    # stays in high precision. The defaults keep the output head and the MoE router (gate and
    # noise_gate) out of FP8, as DeepSeek-V3 does. "*router.*" targets the router only, not the
    # swiglu FFN's own `ffn.gate` projection.
    exclude: list[str] = ["*lm_head", "*router.*"]
    # nvfp4 only. null = automatic: on, except on compute capability 12.x (RTX 50 / RTX Pro 6000 /
    # DGX Spark), where TE 2.9 lacked them and the nanogpt-fp8 reference turns them off.
    disable_rht: bool | None = None  # random Hadamard transform on the wgrad GEMM inputs
    disable_stochastic_rounding: bool | None = None  # stochastic rounding of the gradients
    disable_2d_quantization: bool = False  # True: 1x16 weight scales instead of 16x16 blocks
