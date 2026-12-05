"""Hyperparameters of the hybrid variant: parallel MoE + looped branches on alternate middle layers."""

from typing import Literal

from pydantic import model_validator

from hale_llm.config.sections.common import StrictModel


class HybridConfig(StrictModel):
    """``model.hybrid`` in YAML (used by the ``autoregressive_hybrid`` variant only).

    Layers are numbered from 1. By default the first and last ``edge_layers`` are plain blocks and, in between,
    every odd-numbered layer is a parallel layer: an MoE block next to a looped block, fused into one stream.
    """

    # ----- which layers are parallel -----
    parallel_layers: list[int] | None = None  # explicit 1-based layer numbers; overrides edge_layers and parity
    edge_layers: int | None = None  # plain layers kept at each end; None = max(1, n_layers // 4)
    parity: Literal["odd", "even", "all"] = "odd"  # which middle layers are parallel

    # How the two branch updates are merged: a registered fusion (sum | gated | concat).
    fusion: str = "gated"

    # ----- MoE branch (None = the model.moe_* value) -----
    moe_num_experts: int | None = None
    moe_top_k: int | None = None
    moe_num_shared: int | None = None
    moe_hidden_dim: int | None = None
    moe_router: str | None = None

    # ----- looped branch -----
    loop_blocks: int = 1  # distinct blocks inside the loop
    loop_ffn_type: Literal["mlp", "moe"] = "mlp"
    loop_d_ff: int | None = None  # None = model.d_ff
    loop_mean_recurrence: int = 4  # mu_rec: mean loops in training, and the default at test time
    loop_mean_backprop: int | None = None  # mu_bwd: loops that get a gradient; None = ceil(mu_rec / 2)
    loop_sampling: Literal["poisson", "fixed"] = "poisson"
    loop_eval_recurrence: int | None = None  # loops at validation and generation; None = loop_mean_recurrence
    loop_decay_init: float = 0.5  # initial A_bar of the stable injection, in (0, 1)

    @model_validator(mode="after")
    def _check_values(self) -> "HybridConfig":
        positive = ("loop_blocks", "loop_mean_recurrence", "loop_mean_backprop", "loop_eval_recurrence",
                    "loop_d_ff", "moe_num_experts", "moe_top_k", "moe_hidden_dim")
        for name in positive:
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"hybrid.{name}={value} must be at least 1")
        for name in ("edge_layers", "moe_num_shared"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"hybrid.{name}={value} cannot be negative")
        if not 0.0 < self.loop_decay_init < 1.0:
            raise ValueError(f"hybrid.loop_decay_init={self.loop_decay_init} must be strictly between 0 and 1")
        return self
