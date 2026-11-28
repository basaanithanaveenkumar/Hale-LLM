"""The dense feed-forward of the ``ffn_type: mlp`` MoEUT model, behind the same interface as sigma-MoE."""

from __future__ import annotations

import math

import torch
from torch import nn

from hale_llm.nn.blocks.feed_forward import FeedForward


class DenseFeedForward(nn.Module):
    """The repo's :class:`FeedForward` (``Linear -> activation -> Linear``) with sigma-MoE's call signature.

    Not in the paper/code: MoEUT is always a mixture of experts, and the paper's dense baselines are ordinary pre-LN
    transformers. This exists so ``ffn_type: mlp`` gives a dense *grouped* universal transformer with the same
    peri-layernorm placement: the feed-forward reads the raw residual and, having no expert selection, uses no norm.

    ``needs_selection_input`` tells :class:`MoEUTLayer` not to build the selection norm.
    """

    needs_selection_input = False

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, activation: str = "gelu") -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.mlp = FeedForward(d_model, d_ff, dropout, activation)

    @torch.no_grad()
    def reset_parameters(self, std_scale: float) -> None:
        """Mirror the sigma-MoE init (not in the paper/code): ``W1 ~ N(0, s^2 / d)``, ``W2 ~ N(0, s^2 / d_ff)``."""
        for layer in (self.mlp.up, self.mlp.gate):
            if layer is not None:
                nn.init.normal_(layer.weight, 0.0, std_scale / math.sqrt(self.d_model))
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.mlp.down.weight, 0.0, std_scale / math.sqrt(self.d_ff))
        nn.init.zeros_(self.mlp.down.bias)

    def forward(self, inputs: torch.Tensor, selection_input: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        """``[B, S, d]`` -> ``([B, S, d], None)``; ``selection_input`` is ignored (there is nothing to select)."""
        return self.mlp(inputs), None  # [B, S, d]
