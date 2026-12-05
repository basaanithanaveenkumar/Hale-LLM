"""Fusion by a learned per-token, per-channel gate."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.hybrid.branch_fusion import BranchFusion
from hale_llm.nn.hybrid.fusion_registry import register_fusion


@register_fusion("gated")
class GatedFusion(BranchFusion):
    """``g * moe_update + (1 - g) * loop_update`` with ``g = sigmoid(W hidden + b)``.

    The gate reads the layer's input, so every token chooses how much it takes from each branch. It starts at
    zero weights, i.e. ``g = 0.5``: an even mix.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__(d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, hidden: torch.Tensor, moe_update: torch.Tensor, loop_update: torch.Tensor) -> torch.Tensor:
        share = torch.sigmoid(self.gate(hidden))  # g: [B, S, D], in (0, 1)
        return share * moe_update + (1.0 - share) * loop_update  # [B, S, D]
