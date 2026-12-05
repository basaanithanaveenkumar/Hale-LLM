"""Fusion by concatenation and a linear projection."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.hybrid.branch_fusion import BranchFusion
from hale_llm.nn.hybrid.fusion_registry import register_fusion


@register_fusion("concat")
class ConcatFusion(BranchFusion):
    """``W [moe_update ; loop_update]``: the most expressive fusion, ``2 d^2`` extra weights per parallel layer.

    ``W`` starts as ``[0.5 I, 0.5 I]``, i.e. the mean of the two branches.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            half = 0.5 * torch.eye(self.d_model, device=self.proj.weight.device)  # [D, D]
            self.proj.weight.copy_(torch.cat([half, half], dim=1))  # [D, 2D]

    def forward(self, hidden: torch.Tensor, moe_update: torch.Tensor, loop_update: torch.Tensor) -> torch.Tensor:
        both = torch.cat([moe_update, loop_update], dim=-1)  # [B, S, 2D]
        return self.proj(both)  # [B, S, D]
