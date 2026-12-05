"""Fusion by plain addition."""

from __future__ import annotations

import torch

from hale_llm.nn.hybrid.branch_fusion import BranchFusion
from hale_llm.nn.hybrid.fusion_registry import register_fusion


@register_fusion("sum")
class SumFusion(BranchFusion):
    """``moe_update + loop_update``: no parameters, both branches always count in full."""

    def forward(self, hidden: torch.Tensor, moe_update: torch.Tensor, loop_update: torch.Tensor) -> torch.Tensor:
        return moe_update + loop_update  # [B, S, D]
