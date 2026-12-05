"""One layer with two branches side by side: a mixture-of-experts block and a looped block."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.blocks import TransformerBlock
from hale_llm.nn.hybrid.branch_fusion import BranchFusion
from hale_llm.nn.hybrid.looped_branch import LoopedBranch
from hale_llm.nn.moe import auxiliary_loss


class ParallelLayer(nn.Module):
    """``out = hidden + fusion(hidden, moe_block(hidden) - hidden, looped_branch(hidden))``.

    Both branches read the same input. Each contributes only its *update*, so the residual stream passes through
    the layer once, exactly as through a single transformer block.
    """

    def __init__(self, moe_block: TransformerBlock, looped_branch: LoopedBranch, fusion: BranchFusion) -> None:
        super().__init__()
        self.moe_block = moe_block
        self.looped_branch = looped_branch
        self.fusion = fusion

    @property
    def ffn(self) -> nn.Module:
        """The MoE branch's feed-forward, so code that reads ``layer.ffn`` (the dry run's count) works here too."""
        return self.moe_block.ffn

    def forward(
        self, hidden: torch.Tensor, mask_args: tuple, num_loops: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``hidden`` ``[B, S, D]``. Returns ``(output [B, S, D], balance_loss)``; the loss is ``None`` outside training."""
        # 1. MoE branch. The block returns hidden + update, so subtract the input to keep the update.
        moe_update = self.moe_block(hidden, *mask_args) - hidden  # [B, S, D]
        moe_balance = auxiliary_loss(self.moe_block) if self.training else None  # read before anything overwrites it

        # 2. Looped branch, on the same input.
        loop_update, loop_balance = self.looped_branch(hidden, mask_args, num_loops)  # [B, S, D]

        # 3. Fuse the two updates and add them to the stream.
        output = hidden + self.fusion(hidden, moe_update, loop_update)  # [B, S, D]
        if not self.training:
            return output, None
        return output, moe_balance if loop_balance is None else moe_balance + loop_balance
