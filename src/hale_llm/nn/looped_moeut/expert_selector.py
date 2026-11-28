"""The expert-selection matrix ``W_S`` shared by sigma-MoE and SwitchHead."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ExpertSelector(nn.Module):
    """``x -> x W_S^T``: one raw selection score per expert (the caller applies the sigmoid and the top-k).

    The matrix is a parameter called ``expert_selection``, a name the optimizer's parameter grouping knows
    (``hale_llm.optim.parameter_groups``): like the DeepSeek routers it is trained by AdamW, not Muon, and gets no
    weight decay. (Not in the paper/code, which train every parameter with AdamW and weight decay 0.01; chosen here so
    that Muon does not orthogonalise a routing matrix, the same rule as for the other routers of this repo.)
    """

    def __init__(self, d_model: int, n_scores: int) -> None:
        super().__init__()
        self.expert_selection = nn.Parameter(torch.empty(n_scores, d_model))  # [n_scores, d]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """``[..., d]`` -> ``[..., n_scores]`` raw scores (logits of the sigmoid)."""
        return F.linear(inputs, self.expert_selection)  # [..., n_scores]
