"""The looped model's loss: next-token loss, plus the MoE balancing loss of EVERY loop that had a gradient.

The plain ``autoregressive_loss`` reads each MoE layer's current balancing loss, which a looped layer overwrites on every
loop, so it would only balance the routing of the last loop. :class:`LoopedBackbone` collects the loss after every
gradient loop instead (``backbone.moe_balance_loss``), and this loss uses that.
"""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def looped_loss(model, batch: dict) -> torch.Tensor:
    """Mean next-token loss, plus ``moe_aux_loss_coef`` times the looped balancing loss while training an MoE model."""
    # 1. Next-token loss over positions 0 .. S-2 (the last position has no target).
    logits = model(batch)  # [B, S, V]
    loss = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )  # []
    # 2. The balancing loss the forward pass just collected (prelude + mean over gradient loops + coda).
    if model.training and model.uses_moe:
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.backbone.moe_balance_loss  # []
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(looped_loss)
