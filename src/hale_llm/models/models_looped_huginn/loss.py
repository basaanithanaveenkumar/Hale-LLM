"""Huginn's training loss: next-token cross-entropy, plus the MoE balancing loss collected over every gradient loop."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_huginn.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def huginn_loss(model, batch: dict) -> torch.Tensor:
    """``CE(next token) + moe_aux_loss_coef * backbone.moe_balance_loss`` (the second term only for MoE, in training).

    The paper's objective is the plain next-token loss at a sampled depth (Sec. 3.3). The shared autoregressive loss
    cannot be reused for the MoE trunk: it reads each MoE layer's ``aux_loss``, which holds only the LAST loop's
    routing. :class:`HuginnBackbone` sums the balancing loss after every gradient loop instead.
    """
    logits = model(batch)  # [B, S, V]
    loss = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )
    if model.training and getattr(model, "uses_moe", False):
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.backbone.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(huginn_loss)
