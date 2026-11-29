"""Loss of the looped model: next-token loss plus the MoE load-balancing loss collected over the loops."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def looped_loss(model, batch: dict) -> torch.Tensor:
    """Same as the plain autoregressive loss, except where the balancing loss comes from.

    A looped MoE layer runs once per loop and every run overwrites its ``aux_loss``, so reading the layers after
    the forward pass would only see the last loop. The backbone averages them over the loops that get a gradient
    and leaves the result in ``moe_balance_loss``.
    """
    logits = model(batch)
    loss = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )
    if model.training and model.uses_moe:
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.backbone.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(looped_loss)
