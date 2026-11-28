"""Next-token loss plus the MoE balancing loss collected over every loop of the shared blocks."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_relaxed.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def relaxed_loss(model, batch: dict) -> torch.Tensor:
    """``nll + moe_aux_loss_coef * moe_balance_loss`` while training (the balancing term only with ``ffn_type: moe``).

    The plain ``auxiliary_loss(model)`` would only see the routing of each block's LAST run (``DeepseekMoE`` overwrites
    ``aux_loss`` on every call). The backbone collects the term after every depth instead and averages it over the
    loops, so its scale matches a ``K``-layer MoE model (not in the paper, which has no MoE).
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
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(relaxed_loss)
