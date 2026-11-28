"""STARS loss: ``(1 - lambda) * next_token + lambda * Jacobian penalty``, plus the MoE balancing loss."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_stars.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def stars_loss(model, batch: dict) -> torch.Tensor:
    """The training objective of the STARS model; the plain next-token loss in evaluation.

    ``(1 - lambda) * L_ntp + lambda * L_jac`` is the official code (``total_loss = (1-config.reg_weight)*loss +
    config.reg_weight * reg_loss``) and Eq. 4 of the paper; while the penalty is off (before ``stars_start_fraction``)
    the loss is ``L_ntp`` alone, as in the code. The MoE balancing term is added on top, unscaled by ``1 - lambda``
    (not in the paper/code, which use dense models; chosen here so ``moe_aux_loss_coef`` means the same as elsewhere).
    """
    # 1. Next-token loss.
    logits = model(batch)  # [B, S, V]
    ntp_loss = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )
    if not model.training:
        return ntp_loss

    # 2. The STARS mix, when the penalty was computed in this pass.
    backbone = model.backbone
    coef = model.cfg.model.stars_coef
    penalty = backbone.jacobian_penalty
    loss = ntp_loss if penalty is None else (1.0 - coef) * ntp_loss + coef * penalty

    # 3. The balancing loss accumulated over the gradient loops (not the plain auxiliary_loss: see the backbone).
    if model.uses_moe:
        loss = loss + model.cfg.model.moe_aux_loss_coef * backbone.moe_balance_loss

    # 4. What the trainer logs.
    model.loss_parts = {"ntp_loss": ntp_loss.detach()}
    if penalty is not None:
        model.loss_parts["stars_jacobian_penalty"] = penalty.detach()
    if model.uses_moe:
        model.loss_parts["moe_balance_loss"] = backbone.moe_balance_loss.detach()
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(stars_loss)
