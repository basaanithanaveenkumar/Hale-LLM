"""Next-token loss + ACT ponder loss + the MoE balancing loss of every step, for the UT-ACT model."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_ut_act.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def ut_act_loss(model, batch: dict) -> torch.Tensor:
    """``nll + act_loss_weight * mean(n_updates + remainders) + moe_aux_loss_coef * moe_balance_loss`` while training.

    * Ponder loss: t2t ``UniversalTransformer.body`` returns ``act_loss = act_loss_weight * reduce_mean(ponder_times
      + remainders)``, added to the training loss (Graves 2016, Eq. 11-12). The mean runs over every position, padding
      included, as in t2t. It is added only in training mode: not in the paper/code; chosen so that the validation loss
      is the plain next-token loss and compares directly with the other variants.
    * MoE balancing: ``backbone.moe_balance_loss`` = prelude + coda + the recurrent unit's loss averaged over the
      steps (see ``UniversalTransformerACTBackbone._act_loop``), because the MoE layers overwrite theirs every call.
    """
    logits = model(batch)
    nll = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )
    backbone = model.backbone
    # The pieces for logging (detached). The trainer logs "ntp_loss" as train/ce_loss, so the ponder term does not leak
    # into the next-token loss it reports.
    model.loss_parts = {
        "ntp_loss": nll.detach(),
        "ponder_cost": backbone.ponder_cost.detach(),
        "mean_ponder_steps": backbone.ponder_time.mean(),
    }
    if not model.training:
        return nll
    loss = nll + model.cfg.model.ut_act_loss_weight * backbone.ponder_cost
    if getattr(model, "uses_moe", False):
        loss = loss + model.cfg.model.moe_aux_loss_coef * backbone.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(ut_act_loss)
