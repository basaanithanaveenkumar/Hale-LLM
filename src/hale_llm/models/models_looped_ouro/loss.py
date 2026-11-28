"""The Ouro loss: every step's next-token loss, weighted by the learned exit distribution (Stage I), or the gate-only
adaptive exit loss with the LM frozen (Stage II)."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_autoregressive.loss import autoregressive_loss
from hale_llm.models.models_looped_ouro.objectives import stage_one_objective, stage_two_gate_loss
from hale_llm.models.models_looped_ouro.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def _step_nll(model, states: list[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    """Per-step, per-token next-token loss ``[T, B, S - 1]`` (0 at ignored targets); ``train.loss_type`` applies."""
    head = model.backbone.step_logits
    return torch.stack([
        model_token_nll(model, head(state)[:, :-1, :], targets, ignore_index=-100, reduction="none")  # [B, S - 1]
        for state in states
    ])


def ouro_loss(model, batch: dict) -> torch.Tensor:
    """Training: the objective of ``model.ouro_stage``. Evaluation: the plain next-token loss of the exit-selected logits.

    The evaluation branch is not in the paper; it is chosen so that the validation loss is the loss of what the model
    actually predicts at inference (Q-exit or a fixed step) and stays comparable with every other variant.
    """
    if not model.training:
        return autoregressive_loss(model, batch)

    mcfg = model.cfg.model
    backbone = model.backbone
    ids, targets = batch["input_ids"], batch["labels"][:, :-1]  # [B, S], [B, S - 1]
    valid = targets != -100  # [B, S - 1]
    args = (ids, batch.get("attention_mask"), batch.get("document_ids"))

    if mcfg.ouro_stage == 1:
        # Stage I: LM and gate together, gradient through every step.
        states, gate_logits = backbone.run_steps(*args)  # T x [B, S, D], [T, B, S]
        step_nll = _step_nll(model, states, targets)  # [T, B, S - 1]
        loss = stage_one_objective(step_nll, gate_logits[:, :, :-1], valid, mcfg.ouro_entropy_beta)
        if model.uses_moe:
            # The balancing loss of every step, averaged over the T_max steps (all of them have a gradient).
            loss = loss + mcfg.moe_aux_loss_coef * backbone.moe_balance_loss
        return loss

    # Stage II: the LM is frozen and detached (run without a graph); only the gate sees a gradient. It also runs in
    # eval mode, so dropout and the MoE router noise are off and the improvement labels I_t are those of the frozen
    # model itself (the paper does not say; a "frozen" LM whose outputs change from call to call would make noisy labels).
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            states, _ = backbone.run_steps(*args)  # T x [B, S, D]
            step_nll = _step_nll(model, states, targets)  # [T, B, S - 1]
    finally:
        backbone.train(was_training)
    gate_logits = torch.stack([backbone.gate(state) for state in states])  # [T, B, S], with gradient to the gate only
    return stage_two_gate_loss(step_nll, gate_logits[:, :, :-1], valid, mcfg.ouro_gate_slope, mcfg.ouro_gate_threshold)


for _name in ALL_VARIANTS:
    register_loss(_name)(ouro_loss)
