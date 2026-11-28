"""TRM's deep-supervision loss: up to N_sup supervision steps, with ACT halting, inside ONE optimizer step.

Official code (``models/losses.py: ACTLossHead`` and ``pretrain.py: train_batch``): every training iteration runs ONE
supervision step on a carried batch; a sequence that halts is replaced by a fresh one in the next iteration, and every
iteration is its own ``backward`` + optimizer step. The paper's pseudocode (Fig. 3) does the same per batch: N_sup steps,
each with ``loss.backward(); opt.step()``, breaking out when ``q > 0``.

Per step (``ACTLossHead.forward``, ``no_ACT_continue=True``), averaged over the positions still being supervised::

    loss_s = CE(logits, labels) + halt_weight * BCE(q_halt, argmax(logits) == labels)  [+ moe_coef * balance_s]

with ``halt_weight = 0.5`` (code; the paper's pseudocode adds the BCE unweighted). The continue / bootstrap Q loss is not
used (paper Sec. 4.6).

Here all steps run inside one call of this loss and share ONE optimizer step (not in the paper/code; chosen so the variant
fits the lean trainer's one-loss-per-micro-batch contract). The loss is ``sum_s loss_s / N_sup``: the mean of the per-step
losses when every step runs; when every position halts early the missing steps contribute nothing (as the code's halted
examples receive no more updates). The carry is detached between steps, so the steps' graphs are independent and one
backward of the sum gives exactly the gradient of one backward per step.

Memory: holding 16 steps' graphs (each with ``[B, S, V]`` logits) does not fit at nano scale, so the gradient part of
every step (the last recursion, the heads and the step loss) runs under activation checkpointing: only its inputs are
kept, and it is recomputed during the backward, one step at a time (not in the paper/code; it costs one extra forward of
``n + 1`` network calls per step and changes no value or gradient).

Validation (eval mode) is the plain next-token loss of the final supervision step, which is what the code reports from
its last evaluation step and is comparable with the other variants.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_trm import stablemax_loss as _stablemax  # noqa: F401  (registers loss_type: stablemax)
from hale_llm.models.models_looped_trm.variants import ALL_VARIANTS
from hale_llm.nn.looped_trm import HaltingPolicy
from hale_llm.registry import register_loss

IGNORE_INDEX = -100


def _eval_loss(model, batch: dict) -> torch.Tensor:
    """Next-token loss of the logits after all evaluation supervision steps (no halting)."""
    logits = model(batch)  # [B, S, V]
    return model_token_nll(model, logits[:, :-1, :], batch["labels"][:, :-1], ignore_index=IGNORE_INDEX, reduction="mean")


def _supervised_step(model, input_ids, labels, mask_args, y, z, weight):
    """The part of one supervision step that has a gradient: the last recursion, the heads and the step loss.

    ``y``, ``z`` ``[B, S, D]`` are the carry after the ``T - 1`` gradient-free recursions; ``weight`` ``[B, S]`` marks
    the positions still supervised. Returns ``(step_loss, lm, halt, balance, y, z, halt_logits)``.
    """
    backbone, model_cfg = model.backbone, model.cfg.model
    # 1. x is embedded here (pseudocode: ``x = input_embedding(x_input)`` inside the loop) so the step is self-contained.
    x = backbone.embed(input_ids)  # [B, S, D]
    backbone.reset_balance_loss()
    y, z = backbone.latent_recursion(x, y, z, mask_args)  # [B, S, D] each, with graph
    logits = backbone.logits(y)  # [B, S, V]
    halt_logits = backbone.halt_logits(y)  # [B, S]

    # 2. Per-position losses, averaged over the positions still supervised.
    token_loss = model_token_nll(model, logits, labels, ignore_index=IGNORE_INDEX, reduction="none").float()  # [B, S]
    with torch.no_grad():
        correct = (logits.argmax(dim=-1) == labels).float()  # [B, S] the halt target: the predicted token is right
    halt_loss = F.binary_cross_entropy_with_logits(halt_logits, correct, reduction="none")  # [B, S]
    n_active = weight.sum().clamp_min(1.0)
    step_lm = (token_loss * weight).sum() / n_active
    step_halt = (halt_loss * weight).sum() / n_active
    balance = backbone.moe_balance_loss  # mean over this step's n + 1 gradient calls (0 for the dense net)
    step_loss = step_lm + model_cfg.trm_halt_loss_weight * step_halt
    if getattr(model, "uses_moe", False):
        step_loss = step_loss + model_cfg.moe_aux_loss_coef * balance
    return step_loss / model_cfg.trm_supervision_steps, step_lm, step_halt, balance, y, z, halt_logits


def trm_loss(model, batch: dict) -> torch.Tensor:
    """Deep supervision in training mode, plain next-token loss in evaluation mode. Returns a scalar."""
    if not model.training:
        return _eval_loss(model, batch)

    backbone = model.backbone
    model_cfg = model.cfg.model
    input_ids, labels = batch["input_ids"], batch["labels"]  # [B, S] each; label -100 = not supervised
    policy = HaltingPolicy(model_cfg.trm_supervision_steps, model_cfg.trm_halt_exploration_prob)

    # 1. Masks once; the carry starts at (y_init, z_init); every supervised position starts active.
    mask_args = backbone.mask_args(input_ids, batch.get("attention_mask"), batch.get("document_ids"))
    active = labels != IGNORE_INDEX  # [B, S]
    y = z = None
    total = None
    lm_steps, halt_steps, balance_steps = [], [], []

    for step in range(1, model_cfg.trm_supervision_steps + 1):
        # 2. The T - 1 recursions without gradient (deep_recursion's first half).
        with torch.no_grad():
            x = backbone.embed(input_ids)  # [B, S, D]
            if y is None:
                y, z = backbone.initial_carry(x)  # [B, S, D] each
            for _ in range(backbone.recursions - 1):
                y, z = backbone.latent_recursion(x, y, z, mask_args)  # [B, S, D] each

        # 3. The last recursion, heads and step loss, checkpointed (recomputed in the backward).
        step_loss, step_lm, step_halt, balance, y, z, halt_logits = checkpoint(
            _supervised_step, model, input_ids, labels, mask_args, y, z, active.float(), use_reentrant=False
        )
        y, z = y.detach(), z.detach()  # the carry to the next step has no gradient
        total = step_loss if total is None else total + step_loss
        lm_steps.append(step_lm.detach())
        halt_steps.append(step_halt.detach())
        balance_steps.append(balance.detach())

        # 4. ACT early stop (training only, as in the code): halted positions stop being supervised; stop when all have.
        active = active & ~policy.halted(halt_logits.detach(), step)  # [B, S]
        if not bool(active.any()):
            break

    # 5. What the lean trainer logs (train/<name>); ``ntp_loss`` becomes its train/ce_loss.
    model.loss_parts = {
        "ntp_loss": torch.stack(lm_steps).mean(),  # mean over the steps that ran
        "trm_last_step_ntp_loss": lm_steps[-1],  # comparable with the validation loss
        "trm_halt_loss": torch.stack(halt_steps).mean(),
        "trm_supervision_steps": torch.tensor(float(len(lm_steps))),
        "trm_moe_balance_loss": torch.stack(balance_steps).mean(),
    }
    return total


for _name in ALL_VARIANTS:
    register_loss(_name)(trm_loss)
