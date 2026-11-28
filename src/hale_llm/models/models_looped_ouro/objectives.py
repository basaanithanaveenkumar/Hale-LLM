"""The two training objectives of Ouro, on per-step per-token losses and gate logits (paper Sec. 3.3 and 3.4).

Shapes: ``step_nll`` and ``gate_logits`` are ``[T, B, N]`` (step, sequence, target position), ``valid`` is ``[B, N]``
(False at ignored targets). Both objectives are per token (the gate is per position in the official code) and
averaged over the valid tokens of the batch. The paper writes ``L^(t)`` as a SUM over the positions of a sequence;
the mean is chosen here to match every other loss of the repo (it only rescales the objective).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hale_llm.nn.looped_ouro import exit_log_probs


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` ``[..., B, N]`` over the valid ``[B, N]`` positions (the last two axes)."""
    weight = valid.to(values.dtype)  # [B, N]
    return (values * weight).sum(dim=(-2, -1)) / weight.sum().clamp_min(1.0)


def stage_one_objective(
    step_nll: torch.Tensor, gate_logits: torch.Tensor, valid: torch.Tensor, beta: float
) -> torch.Tensor:
    """Eq. 4 in arXiv v2 (Eq. 3 in v1): ``sum_t p(t | x) L^(t) - beta H(p(. | x))`` per token, averaged over the valid tokens.

    With the uniform prior ``pi_t = 1 / T_max`` this equals the negative ELBO ``sum_t p L_t + beta KL(p || pi)`` minus
    the constant ``beta log T_max`` (paper Sec. 3.3), so the gradients are those of the KL form.
    """
    # 1. The exit distribution, in log space for an exact entropy.
    log_p = exit_log_probs(gate_logits)  # [T, B, N]
    p = log_p.exp()  # [T, B, N]
    # 2. Expected task loss and entropy of the exit step, per token.
    expected_nll = (p * step_nll).sum(dim=0)  # [B, N]
    entropy = -(p * log_p).sum(dim=0)  # [B, N]
    # 3. The objective, averaged over the tokens that have a target.
    return _masked_mean(expected_nll - beta * entropy, valid)


def stage_two_gate_loss(
    step_nll: torch.Tensor, gate_logits: torch.Tensor, valid: torch.Tensor, slope: float, threshold: float
) -> torch.Tensor:
    """Eq. 5-6 in arXiv v2 (Eq. 4-5 in v1): the adaptive exit loss that trains the gate on the realised loss improvement.

        I_t = max(0, L_{t-1} - L_t)                      detached per-token improvement from step t-1 to t (t >= 2)
        w_t = sigmoid(k (I_t - gamma))                   ideal continuation probability (k = slope, gamma = threshold)
        L_t^adaptive = BCE(1 - lambda_t, w_t)            averaged over the tokens
        L^adaptive   = (1 / T_max) sum_{t=2}^{T_max} L_t^adaptive

    The ``1 / T_max`` (not ``1 / (T_max - 1)``) in front of a sum that starts at ``t = 2`` is exactly the paper's formula.
    ``step_nll`` is detached here, so only the gate logits carry a gradient.
    """
    total_steps = step_nll.size(0)
    nll = step_nll.detach()  # [T, B, N]
    # 1. The improvement of each step over the previous one, and the soft "continue" label it gives.
    improvement = (nll[:-1] - nll[1:]).clamp_min(0.0)  # I_t for t = 2..T, [T - 1, B, N]
    target_continue = torch.sigmoid(slope * (improvement - threshold))  # w_t, [T - 1, B, N]
    # 2. Binary cross-entropy between the predicted continuation 1 - lambda_t and w_t (log-sigmoid form, stable).
    logits = gate_logits[1:].float()  # g_t for t = 2..T, [T - 1, B, N]
    bce = -(target_continue * F.logsigmoid(-logits) + (1.0 - target_continue) * F.logsigmoid(logits))  # [T - 1, B, N]
    # 3. Mean over tokens per step, then the paper's (1 / T_max) sum over t = 2..T_max.
    return _masked_mean(bce, valid).sum() / total_steps
