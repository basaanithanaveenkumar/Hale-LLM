"""The exit distribution p(t), its CDF and the Q-exit rule of Ouro (paper Sec. 3.2: Eq. 3 in arXiv v2, unnumbered in v1).

Every function casts the gate logits to float32 first, so the distribution sums to 1 and the CDF is compared with ``q``
in full precision even when the caller runs under bf16 / fp16 autocast.

All functions take the gate logits of every step stacked on the FIRST axis, ``[T, ...]``, so one call works for
``[T, B, S]`` (training, every position) and ``[T, B]`` (generation, last position only).

    lambda_t = sigmoid(g_t)                                 per-step exit probability
    S_t      = prod_{j <= t} (1 - lambda_j),  S_0 = 1       survival: not exited during the first t steps
    p(t)     = lambda_t S_{t-1}       for t < T_max
    p(T_max) = S_{T_max - 1}                                the remaining mass goes to the last step, so sum_t p(t) = 1
    CDF(n)   = 1 - S_n                for n < T_max,  CDF(T_max) = 1
    t_exit   = min { m : CDF(m) >= q }
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _log_survival_before(gate_logits: torch.Tensor) -> torch.Tensor:
    """``log S_{t-1}`` for every step ``t`` ``[T, ...]`` (an exclusive cumulative sum of ``log(1 - lambda_j)``)."""
    log_continue = F.logsigmoid(-gate_logits.float())  # log(1 - lambda_t), [T, ...]
    inclusive = torch.cumsum(log_continue, dim=0)  # log S_t, [T, ...]
    return torch.cat([torch.zeros_like(inclusive[:1]), inclusive[:-1]], dim=0)  # log S_{t-1}, [T, ...]


def exit_log_probs(gate_logits: torch.Tensor) -> torch.Tensor:
    """``log p(t)`` ``[T, ...]``, exact in log space (the official code builds ``p`` by products in linear space)."""
    gate_logits = gate_logits.float()  # full precision, also under autocast
    log_exit = F.logsigmoid(gate_logits)  # log lambda_t, [T, ...]
    log_before = _log_survival_before(gate_logits)  # log S_{t-1}, [T, ...]
    # 1. Steps 1 .. T_max - 1: exit now, having survived every earlier step.
    head = log_exit[:-1] + log_before[:-1]  # [T - 1, ...]
    # 2. The last step takes all the mass that is left; lambda_{T_max} is not used (as in the official code).
    return torch.cat([head, log_before[-1:]], dim=0)  # [T, ...]


def exit_probs(gate_logits: torch.Tensor) -> torch.Tensor:
    """``p(t)`` ``[T, ...]``; sums to 1 over the first axis."""
    return exit_log_probs(gate_logits).exp()  # [T, ...]


def exit_cdf(gate_logits: torch.Tensor) -> torch.Tensor:
    """``CDF(n) = 1 - S_n`` for ``n < T_max`` and exactly 1 at ``T_max`` ``[T, ...]``.

    The paper's closed form. The official code takes ``cumsum(p)`` instead, which is the same number up to rounding but
    may end a hair below 1 (it then falls back to the last step); here the last value is 1 by construction.
    """
    log_survival = torch.cumsum(F.logsigmoid(-gate_logits.float()), dim=0)  # log S_n, [T, ...] in float32
    cdf = -torch.expm1(log_survival)  # 1 - S_n, [T, ...]
    return torch.cat([cdf[:-1], torch.ones_like(cdf[-1:])], dim=0)  # [T, ...]


def q_exit_steps(gate_logits: torch.Tensor, threshold: float) -> torch.Tensor:
    """Q-exit: the 0-based index of the first step whose CDF reaches ``threshold`` ``[...]`` (int64).

    ``CDF(T_max) = 1 >= q`` for every ``q`` in [0, 1], so there is always such a step.
    """
    reached = exit_cdf(gate_logits) >= threshold  # [T, ...]
    return torch.argmax(reached.long(), dim=0)  # argmax returns the FIRST maximum: the first step that passes
