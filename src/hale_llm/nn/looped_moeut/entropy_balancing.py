"""The entropy-based load-balancing loss of MoEUT (paper Eq. 4; official ``entropy_reg`` / ``get_reg_loss``).

For one MoE layer the paper averages the selection distribution over the tokens of a sequence and maximises its
entropy, so that over a sequence every expert is used::

    p = 1/T * sum_t softmax(x_t W_S)            (the mean routing distribution of one sequence)
    L = sum_e p[e] log p[e]                     (negative entropy; minimising it spreads the tokens)

The official code records the raw selection logits every time a layer runs and averages over the tokens AND over
every repetition of that (shared) layer, i.e. the average is over ``T * n_repeats`` positions per sequence. Then
the negative entropy is averaged over the batch (and, for SwitchHead, over the heads)::

    sel = stack(history, dim=-2).flatten(-3, -2)       # [B, T * R, E]
    L   = -entropy(log_mean(log_softmax(sel), dim=-2)).mean()

:func:`entropy_balancing_loss` takes the list of logits one layer produced over the repetitions and computes exactly
this, for any number of extra axes between the sequence and the expert axis (the heads of SwitchHead).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def log_mean(log_values: torch.Tensor, dim: int) -> torch.Tensor:
    """``log(mean(exp(log_values)))`` along ``dim``, computed stably (the official ``log_mean``)."""
    return log_values.logsumexp(dim) - math.log(log_values.size(dim))


def entropy_balancing_loss(history: list[torch.Tensor]) -> torch.Tensor:
    """Negative entropy of the mean selection distribution, per sequence, over all positions and repetitions.

    Args:
        history: the raw (pre-sigmoid) selection logits of ONE layer, one tensor per time the layer ran, each
            ``[B, S, ..., E]`` (``...`` = the heads for SwitchHead, nothing for sigma-MoE).

    Returns:
        A scalar: ``sum_e p log p`` averaged over the batch and the extra axes. Its minimum, ``-log E``, is reached
        when every expert gets the same share.
    """
    if not history:
        raise ValueError("entropy_balancing_loss needs the logits of at least one forward pass")
    # 1. All repetitions side by side, as if the sequence were R times longer. The float cast is not in the official
    #    code (it keeps the autocast dtype); chosen here so a bf16 log_softmax does not round the small probabilities.
    logits = torch.stack(history, dim=2).flatten(1, 2).float()  # [B, S * R, ..., E]
    # 2. Per-position routing distributions in log space, then their mean over the positions.
    log_probs = F.log_softmax(logits, dim=-1)  # [B, S * R, ..., E]
    mean_log_probs = log_mean(log_probs, dim=1)  # [B, ..., E]
    # 3. sum_e p log p (negative entropy) of each sequence (and head), averaged.
    negative_entropy = (mean_log_probs.exp() * mean_log_probs).sum(-1)  # [B, ...]
    return negative_entropy.mean()
