"""The stable-max cross-entropy TRM trains with (official ``models/losses.py: stablemax_cross_entropy``).

Registered as the token loss ``stablemax``, so ``train.loss_type: stablemax`` selects it for any variant.
"""

from __future__ import annotations

import torch

from hale_llm.losses.registry import register_token_loss


def _stable_s(x: torch.Tensor, epsilon: float = 1e-30) -> torch.Tensor:
    """``s(x) = 1 / (1 - x)`` for ``x < 0``, else ``x + 1``: a positive, non-exponential replacement for ``exp``."""
    return torch.where(x < 0, 1 / (1 - x + epsilon), x + 1)


@register_token_loss("stablemax")
def stablemax_token_loss(logits: torch.Tensor, targets: torch.Tensor, *, ignore_index: int = -100, **_) -> torch.Tensor:
    """Per-token ``-log(s(x_target) / sum_j s(x_j))``, ``[...]``, zero at ``ignore_index``.

    The code computes it in float64; float32 is used here because MPS has no float64 (not in the code; chosen for the
    Apple-silicon runs of this repository).
    """
    s_x = _stable_s(logits.float())  # [..., V]
    log_probs = torch.log(s_x / s_x.sum(dim=-1, keepdim=True))  # [..., V]
    valid = targets != ignore_index  # [...]
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))  # [...]
    picked = log_probs.gather(-1, safe_targets.long().unsqueeze(-1)).squeeze(-1)  # [...]
    return -torch.where(valid, picked, torch.zeros_like(picked))  # [...]
