"""RMSNorm with no learned gain, as in the official TRM code (``models/layers.py: rms_norm``)."""

from __future__ import annotations

import torch
from torch import nn


class ParameterFreeRMSNorm(nn.Module):
    """``x / sqrt(mean(x^2) + eps)``, computed in float32 and cast back; no weight, no bias.

    The repository's :class:`hale_llm.nn.norm.RMSNorm` has a learned gain; TRM's ``rms_norm`` has none, so this
    separate class keeps the variant faithful without changing the shared norm.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., D]`` in and out."""
        x32 = x.float()  # [..., D] float32 statistics keep bf16 / fp16 training stable
        inv_rms = x32.square().mean(dim=-1, keepdim=True).add(self.eps).rsqrt()  # [..., 1]
        return (x32 * inv_rms).to(x.dtype)  # [..., D]
