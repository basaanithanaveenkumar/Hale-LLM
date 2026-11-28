"""The sinusoidal timing signal of tensor2tensor (``common_attention.get_timing_signal_1d``).

Algorithm from tensor2tensor (Apache-2.0), reimplemented in PyTorch.
"""

from __future__ import annotations

import math

import torch


def timing_signal_1d(
    length: int,
    channels: int,
    device: torch.device | str | None = None,
    min_timescale: float = 1.0,
    max_timescale: float = 1.0e4,
) -> torch.Tensor:
    """``[length, channels]`` sinusoids, exactly as t2t builds them.

    t2t concatenates ``[sin(pos * inv_timescale), cos(pos * inv_timescale)]`` (all sines first, then all cosines) instead
    of interleaving them as the UT paper's Eq. 6-7 write it; the code comment there points out the difference. We follow
    the code. An odd ``channels`` gets one zero column at the end, as in t2t.
    """
    # 1. channels // 2 timescales, geometric from min_timescale to max_timescale.
    num_timescales = channels // 2
    log_increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
    inv_timescales = min_timescale * torch.exp(
        torch.arange(num_timescales, dtype=torch.float32, device=device) * -log_increment
    )  # [C/2]
    # 2. Every position times every inverse timescale.
    position = torch.arange(length, dtype=torch.float32, device=device)  # [L]
    scaled_time = position[:, None] * inv_timescales[None, :]  # [L, C/2]
    # 3. Sines, then cosines, then a zero column for an odd width.
    signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)  # [L, 2 * (C/2)]
    return torch.nn.functional.pad(signal, (0, channels % 2))  # [L, C]
