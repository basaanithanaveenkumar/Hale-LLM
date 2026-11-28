"""``block``: run the whole window, in order, K times in a row."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from hale_llm.nn.looped_retrofit.registry import register_window_runner
from hale_llm.nn.looped_retrofit.window_runner import WindowRunner


@register_window_runner("block")
class BlockRepeat(WindowRunner):
    """``h <- L_{end-1}( ... L_start(h))``, repeated ``K`` times: the order is ``start..end-1, start..end-1, ...``.

    This is the "repeat ``k`` contiguous layers ``r`` times" action of CoLa (Li, Li & Zhou 2025, arXiv 2507.07996,
    Sec. 3: "each action modifies a contiguous block of layers"), used here with one fixed window and ``K`` for every
    input instead of a per-sample search. ``K`` (``retrofit_repeats``) is the TOTAL number of passes over the window,
    i.e. ``K = r + 1`` in CoLa's "repeat r times" wording. The Painters code has no sequential block repeat (only the parallel loop and
    the single-layer middle repeat, see the other runners). ``K = 1`` is exactly the trained model.

    Each pre-norm block is ``h + f(h)``, one forward Euler step of size 1, so going through the window again is like
    taking more integration steps of the same dynamics; the state drifts off the distribution the later blocks saw in
    training as ``K`` grows, which is why only small ``K`` helps.
    """

    def run(self, layers: Sequence[nn.Module], hidden: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        window = layers[self.start : self.end]
        # 1. K passes over the window; every pass feeds its output to the next one.
        for _ in range(self.repeats):
            # 2. One pass: the window's blocks in their trained order.
            for block in window:
                hidden = block(hidden, *mask_args)  # [B, S, D]
        return hidden  # [B, S, D]
