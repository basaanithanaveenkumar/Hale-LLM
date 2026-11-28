"""``middle_repeat``: every block of the window is replaced by the model's centre block (one layer looped)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from hale_llm.nn.looped_retrofit.registry import register_window_runner
from hale_llm.nn.looped_retrofit.window_runner import WindowRunner


@register_window_runner("middle_repeat")
class MiddleRepeat(WindowRunner):
    """Run block ``n_layers // 2`` once per window slot, i.e. ``end - start`` times in a row (Sun et al. 2024,
    "Transformer Layers as Painters", arXiv 2407.09298, Sec. 3.3: the middle layers' weights are replaced "with those of
    the center layer, effectively looping on this layer for T - 2N + 1 times"). The code gives
    ``len(range(N + 1, T - N)) = T - 2N - 1`` slots instead; the code is followed (``end - start`` passes).

    The centre is ``int(num_layers / 2)`` as in the official code (``gpt/routing_llama.py``, ``method ==
    "middle_repeat"``), whatever the window. The number of passes is the window length, so ``retrofit_repeats`` must stay
    1 (refused otherwise rather than silently ignored; not in the paper/code, chosen here so no knob is dead). The code
    never checks that the centre lies inside the window (its windows are symmetric, so it always does); it is checked
    here because otherwise the window's own blocks would not be the ones being replaced.
    """

    def __init__(self, start: int, end: int, repeats: int, n_layers: int) -> None:
        super().__init__(start, end, repeats, n_layers)
        if repeats != 1:
            raise ValueError(
                f"retrofit_mode=middle_repeat loops the centre block once per window slot; retrofit_repeats={repeats} "
                "must be 1 (widen the window to loop more)"
            )
        self.centre = n_layers // 2
        if not start <= self.centre < end:
            raise ValueError(f"the centre block {self.centre} must lie inside the retrofit window [{start}, {end})")

    def run(self, layers: Sequence[nn.Module], hidden: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        centre = layers[self.centre]
        # 1. One pass of the centre block for every slot of the window.
        for _ in range(self.end - self.start):
            hidden = centre(hidden, *mask_args)  # [B, S, D]
        return hidden  # [B, S, D]

    def describe(self) -> str:
        return f"{self.name} window=[{self.start}, {self.end}) centre={self.centre} x{self.end - self.start}"
