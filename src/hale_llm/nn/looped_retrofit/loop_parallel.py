"""``loop_parallel``: run the window's blocks side by side on the same input, average them, and loop that K times."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from hale_llm.nn.looped_retrofit.registry import register_window_runner
from hale_llm.nn.looped_retrofit.window_runner import WindowRunner


@register_window_runner("loop_parallel")
class LoopParallel(WindowRunner):
    """``h <- mean_i L_i(h)`` over the window's blocks ``i``, ``K`` times (Sun et al. 2024, "Transformer Layers as
    Painters", arXiv 2407.09298, Sec. 3.5 "parallel" and 3.7 "looped parallel"; the paper's Fig. 9 setting is K = 3,
    and the best K grows with the window size, Fig. 10).

    As in the official code (``gpt/routing_llama.py``, ``method == "loop_parallel"``): every block of the window gets the
    SAME state, the full block outputs (residual included) are stacked and averaged at the window's last block, and the
    average is fed back into the window ``repeat_time`` times. ``K = 1`` is the paper's plain "parallel" variant, not the
    trained model. Since each output is ``h + f_i(h)``, the average is ``h + mean_i f_i(h)``: one Euler step with the
    mean of the window's update directions.

    During generation the official code also averages the window's attention key/value caches; this repository samples
    without a KV cache (every step re-runs the whole prefix), so each block attends to its own keys and values of the
    prefix. Not in the paper/code; it follows from the cache-free sampler. Perplexity (no cache in either) is the same.
    """

    def run(self, layers: Sequence[nn.Module], hidden: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        window = layers[self.start : self.end]
        # 1. K iterations of the parallel window.
        for _ in range(self.repeats):
            # 2. Every block of the window reads the same state.
            outputs = [block(hidden, *mask_args) for block in window]  # n_window x [B, S, D]
            # 3. Their mean is the next state.
            hidden = torch.stack(outputs, dim=0).mean(dim=0)  # [B, S, D]
        return hidden  # [B, S, D]
