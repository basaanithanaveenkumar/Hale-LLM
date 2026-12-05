"""Run a recurrent step with a per-sequence depth and backpropagation through the last loops only."""

from __future__ import annotations

from collections.abc import Callable

import torch


class TruncatedLoop:
    """Algorithm 2 of Parcae (arXiv 2604.12946), independent of what one loop computes.

    Every sequence ``i`` wants its own number of loops ``T_i``, but a batch is one tensor. So all sequences
    run for ``T_max = max(T_i)`` rounds, and a sequence that needs fewer simply waits at the start:
    it skips the first ``wait_i = T_max - T_i`` rounds with its state unchanged. That way every
    sequence finishes in the same round, and the rounds with a gradient are the *last* loops of every sequence.

    For round ``t = 0 .. T_max - 1``::

        t <  wait_i                    this sequence has not started: keep h_0
        wait_i <= t < grad_from        update the state, but without a gradient
        t >= grad_from                 update the state, with a gradient   (grad_from = T_max - mu_bwd)

    Example: ``T = [3, 5]``, ``mu_bwd = 2``. ``T_max = 5`` so ``wait = [2, 0]`` and ``grad_from = 3``.
    Sequence 0 sits out rounds 0-1, loops in rounds 2-4 (gradient in 3-4). Sequence 1 loops in rounds 0-4
    (gradient in 3-4).
    """

    def __init__(self, mean_backprop: int) -> None:
        if mean_backprop < 1:
            raise ValueError(f"mean_backprop={mean_backprop} must be at least 1")
        self.mean_backprop = mean_backprop

    def run(
        self,
        step: Callable[[torch.Tensor], torch.Tensor],
        state: torch.Tensor,
        depths: torch.Tensor,
        training: bool,
        balance: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply ``step`` to ``state`` ``[B, S, D]`` for ``depths`` ``[B]`` loops.

        Returns ``(final_state, mean_balance_loss)``. Each run of a looped MoE layer overwrites the layer's
        ``aux_loss``, so ``balance()`` is read after every training round that has a gradient and averaged
        (``None`` when not training).
        """
        t_max = int(depths.max())
        wait = t_max - depths  # [B]
        # Truncated backprop is a training thing; in evaluation we leave the caller's grad mode alone.
        grad_from = t_max - self.mean_backprop if training else 0
        some_sit_out = bool((wait > 0).any())  # False when all depths are equal, then no masking is needed
        balance_per_round: list[torch.Tensor] = []

        for t in range(t_max):
            if t < grad_from:
                with torch.no_grad():  # early loops only move the state forward
                    new_state = step(state)  # [B, S, D]
            else:
                new_state = step(state)  # [B, S, D]
                if training:
                    balance_per_round.append(balance())

            if some_sit_out:
                started = (t >= wait)[:, None, None]  # [B, 1, 1]
                new_state = torch.where(started, new_state, state)  # sequences that have not started keep h_0
            state = new_state

        mean_balance = torch.stack(balance_per_round).mean() if balance_per_round else None
        return state, mean_balance
