"""The ACT bookkeeping of the Universal Transformer: halting probabilities, remainders and update counts per position.

Algorithm from tensor2tensor (Apache-2.0), reimplemented in PyTorch.
"""

from __future__ import annotations

import torch


class ActHaltingTracker:
    """Line-for-line port of the halting arithmetic in tensor2tensor ``universal_transformer_act`` (act_type basic).

    All tensors are ``[B, S]`` float32 (one entry per position, "position-wise" halting). Per step, given the halting
    probabilities ``p`` of that step, :meth:`update` does exactly::

        still_running = halting_probability < 1.0
        new_halted    = (halting_probability + p * still_running >  threshold) * still_running
        still_running = (halting_probability + p * still_running <= threshold) * still_running
        halting_probability += p * still_running
        remainders          += new_halted * (1 - halting_probability)
        halting_probability += new_halted * remainders
        n_updates           += still_running + new_halted
        update_weights       = p * still_running + new_halted * remainders

    with ``threshold = 1 - act_epsilon``. ``update_weights`` is 0 for positions that halted earlier (their output is
    frozen), ``p`` while running, and the remainder ``R = 1 - sum(p)`` on the step a position halts (Graves 2016, Eq. 7-9).

    Note, as in t2t: a position that reaches ``act_max_steps`` without crossing the threshold is NOT given its remainder
    on the last step (Graves forces ``N(t) = N_max`` and assigns ``R`` there); its update weights then sum to less than
    one and its remainder stays 0. The loop just stops (see :meth:`should_continue`).
    """

    def __init__(self, batch_size: int, length: int, threshold: float, max_steps: int, device) -> None:
        shape = (batch_size, length)
        self.threshold = threshold
        self.max_steps = max_steps
        self.halting_probability = torch.zeros(shape, device=device)  # p_t^n summed so far
        self.remainders = torch.zeros(shape, device=device)  # R(t)
        self.n_updates = torch.zeros(shape, device=device)  # N(t)

    def should_continue(self) -> bool:
        """t2t ``should_continue``: some position still has ``halting_probability < threshold`` and ``n_updates < max``."""
        running = (self.halting_probability < self.threshold) & (self.n_updates < self.max_steps)  # [B, S]
        return bool(running.any())

    def update(self, p: torch.Tensor) -> torch.Tensor:
        """Advance one step with the halting probabilities ``p`` ``[B, S]``; returns the update weights ``[B, S]``."""
        p = p.float()
        # 1. Positions that had not halted before this step.
        still_running = (self.halting_probability < 1.0).float()  # [B, S]
        # 2. Those that cross the threshold now, and those that keep running.
        proposed = self.halting_probability + p * still_running  # [B, S]
        new_halted = (proposed > self.threshold).float() * still_running  # [B, S]
        still_running = (proposed <= self.threshold).float() * still_running  # [B, S]
        # 3. Accumulate p for the running ones; the ones that halt get the remainder, which brings their sum to 1.
        self.halting_probability = self.halting_probability + p * still_running  # [B, S]
        self.remainders = self.remainders + new_halted * (1 - self.halting_probability)  # [B, S]
        self.halting_probability = self.halting_probability + new_halted * self.remainders  # [B, S]
        # 4. Every position that ran this step (running or just halted) counts one more update.
        self.n_updates = self.n_updates + still_running + new_halted  # [B, S]
        # 5. The weight of this step's state in the output: p, the remainder, or 0 (already halted).
        return p * still_running + new_halted * self.remainders  # [B, S]

    def ponder_cost(self) -> torch.Tensor:
        """``mean(n_updates + remainders)`` over every position (t2t's act_loss without its weight); a scalar."""
        return (self.n_updates + self.remainders).mean()
