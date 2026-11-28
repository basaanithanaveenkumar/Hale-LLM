"""When a supervised position stops being supervised (the ACT early stop of the official TRM training)."""

from __future__ import annotations

import torch


class HaltingPolicy:
    """The halting rule of ``TinyRecursiveReasoningModel_ACTV1.forward`` (training only, ``no_ACT_continue=True``).

    After supervision step ``step`` (1-based)::

        halted = step >= max_steps                                   always stop at N_sup
        if max_steps > 1:
            halted |= q_halt > 0                                       the head says "already correct"
            min_steps = (rand < p) * randint(2, max_steps + 1)         exploration: a random minimum number of steps
            halted &= step >= min_steps

    The code applies it per sequence (one answer per puzzle); here it is applied per position, because every position
    of a language model has its own answer (the next token). See docs/looped_trm.md, "halting per position".
    """

    def __init__(self, max_steps: int, exploration_prob: float) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps={max_steps} must be at least 1")
        if not 0.0 <= exploration_prob <= 1.0:
            raise ValueError(f"exploration_prob={exploration_prob} must be between 0 and 1")
        self.max_steps = max_steps
        self.exploration_prob = exploration_prob

    @torch.no_grad()
    def halted(self, halt_logits: torch.Tensor, step: int) -> torch.Tensor:
        """``halt_logits`` ``[B, S]`` after step ``step`` to a bool mask ``[B, S]`` of the positions that stop now."""
        # 1. The last step always stops; with a single step there is nothing to decide.
        halted = torch.full_like(halt_logits, step >= self.max_steps, dtype=torch.bool)  # [B, S]
        if self.max_steps == 1:
            return halted
        # 2. Stop where the halting head is confident the answer is correct.
        halted = halted | (halt_logits > 0)  # [B, S]
        # 3. Exploration: with probability p a position must run at least a random 2..max_steps steps.
        explore = torch.rand_like(halt_logits) < self.exploration_prob  # [B, S]
        min_steps = torch.randint_like(halt_logits, low=2, high=self.max_steps + 1) * explore  # [B, S]
        return halted & (step >= min_steps)  # [B, S]
