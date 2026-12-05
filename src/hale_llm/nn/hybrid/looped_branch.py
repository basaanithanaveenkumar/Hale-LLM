"""The looped branch of a parallel layer: a few blocks run several times with a stable injection."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.blocks import build_blocks
from hale_llm.nn.looped import RecurrenceSampler, StableInjection, TruncatedLoop
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class LoopedBranch(nn.Module):
    """``hidden -> update`` through a loop::

        e      = norm(hidden)                          # computed once, fed into every loop
        s_0    = 0
        s_t    = blocks(A_bar * s_{t-1} + B_bar * e)   for t = 1 .. T
        update = C @ norm(s_T)                         # what the branch adds to the residual stream

    ``A_bar`` stays inside (0, 1) (see :class:`StableInjection`), so the state cannot blow up however large ``T``
    is. Unlike the whole-model looped variant, ``s_0`` is zero, so evaluation needs no stored noise. The last norm
    and the readout ``C`` keep the update's size independent of ``T``.
    """

    def __init__(self, block_cfg, hybrid_cfg, positional: PositionalEncoding | None) -> None:
        """``block_cfg`` is the model config the loop's blocks are built from; ``hybrid_cfg`` the loop settings."""
        super().__init__()
        self.input_norm = build_norm(block_cfg.norm_type, block_cfg.d_model)
        self.injection = StableInjection(block_cfg.d_model, hybrid_cfg.loop_decay_init)
        self.blocks = build_blocks(block_cfg, hybrid_cfg.loop_blocks, positional)
        self.output_norm = build_norm(block_cfg.norm_type, block_cfg.d_model)
        self.readout = nn.Linear(block_cfg.d_model, block_cfg.d_model, bias=False)  # C
        self.sampler = RecurrenceSampler(
            hybrid_cfg.loop_mean_recurrence, hybrid_cfg.loop_mean_backprop, hybrid_cfg.loop_sampling
        )
        self.eval_recurrence = hybrid_cfg.loop_eval_recurrence or hybrid_cfg.loop_mean_recurrence

    def forward(
        self, hidden: torch.Tensor, mask_args: tuple, num_loops: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``hidden`` ``[B, S, D]``. Returns ``(update [B, S, D], balance_loss)``; the loss is ``None`` outside training."""
        # 1. The input injected into every loop, and the empty starting state.
        injected = self.input_norm(hidden)  # e: [B, S, D]
        state = torch.zeros_like(injected)  # s_0: [B, S, D]

        # 2. Loop. Training draws a depth per sequence and backpropagates through the last loops only.
        depths = self._depths(hidden.size(0), hidden.device, num_loops)  # [B]
        state, balance = TruncatedLoop(self.sampler.mean_backprop).run(
            lambda current: self._step(current, injected, mask_args),
            state,
            depths,
            self.training,
            lambda: auxiliary_loss(self.blocks),
        )

        # 3. Normalise the final state and project it into the update.
        return self.readout(self.output_norm(state)), balance  # [B, S, D]

    def _step(self, state: torch.Tensor, injected: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        """One loop: mix the state with ``e``, then run the blocks."""
        hidden = self.injection(state, injected)  # A_bar*s + B_bar*e: [B, S, D]
        for block in self.blocks:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        return hidden

    def _depths(self, batch_size: int, device: torch.device, num_loops: int | None) -> torch.Tensor:
        """The loop count of each sequence ``[B]``: forced, drawn (training) or fixed (evaluation)."""
        if num_loops is not None:
            return torch.full((batch_size,), num_loops, dtype=torch.long, device=device)
        if self.training:
            return self.sampler.sample(batch_size, device)
        return torch.full((batch_size,), self.eval_recurrence, dtype=torch.long, device=device)
