"""Parcae's looped backbone with the STARS Jacobian penalty and a per-loop MoE balancing loss."""

from __future__ import annotations

import torch
from loguru import logger

from hale_llm.nn.looped import LoopedBackbone
from hale_llm.nn.looped_stars.log_normal_depth_sampler import LogNormalDepthSampler
from hale_llm.nn.looped_stars.loop_jacobian_regularizer import LoopJacobianRegularizer
from hale_llm.nn.moe.deepseek_moe import DeepseekMoE


class StarsLoopedBackbone(LoopedBackbone):
    """:class:`LoopedBackbone` (unchanged forward) that, while training, also leaves two tensors behind.

    * :attr:`jacobian_penalty`: the STARS penalty ``||v^T J||^2`` of one more recurrent step
      ``h -> R(A_bar h + B_bar e)`` at the FINAL loop state ``h_T`` (official code: ``x_end`` is the state after the
      last loop). ``None`` when it is off (evaluation, ``stars_coef = 0``, before ``stars_start_fraction``, or with
      gradients disabled), so the loss can tell "off" from "zero".
    * :attr:`moe_balance_loss`: the MoE balancing loss of this forward pass. :class:`DeepseekMoE` overwrites its
      ``aux_loss`` on every call, so after a looped pass (and the extra Jacobian step) it would only hold the last
      call. Here the recurrent blocks' losses are collected after every loop that records a gradient (the earlier,
      ``no_grad`` loops cannot be trained anyway) and averaged, then the prelude and coda losses (one call each, and
      never touched by the Jacobian step) are added: ``prelude + mean over gradient loops(recurrent) + coda``.

    Not in the paper/code; chosen here because the official code has no input injection: the injected prelude output
    ``e`` is held fixed (detached) inside the Jacobian step, just as the state is, so the penalty trains the loop map
    (the injection's ``A_bar``, ``B_bar`` and the recurrent blocks) and nothing before it.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__(vocab_size, model_cfg)
        cfg = model_cfg
        # 1. The penalty and whether it is on (the model switches it on after stars_start_fraction of training).
        self.jacobian_regularizer = LoopJacobianRegularizer(cfg.stars_power_iters)
        self.stars_coef = cfg.stars_coef
        self.penalty_active = True
        self.jacobian_penalty: torch.Tensor | None = None
        # 2. STARS' log-normal depths, or None to keep Parcae's per-sequence sampler.
        self.depth_sampler = (
            LogNormalDepthSampler(cfg.stars_log_normal_mu, cfg.stars_log_normal_sigma, cfg.stars_loop_min, cfg.stars_loop_max)
            if cfg.stars_loop_sampling == "log_normal"
            else None
        )
        # 3. The MoE layers, split into those called once (prelude, coda) and those called every loop.
        #    Plain lists: the layers are already registered as submodules through the blocks.
        self._recurrent_moe = [m for m in self.recurrent.modules() if isinstance(m, DeepseekMoE)]
        self._once_moe = [m for unit in (self.prelude, self.coda) for m in unit.modules() if isinstance(m, DeepseekMoE)]
        self._recurrent_balance: list[torch.Tensor] = []
        self._collect_balance = False
        self.moe_balance_loss: torch.Tensor | None = None
        logger.info(
            "STARS: coef={} power_iters={} start_fraction={} depth sampling={}",
            cfg.stars_coef, cfg.stars_power_iters, cfg.stars_start_fraction, cfg.stars_loop_sampling,
        )

    # ----- the forward pass: Parcae's, with hooks -----
    def encode(self, token_ids, attention_mask=None, document_ids=None, num_loops=None) -> torch.Tensor:
        """Parcae's :meth:`LoopedBackbone.encode`, then the balancing loss of the pass is assembled."""
        hidden = super().encode(token_ids, attention_mask, document_ids, num_loops)  # [B, S, D]
        self.moe_balance_loss = self._balance_loss(hidden)  # scalar
        return hidden

    def _loop_depths(self, batch_size: int, device, num_loops: int | None) -> torch.Tensor:
        """``[B]``: STARS' log-normal depth (one for the batch) in training when configured, else Parcae's."""
        if num_loops is None and self.training and self.depth_sampler is not None:
            return self.depth_sampler.sample(batch_size, device)
        return super()._loop_depths(batch_size, device, num_loops)

    def _recurrent_step(self, state, prelude_output, mask_args) -> torch.Tensor:
        """Parcae's step; during the loops of a training pass, the recurrent MoE losses of gradient loops are kept."""
        new_state = super()._recurrent_step(state, prelude_output, mask_args)  # [B, S, D]
        if self._collect_balance and torch.is_grad_enabled() and self._recurrent_moe:
            self._recurrent_balance.append(torch.stack([m.aux_loss for m in self._recurrent_moe]).sum())
        return new_state

    def _run_loops(self, state, prelude_output, depths, mask_args) -> tuple[torch.Tensor, torch.Tensor]:
        """Parcae's loops (collecting the balancing loss), then the Jacobian penalty at the final state ``h_T``.

        Parcae's ``_run_loops`` returns ``(state, recurrent_balance)``; the pair is passed through unchanged.
        """
        # 1. The real loops: only these count for the balancing loss.
        self._recurrent_balance = []
        self._collect_balance = self.training
        try:
            state, recurrent_balance = super()._run_loops(state, prelude_output, depths, mask_args)  # [B, S, D], []
        finally:
            self._collect_balance = False
        # 2. The penalty of one more step from h_T (it calls the recurrent blocks again, outside the collection).
        self.jacobian_penalty = self._jacobian_penalty(state, prelude_output, mask_args)
        return state, recurrent_balance

    # ----- the two extra losses -----
    def penalty_enabled(self) -> bool:
        """Whether this forward pass computes the Jacobian penalty."""
        return self.training and self.penalty_active and self.stars_coef > 0 and torch.is_grad_enabled()

    def _jacobian_penalty(self, state, prelude_output, mask_args) -> torch.Tensor | None:
        """``||v^T J||^2`` of ``h -> R(A_bar h + B_bar e)`` at ``state``, or ``None`` when it is off."""
        if not self.penalty_enabled():
            return None
        parent_step = super()._recurrent_step  # Parcae's step: never adds to the balancing loss
        injected = prelude_output.detach()  # e held fixed, like the state (see the class docstring)
        return self.jacobian_regularizer(lambda h: parent_step(h, injected, mask_args), state)

    def _balance_loss(self, like: torch.Tensor) -> torch.Tensor:
        """``prelude + mean over gradient loops(recurrent) + coda`` balancing loss; zero outside training or without MoE."""
        zero = like.new_zeros((), dtype=torch.float32)
        if not self.training:
            return zero
        total = zero
        for layer in self._once_moe:
            if layer.aux_loss is not None:
                total = total + layer.aux_loss
        if self._recurrent_balance:
            total = total + torch.stack(self._recurrent_balance).mean()
        return total
