"""Parcae's looped backbone with the additive injection ``h_{t+1} = R(h_t + e)`` in place of the stable one."""

from __future__ import annotations

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.looped import LoopedBackbone
from hale_llm.nn.looped_additive.additive_injection import AdditiveInjection
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm


class AdditiveLoopedBackbone(LoopedBackbone):
    """``prelude -> (h + e -> recurrent blocks) x T -> coda``: the addition baseline of Parcae, as a clean ablation.

    Everything except the injection is inherited from :class:`LoopedBackbone`: the prelude / recurrent / coda split, the
    per-sequence Poisson depth, the truncated backprop through the last ``mu_bwd`` loops, the readout matrix, the weight
    init scaled by the effective depth and the fixed evaluation state. Only these three things change::

        e       = LN(P(s))              or P(s) when additive_prelude_norm is false (Yang et al.)
        h_0     ~ N(0, sigma^2)         or 0 when additive_state_init is "zero" (Yang et al.)
        h_{t+1} = R(h_t + e)            or LN'(R(h_t + e)) when additive_state_norm is true (Yang et al.'s ln_f inside f)

    The defaults keep Parcae's prelude norm (one of Parcae's own stabilisers) so that only the injection differs from
    the Parcae variant. ``LN'`` is a second norm with its own weights, shared by every loop, like Yang et al.'s ``ln_f``
    of the looped GPT-2. Geiping et al.'s "add" setting has no exact switch: their sandwich-normed blocks normalise
    ``e`` and the state already, and their ``ln_f`` runs once after the loop.

    MoE balancing: ``DeepseekMoE`` keeps only the loss of its LAST call, so after the forward pass the recurrent
    experts would only show the last loop's routing. This backbone therefore sums the recurrent unit's balancing loss
    after every loop that runs with a gradient and exposes ``moe_balance_loss`` = prelude + coda +
    (sum over gradient loops) / (number of gradient loops). The average is not in any of the sources (none of them use
    MoE); chosen here because it keeps the term on the same scale as the plain MoE model's whatever ``mu_bwd`` is, and
    loops without a gradient cannot be trained by it anyway. With mixed per-sequence depths, a sequence that has not
    started yet still goes through the recurrent blocks in every round (its output is then discarded by
    ``_run_loops``), so its tokens are routed and counted in that round's balancing statistics. Not in the sources;
    kept because ``DeepseekMoE`` computes its statistics over all tokens it sees and the
    routing of those tokens is real router behaviour on a valid input (``h_0 + e``), so balancing it is harmless.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__(vocab_size, model_cfg)
        cfg = model_cfg
        # 1. Swap the stable injection (A_bar, B_bar) for the parameter-free sum h + e (A_bar = B_bar = I).
        self.injection = AdditiveInjection()
        # 2. Parcae normalises the injected input, e = LN(P(s)); the other two sources inject the raw prelude output.
        if not cfg.additive_prelude_norm:
            self.prelude_norm = nn.Identity()
        # 3. Optional norm on the state after every loop (Yang et al.); norms start at weight 1, so no re-init is needed.
        self.state_norm = build_norm(cfg.norm_type, cfg.d_model) if cfg.additive_state_norm else nn.Identity()
        self.state_init = cfg.additive_state_init
        # 4. The balancing loss of the last forward pass (zero until one has run with MoE blocks in training mode).
        self.moe_balance_loss = torch.zeros(())
        self._loop_balance_sum: torch.Tensor | None = None
        self._gradient_loops = 0
        logger.info(
            "AdditiveLoopedBackbone: h_{{t+1}} = R(h_t + e), h_0={} prelude_norm={} state_norm={}",
            self.state_init, cfg.additive_prelude_norm, cfg.additive_state_norm,
        )

    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]``, and set :attr:`moe_balance_loss`."""
        # 1. Start a fresh balancing sum; _recurrent_step adds to it during the loops.
        self._loop_balance_sum = None
        self._gradient_loops = 0
        # 2. The inherited forward pass: prelude, loops (with this class's injection and step), readout, coda.
        hidden = super().encode(token_ids, attention_mask, document_ids, num_loops)  # [B, S, D]
        # 3. Prelude and coda ran once each, so their layers still hold this call's loss.
        balance = auxiliary_loss(self.prelude) + auxiliary_loss(self.coda)  # scalar
        if self._loop_balance_sum is not None:
            balance = balance + self._loop_balance_sum / self._gradient_loops  # mean over the gradient loops
        self.moe_balance_loss = balance
        return hidden

    def _initial_state(self, batch_size: int, length: int, like: torch.Tensor) -> torch.Tensor:
        """``h_0`` ``[B, S, D]``: zeros (Yang et al.), or Parcae's random state (fresh in training, fixed in evaluation)."""
        if self.state_init == "zero":
            return like.new_zeros(batch_size, length, like.size(-1))  # [B, S, D]
        return super()._initial_state(batch_size, length, like)  # [B, S, D]

    def _recurrent_step(self, state: torch.Tensor, prelude_output: torch.Tensor, mask_args) -> torch.Tensor:
        """One loop: ``h' = R(h + e)`` (then the optional state norm), and record the recurrent experts' balancing loss."""
        # 1. h + e through the recurrent blocks (the inherited step calls self.injection, i.e. the addition).
        hidden = super()._recurrent_step(state, prelude_output, mask_args)  # [B, S, D]
        # 2. Optional norm of the new state.
        hidden = self.state_norm(hidden)  # [B, S, D]
        # 3. Loops without a gradient (truncated backprop) cannot be trained by the balancing loss, so they are skipped.
        if self.training and torch.is_grad_enabled():
            loss = auxiliary_loss(self.recurrent)  # scalar, this loop's routing only
            self._loop_balance_sum = loss if self._loop_balance_sum is None else self._loop_balance_sum + loss
            self._gradient_loops += 1
        return hidden
