"""A decoder-only transformer whose whole stack is looped, with a learned exit gate (Ouro, arXiv 2510.25741).

Reimplemented from the paper and from the official HF ``ByteDance/Ouro-1.4B`` ``modeling_ouro.py`` (Apache-2.0); no
code was copied from it.
"""

from __future__ import annotations

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding
from hale_llm.nn.looped_ouro.build_sandwich_blocks import build_sandwich_blocks
from hale_llm.nn.looped_ouro.exit_distribution import q_exit_steps
from hale_llm.nn.looped_ouro.exit_gate import ExitGate
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding

EXIT_MODES = ("q_exit", "fixed")


class OuroBackbone(nn.Module):
    """``token ids -> T_max recurrent steps of the same stack -> per-step hidden states, gate logits and logits``.

    Official code (``OuroModel.forward`` / ``OuroForCausalLM.forward``)::

        h = emb(tokens)
        for t in 1 .. T_max:
            h = blocks(h)                 all n_layers sandwich-norm blocks, the SAME weights at every step
            h = norm(h)                   the final norm, applied after EVERY step; the normed h is the next step's input
            h_t = h ;  g_t = gate(h_t)    per-step hidden state and gate logit, lambda_t = sigmoid(g_t)
        logits_t = lm_head(h_t)           one shared LM head, applied to every step

    Note the normed state is fed back into the next step (``hidden_states = self.norm(hidden_states)`` inside the loop
    of the official code); the paper's Eq. 1 writes ``lmhead o M^L o ... o M^L o emb`` and leaves the norm implicit.

    Inference picks one step per token (:meth:`forward`): Q-exit (the first step whose exit CDF reaches ``q``) or a
    fixed step. :meth:`next_token_logits` does the same for the last position only and STOPS looping once every row has
    exited, which is where early exit saves compute during generation.

    Every step runs with gradient (Ouro backpropagates through all ``T_max`` steps; there is no truncation). The MoE
    balancing loss of every step is collected and averaged into :attr:`moe_balance_loss`.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.n_layers = cfg.n_layers
        self.max_steps = cfg.ouro_max_steps
        self.exit_mode = cfg.ouro_exit_mode
        self.exit_threshold = cfg.ouro_exit_threshold
        # 1-based (1..T_max); the official ``exit_at_step`` argument is 0-based (0..T_max - 1).
        self.exit_step = cfg.ouro_max_steps if cfg.ouro_exit_step is None else cfg.ouro_exit_step

        # 1. Positions and the token embedding (RoPE by default, as in Ouro).
        self.positional = build_positional_encoding(
            cfg.pos_encoding,
            d_model=cfg.d_model,
            max_length=cfg.max_length,
            head_dim=cfg.d_model // cfg.n_heads,
            rope_theta=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            rope_scaling_factor=cfg.rope_scaling_factor,
            rope_original_length=cfg.rope_original_length,
        )
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        # 2. The one stack of blocks that every step reuses, and the final norm applied after every step.
        self.layers = build_sandwich_blocks(cfg, cfg.n_layers, self.positional)
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        # 3. The exit gate and the LM head, both shared by all steps.
        self.gate = ExitGate(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        # 4. The MoE balancing loss of the last forward pass, averaged over its gradient steps (zero otherwise).
        self.moe_balance_loss = torch.zeros(())

        # Official init (HF PreTrainedModel._init_weights with initializer_range = 0.02): every Linear and Embedding at
        # N(0, 0.02), biases at 0 (so lambda starts at 0.5), norms at 1. No depth-scaled residual init, as in the code.
        init_linear_and_embedding(self)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        logger.info(
            "OuroBackbone: {} sandwich blocks x T_max={} steps, d_model={}, ffn={}, exit={} (q={}, fixed step={})",
            cfg.n_layers, self.max_steps, cfg.d_model, cfg.ffn_type, self.exit_mode, self.exit_threshold, self.exit_step,
        )

    # ----- one step of the loop -----
    def _embed(self, token_ids, attention_mask, document_ids):
        """Token vectors ``[B, S, D]`` and the ``(positions, key_padding, document_mask)`` every block needs."""
        S = token_ids.size(1)
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")
        hidden = self.positional.encode_embeddings(self.token_emb(token_ids))  # [B, S, D]
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        return hidden, (positions, key_padding, document_mask)

    def _step(self, hidden: torch.Tensor, mask_args) -> torch.Tensor:
        """One recurrent step: every block once, then the final norm. ``[B, S, D]`` in and out."""
        for block in self.layers:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        return self.norm(hidden)  # [B, S, D]

    def _check_steps(self, num_steps: int | None) -> int:
        steps = self.max_steps if num_steps is None else num_steps
        if not 1 <= steps <= self.max_steps:
            raise ValueError(f"num_steps={steps} must be between 1 and T_max={self.max_steps}")
        return steps

    # ----- all steps (training, evaluation) -----
    def run_steps(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Run ``num_steps`` (default ``T_max``) steps over every position.

        Returns the per-step normed hidden states (a list of ``[B, S, D]``) and the gate logits ``[T, B, S]``.
        """
        steps = self._check_steps(num_steps)
        hidden, mask_args = self._embed(token_ids, attention_mask, document_ids)  # [B, S, D]
        states, gate_logits, balance = [], [], []
        for _ in range(steps):
            hidden = self._step(hidden, mask_args)  # h_t: [B, S, D]
            states.append(hidden)
            gate_logits.append(self.gate(hidden))  # g_t: [B, S]
            # DeepseekMoE overwrites its aux_loss on every call: collect it now, or only the last step would be balanced.
            if self.training and torch.is_grad_enabled():
                balance.append(auxiliary_loss(self.layers))  # scalar
        self.moe_balance_loss = torch.stack(balance).mean() if balance else hidden.new_zeros(())
        return states, torch.stack(gate_logits)  # list of T x [B, S, D], [T, B, S]

    def step_logits(self, state: torch.Tensor) -> torch.Tensor:
        """The shared LM head on one step's hidden state: ``[B, S, D] -> [B, S, V]``."""
        return self.lm_head(state)

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        exit_mode: str | None = None,
        exit_threshold: float | None = None,
        exit_step: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the logits ``[B, S, V]`` of the step each token exits at.

        ``fixed``: every token exits at ``exit_step``, 1-based (only that many steps are run; the official
        ``exit_at_step`` is 0-based, so its ``exit_at_step = k`` is our ``exit_step = k + 1``). ``q_exit``: all ``T_max`` steps are
        run and each token takes the hidden state of its first step with ``CDF >= q`` (as the official code does for a
        whole sequence; per-token exits cannot skip work here because later tokens attend to every step's states).
        """
        mode = exit_mode or self.exit_mode
        if mode not in EXIT_MODES:
            raise ValueError(f"exit_mode={mode!r} must be one of {EXIT_MODES}")
        if mode == "fixed":
            step = self.exit_step if exit_step is None else exit_step  # 1-based; 0 is rejected, not "unset"
            states, _ = self.run_steps(token_ids, attention_mask, document_ids, step)
            return self.step_logits(states[-1])  # [B, S, V]

        # Q-exit: choose a step per token, then gather that step's state.
        states, gate_logits = self.run_steps(token_ids, attention_mask, document_ids)  # T x [B, S, D], [T, B, S]
        threshold = self.exit_threshold if exit_threshold is None else exit_threshold
        exit_index = q_exit_steps(gate_logits, threshold)  # [B, S], 0-based
        stacked = torch.stack(states)  # [T, B, S, D]
        index = exit_index[None, :, :, None].expand(1, -1, -1, stacked.size(-1))  # [1, B, S, D]
        chosen = torch.gather(stacked, 0, index).squeeze(0)  # [B, S, D]
        return self.step_logits(chosen)  # [B, S, V]

    # ----- generation: the last position only, with real early exit -----
    @torch.no_grad()
    def next_token_logits(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        exit_mode: str | None = None,
        exit_threshold: float | None = None,
        exit_step: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the LAST position ``[B, V]`` and the 1-based step each row exited at ``[B]``.

        The prefix is recomputed from scratch every call (no KV cache, like the other samplers of the repo), so the
        loop can stop as soon as every row's last token has exited: steps after the exit are never run. The result is
        identical to ``forward(...)[:, -1]``.
        """
        mode = exit_mode or self.exit_mode
        if mode not in EXIT_MODES:
            raise ValueError(f"exit_mode={mode!r} must be one of {EXIT_MODES}")
        threshold = self.exit_threshold if exit_threshold is None else exit_threshold
        fixed_step = self.exit_step if exit_step is None else exit_step  # 1-based
        steps = self._check_steps(fixed_step) if mode == "fixed" else self.max_steps
        hidden, mask_args = self._embed(token_ids, attention_mask, None)  # [B, S, D]
        B = token_ids.size(0)
        chosen = hidden.new_zeros(B, hidden.size(-1))  # [B, D]
        exited_at = torch.full((B,), steps, dtype=torch.long, device=token_ids.device)  # [B]
        done = torch.zeros(B, dtype=torch.bool, device=token_ids.device)  # [B]
        log_survival = hidden.new_zeros(B)  # log S_t of the last position, [B]
        for t in range(steps):
            # 1. One more step over the whole prefix; keep the last position.
            hidden = self._step(hidden, mask_args)  # [B, S, D]
            last = hidden[:, -1]  # [B, D]
            # 2. Does this row exit now? Fixed mode: at the last step run. Q-exit: CDF(t) = 1 - S_t >= q (1 at T_max).
            if t == steps - 1:
                exits = ~done  # [B]
            elif mode == "fixed":
                continue  # not at the fixed step yet
            else:
                log_survival = log_survival + torch.nn.functional.logsigmoid(-self.gate(last))  # [B]
                exits = ~done & (-torch.expm1(log_survival) >= threshold)  # [B]
            chosen = torch.where(exits[:, None], last, chosen)  # [B, D]
            exited_at = torch.where(exits, torch.full_like(exited_at, t + 1), exited_at)  # [B]
            done = done | exits
            # 3. Stop as soon as every row has its exit.
            if bool(done.all()):
                break
        return self.step_logits(chosen), exited_at  # [B, V], [B]
