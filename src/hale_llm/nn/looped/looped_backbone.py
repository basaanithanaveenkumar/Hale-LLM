"""A decoder-only transformer whose middle layers are looped (Parcae, arXiv 2604.12946)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks import build_blocks
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding, scale_residual_outputs
from hale_llm.nn.looped.recurrence_sampler import RecurrenceSampler
from hale_llm.nn.looped.stable_injection import StableInjection
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding


def split_layers(model_cfg) -> tuple[int, int, int]:
    """Return ``(prelude, recurrent, coda)`` block counts.

    Either all three come from the config, or none of them do and we split ``n_layers`` in thirds
    (the paper loops "the middle third"). The counts must add up to ``n_layers`` so the looped model
    has the same number of distinct blocks, and therefore parameters, as the plain one.
    """
    prelude, recurrent, coda = model_cfg.loop_prelude_layers, model_cfg.loop_recurrent_layers, model_cfg.loop_coda_layers
    if prelude is None and recurrent is None and coda is None:
        edge = max(1, model_cfg.n_layers // 3)
        prelude, recurrent, coda = edge, model_cfg.n_layers - 2 * edge, edge
    if None in (prelude, recurrent, coda):
        raise ValueError("set all of loop_prelude_layers, loop_recurrent_layers and loop_coda_layers, or none of them")
    if min(prelude, recurrent, coda) < 1:
        raise ValueError(f"every unit needs at least one block, got prelude={prelude} recurrent={recurrent} coda={coda}")
    if prelude + recurrent + coda != model_cfg.n_layers:
        raise ValueError(
            f"prelude + recurrent + coda = {prelude + recurrent + coda} blocks must equal model.n_layers={model_cfg.n_layers}, "
            "so that the looped model has the same number of distinct blocks as the plain one"
        )
    return prelude, recurrent, coda


class LoopedBackbone(nn.Module):
    """``token ids -> hidden states -> logits`` with a prelude, a looped recurrent unit and a coda.

    The forward pass, in the paper's notation (Algorithm 1)::

        e   = LayerNorm(prelude(embedding(tokens)))      # computed once, fed into every loop
        h_0 = random noise                               # the starting state
        h_t = recurrent_blocks(A_bar * h_{t-1} + B_bar * e)    for t = 1 .. T
        out = coda(C @ h_T)                              # then final norm and the output head

    The transformer blocks already add their input back onto their output (residual connection), so
    ``recurrent_blocks(A_bar*h + B_bar*e)`` is the same thing as the paper's
    ``A_bar*h + B_bar*e + R_bar(h, e)``: the injected input is the "identity" part, the blocks add ``R_bar``.

    While training, every sequence gets its own loop count ``T`` and we only backpropagate through the last
    ``mu_bwd`` loops (Algorithm 2, see :meth:`_run_loops`). While evaluating, every sequence loops
    ``loop_eval_recurrence`` times (default ``loop_mean_recurrence``) from a fixed starting state, so a
    validation loss comes out the same every time it is computed.

    After a training forward pass with MoE blocks, ``moe_balance_loss`` holds the expert load-balancing loss
    (see :meth:`_collect_balance_loss`); in evaluation it is ``None``.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.n_prelude, self.n_recurrent, self.n_coda = split_layers(cfg)
        self.moe_balance_loss: torch.Tensor | None = None

        # 1. Positions, token embedding and output head are the same as in the plain backbone.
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

        # 2. The three units are built by the same block factory as everywhere else, so the FFN type
        #    (dense or MoE), the norms and RoPE all work unchanged.
        self.prelude = build_blocks(cfg, self.n_prelude, self.positional)
        self.prelude_norm = build_norm(cfg.norm_type, cfg.d_model)  # the LayerNorm in e = LN(P(s)); paper Sec. 4.1 and App. J
        self.injection = StableInjection(cfg.d_model, cfg.loop_decay_init)
        self.recurrent = build_blocks(cfg, self.n_recurrent, self.positional)
        self.readout = nn.Parameter(torch.eye(cfg.d_model))  # the paper's C matrix, between the loops and the coda
        self.coda = build_blocks(cfg, self.n_coda, self.positional)
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        # 3. How many loops to run.
        self.sampler = RecurrenceSampler(cfg.loop_mean_recurrence, cfg.loop_mean_backprop, cfg.loop_sampling)
        self.eval_recurrence = cfg.loop_eval_recurrence or cfg.loop_mean_recurrence

        # 4. The random starting state. Its std follows the paper's "like-init" choice: the same size as a
        #    freshly initialised embedding, sqrt(2 / (5 d)).
        self.state_std = cfg.loop_state_std if cfg.loop_state_std is not None else math.sqrt(2.0 / (5.0 * cfg.d_model))
        # In evaluation we do NOT draw new noise on every call. The paper samples h_0 at inference too, but a fixed
        # draw from the same distribution is just as valid and keeps two things true: validation loss does not jitter
        # between calls, and the logits of a prefix do not change when more tokens are appended (position t always
        # starts from the same noise, whatever the prompt length). So it is one fixed [max_length, d] table.
        # It is built on the CPU on purpose: the dry run builds models on the "meta" device.
        generator = torch.Generator(device="cpu").manual_seed(cfg.loop_state_seed)
        self.register_buffer(
            "eval_state", torch.randn(cfg.max_length, cfg.d_model, generator=generator, device="cpu"), persistent=False
        )

        self._init_weights(cfg)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        logger.info(
            "LoopedBackbone: prelude={} recurrent={} (x mu_rec={}, mu_bwd={}, {}) coda={} d_model={} A_bar0={}",
            self.n_prelude, self.n_recurrent, self.sampler.mean_recurrence, self.sampler.mean_backprop,
            self.sampler.mode, self.n_coda, cfg.d_model, cfg.loop_decay_init,
        )

    @property
    def layers(self) -> list[nn.Module]:
        """Every distinct transformer block once (the logger and the dry run's parameter count read this)."""
        return [*self.prelude, *self.recurrent, *self.coda]

    def _init_weights(self, cfg) -> None:
        """GPT-2 style init, with the residual outputs scaled for the *effective* depth.

        Linears and embeddings start at N(0, 0.02). The recurrent blocks run about ``mu_rec`` times, so the
        residual stream really passes through ``prelude + recurrent * mu_rec + coda`` blocks. Each block adds to
        the stream, so we shrink what every block writes by ``1 / sqrt(2 * effective_depth)``; otherwise the
        stream would grow with the number of loops. The injection parameters are left alone.
        """
        init_linear_and_embedding(self)
        effective_depth = self.n_prelude + self.n_recurrent * self.sampler.mean_recurrence + self.n_coda
        residual_std = 0.02 / math.sqrt(2 * effective_depth)
        for block in self.layers:
            scale_residual_outputs(block, residual_std)

    # ----- the forward pass -----
    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]``.

        ``num_loops`` makes every sequence loop exactly that many times, even in training mode. Without it,
        training draws a depth per sequence and evaluation uses ``loop_eval_recurrence``.
        """
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")
        if num_loops is not None and num_loops < 1:
            raise ValueError(f"num_loops={num_loops} must be at least 1")

        # 1. Tokens to vectors, and the masks that every block needs.
        hidden = self.positional.encode_embeddings(self.token_emb(token_ids))  # [B, S, D]
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        mask_args = (positions, key_padding, document_mask)

        # 2. Prelude, then the LayerNorm that gives e, the input injected into every loop.
        for block in self.prelude:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        prelude_output = self.prelude_norm(hidden)  # e: [B, S, D]

        # 3. How many loops each sequence makes, and the random starting state h_0.
        depths = self._loop_depths(B, token_ids.device, num_loops)  # [B]
        state = self._initial_state(B, S, prelude_output)  # [B, S, D]

        # 4. The loops, then the readout matrix C and the coda. The recurrent blocks' balance loss (if any) is
        #    collected inside the loops, because every loop overwrites it.
        state, recurrent_balance = self._run_loops(state, prelude_output, depths, mask_args)  # [B, S, D]
        hidden = state @ self.readout.t()  # [B, S, D]
        for block in self.coda:
            hidden = block(hidden, *mask_args)  # [B, S, D]

        self.moe_balance_loss = self._collect_balance_loss(recurrent_balance) if self.training else None
        return self.norm(hidden)  # [B, S, D]

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to logits ``[B, S, vocab]``."""
        return self.lm_head(self.encode(token_ids, attention_mask, document_ids, num_loops))

    def _loop_depths(self, batch_size: int, device, num_loops: int | None) -> torch.Tensor:
        """The loop count ``T`` of each sequence, ``[B]``: forced, drawn per sequence (training) or fixed (evaluation)."""
        if num_loops is not None:
            return torch.full((batch_size,), num_loops, dtype=torch.long, device=device)
        if self.training:
            return self.sampler.sample(batch_size, device)
        return torch.full((batch_size,), self.eval_recurrence, dtype=torch.long, device=device)

    def _initial_state(self, batch_size: int, length: int, like: torch.Tensor) -> torch.Tensor:
        """The starting state ``h_0 ~ N(0, sigma^2)``, ``[B, S, D]``: fresh noise in training, a fixed table in evaluation."""
        if self.training:
            noise = torch.randn(batch_size, length, like.size(-1), device=like.device)
        else:
            noise = self.eval_state[:length].to(like.device)[None].expand(batch_size, -1, -1)
        return (noise * self.state_std).to(like.dtype)

    def _recurrent_step(self, state: torch.Tensor, prelude_output: torch.Tensor, mask_args) -> torch.Tensor:
        """One loop: mix the state with ``e`` through the stable injection, then run the recurrent blocks."""
        hidden = self.injection(state, prelude_output)  # A_bar*h + B_bar*e: [B, S, D]
        for block in self.recurrent:
            hidden = block(hidden, *mask_args)  # the blocks add R_bar on top: [B, S, D]
        return hidden

    def _run_loops(self, state, prelude_output, depths: torch.Tensor, mask_args):
        """Run the loops (Algorithm 2 of the paper). Returns ``(final_state, balance_loss_of_the_recurrent_blocks)``.

        Every sequence ``i`` wants its own number of loops ``T_i``, but a batch is one tensor. So all sequences
        run for ``T_max = max(T_i)`` rounds, and a sequence that needs fewer simply waits at the start:
        it skips the first ``wait_i = T_max - T_i`` rounds with its state still at ``h_0``. That way every
        sequence finishes in the same round, and the rounds with a gradient are the *last* loops of every sequence.

        For round ``t = 0 .. T_max - 1``::

            t <  wait_i                    this sequence has not started: keep h_0
            wait_i <= t < grad_from        update the state, but without a gradient
            t >= grad_from                 update the state, with a gradient   (grad_from = T_max - mu_bwd)

        Example: ``T = [3, 5]``, ``mu_bwd = 2``. ``T_max = 5`` so ``wait = [2, 0]`` and ``grad_from = 3``.
        Sequence 0 sits out rounds 0-1, loops in rounds 2-4 (gradient in 3-4). Sequence 1 loops in rounds 0-4
        (gradient in 3-4).

        The MoE balance loss: each run of a recurrent MoE layer overwrites the layer's ``aux_loss``, so we read it
        after every round that has a gradient and return the mean over those rounds (``None`` if there is no MoE
        layer, or when not training).
        """
        t_max = int(depths.max())
        wait = t_max - depths  # [B]
        # Truncated backprop is a training thing; in evaluation we leave the caller's grad mode alone.
        grad_from = t_max - self.sampler.mean_backprop if self.training else 0
        some_sit_out = bool((wait > 0).any())  # False when all depths are equal, then no masking is needed
        balance_per_round: list[torch.Tensor] = []

        for t in range(t_max):
            if t < grad_from:
                with torch.no_grad():  # early loops only move the state forward
                    new_state = self._recurrent_step(state, prelude_output, mask_args)  # [B, S, D]
            else:
                new_state = self._recurrent_step(state, prelude_output, mask_args)  # [B, S, D]
                if self.training:
                    balance_per_round.append(auxiliary_loss(self.recurrent))

            if some_sit_out:
                started = (t >= wait)[:, None, None]  # [B, 1, 1]
                new_state = torch.where(started, new_state, state)  # sequences that have not started keep h_0
            state = new_state

        balance = torch.stack(balance_per_round).mean() if balance_per_round else None
        return state, balance

    def _collect_balance_loss(self, recurrent_balance: torch.Tensor | None) -> torch.Tensor:
        """Expert load-balancing loss of the whole model for the current training step.

        The prelude and the coda run once, so their layers' ``aux_loss`` is read as it is. The recurrent layers run
        once per loop, so we use the mean over the loops that get a gradient. That keeps the scale comparable to the
        plain model, where each layer contributes one value, whatever the number of loops.
        """
        total = auxiliary_loss(self.prelude) + auxiliary_loss(self.coda)
        if recurrent_balance is not None:
            total = total + recurrent_balance
        return total
