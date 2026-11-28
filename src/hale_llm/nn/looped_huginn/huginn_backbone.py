"""Huginn: a decoder-only transformer with a recurrent-depth core (Geiping et al. 2025, arXiv 2502.05171)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.looped_huginn.build_sandwich_blocks import build_sandwich_blocks
from hale_llm.nn.looped_huginn.depth_sampler import LogNormalPoissonDepthSampler
from hale_llm.nn.looped_huginn.takase_init import init_takase, takase_std
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding


class HuginnBackbone(nn.Module):
    """``token ids -> logits`` through a prelude ``P``, a recurrent core ``R`` looped ``r`` times, and a coda ``C``.

    Paper Sec. 3.1-3.2 and ``RecurrentGPT`` / ``RavenForCausalLM`` in the official code::

        e   = P( gamma * E(x) )                          prelude: l_P sandwich blocks on the scaled embedding
        s_0 ~ TruncNormal(0, sigma_s^2)                  random initial state (sigma_s^2 = 2/5), per token
        s_i = R( A [s_{i-1}, e] )      i = 1 .. r        adapter A: R^{2h} -> R^h on the concatenation, then l_R blocks
        p   = head( n_f( C( n_f(s_r) ) ) )               coda: l_C blocks; the SAME final norm n_f is used twice

    Training draws ``r`` once per batch from a log-normal Poisson distribution and backpropagates through the last
    ``k`` loops only (:class:`LogNormalPoissonDepthSampler`). Evaluation runs a fixed ``r`` (``huginn_eval_recurrence``,
    default ``huginn_mean_recurrence``, as their code: ``n, k = mean_recurrence, 0``).

    The MoE balancing loss is collected here (:attr:`moe_balance_loss`), because every MoE layer overwrites its
    ``aux_loss`` on each call and the recurrent layers are called ``r`` times.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.n_prelude, self.n_recurrent, self.n_coda = (
            cfg.huginn_prelude_layers, cfg.huginn_recurrent_layers, cfg.huginn_coda_layers,
        )
        if self.n_prelude + self.n_recurrent + self.n_coda != cfg.n_layers:
            raise ValueError(
                f"huginn prelude + recurrent + coda = {self.n_prelude + self.n_recurrent + self.n_coda} blocks must equal "
                f"model.n_layers={cfg.n_layers}"
            )
        self.uses_moe = cfg.ffn_type == "moe"

        # 1. Positions (RoPE in the paper, base 50000 via model.rope_theta), embedding and its scale gamma.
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
        self.embed_scale = cfg.huginn_embed_scale if cfg.huginn_embed_scale is not None else math.sqrt(cfg.d_model)
        # 2. Prelude, adapter (2h -> h, no bias as in their config ``bias: false``), recurrent core, coda.
        self.prelude = build_sandwich_blocks(cfg, self.n_prelude, self.positional)
        self.adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.recurrent = build_sandwich_blocks(cfg, self.n_recurrent, self.positional)
        self.coda = build_sandwich_blocks(cfg, self.n_coda, self.positional)
        # 3. ``ln_f``: applied to the last state AND after the coda ("used twice" in raven_modeling_minimal.py).
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        # 4. Depth: one draw per batch in training, a fixed count in evaluation.
        self.sampler = LogNormalPoissonDepthSampler(
            cfg.huginn_mean_recurrence, cfg.huginn_backprop_depth, cfg.huginn_sampling, cfg.huginn_sampling_sigma
        )
        self.eval_recurrence = cfg.huginn_eval_recurrence or cfg.huginn_mean_recurrence

        # 5. The random initial state. Their "like-init": TruncNormal(0, sigma_h^2) at +-3 sigma_h, times gamma, which is
        #    sigma_s = sqrt(2/5) at the default gamma = sqrt(h).
        self.state_std = (
            cfg.huginn_state_std if cfg.huginn_state_std is not None else takase_std(cfg.d_model) * self.embed_scale
        )
        self.eval_state_mode = cfg.huginn_eval_state
        # Not in the paper / code (their evaluation draws fresh noise each call): a FIXED unit truncated-normal table
        # [max_length, h], so a validation loss does not move between calls and the logits of a prefix do not change
        # when tokens are appended (position t always gets row t). ``huginn_eval_state: random`` restores their
        # behaviour. Built on the CPU explicitly: the dry run builds models under the "meta" device.
        generator = torch.Generator(device="cpu").manual_seed(cfg.huginn_state_seed)
        table = torch.empty(cfg.max_length, cfg.d_model, device="cpu")
        nn.init.trunc_normal_(table, mean=0.0, std=1.0, a=-3.0, b=3.0, generator=generator)
        self.register_buffer("eval_state", table, persistent=False)

        # 6. Takase init with l = l_P + r_bar l_R + l_C effective layers, then tie the head to the embedding.
        self.effective_depth = self.n_prelude + self.n_recurrent * cfg.huginn_mean_recurrence + self.n_coda
        init_takase(self, self.layers, cfg.d_model, self.effective_depth)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        # The balancing loss of the last forward pass (zero when not MoE or not training).
        self.moe_balance_loss = torch.zeros(())
        logger.info(
            "HuginnBackbone: prelude={} recurrent={} (r_bar={}, k={}, {}) coda={} d_model={} effective depth={} gamma={:.2f}",
            self.n_prelude, self.n_recurrent, self.sampler.mean_recurrence, self.sampler.backprop_depth,
            self.sampler.mode, self.n_coda, cfg.d_model, self.effective_depth, self.embed_scale,
        )

    @property
    def layers(self) -> list[nn.Module]:
        """Every distinct transformer block once (the logger and the dry run's parameter count read this)."""
        return [*self.prelude, *self.recurrent, *self.coda]

    # ----- the forward pass -----
    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]``.

        ``num_loops`` forces the number of recurrent loops (training still backpropagates through the last ``k``).
        """
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")

        # 1. Scaled embedding gamma * E(x), and the masks every block needs.
        hidden = self.positional.encode_embeddings(self.token_emb(token_ids) * self.embed_scale)  # [B, S, D]
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        mask_args = (positions, key_padding, document_mask)

        # 2. Prelude: e = P(gamma E(x)). Its last sandwich norm already normalises e (no extra norm in their code).
        for block in self.prelude:
            hidden = block(hidden, *mask_args)
        embedded = hidden  # e: [B, S, D]

        # 3. How many loops (without / with gradient), and the random initial state s_0.
        no_grad_steps, grad_steps = self._loop_counts(num_loops)
        state = self._initial_state(B, S, embedded)  # [B, S, D]

        # 4. The recurrence, then the shared final norm n_f.
        state, recurrent_balance = self._iterate(state, embedded, no_grad_steps, grad_steps, mask_args)  # [B, S, D]
        hidden = self.norm(state)  # [B, S, D]

        # 5. Coda, then n_f again.
        for block in self.coda:
            hidden = block(hidden, *mask_args)
        self._collect_balance_loss(recurrent_balance)
        return self.norm(hidden)  # [B, S, D]

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to logits ``[B, S, vocab]`` (their ``logit_scale`` is 1 for the takase init)."""
        return self.lm_head(self.encode(token_ids, attention_mask, document_ids, num_loops))

    def _loop_counts(self, num_loops: int | None) -> tuple[int, int]:
        """``(loops without gradient, loops with gradient)``: drawn (training), forced, or fixed (evaluation).

        Evaluation runs all its loops under the caller's grad mode (their code: ``n = r_bar`` without gradient, ``k = 0``;
        identical under ``torch.no_grad``, and it lets a caller differentiate through test-time loops if it wants to).
        """
        if self.training:
            return self.sampler.split(num_loops) if num_loops is not None else self.sampler.sample()
        total = num_loops if num_loops is not None else self.eval_recurrence
        if total < 1:
            raise ValueError(f"num_loops={total} must be at least 1")
        return 0, total

    def _initial_state(self, batch_size: int, length: int, like: torch.Tensor) -> torch.Tensor:
        """``s_0`` ``[B, S, D]``: unit truncated normal (cut at +-3) times ``state_std``; fresh, or the fixed table."""
        if self.training or self.eval_state_mode == "random":
            noise = torch.empty(batch_size, length, like.size(-1), device=like.device)
            nn.init.trunc_normal_(noise, mean=0.0, std=1.0, a=-3.0, b=3.0)
        else:
            noise = self.eval_state[:length].to(like.device)[None].expand(batch_size, -1, -1)
        return (noise * self.state_std).to(like.dtype)

    def _core_step(self, state: torch.Tensor, embedded: torch.Tensor, mask_args) -> torch.Tensor:
        """One loop: ``s' = R( A [s, e] )``."""
        # 1. Concatenate the state and the embedded input, and project 2h -> h (the adapter).
        hidden = self.adapter(torch.cat([state, embedded], dim=-1))  # [B, S, 2D] -> [B, S, D]
        # 2. The recurrent sandwich blocks.
        for block in self.recurrent:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        return hidden

    def _iterate(self, state, embedded, no_grad_steps: int, grad_steps: int, mask_args):
        """Truncated backprop (Sec. 3.3): ``no_grad_steps`` loops without a graph, then ``grad_steps`` loops with one.

        Returns the final state ``[B, S, D]`` and the MoE balancing loss of the recurrent blocks averaged over the
        gradient loops (zero when not MoE or not training).
        """
        # 1. The early loops only move the state forward.
        with torch.no_grad():
            for _ in range(no_grad_steps):
                state = self._core_step(state, embedded, mask_args)  # [B, S, D]
        # 2. The last loops build the graph. The prelude still gets a gradient through e, which every loop reads.
        balance = embedded.new_zeros(())
        track = self.training and self.uses_moe
        for _ in range(grad_steps):
            state = self._core_step(state, embedded, mask_args)  # [B, S, D]
            if track:  # read now: the next loop overwrites every MoE layer's aux_loss
                balance = balance + auxiliary_loss(self.recurrent)
        return state, balance / max(grad_steps, 1)

    def _collect_balance_loss(self, recurrent_balance: torch.Tensor) -> None:
        """``moe_balance_loss = prelude + mean over gradient loops (recurrent) + coda``, each layer counted once.

        Not in the paper (Huginn is dense): averaging the recurrent term over the gradient loops gives the recurrent
        experts the same weight as in one plain pass, so ``moe_aux_loss_coef`` means the same as for the other variants.
        No-gradient loops are left out: a loss term there could not train the router anyway.
        """
        if self.training and self.uses_moe:
            self.moe_balance_loss = auxiliary_loss(self.prelude) + recurrent_balance + auxiliary_loss(self.coda)
        else:
            self.moe_balance_loss = recurrent_balance.new_zeros(())
