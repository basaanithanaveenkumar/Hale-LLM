"""The Tiny Recursive Model as a causal language model (Jolicoeur-Martineau 2025, arXiv 2510.04871)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.looped_trm.halting_head import HaltingHead
from hale_llm.nn.looped_trm.tiny_recursive_network import TinyRecursiveNetwork
from hale_llm.nn.looped_trm.truncated_normal import init_trm_weights, trunc_normal_init_
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.positional import build_positional_encoding


class TRMBackbone(nn.Module):
    """Token ids, the carried answer ``y`` and latent ``z`` -> the next ``(y, z)``, next-token logits and halt logits.

    One supervision step (official ``TinyRecursiveReasoningModel_ACTV1_Inner.forward``, paper Fig. 3)::

        x = sqrt(d) * embed(tokens)
        repeat T times (the first T - 1 under no_grad):            deep recursion
            repeat n times:  z = net(z, x + y)                     latent recursion: z = f(x + y + z)
            y = net(y, z)                                          answer update:    y = f(y + z)
        logits = lm_head(y), q_halt = halting(y);  carry (y, z) detached to the next step

    The deep-supervision loop over steps lives in the loss (training, with halting) and in :meth:`forward` (evaluation:
    always the full number of steps, as in the code). Causal adaptation: the blocks use causal attention and every
    position ``t`` has its own ``y_t``, ``z_t``, logits and halt logit, so nothing at ``t`` depends on later tokens.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.latent_steps = cfg.trm_latent_steps  # n
        self.recursions = cfg.trm_recursions  # T
        self.supervision_steps = cfg.trm_supervision_steps  # N_sup
        self.eval_supervision_steps = cfg.trm_eval_supervision_steps or cfg.trm_supervision_steps
        self.embed_scale = math.sqrt(cfg.d_model)  # the code multiplies the embeddings by sqrt(d)

        # 1. Positions, embedding, the ONE shared network, the LM head and the halting head.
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
        self.net = TinyRecursiveNetwork(cfg, self.positional)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.halting = HaltingHead(cfg.d_model)

        # 2. The initial answer and latent: two fixed vectors (std-1 truncated normal), shared by every position and
        #    sequence, saved with the model (code: H_init / L_init buffers, persistent=True; paper: y_init, z_init).
        self.register_buffer("y_init", torch.empty(cfg.d_model))
        self.register_buffer("z_init", torch.empty(cfg.d_model))

        # 3. Initialisation of the code: LeCun truncated normal for linears, std 1 / sqrt(d) for the embedding.
        init_trm_weights(self, embedding_std=1.0 / self.embed_scale)
        self.halting.reset_parameters()  # zero weight, bias -5 (after the generic init)
        trunc_normal_init_(self.y_init, std=1.0)
        trunc_normal_init_(self.z_init, std=1.0)
        if cfg.tie_embeddings:  # the paper found tying "led to a massive generalization drop"; nano.yaml turns it off
            self.lm_head.weight = self.token_emb.weight

        # 4. MoE balancing loss accumulated over every network call that records a gradient (see moe_balance_loss).
        self._balance_sum: torch.Tensor | None = None
        self._balance_calls = 0
        logger.info(
            "TRMBackbone: one net of {} post-norm blocks, n={} latent steps, T={} recursions, N_sup={} (eval {}), d_model={}",
            cfg.n_layers, self.latent_steps, self.recursions, self.supervision_steps, self.eval_supervision_steps, cfg.d_model,
        )

    @property
    def layers(self) -> list[nn.Module]:
        """The distinct blocks (the trainer's expert-load logging and the dry run read this)."""
        return list(self.net.layers)

    # ----- the MoE balancing loss across recursions -----
    def reset_balance_loss(self) -> None:
        """Start a new accumulation (the loss calls this before every supervision step)."""
        self._balance_sum, self._balance_calls = None, 0

    @property
    def moe_balance_loss(self) -> torch.Tensor:
        """Mean over the gradient-recording network calls of the summed per-layer balancing loss; zero if there were none.

        ``DeepseekMoE`` overwrites its ``aux_loss`` on every call, so reading it once after the forward pass would only
        balance the routing of the last call. Not in the paper/code (TRM is dense); chosen here as the mean so the
        coefficient means the same as for the plain MoE model.
        """
        if self._balance_sum is None or self._balance_calls == 0:
            return self.y_init.new_zeros(())
        return self._balance_sum / self._balance_calls

    def _call_net(self, state: torch.Tensor, injection: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        """One network call, recording its MoE balancing loss when it runs with gradient in training mode."""
        out = self.net(state, injection, mask_args)  # [B, S, D]
        if self.training and torch.is_grad_enabled():
            balance = auxiliary_loss(self.net)  # sum over this call's MoE layers (zero for the dense net)
            self._balance_sum = balance if self._balance_sum is None else self._balance_sum + balance
            self._balance_calls += 1
        return out

    # ----- the pieces of one supervision step -----
    def mask_args(self, token_ids, attention_mask=None, document_ids=None) -> tuple:
        """``(positions [S], key padding [B, S] | None, document mask [B, S, S] | None)`` for every block."""
        S = token_ids.size(1)
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        return positions, key_padding, document_mask

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """``x = sqrt(d) * embed(tokens)`` ``[B, S, D]`` (positions are added here only by a learned table; RoPE acts in attention)."""
        return self.positional.encode_embeddings(self.token_emb(token_ids)) * self.embed_scale  # [B, S, D]

    def initial_carry(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(y_init, z_init)`` broadcast to ``x``'s shape ``[B, S, D]``."""
        y = self.y_init.to(x.dtype).expand_as(x)  # [B, S, D]
        z = self.z_init.to(x.dtype).expand_as(x)  # [B, S, D]
        return y, z

    def latent_recursion(self, x, y, z, mask_args) -> tuple[torch.Tensor, torch.Tensor]:
        """Paper Fig. 3 ``latent_recursion``: n updates of ``z = net(z, x + y)``, then ``y = net(y, z)``."""
        for _ in range(self.latent_steps):
            z = self._call_net(z, x + y, mask_args)  # [B, S, D] latent reasoning
        y = self._call_net(y, z, mask_args)  # [B, S, D] refine the answer
        return y, z

    def deep_recursion(self, x, y, z, mask_args) -> tuple[torch.Tensor, torch.Tensor]:
        """Paper Fig. 3 ``deep_recursion``: T - 1 latent recursions without gradient, the last one with gradient.

        Returns the NEW ``(y, z)`` still attached to the graph of the last recursion; the caller reads the heads from
        ``y`` and detaches both before the next supervision step.
        """
        with torch.no_grad():
            for _ in range(self.recursions - 1):
                y, z = self.latent_recursion(x, y, z, mask_args)  # [B, S, D] each, no graph
        return self.latent_recursion(x, y, z, mask_args)  # [B, S, D] each, with graph

    def logits(self, y: torch.Tensor) -> torch.Tensor:
        """Next-token logits ``[B, S, V]`` read from the answer state ``y``."""
        return self.lm_head(y)

    def halt_logits(self, y: torch.Tensor) -> torch.Tensor:
        """Halt logits ``[B, S]`` read from ``y`` (paper: ``Q_head(y)``; per position here)."""
        return self.halting(y)

    # ----- evaluation / generation -----
    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        supervision_steps: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the logits of the last supervision step ``[B, S, V]``, with no halting.

        The code never halts at evaluation ("always use max steps ... for batching purposes"), so this runs
        ``supervision_steps`` (default ``trm_eval_supervision_steps``) full steps and reads the last answer.
        """
        steps = self.eval_supervision_steps if supervision_steps is None else supervision_steps
        if steps < 1:
            raise ValueError(f"supervision_steps={steps} must be at least 1")
        mask_args = self.mask_args(token_ids, attention_mask, document_ids)
        x = self.embed(token_ids)  # [B, S, D]
        y, z = self.initial_carry(x)  # [B, S, D] each
        for step in range(steps):
            y, z = self.deep_recursion(x, y, z, mask_args)  # [B, S, D] each
            if step < steps - 1:
                y, z = y.detach(), z.detach()  # the carry has no gradient between steps
        return self.logits(y)  # [B, S, V]
