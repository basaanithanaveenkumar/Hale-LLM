"""A decoder-only transformer whose whole stack is looped (Fully Looped Transformer, arXiv 2605.18797)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks import build_blocks
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding, scale_residual_outputs
from hale_llm.nn.looped_fully_looped.injected_block import injected_block_forward
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding

SUPERVISED_LOOPS = ("end", "few", "step")


def supervised_loop_indices(num_loops: int, mode: str) -> list[int]:
    """0-based loops whose output the training loss reads (the official code's ``loss_type``).

    ``"end"``: the last loop only (paper Sec. 4.3, "supervising only the last step"). ``"few"``: loops ``2K//3 .. K-1`` (about the last third),
    ``range(2K // 3, K)`` exactly as ``few_steps`` in ``nanochat/gpt.py``. ``"step"``: every loop.
    """
    if mode == "end":
        return [num_loops - 1]
    if mode == "few":
        return list(range(2 * num_loops // 3, num_loops))
    if mode == "step":
        return list(range(num_loops))
    raise ValueError(f"supervised loops mode {mode!r} must be one of {SUPERVISED_LOOPS}")


class FullyLoopedBackbone(nn.Module):
    """``token ids -> logits`` with ALL ``n_layers`` blocks shared and run ``K`` times (official ``model_type="FLT"``).

    Layout (paper Sec. 4, Eq. 1-3; ``GPT.forward`` branch ``"FLT"`` of the official ``nanochat/gpt.py``)::

        x_0 = norm(embedding(tokens))                       computed once
        h   = None
        for t = 1 .. K:
            z = x_0                                         every loop restarts its residual stream from x_0
            for l = 1 .. L:
                t == 1:  z = Block_l(z)                     plain causal self-attention
                t >  1:  z = z + Attn_l(Q=norm(h), K=V=norm(z));  z = z + FFN_l(norm(z))     Attention Injection
            h = norm(z)                                     h_L^(t): the loop output, fed to EVERY layer of loop t+1
        logits = lm_head(h)                                 of the last loop (or of several loops for the loss)

    "Fully Looped Architecture" (Sec. 4.1) is the fact that ``h_L^(t-1)`` reaches every layer of loop ``t``, not only
    the first. Gradients flow through all ``K`` loops (no truncation; the official activation-offload option only
    saves memory). Training uses a fixed ``K`` (``fully_looped_num_loops``); evaluation uses
    ``fully_looped_eval_loops`` (default ``K``), and ``num_loops`` forces another depth, as the paper's test-time
    budget evaluation does (Sec. 5.4: gains within the trained range, unpredictable beyond it).
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length

        # 1. Positions, embedding and head: the same as the plain backbone.
        self.positional = build_positional_encoding(
            cfg.pos_encoding,
            d_model=cfg.d_model,
            max_length=cfg.max_length,
            head_dim=cfg.d_model // cfg.n_heads,
            rope_theta=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            rope_original_length=cfg.rope_original_length,
            rope_scaling_factor=cfg.rope_scaling_factor,
        )
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        # 2. x_0 = norm(embedding): the official code normalises the embedding before every loop (nanochat's
        #    "norm after token embedding"); it is the same tensor each loop, so it is computed once here.
        self.embedding_norm = build_norm(cfg.norm_type, cfg.d_model)
        # 3. The L shared blocks (named `layers` like the plain backbone: the dry run and the logger read it).
        self.layers = build_blocks(cfg, cfg.n_layers, self.positional)
        # 4. h = norm(z): the loop output. The same norm feeds the next loop's queries and the lm_head, as in the code.
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        # 5. How many loops, and which loops the training loss reads.
        self.num_loops = cfg.fully_looped_num_loops
        self.eval_loops = cfg.fully_looped_eval_loops or cfg.fully_looped_num_loops
        self.supervised_loops = cfg.fully_looped_supervised_loops
        self.uses_moe = cfg.ffn_type == "moe"
        # Balancing loss of the mixture of experts, averaged over the loops of the last forward (see encode_loops).
        self.moe_balance_loss = torch.zeros(())

        self._init_weights(cfg.n_layers)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        logger.info(
            "FullyLoopedBackbone: layers={} x loops={} (eval {}, supervised={}) d_model={} ffn={}",
            cfg.n_layers, self.num_loops, self.eval_loops, self.supervised_loops, cfg.d_model, cfg.ffn_type,
        )

    def _init_weights(self, n_layers: int) -> None:
        """GPT-2 style, residual writers scaled by ``1 / sqrt(2 * n_layers)``.

        Not in the paper/code; chosen here because it is this repo's standard init. The official code uses nanochat's
        init (zero output projections, embedding N(0, 1), lm_head N(0, 0.001)). The depth used for the scaling is
        ``n_layers``, NOT ``n_layers * K``: every loop restarts its residual stream from ``x_0``, so one stream only
        ever receives ``2 * n_layers`` residual writes.
        """
        init_linear_and_embedding(self)
        residual_std = 0.02 / math.sqrt(2 * n_layers)
        for block in self.layers:
            scale_residual_outputs(block, residual_std)

    # ----- the forward pass -----
    def encode_loops(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> list[torch.Tensor]:
        """``token_ids`` ``[B, S]`` to the loop outputs ``h`` ``[B, S, D]`` the loss reads; the last entry is the last loop.

        In training these are the loops chosen by ``fully_looped_supervised_loops``; in evaluation only the last loop.
        ``num_loops`` overrides the configured depth (training or evaluation). Also sets :attr:`moe_balance_loss`.
        """
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")
        loops = num_loops if num_loops is not None else (self.num_loops if self.training else self.eval_loops)
        if loops < 1:
            raise ValueError(f"num_loops={loops} must be at least 1")
        supervised = set(supervised_loop_indices(loops, self.supervised_loops if self.training else "end"))

        # 1. x_0 = norm(embedding (+ position table if the scheme has one)), and the masks every block needs.
        embedded = self.positional.encode_embeddings(self.token_emb(token_ids))  # [B, S, D]
        loop_input = self.embedding_norm(embedded)  # x_0: [B, S, D]
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        mask_args = (positions, key_padding, document_mask)

        # 2. The loops: each restarts from x_0; from loop 2 on every block takes its query from the last loop output.
        previous = None  # h_L^(t-1): [B, S, D] after the first loop
        outputs = []
        balance_losses = []
        for t in range(loops):
            hidden = loop_input  # z_0^(t) = x_0: [B, S, D]
            for block in self.layers:
                if previous is None:
                    hidden = block(hidden, *mask_args)  # [B, S, D]
                else:
                    hidden = injected_block_forward(block, hidden, previous, *mask_args)  # [B, S, D]
            # Every loop has a gradient, so the balancing loss of every loop is collected (DeepseekMoE overwrites its
            # aux_loss on each call, so it must be read now, before the next loop).
            if self.uses_moe and self.training:
                balance_losses.append(auxiliary_loss(self.layers))  # scalar
            previous = self.norm(hidden)  # h_L^(t): [B, S, D]
            if t in supervised:
                outputs.append(previous)

        # 3. Mean over the loops (not the sum): moe_aux_loss_coef then means the same as in the non-looped MoE model,
        #    whatever K is. Not in the paper (it uses dense blocks); chosen here for that reason.
        self.moe_balance_loss = (
            torch.stack(balance_losses).mean() if balance_losses else loop_input.new_zeros(())
        )
        return outputs  # len(supervised) x [B, S, D]

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the last loop's logits ``[B, S, vocab]``."""
        return self.lm_head(self.encode_loops(token_ids, attention_mask, document_ids, num_loops)[-1])  # [B, S, V]
