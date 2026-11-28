"""A decoder-only Relaxed Recursive Transformer: K shared blocks run B times, with a LoRA delta per (block, loop)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks import build_blocks
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding, scale_residual_outputs
from hale_llm.nn.looped_relaxed.block_lora import BlockLoRA
from hale_llm.nn.looped_relaxed.sharing_schedule import SharingSchedule
from hale_llm.nn.looped_relaxed.svd_lora_initializer import SvdLoRAInitializer
from hale_llm.nn.moe import DeepseekMoE
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding


class RelaxedRecursiveBackbone(nn.Module):
    """``token ids -> hidden states -> logits`` through ``K = n_layers`` shared blocks looped ``B`` times.

    Bae et al., "Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA" (arXiv 2410.20672)::

        h^l = f(h^{l-1}; Phi'_{block(l)}, Delta Phi'_l)        l = 1 .. L = K * B            (Eq. 3)

        tokens -> embedding -> [ block(0) + LoRA_0 -> block(1) + LoRA_1 -> ... -> block(L-1) + LoRA_{L-1} ] -> norm -> head

    ``block(l)`` follows :class:`SharingSchedule` (CYCLE by default, SEQUENCE as an option). Every linear projection of
    a shared block computes ``W' x + B_l A_l x * scale`` with its own LoRA pair at each depth (:class:`BlockLoRA`). The
    whole block is tied, its norms included ("We tie all trainable parameters, including ... the RMSNorm", Sec. 2.2);
    embedding and head are used once. With ``relaxed_lora_rank: 0`` there is no LoRA: a plain Recursive Transformer.

    Every depth gets a gradient (the paper backpropagates through the whole unrolled stack). After a forward pass
    :attr:`moe_balance_loss` holds the MoE balancing loss summed over the shared blocks and averaged over the loops
    (each ``DeepseekMoE`` overwrites its ``aux_loss`` on every call, so it is collected after every depth).
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.schedule = SharingSchedule(cfg.n_layers, cfg.relaxed_num_loops, cfg.relaxed_sharing)

        # 1. Positions, embedding, the K shared blocks, final norm and head: built as in the plain backbone.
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
        self.layers = build_blocks(cfg, cfg.n_layers, self.positional)
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        # 2. The relaxation: B LoRA pairs for every target matrix of every shared block (none at rank 0).
        self.lora = None
        if cfg.relaxed_lora_rank > 0:
            self.lora = nn.ModuleList(
                BlockLoRA(
                    block,
                    rank=cfg.relaxed_lora_rank,
                    n_loops=cfg.relaxed_num_loops,
                    targets=cfg.relaxed_lora_targets,
                    alpha=cfg.relaxed_lora_alpha,
                    dropout=cfg.relaxed_lora_dropout,
                    moe_experts=cfg.relaxed_moe_lora_experts,
                )
                for block in self.layers
            )
        self.uses_moe = cfg.ffn_type == "moe"
        self.moe_balance_loss: torch.Tensor | None = None

        # 3. Weights: from scratch, or converted from a full-size checkpoint as in the paper.
        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        if cfg.relaxed_init_from_checkpoint:
            self._init_from_checkpoint(cfg.relaxed_init_from_checkpoint, cfg.relaxed_init_strategy)
        logger.info(
            "RelaxedRecursiveBackbone: {} shared blocks x {} loops ({}) = depth {}, LoRA rank={} targets={} d_model={}",
            self.schedule.n_shared, self.schedule.n_loops, self.schedule.strategy, self.schedule.depth,
            cfg.relaxed_lora_rank, list(cfg.relaxed_lora_targets), cfg.d_model,
        )

    def _init_weights(self) -> None:
        """GPT-2 style, with the residual writers scaled by the EFFECTIVE depth ``L = K * B``.

        Not in the paper (it converts a pretrained model); chosen here because the residual stream passes through
        ``K * B`` blocks, so ``1 / sqrt(2 L)`` keeps it from growing with the loops, as for the plain model with ``L``
        layers. The LoRA pairs are plain Parameters and keep their own init (A Gaussian, B zero).
        """
        init_linear_and_embedding(self)
        residual_std = 0.02 / math.sqrt(2 * self.schedule.depth)
        for block in self.layers:
            scale_residual_outputs(block, residual_std)

    def _init_from_checkpoint(self, path: str, strategy: str) -> None:
        if self.token_emb.weight.is_meta:  # the dry run builds the model on the meta device: there is nothing to fill
            logger.warning("relaxed_init_from_checkpoint skipped: the model has no storage (meta device)")
            return
        initializer = SvdLoRAInitializer(strategy)
        initializer.initialize(self, initializer.load_state_dict(path))

    # ----- the forward pass -----
    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]``."""
        _, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")

        # 1. Tokens to vectors, and the masks every block needs.
        hidden = self.positional.encode_embeddings(self.token_emb(token_ids))  # [B, S, D]
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]

        # 2. The L = K * B depths: pick the shared block and its LoRA pair for this depth, run it.
        balance_terms = []
        for block_index, loop in self.schedule.positions:
            if self.lora is not None:
                self.lora[block_index].set_loop(loop)
            block = self.layers[block_index]
            hidden = block(hidden, positions, key_padding, document_mask)  # [B, S, D]
            # 3. The MoE balancing loss of THIS depth, before the next run of the block overwrites it.
            if isinstance(block.ffn, DeepseekMoE) and block.ffn.aux_loss is not None:
                balance_terms.append(block.ffn.aux_loss)  # scalar
        self.moe_balance_loss = (
            torch.stack(balance_terms).sum() / self.schedule.n_loops if balance_terms else hidden.new_zeros(())
        )  # scalar: sum over the K blocks, mean over the B loops

        # 4. The final norm.
        return self.norm(hidden)  # [B, S, D]

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to logits ``[B, S, vocab]``."""
        return self.lm_head(self.encode(token_ids, attention_mask, document_ids))  # [B, S, vocab]
