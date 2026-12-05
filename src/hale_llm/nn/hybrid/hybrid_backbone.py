"""A decoder-only transformer whose alternate middle layers run an MoE block and a looped block in parallel."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks import TransformerBlock, build_blocks
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding, scale_residual_outputs
from hale_llm.nn.hybrid.fusion_registry import build_fusion
from hale_llm.nn.hybrid.layer_plan import LayerPlan
from hale_llm.nn.hybrid.looped_branch import LoopedBranch
from hale_llm.nn.hybrid.parallel_layer import ParallelLayer
from hale_llm.nn.moe import DeepseekMoE, auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding


class HybridBackbone(nn.Module):
    """``token ids -> hidden states -> logits`` through single and parallel layers.

    With 8 layers and the default plan (``SSPSPSSS``)::

        embedding -> S -> S -> [MoE | loop] -> S -> [MoE | loop] -> S -> S -> S -> norm -> lm_head

    Single layers are ordinary blocks built from ``model.*``; the parallel layers are set by ``model.hybrid.*``.
    After a training forward pass, ``moe_balance_loss`` is the summed expert load-balancing loss of all MoE layers
    (looped ones averaged over the loops that get a gradient); in evaluation it is ``None``.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.plan = LayerPlan(cfg.n_layers, cfg.hybrid)
        self.moe_balance_loss: torch.Tensor | None = None

        # 1. Positions, token embedding, final norm and output head, as in the plain backbone.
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
        self.layers = nn.ModuleList(self._build_layer(cfg, number) for number in range(1, cfg.n_layers + 1))
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        self._init_weights(cfg)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        # Counted once: the logged balancing loss is the mean over these layers (1.0 = even routing).
        self.n_moe_layers = sum(isinstance(m, DeepseekMoE) for m in self.modules())
        logger.info(
            "HybridBackbone: plan={} fusion={} loop_blocks={} mu_rec={} d_model={} moe_layers={}",
            self.plan.describe(), cfg.hybrid.fusion, cfg.hybrid.loop_blocks, cfg.hybrid.loop_mean_recurrence,
            cfg.d_model, self.n_moe_layers,
        )

    # ----- construction -----
    def _build_layer(self, cfg, number: int) -> nn.Module:
        """Layer ``number`` (from 1): a single block, or an MoE block next to a looped branch."""
        # build_blocks counts from 0 on every call, so apply "checkpoint every n-th layer" here.
        checkpointed = cfg.activation_checkpointing and (number - 1) % cfg.activation_checkpointing_every_n == 0
        layer_cfg = cfg.model_copy(update={"activation_checkpointing": checkpointed, "activation_checkpointing_every_n": 1})
        if not self.plan.is_parallel(number):
            return build_blocks(layer_cfg, 1, self.positional)[0]
        return ParallelLayer(
            build_blocks(self._moe_branch_config(layer_cfg), 1, self.positional)[0],
            LoopedBranch(self._loop_branch_config(layer_cfg), cfg.hybrid, self.positional),
            build_fusion(cfg.hybrid.fusion, cfg.d_model),
        )

    @staticmethod
    def _moe_branch_config(cfg):
        """The model config of the MoE branch: ``ffn_type: moe`` plus the ``hybrid.moe_*`` overrides."""
        names = ("moe_num_experts", "moe_top_k", "moe_num_shared", "moe_hidden_dim", "moe_router")
        update = {name: getattr(cfg.hybrid, name) for name in names if getattr(cfg.hybrid, name) is not None}
        branch = cfg.model_copy(update={**update, "ffn_type": "moe"})
        if branch.moe_top_k > branch.moe_num_experts:  # model_copy does not re-validate
            raise ValueError(f"MoE branch: top_k={branch.moe_top_k} exceeds num_experts={branch.moe_num_experts}")
        return branch

    @staticmethod
    def _loop_branch_config(cfg):
        """The model config of the looped branch's blocks."""
        update: dict = {"ffn_type": cfg.hybrid.loop_ffn_type}
        if cfg.hybrid.loop_d_ff is not None:
            update["d_ff"] = update["moe_hidden_dim"] = cfg.hybrid.loop_d_ff
        return cfg.model_copy(update=update)

    def _init_weights(self, cfg) -> None:
        """GPT-2 style init, with every write into a residual stream scaled for how often it happens.

        The trunk receives ``n_layers`` layers' worth of updates. A loop block writes into its branch state once
        per loop, about ``loop_blocks * mu_rec`` times, so its outputs are shrunk for that depth instead.
        """
        init_linear_and_embedding(self)
        trunk_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        loop_std = 0.02 / math.sqrt(2 * cfg.hybrid.loop_blocks * cfg.hybrid.loop_mean_recurrence)
        for layer in self.layers:
            if isinstance(layer, TransformerBlock):
                scale_residual_outputs(layer, trunk_std)
                continue
            scale_residual_outputs(layer.moe_block, trunk_std)
            for block in layer.looped_branch.blocks:
                scale_residual_outputs(block, loop_std)
            nn.init.normal_(layer.looped_branch.readout.weight, std=trunk_std)
            layer.fusion.reset_parameters()  # the model-wide init above overwrote its starting weights

    # ----- the forward pass -----
    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]``.

        ``num_loops`` makes every looped branch run exactly that many times, in training and evaluation.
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

        # 2. The layers in order; collect the balancing loss as each one finishes.
        balances: list[torch.Tensor] = []
        for layer in self.layers:
            if isinstance(layer, ParallelLayer):
                hidden, balance = layer(hidden, mask_args, num_loops)  # [B, S, D]
            else:
                hidden = layer(hidden, *mask_args)  # [B, S, D]
                balance = auxiliary_loss(layer) if self.training else None
            if balance is not None:
                balances.append(balance)
        self.moe_balance_loss = torch.stack(balances).sum() if balances else None

        # 3. The final norm.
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
