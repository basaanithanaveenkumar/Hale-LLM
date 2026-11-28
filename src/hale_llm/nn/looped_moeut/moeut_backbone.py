"""MoEUT: a group of G distinct layers applied n_layers / G times (Csordas et al. 2024, arXiv 2405.16039)."""

from __future__ import annotations

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.looped_moeut.entropy_balancing import entropy_balancing_loss
from hale_llm.nn.looped_moeut.ffn_registry import attention_experts, build_moeut_ffn
from hale_llm.nn.looped_moeut.initialisation import depth_scale
from hale_llm.nn.looped_moeut.moeut_layer import MoEUTLayer
from hale_llm.nn.looped_moeut.switch_head_attention import SwitchHeadAttention
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding

#: The selection streams whose entropy balancing loss is weighted by gamma (FFN) and by delta (attention).
FFN_STREAMS = ("ffn",)
ATTENTION_STREAMS = ("attention_output", "attention_value")


class MoEUTBackbone(nn.Module):
    """``token ids -> embedding -> (layer_1 .. layer_G) x R -> LN -> lm_head -> logits`` (official ``MoEUTLM``).

    Layer grouping (paper Sec. 2.3): ``G = moeut_group_size`` layers with their own weights form a group, and the
    whole group is applied ``R = n_layers / G`` times in the order ``A B A B ...`` (the paper finds this much better
    than ``A A B B``). ``n_layers`` is the effective depth; the model has the parameters of only ``G`` layers.
    There is no prelude or coda, and nothing is injected between repetitions: the official code just loops.

    Balancing loss: every call of every layer returns its raw selection logits, which are collected per DISTINCT
    layer over all ``R`` repetitions. After the last repetition each layer's entropy balancing loss is computed over
    ``sequence x repetitions`` (:func:`entropy_balancing_loss`) and summed over the layers, separately for the
    feed-forward (``ffn_balancing_loss``) and the attention (``attention_balancing_loss``, both SwitchHead streams).
    As in the official code this happens only in training; in evaluation both are zero. The loss function weights
    them with ``moeut_ffn_entropy_reg`` (gamma) and ``moeut_att_entropy_reg`` (delta).
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        if cfg.n_layers % cfg.moeut_group_size != 0:
            raise ValueError(f"n_layers={cfg.n_layers} must be a multiple of moeut_group_size={cfg.moeut_group_size}")
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.group_size = cfg.moeut_group_size
        self.n_repeats = cfg.n_layers // cfg.moeut_group_size
        head_dim = cfg.moeut_head_dim or cfg.d_model // cfg.n_heads
        n_rotate = int(cfg.moeut_rope_fraction * head_dim)  # the official int(rotate_fraction * projection_size)
        if n_rotate < 2 or n_rotate % 2 != 0:
            raise ValueError(
                f"moeut_rope_fraction={cfg.moeut_rope_fraction} of head_dim={head_dim} rotates {n_rotate} channels; "
                "RoPE needs an even number, at least 2"
            )

        # 1. Positions: RoPE built for the rotated channels only (a learned table would add to the embeddings).
        self.positional = build_positional_encoding(
            cfg.pos_encoding,
            d_model=cfg.d_model,
            max_length=cfg.max_length,
            head_dim=n_rotate,
            rope_theta=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            rope_scaling_factor=cfg.rope_scaling_factor,
            rope_original_length=cfg.rope_original_length,
        )
        # 2. Embedding, the G distinct layers of the group, the output norm and head.
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        n_att_experts = attention_experts(cfg)
        self.layers = nn.ModuleList(
            MoEUTLayer(
                SwitchHeadAttention(
                    cfg.d_model, cfg.n_heads, head_dim, n_att_experts, cfg.moeut_att_k,
                    cfg.moeut_att_expert_dropout, n_rotate, self.positional,
                ),
                build_moeut_ffn(cfg),
                cfg.d_model,
                cfg.norm_type,
                cfg.dropout,
            )
            for _ in range(self.group_size)
        )
        self.norm = build_norm(cfg.norm_type, cfg.d_model)  # the official out_norm, before the classifier
        self.lm_head = nn.Linear(cfg.d_model, vocab_size)  # the official head has a bias and is not tied

        self._init_weights(cfg.n_layers)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        # Zero until a training forward pass fills them in.
        self.ffn_balancing_loss = torch.zeros(())
        self.attention_balancing_loss = torch.zeros(())
        logger.info(
            "MoEUTBackbone: {} distinct layers x {} repeats (depth {}) d_model={} heads={}x{} ffn={} "
            "ff_experts={}(k={}, size {}) att_experts={}(k={}) rope on {}/{} channels",
            self.group_size, self.n_repeats, cfg.n_layers, cfg.d_model, cfg.n_heads, head_dim, cfg.ffn_type,
            cfg.moeut_ff_n_experts, cfg.moeut_ff_k, cfg.moeut_ff_expert_size, n_att_experts, cfg.moeut_att_k,
            n_rotate, head_dim,
        )

    @torch.no_grad()
    def _init_weights(self, n_layers: int) -> None:
        """The official ``MoEUTLM.reset_parameters``.

        Embedding: Kaiming normal, fan-in, linear (std ``1 / sqrt(d_model)``). Every layer: ``std_scale =
        sqrt(2 / n_layers)`` with ``n_layers`` counting all repetitions. The head keeps PyTorch's default Linear init.
        """
        nn.init.kaiming_normal_(self.token_emb.weight, mode="fan_in", nonlinearity="linear")
        std_scale = depth_scale(n_layers)
        for layer in self.layers:
            layer.reset_parameters(std_scale)

    def _attention_mask(
        self, length: int, device, attention_mask: torch.Tensor | None, document_ids: torch.Tensor | None
    ) -> torch.Tensor | None:
        """``None`` (plain causal) or a bool ``[B, 1, S, S]`` mask, ``True`` = may attend.

        Not in the official code (its padding mask is only the key-length mask): a token always sees itself, so a row
        whose keys are all padding does not turn into NaN in the softmax; such rows are padding and carry no loss.
        """
        if attention_mask is None and document_ids is None:
            return None
        allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None]  # [1, S, S] causal
        if document_ids is not None:
            allowed = allowed & ~cross_document_mask(document_ids)  # [B, S, S]
        if attention_mask is not None:
            allowed = allowed & (attention_mask != 0)[:, None, :]  # [B, S, S] padded keys are hidden
        allowed = allowed | torch.eye(length, dtype=torch.bool, device=device)[None]  # [B, S, S] the diagonal
        return allowed[:, None]  # [B, 1, S, S]

    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` -> the normed final hidden states ``[B, S, d]``; also sets the balancing losses."""
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")

        # 1. Tokens to vectors, the positions and the attention mask shared by every layer.
        hidden = self.positional.encode_embeddings(self.token_emb(token_ids))  # [B, S, d]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        attn_mask = self._attention_mask(S, token_ids.device, attention_mask, document_ids)  # None or [B, 1, S, S]

        # 2. The group A B ... applied R times; each distinct layer's selection logits are APPENDED per repetition.
        history: list[dict[str, list[torch.Tensor]]] = [{} for _ in self.layers]
        for _ in range(self.n_repeats):
            for index, layer in enumerate(self.layers):
                hidden, logits = layer(hidden, positions, attn_mask)  # [B, S, d]
                if self.training:
                    for stream, values in logits.items():
                        history[index].setdefault(stream, []).append(values)

        # 3. The balancing losses, now that every repetition has run (they are computed across the repetitions).
        self.ffn_balancing_loss = self._balancing_loss(history, FFN_STREAMS, hidden)  # scalar
        self.attention_balancing_loss = self._balancing_loss(history, ATTENTION_STREAMS, hidden)  # scalar
        return self.norm(hidden)  # [B, S, d]

    @staticmethod
    def _balancing_loss(history, streams: tuple[str, ...], like: torch.Tensor) -> torch.Tensor:
        """Sum over the distinct layers (and ``streams``) of the entropy balancing loss; zero when nothing was recorded."""
        terms = [
            entropy_balancing_loss(layer_history[stream])
            for layer_history in history
            for stream in streams
            if stream in layer_history
        ]
        if not terms:
            return torch.zeros((), device=like.device)
        return torch.stack(terms).sum()

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` -> logits ``[B, S, vocab]``."""
        return self.lm_head(self.encode(token_ids, attention_mask, document_ids))  # [B, S, vocab]
