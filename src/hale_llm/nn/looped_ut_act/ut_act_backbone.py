"""A decoder-only Universal Transformer with per-position Adaptive Computation Time (Dehghani et al. 2018)."""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import nn

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.blocks import build_blocks
from hale_llm.nn.blocks.residual_init import init_linear_and_embedding, scale_residual_outputs
from hale_llm.nn.looped_ut_act.act_halting_tracker import ActHaltingTracker
from hale_llm.nn.looped_ut_act.halting_unit import HaltingUnit
from hale_llm.nn.looped_ut_act.step_timing_signal import StepTimingSignal
from hale_llm.nn.looped_ut_act.timing_signal import timing_signal_1d
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional import build_positional_encoding

ACT_TYPES = ("basic", "accumulated", "random")


class UniversalTransformerACTBackbone(nn.Module):
    """``token ids -> logits`` with ONE shared recurrent unit applied a per-position, adaptive number of times.

    The decoder of tensor2tensor's ``adaptive_universal_transformer`` (``universal_transformer_decoder`` ->
    ``universal_transformer_layer`` -> ``universal_transformer_act``), without the encoder (we model text only)::

        x = dropout(token_emb(ids) * sqrt(d))                                    t2t symbol modality + decoder input dropout
        [prelude: x += position signal; plain blocks]                            t2t mix_with_transformer "before_ut" (opt.)
        state = x, previous = 0
        repeat while some position runs (at most act_max_steps):                t2t tf.while_loop / should_continue
            state = state + position signal + step signal(t)                    t2t step_preprocess
            p = sigmoid(w . state + b)                                          halting unit, per position
            w_t = tracker.update(p)                                              p, the remainder, or 0 once halted
            transformed = R(state)                                               the shared block(s)
            previous = transformed * w_t + previous * (1 - w_t)                  halted positions: w_t = 0, output frozen
            state = transformed                                                  ALL positions carry on being transformed
        h = previous
        [coda: h += position signal; plain blocks]                               t2t "after_ut" (opt.)
        logits = lm_head(norm(h))                                                t2t layer_preprocess, then the softmax

    **Halting, as the code does it (not as the paper words it).** The paper says a halted position's "state is simply
    copied to the next step". In t2t, the ``while_loop`` carries ``transformed_state`` (the block output for EVERY
    position) as the next step's input and only the ACT-weighted output ``new_state`` is frozen for halted positions
    (update weight 0). So at step ``n`` the attention of a still-running position sees the step-``n`` states of all
    earlier positions, halted or not. This stays causal: every quantity at position ``t`` is a function of positions
    ``<= t`` only (causal attention, per-position halting), so appending tokens never changes earlier logits.

    **Prelude / loop / coda.** Pure UT shares one block across all of depth, so the default is ``ut_prelude_layers = 0,
    ut_recurrent_layers = 1, ut_coda_layers = 0``. t2t's ``mix_with_transformer`` + ``num_mixedin_layers`` +
    ``num_inrecurrence_layers`` give the split as an option; it costs nothing here, so it is exposed.

    **Positions.** With ``ut_position_signal = "timing"`` (t2t ``add_position_timing_signal = True``, ``hparams.pos =
    None``) the blocks get no positional encoding and the sinusoid is added at every step instead. ``"model"`` uses
    ``model.pos_encoding`` (e.g. RoPE) inside the blocks and adds no position signal: not in the paper/code; offered
    because the rest of HALE-LLM uses RoPE.

    After :meth:`forward` the backbone exposes, for the loss: ``ponder_cost`` (``mean(n_updates + remainders)``, with
    gradient), ``ponder_time`` (``n_updates`` ``[B, S]``, detached) and ``moe_balance_loss`` (see :meth:`_act_loop`).
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__()
        cfg = model_cfg
        self.vocab_size = vocab_size
        self.max_length = cfg.max_length
        self.d_model = cfg.d_model
        self.n_prelude, self.n_recurrent, self.n_coda = cfg.ut_prelude_layers, cfg.ut_recurrent_layers, cfg.ut_coda_layers
        if self.n_prelude + self.n_recurrent + self.n_coda != cfg.n_layers:
            raise ValueError(
                f"ut_prelude_layers + ut_recurrent_layers + ut_coda_layers = {self.n_prelude + self.n_recurrent + self.n_coda}"
                f" must equal model.n_layers={cfg.n_layers} (the number of distinct blocks)"
            )
        if cfg.ut_act_type not in ACT_TYPES:
            raise ValueError(f"ut_act_type={cfg.ut_act_type!r} must be one of {ACT_TYPES}")
        self.act_type = cfg.ut_act_type
        self.max_steps = cfg.ut_act_max_steps
        self.threshold = 1.0 - cfg.ut_act_epsilon
        self.use_timing = cfg.ut_position_signal == "timing"

        # 1. Positions: built from the config either way (the trainer's context stages call set_theta on it), but handed
        #    to the blocks only when the model's own encoding is used instead of the UT timing signal.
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
        block_positional = None if self.use_timing else self.positional
        # 2. Embedding (with t2t's input dropout), the three units, final norm and head.
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.input_dropout = nn.Dropout(cfg.dropout)
        self.prelude = build_blocks(cfg, self.n_prelude, block_positional)
        self.recurrent = build_blocks(cfg, self.n_recurrent, block_positional)
        self.coda = build_blocks(cfg, self.n_coda, block_positional)
        self.norm = build_norm(cfg.norm_type, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        # 3. The ACT parts: the step ("coordinate") signal and the halting unit.
        self.step_signal = StepTimingSignal(cfg.d_model, cfg.ut_act_max_steps, cfg.ut_step_signal)
        self.halting = HaltingUnit(cfg.d_model, cfg.ut_act_halting_bias_init)

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        # Filled by every forward pass (read by the loss and by tests).
        self.ponder_cost: torch.Tensor | None = None
        self.ponder_time: torch.Tensor | None = None
        self.moe_balance_loss: torch.Tensor | None = None
        logger.info(
            "UniversalTransformerACTBackbone: prelude={} recurrent={} (ACT {}, max_steps={}, threshold={}) coda={} "
            "d_model={} position={} step_signal={}",
            self.n_prelude, self.n_recurrent, self.act_type, self.max_steps, self.threshold, self.n_coda,
            cfg.d_model, cfg.ut_position_signal, cfg.ut_step_signal,
        )

    @property
    def layers(self) -> list[nn.Module]:
        """Every distinct transformer block once (the logger and the dry run's parameter count read this)."""
        return [*self.prelude, *self.recurrent, *self.coda]

    def _init_weights(self) -> None:
        """Our GPT-2 style init for the blocks, t2t's for the embedding.

        * Blocks: N(0, 0.02), residual writers scaled by ``1 / sqrt(2 * effective depth)`` with effective depth
          ``prelude + recurrent * act_max_steps + coda``. Not in the paper/code (t2t uses ``uniform_unit_scaling`` and
          no depth scaling); chosen to match the other HALE-LLM variants, with the upper bound on the steps so the
          residual stream cannot grow with the number of steps a position takes.
        * Token embedding: ``N(0, d^-0.5)`` and multiplied by ``sqrt(d)`` on input (t2t symbol modality,
          ``multiply_embedding_mode = "sqrt_depth"``), so the content has the same unit scale as the timing signals
          added to it. Tied to the head, the first logits then have unit std (loss ~ ln(vocab) + 0.5).
        * Step embedding and halting unit initialise themselves (t2t initialisers, see their classes).
        """
        init_linear_and_embedding(self)
        nn.init.normal_(self.token_emb.weight, std=self.d_model**-0.5)
        effective_depth = self.n_prelude + self.n_recurrent * self.max_steps + self.n_coda
        residual_std = 0.02 / math.sqrt(2 * effective_depth)
        for block in self.layers:
            scale_residual_outputs(block, residual_std)

    # ----- the forward pass -----
    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to logits ``[B, S, vocab]``."""
        return self.lm_head(self.encode(token_ids, attention_mask, document_ids))  # [B, S, V]

    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` to the final hidden states ``[B, S, D]`` (after the final norm)."""
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")

        # 1. Tokens to unit-scale vectors (t2t sqrt_depth), positional table if the model's scheme has one, dropout.
        hidden = self.token_emb(token_ids) * self.d_model**0.5  # [B, S, D]
        if not self.use_timing:
            hidden = self.positional.encode_embeddings(hidden)  # [B, S, D] (no-op for RoPE)
        hidden = self.input_dropout(hidden)  # [B, S, D]

        # 2. Masks every block needs; the position signal (or None).
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        mask_args = (positions, key_padding, document_mask)
        position_signal = timing_signal_1d(S, self.d_model, token_ids.device).to(hidden.dtype) if self.use_timing else None  # [S, D]

        # 3. Optional plain blocks before the loop (t2t add_vanilla_transformer_layer adds the position signal first).
        hidden = self._plain_blocks(self.prelude, hidden, position_signal, mask_args)  # [B, S, D]
        prelude_balance = auxiliary_loss(self.prelude)  # scalar

        # 4. The ACT loop over the shared recurrent unit.
        hidden, step_balance = self._act_loop(hidden, position_signal, mask_args)  # [B, S, D], scalar

        # 5. Optional plain blocks after the loop, then the final norm (t2t layer_preprocess on the decoder output).
        hidden = self._plain_blocks(self.coda, hidden, position_signal, mask_args)  # [B, S, D]
        self.moe_balance_loss = prelude_balance + step_balance + auxiliary_loss(self.coda)  # scalar
        return self.norm(hidden)  # [B, S, D]

    @staticmethod
    def _plain_blocks(blocks: nn.ModuleList, hidden, position_signal, mask_args) -> torch.Tensor:
        """``[B, S, D]`` through ``blocks`` once; adds the position signal first when there are blocks and a signal."""
        if len(blocks) == 0:
            return hidden
        if position_signal is not None:
            hidden = hidden + position_signal  # [B, S, D]
        for block in blocks:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        return hidden

    def _step_preprocess(self, state: torch.Tensor, step: int, position_signal) -> torch.Tensor:
        """t2t ``step_preprocess``: add the position (horizontal) and step (vertical) timing signals, ``[B, S, D]``."""
        if position_signal is not None:
            state = state + position_signal  # [B, S, D]
        step_vector = self.step_signal(step)  # [D] or None
        if step_vector is not None:
            state = state + step_vector.to(state.dtype)  # [B, S, D]
        return state

    def _halting_probability(self, state: torch.Tensor) -> torch.Tensor:
        """``p`` ``[B, S]``: the sigmoid unit, or uniform noise for t2t's ``act_type = "random"``."""
        if self.act_type == "random":
            return torch.rand(state.shape[:2], device=state.device)  # [B, S]
        return self.halting(state)  # [B, S]

    def _act_loop(self, x: torch.Tensor, position_signal, mask_args) -> tuple[torch.Tensor, torch.Tensor]:
        """t2t ``universal_transformer_act``: returns the ACT output ``[B, S, D]`` and the loop's MoE balancing loss.

        Every step backpropagates (t2t does not truncate). The MoE layers overwrite their ``aux_loss`` on every call,
        so the balancing loss of the recurrent unit is read after EACH step and averaged over the steps: averaged (not
        summed) so that one shared block counts once, like one distinct block of the plain model, however many steps
        the batch needed. Not in the paper/code (UT has no MoE); our choice.
        """
        B, S, _ = x.shape
        tracker = ActHaltingTracker(B, S, self.threshold, self.max_steps, x.device)
        state = x  # [B, S, D]
        previous = torch.zeros_like(x, dtype=torch.float32)  # [B, S, D], the ACT output, kept in float32
        balance = []
        # The bound is redundant with should_continue (every running position adds one update per step); it makes the
        # loop's length obviously finite.
        for step in range(self.max_steps):
            if not tracker.should_continue():
                break
            # 1. Timing signals, then the halting probability of every position (from the preprocessed state).
            state = self._step_preprocess(state, step, position_signal)  # [B, S, D]
            weights = tracker.update(self._halting_probability(state))  # [B, S]
            # 2. The shared block(s) on every position, halted or not.
            transformed = state
            for block in self.recurrent:
                transformed = block(transformed, *mask_args)  # [B, S, D]
            balance.append(auxiliary_loss(self.recurrent))
            # 3. Fold this step into the output; positions that halted earlier have weight 0 and keep their output.
            #    Mixed in float32 (t2t's precision), so bf16 autocast does not round the weights or the running output.
            w = weights[..., None]  # [B, S, 1] float32
            if self.act_type == "accumulated":
                previous = transformed.float() * w + previous  # [B, S, D]  (t2t act_type "accumulated")
            else:
                previous = transformed.float() * w + previous * (1 - w)  # [B, S, D]
            # 4. The next step starts from the block output of every position.
            state = transformed  # [B, S, D]
        self.ponder_cost = tracker.ponder_cost()  # scalar, differentiable through the remainders
        self.ponder_time = tracker.n_updates.detach()  # [B, S]
        return previous.to(x.dtype), torch.stack(balance).mean()
