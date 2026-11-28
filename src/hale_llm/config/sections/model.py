from typing import Literal

from pydantic import model_validator

from hale_llm.config.sections.common import StrictModel


class ModelConfig(StrictModel):
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    # Hidden width of the feed-forward network (and of each MoE expert unless moe_hidden_dim).
    d_ff: int = 512
    dropout: float = 0.0
    max_length: int = 64
    # Share the token embedding with the output head (saves vocab_size * d_model parameters).
    tie_embeddings: bool = True

    # Feed-forward network: a dense MLP, or the DeepSeek-style mixture of experts.
    ffn_type: Literal["mlp", "moe"] = "mlp"
    # Activation of the dense `mlp` feed-forward: gelu | relu | silu | swiglu | geglu | reglu (gated ones add a matrix).
    ffn_activation: str = "gelu"
    moe_num_experts: int = 4  # routed experts
    moe_top_k: int = 2  # routed experts used per token
    moe_num_shared: int = 1  # shared experts every token passes through
    moe_hidden_dim: int | None = None  # None = d_ff
    moe_router: str = "noisy_topk"  # topk | noisy_topk (see hale_llm.nn.moe)
    moe_activation: str = "swiglu"  # activation of every expert (see hale_llm.nn.activation)
    # Weight of the load-balancing loss that keeps tokens spread over the experts.
    moe_aux_loss_coef: float = 0.01

    # Packed windows hold several documents (separated by the end-of-text token). With document_masking a token
    # only attends to tokens of its own document, as in Llama 3 and SmolLM3 (DeepSeek-V3 does not mask). Off by
    # default: GPT-2 style training lets all documents of a window see each other. Costs a [B, S, S] mask per step.
    document_masking: bool = False

    # Multi-token prediction (DeepSeek-V3 style), used by the `autoregressive_mtp` variant.
    #
    # How many tokens are predicted at once: at every position i the main head predicts the next token
    # t_{i+1}, and each MTP depth k = 1..mtp_depth predicts one token further ahead, t_{i+k+1}. With the
    # default mtp_depth = 1 each position predicts 1 + 1 = 2 tokens: t+1 (main head) and t+2 (MTP depth 1).
    # mtp_depth = 4 would predict 5: t+1 (main) and t+2, t+3, t+4, t+5 (depths 1-4). The extra depths cost
    # training compute and parameters and are only needed for training and for speculative decoding.
    mtp_depth: int = 1  # extra tokens predicted per position (1 -> the model predicts 2 tokens at a time)

    # Loss: total = next_token + lambda * (1 / mtp_depth) * sum(loss of each depth). Lambda follows a step
    # schedule like DeepSeek-V3 (0.3 for the first 10T of 14.8T tokens, then 0.1): `mtp_loss_weight` until
    # `mtp_switch_fraction` of the training steps, `mtp_loss_weight_final` after. The 1 / mtp_depth factor keeps
    # the total MTP weight comparable between runs with different depths. Set `mtp_loss_weight_final: null`
    # for a constant lambda.
    mtp_loss_weight: float = 0.3
    mtp_loss_weight_final: float | None = 0.1
    mtp_switch_fraction: float = 0.68  # 10 / 14.8 in DeepSeek-V3

    # Looped transformer (variant `autoregressive_moe_looped`, Parcae, arXiv 2604.12946): a prelude of blocks, a recurrent unit that
    # is run several times, and a coda. The three counts must add up to n_layers (None for all three = thirds, the middle third being looped).
    loop_prelude_layers: int | None = None
    loop_recurrent_layers: int | None = None
    loop_coda_layers: int | None = None
    loop_mean_recurrence: int = 8  # mu_rec: mean number of loops in training (Poisson), and the default at test time
    loop_mean_backprop: int | None = None  # mu_bwd: loops that get a gradient; None = ceil(mu_rec / 2) as in the paper
    loop_sampling: Literal["poisson", "fixed"] = "poisson"  # how the number of loops is drawn per sequence
    loop_eval_recurrence: int | None = None  # loops at validation and generation; None = loop_mean_recurrence
    # initial A_bar (the state's decay per loop), in (0, 1); the paper gives none, this is the official code's ssm_decay sqrt(1/5)
    loop_decay_init: float = 0.4472135954999579
    loop_state_std: float | None = None  # std of the random initial state h_0; None = sqrt(2 / (5 d_model)) ("like-init")
    loop_state_seed: int = 0  # seed of the fixed initial state used at evaluation
    # Weight init of the looped model: scaled_zero = Parcae's Transformer setup (Table 18, the official code's "scaled-zero":
    # N(0, 2 / (5 d)) everywhere, residual output projections zero); small_init = N(0, 2 / (5 d)) everywhere (the RDM setup,
    # Table 17); effective_depth = N(0, 0.02) with residual outputs at 0.02 / sqrt(2 (prelude + recurrent mu_rec + coda)).
    loop_init: Literal["scaled_zero", "small_init", "effective_depth"] = "scaled_zero"

    # Additive-injection looped transformer (variant `autoregressive_moe_looped_additive`): the "addition" baseline of Parcae
    # (arXiv 2604.12946, Sec. 2.1 / Table 1), h_{t+1} = R(h_t + e), as in Yang et al. 2023 (arXiv 2311.12424) and the "add"
    # injection of Geiping et al. 2025 (arXiv 2502.05171). Reuses every loop_* field above except loop_decay_init. The defaults
    # keep the rest of OUR Parcae variant (including its prelude norm, one of Parcae's own stabilisers, Appendix J), so the
    # injection is the only difference between the two runs. Yang et al.'s setting is zero / false / true (configs/.../yang.yaml).
    # Geiping et al. has no exact switch: its sandwich-normed blocks already normalise e and the state, and ln_f runs once after the loop.
    additive_state_init: Literal["random", "zero"] = "random"  # h_0: random = Parcae's (plain normal); zero = Yang et al.
    additive_prelude_norm: bool = True  # e = LN(P(s)), Parcae's stabiliser; false = the raw prelude output (Yang et al.)
    additive_state_norm: bool = False  # true = a norm after every loop, h_{t+1} = LN(R(h_t + e)) (Yang et al.'s ln_f inside f)

    # Fully Looped Transformer (variant `autoregressive_moe_fully_looped`, Fu et al., "Simply Stabilizing the Loop via
    # Fully Looped Transformer", arXiv 2605.18797): the WHOLE stack of n_layers blocks is looped (no prelude, no coda).
    # From the second loop on, every attention takes its query from the previous loop's output (Attention Injection).
    fully_looped_num_loops: int = 12  # K: loops in training (fixed, as in the paper; its run.sh uses K=12)
    fully_looped_eval_loops: int | None = None  # loops at validation and generation; None = fully_looped_num_loops
    # Which loops the training loss reads (the official code's loss_type): "end" = the last loop only (the paper's
    # setting), "few" = loops 2K//3 .. K-1 (about the last third), "step" = every loop. The loss is the mean over them.
    fully_looped_supervised_loops: Literal["end", "few", "step"] = "end"

    # Universal Transformer with Adaptive Computation Time (variant `autoregressive_moe_ut_act`; Dehghani et al. 2018,
    # arXiv 1807.03819, tensor2tensor `universal_transformer_act`). ONE block (the recurrent unit) is applied again and
    # again, each position halting on its own. Optional plain blocks before / after it (t2t `mix_with_transformer`).
    # prelude + recurrent + coda must equal n_layers. Defaults are the t2t hparams (`update_hparams_for_universal_transformer`).
    ut_prelude_layers: int = 0  # plain blocks before the loop (t2t "before_ut"); 0 = pure UT
    ut_recurrent_layers: int = 1  # blocks inside the recurrent unit (t2t num_inrecurrence_layers)
    ut_coda_layers: int = 0  # plain blocks after the loop (t2t "after_ut"); 0 = pure UT
    ut_act_max_steps: int = 16  # t2t act_max_steps (default 2 * num_hidden_layers there)
    ut_act_epsilon: float = 0.01  # halting threshold is 1 - epsilon
    ut_act_halting_bias_init: float = 1.0  # initial bias of the sigmoid halting unit
    ut_act_loss_weight: float = 0.01  # ponder loss weight: weight * mean(n_updates + remainders)
    ut_act_type: Literal["basic", "accumulated", "random"] = "basic"  # t2t act_type ("global" is not causal, left out)
    ut_position_signal: Literal["timing", "model"] = "timing"  # timing = t2t sinusoid added every step; model = pos_encoding
    ut_step_signal: Literal["learned", "sinusoid", "none"] = "learned"  # step ("coordinate") embedding added every step

    # Huginn recurrent-depth model (variant `autoregressive_moe_huginn`, Geiping et al. 2025, arXiv 2502.05171, code
    # seal-rg/recurrent-pretraining): prelude, a recurrent core entered through a concatenation adapter [s, e] -> s, coda,
    # all sandwich-norm blocks. The three counts must add up to n_layers (the released model: 2 / 4 / 2 of 8).
    huginn_prelude_layers: int = 2
    huginn_recurrent_layers: int = 4
    huginn_coda_layers: int = 2
    huginn_mean_recurrence: int = 32  # r_bar: mean loops in training (log-normal Poisson) and the loops at test time
    huginn_backprop_depth: int = 8  # k: only the last k loops of a step get a gradient (truncated backprop)
    huginn_sampling: Literal["lognormal_poisson", "fixed"] = "lognormal_poisson"  # one depth per batch (their code)
    huginn_sampling_sigma: float = 0.5  # sigma of the log-normal rate, tau ~ N(log r_bar - sigma^2 / 2, sigma)
    huginn_eval_recurrence: int | None = None  # loops at validation and generation; None = huginn_mean_recurrence
    huginn_qk_bias: bool = True  # learnable biases on queries and keys (and nowhere else), as in the paper
    huginn_embed_scale: float | None = None  # gamma in gamma * E(x); None = sqrt(d_model) (Takase init)
    huginn_state_std: float | None = None  # std of the random state s_0; None = init std * embed scale (sqrt(2 / 5) by default)
    huginn_eval_state: Literal["fixed", "random"] = "fixed"  # s_0 at evaluation: a fixed seeded table, or fresh noise
    huginn_state_seed: int = 0  # seed of the fixed evaluation state

    # Ouro looped LM with a learned exit (variant `autoregressive_moe_ouro`; Zhu et al. 2025, "Scaling Latent Reasoning via
    # Looped Language Models", arXiv 2510.25741, and HF ByteDance/Ouro-1.4B modeling_ouro.py). The WHOLE stack of n_layers
    # sandwich-norm blocks is run ouro_max_steps times; after every step an exit gate gives lambda_t = sigmoid(w.h_t + b).
    ouro_max_steps: int = 4  # T_max: recurrent steps (Ouro-1.4B / 2.6B: total_ut_steps = 4)
    ouro_entropy_beta: float = 0.1  # beta of the Stage I objective sum_t p(t) L_t - beta H(p) (paper: 0.1 in Stage 1a, then 0.05)
    ouro_stage: Literal[1, 2] = 1  # 1 = LM + gate with the entropy-regularised loss; 2 = frozen LM, gate-only adaptive loss
    ouro_gate_slope: float = 50.0  # Stage II: k in w = sigmoid(k (I - gamma))
    ouro_gate_threshold: float = 0.005  # Stage II: gamma in w = sigmoid(k (I - gamma))
    ouro_stage2_init_checkpoint: str | None = None  # Stage II: a Stage I checkpoint to load the weights from (not in the paper)
    ouro_exit_mode: Literal["q_exit", "fixed"] = "q_exit"  # evaluation / generation: Q-exit on the CDF, or a fixed step
    ouro_exit_threshold: float = 1.0  # q of Q-exit, in [0, 1] (HF config early_exit_threshold = 1.0: always the last step)
    ouro_exit_step: int | None = None  # fixed-mode step, 1-BASED 1..T_max (official exit_at_step is 0-based); None = T_max

    # STARS (variant `autoregressive_moe_looped_stars`; Yang et al., "Stabilizing Recurrent Dynamics for Test-Time Scalable
    # Latent Reasoning in Looped Language Models", arXiv 2605.26733, code github.com/njuyxw/STARS): a Jacobian penalty
    # ||v^T J||^2 on one extra loop step from the final state, J = d(step)/d(state), v from power iteration. Loss =
    # (1 - stars_coef) * next_token + stars_coef * penalty (+ MoE balancing), as in the official train.py.
    stars_coef: float = 0.1  # lambda (official `reg_weight`); 0 turns the penalty off
    stars_power_iters: int = 1  # power-iteration steps for v (official `spectral_iters`)
    stars_start_fraction: float = 0.2  # penalty off for the first fraction of training (official: after warmup_steps=2000 of 10000)
    # Depth sampling in training: "parcae" keeps loop_sampling above (per sequence); "log_normal" is STARS' random loop
    # sampling: one depth per batch, round(LogNormal(mu, sigma)) clipped to [stars_loop_min, stars_loop_max].
    stars_loop_sampling: Literal["parcae", "log_normal"] = "parcae"
    stars_log_normal_mu: float = 1.7  # the paper's math (Ouro) setting; the addition task uses 2.0
    stars_log_normal_sigma: float = 0.4  # the addition task uses 0.7
    stars_loop_min: int = 1
    stars_loop_max: int = 16  # the addition task uses 100

    # Relaxed Recursive Transformer (variant `autoregressive_moe_relaxed`, Bae et al., arXiv 2410.20672): the n_layers
    # blocks are ONE shared recursive block that is run relaxed_num_loops times (effective depth n_layers x loops), and
    # every (block, loop) pair adds its own LoRA delta to the shared projections. See docs/looped_relaxed.md.
    relaxed_num_loops: int = 2  # B: how many times the shared block is run (the paper's Gemma 2B: 18 layers -> 9 x 2)
    relaxed_sharing: Literal["cycle", "sequence"] = "cycle"  # CYCLE: 0 1 .. K-1 0 1 ..; SEQUENCE: 0 0 1 1 .. (App. B)
    relaxed_lora_rank: int = 16  # r of every LoRA module; 0 = no LoRA (a plain Recursive Transformer)
    relaxed_lora_alpha: float | None = None  # LoRA scale = alpha / r; None = r (scale 1, the paper's W' + BA)
    relaxed_lora_dropout: float = 0.0  # dropout on the LoRA input (not in the paper; peft's lora_dropout)
    # Which shared projections get a LoRA delta: attention query / key / value / output and the feed-forward matrices.
    relaxed_lora_targets: list[Literal["query", "key", "value", "output", "ffn"]] = [
        "query", "key", "value", "output", "ffn",
    ]
    # With ffn_type: moe, which experts get LoRA on their w1 / w2 / w3: every expert, or the shared expert(s) only.
    relaxed_moe_lora_experts: Literal["all", "shared"] = "all"
    # Optional: convert a trained full-size checkpoint (n_layers x loops blocks) as in the paper (Sec. 2.2-2.3): the
    # shared weights start as the average / stepwise / lower selection of its layers, the LoRAs as the truncated SVD
    # of the residual W_l - W_shared. None = train from scratch (standard LoRA init: A Gaussian, B zero).
    relaxed_init_from_checkpoint: str | None = None
    relaxed_init_strategy: Literal["average", "stepwise", "lower"] = "average"

    # MoEUT (variant `autoregressive_moe_moeut`, Csordas et al. 2024, "MoEUT: Mixture-of-Experts Universal Transformers",
    # arXiv 2405.16039, docs/looped_moeut.md): a group of G distinct layers repeated n_layers / G times, with sigma-MoE
    # feed-forwards and SwitchHead attention (ffn_type: moe) or a dense FFN and dense gated attention (ffn_type: mlp).
    # Defaults are the official code's (github.com/robertcsordas/moeut, MoEUTLM) where it has one.
    moeut_group_size: int = 2  # G: distinct layers per group; n_layers must be a multiple of it
    moeut_ff_n_experts: int = 64  # sigma-MoE experts per layer (no default in the code; chosen per model size)
    moeut_ff_expert_size: int = 128  # hidden width of each sigma-MoE expert
    moeut_ff_k: int = 8  # sigma-MoE experts active per token
    moeut_ff_expert_dropout: float = 0.0  # drop experts from the selection while training (not used in the paper)
    moeut_att_n_experts: int = 8  # SwitchHead value/output experts per head; 1 = dense attention with an output gate
    moeut_att_k: int = 2  # SwitchHead experts active per head
    moeut_att_expert_dropout: float = 0.0  # as moeut_ff_expert_dropout, for the attention experts
    moeut_head_dim: int | None = None  # d_head of Q/K/V; None = d_model // n_heads
    moeut_rope_fraction: float = 0.5  # share of each head's channels that RoPE rotates (the code's rotate_fraction)
    moeut_ffn_entropy_reg: float = 0.01  # gamma: weight of the sigma-MoE entropy balancing loss
    moeut_att_entropy_reg: float = 0.001  # delta: weight of the SwitchHead entropy balancing loss

    # Training-free looping retrofit (variant `autoregressive_moe_retrofit`, Sun et al. 2024 "Transformer Layers as
    # Painters", arXiv 2407.09298): load a trained plain checkpoint and, at inference only, re-run the blocks
    # [retrofit_start, retrofit_end) (0-based, end exclusive). Painters' start_layer N is start = N + 1, end = n_layers - N.
    retrofit_checkpoint: str | None = None  # the trained `autoregressive` / `autoregressive_moe` checkpoint to loop
    retrofit_start: int | None = None  # first block of the window
    retrofit_end: int | None = None  # one past the last block of the window
    retrofit_repeats: int = 1  # K: passes over the window (block, loop_parallel); 1 = the trained model in block mode
    # block = run the window K times in a row | loop_parallel = average the window's blocks on one input, K times |
    # middle_repeat = every window slot runs block n_layers // 2 (needs retrofit_repeats: 1)
    retrofit_mode: Literal["block", "loop_parallel", "middle_repeat"] = "block"

    # Tiny Recursive Model (variant `autoregressive_moe_trm`, Jolicoeur-Martineau 2025, arXiv 2510.04871; docs/looped_trm.md):
    # ONE tiny network of n_layers post-norm blocks updates a latent z (n times, z = net(x + y + z)) and then the answer y
    # (y = net(y + z)); that is repeated T times (T - 1 without gradient), and up to N_sup supervision steps carry (y, z).
    trm_latent_steps: int = 6  # n (L_cycles in the official code): latent updates per recursion
    trm_recursions: int = 3  # T (H_cycles): recursions per supervision step, the first T - 1 without gradient
    trm_supervision_steps: int = 16  # N_sup (halt_max_steps): maximum deep-supervision steps per batch
    trm_eval_supervision_steps: int | None = None  # steps at validation / generation; None = trm_supervision_steps (the code)
    trm_halt_exploration_prob: float = 0.1  # halt_exploration_prob: chance a position gets a random minimum of 2..N_sup steps
    trm_halt_loss_weight: float = 0.5  # weight of the halting BCE (0.5 in the code, 1 in the paper's pseudocode)
    trm_norm_eps: float = 1e-5  # epsilon of the parameter-free post-norm RMSNorm (rms_norm_eps)
    trm_ema: bool = False  # keep an EMA of the weights and evaluate / generate with it (ema=True in the README runs)
    trm_ema_rate: float = 0.999  # ema_rate

    # Offset-conditioned MTP (off by default = the DeepSeek-V3 depths above). With it on, ONE MTP module replaces the `mtp_depth`
    # chained depths, and every training step each sequence gets an offset n in 1..mtp_depth (so `mtp_depth` is the number
    # of offsets, N). At position t the module reads the trunk state h(t), the real token x(t+n) and a learned embedding of n,
    # and predicts x(t+n+1); n = 1 is exactly DeepSeek's depth 1.
    # The offsets are STRATIFIED over the global batch of a step (batch_size x accum_steps x data-parallel ranks): the list
    # 1..N is repeated to fill it, the remainder (G mod N offsets) is added, and the whole list is shuffled, so every offset is
    # used floor(G / N) times per step and a micro-batch of 1 is just one slice of that plan.
    mtp_offset_conditioning: bool = False
    mtp_offset_seed: int | None = None  # seed of the offset order; None = train.seed
    # Which offsets get the extra sequence when G is not a multiple of N: "balanced" = the least-used ones so far (random
    # ties), so the totals over the run stay within 1; "random" = a fresh random subset every step.
    mtp_offset_remainder: Literal["balanced", "random"] = "balanced"
    # Offsets each sequence trains per step (offset mode): 1 = a single offset (default), K = a combination of K distinct
    # offsets, so the module runs K times per sequence. 1 .. mtp_depth.
    mtp_offsets_per_sequence: int = 1
    # True (default): stratified plan over the global batch (every offset and every combination equally often).
    # False: every sequence draws its offsets independently (balanced only in expectation).
    mtp_offset_stratified: bool = True

    # How the losses of the several offsets / depths are combined into the MTP term (which lambda then weights):
    # "sum" adds them up (L_1 + L_2 + ... + L_N, each averaged over its own sequences), "mean" divides by their number.
    # None = the mode's default: "mean" for DeepSeek-V3's depths (as in the paper), "sum" for offset-conditioned MTP.
    mtp_loss_reduction: Literal["sum", "mean"] | None = None

    # Speculative decoding: tokens drafted per round, from 1 to mtp_depth. Every draft costs one pass of the MTP module(s);
    # the trunk then checks all of them in one pass, so the output never depends on this number (it only changes the speed).
    mtp_draft_tokens: int = 1

    # The transformer block(s) inside each MTP depth. The width and the number of heads are the trunk's (the depth
    # reads the trunk's hidden states and shares its rotary positions); the rest defaults to the trunk's values, as
    # when None. DeepSeek-V3 uses one block per depth.
    mtp_n_layers: int = 1  # blocks per MTP depth
    mtp_d_ff: int | None = None  # None = d_ff (the expert width for a mixture of experts)
    mtp_ffn_type: Literal["mlp", "moe"] | None = None  # None = ffn_type

    # Name of a registered positional encoding (see hale_llm.nn.positional): rope | learned.
    pos_encoding: str = "rope"
    # Name of a registered norm layer (see hale_llm.nn.norm): layer | rms.
    norm_type: str = "layer"
    rope_theta: float = 10_000.0
    # Stretch RoPE beyond the trained length (see hale_llm.nn.positional.scaling):
    # none | linear | yarn. `rope_scaling_factor` = target length / trained length;
    # `rope_original_length` is the length the weights were trained at.
    rope_scaling: str = "none"
    rope_scaling_factor: float = 1.0
    rope_original_length: int = 4096

    @model_validator(mode="after")
    def _check_shapes(self) -> "ModelConfig":
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.moe_top_k > self.moe_num_experts:
            raise ValueError(
                f"moe_top_k={self.moe_top_k} cannot exceed moe_num_experts={self.moe_num_experts}"
            )
        if self.loop_mean_recurrence < 1 or (self.loop_eval_recurrence is not None and self.loop_eval_recurrence < 1):
            raise ValueError("loop_mean_recurrence and loop_eval_recurrence must be at least 1")
        if self.loop_mean_backprop is not None and self.loop_mean_backprop < 1:
            raise ValueError(f"loop_mean_backprop={self.loop_mean_backprop} must be at least 1")
        if not 0.0 < self.loop_decay_init < 1.0:
            raise ValueError(f"loop_decay_init={self.loop_decay_init} must be strictly between 0 and 1")
        if self.additive_state_init not in ("random", "zero"):  # also caught when set after loading (no assignment check)
            raise ValueError(f"additive_state_init={self.additive_state_init!r} must be 'random' or 'zero'")
        if self.fully_looped_num_loops < 1 or (
            self.fully_looped_eval_loops is not None and self.fully_looped_eval_loops < 1
        ):
            raise ValueError("fully_looped_num_loops and fully_looped_eval_loops must be at least 1")
        if self.ut_prelude_layers < 0 or self.ut_coda_layers < 0 or self.ut_recurrent_layers < 1:
            raise ValueError("ut_prelude_layers and ut_coda_layers must be >= 0 and ut_recurrent_layers >= 1")
        if self.ut_act_max_steps < 1:
            raise ValueError(f"ut_act_max_steps={self.ut_act_max_steps} must be at least 1")
        if not 0.0 < self.ut_act_epsilon < 1.0:
            raise ValueError(f"ut_act_epsilon={self.ut_act_epsilon} must be strictly between 0 and 1")
        if self.ut_act_loss_weight < 0:
            raise ValueError(f"ut_act_loss_weight={self.ut_act_loss_weight} cannot be negative")
        if min(self.huginn_prelude_layers, self.huginn_recurrent_layers, self.huginn_coda_layers) < 1:
            raise ValueError("huginn_prelude_layers, huginn_recurrent_layers and huginn_coda_layers must be at least 1")
        if self.huginn_mean_recurrence < 1 or self.huginn_backprop_depth < 1:
            raise ValueError("huginn_mean_recurrence and huginn_backprop_depth must be at least 1")
        if self.huginn_eval_recurrence is not None and self.huginn_eval_recurrence < 1:
            raise ValueError(f"huginn_eval_recurrence={self.huginn_eval_recurrence} must be at least 1")
        if self.huginn_sampling_sigma <= 0:
            raise ValueError(f"huginn_sampling_sigma={self.huginn_sampling_sigma} must be positive")
        if self.huginn_embed_scale is not None and self.huginn_embed_scale <= 0:
            raise ValueError(f"huginn_embed_scale={self.huginn_embed_scale} must be positive")
        if self.huginn_state_std is not None and self.huginn_state_std < 0:
            raise ValueError(f"huginn_state_std={self.huginn_state_std} cannot be negative")
        if self.ouro_max_steps < 1:
            raise ValueError(f"ouro_max_steps={self.ouro_max_steps} must be at least 1")
        if self.ouro_stage == 2 and self.ouro_max_steps < 2:
            raise ValueError("ouro_stage=2 trains on the loss change between steps, so it needs ouro_max_steps >= 2")
        if self.ouro_entropy_beta < 0:
            raise ValueError(f"ouro_entropy_beta={self.ouro_entropy_beta} cannot be negative")
        if self.ouro_gate_slope <= 0:
            raise ValueError(f"ouro_gate_slope={self.ouro_gate_slope} must be positive")
        if not 0.0 <= self.ouro_exit_threshold <= 1.0:
            raise ValueError(f"ouro_exit_threshold={self.ouro_exit_threshold} must be between 0 and 1")
        if self.ouro_exit_step is not None and not 1 <= self.ouro_exit_step <= self.ouro_max_steps:
            raise ValueError(f"ouro_exit_step={self.ouro_exit_step} must be between 1 and ouro_max_steps={self.ouro_max_steps}")
        if not 0.0 <= self.stars_coef < 1.0:
            raise ValueError(f"stars_coef={self.stars_coef} must be in [0, 1) (the next-token loss is scaled by 1 - stars_coef)")
        if self.stars_power_iters < 1:
            raise ValueError(f"stars_power_iters={self.stars_power_iters} must be at least 1")
        if not 0.0 <= self.stars_start_fraction <= 1.0:
            raise ValueError(f"stars_start_fraction={self.stars_start_fraction} must be between 0 and 1")
        if self.stars_log_normal_sigma <= 0:
            raise ValueError(f"stars_log_normal_sigma={self.stars_log_normal_sigma} must be positive")
        if not 1 <= self.stars_loop_min <= self.stars_loop_max:
            raise ValueError(
                f"need 1 <= stars_loop_min={self.stars_loop_min} <= stars_loop_max={self.stars_loop_max}"
            )
        if self.relaxed_num_loops < 1:
            raise ValueError(f"relaxed_num_loops={self.relaxed_num_loops} must be at least 1")
        if self.relaxed_lora_rank < 0:
            raise ValueError(f"relaxed_lora_rank={self.relaxed_lora_rank} cannot be negative (0 turns LoRA off)")
        if self.relaxed_lora_alpha is not None and self.relaxed_lora_alpha <= 0:
            raise ValueError(f"relaxed_lora_alpha={self.relaxed_lora_alpha} must be positive")
        if not 0.0 <= self.relaxed_lora_dropout < 1.0:
            raise ValueError(f"relaxed_lora_dropout={self.relaxed_lora_dropout} must be in [0, 1)")
        if len(set(self.relaxed_lora_targets)) != len(self.relaxed_lora_targets):
            raise ValueError(f"relaxed_lora_targets={self.relaxed_lora_targets} lists a target twice")
        self._check_moeut()
        if (self.retrofit_start is None) != (self.retrofit_end is None):
            raise ValueError("set both retrofit_start and retrofit_end, or neither")
        if self.retrofit_start is not None and not 0 <= self.retrofit_start < self.retrofit_end <= self.n_layers:
            raise ValueError(
                f"retrofit window [{self.retrofit_start}, {self.retrofit_end}) must satisfy "
                f"0 <= start < end <= n_layers={self.n_layers}"
            )
        if self.retrofit_repeats < 1:
            raise ValueError(f"retrofit_repeats={self.retrofit_repeats} must be at least 1")
        trm_counts = (self.trm_latent_steps, self.trm_recursions, self.trm_supervision_steps)
        if min(trm_counts) < 1 or (self.trm_eval_supervision_steps is not None and self.trm_eval_supervision_steps < 1):
            raise ValueError(
                "trm_latent_steps, trm_recursions, trm_supervision_steps and trm_eval_supervision_steps must be at least 1"
            )
        if not 0.0 <= self.trm_halt_exploration_prob <= 1.0:
            raise ValueError(f"trm_halt_exploration_prob={self.trm_halt_exploration_prob} must be between 0 and 1")
        if self.trm_halt_loss_weight < 0:
            raise ValueError(f"trm_halt_loss_weight={self.trm_halt_loss_weight} cannot be negative")
        if self.trm_norm_eps <= 0:
            raise ValueError(f"trm_norm_eps={self.trm_norm_eps} must be positive")
        if not 0.0 < self.trm_ema_rate < 1.0:
            raise ValueError(f"trm_ema_rate={self.trm_ema_rate} must be strictly between 0 and 1")
        if self.mtp_depth < 1:
            raise ValueError(f"mtp_depth={self.mtp_depth} must be at least 1")
        if self.mtp_loss_weight < 0 or (self.mtp_loss_weight_final is not None and self.mtp_loss_weight_final < 0):
            raise ValueError("mtp_loss_weight and mtp_loss_weight_final cannot be negative")
        if not 0.0 < self.mtp_switch_fraction < 1.0:
            raise ValueError(f"mtp_switch_fraction={self.mtp_switch_fraction} must be between 0 and 1")
        if not 1 <= self.mtp_draft_tokens <= self.mtp_depth:
            raise ValueError(
                f"mtp_draft_tokens={self.mtp_draft_tokens} must be between 1 and mtp_depth={self.mtp_depth}"
            )
        if not 1 <= self.mtp_offsets_per_sequence <= self.mtp_depth:
            raise ValueError(
                f"mtp_offsets_per_sequence={self.mtp_offsets_per_sequence} must be between 1 and mtp_depth={self.mtp_depth}"
            )
        if self.mtp_offset_seed is not None and not 0 <= self.mtp_offset_seed <= 2**31 - 1:
            raise ValueError(f"mtp_offset_seed={self.mtp_offset_seed} must be between 0 and {2**31 - 1}")
        if self.mtp_n_layers < 1:
            raise ValueError(f"mtp_n_layers={self.mtp_n_layers} must be at least 1")
        if self.mtp_d_ff is not None and self.mtp_d_ff < 1:
            raise ValueError(f"mtp_d_ff={self.mtp_d_ff} must be at least 1")
        return self

    def _check_moeut(self) -> None:
        """Validate the ``moeut_*`` block (MoEUT variant).

        Only checks that hold for every variant live here; the ones that depend on ``n_layers`` or the head width
        (``n_layers % moeut_group_size``, the number of rotated channels) are made by ``MoEUTBackbone``, so a config
        of another variant with, say, an odd ``n_layers`` is not rejected for a model it does not build.
        """
        for name in ("moeut_group_size", "moeut_ff_n_experts", "moeut_ff_expert_size", "moeut_ff_k",
                     "moeut_att_n_experts", "moeut_att_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name}={getattr(self, name)} must be at least 1")
        if self.moeut_ff_k > self.moeut_ff_n_experts:
            raise ValueError(f"moeut_ff_k={self.moeut_ff_k} cannot exceed moeut_ff_n_experts={self.moeut_ff_n_experts}")
        if self.moeut_att_n_experts > 1 and self.moeut_att_k > self.moeut_att_n_experts:
            raise ValueError(
                f"moeut_att_k={self.moeut_att_k} cannot exceed moeut_att_n_experts={self.moeut_att_n_experts}"
            )
        for name in ("moeut_ff_expert_dropout", "moeut_att_expert_dropout"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name}={getattr(self, name)} must be in [0, 1)")
        if self.moeut_head_dim is not None and self.moeut_head_dim < 2:
            raise ValueError(f"moeut_head_dim={self.moeut_head_dim} must be at least 2")
        if not 0.0 < self.moeut_rope_fraction <= 1.0:
            raise ValueError(f"moeut_rope_fraction={self.moeut_rope_fraction} must be in (0, 1]")
        if self.moeut_ffn_entropy_reg < 0 or self.moeut_att_entropy_reg < 0:
            raise ValueError("moeut_ffn_entropy_reg and moeut_att_entropy_reg cannot be negative")

    def mtp_reduction(self) -> str:
        """``"sum"`` or ``"mean"``: ``mtp_loss_reduction``, or the mode's default when it is None."""
        if self.mtp_loss_reduction is not None:
            return self.mtp_loss_reduction
        return "sum" if self.mtp_offset_conditioning else "mean"

    def mtp_loss_terms(self) -> int:
        """How many per-offset (per-depth) losses the MTP term adds up: ``mtp_depth`` when summed, else 1 (a mean)."""
        return self.mtp_depth if self.mtp_reduction() == "sum" else 1

    def mtp_block_config(self) -> "ModelConfig":
        """The settings the MTP blocks are built with: the trunk's, except where an ``mtp_*`` override is set."""
        update: dict = {}
        if self.mtp_ffn_type is not None:
            update["ffn_type"] = self.mtp_ffn_type
        if self.mtp_d_ff is not None:
            update["d_ff"] = update["moe_hidden_dim"] = self.mtp_d_ff
        return self.model_copy(update=update)
