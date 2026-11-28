# Configuration reference

Every run is a YAML file under `configs/`. A config **inherits** another with `inherits:` (any depth) and overrides only what it needs. Unknown keys are rejected (`extra: forbid` in the Pydantic schema).

```yaml
inherits: ../autoregressive/nano.yaml
variant: autoregressive_moe
model:
  d_ff: 384
  moe_top_k: 2
```

Schema lives in [`src/hale_llm/config/sections/`](../src/hale_llm/config/sections/) (one file per YAML block). [`RunConfig`](../src/hale_llm/config/run.py) composes them; [`load_config`](../src/hale_llm/config/load.py) handles YAML inheritance.

```bash
uv run hale-llm-train --config configs/autoregressive/small.yaml --no-resume
```

CLI flags (`--epochs`, `--steps`, `--resume`, `--prompt`, `--experiment`) override YAML after load.

---

## Inheritance

1. Load the file you pass (`--config`).
2. If it has `inherits:`, load that parent first, and its parent, to any depth. Cycles are rejected.
3. Deep-merge: nested dicts merge; scalars in the child **replace** the parent.

`inherits` is not a `RunConfig` field; it is stripped during merge.

---

## Top-level

| Key | Type | Default | How to use |
|---|---|---|---|
| `variant` | string, **required** | none | Which registered model, loss and sampler to use: `autoregressive` (dense) or `autoregressive_moe` (mixture of experts). Must match a `@register_variant` name. |
| `model` | object | see below | Architecture. |
| `train` | object | see below | Optimizer, schedule, backend. |
| `data` | object | see below | Dataset and context windows. |
| `tokenizer` | object | see below | Trained tokenizer settings. |
| `sample` | object | see below | Generation defaults. |
| `eval` | object | see below | Metrics. |
| `logging` | object | see below | Log level, log file, TensorBoard. |
| `experiment` | object | see below | Run folders. |
| `device` | string \| `null` | auto | `cuda`, `mps` or `cpu`. |

---

## `model`

One decoder-only transformer. The blocks are pre-norm: `x + attention(norm(x))`, then `x + ffn(norm(x))`.

| Key | Type | Default | How to use |
|---|---|---|---|
| `d_model` | int | `128` | Width. Must be divisible by `n_heads`. |
| `n_heads` | int | `4` | Attention heads of width `d_model / n_heads`. |
| `n_layers` | int | `4` | Blocks. |
| `d_ff` | int | `512` | Hidden width of the dense MLP, and of each MoE expert unless `moe_hidden_dim` is set. |
| `dropout` | float | `0.0` | Attention-weight, projection and FFN dropout. |
| `max_length` | int | from `data.context_window` | Derived. Set `data.context_window` instead. |
| `tie_embeddings` | bool | `true` | Share the token embedding with the output head. |
| `pos_encoding` | `rope` \| `learned` | `rope` | Registered in `hale_llm.nn.positional`. Logged when the model is built. |
| `norm_type` | `layer` \| `rms` | `layer` | Registered in `hale_llm.nn.norm`. |
| `rope_theta` | float | `10000` | RoPE base frequency. |
| `rope_scaling` / `rope_scaling_factor` / `rope_original_length` | | `none` / `1.0` / `4096` | `none`, `linear` or `yarn`; see [context_length.md](context_length.md). |

### Feed-forward and mixture of experts

| Key | Type | Default | How to use |
|---|---|---|---|
| `ffn_type` | `mlp` \| `moe` | `mlp` | `mlp` = Linear-GELU-Linear. `moe` = DeepSeek-style experts. `variant: autoregressive_moe` sets this to `moe` when the config loads. |
| `moe_num_experts` | int | `4` | Routed experts per layer. |
| `moe_top_k` | int | `2` | Routed experts each token uses. At most `moe_num_experts`. |
| `moe_num_shared` | int | `1` | Shared experts every token passes through. |
| `moe_hidden_dim` | int \| `null` | `null` | Expert hidden width; `null` = `d_ff`. |
| `moe_router` | string | `noisy_topk` | `topk` or `noisy_topk` (Gaussian noise while training). Registry: `hale_llm.nn.moe`. |
| `ffn_activation` | `gelu` \| `relu` \| `silu` \| `swiglu` \| `geglu` \| `reglu` | `gelu` | Activation of the dense `mlp`. The gated ones (`*glu`) add a third matrix (`ffn.gate`), so the layer is 1.5x larger at the same `d_ff`. |
| `moe_activation` | same names | `swiglu` | Activation of every expert, same options; gated ones have a third matrix `w3`. |
| `moe_aux_loss_coef` | float | `0.01` | Weight of the load-balancing loss added to the training loss (training only). |
| `mtp_depth` | int | `1` | `autoregressive_mtp` only: number of multi-token-prediction depths D. Tokens predicted per position = 1 (main head) + D. See `docs/mtp.md`. |
| `mtp_loss_weight` | float | `0.3` | `autoregressive_mtp` only: lambda in `next_token + lambda * (1/D) * sum(depth losses)` for the first part of training (training only). |
| `mtp_loss_weight_final` | float \| `null` | `0.1` | Lambda after the switch (DeepSeek-V3's step schedule). `null` = keep `mtp_loss_weight` for the whole run. |
| `mtp_switch_fraction` | float | `0.68` | Where the switch happens, as a fraction of the training steps (V3: 10 / 14.8). |
| `mtp_n_layers` | int | `1` | Transformer blocks per MTP depth. |
| `mtp_offset_conditioning` | bool | `false` | `true`: one MTP module predicts at an offset `n` in `1..mtp_depth`, assigned per sequence stratified over the global batch of each step (every offset used equally often), instead of `mtp_depth` chained depths. See `docs/mtp.md`. |
| `mtp_offset_seed` | int \| null | `null` | Seed of the offset plan (`null` = `train.seed`). |
| `mtp_offsets_per_sequence` | int | `1` | Offset mode: how many distinct offsets each sequence trains per step (1..`mtp_depth`). The module runs once per offset, so the cost grows with it. |
| `mtp_offset_stratified` | bool | `true` | Offset mode: plan the offsets (and combinations of `mtp_offsets_per_sequence` offsets) over the whole global batch so each is used equally often. `false` = independent draws per sequence. |
| `loop_prelude_layers` / `loop_recurrent_layers` / `loop_coda_layers` | int | thirds of `n_layers` | Looped variant (`autoregressive_moe_looped`): blocks run once before the loop, blocks inside the loop, and blocks run once after it. Must add up to `n_layers`. |
| `loop_mean_recurrence` | int | `8` | Looped variant: `mu_rec`, the mean number of loops per sequence in training (Poisson), and the default depth at test time. |
| `loop_mean_backprop` | int | `ceil(mu_rec / 2)` | Looped variant: how many of the last loops get a gradient (`mu_bwd`). |
| `loop_sampling` | `poisson` \| `fixed` | `poisson` | Looped variant: how each sequence's number of loops is drawn. |
| `loop_eval_recurrence` | int | `mu_rec` | Looped variant: loops at validation and generation. |
| `loop_decay_init` | float | `sqrt(1/5)` = `0.4472` | Looped variant: initial `A_bar`, the state's decay per loop, strictly between 0 and 1. The paper gives no value; this is the official code's `ssm_decay`. |
| `loop_state_std` / `loop_state_seed` | float / int | `sqrt(2 / (5 d))` / `0` | Looped variant: std of the random initial state, and the seed of the fixed one used at evaluation. |
| `loop_init` | `scaled_zero` \| `small_init` \| `effective_depth` | `scaled_zero` | Looped variant: weight init. `scaled_zero` (Parcae's Transformer setup, Table 18): every Linear and the embedding at N(0, 2 / (5 d)), the residual output projections (attention output, FFN / expert output) at zero. `small_init` (the RDM setup, Table 17): N(0, 2 / (5 d)) everywhere. `effective_depth`: N(0, 0.02), residual outputs at `0.02 / sqrt(2 (prelude + recurrent x mu_rec + coda))`. The injection (`log_A`, `Delta`, `B`) and readout keep their own init in every mode. The default changed from `effective_depth` to `scaled_zero`: a config that omits the field gets a different fresh init than before; checkpoints still load (no parameter or buffer changed). The official code truncates its normals at 3 sigma and draws truncated-orthogonal matrices (`init_orthogonal=True`); this code draws plain normals. |
| `additive_state_init` | `random` \| `zero` | `random` | Additive looped variant (`autoregressive_moe_looped_additive`, `h_{t+1} = R(h_t + e)`, see `docs/looped_additive.md`): initial state `h_0`. `random` = Parcae's (uses `loop_state_std` / `loop_state_seed`); `zero` = Yang et al. 2023. All `loop_*` fields except `loop_decay_init` apply to this variant too. |
| `additive_prelude_norm` | bool | `true` | Additive looped variant: inject `e = LN(P(s))` (Parcae). `false` = the raw prelude output (Yang et al., Geiping et al.). |
| `additive_state_norm` | bool | `false` | Additive looped variant: `true` adds a norm after every loop, `h_{t+1} = LN(R(h_t + e))` (Yang et al.'s `ln_f` inside the loop). |
| `fully_looped_num_loops` | int | `12` | Fully Looped Transformer (`autoregressive_moe_fully_looped`, arXiv 2605.18797): how many times the whole stack of `n_layers` blocks runs in training (fixed). |
| `fully_looped_eval_loops` | int | `fully_looped_num_loops` | Fully Looped Transformer: loops at validation and generation. |
| `fully_looped_supervised_loops` | `end` \| `few` \| `step` | `end` | Fully Looped Transformer: which loops the training loss reads (`end`: the last one; `few`: loops `2K//3 .. K-1`, about the last third; `step`: every loop); the loss is their mean. |
| `ut_prelude_layers` / `ut_recurrent_layers` / `ut_coda_layers` | int | `0` / `1` / `0` | UT-ACT variant (`autoregressive_moe_ut_act`, docs/looped_ut_act.md): plain blocks before the loop, blocks in the shared recurrent unit, plain blocks after. Must add up to `n_layers`; 0 / 1 / 0 is the pure Universal Transformer. |
| `ut_act_max_steps` | int | `16` | UT-ACT: the most steps any position can take. It also sets the size of the learned step table and the depth used to scale the residual init. Backprop runs through all steps, so training keeps activations for up to this many passes of the recurrent unit. |
| `ut_act_epsilon` | float | `0.01` | UT-ACT: a position halts once its summed halting probability exceeds `1 - epsilon`. |
| `ut_act_halting_bias_init` | float | `1.0` | UT-ACT: starting bias of the sigmoid halting unit. |
| `ut_act_loss_weight` | float | `0.01` | UT-ACT: ponder loss weight, `weight * mean(n_updates + remainders)`, added in training only. |
| `ut_act_type` | `basic` \| `accumulated` \| `random` | `basic` | UT-ACT: how the step outputs are combined (t2t `act_type`); `random` draws the halting probability at random. |
| `ut_position_signal` | `timing` \| `model` | `timing` | UT-ACT: `timing` adds the sinusoidal position signal at every step (`pos_encoding` unused); `model` uses `pos_encoding` (RoPE) in the blocks. |
| `ut_step_signal` | `learned` \| `sinusoid` \| `none` | `learned` | UT-ACT: the step embedding added at every step. |
| `huginn_prelude_layers` / `huginn_recurrent_layers` / `huginn_coda_layers` | int | `2` / `4` / `2` | Huginn variant (`autoregressive_moe_huginn`, `docs/looped_huginn.md`): blocks before, inside and after the recurrent core. Must add up to `n_layers`. |
| `huginn_mean_recurrence` | int | `32` (nano: `8`) | Huginn: `r_bar`, mean loops in training (log-normal Poisson, mean `r_bar + 1`) and the loops at test time. |
| `huginn_backprop_depth` | int | `8` (nano: `4`) | Huginn: `k`, only the last `k` loops of a step get a gradient. |
| `huginn_sampling` / `huginn_sampling_sigma` | `lognormal_poisson` \| `fixed` / float | `lognormal_poisson` / `0.5` | Huginn: how the depth is drawn (once per batch), and the log-normal sigma. |
| `huginn_eval_recurrence` | int \| null | `null` = `r_bar` | Huginn: loops at validation and generation. |
| `huginn_qk_bias` | bool | `true` | Huginn: learnable query / key biases (no other biases). |
| `huginn_embed_scale` / `huginn_state_std` | float \| null | `sqrt(d)` / `sqrt(2/(5d)) * scale` | Huginn: embedding scale `gamma`, and the std of the random initial state. |
| `huginn_eval_state` / `huginn_state_seed` | `fixed` \| `random` / int | `fixed` / `0` | Huginn: initial state at evaluation (a fixed seeded table, or fresh noise as in the official code), and its seed. |
| `ouro_max_steps` | int | `4` | Ouro (`autoregressive_moe_ouro`, [docs/looped_ouro.md](looped_ouro.md)): `T_max`, how many times the whole stack is run. |
| `ouro_entropy_beta` | float | `0.1` | Ouro: `beta` of the Stage I loss `sum_t p(t) L_t - beta H(p)`. |
| `ouro_stage` | `1` \| `2` | `1` | Ouro: 1 = LM and exit gate together; 2 = frozen LM, gate-only adaptive exit loss. |
| `ouro_gate_slope` / `ouro_gate_threshold` | float / float | `50.0` / `0.005` | Ouro Stage II: `k` and `gamma` in the label `w = sigmoid(k (I - gamma))`. |
| `ouro_stage2_init_checkpoint` | path \| `null` | `null` | Ouro Stage II: the Stage I checkpoint to load before freezing the LM. |
| `ouro_exit_mode` | `q_exit` \| `fixed` | `q_exit` | Ouro: how validation and generation choose each token's exit step. |
| `ouro_exit_threshold` | float | `1.0` | Ouro: `q` of Q-exit, in [0, 1]; lower exits earlier. |
| `ouro_exit_step` | int \| `null` | `T_max` | Ouro: the step of the fixed mode, 1-based (1..`T_max`); the official `exit_at_step` is 0-based. |
| `stars_coef` | float in [0, 1) | `0.1` | STARS variant (`autoregressive_moe_looped_stars`, arXiv 2605.26733): lambda in `(1 - lambda) * next_token + lambda * Jacobian penalty`. `0` turns the penalty off. A value above 0 cannot be combined with `train.lean.compile: true` (no double backward under `torch.compile`; the model refuses to build). See [looped_stars.md](looped_stars.md). |
| `stars_power_iters` | int | `1` | STARS: power-iteration steps for the probe direction `v` (more = closer to the squared spectral radius). |
| `stars_start_fraction` | float in [0, 1] | `0.2` | STARS: the penalty is off for this fraction of the training steps (the official code starts it after its 2000 warmup steps of 10000). |
| `stars_loop_sampling` | `parcae` \| `log_normal` | `parcae` | STARS: training depths from Parcae's `loop_sampling` (per sequence), or STARS' log-normal (one depth per batch). |
| `stars_log_normal_mu` / `stars_log_normal_sigma` / `stars_loop_min` / `stars_loop_max` | float / float / int / int | `1.7` / `0.4` / `1` / `16` | STARS, `log_normal` only: depth = `round(LogNormal(mu, sigma))` clipped to `[min, max]` (the paper's math setting). |
| `relaxed_num_loops` | int | `2` | Relaxed recursive variant (`autoregressive_moe_relaxed`, `docs/looped_relaxed.md`): times the `n_layers` shared blocks are run; depth = `n_layers x loops`. |
| `relaxed_sharing` | `cycle` \| `sequence` | `cycle` | Relaxed variant: block order `0 1 .. K-1` repeated, or each block `B` times in a row. |
| `relaxed_lora_rank` / `relaxed_lora_alpha` / `relaxed_lora_dropout` | int / float \| null / float | `16` / `null` (= rank) / `0.0` | Relaxed variant: LoRA rank (`0` = plain Recursive Transformer), scale `alpha / r`, and input dropout. |
| `relaxed_lora_targets` | list | `[query, key, value, output, ffn]` | Relaxed variant: projections that get a per-loop LoRA delta. |
| `relaxed_moe_lora_experts` | `all` \| `shared` | `all` | Relaxed variant with `ffn_type: moe`: LoRA on every expert or on the shared expert(s) only. |
| `relaxed_init_from_checkpoint` / `relaxed_init_strategy` | str \| null / `average` \| `stepwise` \| `lower` | `null` / `average` | Relaxed variant: convert a trained `n_layers x loops`-layer checkpoint (shared-weight init + SVD LoRA init). |
| `moeut_group_size` | int | `2` | MoEUT variant (`autoregressive_moe_moeut`, [docs/looped_moeut.md](looped_moeut.md)): `G`, distinct layers per group; the group runs `n_layers / G` times, so `n_layers` must be a multiple of it. |
| `moeut_ff_n_experts` / `moeut_ff_expert_size` / `moeut_ff_k` | int | `64` / `128` / `8` | MoEUT: sigma-MoE experts per layer, hidden width of each, experts per token (`ffn_type: moe`). |
| `moeut_att_n_experts` / `moeut_att_k` | int | `8` / `2` | MoEUT: SwitchHead value/output experts per head and experts per head per token. `1` = dense attention with an output gate. `ffn_type: mlp` always uses 1. |
| `moeut_ff_expert_dropout` / `moeut_att_expert_dropout` | float | `0.0` | MoEUT: chance of dropping each expert from the selection in training (not used in the paper). |
| `moeut_head_dim` | int \| null | `d_model / n_heads` | MoEUT: width of each head's Q/K/V. |
| `moeut_rope_fraction` | float | `0.5` | MoEUT: share of each head's channels that RoPE rotates. |
| `moeut_ffn_entropy_reg` / `moeut_att_entropy_reg` | float | `0.01` / `0.001` | MoEUT: weights (gamma, delta) of the entropy balancing losses of sigma-MoE and SwitchHead. They replace `moe_aux_loss_coef` for this variant. |
| `retrofit_checkpoint` | str \| null | `null` | Retrofit (`autoregressive_moe_retrofit`, training-free, see `docs/looped_retrofit.md`): the trained `autoregressive` / `autoregressive_moe` checkpoint to loop. `--checkpoint` overrides it. |
| `retrofit_start` / `retrofit_end` | int | required | Retrofit: the window `[start, end)` of blocks that is looped (0-based, end exclusive). |
| `retrofit_repeats` | int | `1` | Retrofit: `K`, the passes over the window (`1` in `block` mode = the trained model). |
| `retrofit_mode` | `block` \| `loop_parallel` \| `middle_repeat` | `block` | Retrofit: run the window `K` times in a row, average its blocks on one input `K` times (Painters), or run the centre block in every slot (Painters; `K` must be 1). |
| `trm_latent_steps` | int | `6` | TRM (`autoregressive_moe_trm`, `docs/looped_trm.md`): `n`, latent updates `z = net(x + y + z)` per recursion. The one network has `n_layers` blocks. |
| `trm_recursions` | int | `3` | TRM: `T`, recursions per supervision step; the first `T - 1` run without gradient. |
| `trm_supervision_steps` | int | `16` | TRM: `N_sup`, maximum deep-supervision steps per batch (all run inside one optimizer step). |
| `trm_eval_supervision_steps` | int \| null | `null` | TRM: supervision steps at validation and generation (never halted); `null` = `trm_supervision_steps`. |
| `trm_halt_exploration_prob` | float | `0.1` | TRM: chance a position must run a random minimum of 2..`N_sup` steps before it may halt. |
| `trm_halt_loss_weight` | float | `0.5` | TRM: weight of the halting BCE (target: the predicted token is right). |
| `trm_norm_eps` | float | `1e-5` | TRM: epsilon of the parameter-free post-norm RMSNorm. |
| `trm_ema` / `trm_ema_rate` | bool / float | `false` / `0.999` | TRM: keep an EMA of the weights (updated after every optimizer step) and evaluate / generate with it. |
| `mtp_offset_remainder` | `balanced` \| `random` | `balanced` | When the global batch `G` (= batch x accum x ranks) is not a multiple of `mtp_depth`, who gets the extra sequences: the least-used offsets (totals stay within 1) or a fresh random subset. |
| `mtp_loss_reduction` | `sum` \| `mean` \| null | `null` | How the offset (or depth) losses are combined: `sum` = `L_1 + ... + L_N`, `mean` divides by their number. `null` = `sum` for offset-conditioned MTP, `mean` (DeepSeek's `1/D`) for the chained depths. |
| `mtp_draft_tokens` | int | `1` | Tokens drafted per speculative-decoding round, `1..mtp_depth`, in both modes. Never changes the output, only the speed. |
| `mtp_d_ff` | int \| `null` | `null` | Feed-forward (or expert) width of the MTP blocks; `null` = `d_ff`. |
| `mtp_ffn_type` | `mlp` \| `moe` \| `null` | `null` | Feed-forward type of the MTP blocks; `null` = `ffn_type`. |

---

## `train`

| Key | Type | Default (schema / `base.yaml`) | How to use |
|---|---|---|---|
| `epochs` | int \| `null` | `null` / `2000` | Full passes over the loader. If set, **wins** over `steps`. CLI: `--epochs`. |
| `steps` | int \| `null` | `300` / `null` | Optimizer steps if `epochs` is `null`. CLI: `--steps` (ignored when `--epochs` is set). |
| `lr` | float | `1e-3` / `3e-4` | AdamW learning rate. |
| `batch_size` | int | `8` / `32` | Sequences per step. `drop_last=True`; if the split is smaller than this, the loader is empty. |
| `weight_decay` | float | `0.1` | AdamW decay (weight matrices only). |
| `log_every` | int | `50` / `100` | Log loss / lr / grad every N steps. |
| `grad_clip` | float | `1.0` | Global grad-norm clip. `0` or very large disables in practice if you change code; keep `1.0`. |
| `seed` | int | `0` | `torch.manual_seed`. |
| `checkpoint_path` | string | `checkpoints/last.pt` | Overwritten by the experiment layout to `.../checkpoints/last.pt`. |
| `resume` | bool | `true` / `false` | Continue an interrupted run: attach to the `latest` run folder (or `experiment.name`) and load its `resume.pt` if there is one; otherwise start from step 0. CLI `--resume` / `--no-resume`. See `docs/training.md`. |
| `loss_type` | `ce` \| `focal` \| `label_smoothing` | `ce` | Registered token loss. Add more with `@register_token_loss`. |
| `focal_gamma` | float | `2.0` | Focal focusing (`loss_type: focal`). |
| `focal_alpha` | float | `1.0` | Focal class weight. |
| `trainer` | `lean` \| `torchtitan` | `lean` | Training backend; see [training.md](training.md). `lean.*` and `titan.*` hold each backend's settings. |
| `optimizer_type` | `adamw` \| `adam` \| `sgd` \| `muon` \| `dion` | `adamw` | Default `adamw` is the "very vanilla" LLM recipe: betas `(adam_beta1, adam_beta2)` = (0.9, 0.95), `adam_eps` 1e-8, `weight_decay` 0.1 and `grad_clip` 1.0, weight decay only on weight matrices (not norms, biases, embeddings).  `muon` uses Muon on the 2-D hidden weights and AdamW (at `lr`) on embeddings, the output head, norms and biases. `dion` does the same with Microsoft's Dion (see below); it is opt-in. |
| `adam_beta1` / `adam_beta2` | float | `0.9` / `0.95` | AdamW betas. |
| `adam_eps` | float | `1e-8` | AdamW epsilon. |
| `muon_lr` | float | `0.02` | Learning rate of the Muon group. |
| `muon_momentum` | float | `0.95` | Muon momentum. |
| `dion_lr` | float | `0.02` | Learning rate of the Dion group (the package scales it by `sqrt(d_out / d_in)` per matrix). |
| `dion_mu` | float | `0.95` | Dion momentum. |
| `dion_rank` | int | `768` | Largest rank of the low-rank power iteration; capped at the smaller side of each matrix. Smaller is cheaper; `rank >= min(d_out, d_in)` is full rank, like Muon. |
| `label_smoothing` | float | `0.1` | Smoothing when `loss_type: label_smoothing`. |

**Schedule:** `epochs: 2000` and `steps: null` → 2000 epochs. `epochs: null` and `steps: 1000` → enough epochs to cover 1000 steps.

---

## `data`

`null` on sizes means **use the entire Hugging Face split**, not “no data.”

| Key | Type | Default | How to use |
|---|---|---|---|
| `source` | `huggingface` \| `overfit` | `huggingface` | Hub corpus vs repeated overfit string. `overfit_text` set also enables overfit. |
| `dataset` | string | `roneneldan/TinyStories` | Hub id: `load_dataset(dataset, subset, split=...)`. |
| `subset` | string \| `null` | `null` | Config name. `null` if the dataset has no configs (TinyStories has none). WikiText-2: `Salesforce/wikitext` + `wikitext-2-raw-v1`. |
| `train_split` | string | `train` | Split name on the Hub. |
| `val_split` | string | `validation` | Some datasets use `test` or `valid`. |
| `text_field` | string | `text` | Column with raw text. |
| `cache_dir` | string \| `null` | `null` | Hugging Face cache. `null` → default `~/.cache/huggingface`. |
| `tokenizer_name` | string | `gpt2` | Only used when `tokenizer.source: pretrained`. |
| `train_size` | int \| `null` | `100000` | Keep the first N Hub **rows** (not windows). `null` = all. TinyStories has 2.1M stories, so the default caps it; WikiText-2 is small enough for `null`. |
| `val_size` | int \| `null` | `1000` | Same for validation. |
| `context_window` | int | `128` | Tokens per training example **and the model's context length**. Rows are tokenised, an EOS token is appended after each, the stream is cut into back-to-back windows of this size (no overlap, no padding, remainder dropped). The log prints how many windows result. |
| `overfit_text` | string \| `null` | `null` | If set (or `source: overfit`), skip the Hub and pack this string. |
| `n_overfit_copies` | int | `64` | Repeated copies so `batch_size` and `drop_last` still work. |
| `add_special_tokens` | bool | `false` | Reserved for tokenizer encode; packed windows are encoded without special tokens (EOS is added between documents). |

### Recipes

TinyStories, 100k stories (current default):

```yaml
data:
  source: huggingface
  dataset: roneneldan/TinyStories
  subset: null
  train_size: 100000
  val_size: 1000
  context_window: 128
```

Full WikiText-2:

```yaml
data:
  dataset: Salesforce/wikitext
  subset: wikitext-2-raw-v1
  train_size: null
  val_size: null
```

Subset for debugging:

```yaml
data:
  train_size: 512
  val_size: 128
  context_window: 64
```

WikiText-103:

```yaml
data:
  subset: wikitext-103-raw-v1
```

Overfit:

```yaml
data:
  source: overfit
  overfit_text: "hello world this is a tiny overfit sentence"
  n_overfit_copies: 64
```

---

## `sample`

Used by `hale-llm-sample`, `hale-llm-infer` and `hale-llm-chat`.

| Key | Type | Default | How to use |
|---|---|---|---|
| `max_new_tokens` | int | `32` / `64` | Tokens to generate; generation also stops at EOS. |
| `temperature` | float | `1.0` | Softmax temperature. Lower = steadier text. |
| `prompt` | string | `"hello"` | Default prompt. CLI `--prompt` overrides. |
| `speculative` | bool | `true` | `autoregressive_mtp` only: draft with the MTP depths and verify with the trunk (exact); `false` = plain sampling. |

---

## `eval`

| Key | Type | Default | How to use |
|---|---|---|---|
| `metrics` | list of strings | `loss`, `perplexity`, `bits_per_token`, `token_accuracy` | Names from the metric registry (`topk_accuracy` is optional). Unknown names error. CLI `hale-llm-eval --metrics loss,perplexity`. |
| `every_n_epochs` | int \| `null` | `1` | Kept for configs; the lean trainer validates every `train.lean.eval_every` steps. |
| `max_batches` | int \| `null` | `null` | Cap validation batches. |

---

## `logging`

| Key | Type | Default | How to use |
|---|---|---|---|
| `level` | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` | `INFO` | Loguru level. CLI `--log-level`. |
| `log_file` | string \| `null` | `logs/hale_llm.log` | Redirected to `.../logs/train.log` under the experiment. `null` = stderr only. |
| `tensorboard` | bool | `true` | Write scalars. |
| `tensorboard_dir` | string | `runs` | Redirected to the run `tb/`. `tensorboard --logdir data/experiments`. |

The lean trainer writes TensorBoard logs to `<run>/tb/` (`tensorboard --logdir data/experiments`):

| Group | Tags | When |
|---|---|---|
| `train/` | `loss` (optimised), `ce_loss` (next-token loss alone), `perplexity`, `bits_per_token`, `grad_norm`, `grad_clipped`, `lr` (`lr_group1` for Muon), `lr_scale`, `tokens_seen`, `tokens_per_sec`, `step_seconds`, `epoch` | every optimizer step |
| `train/` | `moe_balance_loss` (mean over layers; 1.0 = perfectly even routing) | every step, MoE only |
| `val/` | `loss`, `perplexity`, `bits_per_token` | at step 0, every `train.lean.eval_every` steps, and the last step |
| `moe/` | `expert_share_max`, `expert_share_min`, and the same per layer (`layerN/...`) | every `train.log_every` steps, MoE only |
| `model/`, `system/` | `parameters`, `weight_norm`, `gpu_memory_gb` (CUDA) | `parameters` once, the rest every `log_every` steps |
| `context/` | `window` | every step |

The full resolved config is stored as text under `run/config`. `moe/expert_share_*` is the fraction of routing
decisions an expert received: with `E` experts an even split is `1/E`, so a max far above that or a min near 0
means the router is collapsing. `hale-llm-eval` writes `eval/*` scalars.

## `experiment`

| Key | Type | Default | How to use |
|---|---|---|---|
| `enabled` | bool | `true` | If `true`, checkpoints/logs/tb live under `root`. Tests set `false`. |
| `root` | string | `data/experiments` | Parent directory. |
| `name` | string \| `null` | `null` | Folder name. `null` → `<variant>_<YYYYMMDD_HHMMSS>`. CLI `--experiment NAME` reuses a folder. |
| `source_yaml` | string \| `null` | set at load | Path of the YAML you passed; do not set by hand. |

Layout:

```
data/experiments/<variant>/<variant>_<stamp>/
  config.yaml
  configs/
  checkpoints/last.pt
  logs/train.log
  tb/
latest -> <that folder>
```

---

## CLI vs YAML

| Command | Required | Useful flags |
|---|---|---|
| `hale-llm-train` | `--config` | `--no-resume` new run; `--experiment NAME`; `--epochs` / `--steps`; `--trainer`; `--dry-run` |
| `hale-llm-sample` | `--config` | `--experiment`, `--prompt`, `--checkpoint` |
| `hale-llm-eval` | `--config` | `--experiment`, `--metrics a,b` |
| `hale-llm-infer` / `hale-llm-chat` | `--config` | `--experiment`, `--checkpoint`, `--max-new-tokens`, `--temperature` |

Sample / eval attach to `latest` unless `--experiment` is set. They do not create a new run folder.

### Tokenizer, context stages, RoPE scaling

| Key | Default | Notes |
|---|---|---|
| `tokenizer.source` | `trained` | `trained` learns a byte-level tokenizer from the training split each run; `pretrained` uses `data.tokenizer_name`. See [tokenizer.md](tokenizer.md). |
| `tokenizer.kind` | `superbpe` | `superbpe` or `bpe` (registry). |
| `tokenizer.vocab_size` | `null` | `null` = chosen from the model size (32,768 under 500M parameters). |
| `tokenizer.vocab_policy` | `by_model_size` | Registry of sizing rules. |
| `tokenizer.transition_fraction` / `stage2_max_tokens` / `min_frequency` | `0.8` / `2000000` / `2` | SuperBPE stage split and limits. |
| `tokenizer.path` | `data/tokenizer` | Leave it at the default and every run gets its own `<run>/tokenizer`. Set it (as `configs/base.yaml` does: `data/tokenizers/tinystories_superbpe_shared`) and all runs share that one tokenizer: trained by the first run, reused by the rest. See [tokenizer.md](tokenizer.md). |
| `data.long_doc_fraction` / `long_doc_min_tokens` | `0` / `null` | Share of windows from naturally long documents. |
| `train.context_stages` | `[]` | Context-extension schedule; see [context_length.md](context_length.md). |
| `model.rope_scaling` / `rope_scaling_factor` / `rope_original_length` | `none` / `1.0` / `4096` | `none`, `linear` or `yarn`. |

### How text becomes training windows

```mermaid
flowchart LR
  R["dataset rows<br/>(one document each)"] --> T["tokenise each row"]
  T --> E["append EOS after each<br/>(the stop token)"]
  E --> S["one long token stream"]
  S --> C["cut into back-to-back<br/>context_window chunks"]
  C --> W["N windows<br/>(remainder dropped)"]
  W --> L["labels = window shifted by one<br/>(every position predicts the next token)"]
```

Why non-overlapping: one forward pass over a window already gives a next-token prediction at
every position, so overlapping windows would only repeat tokens (more compute, no new data).
Overlap (a stride smaller than the window) is useful for *evaluating* perplexity, not for training.

**Stop token.** `<|endoftext|>` (id 0 in a trained tokenizer, 50256 in GPT-2) is the document separator and the stop token:
autoregressive generation ends when it is produced, and every generator cuts its text at the first
one. No start token is added. For reference, gpt-oss (`o200k_harmony` tokenizer) also does not
prepend a start token when generating; `gpt_oss/generate.py` encodes the prompt as-is and stops on
`<|endoftext|>` (id 199999). The tokenizer has no pad token: windows are always full, and reusing
EOS as padding would make the model ignore the stop token.

**Context length.** `data.context_window` is the only place to set it. gpt-oss similarly keeps the
model's native context in its config (`initial_context_length: 4096`, used for RoPE scaling) and
takes the runtime context from `--context-length`.

## Mixture of experts: how it differs from DeepSeek-V3

`DeepseekMoE` follows the DeepSeek layout (always-on shared experts plus routed experts, the expert-level
balance loss `E * sum(share_i * mean_prob_i)` of DeepSeek-V2), and it is checked against an independent
per-token computation in `claude_tests/unit/test_feed_forward_activations.py`. Differences from the V3 paper, none of them bugs:

- the router weights are a softmax over the chosen top-k scores (Mixtral style); V3 uses sigmoid scores
  normalised over the chosen experts;
- balancing uses the auxiliary loss (`moe_aux_loss_coef`); V3 balances with a bias that is adjusted without a loss;
- every layer is a mixture of experts (V3 keeps its first three layers dense), and padding tokens are routed and
  counted in the balance loss like any other token.

## Dion optimizer and extra dependencies

`train.optimizer_type: dion` is opt-in (the default stays `adamw`). Hidden 2-D weights are updated by Dion, a low-rank
orthonormal update (Ahn et al., 2025); embeddings, the output head, routers, norms and biases use AdamW without weight
decay. It uses the single-device `dion.DionSimple`, so it works with the lean trainer on one GPU or on CPU. `dion` compiles its
updates with `torch.compile(fullgraph=True)`, where PyTorch's default of 8 recompiles turns the 9th distinct parameter shape
into a crash; the optimizer raises that limit to 64 when it is built. A ready
config is `configs/examples/dion_rope_rms.yaml`.

`pyproject.toml` now also depends on:

| Package | Why | Notes |
|---|---|---|
| `dion` (from `github.com/microsoft/dion`) | the Dion optimizer | MIT; installed straight from Git |
| `torchtitan` | the multi-GPU `train.trainer: torchtitan` backend | BSD-3-Clause; imports `triton`, so it only loads on Linux/CUDA |
| `transformer_engine[pytorch]` | FP8 / FP4 kernels | Apache-2.0; Linux only (marker `sys_platform == 'linux'`), built against CUDA, resolved from `https://pypi.nvidia.com/` |

Nothing in the lean trainer imports `torchtitan` or `transformer_engine` yet; they are installed for the GPU backends.
