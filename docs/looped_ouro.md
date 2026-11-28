# Ouro: a looped language model with a learned exit

Variant `autoregressive_moe_ouro`, config `configs/autoregressive_moe_ouro/nano.yaml`.

Equation numbers below are those of arXiv v2; v1 numbers the Stage I loss Eq. 3 and the Stage II equations Eq. 4-5, and does not number the exit distribution.

Sources:
- Zhu et al. 2025, "Scaling Latent Reasoning via Looped Language Models" (Ouro, ByteDance Seed), arXiv 2510.25741 (v2 HTML, including Appendix A).
- The official implementation (Apache-2.0; reimplemented here, nothing copied): `modeling_ouro.py` and `config.json` of [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) (the 2.6B file is byte-identical). No official training code has been published. The project page (ouro-llm.github.io) links only third-party repositories.

## In plain words

A normal transformer runs its blocks once. Ouro runs **the same stack of blocks several times** (`T_max` recurrent steps, 4 in the released models). Every step ends with the final norm, and that normalised state is the input of the next step. After every step:

- the shared LM head turns the state into next-token logits, and
- a tiny **exit gate** (one linear unit) gives `lambda_t`, the probability of stopping at this step if the token has not stopped yet.

Together the gates give each token an **exit distribution** `p(t) = lambda_t * prod_{j<t}(1 - lambda_j)`. The last step gets whatever mass is left, so `p` sums to 1.

Training:
- **Stage I** (`ouro_stage: 1`). The loss is the expected next-token loss over the exit steps, `sum_t p(t) L_t`, minus `beta` times the entropy of `p`. Without the entropy term the gate collapses onto the last step. With a uniform prior this objective is the negative ELBO `sum_t p L_t + beta KL(p || uniform)` up to the constant `beta log T_max`.
- **Stage II** (`ouro_stage: 2`). The LM is frozen and only the gate learns. For each token it checks how much step `t` improved the loss over step `t-1` (`I_t`) and turns that into a soft label: "continue" when `I_t` is clearly above `gamma = 0.005`, "exit" when it is not. The gate is trained on that label with a binary cross-entropy.

Inference: **Q-exit** stops a token at the first step where the cumulative exit probability reaches `q`. **Fixed** mode stops every token at one chosen step.

```mermaid
flowchart TD
    T[tokens] --> E[embedding]
    E --> B["n_layers sandwich blocks<br/>(norm -> attn -> norm -> +, norm -> FFN -> norm -> +)"]
    B --> N[final RMSNorm]
    N --> H["h_t"]
    H -->|"next step (t < T_max)"| B
    H --> LM["shared LM head -> logits_t"]
    H --> G["exit gate: lambda_t = sigmoid(w h_t + b)"]
    G --> P["p(t) = lambda_t prod_{j<t}(1-lambda_j), remainder on T_max"]
    LM --> L1["Stage I: sum_t p(t) CE_t - beta H(p)"]
    P --> L1
    LM -. detached .-> L2["Stage II: BCE(1-lambda_t, sigmoid(k (I_t - gamma)))"]
    G --> L2
    P --> Q["inference: first t with CDF(t) >= q, or a fixed step"]
```

## Config fields

| Field | Default (nano) | Meaning |
|---|---|---|
| `ouro_max_steps` | 4 | `T_max`, the number of recurrent steps |
| `ouro_entropy_beta` | 0.1 | `beta` (paper: 0.1 in Stage 1a, which trains from scratch, then 0.05) |
| `ouro_stage` | 1 | 1 = LM and gate with Eq. 4 (v2; Eq. 3 in v1); 2 = frozen LM, gate-only adaptive loss |
| `ouro_gate_slope` / `ouro_gate_threshold` | 50 / 0.005 | `k` and `gamma` of Stage II |
| `ouro_stage2_init_checkpoint` | null | Stage I checkpoint loaded before Stage II |
| `ouro_exit_mode` | `q_exit` | `q_exit` or `fixed`, for validation and generation |
| `ouro_exit_threshold` | 1.0 | `q` (the released `config.json` uses `early_exit_threshold: 1.0`, so it always takes the last step) |
| `ouro_exit_step` | null (`T_max`) | the step used in fixed mode, **1-based** (1..`T_max`). The official `exit_at_step` is 0-based, so its `exit_at_step = k` is our `ouro_exit_step = k + 1` |

The nano config also sets `norm_type: rms` and `tie_embeddings: false`, as Ouro does. `ffn_type: moe` is the default here. `ffn_type: mlp` with `ffn_activation: swiglu` gives the dense SwiGLU model of the paper.

Running Stage II: train Stage I, then set `ouro_stage: 2` and `ouro_stage2_init_checkpoint: <run>/checkpoints/last.pt` and train again.

## Faithfulness

| Paper / official code | Ours |
|---|---|
| Eq. 1, `OuroModel.forward` loop over `total_ut_steps`, whole stack `self.layers[:num_hidden_layers]` | `src/hale_llm/nn/looped_ouro/ouro_backbone.py` `run_steps` (l. 116) and `_step` (l. 103) |
| `hidden_states = self.norm(hidden_states)` inside the loop; the normed state feeds the next step | `ouro_backbone.py:107` |
| `self.early_exit_gate = nn.Linear(hidden_size, 1)` on the normed state | `src/hale_llm/nn/looped_ouro/exit_gate.py`, `ouro_backbone.py:76` |
| Shared `lm_head` applied to every step | `ouro_backbone.py` `step_logits` (l. 140) |
| `OuroDecoderLayer`: `input_layernorm`, attn, `input_layernorm_2`, add; `post_attention_layernorm`, MLP, `post_attention_layernorm_2`, add | `src/hale_llm/nn/looped_ouro/sandwich_block.py:38` |
| Eq. 3 in v2 (unnumbered in v1, Sec. 3.2) and the `pdf_list` loop of `OuroForCausalLM.forward` | `src/hale_llm/nn/looped_ouro/exit_distribution.py:30` (`exit_log_probs`) |
| CDF and Q-exit (`t_exit = min{m : CDF(m) >= q}`), and the threshold branch of the code | `exit_distribution.py:46` (`exit_cdf`), `:57` (`q_exit_steps`), `ouro_backbone.py` `forward` (l. 144) |
| `exit_at_step` (static exit, 0-based) | `ouro_backbone.py` `forward`, fixed mode (`exit_step`, 1-based) |
| Eq. 4 in v2 / Eq. 3 in v1 (Stage I) with beta from Table 1 / Sec. 4.3 | `src/hale_llm/models/models_looped_ouro/objectives.py:23` |
| Eq. 5-6 in v2 / Eq. 4-5 in v1 (Stage II), `k = 50`, `gamma = 0.005`, `(1/T_max) sum_{t=2}^{T_max}`, LM frozen and detached | `objectives.py:41`, `models_looped_ouro/loss.py` (Stage II branch), `models_looped_ouro/model.py` `_prepare_stage_two` |
| Init: HF `_init_weights`, N(0, 0.02), zero biases (so `lambda` starts at 0.5) | `ouro_backbone.py:83` |
| `tie_word_embeddings: false`, RMSNorm, RoPE, SwiGLU | `configs/autoregressive_moe_ouro/nano.yaml` |

## Where we differ, and what the sources do not say

- **Sandwich norm.** The paper (Sec. 4.1) only mentions a norm before each sub-layer. The code also normalises each sub-layer's output. We follow the code.
- **Norm between steps.** The final norm runs after every step and feeds the next step. This is in the code but not written in Eq. 1. We follow the code.
- **Per-token vs per-sequence loss.** Eq. 2 sums over positions and writes `p(t | x)`. The code's gate works per position. Here both objectives are per token and are **averaged** over valid tokens rather than summed. That only rescales the loss.
- **Log-space exit probabilities.** We compute `p` and the CDF in log space (`logsigmoid`), and the last CDF value is exactly 1. The code builds them with linear-space products and a `cumsum`. The values agree up to rounding (tested).
- **The HF `labels` path** computes a loss on the *expected logits* `sum_t p_t logits_t`. That is not the paper's training objective, so we do not use it. The paper's Eq. 4 (v2; Eq. 3 in v1) is the Stage I loss. The "weighted exit" inference mode (`use_weighted_exit`) is not implemented.
- **Validation loss** (not in the paper). In eval mode, the loss is the plain next-token loss of the exit-selected logits, so it is comparable with the other variants.
- **Stage II details the paper leaves open.** Padding is ignored by averaging over valid tokens. The frozen LM runs in **eval mode** under `no_grad` (dropout and MoE router noise off, mode restored afterwards), so its per-step losses, and therefore the labels `w_t`, are deterministic; the paper does not say. Loading the Stage I weights with `ouro_stage2_init_checkpoint` is ours, because the trainer has no "initialise from" option.
- **Which gate Stage II trains.** v2's Eq. 6 pairs `w_t` with `lambda_t`, and we follow it. v1's prose says the loss matches `lambda^(t-1)` with `w^(t)`, while its own Eq. 5 also uses `lambda^(t)`.
- **bf16.** The gate logits and the exit-distribution functions are computed in float32 even under autocast, so `sum p = 1` and `CDF(T_max) = 1` hold exactly.
- **Stage II labels at zero improvement.** With `k = 50` and `gamma = 0.005`, the label for zero improvement is `w = sigmoid(-0.25) = 0.44`, so the gate is only pushed towards `lambda ~ 0.56` there, not towards 1. This is exactly the paper's formula.
- **Hyperparameters.** `T_max = 4` matches the released models. `beta = 0.1` is the paper's from-scratch Stage 1a value; the paper later lowers it to 0.05.
- **Geometric priors** (Appendix A ablation) are not implemented. The paper's method uses the uniform prior.
- **MoE.** Ouro is dense. With `ffn_type: moe`, `DeepseekMoE` overwrites `aux_loss` on every call, so the backbone collects `auxiliary_loss(layers)` after every gradient step and averages over the `T_max` steps into `backbone.moe_balance_loss`. The loss adds `moe_aux_loss_coef * moe_balance_loss`. Every step has a gradient, since Ouro does not truncate backprop. In Stage II (no gradient) the term is 0.
- **No residual-scaled init.** The other backbones of this repo shrink the residual output weights with depth. Ouro's code does not, and the post-sub-layer norms make that scale irrelevant to the forward pass anyway.
- **KV cache.** The official code keeps one cache per (step, layer) (`UniversalTransformerCache`, index `current_ut * num_layers + layer_idx`). The paper (Sec. 5.4.2) shows that decoding can reuse only the last step's cache. This repo's attention has no KV cache, so the sampler recomputes the prefix each token, like the other samplers. Because of that, `next_token_logits` can **stop looping** as soon as the new token exits. Early exit therefore saves real compute in generation, and the logits are identical to the full forward at the last position (tested). In a full-sequence forward with Q-exit, all `T_max` steps are always computed, as in the official code, because later tokens attend to every step's states.
- **Memory.** Stage I needs the logits of all `T_max` steps for the backward pass (`T_max x B x S x V`).
