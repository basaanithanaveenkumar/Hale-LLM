# Huginn: recurrent-depth latent reasoning

Variant `autoregressive_moe_huginn`, config `configs/autoregressive_moe_huginn/nano.yaml`.

Sources:
- Paper: Geiping et al. 2025, "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach",
  arXiv [2502.05171](https://arxiv.org/abs/2502.05171) (v2, including the appendix).
- Training code: [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining),
  `recpre/model_dynamic.py` (`RecurrentGPT`, `SandwichBlock`), `recpre/init.py` (`Init`, table `"takase"`),
  `recpre/config_dynamic.py`.
- Released model: [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125),
  `raven_modeling_minimal.py` (`RavenForCausalLM`) and `config.json`.
- Licence: re-implementation of Apache-2.0 reference code (seal-rg/recurrent-pretraining, huginn-0125); no code copied.

## The idea in plain words

A normal transformer runs each layer once. Huginn splits its layers into three groups. The **prelude** reads the
tokens and turns them into an "embedded input" `e`. The **recurrent core** is a small stack of layers that runs
again and again on a hidden state `s`. Each time it runs it sees the current state and `e`, glued together side by
side and squeezed back to the model width by one matrix (the **adapter**). The **coda** reads the final state and
predicts the next token.

The state starts as random noise. During training the number of loops is random each step (usually around `r_bar`,
sometimes much more). Only the last `k` loops are backpropagated, which keeps memory fixed. At test time you choose
the number of loops: more loops means more "thinking" for the same number of parameters.

Every layer uses a **sandwich norm**. The residual sum is normalised after attention and again after the MLP, so
the state cannot grow however many times the core is looped.

```mermaid
flowchart TD
    X[tokens x] --> E["gamma * E(x)<br/>gamma = sqrt(h)"]
    E --> P["prelude P<br/>l_P sandwich blocks"]
    P --> EMB[embedded input e]
    N["s_0 ~ TruncNormal(0, 2/5)"] --> CAT
    EMB --> CAT["concat [s, e]: 2h"]
    CAT --> A["adapter A: 2h -> h"]
    A --> R["core R<br/>l_R sandwich blocks"]
    R -->|"s_i, repeat r times<br/>(gradient only in the last k)"| CAT
    R --> NF1["n_f (final norm)"]
    NF1 --> C["coda C<br/>l_C sandwich blocks"]
    C --> NF2["n_f again (same weights)"]
    NF2 --> H["tied head -> logits"]
```

Training depth: `tau ~ N(log r_bar - sigma^2/2, sigma)`, `r ~ Poisson(e^tau) + 1`, drawn once per batch. The first
`max(r - k, 0)` loops run without a graph, and the last `min(k, r)` loops run with one.

## Faithfulness

| Paper / official code | Ours |
|---|---|
| Prelude / core / coda layout, Sec. 3.1; `RecurrentGPT.forward` | `src/hale_llm/nn/looped_huginn/huginn_backbone.py:115` (`encode`) |
| Sandwich block `x̂ = n2(x + Attn(n1 x))`, `x = n4(x̂ + MLP(n3 x̂))`, Sec. 3.2; `SandwichBlock.forward` | `src/hale_llm/nn/looped_huginn/sandwich_block.py:65` |
| Biases on q and k only (`qk_bias: true`, `bias: false`), Sec. 3.2 | `sandwich_block.py:53` (`_set_biases`) |
| Concatenation adapter `A: R^{2h} -> R^h`, no bias (`injection_type: linear`); `core_block_forward` | `huginn_backbone.py:68`, `huginn_backbone.py:188` (`_core_step`) |
| Embedding scale `gamma = sqrt(h)` (`embed_scale` of the takase init) | `huginn_backbone.py:65` |
| `ln_f` applied to the last state and after the coda ("used twice"); `iterate_forward` | `huginn_backbone.py:72`, `encode` steps 4-5 |
| Initial state "like-init": `trunc_normal(std_h, ±3 std_h) * gamma`, `sigma_s^2 = 2/5`; `initialize_state` | `huginn_backbone.py:179` (`_initial_state`) |
| Log-normal Poisson `poisson-lognormal-filling`: `t, s = max(r_bar-k,0), k`; `p = Poisson(LogNormal(log(t+s) - sigma²/2, sigma)) + 1`; `n = max(p-s,0)`, `k' = min(s,p)`; `randomized_iteration_sampler` | `src/hale_llm/nn/looped_huginn/depth_sampler.py:55` |
| One depth per micro-batch ("locked-step sampling", Sec. 4.1) | `depth_sampler.py` (one draw per call), `huginn_backbone.py:166` |
| Truncated backprop through the last `k` loops, Sec. 3.3; `iterate_forward` | `huginn_backbone.py:197` (`_iterate`) |
| Eval: `n = mean_recurrence`, `k = 0` (fixed recurrence count) | `huginn_backbone.py:166` (`_loop_counts`) |
| Takase init: trunc. normal `sigma_h² = 2/(5h)`, out-projections `sigma_out² = 1/(5hl)`, `l = l_P + r_bar l_R + l_C`; `recpre/init.py` | `src/hale_llm/nn/looped_huginn/takase_init.py:40` |
| Tied embeddings (`tie_embeddings: true`), `logit_scale = 1` | `huginn_backbone.py` step 6 of `__init__` |
| RMSNorm, gated SiLU MLP, RoPE base 50000 | `configs/autoregressive_moe_huginn/nano.yaml` (`norm_type: rms`, `ffn_activation: swiglu`, `rope_theta: 50000`) |

Where paper and code differ, this follows the code:
- The paper says the core output "is again rescaled with an RMSNorm `n_c`". The code applies `ln_f` once, after the
  last loop, and uses the same module after the coda. We do the same.
- `raven_modeling_minimal.py` initialises the second half of the gated MLP input matrix with the out-projection std.
  `recpre/init.py`, the training code, uses `sigma_h` for both halves. We follow `recpre`.

## What the sources do not say (choices made here)

- **Deterministic evaluation.** Their evaluation draws a fresh random `s_0` on every call. We use a fixed, seeded
  truncated-normal table `[max_length, h]` so validation losses do not move and a prefix's logits do not change when
  tokens are appended. `huginn_eval_state: random` gives their behaviour.
- **Evaluation grad mode.** Their eval runs every loop under `no_grad`. Ours follows the caller's grad mode, which is
  the same thing under `torch.no_grad`.
- **Sampler RNG.** `recpre` reseeds the depth draw from the step counter. We use torch's global CPU generator, as
  `raven_modeling_minimal.py` does. The trainer's RNG checkpointing already makes runs reproducible.
- **Nano scale.** The paper uses `r_bar = 32` and `k = 8`. In nano we use `r_bar = 8`, matching the Parcae nano
  variant's mean depth so the two run at equal mean compute, and `k = 4`, matching Parcae's backprop depth.
- **MoE trunk.** Huginn is dense, and `ffn_type: mlp` gives the faithful model. With `moe`, the balancing loss is
  collected after every gradient loop and averaged over those loops. Prelude and coda are added once. The result,
  `backbone.moe_balance_loss`, is weighted by `moe_aux_loss_coef` in `huginn_loss`. Averaging keeps the coefficient
  meaning the same as for a plain model. No-gradient loops are left out because they cannot train the router. Expert
  `w2` matrices are treated as out-projections in the init, and the router gets `sigma_h`.
- **Shared modules.** We reuse the shared per-head attention and `FeedForward`. The sandwich block removes their
  output and MLP biases and adds zero-initialised q/k biases. The shared attention keeps separate per-head q/k/v
  matrices; the official code fuses them into one `Wqkv`, which is mathematically the same. Dropout is inherited from
  the nano config (0.1); the paper does not use dropout. A learned positional table, if selected, keeps its own init.

## Not implemented

The shared autoregressive sampler re-encodes the whole text every step and keeps no KV cache. These test-time
features need a per-token, per-loop KV cache, so they are not implemented:
- zero-shot per-token adaptive exit (stop once the KL between successive loops is below `5e-4`, Sec. 6.1);
- KV-cache sharing across loops (`i mod k` cache slots, Sec. 6.2);
- continuous chain-of-thought warm start from the previous token's state (Sec. 6.3);
- self-speculative decoding (Sec. 6.4);
- the code's rarely used options (other injection types, step embeddings, test-time noise, curricula).

Generation runs the fixed `huginn_eval_recurrence` loops at every step. Pass `batch["num_loops"]` to measure
test-time scaling.
