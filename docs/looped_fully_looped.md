# Fully Looped Transformer (`autoregressive_moe_fully_looped`)

Source: Fu, Yang, Zhang, Ma, Chen, Li, Chang, *Simply Stabilizing the Loop via Fully Looped Transformer*,
arXiv [2605.18797](https://arxiv.org/abs/2605.18797) (2026). Official code:
[github.com/FuRuF-11/FullyLoopedTransformer](https://github.com/FuRuF-11/FullyLoopedTransformer) (built on nanochat;
the method is the `model_type="FLT"` branch of `GPT.forward` and `Block.forward` in `nanochat/gpt.py`).

This is the row "Fully Looped Transformer: good up to about 12 loops; gains within the trained range, unpredictable
beyond" of the table in `docs/looped_transformers.md`. The paper trains stably at 12 loops where the other looped
baselines collapse (Fig. 4), and Sec. 5.4 finds that extra test-time loops help up to the trained count and become
unpredictable after it.

## The idea in plain words

A plain looped transformer runs its stack of `L` blocks `K` times and hands the output of one pass to the **first**
layer of the next pass. The paper sees two problems when `K` grows: the gradient swings wildly early in training, and
the size of the hidden state keeps growing from loop to loop. It changes two things, and adds no parameters:

1. **Fully Looped Architecture.** Every loop starts again from the (normalised) token embedding, and the previous
   loop's output `h` is given to **every** layer of the next loop, not just the first.
2. **Attention Injection.** `h` is not added to the hidden state. It is used as the **query** of each block's own
   attention, with the same weights. The keys and values still come from the current hidden state. Softmax
   attention returns a weighted average of the current values, so `h` decides *what to look up* but cannot make the
   state bigger.

Loop 1 has no previous output, so it is a plain transformer. The whole stack is looped: there is no prelude and no
coda (unlike Parcae, `docs/looped_transformers.md`).

```mermaid
flowchart TD
  T["tokens"] --> E["embedding"] --> N0["norm: x0"]
  N0 --> L1["loop 1: blocks 1..L<br/>plain causal self-attention"]
  L1 --> H1["h1 = norm(output)"]
  N0 --> L2["loop 2: blocks 1..L restart from x0<br/>attention: Q = norm(h1), K = V = norm(z)"]
  H1 -->|"query of EVERY layer"| L2
  L2 --> H2["h2 = norm(output)"]
  N0 --> LK["loop K: same blocks, same weights"]
  H2 -.->|"..."| LK
  LK --> HK["hK = norm(output)"] --> HEAD["lm_head: logits"]
```

The training loss is the plain next-token loss on the last loop (`fully_looped_supervised_loops: end`, the paper's
setting). The official code can also average the loss over loops `2K//3 .. K-1`, about the last third (`few`; for K=4 that
is loops 2 and 3), or over every loop (`step`). Gradients
flow back through all `K` loops.

## Using it

```bash
uv run hale-llm-train --config configs/autoregressive_moe_fully_looped/nano.yaml --steps 2000 --no-resume
```

`model.ffn_type: moe` (the default in the nano config) uses the mixture-of-experts trunk; `mlp` gives the dense,
paper-faithful blocks. To look at test-time scaling, evaluate with a different `fully_looped_eval_loops`, or put
`"num_loops": k` in the batch. The paper sweeps `K in {1, 3, 6, 9, 12}`.

| Field | Default | Meaning |
|---|---|---|
| `fully_looped_num_loops` | 12 (nano: 4) | `K`, the number of loops in training |
| `fully_looped_eval_loops` | `K` | number of loops at validation and generation |
| `fully_looped_supervised_loops` | `end` | `end` / `few` / `step`: which loops the loss reads |

## Faithfulness

| Paper / official code | Ours |
|---|---|
| Eq. 1, whole stack looped; `for i in range(self.K)` over all `self.transformer.h` (`gpt.py`, branch `"FLT"`) | `nn/looped_fully_looped/fully_looped_backbone.py:148-160` |
| Every loop restarts from `x_i = norm(x_0)` | `fully_looped_backbone.py:137-138, 150` |
| `h = norm(x_i)`, the same norm feeds the next loop and the `lm_head` | `fully_looped_backbone.py:159`, `forward` at `:170` |
| Loop 1 is plain self-attention (`h is None`) | `fully_looped_backbone.py:151-152` |
| Eq. 3 / `Block.forward`: `x + attn(norm(h), norm(x), norm(x))`, then `x + mlp(norm(x))` | `nn/looped_fully_looped/injected_block.py:11` |
| AI reuses `W_Q, W_K, W_V, W_O`, applies RoPE to both Q and K, keeps the causal mask | `nn/looped_fully_looped/attention_injection.py:27-95` |
| Sec. 4.3 "supervising only the last step"; `loss_type` END / FEW (`range(2K//3, K)`) / STEP | `fully_looped_backbone.py:22-34`, `models/models_looped_fully_looped/loss.py:12` |
| `loss = torch.mean(torch.stack(loss_list))` (`scripts/base_train.py`) | `loss.py` (mean over supervised loops) |
| Full backprop through all K loops (activation offload only saves memory) | no `no_grad` anywhere in `encode_loops` |
| Fixed K in training; variable K at evaluation (`base_budget.py`, Sec. 5.4) | `fully_looped_eval_loops`, `num_loops` in the batch |
| No added parameters | same parameter count for any K (tested) |

## What the sources do not say, and what we chose

- **Mixture of experts.** The paper uses dense blocks. With `ffn_type: moe`, `DeepseekMoE` overwrites its balancing
  loss on every call, so the backbone reads it after **every** loop and stores the mean as `moe_balance_loss`. The
  loss adds `moe_aux_loss_coef * moe_balance_loss`. We use the mean rather than the sum so that the coefficient means
  the same as in the non-looped MoE model whatever `K` is.
- **Initialisation.** The official code uses nanochat's init: zero output projections, embedding `N(0, 1)`,
  `lm_head` `N(0, 0.001)`. We keep this repo's GPT-2 init, with the residual writers scaled by
  `1/sqrt(2 * n_layers)`. Every loop restarts its stream from `x_0`, so one stream only gets `2 * n_layers` writes,
  and the depth used is `n_layers`, not `n_layers * K`.
- **Norms.** The code's `norm` is RMSNorm without parameters. We use the configured `norm_type` everywhere:
  `embedding_norm` for `x_0`, the final `norm` for `h`, and the block's own `norm1` for both the query and key/value
  inputs of the injected attention. No new norm layer is added inside a block.
- **Evaluation of `few` / `step`.** Validation and generation read only the last loop. The official inference path
  also uses only the last loop's logits.
- **Not carried over (nanochat backbone choices, not part of FLT).** Logit soft-capping (`15 tanh(x/15)`), QK-norm,
  ReLU² MLP, untied embeddings, the Muon/AdamW recipe and the trapezoidal LR schedule. We also leave out the
  `FLT_res` ablation (which collapses in the paper), the `FLT_rl` and noise experiments, and caching only the last
  loop's K/V. Our sampler re-runs the whole prefix, so that caching rule does not come up.
- **Memory for `few` / `step`.** The official code checkpoints each loop's `lm_head`. We do not, which is fine at
  nano scale.
- **Licence.** The official repository has no licence file. Nothing was copied: this is a re-implementation from
  the paper and a reading of the code.
