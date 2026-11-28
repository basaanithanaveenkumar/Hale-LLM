# Tiny Recursive Model (TRM) as a causal language model

Variant `autoregressive_moe_trm`, config `configs/autoregressive_moe_trm/nano.yaml`.

Sources:
- Paper: A. Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks", arXiv 2510.04871 (Fig. 3 pseudocode, Sec. 4.1-4.8, "Ideas that failed").
- Official code (MIT): github.com/SamsungSAILMontreal/TinyRecursiveModels. The files compared against are `models/recursive_reasoning/trm.py`, `models/losses.py` (`ACTLossHead`, `stablemax_cross_entropy`), `models/layers.py` (`rms_norm`, `CastedLinear`, `SwiGLU`), `models/common.py` (`trunc_normal_init_`), `models/ema.py`, `pretrain.py` (`train_batch`, the EMA), and `config/arch/trm.yaml` / `config/cfg_pretrain.yaml`.

## The idea in plain words

TRM has ONE small network (2 transformer blocks). It keeps two vectors for every position:

- `y`, the current answer. The LM head reads it to predict the next token.
- `z`, a latent "scratchpad".

A **recursion** first improves the scratchpad `n` times with `z = net(x + y + z)`, where `x` is the embedded input. It then improves the answer once with `y = net(y + z)`. Because `x` is in the sum, the network can tell which of the two jobs it is doing. A **supervision step** runs `T` recursions. Only the last recursion is backpropagated; the first `T - 1` run without gradient and just move `(y, z)` to a better starting point. **Deep supervision** repeats supervision steps up to `N_sup` times. Each step starts from the previous step's `(y, z)` with its gradient cut, and each step has its own loss. A small **halting head** learns to predict "my answer is already right". During training, positions where it says so stop being supervised.

```mermaid
flowchart TD
    T[tokens] --> E["x = sqrt(d) * embed(tokens)"]
    I["y_init, z_init (fixed vectors)"] --> C0["(y, z)"]
    E --> R
    C0 --> R
    subgraph S["one supervision step (x N_sup, carry detached between steps)"]
        R["deep recursion: T - 1 recursions without gradient, then 1 with gradient"]
        subgraph L["one recursion"]
            Z["z = net(z, x + y)   (n times)"] --> Y["y = net(y, z)"]
        end
        R --- L
        R --> H1["logits = lm_head(y)"]
        R --> H2["q_halt = halting(y)"]
        H1 --> LS["CE(logits, next token)"]
        H2 --> LH["0.5 * BCE(q_halt, argmax == next token)"]
    end
    R -- "(y, z).detach()" --> R
    H2 -. "training: q_halt > 0 stops supervising that position" .-> S
```

`net` is the same module in every box: one `TinyRecursiveNetwork` with `n_layers` post-norm blocks.

## Cost

The nano config uses `n = 6`, `T = 3` and `N_sup = 16`. One supervision step is `T (n + 1) = 21` network calls, 7 of them with gradient. A training batch costs up to `16 x 21 = 336` calls, or fewer when every position halts early. Validation and generation always cost 336, because the code never halts at evaluation. Each generated token therefore runs 336 calls of the 2-block net. `trm_eval_supervision_steps` lowers that cost, but then you are no longer evaluating the method as published. Training memory stays close to that of one supervision step, because each step's gradient part is checkpointed and recomputed in the backward. That recomputation adds 7 calls per step.

## Faithfulness table

| Paper / official code | Here |
|---|---|
| Fig. 3 `latent_recursion`: `z = net(x, y, z)` n times, then `y = net(y, z)`; code `L_level(z_L, z_H + input_embeddings)`, `L_level(z_H, z_L)` | `src/hale_llm/nn/looped_trm/trm_backbone.py`, `latent_recursion` |
| One network for both updates (code: only `L_level`, `H_layers` ignored) | `trm_backbone.py`, `self.net` (one `TinyRecursiveNetwork`) |
| Inputs summed (`ReasoningModule.forward`: `hidden_states + input_injection`; paper Sec. 4.3 `f(x + y + z)`) | `src/hale_llm/nn/looped_trm/tiny_recursive_network.py`, `forward` |
| Fig. 3 `deep_recursion`: `T - 1` under `torch.no_grad()`, the last with gradient | `trm_backbone.py`, `deep_recursion` (eval); `src/hale_llm/models/models_looped_trm/loss.py` steps 2-3 (training) |
| Carry detached between supervision steps (`new_carry = ...z_H.detach(), z_L.detach()`) | `loss.py` step 3; `trm_backbone.py`, `forward` |
| Post-norm block, `rms_norm` with no weight, eps 1e-5 | `src/hale_llm/nn/looped_trm/post_norm_block.py`, `parameter_free_rms_norm.py` |
| `H_init`, `L_init`: persistent buffers, `trunc_normal_init_(std=1)` | `trm_backbone.py` (`y_init`, `z_init`) |
| Embedding std `1/sqrt(d)`, scaled by `sqrt(d)`; `CastedLinear` truncated LeCun normal, zero bias | `src/hale_llm/nn/looped_trm/truncated_normal.py`, `trm_backbone.py`, `embed` |
| `q_head` zero weight, bias -5 | `src/hale_llm/nn/looped_trm/halting_head.py` |
| `no_ACT_continue: True`: halt only, no continue / bootstrap loss (paper Sec. 4.6) | `halting_head.py` (one output), `loss.py` |
| Halt BCE target = answer correct (`seq_is_correct`), loss `lm + 0.5 * q_halt` | `loss.py`, `_supervised_step` (per position, see below) |
| Train-time halting `q_halt > 0`, exploration `min_halt_steps`, always halt at `halt_max_steps`; no halting at eval | `src/hale_llm/nn/looped_trm/halting_policy.py`; `trm_backbone.py`, `forward` (eval, full steps) |
| `n = 6` (`L_cycles`), `T = 3` (`H_cycles`), `N_sup = 16` (`halt_max_steps`), 2 layers, `halt_exploration_prob 0.1` | `configs/autoregressive_moe_trm/nano.yaml` |
| SwiGLU, expansion 4 (`round(4 d 2/3)` up to a multiple of 256) | `nano.yaml` (`ffn_activation: swiglu`, `d_ff: 512` = that formula at d = 192) |
| RoPE | `model.pos_encoding: rope` (shared positional encoding) |
| Stable-max cross-entropy (`stablemax_cross_entropy`) | `src/hale_llm/models/models_looped_trm/stablemax_loss.py`, `train.loss_type: stablemax` |
| EMA 0.999 (`EMAHelper`, evaluates / checkpoints the EMA copy; README runs use `ema=True`) | `src/hale_llm/nn/looped_trm/weight_ema.py`, `models_looped_trm/model.py` (`trm_ema`) |
| No weight tying (appendix: tying "led to a massive generalization drop") | `nano.yaml` `tie_embeddings: false` |

## Adaptations and choices the sources do not make

**Causal attention.** TRM solves puzzles with full attention (`causal=False`). Here every block uses causal attention, and each position has its own `y_t` and `z_t`. Every operation except attention works one position at a time, and attention only looks back, so the logits at `t` depend only on tokens `0..t`. Generation can therefore use the plain token-by-token sampler. The tests check this both by changing later tokens and by appending tokens.

**Halting per position, not per sequence.** The code halts per puzzle: the Q head reads `z_H[:, 0]`, a puzzle-embedding slot that sees the whole grid through full attention, and the target is "every cell is right". Neither transfers to a language model:

1. Under causal attention, position 0 only sees token 0.
2. "Every next token in a 256-token window is the argmax" is essentially never true. The head would learn never to halt, and ACT would do nothing.

In a language model every position has its own answer, the next token. So the halting head reads each `y_t` (the paper writes `Q_head(y)`), and its BCE target is "the predicted token at `t` is right". That is the direct per-answer analogue of `seq_is_correct`. The policy (`q > 0`, exploration, always stop at `N_sup`) is applied per position.

A halted position stops contributing to the loss. Its `(y, z)` keep being updated, so that later positions see the same context they see at evaluation, where every position runs every step. The batch stops early once all supervised positions have halted. Halting never changes evaluation or generation, because evaluation always runs the full number of steps, as in the code.

**Deep supervision inside one optimizer step.** The paper's pseudocode calls `opt.step()` after every supervision step. The code runs one supervision step per training iteration and swaps halted puzzles for fresh ones. Neither fits the lean trainer, which takes one optimizer step per batch. So one loss call runs all the supervision steps (until everyone halts), and the optimised loss is

    loss = (1 / N_sup) * sum over the steps that ran of  [ mean over active positions of (CE + 0.5 * BCE) + moe_coef * balance_s ]

When all `N_sup` steps run, this is the **mean** of the per-step losses, and each step's term is normalised like one of the code's updates. A step skipped by early halting contributes nothing, just as halted examples in the code get no more updates. AdamW is roughly invariant to a global gradient scale, so the smaller total after an early stop barely changes the update.

The loss returns this sum as one differentiable scalar, and the trainer calls a single backward on it, exactly as for every other variant (the trainer is unchanged). The carry is detached between steps, so the steps' graphs are independent. One backward of the sum therefore gives exactly the gradient of one backward per step, which a test checks against a hand-written reference that does one backward per step. `x` is re-embedded every step, as in the pseudocode.

**Memory: activation checkpointing per step.** Holding all 16 steps' graphs until the backward runs out of memory at nano scale: one step's logits alone are `64 x 128 x 32768` floats. A first version was killed on a CPU dry run. So the gradient part of every step runs under `torch.utils.checkpoint`; that part is the last recursion, the two heads and the step loss. During the forward pass, each step keeps only its inputs (the carry `y`, `z` and the active-position mask). The backward then recomputes the steps one at a time. This is not in the paper or the code, which avoid the problem by calling backward after every step. It changes no value and no gradient, and costs one extra forward of `n + 1` network calls per step, about a third of a step's 21 calls. Checkpointing restores the random state, so even the noisy MoE router recomputes the same routing.

**What the training logs show.** `train/ce_loss` (`ntp_loss`) is the next-token loss averaged over all supervised steps, which is the quantity being optimised. Early steps are worse, so it sits above `train/trm_last_step_ntp_loss`, the loss of the final step. The final step's loss is the one comparable with validation and with other variants. Validation is the plain next-token loss after the full evaluation steps.

**The halting loss weight** is 0.5, as in the code. The paper's pseudocode adds the BCE with weight 1 (`trm_halt_loss_weight`).

**Shared layers.** Attention, the dense FFN and the MoE come from the repository (`MultiHeadAttention`, `build_ffn`), so that `ffn_type: mlp | moe` both work. Their biases (absent in the code) start at zero. The dense FFN width is `model.d_ff`. In the code the head dimension is `hidden_size // num_heads` and the attention has no output bias; here the shared attention is used as it is.

**Mixture of experts.** The paper's appendix says a SwiGLU MoE "decreased generalization massively" on puzzles. The nano config still sets `ffn_type: moe` because this repository is MoE-first; `ffn_type: mlp` gives the paper's dense network. `DeepseekMoE` overwrites its `aux_loss` on every call, so the backbone accumulates the balancing loss over every network call that runs with gradient (the `n + 1` calls of the last recursion of a step) and exposes their mean as `moe_balance_loss`. Each step's loss adds `moe_aux_loss_coef * moe_balance_loss`. Every step has the same number of gradient calls, so over a full run this is the mean over all `N_sup x (n + 1)` gradient calls.

**EMA.** EMA is optional (`trm_ema`, off in nano). The code turns it off by default, but every README run turns it on; on a large LM corpus overfitting, the reason the paper gives for EMA, matters less. The update needs no trainer support. The model registers PyTorch's global optimizer step post-hook (`torch.optim.optimizer.register_optimizer_step_post_hook`) once, and after any optimizer step it folds the parameters that optimizer holds into the average. Muon is an AdamW + Muon pair of inner optimizers, and each folds in only its own parameters, so every weight is averaged exactly once per step. fp16 steps that the scaler skips never call `step`, so they are not folded in. The hook only keeps weak references, so it never keeps a model alive. The averaged weights are persistent buffers, so they are saved in the checkpoint and used for evaluation and generation, as the code evaluates `ema_copy`.

**Stable-max** runs in float32. The code uses float64, which MPS does not support. Nano keeps `ce` so its loss is comparable with the other variants.

**Embeddings with a learned position table.** For a learned position table, the code averages it with the token embedding (`0.707 * (emb + pos)`). Here the shared encoding adds it, and the sum is then scaled by `sqrt(d)`. With RoPE (the default) this does not matter.

## Known differences from the official training (read before comparing results)

- **One optimizer update per batch instead of up to N_sup.** The paper's pseudocode and the official code take one optimizer step after every supervision step: up to `N_sup = 16` updates per batch, each step's gradient applied on its own with the full learning rate. Here the `N_sup` supervision steps share ONE update. Its gradient is the mean of the per-step gradients (sum divided by `N_sup`). So every sample gets about 16 times fewer parameter updates than in the official recipe. The effective learning-rate scale also differs: one step along the averaged direction, instead of 16 sequential steps where each step's gradient is computed at the weights the previous step produced. Learning rates and step counts from the paper therefore do not transfer one to one.
- **Different number of steps per position between training and evaluation.** In training, a position stops being supervised once it halts (`q > 0` after its exploration minimum), and the whole batch stops once every position has halted. Validation and generation always run `trm_eval_supervision_steps` (default `N_sup`) steps for every position and read the last answer. So at evaluation, positions that halted early in training are read at a step count where they were never supervised. Their states do keep being updated during training, so they are not out of distribution for the network, but they are not trained to stay correct there. The official code has the same asymmetry per puzzle ("always use max steps" at eval).
- **The EMA lags early in training.** With `trm_ema: true` at rate 0.999, the averaged weights have a time constant of about 1,000 optimizer steps. The shadow starts at the initial weights and has no bias correction, as in the code's `EMAHelper`, so the initial weights still make up `0.999^k` of it after `k` steps: about 37 % after 1k steps, 5 % after 3k. Validation and generation (which use the EMA) look worse than the raw weights for roughly the first thousand steps. Compare EMA runs only after that.
- **Generation recomputes the whole prefix.** The plain autoregressive sampler is used and there is no KV cache. For every new token the whole prefix runs through all `N_sup x T x (n + 1) = 336` network calls again. Generating `L` tokens therefore costs `O(L^2)` per network call: attention over the prefix for each new token, and the token-wise layers over the whole prefix again. Causality means a prefix's per-call states never change, so caching them is possible in principle, but it is not implemented here.

## What the sources do not say

- The paper never defines `y_init` and `z_init`; the code uses fixed std-1 vectors. This implementation follows the code.
- The paper does not say whether TRM halts at test time. The code never does ("always use max steps"), and this implementation follows the code.
- The paper's text says stable-max loss while its pseudocode says softmax cross-entropy. The code's ARC config uses stable-max. Both are available here.
- Nothing in the sources covers causal or language-model use. Every choice in the section above is this repository's own.
