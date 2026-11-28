# Looped transformers: why re-running layers works, and how to keep it stable

Notes for the `feature/looped_layer` branch. A looped transformer re-runs a block (or a window of layers) several times
instead of stacking new layers, so the model gets more depth without more parameters.

## Why re-running a block works

It works because the middle layers of a pre-norm model make small residual updates. Each pre-norm transformer layer is
exactly one forward Euler step with step size `h = 1`:

```
h_next = h + f(norm(h))        # one Euler step of  dh/dt = f(norm(h))
```

Re-running a block is therefore roughly like taking more integration steps along the same path.

```mermaid
flowchart LR
  H0["h (hidden state)"] --> B1["layer = one Euler step<br/>h + f(norm(h))"]
  B1 --> H1["h'"]
  H1 -->|"re-run the same layer"| B2["one more Euler step<br/>h' + f(norm(h'))"]
  B2 --> H2["h''"]
  H2 -.->|"more repeats"| HN["..."]
```

The catch is stability. It is limited to a small number of repeats `K` and a well-chosen window of layers. Nothing in a
normally trained model was trained to be contractive, so too many repeats push the hidden state off the distribution the
later layers expect.

```mermaid
flowchart TD
  A["re-run a window of layers"] --> B{"small K and a well-chosen window?"}
  B -- "yes" --> C["small residual updates:<br/>the state stays on-distribution"]
  B -- "no (too many repeats)" --> D["state drifts off-distribution:<br/>later layers see inputs they were never trained on"]
```

## The prelude / loop / coda layout

The stable layout keeps the first and last layers out of the loop. The prelude turns tokens into a hidden state, a window
of middle layers is repeated `R` times, and the coda turns the state into logits. This is the layout the notes call the
"prelude/coda layout from section 2".

```mermaid
flowchart LR
  T["tokens"] --> P["prelude layers<br/>(run once)"]
  P --> L["looped window<br/>(run R times)"]
  L -->|"repeat"| L
  L --> C["coda layers<br/>(run once)"]
  C --> O["logits"]
  INJ["injection of the prelude output<br/>(Parcae: stable injection)"] -.-> L
```

## Stability at a glance

| Variant | Training stability | Gains from extra test-time loops |
|---|---|---|
| Universal Transformer + ACT | Fragile (halting) | Weak |
| Additive injection | Collapses at high R | Weak |
| Huginn (concat + sandwich norm + random R) | OK with care | Moderate |
| Ouro (learned exit) | Good at scale | Drops past trained depth |
| Fully Looped Transformer | Good up to about 12 loops | Gains within trained range; unpredictable beyond |
| **Parcae** (ρ(Ā) < 1) | **Best (by design)** | Predictable, saturating |
| Any of these + **STARS** (Jacobian regularizer) | Good | **Best extrapolation** |
| TRM | Good at small scale | Good on puzzles |
| Relaxed sharing / shared MoE | Same as their injection rule | Same as their injection rule |
| Training-free retrofit | Not trained | Small K only |

```mermaid
quadrantChart
  title Stability versus gains from extra loops (qualitative, from the table)
  x-axis "Weak gains" --> "Strong, predictable gains"
  y-axis "Fragile training" --> "Stable training"
  quadrant-1 "Stable and predictable"
  quadrant-2 "Stable, modest gains"
  quadrant-3 "Fragile and weak"
  quadrant-4 "Gains but fragile"
  "Universal Transformer + ACT": [0.15, 0.15]
  "Additive injection": [0.2, 0.2]
  "Huginn": [0.5, 0.5]
  "Ouro": [0.4, 0.8]
  "Fully Looped Transformer": [0.55, 0.7]
  "Parcae": [0.8, 0.95]
  "Parcae + STARS": [0.95, 0.9]
```

The positions in the chart are a rough reading of the table's words, not measurements.

## The recommended combination for this code base

The stable combination is:

1. the prelude / loop / coda layout from section 2,
2. Parcae injection from section 3 (the spectral radius of the injection matrix `Ā` stays below 1, so the loop is
   contractive by design),
3. a random number of loops `R` during training,
4. optionally STARS, a Jacobian regularizer that gives the best extrapolation to more loops than were trained.

```mermaid
flowchart LR
  A["prelude / coda layout"] --> D["stable looped model"]
  B["Parcae injection<br/>ρ(Ā) < 1"] --> D
  C["random R during training"] --> D
  E["STARS (optional)<br/>Jacobian regularizer"] -.-> D
  D --> F["predictable, saturating gains<br/>from extra test-time loops"]
```

The `StableInjection` snippet from the earlier answer is meant to drop straight into the loop's `step()`.

## Gaps in these notes

The notes refer to material that was not part of the text they were written from, so it is not reproduced here: "section 2"
(the prelude/coda layout details), "section 3" (the Parcae injection) and the `StableInjection` snippet. Nothing in this
repository implements looping yet; the roadmap items are in [roadmap.md](roadmap.md) (looped transformers, adaptive
variants, using them for the middle layers only, and keeping loops and MTP depth to 8 at most, 4 being safer).

---

# The Parcae variant in this repo (`autoregressive_moe_looped`)

Implements the model of *Parcae: Scaling Laws For Stable Looped Language Models* (Prairie, Novack, Berg-Kirkpatrick, Fu;
[arXiv 2604.12946](https://arxiv.org/abs/2604.12946)) as the variant `autoregressive_moe_looped`, with the loops in the middle
layers. Try it with `uv run hale-llm-train --config configs/autoregressive_moe_looped/nano.yaml`.

Code: `nn/looped/stable_injection.py` (the injection), `nn/looped/recurrence_sampler.py` (per-sequence depths),
`nn/looped/looped_backbone.py` (the model and Algorithm 2), `models/models_looped/` (variant, loss, sampler).

## The algorithm, step by step

```mermaid
flowchart TB
  T["tokens s"] --> EMB["embedding"] --> P["prelude P<br/>(L_P blocks, run once)"] --> LN["LN"] --> E["e = LN(P(s))"]
  H0["h_0 ~ N(0, sigma^2 I)"] --> INJ
  E --> INJ["stable injection<br/>u = A_bar * h + B_bar e"]
  INJ --> R["recurrent blocks R<br/>(L_R blocks; their residuals add R_bar to u)"]
  R -->|"h_{t+1}"| CHK{"t < T ?"}
  CHK -- "yes: next loop" --> INJ
  CHK -- "no: h_T" --> RO["readout matrix C"]
  RO --> CODA["coda C<br/>(L_C blocks, run once)"] --> NORM["final norm"] --> HEAD["lm_head"] --> LOGITS["logits"]
  E -. "same e at every loop" .-> INJ
```

| Step | In the paper | In the code |
|---|---|---|
| 1. Prelude | `e = LN(P(s))` (Eq. 3) | `LoopedBackbone.encode`: embedding, `prelude` blocks, `prelude_norm` |
| 2. Initial state | `h_0 ~ N(0, sigma^2 I)` (Sec. 2.1, Alg. 1) | `_initial_state`: fresh noise in training, a fixed table in evaluation |
| 3. Parameters | `A = Diag(-exp(log_A))`, `A_bar = exp(Delta A)`, `B_bar = Delta B` (Sec. 4.1) | `StableInjection.state_decay()` and `input_gain()` |
| 4. One loop | `h_{t+1} = A_bar h_t + B_bar e + R_bar(h_t, e)` (Eq. 1, 3) | `_recurrent_step`: `R(A_bar h + B_bar e)`, where R's residual connections return the input and add `R_bar` |
| 5. Depth | `T ~ Lambda(mu_rec)` **per sequence** (Sec. 4.2) | `RecurrenceSampler.sample`: Poisson(`loop_mean_recurrence`) per sequence |
| 6. Truncated backprop | last `mu_bwd = ceil(mu_rec / 2)` loops get a gradient; `Lambda` depends on `mu_rec` alone (Sec. 4.2, Alg. 2 and 4) | `_run_loops`: rounds before `T_max - mu_bwd` run under `no_grad`; sequences with a smaller `T` sit out the first `T_max - T` rounds |
| 7. Output | `p = C(C h_T)` (Eq. 3) | `readout` matrix, then the coda blocks, the final norm and `lm_head` |

Why `R(A_bar h + B_bar e)` is the paper's `A_bar h + B_bar e + R_bar(h, e)`: Appendix C defines `R_bar` as the relative
contribution of the blocks, so a block stack that returns `x + (what it adds)` on the input `x = A_bar h + B_bar e` has
exactly this form.

## Why it is stable

The linearised loop `h_{t+1} = A_bar h_t + B_bar e` is stable only if `rho(A_bar) < 1`. Here `A_bar` is diagonal, so
`rho(A_bar) = max_i exp(-Delta_i exp(log_A_i))`, and `Delta = softplus(delta_raw) > 0` makes every entry lie in (0, 1) for
**any** parameter values. `B` stays unconstrained (the paper normalises its input `e` instead), and `A`, `Delta`, `B` and the
readout matrix are excluded from Muon and from weight decay, as in the paper (Table 20); the official code differs here (see
below). The tests check the
property after random kicks to every parameter and during real training with a large learning rate.

## What the paper does not say, and what this code chose

These are decisions of this implementation, not statements of the paper:

| Choice | Value here | Why |
|---|---|---|
| Keeping `Delta` positive | `Delta = softplus(delta_raw)` | `rho(A_bar) < 1` needs `Delta > 0`; the paper does not say how it is kept |
| Initial `A`, `Delta` | `log_A = 0` (`A = -1`); `Delta` such that `A_bar = loop_decay_init` (`sqrt(1/5)` = 0.447) | not given in the paper; the official code's `ssm_decay` default (until this change the default here was 0.5) |
| Initial `B`, readout | identity | not given; passes `e` and `h_T` through unchanged at the start |
| Loops of a sequence | `T = max(1, Poisson(mu_rec))` | a draw of 0 would skip the recurrent blocks; the paper does not say |
| Std of `h_0` | `sqrt(2 / (5 d))` ("like-init", the weight-init std of Takase et al.) | the paper writes `sigma` and `sigma^2` inconsistently and gives no value |
| `h_0` at evaluation | one fixed noise table `[max_length, d]` shared by the batch | a validation loss must not change between calls, and the logits of a prefix must not change when tokens are appended |
| Layer split | thirds of `model.n_layers` (prelude, recurrent, coda), or set explicitly | the paper's Table 18 loops "the middle third" (6 layers: 2/2/2) |
| Weight init (`loop_init`) | `scaled_zero` (default): every Linear and the embedding at N(0, 2 / (5 d)), the residual output projections (attention output, FFN / expert output) at zero; `small_init`: N(0, 2 / (5 d)) everywhere; `effective_depth`: N(0, 0.02), residual outputs at `0.02 / sqrt(2 (prelude + recurrent x mu_rec + coda))` | `scaled_zero` is the paper's Transformer setup (Table 18) and the official code's `init_strategy="scaled-zero"` (`out_proj = out_attn = 0`, `std = sqrt(2 / (5 d))`); `small_init` is the RDM setup (Table 17). The official code truncates every normal draw at 3 sigma (weights and `h_0`) and, with `init_orthogonal=True`, draws truncated-orthogonal matrices with that std; this code draws plain (untruncated) normals. The default changed from `effective_depth` to `scaled_zero`, so a config that omits `loop_init` now gets a different fresh init than before; old checkpoints still load, since no parameter or buffer name or shape changed |
| MoE balancing loss | `prelude + mean over the gradient loops of the recurrent unit's loss + coda` (`LoopedBackbone.moe_balance_loss`, used by `models_looped/loss.py`) | each MoE layer overwrites its loss on every call, so it is read after every loop that has a gradient; the mean keeps `moe_aux_loss_coef` meaning one term per distinct layer. No-gradient loops are left out. Sequences still sitting out a gradient round (`T_i < mu_bwd`, about 4 percent for Poisson(8)) are still routed and counted, since the MoE layer cannot mask tokens. The paper has no MoE |

The paper's Algorithm 1 writes `R(h_t, e)` inside the update of `h_t` (a typo for `h_{t-1}`); the code follows Eq. (1).

## Verification against the paper

I read the paper's text, including the appendices (Algorithms 1, 2, 3, 4, Appendix C, P and Q), not only the HTML summary.

| Claim checked | Paper | Result |
|---|---|---|
| `A := Diag(-exp(log_A))`, `A_bar = exp(Delta A)`, `B_bar = Delta B` | Sec. 4.1 | implemented as written |
| `e = LN(P(s))`, input to `B` normalised | Eq. 3, Sec. 3 | `prelude_norm` |
| Per-sequence depth, sit-out rounds, no-grad then grad rounds | Algorithm 2 | `_run_loops`; a test runs each row alone and compares |
| `mu_bwd = ceil(mu_rec / 2)`, truncation after sampling `T` | Sec. 4.2, Algorithm 4 | `RecurrenceSampler`; a test compares the gradient with an explicit `detach()` reference |
| `A, Delta, B` and `C` on AdamW, not Muon | Table 20 | `parameter_groups.py` |
| Prelude / recurrent / coda, `h_0` random | Sec. 2.1, 4.1, Table 17/18 | `LoopedBackbone` |
| Gradient clipping 1.0, AdamW betas (0.9, 0.95), no weight decay on these parameters | Appendix Q | repo defaults; the injection and readout are excluded from decay |

Tests (`claude_tests/unit/test_looped_parcae.py`, 68 tests) also compare the whole eval forward pass with a hand-written loop
from the equations, check causality for every number of loops, prefix consistency for generation, document and padding masks,
that the parameter count does not grow with the loops, and train through the real trainer with AdamW and Muon. Fifteen
deliberately injected bugs (a positive `A`, an unconstrained `Delta`, no truncation, wrong sit-out rule, no prelude norm,
and others) are all caught.

Limits of this check: the scaling-law part of the paper (Section 5.2 and 5.3: how the best number of loops and the amount of
data grow with compute, and the saturating exponential in the test-time loops) is not implemented here; only the model and its
training algorithm are. Results of the paper (for example the 6.2 percent lower validation perplexity than a Huginn-style
model) are not reproduced by this code.

## Checked against the official code

The official implementation is [github.com/SandyResearch/parcae](https://github.com/SandyResearch/parcae)
(`parcae_lm/models/parcae/parcae.py`, `parcae_lm/modules/injection.py`, `parcae_lm/models/parcae/init.py`,
`parcae_lm/utils/init.py`, `recpre/optim/muon_adamw.py`, `parcae_lm/configs/parcae/parcae-small-140m.py`).

| Item | Official code | Here |
|---|---|---|
| Injection | `x * exp(-softplus(dt_bias) * exp(A_log)) + softplus(dt_bias) * (e @ B^T)` | same (`Delta = softplus`, `A_log`, `B`) |
| `A_log`, `B` init | zeros, identity | same |
| `dt_bias` init | `A_bar = ssm_decay = sqrt(1/5) = 0.447` (default for `scaled-zero`) | same (`loop_decay_init` default `sqrt(1/5)`) |
| Readout `C` init | a Linear with the default std, i.e. random (truncated orthogonal, gain `sqrt(2/5)`), not the identity | identity (not changed) |
| `h_0` | "like-init": truncated normal (at 3 std), std `sqrt(2 / (5 d))`; drawn fresh also in evaluation | untruncated normal, same std; a fixed table in evaluation (deliberate: deterministic validation and prefix-consistent generation) |
| Depth sampling | `poisson-truncated-full`: `T = max(1, Poisson(mu_rec))`, `k = min(T, mu_bwd)` grad loops, `n = T - k` no-grad loops, per sequence; redraws if all `n` are 0 (a DDP guard); a per-step seeded generator | same distribution and same per-sequence no-grad / grad split (the official code starts all sequences together and stops them early, this code starts them late and ends them together; each sequence's result is identical); no redraw, global RNG |
| Evaluation | `mu_rec` loops, all without gradient | `loop_eval_recurrence` (default `mu_rec`) loops |
| Prelude norm | `prelude_norm=True` (RMSNorm) | `prelude_norm` |
| Optimizer groups | MuonAdamW: `A_log`, `dt_bias`, norms, embeddings, head on AdamW (no decay), but the 2-D `B` and `C` on **Muon** (with Muon's decay) | `injection` and `readout` on AdamW without decay, as the paper's Table 20 says |
| Block details | QK-norm, ReLU^2 MLP, value embeddings, tied embeddings | this repo's shared blocks (not changed) |

