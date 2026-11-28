# STARS: a Jacobian penalty for looped transformers

Variant `autoregressive_moe_looped_stars` (config `configs/autoregressive_moe_looped_stars/nano.yaml`).

**Source.** Xiao-Wen Yang, Zi-Yu Han, Xi-Hua Zhang, Wen-Da Wei, Jie-Jing Shao, Lan-Zhe Guo and Yu-Feng Li,
*Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models*, arXiv
[2605.26733](https://arxiv.org/abs/2605.26733) (ICML 2026). Official code: [github.com/njuyxw/STARS](https://github.com/njuyxw/STARS).
STARS stands for **STA**bility-driven **R**ecurrent **S**caling.

**Licence.** The official repository has no licence file, so no code was copied from it: this is an independent
re-implementation from the paper and from reading the official code.

**Limitation: no `torch.compile`.** The penalty is differentiated twice, and `torch.compile` does not support double
backward. The model refuses to build when `train.lean.compile: true` and `model.stars_coef > 0`. To compile, set
`stars_coef: 0`, which turns the penalty off.

## The idea in plain words

A looped model runs the same blocks again and again. If one pass through them *stretches* small differences in the
hidden state, those differences grow with every extra loop, and running more loops at test time than in training
makes things worse instead of better. STARS measures how much one more loop stretches the state, and adds that
number to the loss so that training keeps the loop gently *shrinking* (contractive).

Measuring the stretch exactly would need the full Jacobian `J = d step(h) / d h`, which is huge. STARS takes one
random direction `v`, asks autograd how much the step stretches it (one vector-Jacobian product), and penalises
`||v^T J||^2`. Repeating "multiply by J, renormalise" (power iteration) pushes `v` towards the most-stretched
direction, so the number tends to the squared spectral radius `rho(J)^2`. STARS uses a single iteration.

STARS also trains with a random number of loops (log-normal). Here Parcae's per-sequence random depths are kept by
default, and STARS' log-normal sampling can be switched on (`stars_loop_sampling: log_normal`).

```mermaid
flowchart LR
    tok[tokens] --> P[prelude] --> e[e = LN of prelude output]
    e --> L{{"loop T times: h = R(A_bar h + B_bar e)"}}
    L --> hT[final state h_T]
    hT --> C[coda + head] --> ntp[next-token loss]
    hT -. detached .-> S["one extra step from h_T (e detached, math attention)"]
    S --> J["penalty = ||v^T J||^2 (v random, unit norm)"]
    ntp --> T["loss = (1 - lambda) ntp + lambda penalty + moe_coef balance"]
    J --> T
```

## How it is built

| Piece | File | Job |
|---|---|---|
| `LoopJacobianRegularizer` | `src/hale_llm/nn/looped_stars/loop_jacobian_regularizer.py` | `step, state -> ||v^T J||^2`, works for any step function |
| `LogNormalDepthSampler` | `src/hale_llm/nn/looped_stars/log_normal_depth_sampler.py` | STARS' random depth, one per batch |
| `StarsLoopedBackbone` | `src/hale_llm/nn/looped_stars/stars_looped_backbone.py` | Parcae's `LoopedBackbone` + penalty at `h_T` + per-loop MoE balancing |
| `StarsLoopedAutoregressiveLM` | `src/hale_llm/models/models_looped_stars/model.py` | the registered variant; switches the penalty on at `stars_start_fraction` |
| `stars_loss` | `src/hale_llm/models/models_looped_stars/loss.py` | `(1 - lambda) ntp + lambda penalty + moe_aux_loss_coef * balance` |

While training, the backbone leaves `jacobian_penalty` (a scalar, or `None` when off) and `moe_balance_loss` on
itself; the loss reads them, and the trainer logs `train/ntp_loss`, `train/stars_jacobian_penalty` and
`train/moe_balance_loss` (through `model.loss_parts`). Evaluation and generation never compute the penalty.

### Using the regularizer in another looped variant

The regularizer is opt-in and knows nothing about Parcae. In any looped backbone, after the loops:

```python
from hale_llm.nn.looped_stars import LoopJacobianRegularizer

regularizer = LoopJacobianRegularizer(power_iters=cfg.stars_power_iters)
if self.training and cfg.stars_coef > 0:
    # step: state [B, S, D] -> next state [B, S, D]; hold every other input (e.g. the injected prelude output) fixed
    self.jacobian_penalty = regularizer(lambda h: one_loop(h, injected.detach(), mask_args), final_state)
# loss = (1 - cfg.stars_coef) * ntp + cfg.stars_coef * self.jacobian_penalty
```

The step runs under the math attention kernel (the fused SDPA kernels have no double backward). If your step
contains `DeepseekMoE` layers, the extra call overwrites their `aux_loss`: collect the balancing loss during the real
loops, as `StarsLoopedBackbone._recurrent_step` does.

## Faithfulness

| Paper / official code | Ours |
|---|---|
| `train_addition/train.py`, `LoopedTransformer.forward`: `x_end = x.detach().requires_grad_(True)` (state after the last loop) | `loop_jacobian_regularizer.py:56`, called at `h_T` in `stars_looped_backbone.py:88` (`_run_loops`) |
| `v = torch.randn_like(x_end); v = v / (torch.norm(v) + 1e-12)` (one norm over the whole batch tensor) | `loop_jacobian_regularizer.py:66` |
| `v_j = torch.autograd.grad(y, x_end, grad_outputs=v, create_graph=True, retain_graph=True)[0]`; `v = v_j / (norm + 1e-12)`, `spectral_iters = 1` | `loop_jacobian_regularizer.py:71`, `stars_power_iters` |
| `reg_loss = torch.norm(v_j)**2` | `loop_jacobian_regularizer.py:77` |
| `total_loss = (1-config.reg_weight)*loss + config.reg_weight * reg_loss`, `reg_weight = 0.1`; paper Eq. 4, lambda = 0.1 | `loss.py:36`, `stars_coef: 0.1` |
| `if reg_loss is not None and step > config.warmup_steps` (2000 of 10000) | `model.py:50`, `stars_start_fraction: 0.2` |
| `sample_random_loops`: `np.random.lognormal(mu, sigma)`, `np.round`, clip `[min, max]`, once per forward; Ouro: mu 1.7, sigma 0.4, [1, 16] | `log_normal_depth_sampler.py:30-31`, `stars_log_normal_*`, `stars_loop_*` |

Where paper and code differ we follow the code:

* **JVP vs VJP.** The paper writes `J v` (a JVP); the code computes `v^T J` (a VJP; the JVP version is commented out).
* **Per-sample mean vs one global norm.** The paper averages `||J_i v_i||^2` over samples; the code normalises one `v`
  over the whole `[B, S, D]` tensor and takes one squared norm. With one iteration its expectation is `||J||_F^2 / n`.
* **(1 - lambda).** Eq. 4 and the code scale the task loss by `1 - lambda`; Algorithm 1 does not.

## What the sources do not say (our choices)

* **Input injection.** The official models have no injection; Parcae re-injects `e` every loop. The Jacobian is
  taken with respect to the state only, and `e` is detached like the state, so the penalty trains the loop map
  (`A_bar`, `B_bar`, the recurrent blocks) and nothing before it.
* **Depth sampling.** Default `parcae` (per-sequence Poisson, truncated backprop through the last `mu_bwd` loops), since
  this variant is "STARS on top of Parcae". `log_normal` gives STARS' sampling, still with Parcae's truncation; set
  `loop_mean_backprop` to `stars_loop_max` for the code's full backprop.
* **Math attention** for the extra step (the fused kernels have no double backward, checked on CPU with torch 2.13).
* **Reusing the graph** for more than one power iteration, where the code rebuilds `y` each time (same numbers).
* **MoE.** The sources use dense blocks. The balancing loss is `prelude + mean over gradient loops(recurrent) + coda`,
  excludes the Jacobian step, and is added unscaled by `1 - lambda`.
* **Start fraction** as a share of the run (the code uses a step count equal to its LR warmup). Without a trainer
  that reports progress, the penalty is on from the start.
* The official Ouro `modeling_ouro.py` (with its `reg_loss`) is not in the repository; the addition `train.py` is the reference.
