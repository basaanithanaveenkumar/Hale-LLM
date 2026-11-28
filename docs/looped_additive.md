# Looped transformer with additive input injection

Variant `autoregressive_moe_looped_additive`, config `configs/autoregressive_moe_looped_additive/nano.yaml`.

## In plain words

A looped transformer runs the same few middle blocks again and again. Each time round, it mixes the
original input back into the working state, so the model doesn't forget what it was reading. This
variant does that mixing in the simplest possible way: it **adds** the input to the state.

    h_{t+1} = R(h_t + e)

Here `e` is the output of the prelude blocks (run once), `h_t` is the state after `t` loops, and `R`
is the recurrent blocks. There is nothing to learn in the injection itself.

Parcae (arXiv 2604.12946) uses exactly this as its baseline. In its view a loop is a dynamical system
`h_{t+1} = A_bar h_t + B_bar e + R_bar(h_t, e)`. Addition is `A_bar = I` and `B_bar = I`, so the spectral
radius is 1. That is only *marginally* stable (Parcae Table 1): the injection never makes the state
shrink, so with many loops it can drift or grow. Parcae's fix is the stable injection of
`autoregressive_moe_looped` (`docs/looped_transformers.md`). This variant is the "before" side of that
comparison.

## Which source is the reference

| Source | What it does | Used for |
|---|---|---|
| Parcae, Prairie et al. 2026, arXiv 2604.12946, Sec. 2.1 and Table 1 | Defines the addition baseline `h_{t+1} = R(h_t + e)` (`A_bar = B_bar = I`, marginally stable) on the prelude / recurrent / coda layout. It cites Yang et al. for addition. | **Primary reference.** It is the cleanest statement of the ablation and uses our layout. Everything except the injection is kept as in our Parcae variant. |
| Yang et al. 2023, "Looped Transformers are Better at Learning Learning Algorithms", arXiv 2311.12424; code at github.com/Leiay/looped_transformer, `scripts/models.py` `TransformerModelLooped` | `output = zeros_like(embeds)`, then every loop `output = self._backbone(inputs_embeds=output + embeds)`. `_backbone` is a GPT-2 whose last op is `ln_f`, so the state is normalised after every loop. `embeds = read_in(x)` is not normalised. Loops before `n_loops - n_loop_window` run under `no_grad`. | The original additive code. Its differences are config switches: `additive_state_init: zero`, `additive_prelude_norm: false`, `additive_state_norm: true`. |
| Geiping et al. 2025, arXiv 2502.05171; code at github.com/seal-rg/recurrent-pretraining, `recpre/model_dynamic.py` `core_block_forward` | `injection_type == "add"`: `x = x + input_embeds`, with the state from `initialize_state` (`like-init`, `normal`, `zero`, ...). Their main model uses a concatenation adapter instead. The paper says addition "works equally well for smaller models", but concatenation is better at scale (Sec. 3.2). Their first large run, with `s + e`, collapsed (Sec. 4.3), though other settings changed in that run too. | Confirms the operation, and that the random state works with addition. Its setting is `additive_prelude_norm: false` with the default random state. |

Yang et al. is a regression task on in-context examples, not language modelling. So the primary
reference is Parcae's definition of the addition baseline, which is already in our autoregressive
LM setting. Yang's code and Geiping's code supply the exact operation.

## Forward pass

```mermaid
flowchart LR
  T["tokens s"] --> EMB["embedding"] --> P["prelude P<br/>(run once)"] --> LN["LN<br/>(additive_prelude_norm)"] --> E["e"]
  H0["h_0: random or zero<br/>(additive_state_init)"] --> ADD
  E --> ADD["h + e"]
  ADD --> R["recurrent blocks R"] --> SN["LN'<br/>(additive_state_norm)"] --> H["h_{t+1}"]
  H -- "loop T times<br/>T ~ Poisson(mu_rec) per sequence,<br/>gradient through last mu_bwd" --> ADD
  H --> C["readout matrix -> coda -> norm -> lm_head"] --> L["logits"]
```

## How it is built

`AdditiveLoopedBackbone` subclasses Parcae's `LoopedBackbone` and changes only what the injection
needs. It does not edit any Parcae file.

- `self.injection` is replaced by `AdditiveInjection` (`h + e`, no parameters).
- `_initial_state` returns zeros when `additive_state_init: zero`. Otherwise it uses Parcae's random
  state: fresh noise in training, and one fixed table at evaluation so generation is causal and
  deterministic.
- `_recurrent_step` calls the parent step (`R(h + e)`), applies the optional state norm, and records
  the MoE balancing loss.
- Inherited unchanged: the layer split, `RecurrenceSampler` (per-sequence Poisson depth), the
  truncated backprop of `_run_loops`, the readout matrix, the effective-depth weight init and the
  evaluation depth. Comparing the two runs therefore isolates the injection.

### MoE balancing across loops

`DeepseekMoE` overwrites its `aux_loss` on every call, so after a looped forward pass the recurrent
experts would only report the last loop's routing. The backbone adds `auxiliary_loss(self.recurrent)`
after every loop that runs with a gradient. It then sets
`moe_balance_loss = prelude + coda + mean over gradient loops`. The variant's own loss
(`models_looped_additive/loss.py`) adds `moe_aux_loss_coef * moe_balance_loss`.

The mean is not in any source, since none of them use MoE. It is used so that the term stays on the
same scale as in the plain MoE model, whatever `mu_bwd` is. Loops run under `no_grad` are skipped
because their routing cannot be trained.

## Faithfulness

| Source | Our code |
|---|---|
| Parcae Sec. 2.1: `h_{t+1} = R(h_t + e)`; Table 1: `A_bar = I, B_bar = I` | `nn/looped_additive/additive_injection.py:25`, used at `additive_looped_backbone.py:40` |
| Yang `models.py` `f`: `self._backbone(inputs_embeds=output + embeds)` | the same line, `additive_injection.py:25` |
| Geiping `model_dynamic.py` `core_block_forward`: `x = x + input_embeds` | the same line, `additive_injection.py:25` |
| Yang `forward`: `output = torch.zeros_like(embeds)` | `additive_state_init: zero`, `additive_looped_backbone.py:76` |
| Parcae `h_0 ~ N(0, sigma^2)`, Table 17/18 "like-init"; Geiping `initialize_state` `like-init` | `additive_state_init: random`, the inherited `LoopedBackbone._initial_state` |
| Parcae Eq. 3 `e = LN(P(s))` | `additive_prelude_norm: true`, the inherited `prelude_norm` |
| Yang: `e = read_in(x)` with no norm; Geiping: `input_embeds` straight from the prelude | `additive_prelude_norm: false`, `additive_looped_backbone.py:43` |
| Yang: `ln_f` is the last op of `_backbone`, i.e. inside every loop | `additive_state_norm: true`, `additive_looped_backbone.py:45` and `_recurrent_step` (line 82) |
| Parcae per-sequence Poisson depth, `mu_bwd = ceil(mu_rec / 2)` | inherited: `looped/looped_backbone.py:86`, `:200`, `:215` |
| Yang / Geiping: early loops under `torch.no_grad()` | inherited: `looped/looped_backbone.py:215` |
| MoE balancing over every gradient loop (our addition) | `additive_looped_backbone.py:70-72`, `models_looped_additive/loss.py:31` |

## What the sources do not say, and where we differ

- **No paper gives an empirical run of the addition baseline in Parcae's exact setting.** The
  definition is from Sec. 2.1 and Table 1. We assume the rest of the setup is Parcae's (random
  `h_0`, prelude norm, readout matrix, Poisson depth, truncated backprop), because that makes it a
  one-change ablation. All three choices that the sources make differently are switches.
- **Readout matrix C and effective-depth init.** Kept from our Parcae variant; Yang has neither: it
  uses a `read_out` linear and scales `c_proj` by the backbone's `n_layer`. Not in Yang's code;
  chosen here for the clean ablation.
- **Depth sampling.** Yang uses a fixed number of loops on a curriculum; Geiping uses a log-normal
  Poisson per batch. We keep Parcae's per-sequence Poisson. Not in Yang's or Geiping's code; chosen
  for the ablation. `loop_sampling: fixed` gives a constant depth.
- **Yang's per-loop loss is not implemented.** Yang averages the loss of the prediction after every
  loop in the last `n_loop_window` loops. Here, as in Parcae and Geiping, only the final state goes
  through the coda and is scored. Adding per-loop scoring would need the coda and head run once per
  loop. It is a training-objective change, not part of the injection.
- **Positional information.** Yang adds its learned position embedding inside `_backbone`, so once
  per loop. We use RoPE inside every attention block, as the rest of the codebase does.
- **The state norm `LN'`** has its own weights, separate from the final norm. Yang's `ln_f` is the
  same module that produces the readout input. Here the coda and final norm come after it anyway.
- **Mixture of experts** and the balancing average over gradient loops are not in any source (see
  above). `ffn_type: mlp` gives the dense, paper-faithful trunk.
