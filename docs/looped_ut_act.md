# Universal Transformer with Adaptive Computation Time (`autoregressive_moe_ut_act`)

Sources:
- Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser. *Universal Transformers*. ICLR 2019, arXiv [1807.03819](https://arxiv.org/abs/1807.03819), including Appendix C (the ACT code listing).
- The official code in tensor2tensor: [`models/research/universal_transformer.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/research/universal_transformer.py) and [`universal_transformer_util.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/research/universal_transformer_util.py) (`universal_transformer_act`, `step_preprocess`, `add_step_timing_signal`, `update_hparams_for_universal_transformer`), plus `layers/common_attention.py` (`get_timing_signal_1d`, `get_layer_timing_signal_learned_1d`).
- Graves. *Adaptive Computation Time for Recurrent Neural Networks*. arXiv [1603.08983](https://arxiv.org/abs/1603.08983).

Where the paper and the code disagree, this implementation follows the code.

Licence: tensor2tensor is Apache-2.0. The ACT halting arithmetic (`act_halting_tracker.py`) and the timing signal
(`timing_signal.py`) are reimplementations of its algorithms in PyTorch. No code was copied, and both files say so in
their headers.

## In plain words

A normal transformer has 8 different blocks and every token goes through all 8. A Universal Transformer has **one**
block and applies it again and again. Each token gets to decide how many times. At every step a small "halting unit"
looks at the token's current vector and outputs a probability `p` of stopping. When a token's probabilities add up
to more than 0.99 it stops. Its output is then the weighted average of the block outputs it has seen, weighted by
those probabilities. Other tokens can keep going. A small **ponder loss** (`0.01 x` the average number of steps)
pushes the model to stop early when it can.

Before every step two signals are added to every vector. One says which position the token is at (a sinusoid). The
other says which step this is (a learned vector per step). They are needed because the same weights run at every step.

## The forward pass

```mermaid
flowchart TD
    A[token ids] --> B["embedding x sqrt(d), dropout"]
    B --> P{"prelude blocks? (optional, default 0)"}
    P --> L0["state = x, output = 0"]
    L0 --> S1["state += position signal + step signal(t)"]
    S1 --> H["p = sigmoid(w . state + b), per position"]
    H --> T["tracker: weight = p while running, remainder when halting, 0 once halted"]
    S1 --> R["transformed = shared block(state), for ALL positions"]
    T --> M["output = transformed x weight + output x (1 - weight)"]
    R --> M
    R --> N["state = transformed"]
    N --> C{"any position still running and t < max_steps?"}
    C -- yes --> S1
    C -- no --> K{"coda blocks? (optional, default 0)"}
    M --> K
    K --> F[final norm] --> O[lm_head: logits]
```

## Design decisions

- **Recurrent unit = the whole stack (pure UT) by default.** UT shares one block across all of depth:
  `ut_prelude_layers: 0, ut_recurrent_layers: 1, ut_coda_layers: 0`, `n_layers: 1`. t2t also supports plain blocks
  before and after the loop (`mix_with_transformer = "before_ut" / "after_ut"`, `num_mixedin_layers`) and several
  blocks per step (`num_inrecurrence_layers`). That was easy to add, so it is an option.
- **Halting follows the code.** The paper says a halted position's "state is simply copied to the next step". In
  t2t's `tf.while_loop`, the input to the next step is `transformed_state`: the block output for **every** position,
  halted or not. Only the ACT-weighted output (`new_state`) is frozen, because a halted position's update weight is 0.
  So at later steps, attention sees the current (still changing) states of halted positions. This is still causal.
  Position `t` only ever reads positions `<= t`, and its halting depends only on its own state.
- **No forced remainder at max steps (as in t2t).** Graves assigns the remainder at step `N_max`. t2t just stops the
  loop, so a position that never crossed the threshold has update weights that sum to less than 1, and its remainder
  is 0.
- **Validation loss = plain next-token loss.** The ponder loss and the MoE balancing loss are added in training only.

## Faithfulness table

| Paper / code | Ours |
|---|---|
| t2t `universal_transformer_act`: halting bookkeeping (`still_running`, `new_halted`, `remainders`, `n_updates`, `update_weights`) | `src/hale_llm/nn/looped_ut_act/act_halting_tracker.py:44` (`update`) |
| t2t `should_continue` (`hp < 1 - act_epsilon` and `n_updates < act_max_steps`, any position) | `act_halting_tracker.py:39` |
| t2t halting unit `dense(state, 1, sigmoid, bias_init=act_halting_bias_init)`; Graves Eq. 6 | `nn/looped_ut_act/halting_unit.py` |
| t2t `new_state = transformed * w + previous * (1 - w)`; `act_type = "accumulated"` | `nn/looped_ut_act/ut_act_backbone.py:248-250` |
| t2t loop carries `transformed_state` as the next state | `ut_act_backbone.py:252` |
| t2t `step_preprocess`: position timing signal + step timing signal at every step | `ut_act_backbone.py:204` |
| t2t `get_timing_signal_1d` (sines then cosines; the paper's Eq. 6-7 interleave them) | `nn/looped_ut_act/timing_signal.py` |
| t2t `get_layer_timing_signal_learned_1d` (`[steps,1,1,d]`, `N(0,d^-0.5)` x `sqrt(d)`) / `_sinusoid_1d` | `nn/looped_ut_act/step_timing_signal.py` |
| t2t `act_loss = act_loss_weight * reduce_mean(ponder_times + remainders)`; Graves Eq. 11-12 | `act_halting_tracker.py:62`, `models/models_looped_ut_act/loss.py` |
| t2t `mix_with_transformer` before / after UT, with a position signal before the plain layers | `ut_act_backbone.py:194` (`_plain_blocks`) |
| t2t decoder output `layer_preprocess` (final layer norm), then the softmax `O H^T` (paper Sec. 2.1) | `ut_act_backbone.py:191`, `lm_head` |
| t2t symbol modality `sqrt_depth` embedding scaling, decoder input dropout | `ut_act_backbone.py:169` |
| t2t hparams `act_epsilon 0.01`, `act_halting_bias_init 1.0`, `act_loss_weight 0.01`, `act_max_steps 2 x num_hidden_layers`, `step_timing_signal_type learned` | `config/sections/model.py` `ut_*` block, `configs/autoregressive_moe_ut_act/nano.yaml` |

## What the sources do not say (our choices)

- **Autoregressive LM adaptation.** t2t runs ACT in the encoder and the decoder of a seq2seq model. We keep only the
  decoder (causal self-attention, no encoder-decoder attention). The paper's LAMBADA LM experiment does not describe
  its architecture in more detail.
- **Pre-norm blocks.** The paper's equations are post-norm (`LayerNorm(x + f(x))`). t2t's default
  `layer_preprocess_sequence = "n"` is pre-norm, which is also what our `TransformerBlock` does. We follow the code.
- **Initialisation of the blocks.** We use GPT-2 style init (N(0, 0.02)), with the residual writers scaled by
  `1/sqrt(2 * (prelude + recurrent * act_max_steps + coda))`. t2t uses `uniform_unit_scaling` with no depth scaling.
  We chose this to match the other HALE-LLM variants. The embedding, step table and halting unit use t2t's initialisers.
- **Ponder loss only while training**, so the validation loss compares directly with the other variants. t2t's mean
  runs over every position, padding included. We do the same.
- **`ut_position_signal: model`** (RoPE in the blocks and no timing signal) is not in the sources. It is an option
  because the rest of the repo uses RoPE. The RoPE module is built either way, so the trainer's context stages can
  call `set_theta` on it.
- **`act_type: global` is left out.** It averages the halting probability over all positions, so a token would see the
  future. t2t's other ablations (`position_start_index`, `concat` timing, SRU) are not implemented.
- **MoE.** UT has no mixture of experts. `DeepseekMoE` overwrites its balancing loss on every call. So the backbone
  reads the recurrent unit's loss after **every** step, averages it over the steps, and adds the prelude and coda once
  (`moe_balance_loss`). The average makes the one shared block count once, like one block of the plain model, however
  many steps the batch needed. `ffn_type: mlp` gives the dense version, which is the one that matches the paper.
- **Capacity.** t2t widens the UT block to make up for having one block instead of six. Our nano config keeps the
  width of the other nano variants, so it has about 1/8 of their block parameters.

## Cost notes

Backprop runs through every step (t2t does not truncate it). So training keeps the activations of up to
`ut_act_max_steps` passes of the recurrent unit in memory, and memory grows with the number of steps the slowest
position takes. `ut_act_max_steps` also sets the number of rows of the learned step table, and the depth used for the
residual init scaling (`prelude + recurrent * ut_act_max_steps + coda`).

The loop runs until every position in the batch has halted. Positions that halted early are still computed, as in
t2t. The halting check reads one value on the host per step, so `torch.compile` will break the graph there.
Generation uses the plain sampler and re-runs the whole loop for every new token (UT has no KV cache in t2t either).
