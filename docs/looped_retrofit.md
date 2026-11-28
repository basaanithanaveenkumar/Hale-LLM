# Training-free looping retrofit (`autoregressive_moe_retrofit`)

Take a plain model that is already trained (`autoregressive` or `autoregressive_moe`). At inference only, run a window of
its middle blocks more than once. Nothing is trained, and no parameter is added or changed.

Why this can work: every pre-norm block computes `h + f(h)`, which is one forward Euler step of size 1. Running a window
again is roughly like taking more integration steps of the same dynamics. It only helps for a small `K` and a well-chosen
window. More repeats push the hidden state off the distribution the later blocks saw in training. Sun et al. (App. A.4)
observe that "the repeated center layer causes the hidden states to drifts away from each other", with the
"variance explode at last two layers".

```mermaid
flowchart LR
    T[tokens] --> E[embedding]
    E --> P["blocks 0 .. start-1<br/>(once)"]
    P --> W{"window [start, end)<br/>retrofit_mode, K = retrofit_repeats"}
    W -->|block| B["start..end-1, K times in a row"]
    W -->|loop_parallel| L["h = mean_i L_i(h), K times"]
    W -->|middle_repeat| M["block n_layers//2,<br/>end-start times"]
    B --> C["blocks end .. n_layers-1<br/>(once)"]
    L --> C
    M --> C
    C --> N[final norm] --> H[lm_head] --> O[logits]
```

## Sources

- **Primary:** Sun, Pickett, Nain, Jones, "Transformer Layers as Painters" (arXiv 2407.09298, AAAI 2025). This is the
  peer-reviewed study of running a pretrained decoder's middle layers in a different order, repeated, or in parallel,
  with no training. Its official code is `github.com/floatingbigcat/transformer-as-painter`. That repository now
  returns 404, so the comparison here uses the mirror `github.com/floatingsun/transformer_layers_as_painters`, which
  has the same README and files. The procedures are in `gpt/routing_llama.py` (`LlamaModel.forward`, the
  `method == ...` branches) and `gpt/example.sh`. The mirror has no licence file, so it was only read for reference;
  no code was copied from it.
- **Block repeat:** Li, Li & Zhou, "Skip a Layer or Loop It? Test-Time Depth Adaptation of Pretrained LLMs"
  (CoLa, arXiv 2507.07996), Sec. 3. It is training-free, and its "repeat" action repeats a *contiguous block* of `k`
  layers `r` times (`k, r` in 1..4). CoLa searches for a different layer program for every sample with MCTS. Here
  one window and one `K` are used for all inputs. CoLa publishes no code.
- Why Painters is primary: it is the authoritative, peer-reviewed source with official code for *fixed* training-free
  layer repetition. CoLa (an unreviewed preprint without code, with per-sample search) is used only for the sequential
  block order, which the Painters code does not have.

## Modes

| `retrofit_mode` | What runs inside the window | `K = 1` | Source |
|---|---|---|---|
| `block` (default) | `start..end-1`, `K` passes in total (`K = r + 1` in CoLa's "repeat r times") | the trained model, exactly | CoLa Sec. 3 "repeat k layers r times" |
| `loop_parallel` | every window block gets the same `h`; next `h` = mean of their outputs; `K` times | Painters' "parallel" | Painters Sec. 3.5, 3.7; code `loop_parallel` |
| `middle_repeat` | block `n_layers // 2` once per window slot (`end - start` times); `K` must be 1 | (is the mode) | Painters Sec. 3.3; code `middle_repeat` |

How the window maps to Painters: their `start_layer = N` keeps layers `0..N` and `T-N..T-1` and changes layers
`N+1 .. T-N-1`. In our half-open window that is `retrofit_start = N + 1`, `retrofit_end = n_layers - N`. Their example
is `N = 14` on Llama2-7B (32 layers), which gives `[15, 18)`. For looped parallel the paper's Fig. 9 setting is `K = 3`,
and Fig. 10 finds that the best `K` grows roughly linearly with the window size.

**Mixture of experts:** the MoE blocks inside the window are re-run as they are. On every pass the router picks experts
again from the state it is given, and nothing is shared or cached between passes. The load-balancing loss is never used
(eval only).

## Usage

```bash
# 1. Train the plain model (the retrofit itself cannot be trained; hale-llm-train refuses it).
uv run hale-llm-train --config configs/autoregressive_moe/nano.yaml
# 2. Loop its blocks [3, 6) twice and measure perplexity / generate.
uv run hale-llm-eval   --config configs/autoregressive_moe_retrofit/nano.yaml
uv run hale-llm-sample --config configs/autoregressive_moe_retrofit/nano.yaml --prompt "Once upon a time"
# Any plain checkpoint (dense too): --checkpoint path/to/last.pt
```

The architecture (width, depth, `ffn_type`, experts) is read from the checkpoint, as for every variant. The `retrofit_*`
fields always come from the YAML. The tokenizer is the one next to the checkpoint.

## Faithfulness

| Paper / code | Ours |
|---|---|
| `routing_llama.py` `loop_parallel`: order `range(0, N+1) + K * range(N+1, T-N) + range(T-N, T)` | `nn/looped_retrofit/retrofit_backbone.py:58-66` (prefix, window, suffix) |
| `loop_parallel`: every window layer reads the same `hidden_states`, outputs pooled, `torch.stack(pool).mean(0)` at layer `end-1`, fed back `repeat_time` times | `nn/looped_retrofit/loop_parallel.py:33-37` |
| Painters Sec. 3.7 / `example.sh`: `repeat_time_or_seed=3` | `retrofit_repeats` (set 3 for the paper's setting) |
| `middle_repeat`: `[int(num_layers / 2)] * len(range(N+1, T-N))` | `nn/looped_retrofit/middle_repeat.py:34,41` |
| Painters Sec. 3.3 "looping on this layer for T - 2N + 1 times"; the code gives `len(range(N+1, T-N)) = T-2N-1` slots | window length `end - start` (the code is followed) |
| CoLa Sec. 3 "each action modifies a contiguous block of layers", repeat `r` times (our `K` = total passes = `r + 1`) | `nn/looped_retrofit/block_repeat.py:31-34` |
| No weight is updated (both papers) | loss refuses training (`models/models_looped_retrofit/loss.py`), `hale-llm-train` refuses (`cli/train.py:103`) |

## What the sources do not say (choices made here)

- **Sequential block repeat with one fixed window.** Painters' code has no such mode. CoLa has it, but per sample. Its
  `K = 1` is the trained model, which makes it the natural default.
- **Painters A.6 "repeat 2x / 3x"** does not say how the repetition is ordered, and the code has no branch for it. It is
  not implemented as a separate mode.
- **KV cache in `loop_parallel` generation:** the official code also averages the window's key/value caches. This
  repository samples without a cache (every step re-runs the prefix), so each block attends to its own keys and values.
  Perplexity, where neither uses a cache, is identical.
- **`middle_repeat` with `K != 1`** is refused, not ignored, and the centre block `n_layers // 2` must lie inside the
  window. The code never checks this because its windows are symmetric.
- **Asymmetric windows** are allowed (`[start, end)` is arbitrary). Painters always uses symmetric ones.
- **Window for the nano model** (`[3, 6)` of 8, `K = 2`): this is Painters' `N = 2` mapping. Neither paper gives a value
  for a model this small.
- **MoE blocks** are not studied in either paper (Llama2, Mistral, Pythia, BERT are all dense). They are re-run as is.
