# Relaxed Recursive Transformers (`autoregressive_moe_relaxed`)

Paper: Bae, Fisch, Harutyunyan, Ji, Kim, Schuster, *Relaxed Recursive Transformers: Effective Parameter Sharing with
Layer-wise LoRA* (Google DeepMind / KAIST, ICLR 2025, [arXiv 2410.20672](https://arxiv.org/abs/2410.20672)).

Code: the paper ships no code. The first author's follow-up, *Mixture-of-Recursions*, has an official repository
([raymin0223/mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions), Apache-2.0). It contains the
same parameter-sharing strategies, the same Average / Stepwise / Lower initialisations and the same SVD LoRA init
(`model/sharing_strategy/llama.py`, `model/relaxation/lora/config.py`, `model/relaxation/lora/svd_init.py`). Where the
paper does not give a formula, we follow that code.

## The idea in plain words

A normal transformer has `L` different blocks. A **Recursive Transformer** keeps only `K = L / B` blocks and runs them
`B` times, so it has the same depth for about `1 / B` of the block parameters. Sharing everything is very strict. The
**relaxed** version gives every depth a small private correction: a LoRA delta `B_l A_l` (rank `r`) is added to every
linear projection of the shared block, and each depth `l` has its own pair. With `r = 0` you get the plain Recursive
Transformer. At full rank the model can represent any `L`-layer model.

```mermaid
flowchart LR
    T[tokens] --> E[embedding]
    E --> D0["depth 0: block 0 + LoRA(0, loop 0)"]
    D0 --> D1["depth 1: block 1 + LoRA(1, loop 0)"]
    D1 --> D2["depth 2: block 0 + LoRA(0, loop 1)"]
    D2 --> D3["depth 3: block 1 + LoRA(1, loop 1)"]
    D3 --> N[final norm] --> H[lm_head] --> O[logits]
    subgraph shared["shared weights W' (K = 2 blocks)"]
      B0[block 0]
      B1[block 1]
    end
    B0 -.-> D0
    B0 -.-> D2
    B1 -.-> D1
    B1 -.-> D3
```

This is CYCLE sharing (`0 1 0 1`), the paper's default. SEQUENCE runs each block `B` times in a row (`0 0 1 1`).

Every target projection computes `W' x + scale * B_l A_l x`, with `scale = alpha / r`. The shared nn modules are not
changed: each delta is added by a forward hook on its `nn.Linear`, and the backbone picks the active pair before each
depth (`BlockLoRA.set_loop`).

## Configuration

`configs/autoregressive_moe_relaxed/nano.yaml`. Here `n_layers` is the number of **distinct shared** blocks `K`; the
effective depth is `n_layers x relaxed_num_loops`. The nano config uses 4 blocks x 2 loops, the depth of the 8-layer
nano model.

| field | default | meaning |
|---|---|---|
| `relaxed_num_loops` | `2` | `B`, how many times the shared block runs |
| `relaxed_sharing` | `cycle` | `cycle` (`0..K-1` repeated) or `sequence` (each block `B` times in a row) |
| `relaxed_lora_rank` | `16` | `r`; `0` = no LoRA (Recursive Transformer) |
| `relaxed_lora_alpha` | `null` | scale = `alpha / r`; `null` means `alpha = r`, so scale 1 (the paper's `W' + BA`) |
| `relaxed_lora_dropout` | `0.0` | dropout on the LoRA input (peft `lora_dropout`) |
| `relaxed_lora_targets` | all five | subset of `query, key, value, output, ffn` |
| `relaxed_moe_lora_experts` | `all` | with `ffn_type: moe`: LoRA on every expert, or only on the shared expert(s) |
| `relaxed_init_from_checkpoint` | `null` | convert a trained `K x B`-layer `autoregressive(_moe)` checkpoint (below) |
| `relaxed_init_strategy` | `average` | `average`, `stepwise` or `lower` (used only with a checkpoint) |

`ffn_type: moe` is the default here. `ffn_type: mlp` gives the dense, paper-faithful model, where LoRA goes on the
FFN's `up`, `down` (and `gate` for gated activations).

### Converting a trained model (`relaxed_init_from_checkpoint`)

This is what the paper actually does: it uptrains a pretrained model. Point the field at a checkpoint of a plain
backbone with `n_layers x relaxed_num_loops` layers and the same width and FFN type. Then:

1. Shared block `i` takes the mean (`average`), the evenly spaced layer `round(linspace(0, L-1, K))[i]` (`stepwise`),
   or layer `i` (`lower`) of the layers it replaces. This covers all of its parameters: norms, biases and router too.
2. Each depth's LoRA pair takes the rank-`r` truncated SVD of `W_l - W'`: `B = U_r S_r / scale` and `A = V_r^T`.
   When the residual is exactly zero (`stepwise` / `lower`, at the depth whose layer was copied), the pair keeps the
   standard init.
3. The embedding, final norm and head are copied. With `tie_embeddings: true`, only `token_emb` is copied and serves
   as the head. If the checkpoint's `lm_head` is untied, it is dropped with a warning.

**Caveat:** the conversion is meaningful for **dense (`mlp`) checkpoints**, as in the paper. For an MoE checkpoint it
is only a heuristic. Expert `e` in layer `i` is not aligned with expert `e` in layer `j`, because experts can be
permuted. Averaging them or taking their residual therefore pairs up unrelated experts.

## Faithfulness

| paper / code | ours |
|---|---|
| Eq. 3, `h^l = f(h^{l-1}; Phi'_{block(l)}, Delta Phi'_l)` | `nn/looped_relaxed/relaxed_backbone.py:133` (loop over the `K*B` depths) |
| Sec. 2.1 / App. B CYCLE `l mod K`; SEQUENCE `l div B` (code: `sharing_strategy/llama.py`) | `nn/looped_relaxed/sharing_schedule.py:31`, `:33` |
| Sec. 2.3: one LoRA per depth; first loop uses the first, second the second | `lora_delta.py` `ParameterList` of `B` pairs; `block_lora.py:101` `set_loop` |
| Sec. 2.3: `W'x + BAx`, `A in R^{r x k}`, `B in R^{d x r}` | `lora_delta.py:64` (`forward`) |
| "all of the shared, linear weight matrices"; Table G.1 Q / KV / Out / FFN; code `q,k,v,o,gate,up,down` | `block_lora.py:70`, `:86` |
| code: rank capped at `min(r, in, out)` | `lora_delta.py:42` |
| code: peft scale `alpha / r` | `lora_delta.py:43` |
| App. C: standard init, "random Gaussian for A and zero for B" (MoR code: peft default, kaiming-uniform A) | `lora_delta.py:54`; we follow the paper's Gaussian |
| Sec. 2.2: all block parameters tied, RMSNorm included (code `ln_share: true`) | the shared `TransformerBlock`s are reused whole |
| Sec. 2.2 / code: Average, Stepwise (`round(linspace(0, L-1, K))`), Lower | `svd_lora_initializer.py:92`, `:95`, `:124` |
| Eq. 4-5 / code `svd_init.py`: `B = U_r S_r`, `A = V_r^T` | `svd_lora_initializer.py:118`-`:121` |
| App. C: a depth equal to the shared layer gets the standard zero init | `svd_lora_initializer.py:117` |
| App. E: AdamW | the `lora` segment in `optim/parameter_groups.py` keeps the LoRA factors on AdamW, also under Muon / Dion; the shared weights follow the configured `train.optimizer_type` |

## What the sources do not say (our choices)

* **Training from scratch.** The paper converts pretrained models; from scratch there is no residual to decompose, so
  the default is standard LoRA init. GPT-2 init is used, with the residual writers scaled by `1 / sqrt(2 K B)`, the
  effective depth (`relaxed_backbone.py:94`).
* **Init of `A`.** The paper says "random Gaussian" and gives no std. The Mixture-of-Recursions code uses peft's
  default, kaiming-uniform. We use a Gaussian with std `1 / r` (peft's `init_lora_weights="gaussian"`); that std is our
  choice.
* **Weight decay.** Under the `adamw` optimizer the LoRA factors are in the undecayed group (weight decay 0), like every
  other non-hidden parameter. The paper does not state its weight decay.
* **Alpha.** The paper does not mention it. The code uses peft's `alpha / r`, and an MoR example config uses
  `alpha = 2r`. Our default is `alpha = r` (scale 1), which matches the paper's equations. The SVD init divides `B` by
  the scale so that Eq. 5 holds for any alpha; the code does not do this, and the two agree only at scale 1.
* **Per-head attention.** Our attention has one `Linear(d, d/h)` per head. The `query` / `key` / `value` deltas are each
  one full `d x d` LoRA; head `h` adds its row slice, which equals LoRA on a fused `q_proj`.
* **Biases.** LoRA has no bias (code `bias="none"`). Our dense FFN and attention output have biases (Gemma has none), so
  their per-depth differences are not relaxed.
* **MoE.** The paper has no MoE. LoRA goes on `w1 / w2 / w3` of every expert by default
  (`relaxed_moe_lora_experts: all`). The reason: the paper relaxes every shared linear matrix, Table G.1 shows the FFN
  rank matters most, and most of an MoE's FFN capacity is in the routed experts. `shared` relaxes only the
  always-on expert(s), which is cheaper. The router stays tied. LoRA on routed experts is counted as always active in
  the dry run's "active parameters" estimate, which slightly overstates it.
* **MoE balancing loss.** `DeepseekMoE` overwrites `aux_loss` on every call, so the backbone collects it after every
  depth. `moe_balance_loss` = (sum over all `K x B` calls) / `B`: summed over blocks, averaged over loops. The loss
  `models_looped_relaxed/loss.py:28` adds `moe_aux_loss_coef * moe_balance_loss`.
* **One rank for every matrix.** Table G.1's per-module ranks are not exposed; it would be a later addition.
* **Not implemented:** CYCLE (REV) and the MIDDLE variants of the MoR code; prefix-based relaxation (App. H); early
  exit; and **continuous depth-wise batching** (Sec. 3), which is an inference-serving scheduler, out of scope for
  this training codebase.
* **torch.compile.** The active loop is a Python attribute read by the hooks, so dynamo specialises on it. This was
  smoke-tested on CPU with the `aot_eager` backend in train and eval mode: the logits, the loss and the LoRA gradients
  match eager mode (`test_torch_compile_matches_eager_in_train_and_eval`). The inductor / CUDA backends are untested.

## Credits

The sharing-strategy, initialisation and SVD-LoRA index rules follow the first author's official
[Mixture-of-Recursions](https://github.com/raymin0223/mixture_of_recursions) code (Sangmin Bae et al.,
Apache-2.0 licence). No code was copied; the logic was re-implemented for this codebase.
