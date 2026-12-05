# Hybrid transformer: MoE and looped blocks in parallel

Variant `autoregressive_hybrid`. On alternate middle layers a mixture-of-experts block and a looped block read the
same input, their updates are fused, and the result goes into the next layer, which is a single transformer block.

```bash
uv run hale-llm-train --config configs/autoregressive_hybrid/nano.yaml
```

## Layout

With 8 layers and the default plan (`SSPSPSSS`):

```mermaid
flowchart LR
  T["tokens"] --> L1["layer 1<br/>single"] --> L2["layer 2<br/>single"] --> L3["layer 3<br/>parallel"] --> L4["layer 4<br/>single"]
  L4 --> L5["layer 5<br/>parallel"] --> L6["layers 6-8<br/>single"] --> O["norm, logits"]
```

Inside a parallel layer:

```mermaid
flowchart TD
  H["h (residual stream)"] --> M["MoE block<br/>update = block(h) - h"]
  H --> E["e = norm(h)"]
  E --> LOOP["loop T times:<br/>s = blocks(A_bar * s + B_bar * e), s starts at 0"]
  LOOP -->|"repeat"| LOOP
  LOOP --> R["update = C norm(s)"]
  M --> F["fusion (sum, gated or concat)"]
  R --> F
  F --> ADD["h + fused update"]
  H --> ADD
  ADD --> N["next layer: single block"]
```

Design choices:

- **Updates are fused, not outputs.** Each branch contributes only what it would add to the stream, so the stream
  passes through a parallel layer once.
- **The loop is stable by construction.** It reuses Parcae's `StableInjection` (`A_bar` in (0, 1), see
  [looped transformers](looped_transformers.md)), per-sequence depth sampling and backpropagation through the last
  loops only (`TruncatedLoop`, shared with the looped variant).
- **The loop state starts at zero.** The looped variant starts from noise; zero keeps evaluation deterministic without
  a stored noise table.
- **The balancing loss** sums all MoE layers; a looped MoE block is averaged over the loops that get a gradient.
  `train/moe_balance_loss` is logged per MoE layer (1.0 = even routing).

## Hyperparameters (`model.hybrid`)

Single layers are built from the usual `model.*` keys (`ffn_type`, `d_ff`, ...). Width, heads and positions are shared
by every block.

| Key | Default | Meaning |
|---|---|---|
| `parallel_layers` | null | explicit 1-based layer numbers; overrides `edge_layers` and `parity` |
| `edge_layers` | `max(1, n_layers // 4)` | single layers kept at each end |
| `parity` | `odd` | which middle layers are parallel: `odd`, `even`, `all` |
| `fusion` | `gated` | `sum`; `gated` (per-channel gate from `h`, starts at 0.5); `concat` (linear on both, starts as their mean) |
| `moe_num_experts`, `moe_top_k`, `moe_num_shared`, `moe_hidden_dim`, `moe_router` | null (= `model.moe_*`) | MoE branch |
| `loop_blocks` | 1 | distinct blocks inside the loop |
| `loop_ffn_type` | `mlp` | `mlp` or `moe` |
| `loop_d_ff` | null (= `model.d_ff`) | feed-forward width of the loop blocks |
| `loop_mean_recurrence` | 4 | mu_rec: mean loops in training |
| `loop_mean_backprop` | `ceil(mu_rec / 2)` | mu_bwd: loops that get a gradient |
| `loop_sampling` | `poisson` | `poisson` or `fixed` |
| `loop_eval_recurrence` | null (= mu_rec) | loops at validation and generation |
| `loop_decay_init` | 0.5 | starting `A_bar` |

A new fusion is a `BranchFusion` subclass decorated with `@register_fusion("name")`.

## Shipped configs (`configs/autoregressive_hybrid/`)

| File | Change from `nano.yaml` |
|---|---|
| `nano.yaml` | base: layers 3 and 5 parallel, gated fusion, MoE 4 experts top 2, 1 loop block, mu_rec 4 |
| `fusion_sum.yaml` | `fusion: sum` |
| `fusion_concat.yaml` | `fusion: concat` |
| `deep_loops.yaml` | mu_rec 8, mu_bwd 4 |
| `dense_parallel.yaml` | `parity: all` (layers 3-6 parallel) |
| `moe_loop.yaml` | `loop_ffn_type: moe` |

## Side-by-side study

`configs/hybrid_study/` trains four nano models (dense, MoE, looped, hybrid) with the same TinyStories data,
tokenizer, 256-token window, batch 32 and 600 steps:

```bash
for n in dense moe looped hybrid; do uv run hale-llm-train --config configs/hybrid_study/$n.yaml --no-resume; done
```

| Model | Parameters (32,700-token vocabulary) | Validation loss at step 600 |
|---|---|---|
| dense | 9.8M | TBD |
| MoE | 16.3M | TBD |
| looped (MoE) | 16.4M | TBD |
| hybrid | 12.3M | TBD |

## Known limitation

On MPS, activation checkpointing fails for models with MoE layers (`CheckpointError: Recomputed values ... have
different metadata`), including the existing `autoregressive_moe` and `autoregressive_moe_looped`. The hybrid nano and
study configs turn it off. CUDA was not tested here.
