# MoEUT: Mixture-of-Experts Universal Transformer

Variant `autoregressive_moe_moeut`, config `configs/autoregressive_moe_moeut/nano.yaml`, code in
`src/hale_llm/nn/looped_moeut/` and `src/hale_llm/models/models_looped_moeut/`.

Sources:

- Paper: Csordás, Irie, Schmidhuber, Potts, Manning, "MoEUT: Mixture-of-Experts Universal Transformers",
  NeurIPS 2024, [arXiv 2405.16039](https://arxiv.org/abs/2405.16039), including the appendix.
- Official code (MIT): [github.com/robertcsordas/moeut](https://github.com/robertcsordas/moeut). We compared
  against `moeut/moeut.py` (`SigmaMoE`, `SwitchHeadCore`, `SwitchHeadRope`, `MoEUTLayer`, `MoEUT`, `MoEUTLM`,
  `entropy_reg`), `moeut/cvmm.py` (the Triton kernel and `cvmm_prepare_sel2`), `profiles.py` and `README.md`.

## The idea in plain words

A universal transformer reuses the same layer over and over, which saves parameters but usually performs worse than a
normal transformer of the same size. MoEUT fixes this with three ideas:

1. **Layer grouping.** It does not reuse one layer. It reuses a small *group* of `G` different layers (A, B), run in
   the order A B A B A B ... `n_layers` is the effective depth, and the model only holds the parameters of `G` layers.
2. **Mixtures of experts everywhere.** Both the feed-forward (σ-MoE) and the attention (SwitchHead) are split into
   many small experts, and each token uses only a few of them. A shared layer can then do different jobs at
   different depths, because it picks different experts.
3. **Peri-layernorm.** The residual stream is never normalised. Only the inputs of the linear maps that are followed
   by a sigmoid or softmax are normalised: the queries, the keys, the expert selections and the final classifier.

```mermaid
flowchart TD
    T[token ids] --> E[embedding]
    E --> A1
    subgraph R["repeated n_layers / G times"]
        A1["layer A"] --> B1["layer B"]
    end
    B1 -->|next repetition| A1
    B1 --> N[LayerNorm] --> H[lm_head] --> L[logits]

    subgraph Layer["inside one layer (peri-layernorm)"]
        x((x)) --> LN1[LN1]
        LN1 -->|Q, K, value and output selection| SH[SwitchHead attention]
        x -->|values read raw x| SH
        SH --> P1((+))
        x --> P1
        P1 --> LN2[LN2]
        LN2 -->|expert selection only| MOE[σ-MoE]
        P1 -->|experts read raw x| MOE
        MOE --> P2((+))
        P1 --> P2
    end
```

**σ-MoE.** Each token scores all `E` experts with a sigmoid, `s = sigmoid(LN2(x) W_S)`, keeps the top `k` and
returns `sum_e s[e] * ReLU(x W1[e]) W2[e]`. The experts are small (128 hidden units in the paper).

**SwitchHead.** Each head has `E` value experts and `E` output experts. Queries and keys are ordinary dense projections.
Per token and head, a sigmoid picks the top `k` (2) value experts and, separately, the top `k` output experts. With
`E = 1` it is plain attention with a learned sigmoid output gate. That is the official special case.

**Balancing loss.** To stop the routers from collapsing onto a few experts, MoEUT maximises the entropy of the
*average* routing distribution of each sequence: `L = sum_e p[e] log p[e]`, with `p = mean_t softmax(x_t W_S)`. For a
shared layer the average covers every token **and every repetition** of that layer. The loss is
`CE + 0.01 * L_ffn + 0.001 * L_att`.

## `ffn_type: moe` versus `ffn_type: mlp`

| | `moe` (MoEUT proper) | `mlp` (dense grouped UT) |
|---|---|---|
| feed-forward | σ-MoE (`moeut_ff_*`) | the repo's `FeedForward` (`d_ff`, `ffn_activation`), reading the raw residual |
| attention | SwitchHead with `moeut_att_n_experts` experts | SwitchHead with 1 expert: dense V/O plus the sigmoid output gate |
| norms | LN1 (Q, K, selections), LN2 (FFN selection), output LN | LN1 (Q, K, output gate), output LN, **no LN2** |
| balancing loss | yes | none (there is nothing to balance) |

The `mlp` mode is not in the paper. The paper's dense baselines are ordinary pre-LN transformers. We keep the
peri-layernorm rule as written ("norm only before a sigmoid or softmax"), so the dense FFN gets no input norm. If that
is unstable at larger sizes, the plain `autoregressive` variant is the pre-LN baseline.

## Faithfulness

| Paper / official code | Ours |
|---|---|
| `MoEUT.__init__`: `n_repeats = n_layers // group_size`, `group_size` distinct `MoEUTLayer`s | `nn/looped_moeut/moeut_backbone.py:47`, `:70-82` |
| `MoEUT.forward`: `for r in range(n_repeats): for layer in layers` (A B A B) | `moeut_backbone.py:148-153` |
| `MoEUTLayer.forward`: `xnorm = ln1(x)`; `attention(xnorm, xnorm, x)`; `x + drop(att)`; `ffn(x, ln2(x))` | `moeut_layer.py:54-61` |
| `MoEUTLM`: embedding, `out_norm`, `lm_head` (with bias, untied) | `moeut_backbone.py:68`, `:83-84`; nano sets `tie_embeddings: false` |
| `SigmaMoE.forward`: `sigmoid(x_sel W_S)`, top-k, `cvmm` up, ReLU, `cvmm` down weighted by `sel_val` | `sigma_moe.py:65-99` |
| `SwitchHeadCore.get_sel`: float logits per head, sigmoid, top-k, `gather`, index shift `h * E` | `switch_head_attention.py:94-107` |
| `SwitchHeadCore.forward`: V from `v_src` (raw x) via experts, O summed over heads and top-k; `n_experts == 1`: dense V/O and a sigmoid output gate | `switch_head_attention.py:120-176` |
| `SwitchHeadRope`: RoPE on the first `int(0.5 * d_head)` channels, base 10000 | `switch_head_attention.py:109-118`; `moeut_backbone.py:50-66` |
| `entropy_reg` / `get_reg_loss`: stack over repetitions, flatten with time, `log_softmax`, `log_mean`, negative entropy, mean | `entropy_balancing.py:33-56` |
| Collected after the last repetition, summed over modules, `entropy_reg = 0.01`, `att_entropy_reg = 0.001` | `moeut_backbone.py:155-171`; `models_looped_moeut/loss.py` |
| Only recorded when `self.training` | `moeut_backbone.py:151` |
| `MoEUT.reset_parameters`: `scale = sqrt(2 / (n_repeats * G))` | `initialisation.py:10`, `moeut_backbone.py:101-110` |
| `SigmaMoE.reset_parameters` + `renorm_keep_std(expert_sel, dim=1)` | `sigma_moe.py:57-63`, `initialisation.py:16` |
| `SwitchHeadCore.reset_parameters` + `renorm_rows` | `switch_head_attention.py:81-92`, `initialisation.py:28` |
| `MoEUTLM.reset_parameters`: `kaiming_normal_(embedding, fan_in, linear)` | `moeut_backbone.py:107` |
| `cvmm` Triton kernel | `conditional_matmul.py`: pure PyTorch (sort by expert, one `mm` per expert, unsort) |
| Expert dropout (`ff_expert_dropout`, `att_expert_dropout`) | `sigma_moe.py:70-72`, `switch_head_attention.py:101-103` (default 0, as in the paper) |
| Paper Sec. 3: no dropout; G = 2 under 300M; `K_A = 2`; `d_expert = 128`; γ = 0.01, δ = 0.001 | `configs/autoregressive_moe_moeut/nano.yaml` |

## Deviations, and what the sources do not say

- **cvmm.** The official code needs the CUDA/Triton kernel. `conditional_matmul` computes the same products in plain
  PyTorch (checked against a per-row loop in the tests), so it runs on CPU and MPS. On a GPU it is slower, because of
  a Python loop over the experts and one host sync per call.
- **Attention scale.** The official code multiplies q and k by `d_head^-1/4` each and calls SDPA with `scale=1`. We let
  SDPA scale by `d_head^-1/2`, which is mathematically the same product.
- **Padding / document masks.** The official code has a key-length mask only. We build causal ∧ same-document ∧
  non-padded keys, and always let a token see itself, so a row of a left-padded prompt cannot become NaN. This is not
  in the code. Those rows are padding and carry no loss.
- **Sigma-MoE weights with expert dropout.** The official `SigmaMoE` reads the expert weights from the dropout-masked
  scores, which gives `-inf` when fewer than `k` experts survive. We read them from the unmasked scores, as the
  official SwitchHead does. The result is identical whenever `k` experts survive. Expert dropout is off by default
  anyway.
- **Float cast in the balancing loss.** The logits are cast to float32 before `log_softmax` (not in the code), so a
  bf16 run does not round the small probabilities.
- **Optimizer.** The paper trains every parameter with AdamW (lr 2.5e-4, wd 0.01, cosine to 10%). We use the repo
  trainer and optimizer settings. The selection matrices are named `expert_selection`. That name is listed in
  `optim/parameter_groups._NON_HIDDEN_SEGMENTS`, so they go to AdamW (not Muon) like the other routers. The 3-D expert
  tensors are not 2-D hidden matrices, so the repo's rule also puts them on AdamW. As a result, **with
  `optimizer_type: adamw`, the 3-D expert tensors (σ-MoE keys/values, SwitchHead value/output experts) and the
  selection matrices get no weight decay**. Only the 2-D q/k projections (and, in `mlp` mode, the dense V/O and FFN)
  are decayed. The paper decays everything at 0.01. We did not change that shared rule.
- **Sizes.** The paper's smallest model has 44M parameters, 16 layers and 155 experts. The nano config is chosen here:
  d_model 192, 8 layers (G = 2, 4 repetitions), 96 experts of 128 with k = 8, and 8 attention experts per head. It is
  about **20% larger** than `autoregressive_moe/nano`: 13.9M vs 11.6M parameters at a vocabulary of 8,000. Most of the
  gap is the untied output head; without the embedding and head it is 10.8M vs 10.0M.
- **Active parameters.** `active_parameter_count` (used by the dry run) counts the parameters a token touches, with
  the **shared layers counted once**. It is not a FLOP count: every token runs the group `R = n_layers / G` times, so
  the FLOPs per token are about `R` times the cost of one pass through the `G` layers.
- **Odd RoPE widths are rejected.** RoPE is applied to `int(moeut_rope_fraction * d_head)` channels, and the repo's
  rotary module needs an even number of them. The official 44M profile has `d_head = 82`, which rotates 41 channels;
  the official RoPE accepts that, but this code raises an error. Pick `d_head` and the fraction so the count is even.
- **`torch.compile` gives little here.** `conditional_matmul` loops over the experts in Python, and its `.tolist()`
  (the per-expert counts) syncs with the device and breaks the graph, so compile cannot fuse the expert layers.
  Tokenizer, data, schedule and batch size are the repo's TinyStories setup, not the paper's (SentencePiece 8k, C4 /
  SlimPajama, batch 64 x 1024).
- **Dense mode (`ffn_type: mlp`).** Not in the paper, see above. Its FFN init mirrors σ-MoE's
  (`N(0, s²/d)` up, `N(0, s²/d_ff)` down). That init is chosen here.
- **No prelude or coda, no injection.** The official code only loops the group. We do the same.
- **Not stated in the paper but taken from the code:** the norm placement details (values and experts read the raw
  residual), the per-repetition accumulation of the balancing loss, RoPE on half of each head, the initialisation, and
  the bias on the output head.
- **Monitoring.** σ-MoE sets `expert_share` (the share of routing decisions per expert, as in DeepseekMoE) in
  training, for the trainer's per-expert load plot. A shared layer runs once per repetition, so the plot shows its
  last repetition. This is not in the code. The balancing losses are logged as `train/moeut_ffn_balancing_loss` and
  `train/moeut_attention_balancing_loss`.
