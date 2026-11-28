# FP8 and FP4 training with NVIDIA Transformer Engine

Most of a transformer's compute is matrix multiplications in its linear layers. Newer
NVIDIA GPUs can do these in 8-bit (FP8) or even 4-bit (FP4) numbers, roughly 2x and 4x
faster than bf16. The catch is that so few bits cannot cover the range of values a network
produces, so every tensor is stored together with a **scale**: the number it was divided
by to fit in the small format. A *recipe* is the rule for choosing those scales.

[NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) (TE, Apache-2.0)
provides the kernels and the recipes. HALE-LLM uses it through three recipes of the lean
trainer's `train.lean.low_precision` section (the shared interface is described in
`docs/low_precision.md`).

## Recipes and hardware

| `recipe` | TE recipe class | What is scaled together | GPU (compute capability) | Status |
|---|---|---|---|---|
| `te_fp8`, `scaling: current` (default) | `Float8CurrentScaling` | the whole tensor, from this step's max | SM89+ (Ada, Hopper, Blackwell) | stable |
| `te_fp8`, `scaling: delayed` | `DelayedScaling` | the whole tensor, from the max of past steps (amax history) | SM89+ | stable, not with `torch.compile` |
| `te_fp8`, `scaling: block` | `Float8BlockScaling` | 1x128 blocks (activations, gradients), 128x128 (weights) | SM90+ with CUDA 12.9+ (emulated with MXFP8 on SM100) | newer |
| `te_mxfp8` | `MXFP8BlockScaling` | blocks of 32 values, power-of-two scale | SM100 (B200 / GB200); not SM120 yet | stable on Blackwell |
| `te_nvfp4` | `NVFP4BlockScaling` | blocks of 16 FP4 values, FP8 scale, plus a per-tensor scale | SM100+ | **experimental** |

The per-tensor FP8 recipes use the `HYBRID` format (E4M3 forward, E5M2 gradients). The
GPU requirements are not hard-coded here: `check_supported` asks TE's own probes
(`is_fp8_available`, `is_fp8_block_scaling_available`, `is_mxfp8_available`,
`is_nvfp4_available`) and shows TE's reason when one says no. On CPU or Apple MPS, or
without TE installed, training stops before the first step with an explanation.

Ready-made configs, on the nano looped MoE model:

```bash
hale-llm-train --config configs/low_precision/te_fp8.yaml     # SM89+
hale-llm-train --config configs/low_precision/te_mxfp8.yaml   # SM100
hale-llm-train --config configs/low_precision/te_nvfp4.yaml   # SM100, experimental
```

```yaml
train:
  lean:
    precision: bf16
    low_precision:
      recipe: te_fp8
      skip_modules: [lm_head, routed_experts]
      options: {scaling: current}   # current | delayed | block
```

## How it works

```mermaid
flowchart LR
    A[build model<br/>.to cuda] --> B{check_supported<br/>CUDA? TE? probe OK?}
    B -- no --> X[LowPrecisionUnavailableError<br/>with the reason]
    B -- yes --> C[LinearSelector<br/>skip list, alignment, tied weights]
    C --> D[LinearSwapper<br/>nn.Linear to te.pytorch.Linear<br/>copy weight and bias]
    D --> E[ExtraStateStripper<br/>hide _extra_state]
    E --> F[training loop]
    F --> G["forward_context:<br/>torch autocast bf16 +<br/>te.pytorch.autocast(recipe)"]
    G --> F
    F --> H[checkpoint:<br/>plain nn.Linear keys]
```

1. **Selection** (`LinearSelector`). An `nn.Linear` is swapped unless its name contains
   an entry of `skip_modules`, a dimension is not a multiple of the recipe's alignment
   (16 for FP8, 32 for MXFP8 and NVFP4), or its weight is shared with another module
   (swapping would untie a tied embedding and head). In the nano model the 48-wide
   per-head attention projections therefore run in FP8 but not in MXFP8 / NVFP4.
2. **Swap** (`LinearSwapper`). Each chosen layer becomes a `te.pytorch.Linear` with the
   same shape, dtype and device; weight and bias are copied and `requires_grad` and the
   train / eval mode are kept. The weights stay in high precision (master weights); TE
   quantizes them on the fly inside each GEMM.
3. **Forward** (`forward_context`). A `te.pytorch.Linear` runs in high precision unless the
   forward is inside `te.pytorch.autocast(enabled=True, recipe=...)` (`fp8_autocast` on
   older TE). The lean trainer wraps every forward in this context, nested in the bf16
   autocast used for everything else.
4. **Checkpoints** (`ExtraStateStripper`). TE adds an `_extra_state` entry per layer (its
   scaling metadata). It is dropped on save and not required on load, so the state dict
   has exactly the keys of the unconverted model: checkpoints load strictly into a plain
   model for `hale-llm-chat`, and a plain checkpoint loads strictly into a converted one.
   The cost: on resume, `delayed` scaling restarts its amax history (it refills within a
   few steps); the other recipes keep no history.

Routed MoE experts see a different number of tokens every step, and TE's quantized GEMMs
may require that count to be aligned, so the configs keep `routed_experts` in bf16. Remove
the entry to try them in low precision.

## Compared with the TorchTitan / torchao approach

| | Transformer Engine (`te_*`) | TorchTitan on torchao (`torchao_*`) |
|---|---|---|
| Module swap | `te.pytorch.Linear` | `Float8Linear` / MX linear (tensor subclasses) |
| Where the recipe lives | a context manager around each forward | baked into the swapped module |
| Kernels | hand-written fused CUDA kernels (cast + transpose + amax in one pass) | PyTorch ops fused by `torch.compile` into Triton kernels |
| `torch.compile` | optional; `delayed` scaling refuses it | effectively required for speed |
| Extra state | `_extra_state` per layer (stripped here) | none |
| Also offers | FP8 attention, fused LayerNorm+Linear, FP8 communication in Megatron | FP8 all-gather with FSDP2 |
| Platform | Linux + CUDA only | CUDA (and ROCm for some recipes) |

Both keep high-precision master weights and the same checkpoint keys; pick TE for its
mature kernels and the newest Blackwell recipes (NVFP4), torchao when the run is already
built around `torch.compile` and FSDP2.

## What is tested where

TE cannot be installed without CUDA, so `claude_tests/unit/quantization/test_te_converters.py`
injects a fake `transformer_engine` package with the same API and checks selection,
weight copying, the state-dict invariant and strict round trips, the recipe each
`forward_context` enters, the error paths, and one training step of a tiny looped MoE
model. `test_te_real_gpu.py` runs the same invariants and a backward pass on the real TE
and is skipped unless TE and a capable GPU are present.

Targeted API: TE 2.x (`transformer_engine/pytorch/quantization.py` and
`transformer_engine/common/recipe/__init__.py` on the TE main branch, read November 2026).
