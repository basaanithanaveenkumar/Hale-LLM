# Low precision: FP8 and FP4 training in the lean trainer

`train.lean.precision: fp8` trains with 8-bit floating-point matrix multiplies, and
`train.lean.precision: fp4` with NVIDIA's 4-bit NVFP4 format ([FP4 (NVFP4)](#fp4-nvfp4)). It works the same way as
[nanogpt-fp8](https://github.com/alint77/nanogpt-fp8). There is no hand-written kernel: the linear layers
become NVIDIA Transformer Engine (TE, Apache-2.0) `te.Linear` modules, and the forward pass runs inside
TE's autocast, nested in the usual bf16 autocast:

```python
with torch.autocast("cuda", dtype=torch.bfloat16):        # attention, norms, router, head: bf16
    with te.autocast(enabled=True, recipe=DelayedScaling()):   # converted linears: FP8
        loss = model(batch)
loss.backward()                                            # outside both contexts
```

It is a trainer-level feature (`hale_llm.training.low_precision`), so every variant gets it without
variant-specific code. It is tested on `autoregressive_moe`, `autoregressive_mtp`,
`autoregressive_moe_mtp` and `autoregressive_moe_looped`.

## What FP8 is

FP8 comes in two formats, both 8 bits wide:

| Format | Bits (sign / exponent / mantissa) | Largest value | Used for |
|---|---|---|---|
| E4M3 | 1 / 4 / 3 | 448 | weights and activations (forward): more precision |
| E5M2 | 1 / 5 / 2 | 57344 | gradients (backward): more range |

The `HYBRID` format, TE's default and the one used here, takes E4M3 for the forward pass and E5M2 for the
backward pass. Such a small range only works with a **scale**. Before a tensor is cast, it is multiplied
by `scale = max_representable / amax`, where `amax` is the largest absolute value of the tensor. The GEMM
undoes the scale afterwards.

What stays in high precision:

- **Master weights, gradients, optimizer state:** fp32. Only the GEMM inputs are cast to FP8, so
  checkpoints are ordinary fp32 weights.
- **Loss scaling:** none. bf16 has fp32's exponent range, and FP8 has its per-tensor scales. The fp16
  `GradScaler` is disabled.

## Recipes: how the scale is chosen

`train.lean.low_precision.recipe` picks a registered recipe. Each recipe belongs to one precision
(its *family*); a recipe of the other family is a `ValueError`. Left out (`null`), the recipe is the
precision's default: `delayed` for `fp8`, `nvfp4` for `fp4`.

| `recipe` | precision | TE class | Scale from | Hardware | Repeated calls of a module in one forward |
|---|---|---|---|---|---|
| `delayed` (fp8 default) | `fp8` | `DelayedScaling(fp8_format=HYBRID, amax_history_len, amax_compute_algo)` | the amax history of earlier steps (max over `amax_history_len`, default 1024) | compute capability >= 8.9 | **not allowed**, see below |
| `current` | `fp8` | `Float8CurrentScaling(fp8_format=HYBRID)` | the tensor's own amax, measured just before the cast | >= 8.9 | fine |
| `mxfp8` | `fp8` | `MXFP8BlockScaling(fp8_format=E4M3)` | one power-of-two scale per 32 values | 10.x only (TE refuses 12.0+) | fine |
| `nvfp4` (fp4 default) | `fp4` | `NVFP4BlockScaling(disable_rht, disable_stochastic_rounding, disable_2d_quantization)` | an E4M3 scale per 16 values plus an fp32 scale per tensor | >= 10.0 (TE >= 2.8) | fine |

**Delayed scaling and repeated calls.** TE documents: *"When `recipe.reduce_amax==True`, any module must
not be invoked more than once inside a single autocast region ... Calling the same module more than once
inside an autocast region overrides the amax tensors before reduction can occur."* (`reduce_amax`
defaults to `True`.) The looped variant runs its recurrent blocks about 8 times per forward pass, some of
them under `torch.no_grad`. With `delayed`, that would train silently on wrong scales. So when the recipe
is `delayed`, the trainer attaches a guard (`RepeatedCallGuard`) to every converted module. The guard
raises a `RuntimeError` naming the module and the fix (`recipe: current`). It only counts calls in
regions entered with gradients enabled, because TE does not update delayed scales during validation.
`configs/autoregressive_moe_looped/nano_fp8.yaml` therefore uses `current`.

The MTP variants are fine with `delayed`: every MTP depth has its own modules, and the shared output head
stays in bf16.

Two more TE behaviours:

- **Gradient accumulation:** every micro-batch is its own autocast region.
- **Weights:** the trainer never passes `is_first_microbatch`, so TE re-quantizes the weights on every
  call. Nothing is cached across loops or micro-batches.

## FP4 (NVFP4)

`train.lean.precision: fp4` uses the same machinery as FP8 (the converter, the row padding, the
checkpoint handling, `te.autocast` nested in bf16 autocast) with the `nvfp4` recipe, TE's
`NVFP4BlockScaling`. It follows NVIDIA's NVFP4 pretraining recipe
([Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)) and the FP4 path of
[nanogpt-fp8](https://github.com/alint77/nanogpt-fp8/blob/master/train_2.py).

```yaml
train:
  lean:
    precision: fp4
    low_precision:
      recipe: nvfp4              # optional: the fp4 default
      exclude: ["*lm_head", "*router.*", "backbone.layers.10.*", "backbone.layers.11.*"]
```

### The number format

An NVFP4 value is stored in 4 bits, **E2M1** (1 sign, 2 exponent, 1 mantissa bit). It can only be one of
`0, 0.5, 1, 1.5, 2, 3, 4, 6` (and their negatives). Two scales make that usable:

```text
x = x_e2m1 * s_block * s_global
s_global = amax(tensor) / (448 * 6)        # fp32, one per tensor
s_block  = (amax(block) / 6) / s_global    # E4M3 (FP8), one per block of 16 consecutive values
```

The per-block scale is FP8 E4M3, not a power of two as in MXFP4/MXFP8, and the block is 16 values,
not 32, so each block fits the FP4 grid closely. Master weights, gradients and optimizer state stay fp32,
as with FP8. All three GEMMs of a linear (fprop, dgrad, wgrad) run in FP4.

### The three stabilisers

TE's default recipe adds three techniques from the paper. Each has a YAML switch (`nvfp4` only):

| Technique | What it does | Key (default) |
|---|---|---|
| 2D weight scaling | Weights get one scale per 16x16 block instead of per 1x16 row block, so the weight and its transpose (used in the backward pass) quantize to the same values. | `disable_2d_quantization` (`false`) |
| Random Hadamard transform (RHT) | Before the wgrad GEMM, its two inputs (activations and output gradients, bf16) are multiplied by a fixed random-sign 16x16 Hadamard matrix. The rotation spreads outliers over the block and cancels in the product (`(XH)(H^T dY) = X dY`). | `disable_rht` (`null`) |
| Stochastic rounding | Gradients are rounded up or down at random, with probability by distance, so the rounding error averages out to zero instead of biasing the update. | `disable_stochastic_rounding` (`null`) |

`null` means automatic: on, except on compute capability 12.x (below). An explicit `true` / `false`
always wins, and also overrides TE's `NVTE_NVFP4_DISABLE_*` environment variables, because the
trainer passes all three arguments to `NVFP4BlockScaling`.

### Layers kept in BF16

NVIDIA found that training diverges when *every* linear is FP4. The last layers are the sensitive ones,
so the paper keeps a small fraction of the linears (fewer than ~15%, most of them at the end of the
network) in BF16; its 12B run kept the first 2 and the last 8 of 62 blocks (16%), and was stable with
only the last 4. Here that is plain `exclude` patterns, no new machinery:

| Config | `exclude` (in addition to `*lm_head`, `*router.*`) | Kept in BF16 |
|---|---|---|
| `configs/precision_study/fp4.yaml` | `backbone.layers.10.*`, `backbone.layers.11.*` | last 2 of 12 blocks |
| `configs/autoregressive_moe_looped/nano_fp4.yaml` | `backbone.coda.*` | the 2 coda blocks after the loop |
| `configs/autoregressive_mtp/nano_fp4.yaml` | `backbone.layers.7.*` | last of 8 trunk blocks (add `mtp.depths.*.blocks.1.*` for each depth's last block) |

`claude_tests/unit/test_nvfp4_recipe.py` checks that every pattern in these configs matches real
module names, so a typo cannot silently put the BF16 blocks into FP4.

### Shape rules and padding

| Rule | Source | What the trainer does |
|---|---|---|
| A tensor is quantized only if its last dim and its flattened rows are multiples of 16 | TE `NVFP4Quantizer.is_quantizable` | covered by the two rules below |
| Every contracted GEMM dimension must span a multiple of 16 bytes = **32** FP4 values | cuBLAS "Tensor Core usage" (`(k * AtypeSize) % 16 == 0`) | `feature_multiple = 32`: fprop contracts `in_features`, dgrad `out_features`, wgrad the token rows |
| Grouped NVFP4 inputs are padded to **128** rows; the fused RHT kernel wants rows % 64, the scale-swizzle fusion rows % 128 | TE `get_align_size_for_quantization`, `NVFP4Quantizer::rht_cast_fusion_alignment` | `row_multiple = 128`: token rows are zero-padded to 128 (exact, at most 127 rows per call) |

So FP4 configs need widths that are multiples of 32, including the **head size**: the per-head query /
key / value projections are `d_model -> head_size`. The nano models have head size 48, so their FP4
configs use 3 heads of 64. With the Hadamard transform the zero rows are mixed into the rotated wgrad
operands, so the product still gets nothing from them (their output gradient is 0 and the rotation
cancels), but the block scales, and so the FP4 rounding of the real rows in the same 16-row tile, can
differ slightly from an unpadded run. Without RHT the padding is exact as for FP8.

### Repeated calls, data parallel

`NVFP4BlockScaling` keeps no state between calls (TE: "NVFP4 quantization does not require state"):
every tensor gets its own scales. So a module may run any number of times per forward, and the looped
trunk needs nothing special. The global amax is reduced over `amax_reduction_group` only for tensors
that are all-gathered (sequence parallel), which the lean trainer does not do.

### Hardware

| GPU | What happens |
|---|---|
| < 10.0 (Ada, Hopper, A100, ...) | `ValueError`: `nvfp4` needs compute capability >= 10.0 |
| 10.0 / 10.3 (B200, GB200, B300) | full recipe; the GPUs TE lists for NVFP4 training |
| 12.0 / 12.1 (RTX 50, RTX Pro 6000, DGX Spark) | runs (TE's `check_nvfp4_support` accepts >= 10.0) with a warning: TE lists NVFP4 training for 10.0 / 10.3 only. RHT and stochastic rounding default to **off**, as in the nanogpt-fp8 reference (`NVFP4BlockScaling(disable_rht=is_rtx, disable_stochastic_rounding=is_rtx)`, "not supported as of TE 2.9"). TE 2.19 added software stochastic rounding for GPUs without the `cvt.rs` instruction and TE 2.21 an sm12x RHT kernel, so with a recent TE you can set them to `false`. |
| Transformer Engine < 2.8 | `ValueError`: `NVFP4BlockScaling` first shipped in TE 2.8 (the lock file pins 2.21) |

## Which layers become FP8

```mermaid
flowchart TD
  M["model built, weights initialised"] --> C{"for every nn.Linear"}
  C -->|"name matches exclude<br/>(*lm_head, *router.*)"| K["keep in bf16"]
  C -->|"in/out features not a<br/>multiple of 16 (32 for mxfp8 / nvfp4)"| K
  C -->|"weight tied to another module"| K
  C -->|otherwise| T["replace with row-padded te.Linear<br/>same weight/bias names, weights copied"]
  T --> O["optimizer built (same name-based Muon/AdamW split)"]
  K --> O
  O --> TC["torch.compile (optional)"]
  TC --> L["training loop: bf16 autocast, then te.autocast, forward; backward outside"]
```

`LowPrecisionLinearConverter` replaces only modules whose type is exactly `nn.Linear`. That covers the
attention projections (per-head `query/key/value_proj` and `proj`), the FFN `up/down/gate`, the MoE
experts' `w1/w2/w3` and the MTP `proj`.

These stay in high precision, following DeepSeek-V3:

| Layer | Why it stays in high precision |
|---|---|
| Token embedding, learned positions, offset embeddings | Not linears. |
| Norms | Not linears. |
| Output head `lm_head` | Excluded by default. The vocabulary may not be a multiple of 16, and the head is sensitive. Drop `"*lm_head"` from `exclude` to convert a 16-divisible head (the reference does). |
| MoE router `gate` and `noise_gate` | Excluded by `"*router.*"`. Small score differences decide the routing. The pattern deliberately does not match the swiglu FFN's own `ffn.gate`. |
| Looped `injection` (A, Delta, B) and `readout` | Plain Parameters, so the converter never touches them. |

The parameter names stay `<module>.weight` and `<module>.bias`, so the optimizer's name-based
Muon/AdamW split and the weight decay are unchanged. Run with `logging.level: DEBUG` to see every
converted or kept module. The converter's INFO line gives the counts.

## Shape padding

TE's FP8 GEMMs have a shape rule. In TE 2.x, `assert_dim_for_fp8_exec` requires the product of all input
dims except the last to be divisible by 8, and the last dim to be divisible by 16. TE's `autocast`
documentation asks for both to be divisible by 16. MXFP8 needs 32 for both.

The trunk always sees `B * S` rows. Two inputs do not:

- **A routed expert** gets however many tokens picked it in this batch: any number, including odd ones.
  If no token picked it, `DeepseekMoE` skips the expert.
- **MTP depth `k`** sees `B * (S - k)` rows.

`RowPaddedLinear` (a mixin in front of `te.Linear`) handles this. It flattens the rows, zero-pads them to
a multiple of 16 (32 for `mxfp8`, 128 for `nvfp4`), runs the GEMM and slices the padding off again. This is exact:

- A padded row's output is discarded, so its output gradient is 0. It therefore adds nothing to
  `dW = dY^T X` or to the bias gradient.
- Zeros never raise an amax.

An input with zero rows skips the kernel and returns an empty `F.linear` result. There is nothing to
quantize, and an empty GEMM is not a supported kernel shape. Both paths are logged once per module at
DEBUG level. The model widths must still be multiples of 16, and every `*_fp8.yaml` config satisfies that
(for example `d_model` 192, head size 48 and expert width 384).

## Checkpoints

`te.Linear` adds a `<module>._extra_state` entry (its pickled scaling state) to `state_dict()`.

- **Final and best-N checkpoints** (`last.pt`, `checkpoints/best/*.pt`) are written without the converted
  linears' `_extra_state`. Other modules' extra state, such as the offset-conditioned MTP assigner, is
  kept. These files load strictly into a plain model with no TE, so chat, sampling and evaluation work on
  a Mac.
- **The resume checkpoint** (`resume.pt`) keeps the full state, so a resumed FP8 run continues with its
  amax history. Loading tolerates a missing FP8 state (TE then starts it afresh) and an FP8 state for a
  linear that is no longer converted. Any other key mismatch is still an error.

## Hardware, failures, and what is not supported

| Situation | What happens |
|---|---|
| `device` is not `cuda`, or no GPU is visible | `ValueError` before data loading |
| GPU below compute capability 8.9 (A100, A30, V100, ...) | `ValueError` naming the needed and actual capability. `mxfp8` needs 10.x (TE refuses it on 12.0+, and so does the trainer); `nvfp4` needs >= 10.0. |
| A recipe of the other precision (`precision: fp4` with `recipe: delayed`, ...) | `ValueError` naming the recipes of that precision |
| Transformer Engine not importable (macOS, or a build that does not match torch/CUDA) | `ValueError` explaining how to install it |
| The TE release lacks the recipe class | `ValueError` naming the class |
| `train.trainer: torchtitan` with `precision: fp8` or `fp4` | `ValueError`. Configure low precision in the TorchTitan recipe instead. |
| TE API | `te.autocast(recipe=, amax_reduction_group=)` (TE >= 2.9) or `te.fp8_autocast(fp8_recipe=, fp8_group=)` (older); chosen by feature detection |
| Data parallel | When `torch.distributed` is initialised, the default (world) group is passed as `amax_reduction_group`. The lean trainer is single-process today, so it passes `None` and TE skips the reduction. |
| `lean.compile: true` | The model is converted first, then compiled. Older TE releases exclude `te.Linear.forward` from TorchDynamo (a graph break around every converted linear); recent ones (2.21) trace it and fall back to eager for unsupported cases. Either way expect a smaller speed-up than with bf16. The repeated-call guard still fires under `torch.compile` (tested with the fake backend). |
| Random stream | `te.Linear` draws its own initial weights before the trainer copies the real ones in. The converter forks the RNG around that, so router noise and dropout follow the same random stream as a bf16 run with the same seed. |

## How to run

```bash
# the precision-study MoE model in FP8 (compare with bf16.yaml)
uv run hale-llm-train --config configs/precision_study/fp8.yaml
# DeepSeek-V3 MTP on the MoE nano model, delayed scaling
uv run hale-llm-train --config configs/autoregressive_mtp/nano_fp8.yaml
# looped (Parcae) MoE nano model, current scaling
uv run hale-llm-train --config configs/autoregressive_moe_looped/nano_fp8.yaml
# any other config
uv run hale-llm-train --config configs/autoregressive_moe/nano.yaml --device cuda --precision fp8

# FP4 (NVFP4), Blackwell (compute capability >= 10.0)
uv run hale-llm-train --config configs/precision_study/fp4.yaml
uv run hale-llm-train --config configs/autoregressive_mtp/nano_fp4.yaml
uv run hale-llm-train --config configs/autoregressive_moe_looped/nano_fp4.yaml
```

The tests run on a machine without CUDA through a fake TE backend (`claude_tests/fake_transformer_engine.py`).
`claude_tests/integration/test_fp8_gpu.py` runs the real kernels and is skipped unless TE and a GPU with
compute capability >= 8.9 are present; `claude_tests/integration/test_fp4_gpu.py` likewise needs a GPU
>= 10.0. The fake asserts the FP8 shape rule inside FP8 regions and the FP4 GEMM rule (rows, in and out
features % 32) inside NVFP4 regions. **None of the FP4 path has run on a real Blackwell GPU yet.**

## Adding a format

A new format is one class in its own file under `src/hale_llm/training/low_precision/`, plus one import in
that package's `__init__.py`. `nvfp4_block_scaling_recipe.py` is the full example; in outline:

```python
@register_low_precision_recipe("nvfp4")
class NVFP4BlockScalingRecipe(LowPrecisionRecipe):
    te_class_name = "NVFP4BlockScaling"   # checked to exist in transformer_engine.common.recipe
    family = "fp4"                         # the train.lean.precision it belongs to
    min_compute_capability = (10, 0)
    row_multiple = 128                     # padding of the token rows
    feature_multiple = 32                  # linears with other sizes stay in bf16
    allows_repeated_calls = True           # False installs the one-call-per-region guard

    def build(self, recipe_module, settings, compute_capability=None):
        return recipe_module.NVFP4BlockScaling(disable_rht=..., ...)
```

Override `check_supported` for extra hardware rules (as `mxfp8` does for 12.0+). A new `family` also
needs its value in `LeanConfig.precision` and in `Fp8Precision.DEFAULT_RECIPES`.

The converter, the padding, the checkpoint handling and the trainer need no change. If a format needs a
different kernel library, implement `LowPrecisionBackend` (`linear_class`, `recipe_module`, `autocast`,
`compute_capability`). If it needs new YAML keys, add them to `LowPrecisionConfig`.
