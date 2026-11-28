# FP8 and FP4 training with torchao

Most of the time in a training step goes into matrix multiplications inside the linear layers.
Newer NVIDIA GPUs can do those multiplications with 8-bit (FP8) or even 4-bit (FP4) numbers,
roughly twice or four times as fast as bf16, if each block of numbers carries a scale that
says how big its values are. The three `torchao_*` recipes swap the model's `nn.Linear` layers
for versions that do exactly that, the way [TorchTitan](../ext_pkgs/torchtitan/torchtitan/quantization/README.md)
does, using the kernels from [torchao](https://github.com/pytorch/ao).

What stays the same:

* The **weights you train and save stay fp32**. Only the copies fed to each matmul are quantized,
  freshly every step. The optimizer never sees FP8.
* **Checkpoints do not change**: `model.state_dict()` has exactly the keys of the plain model, so a
  checkpoint trained with FP8 loads into `hale-llm-chat` with no recipe at all.
* Everything that is not a converted linear (attention softmax, norms, routers, the output head)
  still runs under `train.lean.precision`, which should be `bf16`.

## Turning it on

```bash
uv sync --extra dev --extra lowp            # adds torchao (pure Python; kernels need Linux + CUDA)
uv run hale-llm-train --config configs/low_precision/torchao_fp8.yaml
```

The YAML block is the shared `train.lean.low_precision` section:

```yaml
train:
  lean:
    precision: bf16
    low_precision:
      recipe: torchao_fp8        # none | torchao_fp8 | torchao_mxfp8 | torchao_nvfp4
      skip_modules: [lm_head]    # name substrings left in bf16
      options: {recipe: rowwise} # recipe-specific, see below
```

## The three recipes

| recipe | what one number is | scale shared by | GPU (compute capability) | layer widths must be multiples of | options |
|---|---|---|---|---|---|
| `torchao_fp8` | FP8 (e4m3 forward, e5m2 gradients) | the whole tensor (`tensorwise`) or one row (`rowwise`) | 8.9+: L4, L40S, RTX 4090, H100, H200, B200 | 16 | `recipe: tensorwise \| rowwise`, `emulate` |
| `torchao_mxfp8` | FP8 e4m3 | 32 values (a power-of-two e8m0 scale) | 10.0: B200, GB200, B300 | 32 | `emulate` |
| `torchao_nvfp4` (experimental) | FP4 e2m1 | 16 values (an fp8 scale) plus one per-tensor scale | 10.0: B200, GB200, B300 | 128 | none |

On any other device (`cpu`, `mps`, an A100) the trainer stops before training with a
`LowPrecisionUnavailableError` that says which GPU is needed; without torchao it says to run
`uv sync --extra lowp`.

`emulate: true` (fp8 and mxfp8 only) runs the same quantize-then-multiply maths with ordinary
matmuls on any device. It is slower than bf16 and exists for tests and debugging numerics.
torchao has no emulated NVFP4 training kernel, so `torchao_nvfp4` needs a Blackwell GPU.

## Which layers are converted

```mermaid
flowchart TD
    M[model after .to device] --> W[walk every nn.Linear<br/>a block reused by the looped backbone is one module]
    W --> S{name contains a<br/>skip_modules entry?<br/>lm_head by default}
    S -- yes --> K[keep in bf16]
    S -- no --> D{in and out features<br/>multiples of 16 / 32 / 128?}
    D -- no --> K
    D -- yes --> C[swap for the low-precision linear<br/>same weight and bias Parameters]
    C --> F[forward: quantize input and weight<br/>FP8 / FP4 matmul, high-precision accumulate]
    F --> B[backward: quantize the output gradient<br/>gradient lands on the fp32 weight]
    K --> L[log: N converted, skipped by name, skipped by shape]
    C --> L
    L --> T[torch.compile, then train]
```

* Attention projections, the attention output projection and every MoE expert matrix
  (`w1`, `w2`, `w3` in `nn/moe/expert.py`, shared and routed) are converted when wide enough.
* The routers have one output per expert (4), so they are always skipped by shape: routing
  decisions stay in high precision.
* In the looped backbone (`nn/looped/`) the recurrent blocks are reused on every loop. They are
  converted once; every loop uses the same converted layer and the same fp32 weights.
* A routed expert gets a different number of tokens each step. MXFP8 and NVFP4 also quantize
  along the token axis (for the weight gradient), so the tokens are padded with zero rows up to
  32 (MXFP8) or 128 (NVFP4) and the padding is dropped afterwards, as TorchTitan does.

At nano widths (`d_model` 192, 4 heads of 48, experts of 384), FP8 converts everything except the
head and routers, MXFP8 also leaves the 48-wide q/k/v projections in bf16, and NVFP4 would convert
nothing, which is why `configs/low_precision/torchao_nvfp4.yaml` widens the model to 256 / 2 heads
of 128 / experts of 512. The log line `converting N of M linear layers` shows what happened; a
warning is printed if nothing qualifies.

## How this maps to TorchTitan

| TorchTitan | here |
|---|---|
| `Float8LinearConverter` (float8 with `recipe_name`, `filter_fqns`, `emulate`) | `torchao_fp8`, with `options.recipe` and `skip_modules`; uses torchao's public `convert_to_float8_training` |
| `MXFP8LinearTransform` (`config/transform/quantization.py`), `quantization/mxfp8/linear.py` | `torchao_mxfp8`; `PaddedMXFP8Linear` subclasses torchao's `MXFP8Linear` and adds TorchTitan's row padding and bf16 GEMM |
| `NVFP4LinearTransform`, `quantization/nvfp4/linear.py` | `torchao_nvfp4`; `PaddedNVFP4Linear` subclasses torchao's `NVFP4Linear`, pads rows to 128 and uses TorchTitan's fixed Hadamard sign vector |
| `has_cuda_capability(10, 0)` checks | `TorchaoRequirements.require_cuda_capability` |
| `fqns` (convert only matching names) | `skip_modules` (leave matching names out) |
| NVFP4: `_NVFP4_GEMM_ALIGNMENT = 128` | the same rule, applied when choosing layers instead of failing in the kernel |
| NVFP4: leave the last ~15% of decoder blocks in bf16 | add their names to `skip_modules`, e.g. `backbone.coda.` |
| `MXFP8GroupedLinearTransform`, `NVFP4GroupedLinearTransform` (grouped expert GEMMs) | not needed: our experts are separate `nn.Linear` layers, converted one by one |
| FSDP-managed weight caches | not ported: the lean trainer is single-GPU |

## Files

| file | job |
|---|---|
| `quantization/torchao/torchao_fp8.py`, `torchao_mxfp8.py`, `torchao_nvfp4.py` | the three registered recipes |
| `quantization/torchao/linear_selector.py` | which linears qualify, logging, swapping on every path |
| `quantization/torchao/torchao_requirements.py` | lazy torchao imports and the GPU check, with actionable errors |
| `quantization/torchao/row_padding.py` | pads token rows to the block size |
| `quantization/torchao/padded_mxfp8_linear.py`, `padded_nvfp4_linear.py` | the torchao linears with padding (imported only when a recipe converts) |

## Caveats

* Only the swap logic, the checks and the emulated FP8 / MXFP8 maths are tested on a CPU here.
  The real kernels are covered by GPU tests that skip unless an SM89 / SM100 GPU is present.
* torchao's MXFP8 and NVFP4 linears are prototypes (`torchao.prototype.*`) and may change between
  releases; `PaddedMXFP8Linear` calls torchao's `_to_mxfp8_then_scaled_mm`, the function behind
  `MXFP8Linear.forward`. Pin `torchao` if a run must be reproducible.
* The speed-up appears only with `train.lean.compile: true` and large matmuls; at nano size the
  quantization overhead can make FP8 slower than bf16.
* torchao is BSD-3-Clause licensed, like TorchTitan, which this repo already depends on.
