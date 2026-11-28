# FP8 and FP4 training with TorchTitan

`train.trainer: torchtitan` can train in two low-precision formats that the vendored TorchTitan
(`ext_pkgs/torchtitan`) supports:

| `low_precision` | Format | What TorchTitan says about it |
|---|---|---|
| `none` (default) | bf16, the recipe as written | |
| `mxfp8` | MXFP8 (8-bit floats with one scale per block of 32 values) | prototype; dense and MoE models |
| `nvfp4` | NVFP4 (4-bit floats with one scale per block of 16 values) | **experimental**; dense models, plus MoE in a few DeepSeek-V3 recipes |

Both keep the weights, optimizer state and checkpoints in high precision. Only the matrix
multiplications inside the converted layers run in 8 or 4 bits.

## Hardware

- NVIDIA **Blackwell** GPUs only: compute capability SM100 or newer (B200, GB200, GB300).
  The backend checks `torch.cuda.get_device_capability()` and raises `TorchTitanUnavailableError`
  on older GPUs (for example H100, SM90) before `torchrun` starts.
- A PyTorch nightly, and a TorchAO nightly. MXFP8 Linear layers need TorchAO kernels that are not in any
  release up to v0.18.0; NVFP4 needs `torchao.prototype.moe_training.nvfp4_training`. TorchTitan
  prints the exact `pip install` command if they are missing.
- `torch.compile` is recommended for speed.

## Usage

```bash
uv run hale-llm-train --config configs/low_precision/titan_mxfp8.yaml
uv run hale-llm-train --config configs/low_precision/titan_nvfp4.yaml
```

```yaml
inherits: ../examples/torchtitan.yaml
train:
  titan:
    module: torchtitan_recipes.tests.models.llama3
    config: llama3_debugmodel   # the bf16 recipe; swapped for llama3_debugmodel_mxfp8
    low_precision: mxfp8        # none | mxfp8 | nvfp4
```

## How it works

In TorchTitan, MXFP8 and NVFP4 are *model config transforms* (`MXFP8LinearTransform`,
`MXFP8GroupedLinearTransform`, `NVFP4LinearTransform`, `NVFP4GroupedLinearTransform` in
`torchtitan/config/transform/quantization.py`). A recipe function applies them with
`apply_transforms(...)` while it builds the config.

TorchTitan's `--override` flag cannot turn them on: it only activates `@override` factories that a
module registers by name, and TorchTitan registers none for quantization. So `low_precision` does
not add `--override` flags. Instead, `TorchTitanLowPrecisionRecipes` changes `--config` to the
recipe function TorchTitan already ships for that mode. Your own `overrides` still go through
unchanged.

```mermaid
flowchart LR
  Y["YAML<br/>train.titan.module / config<br/>low_precision: mxfp8"] --> R["TorchTitanLowPrecisionRecipes<br/>(module, config, mode) → recipe"]
  R -- known pair --> C["TorchTitanCommandBuilder<br/>--config llama3_debugmodel_mxfp8"]
  R -- unknown pair --> E["ValueError<br/>lists the known recipes"]
  C --> T["torchrun -m torchtitan.train<br/>--module M --config C"]
  T --> A["recipe calls apply_transforms<br/>MXFP8LinearTransform(...)"]
```

## Known recipes

`config` may name the bf16 recipe on the left (it is swapped) or the low-precision recipe itself
(it is kept, after checking that its mode matches `low_precision`).

| module | bf16 recipe | `mxfp8` | `nvfp4` |
|---|---|---|---|
| `torchtitan_recipes.tests.models.llama3` | `llama3_debugmodel` | `llama3_debugmodel_mxfp8` | `llama3_debugmodel_nvfp4` |
| `torchtitan_recipes.tests.models.llama3` | `llama3_8b` | `llama3_8b_mxfp8` | `llama3_8b_first_85_pct_layers_nvfp4` |
| `torchtitan_recipes.tests.models.deepseek_v3` | `deepseek_v3_debugmodel` | `deepseek_v3_debugmodel_mxfp8` | `deepseek_v3_debugmodel_nvfp4_ffn_mxfp8_attn` |
| `torchtitan_recipes.tests.models.deepseek_v3` | `deepseek_v3_16b` | none | `deepseek_v3_16b_nvfp4_ffn_mxfp8_attn` |
| `torchtitan_recipes.models.deepseek_v3` | `deepseek_v3_671b` | none | `deepseek_v3_671b_nvfp4_ffn_mxfp8_attn` |
| `torchtitan_recipes.models.deepseek_v3` | `deepseek_v3_671b_dist_moe_bf16` | `deepseek_v3_671b_dist_moe_mxfp8` | none |

What each one quantizes:

- **Llama 3 MXFP8**: every Linear, including the output head.
- **Llama 3 NVFP4**: the debug recipe converts the decoder layers and leaves embeddings and the output head in bf16. The 8B recipe also keeps the last 15% of layers in bf16, which is what TorchTitan recommends.
- **DeepSeek-V3 MXFP8**: the dense Linears (attention, shared experts, dense FFN) plus the MoE grouped experts. The router gate and the output head stay in bf16.
- **DeepSeek-V3 `nvfp4_ffn_mxfp8_attn`**: NVFP4 on the FFN and the routed experts, MXFP8 on `attention.wq` and `attention.wo`. This is a mix of formats, not pure FP4.

Any other pair raises `ValueError` that lists these recipes. For example, `torchtitan_recipes.models.llama3`
has the MXFP8 policy helper `llama3_mxfp8_linear_transform()` but no MXFP8 recipe function.

## A recipe of your own

Options such as which layers to leave in bf16, or whether MoE experts are quantized, are fields of the
transforms, so they live in a recipe. Write one in Python, then point `module`/`config` at it with
`low_precision: none` (it is not in the table):

```python
from torchtitan.config.transform import apply_transforms, MXFP8LinearTransform, MXFP8GroupedLinearTransform
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel

def my_moe_mxfp8():
    config = deepseek_v3_debugmodel()
    return apply_transforms(config, [
        MXFP8LinearTransform(fqns=["layers"]),            # include-list: "layers" leaves the output head in bf16
        MXFP8GroupedLinearTransform(pad_multiple=128),    # MoE experts; 128 is needed on SM100
    ])
```

Things TorchTitan checks: `fqns` is an *include* list of name substrings, and an empty list converts every
Linear. NVFP4 needs every converted GEMM dimension to be divisible by 128, MXFP8 needs 32. MXFP8 grouped
experts need expert parallelism.

## Status

The recipe selection, the command line and the SM100 check are unit-tested on a Mac without a GPU
(`claude_tests/unit/test_titan_low_precision*.py`). The runs themselves have not been tried: they
need Blackwell GPUs and nightly PyTorch/TorchAO.
