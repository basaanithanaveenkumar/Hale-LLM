# FP8 and FP4 training

Large matrix multiplies can run in 8-bit (FP8) or 4-bit (FP4) floating point. That is
faster and uses less memory than bf16. The weights you save stay in high precision, so a
checkpoint trained this way loads into the normal model for `hale-llm-chat`.

There are three ways to turn it on, one per backend:

| Backend | Where | Recipes | Guide |
|---|---|---|---|
| torchao (TorchTitan's recipes) | lean trainer | `torchao_fp8`, `torchao_mxfp8`, `torchao_nvfp4` | [low_precision_torchao.md](low_precision_torchao.md) |
| NVIDIA Transformer Engine | lean trainer | `te_fp8`, `te_mxfp8`, `te_nvfp4` | [low_precision_te.md](low_precision_te.md) |
| TorchTitan itself | `train.trainer: torchtitan` | `mxfp8`, `nvfp4` | [low_precision_titan.md](low_precision_titan.md) |

Hardware: plain FP8 needs an Ada or Hopper GPU (compute capability 8.9+, e.g. L4, 4090,
H100). MXFP8 and NVFP4 need Blackwell (10.0+, e.g. B200). On a Mac or CPU the recipes
stop before training with a `LowPrecisionUnavailableError` that says why.

Install: torchao recipes need `uv sync --extra lowp`; Transformer Engine is installed on
Linux by default; the TorchTitan route uses the vendored `ext_pkgs/torchtitan`.

## Lean trainer

```yaml
train:
  lean:
    precision: bf16              # everything that is not a converted linear runs in bf16
    low_precision:
      recipe: torchao_mxfp8      # none (default) | any registered recipe
      skip_modules: [lm_head]    # module-name substrings kept in high precision
      options: {}                # recipe-specific settings
```

Ready-made configs for the looped MoE model are in `configs/low_precision/`.

```mermaid
flowchart LR
    Y[train.lean.low_precision] --> R[LOW_PRECISION_REGISTRY]
    R --> C[LowPrecisionConverter]
    C -->|check_supported| D{GPU and library OK?}
    D -->|no| E[LowPrecisionUnavailableError]
    D -->|yes| V["convert(model): nn.Linear -> FP8/FP4 linear"]
    V --> T["training loop: forward inside forward_context()"]
```

Every recipe is a `LowPrecisionConverter` (`src/hale_llm/quantization/`) registered with
`@register_low_precision(name)`. To add one, write a converter class and import it in its
backend's subpackage `__init__.py`.
