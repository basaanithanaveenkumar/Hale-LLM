"""configs/low_precision/torchao_*.yaml load, pick their recipe."""

import pytest
from torch import nn

import hale_llm.models  # noqa: F401  (register the variants)
from hale_llm.config.load import load_config
from hale_llm.quantization import LOW_PRECISION_REGISTRY
from hale_llm.quantization.torchao.linear_selector import LinearSelector
from hale_llm.registry import get_variant

# recipe name -> the kernel's divisibility rule
RECIPES = {"torchao_fp8": 16, "torchao_mxfp8": 32, "torchao_nvfp4": 128}


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_config_selects_the_recipe_on_the_looped_moe_model(recipe):
    cfg = load_config(f"configs/low_precision/{recipe}.yaml")
    assert cfg.variant == "autoregressive_moe_looped"
    assert cfg.device == "cuda"
    assert cfg.train.lean.precision == "bf16"
    assert cfg.train.lean.low_precision.recipe == recipe
    assert cfg.train.lean.low_precision.skip_modules == ["lm_head"]
    assert recipe in cfg.experiment.name
    assert recipe in LOW_PRECISION_REGISTRY.items


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_config_widths_let_the_recipe_convert_the_experts(recipe):
    """Every expert matrix must qualify, otherwise the run would quietly train in bf16."""
    cfg = load_config(f"configs/low_precision/{recipe}.yaml")
    model = get_variant(cfg.variant)(vocab_size=64, cfg=cfg)
    eligible = LinearSelector(["lm_head"], RECIPES[recipe], recipe).select(model)
    names = {
        name
        for name, mod in model.named_modules()
        if id(mod) in eligible and isinstance(mod, nn.Linear)
    }
    experts = {name for name, _ in model.named_modules() if name.endswith((".w1", ".w2", ".w3"))}
    assert experts and experts <= names
