"""NVFP4 (``train.lean.precision: fp4``): the recipe, its hardware / TE checks, the fp4-fp8
family rule, and the FP4 configs."""

from __future__ import annotations

import types
from fnmatch import fnmatchcase

import pytest
import torch
from fake_transformer_engine import (
    FakeBackend,
    FakeFormat,
    FakeNVFP4BlockScaling,
    fake_recipe_module,
)
from torch import nn

import hale_llm.models  # noqa: F401  (registers the variants)
from hale_llm.config.schema import load_config
from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.registry import get_variant
from hale_llm.training.low_precision import (
    LOW_PRECISION_RECIPES,
    Fp8Precision,
    NVFP4BlockScalingRecipe,
    get_low_precision_recipe,
)
from hale_llm.training.mixed_precision import MixedPrecision

FP4_CONFIGS = [
    "configs/precision_study/fp4.yaml",
    "configs/autoregressive_moe_looped/nano_fp4.yaml",
    "configs/autoregressive_mtp/nano_fp4.yaml",
]


# ----- the recipe -----
def test_nvfp4_is_registered_as_an_fp4_recipe_with_the_fp4_shape_rules():
    recipe = get_low_precision_recipe("nvfp4")
    assert isinstance(recipe, NVFP4BlockScalingRecipe) and LOW_PRECISION_RECIPES.get("nvfp4")
    assert recipe.family == "fp4" and recipe.te_class_name == "NVFP4BlockScaling"
    assert (recipe.row_multiple, recipe.feature_multiple) == (128, 32)
    assert recipe.min_compute_capability == (10, 0) and recipe.allows_repeated_calls
    # The fp8 recipes keep their family.
    assert {get_low_precision_recipe(n).family for n in ("delayed", "current", "mxfp8")} == {"fp8"}


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (11, 0), None])
def test_datacentre_blackwell_builds_the_full_nvidia_recipe(cc):
    built = get_low_precision_recipe("nvfp4").build(fake_recipe_module(), LowPrecisionConfig(), cc)
    assert built == FakeNVFP4BlockScaling(
        disable_rht=False, disable_stochastic_rounding=False, disable_2d_quantization=False
    )


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_sm12x_turns_rht_and_stochastic_rounding_off_like_the_reference(cc):
    built = get_low_precision_recipe("nvfp4").build(fake_recipe_module(), LowPrecisionConfig(), cc)
    assert (built.disable_rht, built.disable_stochastic_rounding) == (True, True)
    assert built.disable_2d_quantization is False


def test_explicit_settings_override_the_automatic_choice_both_ways():
    recipe = get_low_precision_recipe("nvfp4")
    on_rtx = LowPrecisionConfig(disable_rht=False, disable_stochastic_rounding=False)
    built = recipe.build(fake_recipe_module(), on_rtx, (12, 0))
    assert (built.disable_rht, built.disable_stochastic_rounding) == (False, False)
    off_b200 = LowPrecisionConfig(
        disable_rht=True, disable_stochastic_rounding=True, disable_2d_quantization=True
    )
    built = recipe.build(fake_recipe_module(), off_b200, (10, 0))
    assert built == FakeNVFP4BlockScaling(True, True, True)


@pytest.mark.parametrize(
    "cc,ok", [((8, 9), False), ((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)]
)
def test_nvfp4_needs_compute_capability_10(cc, ok):
    recipe = get_low_precision_recipe("nvfp4")
    if ok:
        recipe.check_supported(fake_recipe_module(), cc)
    else:
        with pytest.raises(ValueError, match="compute capability >= 10.0"):
            recipe.check_supported(fake_recipe_module(), cc)


def test_a_te_release_before_2_8_is_reported():
    te_2_7 = types.SimpleNamespace(Format=FakeFormat)  # no NVFP4BlockScaling before TE 2.8
    with pytest.raises(ValueError, match="NVFP4BlockScaling.*upgrade transformer_engine"):
        get_low_precision_recipe("nvfp4").check_supported(te_2_7, (10, 0))


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_mxfp8_is_refused_on_sm12x_as_transformer_engine_does(cc):
    # Regression: TE's check_mxfp8_support rejects 12.0+, so the trainer must too (fail fast).
    with pytest.raises(ValueError, match="not on 12.0"):
        get_low_precision_recipe("mxfp8").check_supported(fake_recipe_module(), cc)
    get_low_precision_recipe("mxfp8").check_supported(fake_recipe_module(), (10, 0))


# ----- precision fp4 = Fp8Precision with an fp4 recipe -----
@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_fp4_defaults_to_nvfp4_and_passes_the_gpu_to_the_recipe(fake_cuda):
    backend = FakeBackend(compute_capability=(12, 0))
    precision = Fp8Precision.from_config(LowPrecisionConfig(), "cuda", backend, precision="fp4")
    assert precision.name == "fp4" and precision.recipe.name == "nvfp4"
    assert precision.dtype == torch.bfloat16 and not precision.scaler.is_enabled()
    assert precision.guard is None  # repeated calls are fine
    assert precision.te_recipe.disable_rht and precision.te_recipe.disable_stochastic_rounding


def test_fp8_keeps_delayed_as_its_default(fake_cuda):
    precision = Fp8Precision.from_config(LowPrecisionConfig(), "cuda", FakeBackend((9, 0)))
    assert precision.name == "fp8" and precision.recipe.name == "delayed"


@pytest.mark.parametrize(
    "precision,recipe,message",
    [
        ("fp4", "delayed", "'delayed' is an fp8 recipe.*precision: fp8.*\\['nvfp4'\\]"),
        ("fp4", "current", "'current' is an fp8 recipe"),
        ("fp8", "nvfp4", "'nvfp4' is an fp4 recipe.*precision: fp4.*'current', 'delayed'"),
    ],
)
def test_a_recipe_of_the_other_family_is_a_clear_error(fake_cuda, precision, recipe, message):
    with pytest.raises(ValueError, match=message):
        Fp8Precision.from_config(
            LowPrecisionConfig(recipe=recipe), "cuda", FakeBackend((10, 0)), precision=precision
        )


def test_fp4_on_hopper_is_a_clear_error(fake_cuda):
    with pytest.raises(ValueError, match="'nvfp4' needs CUDA compute capability >= 10.0.*9.0"):
        Fp8Precision.from_config(LowPrecisionConfig(), "cuda", FakeBackend((9, 0)), precision="fp4")


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_fp4_off_cuda_is_a_clear_error(device):
    with pytest.raises(ValueError, match="precision: fp4 needs a CUDA GPU"):
        Fp8Precision.from_config(LowPrecisionConfig(), device, FakeBackend(), precision="fp4")


def test_fp4_with_an_old_transformer_engine_is_a_clear_error(fake_cuda):
    old = types.SimpleNamespace(**{k: v for k, v in vars(fake_recipe_module()).items()})
    del old.NVFP4BlockScaling
    backend = FakeBackend((10, 0), recipe_module=old)
    with pytest.raises(ValueError, match="NVFP4BlockScaling"):
        Fp8Precision.from_config(LowPrecisionConfig(), "cuda", backend, precision="fp4")


def test_mixed_precision_refuses_fp4():
    # Without this, "fp4" would silently fall through to fp32.
    with pytest.raises(ValueError, match="Fp8Precision.from_config"):
        MixedPrecision.from_setting("fp4", "cpu")


def test_fp4_with_torchtitan_is_rejected():
    from hale_llm.config.sections.train import TrainConfig

    with pytest.raises(ValueError, match="fp4 is only supported by train.trainer: lean"):
        TrainConfig(trainer="torchtitan", lean={"precision": "fp4"})


def test_the_torchtitan_backend_rejects_fp4_set_from_the_command_line():
    from hale_llm.training.backends.titan_backend import TorchTitanBackend

    cfg = load_config("configs/precision_study/fp4.yaml")
    cfg.train.trainer = "torchtitan"  # what --trainer does: no re-validation
    with pytest.raises(ValueError, match="fp4 is only supported by the lean trainer"):
        TorchTitanBackend().validate(cfg)


# ----- configs -----
def test_fp4_configs_select_nvfp4_on_cuda_and_inherit():
    for path in FP4_CONFIGS:
        cfg = load_config(path)
        lean = cfg.train.lean
        assert (cfg.device, lean.precision, lean.low_precision.recipe) == ("cuda", "fp4", "nvfp4")
        assert {"*lm_head", "*router.*"} <= set(lean.low_precision.exclude)
    looped = load_config("configs/autoregressive_moe_looped/nano_fp4.yaml")
    assert looped.variant == "autoregressive_moe_looped" and looped.model.loop_mean_recurrence == 8
    mtp = load_config("configs/autoregressive_mtp/nano_fp4.yaml")
    assert mtp.variant == "autoregressive_moe_mtp" and mtp.model.mtp_depth == 1


@pytest.mark.parametrize("path", FP4_CONFIGS)
def test_fp4_config_dims_are_multiples_of_32(path):
    m = load_config(path).model
    head_size = m.d_model // m.n_heads
    assert m.d_model % 32 == 0 and m.d_ff % 32 == 0 and head_size % 32 == 0
    assert m.moe_hidden_dim is None or m.moe_hidden_dim % 32 == 0


@pytest.mark.parametrize("path", FP4_CONFIGS)
def test_every_fp4_exclude_pattern_names_real_linears(path):
    # A typo in a pattern would silently put the "kept in bf16" blocks into FP4.
    cfg = load_config(path)
    model = get_variant(cfg.variant)(vocab_size=64, cfg=cfg)
    linears = [name for name, module in model.named_modules() if type(module) is nn.Linear]
    for pattern in cfg.train.lean.low_precision.exclude:
        matched = [name for name in linears if fnmatchcase(name, pattern)]
        assert matched, f"{pattern!r} matches no linear in {path}"
