"""The low-precision recipe registry: names, the TE objects they build, the hardware checks."""

from __future__ import annotations

import types

import pytest
from fake_transformer_engine import FakeFormat, fake_recipe_module

from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.training.low_precision import (
    LOW_PRECISION_RECIPES,
    LowPrecisionRecipe,
    get_low_precision_recipe,
    register_low_precision_recipe,
)


def test_the_fp8_recipes_are_registered():
    assert {"delayed", "current", "mxfp8"} <= set(LOW_PRECISION_RECIPES)


def test_unknown_recipe_lists_the_registered_names():
    with pytest.raises(KeyError, match="delayed"):
        get_low_precision_recipe("int3")


def test_delayed_builds_te_delayed_scaling_with_the_config_values():
    settings = LowPrecisionConfig(
        recipe="delayed", amax_history_len=16, amax_compute_algo="most_recent"
    )
    built = get_low_precision_recipe("delayed").build(fake_recipe_module(), settings)
    assert type(built).__name__ == "FakeDelayedScaling"
    assert (built.fp8_format, built.amax_history_len, built.amax_compute_algo) == (
        FakeFormat.HYBRID,
        16,
        "most_recent",
    )


def test_current_and_mxfp8_build_their_te_classes():
    module, settings = fake_recipe_module(), LowPrecisionConfig()
    assert (
        get_low_precision_recipe("current").build(module, settings).fp8_format is FakeFormat.HYBRID
    )
    assert get_low_precision_recipe("mxfp8").build(module, settings).fp8_format is FakeFormat.E4M3


def test_shape_rules_and_repeated_call_policy():
    delayed, current, mxfp8 = (get_low_precision_recipe(n) for n in ("delayed", "current", "mxfp8"))
    assert (delayed.row_multiple, delayed.feature_multiple, delayed.allows_repeated_calls) == (
        16,
        16,
        False,
    )
    assert (current.row_multiple, current.feature_multiple, current.allows_repeated_calls) == (
        16,
        16,
        True,
    )
    assert (mxfp8.row_multiple, mxfp8.feature_multiple, mxfp8.min_compute_capability) == (
        32,
        32,
        (10, 0),
    )


@pytest.mark.parametrize(
    "name,cc,ok",
    [
        ("delayed", (8, 9), True),
        ("delayed", (8, 6), False),
        ("current", (9, 0), True),
        ("mxfp8", (9, 0), False),
        ("mxfp8", (10, 0), True),
    ],
)
def test_compute_capability_check(name, cc, ok):
    recipe = get_low_precision_recipe(name)
    if ok:
        recipe.check_supported(fake_recipe_module(), cc)
    else:
        with pytest.raises(ValueError, match="compute capability"):
            recipe.check_supported(fake_recipe_module(), cc)


def test_a_te_release_without_the_recipe_class_is_reported():
    old_te = types.SimpleNamespace(Format=FakeFormat)  # no MXFP8BlockScaling
    with pytest.raises(ValueError, match="MXFP8BlockScaling"):
        get_low_precision_recipe("mxfp8").check_supported(old_te, (10, 0))


def test_a_new_format_plugs_in_without_touching_the_trainer():
    # What the FP4 work does: one subclass, one decorator.
    @register_low_precision_recipe("test_fp4")
    class TestFp4(LowPrecisionRecipe):
        te_class_name = "Float8CurrentScaling"
        min_compute_capability = (10, 0)

        def build(self, recipe_module, settings):
            return "built"

    try:
        recipe = get_low_precision_recipe("test_fp4")
        assert recipe.name == "test_fp4" and recipe.build(None, None) == "built"
        with pytest.raises(ValueError, match="already registered"):
            register_low_precision_recipe("test_fp4")(TestFp4)
    finally:
        LOW_PRECISION_RECIPES.items.pop("test_fp4")
