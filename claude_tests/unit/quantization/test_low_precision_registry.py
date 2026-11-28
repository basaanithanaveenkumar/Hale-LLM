"""The shared FP8 / FP4 converter registry and its default ``none`` recipe."""

import pytest
import torch
from torch import nn

from hale_llm.config.sections.lean import LeanConfig
from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.quantization import (
    LOW_PRECISION_REGISTRY,
    LowPrecisionConverter,
    NoLowPrecision,
    build_low_precision,
)


def test_default_config_is_none_and_skips_the_head():
    settings = LeanConfig().low_precision
    assert settings.recipe == "none"
    assert settings.skip_modules == ["lm_head"]


def test_none_recipe_leaves_the_model_untouched():
    model = nn.Sequential(nn.Linear(4, 4))
    keys = set(model.state_dict())
    converter = build_low_precision(LowPrecisionConfig(), "cpu")
    assert isinstance(converter, NoLowPrecision)
    assert converter.convert(model) is model
    assert set(model.state_dict()) == keys
    with converter.forward_context():
        model(torch.randn(2, 4))


def test_unknown_recipe_lists_the_registered_names():
    with pytest.raises(KeyError, match="none"):
        build_low_precision(LowPrecisionConfig(recipe="no_such_recipe"), "cpu")


def test_every_registered_recipe_is_a_converter():
    for name, cls in LOW_PRECISION_REGISTRY.items.items():
        assert issubclass(cls, LowPrecisionConverter)
        assert cls.name == name


def test_unknown_yaml_key_is_rejected():
    with pytest.raises(ValueError):
        LowPrecisionConfig(recipee="none")
