"""train.titan.low_precision picks TorchTitan's MXFP8/NVFP4 recipe; pure, no GPU needed."""

from __future__ import annotations

import pytest
from loguru import logger
from pydantic import ValidationError

from hale_llm.config.schema import load_config
from hale_llm.config.sections.titan import TitanConfig
from hale_llm.training.backends.titan_command_builder import TorchTitanCommandBuilder
from hale_llm.training.backends.titan_low_precision_recipes import TorchTitanLowPrecisionRecipes

_LLAMA_DEBUG = "torchtitan_recipes.tests.models.llama3"
_DSV3_DEBUG = "torchtitan_recipes.tests.models.deepseek_v3"


def _config_arg(command: list[str]) -> str:
    """The value after ``--config`` in a built command."""
    return command[command.index("--config") + 1]


@pytest.fixture
def log_lines():
    """Capture loguru messages (the project logs with loguru, not stdlib logging)."""
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(f'{m.record["level"].name} {m.record["message"]}'))
    yield lines
    logger.remove(sink)


# --- config validation -------------------------------------------------------------


def test_default_is_none_and_keeps_the_recipe():
    settings = TitanConfig()
    assert settings.low_precision == "none"
    assert TorchTitanLowPrecisionRecipes().resolve(settings) == settings.config


@pytest.mark.parametrize("bad", ["fp8", "FP4", "mxfp4", ""])
def test_unknown_modes_are_rejected_by_the_schema(bad):
    with pytest.raises(ValidationError):
        TitanConfig(low_precision=bad)


@pytest.mark.parametrize(("name", "mode"), [("titan_mxfp8", "mxfp8"), ("titan_nvfp4", "nvfp4")])
def test_example_configs_inherit_the_torchtitan_example(name, mode):
    cfg = load_config(f"configs/low_precision/{name}.yaml")
    assert cfg.train.trainer == "torchtitan"
    assert cfg.train.titan.low_precision == mode
    assert (cfg.train.titan.module, cfg.train.titan.config) == (_LLAMA_DEBUG, "llama3_debugmodel")


# --- recipe resolution -------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "config", "mode", "expected"),
    [
        (_LLAMA_DEBUG, "llama3_debugmodel", "mxfp8", "llama3_debugmodel_mxfp8"),
        (_LLAMA_DEBUG, "llama3_debugmodel", "nvfp4", "llama3_debugmodel_nvfp4"),
        (_LLAMA_DEBUG, "llama3_8b", "mxfp8", "llama3_8b_mxfp8"),
        (_LLAMA_DEBUG, "llama3_8b", "nvfp4", "llama3_8b_first_85_pct_layers_nvfp4"),
        (_DSV3_DEBUG, "deepseek_v3_debugmodel", "mxfp8", "deepseek_v3_debugmodel_mxfp8"),
        (
            _DSV3_DEBUG, "deepseek_v3_debugmodel", "nvfp4",
            "deepseek_v3_debugmodel_nvfp4_ffn_mxfp8_attn",
        ),
    ],
)
def test_bf16_recipe_is_swapped_for_its_low_precision_sibling(module, config, mode, expected):
    settings = TitanConfig(module=module, config=config, low_precision=mode)
    assert TorchTitanLowPrecisionRecipes().resolve(settings) == expected


def test_naming_the_low_precision_recipe_directly_is_kept():
    settings = TitanConfig(module=_LLAMA_DEBUG, config="llama3_8b_mxfp8", low_precision="mxfp8")
    assert TorchTitanLowPrecisionRecipes().resolve(settings) == "llama3_8b_mxfp8"


def test_a_recipe_of_the_other_mode_is_an_error():
    settings = TitanConfig(module=_LLAMA_DEBUG, config="llama3_8b_mxfp8", low_precision="nvfp4")
    with pytest.raises(ValueError, match="is a mxfp8 recipe"):
        TorchTitanLowPrecisionRecipes().resolve(settings)


def test_recipe_without_a_low_precision_sibling_is_an_error_listing_the_options():
    # torchtitan_recipes.models.llama3 has no MXFP8 recipe function, only the transform helper.
    settings = TitanConfig(
        module="torchtitan_recipes.models.llama3", config="llama3_8b", low_precision="mxfp8"
    )
    with pytest.raises(ValueError, match="No TorchTitan mxfp8 recipe") as error:
        TorchTitanLowPrecisionRecipes().resolve(settings)
    assert f"{_LLAMA_DEBUG}:llama3_8b_mxfp8" in str(error.value)


def test_mode_missing_for_a_known_recipe_is_an_error():
    # deepseek_v3_16b has an NVFP4 recipe but no plain MXFP8 one in the vendored TorchTitan.
    settings = TitanConfig(module=_DSV3_DEBUG, config="deepseek_v3_16b", low_precision="mxfp8")
    with pytest.raises(ValueError, match="No TorchTitan mxfp8 recipe"):
        TorchTitanLowPrecisionRecipes().resolve(settings)


def test_choice_is_logged_and_nvfp4_warns_it_is_experimental(log_lines):
    TorchTitanLowPrecisionRecipes().resolve(TitanConfig(low_precision="mxfp8"))
    assert any(
        line.startswith("INFO") and "mxfp8" in line and "SM100" in line for line in log_lines
    )
    assert not any(line.startswith("WARNING") for line in log_lines)

    TorchTitanLowPrecisionRecipes().resolve(TitanConfig(low_precision="nvfp4"))
    assert any(line.startswith("WARNING") and "experimental" in line for line in log_lines)


# --- command builder ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("none", "llama3_debugmodel"),
        ("mxfp8", "llama3_debugmodel_mxfp8"),
        ("nvfp4", "llama3_debugmodel_nvfp4"),
    ],
)
def test_command_passes_the_resolved_recipe_as_config(mode, expected):
    command = TorchTitanCommandBuilder(TitanConfig(low_precision=mode), num_gpus=2).build()
    assert _config_arg(command) == expected
    assert command[command.index("--module") + 1] == _LLAMA_DEBUG
    assert "--nproc_per_node=2" in command


def test_low_precision_adds_no_override_flags_and_keeps_user_overrides():
    settings = TitanConfig(
        low_precision="mxfp8",
        overrides=["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"],
        extra_args=["--print-config"],
    )
    command = TorchTitanCommandBuilder(settings, num_gpus=1).build()
    assert command.count("--override") == 1
    assert command[-3:] == [
        "--override", "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu", "--print-config"
    ]


def test_command_builder_raises_for_an_unsupported_combination():
    settings = TitanConfig(
        module="torchtitan_recipes.models.llama3", config="llama3_70b", low_precision="nvfp4"
    )
    with pytest.raises(ValueError, match="No TorchTitan nvfp4 recipe"):
        TorchTitanCommandBuilder(settings, num_gpus=1).build()
