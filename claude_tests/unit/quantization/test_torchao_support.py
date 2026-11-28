"""check_supported and option handling of the torchao recipes (no GPU needed)."""

import pytest
import torch

from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.quantization import LowPrecisionUnavailableError, build_low_precision
from hale_llm.quantization.torchao import (
    TorchaoFloat8,
    TorchaoMXFP8,
    TorchaoNVFP4,
    torchao_requirements,
)

RECIPES = [TorchaoFloat8, TorchaoMXFP8, TorchaoNVFP4]


@pytest.fixture
def torchao_missing(monkeypatch):
    """Make every torchao import fail, as on a machine without the lowp extra."""

    def fail(path):
        raise ModuleNotFoundError(f"No module named {path.split('.')[0]!r}")

    monkeypatch.setattr(torchao_requirements.importlib, "import_module", fail)


@pytest.fixture
def torchao_present(monkeypatch):
    """Pretend torchao imports, so the GPU checks run even where it is not installed."""
    monkeypatch.setattr(torchao_requirements.importlib, "import_module", lambda path: object())


@pytest.mark.parametrize("cls", RECIPES)
def test_missing_torchao_gives_an_install_hint(cls, torchao_missing):
    with pytest.raises(LowPrecisionUnavailableError, match="uv sync --extra lowp"):
        cls().check_supported("cuda")


@pytest.mark.parametrize("cls", RECIPES)
def test_convert_without_torchao_also_raises_the_clear_error(cls, torchao_missing):
    with pytest.raises(LowPrecisionUnavailableError, match="torchao"):
        cls().convert(torch.nn.Sequential(torch.nn.Linear(128, 128)))


@pytest.mark.parametrize("cls", RECIPES)
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cpu_and_mps_are_rejected(cls, device, torchao_present):
    with pytest.raises(LowPrecisionUnavailableError, match="NVIDIA GPU"):
        cls().check_supported(device)


@pytest.mark.parametrize("cls", RECIPES)
def test_cuda_device_without_cuda_is_rejected(cls, torchao_present, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(LowPrecisionUnavailableError, match="CUDA is not available"):
        cls().check_supported("cuda")


@pytest.mark.parametrize(
    ("cls", "capability", "ok"),
    [
        (TorchaoFloat8, (8, 0), False),  # A100: no FP8 tensor cores
        (TorchaoFloat8, (8, 9), True),  # L40S / RTX 4090
        (TorchaoFloat8, (9, 0), True),  # H100
        (TorchaoMXFP8, (9, 0), False),  # H100: no MX tensor cores
        (TorchaoMXFP8, (10, 0), True),  # B200
        (TorchaoNVFP4, (9, 0), False),
        (TorchaoNVFP4, (10, 0), True),
    ],
)
def test_compute_capability_threshold(cls, capability, ok, torchao_present, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "FakeGPU")
    if ok:
        cls().check_supported("cuda:0")
    else:
        with pytest.raises(LowPrecisionUnavailableError, match=f"{capability[0]}.{capability[1]}"):
            cls().check_supported("cuda:0")


@pytest.mark.parametrize("cls", [TorchaoFloat8, TorchaoMXFP8])
def test_emulate_skips_the_gpu_check(cls, torchao_present):
    cls(emulate=True).check_supported("cpu")


def test_fp8_rejects_an_unknown_scaling_recipe():
    with pytest.raises(ValueError, match="tensorwise"):
        TorchaoFloat8(recipe="blockwise")


def test_unknown_options_are_rejected_by_build_low_precision():
    with pytest.raises(TypeError):
        build_low_precision(
            LowPrecisionConfig(recipe="torchao_nvfp4", options={"emulate": True}), "cpu"
        )


def test_build_low_precision_passes_skip_modules_and_options(torchao_present):
    settings = LowPrecisionConfig(
        recipe="torchao_fp8",
        skip_modules=["lm_head", "router"],
        options={"recipe": "rowwise", "emulate": True},
    )
    converter = build_low_precision(settings, "cpu")
    assert isinstance(converter, TorchaoFloat8)
    assert converter.recipe == "rowwise" and converter.skip_modules == ["lm_head", "router"]
