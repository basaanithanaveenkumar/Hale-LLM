"""TorchTitanBackend refuses MXFP8/NVFP4 on GPUs older than Blackwell (SM100); no GPU needed."""

from __future__ import annotations

import pytest

from hale_llm.config.schema import load_config
from hale_llm.training.backends import TorchTitanUnavailableError, titan_backend


@pytest.fixture
def fake_titan_machine(monkeypatch, tmp_path):
    """Pretend CUDA, torchtitan and the recipe directory exist, so only the SM check remains."""
    (tmp_path / "torchtitan_recipes").mkdir()
    monkeypatch.setattr(titan_backend.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(titan_backend.importlib.util, "find_spec", lambda name: object())
    return tmp_path


def _cfg(name: str, repo_dir):
    cfg = load_config(f"configs/low_precision/{name}.yaml")
    cfg.train.titan.repo_dir = str(repo_dir)
    return cfg


@pytest.mark.parametrize("name", ["titan_mxfp8", "titan_nvfp4"])
def test_hopper_gpu_is_rejected_for_low_precision(fake_titan_machine, monkeypatch, name):
    monkeypatch.setattr(titan_backend.torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(TorchTitanUnavailableError, match="Blackwell"):
        titan_backend.TorchTitanBackend().validate(_cfg(name, fake_titan_machine))


@pytest.mark.parametrize("name", ["titan_mxfp8", "titan_nvfp4"])
def test_blackwell_gpu_passes_validation(fake_titan_machine, monkeypatch, name):
    monkeypatch.setattr(titan_backend.torch.cuda, "get_device_capability", lambda: (10, 0))
    titan_backend.TorchTitanBackend().validate(_cfg(name, fake_titan_machine))


def test_bf16_run_does_not_check_the_gpu_generation(fake_titan_machine, monkeypatch):
    def fail():
        raise AssertionError("capability must not be queried when low_precision is none")

    monkeypatch.setattr(titan_backend.torch.cuda, "get_device_capability", fail)
    cfg = load_config("configs/examples/torchtitan.yaml")
    cfg.train.titan.repo_dir = str(fake_titan_machine)
    titan_backend.TorchTitanBackend().validate(cfg)
