"""NVFP4 on the real Transformer Engine kernels. Skipped unless TE (with ``NVFP4BlockScaling``) and
a CUDA GPU of compute capability >= 10.0 (Blackwell) are present."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch
from torch import nn


def _nvfp4_gpu_available() -> bool:
    if not torch.cuda.is_available() or importlib.util.find_spec("transformer_engine") is None:
        return False
    if torch.cuda.get_device_capability() < (10, 0):
        return False
    from transformer_engine.common import recipe

    return hasattr(recipe, "NVFP4BlockScaling")


pytestmark = pytest.mark.skipif(
    not _nvfp4_gpu_available(),
    reason="needs Transformer Engine >= 2.8 and a CUDA GPU with compute capability >= 10.0",
)


def _precision():
    from hale_llm.config.sections.low_precision import LowPrecisionConfig
    from hale_llm.training.low_precision import Fp8Precision

    return Fp8Precision.from_config(LowPrecisionConfig(), "cuda", precision="fp4")


@pytest.mark.parametrize("rows", [0, 1, 13, 128, 300])
def test_nvfp4_linear_tracks_bf16_for_any_row_count(rows):
    torch.manual_seed(0)
    reference = nn.Linear(128, 256).cuda()
    root = nn.Sequential(nn.Linear(128, 256).cuda())
    root[0].load_state_dict(reference.state_dict())
    precision = _precision()
    precision.prepare_model(root)
    x = torch.randn(rows, 128, device="cuda")
    with precision.autocast():
        got = root(x)
    got.float().sum().backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference(x)
    assert got.shape == expected.shape == (rows, 256)
    if rows:
        # FP4 has one mantissa bit: compare the relative error of the whole output, not elements.
        error = (got.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.2
    assert root[0].weight.grad is not None and root[0].weight.grad.shape == (256, 128)


def test_looped_variant_trains_a_step_in_nvfp4_and_saves_plain_weights(tiny_tokenizer):
    import hale_llm.models  # noqa: F401
    from hale_llm.config.schema import load_config
    from hale_llm.dataloader.collate import get_collate
    from hale_llm.registry import get_loss, get_variant
    from hale_llm.runtime import move_batch_to_device

    cfg = load_config("configs/autoregressive_moe_looped/nano_fp4.yaml")
    cfg.set_context_window(64)
    model = get_variant(cfg.variant)(vocab_size=256, cfg=cfg).cuda()
    precision = _precision()
    model = precision.prepare_model(model)
    windows = torch.randint(0, 256, (3, 64))
    batch = move_batch_to_device(
        get_collate(cfg.variant)(windows, tokenizer=tiny_tokenizer), "cuda"
    )
    with precision.autocast():
        loss = get_loss(cfg.variant)(model, batch)
    loss.backward()
    assert math.isfinite(loss.item())
    plain = get_variant(cfg.variant)(vocab_size=256, cfg=cfg)
    plain.load_state_dict({k: v.cpu() for k, v in precision.model_state_dict(model).items()})
