"""The real thing: Transformer Engine FP8 on a GPU with compute capability >= 8.9."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch
from torch import nn


def _fp8_gpu_available() -> bool:
    if not torch.cuda.is_available() or importlib.util.find_spec("transformer_engine") is None:
        return False
    return torch.cuda.get_device_capability() >= (8, 9)


pytestmark = pytest.mark.skipif(
    not _fp8_gpu_available(), reason="needs Transformer Engine and a CUDA GPU with sm >= 8.9"
)


def _precision(recipe):
    from hale_llm.config.sections.low_precision import LowPrecisionConfig
    from hale_llm.training.low_precision import Fp8Precision

    return Fp8Precision.from_config(LowPrecisionConfig(recipe=recipe), "cuda")


@pytest.mark.parametrize("recipe", ["delayed", "current"])
@pytest.mark.parametrize("rows", [0, 1, 13, 64])
def test_fp8_linear_matches_bf16_closely_for_any_row_count(recipe, rows):
    torch.manual_seed(0)
    reference = nn.Linear(64, 128).cuda()
    root = nn.Sequential(nn.Linear(64, 128).cuda())
    root[0].load_state_dict(reference.state_dict())
    precision = _precision(recipe)
    precision.prepare_model(root)
    x = torch.randn(rows, 64, device="cuda")
    with precision.autocast():
        got = root(x)
    got.float().sum().backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference(x)
    assert got.shape == expected.shape == (rows, 128)
    if rows:
        torch.testing.assert_close(
            got.float(), expected.float(), atol=0.15, rtol=0.1
        )  # FP8: ~2 significant digits
    assert root[0].weight.grad is not None and root[0].weight.grad.shape == (128, 64)


def test_looped_variant_trains_a_step_in_fp8_and_saves_plain_weights(tiny_tokenizer):
    import hale_llm.models  # noqa: F401
    from hale_llm.config.schema import load_config
    from hale_llm.dataloader.collate import get_collate
    from hale_llm.registry import get_loss, get_variant
    from hale_llm.runtime import move_batch_to_device

    cfg = load_config("configs/autoregressive_moe_looped/nano_fp8.yaml")
    cfg.set_context_window(64)
    model = get_variant(cfg.variant)(vocab_size=256, cfg=cfg).cuda()
    precision = _precision(cfg.train.lean.low_precision.recipe)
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
