"""The torchao recipes on a tiny looped MoE model: what is converted, the state dict, and training.

FP8 and MXFP8 run for real on the CPU through torchao's emulation paths. torchao has no emulated
NVFP4 training kernel, so its forward is mocked here; the real-kernel tests need a GPU and skip.
"""

import math

import pytest
import torch
from torch import nn

import hale_llm.models  # noqa: F401  (register the variants)
from hale_llm.config.load import load_config
from hale_llm.nn.moe.expert import Expert
from hale_llm.registry import get_loss, get_variant

torchao = pytest.importorskip("torchao", reason="needs the lowp extra: uv sync --extra lowp")

from hale_llm.quantization.torchao import TorchaoFloat8, TorchaoMXFP8, TorchaoNVFP4  # noqa: E402

VOCAB, S = 64, 16


def _model(d_model=64, n_heads=2, hidden=64, seed=0):
    """autoregressive_moe_looped with widths that are multiples of 32."""
    cfg = load_config("configs/autoregressive_moe_looped/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = d_model, n_heads, 2 * d_model, 0.0, "moe"
    m.moe_hidden_dim, m.moe_router = hidden, "topk"
    m.n_layers, m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers = 3, 1, 1, 1
    m.loop_mean_recurrence, m.loop_mean_backprop, m.loop_sampling = 2, 1, "fixed"
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _batch(batch=2, seed=0):
    ids = torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "pad_token_id": None,
    }


def _plain_linears(model):
    return {name for name, mod in model.named_modules() if type(mod) is nn.Linear}


def _converted(model):
    return {
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and type(mod) is not nn.Linear
    }


CPU_RECIPES = [
    pytest.param(
        lambda: TorchaoFloat8(["lm_head"], recipe="tensorwise", emulate=True), id="fp8-tensorwise"
    ),
    pytest.param(
        lambda: TorchaoFloat8(["lm_head"], recipe="rowwise", emulate=True), id="fp8-rowwise"
    ),
    pytest.param(lambda: TorchaoMXFP8(["lm_head"], emulate=True), id="mxfp8-emulated"),
]


@pytest.mark.parametrize("make", CPU_RECIPES)
def test_converts_attention_and_experts_but_not_head_or_router(make):
    model = _model()
    make().convert(model)
    converted = _converted(model)
    # every expert matrix of the looped trunk (prelude, recurrent, coda) is converted
    for name, mod in model.named_modules():
        if isinstance(mod, Expert):
            for w in ("w1", "w2", "w3"):
                assert f"{name}.{w}" in converted
    assert any("recurrent" in n for n in converted) and any("query_proj" in n for n in converted)
    # the head is skipped by name, the routers (4 outputs) by shape
    remaining = _plain_linears(model)
    assert "backbone.lm_head" in remaining
    assert remaining and all("lm_head" in n or "router" in n for n in remaining)


@pytest.mark.parametrize("make", CPU_RECIPES)
def test_state_dict_keys_and_master_weights_are_unchanged(make):
    model = _model()
    keys = list(model.state_dict())
    params = [(id(p), p.dtype) for p in model.parameters()]
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    make().convert(model)
    assert list(model.state_dict()) == keys
    assert [(id(p), p.dtype) for p in model.parameters()] == params  # same fp32 parameters
    # and a converted checkpoint loads into a plain model
    plain = _model(seed=1)
    plain.load_state_dict(model.state_dict())
    for key, value in plain.state_dict().items():
        torch.testing.assert_close(value, reference[key])


@pytest.mark.parametrize("make", CPU_RECIPES)
def test_forward_backward_under_bf16_autocast(make):
    model = _model()
    make().convert(model)
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = get_loss("autoregressive_moe_looped")(model, _batch())
    loss.backward()
    assert math.isfinite(loss.item())
    expert = next(m for m in model.modules() if isinstance(m, Expert))
    assert expert.w1.weight.grad is not None and torch.isfinite(expert.w1.weight.grad).all()
    assert expert.w1.weight.dtype == torch.float32


@pytest.mark.parametrize("make", CPU_RECIPES)
def test_a_few_optimizer_steps_lower_the_loss(make):
    model = _model()
    make().convert(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch, losses = _batch(), []
    for _ in range(8):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = get_loss("autoregressive_moe_looped")(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_mxfp8_skips_linears_not_divisible_by_32():
    model = _model(d_model=64, n_heads=4, hidden=48)  # heads of 16, experts of 48
    TorchaoMXFP8(["lm_head"], emulate=True).convert(model)
    assert not any("query_proj" in n or ".w1" in n for n in _converted(model))
    assert any("attn.proj" in n or n.endswith(".proj") for n in _converted(model))


def test_mxfp8_linear_handles_any_token_count_and_matches_bf16_closely():
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

    from hale_llm.quantization.torchao.padded_mxfp8_linear import PaddedMXFP8Linear

    torch.manual_seed(0)
    linear = nn.Linear(64, 32)
    mx = PaddedMXFP8Linear.from_linear(linear, KernelPreference.EMULATED)
    x = torch.randn(3, 13, 64, requires_grad=True)  # 39 rows: not a multiple of 32
    out = mx(x)
    out.sum().backward()
    assert out.shape == (3, 13, 32) and x.grad.shape == x.shape
    rel = (out - linear(x)).norm() / linear(x).norm()
    assert float(rel) < 0.1


def test_nvfp4_converts_only_multiples_of_128_and_keeps_the_state_dict():
    model = _model(d_model=128, n_heads=1, hidden=128)
    keys = list(model.state_dict())
    TorchaoNVFP4(["lm_head"]).convert(model)
    converted = _converted(model)
    assert converted and all("router" not in n and "lm_head" not in n for n in converted)
    assert list(model.state_dict()) == keys  # torchao's seed / sign-vector buffers are not saved


def test_nvfp4_pads_rows_to_128(monkeypatch):
    """torchao's NVFP4 kernel needs M % 128 == 0, SM100 only: mock it."""
    from torchao.prototype.moe_training.nvfp4_training import nvfp4_training

    from hale_llm.quantization.torchao.padded_nvfp4_linear import PaddedNVFP4Linear

    seen = []

    def fake_forward(self, x_2d):
        seen.append(tuple(x_2d.shape))
        return nn.functional.linear(x_2d, self.weight, self.bias)

    monkeypatch.setattr(nvfp4_training.NVFP4Linear, "forward", fake_forward)
    linear = nn.Linear(128, 256)
    module = PaddedNVFP4Linear.wrap(linear)
    x = torch.randn(2, 37, 128)
    out = module(x)
    assert seen == [(128, 128)]
    torch.testing.assert_close(out, linear(x))


# ----------------------------------------------------------------------------- real GPU kernels
def _capability():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)


GPU_RECIPES = [
    pytest.param(
        lambda: TorchaoFloat8(["lm_head"], recipe="tensorwise"), (8, 9), id="fp8-tensorwise"
    ),
    pytest.param(lambda: TorchaoFloat8(["lm_head"], recipe="rowwise"), (8, 9), id="fp8-rowwise"),
    pytest.param(lambda: TorchaoMXFP8(["lm_head"]), (10, 0), id="mxfp8"),
    pytest.param(lambda: TorchaoNVFP4(["lm_head"]), (10, 0), id="nvfp4"),
]


@pytest.mark.parametrize(("make", "needs"), GPU_RECIPES)
def test_real_kernels_train_on_a_capable_gpu(make, needs):
    if _capability() < needs:
        pytest.skip(f"needs a CUDA GPU with compute capability {needs[0]}.{needs[1]}+")
    converter = make()
    converter.check_supported("cuda")
    model = converter.convert(_model(d_model=128, n_heads=1, hidden=128).cuda())
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in _batch(batch=8).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = get_loss("autoregressive_moe_looped")(model, batch)
    loss.backward()
    assert math.isfinite(loss.item()) and _converted(model)
