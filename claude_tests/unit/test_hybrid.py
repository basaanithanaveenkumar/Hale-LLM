"""The hybrid variant: layer plan, fusions, looped branch, parallel layers, loss and configs."""

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.config.sections.hybrid import HybridConfig
from hale_llm.nn.blocks import TransformerBlock
from hale_llm.nn.hybrid import FUSIONS, LayerPlan, ParallelLayer, build_fusion
from hale_llm.optim.parameter_groups import is_hidden_matrix
from hale_llm.registry import get_loss, get_variant

VOCAB, S, D = 40, 12, 32
VARIANT = "autoregressive_hybrid"
CONFIGS = ("nano", "fusion_sum", "fusion_concat", "deep_loops", "dense_parallel", "moe_loop")


def _cfg(**hybrid):
    cfg = load_config("configs/autoregressive_hybrid/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.n_layers = D, 4, 64, 0.0, 8
    settings = {"moe_hidden_dim": 48, "moe_router": "topk", "loop_d_ff": 48, "loop_sampling": "fixed",
                "loop_mean_recurrence": 3, "loop_mean_backprop": 2}
    m.hybrid = HybridConfig(**{**m.hybrid.model_dump(), **settings, **hybrid})
    return cfg


def _model(seed=0, **hybrid):
    cfg = _cfg(**hybrid)
    torch.manual_seed(seed)
    return get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0):
    return torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


# ----------------------------------------------------------------------------- the layer plan
@pytest.mark.parametrize("n_layers,settings,expected", [
    (8, {}, "SSPSPSSS"),
    (12, {}, "SSSSPSPSPSSS"),
    (8, {"parity": "even"}, "SSSPSPSS"),
    (8, {"parity": "all"}, "SSPPPPSS"),
    (8, {"edge_layers": 0}, "PSPSPSPS"),
    (6, {"parallel_layers": [2, 6]}, "SPSSSP"),
])
def test_the_plan_puts_parallel_layers_on_the_requested_numbers(n_layers, settings, expected):
    assert LayerPlan(n_layers, HybridConfig(**settings)).describe() == expected


@pytest.mark.parametrize("n_layers,settings", [(2, {}), (8, {"parallel_layers": [9]}), (8, {"parallel_layers": []}), (8, {"edge_layers": 4})])
def test_a_plan_without_a_valid_parallel_layer_is_refused(n_layers, settings):
    with pytest.raises(ValueError):
        LayerPlan(n_layers, HybridConfig(**settings))


@pytest.mark.parametrize("settings", [
    {"loop_blocks": 0}, {"loop_mean_recurrence": 0}, {"loop_decay_init": 1.0}, {"edge_layers": -1}, {"unknown_key": 1},
])
def test_the_config_rejects_bad_values(settings):
    with pytest.raises(ValueError):
        HybridConfig(**settings)


def test_a_top_k_above_the_branch_expert_count_is_refused():
    with pytest.raises(ValueError, match="top_k"):
        _model(moe_num_experts=2, moe_top_k=3)


def test_an_unknown_fusion_is_refused_with_the_valid_names():
    with pytest.raises(KeyError, match="gated"):
        _model(fusion="nope")


# ----------------------------------------------------------------------------- fusions
def test_the_fusions_start_from_their_documented_mix():
    h, a, b = torch.randn(3, 2, 5, 8).unbind(0)
    assert torch.allclose(build_fusion("sum", 8)(h, a, b), a + b)
    assert torch.allclose(build_fusion("gated", 8)(h, a, b), (a + b) / 2)
    assert torch.allclose(build_fusion("concat", 8)(h, a, b), (a + b) / 2, atol=1e-6)


@pytest.mark.parametrize("name", sorted(FUSIONS.items))
def test_the_model_wide_init_does_not_overwrite_a_fusion_start(name):
    model = _model(fusion=name)
    fusion = model.backbone.layers[2].fusion
    h, a, b = torch.randn(3, 2, S, D).unbind(0)
    assert torch.allclose(fusion(h, a, b), build_fusion(name, D)(h, a, b), atol=1e-6)


# ----------------------------------------------------------------------------- the model
def test_single_and_parallel_layers_are_where_the_plan_says():
    layers = _model().backbone.layers
    assert [type(x) for x in layers] == [ParallelLayer if i in (2, 4) else TransformerBlock for i in range(8)]
    parallel = layers[2]
    assert type(parallel.moe_block.ffn).__name__ == "DeepseekMoE"
    assert type(parallel.looped_branch.blocks[0].ffn).__name__ == "FeedForward"


@pytest.mark.parametrize("fusion", ["sum", "gated", "concat"])
@pytest.mark.parametrize("loop_ffn", ["mlp", "moe"])
def test_one_training_step_gives_every_parameter_a_finite_gradient(fusion, loop_ffn):
    model = _model(fusion=fusion, loop_ffn_type=loop_ffn, moe_router="noisy_topk", loop_sampling="poisson").train()
    loss = get_loss(VARIANT)(model, _batch(_ids(8)))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None and "routed_experts" not in n]
    assert torch.isfinite(loss) and not missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_a_parallel_layer_matches_the_formula_written_out_by_hand():
    model = _model(fusion="sum").eval()
    layer = model.backbone.layers[2]
    h = torch.randn(2, S, D)
    args = (torch.arange(S), None, None)
    with torch.no_grad():
        branch = layer.looped_branch
        e = branch.input_norm(h)
        state = torch.zeros_like(e)
        for _ in range(3):
            state = branch.blocks[0](branch.injection(state, e), *args)
        expected = h + (layer.moe_block(h, *args) - h) + branch.readout(branch.output_norm(state))
        got, balance = layer(h, args)
    assert torch.allclose(got, expected, atol=1e-5) and balance is None


def test_more_loops_change_the_logits_but_not_the_parameter_count():
    model = _model().eval()
    with torch.no_grad():
        a = model({"input_ids": _ids()})
        b = model({"input_ids": _ids(), "num_loops": 12})
    assert not torch.allclose(a, b) and torch.isfinite(b).all()
    assert sum(p.numel() for p in _model(loop_mean_recurrence=2).parameters()) == sum(
        p.numel() for p in _model(loop_mean_recurrence=20).parameters())


def test_a_position_never_sees_later_tokens():
    model = _model().eval()
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_the_balancing_loss_is_collected_in_training_and_absent_in_eval():
    model = _model(loop_ffn_type="moe").train()
    get_loss(VARIANT)(model, _batch(_ids(4)))
    assert model.backbone.n_moe_layers == 4  # 2 parallel layers x (MoE branch + MoE loop block)
    assert 0.9 < float(model.loss_parts["moe_balance_loss"]) < 4.0
    model.eval()
    model({"input_ids": _ids()})
    assert model.backbone.moe_balance_loss is None


def test_activation_checkpointing_does_not_change_the_gradients():
    grads = []
    for checkpointing in (False, True):
        cfg = _cfg()
        cfg.model.activation_checkpointing = checkpointing
        torch.manual_seed(0)
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg).train()
        get_loss(VARIANT)(model, _batch(_ids())).backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.allclose(grads[0][k], grads[1][k], atol=1e-5) for k in grads[0])


def test_fusion_injection_and_readout_stay_off_the_hidden_matrix_optimizer():
    flags = {n: is_hidden_matrix(n, p) for n, p in _model(fusion="concat").named_parameters()}
    layer = "backbone.layers.2."
    assert not flags[layer + "fusion.proj.weight"] and not flags[layer + "looped_branch.readout.weight"]
    assert not flags[layer + "looped_branch.injection.input_matrix"]
    assert flags[layer + "looped_branch.blocks.0.attn.proj.weight"]


def test_the_state_dict_round_trips():
    a, b = _model(seed=1).eval(), _model(seed=2).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a({"input_ids": _ids()}), b({"input_ids": _ids()}))


@pytest.mark.parametrize("name", CONFIGS)
def test_every_shipped_config_builds_under_the_meta_device(name):
    cfg = load_config(f"configs/autoregressive_hybrid/{name}.yaml")
    with torch.device("meta"):
        model = get_variant(cfg.variant)(vocab_size=1000, cfg=cfg)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_the_dry_run_counts_parameters_when_the_single_layers_are_moe_too():
    from hale_llm.training.dry_run import DryRun

    cfg = load_config("configs/autoregressive_hybrid/nano.yaml")
    cfg.model.ffn_type = "moe"
    total, active = DryRun(cfg)._count_parameters(1000)
    assert 0 < active < total
