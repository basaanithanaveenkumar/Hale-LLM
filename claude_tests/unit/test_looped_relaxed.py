"""Relaxed Recursive Transformers (Bae et al., arXiv 2410.20672): shared looped blocks with layer-wise LoRA."""

import copy
import math

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.nn.backbones import TransformerBackbone
from hale_llm.nn.looped_relaxed import LoRADelta, SharingSchedule, SvdLoRAInitializer
from hale_llm.nn.moe import DeepseekMoE, auxiliary_loss
from hale_llm.optim.parameter_groups import is_hidden_matrix
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_relaxed"
VOCAB, S, D, HEADS, D_FF, EXPERT = 40, 12, 32, 4, 64, 48


def _cfg(shared=2, loops=3, rank=4, ffn="mlp", sharing="cycle", alpha=None, dropout=0.0, targets=None, experts="all"):
    cfg = load_config(f"configs/{VARIANT}/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = D, HEADS, D_FF, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = EXPERT, "topk"
    m.n_layers, m.relaxed_num_loops, m.relaxed_sharing = shared, loops, sharing
    m.relaxed_lora_rank, m.relaxed_lora_alpha, m.relaxed_lora_dropout = rank, alpha, dropout
    m.relaxed_moe_lora_experts = experts
    if targets is not None:
        m.relaxed_lora_targets = targets
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0):
    return torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


def _randomise_lora(model, std=0.2, seed=1):
    """Give every LoRA B a non-zero value so that the deltas really act."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_b." in name:
                p.copy_(torch.randn(p.shape, generator=generator) * std)


def _merged_full_backbone(model):
    """An independent reference: a plain L = K * B layer backbone whose layer l holds W'_{block(l)} + Delta W_l.

    Relaxed Eq. 3 says depth l computes ``(W' + B_l A_l) x``. Materialising those weights into a plain transformer
    must give exactly the relaxed model's logits.
    """
    bb = model.backbone
    cfg = copy.deepcopy(model.cfg.model)
    cfg.n_layers = bb.schedule.depth
    full = TransformerBackbone(VOCAB, cfg)
    with torch.no_grad():
        full.token_emb.weight.copy_(bb.token_emb.weight)
        full.norm.load_state_dict(bb.norm.state_dict())
        for depth, (block_index, loop) in enumerate(bb.schedule.positions):
            layer = full.layers[depth]
            layer.load_state_dict(bb.layers[block_index].state_dict())
            if bb.lora is None:
                continue
            block_lora = bb.lora[block_index]
            for key, names in block_lora.targets.items():
                delta = block_lora.deltas[key].weight_delta(loop)  # [out, in]
                start = 0
                for name in names:
                    linear = layer.get_submodule(name)
                    linear.weight.add_(delta[start : start + linear.out_features])
                    start += linear.out_features
    return full.eval()


# ----------------------------------------------------------------------------- the sharing schedule
def test_cycle_repeats_the_whole_block_and_sequence_repeats_each_layer():
    """Appendix B / official code: CYCLE = 0 1 2 0 1 2, SEQUENCE = 0 0 1 1 2 2; repetition = which LoRA is used."""
    cycle = SharingSchedule(3, 2, "cycle")
    sequence = SharingSchedule(3, 2, "sequence")
    assert [b for b, _ in cycle.positions] == [0, 1, 2, 0, 1, 2]
    assert [r for _, r in cycle.positions] == [0, 0, 0, 1, 1, 1]
    assert [b for b, _ in sequence.positions] == [0, 0, 1, 1, 2, 2]
    assert [r for _, r in sequence.positions] == [0, 1, 0, 1, 0, 1]
    assert cycle.depths_of_block(1) == [1, 4] and sequence.depths_of_block(1) == [2, 3]
    assert cycle.depth == sequence.depth == 6


@pytest.mark.parametrize("kwargs", [{"n_shared": 0, "n_loops": 2}, {"n_shared": 2, "n_loops": 0}, {"n_shared": 2, "n_loops": 2, "strategy": "middle"}])
def test_the_schedule_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        SharingSchedule(**kwargs)


@pytest.mark.parametrize("sharing", ["cycle", "sequence"])
def test_the_model_runs_the_blocks_and_loras_in_schedule_order(sharing):
    model = _model(shared=3, loops=2, sharing=sharing).eval()
    seen = []
    for index, block in enumerate(model.backbone.layers):
        block.register_forward_hook(lambda m, a, o, i=index: seen.append((i, model.backbone.lora[i].deltas["query"].active_loop)))
    with torch.no_grad():
        model({"input_ids": _ids()})
    assert seen == list(SharingSchedule(3, 2, sharing).positions)


# ----------------------------------------------------------------------------- the LoRA delta
def test_a_fresh_lora_delta_is_exactly_zero_and_a_is_gaussian():
    delta = LoRADelta(64, 32, rank=8, n_loops=2)
    assert all(bool((b == 0).all()) for b in delta.lora_b)
    assert float(delta.lora_a[0].detach().std()) == pytest.approx(1 / 8, rel=0.2)
    assert bool((delta(torch.randn(5, 64)) == 0).all())


def test_the_delta_is_scale_times_b_a_x_for_the_active_loop_and_rank_is_capped():
    delta = LoRADelta(6, 4, rank=16, n_loops=2, alpha=3.0)
    assert delta.rank == 4 and delta.scale == pytest.approx(3.0 / 4)  # min(r, in, out), as in the official code
    with torch.no_grad():
        for p in [*delta.lora_a, *delta.lora_b]:
            p.copy_(torch.randn_like(p))
    x = torch.randn(3, 6)
    for loop in range(2):
        delta.active_loop = loop
        want = x @ (delta.lora_b[loop] @ delta.lora_a[loop]).t() * 0.75
        assert torch.allclose(delta(x), want, atol=1e-5)
        assert torch.allclose(delta(x, rows=slice(1, 3)), want[:, 1:3], atol=1e-5)
    assert LoRADelta(8, 8, rank=4, n_loops=1).scale == 1.0  # alpha None = rank: the paper's W' + BA


# ----------------------------------------------------------------------------- the model against independent references
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
@pytest.mark.parametrize("sharing", ["cycle", "sequence"])
def test_with_b_zero_every_loop_is_exactly_the_shared_block(ffn, sharing):
    """Standard LoRA init (B = 0): the relaxed model equals running the shared blocks in schedule order, no LoRA."""
    model = _model(ffn=ffn, sharing=sharing).eval()
    plain = _model(seed=5, ffn=ffn, sharing=sharing, rank=0).eval()
    missing, unexpected = plain.load_state_dict(model.state_dict(), strict=False)
    assert not missing and all(".lora." in key for key in unexpected)
    ids = _ids()
    with torch.no_grad():
        bb = plain.backbone
        x = bb.token_emb(ids)
        for block_index, _ in SharingSchedule(2, 3, sharing).positions:
            x = bb.layers[block_index](x, torch.arange(S), None, None)
        reference = bb.lm_head(bb.norm(x))
        assert torch.equal(model({"input_ids": ids}), plain({"input_ids": ids}))
        assert torch.allclose(model({"input_ids": ids}), reference, atol=1e-6)


@pytest.mark.parametrize("ffn,experts", [("mlp", "all"), ("moe", "all"), ("moe", "shared")])
@pytest.mark.parametrize("sharing", ["cycle", "sequence"])
def test_relaxed_logits_equal_a_plain_model_with_the_lora_merged_into_each_depth(ffn, experts, sharing):
    """Eq. 3: depth l computes (W'_{block(l)} + B_l A_l) x. Merging the deltas into L plain layers gives the same logits."""
    model = _model(ffn=ffn, sharing=sharing, experts=experts, alpha=8.0).eval()
    _randomise_lora(model)
    ids = _ids()
    with torch.no_grad():
        got = model({"input_ids": ids})
        want = _merged_full_backbone(model)(ids)
    assert torch.allclose(got, want, atol=1e-5)


def test_different_loops_get_different_lora_deltas():
    model = _model().eval()
    _randomise_lora(model)
    query = model.backbone.lora[0].deltas["query"]
    assert not torch.allclose(query.weight_delta(0), query.weight_delta(1))
    ids = _ids()
    with torch.no_grad():
        relaxed = model({"input_ids": ids})
        for delta in query.lora_b:  # remove just one block's query LoRA in every loop
            delta.zero_()
        assert not torch.allclose(relaxed, model({"input_ids": ids}))


def test_only_the_requested_targets_get_lora():
    model = _model(targets=["query", "output"])
    assert set(model.backbone.lora[0].deltas) == {"query", "output"}
    mlp = _model()
    assert set(mlp.backbone.lora[0].deltas) == {"query", "key", "value", "output", "ffn_up", "ffn_down"}


# ----------------------------------------------------------------------------- parameter count
def _lora_size(r, fan_in, fan_out):
    r = min(r, fan_in, fan_out)
    return r * (fan_in + fan_out)


@pytest.mark.parametrize("ffn,experts", [("mlp", "all"), ("moe", "all"), ("moe", "shared")])
def test_the_parameter_count_is_k_plain_blocks_plus_the_lora_formula(ffn, experts):
    K, B, r = 2, 3, 4
    model = _model(shared=K, loops=B, rank=r, ffn=ffn, experts=experts)
    plain = TransformerBackbone(VOCAB, _cfg(shared=K, loops=B, ffn=ffn).model)  # K distinct blocks, no sharing
    per_loop = 4 * _lora_size(r, D, D)  # q, k, v, o
    if ffn == "mlp":
        per_loop += _lora_size(r, D, D_FF) * 2  # up, down (gelu: no gate)
    else:
        n_experts = 1 + (4 if experts == "all" else 0)  # 1 shared + 4 routed in the nano config
        per_loop += n_experts * 3 * _lora_size(r, D, EXPERT)  # w1, w2, w3 (swiglu)
    total = sum(p.numel() for p in model.parameters())
    assert total == sum(p.numel() for p in plain.parameters()) + K * B * per_loop
    # rank 0 = a plain Recursive Transformer: exactly the K-block model
    assert sum(p.numel() for p in _model(shared=K, loops=B, rank=0, ffn=ffn).parameters()) == sum(p.numel() for p in plain.parameters())


def test_the_shared_block_parameters_do_not_grow_with_the_loops():
    def non_lora(m):
        return sum(p.numel() for n, p in m.named_parameters() if ".lora." not in n)

    assert non_lora(_model(loops=1)) == non_lora(_model(loops=7))


# ----------------------------------------------------------------------------- shapes, causality, determinism
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_shapes_and_both_ffn_types(ffn):
    model = _model(ffn=ffn)
    assert model({"input_ids": _ids(2)}).shape == (2, S, VOCAB)
    assert model.uses_moe == (ffn == "moe")
    assert isinstance(model.backbone.layers[0].ffn, DeepseekMoE) == (ffn == "moe")


def test_a_position_never_sees_later_tokens():
    model = _model(ffn="moe").eval()
    _randomise_lora(model)
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_evaluation_is_deterministic_and_lora_dropout_only_acts_in_training():
    model = _model(dropout=0.5).eval()
    _randomise_lora(model)
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))
        model.train()
        assert not torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_document_masks_reach_every_depth():
    model = _model().eval()
    ids = _ids(1, seed=5)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    other = ids.clone()
    other[:, :6] = (other[:, :6] + 1) % VOCAB
    with torch.no_grad():
        a = model({"input_ids": ids, "document_ids": docs})
        b = model({"input_ids": other, "document_ids": docs})
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5)


# ----------------------------------------------------------------------------- MoE balancing loss over the loops
def test_the_moe_balancing_loss_is_collected_at_every_depth_and_averaged_over_loops():
    model = _model(ffn="moe", shared=2, loops=3).train()
    per_call = []
    for block in model.backbone.layers:
        block.ffn.register_forward_hook(lambda m, a, o: per_call.append(m.aux_loss.detach()))
    loss = get_loss(VARIANT)(model, _batch(_ids(4, seed=2)))
    assert len(per_call) == 6  # K * B MoE calls
    expected = torch.stack(per_call).sum() / 3
    assert torch.allclose(model.moe_balance_loss.detach(), expected)
    # the shared helper would only see each block's last call: a different (wrong for loops) number
    assert torch.allclose(auxiliary_loss(model).detach(), torch.stack(per_call[-2:]).sum())
    # and the loss really contains coef * balance
    model.eval()
    with torch.no_grad():
        nll_only = get_loss(VARIANT)(model, _batch(_ids(4, seed=2)))
    assert torch.isfinite(loss) and float(model.moe_balance_loss) == 0.0 and torch.isfinite(nll_only)


def test_the_balance_term_gets_a_gradient_from_every_loop():
    model = _model(ffn="moe", shared=1, loops=2).train()
    model({"input_ids": _ids(4)})
    model.moe_balance_loss.backward()
    router = model.backbone.layers[0].ffn.router
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in router.parameters())


def test_the_dense_model_has_a_zero_balance_loss():
    model = _model(ffn="mlp").train()
    model({"input_ids": _ids()})
    assert float(model.moe_balance_loss) == 0.0


# ----------------------------------------------------------------------------- SVD init from a full-size checkpoint
def _full_checkpoint(tmp_path, cfg, seed=3):
    full_cfg = copy.deepcopy(cfg)
    full_cfg.model.n_layers = cfg.model.n_layers * cfg.model.relaxed_num_loops
    full_cfg.variant = "autoregressive" if cfg.model.ffn_type == "mlp" else "autoregressive_moe"
    torch.manual_seed(seed)
    full = get_variant(full_cfg.variant)(vocab_size=VOCAB, cfg=full_cfg)
    path = tmp_path / "full.pt"
    torch.save({"model_state_dict": full.state_dict()}, path)
    return full, path


def _merged_weight(model, depth, name):
    bb = model.backbone
    block_index, loop = bb.schedule.positions[depth]
    block_lora = bb.lora[block_index]
    for key, names in block_lora.targets.items():
        if name in names:
            start = sum(bb.layers[block_index].get_submodule(n).out_features for n in names[: names.index(name)])
            out = bb.layers[block_index].get_submodule(name).out_features
            delta = block_lora.deltas[key].weight_delta(loop)[start : start + out]
            return bb.layers[block_index].get_submodule(name).weight + delta
    raise KeyError(name)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
@pytest.mark.parametrize("sharing", ["cycle", "sequence"])
def test_full_rank_svd_init_recovers_every_original_matrix(tmp_path, ffn, sharing):
    """Paper Sec. 2.3: "At full rank, relaxed models can perfectly match full-size pretrained models" (linear weights)."""
    cfg = _cfg(rank=D_FF, ffn=ffn, sharing=sharing, alpha=7.0)  # rank >= every matrix dimension
    full, path = _full_checkpoint(tmp_path, cfg)
    cfg.model.relaxed_init_from_checkpoint = str(path)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    targets = model.backbone.lora[0].targets
    names = [name for layer_names in targets.values() for name in layer_names]
    assert {"query", "key", "value", "output"} <= set(targets)
    assert any("routed_experts" in n for n in names) if ffn == "moe" else {"ffn_up", "ffn_down"} <= set(targets)
    with torch.no_grad():
        for depth in range(model.backbone.schedule.depth):
            for name in names:  # every relaxed matrix: all heads of q / k / v, output, FFN or every expert's w1 / w2 / w3
                want = full.backbone.layers[depth].get_submodule(name).weight
                assert torch.allclose(_merged_weight(model, depth, name), want, atol=1e-5), (depth, name)
    assert torch.equal(model.backbone.token_emb.weight, full.backbone.token_emb.weight)


def test_converting_an_untied_checkpoint_into_a_tied_model_keeps_the_embedding_as_head(tmp_path):
    cfg = _cfg()
    full_cfg = copy.deepcopy(cfg)
    full_cfg.model.n_layers, full_cfg.model.tie_embeddings, full_cfg.variant = 6, False, "autoregressive"
    torch.manual_seed(4)
    full = get_variant("autoregressive")(vocab_size=VOCAB, cfg=full_cfg)
    path = tmp_path / "untied.pt"
    torch.save({"model_state_dict": full.state_dict()}, path)
    cfg.model.relaxed_init_from_checkpoint = str(path)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    bb = model.backbone
    assert bb.lm_head.weight is bb.token_emb.weight
    assert torch.equal(bb.token_emb.weight, full.backbone.token_emb.weight)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_torch_compile_matches_eager_in_train_and_eval(ffn):
    """The hooks read a Python attribute (the active loop); compiled code must still pick the right LoRA per depth."""
    model = _model(ffn=ffn)
    _randomise_lora(model)
    compiled = torch.compile(model, backend="aot_eager")
    batch = _batch(_ids(2))
    model.eval()
    with torch.no_grad():
        assert torch.allclose(compiled(batch), model(batch), atol=1e-5)
    model.train()
    torch.manual_seed(0)
    eager_loss = get_loss(VARIANT)(model, batch)
    torch.manual_seed(0)
    compiled_loss = get_loss(VARIANT)(compiled, batch)
    compiled_loss.backward()
    assert torch.allclose(compiled_loss, eager_loss, atol=1e-5)
    # (a routed expert that no token picked has no gradient, compiled or not)
    assert all(p.grad is not None for n, p in model.named_parameters() if ".lora_b." in n and "routed" not in n)


def test_average_init_sets_the_shared_weight_to_the_mean_of_its_layers(tmp_path):
    cfg = _cfg(shared=2, loops=3, sharing="cycle")
    full, path = _full_checkpoint(tmp_path, cfg)
    cfg.model.relaxed_init_from_checkpoint = str(path)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    layers = full.backbone.layers
    want = (layers[1].attn.proj.weight + layers[3].attn.proj.weight + layers[5].attn.proj.weight) / 3  # CYCLE: 1, 3, 5
    assert torch.allclose(model.backbone.layers[1].attn.proj.weight, want, atol=1e-6)


def test_low_rank_svd_init_gets_closer_with_more_rank(tmp_path):
    errors = []
    for rank in (1, 4, 16):
        cfg = _cfg(rank=rank)
        full, path = _full_checkpoint(tmp_path, cfg)
        cfg.model.relaxed_init_from_checkpoint = str(path)
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
        with torch.no_grad():
            errors.append(float((_merged_weight(model, 2, "attn.proj") - full.backbone.layers[2].attn.proj.weight).norm()))
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("strategy,sources", [("stepwise", [0, 5]), ("lower", [0, 1])])
def test_selection_inits_copy_the_chosen_layer_and_keep_its_own_lora_at_zero(tmp_path, strategy, sources):
    """Stepwise = round(linspace(0, L-1, K)); the depth whose weight IS the shared weight keeps B = 0 (Appendix C)."""
    cfg = _cfg(shared=2, loops=3, sharing="cycle")
    full, path = _full_checkpoint(tmp_path, cfg)
    cfg.model.relaxed_init_from_checkpoint, cfg.model.relaxed_init_strategy = str(path), strategy
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    bb = model.backbone
    for block_index, source in enumerate(sources):
        assert torch.equal(bb.layers[block_index].attn.proj.weight, full.backbone.layers[source].attn.proj.weight)
        loop = bb.schedule.depths_of_block(block_index).index(source)
        assert bool((bb.lora[block_index].deltas["output"].lora_b[loop] == 0).all())


def test_a_checkpoint_with_the_wrong_depth_is_refused(tmp_path):
    cfg = _cfg(shared=2, loops=3)
    full_cfg = copy.deepcopy(cfg)
    full_cfg.model.n_layers, full_cfg.variant = 5, "autoregressive"
    path = tmp_path / "bad.pt"
    torch.save({"model_state_dict": get_variant("autoregressive")(vocab_size=VOCAB, cfg=full_cfg).state_dict()}, path)
    cfg.model.relaxed_init_from_checkpoint = str(path)
    with pytest.raises(ValueError, match="layers"):
        get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    with pytest.raises(FileNotFoundError):
        SvdLoRAInitializer.load_state_dict(tmp_path / "missing.pt")


# ----------------------------------------------------------------------------- config, registry, optimizer groups
def test_the_nano_config_loads_with_the_documented_defaults():
    cfg = load_config(f"configs/{VARIANT}/nano.yaml")
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.n_layers == 4 and m.relaxed_num_loops == 2
    assert m.relaxed_sharing == "cycle" and m.relaxed_lora_rank == 16 and m.relaxed_lora_alpha is None
    assert m.relaxed_lora_targets == ["query", "key", "value", "output", "ffn"] and m.relaxed_moe_lora_experts == "all"
    assert m.relaxed_init_from_checkpoint is None and m.relaxed_init_strategy == "average"


@pytest.mark.parametrize("field,value", [
    ("relaxed_num_loops", 0), ("relaxed_lora_rank", -1), ("relaxed_lora_alpha", 0.0),
    ("relaxed_lora_dropout", 1.0), ("relaxed_lora_targets", ["query", "query"]),
])
def test_the_config_rejects_bad_relaxed_settings(field, value):
    cfg = load_config(f"configs/{VARIANT}/nano.yaml")
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_the_variant_is_registered_everywhere():
    model = _model()
    assert type(model).__name__ == "RelaxedRecursiveLM"
    assert get_sampler(VARIANT) is sample_autoregressive and get_collate(VARIANT) is collate_autoregressive
    assert get_loss(VARIANT).__name__ == "relaxed_loss"


def test_lora_factors_go_to_adamw_and_the_shared_matrices_to_muon():
    flags = {n: is_hidden_matrix(n, p) for n, p in _model().named_parameters()}
    assert not flags["backbone.lora.0.deltas.query.lora_a.0"] and not flags["backbone.lora.1.deltas.ffn_up.lora_b.2"]
    assert flags["backbone.layers.0.attn.proj.weight"] and flags["backbone.layers.0.attn.heads.0.query_proj.weight"]


def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    with torch.device("meta"):
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=_cfg(ffn="moe"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_a_deep_copy_rebinds_the_hooks_to_the_copied_loras():
    model = _model().eval()
    clone = copy.deepcopy(model)
    _randomise_lora(clone)
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(clone({"input_ids": ids}), _merged_full_backbone(clone)(ids), atol=1e-5)
        assert not torch.allclose(clone({"input_ids": ids}), model({"input_ids": ids}))


def test_the_state_dict_round_trips():
    a, b = _model(seed=1).eval(), _model(seed=2).eval()
    _randomise_lora(a)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.equal(a({"input_ids": _ids()}), b({"input_ids": _ids()}))


# ----------------------------------------------------------------------------- generation and the trainer end to end
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_generation_works(ffn, tiny_tokenizer):
    model = _model(ffn=ffn)
    out = get_sampler(VARIANT)(model, tiny_tokenizer, torch.full((2, 3), 5), max_new_tokens=4)
    assert out.shape[0] == 2 and 3 < out.shape[1] <= 7


@pytest.mark.parametrize("ffn,optimizer", [("mlp", "adamw"), ("moe", "adamw"), ("moe", "muon")])
def test_the_real_trainer_trains_the_relaxed_model_and_the_loss_falls(ffn, optimizer, tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(shared=1, loops=2, ffn=ffn)
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 60, None, 4, 3e-3
    cfg.train.optimizer_type = optimizer
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "run" / "model.pt")
    cfg.train.lean.save_every, cfg.train.lean.eval_every, cfg.train.lean.keep_best = 0, 0, 0
    cfg.train.lean.warmup_steps, cfg.train.lean.compile, cfg.train.lean.precision = 2, False, "fp32"
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.set_context_window(16)
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]
    state = torch.load(cfg.train.checkpoint_path, weights_only=False)["model_state_dict"]
    assert any(".lora." in key and ".lora_b." in key and bool(state[key].any()) for key in state)  # LoRA B was trained
    fresh = get_variant(VARIANT)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)
