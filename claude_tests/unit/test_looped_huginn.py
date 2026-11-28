"""The Huginn variant: sandwich blocks, concatenation adapter, log-normal Poisson depths, truncated backprop, init, MoE."""

import math

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_huginn.loss import huginn_loss
from hale_llm.nn.blocks.feed_forward import FeedForward
from hale_llm.nn.looped_huginn import LogNormalPoissonDepthSampler, SandwichBlock, takase_std
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.norm import build_norm
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_huginn"
CONFIG = "configs/autoregressive_moe_huginn/nano.yaml"
VOCAB, S, D = 40, 12, 32


def _cfg(prelude=1, recurrent=2, coda=1, mean=4, backprop=2, sampling="fixed", ffn="mlp"):
    cfg = load_config(CONFIG)
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = D, 4, 64, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.n_layers = prelude + recurrent + coda
    m.huginn_prelude_layers, m.huginn_recurrent_layers, m.huginn_coda_layers = prelude, recurrent, coda
    m.huginn_mean_recurrence, m.huginn_backprop_depth, m.huginn_sampling = mean, backprop, sampling
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0, length=S):
    return torch.randint(0, VOCAB, (batch, length), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


# ----------------------------------------------------------------------------- config and registries
def test_the_nano_config_loads_with_the_moe_trunk_and_the_huginn_split():
    cfg = load_config(CONFIG)
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.norm_type == "rms" and m.ffn_activation == "swiglu"
    assert m.huginn_prelude_layers + m.huginn_recurrent_layers + m.huginn_coda_layers == m.n_layers == 8
    assert (m.huginn_mean_recurrence, m.huginn_backprop_depth, m.huginn_sampling) == (8, 4, "lognormal_poisson")


def test_variant_loss_collate_and_sampler_are_registered():
    assert get_variant(VARIANT).__name__ == "HuginnAutoregressiveLM"
    assert get_loss(VARIANT) is huginn_loss
    assert get_collate(VARIANT) is collate_autoregressive
    assert get_sampler(VARIANT) is sample_autoregressive


@pytest.mark.parametrize(
    "field,value",
    [("huginn_mean_recurrence", 0), ("huginn_backprop_depth", 0), ("huginn_prelude_layers", 0),
     ("huginn_eval_recurrence", 0), ("huginn_sampling_sigma", 0.0), ("huginn_embed_scale", -1.0), ("huginn_state_std", -0.1)],
)
def test_the_config_rejects_bad_huginn_settings(field, value):
    cfg = load_config(CONFIG)
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_a_layer_split_that_does_not_add_up_to_n_layers_is_refused():
    cfg = _cfg()
    cfg.model.n_layers = 7
    with pytest.raises(ValueError, match="n_layers"):
        get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


# ----------------------------------------------------------------------------- shapes, both trunks
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_logits_have_the_right_shape_for_both_feed_forward_types(ffn):
    model = _model(ffn=ffn)
    for mode in (model.train, model.eval):
        mode()
        assert model({"input_ids": _ids()}).shape == (3, S, VOCAB)
    expected = FeedForward if ffn == "mlp" else torch.nn.Module
    assert all(isinstance(block.ffn, expected) for block in model.backbone.layers)


def test_the_blocks_are_reused_the_parameter_count_does_not_grow_with_the_recurrence():
    assert sum(p.numel() for p in _model(mean=2).parameters()) == sum(p.numel() for p in _model(mean=20).parameters())
    assert len(_model(prelude=2, recurrent=3, coda=1).backbone.layers) == 6


def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    with torch.device("meta"):
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=_cfg(ffn="moe"))
    assert sum(p.numel() for p in model.parameters()) > 0


# ----------------------------------------------------------------------------- the sandwich block
def test_the_sandwich_block_matches_the_paper_formula():
    """x_hat = n2(x + Attn(n1 x)), out = n4(x_hat + MLP(n3 x_hat))."""
    torch.manual_seed(0)
    block = SandwichBlock(D, 4, FeedForward(D, 64, activation="swiglu"), norm_type="rms")
    for norm in (block.norm_1, block.norm_2, block.norm_3, block.norm_4):
        torch.nn.init.normal_(norm.weight, 1.0, 0.2)  # distinct gains, so a swapped norm would show
    x = torch.randn(2, 5, D)
    x_hat = block.norm_2(x + block.attn(block.norm_1(x)))
    expected = block.norm_4(x_hat + block.ffn(block.norm_3(x_hat)))
    assert torch.allclose(block(x), expected, atol=1e-6)


def test_the_sandwich_output_has_unit_rms_whatever_the_input_scale():
    block = SandwichBlock(D, 4, FeedForward(D, 64), norm_type="rms")
    out = block(torch.randn(2, 5, D) * 1000)
    assert torch.allclose(out.pow(2).mean(-1).sqrt(), torch.ones(2, 5), atol=1e-3)


def test_only_queries_and_keys_have_biases():
    model = _model()
    biases = [n for n, _ in model.named_parameters() if n.endswith("bias")]
    assert biases and all(("query_proj" in n or "key_proj" in n) for n in biases)
    cfg = _cfg()
    cfg.model.huginn_qk_bias = False
    assert not [n for n, _ in get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg).named_parameters() if n.endswith("bias")]


def test_the_query_bias_is_used():
    torch.manual_seed(0)
    block = SandwichBlock(D, 4, FeedForward(D, 64), norm_type="rms")
    x = torch.randn(1, 5, D)
    before = block(x)
    with torch.no_grad():
        block.attn.heads[0].query_proj.bias.fill_(3.0)
    assert not torch.allclose(before, block(x))


# ----------------------------------------------------------------------------- the model against an independent reference
def _reference_logits(model, ids, loops):
    """The paper's equations written out: gamma E(x), prelude, s_i = R(A [s, e]), ln_f, coda, ln_f, head."""
    bb = model.backbone
    positions = torch.arange(ids.size(1))
    with torch.no_grad():
        x = bb.token_emb(ids) * math.sqrt(D)
        for block in bb.prelude:
            x = block(x, positions, None, None)
        e = x
        s = bb.eval_state[: ids.size(1)][None].expand(ids.size(0), -1, -1) * math.sqrt(2 / 5)
        for _ in range(loops):
            u = torch.cat([s, e], dim=-1) @ bb.adapter.weight.t()
            for block in bb.recurrent:
                u = block(u, positions, None, None)
            s = u
        x = bb.norm(s)
        for block in bb.coda:
            x = block(x, positions, None, None)
        return bb.norm(x) @ bb.token_emb.weight.t()  # tied head


@pytest.mark.parametrize("loops", [1, 3, 6])
def test_eval_logits_equal_the_hand_written_reference(loops):
    model = _model(mean=loops).eval()
    torch.manual_seed(1)
    with torch.no_grad():  # non-trivial final norm, so "used twice" is really checked
        torch.nn.init.normal_(model.backbone.norm.weight, 1.0, 0.3)
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(model({"input_ids": ids}), _reference_logits(model, ids, loops), atol=1e-5)


def test_the_adapter_reads_both_the_state_and_the_embedded_input():
    """Concatenation adapter 2h -> h: zeroing either half of its weight changes the output."""
    model = _model(mean=2).eval()
    ids = _ids()
    with torch.no_grad():
        base = model({"input_ids": ids})
        for half in (slice(0, D), slice(D, 2 * D)):
            saved = model.backbone.adapter.weight.clone()
            model.backbone.adapter.weight[:, half] = 0
            assert not torch.allclose(base, model({"input_ids": ids}))
            model.backbone.adapter.weight.copy_(saved)
    assert tuple(model.backbone.adapter.weight.shape) == (D, 2 * D) and model.backbone.adapter.bias is None


def test_num_loops_overrides_the_configured_depth():
    model = _model(mean=3).eval()
    ids = _ids()
    with torch.no_grad():
        forced = model({"input_ids": ids, "num_loops": 7})
    assert torch.allclose(forced, _reference_logits(model, ids, 7), atol=1e-5)


# ----------------------------------------------------------------------------- initialisation
def test_takase_init_stds_and_truncation():
    cfg = _cfg(prelude=2, recurrent=4, coda=2, mean=32)
    cfg.model.d_model, cfg.model.n_heads, cfg.model.d_ff = 256, 4, 512
    torch.manual_seed(0)
    bb = get_variant(VARIANT)(vocab_size=500, cfg=cfg).backbone
    std = math.sqrt(2 / (5 * 256))
    out_std = std / math.sqrt(2 * (2 + 4 * 32 + 2))  # l = 132 as in the paper
    assert bb.effective_depth == 132 and takase_std(256) == pytest.approx(std)
    block = bb.recurrent[0]
    plain = [block.attn.heads[0].query_proj.weight, block.ffn.up.weight, block.ffn.gate.weight, bb.adapter.weight, bb.token_emb.weight]
    for weight in plain:
        weight = weight.detach()
        assert float(weight.std()) == pytest.approx(std, rel=0.1) and float(weight.abs().max()) <= 3 * std + 1e-6
    for weight in (block.attn.proj.weight, block.ffn.down.weight):
        weight = weight.detach()
        assert float(weight.std()) == pytest.approx(out_std, rel=0.1) and float(weight.abs().max()) <= 3 * out_std + 1e-7
    assert bb.lm_head.weight is bb.token_emb.weight and bb.embed_scale == pytest.approx(16.0)
    assert all(bool((n.weight == 1).all()) for n in (block.norm_1, block.norm_2, block.norm_3, block.norm_4, bb.norm))


def test_the_moe_experts_out_projections_get_the_small_init():
    bb = _model(ffn="moe", mean=8).backbone
    out_std = takase_std(D) / math.sqrt(2 * bb.effective_depth)
    w2 = torch.cat([e.w2.weight.detach().flatten() for e in bb.recurrent[0].ffn.routed_experts])
    assert float(w2.abs().max()) <= 3 * out_std + 1e-7


def test_the_random_initial_state_is_a_truncated_normal_with_std_sqrt_two_fifths():
    bb = _model().backbone.train()
    like = torch.zeros(64, S, D)
    state = bb._initial_state(64, S, like)
    sigma = math.sqrt(2 / 5)
    assert bb.state_std == pytest.approx(sigma)
    # A standard normal cut at +-3 has std 0.9866.
    assert float(state.std()) == pytest.approx(sigma * 0.9866, rel=0.02) and float(state.abs().max()) <= 3 * sigma + 1e-6


# ----------------------------------------------------------------------------- the depth sampler
def test_lognormal_poisson_matches_their_code_on_average():
    """E[r] = r_bar + 1, r >= 1, n = max(r - k, 0), k' = min(k, r); heavier tail than a plain Poisson."""
    torch.manual_seed(0)
    sampler = LogNormalPoissonDepthSampler(32, 8)
    draws = [sampler.sample() for _ in range(20000)]
    totals = torch.tensor([n + k for n, k in draws], dtype=torch.float)
    assert all(k == min(8, n + k) and n >= 0 and k >= 1 for n, k in draws)
    assert float(totals.mean()) == pytest.approx(33.0, rel=0.02)
    assert float(totals.var()) > 2 * float(totals.mean())  # overdispersed: Poisson would have var = mean
    assert any(n == 0 and k < 8 for n, k in draws)  # short draws backprop through fewer than k loops


def test_the_sampler_uses_t_plus_s_when_k_exceeds_r_bar():
    """Their t = max(r_bar - k, 0): with k > r_bar the log-normal mean is k, not r_bar."""
    torch.manual_seed(0)
    totals = [sum(LogNormalPoissonDepthSampler(2, 4).sample()) for _ in range(20000)]
    assert sum(totals) / len(totals) == pytest.approx(5.0, rel=0.03)


def test_fixed_sampling_and_split():
    assert LogNormalPoissonDepthSampler(8, 3, mode="fixed").sample() == (5, 3)
    assert LogNormalPoissonDepthSampler(2, 3, mode="fixed").sample() == (0, 3)  # their "fixed": n = max(t, 0), k = s
    sampler = LogNormalPoissonDepthSampler(8, 3)
    assert sampler.split(10) == (7, 3) and sampler.split(2) == (0, 2)


@pytest.mark.parametrize("kwargs", [{"mean_recurrence": 0, "backprop_depth": 1}, {"mean_recurrence": 4, "backprop_depth": 0},
                                    {"mean_recurrence": 4, "backprop_depth": 2, "mode": "x"},
                                    {"mean_recurrence": 4, "backprop_depth": 2, "sigma": 0.0}])
def test_the_sampler_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        LogNormalPoissonDepthSampler(**kwargs)


# ----------------------------------------------------------------------------- truncated backprop, one depth per batch
def _spy_steps(model):
    calls = []
    original = model.backbone._core_step

    def spy(state, embedded, mask_args):
        out = original(state, embedded, mask_args)
        calls.append((out.requires_grad, out.size(0)))
        return out

    model.backbone._core_step = spy
    return calls


@pytest.mark.parametrize("mean,backprop", [(6, 2), (4, 4), (2, 5)])
def test_only_the_last_k_loops_record_a_gradient(mean, backprop):
    model = _model(mean=mean, backprop=backprop).train()
    calls = _spy_steps(model)
    model({"input_ids": _ids()})
    n, k = max(mean - backprop, 0), backprop
    assert [g for g, _ in calls] == [False] * n + [True] * k
    assert all(rows == 3 for _, rows in calls)  # every loop runs the whole batch: one depth per batch


def test_random_depths_vary_between_steps_and_evaluation_uses_the_fixed_count():
    model = _model(mean=6, backprop=2, sampling="lognormal_poisson").train()
    calls = _spy_steps(model)
    torch.manual_seed(0)
    depths = []
    for _ in range(12):
        calls.clear()
        model({"input_ids": _ids()})
        depths.append(len(calls))
    assert len(set(depths)) > 2
    model.eval()
    calls.clear()
    with torch.no_grad():
        model({"input_ids": _ids()})
    assert len(calls) == 6


def test_the_truncated_gradient_equals_a_run_with_an_explicit_detach():
    mean, backprop = 5, 2
    model = _model(mean=mean, backprop=backprop).train()
    ids = _ids()
    torch.manual_seed(7)
    model({"input_ids": ids}).square().mean().backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    reference = _model(mean=mean, backprop=backprop).train()
    reference.load_state_dict(model.state_dict())
    bb = reference.backbone
    torch.manual_seed(7)
    positions = torch.arange(S)
    x = bb.token_emb(ids) * bb.embed_scale
    for block in bb.prelude:
        x = block(x, positions, None, None)
    s = bb._initial_state(ids.size(0), S, x)
    for t in range(mean):
        s = bb._core_step(s, x, (positions, None, None))
        s = s.detach() if t < mean - backprop else s
    h = bb.norm(s)
    for block in bb.coda:
        h = block(h, positions, None, None)
    bb.lm_head(bb.norm(h)).square().mean().backward()
    want = {n: p.grad.clone() for n, p in reference.named_parameters() if p.grad is not None}
    assert got.keys() == want.keys() and "backbone.prelude.0.attn.heads.0.query_proj.weight" in got
    assert all(torch.allclose(got[k], want[k], atol=1e-5) for k in got)


# ----------------------------------------------------------------------------- causality and determinism
def test_a_position_never_sees_later_tokens():
    model = _model(mean=4).eval()
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_the_logits_of_a_prefix_do_not_change_when_tokens_are_appended():
    model = _model(mean=3).eval()
    ids = _ids(1, seed=4)
    with torch.no_grad():
        assert torch.allclose(model({"input_ids": ids[:, :6]}), model({"input_ids": ids})[:, :6], atol=1e-5)


def test_evaluation_is_deterministic_training_and_random_eval_state_are_not():
    model = _model(mean=3).eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))
        model.backbone.eval_state_mode = "random"  # their code: fresh s_0 at every call
        assert not torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))
    model.train()
    assert not torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_padding_and_document_masks_reach_every_block():
    model = _model(mean=3).eval()
    ids = _ids(1, seed=5)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    other = ids.clone()
    other[:, :6] = (other[:, :6] + 1) % VOCAB
    with torch.no_grad():
        a = model({"input_ids": ids, "document_ids": docs})
        b = model({"input_ids": other, "document_ids": docs})
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5)


def test_the_state_stays_bounded_far_beyond_the_training_depth():
    model = _model(mean=4).eval()
    batch = _batch(_ids(4, seed=9))
    with torch.no_grad():
        losses = []
        for loops in (1, 4, 16, 64):
            batch["num_loops"] = loops
            losses.append(float(huginn_loss(model, batch)))
    assert all(math.isfinite(x) for x in losses) and max(losses) < 3 * math.log(VOCAB)


# ----------------------------------------------------------------------------- the MoE balancing loss over loops
def test_the_balancing_loss_covers_every_gradient_loop_and_counts_prelude_and_coda_once():
    model = _model(ffn="moe", mean=5, backprop=3).train()
    bb = model.backbone
    per_loop = []
    original = bb._core_step

    def spy(state, embedded, mask_args):
        out = original(state, embedded, mask_args)
        if torch.is_grad_enabled():
            per_loop.append(auxiliary_loss(bb.recurrent).detach().clone())
        return out

    bb._core_step = spy
    model({"input_ids": _ids(4)})
    assert len(per_loop) == 3
    expected = auxiliary_loss(bb.prelude) + torch.stack(per_loop).mean() + auxiliary_loss(bb.coda)
    assert torch.allclose(bb.moe_balance_loss.detach(), expected.detach())
    assert not torch.allclose(torch.stack(per_loop), per_loop[-1].expand(3))  # the loops route differently
    assert bb.moe_balance_loss.requires_grad


def test_the_loss_adds_the_collected_balancing_loss_and_it_trains_the_recurrent_routers():
    model = _model(ffn="moe", mean=3, backprop=2).train()
    batch = _batch(_ids(4))
    torch.manual_seed(0)
    total = huginn_loss(model, batch)
    balance = model.backbone.moe_balance_loss
    torch.manual_seed(0)
    model.cfg.model.moe_aux_loss_coef = 0.0
    plain = huginn_loss(model, batch)
    assert float((total - plain).detach()) == pytest.approx(0.01 * float(balance.detach()), rel=1e-4)
    model.zero_grad()
    model.backbone.moe_balance_loss.backward()
    router = model.backbone.recurrent[0].ffn.router
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in router.parameters())


@pytest.mark.parametrize("ffn,train", [("moe", False), ("mlp", True)])
def test_the_balancing_loss_is_zero_in_evaluation_or_without_experts(ffn, train):
    model = _model(ffn=ffn).train(train)
    with torch.set_grad_enabled(train):
        model({"input_ids": _ids()})
    assert float(model.backbone.moe_balance_loss) == 0.0


# ----------------------------------------------------------------------------- training and generation
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_few_training_steps_lower_the_loss_on_a_fixed_batch(ffn):
    model = _model(ffn=ffn, mean=3, backprop=2, sampling="lognormal_poisson").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = _batch(_ids(4, seed=11))
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = huginn_loss(model, batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]


def test_the_real_trainer_trains_huginn_and_the_checkpoint_loads_back(tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(prelude=1, recurrent=1, coda=1, mean=3, backprop=2, sampling="lognormal_poisson", ffn="moe")
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 60, None, 4, 3e-3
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
    assert "backbone.adapter.weight" in state and "backbone.eval_state" not in state
    get_variant(VARIANT)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg).load_state_dict(state)


def test_generation_works_and_is_deterministic_at_zero_temperature(tiny_tokenizer):
    model = _model(mean=2)
    prompt = torch.tensor([[5, 6, 7]])
    first = get_sampler(VARIANT)(model, tiny_tokenizer, prompt, max_new_tokens=6, temperature=0.0)
    again = get_sampler(VARIANT)(model, tiny_tokenizer, prompt, max_new_tokens=6, temperature=0.0)
    assert first.shape[1] > 3 and torch.equal(first[:, :3], prompt) and torch.equal(first, again)
