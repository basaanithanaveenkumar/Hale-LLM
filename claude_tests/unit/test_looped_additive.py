"""The additive-injection looped variant: h_{t+1} = R(h_t + e), on Parcae's loop machinery."""

import math

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.nn.looped import LoopedBackbone
from hale_llm.nn.looped_additive import AdditiveInjection, AdditiveLoopedBackbone
from hale_llm.nn.moe import DeepseekMoE, auxiliary_loss
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_looped_additive"
VOCAB, S, D = 40, 12, 32


def _cfg(prelude=1, recurrent=2, coda=1, mean=4, backprop=None, sampling="fixed", ffn="mlp",
         state_init="random", prelude_norm=True, state_norm=False):
    cfg = load_config(f"configs/{VARIANT}/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = D, 4, 64, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.n_layers = prelude + recurrent + coda
    m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers = prelude, recurrent, coda
    m.loop_mean_recurrence, m.loop_mean_backprop, m.loop_sampling = mean, backprop, sampling
    m.additive_state_init, m.additive_prelude_norm, m.additive_state_norm = state_init, prelude_norm, state_norm
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0):
    return torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


# ----------------------------------------------------------------------------- the injection
def test_the_injection_is_a_parameter_free_sum():
    injection = AdditiveInjection()
    h, e = torch.randn(2, 5, 6), torch.randn(2, 5, 6)
    assert torch.equal(injection(h, e), h + e) and not list(injection.parameters())


# ----------------------------------------------------------------------------- configuration and construction
def test_the_nano_config_loads_and_matches_parcae_except_for_the_injection():
    additive = load_config(f"configs/{VARIANT}/nano.yaml")
    parcae = load_config("configs/autoregressive_moe_looped/nano.yaml")
    assert additive.variant == VARIANT and additive.model.ffn_type == "moe"
    assert additive.model.additive_state_init == "random" and additive.model.additive_prelude_norm
    assert not additive.model.additive_state_norm
    fields = [f for f in type(additive.model).model_fields if f.startswith("loop_") or f == "n_layers" or f == "d_model"]
    assert {f: getattr(additive.model, f) for f in fields} == {f: getattr(parcae.model, f) for f in fields}


def test_the_backbone_is_parcaes_with_the_injection_swapped_and_no_injection_parameters():
    model = _model()
    bb = model.backbone
    assert isinstance(bb, AdditiveLoopedBackbone) and isinstance(bb, LoopedBackbone)
    assert isinstance(bb.injection, AdditiveInjection)
    assert not [n for n, _ in model.named_parameters() if ".injection." in n]


def test_the_config_rejects_a_bad_state_init():
    cfg = load_config(f"configs/{VARIANT}/nano.yaml")
    cfg.model.additive_state_init = "ones"
    with pytest.raises(ValueError, match="additive_state_init"):
        cfg.model._check_shapes()


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_shapes_for_both_trunks(ffn):
    model = _model(ffn=ffn).eval()
    with torch.no_grad():
        logits = model({"input_ids": _ids()})
    assert logits.shape == (3, S, VOCAB) and torch.isfinite(logits).all()
    assert model.uses_moe == (ffn == "moe")
    assert any(isinstance(m, DeepseekMoE) for m in model.modules()) == (ffn == "moe")


def test_the_blocks_are_reused_the_parameter_count_does_not_grow_with_the_loops():
    assert sum(p.numel() for p in _model(mean=2).parameters()) == sum(p.numel() for p in _model(mean=20).parameters())


def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    cfg = _cfg()
    with torch.device("meta"):
        model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_registry_lookups():
    assert get_variant(VARIANT).__name__ == "LoopedAdditiveAutoregressiveLM"
    assert get_loss(VARIANT).__name__ == "looped_additive_loss"
    assert get_collate(VARIANT) is collate_autoregressive
    assert get_sampler(VARIANT) is sample_autoregressive


# ----------------------------------------------------------------------------- the mechanism against a hand-written loop
def _reference_logits(model, ids, loops):
    """h_0, then h_{t+1} = [LN'](R(h_t + e)) written out with no masks, no where and no no_grad."""
    bb, m = model.backbone, model.cfg.model
    with torch.no_grad():
        x = bb.positional.encode_embeddings(bb.token_emb(ids))
        positions = torch.arange(ids.size(1))
        for block in bb.prelude:
            x = block(x, positions, None, None)
        e = bb.prelude_norm(x) if m.additive_prelude_norm else x
        if m.additive_state_init == "zero":
            h = torch.zeros_like(e)
        else:
            h = bb.eval_state[: ids.size(1)][None].expand(ids.size(0), -1, -1) * bb.state_std
        for _ in range(loops):
            u = h + e
            for block in bb.recurrent:
                u = block(u, positions, None, None)
            h = bb.state_norm(u) if m.additive_state_norm else u
        x = h @ bb.readout.t()
        for block in bb.coda:
            x = block(x, positions, None, None)
        return bb.lm_head(bb.norm(x))


@pytest.mark.parametrize("loops", [1, 3])
@pytest.mark.parametrize("state_init,prelude_norm,state_norm", [
    ("random", True, False),  # Parcae's addition baseline (the default)
    ("zero", False, True),  # Yang et al. 2023
    ("random", False, False),  # Geiping et al. 2025, injection_type="add"
])
def test_eval_logits_equal_the_hand_written_reference(loops, state_init, prelude_norm, state_norm):
    model = _model(mean=loops, state_init=state_init, prelude_norm=prelude_norm, state_norm=state_norm).eval()
    with torch.no_grad():
        model.backbone.readout.add_(torch.randn(D, D, generator=torch.Generator().manual_seed(1)) * 0.05)
        got = model({"input_ids": _ids()})
    assert torch.allclose(got, _reference_logits(model, _ids(), loops), atol=1e-5)


def test_the_prelude_norm_switch_really_removes_the_norm():
    assert isinstance(_model(prelude_norm=False).backbone.prelude_norm, torch.nn.Identity)
    assert not isinstance(_model(prelude_norm=True).backbone.prelude_norm, torch.nn.Identity)


def test_zero_initial_state_is_zero_in_training_and_evaluation():
    bb = _model(state_init="zero").backbone
    like = torch.randn(2, S, D)
    for mode in (True, False):
        bb.train(mode)
        assert torch.equal(bb._initial_state(2, S, like), torch.zeros(2, S, D))


def test_random_initial_state_is_fresh_noise_in_training_and_the_fixed_table_in_evaluation():
    bb = _model(state_init="random").backbone
    like = torch.randn(4, S, D)
    bb.train()
    first, second = bb._initial_state(4, S, like), bb._initial_state(4, S, like)
    assert not torch.equal(first, second)  # a new draw every call
    assert float(first.std()) == pytest.approx(bb.state_std, rel=0.15)  # sqrt(2 / (5 d)) "like-init" scale
    bb.eval()
    fixed = bb._initial_state(4, S, like)
    assert torch.equal(fixed, (bb.eval_state[:S][None].expand(4, -1, -1) * bb.state_std))


def test_the_first_loop_from_a_zero_state_sees_exactly_e():
    """Yang et al.: z_0 = 0, so the first loop's input is the injected input itself."""
    bb = _model(state_init="zero").backbone.eval()
    e = torch.randn(1, S, D)
    seen = []
    bb.recurrent[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    with torch.no_grad():
        bb._recurrent_step(bb._initial_state(1, S, e), e, (torch.arange(S), None, None))
    assert torch.equal(seen[0], e)


def test_the_state_norm_normalises_every_loop_output():
    bb = _model(state_norm=True).backbone.eval()
    e = torch.randn(2, S, D) * 5
    with torch.no_grad():
        h = bb._recurrent_step(torch.randn(2, S, D) * 5, e, (torch.arange(S), None, None))
    assert torch.allclose(h.mean(-1), torch.zeros(2, S), atol=1e-4)  # layer norm with its initial weights
    assert torch.allclose(h.std(-1, unbiased=False), torch.ones(2, S), atol=1e-2)


# ----------------------------------------------------------------------------- causality and determinism
@pytest.mark.parametrize("state_init", ["random", "zero"])
def test_the_logits_of_a_prefix_do_not_change_when_tokens_are_appended(state_init):
    model = _model(mean=3, state_init=state_init).eval()
    ids = _ids(1, seed=4)
    with torch.no_grad():
        short, long = model({"input_ids": ids[:, :6]}), model({"input_ids": ids})
    assert torch.allclose(short, long[:, :6], atol=1e-5)


def test_a_position_never_sees_later_tokens():
    model = _model(mean=4).eval()
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_evaluation_is_deterministic():
    model = _model(mean=3, ffn="moe").eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


# ----------------------------------------------------------------------------- the inherited loop machinery
def test_only_the_last_mu_bwd_loops_record_a_gradient():
    model = _model(mean=6, backprop=2).train()
    calls = []
    original = model.backbone._recurrent_step

    def spy(state, prelude_output, mask_args):
        out = original(state, prelude_output, mask_args)
        calls.append(out.requires_grad)
        return out

    model.backbone._recurrent_step = spy
    model({"input_ids": _ids()})
    assert calls == [False] * 4 + [True] * 2


def test_num_loops_overrides_the_configured_depth():
    model = _model(mean=3).eval()
    ids = _ids()
    with torch.no_grad():
        forced = model({"input_ids": ids, "num_loops": 6})
    assert torch.allclose(forced, _reference_logits(model, ids, 6), atol=1e-5)


# ----------------------------------------------------------------------------- MoE balancing across loops
def test_the_balancing_loss_covers_every_gradient_loop_not_only_the_last():
    """Record each recurrent MoE layer's loss after every gradient loop and compare with the backbone's total."""
    model = _model(ffn="moe", mean=5, backprop=3).train()
    bb = model.backbone
    recorded = []  # (grad enabled?, loss) for every call of a recurrent MoE layer
    for layer in bb.recurrent.modules():
        if isinstance(layer, DeepseekMoE):
            layer.register_forward_hook(lambda m, i, o: recorded.append((torch.is_grad_enabled(), m.aux_loss.detach())))
    model({"input_ids": _ids(4, seed=2)})

    n_layers = len(recorded) // 5  # recurrent MoE layers, called once per loop
    per_loop = [sum(loss for _, loss in recorded[i : i + n_layers]) for i in range(0, len(recorded), n_layers)]
    with_grad = [recorded[i][0] for i in range(0, len(recorded), n_layers)]
    assert with_grad == [False, False, True, True, True]
    assert len({round(float(x), 6) for x in per_loop[2:]}) > 1  # the gradient loops really route differently
    expected = auxiliary_loss(bb.prelude) + auxiliary_loss(bb.coda) + torch.stack(per_loop[2:]).mean()
    assert bb._gradient_loops == 3
    assert torch.allclose(bb.moe_balance_loss.detach(), expected, atol=1e-6)


def test_the_balancing_loss_with_mixed_per_sequence_depths():
    """Depths 2, 5, 3, 1 in one batch: 5 rounds, the last mu_bwd = 3 with a gradient. Every round routes the WHOLE batch
    (sequences that have not started yet included, as documented) and the loss averages exactly the gradient rounds."""
    model = _model(ffn="moe", mean=5, backprop=3).train()
    bb = model.backbone
    bb.sampler.sample = lambda batch_size, device="cpu": torch.tensor([2, 5, 3, 1], device=device)
    recorded = []  # (grad enabled?, tokens routed, loss) for every call of a recurrent MoE layer
    for layer in bb.recurrent.modules():
        if isinstance(layer, DeepseekMoE):
            layer.register_forward_hook(
                lambda m, i, o: recorded.append((torch.is_grad_enabled(), i[0].shape[0], m.aux_loss.detach()))
            )
    model({"input_ids": _ids(4, seed=7)})

    n_layers = len(recorded) // 5  # 5 rounds = max depth
    rounds = [recorded[i : i + n_layers] for i in range(0, len(recorded), n_layers)]
    assert [r[0][0] for r in rounds] == [False, False, True, True, True]
    assert all(rows == 4 for r in rounds for _, rows, _ in r)  # waiting sequences are routed too
    per_round = [sum(loss for _, _, loss in r) for r in rounds[2:]]
    expected = auxiliary_loss(bb.prelude) + auxiliary_loss(bb.coda) + torch.stack(per_round).mean()
    assert bb._gradient_loops == 3
    assert torch.allclose(bb.moe_balance_loss.detach(), expected, atol=1e-6)


def test_every_gradient_loop_gets_a_gradient_from_the_balancing_loss():
    """The balancing term must reach the router through every gradient loop (it is not detached)."""
    model = _model(ffn="moe", mean=3, backprop=3).train()
    model({"input_ids": _ids(4, seed=2)})
    loss = model.backbone.moe_balance_loss
    assert loss.requires_grad
    loss.backward()
    routers = [p for n, p in model.named_parameters() if n.startswith("backbone.recurrent") and "gate" in n]
    assert routers and all(p.grad is not None and bool((p.grad != 0).any()) for p in routers)


def test_the_balancing_loss_is_zero_in_evaluation_and_without_experts():
    moe = _model(ffn="moe").eval()
    with torch.no_grad():
        moe({"input_ids": _ids()})
    assert float(moe.backbone.moe_balance_loss) == 0.0
    dense = _model(ffn="mlp").train()
    dense({"input_ids": _ids()})
    assert float(dense.backbone.moe_balance_loss) == 0.0


def test_the_loss_adds_the_accumulated_balancing_term():
    model = _model(ffn="moe", mean=3).train()
    batch = _batch(_ids(4, seed=3))
    torch.manual_seed(0)  # same random h_0 in both calls; fixed depths and a top-k router make the rest deterministic
    total = get_loss(VARIANT)(model, batch)
    balance = model.backbone.moe_balance_loss
    torch.manual_seed(0)
    logits = model(batch)
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), batch["labels"][:, :-1].reshape(-1))
    assert torch.allclose(total, nll + model.cfg.model.moe_aux_loss_coef * balance, atol=1e-5)


# ----------------------------------------------------------------------------- training and generation
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_few_optimizer_steps_on_a_fixed_batch_lower_the_loss(ffn):
    model = _model(ffn=ffn, mean=3, sampling="poisson").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = _batch(_ids(4, seed=5))
    losses = []
    for _ in range(15):
        loss = get_loss(VARIANT)(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.8 * losses[0]


def test_every_parameter_family_gets_a_gradient():
    model = _model(mean=4, sampling="poisson", state_norm=True).train()
    get_loss(VARIANT)(model, _batch(_ids(6, seed=8))).backward()
    names = {n.split(".")[1] for n, p in model.named_parameters() if p.grad is not None}
    assert {"token_emb", "prelude", "prelude_norm", "recurrent", "state_norm", "readout", "coda", "norm"} <= names


def test_the_real_trainer_trains_the_additive_model(tiny_tokenizer, tmp_path):
    """Integration: lean trainer with random depths and truncated backprop; the checkpoint loads back strictly."""
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(prelude=1, recurrent=1, coda=1, mean=3, sampling="poisson", ffn="moe")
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
    fresh = get_variant(cfg.variant)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_checkpoint_round_trips_with_the_yang_switches(ffn, tmp_path):
    """No prelude norm (an Identity, no weights) and a state norm (extra weights): save, reload strictly, same logits."""
    kwargs = dict(ffn=ffn, state_init="zero", prelude_norm=False, state_norm=True)
    a, b = _model(seed=1, **kwargs).eval(), _model(seed=2, **kwargs).eval()
    path = tmp_path / "model.pt"
    torch.save(a.state_dict(), path)
    state = torch.load(path, weights_only=True)
    assert any(k.startswith("backbone.state_norm.") for k in state)
    assert not any(k.startswith("backbone.prelude_norm.") for k in state)
    b.load_state_dict(state)  # strict
    with torch.no_grad():
        assert torch.equal(a({"input_ids": _ids()}), b({"input_ids": _ids()}))


def test_the_yang_preset_loads():
    m = load_config(f"configs/{VARIANT}/yang.yaml").model
    assert (m.additive_state_init, m.additive_prelude_norm, m.additive_state_norm) == ("zero", False, True)
    assert m.ffn_type == "moe" and m.loop_mean_recurrence == 8


def test_generation_works(tiny_tokenizer):
    cfg = _cfg(mean=2)
    model = get_variant(VARIANT)(vocab_size=tiny_tokenizer.vocab_size, cfg=cfg)
    out = get_sampler(VARIANT)(model, tiny_tokenizer, torch.tensor([[5, 6]]), max_new_tokens=4)
    assert out.shape[0] == 1 and 2 < out.shape[1] <= 6
