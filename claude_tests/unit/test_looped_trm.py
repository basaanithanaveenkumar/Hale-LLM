"""The Tiny Recursive Model variant: recursion and gradient pattern, deep supervision, ACT halting, causality, EMA, training."""

import math

import pytest
import torch
import torch.nn.functional as F

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.losses import token_nll
from hale_llm.nn.looped_trm import HaltingPolicy, ParameterFreeRMSNorm, WeightEMA
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_trm"
VOCAB, S, D = 40, 12, 32


def _cfg(ffn="mlp", n=2, T=2, n_sup=3, layers=2, exploration=0.0, ema=False):
    cfg = load_config("configs/autoregressive_moe_trm/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.moe_hidden_dim, m.moe_router, m.ffn_type = D, 4, 64, 48, "topk", ffn
    m.n_layers, m.trm_latent_steps, m.trm_recursions, m.trm_supervision_steps = layers, n, T, n_sup
    m.trm_halt_exploration_prob, m.trm_ema = exploration, ema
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


def _record_net_calls(model):
    """Record, for every call of the shared network, whether autograd was recording."""
    calls = []
    model.backbone.net.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    return calls


# ----------------------------------------------------------------------------- config and registry
def test_the_nano_config_loads_with_the_paper_settings():
    cfg = load_config("configs/autoregressive_moe_trm/nano.yaml")
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.n_layers == 2 and not m.tie_embeddings
    assert (m.trm_latent_steps, m.trm_recursions, m.trm_supervision_steps) == (6, 3, 16)
    assert m.trm_halt_exploration_prob == 0.1 and m.trm_halt_loss_weight == 0.5 and m.trm_ema_rate == 0.999


def test_the_variant_loss_collate_and_sampler_are_registered():
    assert get_variant(VARIANT).__name__ == "TinyRecursiveLM"
    assert get_loss(VARIANT).__name__ == "trm_loss"
    assert get_collate(VARIANT).__name__ == "collate_autoregressive"
    assert get_sampler(VARIANT).__name__ == "sample_autoregressive"


@pytest.mark.parametrize("field,value", [
    ("trm_latent_steps", 0), ("trm_recursions", 0), ("trm_supervision_steps", 0), ("trm_eval_supervision_steps", 0),
    ("trm_halt_exploration_prob", 1.5), ("trm_halt_loss_weight", -1.0), ("trm_norm_eps", 0.0), ("trm_ema_rate", 1.0),
])
def test_the_config_rejects_bad_trm_settings(field, value):
    cfg = load_config("configs/autoregressive_moe_trm/nano.yaml")
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


# ----------------------------------------------------------------------------- shapes, architecture, initialisation
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_logits_have_the_right_shape_for_both_feed_forward_types(ffn):
    model = _model(ffn=ffn).eval()
    with torch.no_grad():
        assert model({"input_ids": _ids()}).shape == (3, S, VOCAB)
    assert model.uses_moe == (ffn == "moe")


def test_there_is_one_network_and_its_size_does_not_grow_with_the_recursion_counts():
    small, big = _model(n=1, T=1, n_sup=1), _model(n=6, T=3, n_sup=16)
    assert len(small.backbone.layers) == 2
    assert sum(p.numel() for p in small.parameters()) == sum(p.numel() for p in big.parameters())


def test_the_initialisation_follows_the_official_code():
    bb = _model().backbone
    assert torch.equal(bb.halting.gate.weight, torch.zeros_like(bb.halting.gate.weight))
    assert bb.halting.gate.bias.item() == -5.0
    assert bb.token_emb.weight.std().item() == pytest.approx(1 / math.sqrt(D), rel=0.1)
    assert bb.lm_head.weight.std().item() == pytest.approx(1 / math.sqrt(D), rel=0.1)  # LeCun normal
    assert bb.token_emb.weight.abs().max().item() <= 2 / math.sqrt(D) * 1.2  # truncated at 2 std (corrected std)
    # y_init / z_init: fixed std-1 vectors, saved with the model.
    state = _model().state_dict()
    assert "backbone.y_init" in state and "backbone.z_init" in state
    assert not torch.equal(bb.y_init, bb.z_init)


def test_the_blocks_are_post_norm_with_a_parameter_free_rms_norm():
    block = _model().backbone.layers[0]
    assert isinstance(block.attn_norm, ParameterFreeRMSNorm) and not list(block.attn_norm.parameters())
    out = block(torch.randn(2, S, D) * 7, torch.arange(S))
    assert torch.allclose(out.pow(2).mean(-1), torch.ones(2, S), atol=1e-4)  # the output of a block has unit RMS


# ----------------------------------------------------------------------------- the recursion
def _reference_logits(model, ids, steps):
    """The paper's pseudocode written out by hand: n latent updates then one answer update, T times, N_sup steps."""
    bb = model.backbone
    positions = torch.arange(ids.size(1))

    def net(state, injection):
        h = state + injection
        for block in bb.net.layers:
            h = block(h, positions, None, None)
        return h

    with torch.no_grad():
        x = bb.token_emb(ids) * math.sqrt(D)
        y = bb.y_init.expand_as(x)
        z = bb.z_init.expand_as(x)
        for _ in range(steps):
            for _ in range(bb.recursions):
                for _ in range(bb.latent_steps):
                    z = net(z, x + y)
                y = net(y, z)
        return bb.lm_head(y)


@pytest.mark.parametrize("steps", [1, 3])
def test_eval_logits_equal_the_hand_written_pseudocode(steps):
    model = _model(n_sup=steps).eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(model({"input_ids": ids}), _reference_logits(model, ids, steps), atol=1e-5)


@pytest.mark.parametrize("steps", [0, -1])
def test_a_non_positive_number_of_supervision_steps_is_refused(steps):
    model = _model().eval()
    with torch.no_grad(), pytest.raises(ValueError, match="supervision_steps"):
        model({"input_ids": _ids(), "supervision_steps": steps})


def test_supervision_steps_in_the_batch_override_the_evaluation_depth():
    model = _model(n_sup=2).eval()
    ids = _ids()
    with torch.no_grad():
        default, forced = model({"input_ids": ids}), model({"input_ids": ids, "supervision_steps": 4})
    assert not torch.allclose(default, forced) and torch.allclose(forced, _reference_logits(model, ids, 4), atol=1e-5)


@pytest.mark.parametrize("n,T", [(2, 3), (1, 1), (3, 2)])
def test_only_the_last_recursion_of_each_supervision_step_records_a_gradient(n, T):
    n_sup = 3
    model = _model(n=n, T=T, n_sup=n_sup).train()
    calls = _record_net_calls(model)
    get_loss(VARIANT)(model, _batch(_ids()))
    one_step = [False] * ((T - 1) * (n + 1)) + [True] * (n + 1)
    assert calls == one_step * n_sup


def test_the_carry_is_detached_between_supervision_steps():
    model = _model(n_sup=3).train()
    seen = []
    original = model.backbone.latent_recursion

    def spy(x, y, z, mask_args):
        seen.append((y.requires_grad, z.requires_grad))
        return original(x, y, z, mask_args)

    model.backbone.latent_recursion = spy
    get_loss(VARIANT)(model, _batch(_ids()))
    # Every recursion (T per step, 3 steps) starts from a state with no graph: the carry or a no-grad recursion's output.
    assert seen == [(False, False)] * (model.backbone.recursions * 3)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_deep_supervision_gradient_equals_one_backward_per_step_as_in_the_pseudocode(ffn):
    """Paper Fig. 3 with one optimizer step: the sum of plain per-step backwards == our (checkpointed) single backward."""
    n_sup = 3
    model = _model(ffn=ffn, n_sup=n_sup).train()  # halting bias -5 and no exploration: no position halts early
    batch = _batch(_ids(seed=2))
    get_loss(VARIANT)(model, batch).backward()
    got = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    reference = _model(ffn=ffn, n_sup=n_sup).train()
    reference.load_state_dict(model.state_dict())
    bb, labels = reference.backbone, batch["labels"]
    positions = torch.arange(S)

    balance_calls = []  # MoE balancing loss of every gradient-recording call of the current step

    def net(state, injection):
        h = state + injection
        for block in bb.net.layers:
            h = block(h, positions, torch.zeros(3, S, dtype=torch.bool), None)
        if torch.is_grad_enabled():
            balance_calls.append(auxiliary_loss(bb.net))
        return h

    def latent(x, y, z):
        for _ in range(bb.latent_steps):
            z = net(z, x + y)
        return net(y, z), z

    y = z = None
    for step in range(n_sup):
        x = bb.token_emb(batch["input_ids"]) * math.sqrt(D)
        if step == 0:
            y, z = bb.y_init.expand_as(x), bb.z_init.expand_as(x)
        with torch.no_grad():
            for _ in range(bb.recursions - 1):
                y, z = latent(x, y, z)
        balance_calls.clear()
        y, z = latent(x, y, z)
        logits, q = bb.lm_head(y), bb.halting.gate(y).squeeze(-1)
        valid = labels != -100
        ce = F.cross_entropy(logits[valid], labels[valid])
        bce = F.binary_cross_entropy_with_logits(q[valid], (logits.argmax(-1) == labels)[valid].float())
        step_loss = ce + 0.5 * bce
        if ffn == "moe":
            step_loss = step_loss + reference.cfg.model.moe_aux_loss_coef * torch.stack(balance_calls).mean()
        (step_loss / n_sup).backward()  # one plain backward per supervision step
        y, z = y.detach(), z.detach()
    want = {k: p.grad.clone() for k, p in reference.named_parameters() if p.grad is not None}
    assert got.keys() == want.keys()
    assert all(torch.allclose(got[k], want[k], atol=1e-5) for k in got), [k for k in got if not torch.allclose(got[k], want[k], atol=1e-5)]


# ----------------------------------------------------------------------------- halting
def test_the_halting_loss_is_the_bce_against_whether_the_predicted_token_is_right():
    model = _model(n_sup=1).train()
    torch.manual_seed(3)
    with torch.no_grad():  # a non-trivial halting head
        model.backbone.halting.gate.weight.normal_()
        model.backbone.halting.gate.bias.zero_()
    batch = _batch(_ids(seed=4))
    loss = get_loss(VARIANT)(model, batch)
    bb = model.backbone
    # Recompute the heads from the same single step, by hand.
    with torch.no_grad():
        mask_args = bb.mask_args(batch["input_ids"], batch["attention_mask"])
        x = bb.embed(batch["input_ids"])
        y, z = bb.deep_recursion(x, *bb.initial_carry(x), mask_args)
        logits, q = bb.logits(y), bb.halt_logits(y)
        valid = batch["labels"] != -100
        target = (logits.argmax(-1) == batch["labels"]).float()
        expected_halt = F.binary_cross_entropy_with_logits(q[valid], target[valid])
        expected_ce = token_nll(logits, batch["labels"], ignore_index=-100)
    assert float(model.loss_parts["trm_halt_loss"]) == pytest.approx(float(expected_halt), rel=1e-5)
    assert loss.item() == pytest.approx(float(expected_ce + 0.5 * expected_halt), rel=1e-5)


def test_the_halting_policy_follows_the_official_rule():
    q = torch.tensor([[1.0, -1.0, 0.0]])
    torch.manual_seed(0)
    assert HaltingPolicy(1, 0.5).halted(q, 1).all()  # a single step: always halted
    assert HaltingPolicy(4, 0.0).halted(q, 1).tolist() == [[True, False, False]]  # q > 0 halts (strictly)
    assert HaltingPolicy(4, 0.0).halted(q, 4).all()  # the last step always halts
    assert not HaltingPolicy(4, 1.0).halted(q, 1).any()  # exploration: a minimum of at least 2 steps
    assert HaltingPolicy(4, 1.0).halted(q, 4).all()  # ... which never exceeds N_sup


def test_training_stops_early_once_every_position_halts():
    model = _model(n_sup=5).train()
    calls = _record_net_calls(model)
    with torch.no_grad():
        model.backbone.halting.gate.bias.fill_(5.0)  # q > 0 everywhere: halt after the first step
    get_loss(VARIANT)(model, _batch(_ids()))
    per_step = model.backbone.recursions * (model.backbone.latent_steps + 1)
    assert float(model.loss_parts["trm_supervision_steps"]) == 1 and len(calls) == per_step
    with torch.no_grad():
        model.backbone.halting.gate.bias.fill_(-5.0)  # never confident: all N_sup steps
    get_loss(VARIANT)(model, _batch(_ids()))
    assert float(model.loss_parts["trm_supervision_steps"]) == 5


def test_evaluation_never_halts_and_ignores_the_halting_head():
    model = _model(n_sup=3).eval()
    ids = _ids()
    with torch.no_grad():
        before = model({"input_ids": ids})
        model.backbone.halting.gate.bias.fill_(5.0)
        assert torch.equal(before, model({"input_ids": ids}))


# ----------------------------------------------------------------------------- causality and determinism
def _assert_same_past(ffn, before, after, dense_atol):
    """The past is unchanged, to float rounding. Dense: ``dense_atol`` (1e-6 at equal shapes; 1e-5 when the length
    changes, since attention kernels of another shape round differently and 2 x 21 post-norm passes amplify it). MoE:
    each expert sees a different token set when the text changes, so matmul shapes and summation order change (observed
    ~5e-5); a real leak moves logits by O(1), so MoE uses a loose atol AND identical argmax at every position."""
    assert torch.equal(before.argmax(-1), after.argmax(-1))
    atol = dense_atol if ffn == "mlp" else 1e-3
    assert torch.allclose(before, after, atol=atol), float((before - after).abs().max())


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_position_never_sees_later_tokens(ffn):
    model = _model(ffn=ffn, n_sup=2).eval()
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    _assert_same_past(ffn, la[:, :7], lb[:, :7], dense_atol=1e-6)
    assert (la[:, 8:] - lb[:, 8:]).abs().max() > 1e-2  # the future really changed the later logits


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_logits_of_a_prefix_do_not_change_when_tokens_are_appended(ffn):
    model = _model(ffn=ffn, n_sup=2).eval()
    ids = _ids(1, seed=4)
    with torch.no_grad():
        _assert_same_past(ffn, model({"input_ids": ids[:, :6]}), model({"input_ids": ids})[:, :6], dense_atol=1e-5)


def test_evaluation_is_deterministic():
    model = _model().eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_the_document_mask_reaches_the_shared_network():
    model = _model(n_sup=2).eval()
    ids = _ids(1, seed=5)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    other = ids.clone()
    other[:, :6] = (other[:, :6] + 1) % VOCAB
    with torch.no_grad():
        a, b = model({"input_ids": ids, "document_ids": docs}), model({"input_ids": other, "document_ids": docs})
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5)


# ----------------------------------------------------------------------------- MoE balancing across recursions
def test_the_moe_balancing_loss_is_averaged_over_every_gradient_call():
    model = _model(ffn="moe", n=2, T=2, n_sup=2).train()
    per_call = []
    model.backbone.net.register_forward_hook(
        lambda module, *_: per_call.append(auxiliary_loss(module).detach()) if torch.is_grad_enabled() else None
    )
    loss = get_loss(VARIANT)(model, _batch(_ids()))
    assert len(per_call) == 2 * (2 + 1)  # N_sup x (n + 1) gradient calls
    expected = torch.stack(per_call).mean()  # every step has n + 1 calls, so the mean of step means = mean of all calls
    assert torch.allclose(model.backbone.moe_balance_loss.detach(), torch.stack(per_call[3:]).mean())  # last step's calls
    assert not torch.allclose(expected, per_call[-1])  # differs from what reading the last call alone would give
    assert float(model.loss_parts["trm_moe_balance_loss"]) == pytest.approx(float(expected))
    lm_and_halt = model.loss_parts["ntp_loss"] + 0.5 * model.loss_parts["trm_halt_loss"]
    assert loss.item() == pytest.approx(float(lm_and_halt + model.cfg.model.moe_aux_loss_coef * expected), rel=1e-5)
    loss.backward()
    router = model.backbone.layers[0].ffn.router
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in router.parameters())


def test_the_balancing_loss_is_zero_for_the_dense_net_and_in_evaluation():
    dense = _model(ffn="mlp").train()
    get_loss(VARIANT)(dense, _batch(_ids()))
    assert float(dense.backbone.moe_balance_loss) == 0.0
    moe = _model(ffn="moe").eval()
    moe.backbone.reset_balance_loss()
    with torch.no_grad():
        moe({"input_ids": _ids()})
    assert float(moe.backbone.moe_balance_loss) == 0.0


# ----------------------------------------------------------------------------- stable-max loss and EMA
def test_the_stablemax_token_loss_matches_the_official_formula():
    logits, targets = torch.randn(2, 5, 7), torch.randint(0, 7, (2, 5))
    targets[0, 0] = -100
    s = torch.where(logits < 0, 1 / (1 - logits), logits + 1)
    expected = -torch.log(s / s.sum(-1, keepdim=True)).gather(-1, targets.clamp_min(0)[..., None]).squeeze(-1)
    expected[0, 0] = 0.0
    assert torch.allclose(token_nll(logits, targets, ignore_index=-100, reduction="none", loss_type="stablemax"), expected, atol=1e-6)


def test_the_model_trains_with_the_stablemax_loss():
    model = _model().train()
    model.cfg.train.loss_type = "stablemax"
    loss = get_loss(VARIANT)(model, _batch(_ids()))
    loss.backward()
    assert torch.isfinite(loss)


def test_the_weight_ema_follows_the_official_update_and_is_used_for_evaluation():
    model = _model(ema=True)
    bb = model.backbone
    before = {k: v.clone() for k, v in model.ema.shadow_parameters().items()}
    # A real optimizer step (SGD, lr 1, gradient -1: every weight +1) triggers the EMA update through the step hook.
    optimizer = torch.optim.SGD(bb.parameters(), lr=1.0)
    for p in bb.parameters():
        p.grad = -torch.ones_like(p)
    optimizer.step()
    shadow = model.ema.shadow_parameters()
    for name, p in bb.named_parameters():
        assert torch.allclose(shadow[name], 0.999 * before[name] + 0.001 * p, atol=1e-6), name
    ids = _ids()
    model.eval()
    with torch.no_grad():
        ema_logits, raw_logits = model({"input_ids": ids}), bb(ids)
    assert not torch.allclose(ema_logits, raw_logits)
    # The shadows are part of the checkpoint, so a reloaded model evaluates with the same averaged weights.
    fresh = _model(seed=9, ema=True).eval()
    fresh.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(fresh({"input_ids": ids}), ema_logits)


def test_an_optimizer_split_in_two_folds_every_weight_in_exactly_once_and_unrelated_optimizers_do_nothing():
    """Muon is a Muon + AdamW pair of inner optimizers: each must fold in only its own parameters."""
    model = _model(ema=True)
    params = list(model.backbone.parameters())
    first, second = torch.optim.SGD(params[::2], lr=1.0), torch.optim.SGD(params[1::2], lr=1.0)
    other = torch.nn.Linear(3, 3)
    torch.optim.SGD(other.parameters(), lr=1.0).step()  # another model's optimizer: no effect on this EMA
    before = {k: v.clone() for k, v in model.ema.shadow_parameters().items()}
    for p in params:
        p.grad = -torch.ones_like(p)
    first.step()
    second.step()
    shadow = model.ema.shadow_parameters()
    for name, p in model.backbone.named_parameters():
        assert torch.allclose(shadow[name], 0.999 * before[name] + 0.001 * p, atol=1e-6), name


def test_the_ema_is_not_counted_as_parameters():
    assert sum(p.numel() for p in _model(ema=True).parameters()) == sum(p.numel() for p in _model().parameters())
    with pytest.raises(ValueError):
        WeightEMA(torch.nn.Linear(2, 2), rate=1.0)


# ----------------------------------------------------------------------------- building, training, generation
def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    cfg = _cfg(ffn="moe")
    with torch.device("meta"):
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    assert sum(p.numel() for p in model.parameters()) > 0


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_few_optimizer_steps_on_a_fixed_batch_lower_the_loss(ffn):
    model = _model(ffn=ffn, exploration=0.1).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = _batch(_ids(4, seed=11))
    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        loss = get_loss(VARIANT)(model, batch)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]
    names = {n.split(".")[1] for n, p in model.named_parameters() if p.grad is not None}
    assert {"token_emb", "net", "lm_head", "halting"} <= names


def _train_cfg(tmp_path, steps=40, ema=False, ffn="mlp"):
    cfg = _cfg(ffn=ffn, n=2, T=2, n_sup=3, exploration=0.1, ema=ema)
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = steps, None, 4, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "run" / "model.pt")
    cfg.train.lean.save_every, cfg.train.lean.eval_every, cfg.train.lean.keep_best = 0, 0, 0
    cfg.train.lean.warmup_steps, cfg.train.lean.compile, cfg.train.lean.precision = 2, False, "fp32"
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.set_context_window(16)
    return cfg


@pytest.mark.parametrize("ffn,ema", [("mlp", False), ("moe", True)])
def test_the_lean_trainer_trains_the_trm_and_the_loss_falls(ffn, ema, tiny_tokenizer, tmp_path):
    """Integration: deep supervision inside one optimizer step, halting, the EMA hook, checkpoint reload."""
    from hale_llm.training.lean_trainer import train_lean

    cfg = _train_cfg(tmp_path, ema=ema, ffn=ffn)
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]
    state = torch.load(cfg.train.checkpoint_path, weights_only=False)["model_state_dict"]
    assert "backbone.y_init" in state and any(k.startswith("ema.") for k in state) == ema
    fresh = get_variant(VARIANT)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)  # strict


def test_generation_produces_new_tokens(tiny_tokenizer):
    model = _model()
    out = get_sampler(VARIANT)(model, tiny_tokenizer, torch.tensor([[5, 6, 7]]), max_new_tokens=4)
    assert out.shape[0] == 1 and 4 <= out.shape[1] <= 7 and torch.equal(out[:, :3], torch.tensor([[5, 6, 7]]))
