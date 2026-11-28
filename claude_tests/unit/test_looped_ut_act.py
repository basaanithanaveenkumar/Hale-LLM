"""The Universal Transformer with ACT (autoregressive_moe_ut_act): halting arithmetic, timing signals, the loop, losses."""

import math

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_ut_act.loss import ut_act_loss
from hale_llm.nn.looped_ut_act import ActHaltingTracker, HaltingUnit, StepTimingSignal, timing_signal_1d
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.optim.parameter_groups import is_hidden_matrix
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_ut_act"
CONFIG = "configs/autoregressive_moe_ut_act/nano.yaml"
VOCAB, S, D = 40, 12, 32


def _cfg(prelude=0, recurrent=1, coda=0, max_steps=6, ffn="mlp", act_type="basic", position="timing", step="learned"):
    cfg = load_config(CONFIG)
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = D, 4, 64, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.n_layers = prelude + recurrent + coda
    m.ut_prelude_layers, m.ut_recurrent_layers, m.ut_coda_layers = prelude, recurrent, coda
    m.ut_act_max_steps, m.ut_act_type, m.ut_position_signal, m.ut_step_signal = max_steps, act_type, position, step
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


# ----------------------------------------------------------------------------- the halting arithmetic
def _t2t_reference(ps, threshold, max_steps):
    """The t2t while_loop arithmetic for ONE position, in plain Python floats."""
    hp = rem = n = 0.0
    weights = []
    for p in ps:
        if not (hp < threshold and n < max_steps):
            break
        running = 1.0 if hp < 1.0 else 0.0
        halted = (1.0 if hp + p * running > threshold else 0.0) * running
        running = (1.0 if hp + p * running <= threshold else 0.0) * running
        hp += p * running
        rem += halted * (1 - hp)
        hp += halted * rem
        n += running + halted
        weights.append(p * running + halted * rem)
    return weights, hp, rem, n


@pytest.mark.parametrize("seed", range(6))
def test_the_tracker_matches_the_t2t_arithmetic_position_by_position(seed):
    torch.manual_seed(seed)
    threshold, max_steps = 0.99, 5
    ps = torch.rand(max_steps, 4, 7) * 0.6  # [steps, B, S], small enough that some positions never halt
    tracker = ActHaltingTracker(4, 7, threshold, max_steps, "cpu")
    got = []
    for step in range(max_steps):
        if not tracker.should_continue():
            break
        got.append(tracker.update(ps[step]))
    for b in range(4):
        for s in range(7):
            weights, hp, rem, n = _t2t_reference(ps[:, b, s].tolist(), threshold, max_steps)
            assert [float(w[b, s]) for w in got[: len(weights)]] == pytest.approx(weights, abs=1e-6)
            assert all(float(w[b, s]) == 0.0 for w in got[len(weights):])  # halted: weight 0, output frozen
            assert float(tracker.halting_probability[b, s]) == pytest.approx(hp, abs=1e-6)
            assert float(tracker.remainders[b, s]) == pytest.approx(rem, abs=1e-6)
            assert float(tracker.n_updates[b, s]) == n


def test_a_halted_position_has_update_weights_summing_to_one_and_gets_no_more_weight():
    tracker = ActHaltingTracker(1, 3, 0.99, 10, "cpu")
    ps = [torch.tensor([[0.5, 0.995, 0.3]])] * 4
    weights = [tracker.update(p) for p in ps]
    total = torch.stack(weights).sum(0)[0]
    assert total.tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    # position 1 halts at the first step with the whole mass as its remainder (R = 1 - 0)
    assert weights[0][0, 1] == pytest.approx(1.0) and all(float(w[0, 1]) == 0.0 for w in weights[1:])
    # position 0: 0.5 then 0.5 + 0.5 > 0.99 -> halts at step 2 with remainder 0.5
    assert [float(w[0, 0]) for w in weights] == pytest.approx([0.5, 0.5, 0.0, 0.0])
    assert tracker.n_updates[0].tolist() == [2.0, 1.0, 4.0]
    assert tracker.remainders[0].tolist() == pytest.approx([0.5, 1.0, 1 - 0.9], abs=1e-6)


def test_a_position_that_never_halts_stops_at_max_steps_without_a_remainder_like_t2t():
    tracker = ActHaltingTracker(1, 1, 0.99, 3, "cpu")
    steps = 0
    while tracker.should_continue():
        tracker.update(torch.tensor([[0.1]]))
        steps += 1
    assert steps == 3 and float(tracker.n_updates) == 3 and float(tracker.remainders) == 0.0
    assert float(tracker.ponder_cost()) == pytest.approx(3.0)


def test_the_ponder_cost_is_the_mean_of_n_updates_plus_remainders_and_has_a_gradient_through_the_remainders():
    p = torch.full((1, 2), 0.6, requires_grad=True)
    tracker = ActHaltingTracker(1, 2, 0.99, 5, "cpu")
    tracker.update(p)
    tracker.update(p)  # 0.6 + 0.6 > 0.99: both halt at step 2 with R = 0.4
    cost = tracker.ponder_cost()
    assert float(cost.detach()) == pytest.approx(2.4)
    cost.backward()
    assert p.grad[0].tolist() == pytest.approx([-0.5, -0.5])  # d mean(N + 1 - p) / dp


# ----------------------------------------------------------------------------- the halting unit and the timing signals
def test_the_halting_unit_starts_at_the_bias_and_is_a_sigmoid_of_a_dot_product():
    unit = HaltingUnit(8, bias_init=1.0)
    x = torch.randn(2, 3, 8)
    assert torch.allclose(unit(torch.zeros(2, 3, 8)), torch.full((2, 3), torch.sigmoid(torch.tensor(1.0)).item()))
    assert torch.allclose(unit(x), torch.sigmoid(x @ unit.weight + unit.bias))
    assert float(unit.weight.detach().abs().max()) <= math.sqrt(3 / 8)  # uniform_unit_scaling


def test_the_timing_signal_is_t2t_sines_then_cosines():
    signal = timing_signal_1d(5, 6)
    inv = torch.tensor([1.0, 1e4 ** (-1 / 2), 1e4 ** (-2 / 2)])  # log increment = ln(1e4) / (3 - 1)
    for pos in range(5):
        expected = torch.cat([torch.sin(pos * inv), torch.cos(pos * inv)])
        assert torch.allclose(signal[pos], expected, atol=1e-6)
    assert timing_signal_1d(3, 5)[:, -1].abs().sum() == 0  # odd width: zero padded


def test_the_learned_step_signal_is_a_4d_t2t_variable_scaled_by_sqrt_d_and_the_sinusoid_one_is_the_timing_table():
    learned = StepTimingSignal(16, 4, "learned")
    assert learned.layer_embedding.shape == (4, 1, 1, 16)
    assert torch.allclose(learned(2), learned.layer_embedding[2, 0, 0] * 4.0)
    assert torch.allclose(StepTimingSignal(16, 4, "sinusoid")(3), timing_signal_1d(4, 16)[3])
    assert StepTimingSignal(16, 4, "none")(0) is None
    with pytest.raises(IndexError):
        learned(4)


# ----------------------------------------------------------------------------- the model against an independent reference
def _reference_logits(model, ids):
    """The t2t loop written out: carried state = block output of every position; output = ACT-weighted mix."""
    bb = model.backbone
    m = model.cfg.model
    with torch.no_grad():
        B, L = ids.shape
        pos = torch.arange(L)
        signal = timing_signal_1d(L, D)
        x = bb.token_emb(ids) * math.sqrt(D)
        if len(bb.prelude):
            x = x + signal
            for block in bb.prelude:
                x = block(x, pos, None, None)
        state, previous = x, torch.zeros_like(x)
        hp, rem, n = torch.zeros(B, L), torch.zeros(B, L), torch.zeros(B, L)
        thr = 1 - m.ut_act_epsilon
        for step in range(m.ut_act_max_steps):
            if not bool(((hp < thr) & (n < m.ut_act_max_steps)).any()):
                break
            state = state + signal + bb.step_signal.layer_embedding[step, 0, 0] * math.sqrt(D)
            p = torch.sigmoid(state @ bb.halting.weight + bb.halting.bias)
            run = (hp < 1).float()
            halted = (hp + p * run > thr).float() * run
            run = (hp + p * run <= thr).float() * run
            hp = hp + p * run
            rem = rem + halted * (1 - hp)
            hp = hp + halted * rem
            n = n + run + halted
            w = (p * run + halted * rem)[..., None]
            out = state
            for block in bb.recurrent:
                out = block(out, pos, None, None)
            previous = out * w + previous * (1 - w) if m.ut_act_type == "basic" else out * w + previous
            state = out
        h = previous
        if len(bb.coda):
            h = h + signal
            for block in bb.coda:
                h = block(h, pos, None, None)
        return bb.lm_head(bb.norm(h)), n


@pytest.mark.parametrize("act_type", ["basic", "accumulated"])
@pytest.mark.parametrize("split", [(0, 1, 0), (1, 2, 1)])
def test_eval_logits_equal_the_hand_written_t2t_loop(act_type, split):
    prelude, recurrent, coda = split
    model = _model(prelude=prelude, recurrent=recurrent, coda=coda, act_type=act_type).eval()
    with torch.no_grad():  # spread the halting over several steps
        model.backbone.halting.weight.mul_(0.3)
        model.backbone.halting.bias.fill_(-1.0)
    ids = _ids()
    with torch.no_grad():
        got = model({"input_ids": ids})
    want, n_updates = _reference_logits(model, ids)
    assert torch.allclose(got, want, atol=1e-5)
    assert torch.equal(model.backbone.ponder_time, n_updates) and len(set(n_updates.flatten().tolist())) > 1


def test_when_every_position_halts_at_the_first_step_one_block_pass_is_the_whole_model():
    model = _model(max_steps=8).eval()
    calls = []
    model.backbone.recurrent[0].register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        model.backbone.halting.bias.fill_(50.0)  # p ~ 1 > 0.99 everywhere
        model({"input_ids": _ids()})
    assert len(calls) == 1 and bool((model.backbone.ponder_time == 1).all())


def test_a_position_that_halted_keeps_its_output_while_other_positions_keep_running():
    """Frozen output via the update weights: a position that halts at step 1 keeps exactly its step-1 block output."""
    model = _model(max_steps=6, step="none").eval()
    with torch.no_grad():
        model.backbone.halting.weight.mul_(0.0)
        model.backbone.halting.bias.fill_(-1.0)  # p = sigmoid(-1) = 0.27 everywhere ...
    ids = _ids(1)
    original = model.backbone._halting_probability

    def first_position_halts_now(state):
        p = original(state)
        p[:, 0] = 0.999  # ... except position 0, which halts at the first step
        return p

    model.backbone._halting_probability = first_position_halts_now
    with torch.no_grad():
        long = model.backbone.encode(ids)
    # 0.27 + 0.27 + 0.27 = 0.81, + 0.27 > 0.99: the other positions halt at step 4, so the loop runs 4 steps.
    assert model.backbone.ponder_time[0, 0] == 1 and bool((model.backbone.ponder_time[0, 1:] == 4).all())
    # The output of position 0 is the block output of step 1 (weight 1), whatever the later steps do.
    with torch.no_grad():
        x = model.backbone.token_emb(ids) * math.sqrt(D) + timing_signal_1d(S, D)
        step_one = model.backbone.recurrent[0](x, torch.arange(S), None, None)
        want = model.backbone.norm(step_one)[:, 0]
    assert torch.allclose(long[:, 0], want, atol=1e-5)


def test_the_parameter_count_does_not_depend_on_the_number_of_steps_except_the_step_table():
    small, big = _model(max_steps=2), _model(max_steps=20)
    extra = sum(p.numel() for p in big.parameters()) - sum(p.numel() for p in small.parameters())
    assert extra == 18 * D  # only the learned step embedding grows
    assert len(small.backbone.layers) == 1


# ----------------------------------------------------------------------------- causality and determinism
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
@pytest.mark.parametrize("position", ["timing", "model"])
def test_a_position_never_sees_later_tokens_and_prefix_logits_do_not_change_when_tokens_are_appended(position, ffn):
    model = _model(position=position, prelude=1, recurrent=1, coda=1, ffn=ffn).eval()
    with torch.no_grad():
        model.backbone.halting.weight.mul_(0.3)
        model.backbone.halting.bias.fill_(-1.0)
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
        short = model({"input_ids": a[:, :5]})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])
    assert torch.allclose(short, la[:, :5], atol=1e-5)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_sequence_gives_the_same_logits_alone_or_in_a_batch_with_others(ffn):
    """The batch keeps looping while any position runs; halted positions must not be affected by that."""
    model = _model(ffn=ffn).eval()
    ids = _ids(4, seed=11)
    with torch.no_grad():
        batched = model({"input_ids": ids})
        for row in range(4):
            assert torch.allclose(batched[row : row + 1], model({"input_ids": ids[row : row + 1]}), atol=1e-5)


def test_evaluation_is_deterministic():
    model = _model(ffn="moe").eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_padding_and_document_masks_reach_the_recurrent_block():
    model = _model().eval()
    ids = _ids(1, seed=5)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    other = ids.clone()
    other[:, :6] = (other[:, :6] + 1) % VOCAB
    with torch.no_grad():
        a = model({"input_ids": ids, "document_ids": docs})
        b = model({"input_ids": other, "document_ids": docs})
        plain = model({"input_ids": ids})
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5) and not torch.allclose(a[:, 6:], plain[:, 6:])


# ----------------------------------------------------------------------------- losses
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_training_loss_is_nll_plus_ponder_plus_moe_balance_and_eval_is_plain_nll(ffn):
    model = _model(ffn=ffn).train()
    batch = _batch(_ids(4, seed=8))
    torch.manual_seed(0)
    loss = get_loss(VARIANT)(model, batch)
    bb, m = model.backbone, model.cfg.model
    logits = model(batch)  # same weights, deterministic routing with topk -> same nll, ponder and balance
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), batch["labels"][:, :-1].reshape(-1))
    want = nll + m.ut_act_loss_weight * bb.ponder_cost + (m.moe_aux_loss_coef * bb.moe_balance_loss if ffn == "moe" else 0)
    assert torch.allclose(loss, want, atol=1e-5)
    assert (float(bb.moe_balance_loss.detach()) > 0) == (ffn == "moe")
    model.eval()
    with torch.no_grad():
        assert torch.allclose(get_loss(VARIANT)(model, batch), torch.nn.functional.cross_entropy(
            model(batch)[:, :-1].reshape(-1, VOCAB), batch["labels"][:, :-1].reshape(-1)), atol=1e-5)


def test_the_moe_balancing_loss_covers_every_step_not_only_the_last_one():
    model = _model(ffn="moe", prelude=1, recurrent=1, coda=1, max_steps=5).train()
    with torch.no_grad():
        model.backbone.halting.weight.mul_(0.0)
        model.backbone.halting.bias.fill_(-2.0)  # p = 0.12: every position runs all 5 steps
    per_step = []
    block = model.backbone.recurrent[0]
    block.register_forward_hook(lambda *_: per_step.append(auxiliary_loss(block).detach()))
    prelude, coda = [], []
    model.backbone.prelude[0].register_forward_hook(lambda mod, *_: prelude.append(auxiliary_loss(mod).detach()))
    model.backbone.coda[0].register_forward_hook(lambda mod, *_: coda.append(auxiliary_loss(mod).detach()))
    model(_batch(_ids(4, seed=9)))
    assert len(per_step) == 5 and len(set(round(float(x), 6) for x in per_step)) > 1  # really different per step
    want = prelude[0] + coda[0] + torch.stack(per_step).mean()
    assert torch.allclose(model.backbone.moe_balance_loss, want, atol=1e-6)
    assert not torch.allclose(model.backbone.moe_balance_loss, prelude[0] + coda[0] + per_step[-1])
    assert model.backbone.moe_balance_loss.requires_grad


def test_every_parameter_family_gets_a_gradient_including_the_halting_unit_and_step_table():
    model = _model(prelude=1, recurrent=1, coda=1).train()
    with torch.no_grad():
        model.backbone.halting.bias.fill_(-1.0)
    get_loss(VARIANT)(model, _batch(_ids(6, seed=8))).backward()
    names = {".".join(n.split(".")[1:3]) for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert {"halting.weight", "halting.bias", "step_signal.layer_embedding", "token_emb.weight"} <= names
    assert any(n.startswith("prelude") for n in names) and any(n.startswith("recurrent") for n in names)
    assert any(n.startswith("coda") for n in names)


def test_random_act_type_runs_and_trains():
    model = _model(act_type="random").train()
    loss = get_loss(VARIANT)(model, _batch(_ids()))
    loss.backward()
    assert torch.isfinite(loss)


# ----------------------------------------------------------------------------- config, registries, optimizer groups
def test_the_nano_config_loads_and_builds_the_pure_ut_with_moe():
    cfg = load_config(CONFIG)
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.n_layers == 1
    assert (m.ut_prelude_layers, m.ut_recurrent_layers, m.ut_coda_layers) == (0, 1, 0)
    assert (m.ut_act_epsilon, m.ut_act_halting_bias_init, m.ut_act_loss_weight) == (0.01, 1.0, 0.01)
    assert (m.ut_act_type, m.ut_position_signal, m.ut_step_signal) == ("basic", "timing", "learned")
    cfg.set_context_window(S)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    assert model.uses_moe and len(model.backbone.layers) == 1


def test_the_registries_know_the_variant():
    assert get_variant(VARIANT).__name__ == "UniversalTransformerACTLM"
    assert get_loss(VARIANT) is ut_act_loss
    assert get_collate(VARIANT) is collate_autoregressive
    assert get_sampler(VARIANT) is sample_autoregressive


@pytest.mark.parametrize(
    "field,value",
    [("ut_act_epsilon", 0.0), ("ut_act_epsilon", 1.0), ("ut_act_max_steps", 0), ("ut_act_loss_weight", -1.0),
     ("ut_recurrent_layers", 0), ("ut_prelude_layers", -1)],
)
def test_the_config_rejects_bad_ut_settings(field, value):
    cfg = load_config(CONFIG)
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_a_layer_split_that_does_not_add_up_to_n_layers_is_refused():
    cfg = _cfg(prelude=1, recurrent=1, coda=1)
    cfg.model.n_layers = 5
    with pytest.raises(ValueError, match="n_layers"):
        get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


def test_the_halting_unit_and_the_step_table_stay_on_adamw():
    flags = {n: is_hidden_matrix(n, p) for n, p in _model().named_parameters()}
    assert not flags["backbone.halting.weight"] and not flags["backbone.step_signal.layer_embedding"]
    assert flags["backbone.recurrent.0.attn.proj.weight"]


def test_the_model_builds_under_the_meta_device():
    with torch.device("meta"):
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=_cfg())
    assert sum(p.numel() for p in model.parameters()) > 0


# ----------------------------------------------------------------------------- training and generation
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_few_training_steps_on_a_fixed_batch_lower_the_loss(ffn):
    model = _model(ffn=ffn).train()
    batch = _batch(_ids(4, seed=12))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        loss = get_loss(VARIANT)(model, batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]


def test_generation_works(tiny_tokenizer):
    model = _model().eval()
    out = get_sampler(VARIANT)(model, tiny_tokenizer, _ids(2)[:, :4], max_new_tokens=5)
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape[0] == 2 and 4 < out.shape[1] <= 9


def test_the_real_trainer_trains_the_ut_act_model_and_the_checkpoint_loads_back(tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(max_steps=4)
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


def test_the_trainer_logs_the_plain_next_token_loss_as_ce_loss_not_the_ponder_term(tiny_tokenizer, tmp_path, monkeypatch):
    """train/ce_loss must be the eval nll of the same batch and weights (ponder and MoE terms only in train/loss)."""
    import hale_llm.training.lean_trainer as lean_trainer
    from hale_llm.training.training_logger import TrainingLogger

    cfg = _cfg(max_steps=4, ffn="moe")
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 3, None, 4, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "run" / "model.pt")
    cfg.train.lean.save_every, cfg.train.lean.eval_every, cfg.train.lean.keep_best = 0, 0, 0
    cfg.train.lean.warmup_steps, cfg.train.lean.compile, cfg.train.lean.precision = 1, False, "fp32"
    cfg.train.lean.accum_steps = 1
    cfg.model.moe_router = "topk"  # deterministic routing: the train-mode and eval-mode forwards agree
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.set_context_window(16)

    eval_nlls, logged = [], []

    def loss_with_eval_nll(model, batch):
        # Before the training forward (same weights, same batch): the eval loss is the plain nll.
        model.eval()
        with torch.no_grad():
            eval_nlls.append(float(ut_act_loss(model, batch)))
        model.train()
        return ut_act_loss(model, batch)

    original_log_step = TrainingLogger.log_step

    def record(self, step, scalars):
        logged.append(dict(scalars))
        return original_log_step(self, step, scalars)

    monkeypatch.setattr(lean_trainer, "get_loss", lambda name: loss_with_eval_nll)
    monkeypatch.setattr(TrainingLogger, "log_step", record)
    lean_trainer.train_lean(cfg, tokenizer=tiny_tokenizer)

    assert len(logged) == len(eval_nlls) == 3
    for scalars, nll in zip(logged, eval_nlls):
        assert scalars["train/ce_loss"] == pytest.approx(nll, abs=1e-5)
        assert scalars["train/loss"] > scalars["train/ce_loss"]  # the ponder (and balance) terms are in the optimised loss
        assert scalars["train/ponder_cost"] >= 1.0 and 1.0 <= scalars["train/mean_ponder_steps"] <= 4.0
