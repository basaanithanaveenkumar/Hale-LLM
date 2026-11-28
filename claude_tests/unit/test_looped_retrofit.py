"""The training-free looping retrofit (``autoregressive_moe_retrofit``): window runners, weights, training refusal, CLIs."""

import copy

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.cli import train as train_cli
from hale_llm.config.load import load_config
from hale_llm.dataloader import make_overfit_loader
from hale_llm.evaluation import evaluate
from hale_llm.inference import load_session
from hale_llm.nn.looped_retrofit import WINDOW_RUNNERS, BlockRepeat, LoopParallel, MiddleRepeat, build_window_runner
from hale_llm.dataloader.collate import get_collate
from hale_llm.registry import get_loss, get_sampler, get_variant
from hale_llm.runtime import CheckpointStore

CONFIG = "configs/autoregressive_moe_retrofit/nano.yaml"
VOCAB, S, D, LAYERS = 64, 12, 32, 6


def _cfg(ffn="moe", start=2, end=4, repeats=1, mode="block"):
    """The nano retrofit config shrunk to a tiny model."""
    cfg = load_config(CONFIG)
    cfg.set_context_window(S)
    cfg.device = "cpu"
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.n_layers, m.dropout, m.ffn_type = D, 4, 64, LAYERS, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.retrofit_checkpoint = None
    m.retrofit_start, m.retrofit_end, m.retrofit_repeats, m.retrofit_mode = start, end, repeats, mode
    return cfg


def _plain(ffn="moe", seed=0):
    """A plain model with random weights, standing in for a trained one."""
    cfg = _cfg(ffn)
    cfg.variant = "autoregressive_moe" if ffn == "moe" else "autoregressive"
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg).eval()


def _retrofit(plain, ffn="moe", **kwargs):
    return get_variant("autoregressive_moe_retrofit")(vocab_size=VOCAB, cfg=_cfg(ffn, **kwargs), base_model=plain)


def _ids(batch=2, seed=0):
    return torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


def _manual(plain, ids, order):
    """Reference: embed, run the plain model's blocks in ``order`` by hand, norm and head."""
    bb = plain.backbone
    hidden = bb.positional.encode_embeddings(bb.token_emb(ids))
    positions = torch.arange(ids.size(1))
    for index in order:
        hidden = bb.layers[index](hidden, positions, None, None)
    return bb.lm_head(bb.norm(hidden))


# ----------------------------------------------------------------------------- the window runners
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_one_repeat_in_block_mode_is_exactly_the_trained_model(ffn):
    plain = _plain(ffn)
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(_retrofit(plain, ffn, repeats=1)({"input_ids": ids}), plain({"input_ids": ids}))


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
@pytest.mark.parametrize("repeats", [2, 3])
def test_block_mode_equals_running_the_window_k_times_by_hand(ffn, repeats):
    plain = _plain(ffn)
    ids = _ids()
    order = [0, 1, *([2, 3] * repeats), 4, 5]
    with torch.no_grad():
        got = _retrofit(plain, ffn, repeats=repeats)({"input_ids": ids})
        assert torch.allclose(got, _manual(plain, ids, order), atol=1e-6)
        assert not torch.allclose(got, plain({"input_ids": ids}), atol=1e-4)  # the repeats really change the output


@pytest.mark.parametrize("repeats", [1, 3])
def test_loop_parallel_averages_the_window_blocks_on_one_input_k_times(repeats):
    """Painters' looped parallel: h <- mean_i L_i(h), as in the official code's ``loop_parallel``."""
    plain = _plain("mlp")
    ids = _ids()
    bb = plain.backbone
    positions = torch.arange(S)
    with torch.no_grad():
        hidden = bb.positional.encode_embeddings(bb.token_emb(ids))
        for index in (0, 1):
            hidden = bb.layers[index](hidden, positions, None, None)
        for _ in range(repeats):
            hidden = (bb.layers[2](hidden, positions, None, None) + bb.layers[3](hidden, positions, None, None)) / 2
        for index in (4, 5):
            hidden = bb.layers[index](hidden, positions, None, None)
        expected = bb.lm_head(bb.norm(hidden))
        got = _retrofit(plain, "mlp", repeats=repeats, mode="loop_parallel")({"input_ids": ids})
    assert torch.allclose(got, expected, atol=1e-6)


def test_middle_repeat_runs_the_centre_block_in_every_window_slot():
    """Painters' middle repeat: the window's slots all run block int(n_layers / 2) (= 3 here)."""
    plain = _plain("mlp")
    ids = _ids()
    with torch.no_grad():
        got = _retrofit(plain, "mlp", start=1, end=5, mode="middle_repeat")({"input_ids": ids})
        assert torch.allclose(got, _manual(plain, ids, [0, 3, 3, 3, 3, 5]), atol=1e-6)


def test_the_runners_are_registered_under_their_mode_names():
    assert {"block", "loop_parallel", "middle_repeat"} <= set(WINDOW_RUNNERS)
    assert isinstance(build_window_runner("block", 1, 2, 2, 4), BlockRepeat)
    assert isinstance(build_window_runner("loop_parallel", 1, 3, 2, 4), LoopParallel)
    assert isinstance(build_window_runner("middle_repeat", 1, 3, 1, 4), MiddleRepeat)
    with pytest.raises(KeyError, match="block"):
        build_window_runner("no_such_mode", 1, 2, 1, 4)


@pytest.mark.parametrize("start, end", [(-1, 2), (3, 3), (4, 2), (2, LAYERS + 1)])
def test_bad_window_bounds_are_refused_by_the_config_and_the_runner(start, end):
    cfg = _cfg()
    cfg.model.retrofit_start, cfg.model.retrofit_end = start, end
    with pytest.raises(ValueError, match="retrofit window"):
        cfg.model._check_shapes()
    with pytest.raises(ValueError, match="retrofit window"):
        build_window_runner("block", start, end, 1, LAYERS)


def test_bad_repeats_and_half_set_windows_are_refused():
    cfg = _cfg()
    cfg.model.retrofit_repeats = 0
    with pytest.raises(ValueError, match="retrofit_repeats"):
        cfg.model._check_shapes()
    cfg = _cfg()
    cfg.model.retrofit_end = None
    with pytest.raises(ValueError, match="both"):
        cfg.model._check_shapes()
    with pytest.raises(ValueError, match="retrofit_start"):
        get_variant("autoregressive_moe_retrofit")(vocab_size=VOCAB, cfg=cfg)


def test_middle_repeat_needs_one_repeat_and_the_centre_inside_the_window():
    with pytest.raises(ValueError, match="retrofit_repeats"):
        build_window_runner("middle_repeat", 1, 5, 2, LAYERS)
    with pytest.raises(ValueError, match="centre"):
        build_window_runner("middle_repeat", 0, 2, 1, LAYERS)


# ----------------------------------------------------------------------------- model properties
@pytest.mark.parametrize("mode, repeats", [("block", 3), ("loop_parallel", 2), ("middle_repeat", 1)])
def test_a_position_never_sees_later_tokens(mode, repeats):
    model = _retrofit(_plain("moe"), "moe", start=1, end=5, repeats=repeats, mode=mode)
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_evaluation_is_deterministic_and_the_model_starts_in_eval_mode():
    model = _retrofit(_plain("moe"), "moe", repeats=2)
    assert not model.training
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_the_noisy_router_of_the_nano_config_is_deterministic_in_eval_and_k1_still_matches():
    """nano.yaml inherits ``moe_router: noisy_topk``; its noise must be off at inference."""
    cfg = _cfg("moe", repeats=1)
    cfg.model.moe_router = "noisy_topk"
    plain_cfg = copy.deepcopy(cfg)
    plain_cfg.variant = "autoregressive_moe"
    torch.manual_seed(0)
    plain = get_variant("autoregressive_moe")(vocab_size=VOCAB, cfg=plain_cfg).eval()
    ids = _ids()
    with torch.no_grad():
        model = get_variant("autoregressive_moe_retrofit")(vocab_size=VOCAB, cfg=cfg, base_model=plain)
        assert torch.equal(model({"input_ids": ids}), plain({"input_ids": ids}))
        cfg.model.retrofit_repeats = 2
        looped = get_variant("autoregressive_moe_retrofit")(vocab_size=VOCAB, cfg=cfg, base_model=plain)
        assert torch.equal(looped({"input_ids": ids}), looped({"input_ids": ids}))


def test_an_unknown_mode_is_refused_by_the_config():
    from hale_llm.config.sections.model import ModelConfig

    with pytest.raises(ValueError, match="retrofit_mode"):
        ModelConfig(retrofit_mode="no_such_mode")


def test_the_retrofit_adds_no_parameters_and_has_the_plain_state_dict_keys():
    plain = _plain("moe")
    model = _retrofit(plain, "moe", repeats=3)
    assert model.state_dict().keys() == plain.state_dict().keys()
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in plain.parameters())


def test_a_base_model_of_another_kind_or_architecture_is_refused():
    plain = _plain("mlp")
    with pytest.raises(RuntimeError):  # dense weights into a mixture-of-experts retrofit: strict load fails
        _retrofit(plain, "moe")
    with pytest.raises(TypeError, match="plain model"):
        _retrofit(torch.nn.Linear(2, 2), "mlp")


# ----------------------------------------------------------------------------- training is refused
def test_the_loss_refuses_a_training_step_but_works_for_evaluation(tiny_tokenizer):
    model = _retrofit(_plain("moe"), "moe", repeats=2)
    batch = get_collate("autoregressive_moe_retrofit")(_ids(), tiny_tokenizer)
    loss_fn = get_loss("autoregressive_moe_retrofit")
    with torch.no_grad():
        assert torch.isfinite(loss_fn(model, batch))
    model.train()
    with pytest.raises(RuntimeError, match="training-free"):
        loss_fn(model, batch)


def test_the_real_trainer_is_refused(tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg()
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size = 2, None, 2
    cfg.train.resume, cfg.train.checkpoint_path = False, str(tmp_path / "x.pt")
    cfg.train.lean.compile, cfg.train.lean.precision, cfg.train.lean.eval_every = False, "fp32", 0
    cfg.data.source, cfg.data.n_overfit_copies, cfg.data.overfit_text = "overfit", 4, "the cat sat on the mat"
    with pytest.raises(RuntimeError, match="training-free"):
        train_lean(cfg, tokenizer=tiny_tokenizer)


def test_the_train_cli_refuses_the_variant_before_doing_anything(monkeypatch):
    monkeypatch.setattr("sys.argv", ["hale-llm-train", "--config", CONFIG])
    with pytest.raises(ValueError, match="training-free"):
        train_cli.main()


# ----------------------------------------------------------------------------- checkpoints, eval and generation
def _save_plain_checkpoint(plain, path):
    """The same keys the lean trainer saves."""
    CheckpointStore().save(
        str(path), model_state_dict=plain.state_dict(), variant=plain.variant_name, vocab_size=VOCAB,
        epoch=0, step=1, config=plain.cfg.model_dump(),
    )


def _session_cfg(path, ffn_in_yaml="moe", **kwargs):
    cfg = _cfg(ffn_in_yaml, **kwargs)
    cfg.model.retrofit_checkpoint = str(path)
    cfg.sample.max_new_tokens = 5
    return cfg


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_plain_checkpoint_loads_through_the_session_and_one_repeat_matches_it(ffn, tiny_tokenizer, tmp_path):
    """``hale-llm-eval`` / ``-sample`` path: ``load_session`` reads ``retrofit_checkpoint`` and adopts its architecture."""
    plain = _plain(ffn, seed=1)
    path = tmp_path / "plain" / "checkpoints" / "last.pt"
    _save_plain_checkpoint(plain, path)
    # The YAML says moe; a dense checkpoint's ffn_type wins (the architecture comes from the checkpoint).
    cfg = _session_cfg(path, "moe", repeats=1)
    cfg.model.d_model = 64  # also a wrong width in the YAML: overridden by the checkpoint
    session = load_session(cfg, require_checkpoint=True, tokenizer=tiny_tokenizer)
    assert session.cfg.model.ffn_type == ffn and session.cfg.model.retrofit_repeats == 1
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(session.model({"input_ids": ids}), plain({"input_ids": ids}))


def test_the_retrofit_fields_come_from_the_yaml_not_the_checkpoint(tiny_tokenizer, tmp_path):
    plain = _plain("moe")
    path = tmp_path / "last.pt"
    _save_plain_checkpoint(plain, path)
    session = load_session(_session_cfg(path, repeats=3, mode="loop_parallel"), tokenizer=tiny_tokenizer)
    runner = session.model.backbone.runner
    assert isinstance(runner, LoopParallel) and runner.repeats == 3


def test_a_checkpoint_of_an_unrelated_variant_is_refused(tiny_tokenizer, tmp_path):
    plain = _plain("moe")
    path = tmp_path / "last.pt"
    _save_plain_checkpoint(plain, path)
    state = torch.load(path, weights_only=False)
    state["variant"] = "autoregressive_mtp"
    torch.save(state, path)
    with pytest.raises(ValueError, match="autoregressive_mtp"):
        load_session(_session_cfg(path), tokenizer=tiny_tokenizer)


def test_a_missing_retrofit_checkpoint_is_an_error_not_a_random_model(tiny_tokenizer, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_session(_session_cfg(tmp_path / "missing.pt"), tokenizer=tiny_tokenizer)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_perplexity_evaluation_and_generation_work_end_to_end(ffn, tiny_tokenizer, tmp_path):
    plain = _plain(ffn)
    path = tmp_path / "last.pt"
    _save_plain_checkpoint(plain, path)
    cfg = _session_cfg(path, ffn, repeats=2)
    cfg.eval.metrics, cfg.eval.max_batches = ["loss", "perplexity"], None
    session = load_session(cfg, require_checkpoint=True, tokenizer=tiny_tokenizer)

    # Perplexity: same loader for the plain model and the retrofit (K=2), both finite, and different.
    text = "the cat sat on the mat and the dog sat on the log"
    loader = make_overfit_loader(cfg.variant, tiny_tokenizer, text, S, batch_size=2, n_copies=4)
    looped = evaluate(session.model, cfg, loader)
    plain_cfg = copy.deepcopy(cfg)
    plain_cfg.variant = plain.variant_name
    base = evaluate(plain, plain_cfg, loader)
    assert set(looped) >= {"loss", "perplexity"} and torch.isfinite(torch.tensor(looped["perplexity"]))
    assert looped["perplexity"] != pytest.approx(base["perplexity"])
    # The evaluator leaves the model in train mode; generation still works (the sampler switches to eval).
    result = session.generate("the cat")
    assert isinstance(result.text, str) and result.token_ids.size(1) > 0
    assert get_sampler("autoregressive_moe_retrofit") is get_sampler("autoregressive")


def test_the_variant_is_registered_and_the_nano_config_loads():
    cfg = load_config(CONFIG)
    assert cfg.variant == "autoregressive_moe_retrofit" and cfg.model.ffn_type == "moe"
    assert (cfg.model.retrofit_start, cfg.model.retrofit_end, cfg.model.retrofit_mode) == (3, 6, "block")
    assert get_variant(cfg.variant).training_free
    for lookup in (get_loss, get_sampler, get_collate):
        assert lookup(cfg.variant) is not None
