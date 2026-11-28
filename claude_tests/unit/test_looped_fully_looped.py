"""The Fully Looped Transformer variant (arXiv 2605.18797): Attention Injection, whole-stack looping, losses, training."""

import math

import pytest
import torch
import torch.nn.functional as F

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_fully_looped.loss import fully_looped_loss
from hale_llm.nn.looped_fully_looped import (
    FullyLoopedBackbone,
    attention_injection,
    injected_block_forward,
    supervised_loop_indices,
)
from hale_llm.nn.looped_fully_looped import fully_looped_backbone as backbone_module
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_fully_looped"
CONFIG = "configs/autoregressive_moe_fully_looped/nano.yaml"
VOCAB, S, D = 40, 12, 32


def _cfg(layers=2, loops=3, ffn="mlp", supervised="end", eval_loops=None):
    cfg = load_config(CONFIG)
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type, m.n_layers = D, 4, 64, 0.0, ffn, layers
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.fully_looped_num_loops, m.fully_looped_eval_loops, m.fully_looped_supervised_loops = loops, eval_loops, supervised
    return cfg


def _model(seed=0, strong=True, **kwargs):
    """A small model. ``strong`` re-draws the block weights larger than the GPT-2 init: with the init's tiny residual
    writers the loops barely differ, and the mechanism tests need loop t+1 to visibly differ from loop t."""
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    if strong:
        with torch.no_grad():
            for module in model.backbone.layers.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.normal_(0.0, 0.3)
    return model


def _ids(batch=3, seed=0):
    return torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


# ----------------------------------------------------------------------------- config and registries
def test_the_nano_config_loads_with_the_moe_trunk_and_every_knob():
    cfg = load_config(CONFIG)
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.n_layers == 8
    assert m.fully_looped_num_loops == 4 and m.fully_looped_eval_loops is None
    assert m.fully_looped_supervised_loops == "end"


def test_the_registries_resolve_the_variant_loss_collate_and_sampler():
    cfg = _cfg()
    assert isinstance(get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg).backbone, FullyLoopedBackbone)
    assert get_loss(VARIANT) is fully_looped_loss
    assert get_collate(VARIANT) is collate_autoregressive
    assert get_sampler(VARIANT) is sample_autoregressive


@pytest.mark.parametrize("field,value", [("fully_looped_num_loops", 0), ("fully_looped_eval_loops", 0)])
def test_the_config_rejects_zero_loops(field, value):
    cfg = load_config(CONFIG)
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_the_config_rejects_an_unknown_supervised_loops_mode():
    from hale_llm.config.sections.model import ModelConfig

    with pytest.raises(ValueError):
        ModelConfig(fully_looped_supervised_loops="middle")


# ----------------------------------------------------------------------------- shapes, both trunks
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_logits_have_the_shape_batch_by_length_by_vocab_for_both_trunks(ffn):
    model = _model(ffn=ffn)
    for mode in (model.train, model.eval):
        mode()
        assert model({"input_ids": _ids()}).shape == (3, S, VOCAB)


def test_the_blocks_are_shared_the_parameter_count_does_not_grow_with_the_loops():
    assert sum(p.numel() for p in _model(loops=1).parameters()) == sum(p.numel() for p in _model(loops=12).parameters())
    assert len(_model(layers=3).backbone.layers) == 3


# ----------------------------------------------------------------------------- Attention Injection
@pytest.mark.parametrize("masks", ["none", "padding", "documents"])
def test_injection_with_the_same_query_and_key_input_is_exactly_self_attention(masks):
    """Reusing W_Q, W_K, W_V: when Q and K/V see the same input, nothing must differ from the block's attention."""
    block = _model().backbone.layers[0].eval()
    x = torch.randn(2, S, D)
    positions = torch.arange(S)
    padding = torch.zeros(2, S, dtype=torch.bool)
    padding[1, -3:] = True
    documents = torch.tensor([[0] * 5 + [1] * 7, [0] * 12])
    from hale_llm.nn.attention import cross_document_mask

    pad = padding if masks == "padding" else None
    doc = cross_document_mask(documents) if masks == "documents" else None
    with torch.no_grad():
        want = block.attn(x, positions, pad, doc)
        got = attention_injection(block.attn, x, x, positions, pad, doc)
        assert torch.allclose(got, want, atol=1e-6)
        assert torch.allclose(injected_block_forward(block, x, x, positions, pad, doc), block(x, positions, pad, doc), atol=1e-6)


def test_injection_takes_the_query_from_the_previous_output_and_keys_values_from_the_stream():
    """Eq. 3 written out by hand for one head: softmax(rope(W_Q h) rope(W_K z)^T / sqrt(d_h), causal) W_V z."""
    attn = _model().backbone.layers[0].attn.eval()
    h, z = torch.randn(2, S, D), torch.randn(2, S, D)
    positions = torch.arange(S)
    causal = torch.ones(S, S, dtype=torch.bool).triu(1)
    with torch.no_grad():
        heads = []
        for head in attn.heads:
            q, k = head.positional.encode_queries_keys(
                head.query_proj(h).unsqueeze(1), head.key_proj(z).unsqueeze(1), positions
            )
            scores = (q.squeeze(1) @ k.squeeze(1).transpose(-2, -1)) / math.sqrt(D // 4)
            heads.append(F.softmax(scores.masked_fill(causal, float("-inf")), dim=-1) @ head.value_proj(z))
        want = attn.proj(torch.cat(heads, dim=-1))
        got = attention_injection(attn, h, z, positions)
    assert torch.allclose(got, want, atol=1e-5)
    with torch.no_grad():  # and the query input really matters, the keys/values input too
        assert not torch.allclose(attention_injection(attn, h + 1, z, positions), got)
        assert not torch.allclose(attention_injection(attn, h, z + 1, positions), got)


# ----------------------------------------------------------------------------- the loop against an independent reference
def _loop_wiring_reference_logits(model, ids, loops):
    """Loop-wiring reference: the official ``model_type="FLT"`` loop structure from ``nanochat/gpt.py``.

    It reuses the model's own blocks and :func:`attention_injection` (checked separately against Eq. 3), so it checks
    how the loops are wired (restart from x_0, h to every layer, plain first loop, final norm), not the attention maths.
    """
    bb = model.backbone
    positions = torch.arange(ids.size(1))
    with torch.no_grad():
        x0 = bb.embedding_norm(bb.positional.encode_embeddings(bb.token_emb(ids)))
        h = None
        for _ in range(loops):
            x = x0  # x_i = norm(x_0)
            for block in bb.layers:
                if h is None:
                    x = block(x, positions, None, None)
                else:
                    x = x + attention_injection(block.attn, block.norm1(h), block.norm1(x), positions)
                    x = x + block.ffn(block.norm2(x))
            h = bb.norm(x)  # h = norm(x_i)
        return bb.lm_head(h)


@pytest.mark.parametrize("loops", [1, 2, 5])
def test_eval_logits_equal_the_reference_loop(loops):
    model = _model(loops=loops, layers=3).eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(model({"input_ids": ids}), _loop_wiring_reference_logits(model, ids, loops), atol=1e-5)


def test_num_loops_in_the_batch_overrides_the_configured_depth():
    model = _model(loops=2).eval()
    ids = _ids()
    with torch.no_grad():
        default, forced = model({"input_ids": ids}), model({"input_ids": ids, "num_loops": 6})
    assert not torch.allclose(default, forced)
    assert torch.allclose(forced, _loop_wiring_reference_logits(model, ids, 6), atol=1e-5)


def test_eval_loops_default_to_the_training_loops_and_can_differ():
    assert _model(loops=5).backbone.eval_loops == 5
    model = _model(loops=2, eval_loops=4).eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(model({"input_ids": ids}), _loop_wiring_reference_logits(model, ids, 4), atol=1e-5)


def _spy_injection(monkeypatch):
    calls = []
    original = backbone_module.injected_block_forward

    def spy(block, inputs, previous, *mask_args):
        calls.append((block, inputs, previous))
        return original(block, inputs, previous, *mask_args)

    monkeypatch.setattr(backbone_module, "injected_block_forward", spy)
    return calls


def test_the_previous_loop_output_reaches_every_layer_and_every_loop_restarts_from_x0(monkeypatch):
    """Fully Looped Architecture (Eq. 1): h_L^(t-1) is given to all L layers of loop t; z_0^(t) = norm(x_0)."""
    layers, loops = 3, 4
    model = _model(layers=layers, loops=loops).eval()
    calls = _spy_injection(monkeypatch)
    ids = _ids()
    with torch.no_grad():
        model({"input_ids": ids})
        x0 = model.backbone.embedding_norm(model.backbone.token_emb(ids))
    assert len(calls) == layers * (loops - 1)  # loop 1 is plain self-attention
    assert [c[0] for c in calls] == list(model.backbone.layers) * (loops - 1)
    for loop in range(loops - 1):
        group = calls[loop * layers : (loop + 1) * layers]
        assert all(c[2] is group[0][2] for c in group)  # one h for all the layers of the loop
        assert torch.allclose(group[0][1], x0)  # the first layer starts again from x_0
    assert all(not torch.equal(calls[i * layers][2], calls[(i + 1) * layers][2]) for i in range(loops - 2))


def test_gradient_flows_through_every_loop_no_truncation(monkeypatch):
    model = _model(loops=4).train()
    calls = _spy_injection(monkeypatch)
    out = model({"input_ids": _ids()})
    previous = [calls[0][2]] + [c[2] for c in calls[1:] if c[2] is not calls[0][2]]
    previous = list(dict.fromkeys(previous))  # h of loops 1..3, in order
    for h in previous:
        h.retain_grad()
    out.square().mean().backward()
    assert len(previous) == 3 and all(h.grad is not None and bool((h.grad != 0).any()) for h in previous)


# ----------------------------------------------------------------------------- supervised loops
@pytest.mark.parametrize(
    "loops,mode,expected",
    [(12, "end", [11]), (12, "few", [8, 9, 10, 11]), (3, "few", [2]), (6, "few", [4, 5]), (3, "step", [0, 1, 2])],
)
def test_supervised_loop_indices_match_the_official_few_steps(loops, mode, expected):
    assert supervised_loop_indices(loops, mode) == expected


def test_each_supervised_loop_output_equals_a_shorter_run_and_eval_reads_only_the_last_loop():
    """Loop t of a K-loop run is the final output of a t-loop run, so 'step' supervises exactly those."""
    model = _model(loops=3, supervised="step").train()  # dense, dropout 0: training is deterministic
    ids = _ids()
    with torch.no_grad():
        per_loop = model.supervised_logits({"input_ids": ids})
        assert len(per_loop) == 3
        for t, logits in enumerate(per_loop):
            assert torch.allclose(logits, _loop_wiring_reference_logits(model, ids, t + 1), atol=1e-5)
        model.eval()
        assert len(model.supervised_logits({"input_ids": ids})) == 1


def test_the_step_loss_is_the_mean_of_the_per_loop_next_token_losses():
    model = _model(loops=3, supervised="step").train()
    model.cfg.train.loss_type = "ce"
    batch = _batch(_ids())
    with torch.no_grad():
        loss = get_loss(VARIANT)(model, batch)
        each = [
            F.cross_entropy(
                _loop_wiring_reference_logits(model, batch["input_ids"], t + 1)[:, :-1].reshape(-1, VOCAB),
                batch["labels"][:, :-1].reshape(-1),
            )
            for t in range(3)
        ]
    assert float(loss) == pytest.approx(float(torch.stack(each).mean()), abs=1e-5)


# ----------------------------------------------------------------------------- causality and masks
def test_a_position_never_sees_later_tokens_whatever_the_number_of_loops():
    model = _model(loops=4).eval()
    a = _ids(2, seed=3)
    b = a.clone()
    b[:, 7:] = (b[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        la, lb = model({"input_ids": a}), model({"input_ids": b})
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5) and not torch.allclose(la[:, 8:], lb[:, 8:])


def test_the_logits_of_a_prefix_do_not_change_when_tokens_are_appended():
    model = _model(loops=3).eval()
    ids = _ids(1, seed=4)
    with torch.no_grad():
        short, long = model({"input_ids": ids[:, :6]}), model({"input_ids": ids})
    assert torch.allclose(short, long[:, :6], atol=1e-5)


def test_evaluation_is_deterministic_and_the_dense_model_has_no_hidden_randomness():
    model = _model(loops=3).eval()
    ids = _ids()
    with torch.no_grad():
        first = model({"input_ids": ids})
        assert torch.equal(first, model({"input_ids": ids}))
        model.train()  # no random state, no sampled depth: training with dropout 0 gives the same logits
        assert torch.allclose(first, model({"input_ids": ids}), atol=1e-6)


def test_padding_and_document_masks_reach_the_injected_blocks():
    model = _model(loops=3).eval()
    ids = _ids(1, seed=5)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    other = ids.clone()
    other[:, :6] = (other[:, :6] + 1) % VOCAB
    with torch.no_grad():
        a = model({"input_ids": ids, "document_ids": docs})
        b = model({"input_ids": other, "document_ids": docs})
        plain = model({"input_ids": ids})
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5) and not torch.allclose(a[:, 6:], plain[:, 6:])


# ----------------------------------------------------------------------------- the MoE balancing loss over loops
def test_the_moe_balancing_loss_is_collected_after_every_loop_and_averaged(monkeypatch):
    loops = 3
    model = _model(ffn="moe", loops=loops).train()
    seen = []

    def spy(module):
        value = auxiliary_loss(module)
        seen.append(value.detach().clone())
        return value

    monkeypatch.setattr(backbone_module, "auxiliary_loss", spy)
    batch = _batch(_ids(4, seed=11))
    loss = get_loss(VARIANT)(model, batch)
    assert len(seen) == loops  # one reading per loop, every loop has a gradient
    assert len({round(float(v), 7) for v in seen}) > 1  # the loops route differently: not just the last one repeated
    balance = model.backbone.moe_balance_loss
    assert balance.requires_grad and float(balance.detach()) == pytest.approx(float(torch.stack(seen).mean()), rel=1e-6)
    # The last loop's own aux_loss is all that auxiliary_loss(model) would have given (the pitfall avoided here).
    assert float(auxiliary_loss(model).detach()) ==pytest.approx(float(seen[-1]), rel=1e-6)
    loss.backward()
    assert torch.isfinite(loss)


def test_the_loss_adds_coef_times_the_loop_averaged_balancing_loss():
    model = _model(ffn="moe", loops=2).train()
    batch = _batch(_ids(4, seed=12))
    torch.manual_seed(0)
    loss = get_loss(VARIANT)(model, batch)
    balance = model.backbone.moe_balance_loss.detach()
    torch.manual_seed(0)
    logits = model.supervised_logits(batch)[-1]
    from hale_llm.losses import model_token_nll

    task = model_token_nll(model, logits[:, :-1], batch["labels"][:, :-1], ignore_index=-100, reduction="mean")
    want = task.detach() + model.cfg.model.moe_aux_loss_coef * balance
    assert float(loss.detach()) == pytest.approx(float(want), abs=1e-5)


def test_the_balancing_loss_is_zero_in_evaluation_and_for_the_dense_trunk():
    moe = _model(ffn="moe").eval()
    with torch.no_grad():
        moe({"input_ids": _ids()})
    assert float(moe.backbone.moe_balance_loss) == 0.0
    dense = _model(ffn="mlp").train()
    dense({"input_ids": _ids()})
    assert float(dense.backbone.moe_balance_loss) == 0.0


# ----------------------------------------------------------------------------- building, saving, training, generating
def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    cfg = _cfg()
    with torch.device("meta"):
        model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_the_state_dict_round_trips_and_gives_the_same_eval_logits():
    a, b = _model(seed=1).eval(), _model(seed=2).eval()
    b.load_state_dict(a.state_dict())
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(a({"input_ids": ids}), b({"input_ids": ids}))


@pytest.mark.parametrize("ffn,supervised", [("mlp", "end"), ("moe", "end"), ("mlp", "few"), ("moe", "step")])
def test_a_few_optimizer_steps_on_a_fixed_batch_lower_the_loss(ffn, supervised):
    model = _model(ffn=ffn, loops=3, supervised=supervised, strong=False).train()
    batch = _batch(_ids(4, seed=13))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = get_loss(VARIANT)(model, batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.8 * losses[0]
    names = {n.split(".")[1] for n, p in model.named_parameters() if p.grad is not None}
    assert {"token_emb", "embedding_norm", "layers", "norm"} <= names


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_generation_appends_tokens(ffn, tiny_tokenizer):
    cfg = _cfg(ffn=ffn, loops=2)
    torch.manual_seed(0)
    model = get_variant(cfg.variant)(vocab_size=tiny_tokenizer.vocab_size, cfg=cfg)
    prompt = torch.randint(2, tiny_tokenizer.vocab_size, (2, 3))
    out = get_sampler(VARIANT)(model, tiny_tokenizer, prompt, max_new_tokens=5)
    assert out.shape[0] == 2 and 3 < out.shape[1] <= 8 and torch.equal(out[:, :3], prompt)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_real_trainer_trains_the_fully_looped_model_and_the_loss_falls(ffn, tiny_tokenizer, tmp_path):
    """Integration: the lean trainer, data collation, the registered loss and checkpoint reloading."""
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(layers=2, loops=3, ffn=ffn)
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
    vocab = state["backbone.token_emb.weight"].size(0)
    models = []
    for seed in (1, 2):  # two differently initialised models, then the same checkpoint into both (strict)
        torch.manual_seed(seed)
        models.append(get_variant(cfg.variant)(vocab_size=vocab, cfg=cfg).eval())
    untrained = models[0]({"input_ids": torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(0))})
    for model in models:
        model.load_state_dict(state)
    ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        first, second = models[0]({"input_ids": ids}), models[1]({"input_ids": ids})
    assert torch.equal(first, second) and not torch.allclose(first, untrained.detach())
