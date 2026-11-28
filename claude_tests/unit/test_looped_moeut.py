"""MoEUT (arXiv 2405.16039): sigma-MoE, SwitchHead, layer grouping, entropy balancing, peri-layernorm, training."""

import math

import pytest
import torch
import torch.nn.functional as F

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.nn.looped_moeut import (
    DenseFeedForward,
    MoEUTBackbone,
    SigmaMoE,
    SwitchHeadAttention,
    conditional_matmul,
    entropy_balancing_loss,
)
from hale_llm.nn.positional import build_positional_encoding
from hale_llm.optim.parameter_groups import is_hidden_matrix
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_moeut"
VOCAB, S, D = 40, 12, 32


def _cfg(ffn="moe", n_layers=4, group=2, att_experts=4):
    cfg = load_config("configs/autoregressive_moe_moeut/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type, m.n_layers = D, 4, 64, 0.0, ffn, n_layers
    m.moeut_group_size, m.moeut_ff_n_experts, m.moeut_ff_expert_size, m.moeut_ff_k = group, 6, 8, 2
    m.moeut_att_n_experts, m.moeut_att_k = att_experts, 2
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0):
    return torch.randint(2, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))


class _Tok:
    pad_token_id, eos_token_id = 0, None


def _batch(ids):
    return collate_autoregressive(ids, _Tok())


# ----------------------------------------------------------------------------- the cvmm replacement
def test_conditional_matmul_equals_one_matrix_per_row_and_has_gradients():
    torch.manual_seed(0)
    x, w = torch.randn(5, 3, requires_grad=True), torch.randn(4, 3, 2, requires_grad=True)
    rows, experts = torch.tensor([0, 0, 1, 4, 2, 3, 3]), torch.tensor([3, 1, 1, 0, 3, 2, 2])
    out = conditional_matmul(x, experts, w, rows)
    expected = torch.stack([x[r] @ w[e] for r, e in zip(rows.tolist(), experts.tolist())])
    assert torch.allclose(out, expected, atol=1e-6)
    out.sum().backward()
    assert x.grad is not None and w.grad is not None


def test_conditional_matmul_at_scale_equals_a_naive_einsum():
    torch.manual_seed(0)
    n_rows, n_pairs, n_experts = 1024, 8192, 96
    x, w = torch.randn(n_rows, 24), torch.randn(n_experts, 24, 16)
    rows, experts = torch.randint(0, n_rows, (n_pairs,)), torch.randint(0, n_experts, (n_pairs,))
    expected = torch.einsum("pi,pio->po", x[rows], w[experts])  # gathers one [24, 16] matrix per pair
    assert torch.allclose(conditional_matmul(x, experts, w, rows), expected, atol=1e-4)


# ----------------------------------------------------------------------------- sigma-MoE
def test_sigma_moe_equals_a_dense_per_token_reference():
    torch.manual_seed(0)
    moe = SigmaMoE(d_model=6, n_experts=5, expert_size=4, k=2)
    moe.reset_parameters(0.7)
    x, x_sel = torch.randn(2, 3, 6), torch.randn(2, 3, 6)
    out, logits = moe(x, x_sel)
    expected = torch.zeros_like(x)
    for b in range(2):
        for t in range(3):
            s = torch.sigmoid(x_sel[b, t] @ moe.selector.expert_selection.t())
            for e in s.topk(2).indices.tolist():  # Eq. 3: sum over the top-k of s[e] * ReLU(x W1) W2
                expected[b, t] += s[e] * (F.relu(x[b, t] @ moe.keys[e]) @ moe.values[e])
    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.allclose(logits, x_sel @ moe.selector.expert_selection.t(), atol=1e-6)  # raw, pre-sigmoid


def test_sigma_moe_init_matches_the_official_reset_parameters():
    torch.manual_seed(0)
    moe = SigmaMoE(d_model=64, n_experts=200, expert_size=32, k=4)
    moe.reset_parameters(0.5)
    norms = moe.selector.expert_selection.norm(dim=1)
    assert torch.allclose(norms, norms[0].expand_as(norms), atol=1e-5)  # renorm_keep_std: equal rows
    assert moe.selector.expert_selection.std().item() == pytest.approx(0.5 / 8, rel=0.05)
    assert moe.keys.std().item() == pytest.approx(0.5 / 8, rel=0.05)
    assert moe.values.std().item() == pytest.approx(0.5 / math.sqrt(200 * 32), rel=0.05)


def test_expert_dropout_acts_only_in_training():
    torch.manual_seed(0)
    moe = SigmaMoE(d_model=6, n_experts=8, expert_size=4, k=2, expert_dropout=0.5)
    moe.reset_parameters(1.0)
    x = torch.randn(2, 5, 6)
    moe.eval()
    first, _ = moe(x, x)
    assert torch.equal(first, moe(x, x)[0])
    moe.train()
    assert not all(torch.equal(moe(x, x)[0], first) for _ in range(5))


# ----------------------------------------------------------------------------- SwitchHead
def _rope(n_rotate):
    return build_positional_encoding("rope", head_dim=n_rotate, d_model=D, max_length=S)


def _reference_switch_head(att, normed, residual):
    """Per head, written from paper Eqs. 5-9 with explicit loops and an explicit causal softmax."""
    B, T, _ = normed.shape
    H, dh, E, k, r = att.n_heads, att.head_dim, att.n_experts, att.k, att.n_rotate
    positions = torch.arange(T)
    out = torch.zeros(B, T, att.d_model)
    for h in range(H):
        q = normed @ att.query.weight[h * dh:(h + 1) * dh].t()  # [B, T, dh]
        key = normed @ att.key.weight[h * dh:(h + 1) * dh].t()
        if E > 1:
            w_sv = att.value_selector.expert_selection[h * E:(h + 1) * E]
            w_so = att.output_selector.expert_selection[h * E:(h + 1) * E]
            s_v, s_o = torch.sigmoid(normed @ w_sv.t()), torch.sigmoid(normed @ w_so.t())  # [B, T, E]
            v = torch.zeros(B, T, dh)
            for b in range(B):
                for t in range(T):
                    for e in s_v[b, t].topk(k).indices.tolist():
                        v[b, t] += s_v[b, t, e] * (residual[b, t] @ att.value_weight[h * E + e])
        else:
            v = residual @ att.value_weight[h * dh:(h + 1) * dh].t()
        qr, kr = att.positional.encode_queries_keys(q[:, None, :, :r], key[:, None, :, :r], positions)
        q, key = torch.cat([qr[:, 0], q[..., r:]], -1), torch.cat([kr[:, 0], key[..., r:]], -1)
        scores = (q @ key.transpose(1, 2)) / math.sqrt(dh)
        scores = scores.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        a = scores.softmax(-1) @ v  # [B, T, dh]
        if E > 1:
            for b in range(B):
                for t in range(T):
                    for e in s_o[b, t].topk(k).indices.tolist():
                        out[b, t] += s_o[b, t, e] * (a[b, t] @ att.output_weight[h * E + e])
        else:
            gate = torch.sigmoid(normed @ att.output_selector.expert_selection[h])  # [B, T]
            out += (a * gate[..., None]) @ att.output_weight[:, h * dh:(h + 1) * dh].t()
    return out


@pytest.mark.parametrize("experts", [1, 4])
def test_switch_head_equals_a_per_head_reference(experts):
    torch.manual_seed(0)
    att = SwitchHeadAttention(D, n_heads=4, head_dim=8, n_experts=experts, k=2, n_rotate=4, positional=_rope(4))
    att.reset_parameters(1.0)
    normed, residual = torch.randn(2, 5, D), torch.randn(2, 5, D)
    with torch.no_grad():
        out, logits = att(normed, residual, torch.arange(5))
        expected = _reference_switch_head(att, normed, residual)
    assert torch.allclose(out, expected, atol=1e-5)
    assert len(logits) == (2 if experts > 1 else 0)
    if experts > 1:
        assert logits[0].shape == logits[1].shape == (2, 5, 4, experts)


# ----------------------------------------------------------------------------- entropy balancing
def _official_entropy_reg(history, dim):
    """The official ``get_reg_loss`` + ``entropy_reg`` transcribed (moeut/moeut.py)."""
    if dim == -2:  # SigmaMoE
        sel = torch.stack(history, dim=-2).flatten(-3, -2)
    else:  # SwitchHead
        sel = torch.stack(history, dim=-3).flatten(-4, -3)
    sel = F.log_softmax(sel, dim=-1)
    sel = sel.logsumexp(dim) - math.log(sel.shape[dim])
    return -(-(sel * sel.exp()).sum(-1)).mean()


def test_the_entropy_balancing_loss_equals_the_official_formula():
    torch.manual_seed(0)
    ffn_hist = [torch.randn(3, 7, 5) for _ in range(4)]
    att_hist = [torch.randn(3, 7, 2, 5) for _ in range(4)]
    assert torch.allclose(entropy_balancing_loss(ffn_hist), _official_entropy_reg(ffn_hist, -2), atol=1e-6)
    assert torch.allclose(entropy_balancing_loss(att_hist), _official_entropy_reg(att_hist, -3), atol=1e-6)
    uniform = [torch.zeros(2, 3, 5)]
    assert entropy_balancing_loss(uniform).item() == pytest.approx(-math.log(5), abs=1e-6)  # its minimum


def test_the_balancing_loss_is_accumulated_over_every_repetition_not_overwritten():
    model = _model(n_layers=6, group=2).train()  # 3 repetitions of A B
    captured = {0: {"ffn": [], "o": [], "v": []}, 1: {"ffn": [], "o": [], "v": []}}
    def record(index, out):  # forward hooks must return None, or they replace the output
        captured[index]["o"].append(out[1][0])
        captured[index]["v"].append(out[1][1])

    for index, layer in enumerate(model.backbone.layers):
        layer.ffn.register_forward_hook(lambda m, a, out, i=index: captured[i]["ffn"].append(out[1]))
        layer.attention.register_forward_hook(lambda m, a, out, i=index: record(i, out))
    model(_batch(_ids()))
    assert all(len(c["ffn"]) == 3 and len(c["o"]) == 3 for c in captured.values())  # every repetition recorded
    ffn = sum(entropy_balancing_loss(c["ffn"]) for c in captured.values())
    att = sum(entropy_balancing_loss(c["o"]) + entropy_balancing_loss(c["v"]) for c in captured.values())
    assert torch.allclose(model.backbone.ffn_balancing_loss, ffn, atol=1e-6)
    assert torch.allclose(model.backbone.attention_balancing_loss, att, atol=1e-6)
    last_only = sum(entropy_balancing_loss(c["ffn"][-1:]) for c in captured.values())
    assert not torch.allclose(model.backbone.ffn_balancing_loss, last_only)


def test_the_loss_adds_gamma_and_delta_times_the_balancing_losses_in_training_only():
    model = _model().train()
    batch = _batch(_ids())
    torch.manual_seed(1)
    loss = get_loss(VARIANT)(model, batch)
    m, bb = model.cfg.model, model.backbone
    expected = model.loss_parts["ntp_loss"] + m.moeut_ffn_entropy_reg * bb.ffn_balancing_loss \
        + m.moeut_att_entropy_reg * bb.attention_balancing_loss
    assert torch.allclose(loss, expected, atol=1e-6) and bb.ffn_balancing_loss.item() < 0
    model.eval()
    with torch.no_grad():
        eval_loss = get_loss(VARIANT)(model, batch)
    assert torch.allclose(eval_loss, model.loss_parts["ntp_loss"]) and bb.ffn_balancing_loss.item() == 0.0


# ----------------------------------------------------------------------------- grouping and peri-layernorm
def test_layer_grouping_reuses_exactly_g_distinct_layers_in_the_order_a_b_a_b():
    model = _model(n_layers=8, group=2)
    assert len(model.backbone.layers) == 2 and model.backbone.n_repeats == 4
    calls = []
    for index, layer in enumerate(model.backbone.layers):
        layer.register_forward_hook(lambda *_, i=index: calls.append(i))
    model(_batch(_ids()))
    assert calls == [0, 1] * 4
    # More repetitions add depth, not parameters.
    count = lambda mdl: sum(p.numel() for p in mdl.parameters())  # noqa: E731
    assert count(_model(n_layers=8, group=2)) == count(_model(n_layers=2, group=2))
    assert count(_model(n_layers=6, group=3)) > count(_model(n_layers=6, group=2))


def test_peri_layernorm_norms_only_q_k_and_the_selections_never_the_residual_or_values():
    model = _model().train()
    layer = model.backbone.layers[0]
    seen = {}

    def keep(key, value):  # hooks must return None, or they replace the arguments / output
        seen.setdefault(key, value)  # the first call only: repetition 1 of layer A

    layer.register_forward_pre_hook(lambda m, args: keep("x", args[0]))
    layer.attention.register_forward_pre_hook(lambda m, args: keep("att", args[:2]))
    layer.attention.register_forward_hook(lambda m, a, out: keep("att_out", out[0]))
    layer.ffn.register_forward_pre_hook(lambda m, args: keep("ffn", args[:2]))
    model(_batch(_ids()))
    x = seen["x"]
    normed, residual = seen["att"]
    assert torch.allclose(normed, layer.attention_norm(x)) and torch.equal(residual, x)  # values read the raw x
    after_attention = x + seen["att_out"]
    experts_in, selection_in = seen["ffn"]
    assert torch.allclose(experts_in, after_attention, atol=1e-6)  # experts read the raw residual
    assert torch.allclose(selection_in, layer.selection_norm(after_attention), atol=1e-6)  # selection reads LN2


def test_the_dense_variant_has_no_selection_norm_and_dense_attention():
    model = _model(ffn="mlp")
    layer = model.backbone.layers[0]
    assert isinstance(layer.ffn, DenseFeedForward) and layer.selection_norm is None
    assert layer.attention.n_experts == 1 and layer.attention.value_weight.ndim == 2
    model.train()(_batch(_ids()))
    assert model.backbone.ffn_balancing_loss.item() == 0.0 and model.backbone.attention_balancing_loss.item() == 0.0


# ----------------------------------------------------------------------------- the model as a whole
@pytest.mark.parametrize("ffn", ["moe", "mlp"])
def test_shapes_causality_and_eval_determinism(ffn):
    model = _model(ffn=ffn).eval()
    ids = _ids()
    with torch.no_grad():
        logits = model({"input_ids": ids})
        assert logits.shape == (3, S, VOCAB)
        assert torch.equal(logits, model({"input_ids": ids}))  # deterministic in evaluation
        changed = ids.clone()
        changed[:, 7:] = (changed[:, 7:] + 1) % VOCAB
        assert torch.allclose(model({"input_ids": changed})[:, :7], logits[:, :7], atol=1e-5)  # causal


def test_padding_and_document_masks_give_finite_logits_and_match_the_unpadded_run():
    model = _model().eval()
    ids = _ids(2)
    with torch.no_grad():
        plain = model({"input_ids": ids})
        mask = torch.ones_like(ids)
        mask[:, 9:] = 0  # right padding: earlier positions never see it anyway
        padded = model({"input_ids": ids, "attention_mask": mask})
        documents = torch.zeros_like(ids)
        documents[:, 6:] = 1
        split = model({"input_ids": ids, "document_ids": documents})
    assert torch.isfinite(padded).all() and torch.allclose(padded[:, :9], plain[:, :9], atol=1e-5)
    assert torch.allclose(split[:, :6], plain[:, :6], atol=1e-5)
    second = model({"input_ids": ids[:, 6:]})
    assert torch.allclose(split[:, 6:], second, atol=1e-4)  # RoPE is relative: the 2nd document stands alone


def test_registry_lookups_and_config_loading():
    cfg = load_config("configs/autoregressive_moe_moeut/nano.yaml")
    assert cfg.variant == VARIANT and cfg.model.ffn_type == "moe" and cfg.model.moeut_group_size == 2
    assert cfg.model.n_layers % cfg.model.moeut_group_size == 0
    assert get_loss(VARIANT).__name__ == "moeut_loss"
    assert get_sampler(VARIANT).__name__ == "sample_autoregressive"
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    assert isinstance(model.backbone, MoEUTBackbone) and not model.uses_moe


@pytest.mark.parametrize(
    "field,value",
    [("moeut_group_size", 0), ("moeut_ff_k", 0), ("moeut_ff_expert_dropout", 1.0), ("moeut_rope_fraction", 0.0),
     ("moeut_ffn_entropy_reg", -1.0)],
)
def test_the_config_rejects_bad_moeut_settings(field, value):
    cfg = load_config("configs/autoregressive_moe_moeut/nano.yaml")
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_the_backbone_rejects_a_depth_that_is_not_a_multiple_of_the_group():
    cfg = _cfg(n_layers=5, group=2)
    with pytest.raises(ValueError, match="multiple"):
        get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


def test_selection_matrices_and_experts_stay_off_muon():
    model = _model()
    flags = {n: is_hidden_matrix(n, p) for n, p in model.named_parameters()}
    assert not flags["backbone.layers.0.ffn.selector.expert_selection"]
    assert not flags["backbone.layers.0.attention.value_selector.expert_selection"]
    assert not flags["backbone.layers.0.ffn.keys"]  # 3-D experts: AdamW
    assert flags["backbone.layers.0.attention.query.weight"]


def test_builds_on_meta_and_counts_active_parameters():
    cfg = _cfg()
    with torch.device("meta"):
        model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    total = sum(p.numel() for p in model.parameters())
    assert 0 < model.active_parameter_count() < total


def test_state_dict_round_trip():
    a, b = _model(seed=1).eval(), _model(seed=2).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a({"input_ids": _ids()}), b({"input_ids": _ids()}))


@pytest.mark.parametrize("ffn", ["moe", "mlp"])
def test_generation_works(ffn, tiny_tokenizer):
    model = _model(ffn=ffn)
    prompt = torch.randint(2, VOCAB, (2, 3))
    out = get_sampler(VARIANT)(model, tiny_tokenizer, prompt, max_new_tokens=5)
    assert out.shape[0] == 2 and 3 < out.shape[1] <= 8 and torch.equal(out[:, :3], prompt)


@pytest.mark.parametrize("ffn", ["moe", "mlp"])
def test_every_parameter_gets_a_gradient(ffn):
    model = _model(ffn=ffn, att_experts=2).train()
    for layer in model.backbone.layers:  # select every expert, so every expert matrix is used in this one step
        if isinstance(layer.ffn, SigmaMoE):
            layer.ffn.k = layer.ffn.n_experts
        if layer.attention.n_experts > 1:
            layer.attention.k = layer.attention.n_experts
    get_loss(VARIANT)(model, _batch(_ids(4))).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_sigma_moe_reports_its_expert_share_and_the_trainer_logger_plots_it():
    from hale_llm.training.training_logger import TrainingLogger

    model = _model()
    model.eval()(_batch(_ids()))
    assert model.backbone.layers[0].ffn.expert_share is None  # evaluation does not set it
    model.train()(_batch(_ids()))
    share = model.backbone.layers[0].ffn.expert_share
    assert share.shape == (6,) and not share.requires_grad
    assert share.sum().item() == pytest.approx(1.0) and bool((share >= 0).all())
    scalars = TrainingLogger._expert_load(model)
    assert {"moe/layer0/expert_share_max", "moe/layer1/expert_share_min", "moe/expert_share_max"} <= set(scalars)


def test_bf16_autocast_forward_and_balancing_losses_are_finite_and_close_to_fp32():
    model = _model().train()
    batch = _batch(_ids())
    torch.manual_seed(3)
    fp32 = get_loss(VARIANT)(model, batch)
    ffn32, att32 = model.backbone.ffn_balancing_loss, model.backbone.attention_balancing_loss
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(3)
        bf16 = get_loss(VARIANT)(model, batch)
        logits = model(batch)
    assert logits.dtype == torch.bfloat16 and torch.isfinite(logits).all()
    bb = model.backbone
    assert bb.ffn_balancing_loss.dtype == torch.float32  # the balancing loss is computed in float32
    assert torch.isfinite(bf16) and abs(bf16.item() - fp32.item()) < 0.05
    assert abs(bb.ffn_balancing_loss.item() - ffn32.item()) < 0.05
    assert abs(bb.attention_balancing_loss.item() - att32.item()) < 0.05
    bf16.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ----------------------------------------------------------------------------- the trainer end to end
@pytest.mark.parametrize("ffn,optimizer", [("moe", "adamw"), ("moe", "muon"), ("mlp", "adamw")])
def test_the_real_trainer_trains_moeut_and_the_loss_falls(ffn, optimizer, tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(ffn=ffn)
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
    fresh = get_variant(cfg.variant)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)
