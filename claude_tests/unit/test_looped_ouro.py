"""The Ouro variant: exit distribution, Q-exit, both training stages, sandwich norm, causality, MoE balancing, training."""

import math

import pytest
import torch
import torch.nn.functional as F

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_ouro.objectives import stage_one_objective, stage_two_gate_loss
from hale_llm.nn.looped_ouro import (
    OuroBackbone,
    SandwichTransformerBlock,
    exit_cdf,
    exit_log_probs,
    exit_probs,
    q_exit_steps,
)
from hale_llm.nn.moe.deepseek_moe import DeepseekMoE
from hale_llm.optim.parameter_groups import is_hidden_matrix
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_ouro"
VOCAB, S, D = 40, 12, 32


def _cfg(steps=4, ffn="mlp", beta=0.1, stage=1, mode="q_exit", q=0.5, exit_step=None, layers=2):
    cfg = load_config("configs/autoregressive_moe_ouro/nano.yaml")
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type, m.n_layers = D, 4, 64, 0.0, ffn, layers
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.ouro_max_steps, m.ouro_entropy_beta, m.ouro_stage = steps, beta, stage
    m.ouro_exit_mode, m.ouro_exit_threshold, m.ouro_exit_step = mode, q, exit_step
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _ids(batch=3, seed=0, length=S):
    return torch.randint(2, VOCAB, (batch, length), generator=torch.Generator().manual_seed(seed))


def _batch(ids):
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:]
    labels[:, -1] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels, "pad_token_id": None}


def _spread_gate(model, scale=3.0, seed=1):
    """Make the gate non-trivial so different tokens exit at different steps."""
    torch.manual_seed(seed)
    with torch.no_grad():
        model.backbone.gate.proj.weight.copy_(torch.randn_like(model.backbone.gate.proj.weight) * scale)


# ----------------------------------------------------------------------------- the exit distribution (Eq. 3)
def _official_pdf(gate_logits):
    """Port of OuroForCausalLM.forward's pdf loop (linear space), gates on the first axis."""
    pdf, remaining = [], torch.ones_like(gate_logits[0])
    for idx in range(gate_logits.size(0)):
        lam = torch.sigmoid(gate_logits[idx])
        if idx < gate_logits.size(0) - 1:
            pdf.append(lam * remaining)
            remaining = remaining * (1.0 - lam)
        else:
            pdf.append(remaining)
    return torch.stack(pdf)


@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_the_exit_distribution_sums_to_one_and_equals_the_official_construction(steps):
    g = torch.randn(steps, 3, 5) * 3
    p = exit_probs(g)
    assert torch.allclose(p.sum(0), torch.ones(3, 5), atol=1e-6)
    assert torch.allclose(p, _official_pdf(g), atol=1e-6)
    assert bool((p >= 0).all())


def test_under_bf16_autocast_the_exit_distribution_is_float32_and_sums_to_one():
    model = _model(q=0.7).eval()
    _spread_gate(model)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, gates = model.backbone.run_steps(_ids())
        p, cdf = exit_probs(gates), exit_cdf(gates)
    assert gates.dtype == p.dtype == cdf.dtype == torch.float32
    assert torch.allclose(p.sum(0), torch.ones_like(p[0]), atol=1e-6)
    assert torch.equal(cdf[-1], torch.ones_like(cdf[-1]))
    # Also for bf16 logits handed in directly: the functions cast them first.
    g = (torch.randn(4, 3, 5) * 3).to(torch.bfloat16)
    assert exit_probs(g).dtype == torch.float32 and torch.allclose(exit_probs(g).sum(0), torch.ones(3, 5), atol=1e-6)
    assert torch.equal(exit_cdf(g)[-1], torch.ones(3, 5))


def test_the_log_exit_probabilities_stay_finite_for_saturated_gates():
    g = torch.tensor([[60.0], [-60.0], [60.0]])  # lambda = 1 - 1e-26, 1e-26, ...
    log_p = exit_log_probs(g)
    assert bool(torch.isfinite(log_p).all()) and torch.allclose(log_p.exp().sum(0), torch.ones(1))


def test_the_cdf_is_the_cumulative_sum_of_p_and_ends_at_exactly_one():
    g = torch.randn(5, 4, 6) * 2
    cdf = exit_cdf(g)
    assert torch.allclose(cdf, torch.cumsum(exit_probs(g), 0), atol=1e-6)
    assert torch.equal(cdf[-1], torch.ones(4, 6))
    assert bool((cdf[1:] >= cdf[:-1] - 1e-7).all())  # monotone


def _official_q_exit(gate_logits, q):
    """Port of the threshold branch of OuroForCausalLM.forward (cumsum of the pdf, argmax, never-exceeded -> last)."""
    cumulative = torch.cumsum(_official_pdf(gate_logits), dim=0)
    mask = cumulative >= q
    steps = torch.argmax(mask.float(), dim=0)
    steps[~mask.any(dim=0)] = gate_logits.size(0) - 1
    return steps


@pytest.mark.parametrize("q", [0.0, 0.1, 0.5, 0.9, 0.999, 1.0])
def test_q_exit_picks_the_first_step_whose_cdf_reaches_q_like_the_official_code(q):
    g = torch.randn(4, 8, 16) * 2
    got = q_exit_steps(g, q)
    cdf = exit_cdf(g)
    for b in range(8):
        for s in range(16):
            first = next(t for t in range(4) if cdf[t, b, s] >= q)
            assert int(got[b, s]) == first
    # Same choice as the official code, except where float rounding of cumsum vs 1 - S_t sits exactly on q.
    agree = (got == _official_q_exit(g, q)).float().mean()
    assert float(agree) > 0.99


def test_q_zero_exits_at_the_first_step_and_q_one_at_the_last():
    g = torch.randn(4, 3, 5)
    assert torch.equal(q_exit_steps(g, 0.0), torch.zeros(3, 5, dtype=torch.long))
    assert torch.equal(q_exit_steps(g, 1.0), torch.full((3, 5), 3, dtype=torch.long))


# ----------------------------------------------------------------------------- Stage I objective (Eq. 4)
def test_stage_one_is_expected_loss_minus_beta_entropy_written_out_by_hand():
    torch.manual_seed(0)
    nll, g = torch.rand(4, 2, 5) * 3, torch.randn(4, 2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[1, 3:] = False
    p = _official_pdf(g)
    per_token = (p * nll).sum(0) + 0.2 * (p * p.log()).sum(0)  # sum p L - beta H, H = -sum p log p
    want = per_token[valid].mean()
    assert torch.allclose(stage_one_objective(nll, g, valid, beta=0.2), want, atol=1e-6)


def test_the_entropy_term_has_the_right_sign_and_matches_the_uniform_prior_kl_form():
    torch.manual_seed(1)
    nll, g = torch.rand(4, 2, 5), torch.randn(4, 2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    no_reg = stage_one_objective(nll, g, valid, beta=0.0)
    reg = stage_one_objective(nll, g, valid, beta=0.5)
    assert float(reg) < float(no_reg)  # -beta H with H > 0 lowers the loss
    # Negative ELBO with a uniform prior: sum p L + beta KL(p || 1/T) = Eq. 4 + beta log T.
    p = exit_probs(g)
    kl = (p * (p.log() - math.log(1 / 4))).sum(0).mean()
    assert torch.allclose(no_reg + 0.5 * kl, reg + 0.5 * math.log(4), atol=1e-5)


def test_with_equal_step_losses_the_entropy_term_drives_the_exit_distribution_to_uniform():
    g = torch.randn(4, 1, 3, requires_grad=True)
    nll = torch.ones(4, 1, 3)
    optimizer = torch.optim.SGD([g], lr=1.0)
    for _ in range(500):
        optimizer.zero_grad()
        stage_one_objective(nll, g, torch.ones(1, 3, dtype=torch.bool), beta=0.5).backward()
        optimizer.step()
    assert torch.allclose(exit_probs(g.detach()), torch.full((4, 1, 3), 0.25), atol=1e-2)


def test_without_entropy_the_objective_moves_all_mass_to_the_best_step():
    g = torch.zeros(3, 1, 1, requires_grad=True)
    nll = torch.tensor([3.0, 2.0, 1.0])[:, None, None]
    optimizer = torch.optim.SGD([g], lr=2.0)
    for _ in range(300):
        optimizer.zero_grad()
        stage_one_objective(nll, g, torch.ones(1, 1, dtype=torch.bool), beta=0.0).backward()
        optimizer.step()
    assert float(exit_probs(g.detach())[-1]) > 0.95  # the collapse the paper's entropy term is there to prevent


# ----------------------------------------------------------------------------- Stage II gate loss (Eq. 5-6)
def test_stage_two_matches_the_paper_formula_written_out_by_hand():
    torch.manual_seed(2)
    T, k, gamma = 4, 50.0, 0.005
    nll, g = torch.rand(T, 2, 5) * 2, torch.randn(T, 2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    total = 0.0
    for t in range(1, T):  # t = 2..T_max in the paper
        improvement = torch.clamp(nll[t - 1] - nll[t], min=0)
        w = torch.sigmoid(k * (improvement - gamma))
        lam = torch.sigmoid(g[t])
        total += (-(w * torch.log(1 - lam) + (1 - w) * torch.log(lam))).mean()
    want = total / T
    assert torch.allclose(stage_two_gate_loss(nll, g, valid, k, gamma), want, atol=1e-5)


def test_stage_two_teaches_continue_where_the_loss_still_falls_and_exit_where_it_stalls():
    """Step 2 improves token 0 a lot and token 1 not at all: the gate at step 2 learns lambda ~ 0 for token 0, and for
    token 1 the paper's label w = sigmoid(50 (0 - 0.005)) = 0.438, i.e. lambda -> 0.562 (more exit than continue)."""
    nll = torch.tensor([[[3.0, 2.0]], [[1.0, 2.0]]])  # [T=2, B=1, N=2]
    g = torch.zeros(2, 1, 2, requires_grad=True)
    optimizer = torch.optim.SGD([g], lr=5.0)
    for _ in range(300):
        optimizer.zero_grad()
        stage_two_gate_loss(nll, g, torch.ones(1, 2, dtype=torch.bool), 50.0, 0.005).backward()
        optimizer.step()
    lam = torch.sigmoid(g.detach()[1, 0])
    assert float(lam[0]) < 0.05 and float(lam[1]) == pytest.approx(1 - torch.sigmoid(torch.tensor(-0.25)).item(), abs=1e-2)
    assert torch.equal(g.grad[0], torch.zeros(1, 2))  # step 1 has no improvement term


def test_stage_two_detaches_the_lm_and_only_the_gate_gets_a_gradient():
    model = _model(stage=2).train()
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {"backbone.gate.proj.weight", "backbone.gate.proj.bias"}
    loss = get_loss(VARIANT)(model, _batch(_ids()))
    loss.backward()
    grads = {n for n, p in model.named_parameters() if p.grad is not None}
    assert grads == {"backbone.gate.proj.weight", "backbone.gate.proj.bias"} and torch.isfinite(loss)


def test_stage_two_loads_a_stage_one_checkpoint_and_training_changes_only_the_gate(tmp_path):
    stage_one = _model(seed=3)
    path = tmp_path / "last.pt"
    torch.save({"model_state_dict": stage_one.state_dict()}, path)
    cfg = _cfg(stage=2)
    cfg.model.ouro_stage2_init_checkpoint = str(path)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert all(torch.equal(before[k], v) for k, v in stage_one.state_dict().items())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        optimizer.zero_grad()
        get_loss(VARIANT)(model, _batch(_ids())).backward()
        optimizer.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(before[k], v)}
    assert changed == {"backbone.gate.proj.weight", "backbone.gate.proj.bias"}


def test_stage_two_runs_the_frozen_lm_in_eval_mode_so_its_losses_are_deterministic():
    """Dropout and the noisy MoE router stay off in the frozen LM: two calls give the same labels and the same loss."""
    cfg = _cfg(stage=2, ffn="moe")
    cfg.model.moe_router, cfg.model.dropout = "noisy_topk", 0.2
    torch.manual_seed(0)
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg).train()
    batch = _batch(_ids())
    first, second = get_loss(VARIANT)(model, batch), get_loss(VARIANT)(model, batch)
    assert torch.equal(first.detach(), second.detach()) and model.training and model.backbone.training
    # The same per-step losses as an explicit eval-mode run.
    model.eval()
    states, _ = model.backbone.run_steps(batch["input_ids"])
    targets = batch["labels"][:, :-1]
    nll = torch.stack([F.cross_entropy(model.backbone.lm_head(h)[:, :-1].transpose(1, 2), targets, reduction="none") for h in states])
    gates = torch.stack([model.backbone.gate(h) for h in states])
    want = stage_two_gate_loss(nll, gates[:, :, :-1], targets != -100, 50.0, 0.005)
    assert torch.allclose(first.detach(), want.detach(), atol=1e-6)


def test_stage_two_with_a_missing_checkpoint_is_refused(tmp_path):
    cfg = _cfg(stage=2)
    cfg.model.ouro_stage2_init_checkpoint = str(tmp_path / "nope.pt")
    with pytest.raises(FileNotFoundError):
        get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)


# ----------------------------------------------------------------------------- the architecture against hand-written references
def test_the_sandwich_block_has_a_norm_before_and_after_each_sub_layer():
    cfg = _cfg()
    torch.manual_seed(0)
    block = OuroBackbone(VOCAB, cfg.model).layers[0].eval()
    assert isinstance(block, SandwichTransformerBlock)
    with torch.no_grad():
        for norm in (block.norm1, block.norm2, block.attn_out_norm, block.ffn_out_norm):
            norm.weight.copy_(torch.rand_like(norm.weight) + 0.5)
        x = torch.randn(2, S, D)
        positions = torch.arange(S)
        h = x + block.attn_out_norm(block.attn(block.norm1(x), positions, None, None))
        want = h + block.ffn_out_norm(block.ffn(block.norm2(h)))
        assert torch.allclose(block(x, positions), want, atol=1e-6)


def _reference_steps(model, ids):
    """The official OuroModel loop written plainly: blocks, then the final norm, fed into the next step."""
    bb = model.backbone
    positions = torch.arange(ids.size(1))
    with torch.no_grad():
        h = bb.token_emb(ids)
        states, gates = [], []
        for _ in range(bb.max_steps):
            for block in bb.layers:
                h = block(h, positions, None, None)
            h = bb.norm(h)
            states.append(h)
            gates.append(bb.gate.proj(h).squeeze(-1))
        return states, torch.stack(gates)


def test_every_step_reuses_the_same_blocks_and_matches_the_reference_loop():
    model = _model(steps=3).eval()
    ids = _ids()
    states, gates = model.backbone.run_steps(ids)
    ref_states, ref_gates = _reference_steps(model, ids)
    assert len(states) == 3 and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(states, ref_states))
    assert torch.allclose(gates, ref_gates, atol=1e-5)
    assert not torch.allclose(states[0], states[1])  # the steps really differ


@pytest.mark.parametrize("q", [0.0, 0.3, 0.6, 0.9, 1.0])
def test_q_exit_logits_are_each_tokens_logits_at_its_first_step_past_q(q):
    model = _model(q=q).eval()
    _spread_gate(model)
    ids = _ids()
    ref_states, ref_gates = _reference_steps(model, ids)
    steps = q_exit_steps(ref_gates, q)  # [B, S]
    want = torch.stack([model.backbone.lm_head(ref_states[int(steps[b, s])][b, s]) for b in range(3) for s in range(S)])
    with torch.no_grad():
        got = model({"input_ids": ids}).reshape(-1, VOCAB)
    assert torch.allclose(got, want, atol=1e-5)


def test_the_gate_spread_really_gives_different_exit_steps():
    model = _model(q=0.5).eval()
    _spread_gate(model)
    _, gates = model.backbone.run_steps(_ids())
    assert len(set(q_exit_steps(gates, 0.5).flatten().tolist())) > 1


@pytest.mark.parametrize("exit_step", [1, 2, 4])
def test_fixed_mode_runs_only_that_many_steps_and_returns_that_steps_logits(exit_step):
    model = _model(mode="fixed", exit_step=exit_step).eval()
    calls = []
    original = model.backbone._step
    model.backbone._step = lambda h, m: calls.append(1) or original(h, m)
    ids = _ids()
    with torch.no_grad():
        got = model({"input_ids": ids})
    assert len(calls) == exit_step
    model.backbone._step = original
    ref_states, _ = _reference_steps(model, ids)
    assert torch.allclose(got, model.backbone.lm_head(ref_states[exit_step - 1]), atol=1e-5)


def test_an_exit_step_of_zero_is_rejected_not_treated_as_unset():
    model = _model(mode="fixed").eval()
    with pytest.raises(ValueError, match="num_steps=0"):
        model.backbone(_ids(), exit_mode="fixed", exit_step=0)
    with pytest.raises(ValueError, match="num_steps=0"):
        model.backbone.next_token_logits(_ids(), exit_mode="fixed", exit_step=0)


def test_the_batch_can_override_the_exit_step():
    model = _model(q=1.0).eval()
    ids = _ids()
    ref_states, _ = _reference_steps(model, ids)
    with torch.no_grad():
        got = model({"input_ids": ids, "exit_step": 2})
    assert torch.allclose(got, model.backbone.lm_head(ref_states[1]), atol=1e-5)


def test_the_parameter_count_does_not_grow_with_t_max():
    assert sum(p.numel() for p in _model(steps=1).parameters()) == sum(p.numel() for p in _model(steps=8).parameters())


def test_the_gate_starts_at_one_half_and_stays_on_adamw():
    model = _model()
    assert float(model.backbone.gate.proj.bias.detach()) == 0.0
    flags = {n: is_hidden_matrix(n, p) for n, p in model.named_parameters()}
    assert not flags["backbone.gate.proj.weight"] and flags["backbone.layers.0.attn.proj.weight"]


# ----------------------------------------------------------------------------- generation with early exit
@pytest.mark.parametrize("q", [0.0, 0.4, 0.8, 1.0])
def test_next_token_logits_equal_the_full_forward_at_the_last_position(q):
    model = _model(q=q).eval()
    _spread_gate(model)
    ids = _ids(4, seed=5)
    with torch.no_grad():
        full = model({"input_ids": ids})[:, -1]
    fast, exited = model.next_token_logits({"input_ids": ids})
    _, gates = model.backbone.run_steps(ids)
    assert torch.allclose(fast, full, atol=1e-5)
    assert torch.equal(exited, q_exit_steps(gates, q)[:, -1] + 1)


def test_early_exit_really_skips_the_later_steps():
    model = _model(q=0.5).eval()
    with torch.no_grad():
        model.backbone.gate.proj.bias.fill_(10.0)  # lambda ~ 1: CDF(1) ~ 1 >= q
    calls = []
    original = model.backbone._step
    model.backbone._step = lambda h, m: calls.append(1) or original(h, m)
    _, exited = model.next_token_logits({"input_ids": _ids()})
    assert len(calls) == 1 and exited.tolist() == [1, 1, 1]


def test_fixed_mode_generation_uses_the_fixed_step():
    model = _model(mode="fixed", exit_step=3).eval()
    ids = _ids()
    logits, exited = model.next_token_logits({"input_ids": ids})
    ref_states, _ = _reference_steps(model, ids)
    assert exited.tolist() == [3, 3, 3] and torch.allclose(logits, model.backbone.lm_head(ref_states[2][:, -1]), atol=1e-5)


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_registered_sampler_generates_tokens(ffn, tiny_tokenizer):
    model = _model(ffn=ffn, q=0.5)
    _spread_gate(model)
    torch.manual_seed(0)
    out = get_sampler(VARIANT)(model, tiny_tokenizer, torch.tensor([[5, 6, 7]]), max_new_tokens=5, temperature=1.0)
    assert out.shape[0] == 1 and 4 <= out.shape[1] <= 8 and torch.equal(out[:, :3], torch.tensor([[5, 6, 7]]))
    out, history = get_sampler(VARIANT)(model, tiny_tokenizer, torch.tensor([[5, 6]]), max_new_tokens=3, return_history=True)
    assert history[0][0] == 0.0


# ----------------------------------------------------------------------------- causality, masks and determinism
@pytest.mark.parametrize("mode,q", [("q_exit", 0.5), ("q_exit", 1.0), ("fixed", 1.0)])
def test_a_position_never_sees_later_tokens(mode, q):
    model = _model(mode=mode, q=q, exit_step=2 if mode == "fixed" else None).eval()
    _spread_gate(model)
    ids = _ids(1, seed=4)
    with torch.no_grad():
        short, long = model({"input_ids": ids[:, :6]}), model({"input_ids": ids})
    assert torch.allclose(short, long[:, :6], atol=1e-5)
    changed = ids.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        other = model({"input_ids": changed})
    assert torch.allclose(long[:, :7], other[:, :7], atol=1e-5) and not torch.allclose(long[:, 8:], other[:, 8:])


def test_document_masks_reach_every_step():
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


def test_evaluation_is_deterministic():
    model = _model(ffn="moe").eval()
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model({"input_ids": ids}), model({"input_ids": ids}))


def test_the_validation_loss_is_the_plain_loss_of_the_exit_selected_logits():
    model = _model(q=0.5).eval()
    _spread_gate(model)
    batch = _batch(_ids())
    with torch.no_grad():
        got = get_loss(VARIANT)(model, batch)
        logits = model(batch)
    want = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), batch["labels"][:, :-1].reshape(-1))
    assert torch.allclose(got, want, atol=1e-5)


def test_the_training_loss_is_the_stage_one_objective_over_every_step():
    model = _model(beta=0.3).train()
    batch = _batch(_ids())
    torch.manual_seed(0)
    got = get_loss(VARIANT)(model, batch)
    model.eval()
    states, gates = model.backbone.run_steps(batch["input_ids"])  # dropout is 0: train and eval steps are equal
    targets = batch["labels"][:, :-1]
    nll = torch.stack([F.cross_entropy(model.backbone.lm_head(h)[:, :-1].transpose(1, 2), targets, reduction="none") for h in states])
    want = stage_one_objective(nll, gates[:, :, :-1], targets != -100, beta=0.3)
    assert torch.allclose(got, want, atol=1e-5)


# ----------------------------------------------------------------------------- MoE balancing loss across steps
def test_the_moe_balancing_loss_averages_every_gradient_step():
    model = _model(ffn="moe", steps=3).train()
    per_call = []
    hooks = [m.register_forward_hook(lambda mod, i, o: per_call.append(mod.aux_loss.detach().clone()))
             for m in model.modules() if isinstance(m, DeepseekMoE)]
    model.backbone.run_steps(_ids())
    for h in hooks:
        h.remove()
    n_moe = sum(isinstance(m, DeepseekMoE) for m in model.modules())
    assert len(per_call) == 3 * n_moe
    per_step = torch.stack(per_call).reshape(3, n_moe).sum(1)  # each step's balancing loss over all layers
    assert not torch.allclose(per_step[0], per_step[-1])  # the steps route differently: the last alone would be wrong
    assert torch.allclose(model.backbone.moe_balance_loss.detach(), per_step.mean(), atol=1e-6)


def test_the_moe_balancing_loss_is_zero_in_eval_and_without_gradient_and_in_the_loss_while_training():
    model = _model(ffn="moe").eval()
    model.backbone.run_steps(_ids())
    assert float(model.backbone.moe_balance_loss) == 0.0
    model.train()
    with torch.no_grad():
        model.backbone.run_steps(_ids())
    assert float(model.backbone.moe_balance_loss) == 0.0
    batch = _batch(_ids())
    torch.manual_seed(0)
    with_aux = get_loss(VARIANT)(model, batch)
    balance = model.backbone.moe_balance_loss.detach()
    model.cfg.model.moe_aux_loss_coef = 0.0
    torch.manual_seed(0)
    without = get_loss(VARIANT)(model, batch)
    assert float(balance) > 0 and torch.allclose((with_aux - without).detach(), 0.01 * balance, atol=1e-5)


# ----------------------------------------------------------------------------- registry and config
def test_the_variant_loss_sampler_and_collate_are_registered():
    from hale_llm.models.models_looped_ouro.loss import ouro_loss
    from hale_llm.models.models_looped_ouro.model import OuroLM
    from hale_llm.models.models_looped_ouro.sample import sample_ouro

    assert get_variant(VARIANT) is OuroLM and get_loss(VARIANT) is ouro_loss and get_sampler(VARIANT) is sample_ouro
    assert get_collate(VARIANT) is collate_autoregressive


def test_the_nano_config_loads_with_every_ouro_knob():
    cfg = load_config("configs/autoregressive_moe_ouro/nano.yaml")
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe" and m.norm_type == "rms" and not m.tie_embeddings
    assert (m.ouro_max_steps, m.ouro_entropy_beta, m.ouro_stage) == (4, 0.1, 1)
    assert (m.ouro_gate_slope, m.ouro_gate_threshold, m.ouro_exit_mode, m.ouro_exit_threshold) == (50.0, 0.005, "q_exit", 1.0)
    assert m.ouro_exit_step is None and m.ouro_stage2_init_checkpoint is None
    model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    assert len(model.backbone.layers) == m.n_layers == 8


@pytest.mark.parametrize("field,value", [
    ("ouro_max_steps", 0), ("ouro_entropy_beta", -0.1), ("ouro_gate_slope", 0.0),
    ("ouro_exit_threshold", 1.5), ("ouro_exit_threshold", -0.1), ("ouro_exit_step", 5), ("ouro_exit_step", 0),
])
def test_the_config_rejects_bad_ouro_settings(field, value):
    cfg = load_config("configs/autoregressive_moe_ouro/nano.yaml")
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_stage_two_needs_at_least_two_steps():
    cfg = load_config("configs/autoregressive_moe_ouro/nano.yaml")
    cfg.model.ouro_stage, cfg.model.ouro_max_steps = 2, 1
    with pytest.raises(ValueError, match="ouro_stage=2"):
        cfg.model._check_shapes()


def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    cfg = _cfg(ffn="moe")
    with torch.device("meta"):
        model = get_variant(VARIANT)(vocab_size=VOCAB, cfg=cfg)
    assert sum(p.numel() for p in model.parameters()) > 0


# ----------------------------------------------------------------------------- training
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_few_training_steps_on_a_fixed_batch_lower_the_loss_and_every_part_gets_a_gradient(ffn):
    model = _model(ffn=ffn).train()
    batch = _batch(_ids(4, seed=8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for step in range(15):
        optimizer.zero_grad()
        loss = get_loss(VARIANT)(model, batch)
        loss.backward()
        if step == 0:
            names = {n.split(".")[1] for n, p in model.named_parameters() if p.grad is not None and bool((p.grad != 0).any())}
            assert {"token_emb", "layers", "norm", "gate", "lm_head"} <= names
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.8 * losses[0]


def test_the_real_trainer_trains_the_ouro_model_and_the_checkpoint_loads_back(tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(ffn="moe", steps=3, layers=1)
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 50, None, 4, 3e-3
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
    fresh = get_variant(VARIANT)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)  # strict
    # The real checkpoint initialises Stage II through a tensors-only (weights_only=True) load.
    stage_two = cfg.model_copy(deep=True)
    stage_two.model.ouro_stage, stage_two.model.ouro_stage2_init_checkpoint = 2, cfg.train.checkpoint_path
    gate_only = get_variant(VARIANT)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=stage_two)
    assert all(torch.equal(v.cpu(), state[k].cpu()) for k, v in gate_only.state_dict().items())
