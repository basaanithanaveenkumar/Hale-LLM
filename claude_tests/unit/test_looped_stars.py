"""STARS (arXiv 2605.26733) on Parcae: the Jacobian regularizer, the log-normal depths, the variant and its training."""

import math

import pytest
import torch
from torch import nn

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.nn.looped_stars import LogNormalDepthSampler, LoopJacobianRegularizer, StarsLoopedBackbone
from hale_llm.nn.moe import auxiliary_loss
from hale_llm.nn.moe.deepseek_moe import DeepseekMoE
from hale_llm.registry import get_loss, get_sampler, get_variant

VARIANT = "autoregressive_moe_looped_stars"
CONFIG = "configs/autoregressive_moe_looped_stars/nano.yaml"
VOCAB, S, D = 40, 12, 32


def _cfg(mean=4, backprop=None, sampling="fixed", ffn="mlp", coef=0.1, start=0.0, **stars):
    cfg = load_config(CONFIG)
    cfg.set_context_window(S)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.ffn_type = D, 4, 64, 0.0, ffn
    m.moe_hidden_dim, m.moe_router = 48, "topk"
    m.n_layers, m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers = 4, 1, 2, 1
    m.loop_mean_recurrence, m.loop_mean_backprop, m.loop_sampling = mean, backprop, sampling
    # Parcae's default init (scaled_zero) makes every block the identity at the start, which would make most of the
    # checks below vacuous (e.g. the Jacobian of an identity block does not depend on B), so these tests use small_init.
    m.loop_init = "small_init"
    m.stars_coef, m.stars_start_fraction = coef, start
    for key, value in stars.items():
        setattr(m, f"stars_{key}", value)
    return cfg


def _model(seed=0, **kwargs):
    cfg = _cfg(**kwargs)
    torch.manual_seed(seed)
    return get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)


def _batch(batch=3, seed=0):
    ids = torch.randint(0, VOCAB, (batch, S), generator=torch.Generator().manual_seed(seed))
    return {"input_ids": ids, "labels": ids.clone()}


# ----------------------------------------------------------------------------- the regularizer on known Jacobians
class _Linear(nn.Module):
    """``x -> x W^T`` on the last axis: its Jacobian is ``W`` for every row."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        return x @ self.weight.t()


def test_a_scaled_identity_gives_exactly_c_squared_for_any_direction():
    """J = c I: ||v^T J||^2 = c^2 ||v||^2 = c^2 for every unit v, so even one draw is exact."""
    step = _Linear(2.5 * torch.eye(6))
    for seed in range(5):
        torch.manual_seed(seed)
        assert float(LoopJacobianRegularizer()(step, torch.randn(2, 3, 6)).detach()) == pytest.approx(6.25, rel=1e-5)


def test_many_power_iterations_converge_to_the_spectral_radius_squared_not_the_largest_singular_value():
    """v <- v^T J / ||.|| is power iteration on J^T: it finds the dominant EIGENvalue, rho(J), as the paper says."""
    torch.manual_seed(0)
    basis = torch.randn(8, 8) + 3 * torch.eye(8)  # non-orthogonal eigenvectors: W is not normal, so rho < sigma_max
    weight = basis @ torch.diag(torch.tensor([3.0, 1.5, 1.0, 0.8, 0.5, 0.3, 0.2, -0.1])) @ torch.linalg.inv(basis)
    assert float(torch.linalg.matrix_norm(weight, ord=2)) > 3.5
    penalty = LoopJacobianRegularizer(power_iters=100)(_Linear(weight), torch.randn(2, 5, 8))
    assert float(penalty.detach()) == pytest.approx(9.0, rel=1e-4)


def test_one_iteration_is_an_unbiased_estimate_of_the_frobenius_norm_squared_over_n():
    """E||v^T J||^2 = ||J||_F^2 / n for v uniform on the unit sphere (the Hutchinson view of the official code)."""
    torch.manual_seed(1)
    weight = torch.randn(6, 6)
    step, state = _Linear(weight), torch.randn(4, 6)  # J = blockdiag(W, W, W, W), n = 24
    regularizer = LoopJacobianRegularizer()
    draws = torch.stack([regularizer(step, state).detach() for _ in range(4000)])
    expected = 4 * float(weight.pow(2).sum()) / 24
    assert float(draws.mean()) == pytest.approx(expected, rel=0.05)


def test_the_gradient_reaches_the_steps_parameters_and_matches_the_analytic_one():
    """penalty = c^2 for J = c I, so d penalty / dc = 2c (create_graph=True makes this second-order gradient exist)."""
    scale = nn.Parameter(torch.tensor(1.7))
    penalty = LoopJacobianRegularizer()(lambda x: scale * x, torch.randn(3, 4))
    penalty.backward()
    assert float(scale.grad) == pytest.approx(3.4, rel=1e-5)


def test_the_penalty_does_not_reach_the_state_that_was_passed_in():
    weight = nn.Parameter(torch.eye(4))
    earlier = torch.randn(2, 4, requires_grad=True)
    LoopJacobianRegularizer()(lambda x: x @ weight.t(), earlier * 3.0).backward()
    assert earlier.grad is None and weight.grad is not None


def test_the_regularizer_refuses_no_grad_bad_iterations_and_shape_changes():
    with pytest.raises(ValueError):
        LoopJacobianRegularizer(power_iters=0)
    with torch.no_grad(), pytest.raises(RuntimeError):
        LoopJacobianRegularizer()(lambda x: 2 * x, torch.randn(3))
    with pytest.raises(ValueError):
        LoopJacobianRegularizer()(lambda x: x[:2] * 2, torch.randn(3))


# ----------------------------------------------------------------------------- the log-normal depths
def test_log_normal_depths_are_shared_by_the_batch_and_stay_in_range():
    sampler = LogNormalDepthSampler(2.0, 0.7, 1, 6)
    torch.manual_seed(0)
    for _ in range(200):
        depths = sampler.sample(5)
        assert depths.dtype == torch.long and depths.shape == (5,)
        assert bool((depths == depths[0]).all()) and 1 <= int(depths[0]) <= 6


def test_log_normal_depths_have_the_distributions_mean_when_unclipped():
    sampler = LogNormalDepthSampler(1.7, 0.4, 1, 1000)
    torch.manual_seed(0)
    draws = torch.stack([sampler.sample(1)[0] for _ in range(5000)]).float()
    assert float(draws.mean()) == pytest.approx(sampler.mean_recurrence, rel=0.05)


@pytest.mark.parametrize("kwargs", [{"sigma": 0.0}, {"t_min": 0}, {"t_min": 5, "t_max": 4}])
def test_the_log_normal_sampler_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        LogNormalDepthSampler(**{"mu": 1.0, "sigma": 0.5, **kwargs})


# ----------------------------------------------------------------------------- config and registry
def test_the_nano_config_inherits_parcae_and_sets_the_stars_defaults():
    cfg = load_config(CONFIG)
    m = cfg.model
    assert cfg.variant == VARIANT and m.ffn_type == "moe"
    assert (m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers, m.loop_mean_recurrence) == (2, 4, 2, 8)
    assert (m.stars_coef, m.stars_power_iters, m.stars_start_fraction, m.stars_loop_sampling) == (0.1, 1, 0.2, "parcae")
    assert cfg.experiment.name == "autoregressive_moe_looped_stars_nano"


@pytest.mark.parametrize(
    "field,value",
    [("stars_coef", 1.0), ("stars_coef", -0.1), ("stars_power_iters", 0), ("stars_start_fraction", 1.5),
     ("stars_log_normal_sigma", 0.0), ("stars_loop_min", 0), ("stars_loop_max", 0)],
)
def test_the_config_rejects_bad_stars_settings(field, value):
    cfg = load_config(CONFIG)
    setattr(cfg.model, field, value)
    with pytest.raises(ValueError):
        cfg.model._check_shapes()


def test_every_registry_knows_the_variant():
    assert get_variant(VARIANT).__name__ == "StarsLoopedAutoregressiveLM"
    assert callable(get_loss(VARIANT)) and get_sampler(VARIANT) is sample_autoregressive and callable(get_collate(VARIANT))


def test_the_model_builds_under_the_meta_device_like_the_dry_run_does():
    cfg = _cfg(ffn="moe")
    with torch.device("meta"):
        model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    assert isinstance(model.backbone, StarsLoopedBackbone)


# ----------------------------------------------------------------------------- the variant
@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_a_training_pass_gives_logits_a_positive_penalty_and_gradients_for_both_ffn_types(ffn):
    model = _model(ffn=ffn, sampling="poisson").train()
    batch = _batch()
    loss = get_loss(VARIANT)(model, batch)
    loss.backward()
    penalty = model.backbone.jacobian_penalty
    assert model({"input_ids": batch["input_ids"]}).shape == (3, S, VOCAB)
    assert torch.isfinite(loss) and penalty is not None and float(penalty) > 0 and penalty.dim() == 0
    assert all(p.grad is not None for p in model.backbone.recurrent.parameters() if p.requires_grad)
    assert set(model.loss_parts) >= {"ntp_loss", "stars_jacobian_penalty"}
    assert ("moe_balance_loss" in model.loss_parts) == (ffn == "moe")


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_loss_is_one_minus_lambda_times_next_token_plus_lambda_times_penalty_plus_balance(ffn):
    model = _model(ffn=ffn, coef=0.3).train()
    loss = get_loss(VARIANT)(model, _batch())
    parts = model.loss_parts
    balance = float(parts["moe_balance_loss"]) * model.cfg.model.moe_aux_loss_coef if ffn == "moe" else 0.0
    expected = 0.7 * float(parts["ntp_loss"]) + 0.3 * float(parts["stars_jacobian_penalty"]) + balance
    assert float(loss) == pytest.approx(expected, rel=1e-5)


def test_the_penalty_is_off_when_the_coefficient_is_zero():
    model = _model(coef=0.0).train()
    loss = get_loss(VARIANT)(model, _batch())
    assert model.backbone.jacobian_penalty is None and "stars_jacobian_penalty" not in model.loss_parts
    assert float(loss) == pytest.approx(float(model.loss_parts["ntp_loss"]))


def test_the_penalty_starts_at_the_configured_fraction_of_training():
    model = _model(start=0.2).train()
    model.set_training_progress(0.1)
    get_loss(VARIANT)(model, _batch())
    assert model.backbone.jacobian_penalty is None
    model.set_training_progress(0.2)
    get_loss(VARIANT)(model, _batch())
    assert model.backbone.jacobian_penalty is not None


def test_the_penalty_trains_the_loop_map_but_not_the_prelude():
    """Official code: x_end is detached. Here the injected e is detached too, so only the loop map is penalised."""
    model = _model().train()
    model({"input_ids": _batch()["input_ids"]})
    model.backbone.jacobian_penalty.backward()
    backbone = model.backbone
    assert all(p.grad is None for p in backbone.prelude.parameters())
    assert backbone.token_emb.weight.grad is None
    assert backbone.injection.log_a.grad is not None and float(backbone.injection.input_matrix.grad.abs().sum()) > 0
    assert any(float(p.grad.abs().sum()) > 0 for p in backbone.recurrent.parameters())


def test_evaluation_computes_no_penalty_and_is_deterministic():
    model = _model(ffn="moe").eval()
    batch = _batch()
    with torch.no_grad():
        first, second = model({"input_ids": batch["input_ids"]}), model({"input_ids": batch["input_ids"]})
        loss = get_loss(VARIANT)(model, batch)
    assert model.backbone.jacobian_penalty is None and torch.equal(first, second)
    assert float(model.backbone.moe_balance_loss) == 0.0 and torch.isfinite(loss)


def test_a_position_never_sees_later_tokens():
    model = _model(ffn="moe").eval()
    ids = _batch(2)["input_ids"]
    changed = ids.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        a, b = model({"input_ids": ids}), model({"input_ids": changed})
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5) and not torch.allclose(a[:, 7:], b[:, 7:])


def test_without_the_penalty_the_model_matches_parcae_exactly():
    """With coef 0 the STARS backbone is Parcae's: same parameters, same eval logits."""
    stars = _model(seed=3, coef=0.0).eval()
    parcae_cfg = _cfg(coef=0.0)
    parcae_cfg.variant = "autoregressive_moe_looped"
    parcae = get_variant("autoregressive_moe_looped")(vocab_size=VOCAB, cfg=parcae_cfg).eval()
    parcae.load_state_dict(stars.state_dict())
    ids = _batch()["input_ids"]
    with torch.no_grad():
        assert torch.allclose(stars({"input_ids": ids}), parcae({"input_ids": ids}))


# ----------------------------------------------------------------------------- MoE balancing across loops
def _record_moe_calls(backbone):
    """Every DeepseekMoE call: (layer, aux_loss after the call, was autograd recording)."""
    calls = []
    for layer in backbone.modules():
        if isinstance(layer, DeepseekMoE):
            layer.register_forward_hook(lambda mod, _in, _out: calls.append((mod, mod.aux_loss.detach(), torch.is_grad_enabled())))
    return calls


@pytest.mark.parametrize("coef", [0.1, 0.0])
def test_the_balance_loss_averages_the_gradient_loops_and_ignores_the_jacobian_step(coef):
    mean, backprop = 5, 3
    model = _model(ffn="moe", mean=mean, backprop=backprop, coef=coef).train()
    backbone = model.backbone
    calls = _record_moe_calls(backbone)
    model({"input_ids": _batch()["input_ids"]})

    recurrent = set(backbone._recurrent_moe)
    once = [aux for layer, aux, _ in calls if layer not in recurrent]
    per_call = [aux for layer, aux, _ in calls if layer in recurrent]
    n_layers = len(recurrent)
    rounds = [sum(per_call[i:i + n_layers]) for i in range(0, len(per_call), n_layers)]  # one sum per recurrent call
    jacobian_calls = 1 if coef > 0 else 0
    assert len(rounds) == mean + jacobian_calls and len(once) == 2  # prelude and coda, one MoE layer each
    expected = sum(once) + torch.stack(rounds[mean - backprop:mean]).mean()
    assert torch.allclose(backbone.moe_balance_loss, expected, atol=1e-6)
    # The naive read of the layers' aux_loss holds only the LAST recurrent call: the Jacobian step's when it runs.
    assert torch.allclose(auxiliary_loss(backbone).detach(), sum(once) + rounds[-1], atol=1e-6)


def test_the_balance_loss_gets_a_gradient_through_the_router():
    model = _model(ffn="moe").train()
    model({"input_ids": _batch()["input_ids"]})
    model.backbone.moe_balance_loss.backward()
    routers = [p for n, p in model.backbone.recurrent.named_parameters() if "router" in n]
    assert routers and any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in routers)


# ----------------------------------------------------------------------------- depth sampling inside the model
def _spy_depths(model):
    seen = []
    original = model.backbone._loop_depths

    def spy(*args):
        depths = original(*args)
        seen.append(depths.clone())
        return depths

    model.backbone._loop_depths = spy
    return seen


def test_log_normal_sampling_gives_one_depth_per_batch_in_training_and_the_eval_depth_otherwise():
    model = _model(loop_sampling="log_normal", log_normal_mu=1.0, log_normal_sigma=0.5, loop_min=2, loop_max=5).train()
    seen = _spy_depths(model)
    torch.manual_seed(0)
    for seed in range(10):
        model({"input_ids": _batch(seed=seed)["input_ids"]})
    assert all(bool((d == d[0]).all()) and 2 <= int(d[0]) <= 5 for d in seen)
    model.eval()
    with torch.no_grad():
        model({"input_ids": _batch()["input_ids"]})
    assert bool((seen[-1] == model.backbone.eval_recurrence).all())


# ----------------------------------------------------------------------------- generation and the trainer
def test_generation_works_and_computes_no_penalty(tiny_tokenizer):
    model = _model(ffn="moe")
    prompt = torch.randint(2, VOCAB, (2, 4), generator=torch.Generator().manual_seed(0))
    out = get_sampler(VARIANT)(model, tiny_tokenizer, prompt, 5, temperature=1.0)
    assert out.shape[0] == 2 and 4 < out.shape[1] <= 9 and model.backbone.jacobian_penalty is None


def _train_cfg(tmp_path, ffn, steps=60):
    cfg = _cfg(mean=3, sampling="poisson", ffn=ffn, start=0.1)
    m = cfg.model
    m.n_layers, m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers = 3, 1, 1, 1
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = steps, None, 4, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "run" / "model.pt")
    cfg.train.lean.save_every, cfg.train.lean.eval_every, cfg.train.lean.keep_best = 0, 0, 0
    cfg.train.lean.warmup_steps, cfg.train.lean.compile, cfg.train.lean.precision = 2, False, "fp32"
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.set_context_window(16)
    return cfg


@pytest.mark.parametrize("ffn", ["mlp", "moe"])
def test_the_real_trainer_trains_the_stars_model_and_the_loss_falls(ffn, tiny_tokenizer, tmp_path):
    """Integration: lean trainer, Parcae depths, the penalty switched on at 10% of the steps, double backward."""
    from hale_llm.training.lean_trainer import train_lean

    cfg = _train_cfg(tmp_path, ffn)
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]
    state = torch.load(cfg.train.checkpoint_path, weights_only=False)["model_state_dict"]
    fresh = get_variant(cfg.variant)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    fresh.load_state_dict(state)  # strict: no extra state from the regularizer


def test_bf16_autocast_training_on_cpu_runs_and_the_loss_falls(tiny_tokenizer, tmp_path):
    """Integration: the double backward also works under bf16 autocast (the penalty is summed in float32)."""
    from hale_llm.training.lean_trainer import train_lean

    cfg = _train_cfg(tmp_path, "moe")
    cfg.train.lean.precision = "bf16"
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]


def test_torch_compile_is_refused_while_the_penalty_is_on():
    cfg = _cfg(coef=0.1)
    cfg.train.lean.compile = True
    with pytest.raises(ValueError, match="double backward"):
        get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    cfg.model.stars_coef = 0.0  # without the penalty, compiling is allowed
    assert get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg) is not None
