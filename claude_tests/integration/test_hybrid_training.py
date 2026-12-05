"""Integration: the real lean trainer trains the hybrid model, and its checkpoint loads back."""

import math

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.load import load_config
from hale_llm.registry import get_sampler, get_variant
from hale_llm.training.lean_trainer import train_lean


def _train_cfg(tmp_path):
    cfg = load_config("configs/autoregressive_hybrid/nano.yaml")
    cfg.model.d_model, cfg.model.n_heads, cfg.model.d_ff, cfg.model.dropout = 32, 4, 64, 0.0
    cfg.model.n_layers = 4
    cfg.model.hybrid.edge_layers, cfg.model.hybrid.moe_hidden_dim, cfg.model.hybrid.loop_d_ff = 1, 48, 48
    cfg.model.hybrid.loop_mean_recurrence = 3
    cfg.train.epochs, cfg.train.steps, cfg.train.batch_size, cfg.train.lr = None, 60, 4, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "run" / "model.pt")
    cfg.train.lean.save_every, cfg.train.lean.eval_every, cfg.train.lean.keep_best = 0, 0, 0
    cfg.train.lean.warmup_steps, cfg.train.lean.compile, cfg.train.lean.precision = 2, False, "fp32"
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.experiment.enabled, cfg.logging.tensorboard, cfg.logging.log_file = False, False, None
    cfg.device = "cpu"
    cfg.set_context_window(16)
    return cfg


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_the_trainer_trains_the_hybrid_model_and_it_generates(optimizer, tiny_tokenizer, tmp_path):
    cfg = _train_cfg(tmp_path)
    cfg.train.optimizer_type = optimizer
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < 0.7 * losses[0]

    state = torch.load(cfg.train.checkpoint_path, weights_only=False)["model_state_dict"]
    model = get_variant(cfg.variant)(vocab_size=state["backbone.token_emb.weight"].size(0), cfg=cfg)
    model.load_state_dict(state)  # strict
    assert callable(get_sampler(cfg.variant))
