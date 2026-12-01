"""``hale-llm-speculative-bench`` end to end on a tiny checkpoint saved the way the trainer saves one."""

from __future__ import annotations

import pytest

import hale_llm.models  # noqa: F401
from hale_llm.cli import speculative_bench
from hale_llm.config.schema import load_config
from hale_llm.registry import get_variant
from hale_llm.runtime import CheckpointStore


def test_load_prompts_reads_one_per_line(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text("one\n\n two \n", encoding="utf-8")
    assert speculative_bench.load_prompts(str(path)) == ["one", " two "]
    assert len(speculative_bench.load_prompts(None)) >= 5


def test_an_empty_runs_folder_exits_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="no ablation_"):
        speculative_bench.main(["--runs-root", str(tmp_path), "--out-dir", str(tmp_path / "out")])


def test_a_run_without_a_tokenizer_is_reported_not_fatal(tmp_path):
    cfg = load_config("configs/autoregressive_mtp/dense_nano.yaml")
    cfg.set_context_window(64)
    cfg.model.d_model, cfg.model.n_heads, cfg.model.n_layers, cfg.model.d_ff = 32, 4, 2, 64
    model = get_variant(cfg.variant)(vocab_size=64, cfg=cfg)
    best = tmp_path / "1" / "experiments" / "v" / "ablation_demo" / "checkpoints" / "best"
    CheckpointStore().save(
        str(best / "step0000001_loss_4.2000.pt"),
        model_state_dict=model.state_dict(), variant=cfg.variant, vocab_size=64,
        config=cfg.model_dump(), step=1, loss=4.2, epoch=0,
    )
    out = tmp_path / "out"
    speculative_bench.main(
        ["--runs-root", str(tmp_path), "--out-dir", str(out), "--device", "cpu", "--max-new-tokens", "4", "--log-level", "ERROR"]
    )
    report = (out / "report.md").read_text()
    assert "Could not be evaluated" in report and "**demo**" in report
