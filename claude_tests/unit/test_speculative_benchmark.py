"""The speculative-decoding benchmark: checkpoint discovery, measurement bookkeeping, reports, failures."""

from __future__ import annotations

import json

import pytest
import torch

import hale_llm.models  # noqa: F401  (registers the variants)
from hale_llm.config.schema import load_config
from hale_llm.evaluation.speculative import (
    CheckpointFinder,
    DecodeBenchmark,
    DecodeMeasurement,
    DecodeSummary,
    ReportWriter,
    RunCheckpoint,
    RunReport,
    SpeculativeEvaluation,
)
from hale_llm.inference import session_from_model
from hale_llm.registry import get_variant


def _touch(root, run, file_name):
    folder = root / "123" / "experiments" / "autoregressive_moe_mtp" / f"ablation_{run}" / "checkpoints" / "best"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / file_name).write_bytes(b"x")


def _session(tiny_tokenizer, config="configs/autoregressive_mtp/dense_nano.yaml", depth=3):
    cfg = load_config(config)
    cfg.set_context_window(64)
    cfg.model.d_model, cfg.model.n_heads, cfg.model.n_layers, cfg.model.d_ff = 32, 4, 2, 64
    cfg.model.dropout, cfg.model.mtp_depth = 0.0, depth
    cfg.device = "cpu"
    cfg.sample.speculative = True
    torch.manual_seed(0)
    model = get_variant(cfg.variant)(vocab_size=len(tiny_tokenizer), cfg=cfg)
    return session_from_model(model, tiny_tokenizer, cfg, device="cpu")


class _FixedOpener:
    """Stands in for ``RunSessionOpener``: hands out one prepared session, or fails for chosen runs."""

    device = "cpu"

    def __init__(self, session, failing=()):
        self.session, self.failing = session, set(failing)

    def open(self, checkpoint):
        if checkpoint.name in self.failing:
            raise RuntimeError("PytorchStreamReader failed reading zip archive")
        return self.session


# ----- finding checkpoints -----
def test_finder_keeps_the_lowest_loss_checkpoint_of_each_run(tmp_path):
    _touch(tmp_path, "deepseek_d1", "step0006000_loss_3.8316.pt")
    _touch(tmp_path, "deepseek_d1", "step0007000_loss_3.7605.pt")
    _touch(tmp_path, "offset_d4_sum", "step0005500_loss_3.3079.pt")
    found = CheckpointFinder(tmp_path).find()
    assert [(c.name, c.loss) for c in found] == [("deepseek_d1", 3.7605), ("offset_d4_sum", 3.3079)]
    assert found[0].path.name == "step0007000_loss_3.7605.pt"


def test_finder_can_filter_runs_and_ignores_files_without_a_loss(tmp_path):
    _touch(tmp_path, "ntp", "step0009750_loss_3.5800.pt")
    _touch(tmp_path, "ntp", "notes.pt")
    _touch(tmp_path, "offset_d4_k2", "step0005500_loss_3.2958.pt")
    assert [c.name for c in CheckpointFinder(tmp_path).find(["ntp"])] == ["ntp"]
    assert [c.name for c in CheckpointFinder(tmp_path).find()] == ["ntp", "offset_d4_k2"]


def test_finder_rejects_a_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        CheckpointFinder(tmp_path / "nope").find()


# ----- the numbers -----
def test_summary_pools_the_drafts_and_the_trunk_passes():
    a = DecodeMeasurement("ab", 10, 1.0, rounds=3, drafts_proposed=6, drafts_accepted=3, depth_reached=[3, 1], depth_accepted=[2, 1])
    b = DecodeMeasurement("cd", 10, 1.0, rounds=2, drafts_proposed=4, drafts_accepted=4, depth_reached=[2, 2], depth_accepted=[2, 2])
    summary = DecodeSummary.from_measurements("draft=2", [a, b], plain_texts=["ab", "XX"])
    assert summary.acceptance_rate == pytest.approx(7 / 10)
    assert summary.accepted_per_round == pytest.approx(7 / 5)
    assert summary.tokens_per_trunk_pass == pytest.approx(20 / (2 + 5))  # a prompt pass each, then one per round
    assert summary.acceptance_by_depth == pytest.approx([4 / 5, 3 / 3])
    assert summary.tokens_per_second == pytest.approx(10.0)
    assert summary.same_text_as_plain == 1


def test_plain_decoding_makes_one_trunk_pass_per_token():
    plain = DecodeSummary.from_measurements("plain", [DecodeMeasurement("ab", 8, 2.0)])
    assert plain.tokens_per_trunk_pass == 1.0
    assert plain.acceptance_rate == 0.0 and plain.tokens_per_second == 4.0


def test_speedup_is_relative_to_the_runs_own_plain_speed():
    report = RunReport(RunCheckpoint("x", "p", 1.0), plain=DecodeSummary.from_measurements("plain", [DecodeMeasurement("", 10, 2.0)]))
    fast = DecodeSummary.from_measurements("draft=1", [DecodeMeasurement("", 10, 1.0, rounds=1)])
    assert report.speedup(fast) == pytest.approx(2.0)
    assert RunReport(RunCheckpoint("y", "p", 1.0)).speedup(fast) == 0.0


# ----- decoding on a tiny model -----
def test_greedy_speculative_text_equals_plain_text_and_counts_drafts(tiny_tokenizer):
    bench = DecodeBenchmark(_session(tiny_tokenizer), max_new_tokens=12, temperature=0.0)
    plain = bench.plain("hello")
    for drafts in (1, 3):
        spec = bench.speculative("hello", drafts)
        assert spec.text == plain.text and spec.new_tokens == plain.new_tokens
        assert spec.rounds >= 1 and spec.drafts_proposed == spec.rounds * drafts
        assert 0 <= spec.drafts_accepted <= spec.drafts_proposed
        assert len(spec.depth_reached) == drafts


def test_draft_count_must_fit_the_trained_depth(tiny_tokenizer):
    bench = DecodeBenchmark(_session(tiny_tokenizer, depth=2), max_new_tokens=6, temperature=0.0)
    for bad in (0, 3):
        with pytest.raises(ValueError, match="between 1 and mtp_depth=2"):
            bench.speculative("hi", bad)


def test_a_model_without_mtp_modules_has_nothing_to_draft_with(tiny_tokenizer):
    session = _session(tiny_tokenizer, config="configs/autoregressive/nano.yaml")
    bench = DecodeBenchmark(session, max_new_tokens=6, temperature=0.0)
    assert bench.max_draft_tokens == 0
    with pytest.raises(ValueError, match="no MTP modules"):
        bench.speculative("hi", 1)


# ----- the whole evaluation -----
def test_evaluation_reports_each_run_and_survives_a_broken_checkpoint(tiny_tokenizer, tmp_path):
    runs = [RunCheckpoint("good", tmp_path / "a.pt", 3.0), RunCheckpoint("broken", tmp_path / "b.pt", 3.5)]
    evaluation = SpeculativeEvaluation(
        _FixedOpener(_session(tiny_tokenizer), failing=["broken"]),
        prompts=["hello", "world"], draft_counts=[1, 2, 5], max_new_tokens=10, temperature=0.0,
    )
    good, broken = evaluation.run(runs)
    assert good.error is None and good.mtp_depth == 3
    assert [s.label for s in good.speculative] == ["draft=1", "draft=2"]  # 5 > mtp_depth is skipped
    assert all(s.same_text_as_plain == s.prompts for s in good.speculative)
    assert broken.error.startswith("RuntimeError") and broken.plain is None and broken.speculative == []


def test_evaluation_rejects_bad_settings(tiny_tokenizer):
    opener = _FixedOpener(_session(tiny_tokenizer))
    with pytest.raises(ValueError):
        SpeculativeEvaluation(opener, [], [1], 8, 0.0)
    with pytest.raises(ValueError):
        SpeculativeEvaluation(opener, ["a"], [0], 8, 0.0)


# ----- the files -----
def test_report_files_list_every_run_and_the_failures(tiny_tokenizer, tmp_path):
    evaluation = SpeculativeEvaluation(
        _FixedOpener(_session(tiny_tokenizer), failing=["broken"]),
        prompts=["hello"], draft_counts=[1], max_new_tokens=8, temperature=0.0,
    )
    reports = evaluation.run([RunCheckpoint("good", tmp_path / "a.pt", 3.0), RunCheckpoint("broken", tmp_path / "b.pt", 3.5)])
    ReportWriter(tmp_path / "out").write(reports, {"device": "cpu"})
    markdown = (tmp_path / "out" / "report.md").read_text()
    assert "| good | 1 |" in markdown and "Could not be evaluated" in markdown and "**broken**" in markdown
    data = json.loads((tmp_path / "out" / "results.json").read_text())
    assert [r["checkpoint"]["name"] for r in data["runs"]] == ["good", "broken"]
    assert data["runs"][1]["error"] and data["settings"] == {"device": "cpu"}


# ----- repeats -----
def _report(name, plain_tps, spec_tps, accepted):
    plain = DecodeSummary.from_measurements("plain", [DecodeMeasurement("a", int(plain_tps), 1.0)])
    spec = DecodeSummary.from_measurements(
        "draft=1", [DecodeMeasurement("a", int(spec_tps), 1.0, rounds=10, drafts_proposed=10, drafts_accepted=accepted)], ["a"]
    )
    return RunReport(RunCheckpoint(name, "p", 3.0), mtp_depth=1, plain=plain, speculative=[spec])


def test_aggregator_reports_mean_and_spread_over_repeats(tmp_path):
    from hale_llm.evaluation.speculative import ReportAggregator

    repeats = [[_report("m", 6, 12, 6)], [_report("m", 8, 12, 8)], [_report("m", 7, 14, 7)]]
    rows = ReportAggregator(repeats).rows()
    plain, spec = rows
    assert plain["mode"] == "plain" and plain["tokens_per_second"][0] == pytest.approx(7.0)
    assert spec["acceptance_rate"][0] == pytest.approx(0.7) and spec["acceptance_rate"][1] == pytest.approx(0.1)
    assert spec["speedup_vs_plain"][0] == pytest.approx((2 + 1.5 + 2) / 3)
    assert spec["same_text_as_plain"] == 3 and spec["prompts_total"] == 3
    ReportAggregator(repeats).write(tmp_path, {"repeats": 3})
    assert "mean ± std over 3 repeats" in (tmp_path / "aggregate.md").read_text()
    assert json.loads((tmp_path / "aggregate.json").read_text())["settings"] == {"repeats": 3}


def test_aggregator_skips_runs_that_failed_in_any_repeat_and_rejects_uneven_repeats():
    from hale_llm.evaluation.speculative import ReportAggregator

    failed = RunReport(RunCheckpoint("m", "p", 3.0), error="RuntimeError: bad")
    assert ReportAggregator([[_report("m", 6, 12, 6)], [failed]]).rows() == []
    with pytest.raises(ValueError):
        ReportAggregator([[_report("m", 6, 12, 6)], []])
    with pytest.raises(ValueError):
        ReportAggregator([])
