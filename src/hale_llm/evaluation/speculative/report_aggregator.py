"""Combine several repeats of the same evaluation into mean and spread per run and draft count."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from hale_llm.evaluation.speculative.decode_summary import DecodeSummary
from hale_llm.evaluation.speculative.run_report import RunReport


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


class ReportAggregator:
    """``repeats[r]`` is the list of ``RunReport`` of repeat ``r``, all in the same run order."""

    def __init__(self, repeats: list[list[RunReport]]) -> None:
        if not repeats or any(len(r) != len(repeats[0]) for r in repeats):
            raise ValueError("every repeat must report the same runs")
        self.repeats = repeats

    def rows(self) -> list[dict]:
        """One row per (run, draft count) that every repeat measured, with mean and std of each number."""
        rows = []
        for index, first in enumerate(self.repeats[0]):
            per_repeat = [repeat[index] for repeat in self.repeats]
            if any(report.error or report.plain is None for report in per_repeat):
                continue
            rows.append(self._row(first.checkpoint.name, "plain", per_repeat, [r.plain for r in per_repeat]))
            labels = [s.label for s in first.speculative]
            for label in labels:
                found = [next((s for s in r.speculative if s.label == label), None) for r in per_repeat]
                if all(found):
                    rows.append(self._row(first.checkpoint.name, label, per_repeat, found))
        return rows

    def _row(self, name: str, label: str, reports: list[RunReport], summaries: list[DecodeSummary]) -> dict:
        speedups = [report.speedup(summary) for report, summary in zip(reports, summaries)]
        pick = lambda field: _mean_std([getattr(s, field) for s in summaries])  # noqa: E731
        return {
            "run": name,
            "mode": label,
            "repeats": len(summaries),
            "acceptance_rate": pick("acceptance_rate"),
            "accepted_per_round": pick("accepted_per_round"),
            "tokens_per_trunk_pass": pick("tokens_per_trunk_pass"),
            "tokens_per_second": pick("tokens_per_second"),
            "speedup_vs_plain": _mean_std(speedups),
            "same_text_as_plain": sum(s.same_text_as_plain for s in summaries),
            "prompts_total": sum(s.prompts for s in summaries),
        }

    def markdown(self, settings: dict) -> str:
        rows = self.rows()
        lines = [f"# Self-speculative decoding, mean ± std over {len(self.repeats)} repeats", ""]
        lines.append("Settings: " + ", ".join(f"{k}={v}" for k, v in settings.items()))
        lines += ["", "| run | mode | acceptance | kept per round | tokens per trunk pass | tok/s | speed vs own plain | same text |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in rows:
            pm = lambda key, fmt: f"{fmt.format(row[key][0])} ± {fmt.format(row[key][1])}"  # noqa: E731
            lines.append(
                f"| {row['run']} | {row['mode']} | {pm('acceptance_rate', '{:.1%}')} | {pm('accepted_per_round', '{:.2f}')} "
                f"| {pm('tokens_per_trunk_pass', '{:.2f}')} | {pm('tokens_per_second', '{:.2f}')} "
                f"| {pm('speedup_vs_plain', '{:.2f}')}x | {row['same_text_as_plain']} / {row['prompts_total']} |"
            )
        failed = sorted({r.checkpoint.name: r.error for r in self.repeats[0] if r.error}.items())
        if failed:
            lines += ["", "## Could not be evaluated", ""] + [f"- **{n}**: {e}" for n, e in failed]
        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path, settings: dict) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aggregate.md").write_text(self.markdown(settings), encoding="utf-8")
        (out / "aggregate.json").write_text(json.dumps({"settings": settings, "rows": self.rows()}, indent=2), encoding="utf-8")
