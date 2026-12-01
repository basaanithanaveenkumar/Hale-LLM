"""Write the evaluation as ``results.json`` and a readable ``report.md``."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from hale_llm.evaluation.speculative.run_report import RunReport

_HEADER = (
    "| run | draft | kept / guessed | acceptance | kept per round | tokens per trunk pass | tok/s | "
    "speed vs own plain | same text as plain |\n|---|---|---|---|---|---|---|---|---|\n"
)


class ReportWriter:
    """Turn ``RunReport`` objects into files."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)

    def write(self, reports: list[RunReport], settings: dict) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"settings": settings, "runs": [self._as_dict(report) for report in reports]}
        (self.out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (self.out_dir / "report.md").write_text(self.markdown(reports, settings), encoding="utf-8")

    def markdown(self, reports: list[RunReport], settings: dict) -> str:
        lines = ["# Self-speculative decoding by training method", ""]
        lines.append("Settings: " + ", ".join(f"{key}={value}" for key, value in settings.items()))
        lines += ["", "## Plain decoding (no drafts)", "", "| run | loss | tok/s |", "|---|---|---|"]
        for report in reports:
            if report.plain:
                lines.append(f"| {report.checkpoint.name} | {report.checkpoint.loss} | {report.plain.tokens_per_second:.2f} |")
        lines += ["", "## Speculative decoding", "", _HEADER.rstrip("\n")]
        for report in reports:
            for summary in report.speculative:
                lines.append(
                    f"| {report.checkpoint.name} | {summary.label.removeprefix('draft=')} "
                    f"| {summary.drafts_accepted} / {summary.drafts_proposed} | {summary.acceptance_rate:.1%} "
                    f"| {summary.accepted_per_round:.2f} | {summary.tokens_per_trunk_pass:.2f} "
                    f"| {summary.tokens_per_second:.2f} | {report.speedup(summary):.2f}x "
                    f"| {summary.same_text_as_plain} / {summary.prompts} |"
                )
        lines += ["", "## Acceptance by draft position", "", "| run | draft | position 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|"]
        for report in reports:
            for summary in report.speculative:
                cells = [f"{rate:.1%}" for rate in summary.acceptance_by_depth] + ["-"] * (4 - len(summary.acceptance_by_depth))
                lines.append(f"| {report.checkpoint.name} | {summary.label.removeprefix('draft=')} | " + " | ".join(cells[:4]) + " |")
        failed = [report for report in reports if report.error]
        if failed:
            lines += ["", "## Could not be evaluated", ""]
            lines += [f"- **{report.checkpoint.name}** ({report.checkpoint.path}): {report.error}" for report in failed]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _as_dict(report: RunReport) -> dict:
        data = asdict(report)
        data["checkpoint"]["path"] = str(report.checkpoint.path)
        return data
