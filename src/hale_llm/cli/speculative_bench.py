"""``hale-llm-speculative-bench``: which training method gives the best self-speculative decoding?

Loads the best checkpoint of every ``ablation_*`` run under a folder, decodes the same prompts with the plain
sampler and with the model's own MTP depths as the draft model, and writes ``report.md`` and ``results.json``.

Example::

    hale-llm-speculative-bench --runs-root data/cloud_runs --out-dir data/speculative_bench
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

from hale_llm.evaluation.speculative import (
    DEFAULT_PROMPTS,
    CheckpointFinder,
    ReportWriter,
    RunSessionOpener,
    SpeculativeEvaluation,
)
from hale_llm.utils.logging import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hale-llm-speculative-bench", description=__doc__)
    parser.add_argument("--runs-root", default="data/cloud_runs", help="Folder that holds the ablation_* runs")
    parser.add_argument("--out-dir", default="data/speculative_bench", help="Where report.md and results.json go")
    parser.add_argument("--runs", nargs="*", default=None, help="Only these runs, e.g. deepseek_d1 offset_d4_sum")
    parser.add_argument("--prompt-file", default=None, help="Text file with one prompt per line")
    parser.add_argument("--draft-tokens", type=int, nargs="+", default=[1, 2, 3, 4], help="Draft counts to try")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy, where the text must equal plain decoding")
    parser.add_argument("--device", default=None, help="cpu | mps | cuda (default: best available)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def load_prompts(prompt_file: str | None) -> list[str]:
    """The prompts of ``--prompt-file`` (one per line), or the built-in story openers."""
    if not prompt_file:
        return list(DEFAULT_PROMPTS)
    lines = Path(prompt_file).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=None, force=True)
    try:
        checkpoints = CheckpointFinder(args.runs_root).find(args.runs)
        if not checkpoints:
            raise FileNotFoundError(f"no ablation_*/checkpoints/best/*.pt found under {args.runs_root}")
        evaluation = SpeculativeEvaluation(
            RunSessionOpener(args.device),
            load_prompts(args.prompt_file),
            args.draft_tokens,
            args.max_new_tokens,
            args.temperature,
        )
        reports = evaluation.run(checkpoints)
        settings = {
            "device": evaluation.opener.device,
            "prompts": len(evaluation.prompts),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
        }
        ReportWriter(args.out_dir).write(reports, settings)
        print((Path(args.out_dir) / "report.md").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as err:
        logger.error("{}", err)
        sys.exit(f"hale-llm-speculative-bench: {err}")


if __name__ == "__main__":
    main()
