"""Evaluate every run's self-speculative decoding: how many drafts are kept and how fast the text comes out."""

from __future__ import annotations

import gc

import torch
from loguru import logger

from hale_llm.evaluation.speculative.decode_benchmark import DecodeBenchmark
from hale_llm.evaluation.speculative.decode_measurement import DecodeMeasurement
from hale_llm.evaluation.speculative.decode_summary import DecodeSummary
from hale_llm.evaluation.speculative.run_checkpoint import RunCheckpoint
from hale_llm.evaluation.speculative.run_report import RunReport
from hale_llm.evaluation.speculative.run_session_opener import RunSessionOpener


class SpeculativeEvaluation:
    """For each run: time plain decoding, then speculative decoding for each draft count, on the same prompts."""

    def __init__(
        self,
        opener: RunSessionOpener,
        prompts: list[str],
        draft_counts: list[int],
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        if not prompts:
            raise ValueError("need at least one prompt")
        if any(count < 1 for count in draft_counts):
            raise ValueError(f"draft counts must be at least 1, got {draft_counts}")
        self.opener = opener
        self.prompts = prompts
        self.draft_counts = draft_counts
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def run(self, checkpoints: list[RunCheckpoint]) -> list[RunReport]:
        """One report per checkpoint. A run that fails to load is reported with its error; the others go on."""
        return [self._evaluate(checkpoint) for checkpoint in checkpoints]

    def _evaluate(self, checkpoint: RunCheckpoint) -> RunReport:
        report = RunReport(checkpoint=checkpoint)
        session = None
        try:
            logger.info("evaluating {} ({})", checkpoint.name, checkpoint.path)
            session = self.opener.open(checkpoint)
            bench = DecodeBenchmark(session, self.max_new_tokens, self.temperature)
            report.mtp_depth = bench.max_draft_tokens
            bench.warm_up(self.prompts[0])
            plain = [bench.plain(prompt) for prompt in self.prompts]
            report.plain = DecodeSummary.from_measurements("plain", plain)
            plain_texts = [m.text for m in plain]
            for count in self.draft_counts:
                if count > bench.max_draft_tokens:
                    continue  # this model was trained with fewer depths than asked for
                measured: list[DecodeMeasurement] = [bench.speculative(prompt, count) for prompt in self.prompts]
                report.speculative.append(
                    DecodeSummary.from_measurements(f"draft={count}", measured, plain_texts)
                )
        except Exception as err:  # noqa: BLE001  (a bad checkpoint must not stop the other runs)
            logger.error("{} failed: {}", checkpoint.name, err)
            report.error = f"{type(err).__name__}: {err}"
        finally:
            del session
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return report
