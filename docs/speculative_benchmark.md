# Self-speculative decoding benchmark

`hale-llm-speculative-bench` answers one question about the MTP ablation runs: **which training method gives
drafts that the trunk accepts most often, and where is self-speculative decoding fastest?**

```bash
uv run hale-llm-speculative-bench --runs-root data/cloud_runs --out-dir data/speculative_bench
uv run hale-llm-speculative-bench --runs offset_d4_sum deepseek_d1 --draft-tokens 1 2 --temperature 0
```

It writes `report.md` and `results.json` to `--out-dir`. The prompts are TinyStories-style story openers
(`--prompt-file` replaces them with one prompt per line).

## What it does

```mermaid
flowchart LR
    F[CheckpointFinder<br/>lowest-loss best/*.pt per ablation_* run] --> O[RunSessionOpener<br/>config + weights + tokenizer from the run]
    O --> B[DecodeBenchmark]
    B -->|same prompts| P[plain: 1 trunk pass per token]
    B -->|same prompts| S["speculative: MTP drafts k tokens,<br/>1 trunk pass verifies them"]
    P --> R[DecodeSummary]
    S --> R
    R --> W[ReportWriter<br/>report.md + results.json]
```

A run whose checkpoint cannot be loaded (corrupt file, missing tokenizer) is listed under "Could not be
evaluated" and the other runs go on.

## Reading the numbers

| column | meaning |
|---|---|
| kept / guessed | drafts the trunk accepted / drafts the MTP modules guessed |
| acceptance | kept / guessed |
| kept per round | accepted drafts per verify pass: the extra tokens each trunk pass bought |
| tokens per trunk pass | generated tokens / trunk passes (plain decoding is exactly 1) |
| speed vs own plain | tokens per second relative to the same model decoded without drafts |
| same text as plain | at temperature 0 the speculative text must equal plain decoding; anything below `n / n` is a bug |

There is no KV cache in this code base, so both paths recompute the window on every trunk pass. The speedup
comes only from needing fewer trunk passes per token, and absolute speeds are far below a cached decoder.

## Result on `data/cloud_runs` (Apple MPS, greedy, 8 prompts x 64 tokens)

| run | draft | acceptance | kept per round | tokens per trunk pass | tok/s | vs own plain |
|---|---|---|---|---|---|---|
| deepseek_d1 | 1 | 60.2% | 0.60 | 1.53 | 9.98 | 1.57x |
| offset_d4_k2 | 1 | 59.2% | 0.59 | 1.54 | 12.55 | 1.85x |
| offset_d4_k2 | 2 | 44.5% | 0.89 | 1.80 | 12.19 | 1.79x |
| offset_d4_k2 | 3 | 35.9% | 1.08 | 1.96 | 12.09 | 1.78x |
| offset_d4_k2 | 4 | 29.7% | 1.19 | 2.04 | 11.37 | 1.67x |
| offset_d4_sum | 1 | 59.3% | 0.59 | 1.52 | 12.47 | 1.81x |
| offset_d4_sum | 2 | 43.5% | 0.87 | 1.76 | 12.64 | 1.84x |
| offset_d4_sum | 3 | 35.5% | 1.07 | 1.90 | 11.65 | 1.69x |
| offset_d4_sum | 4 | 28.7% | 1.15 | 1.96 | 10.92 | 1.59x |

Plain decoding runs at 6.4 to 6.9 tok/s for every model. `ntp` has no MTP modules, so it is only a plain
baseline. `deepseek_d4` could not be evaluated: its checkpoint (`step0005500_loss_3.3535.pt`, 706 MB against
2.8 GB for the others) is truncated and has no `tokenizer/` or `config.yaml` beside it.

Caveats: the runs stopped at different steps and losses (`deepseek_d1` 3.76, `ntp` 3.58, the offset runs
3.30), 8 prompts is a small sample, and MPS timings move by a few percent between runs.
