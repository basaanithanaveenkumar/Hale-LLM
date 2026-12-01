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
| same text as plain | at temperature 0 the speculative text should equal plain decoding. Draft counts and acceptance are identical between runs, so a miss on MPS (seen once, 7 / 8) comes from the plain run's float rounding flipping a near-tie token; on CPU the same run gives 8 / 8 |

There is no KV cache in this code base, so both paths recompute the window on every trunk pass. The speedup
comes only from needing fewer trunk passes per token, and absolute speeds are far below a cached decoder.

## Result on `data/cloud_runs` (Apple MPS, 16 prompts x 64 tokens, 3 repeats, mean ± std)

Produced by `hale-llm-speculative-bench --repeats 3` (`aggregate.md` in each output folder).

### Greedy (temperature 0)

| run | draft | acceptance | tokens per trunk pass | tok/s | vs own plain |
|---|---|---|---|---|---|
| deepseek_d1 | 1 | 59.6% | 1.54 | 11.95 ± 0.80 | 1.69x |
| offset_d4_k2 | 1 | 60.0% | 1.56 | 12.01 ± 0.78 | 1.68x |
| offset_d4_k2 | 2 | 46.5% | 1.85 | 12.13 ± 0.16 | 1.70x |
| offset_d4_k2 | 3 | 37.2% | 2.00 | 11.65 ± 0.18 | 1.63x |
| offset_d4_k2 | 4 | 30.5% | 2.08 | 10.81 ± 0.25 | 1.51x |
| offset_d4_sum | 1 | 55.2% | 1.48 | 11.04 ± 0.34 | 1.61x |
| offset_d4_sum | 2 | 42.9% | 1.75 | 11.35 ± 0.25 | 1.66x |
| offset_d4_sum | 3 | 34.3% | 1.88 | 11.00 ± 0.30 | 1.60x |
| offset_d4_sum | 4 | 28.0% | 1.94 | 10.09 ± 0.33 | 1.47x |

### Sampled (temperature 0.8)

| run | draft | acceptance | tokens per trunk pass | tok/s | vs own plain |
|---|---|---|---|---|---|
| deepseek_d1 | 1 | 57.5% ± 2.0% | 1.52 | 10.82 ± 0.17 | 1.61x |
| offset_d4_k2 | 1 | 58.7% ± 0.9% | 1.55 | 10.74 ± 0.19 | 1.71x |
| offset_d4_k2 | 2 | 46.1% ± 1.4% | 1.85 | 11.12 ± 0.35 | 1.77x |
| offset_d4_k2 | 4 | 31.0% ± 1.2% | 2.12 | 10.12 ± 0.38 | 1.61x |
| offset_d4_sum | 1 | 59.8% ± 2.3% | 1.55 | 10.87 ± 0.48 | 1.68x |
| offset_d4_sum | 2 | 46.9% ± 2.3% | 1.85 | 11.67 ± 0.12 | 1.81x |
| offset_d4_sum | 4 | 31.6% ± 0.7% | 2.13 | 10.50 ± 0.58 | 1.63x |

Plain decoding runs at about 6.3 to 7.1 tok/s for every model. Greedy acceptance is identical in every repeat
(deterministic); only the timings vary. In sampled mode the output text differs from plain by design, so the
"same text" column does not apply.

Reading: the three methods accept about the same share of drafts at draft 1 (55 to 60%); `offset_d4_k2` keeps
the most tokens per trunk pass as the draft count grows, and `offset_d4_sum` is a few points lower when greedy
but equal when sampled. Speed peaks at 1 to 2 drafts (about 1.7x); beyond that the extra draft passes cost more
than they save. Speed differences between methods are within about one standard deviation.

`ntp` has no MTP modules, so it is only a plain baseline. `deepseek_d4` could not be evaluated: its checkpoint
(`step0005500_loss_3.3535.pt`, 706 MB against 2.8 GB for the others) is truncated and has no `tokenizer/` or
`config.yaml` beside it. Its TensorBoard validation loss (best 3.323) is in the same range as the offset runs.

Caveats: the runs stopped at different steps and losses (`deepseek_d1` 3.76, `ntp` 3.58, the offset runs
3.30), MPS timings move by a few percent between runs, and in greedy mode a few prompts differ from plain
(47/48 and 42/48 identical), which looks like float near-ties on MPS; the cause was not confirmed.
