# SGF benchmark

This benchmark validates the **memory layer** we built around
[arXiv:2612.17084](https://arxiv.org/abs/2612.17084), not the paper's tensor-level
KV replacement. It answers a narrow, testable question:

> If a fact is buried after N tokens of conversation, does the fixed-size SGF
> memory bring the exact record back — and can the local model answer from it?

## Headline results (seed 42, this machine)

- **Recall@4: 100%** at 8K, 32K, 128K, 512K, 1M, and 4M tokens.
- **p50 search: 5.6–6.8 ms** over 4.3M tokens / 16,769 records.
- **End-to-end: 100% vs 17%** (6 buried facts; same model, no-memory baseline).
- **KV: 264 MiB fixed** (8K) vs **132 GiB** for full 4M context (q5_1, 512×).
- **Prompt: ≤ 3,083 estimated tokens** at every scale; wells capped at 24.

See `results/results.md`, `results/results.json`, and `visuals/`.

## Method

- Synthetic conversation, `seed=42`, messages of ~250 tokens.
- 24 unique facts (ports, paths, versions, keys, UUIDs, regions) planted at
  known positions **outside the 8-message literal window**.
- Distractors are unrelated prose with no overlapping keys.
- Retrieval backend: `BAAI/bge-small-en-v1.5` on CPU (`fastembed`), 384 dims.
- Query for each fact is a paraphrase, not the stored sentence.
- Metrics: recall@1, recall@4, MRR, p50/p95 search latency, DB size, matrix
  size, ingest time.
- Optional end-to-end check: the same model (`Nanbeige4.3-3B Q4_K_M`) answers
  with the SGF prompt vs. a no-memory baseline containing only the question.
- Invariants asserted while running: `wells ≤ 24`, `recent ≤ 8`,
  `prompt_tokens < 4000`, `orbital_records ≥ messages - 8`.

Scales: 8K, 32K, 128K, 512K, 1M, 4M target tokens.

## Run

```bash
python benchmarks/benchmark_sgf.py \
  --backend fastembed \
  --scales 8192,32768,131072,524288,1048576,4194304 \
  --keep-memory \
  --e2e --e2e-scales 32768,1048576,4194304 --e2e-questions 6
```

Outputs:

- `results/results.json` — full data incl. per-query ranks
- `results/results.csv`
- `results/results.md`
- `visuals/` — local matplotlib charts/animations (generated, gitignored)
- `x_thread.md` — X/Twitter thread draft generated from the results

The `--keep-memory` flag reuses the indexed DBs for the end-to-end stage instead
of re-embedding millions of tokens.

## What this does and does not show

- **Shows:** the bounded memory contract works — exact facts remain retrievable
  after 4M tokens, with sub-10 ms vector search, while the prompt stays under
  4K tokens.
- **Does not show:** RULER scores, reasoning quality, or the paper's ~19 MB
  tensor-level KV state. Our proxy keeps a normal llama.cpp KV cache, pinned at
  the 8K context (264 MiB with q5_1).

Synthetic retrieval is easier than real chat: distractors are clean, and facts
are isolated sentences. Treat the numbers as an upper bound on what the memory
layer can supply, not as a model-quality claim.
