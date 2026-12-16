# X/Twitter thread — llama-sgf

Attach the listed visual to each tweet. Repo: https://github.com/JiteshKanojia/llama-sgf
Standalone 29 s cut: `visuals_modern/sgf_all_in_one.mp4`.

## 1/8

We implemented Curtis Siemens's Semantic Gravity Fields paper (arXiv:2612.17084) as a local memory proxy for llama.cpp.

4M tokens of conversation history.
A fixed 4K prompt.
A 3B model on a 4 GB RTX 3050.

What we measured 🧵
https://arxiv.org/abs/2612.17084

**Attach:** `visuals_modern/sgf_hero.gif   (or .png)`

## 2/8

The problem: a model's KV cache grows with every token it reads.

At 4M tokens, the KV cache for this 3B model alone is 132 GiB (q5_1).

SGF separates the two: history grows on disk, the model's working memory stays fixed.

## 3/8

How our SGF proxy works:

• Recent: last 4 turns verbatim
• Gravity field: ≤24 gist wells (similar turns merge)
• Orbital archive: SQLite + embeddings, exact text
• Query → top-4 exact snippets recalled

All compiled into one fixed 4K prompt.

**Attach:** `visuals_modern/sgf_architecture.gif`

## 4/8

Benchmark: up to 24 unique facts buried in conversations from 8K to 4M tokens. BGE-small on CPU, top-4 cosine recall, seed 42.

• recall@4: 100% at every scale
• median search: 6.5 ms
• 16,769 records · 93 MiB SQLite
• prompt: ≤3,083 tokens

**Attach:** `visuals_modern/sgf_retrieval.gif`

## 5/8

KV memory at 4M tokens:

Full context: 132 GiB
Our fixed 8K window: 264 MiB

512× less KV, and it stays flat as history grows.

**Attach:** `visuals_modern/sgf_kv_growth.gif`

## 6/8

End-to-end with Nanbeige4.3-3B Q4_K_M at 4M:

100% correct with SGF
17% correct without memory (6 buried facts)

Same model, same questions. The one baseline win was `v3.14.2` — a guessable version string.

## 7/8

Honest limits:

• Context-level proxy, not the paper's ~19 MB tensor-level KV replacement
• 4K prompt in the benchmark (16K in our agent profile); a 1M-token file still doesn't fit
• Synthetic needle test, not RULER
• 3B model, 4 GB GPU

## 8/8

Code, benchmark, 24 tests and animations:
https://github.com/JiteshKanojia/llama-sgf

Paper: https://arxiv.org/abs/2612.17084

Built on a 4 GB laptop GPU. No cloud, no fine-tuning.

## Single-tweet version

Implemented SGF (arXiv:2612.17084) as a local llama.cpp memory proxy:
4M-token history, fixed 4K prompt, 3B model on a 4 GB GPU.
100% needle recall@4 · 6.5 ms search · 512× less KV

https://arxiv.org/abs/2612.17084
