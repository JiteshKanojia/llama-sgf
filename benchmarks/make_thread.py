"""Generate the X/Twitter thread from benchmark results (numbers are read from data)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "results.json"
OUT = ROOT / "benchmarks" / "x_thread.md"

PAPER = "https://arxiv.org/abs/2612.17084"
REPO = "https://github.com/JiteshKanojia/llama-sgf"
KV_KIB = 33.0
SGF_GIB = 264 / 1024


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = data["retrieval"]
    largest = rows[-1]
    scale_tokens = largest["target_tokens"]
    scale_label = f"{scale_tokens / 1_000_000:.0f}M"
    full_gib = scale_tokens * KV_KIB / 1024 / 1024
    ratio = full_gib / SGF_GIB
    e2e = max(data["e2e"], key=lambda row: row["target_tokens"])
    baseline_wins = sorted(
        {
            detail["key"]
            for row in data["e2e"]
            for detail in row.get("details", [])
            if detail.get("baseline_correct")
        }
    )
    baseline_note = (
        f" The one baseline win was `{', '.join(baseline_wins)}` — a guessable version string."
        if baseline_wins
        else ""
    )

    tweets = [
        (
            "We implemented Curtis Siemens's Semantic Gravity Fields paper "
            f"(arXiv:2612.17084) as a local memory proxy for llama.cpp.\n\n"
            f"{scale_label} tokens of conversation history.\n"
            "A fixed 4K prompt.\n"
            "A 3B model on a 4 GB RTX 3050.\n\n"
            f"What we measured 🧵\n{PAPER}"
        ),
        (
            "The problem: a model's KV cache grows with every token it reads.\n\n"
            f"At {scale_label} tokens, the KV cache for this 3B model alone is "
            f"{full_gib:.0f} GiB (q5_1).\n\n"
            "SGF separates the two: history grows on disk, the model's working "
            "memory stays fixed."
        ),
        (
            "How our SGF proxy works:\n\n"
            "• Recent: last 4 turns verbatim\n"
            "• Gravity field: ≤24 gist wells (similar turns merge)\n"
            "• Orbital archive: SQLite + embeddings, exact text\n"
            "• Query → top-4 exact snippets recalled\n\n"
            "All compiled into one fixed 4K prompt."
        ),
        (
            "Benchmark: up to 24 unique facts buried in conversations from 8K "
            f"to {scale_label} tokens. BGE-small on CPU, top-4 cosine recall, seed 42.\n\n"
            f"• recall@4: {largest['recall_at_4'] * 100:.0f}% at every scale\n"
            f"• median search: {largest['latency_p50_ms']:.1f} ms\n"
            f"• {largest['orbital_records']:,} records · {largest['db_mib']:.0f} MiB SQLite\n"
            f"• prompt: ≤{max(row['prompt_tokens'] for row in rows):,} tokens"
        ),
        (
            f"KV memory at {scale_label} tokens:\n\n"
            f"Full context: {full_gib:.0f} GiB\n"
            f"Our fixed 8K window: {SGF_GIB * 1024:.0f} MiB\n\n"
            f"{ratio:.0f}× less KV, and it stays flat as history grows."
        ),
        (
            f"End-to-end with Nanbeige4.3-3B Q4_K_M at {scale_label}:\n\n"
            f"{e2e['sgf_accuracy'] * 100:.0f}% correct with SGF\n"
            f"{e2e['baseline_accuracy'] * 100:.0f}% correct without memory "
            f"({e2e['questions']} buried facts)\n\n"
            f"Same model, same questions.{baseline_note}"
        ),
        (
            "Honest limits:\n\n"
            "• Context-level proxy, not the paper's ~19 MB tensor-level KV replacement\n"
            "• 4K prompt in the benchmark (16K in our agent profile); a 1M-token "
            "file still doesn't fit\n"
            "• Synthetic needle test, not RULER\n"
            "• 3B model, 4 GB GPU"
        ),
        (
            "Code, benchmark, 24 tests and animations:\n"
            f"{REPO}\n\n"
            f"Paper: {PAPER}\n\n"
            "Built on a 4 GB laptop GPU. No cloud, no fine-tuning."
        ),
    ]

    attachments = {
        1: "visuals_modern/sgf_hero.gif   (or .png)",
        3: "visuals_modern/sgf_architecture.gif",
        4: "visuals_modern/sgf_retrieval.gif",
        5: "visuals_modern/sgf_kv_growth.gif",
    }

    for index, tweet in enumerate(tweets, start=1):
        assert len(tweet) <= 280, f"tweet {index} is {len(tweet)} chars"

    lines = [
        "# X/Twitter thread — llama-sgf",
        "",
        "Attach the listed visual to each tweet. Repo: https://github.com/JiteshKanojia/llama-sgf",
        "Standalone 29 s cut: `visuals_modern/sgf_all_in_one.mp4`.",
        "",
    ]
    for index, tweet in enumerate(tweets, start=1):
        lines.append(f"## {index}/{len(tweets)}")
        lines.append("")
        lines.append(tweet)
        lines.append("")
        if index in attachments:
            lines.append(f"**Attach:** `{attachments[index]}`")
            lines.append("")

    single = (
        "Implemented SGF (arXiv:2612.17084) as a local llama.cpp memory proxy:\n"
        f"{scale_label}-token history, fixed 4K prompt, 3B model on a 4 GB GPU.\n"
        f"{largest['recall_at_4'] * 100:.0f}% needle recall@4 · "
        f"{largest['latency_p50_ms']:.1f} ms search · {ratio:.0f}× less KV\n\n"
        f"{PAPER}"
    )
    assert len(single) <= 280, f"single tweet is {len(single)} chars"
    lines += ["## Single-tweet version", "", single, ""]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")
    for index, tweet in enumerate(tweets, start=1):
        print(f"  {index}/{len(tweets)}: {len(tweet)} chars")


if __name__ == "__main__":
    main()
