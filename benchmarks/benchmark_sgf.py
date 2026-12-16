"""Reproducible SGF benchmark: retrieval and end-to-end needle tests.

The benchmark builds synthetic conversations from 8K to 4M tokens, plants
unique facts at known positions, and measures whether the SGF memory layer
recalls the exact record (top-k cosine search) and whether the local model can
answer from the assembled prompt.

This validates the *context-orchestration* layer described in
https://arxiv.org/abs/2612.17084, not the paper's tensor-level KV replacement.
Results are written to benchmarks/results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sgf_local.config import Settings
from sgf_local.memory import SemanticGravityMemory, estimate_tokens

# ---------------------------------------------------------------------------
# facts and distractors
# ---------------------------------------------------------------------------
FACTS: list[dict[str, str]] = [
    {
        "text": "The staging Kafka broker listens on port 9094 with SASL_SSL.",
        "query": "Which port and security protocol does the staging Kafka broker use?",
        "key": "9094",
    },
    {
        "text": "The production Postgres connection pooler listens on port 6432.",
        "query": "What port does the production Postgres pooler use?",
        "key": "6432",
    },
    {
        "text": "Release v3.14.2 is deployed from /srv/app/releases/v3.14.2.",
        "query": "Which directory holds release v3.14.2?",
        "key": "v3.14.2",
    },
    {
        "text": "The billing service API key is billing-demo-key-7f3a.",
        "query": "What is the billing service API key?",
        "key": "billing-demo-key-7f3a",
    },
    {
        "text": "The production Redis endpoint is redis://cache.prod.internal:6380/0.",
        "query": "What is the production Redis endpoint?",
        "key": "cache.prod.internal",
    },
    {
        "text": "Feature flag CHECKOUT_V2 is enabled for all users.",
        "query": "Which checkout feature flag is enabled?",
        "key": "CHECKOUT_V2",
    },
    {
        "text": "The gateway request timeout is 47 seconds.",
        "query": "What is the gateway request timeout?",
        "key": "47",
    },
    {
        "text": "Build number 20261214.3 passed the staging smoke tests.",
        "query": "Which build number passed the staging smoke tests?",
        "key": "20261214.3",
    },
    {
        "text": "Artifacts are stored in the s3://sgf-prod-artifacts bucket.",
        "query": "Which S3 bucket stores the artifacts?",
        "key": "sgf-prod-artifacts",
    },
    {
        "text": "The incident correlation id is 3f2a7c9e-4b1d-4f6a-9c2e-8d7b6a5f4e3d.",
        "query": "What is the incident correlation id?",
        "key": "3f2a7c9e",
    },
    {
        "text": "The inference server IP is 10.42.7.19.",
        "query": "What is the inference server IP address?",
        "key": "10.42.7.19",
    },
    {
        "text": "The admin console listens on port 8443.",
        "query": "What port does the admin console listen on?",
        "key": "8443",
    },
    {
        "text": "The pinned SDK version is v2.9.1.",
        "query": "Which SDK version is pinned?",
        "key": "v2.9.1",
    },
    {
        "text": "Secrets must rotate every 90 days.",
        "query": "How often must secrets rotate?",
        "key": "90",
    },
    {
        "text": "The monthly token budget is 1,250,000 tokens.",
        "query": "What is the monthly token budget?",
        "key": "1,250,000",
    },
    {
        "text": "Recall diagnostics are written to /var/log/sgf/recall.log.",
        "query": "Where are recall diagnostics written?",
        "key": "/var/log/sgf/recall.log",
    },
    {
        "text": "The orbit index uses MAX_WELLS=24 wells.",
        "query": "How many wells does the orbit index use?",
        "key": "MAX_WELLS=24",
    },
    {
        "text": "The deployed commit is 19ff817fb.",
        "query": "Which commit is deployed?",
        "key": "19ff817fb",
    },
    {
        "text": "Billing events are published to the billing.events.v2 queue.",
        "query": "Which queue receives billing events?",
        "key": "billing.events.v2",
    },
    {
        "text": "The primary region is eu-west-1.",
        "query": "Which region is primary?",
        "key": "eu-west-1",
    },
    {
        "text": "The job retry limit is seven attempts.",
        "query": "What is the job retry limit?",
        "key": "seven attempts",
    },
    {
        "text": "The operations dashboard uid is ops-7f2a.",
        "query": "What is the operations dashboard uid?",
        "key": "ops-7f2a",
    },
    {
        "text": "Backups are encrypted with AES-256-GCM.",
        "query": "Which encryption scheme protects backups?",
        "key": "AES-256-GCM",
    },
    {
        "text": "The model checkpoint is stored at /models/nanbeige-4.3-3b-q4.gguf.",
        "query": "Where is the model checkpoint stored?",
        "key": "nanbeige-4.3-3b-q4.gguf",
    },
]

DISTRACTORS = [
    "I baked a sourdough loaf with a long cold ferment and the crust finally opened.",
    "The telescope showed Saturn's rings clearly despite the hazy autumn sky.",
    "My tomato seedlings need staking before the first frost arrives this weekend.",
    "The jazz trio rehearsed a slower arrangement of the standard in the small hall.",
    "I cycled the coastal route and climbed the long hill into the headwind.",
    "She mixed burnt umber with a little linseed oil to glaze the canvas.",
    "The night train to the mountains leaves from platform six after midnight.",
    "He sacrificed a knight to open the diagonal and the endgame turned quickly.",
    "The kiln reached temperature slowly, so the glaze did not craze at all.",
    "A heron stood motionless at the reed bed while the light faded.",
    "The bakery on the corner sells cardamom buns only on Sunday mornings.",
    "We repotted the fern into a wider clay pot and watered it lightly.",
    "The choir practised the descant in the cold stone church until dusk.",
    "A gull followed the ferry across the bay for the whole crossing.",
    "The chess club meets above the bookshop on the second Thursday.",
    "I sketched the old harbour wall while the tide crept over the steps.",
    "The orchard smelled of windfall apples after the first storm.",
    "She tuned the mandolin by ear and then played a slow reel.",
    "The museum's map room was closed for restoration all summer.",
    "We walked the ridge path and watched the clouds stack over the valley.",
    "The potter centred the clay and pulled a tall cylinder in one go.",
    "A small brown owl called from the barn every night that week.",
    "The espresso machine hissed and the café filled with warm noise.",
    "He repaired the bicycle chain beside the canal in the fading light.",
    "The garden hedge needed cutting before the neighbours returned.",
    "We listened to a late-night radio programme about deep-sea creatures.",
    "The train windows were streaked with rain through the whole valley.",
    "She painted the kitchen a soft ochre and hung two small prints.",
    "The market stalls smelled of thyme, cedar and fresh bread.",
    "A woodpecker worked the dead birch at the edge of the field.",
]


def make_distractor(rng: random.Random, target_chars: int = 1000) -> str:
    parts: list[str] = []
    while len(" ".join(parts)) < target_chars:
        parts.append(rng.choice(DISTRACTORS))
    return " ".join(parts)


def build_conversation(
    tokens: int, seed: int
) -> tuple[list[str], list[dict[str, str]], list[int]]:
    """Return (turns, facts used, fact positions) for a target token count."""

    rng = random.Random(seed + tokens)
    turns = max(32, tokens // 250)
    needle_count = min(len(FACTS), max(4, turns // 12))
    facts = FACTS[:needle_count]
    usable = turns - 12
    positions = [2 + int(index * usable / needle_count) for index in range(needle_count)]
    position_set = set(positions)

    texts: list[str] = []
    fact_index = 0
    for turn in range(turns):
        if turn in position_set and fact_index < len(facts):
            texts.append(facts[fact_index]["text"])
            fact_index += 1
        else:
            texts.append(make_distractor(rng))
    return texts, facts, positions


# ---------------------------------------------------------------------------
# retrieval benchmark
# ---------------------------------------------------------------------------
def benchmark_scale(
    tokens: int,
    *,
    seed: int,
    backend: str,
    keep_memory: bool,
    out_dir: Path,
) -> dict[str, Any]:
    texts, facts, positions = build_conversation(tokens, seed)
    memory_dir = out_dir / f"mem_{tokens}"
    if memory_dir.exists():
        shutil.rmtree(memory_dir)

    settings = Settings(
        embed_backend=backend,
        data_dir=memory_dir,
        max_context_tokens=4000,
        recent_turns=4,
        max_wells=24,
    )
    memory = SemanticGravityMemory(settings)
    print(
        f"[{tokens:>9,} tok] ingesting {len(texts):,} messages "
        f"({len(facts)} needles)...",
        flush=True,
    )

    started = time.perf_counter()
    batch_size = 128
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        vectors = memory.embed_many(chunk)
        memory.bulk_ingest([("user", text) for text in chunk], vectors)
    ingest_seconds = time.perf_counter() - started

    stats = memory.stats()
    db_mib = stats["db_size_bytes"] / 1024 / 1024
    matrix_mib = stats["orbital_matrix_bytes"] / 1024 / 1024

    # Load the orbital matrix once; measure the one-time warm-up separately.
    warm_start = time.perf_counter()
    memory.orbital_recall("warm up the orbital matrix", top_k=4, min_sim=0.99)
    load_ms = (time.perf_counter() - warm_start) * 1000

    latencies: list[float] = []
    ranks: list[int | None] = []
    scores: list[float] = []
    per_query: list[dict[str, Any]] = []

    recent_text = "\n".join(message["content"] for message in memory.recent)
    recent_hits = sum(1 for fact in facts if fact["key"] in recent_text)

    for fact in facts:
        query_start = time.perf_counter()
        hits = memory.orbital_recall(fact["query"], top_k=4)
        latency_ms = (time.perf_counter() - query_start) * 1000
        latencies.append(latency_ms)

        rank: int | None = None
        best_score = 0.0
        for index, hit in enumerate(hits):
            if fact["key"] in hit["text"]:
                rank = index + 1
                best_score = float(hit["score"])
                break
        ranks.append(rank)
        scores.append(best_score)
        per_query.append(
            {
                "query": fact["query"],
                "key": fact["key"],
                "rank": rank,
                "score": round(best_score, 4),
                "latency_ms": round(latency_ms, 2),
                "top_text": hits[0]["text"][:160] if hits else "",
            }
        )

    hit_ranks = [rank for rank in ranks if rank is not None]
    recall_at_1 = sum(1 for rank in ranks if rank == 1) / len(ranks)
    recall_at_4 = len(hit_ranks) / len(ranks)
    mrr = sum(1.0 / rank for rank in hit_ranks) / len(ranks)

    # Verify the full prompt assembly for the first needle.
    messages, prompt_stats = memory.build_messages(facts[0]["query"])
    prompt_tokens = int(prompt_stats["estimated_prompt_tokens"])
    prompt_has_needle = facts[0]["key"] in messages[-1]["content"]
    assert prompt_tokens < settings.max_context_tokens
    assert len(memory.wells) <= settings.max_wells
    assert len(memory.recent) <= settings.recent_turns * 2
    assert stats["orbital_record_count"] >= len(texts) - 8

    result: dict[str, Any] = {
        "target_tokens": tokens,
        "messages": len(texts),
        "measured_tokens": int(stats["total_tokens_processed"]),
        "needles": len(facts),
        "ingest_seconds": round(ingest_seconds, 2),
        "ingest_ms_per_message": round(ingest_seconds * 1000 / len(texts), 2),
        "load_ms": round(load_ms, 2),
        "db_mib": round(db_mib, 2),
        "matrix_mib": round(matrix_mib, 2),
        "wells": int(stats["well_count"]),
        "orbital_records": int(stats["orbital_record_count"]),
        "recall_at_1": round(recall_at_1, 4),
        "recall_at_4": round(recall_at_4, 4),
        "mrr": round(mrr, 4),
        "mean_score": round(float(np.mean(scores)), 4),
        "recent_window_recall": round(recent_hits / len(facts), 4),
        "latency_p50_ms": round(statistics.median(latencies), 2),
        "latency_p95_ms": round(
            sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)], 2
        ),
        "prompt_tokens": prompt_tokens,
        "prompt_has_recall": prompt_has_needle,
        "queries": per_query,
    }

    print(
        f"           recall@1={result['recall_at_1']:.2f} "
        f"recall@4={result['recall_at_4']:.2f} "
        f"MRR={result['mrr']:.2f} "
        f"p50={result['latency_p50_ms']:.2f}ms "
        f"DB={db_mib:.1f}MiB "
        f"ingest={ingest_seconds:.1f}s",
        flush=True,
    )

    memory.close()
    result["memory_path"] = str(memory_dir)
    if not keep_memory:
        shutil.rmtree(memory_dir, ignore_errors=True)
        result["memory_path"] = None
    return result


# ---------------------------------------------------------------------------
# end-to-end model answers
# ---------------------------------------------------------------------------
def ask_llama(
    url: str, messages: list[dict[str, Any]], max_tokens: int = 96
) -> dict[str, Any]:
    response = requests.post(
        url,
        json={
            "model": "local",
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def e2e_scale(
    tokens: int,
    *,
    seed: int,
    backend: str,
    llama_url: str,
    questions: int,
    out_dir: Path,
) -> dict[str, Any]:
    texts, facts, _ = build_conversation(tokens, seed)
    reused = out_dir / f"mem_{tokens}"
    reuse = reused.exists()
    memory_dir = reused if reuse else out_dir / f"e2e_{tokens}"
    if not reuse and memory_dir.exists():
        shutil.rmtree(memory_dir)
    settings = Settings(
        embed_backend=backend,
        data_dir=memory_dir,
        max_context_tokens=4000,
        recent_turns=4,
        max_wells=24,
    )
    memory = SemanticGravityMemory(settings)
    if not reuse:
        for start in range(0, len(texts), 128):
            chunk = texts[start : start + 128]
            vectors = memory.embed_many(chunk)
            memory.bulk_ingest([("user", text) for text in chunk], vectors)

    selected = facts[: min(questions, len(facts))]
    sgf_correct = 0
    baseline_correct = 0
    details: list[dict[str, Any]] = []
    for fact in selected:
        messages, prompt_stats = memory.build_messages(fact["query"])
        with_memory = ask_llama(llama_url, messages)
        answer = (with_memory["choices"][0]["message"].get("content") or "").strip()
        sgf_ok = fact["key"].lower() in answer.lower()
        sgf_correct += int(sgf_ok)

        baseline = ask_llama(
            llama_url,
            [{"role": "user", "content": fact["query"]}],
        )
        base_answer = (
            baseline["choices"][0]["message"].get("content") or ""
        ).strip()
        base_ok = fact["key"].lower() in base_answer.lower()
        baseline_correct += int(base_ok)

        details.append(
            {
                "query": fact["query"],
                "key": fact["key"],
                "sgf_correct": sgf_ok,
                "baseline_correct": base_ok,
                "answer": answer[:240],
                "baseline_answer": base_answer[:240],
                "prompt_tokens": prompt_stats["estimated_prompt_tokens"],
                "recall_hits": prompt_stats["orbital_hits"],
                "prompt_n": with_memory.get("timings", {}).get("prompt_n"),
                "predicted_n": with_memory.get("timings", {}).get("predicted_n"),
            }
        )
        print(
            f"[e2e {tokens:>9,}] {fact['key']}: SGF={sgf_ok} baseline={base_ok}",
            flush=True,
        )

    total = len(selected)
    result = {
        "target_tokens": tokens,
        "questions": total,
        "sgf_accuracy": round(sgf_correct / total, 4),
        "baseline_accuracy": round(baseline_correct / total, 4),
        "details": details,
    }
    memory.close()
    if not reuse:
        shutil.rmtree(memory_dir, ignore_errors=True)
    return result


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def write_report(results: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    scales = results["retrieval"]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_tokens",
                "messages",
                "needles",
                "recall_at_1",
                "recall_at_4",
                "mrr",
                "latency_p50_ms",
                "ingest_seconds",
                "db_mib",
                "matrix_mib",
            ],
        )
        writer.writeheader()
        for row in scales:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    lines = [
        "# SGF retrieval benchmark",
        "",
        f"Backend: `{results['config']['embed_backend']}` · "
        f"seed `{results['config']['seed']}` · "
        f"{results['config']['timestamp']}",
        "",
        "| Tokens | Messages | Needles | Recall@1 | Recall@4 | MRR | p50 ms | DB MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scales:
        lines.append(
            f"| {row['measured_tokens']:,} | {row['messages']:,} | {row['needles']} | "
            f"{row['recall_at_1']:.2f} | {row['recall_at_4']:.2f} | {row['mrr']:.2f} | "
            f"{row['latency_p50_ms']:.2f} | {row['db_mib']:.1f} |"
        )
    if results.get("e2e"):
        lines += [
            "",
            "## End-to-end answers (local model)",
            "",
            "| Tokens | Questions | SGF | No memory |",
            "|---:|---:|---:|---:|",
        ]
        for row in results["e2e"]:
            lines.append(
                f"| {row['target_tokens']:,} | {row['questions']} | "
                f"{row['sgf_accuracy']:.0%} | {row['baseline_accuracy']:.0%} |"
            )
    lines += [
        "",
        "Facts are unique and planted outside the literal recent window. "
        "`No memory` sends only the question to the same model.",
        "",
    ]
    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scales",
        default="8192,32768,131072,524288,1048576,4194304",
        help="comma-separated target token counts",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backend", default="fastembed", choices=["fastembed", "hash"]
    )
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--keep-memory", action="store_true")
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument(
        "--e2e-scales", default="32768,1048576,4194304"
    )
    parser.add_argument("--e2e-questions", type=int, default=6)
    parser.add_argument(
        "--llama-url", default="http://127.0.0.1:8080/v1/chat/completions"
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scales = [int(value) for value in args.scales.split(",") if value.strip()]
    e2e_scales = [
        int(value) for value in args.e2e_scales.split(",") if value.strip()
    ]

    config = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "embed_backend": args.backend,
        "scales": scales,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "settings": Settings(embed_backend=args.backend, data_dir=out_dir).as_dict(),
    }
    results: dict[str, Any] = {"config": config, "retrieval": []}

    for tokens in scales:
        results["retrieval"].append(
            benchmark_scale(
                tokens,
                seed=args.seed,
                backend=args.backend,
                keep_memory=args.keep_memory,
                out_dir=out_dir,
            )
        )
        write_report(results, out_dir)

    if args.e2e:
        results["e2e"] = []
        for tokens in e2e_scales:
            results["e2e"].append(
                e2e_scale(
                    tokens,
                    seed=args.seed,
                    backend=args.backend,
                    llama_url=args.llama_url,
                    questions=args.e2e_questions,
                    out_dir=out_dir,
                )
            )
            write_report(results, out_dir)

    write_report(results, out_dir)
    print(f"\nwrote {out_dir / 'results.json'}")
    print((out_dir / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
