"""Validate the saved benchmark results before publishing them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "results.json"


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = data["retrieval"]
    errors: list[str] = []

    if len(rows) < 2:
        errors.append("need at least two scales")
    for row in rows:
        label = f"{row['target_tokens']:,}"
        if row["recall_at_4"] < 0.9:
            errors.append(f"{label}: recall@4 {row['recall_at_4']} < 0.9")
        if row["prompt_tokens"] >= 4000:
            errors.append(f"{label}: prompt {row['prompt_tokens']} >= 4000")
        if row["wells"] > 24:
            errors.append(f"{label}: wells {row['wells']} > 24")
        if row["messages"] > 0 and row["measured_tokens"] < row["target_tokens"] * 0.85:
            errors.append(f"{label}: measured tokens too low")
        if not row["prompt_has_recall"]:
            errors.append(f"{label}: recall missing from assembled prompt")
        if row["latency_p50_ms"] > 100:
            errors.append(f"{label}: p50 latency too high")

    for row in data.get("e2e") or []:
        if row["sgf_accuracy"] < row["baseline_accuracy"]:
            errors.append(
                f"e2e {row['target_tokens']:,}: SGF {row['sgf_accuracy']} "
                f"< baseline {row['baseline_accuracy']}"
            )

    if errors:
        print("FAIL")
        for error in errors:
            print(" -", error)
        sys.exit(1)

    largest = rows[-1]
    print("PASS")
    print(f"  scales: {len(rows)} (max {largest['target_tokens']:,} tokens)")
    print(f"  recall@4: {min(row['recall_at_4'] for row in rows):.0%}")
    print(f"  max prompt: {max(row['prompt_tokens'] for row in rows)} tokens")
    print(f"  max wells: {max(row['wells'] for row in rows)}")
    print(f"  max p50: {max(row['latency_p50_ms'] for row in rows):.1f} ms")
    if data.get("e2e"):
        print(f"  e2e: {data['e2e'][-1]['sgf_accuracy']:.0%} vs "
              f"{data['e2e'][-1]['baseline_accuracy']:.0%}")


if __name__ == "__main__":
    main()
