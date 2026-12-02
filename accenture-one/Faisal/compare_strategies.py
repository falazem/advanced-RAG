"""Compare the plain and table-aware baseline runs side by side.

Reads ``outputs/baseline_scores.json`` (plain) and
``outputs/table_aware/baseline_scores.json``, prints a metric table and a
paired breakdown of answer correctness, and writes
``outputs/strategy_comparison.json``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RUNS = {"plain": OUT, "table_aware": OUT / "table_aware"}


def get(scores: dict, path: str):
    """Return a dotted path from the scores, or None."""
    node = scores
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


METRICS = [
    ("Unscoped failure@10 (149)", "retrieval.unscoped.retrieval_failure_rate", "lower"),
    ("Unscoped MRR@10", "retrieval.unscoped.mrr", "higher"),
    ("Unscoped recall@10", "retrieval.unscoped.recall_at_10", "higher"),
    ("Unscoped doc-hit@10", "retrieval.unscoped.doc_hit_at_10", "higher"),
    ("Scoped failure@10", "retrieval.scoped_reference.retrieval_failure_rate", "lower"),
    ("Scoped MRR@10", "retrieval.scoped_reference.mrr", "higher"),
    ("Answer correctness (150)", "answer_correctness.rate", "higher"),
    ("Correct on attempted", "answer_correctness.rate_on_attempted", "higher"),
    ("False abstention (150)", "abstention.false_abstention_rate", "lower"),
    ("Correct abstention (50 nulls)", "abstention.correct_abstention_rate", "higher"),
    ("Faithfulness (RAGAS)", "ragas.faithfulness", "higher"),
    ("Answer relevance (RAGAS)", "ragas.answer_relevancy", "higher"),
    ("RAGAS rows scored", "ragas.rows_scored", None),
    ("ALCE citation precision (macro)", "citations.alce_answerable.precision_macro", "higher"),
    ("ALCE citation recall (macro)", "citations.alce_answerable.recall_macro", "higher"),
    ("Gold-page citation precision (macro)", "citations.gold_page_precision.macro", "higher"),
    ("Generation cost / question ($)", "cost_latency.generation_cost_per_question_usd.mean", "lower"),
    ("Generation latency mean (s)", "cost_latency.generation_latency_s.mean", "lower"),
]


def correct_map(folder: Path) -> dict[str, bool]:
    """Return answerable question id to correct, from per_question.csv."""
    with (folder / "per_question.csv").open(encoding="utf-8") as handle:
        return {
            r["query_id"]: r["correct"] in ("True", "true", "1")
            for r in csv.DictReader(handle)
            if r["is_answerable"] in ("True", "true", "1")
        }


def main() -> int:
    """Print and save the comparison."""
    scores = {name: json.loads((folder / "baseline_scores.json").read_text()) for name, folder in RUNS.items()}
    table = []
    print(f"{'metric':40} {'plain':>10} {'table_aware':>12} {'delta':>9}")
    for label, path, better in METRICS:
        a, b = get(scores["plain"], path), get(scores["table_aware"], path)
        delta = round(b - a, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        table.append({"metric": label, "path": path, "plain": a, "table_aware": b, "delta": delta, "better": better})
        fmt = lambda v: "—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))  # noqa: E731
        print(f"{label:40} {fmt(a):>10} {fmt(b):>12} {fmt(delta):>9}")

    plain, aware = correct_map(RUNS["plain"]), correct_map(RUNS["table_aware"])
    both = sum(plain[q] and aware[q] for q in plain)
    only_plain = sorted(q for q in plain if plain[q] and not aware[q])
    only_aware = sorted(q for q in plain if aware[q] and not plain[q])
    neither = sum(not plain[q] and not aware[q] for q in plain)
    paired = {
        "both_correct": both,
        "only_plain": only_plain,
        "only_table_aware": only_aware,
        "neither": neither,
    }
    print(
        f"\npaired correctness over {len(plain)}: both {both}, only plain {len(only_plain)}, "
        f"only table-aware {len(only_aware)}, neither {neither}"
    )
    (OUT / "strategy_comparison.json").write_text(
        json.dumps({"metrics": table, "paired_correctness": paired}, indent=1) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
