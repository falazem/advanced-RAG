#!/usr/bin/env python3
"""Extended metrics for a finished run, and paired comparisons between runs. No model calls.

Reads a run folder written by ``run_filtered.py`` (Dmitry's eval format: ``per_question.csv`` and
``retrieval_runs.jsonl``) and the golden set, and adds what the run's own ``scores.json`` lacks:

* **coverage**: whether *all* gold pages are in the top k, not just one (35 of 150 questions need two or more);
* **use**: correctness and "not stated" among questions whose evidence was retrieved, against those whose
  evidence was not, so retrieval and reading can be told apart;
* **precision@k** (Kavita's definition): the share of the top k chunks that lie on a gold page;
* the **wrong-answer rate** (attempted and incorrect), the cost of a braver reader;
* all of it **by question type** and on the **dev / test split** (``outputs/split.json``).

    python analyze_run.py outputs/filtered/rag_eval/plain/full
    python analyze_run.py RUN_A RUN_B          # also a paired comparison of B against A
    python analyze_run.py --make-split         # write outputs/split.json once (fixed seed)

The page-level numbers use the gold filing only: a retrieved page counts when its chunk is from the gold
filing and lies on a gold page, the same rule as RI3's chunk qrels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest


HERE = Path(__file__).resolve().parent
GOLDENS = (HERE / "outputs" / "golden_dataset.jsonl", HERE / "outputs" / "golden_dataset_v2.jsonl")  # v1 and v2 nulls; same answerables
SPLIT = HERE / "outputs" / "split.json"
KS = (1, 3, 5, 10)
SEED = 20261202
DEV_PER_TYPE = 17  # 17 of each 50 answerable question types: 51 dev, 99 test
DEV_NULL_SHARE = 1 / 3


# ---------------------------------------------------------------------- split


def make_split(golden: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Stratified dev / test split: 17 per answerable question type, a third of each null type."""
    rng = random.Random(SEED)
    groups: dict[str, list[str]] = defaultdict(list)
    for row in golden:
        key = row["question_type"] if row["is_answerable"] else f"null:{row['null_type']}"
        groups[key].append(row["query_id"])
    dev: list[str] = []
    for key, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        take = DEV_PER_TYPE if not key.startswith("null:") else round(len(ids) * DEV_NULL_SHARE)
        dev += ids[:take]
    every = [r["query_id"] for r in golden]
    dev_set = set(dev)
    return {"seed": SEED, "dev": sorted(dev_set), "test": sorted(q for q in every if q not in dev_set)}


# -------------------------------------------------------------------- loading


def load_golden() -> dict[str, dict[str, Any]]:
    """Every golden row by id, over v1 and v2 (they share the 150 answerables and differ only in nulls)."""
    rows: dict[str, dict[str, Any]] = {}
    for path in GOLDENS:
        if path.is_file():
            rows.update({r["query_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r})
    return rows


def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    per = pd.read_csv(run_dir / "per_question.csv").set_index("query_id")
    runs = {}
    for line in (run_dir / "retrieval_runs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            runs[r["query_id"]] = r
    return per, runs


# -------------------------------------------------------------------- metrics


def retrieval_rows(golden: dict[str, dict[str, Any]], runs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Per answerable question: gold-chunk ranks, page coverage at each k, precision at each k."""
    out = []
    for qid, g in golden.items():
        if not g["is_answerable"] or qid not in runs:
            continue
        gold_doc, gold_pages = g["doc_name"], set(g["gold_pages"])
        run = runs[qid]
        on_gold = [  # per rank: the gold pages this chunk covers (empty when it is off the gold pages)
            (set(pages) & gold_pages) if chunk.split("::")[0] == gold_doc else set()
            for chunk, pages in zip(run["chunk_ids"], run["pages"], strict=True)
        ]
        first = next((i + 1 for i, s in enumerate(on_gold) if s), None)
        row: dict[str, Any] = {
            "query_id": qid, "question_type": g["question_type"], "n_gold_pages": len(gold_pages),
            "first_gold_rank": first, "rr": 1 / first if first else 0.0,
        }
        for k in KS:
            covered = set().union(*on_gold[:k]) if on_gold[:k] else set()
            row[f"any@{k}"] = int(bool(covered))
            row[f"all@{k}"] = int(covered >= gold_pages)
            row[f"page_recall@{k}"] = len(covered) / len(gold_pages)
            row[f"precision@{k}"] = sum(1 for s in on_gold[:k] if s) / k
        out.append(row)
    return pd.DataFrame(out).set_index("query_id")


def summarise(per: pd.DataFrame, ret: pd.DataFrame, ids: set[str] | None = None) -> dict[str, Any]:
    """Headline, retrieval, use and per-type numbers, optionally on a subset of question ids."""
    p = per if ids is None else per[per.index.isin(ids)]
    ans = p[p.is_answerable == True]  # noqa: E712 - pandas column
    nulls = p[p.is_answerable == False]  # noqa: E712
    r = ret[ret.index.isin(ans.index)]
    j = ans.join(r[["any@10", "all@10"]], how="left")
    covered, missed = j[j["any@10"] == 1], j[j["any@10"] != 1]

    def rate(s: pd.Series) -> float | None:
        return round(float(s.mean()), 4) if len(s) else None

    out = {
        "answerable": len(ans), "nulls": len(nulls),
        "correctness": rate(ans.correct), "correct": int(ans.correct.sum()),
        "false_not_stated": rate(ans.abstained),
        "wrong_answer_rate": rate((ans.abstained == 0) & (ans.correct == 0)),
        "correct_on_attempted": rate(ans[ans.abstained == 0].correct),
        "null_correct_abstention": rate(nulls.abstained) if len(nulls) else None,
        "retrieval": {
            "mrr@10": rate(r.rr),
            **{f"hit@{k}": rate(r[f"any@{k}"]) for k in KS},
            **{f"all_pages@{k}": rate(r[f"all@{k}"]) for k in KS},
            **{f"precision@{k}": rate(r[f"precision@{k}"]) for k in KS},
            "multi_page_questions": int((r.n_gold_pages > 1).sum()),
            "multi_page_all_covered@10": int(((r.n_gold_pages > 1) & (r["all@10"] == 1)).sum()),
        },
        "use": {
            "covered_n": len(covered), "correct_given_covered": rate(covered.correct),
            "not_stated_given_covered": rate(covered.abstained),
            "correct_given_all_pages": rate(j[j["all@10"] == 1].correct),
            "missed_n": len(missed), "correct_given_missed": rate(missed.correct),
        },
        "by_type": {},
    }
    for qtype, grp in j.groupby("question_type"):
        rr = r[r.question_type == qtype]
        out["by_type"][qtype] = {
            "n": len(grp), "correctness": rate(grp.correct), "false_not_stated": rate(grp.abstained),
            "hit@10": rate(rr["any@10"]), "all_pages@10": rate(rr["all@10"]), "mrr@10": rate(rr.rr),
        }
    return out


def paired(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Exact McNemar of b against a on a 0/1 outcome, over the ids both have."""
    a, b = a.align(b, join="inner")
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"both": int(((a == 1) & (b == 1)).sum()), "only_a": only_a, "only_b": only_b,
            "neither": int(((a == 0) & (b == 0)).sum()), "p": round(float(p), 4)}


def compare(pa: pd.DataFrame, ra: pd.DataFrame, pb: pd.DataFrame, rb: pd.DataFrame, ids: set[str] | None) -> dict[str, Any]:
    def sub(df: pd.DataFrame) -> pd.DataFrame:
        return df if ids is None else df[df.index.isin(ids)]

    aa, bb = sub(pa[pa.is_answerable == True]), sub(pb[pb.is_answerable == True])  # noqa: E712
    na, nb = sub(pa[pa.is_answerable == False]), sub(pb[pb.is_answerable == False])  # noqa: E712
    return {
        "correct": paired(aa.correct, bb.correct),
        "attempted": paired(1 - aa.abstained, 1 - bb.abstained),
        "hit@10": paired(sub(ra)["any@10"], sub(rb)["any@10"]),
        "all_pages@10": paired(sub(ra)["all@10"], sub(rb)["all@10"]),
        "null_abstention": paired(na.abstained, nb.abstained),
    }


# ----------------------------------------------------------------------- main


def report(run_dir: Path, golden: dict[str, dict[str, Any]], split: dict[str, list[str]] | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per, runs = load_run(run_dir)
    ret = retrieval_rows(golden, runs)
    result = {"run": str(run_dir.relative_to(HERE)) if run_dir.is_relative_to(HERE) else str(run_dir), "all": summarise(per, ret)}
    if split:
        result["dev"] = summarise(per, ret, set(split["dev"]))
        result["test"] = summarise(per, ret, set(split["test"]))
    return per, ret, result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", type=Path, help="one run folder, or two to compare (second against first)")
    ap.add_argument("--make-split", action="store_true", help="write outputs/split.json (refuses to overwrite)")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON here (default: <last run>/analysis.json)")
    args = ap.parse_args()

    golden = load_golden()
    if args.make_split:
        if SPLIT.exists():
            print(f"{SPLIT} exists; delete it first to re-split (and re-score every run)", file=sys.stderr)
            return 1
        split = make_split(list(golden.values()))
        SPLIT.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {SPLIT}: {len(split['dev'])} dev, {len(split['test'])} test")
        if not args.runs:
            return 0
    if not args.runs or len(args.runs) > 2:
        ap.error("give one or two run folders")
    split = json.loads(SPLIT.read_text()) if SPLIT.exists() else None

    loaded = [report(r.resolve(), golden, split) for r in args.runs]
    result: dict[str, Any] = {"runs": [x[2] for x in loaded]}
    if len(loaded) == 2:
        (pa, ra, _), (pb, rb, _) = loaded
        result["paired_b_vs_a"] = {"all": compare(pa, ra, pb, rb, None)}
        if split:
            result["paired_b_vs_a"]["dev"] = compare(pa, ra, pb, rb, set(split["dev"]))
            result["paired_b_vs_a"]["test"] = compare(pa, ra, pb, rb, set(split["test"]))
    out = args.out or (args.runs[-1] / ("analysis.json" if len(loaded) == 1 else "comparison.json"))
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
