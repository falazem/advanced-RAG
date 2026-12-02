"""Measure what the metadata filter does to retrieval, on the team's golden set and index.

For each of the 200 questions (150 answerable, 50 null) it asks the model parser for the filter fields, then
searches the committed index, dense at k = 10, under every strictness level in ``filtering.LEVEL_FIELDS``:

* ``none``: no filter, all 84 filings (the unscoped baseline);
* ``company``, ``company_year``, ``full``: the filter, with relaxation when nothing matches.

Two reference arms check this harness against Faisal's baseline before anything else is trusted: the library's own
unscoped search and the search scoped to the gold filing. They must reproduce his ``baseline_scores.json`` for the
same chunking. Metrics are the shared ones (``score_retrieval``, RI3's qrels from the index, 149 covered answerables).

It also grades the parser field by field against the gold filing, and writes one CSV row per question so a change
can be compared question by question. Retrieval only: ``eval/run_rag_eval.py`` does the end-to-end run. Needs the proxy
key for the parser; a re-run is free because replies are cached.

    python -m eval.run_filter_eval
    python -m eval.run_filter_eval --strategy table_aware
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

import config
from filtering import LEVEL_FIELDS, FilterResult, FilterStats, summarise
from parser import FieldAccuracy, grade, parse_batch
from schema import FIELDS, GoldenQuestion, Parsed
from stamping import StampedIndex, check_consistency, open_stamped_index

from .report import RetrievalScores
from .scoring import first_rank, retrieval_scores

K = config.K
LEVELS = tuple(LEVEL_FIELDS)


class NullFilterStats(BaseModel):
    """What the filter did to the null questions of one type."""

    questions: int
    company_parsed_right: int
    relaxed: int
    median_filings: float
    unfiltered: int


class FilterEvalReport(BaseModel):
    """The aggregate of one retrieval-only run."""

    strategy: str
    parser_model: str
    k: int
    questions: int
    parser_accuracy: dict[str, FieldAccuracy]
    retrieval: dict[str, RetrievalScores]
    filter: dict[str, FilterStats]
    paired_vs_none: dict[str, dict[str, int]]
    nulls: dict[str, NullFilterStats]
    reproduces_baseline: bool
    consistent_filters: tuple[int, int]
    mean_search_ms: dict[str, float]


def search_levels(stamped: StampedIndex, questions: list[GoldenQuestion], parsed: dict[str, Parsed]) -> tuple[dict, dict, dict, dict]:
    """Search every question under every level. Returns filter results, ranked chunk ids and search milliseconds (each by level), and the query vectors."""
    vectors = dict(zip((q.query_id for q in questions), stamped.encode([q.question for q in questions]), strict=True))
    results: dict[str, dict[str, FilterResult]] = {level: {} for level in LEVELS}
    runs: dict[str, dict[str, list[str]]] = {level: {} for level in LEVELS}
    millis: dict[str, list[float]] = {level: [] for level in LEVELS}
    for q in questions:
        for level in LEVELS:
            began = time.perf_counter()
            retrieval = stamped.retrieve(parsed[q.query_id], vectors[q.query_id], level)
            millis[level].append((time.perf_counter() - began) * 1000)
            results[level][q.query_id] = retrieval.result
            runs[level][q.query_id] = [key for key, _ in retrieval.hits]
    return results, runs, millis, vectors


def reproduces(scores: dict[str, RetrievalScores], strategy: str) -> bool:
    """Check the two reference arms against the team baseline for this chunking, and print the comparison."""
    base = json.loads((config.baseline_dir(strategy) / "baseline_scores.json").read_text(encoding="utf-8"))["retrieval"]
    ok = True
    for arm, key in (("library unscoped", "unscoped"), ("scoped to gold filing", "scoped_reference")):
        got, want = scores[arm], base[key]
        same = abs(got.retrieval_failure_rate - want["retrieval_failure_rate"]) < 5e-4 and abs(got.mrr - want["mrr"]) < 5e-4
        ok &= same
        print(f"   {arm:24s} failure {got.retrieval_failure_rate:.4f} [{want['retrieval_failure_rate']:.4f}]   "
              f"MRR {got.mrr:.4f} [{want['mrr']:.4f}]   {'OK' if same else 'DIFFERS'}")
    return ok


def null_stats(nulls: list[GoldenQuestion], parsed: dict[str, Parsed], full: dict[str, FilterResult]) -> dict[str, NullFilterStats]:
    """What the strictest filter did to each type of null question."""
    out = {}
    for kind in sorted({q.null_type for q in nulls}):
        group = [q for q in nulls if q.null_type == kind]
        results = [full[q.query_id] for q in group]
        out[kind] = NullFilterStats(
            questions=len(group), company_parsed_right=sum(parsed[q.query_id].company == q.company for q in group),
            relaxed=sum(r.relaxed for r in results), median_filings=statistics.median(len(r.doc_ids) for r in results),
            unfiltered=sum(r.unfiltered for r in results))
    return out


def fixed_and_broken(runs: dict[str, dict[str, list[str]]], qrels: dict[str, set[str]], covered: list[str]) -> dict[str, dict[str, int]]:
    """Against the unfiltered search, how many covered questions each level fixed and broke."""
    out = {}
    for level in LEVELS[1:]:
        before = {q: first_rank(runs["none"][q], qrels[q]) is not None for q in covered}
        after = {q: first_rank(runs[level][q], qrels[q]) is not None for q in covered}
        out[level] = {"fixed": sum(after[q] and not before[q] for q in covered), "broken": sum(before[q] and not after[q] for q in covered)}
    return out


def main() -> int:
    """Parse every question, search under every level, score, and write the results."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=config.STRATEGIES, default="plain")
    ap.add_argument("--model", default=None, help="parser model; default is the google family's extraction role")
    args = ap.parse_args()

    questions = config.load_golden()
    answerable = [q for q in questions if q.is_answerable]
    nulls = [q for q in questions if not q.is_answerable]
    answer_ids = [q.query_id for q in answerable]
    gold_doc = {q.query_id: q.doc_name for q in answerable}

    print(f"== 1. load and stamp the {args.strategy} index")
    stamped = open_stamped_index(args.strategy)
    table, qrels, store = stamped.table, stamped.qrels, stamped.store

    print(f"== 2. parse {len(questions)} questions with the model")
    parser_name = args.model or config.model_set().extraction.model
    outcomes = parse_batch([q.question for q in questions], config.LLM(parser_name, max_tokens=300), {m["company"] for m in table.values()})
    parsed = {q.query_id: o.parsed for q, o in zip(questions, outcomes, strict=True)}
    accuracy = grade({qid: parsed[qid] for qid in answer_ids}, {qid: table[gold_doc[qid]] for qid in answer_ids})
    for name, c in accuracy.items():
        print(f"   {name:15s} right {c.right:3d}  wrong {c.wrong:3d}  empty {c.empty:3d}")

    print("== 3. search under every level")
    results, runs, millis, vectors = search_levels(stamped, questions, parsed)
    reference = {
        "library unscoped": {q: [k for k, _ in store.search(vectors[q], K)] for q in answer_ids},
        "scoped to gold filing": {q: [k for k, _ in store.search(vectors[q], K, scope=gold_doc[q])] for q in answer_ids},
    }
    scores = {name: retrieval_scores(run, qrels, gold_doc, stamped.chunk_docs, answer_ids)
              for name, run in {**{f"filter: {level}": runs[level] for level in LEVELS}, **reference}.items()}
    stats = {level: summarise({q: results[level][q] for q in answer_ids}, gold_doc) for level in LEVELS}

    print(f"== 4. score\n   {'arm':24s} {'failure@10':>10} {'MRR':>7} {'fail (150)':>10} {'doc-hit':>8} {'filings med/mean':>17} {'survive':>8} {'ms':>6}")
    for arm, s in scores.items():
        level = arm.removeprefix("filter: ") if arm.startswith("filter: ") else None
        size = f"{stats[level].median_candidate_filings:.0f} / {stats[level].mean_candidate_filings:.1f}" if level else "-"
        survive = f"{stats[level].gold_filing_survival:.3f}" if level else "-"
        ms = f"{statistics.fmean(millis[level]):.0f}" if level else "-"
        print(f"   {arm:24s} {s.retrieval_failure_rate:10.4f} {s.mrr:7.4f} {s.retrieval_failure_rate_all:10.4f} {s.doc_hit_at_10:8.4f} {size:>17} {survive:>8} {ms:>6}")
    print("   -- reproduction of Faisal's baseline for this chunking (his numbers in brackets)")
    reproduced = reproduces(scores, args.strategy)
    tie_mismatch = sum(runs["none"][q] != reference["library unscoped"][q] for q in answer_ids)
    print(f"   filter 'none' vs the library's own search: {tie_mismatch} of {len(answer_ids)} questions rank differently")

    print("== 5. fixed and broken against the unfiltered search (covered answerables)")
    paired = fixed_and_broken(runs, qrels, [q for q in answer_ids if qrels.get(q)])
    for level, c in paired.items():
        print(f"   {level:13s} fixed {c['fixed']:3d}   broken {c['broken']:3d}   net {c['fixed'] - c['broken']:+d}")

    print("== 6. the 50 null questions: what the filter does")
    null_report = null_stats(nulls, parsed, results["full"])
    for kind, n in null_report.items():
        print(f"   {kind:22s} {n.questions:2d} questions, company right {n.company_parsed_right:2d}, relaxed {n.relaxed:2d}, "
              f"median filings searched {n.median_filings:.0f}, unfiltered {n.unfiltered}")

    print("== 7. does the store's filter agree with the table on every real question?")
    agree: dict[tuple, bool] = {}
    for q in questions:
        key = tuple(sorted(parsed[q.query_id].stated().items()))
        if key not in agree:
            agree[key] = check_consistency(store, parsed[q.query_id], results["full"][q.query_id], stamped.chunk_docs)[0]
    print(f"   {sum(agree.values())} of {len(agree)} distinct filters agree")

    out = config.OUT / "filter_eval" / args.strategy
    config.write_json(out / "scores.json", FilterEvalReport(
        strategy=args.strategy, parser_model=parser_name, k=K, questions=len(questions), parser_accuracy=accuracy, retrieval=scores,
        filter=stats, paired_vs_none=paired, nulls=null_report, reproduces_baseline=reproduced,
        consistent_filters=(sum(agree.values()), len(agree)), mean_search_ms={level: round(statistics.fmean(ms), 1) for level, ms in millis.items()},
    ).model_dump(mode="json"))
    write_per_question(out / "per_question.csv", questions, parsed, results, runs, qrels, gold_doc)
    print(f"\nwrote {out / 'scores.json'} and per_question.csv")
    return 0 if reproduced and all(agree.values()) else 1


def write_per_question(path: Path, questions: list[GoldenQuestion], parsed: dict[str, Parsed], results: dict, runs: dict, qrels: dict, gold_doc: dict) -> None:
    """One row per question: what was parsed, and for every level the filings kept, the rank of the first hit, and whether the gold filing survived."""
    rows = []
    for q in questions:
        row: dict[str, Any] = {"query_id": q.query_id, "is_answerable": q.is_answerable, "null_type": q.null_type, "company": q.company, "doc_name": q.doc_name,
                               **{f"parsed_{f}": getattr(parsed[q.query_id], f) for f in FIELDS}}
        for level in LEVELS:
            result = results[level][q.query_id]
            rank = first_rank(runs[level][q.query_id], qrels.get(q.query_id, set())) if q.is_answerable else None
            row |= {f"{level}_filings": len(result.doc_ids), f"{level}_dropped": "+".join(result.dropped), f"{level}_first_relevant_rank": rank,
                    f"{level}_gold_filing_kept": gold_doc[q.query_id] in result.doc_ids if q.is_answerable else None}
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    sys.exit(main())
