#!/usr/bin/env python3
"""Step 3: the unscoped RI3-style baseline over all 84 filings, scored end to end.

Pipeline: plain 1,200-character chunks, dense ``BAAI/bge-small-en-v1.5``, top 10
over every chunk of every filing (no ``doc_id`` filter, because in production
the filing is unknown), then ``generate_cited(style="inline")`` on
``gemini-3.5-flash-lite``.

A scoped reference arm (retrieval only) filters to the gold filing as RI3 does
and must reproduce RI3's failure@10 = 0.34 and MRR = 0.346; if it does not, the
corpus rebuild differs from RI3's.

Metrics
-------
failure@10, MRR@10, recall@10, nDCG@10 (``score_retrieval``) on the 150
answerables, plus doc-hit@10 (any gold-filing chunk in the top 10).
Answer correctness: ``judge_answers`` with ``gemini-3.8-flash`` against the
reference answer, over all 150 (abstentions and judge failures count as wrong).
Faithfulness and answer relevance: RAGAS, on non-abstained answerables.
Citation precision: ALCE ``judge_citations`` with ``LLMSupportChecker``
(primary), and gold-page citation precision (share of cited chunks in qrels).
Correct abstention: abstained nulls / 50, with ``score_null_detection`` and the
false-abstention rate on the answerables.
Cost and latency per question: generation tokens, dollars, service time, and
retrieval time; evaluation cost in aggregate.

    python run_baseline.py --limit 5     # smoke: 3 answerable + 2 null, outputs/smoke/
    python run_baseline.py               # all 200
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from typing import Any

from common import (
    INDEX_DIR,
    EMBEDDER,
    GENERATION_MODEL,
    GOLDEN_DATASET,
    JUDGE_MODEL,
    K,
    LLM,
    MAX_CHARS,
    NOT_STATED,
    OUT,
    QRELS,
    STRATEGY,
    dense_retriever,
    load_corpus,
    model_set,
    priced,
    read_jsonl,
    sha256_file,
    spend_report,
    write_json,
    write_jsonl,
)
from extra_metrics import (
    citation_precision_at_k,
    is_borrowed_metric,
    judge_nulls,
    mean_or_none,
    null_hallucination_rate,
    precision_at_k,
    reasoning_tokens_of,
    token_summary,
)
from ragas_metrics import ragas_version, score_rows

from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT
from aieng.advanced_rag.evaluation.answers import AnswerCase, judge_answers
from aieng.advanced_rag.evaluation.citations import (
    INLINE_TEMPLATE,
    LLMSupportChecker,
    judge_citations,
    parse_inline,
)
from aieng.advanced_rag.evaluation.metrics import score_null_detection, score_retrieval
from aieng.advanced_rag.graphrag.synthesis import build_prompt
from aieng.advanced_rag.pipeline.generate import ABSTENTION_MARKERS, looks_like_abstention


GEN_MAX_TOKENS = 1024
JUDGE_MAX_TOKENS = 1024
_MARKER = re.compile(r"\[[^\[\]\n]{1,120}\]")


def r4(value: float | None) -> float | None:
    """Round for reports; keep None."""
    return None if value is None else round(value, 4)


def safe_mean(values: list[float]) -> float | None:
    """Mean of a possibly empty list."""
    return round(mean(values), 4) if values else None


def select(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """All rows, or a smoke subset of about 60% answerable and 40% null."""
    if limit is None:
        return rows
    answerable = [r for r in rows if r["is_answerable"]]
    nulls = [r for r in rows if not r["is_answerable"]]
    take = math.ceil(limit * 0.6)
    return answerable[:take] + nulls[: limit - take]




def abstention(raw: str, parsed: Any) -> str | None:
    """Return how an answer abstained: ``exact``, ``marker``, or None."""
    if parsed.abstained or raw.strip().rstrip(".").casefold() == NOT_STATED.rstrip(".").casefold():
        return "exact"
    if looks_like_abstention(raw):
        return "marker"
    return None


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0912, PLR0915 - one linear experiment
    """Retrieve, generate, judge, and write the scores."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="smoke run on N questions, into outputs/smoke/")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--skip-null-judge", action="store_true", help="skip the judge-based abstention check on the nulls")
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET, help="golden dataset jsonl")
    parser.add_argument("--strategy", choices=("plain", "table_aware"), default=STRATEGY, help="chunking strategy")
    parser.add_argument("--qrels", type=Path, default=None, help="default: the strategy's qrels")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    args = parser.parse_args(argv)

    if args.qrels is None:
        args.qrels = QRELS if args.strategy == "plain" else INDEX_DIR / args.strategy / "qrels.json"
    base = OUT if args.strategy == "plain" else OUT / args.strategy
    out = args.out or (base / "smoke" if args.limit else base)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    models = model_set()

    dataset = read_jsonl(args.dataset)
    if args.dataset == GOLDEN_DATASET:
        assert len(dataset) == 200, len(dataset)
        assert sum(r["is_answerable"] for r in dataset) == 150, "expected 150 answerable + 50 null"
    rows = select(dataset, args.limit)
    qrels_doc = json.loads(args.qrels.read_text())
    qrels = {q: set(v) for q, v in qrels_doc["qrels"].items()}
    answerable = [r for r in rows if r["is_answerable"]]
    nulls = [r for r in rows if not r["is_answerable"]]
    print(f"{len(rows)} questions: {len(answerable)} answerable, {len(nulls)} null")

    corpus = load_corpus(args.strategy)
    expected = qrels_doc.get("chunks_sha256") or json.loads((args.qrels.parent / "manifest.json").read_text())["chunks_sha256"]
    assert corpus.digest == expected, "qrels were built from a different chunk set"
    dense = dense_retriever(corpus, args.strategy)
    print(f"chunking: {args.strategy}, {len(corpus.chunks)} chunks; qrels {args.qrels}")

    # ------------------------------------------------------------- 1. retrieval
    evidence: dict[str, list[Any]] = {}
    retrieval_s: dict[str, float] = {}
    runs_unscoped: dict[str, list[str]] = {}
    runs_scoped: dict[str, list[str]] = {}
    run_rows: list[dict[str, Any]] = []

    def run_record(qid: str, arm: str, hits: list[Any], seconds: float) -> dict[str, Any]:
        return {
            "query_id": qid,
            "arm": arm,
            "k": K,
            "seconds": round(seconds, 4),
            "chunk_ids": [h.chunk_id for h in hits],
            "scores": [round(float(h.score), 6) for h in hits],
            "doc_ids": [h.doc_id for h in hits],
            "pages": [sorted(corpus.pages[h.chunk_id]) for h in hits],
        }

    for row in rows:
        qid = row["query_id"]
        began = time.perf_counter()
        hits = dense.retrieve(row["question"], k=K, scope=None)
        retrieval_s[qid] = time.perf_counter() - began
        evidence[qid] = hits
        runs_unscoped[qid] = [h.chunk_id for h in hits]
        run_rows.append(run_record(qid, "unscoped", hits, retrieval_s[qid]))
        if row["is_answerable"]:
            began = time.perf_counter()
            scoped = dense.retrieve(row["question"], k=K, scope=row["doc_name"])
            runs_scoped[qid] = [h.chunk_id for h in scoped]
            run_rows.append(run_record(qid, "scoped_reference", scoped, time.perf_counter() - began))
    write_jsonl(out / "retrieval_runs.jsonl", run_rows)

    answer_ids = [r["query_id"] for r in answerable]
    retrieval = {}
    if answer_ids:
        for arm, runs in (("unscoped", runs_unscoped), ("scoped_reference", runs_scoped)):
            report = score_retrieval({q: runs[q] for q in answer_ids}, qrels, k=K).to_dict()
            gold_doc = {r["query_id"]: r["doc_name"] for r in answerable}
            doc_hit = mean(
                1.0 if any(c.split("::")[0] == gold_doc[q] or corpus.by_id[c].doc_id == gold_doc[q] for c in runs[q]) else 0.0
                for q in answer_ids
            )
            report["doc_hit_at_10"] = round(doc_hit, 4)
            # Strict figure over every answerable: an uncovered question (no
            # chunk on its gold page) counts as a failure with reciprocal rank 0.
            scored, total = report["queries"], len(answer_ids)
            report["uncovered"] = total - scored
            report["retrieval_failure_rate_all"] = round(
                (report["retrieval_failure_rate"] * scored + (total - scored)) / total, 4
            )
            report["mrr_all"] = round(report["mrr"] * scored / total, 4)
            retrieval[arm] = report
        print(
            "retrieval: unscoped failure@10 {u[retrieval_failure_rate]} MRR {u[mrr]} doc-hit {u[doc_hit_at_10]} | "
            "scoped reference failure@10 {s[retrieval_failure_rate]} MRR {s[mrr]}".format(
                u=retrieval["unscoped"], s=retrieval["scoped_reference"]
            )
        )

    # ------------------------------------------------------------- 2. generation
    generator = LLM(GENERATION_MODEL, max_tokens=GEN_MAX_TOKENS)
    prompts = {r["query_id"]: build_prompt(r["question"], evidence[r["query_id"]], INLINE_TEMPLATE, MAX_CHARS) for r in rows}
    order = [r["query_id"] for r in rows]
    outcomes = dict(zip(order, generator.batch([prompts[q] for q in order], label="generate"), strict=True))
    failed = [q for q, o in outcomes.items() if not o.ok]
    if failed:
        print(f"retrying {len(failed)} failed generations")
        for q, o in zip(failed, generator.batch([prompts[q] for q in failed], label="generate-retry"), strict=True):
            outcomes[q] = o
        failed = [q for q, o in outcomes.items() if not o.ok]
        if failed:
            raise RuntimeError(f"generation failed for {failed}: {outcomes[failed[0]].error!r}")

    answers: dict[str, Any] = {}
    answer_rows: list[dict[str, Any]] = []
    abstained: dict[str, str | None] = {}
    for row in rows:
        qid = row["query_id"]
        raw = outcomes[qid].text or ""
        parsed = parse_inline(qid, raw, evidence[qid])
        answers[qid] = parsed
        abstained[qid] = abstention(raw, parsed)
        usage = outcomes[qid].usage
        answer_rows.append(
            {
                "query_id": qid,
                "is_answerable": row["is_answerable"],
                "question": row["question"],
                "golden_answer": row["golden_answer"],
                "model": GENERATION_MODEL,
                "raw": raw,
                "abstained": abstained[qid] is not None,
                "abstain_signal": abstained[qid],
                "cited": parsed.to_dict(),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": reasoning_tokens_of(getattr(outcomes[qid], "response", None)),
                "cost_usd": priced(GENERATION_MODEL, usage.prompt_tokens, usage.completion_tokens),
                "latency_s": generator.latency_of(prompts[qid], outcomes[qid], max_tokens=GEN_MAX_TOKENS),
                "cached": outcomes[qid].cached,
            }
        )
    write_jsonl(out / "answers.jsonl", answer_rows)
    print(f"generated {len(rows)} answers; abstained {sum(1 for v in abstained.values() if v)}")

    # ------------------------------------------------------------- 3a. correctness
    judge = LLM(JUDGE_MODEL, max_tokens=JUDGE_MAX_TOKENS)
    cases = [
        AnswerCase(r["query_id"], r["question"], answers[r["query_id"]].raw, r["golden_answer"], evidence[r["query_id"]])
        for r in answerable
    ]
    verdicts = dict(zip(answer_ids, judge_answers(cases, judge.completer(max_tokens=JUDGE_MAX_TOKENS)), strict=True))
    judge_failures = [q for q, v in verdicts.items() if v is None]
    correct = {q: bool(v and v.correct and not abstained[q]) for q, v in verdicts.items()}

    # ------------------------------------------------------------- 3b. RAGAS
    ragas_input = [
        {
            "query_id": r["query_id"],
            "user_input": r["question"],
            "response": _MARKER.sub("", answers[r["query_id"]].text).strip() or answers[r["query_id"]].raw,
            "retrieved_contexts": [e.text for e in evidence[r["query_id"]]],
        }
        for r in answerable
        if not abstained[r["query_id"]]
    ]
    ragas_scores: dict[str, dict[str, Any]] = {}
    if ragas_input and not args.skip_ragas:
        print(f"RAGAS on {len(ragas_input)} non-abstained answerables")
        ragas_scores = {s["query_id"]: s for s in score_rows(ragas_input, judge, max_workers=args.workers)}

    # ------------------------------------------------------------- 3c. citations
    checker = LLMSupportChecker(lambda p: judge(p, max_tokens=512), name=JUDGE_MODEL)
    to_check = [r for r in rows if not abstained[r["query_id"]] and answers[r["query_id"]].statements]

    def alce(row: dict[str, Any]) -> tuple[str, Any]:
        return row["query_id"], judge_citations(answers[row["query_id"]], checker, question=row["question"])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        judged = dict(pool.map(alce, to_check))

    def gold_cite(qid: str) -> tuple[int, int]:
        cited = list(dict.fromkeys(c.chunk_id for c in answers[qid].citations if c.chunk_id))
        return sum(1 for c in cited if c in qrels.get(qid, set())), len(cited)


    # ------------------------------------------------------------- 3d. aggregates
    def alce_aggregate(ids: list[str]) -> dict[str, Any]:
        per = [judged[q].precision for q in ids if q in judged and judged[q].precision is not None]
        flags = [p for q in ids if q in judged for s in judged[q].statements for p in s.precise]
        recalls = [judged[q].recall for q in ids if q in judged and judged[q].recall is not None]
        return {
            "answers_scored": len(per),
            "citations_scored": len(flags),
            "precision_macro": safe_mean(per),
            "precision_micro": r4(sum(flags) / len(flags)) if flags else None,
            "recall_macro": safe_mean(recalls),
        }

    answered_ids = [q for q in answer_ids if not abstained[q]]
    gold_pairs = [gold_cite(q) for q in answered_ids]
    gold_macro = [h / n for h, n in gold_pairs if n]
    null_ids = [r["query_id"] for r in nulls]
    null_report = score_null_detection({q: abstained[q] is not None for q in order}, null_ids).to_dict() if null_ids else None
    # ------------------------------------------------------------- 3e. extensions
    cited_ids = {q: [c.chunk_id for c in answers[q].citations if c.chunk_id] for q in order}
    extensions: dict[str, Any] = {
        "tokens_and_latency": token_summary(
            answer_rows,
            retrieval_s,
            evaluation_cost_usd=priced(JUDGE_MODEL, judge.proxy.ledger.prompt_tokens, judge.proxy.ledger.completion_tokens),
        ),
        "precision_at_k": {
            str(k): {
                "retrieval_precision": mean_or_none([precision_at_k(runs_unscoped[q], qrels.get(q, set()), k) for q in answer_ids]),
                "citation_precision": mean_or_none([citation_precision_at_k(cited_ids[q], qrels.get(q, set()), k) for q in answered_ids]),
            }
            for k in (1, 3, 5, K)
        },
    }
    if null_ids and not args.skip_null_judge:
        replies = {q: answers[q].raw for q in null_ids}
        verdicts_null = judge_nulls(nulls, replies, lambda p: judge(p, max_tokens=256))
        easy = {r["query_id"] for r in nulls if is_borrowed_metric(r["question"], r["null_type"])}
        ambiguous = {"null_wfy_00839"}  # Foot Locker CEO "in FY2025": the FY2023 filing arguably answers it
        hard = [q for q in null_ids if q not in easy and q not in ambiguous]
        extensions["null_judged"] = {
            "all_nulls": null_hallucination_rate(verdicts_null),
            "hard_nulls_only": {"of": len(hard), **null_hallucination_rate({q: verdicts_null[q] for q in hard})},
            "easy_borrowed_metric_nulls": len(easy),
            "ambiguous_excluded": sorted(ambiguous & set(null_ids)),
            "verdicts": verdicts_null,
        }

    ragas_ok = [s for s in ragas_scores.values() if s["finite"]]
    gen_costs = [a["cost_usd"] for a in answer_rows if a["cost_usd"] is not None]
    latencies = [a["latency_s"] for a in answer_rows if a["latency_s"] is not None]
    by_type = Counter(r["null_type"] for r in nulls)
    abstained_by_type = Counter(r["null_type"] for r in nulls if abstained[r["query_id"]])

    def ledger(llm: LLM) -> dict[str, Any]:
        book = llm.proxy.ledger
        return {
            "model": llm.model,
            "live_calls": book.calls,
            "cache_hits": book.cache_hits,
            "prompt_tokens": book.prompt_tokens,
            "completion_tokens": book.completion_tokens,
            "failed_attempts": book.failed_attempts,
            "live_cost_usd": r4(priced(llm.model, book.prompt_tokens, book.completion_tokens)),
        }

    scores = {
        "run": "smoke" if args.limit else "full",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 1),
        "config": {
            "corpus": "FinanceBench open sample, 84 filings",
            "dataset_commit": FINANCEBENCH_COMMIT,
            "chunking": {"strategy": args.strategy, "max_chars": MAX_CHARS, "overlap_chars": MAX_CHARS // 6 if args.strategy == "plain" else None},
            "chunks": len(corpus.chunks),
            "embedder": EMBEDDER,
            "k": K,
            "scope": "none (all filings)",
            "generation": {"model": GENERATION_MODEL, "style": "inline", "template": "INLINE_TEMPLATE", "temperature": 0, "max_tokens": GEN_MAX_TOKENS},
            "judge": {"model": JUDGE_MODEL, "temperature": 0},
            "model_roles": models.as_dict(),
            "ragas_version": ragas_version(),
            "abstention": {"exact": NOT_STATED, "markers": list(ABSTENTION_MARKERS)},
        },
        "inputs_sha256": {
            args.dataset.name: sha256_file(args.dataset),
            args.qrels.name: sha256_file(args.qrels),
            "chunks": corpus.digest,
        },
        "counts": {"questions": len(rows), "answerable": len(answerable), "null": len(nulls)},
        "retrieval": retrieval,
        "answer_correctness": {
            "correct": sum(correct.values()),
            "of": len(answer_ids),
            "rate": r4(sum(correct.values()) / len(answer_ids)) if answer_ids else None,
            "rate_on_attempted": r4(
                sum(correct[q] for q in answered_ids) / len(answered_ids)
            ) if answered_ids else None,
            "judge_failures": judge_failures,
            "judge_grounded_rate": r4(mean(1.0 if v.grounded else 0.0 for v in verdicts.values() if v)) if any(verdicts.values()) else None,
            "note": "abstentions and judge failures count as incorrect",
        },
        "ragas": {
            "rows_scored": len(ragas_ok),
            "rows_excluded_abstained": sum(1 for q in answer_ids if abstained[q]),
            "rows_excluded_nonfinite": [s["query_id"] for s in ragas_scores.values() if not s["finite"]],
            "faithfulness": safe_mean([s["faithfulness"] for s in ragas_ok]),
            "answer_relevancy": safe_mean([s["answer_relevancy"] for s in ragas_ok]),
            "skipped": bool(args.skip_ragas),
        },
        "citations": {
            "alce_answerable": alce_aggregate(answered_ids),
            "alce_all_answered": alce_aggregate([q for q in order if not abstained[q]]),
            "gold_page_precision": {
                "answers_with_citations": len(gold_macro),
                "macro": safe_mean(gold_macro),
                "micro": r4(sum(h for h, _ in gold_pairs) / sum(n for _, n in gold_pairs)) if any(n for _, n in gold_pairs) else None,
                "uncited_answers": sum(1 for _, n in gold_pairs if n == 0),
            },
        },
        "abstention": {
            "correct_abstention_rate": r4(sum(1 for q in null_ids if abstained[q]) / len(null_ids)) if null_ids else None,
            "correct_abstentions": sum(1 for q in null_ids if abstained[q]),
            "of_nulls": len(null_ids),
            "by_null_type": {t: {"abstained": abstained_by_type[t], "of": n} for t, n in sorted(by_type.items())},
            "false_abstention_rate": r4(sum(1 for q in answer_ids if abstained[q]) / len(answer_ids)) if answer_ids else None,
            "signals": dict(Counter(v for v in abstained.values() if v)),
            "null_detection": null_report,
        },
        "extensions": extensions,
        "cost_latency": {
            "generation_cost_per_question_usd": {"mean": r4(mean(gen_costs)) if gen_costs else None, "total": r4(sum(gen_costs))},
            "generation_latency_s": {
                "mean": safe_mean(latencies),
                "median": r4(median(latencies)) if latencies else None,
                "p95": r4(sorted(latencies)[int(0.95 * (len(latencies) - 1))]) if latencies else None,
                "measured": len(latencies),
            },
            "retrieval_latency_s": {"mean": safe_mean(list(retrieval_s.values())), "median": r4(median(retrieval_s.values()))},
            "this_run_live_calls": [ledger(generator), ledger(judge)],
            "spend_report": spend_report(),
        },
    }
    write_json(out / "baseline_scores.json", scores)

    # ------------------------------------------------------------- per question
    gold_doc_of = {r["query_id"]: r.get("doc_name") for r in rows}
    fields = [
        "query_id", "is_answerable", "null_type", "company", "doc_name", "question_type",
        "unscoped_first_relevant_rank", "unscoped_failure_at_10", "unscoped_rr", "unscoped_doc_hit_at_10",
        "scoped_first_relevant_rank", "scoped_failure_at_10", "scoped_rr",
        "abstained", "abstain_signal", "correct", "judge_reason",
        "faithfulness", "answer_relevancy", "alce_citation_precision", "alce_citation_recall",
        "gold_cited_relevant", "gold_cited_total", "gold_page_citation_precision",
        "null_correct_abstention", "gen_prompt_tokens", "gen_completion_tokens", "gen_cost_usd",
        "gen_latency_s", "retrieval_latency_s", "answer",
    ]

    def first_rank(run: list[str], relevant: set[str]) -> int | None:
        return next((i for i, c in enumerate(run[:K], start=1) if c in relevant), None)

    with (out / "per_question.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, record in zip(rows, answer_rows, strict=True):
            qid = row["query_id"]
            relevant = qrels.get(qid, set())
            unscoped_rank = first_rank(runs_unscoped[qid], relevant) if row["is_answerable"] else None
            scoped_rank = first_rank(runs_scoped.get(qid, []), relevant) if row["is_answerable"] else None
            hits, total = gold_cite(qid) if row["is_answerable"] else (None, None)
            verdict = verdicts.get(qid)
            ragas_row = ragas_scores.get(qid, {})
            writer.writerow(
                {
                    "query_id": qid,
                    "is_answerable": row["is_answerable"],
                    "null_type": row.get("null_type"),
                    "company": row["company"],
                    "doc_name": row.get("doc_name"),
                    "question_type": row.get("question_type"),
                    "unscoped_first_relevant_rank": unscoped_rank,
                    "unscoped_failure_at_10": None if not row["is_answerable"] else int(unscoped_rank is None),
                    "unscoped_rr": None if not row["is_answerable"] else r4(1 / unscoped_rank if unscoped_rank else 0.0),
                    "unscoped_doc_hit_at_10": None if not row["is_answerable"] else int(
                        any(corpus.by_id[c].doc_id == gold_doc_of[qid] for c in runs_unscoped[qid])
                    ),
                    "scoped_first_relevant_rank": scoped_rank,
                    "scoped_failure_at_10": None if not row["is_answerable"] else int(scoped_rank is None),
                    "scoped_rr": None if not row["is_answerable"] else r4(1 / scoped_rank if scoped_rank else 0.0),
                    "abstained": int(abstained[qid] is not None),
                    "abstain_signal": abstained[qid],
                    "correct": None if not row["is_answerable"] else int(correct[qid]),
                    "judge_reason": verdict.reason if verdict else None,
                    "faithfulness": r4(ragas_row.get("faithfulness")),
                    "answer_relevancy": r4(ragas_row.get("answer_relevancy")),
                    "alce_citation_precision": r4(judged[qid].precision) if qid in judged else None,
                    "alce_citation_recall": r4(judged[qid].recall) if qid in judged else None,
                    "gold_cited_relevant": hits,
                    "gold_cited_total": total,
                    "gold_page_citation_precision": r4(hits / total) if total else None,
                    "null_correct_abstention": None if row["is_answerable"] else int(abstained[qid] is not None),
                    "gen_prompt_tokens": record["prompt_tokens"],
                    "gen_completion_tokens": record["completion_tokens"],
                    "gen_cost_usd": r4(record["cost_usd"]) if record["cost_usd"] is not None else None,
                    "gen_latency_s": record["latency_s"],
                    "retrieval_latency_s": round(retrieval_s[qid], 4),
                    "answer": record["raw"],
                }
            )
    with (out / "alce_judgements.jsonl").open("w", encoding="utf-8") as handle:
        for qid in order:
            if qid in judged:
                handle.write(json.dumps(judged[qid].to_dict()) + "\n")
    with (out / "correctness_judgements.jsonl").open("w", encoding="utf-8") as handle:
        for qid, verdict in verdicts.items():
            handle.write(json.dumps({"query_id": qid, **(verdict.__dict__ if verdict else {"error": True})}) + "\n")

    print(json.dumps({k: scores[k] for k in ("retrieval", "answer_correctness", "ragas", "citations", "abstention")}, indent=1))
    print(scores["cost_latency"]["spend_report"])
    generator.close()
    judge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
