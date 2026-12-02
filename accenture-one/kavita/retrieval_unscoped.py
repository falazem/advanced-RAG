#!/usr/bin/env python3
"""Corpus-wide (no document hint) retrieval scores, beside the scoped baseline.

RI3's ``score_table_retrieval.py`` scopes every question to its own filing
(``FinanceQuery.doc_id``). That stays as it is. This module adds the production
view: the same chunks and the same page-level judgments, but the retriever is
given only the question text and searches all pooled filings. It reports
failure@k and MRR for both views so the two can be compared directly.

Nothing in ``aieng-advanced-rag`` or RI3 is modified.

Examples
--------
    $ python accenture-one/kavita/retrieval_unscoped.py --out accenture-one/kavita/outputs/retrieval_scoped_vs_unscoped.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from aieng.advanced_rag.evaluation.metrics import score_retrieval
from aieng.advanced_rag.graphrag.evidence import to_runs


Search = Callable[[str, int], list[str]]
"""Question text and depth in, ranked chunk identifiers out. No document hint."""


def run_unscoped(
    search: Search, questions: Mapping[str, str], k: int = 10
) -> dict[str, list[str]]:
    """Rank chunks for each question using the question text only.

    Parameters
    ----------
    search : callable
        ``search(question, k)`` returning ranked chunk identifiers across the
        whole pooled index.
    questions : mapping
        Query identifier to question text.
    k : int, optional
        Depth to retrieve to.

    Returns
    -------
    dict
        Query identifier to ranked chunk identifiers, the shape
        ``score_retrieval`` takes.
    """
    return {qid: list(search(text, k)) for qid, text in questions.items()}


def doc_of(chunk_id: str) -> str:
    """Return the filing a chunk identifier belongs to (``{doc_id}::{n}``)."""
    return chunk_id.rsplit("::", 1)[0]


def filing_hit_rate(
    runs: Mapping[str, Sequence[str]], gold_docs: Mapping[str, str], k: int = 10
) -> float:
    """Share of questions with at least one top-k chunk from the gold filing.

    This separates "found the wrong filing" from "found the right filing but
    the wrong page", which the scoped baseline cannot show.
    """
    scored = [qid for qid in runs if qid in gold_docs]
    if not scored:
        raise ValueError("No questions to score")
    hits = sum(
        1 for qid in scored if any(doc_of(c) == gold_docs[qid] for c in runs[qid][:k])
    )
    return round(hits / len(scored), 4)


def compare(
    scoped_runs: Mapping[str, Sequence[str]],
    unscoped_runs: Mapping[str, Sequence[str]],
    qrels: Mapping[str, set[str]],
    gold_docs: Mapping[str, str],
    k: int = 10,
) -> dict[str, Any]:
    """Score the scoped and unscoped runs on the same judgments.

    Returns
    -------
    dict
        ``scoped`` and ``unscoped`` reports (failure rate, MRR, recall, nDCG),
        the unscoped filing hit rate, and the deltas.
    """
    scoped = score_retrieval(scoped_runs, qrels, k=k).to_dict()
    unscoped = score_retrieval(unscoped_runs, qrels, k=k).to_dict()
    return {
        "k": k,
        "scoped": scoped,
        "unscoped": unscoped,
        "unscoped_filing_hit_rate": filing_hit_rate(unscoped_runs, gold_docs, k),
        "delta": {
            "retrieval_failure_rate": round(
                unscoped["retrieval_failure_rate"] - scoped["retrieval_failure_rate"], 4
            ),
            "mrr": round(unscoped["mrr"] - scoped["mrr"], 4),
        },
    }


def _dense_arm(chunks: Sequence[Any], embedder_name: str) -> tuple[Any, Search]:
    """Index the pooled chunks densely; return the retriever and its unscoped search."""
    from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder
    from aieng.advanced_rag.retrieval.retrievers import DenseRetriever

    retriever = DenseRetriever(SentenceTransformerEmbedder(embedder_name))
    retriever.index(list(chunks))

    def search(question: str, k: int) -> list[str]:
        return to_runs(retriever.retrieve(question, k, scope=None))

    return retriever, search


def main(argv: Sequence[str] | None = None) -> int:
    """Score the dense arm scoped and unscoped over the 150 FinanceBench questions."""
    from aieng.advanced_rag.corpora.financebench import load_queries
    from aieng.advanced_rag.retrieval.filings import build_filing_slice
    from aieng.advanced_rag.retrieval.retrievers import run_retriever

    # Reuse RI3's own loaders and defaults so the scoped half matches 0.34 / 0.3459.
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "implementations" / "table_structured_reasoning")
    )
    from score_table_retrieval import EMBEDDER, default_root

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--strategy", choices=("plain", "table_aware"), default="plain")
    parser.add_argument(
        "--docs",
        nargs="*",
        default=None,
        help="smoke test: keep only these filings and the questions that cite them",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root or default_root()
    folders = {p.parent.name: p.parent for p in sorted(root.glob("*/ingestion.json"))}
    queries = load_queries()
    if args.docs:
        folders = {d: p for d, p in folders.items() if d in set(args.docs)}
        queries = [q for q in queries if q.doc_id in folders]
    sliced = build_filing_slice(
        queries, folders, strategy=args.strategy, max_chars=args.max_chars
    )
    retriever, search = _dense_arm(sliced.chunks, EMBEDDER)

    scoped_runs = run_retriever(retriever, [q.as_query() for q in sliced.queries], k=args.k)
    unscoped_runs = run_unscoped(
        search, {q.query_id: q.question for q in sliced.queries}, k=args.k
    )
    result = compare(
        scoped_runs,
        unscoped_runs,
        sliced.qrels,
        {q.query_id: q.doc_id for q in sliced.queries},
        k=args.k,
    )
    result.update(strategy=args.strategy, chunks=len(sliced.chunks), embedder=EMBEDDER)

    print(f"{args.strategy}, {len(sliced.chunks)} chunks, k={args.k}")
    for view in ("scoped", "unscoped"):
        r = result[view]
        print(f"  {view:9s} failure {r['retrieval_failure_rate']}  MRR {r['mrr']}")
    print(f"  unscoped filing hit rate {result['unscoped_filing_hit_rate']}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
