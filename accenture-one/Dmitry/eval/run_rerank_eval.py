"""Does a cross-encoder reranker, or simply reading more chunks, lift retrieval under the metadata filter?

Retrieval only, no generation. Every question is parsed (cached), searched under the ``full`` filter, and the
dense top ``depth`` chunks are kept. Two things are then compared, each scored at several cut-offs ``k``:

* **dense**: the first ``k`` of the dense ranking (what the end-to-end run reads today at k = 10);
* **rerank**: the same ``depth`` candidates reordered by a local cross-encoder, then the first ``k``.

Reading k = 20 or 50 raises the chance the gold chunk is present, and costs context. The reranker tries to get
that chance at a small k. Metrics are failure@k (no gold chunk in the first k, over the covered answerables) and
MRR@k, with RI3's qrels as in ``run_filter_eval``.

    python -m eval.run_rerank_eval
    python -m eval.run_rerank_eval --model BAAI/bge-reranker-base --depth 50 --limit 30
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from pydantic import BaseModel

import config
from parser import parse_batch
from stamping import open_stamped_index

from .scoring import first_rank

CUTOFFS = (3, 5, 10, 20, 50)


class DepthScores(BaseModel):
    """Retrieval at one cut-off."""

    k: int
    failure: float
    mrr: float


class RerankReport(BaseModel):
    """The aggregate of one run."""

    strategy: str
    reranker: str
    depth: int
    questions: int
    dense: list[DepthScores]
    rerank: list[DepthScores]
    rerank_ms_per_question: float
    gold_in_candidates: float


def scores_at(ranked: dict[str, list[str]], qrels: dict[str, set[str]], covered: list[str]) -> list[DepthScores]:
    """Failure@k and MRR@k for every cut-off, over the covered answerables."""
    out = []
    for k in CUTOFFS:
        ranks = [first_rank(ranked[q][:k], qrels[q]) for q in covered]
        out.append(DepthScores(k=k, failure=round(sum(r is None for r in ranks) / len(ranks), 4),
                               mrr=round(sum(1 / r for r in ranks if r) / len(ranks), 4)))
    return out


def main() -> int:
    """Search under the filter, rerank the candidates, score both at every cut-off."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=config.STRATEGIES, default="plain")
    ap.add_argument("--model", default="BAAI/bge-reranker-base", help="a sentence-transformers cross-encoder")
    ap.add_argument("--depth", type=int, default=50, help="dense candidates handed to the reranker")
    ap.add_argument("--limit", type=int, default=None, help="only the first N answerable questions (smoke)")
    args = ap.parse_args()

    answerable = [q for q in config.load_golden() if q.is_answerable][: args.limit]
    gold_doc = {q.query_id: q.doc_name for q in answerable}

    print(f"== 1. load and stamp the {args.strategy} index")
    stamped = open_stamped_index(args.strategy)
    qrels, chunks = stamped.qrels, stamped.index.by_id
    covered = [q.query_id for q in answerable if qrels.get(q.query_id)]

    print(f"== 2. parse and search {len(answerable)} questions under the full filter, depth {args.depth}")
    companies = {m["company"] for m in stamped.table.values()}
    outcomes = parse_batch([q.question for q in answerable], config.LLM(config.model_set().extraction.model, max_tokens=300), companies)
    vectors = stamped.encode([q.question for q in answerable])
    dense: dict[str, list[str]] = {}
    for q, outcome, vector in zip(answerable, outcomes, vectors, strict=True):
        dense[q.query_id] = [key for key, _ in stamped.retrieve(outcome.parsed, vector, "full", k=args.depth).hits]
    in_pool = statistics.fmean(first_rank(dense[q], qrels[q]) is not None for q in covered)

    print(f"== 3. rerank with {args.model}")
    from aieng.advanced_rag.retrieval.rerankers import CrossEncoderReranker  # noqa: PLC0415 - heavy import

    reranker = CrossEncoderReranker(args.model)
    reranked: dict[str, list[str]] = {}
    began = time.perf_counter()
    for i, q in enumerate(answerable, start=1):
        pool = [(key, chunks[key].text) for key in dense[q.query_id]]
        reranked[q.query_id] = reranker.rerank(q.question, pool, k=len(pool))
        if i % 25 == 0:
            print(f"   {i}/{len(answerable)}")
    ms = (time.perf_counter() - began) * 1000 / len(answerable)

    report = RerankReport(strategy=args.strategy, reranker=args.model, depth=args.depth, questions=len(covered),
                          dense=scores_at(dense, qrels, covered), rerank=scores_at(reranked, qrels, covered),
                          rerank_ms_per_question=round(ms, 1), gold_in_candidates=round(in_pool, 4))

    print(f"== 4. failure@k and MRR@k (filter: full, {len(covered)} covered questions; gold chunk in the {args.depth} candidates: {in_pool:.3f})")
    print(f"   {'k':>4} {'dense fail':>11} {'dense MRR':>10} {'rerank fail':>12} {'rerank MRR':>11}")
    for d, r in zip(report.dense, report.rerank, strict=True):
        print(f"   {d.k:4d} {d.failure:11.4f} {d.mrr:10.4f} {r.failure:12.4f} {r.mrr:11.4f}")
    print(f"   rerank cost: {ms:.0f} ms per question for {args.depth} chunks")

    suffix = "" if args.limit is None else f"_limit{args.limit}"
    out = config.OUT / "rerank_eval" / args.strategy / f"{args.model.split('/')[-1]}_depth{args.depth}{suffix}.json"
    config.write_json(out, report.model_dump(mode="json"))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
