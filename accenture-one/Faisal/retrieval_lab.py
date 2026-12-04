#!/usr/bin/env python3
"""Phase E, retrieval only: candidate pools and cross-encoder reranking inside the filtered filings.

No model calls. The filter's parse of each question is read from a finished run's ``per_question.csv`` (the
reference), so every arm searches the same filings the end-to-end runs did. Arms, per answerable question:

* ``dense``: the filtered dense search (bge-small), top 50;
* ``bm25``: BM25 over the same filings, top 50;
* ``rrf``: reciprocal-rank fusion of the two (k = 60), top 50;
* ``rerank_dense`` / ``rerank_rrf``: a cross-encoder reorders that pool of 50;
* with ``--rewrite`` (``rewrite.py``, one flash-lite call per question): ``rw_multi`` fuses (RRF) the dense
  rankings of the question and of each rewritten query, and ``rerank_rw_multi`` reranks that pool with the
  original question.

Scored on the chunk qrels (RI3's rule) and on pages: failure@10, MRR@10, recall of a gold chunk at 10, 20 and
50 (the pool's ceiling), all gold pages in the top 10, and whether the pages of the top 5 chunks (Phase D's
context) hold any / all gold pages. Reranker scores are cached in ``outputs/cache/rerank/`` so a re-run is free.

    python retrieval_lab.py --strategy plain
    python retrieval_lab.py --strategy plain --reranker BAAI/bge-reranker-base --limit 20   # quick look

Writes ``outputs/retrieval_lab/<strategy>/<reranker>/summary.json`` and ``per_question.csv``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Dmitry"))

import config  # noqa: E402  (Dmitry's)

config.CACHE = HERE / "outputs" / "cache" / "filtered"  # the shared response cache (rewrites)
config.LATENCIES = config.CACHE / "latencies.json"
from filtering import resolve  # noqa: E402
from schema import Parsed  # noqa: E402
from stamping import open_stamped_index  # noqa: E402

from common import bm25_retriever, load_corpus  # noqa: E402  (this folder's)

GOLDEN = HERE / "outputs" / "golden_answerable.jsonl"
REFERENCE = HERE / "outputs" / "filtered_v2_reason" / "rag_eval" / "{strategy}" / "full" / "per_question.csv"
POOL = 50
RRF_K = 60


def parsed_from_run(row: pd.Series) -> Parsed:
    def val(name: str) -> Any:
        v = row.get(f"parsed_{name}")
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            return None
        return int(v) if name in ("fiscal_year", "fiscal_quarter") else str(v)

    return Parsed(**{f: val(f) for f in ("company", "fiscal_year", "doc_type", "fiscal_quarter", "filing_date")})


def rrf(*rankings: list[str], k: int = RRF_K) -> list[str]:
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


class CachedReranker:
    """A cross-encoder with an on-disk score cache keyed by question id and chunk id."""

    def __init__(self, model: str, strategy: str) -> None:
        self.model_name = model
        self.path = HERE / "outputs" / "cache" / "rerank" / f"{model.replace('/', '__')}__{strategy}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scores: dict[str, float] = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self._model = None
        self.pairs = 0
        self.seconds = 0.0

    def score(self, qid: str, question: str, items: list[tuple[str, str]]) -> dict[str, float]:
        todo = [(cid, text) for cid, text in items if f"{qid}|{cid}" not in self.scores]
        if todo:
            if self._model is None:
                from sentence_transformers import CrossEncoder  # noqa: PLC0415

                self._model = CrossEncoder(self.model_name, max_length=512, device="cpu")
            began = time.perf_counter()
            out = self._model.predict([(question, text) for _, text in todo], batch_size=32, show_progress_bar=False)
            self.seconds += time.perf_counter() - began
            self.pairs += len(todo)
            for (cid, _), s in zip(todo, out, strict=True):
                self.scores[f"{qid}|{cid}"] = float(s)
        return {cid: self.scores[f"{qid}|{cid}"] for cid, _ in items}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.scores))


def score_ranking(ranking: list[str], qrels: set[str], gold_doc: str, gold_pages: set[int], pages: dict[str, list[int]]) -> dict[str, Any]:
    first = next((i + 1 for i, c in enumerate(ranking[:10]) if c in qrels), None)

    def gold_pages_in(cids: list[str]) -> set[int]:
        return {p for c in cids if c.split("::")[0] == gold_doc for p in pages.get(c, ()) if p in gold_pages}

    top5_pages = gold_pages_in(ranking[:5])
    top10_pages = gold_pages_in(ranking[:10])
    return {
        "first_rank": first, "rr": 1 / first if first else 0.0, "fail@10": int(first is None),
        "hit@20": int(any(c in qrels for c in ranking[:20])), "hit@50": int(any(c in qrels for c in ranking[:50])),
        "all_pages@10": int(top10_pages >= gold_pages), "pages5_any": int(bool(top5_pages)), "pages5_all": int(top5_pages >= gold_pages),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=("plain", "table_aware"), default="plain")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rewrite", action="store_true", help="add the query-rewriting arms (one flash-lite call per question)")
    args = ap.parse_args()

    golden = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    if args.limit:
        golden = golden[: args.limit]
    ref = pd.read_csv(str(REFERENCE).format(strategy=args.strategy)).set_index("query_id")

    print("loading and stamping the index ...", flush=True)
    stamped = open_stamped_index(args.strategy)
    corpus = load_corpus(args.strategy)
    bm25 = bm25_retriever(corpus)
    texts = {c.chunk_id: c.text for c in stamped.index.chunks}
    pages = {cid: list(p["pages"]) for cid, p in stamped.payloads.items()}
    missing = sum(1 for c in corpus.chunks[:1000] if c.chunk_id not in texts)
    if missing:
        print(f"warning: {missing} of the first 1000 corpus chunk ids are not in the index", file=sys.stderr)
    reranker = CachedReranker(args.reranker, args.strategy)
    rewrites: dict[str, list[str]] = {}
    if args.rewrite:
        import rewrite  # noqa: PLC0415

        rewrites = rewrite.rewrite_all(golden, config.LLM(rewrite.MODEL, max_tokens=300))

    rows = []
    began = time.time()
    for i, g in enumerate(golden, 1):
        qid, question = g["query_id"], g["question"]
        parsed = parsed_from_run(ref.loc[qid])
        result = resolve(parsed, stamped.table)
        dense = [cid for cid, _ in stamped.retrieve(parsed, stamped.encode([question])[0], "full", k=POOL).hits]
        sparse: list[Any] = []
        for doc in result.doc_ids:
            sparse.extend(bm25.retrieve(question, k=POOL, scope=doc))
        sparse.sort(key=lambda e: (-(e.score or 0.0), e.chunk_id))
        bm = [e.chunk_id for e in sparse[:POOL]]
        fused = rrf(dense, bm)[:POOL]
        pool = list(dict.fromkeys(dense + fused))
        rs = reranker.score(qid, question, [(c, texts[c]) for c in pool])
        arms = {
            "dense": dense, "bm25": bm, "rrf": fused,
            "rerank_dense": sorted(dense, key=lambda c: (-rs[c], c)),
            "rerank_rrf": sorted(fused, key=lambda c: (-rs[c], c)),
        }
        if args.rewrite:
            rankings = [dense] + [[c for c, _ in stamped.retrieve(parsed, stamped.encode([t])[0], "full", k=POOL).hits] for t in rewrites[qid]]
            multi = rrf(*rankings)[:POOL]
            rs.update(reranker.score(qid, question, [(c, texts[c]) for c in multi]))
            arms["rw_multi"] = multi
            arms["rerank_rw_multi"] = sorted(multi, key=lambda c: (-rs[c], c))
            arms["rw_multi+rerank_dense"] = rrf(multi, arms["rerank_dense"])[:POOL]
        qrels = stamped.qrels.get(qid, set())
        for arm, ranking in arms.items():
            rows.append({"query_id": qid, "question_type": g["question_type"], "arm": arm, "covered": int(bool(qrels)),
                         **score_ranking(ranking, qrels, g["doc_name"], set(g["gold_pages"]), pages)})
        if i % 10 == 0:
            reranker.save()
            print(f"  {i}/{len(golden)} questions, {reranker.pairs} new pairs, {time.time() - began:.0f}s", flush=True)
    reranker.save()

    df = pd.DataFrame(rows)
    out_dir = HERE / "outputs" / "retrieval_lab" / args.strategy / args.reranker.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_question.csv", index=False)
    cov = df[df.covered == 1]
    metrics = ["fail@10", "rr", "hit@20", "hit@50", "all_pages@10", "pages5_any", "pages5_all"]
    summary = {
        "strategy": args.strategy, "reranker": args.reranker, "questions": len(golden), "covered": int(cov.query_id.nunique()),
        "arms": {arm: {m: round(float(g[m].mean()), 4) for m in metrics} for arm, g in cov.groupby("arm", sort=False)},
        "by_type": {arm: {t: {m: round(float(gg[m].mean()), 4) for m in ("fail@10", "rr")} for t, gg in g.groupby("question_type")}
                    for arm, g in cov.groupby("arm", sort=False)},
        "rerank_pairs_scored_this_run": reranker.pairs, "rerank_seconds_this_run": round(reranker.seconds, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["arms"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
