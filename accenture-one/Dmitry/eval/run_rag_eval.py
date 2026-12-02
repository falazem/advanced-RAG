"""End to end with the metadata filter: parse, filter, retrieve, answer, judge, score.

The pipeline of ``accenture-one/Faisal/run_baseline.py`` with one change, in retrieval. Each question is read by
the model parser, the filter picks the filings to search (``--level``), dense retrieval takes the top 10 chunks of
those filings, and the same cited-answer prompt, models and judges as the baseline do the rest. The prompt is
unchanged on purpose, so a difference from the baseline comes from the filter.

Metrics, computed as the baseline computes them: failure@10, MRR@10, recall@10, nDCG@10 and doc-hit@10; answer
correctness (``judge_answers``, over all 150, abstentions count as wrong); faithfulness and answer relevance
(RAGAS, non-abstained answerables); citation precision (ALCE, and gold-page precision); correct abstention on the
50 nulls and the false-abstention rate; cost and latency per question, with the parser's own call counted.

    python -m eval.run_rag_eval --limit 5            # smoke: 3 answerable + 2 null, into .../smoke/
    python -m eval.run_rag_eval                      # all 200, level "full"
    python -m eval.run_rag_eval --level none         # the same pipeline with no filter

Writes ``outputs/rag_eval/<strategy>/<level>/``: ``scores.json`` (the aggregate), ``per_question.csv`` and
``retrieval_runs.jsonl``. Compare with the team baseline using ``python -m eval.compare_to_baseline``.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

import config
from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT
from aieng.advanced_rag.evaluation.answers import AnswerCase, judge_answers
from aieng.advanced_rag.evaluation.citations import INLINE_TEMPLATE, LLMSupportChecker, judge_citations, parse_inline
from aieng.advanced_rag.evaluation.metrics import score_null_detection
from aieng.advanced_rag.graphrag.synthesis import build_prompt
from aieng.advanced_rag.pipeline.generate import ABSTENTION_MARKERS
from filtering import LEVEL_FIELDS, summarise
from parser import ParseOutcome, grade, parse_batch
from prompts import COMPUTE_TEMPLATE
from rewrite import Rewrite, rewrite_batch
from schema import FIELDS, GoldenQuestion
from stamping import Retrieval, StampedIndex, open_stamped_index

from .ragas_metrics import ragas_version, score_rows
from .report import CostLatency, LiveCalls, QuestionResult, RagReport, Stat
from .scoring import (
    abstention, depth_scores, first_rank, retrieval_scores, select, summarise_abstention, summarise_citations, summarise_correctness,
    summarise_ragas, values,
)

K = config.K
GEN_MAX_TOKENS = JUDGE_MAX_TOKENS = 1024
PARSE_MAX_TOKENS = 300
_CITATION_MARKER = re.compile(r"\[[^\[\]\n]{1,120}\]")


def retrieve_all(stamped: StampedIndex, questions: Sequence[GoldenQuestion], parsed: dict[str, Any], level: str, k: int, *,
                 queries: dict[str, str] | None = None, reranker: Any = None, pool: int = 0) -> dict[str, tuple[Retrieval, list[Any], float]]:
    """Run the filtered search for every question. Returns, per question id, the retrieval, its passages and its seconds.

    ``queries`` replaces the question as the search text (the rewrite). With a ``reranker``, the top ``pool`` dense chunks are
    reordered against the original question and cut to ``k``. The seconds include the rerank.
    """
    out = {}
    for q in questions:
        began = time.perf_counter()
        text = queries[q.query_id] if queries else q.question
        retrieval = stamped.retrieve(parsed[q.query_id], stamped.encode([text])[0], level, pool if reranker else k)
        if reranker:
            retrieval = Retrieval(retrieval.result, stamped.rerank(reranker, q.question, retrieval.hits, k))
        evidence = stamped.evidence(retrieval.hits)
        out[q.query_id] = (retrieval, evidence, time.perf_counter() - began)
    return out


def rewrite_fields(rewrite: Rewrite | None, model: str) -> dict[str, Any]:
    """The rewrite's query, tokens, cost and latency for a question's result row (all zero when not rewriting)."""
    if rewrite is None:
        return {}
    return {"rewritten_query": rewrite.query, "rewrite_prompt_tokens": rewrite.prompt_tokens, "rewrite_completion_tokens": rewrite.completion_tokens,
            "rewrite_cost_usd": config.priced(model, rewrite.prompt_tokens, rewrite.completion_tokens), "rewrite_latency_s": rewrite.latency_s or 0.0}


def judge_answers_and_citations(judge: config.LLM, questions: Sequence[GoldenQuestion], answers: dict[str, Any], evidence: dict[str, list[Any]],
                                abstained: dict[str, str | None], *, workers: int, skip_ragas: bool) -> tuple[dict, dict, dict]:
    """Judge correctness, RAGAS and ALCE citations. Returns (verdicts, ragas scores, citation judgements), each by question id."""
    answerable = [q for q in questions if q.is_answerable]
    cases = [AnswerCase(q.query_id, q.question, answers[q.query_id].raw, q.golden_answer, evidence[q.query_id]) for q in answerable]
    verdicts = dict(zip([q.query_id for q in answerable], judge_answers(cases, judge.completer(max_tokens=JUDGE_MAX_TOKENS)), strict=True))

    ragas_rows = [
        {"query_id": q.query_id, "user_input": q.question,
         "response": _CITATION_MARKER.sub("", answers[q.query_id].text).strip() or answers[q.query_id].raw,
         "retrieved_contexts": [e.text for e in evidence[q.query_id]]}
        for q in answerable if not abstained[q.query_id]
    ]
    ragas: dict[str, dict[str, Any]] = {}
    if ragas_rows and not skip_ragas:
        print(f"RAGAS on {len(ragas_rows)} non-abstained answerables")
        ragas = {s["query_id"]: s for s in score_rows(ragas_rows, judge, max_workers=workers)}

    checker = LLMSupportChecker(lambda prompt: judge(prompt, max_tokens=512), name=config.JUDGE_MODEL)
    to_check = [q for q in questions if not abstained[q.query_id] and answers[q.query_id].statements]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        citations = dict(pool.map(lambda q: (q.query_id, judge_citations(answers[q.query_id], checker, question=q.question)), to_check))
    return verdicts, ragas, citations


def live_calls(llm: config.LLM) -> LiveCalls:
    """What a client actually sent in this run."""
    book = llm.proxy.ledger
    return LiveCalls(model=llm.model, live_calls=book.calls, cache_hits=book.cache_hits, prompt_tokens=book.prompt_tokens,
                     completion_tokens=book.completion_tokens, failed_attempts=book.failed_attempts,
                     live_cost_usd=config.priced(llm.model, book.prompt_tokens, book.completion_tokens))


def main(argv: list[str] | None = None) -> int:
    """Parse, retrieve, generate, judge, and write the scores."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", choices=tuple(LEVEL_FIELDS), default="full", help="filter strictness (filtering.LEVEL_FIELDS)")
    ap.add_argument("--strategy", choices=config.STRATEGIES, default="plain", help="chunking strategy of the index")
    ap.add_argument("--limit", type=int, default=None, help="smoke run on N questions, into a smoke/ folder")
    ap.add_argument("--k", type=int, default=K, help="chunks given to the reader; retrieval is still scored at 10 (and at k)")
    ap.add_argument("--rewrite", action="store_true", help="search with a model-rewritten query (the reader still sees the question)")
    ap.add_argument("--rerank-pool", type=int, default=0, help="rerank the top N dense chunks with a cross-encoder, keep k (0 = off)")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--prompt", choices=("baseline", "compute"), default="baseline", help="compute lets the reader do arithmetic on stated figures")
    ap.add_argument("--name", default=None, help="output folder under outputs/rag_eval/<strategy>/ (default derived from level and k)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-ragas", action="store_true")
    ap.add_argument("--parser-model", default=None, help="default is the google family's extraction role")
    args = ap.parse_args(argv)

    started = time.time()
    models = config.model_set()
    parser_name = args.parser_model or models.extraction.model
    out = config.OUT / "rag_eval" / args.strategy / (args.name or (args.level if args.k == K else f"{args.level}_k{args.k}")) / ("smoke" if args.limit else "")
    questions = select(config.load_golden(), args.limit)
    answerable = [q for q in questions if q.is_answerable]
    gold_doc = {q.query_id: q.doc_name for q in answerable}
    print(f"{len(questions)} questions: {len(answerable)} answerable, {len(questions) - len(answerable)} null; level {args.level}, index {args.strategy}")

    print("loading and stamping the index ...", flush=True)
    stamped = open_stamped_index(args.strategy)

    parser_llm = config.LLM(parser_name, max_tokens=PARSE_MAX_TOKENS)
    outcomes: dict[str, ParseOutcome] = dict(zip(
        [q.query_id for q in questions],
        parse_batch([q.question for q in questions], parser_llm, {m["company"] for m in stamped.table.values()}), strict=True))
    parsed = {qid: o.parsed for qid, o in outcomes.items()}

    rewrite_llm = config.LLM(models.extraction.model, max_tokens=PARSE_MAX_TOKENS) if args.rewrite else None
    rewrites: dict[str, Rewrite] = dict(zip([q.query_id for q in questions], rewrite_batch([q.question for q in questions], rewrite_llm), strict=True)) if rewrite_llm else {}
    if rewrites:
        print(f"rewrote {len(rewrites)} queries; {sum(r.fell_back for r in rewrites.values())} fell back to the question")
    reranker = None
    if args.rerank_pool:
        from aieng.advanced_rag.retrieval.rerankers import CrossEncoderReranker  # noqa: PLC0415 - heavy import

        reranker = CrossEncoderReranker(args.reranker)
    retrievals = retrieve_all(stamped, questions, parsed, args.level, args.k, queries={qid: r.query for qid, r in rewrites.items()} or None,
                              reranker=reranker, pool=args.rerank_pool)
    evidence = {qid: ev for qid, (_, ev, _) in retrievals.items()}
    runs = {qid: [key for key, _ in r.hits] for qid, (r, _, _) in retrievals.items()}

    generator = config.LLM(config.GENERATION_MODEL, max_tokens=GEN_MAX_TOKENS)
    prompts = {q.query_id: build_prompt(q.question, evidence[q.query_id], COMPUTE_TEMPLATE if args.prompt == "compute" else INLINE_TEMPLATE, config.MAX_CHARS) for q in questions}
    generated = dict(zip(prompts, generator.batch_checked(list(prompts.values()), label="generate"), strict=True))
    answers = {qid: parse_inline(qid, o.text or "", evidence[qid]) for qid, o in generated.items()}
    abstained = {qid: abstention(o.text or "", answers[qid]) for qid, o in generated.items()}
    print(f"generated {len(questions)} answers; abstained {sum(1 for v in abstained.values() if v)}")

    judge = config.LLM(config.JUDGE_MODEL, max_tokens=JUDGE_MAX_TOKENS)
    verdicts, ragas, citations = judge_answers_and_citations(judge, questions, answers, evidence, abstained, workers=args.workers, skip_ragas=args.skip_ragas)

    results = []
    for q in questions:
        qid, retrieval, gen, po = q.query_id, retrievals[q.query_id][0], generated[q.query_id], outcomes[q.query_id]
        rank = first_rank(runs[qid], stamped.qrels.get(qid, set())) if q.is_answerable else None
        rank10 = rank if rank and rank <= K else None
        verdict, rg, cites = verdicts.get(qid), ragas.get(qid), citations.get(qid)
        cited = list(dict.fromkeys(c.chunk_id for c in answers[qid].citations if c.chunk_id))
        flags = [p for s in cites.statements for p in s.precise] if cites else []
        results.append(QuestionResult(
            query_id=qid, is_answerable=q.is_answerable, null_type=q.null_type, company=q.company, doc_name=q.doc_name,
            question_type=q.question_type, level=args.level, parsed=parsed[qid], filings_searched=len(retrieval.result.doc_ids),
            filter_dropped="+".join(retrieval.result.dropped), first_relevant_rank=rank,
            gold_filing_kept=gold_doc[qid] in retrieval.result.doc_ids if q.is_answerable else None,
            failure_at_10=not rank10 if q.is_answerable else None, rr=(1 / rank10 if rank10 else 0.0) if q.is_answerable else None,
            doc_hit_at_10=any(stamped.chunk_docs[c] == gold_doc[qid] for c in runs[qid][:K]) if q.is_answerable else None,
            answer=gen.text or "", abstained=abstained[qid] is not None, abstain_signal=abstained[qid],
            correct=bool(verdict and verdict.correct and not abstained[qid]) if q.is_answerable else None,
            judge_reason=verdict.reason if verdict else None, judge_failed=q.is_answerable and verdict is None,
            judge_grounded=verdict.grounded if verdict else None,
            faithfulness=rg and rg["faithfulness"], answer_relevancy=rg and rg["answer_relevancy"], ragas_finite=rg and rg["finite"],
            alce_citation_precision=cites and cites.precision, alce_citation_recall=cites and cites.recall,
            alce_precise_citations=sum(flags), alce_total_citations=len(flags),
            gold_cited_relevant=sum(c in stamped.qrels.get(qid, set()) for c in cited) if q.is_answerable else None,
            gold_cited_total=len(cited) if q.is_answerable else None,
            gen_prompt_tokens=gen.usage.prompt_tokens, gen_completion_tokens=gen.usage.completion_tokens,
            gen_cost_usd=config.priced(config.GENERATION_MODEL, gen.usage.prompt_tokens, gen.usage.completion_tokens),
            gen_latency_s=generator.latency_of(prompts[qid], gen, max_tokens=GEN_MAX_TOKENS),
            parse_prompt_tokens=po.prompt_tokens, parse_completion_tokens=po.completion_tokens,
            parse_cost_usd=config.priced(parser_name, po.prompt_tokens, po.completion_tokens), parse_latency_s=po.latency_s,
            retrieval_latency_s=retrievals[qid][2],
            **rewrite_fields(rewrites.get(qid), config.model_set().extraction.model),
        ))

    answer_ids = [q.query_id for q in answerable]
    null_ids = [q.query_id for q in questions if not q.is_answerable]
    gen_costs, parse_costs = values(results, lambda r: r.gen_cost_usd), values(results, lambda r: r.parse_cost_usd)
    report = RagReport(
        run="smoke" if args.limit else "full", generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - started, 1),
        config={
            "corpus": "FinanceBench open sample, 84 filings", "dataset_commit": FINANCEBENCH_COMMIT,
            "chunking": {"strategy": args.strategy, "max_chars": config.MAX_CHARS}, "chunks": len(stamped.chunk_docs),
            "embedder": config.EMBEDDER, "k": args.k, "filter_level": args.level,
            "scope": f"metadata filter, level {args.level}: {', '.join(LEVEL_FIELDS[args.level]) or 'none (all filings)'}",
            "parser": {"model": parser_name, "max_tokens": PARSE_MAX_TOKENS, "fields": list(FIELDS)},
            "rewrite": {"model": models.extraction.model} if args.rewrite else None,
            "rerank": {"model": args.reranker, "pool": args.rerank_pool} if args.rerank_pool else None,
            "generation": {"model": config.GENERATION_MODEL, "style": "inline", "template": "COMPUTE_TEMPLATE (prompts.py, allows arithmetic: not the baseline prompt)" if args.prompt == "compute" else "INLINE_TEMPLATE", "temperature": 0, "max_tokens": GEN_MAX_TOKENS},
            "judge": {"model": config.JUDGE_MODEL, "temperature": 0}, "model_roles": models.as_dict(), "ragas_version": ragas_version(),
            "abstention": {"exact": config.NOT_STATED, "markers": list(ABSTENTION_MARKERS)},
        },
        inputs_sha256={config.GOLDEN.name: config.sha256_file(config.GOLDEN), "chunks": stamped.index.manifest["chunks_sha256"]},
        counts={"questions": len(questions), "answerable": len(answerable), "null": len(null_ids)},
        retrieval={"run": retrieval_scores(runs, stamped.qrels, gold_doc, stamped.chunk_docs, answer_ids)} if answer_ids else {},
        retrieval_at_depth=depth_scores(runs, stamped.qrels, answer_ids, args.k) if answer_ids and args.k != K else None,
        filter=summarise({qid: r.result for qid, (r, _, _) in retrievals.items() if qid in gold_doc}, gold_doc) if answer_ids else None,
        parser_accuracy=grade({qid: parsed[qid] for qid in answer_ids}, {qid: stamped.table[gold_doc[qid]] for qid in answer_ids}) if answer_ids else None,
        answer_correctness=summarise_correctness(results), ragas=summarise_ragas(results, skipped=args.skip_ragas),
        citations=summarise_citations(results),
        abstention=summarise_abstention(results, score_null_detection({r.query_id: r.abstained for r in results}, null_ids).to_dict() if null_ids else None),
        cost_latency=CostLatency(
            generation_cost_per_question_usd=Stat.of(gen_costs, total=True), parse_cost_per_question_usd=Stat.of(parse_costs, total=True),
            total_cost_per_question_usd=Stat.of([r.gen_cost_usd + (r.parse_cost_usd or 0.0) + r.rewrite_cost_usd for r in results if r.gen_cost_usd is not None], total=True),
            generation_latency_s=Stat.of(values(results, lambda r: r.gen_latency_s), p95=True),
            parse_latency_s=Stat.of(values(results, lambda r: r.parse_latency_s)),
            retrieval_latency_s=Stat.of([r.retrieval_latency_s for r in results]),
            this_run_live_calls=[live_calls(llm) for llm in filter(None, (parser_llm, rewrite_llm, generator, judge))], spend_report=config.spend_report()),
    )
    write_outputs(out, report, results, retrievals, stamped)
    for llm in filter(None, (parser_llm, rewrite_llm, generator, judge)):
        llm.close()
    print(report.model_dump_json(indent=1, exclude={"config", "cost_latency"}))
    print(report.cost_latency.spend_report)
    print(f"wrote {out}")
    return 0


def write_outputs(out: Path, report: RagReport, results: list[QuestionResult], retrievals: dict[str, tuple[Retrieval, list[Any], float]], stamped: StampedIndex) -> None:
    """Write the aggregate, the per-question table, and the retrieved chunks of every question."""
    config.write_json(out / "scores.json", report.model_dump(mode="json"))
    pd.json_normalize([r.model_dump(mode="json") for r in results], sep="_").round(4).to_csv(out / "per_question.csv", index=False)
    config.write_jsonl(out / "retrieval_runs.jsonl", (
        {"query_id": qid, "level": report.config["filter_level"], "seconds": round(seconds, 4), "filings_searched": len(r.result.doc_ids),
         "dropped": list(r.result.dropped), "chunk_ids": [c for c, _ in r.hits], "scores": [round(s, 6) for _, s in r.hits],
         "pages": [sorted(stamped.index.pages[c]) for c, _ in r.hits]}
        for qid, (r, _, seconds) in retrievals.items()))


if __name__ == "__main__":
    sys.exit(main())
