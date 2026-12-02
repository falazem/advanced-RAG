"""Scoring: retrieval metrics, the abstention rule, and the aggregates over a run's per-question results.

The retrieval metrics are the team's: ``score_retrieval`` over the answerables that have a relevant chunk, plus a
strict figure that counts an uncovered question as a failure, as ``accenture-one/Faisal/run_baseline.py`` reports
them. Abstention is detected with the same rule, so a run here and the baseline count an abstention the same way.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean
from typing import Any

import config
from aieng.advanced_rag.evaluation.metrics import score_retrieval
from aieng.advanced_rag.pipeline.generate import looks_like_abstention
from .report import (
    Abstention, AlceScores, Citations, Correctness, DepthScores, GoldPageScores, NullCount, QuestionResult, Ragas, RetrievalScores,
)
from schema import GoldenQuestion


def first_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    """Return the 1-based rank of the first relevant chunk, or ``None``."""
    return next((i for i, key in enumerate(ranked, start=1) if key in relevant), None)


def select(questions: list[GoldenQuestion], limit: int | None) -> list[GoldenQuestion]:
    """All questions, or a smoke subset of about 60% answerable and 40% null."""
    if limit is None:
        return questions
    answerable = [q for q in questions if q.is_answerable]
    nulls = [q for q in questions if not q.is_answerable]
    take = math.ceil(limit * 0.6)
    return answerable[:take] + nulls[: limit - take]


def abstention(raw: str, parsed: Any) -> str | None:
    """Return how an answer abstained: ``exact``, ``marker``, or ``None``."""
    if parsed.abstained or raw.strip().rstrip(".").casefold() == config.NOT_STATED.rstrip(".").casefold():
        return "exact"
    return "marker" if looks_like_abstention(raw) else None


def retrieval_scores(
    runs: Mapping[str, Sequence[str]], qrels: Mapping[str, set[str]], gold_doc: Mapping[str, str],
    chunk_docs: Mapping[str, str], answerable: Sequence[str],
) -> RetrievalScores:
    """Score one retrieval arm over the answerable questions, as the baseline does at depth 10."""
    runs = {q: ranked[: config.K] for q, ranked in runs.items()}
    covered = {q: qrels[q] for q in answerable if qrels.get(q)}
    report = score_retrieval({q: runs[q] for q in covered}, covered, k=config.K)
    ranks = {q: first_rank(runs[q], rel) for q, rel in covered.items()}
    uncovered = len(answerable) - len(covered)
    failures = sum(1 for rank in ranks.values() if rank is None)
    doc_hit = sum(any(chunk_docs[c] == gold_doc[q] for c in runs[q]) for q in answerable) / len(answerable)
    return RetrievalScores(
        **report.to_dict(), doc_hit_at_10=doc_hit, uncovered=uncovered,
        retrieval_failure_rate_all=(failures + uncovered) / len(answerable),
        mrr_all=sum(1 / rank for rank in ranks.values() if rank) / len(answerable),
    )


# ---------------------------------------------------------------------------------------------- aggregates
def depth_scores(runs: Mapping[str, Sequence[str]], qrels: Mapping[str, set[str]], answerable: Sequence[str], k: int) -> DepthScores:
    """Failure rate and MRR at depth ``k``, over the answerable questions that have a gold chunk."""
    ranks = [first_rank(runs[q][:k], qrels[q]) for q in answerable if qrels.get(q)]
    return DepthScores(k=k, retrieval_failure_rate=sum(r is None for r in ranks) / len(ranks), mrr=sum(1 / r for r in ranks if r) / len(ranks))


def _mean(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarise_correctness(results: Sequence[QuestionResult]) -> Correctness:
    """Answer correctness over the answerable questions."""
    answerable = [r for r in results if r.is_answerable]
    attempted = [r for r in answerable if not r.abstained]
    correct = sum(bool(r.correct) for r in answerable)
    return Correctness(
        correct=correct, of=len(answerable), rate=_share(correct, len(answerable)),
        rate_on_attempted=_share(sum(bool(r.correct) for r in attempted), len(attempted)),
        judge_failures=[r.query_id for r in answerable if r.judge_failed],
        judge_grounded_rate=_mean([float(r.judge_grounded) for r in answerable if r.judge_grounded is not None]),
    )


def summarise_ragas(results: Sequence[QuestionResult], *, skipped: bool) -> Ragas:
    """RAGAS scores over the non-abstained answerables whose scores were finite."""
    answerable = [r for r in results if r.is_answerable]
    scored = [r for r in answerable if r.ragas_finite]
    return Ragas(
        rows_scored=len(scored), rows_excluded_abstained=sum(r.abstained for r in answerable),
        rows_excluded_nonfinite=[r.query_id for r in answerable if r.ragas_finite is False],
        faithfulness=_mean([r.faithfulness for r in scored if r.faithfulness is not None]),
        answer_relevancy=_mean([r.answer_relevancy for r in scored if r.answer_relevancy is not None]), skipped=skipped,
    )


def summarise_citations(results: Sequence[QuestionResult]) -> Citations:
    """Citation precision and recall over the answerable questions the model answered."""
    answered = [r for r in results if r.is_answerable and not r.abstained]
    precisions = [r.alce_citation_precision for r in answered if r.alce_citation_precision is not None]
    recalls = [r.alce_citation_recall for r in answered if r.alce_citation_recall is not None]
    precise, total = sum(r.alce_precise_citations for r in answered), sum(r.alce_total_citations for r in answered)
    cited = [r for r in answered if r.gold_cited_total]
    cites, hits = sum(r.gold_cited_total or 0 for r in answered), sum(r.gold_cited_relevant or 0 for r in answered)
    return Citations(
        alce_answerable=AlceScores(answers_scored=len(precisions), citations_scored=total, precision_macro=_mean(precisions),
                                   precision_micro=_share(precise, total), recall_macro=_mean(recalls)),
        gold_page_precision=GoldPageScores(
            answers_with_citations=len(cited), macro=_mean([r.gold_cited_relevant / r.gold_cited_total for r in cited]),
            micro=_share(hits, cites), uncited_answers=len(answered) - len(cited)),
    )


def summarise_abstention(results: Sequence[QuestionResult], null_detection: dict[str, Any] | None) -> Abstention:
    """Correct abstention on the nulls, and the false-abstention rate on the answerables."""
    answerable = [r for r in results if r.is_answerable]
    nulls = [r for r in results if not r.is_answerable]
    types = Counter(r.null_type for r in nulls)
    declined = Counter(r.null_type for r in nulls if r.abstained)
    return Abstention(
        correct_abstention_rate=_share(sum(r.abstained for r in nulls), len(nulls)),
        correct_abstentions=sum(r.abstained for r in nulls), of_nulls=len(nulls),
        by_null_type={t: NullCount(abstained=declined[t], of=n) for t, n in sorted(types.items(), key=lambda kv: str(kv[0]))},
        false_abstention_rate=_share(sum(r.abstained for r in answerable), len(answerable)),
        signals=dict(Counter(r.abstain_signal for r in results if r.abstain_signal)), null_detection=null_detection,
    )


def values(results: Sequence[QuestionResult], get: Callable[[QuestionResult], float | None]) -> list[float]:
    """The non-missing values of one per-question measure."""
    return [v for r in results if (v := get(r)) is not None]
