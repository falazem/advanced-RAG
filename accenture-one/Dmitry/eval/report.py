"""The shapes of a run's results: one ``QuestionResult`` per question, and the aggregate ``RagReport``.

The aggregate keeps the baseline's key names (``accenture-one/Faisal/outputs/baseline_scores.json``), so the two
can be compared field for field. Aggregate ratios are rounded to four places by the ``Rate`` type, while per-question values stay raw, so an
average is not an average of rounded numbers. ``eval/scoring.py`` computes the aggregate from the per-question results.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean, median
from typing import Any

from pydantic import BaseModel, computed_field

from filtering import FilterStats
from parser import FieldAccuracy
from schema import Parsed, Rate


class QuestionResult(BaseModel):
    """Everything one question produced: its filter, retrieval, answer, judgements, cost and latency."""

    query_id: str
    is_answerable: bool
    null_type: str | None = None
    company: str
    doc_name: str | None = None
    question_type: str | None = None
    level: str
    parsed: Parsed
    filings_searched: int
    filter_dropped: str = ""
    gold_filing_kept: bool | None = None
    first_relevant_rank: int | None = None
    failure_at_10: bool | None = None
    rr: float | None = None
    doc_hit_at_10: bool | None = None
    answer: str
    abstained: bool
    abstain_signal: str | None = None
    correct: bool | None = None
    judge_reason: str | None = None
    judge_failed: bool = False
    judge_grounded: bool | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    ragas_finite: bool | None = None
    alce_citation_precision: float | None = None
    alce_citation_recall: float | None = None
    alce_precise_citations: int = 0
    alce_total_citations: int = 0
    gold_cited_relevant: int | None = None
    gold_cited_total: int | None = None
    gen_prompt_tokens: int
    gen_completion_tokens: int
    gen_cost_usd: float | None = None
    gen_latency_s: float | None = None
    parse_prompt_tokens: int
    parse_completion_tokens: int
    parse_cost_usd: float | None = None
    parse_latency_s: float | None = None
    rewritten_query: str | None = None
    rewrite_prompt_tokens: int = 0
    rewrite_completion_tokens: int = 0
    rewrite_cost_usd: float = 0.0
    rewrite_latency_s: float = 0.0
    retrieval_latency_s: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def null_correct_abstention(self) -> bool | None:
        """For a null question, whether the model declined to answer."""
        return None if self.is_answerable else self.abstained

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gold_page_citation_precision(self) -> float | None:
        """The share of the chunks the answer cited that sit on a gold evidence page."""
        return self.gold_cited_relevant / self.gold_cited_total if self.gold_cited_total else None


class RetrievalScores(BaseModel):
    """Retrieval metrics for one arm, with the baseline's key names."""

    k: int
    queries: int
    retrieval_failure_rate: Rate
    hit_rate: Rate
    recall_at_10: Rate
    mrr: Rate
    ndcg_at_10: Rate
    doc_hit_at_10: Rate
    uncovered: int
    retrieval_failure_rate_all: Rate
    mrr_all: Rate


class DepthScores(BaseModel):
    """Retrieval at a depth other than 10, over the covered answerables."""

    k: int
    retrieval_failure_rate: Rate
    mrr: Rate


class Stat(BaseModel):
    """Summary statistics of a list of numbers. Fields that were not asked for stay ``None``."""

    mean: Rate | None = None
    median: Rate | None = None
    p95: Rate | None = None
    total: Rate | None = None
    measured: int = 0

    @classmethod
    def of(cls, values: Sequence[float], *, p95: bool = False, total: bool = False) -> Stat:
        """Summarise ``values``; an empty list gives an empty ``Stat``."""
        if not values:
            return cls()
        ordered = sorted(values)
        return cls(mean=mean(values), median=median(values), measured=len(values),
                   p95=ordered[int(0.95 * (len(ordered) - 1))] if p95 else None, total=sum(values) if total else None)


class Correctness(BaseModel):
    """Answer correctness over the answerable questions. An abstention or a judge failure counts as wrong."""

    correct: int
    of: int
    rate: Rate | None
    rate_on_attempted: Rate | None
    judge_failures: list[str]
    judge_grounded_rate: Rate | None


class Ragas(BaseModel):
    """RAGAS faithfulness and answer relevance, on the non-abstained answerables."""

    rows_scored: int
    rows_excluded_abstained: int
    rows_excluded_nonfinite: list[str]
    faithfulness: Rate | None
    answer_relevancy: Rate | None
    skipped: bool


class AlceScores(BaseModel):
    """ALCE citation precision and recall: macro over answers, micro over citations."""

    answers_scored: int
    citations_scored: int
    precision_macro: Rate | None
    precision_micro: Rate | None
    recall_macro: Rate | None


class GoldPageScores(BaseModel):
    """Share of cited chunks that sit on a gold evidence page."""

    answers_with_citations: int
    macro: Rate | None
    micro: Rate | None
    uncited_answers: int


class Citations(BaseModel):
    """Both citation measures."""

    alce_answerable: AlceScores
    gold_page_precision: GoldPageScores


class NullCount(BaseModel):
    """Null questions of one type, and how many the model declined."""

    abstained: int
    of: int


class Abstention(BaseModel):
    """Correct abstention on the nulls, and the false-abstention rate on the answerables."""

    correct_abstention_rate: Rate | None
    correct_abstentions: int
    of_nulls: int
    by_null_type: dict[str, NullCount]
    false_abstention_rate: Rate | None
    signals: dict[str, int]
    null_detection: dict[str, Any] | None


class LiveCalls(BaseModel):
    """What one model client actually sent in this run (cached calls are counted separately)."""

    model: str
    live_calls: int
    cache_hits: int
    prompt_tokens: int
    completion_tokens: int
    failed_attempts: int
    live_cost_usd: Rate | None


class CostLatency(BaseModel):
    """Cost and latency per question, with the parser's own call counted."""

    generation_cost_per_question_usd: Stat
    parse_cost_per_question_usd: Stat
    total_cost_per_question_usd: Stat
    generation_latency_s: Stat
    parse_latency_s: Stat
    retrieval_latency_s: Stat
    this_run_live_calls: list[LiveCalls]
    spend_report: str


class RagReport(BaseModel):
    """The aggregate of one end-to-end run."""

    run: str
    generated_at: str
    seconds: float
    config: dict[str, Any]
    inputs_sha256: dict[str, str]
    counts: dict[str, int]
    retrieval: dict[str, RetrievalScores]
    retrieval_at_depth: DepthScores | None = None
    filter: FilterStats | None
    parser_accuracy: dict[str, FieldAccuracy] | None
    answer_correctness: Correctness
    ragas: Ragas
    citations: Citations
    abstention: Abstention
    cost_latency: CostLatency
