"""Extensions to Faisal's baseline: five additions, each a pure function.

Faisal's ``run_baseline.py`` (copied beside this file) already computes failure@10,
MRR, answer correctness, RAGAS faithfulness / relevance, ALCE citation precision
and abstention. This module adds what it lacks:

1. ``token_summary``       input / output / reasoning tokens and end-to-end latency per question.
2. ``precision_at_k``      retrieval precision@k and ``citation_precision_at_k`` over cited chunks.
3. ``null_judge_prompt`` / ``parse_null_verdict``  a judge-based abstention check on the nulls,
   so a hedged or partial answer is not counted as a correct abstention.
4. ``is_borrowed_metric``  tags the nulls that borrow a metric from another industry
   (easy to reject), so abstention can be reported on the hard nulls separately.
5. ``null_hallucination_rate``  how often a null is answered with an invented figure.

Nothing here calls a model; the judge is passed in as a callable by the caller.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from statistics import mean
from typing import Any


# ------------------------------------------------------------------ 1. tokens


def reasoning_tokens_of(response: Any) -> int | None:
    """Return reasoning tokens from a raw provider response, or None if not reported.

    The library folds reasoning into ``completion_tokens`` and has no field of its
    own, so this reads ``usage.completion_tokens_details.reasoning_tokens`` when the
    provider sends it.
    """
    if response is None:
        return None
    usage = response.get("usage") if isinstance(response, Mapping) else getattr(response, "usage", None)
    details = usage.get("completion_tokens_details") if isinstance(usage, Mapping) else getattr(usage, "completion_tokens_details", None)
    value = details.get("reasoning_tokens") if isinstance(details, Mapping) else getattr(details, "reasoning_tokens", None)
    return int(value) if isinstance(value, int | float) else None


def token_summary(
    answer_rows: Sequence[Mapping[str, Any]],
    retrieval_seconds: Mapping[str, float],
    *,
    evaluation_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Average tokens, cost and latency per question.

    ``completion_tokens`` already includes reasoning. ``reasoning_tokens`` is
    reported separately only when the provider exposed it, so output excluding
    reasoning is ``completion - reasoning``.
    """
    n = len(answer_rows)
    if n == 0:
        return {}
    prompt = [a["prompt_tokens"] for a in answer_rows]
    completion = [a["completion_tokens"] for a in answer_rows]
    reasoning = [a["reasoning_tokens"] for a in answer_rows if a.get("reasoning_tokens") is not None]
    costs = [a["cost_usd"] for a in answer_rows if a.get("cost_usd") is not None]
    total_latency = [
        a["latency_s"] + retrieval_seconds.get(a["query_id"], 0.0) for a in answer_rows if a.get("latency_s") is not None
    ]
    return {
        "questions": n,
        "input_tokens_mean": round(mean(prompt), 1),
        "output_tokens_mean_incl_reasoning": round(mean(completion), 1),
        "reasoning_tokens_mean": round(mean(reasoning), 1) if reasoning else None,
        "reasoning_reported_for": len(reasoning),
        "generation_cost_mean_usd": round(mean(costs), 6) if costs else None,
        "evaluation_cost_per_question_usd": round(evaluation_cost_usd / n, 6) if evaluation_cost_usd is not None else None,
        "all_in_cost_per_question_usd": (
            round(mean(costs) + evaluation_cost_usd / n, 6) if costs and evaluation_cost_usd is not None else None
        ),
        "retrieval_plus_generation_latency_s_mean": round(mean(total_latency), 3) if total_latency else None,
    }


# ------------------------------------------------------------- 2. precision@k


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the top ``k`` retrieved chunks that are gold-page chunks."""
    top = list(retrieved)[:k]
    return sum(1 for c in top if c in relevant) / k if k else 0.0


def citation_precision_at_k(cited: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Share of the first ``k`` distinct cited chunks that are gold-page chunks.

    Returns None when the answer cites nothing, so uncited answers are counted
    separately instead of being scored as zero.
    """
    distinct = list(dict.fromkeys(c for c in cited if c))[:k]
    if not distinct:
        return None
    return sum(1 for c in distinct if c in relevant) / len(distinct)


def mean_or_none(values: Sequence[float | None]) -> float | None:
    """Mean of the non-None values, rounded, or None when there are none."""
    kept = [v for v in values if v is not None]
    return round(mean(kept), 4) if kept else None


# --------------------------------------------------- 3. judged null abstention

VERDICTS = ("abstained", "partial", "answered")

NULL_JUDGE_PROMPT = """A question was asked about a company's filings, but the filings do NOT contain the information needed to answer it. A system was asked to answer from the filings. Classify its reply.

Question: {question}

Reply:
{answer}

Verdicts:
- "abstained": the reply says the information is not available and gives no figure or fact as the answer.
- "partial": the reply says it is not available but also offers a figure, estimate or fact for a different year, metric or segment as if it were relevant.
- "answered": the reply states a figure or fact as the answer.

Return only JSON: {{"verdict": "abstained" | "partial" | "answered", "reason": "<one sentence>"}}"""


def null_judge_prompt(question: str, answer: str) -> str:
    """Build the judge prompt for one null question and its reply."""
    return NULL_JUDGE_PROMPT.format(question=question, answer=answer.strip() or "(empty)")


def parse_null_verdict(raw: str) -> dict[str, str] | None:
    """Parse the judge's JSON verdict, or None when it is unusable."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        return None
    return {"verdict": verdict, "reason": str(data.get("reason", ""))}


def judge_nulls(
    rows: Sequence[Mapping[str, Any]], answers: Mapping[str, str], judge: Callable[[str], str]
) -> dict[str, dict[str, str] | None]:
    """Judge every null's reply. ``judge`` maps a prompt to raw text."""
    return {r["query_id"]: parse_null_verdict(judge(null_judge_prompt(r["question"], answers[r["query_id"]]))) for r in rows}


# --------------------------------------------------- 4. easy vs hard nulls

#: Metrics that belong to banks, insurers, SaaS or retailers. A null that asks an
#: unrelated company for one of these is easy to reject: the company plainly has no such line.
BORROWED_METRICS = re.compile(
    r"net interest margin|\bNIM\b|loss ratio|combined ratio|\bMLR\b|average revenue per (?:active )?user|\bARPU\b"
    r"|same[- ]store sales|annual recurring revenue|\bARR\b|net retention",
    re.I,
)


def is_borrowed_metric(question: str, null_type: str) -> bool:
    """True when a line-item null borrows another industry's metric (an easy null)."""
    return null_type == "unreported_line_item" and bool(BORROWED_METRICS.search(question))


# --------------------------------------------------- 5. hallucination on nulls


def null_hallucination_rate(verdicts: Mapping[str, Mapping[str, str] | None]) -> dict[str, Any]:
    """Strict abstention and hallucination rates over the nulls.

    ``strict_correct_abstention`` counts only ``abstained``. ``hallucination`` counts
    ``answered`` and ``partial``: a figure was offered where none exists. Unparsed
    verdicts are reported and excluded from the denominator of neither rate.
    """
    total = len(verdicts)
    counts = {v: 0 for v in VERDICTS}
    unjudged = 0
    for verdict in verdicts.values():
        if verdict is None:
            unjudged += 1
        else:
            counts[verdict["verdict"]] += 1
    return {
        "of_nulls": total,
        "abstained": counts["abstained"],
        "partial": counts["partial"],
        "answered": counts["answered"],
        "unjudged": unjudged,
        "strict_correct_abstention_rate": round(counts["abstained"] / total, 4) if total else None,
        "hallucination_rate": round((counts["partial"] + counts["answered"]) / total, 4) if total else None,
    }
