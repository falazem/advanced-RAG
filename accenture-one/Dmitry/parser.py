"""Read the filing fields a question states: company, fiscal year, type, quarter, date.

A small model fills the fields as JSON. Company and document type are picked from closed lists, years are
normalised (FY22 becomes 2022), and a field the question does not state stays ``None``.

The reply is validated one field at a time (see ``schema.parse_reply``), so a model that invents a company or
a year outside the corpus range produces ``None`` and not a wrong filter. A wrong hard filter drops the right
filing, which costs more than an empty field. Each dropped field comes back as a ``Rejection`` with its reason.

A question that names several years gets the latest one. In FinanceBench the gold filing is the latest year
asked in 37 of the 38 questions that name more than one.

The parser is a model and only a model: there is no offline fallback, so tests pass a stub client.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from aieng.advanced_rag.evaluation.synthetic.llm import parse_json
from pydantic import BaseModel

from schema import DOC_TYPES, FIELDS, Parsed, Rejection, parse_reply


SYSTEM = """You read one question about a company's SEC filing and report which filing it is about.
Reply with one JSON object and nothing else, with exactly these keys:
  "company": one name from the COMPANIES list, or null
  "fiscal_year": a four-digit integer, or null
  "doc_type": one of {doc_types}, or null
  "fiscal_quarter": 1, 2, 3 or 4, or null
  "filing_date": "YYYY-MM-DD", or null

Rules:
- Use null for any field the question does not state. Do not guess from outside knowledge.
- company: map nicknames and tickers to the list name (MMM is 3M, JNJ is Johnson & Johnson). If the
  company is not in the list, or the question names several, use null.
- fiscal_year: FY22, FY2022, "fiscal 2022" and "2022" all mean 2022. If the question names several
  years (a comparison, a range, a growth rate), give the LATEST one.
- doc_type: only if the question names the kind of document (10-K, 10-Q, 8-K, earnings release).
  A question about "the cash flow statement" does not name one.
- fiscal_quarter: only if the question names a quarter (Q2, second quarter).
- filing_date: only if the question states a filing or event date.

COMPANIES: {companies}"""


class BatchLLM(Protocol):
    """The slice of ``config.LLM`` that parsing uses."""

    def batch_checked(self, prompts: Sequence[str], *, system: str | None = None, label: str = "") -> list[Any]: ...

    def latency_of(self, prompt: str, outcome: Any, *, system: str | None = None) -> float | None: ...


class ParseOutcome(BaseModel):
    """One question's parse, with what the call cost."""

    parsed: Parsed
    reply: str
    rejected: list[Rejection]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float | None
    cached: bool


def build_system(companies: Iterable[str]) -> str:
    """Return the system prompt with the closed lists filled in."""
    return SYSTEM.format(doc_types=", ".join(DOC_TYPES), companies="; ".join(sorted(companies)))


def read_reply(reply: str, companies: Iterable[str]) -> tuple[Parsed, list[Rejection]]:
    """Turn a model's reply into fields, plus a ``Rejection`` for each dropped field (and one for a reply with no JSON)."""
    raw = parse_json(reply)
    parsed, rejected = parse_reply(raw, companies)
    if not raw:
        rejected.append(Rejection(field="reply", value=" ".join(reply.split())[:80], reason="no JSON object found"))
    return parsed, rejected


def parse_batch(questions: Sequence[str], llm: BatchLLM, companies: Iterable[str]) -> list[ParseOutcome]:
    """Parse questions through ``config.LLM``, with per-question tokens and latency.

    A failed call is retried once and a second failure raises: a failed parse is not a question with nothing
    stated, and searching unfiltered would pass for a result.
    """
    companies = sorted(companies)
    system = build_system(companies)
    outcomes = llm.batch_checked(list(questions), system=system, label="parse")
    results = []
    for question, outcome in zip(questions, outcomes, strict=True):
        reply = outcome.text or ""
        parsed, rejected = read_reply(reply, companies)
        results.append(ParseOutcome(
            parsed=parsed, reply=reply, rejected=rejected, prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens, latency_s=llm.latency_of(question, outcome, system=system),
            cached=outcome.cached,
        ))
    return results


class FieldAccuracy(BaseModel):
    """How one parsed field compares with the gold filing's: right, wrong, or left empty."""

    right: int = 0
    wrong: int = 0
    empty: int = 0


def grade(parsed: Mapping[str, Parsed], gold: Mapping[str, Mapping[str, Any]]) -> dict[str, FieldAccuracy]:
    """Count right, wrong and empty per field against the gold filing's stamped fields.

    A question rarely states its document type or quarter, so for those fields the number that matters is
    ``wrong``: a field set to something the gold filing does not have is a hard filter that removes the right
    filing.
    """
    out = {name: FieldAccuracy() for name in FIELDS}
    for qid, p in parsed.items():
        for name, counts in out.items():
            value = getattr(p, name)
            if value is None:
                counts.empty += 1
            elif value == gold[qid].get(name):
                counts.right += 1
            else:
                counts.wrong += 1
    return out
