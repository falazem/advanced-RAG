"""Rewrite a question into a query that finds the passage, not the question.

A FinanceBench question is often a task ("Round to two decimals. CCC is defined as ...") whose answer sits in
a statement that never uses the question's words. A small model rewrites it into a short search query: the
company and period, the statement the figures live in, and the line items an answer needs. The rewrite
steers the dense search only. The reader still gets the original question, and so does the reranker.

A reply with no usable query falls back to the original question, because a bad rewrite costs one search and
not a filter (the parser's rule for a failed reply is stricter, since a wrong filter drops the right filing).
"""

from __future__ import annotations

from collections.abc import Sequence

from aieng.advanced_rag.evaluation.synthetic.llm import parse_json
from pydantic import BaseModel

from parser import BatchLLM

SYSTEM = """You turn a question about a company's SEC filing into a search query for finding the passage that
answers it. Reply with one JSON object and nothing else: {"query": "<the search query>"}

The query is a short phrase, not a sentence, and:
- keeps the company, the fiscal year and the period the question asks about;
- names the financial statement or section the figures live in (income statement, balance sheet, cash flow
  statement, notes, segment table, MD&A, an earnings release);
- for a ratio or any figure the question defines or asks to compute, lists the line items that go into it
  (working capital: total current assets, total current liabilities; cash conversion cycle: inventories,
  accounts receivable, accounts payable, cost of sales, revenue);
- drops instructions about rounding, format or explanation, and any definitions already covered by the line
  items.
Do not answer the question and do not invent figures."""


class Rewrite(BaseModel):
    """One question's retrieval query, and what the call cost."""

    query: str
    fell_back: bool
    prompt_tokens: int
    completion_tokens: int
    latency_s: float | None
    cached: bool


def read_query(reply: str, question: str) -> tuple[str, bool]:
    """Return the query in a model's reply, or the question itself (and ``True``) when the reply has none."""
    query = parse_json(reply).get("query")
    if isinstance(query, str) and query.strip():
        return query.strip(), False
    return question, True


def rewrite_batch(questions: Sequence[str], llm: BatchLLM) -> list[Rewrite]:
    """Rewrite questions through ``config.LLM``, with per-question tokens and latency."""
    outcomes = llm.batch_checked(list(questions), system=SYSTEM, label="rewrite")
    results = []
    for question, outcome in zip(questions, outcomes, strict=True):
        query, fell_back = read_query(outcome.text or "", question)
        results.append(Rewrite(
            query=query, fell_back=fell_back, prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens, latency_s=llm.latency_of(question, outcome, system=SYSTEM), cached=outcome.cached))
    return results
