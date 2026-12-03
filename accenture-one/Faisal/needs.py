#!/usr/bin/env python3
"""Router v2, query side: an LLM decides which primary financial statements a question needs.

``statements.needed`` reads the question and its rewrites with analyst-vocabulary regexes: recall 78 / 79 on the
questions whose gold page is a statement page, but 115 routed in all, and a false positive ("by top line") broke
the router's one regressed question. This asks ``gemini-3.5-flash-lite`` (the parser's model; one call per
question, cached, written to ``outputs/needs_llm.json``) instead.

In production this is one more field in the metadata parser's call, at no extra call. It is a separate call here
so the parse, and so retrieval, stay byte-identical and a paired run measures the router alone.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL = "gemini-3.5-flash-lite"
OUT = HERE / "outputs" / "needs_llm.json"
STATEMENTS = ("balance", "income", "cashflow")

PROMPT = """A question will be answered from a company's filing (10-K, 10-Q, 8-K or earnings release).
Decide which of the company's three primary financial statements must be read to answer it:

- "balance": the balance sheet (assets, liabilities, equity, working capital, inventory, receivables, payables,
  debt, PP&E at a date; ratios that use them, such as current ratio, ROA, turnover or days payable);
- "income": the income statement (revenue, cost of sales, gross / operating / net income, EPS, expenses for a
  period; margins and growth rates of these totals);
- "cashflow": the cash flow statement (cash from operations / investing / financing, capex, D&A, dividends paid,
  buybacks, free cash flow).

Name a statement only when its line items are needed. Return [] when the answer comes from elsewhere: segment,
product-category or geographic breakdowns, notes, MD&A commentary, risk factors, legal matters, guidance,
management, or other narrative.

Question: {question}

Return one JSON object, no other text: {{"statements": [...]}}
"""


def needs_all(questions: Sequence[dict[str, str]], llm: Any) -> dict[str, set[str]]:  # noqa: ANN401 - config.LLM
    """Statements each question needs, by query id; an unparseable reply counts as none."""
    from judging import clean_reply  # noqa: PLC0415

    outcomes = llm.batch_checked([PROMPT.format(question=q["question"]) for q in questions], label="needs")
    out: dict[str, set[str]] = {}
    for q, o in zip(questions, outcomes, strict=True):
        try:
            names = json.loads(clean_reply(o.text or "")).get("statements", [])
        except (json.JSONDecodeError, AttributeError):
            names = []
        out[q["query_id"]] = {s for s in names if s in STATEMENTS}
    stored = json.loads(OUT.read_text()) if OUT.is_file() else {}
    stored.update({qid: sorted(v) for qid, v in out.items()})
    OUT.write_text(json.dumps(dict(sorted(stored.items())), indent=1) + "\n")
    return out
