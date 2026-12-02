"""Phase E1/E2: rewrite a question into search queries for retrieval only (the reader still sees the question).

Domain-relevant questions retrieve worst (MRR 0.14 after the filter) because they name a concept ("a healthy
liquidity profile based on its quick ratio") and not the line items that answer it. One ``flash-lite`` call per
question returns one to three short queries, each naming a financial statement or disclosure and the line items
it needs, without the analyst persona, rounding and unit instructions. Several queries are used when the answer
needs several statements (a margin from the income statement and the cash flow statement), which is E2.

``rewrite_all`` caches through the shared response cache, and the parsed queries are also written to
``outputs/rewrites.json`` so the retrieval lab and the pipeline read the same ones.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aieng.advanced_rag.evaluation.synthetic.llm import parse_json

HERE = Path(__file__).resolve().parent
REWRITES = HERE / "outputs" / "rewrites.json"
MODEL = "gemini-3.5-flash-lite"

SYSTEM = """You turn an analyst's question about a company's SEC filing into search queries for a passage search over that filing.
Reply with one JSON object and nothing else: {"queries": ["...", ...]}"""

PROMPT = """Question: {question}

Write one to three search queries that would find the passages answering this question.
Rules:
- Each query names where the answer is (a financial statement such as the consolidated balance sheet, the
  income statement or the cash flow statement, or a disclosure such as segment information, legal
  proceedings, risk factors, debt or the cover page) and the specific line items or facts needed.
- Translate concepts into the line items that compute them: a quick ratio needs cash and equivalents,
  short-term investments, accounts receivable and total current liabilities; free cash flow needs cash from
  operations and capital expenditures; a margin needs the numerator line and revenue.
- Use one query per statement or disclosure the answer needs; use one query when one place answers it.
- Keep the company name and the period. Drop the persona, rounding, unit and formatting instructions.
- Each query under 25 words."""


def load() -> dict[str, list[str]]:
    return json.loads(REWRITES.read_text()) if REWRITES.is_file() else {}


def rewrite_all(rows: Sequence[dict[str, Any]], llm: Any) -> dict[str, list[str]]:
    """Queries per question id; rows need ``query_id`` and ``question``. Falls back to the question itself."""
    have = load()
    todo = [r for r in rows if r["query_id"] not in have]
    if todo:
        outcomes = llm.batch_checked([PROMPT.format(question=r["question"]) for r in todo], system=SYSTEM, label="rewrite")
        for r, o in zip(todo, outcomes, strict=True):
            payload = parse_json(o.text or "") or {}
            queries = [str(q).strip() for q in payload.get("queries", []) if str(q).strip()][:3]
            have[r["query_id"]] = queries or [r["question"]]
        REWRITES.write_text(json.dumps(have, indent=1) + "\n")
    return {r["query_id"]: have[r["query_id"]] for r in rows}
