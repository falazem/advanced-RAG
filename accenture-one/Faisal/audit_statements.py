#!/usr/bin/env python3
"""Audit the statement router's page tagger with an LLM: is each tagged page really the filing's primary statement?

``statements.tag_filing`` picks, per filing, the pages of the balance sheet, income statement and cash flow
statement from regex line-item counts. Nothing had checked those picks. This script shows each picked page to
``gemini-3.8-flash`` (one call per page, cached) and asks, from the page alone:

* ``statement``: balance / income / cashflow / other;
* ``primary``: the company's primary consolidated statement, not a condensed, parent-only, segment, quarterly
  summary or MD&A table;
* ``complete``: the whole statement is on the page (else it continues on another page);
* ``periods``: the period columns.

A pick is **right** when the LLM's statement equals the tag and ``primary`` is true.

* ``audit``: writes ``outputs/statement_audit.jsonl`` and prints precision per statement and the disagreements;
* ``build`` (router v2, the ingestion-time verifier): keeps every pick the LLM accepts; for a pick it rejects,
  or a statement the regex found nowhere, checks the top ``statements.candidates`` pages and keeps the
  best-scoring page the LLM calls that primary statement (plus its neighbours, as the regex does), or drops the
  statement. Writes ``outputs/statement_tags.json``, the page metadata ``run_filtered.py --statements verified``
  reads.

    python audit_statements.py audit
    python audit_statements.py build
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Dmitry"))

import config  # noqa: E402

PROMPT = """You are checking one page of a company filing (10-K, 10-Q, 8-K or earnings release), given as markdown.

Page:
<<<
{page}
>>>

Return one JSON object, no other text, with exactly these keys:
  "statement": which financial statement this page shows: "balance" (balance sheet / statement of financial
    position or condition), "income" (income statement / statement of operations or earnings; a statement of
    comprehensive income alone is "other"), "cashflow" (statement of cash flows), or "other" (anything else:
    notes, MD&A, segment tables, schedules, selected data, an index).
  "primary": true if it is the document's main consolidated statement of that kind: the one in the financial
    statements section of a 10-K, the condensed consolidated statement of a 10-Q (condensed is normal in a
    10-Q), or the consolidated statement table of an earnings release or 8-K. False for parent-company-only,
    segment, selected or quarterly financial data, pro forma, non-GAAP reconciliation or MD&A summary
    versions, and for "other".
  "complete": true if the whole statement is on this page; false if it starts or ends on another page.
  "periods": list of the period column headings, e.g. ["December 31, 2022", "December 31, 2021"].
"""


def _llm() -> config.LLM:
    config.CACHE = HERE / "outputs" / "cache" / "filtered"
    config.LATENCIES = config.CACHE / "latencies.json"
    return config.LLM("gemini-3.8-flash", max_tokens=1500)


def verify(llm: config.LLM, pages: list[tuple[str, int]]) -> dict[tuple[str, int], dict]:
    """The LLM's verdict on each (filing, page); an unparseable reply is ``{}``."""
    from context import page_text  # noqa: PLC0415
    from judging import clean_reply  # noqa: PLC0415

    pages = list(dict.fromkeys(pages))
    outcomes = llm.batch_checked([PROMPT.format(page=page_text(doc, page)) for doc, page in pages], label="verify")
    out = {}
    for key, o in zip(pages, outcomes, strict=True):
        try:
            out[key] = json.loads(clean_reply(o.text or ""))
        except json.JSONDecodeError:
            out[key] = {}
    return out


def is_statement(verdict: dict, st: str) -> bool:
    return verdict.get("statement") == st and bool(verdict.get("primary"))


def audit() -> int:
    import statements as st  # noqa: PLC0415
    from context import _folders  # noqa: PLC0415

    picks = [(doc, stmt, page) for doc in sorted(_folders()) for stmt, pages in st.tag_filing(doc).items() for page in pages]
    llm = _llm()
    verdicts = verify(llm, [(doc, page) for doc, _, page in picks])
    rows = []
    for doc, stmt, page in picks:
        v = verdicts[(doc, page)]
        rows.append({"doc": doc, "tag": stmt, "page": page, "llm": v, "right": is_statement(v, stmt)})
    config.write_jsonl(HERE / "outputs" / "statement_audit.jsonl", rows)
    book = llm.proxy.ledger
    print(f"{len(rows)} tagged pages over {len({r['doc'] for r in rows})} filings; "
          f"cost ${config.priced(llm.model, book.prompt_tokens, book.completion_tokens) or 0:.2f}")
    for stmt in st.STATEMENTS:
        sub = [r for r in rows if r["tag"] == stmt]
        print(f"{stmt}: {sum(r['right'] for r in sub)}/{len(sub)} right; "
              f"complete on the page {sum(bool(r['llm'].get('complete')) for r in sub if r['right'])}")
    for r in rows:
        if not r["right"]:
            print("DISAGREE", r["doc"], r["tag"], r["page"], json.dumps(r["llm"]))
    llm.close()
    return 0


def build() -> int:
    import statements as st  # noqa: PLC0415
    from context import _folders  # noqa: PLC0415

    llm = _llm()
    docs = sorted(_folders())
    regex = {doc: st.tag_filing(doc) for doc in docs}
    # The regex's main pick per statement (the page with the most line items among its chosen pages).
    main_pick = {(doc, s): max(pages, key=lambda p, doc=doc, s=s: st._score(st.filing_pages(doc)[p], s))
                 for doc in docs for s, pages in regex[doc].items()}
    first = verify(llm, [(doc, p) for (doc, _), p in main_pick.items()])
    tags: dict[str, dict[str, list[int]]] = {}
    changes = []
    retry: list[tuple[str, str]] = []
    for doc in docs:
        tags[doc] = {}
        for s in st.STATEMENTS:
            pick = main_pick.get((doc, s))
            if pick is not None and is_statement(first[(doc, pick)], s):
                tags[doc][s] = list(regex[doc][s])
            else:
                retry.append((doc, s))
    second = verify(llm, [(doc, p) for doc, s in retry for p in st.candidates(doc, s)])
    for doc, s in retry:
        ok = [p for p in st.candidates(doc, s) if is_statement(second[(doc, p)], s)]
        old = list(regex[doc].get(s, ()))
        if ok:
            pick = ok[0]
            tags[doc][s] = list(st.with_neighbours(st.filing_pages(doc), s, pick))
        changes.append({"doc": doc, "statement": s, "regex": old, "verified": tags[doc].get(s, []),
                        "checked": st.candidates(doc, s)})
    payload = {"model": llm.model, "method": "regex pick verified by the LLM; rejects and misses re-searched among statements.candidates",
               "tags": tags, "changes": changes}
    config.write_json(HERE / "outputs" / "statement_tags.json", payload)
    book = llm.proxy.ledger
    print(f"{len(main_pick)} regex picks verified, {len(retry)} re-searched; live cost "
          f"${config.priced(llm.model, book.prompt_tokens, book.completion_tokens) or 0:.2f}")
    for c in changes:
        print(f"  {c['doc']:45s} {c['statement']:9s} regex {c['regex']} -> verified {c['verified']}")
    llm.close()
    return 0


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "audit"
    return {"audit": audit, "build": build}[command]()


if __name__ == "__main__":
    sys.exit(main())
