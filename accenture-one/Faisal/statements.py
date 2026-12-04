"""Statement router: find each filing's primary financial statements and add them when a question needs them.

Retrieval often finds one statement a question needs but not the other: cash from operations but not total
current liabilities, the income statement but not accounts payable. A filing's balance sheet, income statement
and cash flow statement sit on a few predictable pages, so they can be found once, without a model:

* ``tag_filing`` scores every Docling page by how many of a statement's standard line items appear as rows of a
  markdown table (the title alone is useless: it appears in the index, the auditor's report and many notes),
  keeps the best page per statement, and adds the page before or after when the statement's opening or closing
  line is on it (a balance sheet split across a page break);
* ``needed`` reads the question and its rewritten queries and returns the statements they name or imply, from
  generic analyst vocabulary (a quick ratio implies the balance sheet; free cash flow, the cash flow statement);
* ``statement_pages`` returns the pages to add for one question and one filing;
* ``verified_tags`` (router v2) reads the tags an LLM verifier confirmed at ingestion
  (``audit_statements.py build`` -> ``outputs/statement_tags.json``): the regex picks it accepts, and for a pick
  it rejects or a statement the regex missed, the best verified page among the top ``candidates``.

The vocabulary is general financial-analysis terms, not tuned to FinanceBench answers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

STATEMENTS = ("balance", "income", "cashflow")

# Standard line items, matched against the first cell of a markdown table row.
LINE_ITEMS: dict[str, list[str]] = {
    "balance": [
        r"total assets", r"total current assets", r"total current liabilities", r"total liabilities\b",
        r"total liabilities and", r"(stockholders|shareholders|shareowners|share owners)['’]? ?(equity|deficit)",
        r"cash and cash equivalents", r"(accounts|trade|notes) receivable|receivables", r"inventor(y|ies)",
        r"property(, plant)? and equipment", r"goodwill", r"accounts payable", r"retained earnings|accumulated deficit",
        r"long-term debt",
    ],
    "income": [
        r"^(total )?(net )?(revenues?|sales)\b|^net sales", r"cost of (sales|revenues?|goods sold|products)",
        r"gross (profit|margin)", r"operating (income|profit|loss|earnings)|income from operations|(loss|earnings) from operations",
        r"(income|earnings|loss) before (income )?taxes", r"(provision for|benefit from)? ?income tax(es)?( expense| provision| benefit)?",
        r"^net (income|earnings|loss)", r"per (common )?share|^(basic|diluted)\b",
        r"selling, general and administrative|marketing, general", r"research and development", r"interest expense",
    ],
    "cashflow": [
        r"net cash .*operating|cash (provided|generated) (by|from) operat", r"net cash .*investing", r"net cash .*financing",
        r"operating activities", r"investing activities|financing activities",
        r"depreciation", r"(purchases?|acquisitions?|additions?|investments?) (of|to|in) property|capital expenditures",
        r"(stock|share)-based (compensation|plans)", r"dividends paid|payments? of dividends|cash dividends|dividends",
        r"(repurchases?|purchases?) of (common |treasury )?(stock|shares)", r"(end|beginning) of (the )?(period|year)",
        r"deferred income taxes", r"changes in (operating )?assets and liabilities|changes in working capital",
        r"proceeds from",
    ],
}
# A statement's first and last lines: when the best page lacks one, the adjacent page that has it is added.
OPENING = {"balance": r"cash and cash equivalents|total current assets", "income": LINE_ITEMS["income"][0],
           "cashflow": r"^net (income|earnings|loss)|operating activities"}
CLOSING = {"balance": r"total liabilities and|total (stockholders|shareholders)['’]? ?equity",
           "income": r"per (common )?share|diluted", "cashflow": r"end of (the )?(period|year)"}
MIN_SCORE = 5  # distinct line items in table rows (plus the title bonus) for a page to count as the statement
TITLE = {"balance": r"balance sheets?|statements? of financial (position|condition)",
         "income": r"statements? of (consolidated )?(income|operations|earnings|comprehensive income)",
         "cashflow": r"statements? of (consolidated )?cash flows?"}
TITLE_BONUS = 2  # the statement's title on the page (MD&A summary tables have the line items but not the title)

# Question vocabulary: the statements a question names or implies.
NEEDS: dict[str, list[str]] = {
    "balance": [
        r"balance sheet", r"statement of financial position", r"working capital", r"(quick|current|cash) ratio",
        r"current (assets|liabilities)", r"total (assets|liabilities)", r"\binventor(y|ies)\b", r"receivables?",
        r"payables?", r"\bdpo\b|\bdso\b|\bdio\b|days (payable|sales|inventory)|cash conversion cycle", r"turnover",
        r"\broa\b|\broe\b|return on (assets|equity)", r"debt[- ]to|leverage|net debt|total debt", r"(fixed|total) assets",
        r"property, plant|\bpp&e\b", r"book value", r"(shareholders|stockholders)['’]? equity", r"liquidity",
        r"largest liabilit", r"goodwill",
    ],
    "income": [
        r"income statement", r"statement of (operations|income|earnings)|p&l", r"revenues?\b|net sales|top line",
        r"margin", r"cost of (goods|sales|revenue)|\bcogs\b", r"operating (income|profit)", r"\bebit(da)?\b",
        r"net (income|earnings)", r"\beps\b|earnings per share", r"interest (expense|coverage)", r"sg&a|selling, general",
        r"r&d|research and development", r"(effective )?tax rate", r"\broa\b|return on assets", r"turnover|\bdpo\b|\bdio\b|\bdso\b",
        r"cash conversion cycle", r"(growth|cagr)", r"restructuring",
    ],
    "cashflow": [
        r"cash flow statement|statement of cash flows|cash flows?", r"capex|capital expenditure|purchases? of (pp&e|property)",
        r"free cash ?flow|\bfcf\b", r"\bd&a\b|depreciation|amortization", r"operating activities|cash from operations",
        r"dividends? (paid|payout)|payout ratio", r"(share|stock) (repurchases?|buybacks?)|buybacks?", r"\bebitda\b",
        r"capital[- ]intensive", r"cash conversion",
    ],
}


def _rows(markdown: str) -> list[str]:
    """First cells of a page's markdown table rows, lower-cased."""
    out = []
    for line in markdown.splitlines():
        if line.startswith("|") and not set(line) <= set("|-: "):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells and cells[0]:
                out.append(cells[0].lower())
    return out


def score_page(markdown: str, statement: str) -> int:
    rows = _rows(markdown)
    return sum(1 for pat in LINE_ITEMS[statement] if any(re.search(pat, r) for r in rows))


def _has(markdown: str, pattern: str) -> bool:
    return any(re.search(pattern, r) for r in _rows(markdown))


def _score(markdown: str, statement: str) -> int:
    items = score_page(markdown, statement)
    return items + (TITLE_BONUS if items >= 3 and re.search(TITLE[statement], markdown, re.I) else 0)


@lru_cache(maxsize=256)
def tag_filing(doc_id: str) -> dict[str, tuple[int, ...]]:
    """Pages (0-based) of each primary statement in one filing; a statement not found is left out.

    Each statement's candidates are the pages within one point of its best score. The primary statements sit
    together, so among candidates the page nearest the other statements' best pages wins (this separates the
    income statement from the MD&A summary table with the same line items).
    """
    pages = filing_pages(doc_id)
    scores = {st: {page: _score(md, st) for page, md in pages.items()} for st in STATEMENTS}
    candidates: dict[str, list[int]] = {}
    for st in STATEMENTS:
        top = max(scores[st].values(), default=0)
        if top >= MIN_SCORE:
            candidates[st] = sorted(p for p, sc in scores[st].items() if sc >= top - 1)
    best = {st: max(c, key=lambda p, st=st: (scores[st][p], -p)) for st, c in candidates.items()}
    out: dict[str, tuple[int, ...]] = {}
    for st, cands in candidates.items():
        others = [best[o] for o in best if o != st]
        pick = min(cands, key=lambda p: (min((abs(p - o) for o in others), default=0), -scores[st][p], p)) if others else best[st]
        out[st] = with_neighbours(pages, st, pick)
    return out


def with_neighbours(pages: dict[int, str], st: str, pick: int) -> tuple[int, ...]:
    """The picked page, plus the page before or after when it holds the statement's opening or closing line."""
    chosen = [pick]
    if not _rows(pages[pick]):  # parsed as text, not a table: the opening / closing checks read table rows
        return (pick,)
    if not _has(pages[pick], OPENING[st]) and pick - 1 in pages and _has(pages[pick - 1], OPENING[st]):
        chosen.insert(0, pick - 1)
    if not _has(pages[pick], CLOSING[st]) and pick + 1 in pages and _has(pages[pick + 1], CLOSING[st]):
        chosen.append(pick + 1)
    return tuple(chosen)


@lru_cache(maxsize=256)
def filing_pages(doc_id: str) -> dict[int, str]:
    """Every page of a filing (0-based) as markdown."""
    from context import _folders  # noqa: PLC0415 - the corpus folders

    return {int(p.stem[1:]): p.read_text(encoding="utf-8") for p in sorted((_folders()[doc_id] / "pages").glob("p*.md"))}


def text_score(markdown: str, statement: str) -> int:
    """Line items found anywhere in the page text, tables or not (Docling sometimes parses a statement as text)."""
    text = markdown.lower()
    return sum(1 for pat in LINE_ITEMS[statement] if re.search(pat.lstrip("^"), text, re.MULTILINE))


def candidates(doc_id: str, st: str, n: int = 8, floor: int = 2) -> list[int]:
    """Pages a verifier checks for statement ``st``, best first.

    The ``n`` best by table rows (``_score``, the regex tagger's measure), then the ``n`` best by line items
    anywhere in the text (``text_score``), which finds a statement Docling did not parse as a table.
    """
    pages = filing_pages(doc_id)
    by_table = [p for p in sorted(pages, key=lambda p: (-_score(pages[p], st), p))[:n] if _score(pages[p], st) >= floor]
    by_text = [p for p in sorted(pages, key=lambda p: (-text_score(pages[p], st), p))[:n] if text_score(pages[p], st) >= 2 * floor]
    return list(dict.fromkeys(by_table + by_text))


VERIFIED = Path(__file__).resolve().parent / "outputs" / "statement_tags.json"


@lru_cache(maxsize=1)
def verified_tags() -> dict[str, dict[str, tuple[int, ...]]]:
    """Statement pages confirmed by the LLM verifier (``audit_statements.py build``), by filing."""
    raw = json.loads(VERIFIED.read_text())["tags"]
    return {doc: {st: tuple(pages) for st, pages in tags.items()} for doc, tags in raw.items()}


def needed(texts: Iterable[str]) -> set[str]:
    """Statements a question (and its rewritten queries) names or implies."""
    blob = " ".join(texts).lower()
    return {st for st, pats in NEEDS.items() if any(re.search(p, blob) for p in pats)}


def statement_pages(doc_id: str, texts: Iterable[str], *, verified: bool = False, want: set[str] | None = None) -> list[int]:
    """Pages to add for one question in one filing, balance sheet first, without duplicates.

    ``verified`` reads the LLM-verified tags instead of tagging with the regex; ``want`` overrides the
    vocabulary's choice of statements (the LLM need detector, or a union).
    """
    tags = verified_tags().get(doc_id, {}) if verified else tag_filing(doc_id)
    want = needed(texts) if want is None else want
    return list(dict.fromkeys(p for st in STATEMENTS if st in want for p in tags.get(st, ())))
