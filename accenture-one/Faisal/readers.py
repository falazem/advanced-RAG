"""Reader prompts and answer parsing shared by the oracle (Phase B) and the pipeline runs (Phase C on).

``REASON_TEMPLATE`` is the Phase B winner's prompt: calculation allowed, a short "Working:" section, then a
final "Answer:" with the baseline's citation rules and exact abstention sentence. The judge and the
abstention check read only ``final_answer(...)``, because the library's abstention markers ("does not
specify", ...) would misfire on the working section.

It was changed once after a 6-question smoke run (the judgement-term rule), so those six count as seen.
"""

from __future__ import annotations

import re

REASON_TEMPLATE = """Answer the question using only the sources below.

Question: {query}

Sources:
{sources}

Rules:
- Use only figures and facts stated in the sources. Add nothing from outside them.
- You may combine figures from the sources when the question needs it: compute ratios, margins, growth
  rates, averages, sums, differences or unit conversions. A figure computed from stated inputs counts as
  supported by the sources it came from.
- First work it out under the heading "Working:". Name each input figure, the source number it comes from,
  and show the arithmetic. Keep it short.
- Then write "Answer:" followed by one to three sentences. Each sentence must make sense without the
  question, so name what it is about. When the question asks for yes or no, begin with Yes or No. End every
  sentence with the numbers of the sources that support it, like [1] or [2][4], before the full stop.
- For a judgement question (for example, whether a margin is improving, whether a business is
  capital-intensive, or which item is largest), give a conclusion and the figures that support it. Apply the
  usual meaning an equity analyst gives such a term; do not decline because the sources do not define it.
- Only if a figure or fact the answer needs is missing from the sources, write exactly:
Answer: Not stated in the provided sources.
"""

# Phase F: standard analyst definitions, for the formula and input errors the working showed (EBITDA with content
# amortization added, operating margin used for gross margin, a pooled ratio for "a 3-year average of X%", an
# early rounding). General definitions, not FinanceBench's answers; a definition in the question wins.
DEFINITIONS = """- Unless the question defines a term itself (its definition then wins), use these standard definitions:
  * Gross margin = (revenue - cost of revenue or cost of sales) / revenue. It is not the operating margin.
  * Operating margin = operating income / revenue. "Unadjusted" or "GAAP" means the reported figure, not an
    adjusted or non-GAAP one.
  * EBITDA = operating income + depreciation and amortization. Use the line named depreciation and
    amortization (of property, equipment and intangibles); do not add amortization of content, film or
    programming assets, of debt costs, or of lease right-of-use assets unless the question asks for it.
  * Capital expenditure = purchases of (or additions to) property, plant and equipment, from the cash flow
    statement. Free cash flow = cash from operations - capital expenditure. Free cash flow conversion = free
    cash flow / net income.
  * Working capital = total current assets - total current liabilities. Current ratio = total current assets
    / total current liabilities. Quick ratio = (cash and equivalents + short-term investments + receivables)
    / total current liabilities.
  * The average of a balance-sheet item for a year = (balance at the start + balance at the end) / 2.
  * Inventory turnover = cost of sales / average inventory. Days inventory outstanding = 365 x average
    inventory / cost of sales. Days sales outstanding = 365 x average receivables / revenue. Days payable
    outstanding = 365 x average accounts payable / cost of sales. Cash conversion cycle = DIO + DSO - DPO.
  * Return on assets = net income / average total assets. Interest coverage = operating income (EBIT) /
    interest expense. Effective tax rate = income tax expense / income before income taxes.
  * Compound annual growth rate = (ending value / starting value) ^ (1 / number of years) - 1.
  * An N-year average of a ratio or percentage = the mean of the N yearly values, each computed first.
  * "Improving" or "declining" compares the latest period with the one before it.
- Keep full precision in the working and round only the final figure, to the precision the question asks
  (0.448% to one decimal is 0.4%).
"""

# Step 3: each definition with the question terms that call for it. ``definitions_for`` gives a question only the
# definitions it names (plus the precedence and rounding rules), instead of the whole sheet.
_DEF_LINES = DEFINITIONS.splitlines(keepends=True)
_HEAD, _ROUNDING = _DEF_LINES[0], "".join(_DEF_LINES[-2:])
_ITEMS: list[str] = []
for _line in _DEF_LINES[1:-2]:
    if _line.lstrip().startswith("*"):
        _ITEMS.append(_line)
    else:
        _ITEMS[-1] += _line
assert _HEAD + "".join(_ITEMS) + _ROUNDING == DEFINITIONS and len(_ITEMS) == 11
DEFINITION_TRIGGERS: list[str] = [
    r"gross (margin|profit)",
    r"operating (margin|income|profit)|unadjusted|\bgaap\b",
    r"\bebitda\b",
    r"capex|capital expenditure|free cash ?flow|\bfcf\b|cash ?flow conversion",
    r"working capital|current ratio|quick ratio|liquidity",
    r"\baverage\b",
    r"turnover|\bdpo\b|\bdso\b|\bdio\b|days (payable|sales|inventory)|cash conversion cycle",
    r"\broa\b|return on assets|interest coverage|tax rate",
    r"\bcagr\b|compound annual",
    r"\baverage\b",
    r"improv|declin",
]


def definitions_for(question: str) -> str:
    """The definitions sheet cut to the terms the question names; empty when it names none."""
    q = question.lower()
    items = [item for item, trigger in zip(_ITEMS, DEFINITION_TRIGGERS, strict=True) if re.search(trigger, q)]
    return _HEAD + "".join(items) + _ROUNDING if items else ""


def reason_template_for(question: str) -> str:
    """The reasoning prompt with the definitions the question names, or the plain reasoning prompt."""
    defs = definitions_for(question)
    return REASON_TEMPLATE.replace(_DEFS_ANCHOR, defs + _DEFS_ANCHOR) if defs else REASON_TEMPLATE


_DEFS_ANCHOR = "- Only if a figure or fact the answer needs is missing"

REASON_DEFS_TEMPLATE = REASON_TEMPLATE.replace(
    "- Only if a figure or fact the answer needs is missing", DEFINITIONS + "- Only if a figure or fact the answer needs is missing")
assert REASON_DEFS_TEMPLATE != REASON_TEMPLATE

_ANSWER_RE = re.compile(r"(?im)^\s*\**answer\**\s*:\s*")
NOT_STATED = "not stated in the provided sources"


def final_answer(prompt: str, text: str) -> str:
    """The part of a reply the judge and the abstention check read: after the last ``Answer:`` for the reasoning prompt."""
    if prompt == "inline":
        return text.strip()
    marks = list(_ANSWER_RE.finditer(text))
    return text[marks[-1].end():].strip() if marks else text.strip()


def is_abstention(final: str) -> bool:
    """The exact abstention sentence, or a short reply that is essentially that sentence."""
    folded = re.sub(r"\s+", " ", final.casefold()).strip().rstrip(".")
    return folded == NOT_STATED or (NOT_STATED in folded and len(folded) < 80)
