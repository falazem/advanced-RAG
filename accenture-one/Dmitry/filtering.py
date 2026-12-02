"""Turn the fields a question states into the set of filings to search.

``resolve`` keeps every stated field and matches all of them. When nothing matches it drops one field at a
time, in ``RELAX_ORDER``, until something does. Company goes last. If even the company matches nothing, it
searches every filing and says so.

The brief fixes the order as quarter, then filing date, then year, with company left to the end. It does not
place ``doc_type``. It sits between filing date and year here, because the question parser can mislabel a type
more easily than a year. That is a choice, so the order is an argument and an ablation can change it.

Every result records what was dropped, because relaxation fires on real questions as well as on unanswerable
ones: a question about a year the filing does not cover (the nulls) and a forward-looking question both end up
there.

``LEVEL_FIELDS`` gives the strictness ablation: no filter, company only, company and year, and everything.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from schema import FIELDS, Parsed


RELAX_ORDER = ("fiscal_quarter", "filing_date", "doc_type", "fiscal_year")

#: The fields each strictness level may use. ``none`` is the unfiltered arm.
LEVEL_FIELDS: dict[str, tuple[str, ...]] = {
    "none": (),
    "company": ("company",),
    "company_year": ("company", "fiscal_year"),
    "full": FIELDS,
}


class FilterResult(BaseModel):
    """The filings a question is searched over, and how the filter got there.

    ``used`` are the fields applied to reach ``doc_ids``, ``dropped`` the stated fields that had to be dropped
    (in order), ``unfiltered`` is true when nothing could be applied and every filing was returned, and
    ``steps`` is each attempt as (fields tried, filings matched).
    """

    model_config = ConfigDict(frozen=True)

    doc_ids: tuple[str, ...]
    used: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()
    unfiltered: bool = False
    steps: tuple[tuple[tuple[str, ...], int], ...] = ()

    @property
    def relaxed(self) -> bool:
        """True when a stated field had to be dropped to find any filing."""
        return bool(self.dropped)


def resolve(
    parsed: Parsed,
    table: Mapping[str, Mapping[str, Any]],
    *,
    allowed: Sequence[str] = FIELDS,
    relax_order: Sequence[str] = RELAX_ORDER,
) -> FilterResult:
    """Return the filings to search for a question.

    ``table`` maps ``doc_id`` to its stamped fields. A stated field outside ``allowed`` is ignored, not
    counted as dropped. ``relax_order`` says which stated field to drop first when nothing matches.
    """
    everything = tuple(sorted(table))
    wanted = {k: v for k, v in parsed.stated().items() if k in allowed}
    if not wanted:  # nothing to apply, by design (the ``none`` level) or because the question states nothing
        return FilterResult(doc_ids=everything, unfiltered=True)

    droppable = [name for name in relax_order if name in wanted]
    dropped: list[str] = []
    steps: list[tuple[tuple[str, ...], int]] = []
    while True:
        hits = tuple(sorted(d for d, meta in table.items() if all(meta.get(k) == v for k, v in wanted.items())))
        steps.append((tuple(wanted), len(hits)))
        if hits:
            return FilterResult(doc_ids=hits, used=tuple(wanted), dropped=tuple(dropped), steps=tuple(steps))
        if not droppable:
            break
        dropped.append(droppable.pop(0))
        del wanted[dropped[-1]]
    # Even the last stated field (the company) matched nothing: search every filing, and record that it was
    # dropped too, so this counts as a relaxation.
    return FilterResult(doc_ids=everything, dropped=(*dropped, *wanted), unfiltered=True, steps=tuple(steps))


class FilterStats(BaseModel):
    """How the filter did across a set of questions."""

    questions: int
    gold_filing_survival: float
    median_candidate_filings: float
    mean_candidate_filings: float
    relaxed_rate: float
    unfiltered_rate: float
    dropped_counts: dict[str, int]
    lost_query_ids: list[str]


def summarise(results: Mapping[str, FilterResult], gold: Mapping[str, str]) -> FilterStats:
    """Measure whether the gold filing survives, and how many filings are left.

    A filter that drops the gold filing caps the whole pipeline however good search is, so ``lost_query_ids``
    names those questions. A set of 2 candidates that always holds the gold filing is a good filter, and a
    set of 40 barely helps. A question without a gold filing (a null) is skipped.
    """
    judged = [q for q in results if q in gold]
    if not judged:
        raise ValueError("no query has a gold filing")
    lost = [q for q in judged if gold[q] not in results[q].doc_ids]
    sizes = [len(results[q].doc_ids) for q in judged]
    return FilterStats(
        questions=len(judged),
        gold_filing_survival=round(1 - len(lost) / len(judged), 4),
        median_candidate_filings=float(statistics.median(sizes)),
        mean_candidate_filings=round(statistics.fmean(sizes), 2),
        relaxed_rate=round(sum(results[q].relaxed for q in judged) / len(judged), 4),
        unfiltered_rate=round(sum(results[q].unfiltered for q in judged) / len(judged), 4),
        dropped_counts=dict(Counter(name for q in judged for name in results[q].dropped)),
        lost_query_ids=lost,
    )
