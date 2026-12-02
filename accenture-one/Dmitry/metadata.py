"""Stamp every FinanceBench filing with company, fiscal year, type, quarter, filing date.

The metadata is per filing: 84 filings carry the 150 questions, so one ``doc_id -> FilingMeta`` table is the
single source of truth. A filter resolves to a set of doc ids, and ``stamping.py`` copies the fields onto
every chunk.

Fields come from the filing's name (``3M_2018_10K``, ``COSTCO_2023_8K_dated-2023-08-16``,
``INTEL_2022Q4_EARNINGS``), cross-checked against ``financebench-document-information.jsonl``. Anything the
name does not state stays ``None`` instead of being guessed.

This module is the logic only. ``scripts/build_filings_table.py`` runs it and writes ``data/filings.json``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from schema import normalise_doc_type


_YEAR_Q = re.compile(r"_(\d{4})(?:Q([1-4]))?(?:_|$)")
_DATED = re.compile(r"dated[-_](\d{4}-\d{2}-\d{2})")
_TYPE_WORD = re.compile(r"_(10K|10Q|8K|EARNINGS|annualreport)(?=_|-|$)", re.IGNORECASE)


class FilingMeta(BaseModel):
    """The five fields a question can filter on, plus the sector for reference."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    company: str
    fiscal_year: int
    doc_type: str
    fiscal_quarter: int | None = Field(None, ge=1, le=4)
    filing_date: str | None = None
    sector: str | None = None


class InfoRow(BaseModel):
    """One row of the document-information file."""

    model_config = ConfigDict(extra="ignore")

    doc_name: str
    company: str
    doc_type: str
    doc_period: int
    gics_sector: str | None = None


class NameFields(NamedTuple):
    """What a filing's name states."""

    year: int | None
    quarter: int | None
    doc_type: str | None
    filing_date: str | None


def parse_doc_id(doc_id: str) -> NameFields:
    """Read what a filing's name states: year, quarter, document type, and date."""
    year_quarter, dated, kind = _YEAR_Q.search(doc_id), _DATED.search(doc_id), _TYPE_WORD.search(doc_id)
    return NameFields(
        year=int(year_quarter.group(1)) if year_quarter else None,
        quarter=int(year_quarter.group(2)) if year_quarter and year_quarter.group(2) else None,
        doc_type=normalise_doc_type(kind.group(1)) if kind else None,
        filing_date=dated.group(1) if dated else None,
    )


def load_info(path: Path) -> tuple[dict[str, InfoRow], set[str]]:
    """Return the document-information rows by name, and the names that appear twice with different rows.

    The first row of a repeated name is kept. A conflict matters only if a filing we use is affected, since
    the file covers 361 filings and the questions cite 84.
    """
    rows: dict[str, InfoRow] = {}
    conflicts: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = InfoRow.model_validate_json(line)
        if row.doc_name in rows and rows[row.doc_name] != row:
            conflicts.add(row.doc_name)
        else:
            rows.setdefault(row.doc_name, row)
    return rows, conflicts


def build_table(
    doc_ids: Iterable[str], info: dict[str, InfoRow], conflicts: Collection[str] = frozenset()
) -> tuple[dict[str, FilingMeta], list[str]]:
    """Return ``(table, problems)`` for the given filings.

    A problem is any disagreement between the name and the information file, a name the file does not
    know, or a document type outside the closed list. Problems are reported, not hidden.
    """
    table: dict[str, FilingMeta] = {}
    problems: list[str] = []
    for doc_id in doc_ids:
        row = info.get(doc_id)
        if row is None:
            problems.append(f"{doc_id}: not in the document-information file")
            continue
        if doc_id in conflicts:
            problems.append(f"{doc_id}: two different rows in the document-information file")
            continue
        doc_type = normalise_doc_type(row.doc_type)
        if doc_type is None:
            problems.append(f"{doc_id}: unknown doc_type {row.doc_type!r}")
            continue
        named = parse_doc_id(doc_id)
        if named.year is not None and named.year != row.doc_period:
            problems.append(f"{doc_id}: name says {named.year}, file says doc_period {row.doc_period}")
        if named.doc_type is not None and named.doc_type != doc_type:
            problems.append(f"{doc_id}: name says {named.doc_type}, file says {row.doc_type}")
        try:
            table[doc_id] = FilingMeta(
                doc_id=doc_id, company=row.company, fiscal_year=row.doc_period, doc_type=doc_type,
                fiscal_quarter=named.quarter, filing_date=named.filing_date, sector=row.gics_sector,
            )
        except ValidationError as error:
            problems.append(f"{doc_id}: {error.errors()[0]['msg']}")
    return table, problems
