"""The data models: what a question states, the golden questions, and the validation around them.

``Parsed`` is what the question parser returns and what the filter reads. Building one checks every
field, whoever built it: a year outside the corpus range, a quarter of 7, or a document type outside the
closed list raises, instead of becoming a filter that silently matches nothing.

A model's reply is messier than a constructor call. ``parse_reply`` validates it one field at a time, so a
bad quarter nulls the quarter and keeps a good company, and it returns a ``Rejection`` for each field it
dropped, saying why. A wrong hard filter removes the right filing, so a rejected field is better empty.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator


FIELDS = ("company", "fiscal_year", "doc_type", "fiscal_quarter", "filing_date")
DOC_TYPES = ("10-K", "10-Q", "8-K", "EARNINGS", "ANNUAL_REPORT")
YEAR_RANGE = (2010, 2026)

_DOC_TYPE_FORMS = {
    "10K": "10-K", "10Q": "10-Q", "8K": "8-K", "EARNINGS": "EARNINGS",
    "ANNUALREPORT": "ANNUAL_REPORT", "10KANNUALREPORT": "ANNUAL_REPORT",
}
_BLANK = ("", "null", "none", "n/a")

#: A reported ratio, rounded to four places when the model is built.
Rate = Annotated[float, AfterValidator(lambda value: round(value, 4))]


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in _BLANK)


def normalise_year(raw: object) -> int | None:
    """Return a four-digit year in range, or ``None``. ``22``, ``'22``, ``FY22`` become 2022."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    try:
        year = int(re.sub(r"^(?:fy|fiscal(?:\s+year)?)?\s*'?", "", str(raw).strip(), flags=re.IGNORECASE))
    except ValueError:
        return None
    if year < 100:
        year += 2000
    return year if YEAR_RANGE[0] <= year <= YEAR_RANGE[1] else None


def normalise_doc_type(raw: object) -> str | None:
    """Return the closed-list name for a document type (``10k``, ``10-Q``, ``Earnings``), or ``None``."""
    return _DOC_TYPE_FORMS.get(re.sub(r"[\s_\-]", "", str(raw)).upper())


class Parsed(BaseModel):
    """What one question states. ``None`` means the question does not say."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    company: str | None = None
    fiscal_year: int | None = None
    doc_type: str | None = None
    fiscal_quarter: int | None = None
    filing_date: str | None = None

    @field_validator("company")
    @classmethod
    def _company_in_list(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Match the closed company list case-insensitively, when a list is supplied."""
        companies = (info.context or {}).get("companies")
        if value is None or companies is None:
            return value
        wanted = {c.lower(): c for c in companies}
        if value.strip().lower() not in wanted:
            raise ValueError("not in the company list")
        return wanted[value.strip().lower()]

    @field_validator("fiscal_year", mode="before")
    @classmethod
    def _year(cls, value: Any) -> Any:
        if value is None:
            return None
        year = normalise_year(value)
        if year is None:
            raise ValueError(f"not a year between {YEAR_RANGE[0]} and {YEAR_RANGE[1]}")
        return year

    @field_validator("doc_type", mode="before")
    @classmethod
    def _doc_type(cls, value: Any) -> Any:
        if value is None:
            return None
        doc_type = normalise_doc_type(value)
        if doc_type is None:
            raise ValueError(f"not one of {', '.join(DOC_TYPES)}")
        return doc_type

    @field_validator("fiscal_quarter", mode="before")
    @classmethod
    def _quarter(cls, value: Any) -> Any:
        if value is None:
            return None
        match = None if isinstance(value, bool) else re.fullmatch(r"Q?([1-4])", str(value).strip(), re.IGNORECASE)
        if not match:
            raise ValueError("not a quarter from 1 to 4")
        return int(match.group(1))

    @field_validator("filing_date")
    @classmethod
    def _date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            date.fromisoformat(value.strip())
        except ValueError:
            raise ValueError("not a YYYY-MM-DD date") from None
        return value.strip()

    # Defined last on purpose: pydantic runs "before" validators in reverse order of definition, so
    # this turns "", "null" and "n/a" into None before the others see them.
    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if _blank(value) else value

    def stated(self) -> dict[str, Any]:
        """Return only the fields that are set."""
        return {name: getattr(self, name) for name in FIELDS if getattr(self, name) is not None}


class Rejection(BaseModel):
    """A field the model reported that failed validation, and why."""

    model_config = ConfigDict(frozen=True)

    field: str
    value: Any
    reason: str

    def __str__(self) -> str:
        return f"{self.field}={self.value!r}: {self.reason}"


def parse_reply(raw: Mapping[str, object], companies: Iterable[str] | None = None) -> tuple[Parsed, list[Rejection]]:
    """Validate a model's reply one field at a time.

    A field that fails is left empty and reported, and the others are kept. Unknown keys are ignored. With
    ``companies`` given, the company must be on that closed list.
    """
    context = {"companies": list(companies)} if companies is not None else None
    kept: dict[str, object] = {}
    rejected: list[Rejection] = []
    for name in FIELDS:
        value = raw.get(name)
        if _blank(value):
            continue
        try:
            kept[name] = getattr(Parsed.model_validate({name: value}, context=context), name)
        except ValidationError as error:
            rejected.append(Rejection(field=name, value=value, reason=str(error.errors()[0]["msg"]).removeprefix("Value error, ")))
    return Parsed.model_validate(kept), rejected


class GoldenQuestion(BaseModel):
    """One row of the team's golden set: a FinanceBench question, or a null question with no answer."""

    model_config = ConfigDict(extra="ignore")

    query_id: str
    question: str
    golden_answer: str = ""
    company: str
    doc_name: str | None = None  # a null question has no filing
    question_type: str | None = None
    is_answerable: bool
    null_type: str | None = None

    @property
    def gold_doc(self) -> str | None:
        """The filing that holds the answer. A null question has none."""
        return self.doc_name if self.is_answerable else None
