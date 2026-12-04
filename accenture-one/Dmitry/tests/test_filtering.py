from filtering import LEVEL_FIELDS, resolve, summarise
from helpers import TABLE
from schema import Parsed


def test_exact_match():
    r = resolve(Parsed(company="3M", fiscal_year=2018), TABLE)
    assert r.doc_ids == ("3M_2018_10K",) and not r.relaxed and r.used == ("company", "fiscal_year")


def test_quarter_is_dropped_before_year():
    r = resolve(Parsed(company="3M", fiscal_year=2018, fiscal_quarter=2), TABLE)
    assert r.doc_ids == ("3M_2018_10K",) and r.dropped == ("fiscal_quarter",)


def test_year_dropped_last_company_kept():
    r = resolve(Parsed(company="3M", fiscal_year=2012), TABLE)  # a null: no such year
    assert r.dropped == ("fiscal_year",) and len(r.doc_ids) == 3 and r.relaxed and not r.unfiltered


def test_unknown_company_gives_up_and_counts_as_relaxed():
    r = resolve(Parsed(company="Ghost"), TABLE)
    assert r.unfiltered and r.relaxed and len(r.doc_ids) == len(TABLE) and r.dropped == ("company",)


def test_nothing_stated_is_unfiltered_but_not_relaxed():
    r = resolve(Parsed(), TABLE)
    assert r.unfiltered and not r.relaxed


def test_none_level_ignores_stated_fields():
    r = resolve(Parsed(company="3M"), TABLE, allowed=LEVEL_FIELDS["none"])
    assert len(r.doc_ids) == len(TABLE) and not r.relaxed


def test_company_level_ignores_year():
    r = resolve(Parsed(company="3M", fiscal_year=2012), TABLE, allowed=LEVEL_FIELDS["company"])
    assert len(r.doc_ids) == 3 and not r.relaxed


def test_steps_record_every_attempt():
    table = {"A_2018_10K": {"company": "A", "fiscal_year": 2018}}
    assert resolve(Parsed(company="A", fiscal_year=2012), table).steps == ((("company", "fiscal_year"), 0), (("company",), 1))


def test_a_result_is_immutable_data():
    r = resolve(Parsed(company="3M"), TABLE)
    assert resolve(Parsed(company="3M"), TABLE) == r and r.model_dump()["doc_ids"] == r.doc_ids


def test_summarise_survival_and_lost():
    parsed = {"a": Parsed(company="3M", fiscal_year=2018), "b": Parsed(company="3M", fiscal_year=2017), "n": Parsed()}
    gold = {"a": "3M_2018_10K", "b": "3M_2018_10K"}  # b was parsed with the wrong year; n is a null
    stats = summarise({q: resolve(p, TABLE) for q, p in parsed.items()}, gold)
    assert stats.questions == 2 and stats.gold_filing_survival == 0.5 and stats.lost_query_ids == ["b"]


def test_levels_loosen_monotonically():
    parsed, gold = Parsed(company="3M", fiscal_year=2017), {"a": "3M_2018_10K"}
    survival = {level: summarise({"a": resolve(parsed, TABLE, allowed=allowed)}, gold) for level, allowed in LEVEL_FIELDS.items()}
    assert survival["company_year"].gold_filing_survival == 0.0 and survival["company"].gold_filing_survival == 1.0
    assert survival["none"].median_candidate_filings >= survival["company"].median_candidate_filings
