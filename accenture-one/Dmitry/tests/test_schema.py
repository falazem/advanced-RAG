import pytest
from pydantic import ValidationError

from schema import GoldenQuestion, Parsed, Rejection, normalise_doc_type, normalise_year, parse_reply


def test_parsed_validates_whoever_builds_it():
    for bad in ({"fiscal_year": 1999}, {"fiscal_quarter": 7}, {"doc_type": "proxy"}, {"filing_date": "2023-13-45"}):
        with pytest.raises(ValidationError):
            Parsed(**bad)
    assert Parsed(fiscal_year="FY22", doc_type="10q", fiscal_quarter="Q2").stated() == {
        "fiscal_year": 2022, "doc_type": "10-Q", "fiscal_quarter": 2}
    assert Parsed(company="", fiscal_year="null") == Parsed()


def test_one_bad_field_keeps_the_good_ones_and_says_why():
    parsed, rejected = parse_reply({"company": "3m", "fiscal_year": 2018, "fiscal_quarter": 7, "doc_type": "proxy", "extra": "ignored"}, ["3M"])
    assert (parsed.company, parsed.fiscal_year, parsed.fiscal_quarter, parsed.doc_type) == ("3M", 2018, None, None)
    assert {r.field for r in rejected} == {"fiscal_quarter", "doc_type"}
    assert all(r.reason and "Value error" not in r.reason for r in rejected)


def test_unknown_company_is_rejected_with_a_reason():
    parsed, rejected = parse_reply({"company": "Initech"}, ["3M"])
    assert parsed == Parsed() and rejected[0].reason == "not in the company list"
    assert str(rejected[0]) == "company='Initech': not in the company list"


def test_no_company_list_skips_the_company_check():
    assert parse_reply({"company": "Anything"})[0].company == "Anything"


def test_bool_is_not_a_year_or_quarter():
    assert parse_reply({"fiscal_year": True, "fiscal_quarter": True})[0] == Parsed()


def test_normalisers():
    assert [normalise_year(v) for v in ("FY22", "'22", 2018.0, "fiscal year 2019", "1999", "x")] == [2022, 2022, 2018, 2019, None, None]
    assert [normalise_doc_type(v) for v in ("10k", "10-Q", "Earnings", "10k_annualreport", "proxy")] == ["10-K", "10-Q", "EARNINGS", "ANNUAL_REPORT", None]


def test_parsed_is_frozen():
    with pytest.raises(ValidationError):
        Parsed(company="3M").company = "x"


def test_golden_question_gold_doc_is_none_for_a_null():
    answerable = GoldenQuestion(query_id="a", question="q", company="3M", doc_name="3M_2018_10K", is_answerable=True)
    null = GoldenQuestion(query_id="n", question="q", company="3M", doc_name="3M_2018_10K", is_answerable=False, null_type="wrong_fiscal_year", extra="ignored")
    assert answerable.gold_doc == "3M_2018_10K" and null.gold_doc is None


def test_rejection_is_a_model():
    assert Rejection(field="f", value=1, reason="r").model_dump() == {"field": "f", "value": 1, "reason": "r"}
