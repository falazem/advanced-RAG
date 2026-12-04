from metadata import InfoRow, build_table, parse_doc_id


def info(**row):
    return {row["doc_name"]: InfoRow(**row)}


def test_parse_plain_annual():
    named = parse_doc_id("3M_2018_10K")
    assert (named.year, named.quarter, named.doc_type, named.filing_date) == (2018, None, "10-K", None)


def test_parse_quarter_and_earnings():
    named = parse_doc_id("INTEL_2022Q4_EARNINGS")
    assert (named.year, named.quarter, named.doc_type) == (2022, 4, "EARNINGS")


def test_parse_dated_8k_variants():
    assert parse_doc_id("COSTCO_2023_8K_dated-2023-08-16").filing_date == "2023-08-16"
    assert parse_doc_id("FOOTLOCKER_2022_8K_dated_2022-08-19").filing_date == "2022-08-19"


def test_company_with_underscore_and_digits():
    assert parse_doc_id("JOHNSON_JOHNSON_2023Q2_EARNINGS").quarter == 2
    assert parse_doc_id("PG_E_2023_EARNINGS_dated-2023-05-04").year == 2023


def test_build_table_reports_disagreement_instead_of_hiding_it():
    table, problems = build_table(["X_2020_10K", "Y_2020_10K"], info(doc_name="X_2020_10K", company="X", doc_type="10k", doc_period=2019))
    assert "X_2020_10K" in table and len(problems) == 2  # the year disagrees, and Y is unknown


def test_unknown_doc_type_is_a_problem():
    table, problems = build_table(["X_2020_10K"], info(doc_name="X_2020_10K", company="X", doc_type="proxy", doc_period=2020))
    assert not table and "unknown doc_type" in problems[0]


def test_a_conflicting_row_is_a_problem_only_for_a_filing_we_use():
    rows = info(doc_name="X_2020_10K", company="X", doc_type="10k", doc_period=2020)
    assert build_table(["X_2020_10K"], rows, conflicts={"X_2020_10K"})[1] == ["X_2020_10K: two different rows in the document-information file"]
    assert build_table(["X_2020_10K"], rows, conflicts={"OTHER"})[1] == []


def test_the_filings_table_on_disk_holds_the_84_stamped_filings():
    import config

    stamped = config.load_filings()
    assert len(stamped) == 84 and all({"doc_id", "company", "fiscal_year", "doc_type"} <= set(m) for m in stamped.values())
