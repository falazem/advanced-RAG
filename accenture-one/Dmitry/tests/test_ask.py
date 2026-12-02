from pathlib import Path

import pytest

import ask
from helpers import StubLLM

REPLIES = {
    "FY2018": {"company": "3M", "fiscal_year": 2018},
    "FY2012": {"company": "3M", "fiscal_year": 2012},
    "Q2 2023": {"company": "Johnson & Johnson", "fiscal_year": 2023, "fiscal_quarter": 2},
    "Initech": {"company": "Initech", "fiscal_quarter": 7},
}


def run(capsys, *argv, llm=None):
    code = ask.main(list(argv), llm=llm or StubLLM(REPLIES))
    return code, capsys.readouterr().out


def test_once_shows_every_step(capsys):
    code, out = run(capsys, "--once", "What was 3M's FY2018 capital expenditure?")
    assert code == 0
    assert "[1] Parse the question" in out and "[2] Filter" in out and "[3] Same question at every strictness level" in out
    assert "stub-parser" in out and "raw reply" in out and "company=3M" in out and "fiscal_year=2018" in out
    assert "3M_2018_10K" in out and "-> 1 filing" in out


def test_year_with_no_filing_shows_relaxation(capsys):
    _, out = run(capsys, "--once", "What was 3M's FY2012 capital expenditure?")
    assert "no filing" in out and "dropping fiscal_year" in out and "[relaxed]" in out


def test_a_golden_question_marks_the_gold_filing_and_whether_it_survived(capsys):
    _, out = run(capsys, "--once", "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the question by relying on the details shown in the cash flow statement.")
    assert "gold filing 3M_2018_10K" in out and "<- gold" in out


def test_a_null_question_says_there_is_no_gold_filing(capsys):
    null = next(g for g in ask.config.load_golden() if not g.is_answerable)
    _, out = run(capsys, "--once", null.question)
    assert f"null question {null.query_id}" in out and "no gold filing" in out


def test_nothing_stated_is_explained(capsys):
    _, out = run(capsys, "--once", "What is the operating margin?")
    assert "nothing stated" in out


def test_validation_rejections_are_shown_with_the_reason(capsys):
    _, out = run(capsys, "--once", "Tell me about Initech")
    assert "rejected by validation" in out and "not in the company list" in out and "not a quarter from 1 to 4" in out


def test_a_failed_parse_stops_the_question_instead_of_searching_unfiltered(capsys):
    code, out = run(capsys, "--once", "What was 3M's FY2018 capital expenditure?", llm=StubLLM(fail=True))
    assert code == 1
    assert "the parser model failed: TimeoutError" in out and "nothing was filtered or searched" in out and "[2] Filter" not in out


def test_commands(capsys):
    session = ask.Session(ask.config.load_filings(), {g.query_id: g for g in ask.config.load_golden()}, StubLLM(REPLIES))
    assert ask.command(session, ":filings 3M") is True and "3M_2018_10K" in capsys.readouterr().out
    assert ask.command(session, ":level company") is True and session.level == "company"
    assert ask.command(session, ":k 3") is True and session.k == 3
    assert ask.command(session, ":compare on") is True and session.compare
    assert ask.command(session, ":find FY2018") is True and "match" in capsys.readouterr().out
    assert ask.command(session, ":nonsense") is True and "unknown command" in capsys.readouterr().out
    assert ask.command(session, ":quit") is False


INDEX = Path(__file__).resolve().parents[2] / "financebench-index" / "plain" / "manifest.json"


@pytest.mark.skipif(not INDEX.exists(), reason="the team's committed index is not present")
def test_question_retrieves_from_the_filtered_filing_and_compare_shows_what_was_removed(capsys):
    """One run on the real index (about 20 s to load): filtered chunks come only from the chosen filing."""
    _, out = run(capsys, "--once", "What was Johnson & Johnson's revenue in Q2 2023?", "--index", "plain", "--k", "5", "--compare")
    filtered, unfiltered = out.split("[4] Retrieve")[1].split("the same question with no filter")
    assert "1 filing searched" in filtered
    chunk_lines = [line for line in filtered.splitlines() if "::" in line]
    assert len(chunk_lines) == 5 and all("JOHNSON_JOHNSON_2023Q2_EARNINGS" in line for line in chunk_lines)
    assert any("::" in line and "JOHNSON_JOHNSON_2023Q2_EARNINGS" not in line for line in unfiltered.splitlines())
