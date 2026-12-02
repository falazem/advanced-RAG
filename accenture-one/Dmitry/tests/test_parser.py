from helpers import StubLLM
from parser import build_system, grade, parse_batch, read_reply
from schema import Parsed


def test_prompt_carries_the_closed_lists_and_the_latest_year_rule():
    prompt = build_system(["Block", "3M"])
    assert "3M; Block" in prompt and "10-K" in prompt and "ANNUAL_REPORT" in prompt
    assert "LATEST" in prompt and "null" in prompt


def test_read_reply_survives_prose_fences_and_garbage():
    fenced = 'Sure:\n```json\n{"company": "3M", "fiscal_year": 2018}\n```'
    assert read_reply(fenced, ["3M"])[0] == Parsed(company="3M", fiscal_year=2018)
    parsed, rejected = read_reply("I cannot say", ["3M"])
    assert parsed == Parsed() and rejected[0].field == "reply"


def test_a_model_that_invents_a_company_gets_no_company_filter():
    parsed, rejected = read_reply('{"company": "Initech", "fiscal_year": 2018}', ["3M"])
    assert parsed == Parsed(fiscal_year=2018) and rejected[0].reason == "not in the company list"


def test_parse_batch_sends_the_questions_and_the_company_list_and_returns_cost():
    llm = StubLLM({"capex": {"company": "3M", "fiscal_year": "FY18"}, "margin": "not json"})
    a, b = parse_batch(["What was 3M's FY18 capex?", "What is the margin?"], llm, ["Block", "3M"])
    system, prompts = llm.calls[0]
    assert prompts == ["What was 3M's FY18 capex?", "What is the margin?"] and "3M; Block" in system
    assert a.parsed == Parsed(company="3M", fiscal_year=2018) and (a.prompt_tokens, a.completion_tokens, a.latency_s, a.cached) == (100, 20, 1.5, False)
    assert b.parsed == Parsed() and b.rejected[0].field == "reply"


def test_grade_counts_right_wrong_and_empty_per_field():
    gold = {"a": {"company": "3M", "fiscal_year": 2018}, "b": {"company": "3M", "fiscal_year": 2018}}
    accuracy = grade({"a": Parsed(company="3M", fiscal_year=2018), "b": Parsed(company="Block")}, gold)
    assert accuracy["company"].model_dump() == {"right": 1, "wrong": 1, "empty": 0}
    assert accuracy["fiscal_year"].model_dump() == {"right": 1, "wrong": 0, "empty": 1}
    assert accuracy["doc_type"].empty == 2
