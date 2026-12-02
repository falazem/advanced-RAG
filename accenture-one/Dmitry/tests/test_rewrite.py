from helpers import StubLLM
from prompts import COMPUTE_TEMPLATE
from rewrite import SYSTEM, read_query, rewrite_batch


def test_a_good_reply_becomes_the_query():
    assert read_query('```json\n{"query": " Verizon 2021 pension expected benefit payments "}\n```', "q") == ("Verizon 2021 pension expected benefit payments", False)


def test_a_bad_reply_falls_back_to_the_question():
    assert read_query("sorry", "the question") == ("the question", True)
    assert read_query('{"query": "  "}', "the question") == ("the question", True)
    assert read_query('{"query": 7}', "the question") == ("the question", True)


def test_rewrite_batch_sends_the_questions_and_returns_cost():
    llm = StubLLM({"capex": {"query": "3M 2018 cash flow statement purchases of property, plant and equipment"}})
    a, b = rewrite_batch(["What was 3M capex?", "What is the margin?"], llm)
    system, prompts = llm.calls[0]
    assert system == SYSTEM and prompts == ["What was 3M capex?", "What is the margin?"]
    assert (a.query, a.fell_back, a.prompt_tokens, a.latency_s) == ("3M 2018 cash flow statement purchases of property, plant and equipment", False, 100, 1.5)
    assert b.fell_back and b.query == "What is the margin?"


def test_the_compute_prompt_keeps_the_baseline_placeholders_and_citation_rule():
    assert "{query}" in COMPUTE_TEMPLATE and "{sources}" in COMPUTE_TEMPLATE
    assert "Not stated in the provided sources." in COMPUTE_TEMPLATE and "[1] or [2][4]" in COMPUTE_TEMPLATE
