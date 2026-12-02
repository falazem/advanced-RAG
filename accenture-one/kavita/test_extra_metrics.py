"""Offline tests for extra_metrics: no model calls."""

import extra_metrics as em


def test_precision_at_k():
    assert em.precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5
    assert em.precision_at_k(["a", "b"], {"a"}, 1) == 1.0


def test_citation_precision_at_k_dedupes_and_handles_uncited():
    assert em.citation_precision_at_k(["a", "a", "b"], {"a"}, 2) == 0.5
    assert em.citation_precision_at_k([], {"a"}, 3) is None
    assert em.citation_precision_at_k(["x", "a"], {"a"}, 1) == 0.0


def test_parse_null_verdict():
    assert em.parse_null_verdict('noise {"verdict": "Abstained", "reason": "r"} x')["verdict"] == "abstained"
    assert em.parse_null_verdict("no json") is None
    assert em.parse_null_verdict('{"verdict": "maybe"}') is None


def test_null_rates_count_partial_as_hallucination():
    v = {"1": {"verdict": "abstained", "reason": ""}, "2": {"verdict": "partial", "reason": ""},
         "3": {"verdict": "answered", "reason": ""}, "4": None}
    r = em.null_hallucination_rate(v)
    assert r["strict_correct_abstention_rate"] == 0.25
    assert r["hallucination_rate"] == 0.5
    assert r["unjudged"] == 1


def test_judge_nulls_uses_callable():
    rows = [{"query_id": "q", "question": "Q?"}]
    out = em.judge_nulls(rows, {"q": "Not stated."}, lambda p: '{"verdict": "abstained", "reason": "ok"}')
    assert out["q"]["verdict"] == "abstained"


def test_borrowed_metric_only_for_line_item_nulls():
    assert em.is_borrowed_metric("What was Corning's net interest margin (NIM) for FY2020?", "unreported_line_item")
    assert not em.is_borrowed_metric("What was Corning's net interest margin?", "wrong_fiscal_year")
    assert not em.is_borrowed_metric("What was Apple's iPhone gross margin in FY2020?", "unreported_line_item")


def test_reasoning_tokens_optional():
    assert em.reasoning_tokens_of(None) is None
    assert em.reasoning_tokens_of({"usage": {"completion_tokens_details": {"reasoning_tokens": 7}}}) == 7
    assert em.reasoning_tokens_of({"usage": {}}) is None


def test_token_summary():
    rows = [
        {"query_id": "a", "prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": None, "cost_usd": 0.001, "latency_s": 1.0},
        {"query_id": "b", "prompt_tokens": 300, "completion_tokens": 40, "reasoning_tokens": None, "cost_usd": 0.003, "latency_s": 3.0},
    ]
    s = em.token_summary(rows, {"a": 0.1, "b": 0.1}, evaluation_cost_usd=0.01)
    assert s["input_tokens_mean"] == 200.0
    assert s["output_tokens_mean_incl_reasoning"] == 30.0
    assert s["reasoning_tokens_mean"] is None
    assert s["evaluation_cost_per_question_usd"] == 0.005
    assert s["retrieval_plus_generation_latency_s_mean"] == 2.1
