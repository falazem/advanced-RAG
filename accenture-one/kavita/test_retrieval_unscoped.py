"""Tests for the unscoped retrieval comparison, with no models or filings needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from retrieval_unscoped import compare, doc_of, filing_hit_rate, run_unscoped


def test_run_unscoped_uses_question_text_only():
    seen = []

    def search(question, k):
        seen.append((question, k))
        return ["a::0000", "b::0001"]

    runs = run_unscoped(search, {"q1": "revenue?"}, k=2)
    assert runs == {"q1": ["a::0000", "b::0001"]}
    assert seen == [("revenue?", 2)]


def test_doc_of_and_filing_hit_rate():
    assert doc_of("3M_2018_10K::0042") == "3M_2018_10K"
    runs = {"q1": ["x::1", "y::2"], "q2": ["x::1"]}
    assert filing_hit_rate(runs, {"q1": "y", "q2": "y"}, k=2) == 0.5


def test_compare_reports_delta():
    qrels = {"q1": {"a::1"}, "q2": {"b::1"}}
    scoped = {"q1": ["a::1"], "q2": ["b::1"]}  # both found at rank 1
    unscoped = {"q1": ["z::9", "a::1"], "q2": ["z::9"]}  # q1 at rank 2, q2 missed
    out = compare(scoped, unscoped, qrels, {"q1": "a", "q2": "b"}, k=2)
    assert out["scoped"]["retrieval_failure_rate"] == 0.0
    assert out["unscoped"]["retrieval_failure_rate"] == 0.5
    assert out["unscoped"]["mrr"] == 0.25
    assert out["delta"]["retrieval_failure_rate"] == 0.5
    assert out["delta"]["mrr"] == -0.75
    assert out["unscoped_filing_hit_rate"] == 0.5
