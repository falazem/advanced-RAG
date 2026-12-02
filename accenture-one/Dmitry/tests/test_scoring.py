from types import SimpleNamespace

import pytest

import config
from eval import scoring
from eval.report import RetrievalScores, Stat
from helpers import result
from schema import GoldenQuestion


def golden(i, answerable=True):
    return GoldenQuestion(query_id=f"{'a' if answerable else 'n'}{i}", question="q", company="3M", doc_name="d", is_answerable=answerable)


def test_first_rank_is_one_based_and_none_when_absent():
    assert scoring.first_rank(["a", "b", "c"], {"c"}) == 3
    assert scoring.first_rank(["a", "b"], {"z"}) is None


def test_select_splits_a_smoke_run_sixty_forty():
    rows = [golden(i) for i in range(5)] + [golden(i, answerable=False) for i in range(5)]
    assert [q.query_id for q in scoring.select(rows, 5)] == ["a0", "a1", "a2", "n0", "n1"]
    assert scoring.select(rows, None) is rows


def test_abstention_exact_marker_and_none():
    parsed = SimpleNamespace(abstained=False)
    assert scoring.abstention(config.NOT_STATED, parsed) == "exact"
    assert scoring.abstention("Not stated in the provided sources", parsed) == "exact"
    assert scoring.abstention("The filing does not specify the figure.", parsed) == "marker"
    assert scoring.abstention("Capex was $1,577 million [1].", parsed) is None
    assert scoring.abstention("anything", SimpleNamespace(abstained=True)) == "exact"


def test_retrieval_scores_counts_an_uncovered_question_as_a_strict_failure():
    chunk_docs = {"A::0": "A", "A::1": "A", "B::0": "B"}
    runs = {"q1": ["A::1", "B::0"], "q2": ["B::0"], "q3": ["A::0"]}
    qrels = {"q1": {"A::1"}, "q2": {"A::0"}, "q3": set()}  # q3 is uncovered
    m = scoring.retrieval_scores(runs, qrels, {"q1": "A", "q2": "A", "q3": "A"}, chunk_docs, ["q1", "q2", "q3"])
    assert isinstance(m, RetrievalScores) and m.queries == 2 and m.retrieval_failure_rate == 0.5 and m.mrr == 0.5
    assert m.retrieval_failure_rate_all == round(2 / 3, 4) and m.uncovered == 1
    assert m.doc_hit_at_10 == round(2 / 3, 4)  # q2 only retrieved a B chunk


# --- aggregates over per-question results ------------------------------------------------------
def test_correctness_counts_an_abstention_as_wrong_and_separates_attempted():
    results = [result(query_id="1", correct=True), result(query_id="2", correct=False), result(query_id="3", abstained=True, correct=False),
               result(query_id="4", correct=False, judge_failed=True), result(query_id="n", is_answerable=False, abstained=True)]
    c = scoring.summarise_correctness(results)
    assert (c.correct, c.of, c.rate) == (1, 4, 0.25) and c.rate_on_attempted == round(1 / 3, 4) and c.judge_failures == ["4"]


def test_abstention_reports_correct_and_false_rates_by_null_type():
    results = [result(query_id="n1", is_answerable=False, null_type="wrong_fiscal_year", abstained=True, abstain_signal="exact"),
               result(query_id="n2", is_answerable=False, null_type="wrong_fiscal_year"),
               result(query_id="a1", abstained=True), result(query_id="a2")]
    a = scoring.summarise_abstention(results, None)
    assert a.correct_abstention_rate == 0.5 and a.false_abstention_rate == 0.5
    assert a.by_null_type["wrong_fiscal_year"].model_dump() == {"abstained": 1, "of": 2} and a.signals == {"exact": 1}


def test_ragas_averages_only_finite_rows_and_lists_the_others():
    results = [result(query_id="1", faithfulness=0.5, answer_relevancy=1.0, ragas_finite=True),
               result(query_id="2", faithfulness=1.0, answer_relevancy=1.0, ragas_finite=True),
               result(query_id="3", ragas_finite=False), result(query_id="4", abstained=True)]
    r = scoring.summarise_ragas(results, skipped=False)
    assert (r.rows_scored, r.faithfulness, r.answer_relevancy) == (2, 0.75, 1.0)
    assert r.rows_excluded_nonfinite == ["3"] and r.rows_excluded_abstained == 1


def test_citations_macro_micro_and_gold_page():
    results = [result(query_id="1", alce_citation_precision=1.0, alce_citation_recall=1.0, alce_precise_citations=2, alce_total_citations=2,
                      gold_cited_relevant=1, gold_cited_total=2),
               result(query_id="2", alce_citation_precision=0.0, alce_citation_recall=0.5, alce_precise_citations=0, alce_total_citations=2,
                      gold_cited_relevant=0, gold_cited_total=0),
               result(query_id="3", abstained=True, alce_precise_citations=9, alce_total_citations=9)]  # abstained: not counted
    c = scoring.summarise_citations(results)
    assert (c.alce_answerable.answers_scored, c.alce_answerable.precision_macro, c.alce_answerable.precision_micro) == (2, 0.5, 0.5)
    assert c.alce_answerable.recall_macro == 0.75
    assert (c.gold_page_precision.answers_with_citations, c.gold_page_precision.macro, c.gold_page_precision.micro, c.gold_page_precision.uncited_answers) == (1, 0.5, 0.5, 1)


def test_per_question_values_are_raw_and_aggregates_are_rounded():
    r = result(faithfulness=1 / 3, gold_cited_relevant=1, gold_cited_total=3)
    assert r.faithfulness == 1 / 3 and r.gold_page_citation_precision == 1 / 3
    assert scoring.summarise_ragas([result(faithfulness=1 / 3, answer_relevancy=1 / 3, ragas_finite=True)], skipped=False).faithfulness == 0.3333


def test_null_correct_abstention_is_only_defined_for_nulls():
    assert result(is_answerable=False, abstained=True).null_correct_abstention is True
    assert result(abstained=True).null_correct_abstention is None


def test_stat_summarises_and_an_empty_list_is_empty():
    s = Stat.of([1.0, 2.0, 3.0, 4.0], p95=True, total=True)
    assert (s.mean, s.median, s.p95, s.total, s.measured) == (2.5, 2.5, 3.0, 10.0, 4)
    assert Stat.of([]).model_dump() == {"mean": None, "median": None, "p95": None, "total": None, "measured": 0}


def test_write_json_refuses_nan_so_a_broken_metric_cannot_hide(tmp_path):
    config.write_json(tmp_path / "ok.json", {"x": 1.0})
    with pytest.raises(ValueError):
        config.write_json(tmp_path / "bad.json", {"x": float("nan")})
    assert not (tmp_path / "bad.json").exists()
