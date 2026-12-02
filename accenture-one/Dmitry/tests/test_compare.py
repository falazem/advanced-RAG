import pandas as pd
import pytest

from eval import compare_to_baseline as cmp


def test_mcnemar_exact():
    assert cmp.mcnemar_exact(0, 0) == 1.0
    assert cmp.mcnemar_exact(5, 5) == 1.0
    assert cmp.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert cmp.mcnemar_exact(11, 14) == pytest.approx(0.6900, abs=1e-3)  # Faisal's plain vs table-aware, p = 0.69


def test_paired_breakdown_on_shared_ids_only():
    base = pd.Series({"a": True, "b": True, "c": False, "d": False, "only_base": True})
    ours = pd.Series({"a": True, "b": False, "c": True, "d": False, "only_ours": True})
    p = cmp.paired(base, ours)
    assert (p.questions, p.both, p.only_baseline, p.only_this_run, p.neither) == (4, 1, ["b"], ["c"], 1)


def test_get_reads_dotted_paths():
    assert cmp.get({"a": {"b": {"c": 3}}}, "a.b.c") == 3 and cmp.get({"a": 1}, "a.b") is None


def test_row_computes_a_delta_only_when_both_sides_exist():
    assert cmp.row("m", 0.5, 0.75).delta == 0.25 and cmp.row("m", None, 0.75).delta is None


def test_per_question_mean_skips_questions_with_a_missing_part():
    frame = pd.DataFrame({"a": [1.0, 2.0, None], "b": [1.0, 2.0, 5.0]})
    assert cmp.per_question_mean(frame, ["a", "b"]) == 3.0
