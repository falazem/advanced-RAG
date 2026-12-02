from types import SimpleNamespace

import pytest

import config


def make_llm(outcome_lists):
    """A ``config.LLM`` without a proxy: ``batch`` hands back the next canned list of outcomes."""
    llm = object.__new__(config.LLM)
    llm.model, calls = "m", iter(outcome_lists)
    llm.batch = lambda prompts, **kwargs: next(calls)
    return llm


def outcome(ok=True):
    return SimpleNamespace(ok=ok, error=None if ok else RuntimeError("boom"))


def test_batch_checked_retries_a_failed_call_once():
    llm = make_llm([[outcome(True), outcome(False)], [outcome(True)]])
    assert all(o.ok for o in llm.batch_checked(["p1", "p2"], label="x"))


def test_batch_checked_raises_when_the_retry_fails_too():
    with pytest.raises(RuntimeError, match="failed on"):
        make_llm([[outcome(False)], [outcome(False)]]).batch_checked(["p1"], label="x")


def test_paths_point_into_this_repository():
    assert config.FILINGS.exists() and config.GOLDEN.exists() and (config.INDEX_DIR / "load.py").exists()
    assert config.baseline_dir("plain") == config.FAISAL / "outputs" and config.baseline_dir("table_aware").name == "table_aware"


def test_the_golden_set_is_typed_and_split_150_50():
    golden = config.load_golden()
    assert len(golden) == 200 and sum(g.is_answerable for g in golden) == 150
    assert all(g.gold_doc for g in golden if g.is_answerable) and not any(g.gold_doc for g in golden if not g.is_answerable)
