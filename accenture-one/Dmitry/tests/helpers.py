"""Shared test doubles and data."""

import json
from types import SimpleNamespace

from eval.report import QuestionResult
from schema import Parsed


def meta(company, year, doc_type="10-K", quarter=None, date=None):
    """A filing's stamped fields, as the filings table holds them."""
    return {"company": company, "fiscal_year": year, "doc_type": doc_type, "fiscal_quarter": quarter,
            "filing_date": date, "sector": "Industrials"}


TABLE = {
    "3M_2017_10K": meta("3M", 2017),
    "3M_2018_10K": meta("3M", 2018),
    "3M_2023Q2_10Q": meta("3M", 2023, "10-Q", 2),
    "BLOCK_2020_10K": meta("Block", 2020),
    "JOHNSON_JOHNSON_2022_10K": meta("Johnson & Johnson", 2022),
}


class StubLLM:
    """The slice of ``config.LLM`` that parsing uses, answering from canned replies instead of a model.

    ``replies`` maps a fragment of a question to the JSON the model would return for it; any other question
    gets ``{}``. ``fail=True`` makes every call raise, as a dead proxy would.
    """

    model = "stub-parser"

    def __init__(self, replies=None, fail=False):
        self.replies, self.fail, self.calls = replies or {}, fail, []

    def batch_checked(self, prompts, *, system=None, label=""):
        self.calls.append((system, list(prompts)))
        if self.fail:
            raise TimeoutError("proxy down")
        return [SimpleNamespace(ok=True, text=self._reply(p), cached=False,
                                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20)) for p in prompts]

    def latency_of(self, prompt, outcome, *, system=None):
        return 1.5

    def _reply(self, question):
        for fragment, reply in self.replies.items():
            if fragment in question:
                return reply if isinstance(reply, str) else json.dumps(reply)
        return "{}"


def result(**overrides):
    """A ``QuestionResult`` with plausible defaults, for testing the aggregates."""
    fields = dict(
        query_id="q", is_answerable=True, company="3M", doc_name="3M_2018_10K", level="full", parsed=Parsed(),
        filings_searched=1, answer="a", abstained=False, correct=False, gen_prompt_tokens=100, gen_completion_tokens=10,
        parse_prompt_tokens=50, parse_completion_tokens=5, retrieval_latency_s=0.1,
    )
    return QuestionResult(**{**fields, **overrides})
