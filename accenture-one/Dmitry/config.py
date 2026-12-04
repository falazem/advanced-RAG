from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ADVANCED_RAG_SPEND_LIMIT_USD", "12")
os.environ.setdefault("ADVANCED_RAG_SHOW_KEY_BUDGET", "0")

from aieng.advanced_rag import spend  # noqa: E402
from aieng.advanced_rag.batch import BatchOutcome, ProxyBatch  # noqa: E402
from aieng.advanced_rag.graphrag.proxy import ResponseCache  # noqa: E402
from aieng.advanced_rag.models import ModelSet, choose_models  # noqa: E402
from schema import GoldenQuestion  # noqa: E402


# ------------------------------------------------------------------------ paths
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # the repository root
DATA = HERE / "data"
OUT = HERE / "outputs"
CACHE = OUT / "cache"

FILINGS = DATA / "filings.json"
FAISAL = HERE.parent / "Faisal"
INDEX_DIR = HERE.parent / "financebench-index"
GOLDEN = FAISAL / "outputs" / "golden_dataset.jsonl"
DOCUMENT_INFORMATION = Path.home() / ".cache/aieng-advanced-rag/corpora/financebench-document-information.jsonl"

# --------------------------------------------------------------------- settings
EMBEDDER = "BAAI/bge-small-en-v1.5"
STRATEGIES = ("plain", "table_aware")
K = 10
MAX_CHARS = 1200  # the chunk size the index was built with; the prompt trims each source to it
GENERATION_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "gemini-3.8-flash"
#: The exact text the inline template asks for on an abstention.
NOT_STATED = "Not stated in the provided sources."


# ------------------------------------------------------------------------ files
def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 hex digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows as JSON lines atomically and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically, refusing NaN so a broken metric cannot hide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


# ------------------------------------------------------------------------- data
def load_filings() -> dict[str, dict[str, Any]]:
    """Return the stamped filings table, ``doc_id`` to its fields. Regenerate it with scripts.build_filings_table."""
    if not FILINGS.exists():
        raise FileNotFoundError(f"{FILINGS} is missing: run `python -m scripts.build_filings_table`")
    return json.loads(FILINGS.read_text(encoding="utf-8"))


def load_golden() -> list[GoldenQuestion]:
    """Return the team's 200-question golden set (150 answerable, 50 null)."""
    return [GoldenQuestion.model_validate(row) for row in read_jsonl(GOLDEN)]


def baseline_dir(strategy: str) -> Path:
    """Return the team's unscoped baseline for a chunking strategy: its ``baseline_scores.json`` and ``per_question.csv``."""
    return FAISAL / "outputs" if strategy == "plain" else FAISAL / "outputs" / strategy


# ----------------------------------------------------------------------- models
def model_set() -> ModelSet:
    """Return the Google model set, checked against the planned models."""
    models = choose_models("google")
    if models.generation.model != GENERATION_MODEL or models.judging.model != JUDGE_MODEL:
        raise RuntimeError(
            f"expected generation={GENERATION_MODEL}, judging={JUDGE_MODEL}; "
            f"got {models.generation.model}, {models.judging.model}. Unset ADVANCED_RAG_*_MODEL overrides."
        )
    return models


LATENCIES = CACHE / "latencies.json"


def _read_latencies() -> dict[str, float]:
    return json.loads(LATENCIES.read_text()) if LATENCIES.is_file() else {}


class LLM:
    def __init__(self, model: str, *, max_tokens: int = 1024) -> None:
        from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url

        spend.session()
        self.model = model
        self.max_tokens = max_tokens
        self.proxy = ProxyBatch(
            model,
            cache=ResponseCache(CACHE / "responses.sqlite"),
            timeout=240,
            api_key=resolve_api_key(start=ROOT),
            base_url=resolve_base_url(start=ROOT),
            payload="text",
        )

    def batch(self, prompts: Sequence[str], *, system: str | None = None, max_tokens: int | None = None, label: str = "") -> list[BatchOutcome]:
        """Answer every prompt (cache first), printing progress.

        Live latencies are saved beside the response cache, so an outcome the cache answers on a later
        run still reports the latency of its cold call (``latency_of``).
        """
        total = len(prompts)
        step = max(1, total // 10)
        tokens = max_tokens or self.max_tokens

        def progress(done: int, _: int) -> None:
            if total >= 10 and (done == total or done % step == 0):  # a counter on a handful of prompts is noise
                print(f"  [{label or self.model}] {done}/{total}", flush=True)

        outcomes = self.proxy.complete_batch(list(prompts), system=system, confirm=True, on_progress=progress, max_tokens=tokens, temperature=0.0)
        fresh = {
            self._latency_key(prompt, system, tokens): round(outcome.metrics.service_time_s, 3)
            for prompt, outcome in zip(prompts, outcomes, strict=True)
            if outcome.ok and outcome.metrics is not None
        }
        if fresh:
            store = _read_latencies()
            store.update(fresh)
            write_json(LATENCIES, store)
        return outcomes

    def batch_checked(self, prompts: Sequence[str], *, system: str | None = None, max_tokens: int | None = None, label: str = "") -> list[BatchOutcome]:
        """Like ``batch``, but a failed call is retried once and a second failure raises."""
        outcomes = self.batch(prompts, system=system, max_tokens=max_tokens, label=label)
        for i, outcome in enumerate(outcomes):
            if not outcome.ok:
                outcomes[i] = self.batch([prompts[i]], system=system, max_tokens=max_tokens, label=f"{label}-retry")[0]
                if not outcomes[i].ok:
                    raise RuntimeError(f"{self.model} failed on {prompts[i][:60]!r}: {outcomes[i].error!r}")
        return outcomes

    def _latency_key(self, prompt: str, system: str | None, max_tokens: int) -> str:
        return hashlib.sha256(json.dumps([self.model, system, prompt, max_tokens]).encode()).hexdigest()

    def latency_of(self, prompt: str, outcome: BatchOutcome, *, system: str | None = None, max_tokens: int | None = None) -> float | None:
        """Return the outcome's service time, or the cold call's when cached."""
        if outcome.metrics is not None:
            return round(outcome.metrics.service_time_s, 3)
        return _read_latencies().get(self._latency_key(prompt, system, max_tokens or self.max_tokens))

    def completer(self, *, max_tokens: int | None = None) -> BatchAdapter:
        """Return a ``complete`` callable with the ``batch`` method the harness judges look for."""
        return BatchAdapter(self, max_tokens or self.max_tokens)

    def __call__(self, prompt: str, *, system: str | None = None, max_tokens: int | None = None) -> str:
        """Return one nonempty completion; a failure raises instead of abstaining."""
        outcome = self.proxy.create(prompt, system=system, max_tokens=max_tokens or self.max_tokens, temperature=0.0)
        if outcome.error is not None:
            raise outcome.error
        if not (outcome.text or "").strip():
            raise RuntimeError(f"{self.model} returned an empty completion")
        return outcome.text or ""

    def close(self) -> None:
        """Stop the client's background loop."""
        self.proxy.close()


class BatchAdapter:
    """``complete(prompt) -> str`` plus ``batch(prompts)``, which ``evaluation.answers.judge_answers`` uses."""

    def __init__(self, llm: LLM, max_tokens: int) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.model = llm.model

    def __call__(self, prompt: str) -> str:
        """Send one prompt."""
        return self.llm(prompt, max_tokens=self.max_tokens)

    def batch(self, prompts: Sequence[str], *, on_progress: Any = None) -> list[str | BaseException]:
        """Send every prompt; failures come back as exceptions, not empty text."""
        outcomes = self.llm.batch(prompts, max_tokens=self.max_tokens, label=f"{self.model} batch")
        return [o.error if o.error is not None else (o.text or "") for o in outcomes]


def priced(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Return the dollar cost of a token count at the key's rate for ``model``."""
    rate = spend.price_of(model)
    if rate is None:
        return None
    return (prompt_tokens * rate.input_per_mtok + completion_tokens * rate.output_per_mtok) / 1_000_000


def spend_report() -> str:
    """Return this process's live-call spend against the cap, then the session report."""
    session = spend.session()
    limit = f"${session.limit_usd:,.2f}" if session.limit_usd is not None else "none"
    return f"live calls this process: ${session.estimated_usd:,.4f} (cap {limit})\n{session.report()}"
