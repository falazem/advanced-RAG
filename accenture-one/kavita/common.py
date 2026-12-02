"""Shared paths, corpus loading, retrievers, relevance judgments, and model calls.

Everything the three scripts (``build_golden.py``, ``build_nulls.py``,
``run_baseline.py``) share lives here, so the corpus, the chunking, the index,
and the model settings are defined once.

Corpus: the 84 FinanceBench filings, ingested by
``implementations/table_structured_reasoning/ingest_financebench.py`` and
chunked RI3-style: plain 1,200-character windows with a 200-character overlap.

Index: ``BAAI/bge-small-en-v1.5`` run locally on CPU, held in an in-process
Qdrant collection and persisted to the artifact cache with
``QdrantRetriever.load_or_index``, so only the first run embeds.

Models: the Vector proxy, Google family through ``choose_models("google")``.
``gemini-3.5-flash-lite`` generates, ``gemini-3.8-flash`` judges and writes
nulls. Every call goes through one ``ProxyBatch`` per model with a SQLite
response cache in ``outputs/cache/``, so a re-run is free and a killed run
resumes. ``ADVANCED_RAG_SPEND_LIMIT_USD`` defaults to 12 here.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ADVANCED_RAG_SPEND_LIMIT_USD", "12")
os.environ.setdefault("ADVANCED_RAG_SHOW_KEY_BUDGET", "0")

from aieng.advanced_rag import spend  # noqa: E402
from aieng.advanced_rag.batch import BatchOutcome, ProxyBatch  # noqa: E402
from aieng.advanced_rag.cache import CacheKey, TieredResultCache  # noqa: E402
from aieng.advanced_rag.cache.paths import root as cache_root  # noqa: E402
from aieng.advanced_rag.corpora.financebench import (  # noqa: E402
    FINANCEBENCH_COMMIT,
    FINANCEBENCH_DOCUMENT_INFORMATION,
    FINANCEBENCH_OPEN_SOURCE,
    PDF_SHA256,
)
from aieng.advanced_rag.corpora.sources import fetch  # noqa: E402
from aieng.advanced_rag.graphrag.proxy import ResponseCache  # noqa: E402
from aieng.advanced_rag.ingestion import PARSER_VERSION  # noqa: E402
from aieng.advanced_rag.models import ModelSet, choose_models  # noqa: E402
from aieng.advanced_rag.retrieval.corpus import Chunk  # noqa: E402


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
CACHE = OUT / "cache"
LOGS = OUT / "logs"

EMBEDDER = "BAAI/bge-small-en-v1.5"
STRATEGY = "plain"
MAX_CHARS = 1200
K = 10

GENERATION_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "gemini-3.8-flash"

#: The exact text the inline template asks for on an abstention.
NOT_STATED = "Not stated in the provided sources."

GOLDEN_ANSWERABLE = OUT / "golden_answerable.jsonl"
GOLDEN_NULLS = OUT / "golden_nulls.jsonl"
GOLDEN_DATASET = OUT / "golden_dataset.jsonl"
QRELS = OUT / "qrels.json"


# --------------------------------------------------------------------- files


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


# --------------------------------------------------------------------- dataset


def open_source_path() -> Path:
    """Return the verified 150-question annotation file (cached, SHA-checked)."""
    return Path(fetch(FINANCEBENCH_OPEN_SOURCE))


def document_information_path() -> Path:
    """Return the verified filing-metadata file (cached, SHA-checked)."""
    return Path(fetch(FINANCEBENCH_DOCUMENT_INFORMATION))


def document_information() -> dict[str, dict[str, Any]]:
    """Return filing metadata keyed by ``doc_name``."""
    return {row["doc_name"]: row for row in read_jsonl(document_information_path())}


def ingestion_root() -> Path:
    """Return where ``ingest_financebench.py`` wrote the section folders."""
    return Path(cache_root()) / "ingestion" / "financebench"


def filing_folders() -> dict[str, Path]:
    """Return every ingested filing folder, keyed by doc name."""
    root = ingestion_root()
    return {path.parent.name: path.parent for path in sorted(root.glob("*/ingestion.json"))}


def require_full_corpus() -> dict[str, Path]:
    """Return the 84 filing folders, failing loudly if any is missing.

    ``FB_ALLOW_PARTIAL_CORPUS=1`` returns whatever is ingested instead, for a
    dry run of the pipeline while ingestion is still going. Never for results.
    """
    folders = filing_folders()
    missing = sorted(set(PDF_SHA256) - set(folders))
    if missing and os.environ.get("FB_ALLOW_PARTIAL_CORPUS") == "1":
        print(f"WARNING: partial corpus, {len(folders)} of {len(PDF_SHA256)} filings (dev dry run only)")
        return {name: folders[name] for name in sorted(folders) if name in PDF_SHA256}
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(PDF_SHA256)} filings are not ingested yet "
            f"(first: {missing[:3]}); run ingest_financebench.py first"
        )
    return {name: folders[name] for name in sorted(PDF_SHA256)}


# ------------------------------------------------------------- shared index


def _find_index_dir() -> Path | None:
    """Locate Faisal's prebuilt index (skips the Docling ingest and the embedding run)."""
    candidates = [
        os.environ.get("FINANCEBENCH_INDEX_DIR"),
        ROOT / "accenture-one" / "financebench-index",
        ROOT.parent / "advanced-RAG-faisal" / "accenture-one" / "financebench-index",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "load.py").is_file():
            return Path(candidate)
    return None


INDEX_DIR = _find_index_dir()
_INDEX: dict[str, Any] = {}


def shared_index(strategy: str) -> Any | None:
    """Load the prebuilt index for ``strategy`` once, or return None when it is not on disk."""
    if INDEX_DIR is None:
        return None
    if strategy not in _INDEX:
        sys.path.insert(0, str(INDEX_DIR))
        from load import load  # noqa: PLC0415

        _INDEX[strategy] = load(strategy)
    return _INDEX[strategy]


# --------------------------------------------------------------------- corpus


@dataclass
class Corpus:
    """The chunked corpus and its page map, everything retrieval and qrels need.

    Parameters
    ----------
    chunks : list of Chunk
        Every chunk of every filing, in filing then position order.
    pages : dict
        Chunk identifier to the zero-based pages it covers.
    by_id : dict
        Chunk identifier to chunk.
    by_doc : dict
        Doc name to its chunk identifiers in order.
    digest : str
        Identity of the chunk set (ids, spans, text), for cache keys.
    """

    chunks: list[Chunk]
    pages: dict[str, frozenset[int]]
    by_id: dict[str, Chunk]
    by_doc: dict[str, list[str]]
    digest: str

    def page_text(self, doc_id: str, pages: Iterable[int], limit: int = 6000) -> str:
        """Return the chunk text covering the given pages of one filing."""
        wanted = set(pages)
        parts = [self.by_id[c].text for c in self.by_doc.get(doc_id, []) if self.pages[c] & wanted]
        return "\n".join(dict.fromkeys(parts))[:limit]


def _chunk_digest(chunks: Sequence[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.chunk_id}\t{chunk.start}\t{chunk.end}\t".encode())
        digest.update(hashlib.sha256(chunk.text.encode()).digest())
    return digest.hexdigest()


def _manifest_digest(folders: Mapping[str, Path]) -> str:
    digest = hashlib.sha256()
    for name, folder in sorted(folders.items()):
        digest.update(name.encode())
        digest.update(sha256_file(folder / "ingestion.json").encode())
    return digest.hexdigest()[:16]


def load_corpus(strategy: str = STRATEGY) -> Corpus:
    """Chunk the 84 filings (1,200 chars; plain unless told) once and memoise to ``outputs/cache``.

    The memo is keyed by the ingestion manifests, the parser version, and the
    chunking settings, so a re-ingest or a setting change re-chunks.
    """
    index = shared_index(strategy)
    if index is not None:
        by_doc: dict[str, list[str]] = {}
        for chunk in index.chunks:
            by_doc.setdefault(chunk.doc_id, []).append(chunk.chunk_id)
        return Corpus(list(index.chunks), dict(index.pages), dict(index.by_id), by_doc, _chunk_digest(index.chunks))

    from aieng.advanced_rag.retrieval.filings import chunk_filing, load_document  # noqa: PLC0415

    folders = require_full_corpus()
    tag = f"{_manifest_digest(folders)}-{PARSER_VERSION}-{strategy}-{MAX_CHARS}"
    memo = CACHE / f"corpus-{tag}.pkl"
    if memo.is_file():
        with memo.open("rb") as handle:
            corpus: Corpus = pickle.load(handle)  # noqa: S301 - our own local memo
        return corpus
    chunks: list[Chunk] = []
    pages: dict[str, frozenset[int]] = {}
    for name, folder in folders.items():
        filing = chunk_filing(name, load_document(folder), strategy=strategy, max_chars=MAX_CHARS)
        chunks.extend(filing.chunks)
        pages.update(filing.pages)
    by_doc: dict[str, list[str]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk.chunk_id)
    corpus = Corpus(chunks, pages, {c.chunk_id: c for c in chunks}, by_doc, _chunk_digest(chunks))
    CACHE.mkdir(parents=True, exist_ok=True)
    with memo.open("wb") as handle:
        pickle.dump(corpus, handle)
    return corpus


def qrels_for(corpus: Corpus, doc_id: str, gold_pages: Iterable[int]) -> set[str]:
    """Return the relevant chunks: in the gold filing and covering a gold page.

    The same definition as ``retrieval.filings.relevant_chunk_ids`` applied per
    filing in ``build_filing_slice``, which RI3 scores against.
    """
    from aieng.advanced_rag.retrieval.filings import relevant_chunk_ids  # noqa: PLC0415

    own = {c: corpus.pages[c] for c in corpus.by_doc.get(doc_id, [])}
    return relevant_chunk_ids(own, gold_pages)


def dense_retriever(corpus: Corpus, strategy: str = STRATEGY) -> Any:
    """Return the bge-small Qdrant retriever over every chunk, from cache when built."""
    index = shared_index(strategy)
    if index is not None:
        print(f"dense index: loaded from shared index ({len(index.chunks)} chunks)")
        return index.retriever

    from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder  # noqa: PLC0415
    from aieng.advanced_rag.retrieval.retrievers import QdrantRetriever  # noqa: PLC0415

    retriever = QdrantRetriever(SentenceTransformerEmbedder(EMBEDDER))
    key = CacheKey(
        ri_id="faisal-financebench",
        artifact_type="dense-collection",
        producer_id="accenture-one/Faisal/common.dense_retriever",
        config={
            "dataset_commit": FINANCEBENCH_COMMIT,
            "parser_version": PARSER_VERSION,
            "strategy": strategy,
            "max_chars": MAX_CHARS,
            "embedder": EMBEDDER,
            "chunks_sha256": corpus.digest,
            "chunks": len(corpus.chunks),
        },
    )
    hit = retriever.load_or_index(TieredResultCache(), key, corpus.chunks, batch_size=128)
    print(f"dense index: {'loaded from cache' if hit else 'embedded and cached'} ({len(corpus.chunks)} chunks)")
    return retriever


def bm25_retriever(corpus: Corpus) -> Any:
    """Return a BM25 retriever over every chunk (per-filing scoring, as RI3)."""
    from aieng.advanced_rag.retrieval.sparse import BM25Retriever  # noqa: PLC0415

    retriever = BM25Retriever()
    retriever.index(corpus.chunks)
    return retriever


def search_within(retriever: Any, question: str, doc_ids: Sequence[str], k: int = K) -> list[Any]:
    """Return the top ``k`` evidence across several filings.

    Each filing is searched on its own and the hits merged on score, which is
    an exact top-``k`` over the union for the dense arm. BM25 scores are per
    filing, so the merge is approximate there, which is fine for a verifier.
    """
    hits: list[Any] = []
    for doc_id in doc_ids:
        hits.extend(retriever.retrieve(question, k=k, scope=doc_id))
    hits.sort(key=lambda e: -(e.score or 0.0))
    return hits[:k]


# --------------------------------------------------------------------- models


def model_set() -> ModelSet:
    """Return the Google model set, checked against the planned models."""
    models = choose_models("google")
    if models.generation.model != GENERATION_MODEL or models.judging.model != JUDGE_MODEL:
        raise RuntimeError(
            f"expected generation={GENERATION_MODEL}, judging={JUDGE_MODEL}; "
            f"got {models.generation.model}, {models.judging.model}. "
            "Unset ADVANCED_RAG_*_MODEL overrides."
        )
    return models


class LLM:
    """A cached, metered, spend-capped client for one model on the Vector proxy.

    ``batch`` sends many prompts at once and returns outcomes with usage and
    latency. Calling the object sends one prompt and raises on failure, which is
    what RAGAS and the ALCE support checker need. ``model(system, prompt)``
    matches the synthetic-data ``Model`` protocol.
    """

    def __init__(self, model: str, *, max_tokens: int = 1024, rpm: int | None = None) -> None:
        from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url  # noqa: PLC0415

        spend.session()
        self.model = model
        self.max_tokens = max_tokens
        self.proxy = ProxyBatch(
            model,
            cache=ResponseCache(CACHE / "responses.sqlite"),
            rpm=rpm,
            timeout=240,
            api_key=resolve_api_key(start=ROOT),
            base_url=resolve_base_url(start=ROOT),
            payload="text",
        )

    def batch(
        self, prompts: Sequence[str], *, system: str | None = None, max_tokens: int | None = None, label: str = ""
    ) -> list[BatchOutcome]:
        """Answer every prompt (cache first), printing progress.

        Live latencies are saved beside the response cache, so an outcome the
        cache answers on a later run still reports the latency of its cold call
        (``latency_of``).
        """
        total = len(prompts)
        step = max(1, total // 10)
        tokens = max_tokens or self.max_tokens

        def progress(done: int, _: int) -> None:
            if done == total or done % step == 0:
                print(f"  [{label or self.model}] {done}/{total}", flush=True)

        outcomes = self.proxy.complete_batch(
            list(prompts),
            system=system,
            confirm=True,
            on_progress=progress,
            max_tokens=tokens,
            temperature=0.0,
        )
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

    def _latency_key(self, prompt: str, system: str | None, max_tokens: int) -> str:
        identity = json.dumps([self.model, system, prompt, max_tokens])
        return hashlib.sha256(identity.encode()).hexdigest()

    def latency_of(self, prompt: str, outcome: BatchOutcome, *, system: str | None = None, max_tokens: int | None = None) -> float | None:
        """Return the outcome's service time, or the cold call's when cached."""
        if outcome.metrics is not None:
            return round(outcome.metrics.service_time_s, 3)
        return _read_latencies().get(self._latency_key(prompt, system, max_tokens or self.max_tokens))

    def completer(self, *, max_tokens: int | None = None) -> BatchAdapter:
        """Return a ``complete`` callable with the ``batch`` method harness judges look for."""
        return BatchAdapter(self, max_tokens or self.max_tokens)

    def __call__(self, prompt: str, *, system: str | None = None, max_tokens: int | None = None) -> str:
        """Return one nonempty completion; a failure raises instead of abstaining."""
        outcome = self.proxy.create(
            prompt, system=system, max_tokens=max_tokens or self.max_tokens, temperature=0.0
        )
        if outcome.error is not None:
            raise outcome.error
        if not (outcome.text or "").strip():
            raise RuntimeError(f"{self.model} returned an empty completion")
        return outcome.text or ""

    def model_fn(self, system: str, prompt: str) -> str:
        """Match ``evaluation.synthetic.Model``: ``(system, prompt) -> text``."""
        return self(prompt, system=system)

    def close(self) -> None:
        """Stop the infermesh client's background loop."""
        self.proxy.close()


LATENCIES = CACHE / "latencies.json"


def _read_latencies() -> dict[str, float]:
    return json.loads(LATENCIES.read_text()) if LATENCIES.is_file() else {}


class BatchAdapter:
    """``complete(prompt) -> str`` plus ``batch(prompts, on_progress=None)``.

    ``evaluation.answers.judge_answers`` sends its prompts through ``batch``
    when it exists, and reads one reply text or one exception per prompt.
    """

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
    """Return this process's live-call spend against the cap, then the session report.

    The guard total is exact for live calls: the spend session hooks every call
    a ``ProxyBatch`` makes, whatever meter is bound. The session's own
    "estimated" line prices only calls made under a bound question meter, which
    these scripts do not use, so it can read $0.00.
    """
    session = spend.session()
    limit = f"${session.limit_usd:,.2f}" if session.limit_usd is not None else "none"
    return f"live calls this process: ${session.estimated_usd:,.4f} (cap {limit})\n{session.report()}"


def spend_usd() -> float:
    """Return the guard's running dollar estimate for this process's live calls."""
    return spend.session().estimated_usd


sys.path.insert(0, str(HERE))
