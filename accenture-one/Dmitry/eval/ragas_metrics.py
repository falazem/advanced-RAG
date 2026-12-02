"""RAGAS Faithfulness and ResponseRelevancy through the cached Vector judge.

Copied from ``accenture-one/Faisal/ragas_metrics.py`` unchanged apart from importing ``config`` (so the metric
is computed the same way), which was adapted from ``implementations/regulatory_policy_qa/advanced_lab/ragas_eval.py``
(RI1): the same ``BaseRagasLLM`` adapter over a cached, metered completer, and
the same CPU-only ``BAAI/bge-small-en-v1.5`` embeddings, so no hosted embedding
API is called. Two changes:

* A non-finite score is recorded per row with ``finite = False`` instead of
  raising, so one parse failure does not discard the run. The caller reports
  how many rows were scored and how many were excluded.
* RAGAS runs with several workers, because the completer is thread-safe.

Protocol note, as in RI1: generation is at temperature zero and identical
prompts reuse the response cache, so ``ResponseRelevancy``'s three generated
questions (``strictness = 3``) are one cached generation read three times, not
three independent samples.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import math
import warnings
from collections.abc import Sequence
from typing import Any

from config import EMBEDDER, LLM


METRICS = ("faithfulness", "answer_relevancy")


def ragas_version() -> str:
    """Return the installed RAGAS version."""
    return importlib.metadata.version("ragas")


def score_rows(rows: Sequence[dict[str, Any]], judge: LLM, *, max_workers: int = 8) -> list[dict[str, Any]]:
    """Score rows with ``user_input``, ``response``, ``retrieved_contexts``, ``query_id``.

    Returns
    -------
    list of dict
        One per row, in order: ``query_id``, each metric (``None`` when not
        finite), and ``finite``.
    """
    if not rows:
        return []
    from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder  # noqa: PLC0415
    from langchain_core.outputs import Generation, LLMResult  # noqa: PLC0415

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, evaluate  # noqa: PLC0415
        from ragas.embeddings.base import BaseRagasEmbeddings  # noqa: PLC0415
        from ragas.llms.base import BaseRagasLLM  # noqa: PLC0415
        from ragas.metrics import Faithfulness, ResponseRelevancy  # noqa: PLC0415
        from ragas.run_config import RunConfig  # noqa: PLC0415

    class VectorJudge(BaseRagasLLM):
        """Adapt the cached, metered Vector judge to RAGAS' evaluation API."""

        def generate_text(
            self, prompt: Any, n: int = 1, temperature: float | None = None, stop: Any = None, callbacks: Any = None
        ) -> LLMResult:
            """Return cached responses under the fixed zero-temperature protocol."""
            text = judge(prompt.to_string(), max_tokens=4096)
            return LLMResult(generations=[[Generation(text=text) for _ in range(n)]])

        async def agenerate_text(
            self, prompt: Any, n: int = 1, temperature: float | None = None, stop: Any = None, callbacks: Any = None
        ) -> LLMResult:
            """Keep synchronous model I/O out of RAGAS' event loop."""
            return await asyncio.to_thread(self.generate_text, prompt, n, temperature, stop, callbacks)

        def is_finished(self, response: LLMResult) -> bool:
            """Reject empty generations instead of scoring a transport failure."""
            return all(g.text.strip() for group in response.generations for g in group)

    class LocalEmbeddings(BaseRagasEmbeddings):
        """Run every evaluation embedding on a local CPU model."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder = SentenceTransformerEmbedder(EMBEDDER, device="cpu")

        def embed_query(self, text: str) -> list[float]:
            """Encode a query locally."""
            return list(self.encoder.encode_queries([text])[0])

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            """Encode documents locally; never call an embedding API."""
            return [list(vector) for vector in self.encoder.encode(texts)]

        async def aembed_query(self, text: str) -> list[float]:
            """Encode a query in a worker thread."""
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            """Encode documents in a worker thread."""
            return await asyncio.to_thread(self.embed_documents, texts)

    dataset = EvaluationDataset.from_list(
        [{k: row[k] for k in ("user_input", "response", "retrieved_contexts")} for row in rows]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = evaluate(
            dataset,
            metrics=[Faithfulness(), ResponseRelevancy()],
            llm=VectorJudge(),
            embeddings=LocalEmbeddings(),
            raise_exceptions=False,
            run_config=RunConfig(max_workers=max_workers, max_retries=2, timeout=300),
            show_progress=True,
        )
    records = result.to_pandas().to_dict(orient="records")
    scored: list[dict[str, Any]] = []
    for row, record in zip(rows, records, strict=True):
        values: dict[str, float | None] = {}
        for name in METRICS:
            raw = record.get(name)
            value = float(raw) if raw is not None else math.nan
            values[name] = value if math.isfinite(value) else None
        finite = all(v is not None for v in values.values())
        if not finite:
            print(f"  ragas: non-finite score for {row['query_id']}: {values}")
        scored.append({"query_id": row["query_id"], **values, "finite": finite})
    return scored
