"""Load a committed FinanceBench index: chunks, dense retriever and qrels.

Needs only the repository's ``aieng`` package (``uv sync`` at the root); no
Docling ingest, no PDFs, no re-embedding. The query encoder
(``BAAI/bge-small-en-v1.5``) downloads from Hugging Face on first use.

Python::

    import sys; sys.path.insert(0, "accenture-one/financebench-index")
    from load import load

    index = load("plain")  # or "table_aware"
    hits = index.retriever.retrieve("What was 3M's FY2018 capex?", k=10)
    hits = index.retriever.retrieve("...", k=10, scope="3M_2018_10K")  # one filing
    index.qrels["financebench_id_03029"]    # relevant chunk ids
    index.pages["3M_2018_10K::0001"]         # zero-based pages a chunk covers

Command line::

    .venv/bin/python accenture-one/financebench-index/load.py plain "What was 3M's FY2018 capex?"
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
FORMAT = 1


def chunk_digest(chunks: Sequence[Any]) -> str:
    """Return the identity of a chunk set: ids, spans and text, in order."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.chunk_id}\t{chunk.start}\t{chunk.end}\t".encode())
        digest.update(hashlib.sha256(chunk.text.encode()).digest())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Index:
    """One loaded strategy.

    Parameters
    ----------
    retriever : QdrantRetriever
        In-memory dense retriever, exact dot-product search, ``retrieve(q, k, scope=)``.
    chunks : list of Chunk
        Every chunk, in corpus order.
    by_id : dict
        Chunk id to chunk.
    pages : dict
        Chunk id to the zero-based pages it covers.
    qrels : dict
        FinanceBench question id to its relevant chunk ids (empty when uncovered).
    manifest : dict
        Provenance, versions and file hashes.
    """

    retriever: Any
    chunks: list[Any]
    by_id: dict[str, Any]
    pages: dict[str, frozenset[int]]
    qrels: dict[str, set[str]]
    manifest: dict[str, Any]


def load(strategy: str = "plain", *, verify: bool = True) -> Index:
    """Load ``<strategy>/`` and rebuild its retriever without re-embedding.

    Parameters
    ----------
    strategy : {"plain", "table_aware"}
        Which folder to load.
    verify : bool, optional
        Check every file's SHA-256 and the chunk digest against the manifest.

    Raises
    ------
    ValueError
        If a file or the chunk set does not match the manifest.
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    from aieng.advanced_rag.retrieval.corpus import Chunk  # noqa: PLC0415
    from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder  # noqa: PLC0415
    from aieng.advanced_rag.retrieval.retrievers import QdrantRetriever  # noqa: PLC0415

    folder = HERE / strategy
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{folder} has format {manifest.get('format')}, this loader reads {FORMAT}")
    if verify:
        for name, info in manifest["files"].items():
            if _sha256(folder / name) != info["sha256"]:
                raise ValueError(f"{folder / name} does not match its manifest hash")

    table = pq.read_table(folder / "chunks.parquet").to_pydict()
    chunks = [
        Chunk(chunk_id=i, doc_id=d, text=t, start=s, end=e, embed_text=x)
        for i, d, t, s, e, x in zip(
            table["chunk_id"], table["doc_id"], table["text"], table["start"], table["end"], table["embed_text"]
        )
    ]
    if verify and chunk_digest(chunks) != manifest["chunks_sha256"]:
        raise ValueError(f"{folder}/chunks.parquet does not match the manifest chunk digest")
    pages = {i: frozenset(p) for i, p in zip(table["chunk_id"], table["pages"])}

    retriever = QdrantRetriever(SentenceTransformerEmbedder(manifest["embedder"]))
    retriever.load(folder / "collection", chunks)

    qrels_doc = json.loads((folder / "qrels.json").read_text(encoding="utf-8"))
    qrels = {q: set(ids) for q, ids in qrels_doc["qrels"].items()}
    return Index(retriever, chunks, {c.chunk_id: c for c in chunks}, pages, qrels, manifest)


def main(argv: Sequence[str]) -> int:
    """Print the top 5 chunks for a question: ``load.py <strategy> "<question>"``."""
    if len(argv) != 2:
        print(__doc__)
        return 2
    strategy, question = argv
    index = load(strategy)
    print(f"{strategy}: {len(index.chunks)} chunks, {index.manifest['filings']} filings, {index.manifest['embedder']}")
    for rank, hit in enumerate(index.retriever.retrieve(question, k=5), 1):
        pages = sorted(p + 1 for p in index.pages[hit.chunk_id])
        print(f"\n[{rank}] {hit.chunk_id}  score {hit.score:.4f}  pages {pages}")
        print("    " + hit.text[:300].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
