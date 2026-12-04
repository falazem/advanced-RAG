"""Export the FinanceBench chunks, embeddings and qrels for one chunking strategy.

Usage (from the repository root)::

    .venv/bin/python -u accenture-one/financebench-index/build_index.py --strategy plain
    .venv/bin/python -u accenture-one/financebench-index/build_index.py --strategy table_aware

Writes ``<strategy>/``:

- ``chunks.parquet``: one row per chunk (id, filing, text, offsets, pages).
- ``collection/``: the dense index in the package's portable export format
  (``vectors.npy`` float32, ``points.jsonl``, ``collection.json``), which
  ``QdrantRetriever.load`` reads back.
- ``qrels.json``: question id to relevant chunk ids (RI3's page rule).
- ``manifest.json``: provenance and the SHA-256 of every file.

This is a build-time script. It needs the Docling ingest in the local cache and
reuses ``accenture-one/Faisal/common.py``, so the plain export uses the exact
vectors the Faisal baseline ran on (cache hit, no re-embedding). Colleagues
only need ``load.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Faisal"))

import common  # noqa: E402
from common import (  # noqa: E402
    EMBEDDER,
    GOLDEN_ANSWERABLE,
    MAX_CHARS,
    QRELS,
    dense_retriever,
    load_corpus,
    qrels_for,
    read_jsonl,
    sha256_file,
)

sys.path.insert(0, str(HERE))
from load import FORMAT, chunk_digest, load  # noqa: E402

STRATEGIES = ("plain", "table_aware")


def write_chunks(path: Path, corpus: common.Corpus) -> None:
    """Write every chunk, in corpus order, as zstd Parquet."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    chunks = corpus.chunks
    table = pa.table(
        {
            "chunk_id": pa.array([c.chunk_id for c in chunks], pa.string()),
            "doc_id": pa.array([c.doc_id for c in chunks], pa.string()),
            "text": pa.array([c.text for c in chunks], pa.string()),
            "start": pa.array([c.start for c in chunks], pa.int64()),
            "end": pa.array([c.end for c in chunks], pa.int64()),
            "embed_text": pa.array([c.embed_text for c in chunks], pa.string()),
            "pages": pa.array([sorted(corpus.pages[c.chunk_id]) for c in chunks], pa.list_(pa.int32())),
        }
    )
    pq.write_table(table, path, compression="zstd", compression_level=9)


def git_commit() -> str | None:
    """Return the repository HEAD, for provenance."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    """Build one strategy's folder and check it loads back identically."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--force", action="store_true", help="replace an existing folder")
    args = parser.parse_args()
    began = time.time()

    out = HERE / args.strategy
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to rebuild it")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    corpus = load_corpus(args.strategy)
    print(f"{args.strategy}: {len(corpus.chunks)} chunks over {len(corpus.by_doc)} filings")
    dense = dense_retriever(corpus, args.strategy)

    write_chunks(out / "chunks.parquet", corpus)
    dense.save(out / "collection")

    rows = read_jsonl(GOLDEN_ANSWERABLE)
    qrels = {r["query_id"]: sorted(qrels_for(corpus, r["doc_name"], r["gold_pages"])) for r in rows}
    uncovered = sorted(q for q, ids in qrels.items() if not ids)
    if args.strategy == "plain":
        baseline = json.loads(QRELS.read_text())
        assert baseline["chunks_sha256"] == corpus.digest, "plain chunks differ from the Faisal baseline"
        assert baseline["qrels"] == qrels, "plain qrels differ from the Faisal baseline"
    (out / "qrels.json").write_text(
        json.dumps(
            {
                "definition": "chunk in the gold filing whose pages intersect the gold pages (RI3)",
                "uncovered": uncovered,
                "qrels": qrels,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    files = sorted(p for p in out.rglob("*") if p.is_file())
    manifest = {
        "format": FORMAT,
        "strategy": args.strategy,
        "max_chars": MAX_CHARS,
        "embedder": EMBEDDER,
        "distance": "dot (vectors L2-normalised)",
        "chunks": len(corpus.chunks),
        "filings": len(corpus.by_doc),
        "chunks_sha256": chunk_digest(corpus.chunks),
        "qrels_questions": len(qrels),
        "qrels_uncovered": uncovered,
        "dataset": "FinanceBench open sample",
        "dataset_commit": common.FINANCEBENCH_COMMIT,
        "parser_version": common.PARSER_VERSION,
        "versions": {
            name: version(name)
            for name in ("docling", "sentence-transformers", "torch", "qdrant-client", "pyarrow", "numpy")
        },
        "repo_commit": git_commit(),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {
            str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files
        },
    }
    assert manifest["chunks_sha256"] == corpus.digest
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    # Round trip: the exported index must rank exactly as the live one does.
    loaded = load(args.strategy)
    for row in rows:
        live = [(e.chunk_id, e.score) for e in dense.retrieve(row["question"], k=10)]
        back = [(e.chunk_id, e.score) for e in loaded.retriever.retrieve(row["question"], k=10)]
        assert live == back, f"round trip differs on {row['query_id']}"
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(
        f"wrote {out.relative_to(HERE.parent.parent)}: {total / 1e6:.1f} MB; "
        f"round trip identical on {len(rows)} questions; uncovered {uncovered}; {time.time() - began:.0f}s"
    )
    for name, info in manifest["files"].items():
        print(f"  {name:28} {info['bytes'] / 1e6:7.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
