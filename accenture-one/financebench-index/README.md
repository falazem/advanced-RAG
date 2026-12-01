# FinanceBench index: chunks, embeddings and qrels

This folder holds a ready-to-use retrieval corpus for the 84 FinanceBench
open-sample filings, in two chunkings. Loading it skips both slow steps: the
roughly 5-hour Docling ingest and the roughly 1-hour CPU embedding.

| Folder | Chunking | Chunks | Size |
|---|---|---|---|
| `plain/` | `chunk_filing(strategy="plain", max_chars=1200)`, 200-character overlap. These are the exact vectors behind the `accenture-one/Faisal` baseline. | 41,322 | 76.5 MB |
| `table_aware/` | `chunk_filing(strategy="table_aware", max_chars=1200)`. A table is never split from its headers: a small table becomes one chunk with its section heading and caption, and a large one is split by rows, each part repeating the header rows. A split part's `start`/`end` is the whole table's span. | 53,773 | 96.6 MB |

Shared settings:
- Embedder: `BAAI/bge-small-en-v1.5`, 384 dimensions, L2-normalised, searched by
  exact dot product.
- Docling `table_structure` on, OCR off.
- FinanceBench commit pinned in each `manifest.json`.

## Use it

Use the repository venv (`uv sync` at the root).

```python
import sys; sys.path.insert(0, "accenture-one/financebench-index")
from load import load

index = load("plain")  # or "table_aware". This checks the SHA-256 of every file.

# Search every filing:
hits = index.retriever.retrieve("What was 3M's FY2018 capex?", k=10)
# Search within one filing (RI3's setting):
hits = index.retriever.retrieve("What was 3M's FY2018 capex?", k=10, scope="3M_2018_10K")

for h in hits:
    print(h.chunk_id, round(h.score, 4), sorted(index.pages[h.chunk_id]), h.text[:80])

index.qrels["financebench_id_03029"]  # relevant chunk ids for a FinanceBench question
index.chunks, index.by_id             # Chunk objects, with text and offsets
```

You can also query from the command line:

```bash
.venv/bin/python accenture-one/financebench-index/load.py plain "What was 3M's FY2018 capex?"
```

`index.retriever` is the package's `QdrantRetriever`, held in memory, so it
works anywhere the repo's code expects a dense retriever. Loading takes about
a minute. Most of that is hash checking and inserting the vectors. The query
encoder downloads from Hugging Face on first use.

## Contents of each folder

| File | Contents |
|---|---|
| `chunks.parquet` | One row per chunk in corpus order: `chunk_id` (`{doc_id}::{index:04d}`), `doc_id`, `text`, `start`/`end` character offsets into the Docling document, `embed_text` (null, meaning the text itself is what was embedded), `pages` (zero-based) |
| `collection/vectors.npy` | float32 matrix where row *i* is point *i*. This is the package's `export_collection` format. |
| `collection/points.jsonl` | Point *i*'s `key` (chunk id), `doc_id`, and offsets |
| `collection/collection.json` | Width, distance, qdrant-client version, and embedder metadata |
| `qrels.json` | For each of the 150 FinanceBench question ids, its relevant chunk ids. A chunk is relevant when it is in the gold filing **and** covers a gold page (RI3's rule). `uncovered` lists questions with no such chunk. |
| `manifest.json` | Chunk count, chunk-set digest, dataset commit, parser and library versions, repo commit, and the SHA-256 and size of every file |

`financebench_id_00382` is uncovered in `plain/`. Docling labelled the EBITDAR
table on page 13 of `MGMRESORTS_2022Q4_EARNINGS` as a picture, and with OCR off
that page has no text.

## Rebuild

`build_index.py` regenerates a folder. It needs the Docling ingest in the local
cache (`~/.cache/aieng-advanced-rag/ingestion/financebench`; see
`accenture-one/Faisal/README.md`) and reuses `accenture-one/Faisal/common.py`.
It checks two things before finishing:
- the exported index returns the same top 10 ids and scores as the live index
  on all 150 questions;
- for `plain`, the chunks and qrels match the Faisal baseline's.

```bash
.venv/bin/python -u accenture-one/financebench-index/build_index.py --strategy plain --force
.venv/bin/python -u accenture-one/financebench-index/build_index.py --strategy table_aware --force
```

**Rebuild sparingly.** Git keeps every committed version, so each rebuild adds
the full folder size to the repository again. The vector files are 50–100 MB:
GitHub warns above 50 MB, and its hard limit is 100 MB per file.

## Licence

These files are CC BY-NC 4.0 derivatives of FinanceBench. See
[ATTRIBUTION.md](ATTRIBUTION.md).
