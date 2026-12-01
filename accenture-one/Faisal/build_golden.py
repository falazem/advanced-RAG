#!/usr/bin/env python3
"""Step 1: the 150 answerable FinanceBench questions as a golden set, plus qrels.

Reads the pinned annotation file directly, because ``load_queries`` drops the
company, the justification, and the full-page evidence. ``parse_queries`` still
validates every row (evidence present, evidence in the cited filing).

Writes
------
outputs/golden_answerable.jsonl, outputs/golden_answerable.csv
    150 rows: query_id, question, golden_answer, justification, company,
    doc_name, doc_type, doc_period, question_type, question_reasoning,
    gold_pages (zero-based), evidence_texts, is_answerable=true.
outputs/qrels.json
    Query id to relevant chunk ids: a chunk of the gold filing that covers a
    gold page. RI3's definition, so the scores are comparable.

    python build_golden.py
"""

from __future__ import annotations

import csv
import json
import sys

from common import (
    GOLDEN_ANSWERABLE,
    OUT,
    QRELS,
    document_information,
    load_corpus,
    open_source_path,
    qrels_for,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)

from aieng.advanced_rag.corpora.financebench import (
    FINANCEBENCH_COMMIT,
    PDF_SHA256,
    fetch_financebench,
    parse_queries,
)


def verify_pdfs() -> None:
    """Re-hash every cached filing PDF against its pinned digest."""
    paths = fetch_financebench()
    bad = [name for name, path in paths.pdfs.items() if sha256_file(path) != PDF_SHA256[name]]
    assert not bad, f"PDF digests differ from the pins: {bad}"
    assert len(paths.pdfs) == len(PDF_SHA256) == 84, len(paths.pdfs)
    print(f"verified {len(paths.pdfs)} PDF digests")


def build_rows() -> list[dict]:
    """Join the raw annotations to filing metadata, validated by ``parse_queries``."""
    source = open_source_path()
    lines = source.read_text(encoding="utf-8").splitlines()
    parsed = {q.query_id: q for q in parse_queries(lines)}
    info = document_information()
    rows = []
    for raw in read_jsonl(source):
        query = parsed[raw["financebench_id"]]
        meta = info[raw["doc_name"]]
        rows.append(
            {
                "query_id": query.query_id,
                "question": query.question,
                "golden_answer": query.answer,
                "justification": raw.get("justification") or "",
                "company": raw["company"],
                "doc_name": query.doc_id,
                "doc_type": meta.get("doc_type"),
                "doc_period": meta.get("doc_period"),
                "gics_sector": meta.get("gics_sector"),
                "question_type": query.category,
                "question_reasoning": query.reasoning,
                "gold_pages": list(query.gold_pages),
                "evidence_texts": list(query.evidence_texts),
                "is_answerable": True,
            }
        )
    return rows


def main() -> int:
    """Build and check the answerable set and its judgments."""
    verify_pdfs()
    rows = build_rows()
    assert len(rows) == 150, len(rows)
    assert len({r["query_id"] for r in rows}) == 150
    assert all(r["doc_name"] in PDF_SHA256 for r in rows), "a question cites an unpinned filing"

    corpus = load_corpus()
    qrels = {r["query_id"]: sorted(qrels_for(corpus, r["doc_name"], r["gold_pages"])) for r in rows}
    # A question is uncovered when no chunk lies on its gold page, e.g. Docling
    # labelled the page's table as a picture (no text without OCR). It stays in
    # the golden set and is listed, as build_filing_slice does; score_retrieval
    # skips it and run_baseline also reports a strict all-150 figure.
    uncovered = sorted(q for q, chunks in qrels.items() if not chunks)
    if uncovered:
        print(f"WARNING: {len(uncovered)} question(s) with no relevant chunk: {uncovered}")
    assert len(uncovered) <= 3, f"too many uncovered questions, parse looks wrong: {uncovered}"

    write_jsonl(GOLDEN_ANSWERABLE, rows)
    with (OUT / "golden_answerable.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in row.items()}
            )
    write_json(
        QRELS,
        {
            "definition": "chunk in the gold filing whose pages intersect the gold pages (RI3)",
            "dataset_commit": FINANCEBENCH_COMMIT,
            "chunks_sha256": corpus.digest,
            "chunks": len(corpus.chunks),
            "uncovered": uncovered,
            "qrels": qrels,
        },
    )
    sizes = sorted(len(v) for v in qrels.values())
    print(
        f"wrote {len(rows)} answerable rows; {len(corpus.chunks)} chunks over "
        f"{len(corpus.by_doc)} filings; relevant chunks per question: "
        f"min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}; uncovered: {len(uncovered)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
