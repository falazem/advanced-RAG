"""Phase D: what the reader sees, built from the ranked chunks of a filtered search.

Retrieval is unchanged (the filter, then dense search over chunks). Only the context changes:

* ``chunks``: the top ``n`` chunks, as the baseline does (``n = 10``); ``n = 20`` is the control arm that
  shows whether more chunks do what whole pages do at a similar size;
* ``pages``: the pages the top ``n`` chunks lie on (``n = 5``), whole, from Docling's ``pages/p###.md`` (the
  markdown keeps tables whole), de-duplicated and ordered by their best chunk's score;
* ``pages_next``: the same, plus the page after each, for tables that cross a page break;
* ``hybrid``: ``pages_next`` for the top ``n`` chunks, then the next ``HYBRID_EXTRA`` chunks whose pages are not
  already shown. Phase D found pages win metrics-generated questions (whole tables) and 20 chunks win
  domain-relevant and novel-generated ones (breadth), and the two arms were right on different questions.

A page source carries the id of its best-scoring retrieved chunk, so a citation of it still scores against
the chunk qrels (a chunk on a gold page of the gold filing is relevant), and its citation label names the
filing and the 1-based page. A character cap (``max_chars``, about 10k tokens) stops at a whole page.

The retrieval run the scorer sees stays the top 10 chunks, so failure@10 and MRR are comparable across arms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from aieng.advanced_rag.graphrag.evidence import Evidence
from aieng.advanced_rag.provenance import Provenance

MODES = ("chunks", "pages", "pages_next", "hybrid")
DEFAULT_N = {"chunks": 10, "pages": 5, "pages_next": 5, "hybrid": 5}
HYBRID_EXTRA = 10
MAX_CHARS = 40_000  # about 10k tokens of page markdown


@lru_cache(maxsize=1)
def _folders() -> Mapping[str, Path]:
    from common import require_full_corpus  # noqa: PLC0415 - this folder's corpus helper

    return require_full_corpus()


@lru_cache(maxsize=8192)
def page_text(doc_id: str, page: int) -> str | None:
    """One page of a filing (0-based, as the chunk stamps), or None when the page file does not exist."""
    path = _folders()[doc_id] / "pages" / f"p{page:03d}.md"
    return path.read_text(encoding="utf-8") if path.is_file() else None


def page_evidence(
    hits: Sequence[tuple[str, float]], chunk_pages: Mapping[str, Sequence[int]], *, n: int, next_page: bool,
    max_chars: int = MAX_CHARS,
) -> list[Evidence]:
    """Whole pages for the top ``n`` chunks, best first, with the following page when ``next_page``."""
    best: dict[tuple[str, int], tuple[float, str]] = {}  # (doc, page) -> (score, chunk id), first seen = best
    order: list[tuple[str, int]] = []
    for chunk_id, score in hits[:n]:
        doc = chunk_id.split("::")[0]
        pages = list(chunk_pages.get(chunk_id, ()))
        wanted = pages + ([max(pages) + 1] if next_page and pages else [])
        for page in wanted:
            key = (doc, int(page))
            if key not in best:
                best[key] = (score, chunk_id)
                order.append(key)
    out: list[Evidence] = []
    used = 0
    for doc, page in order:
        text = page_text(doc, page)
        if not text or not text.strip():
            continue
        if out and used + len(text) > max_chars:
            break
        score, chunk_id = best[(doc, page)]
        out.append(Evidence(text=text, provenance=Provenance(doc_id=doc, chunk_id=chunk_id, page=page + 1), score=score))
        used += len(text)
    return out


STATEMENT_MAX_CHARS = 30_000  # cap on the statement router's added pages (``statements.py``)


def statement_evidence(
    wanted: Sequence[tuple[str, int]], on_screen: set[tuple[str, int]], page_chunk: Mapping[tuple[str, int], str],
    max_chars: int = STATEMENT_MAX_CHARS,
) -> list[Evidence]:
    """Whole statement pages not already shown. Each carries a chunk id on that page, so citations still score."""
    out: list[Evidence] = []
    used = 0
    for doc, page in wanted:
        if (doc, page) in on_screen or (doc, page) not in page_chunk:
            continue
        text = page_text(doc, page)
        if not text or not text.strip() or (out and used + len(text) > max_chars):
            continue
        out.append(Evidence(text=text, provenance=Provenance(doc_id=doc, chunk_id=page_chunk[(doc, page)], page=page + 1), score=0.0))
        used += len(text)
    return out


def build_context(stamped: Any, hits: Sequence[tuple[str, float]], mode: str, n: int,
                  statements: Sequence[tuple[str, int]] = (), page_chunk: Mapping[tuple[str, int], str] | None = None) -> list[Evidence]:
    """The reader's sources for one question. ``statements`` are (filing, 0-based page) pairs to add after the pages."""
    if mode == "chunks":
        return stamped.evidence(list(hits[:n]))
    pages = {cid: stamped.payloads[cid]["pages"] for cid, _ in hits}
    shown = page_evidence(hits, pages, n=n, next_page=mode in ("pages_next", "hybrid"))
    if statements and page_chunk is not None:
        shown = shown + statement_evidence(statements, {(e.provenance.doc_id, e.provenance.page - 1) for e in shown}, page_chunk)
    if mode != "hybrid":
        return shown
    on_screen = {(e.provenance.doc_id, e.provenance.page - 1) for e in shown}
    extra = [(cid, sc) for cid, sc in hits[n:]
             if not all((cid.split("::")[0], p) in on_screen for p in pages.get(cid, ()))][:HYBRID_EXTRA]
    return shown + stamped.evidence(extra)
