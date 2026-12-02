"""Stamp every chunk with its filing's fields and its pages, and filter on them in the store.

``metadata.py`` holds the one table of filing fields. This module copies those fields onto every chunk's
payload in the vector store, plus the pages the chunk covers, so that:

* the store itself can filter (``company == 3M AND fiscal_year == 2018``) with no Python-side join from
  chunk to filing, which is what a larger corpus needs;
* page-level fields (and later statement type or section heading) live on the chunk, where filing-level
  fields cannot reach;
* a retrieved chunk carries its filing and page with it, for citations and the reader's source labels.

The filing table stays the single source of truth. Stamps are derived from it, so they cannot drift:
``check_consistency`` proves the store's own filter and the table agree.

The library's ``QdrantStore.add`` writes only ``key`` and ``doc_id``, and ``load_collection`` rebuilds through
``add``, so extra fields are lost when the index is loaded. Stamping therefore runs after every load, in
place, and never re-embeds: ``open_stamped_index`` is the one place that does both.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from pydantic import BaseModel

import config
from filtering import LEVEL_FIELDS, FilterResult, resolve
from schema import Parsed


#: The filing fields copied onto each chunk. ``sector`` is stored but never filtered on.
STAMP_FIELDS = ("company", "fiscal_year", "doc_type", "fiscal_quarter", "filing_date", "sector")
_UPSERT_BATCH = 2000


def chunk_payloads(
    chunk_docs: Mapping[str, str],
    pages: Mapping[str, Iterable[int]],
    table: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return the payload to stamp on each chunk: its filing's fields and the pages it covers.

    ``chunk_docs`` maps chunk id to filing, ``pages`` maps chunk id to the zero-based pages it covers, and
    ``table`` maps filing to its fields. A chunk whose filing is missing from the table raises ``KeyError``,
    because a chunk with no stamp would silently fall out of every filter.
    """
    out: dict[str, dict[str, Any]] = {}
    for chunk_id, doc_id in chunk_docs.items():
        if doc_id not in table:
            raise KeyError(f"chunk {chunk_id}: filing {doc_id!r} is not in the filings table")
        covered = sorted(int(p) for p in pages.get(chunk_id, ()))
        out[chunk_id] = {
            "doc_id": doc_id,
            **{name: table[doc_id].get(name) for name in STAMP_FIELDS},
            "pages": covered,
            "first_page": covered[0] if covered else None,
        }
    return out


def stamp_store(store: Any, payloads: Mapping[str, Mapping[str, Any]]) -> int:
    """Write payloads onto the store's points, in place. Returns how many points were stamped.

    ``store.keys`` gives each point's chunk id in point-id order. A chunk with no payload raises ``KeyError``.
    Chunks of one filing that cover the same pages share a payload, so they are set in one call.
    """
    keys = list(store.keys)
    groups: dict[tuple[str, tuple[int, ...]], list[int]] = defaultdict(list)
    for point_id, key in enumerate(keys):
        payload = payloads[key]
        groups[(payload["doc_id"], tuple(payload["pages"]))].append(point_id)
    for point_ids in groups.values():
        payload = dict(payloads[keys[point_ids[0]]])
        for start in range(0, len(point_ids), _UPSERT_BATCH):
            store.client.set_payload(collection_name=store.collection, payload=payload, points=point_ids[start : start + _UPSERT_BATCH])
    return len(keys)


def build_filter(parsed: Parsed, used: Sequence[str]) -> Any | None:
    """Return the store filter for the fields a ``FilterResult`` kept, or ``None`` for no filter."""
    from qdrant_client import models  # noqa: PLC0415 - qdrant is an optional extra

    conditions = [
        models.FieldCondition(key=name, match=models.MatchValue(value=getattr(parsed, name)))
        for name in used
        if getattr(parsed, name) is not None
    ]
    return models.Filter(must=conditions) if conditions else None


def filtered_search(
    store: Any, vector: Sequence[float], k: int, parsed: Parsed, result: FilterResult, *, overfetch: int = 5
) -> list[tuple[str, float]]:
    """Return the top ``k`` ``(chunk_id, score)`` under the filter ``result`` chose.

    ``resolve`` decides which fields to apply, using the filings table, and the store applies them on the chunk
    stamps. Ties break on chunk id, as in the library's own search, so a run reproduces. A little more than
    ``k`` is fetched so a tie across the cut is ordered by id.
    """
    response = store.client.query_points(
        collection_name=store.collection, query=list(vector), limit=k + overfetch,
        query_filter=build_filter(parsed, result.used), with_payload=False,
    )
    keys = list(store.keys)
    ranked = sorted(((keys[p.id], float(p.score)) for p in response.points), key=lambda hit: (-hit[1], hit[0]))
    return ranked[:k]


def check_consistency(store: Any, parsed: Parsed, result: FilterResult, chunk_docs: Mapping[str, str]) -> tuple[bool, int, int]:
    """Check the store's filter against the filings table.

    The chunks the store matches must be exactly the chunks of the filings ``resolve`` chose. Returns
    ``(agree, in_store, in_table)``. A disagreement means a chunk is unstamped or a stamp has drifted.
    """
    chosen = set(result.doc_ids)
    in_table = sum(1 for doc_id in chunk_docs.values() if doc_id in chosen)
    in_store = int(store.client.count(collection_name=store.collection, count_filter=build_filter(parsed, result.used), exact=True).count)
    return in_store == in_table, in_store, in_table


class Retrieval(NamedTuple):
    """What a question's search returned: the filter it ran under, and the ranked chunks."""

    result: FilterResult
    hits: list[tuple[str, float]]


@dataclass
class StampedIndex:
    """The team's index, loaded and stamped, with what retrieval and scoring need.

    ``index`` is the loader's object (``retriever``, ``chunks``, ``by_id``, ``pages``, ``qrels``,
    ``manifest``), ``table`` is the filings table, ``chunk_docs`` maps chunk id to filing, and ``payloads`` is
    what was stamped on each chunk. It is a handle on loaded objects, not data, so it is a dataclass.
    """

    index: Any
    table: dict[str, dict[str, Any]]
    chunk_docs: dict[str, str]
    payloads: dict[str, dict[str, Any]]

    @property
    def retriever(self) -> Any:
        """The dense retriever."""
        return self.index.retriever

    @property
    def store(self) -> Any:
        """The Qdrant store, whose points carry the stamps."""
        return self.index.retriever.vectors

    @property
    def qrels(self) -> dict[str, set[str]]:
        """Question id to relevant chunk ids (RI3's rule); empty for an uncovered question."""
        return self.index.qrels

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed questions the way the index's queries are embedded."""
        embedder = self.retriever.embedder
        return getattr(embedder, "encode_queries", embedder.encode)(list(texts))

    def retrieve(self, parsed: Parsed, vector: Sequence[float], level: str = "full", k: int = config.K) -> Retrieval:
        """Resolve the filter at ``level`` and search under it."""
        result = resolve(parsed, self.table, allowed=LEVEL_FIELDS[level])
        return Retrieval(result, filtered_search(self.store, vector, k, parsed, result))

    def rerank(self, reranker: Any, question: str, hits: Sequence[tuple[str, float]], k: int) -> list[tuple[str, float]]:
        """Reorder ``(chunk_id, score)`` candidates with a cross-encoder and keep the top ``k``, scored by the cross-encoder.

        Ties break on chunk id so a run reproduces.
        """
        scores = reranker.score(question, [self.index.by_id[key].text for key, _ in hits])
        return sorted(((key, score) for (key, _), score in zip(hits, scores, strict=True)), key=lambda hit: (-hit[1], hit[0]))[:k]

    def evidence(self, hits: Sequence[tuple[str, float]]) -> list[Any]:
        """Turn ranked ``(chunk_id, score)`` hits into passages with text and provenance."""
        return self.retriever.store.rank(list(hits))


def open_stamped_index(strategy: str = "plain") -> StampedIndex:
    """Load the committed index, stamp every chunk, and return it ready to filter.

    It takes about 20 seconds, most of it hash-checking and inserting the vectors. Nothing is embedded.
    """
    if str(config.INDEX_DIR) not in sys.path:
        sys.path.insert(0, str(config.INDEX_DIR))
    from load import load  # noqa: PLC0415 - the team's loader, in accenture-one/financebench-index

    index = load(strategy)
    table = config.load_filings()
    chunk_docs = {c.chunk_id: c.doc_id for c in index.chunks}
    payloads = chunk_payloads(chunk_docs, index.pages, table)
    stamp_store(index.retriever.vectors, payloads)
    return StampedIndex(index, table, chunk_docs, payloads)


class VerifyReport(BaseModel):
    """The result of checking the stamps."""

    points: int
    chunks_expected: int
    unstamped: int
    filings_with_wrong_count: dict[str, tuple[int, int]]
    filter_probes: int
    filter_disagreements: list[tuple[dict[str, Any], int, int]]

    @property
    def ok(self) -> bool:
        """True only if every check passed."""
        return self.points == self.chunks_expected and not (self.unstamped or self.filings_with_wrong_count or self.filter_disagreements)


def verify(stamped: StampedIndex) -> VerifyReport:
    """Check the stamps.

    Every chunk must be stamped, each filing must hold the chunks it should, and the store's own filter must
    agree with the filings table on a probe for every company, filing, and filing-with-type, plus a relaxing
    probe and an empty one.
    """
    store, table, chunk_docs = stamped.store, stamped.table, stamped.chunk_docs
    points = store.client.scroll(store.collection, limit=len(chunk_docs) + 1, with_payload=True)[0]
    stored: dict[str, int] = defaultdict(int)
    for point in points:
        stored[point.payload.get("doc_id")] += 1
    expected: dict[str, int] = defaultdict(int)
    for doc_id in chunk_docs.values():
        expected[doc_id] += 1

    probes = [Parsed(company=c) for c in sorted({m["company"] for m in table.values()})]
    for meta in table.values():
        probes.append(Parsed(company=meta["company"], fiscal_year=meta["fiscal_year"]))
        probes.append(Parsed(company=meta["company"], fiscal_year=meta["fiscal_year"], doc_type=meta["doc_type"]))
    probes += [Parsed(company=next(iter(table.values()))["company"], fiscal_year=2012), Parsed()]  # relaxes; empty
    disagreements = []
    for parsed in probes:
        agree, in_store, in_table = check_consistency(store, parsed, resolve(parsed, table), chunk_docs)
        if not agree:
            disagreements.append((parsed.stated(), in_store, in_table))
    return VerifyReport(
        points=len(points), chunks_expected=len(chunk_docs),
        unstamped=sum(1 for p in points if "company" not in p.payload),
        filings_with_wrong_count={d: (stored[d], n) for d, n in expected.items() if stored[d] != n},
        filter_probes=len(probes), filter_disagreements=disagreements,
    )
