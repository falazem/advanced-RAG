import numpy as np
import pytest
from types import SimpleNamespace

pytest.importorskip("qdrant_client")

from aieng.advanced_rag.retrieval.stores import QdrantStore  # noqa: E402
from filtering import resolve  # noqa: E402
from helpers import meta  # noqa: E402
from schema import Parsed  # noqa: E402
from stamping import (  # noqa: E402
    StampedIndex, build_filter, check_consistency, chunk_payloads, filtered_search, stamp_store, verify,
)

TABLE = {"A_2018_10K": meta("A", 2018), "A_2019_10K": meta("A", 2019), "B_2018_10K": meta("B", 2018), "B_2023Q2_10Q": meta("B", 2023, "10-Q", 2)}
# two chunks per filing; the second chunk of each spans pages 1 and 2
CHUNK_DOCS = {f"{d}::{i}": d for d in TABLE for i in range(2)}
PAGES = {f"{d}::0": {0} for d in TABLE} | {f"{d}::1": {1, 2} for d in TABLE}


@pytest.fixture()
def store():
    keys = list(CHUNK_DOCS)
    vectors = np.eye(len(keys), len(keys) + 2, dtype=np.float32)
    s = QdrantStore(":memory:", collection="stamping-test")
    s.add(keys, vectors, [CHUNK_DOCS[k] for k in keys])
    stamp_store(s, chunk_payloads(CHUNK_DOCS, PAGES, TABLE))
    s.matrix = vectors  # not `vectors`: that is a method on QdrantStore
    return s


def stamped_index(store):
    index = SimpleNamespace(retriever=SimpleNamespace(vectors=store), qrels={})
    return StampedIndex(index, TABLE, CHUNK_DOCS, chunk_payloads(CHUNK_DOCS, PAGES, TABLE))


def test_payload_carries_filing_fields_and_pages():
    p = chunk_payloads(CHUNK_DOCS, PAGES, TABLE)["B_2023Q2_10Q::1"]
    assert p["company"] == "B" and p["fiscal_year"] == 2023 and p["doc_type"] == "10-Q" and p["fiscal_quarter"] == 2
    assert p["pages"] == [1, 2] and p["first_page"] == 1 and p["doc_id"] == "B_2023Q2_10Q"


def test_a_chunk_of_an_unknown_filing_is_an_error_not_a_silent_gap():
    with pytest.raises(KeyError):
        chunk_payloads({"X::0": "X_2020_10K"}, {}, TABLE)


def test_stamp_reaches_every_point_and_keeps_the_librarys_own_fields(store):
    got = store.client.retrieve("stamping-test", list(range(len(CHUNK_DOCS))), with_payload=True)
    assert all(r.payload.get("company") and "pages" in r.payload for r in got)
    assert {r.payload["key"] for r in got} == set(CHUNK_DOCS)


def test_a_point_with_no_payload_is_an_error(store):
    with pytest.raises(KeyError):
        stamp_store(store, {})


def test_filter_uses_only_the_fields_resolve_kept(store):
    parsed = Parsed(company="A", fiscal_year=2012)  # no such year: resolve drops it
    result = resolve(parsed, TABLE)
    assert result.used == ("company",) and result.dropped == ("fiscal_year",)
    assert len(build_filter(parsed, result.used).must) == 1
    assert check_consistency(store, parsed, result, CHUNK_DOCS)[1] == 4  # both A filings, two chunks each


def test_filtered_search_only_returns_matching_chunks(store):
    parsed = Parsed(company="B", fiscal_year=2018)
    hits = filtered_search(store, store.matrix[0], 10, parsed, resolve(parsed, TABLE))
    assert {k.split("::")[0] for k, _ in hits} == {"B_2018_10K"} and len(hits) == 2


def test_no_stated_field_means_no_filter(store):
    parsed = Parsed()
    result = resolve(parsed, TABLE)
    assert build_filter(parsed, result.used) is None
    assert len(filtered_search(store, store.matrix[0], 20, parsed, result)) == len(CHUNK_DOCS)


def test_ties_break_on_chunk_id(store):
    zero = np.zeros(store.matrix.shape[1], dtype=np.float32)  # every chunk scores 0: all tie
    parsed = Parsed(company="A")
    hits = filtered_search(store, zero, 4, parsed, resolve(parsed, TABLE))
    assert [k for k, _ in hits] == sorted(k for k, _ in hits)


@pytest.mark.parametrize("parsed", [
    Parsed(), Parsed(company="A"), Parsed(company="A", fiscal_year=2019), Parsed(company="B", fiscal_year=2023, fiscal_quarter=2),
    Parsed(company="A", fiscal_year=2012), Parsed(company="B", fiscal_quarter=2, doc_type="10-Q"), Parsed(company="Ghost"),
])
def test_store_filter_agrees_with_the_filings_table(store, parsed):
    ok, in_store, in_table = check_consistency(store, parsed, resolve(parsed, TABLE), CHUNK_DOCS)
    assert ok, (in_store, in_table)


def test_verify_passes_on_a_correctly_stamped_store(store):
    report = verify(stamped_index(store))
    assert report.ok and report.unstamped == 0 and report.points == len(CHUNK_DOCS)


def test_verify_catches_a_drifted_stamp_and_an_unstamped_chunk(store):
    store.client.set_payload("stamping-test", {"company": "Z"}, points=[0])
    assert not verify(stamped_index(store)).ok
    store.client.delete_payload("stamping-test", keys=["company"], points=[1])
    assert verify(stamped_index(store)).unstamped == 1
