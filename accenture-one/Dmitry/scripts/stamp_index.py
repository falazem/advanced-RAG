"""Optional check: stamp the team's committed index and verify the stamps.

Loads ``accenture-one/financebench-index/<strategy>`` (hash-checked), stamps every chunk with its
filing's fields and pages in place, and checks that:

* every chunk is stamped and each filing holds the number of chunks it should;
* the store's own filter agrees with the filings table on a probe for every company and filing.

Nothing is saved: stamping happens on every load (``stamping.open_stamped_index``), because the loader
rebuilds the store from the export and drops everything but ``key`` and ``doc_id``, so every script stamps on
load and nothing here is a required step. Run it to confirm the stamps after the index or the filings table
changes. About 1.5 minutes, no model calls.

    python -m scripts.stamp_index                      # plain
    python -m scripts.stamp_index --strategy table_aware
"""

from __future__ import annotations

import argparse
import sys
import time

import config
from stamping import open_stamped_index, verify


def main() -> int:
    """Load, stamp, verify, and report."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=config.STRATEGIES, default="plain")
    args = ap.parse_args()

    print(f"1. loading the {args.strategy} index (hash-checked) and stamping in place")
    began = time.perf_counter()
    stamped = open_stamped_index(args.strategy)
    print(f"   {len(stamped.index.chunks)} chunks from {len(stamped.table)} filings in {time.perf_counter() - began:.1f}s, no re-embedding")
    print("2. verifying")
    report = verify(stamped)
    print(f"   points {report.points}, chunks expected {report.chunks_expected}, unstamped {report.unstamped}, filter probes {report.filter_probes}")
    if report.filings_with_wrong_count:
        print(f"   WRONG COUNTS (stored, expected): {report.filings_with_wrong_count}")
    for item in report.filter_disagreements[:5]:
        print(f"   FILTER DISAGREES: {item}")
    print("\nRESULT:", "stamping verified" if report.ok else "PROBLEM: see above")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
