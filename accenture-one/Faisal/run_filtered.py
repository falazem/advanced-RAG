#!/usr/bin/env python3
"""Run Dmitry's filtered end-to-end eval, writing to a copy under this folder.

Dmitry's ``config.OUT`` and ``config.CACHE`` point into ``../Dmitry/outputs``, whose
``scores.json`` files are committed. This wrapper redirects both before the eval
runs, so his results stay untouched:

* results go to ``outputs/filtered/rag_eval/<strategy>/<level>/``;
* the model-call cache goes to ``outputs/cache/filtered/`` (git-ignored), shared
  by every run, so plain and table-aware use the same parse of each question.

    python run_filtered.py run --strategy plain
    python run_filtered.py run --strategy table_aware
    python run_filtered.py compare --strategy table_aware   # against the unfiltered baseline
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DMITRY = HERE.parent / "Dmitry"
sys.path.insert(0, str(DMITRY))

import config  # noqa: E402  (Dmitry's config)

config.OUT = HERE / "outputs" / "filtered"
config.CACHE = HERE / "outputs" / "cache" / "filtered"
config.LATENCIES = config.CACHE / "latencies.json"
config.CACHE.mkdir(parents=True, exist_ok=True)


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in {"run", "compare"}:
        print(__doc__)
        return 2
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "run":
        from eval import run_rag_eval  # noqa: PLC0415

        return run_rag_eval.main(argv)
    from eval import compare_to_baseline  # noqa: PLC0415

    sys.argv = [sys.argv[0], *argv]
    return compare_to_baseline.main()


if __name__ == "__main__":
    sys.exit(main())
