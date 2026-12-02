#!/usr/bin/env python3
"""Run Dmitry's filtered end-to-end eval, writing to a copy under this folder.

Dmitry's ``config.OUT`` and ``config.CACHE`` point into ``../Dmitry/outputs``, whose
``scores.json`` files are committed. This wrapper redirects both before the eval
runs, so his results stay untouched:

* results go to ``outputs/<out>/rag_eval/<strategy>/<level>/`` (``--out``, default ``filtered``);
* the model-call cache goes to ``outputs/cache/filtered/`` (git-ignored), shared
  by every run, so every arm uses the same parse of each question and re-runs are free;
* ``--dataset`` swaps the golden set (default: v1, ``outputs/golden_dataset.jsonl``).

    python run_filtered.py run --strategy plain
    python run_filtered.py run --strategy plain --dataset outputs/golden_dataset_v2.jsonl --out filtered_v2
    python run_filtered.py compare --strategy table_aware   # against the unfiltered baseline

Wrapper options go before the eval's own options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DMITRY = HERE.parent / "Dmitry"
sys.path.insert(0, str(DMITRY))

import config  # noqa: E402  (Dmitry's config)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False)
    ap.add_argument("command", choices=("run", "compare"))
    ap.add_argument("--out", default="filtered", help="output folder under outputs/")
    ap.add_argument("--dataset", type=Path, default=None, help="golden dataset jsonl")
    args, rest = ap.parse_known_args()

    config.OUT = HERE / "outputs" / args.out
    config.CACHE = HERE / "outputs" / "cache" / "filtered"
    config.LATENCIES = config.CACHE / "latencies.json"
    config.CACHE.mkdir(parents=True, exist_ok=True)
    if args.dataset is not None:
        config.GOLDEN = args.dataset.resolve()

    if args.command == "run":
        from eval import run_rag_eval  # noqa: PLC0415

        return run_rag_eval.main(rest)
    from eval import compare_to_baseline  # noqa: PLC0415

    sys.argv = [sys.argv[0], *rest]
    return compare_to_baseline.main()


if __name__ == "__main__":
    sys.exit(main())
