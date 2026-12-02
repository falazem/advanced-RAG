"""Regenerate the filings table, ``data/filings.json``. It is committed, so this is rarely needed.

Run it only when the document-information file or the stamping rules in ``metadata.py`` change. It needs
``financebench-document-information.jsonl`` in the shared corpora cache, which a fresh clone does not have.

Stamps each of the 84 filings the questions cite with company, fiscal year, document type, quarter,
filing date and sector. Fields come from the filing's name, cross-checked against the
document-information file (see ``metadata.py``). Anything the name does not state stays empty.

    python -m scripts.build_filings_table

Exits 1 and lists every problem if a filing disagrees with the file or has an unknown type.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import config
from aieng.advanced_rag.corpora.financebench import PDF_SHA256
from metadata import build_table, load_info


def main() -> int:
    """Build the table for the 84 filings the questions cite, and report what is missing."""
    info, conflicts = load_info(config.DOCUMENT_INFORMATION)
    table, problems = build_table(sorted(PDF_SHA256), info, conflicts)
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.FILINGS.write_text(json.dumps({k: v.model_dump() for k, v in table.items()}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(table)} filings, {len({m.company for m in table.values()})} companies -> {config.FILINGS}")
    print("doc types:", dict(Counter(m.doc_type for m in table.values())))
    print("fiscal years:", dict(sorted(Counter(m.fiscal_year for m in table.values()).items())))
    print(f"with quarter: {sum(m.fiscal_quarter is not None for m in table.values())}, "
          f"with filing date: {sum(m.filing_date is not None for m in table.values())}")
    for problem in problems:
        print("PROBLEM:", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
