#!/usr/bin/env python3
"""Phase B: the gold-page oracle, a 2 x 2 of prompt and reader model.

The reader is given FinanceBench's gold pages directly (Docling's per-page markdown, whole pages, in page
order) instead of retrieved chunks, so retrieval is perfect by construction. Four cells:

    B1  inline prompt (the baseline's INLINE_TEMPLATE)  x  gemini-3.5-flash-lite   <- today's reader
    B2  reasoning prompt (REASON_TEMPLATE, below)       x  gemini-3.5-flash-lite
    B3  inline prompt                                   x  gemini-3.8-flash
    B4  reasoning prompt                                x  gemini-3.8-flash

What it decides: the ceiling of each reader (correctness with perfect retrieval), how much of the false
"not stated" is the prompt (B2 - B1) and how much the model (B3 - B1), and so which reader every later phase
uses. Only the 150 answerables run; the reasoning prompt's effect on the nulls is measured in Phase C, where
the reader sees retrieved text.

Judging is the baseline's: ``judge_answers`` with ``gemini-3.8-flash``, abstentions counted wrong. For the
reasoning prompt the judge and the abstention check read only the final ``Answer:`` section, because the
library's abstention markers ("does not specify", ...) would misfire on a working section. B3 and B4 are
judged by the generator's own model; if they win, Phase C adds a judge from another family.

Writes ``outputs/oracle/<cell>/per_question.csv`` (git-ignored) and ``scores.json``, and
``outputs/oracle/summary.json`` with the paired tests. Every call is cached in ``outputs/cache/filtered/``.

    python run_oracle.py                 # all four cells
    python run_oracle.py --cells B1 B2   # a subset
    python run_oracle.py --limit 6       # smoke: 2 per question type, into outputs/oracle_smoke/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Dmitry"))

import config  # noqa: E402  (Dmitry's config: LLM client, pricing, spend cap)

config.CACHE = HERE / "outputs" / "cache" / "filtered"
config.LATENCIES = config.CACHE / "latencies.json"
config.CACHE.mkdir(parents=True, exist_ok=True)

from aieng.advanced_rag.evaluation.answers import AnswerCase, judge_answers  # noqa: E402
from aieng.advanced_rag.evaluation.citations import INLINE_TEMPLATE, parse_inline  # noqa: E402
from aieng.advanced_rag.graphrag.evidence import Evidence  # noqa: E402
from aieng.advanced_rag.graphrag.synthesis import build_prompt  # noqa: E402
from aieng.advanced_rag.provenance import Provenance  # noqa: E402

from common import require_full_corpus  # noqa: E402  (this folder's: the Docling page files)
from readers import REASON_TEMPLATE, final_answer, is_abstention  # noqa: E402

GOLDEN = HERE / "outputs" / "golden_answerable.jsonl"
FLASH_LITE, FLASH = "gemini-3.5-flash-lite", "gemini-3.8-flash"

CELLS: dict[str, tuple[str, str, int]] = {  # cell -> (prompt, model, max_tokens)
    "B1": ("inline", FLASH_LITE, 1024),
    "B2": ("reason", FLASH_LITE, 2048),
    "B3": ("inline", FLASH, 1024),
    "B4": ("reason", FLASH, 2048),
}
TEMPLATES = {"inline": INLINE_TEMPLATE, "reason": REASON_TEMPLATE}
def gold_pages(rows: list[dict[str, Any]]) -> dict[str, list[Evidence]]:
    """Whole gold pages per question, from Docling's ``pages/p###.md`` (pages are 0-based, as in the qrels)."""
    folders = require_full_corpus()
    out: dict[str, list[Evidence]] = {}
    for r in rows:
        ev = []
        for page in sorted(set(r["gold_pages"])):
            path = folders[r["doc_name"]] / "pages" / f"p{page:03d}.md"
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            ev.append(Evidence(text=text, provenance=Provenance(doc_id=r["doc_name"], chunk_id=f"{r['doc_name']}::p{page:03d}", page=page + 1)))
        out[r["query_id"]] = ev
    return out


def run_cell(cell: str, rows: list[dict[str, Any]], evidence: dict[str, list[Evidence]], out_dir: Path, workers: int) -> pd.DataFrame:
    prompt_kind, model, max_tokens = CELLS[cell]
    generator = config.LLM(model, max_tokens=max_tokens)
    prompts = {r["query_id"]: build_prompt(r["question"], evidence[r["query_id"]], TEMPLATES[prompt_kind], None) for r in rows}
    outcomes = dict(zip(prompts, generator.batch_checked(list(prompts.values()), label=f"oracle-{cell}"), strict=True))

    finals = {q: final_answer(prompt_kind, o.text or "") for q, o in outcomes.items()}
    abstained = {q: is_abstention(f) or parse_inline(q, f, evidence[q]).abstained for q, f in finals.items()}

    judge = config.LLM(config.JUDGE_MODEL, max_tokens=1024)
    cases = [AnswerCase(r["query_id"], r["question"], finals[r["query_id"]], r["golden_answer"], evidence[r["query_id"]]) for r in rows]
    verdicts = dict(zip([r["query_id"] for r in rows], judge_answers(cases, judge.completer(max_tokens=1024)), strict=True))

    recs = []
    for r in rows:
        q, o, v = r["query_id"], outcomes[r["query_id"]], verdicts[r["query_id"]]
        recs.append({
            "query_id": q, "question_type": r["question_type"], "n_gold_pages": len(set(r["gold_pages"])),
            "abstained": int(abstained[q]), "correct": int(bool(v and v.correct and not abstained[q])),
            "judge_failed": int(v is None), "judge_reason": v.reason if v else None,
            "prompt_tokens": o.usage.prompt_tokens, "completion_tokens": o.usage.completion_tokens,
            "cost_usd": config.priced(model, o.usage.prompt_tokens, o.usage.completion_tokens),
            "final_answer": finals[q], "raw": o.text or "",
        })
    df = pd.DataFrame(recs).set_index("query_id")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_question.csv")
    (out_dir / "scores.json").write_text(json.dumps({"cell": cell, "prompt": prompt_kind, "model": model, **summarise(df)}, indent=1) + "\n")
    generator.close() if hasattr(generator, "close") else None
    return df


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    def r4(x: float) -> float:
        return round(float(x), 4)

    out = {
        "n": len(df), "correctness": r4(df.correct.mean()), "correct": int(df.correct.sum()),
        "false_not_stated": r4(df.abstained.mean()),
        "wrong_answer_rate": r4(((df.abstained == 0) & (df.correct == 0)).mean()),
        "correct_on_attempted": r4(df[df.abstained == 0].correct.mean()) if (df.abstained == 0).any() else None,
        "judge_failed": int(df.judge_failed.sum()),
        "mean_prompt_tokens": round(float(df.prompt_tokens.mean())), "mean_completion_tokens": round(float(df.completion_tokens.mean())),
        "cost_per_question_usd": r4(df.cost_usd.dropna().mean()) if df.cost_usd.notna().any() else None,
        "by_type": {}, "by_pages": {},
    }
    for t, g in df.groupby("question_type"):
        out["by_type"][t] = {"n": len(g), "correctness": r4(g.correct.mean()), "false_not_stated": r4(g.abstained.mean())}
    for label, g in (("one_page", df[df.n_gold_pages == 1]), ("multi_page", df[df.n_gold_pages > 1])):
        out["by_pages"][label] = {"n": len(g), "correctness": r4(g.correct.mean()) if len(g) else None}
    return out


def paired(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    a, b = a.align(b, join="inner")
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": round(float(p), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", nargs="+", choices=tuple(CELLS), default=list(CELLS))
    ap.add_argument("--limit", type=int, default=None, help="smoke run: this many questions, spread over the types")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    base = HERE / "outputs" / "oracle"
    if args.limit:
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_type[r["question_type"]].append(r)
        per = max(1, args.limit // len(by_type))
        rows = [r for group in by_type.values() for r in group[:per]]
        base = HERE / "outputs" / "oracle_smoke"
    evidence = gold_pages(rows)
    empty = [q for q, ev in evidence.items() if not any(e.text.strip() for e in ev)]
    if empty:
        print(f"warning: {len(empty)} questions have no gold-page text: {empty[:5]}", file=sys.stderr)

    frames = {}
    for cell in args.cells:
        print(f"== {cell}: {CELLS[cell][0]} prompt, {CELLS[cell][1]}", flush=True)
        frames[cell] = run_cell(cell, rows, evidence, base / cell, args.workers)
        s = summarise(frames[cell])
        print(f"   correctness {s['correctness']} ({s['correct']}/{s['n']}), not stated {s['false_not_stated']}, "
              f"wrong {s['wrong_answer_rate']}, ${s['cost_per_question_usd']}/q", flush=True)

    summary: dict[str, Any] = {"cells": {c: {"prompt": CELLS[c][0], "model": CELLS[c][1], **summarise(f)} for c, f in frames.items()}, "paired": {}}
    for a, b, what in (("B1", "B2", "prompt, flash-lite"), ("B1", "B3", "model, inline"), ("B3", "B4", "prompt, flash"),
                       ("B2", "B4", "model, reasoning"), ("B1", "B4", "both")):
        if a in frames and b in frames:
            summary["paired"][f"{b}_vs_{a}"] = {"varies": what, "correct": paired(frames[a].correct, frames[b].correct),
                                                "attempted": paired(1 - frames[a].abstained, 1 - frames[b].abstained)}
    (base / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["paired"], indent=1))
    print(config.spend_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
