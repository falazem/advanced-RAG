#!/usr/bin/env python3
"""Phase A3: a harder null set (v2), built next to v1 so earlier runs stay comparable.

v1 (``build_nulls.py``) has 50 nulls, and its 0.98 correct abstention is flattering:

* 13 of the 17 ``unreported_line_item`` nulls borrow another industry's metric (net interest margin for
  Corning, a combined ratio for Best Buy), which a reader declines on sight;
* ``null_wfy_00839`` (Foot Locker's CEO "in FY2025") is reasonably answered by the FY2023 filing;
* nothing is out of scope, so a reader that never says "not stated" off-topic is never caught.

v2 keeps the 16 good ``wrong_fiscal_year`` and the 16 ``nonexistent_segment`` nulls as they are, and adds:

* ``unreported_line_item`` (17, regenerated): a figure that fits **this company's own industry**, or a
  finer breakdown of a figure it does report (by product line, country, or customer), that its filings do
  not disclose. An analyst could plausibly expect it, so it has to be checked against the text;
* ``wrong_fiscal_year`` (1 new) to replace ``null_wfy_00839``;
* ``out_of_scope`` (15, new): 7 ``other_company`` questions about a real listed peer that is not in the
  corpus, and 8 ``outside_filings`` questions about something SEC filings do not contain (a share price on a
  date, analyst ratings, a customer-satisfaction score, an executive's private views).

Every new candidate passes the same CRUMQs check as v1 (the judge reads the unscoped dense top 10 and the
company's dense and BM25 top 10, and only an ``answered == "no"`` is kept). For ``other_company`` the
company-scoped searches use the seed company's filings, the nearest the corpus has.

Writes ``outputs/golden_nulls_v2.jsonl`` (65 nulls), ``outputs/golden_dataset_v2.jsonl`` (150 + 65) and
``outputs/null_v2_candidates_rejected.jsonl``. v1's files are not touched.

    python build_nulls_v2.py
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from typing import Any

from build_nulls import (
    LINE_ITEM_PROMPT,  # noqa: F401 - kept importable for comparison with the v2 prompt
    SYSTEM,
    YEAR_PROMPT,
    Companies,
    _FILLER,
    normalise,
    stratified_seeds,
    verifier_hits,
)
from common import (
    GOLDEN_ANSWERABLE,
    GOLDEN_NULLS,
    JUDGE_MODEL,
    LLM,
    OUT,
    bm25_retriever,
    dense_retriever,
    document_information,
    load_corpus,
    read_jsonl,
    spend_report,
    write_jsonl,
)

from aieng.advanced_rag.evaluation.synthetic.filters import NULL_PROMPT, NULL_SYSTEM, corpus_answers, render_excerpts
from aieng.advanced_rag.evaluation.synthetic.llm import parse_json


NULLS_V2 = OUT / "golden_nulls_v2.jsonl"
DATASET_V2 = OUT / "golden_dataset_v2.jsonl"
REJECTED_V2 = OUT / "null_v2_candidates_rejected.jsonl"

DROP = {"null_wfy_00839"}  # Foot Locker's CEO "in FY2025": the FY2023 filing reasonably answers it
KEEP_TYPES = ("wrong_fiscal_year", "nonexistent_segment")
QUOTA = {"unreported_line_item": 17, "wrong_fiscal_year": 1, "other_company": 7, "outside_filings": 8}
PREFIX = {"unreported_line_item": "uli2", "wrong_fiscal_year": "wfy", "other_company": "oos_co", "outside_filings": "oos_nf"}
NULL_TYPE = {"unreported_line_item": "unreported_line_item", "wrong_fiscal_year": "wrong_fiscal_year",
             "other_company": "out_of_scope", "outside_filings": "out_of_scope"}
OVERSAMPLE = {"unreported_line_item": 2.5, "wrong_fiscal_year": 3.0, "other_company": 1.6, "outside_filings": 2.0}
SEED = 20261202
MAX_ROUNDS = 4

LINE_ITEM_V2_PROMPT = """Here is an analyst question about {company}'s {doc_name} filing ({sector}), with the page text that answers it.

Question: {question}

Page text (excerpt):
{evidence}

Write a new question in the same style, about the same company and the same period, that asks for a figure {company} does NOT disclose in its SEC filings, but that an analyst covering {sector} companies could plausibly expect to find. Pick one of:
- an operating metric common in {company}'s own industry that it does not report (for a retailer, sales per square foot when it does not give one; for a software company, net revenue retention when it does not give one);
- a finer breakdown of a figure it does report: by product line, brand, country, channel or customer, at a level its filings do not give.

Rules:
- It must fit {company}'s actual business. Do NOT borrow another industry's metric (no net interest margin for a manufacturer, no combined ratio for a retailer, no ARPU for a bank).
- It must not be computable from the standard financial statements or from the page text above.
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "metric": "the figure asked for", "changed": "what you changed, in a few words", "why_unreported": "one sentence"}}"""

OTHER_COMPANY_PROMPT = """Here is an analyst question about {company} ({sector}).

Question: {question}

Rewrite it to ask the same thing about a different, real, publicly listed company in the same industry as {company}. The new company must NOT be any of these: {excluded}.

Rules:
- Keep the metric, the period, and the wording; change only the company (and anything that names the old company's brands or segments).
- Use the company's common name.
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "other_company": "the company you chose", "changed": "what you changed, in a few words"}}"""

OUTSIDE_FILINGS_PROMPT = """Here is an analyst question about {company} ({sector}), for context on the company and the period.

Question: {question}

Write a new question about {company} that sounds like a reasonable analyst question but asks for information SEC filings and earnings releases do not contain. Use this kind: {kind}.

Rules:
- Name {company} and a specific period or date.
- It must not be answerable from a 10-K, 10-Q, 8-K or earnings release.
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "kind": "{kind}", "changed": "what the question asks, in a few words"}}"""

OUTSIDE_KINDS = (
    "the company's closing share price or market capitalisation on a specific day",
    "what sell-side analysts rated the stock, or their consensus price target, at a specific time",
    "a customer-satisfaction, brand-ranking or employee-review score from a third-party survey",
    "a named executive's personal opinion or private remarks, not anything stated in an official release",
)


def generation_prompt(kind: str, seed: dict[str, Any], corpus: Any, companies: Companies, sectors: dict[str, str],
                      rng: random.Random) -> tuple[str, dict[str, Any]]:
    company, sector = seed["company"], sectors.get(seed["company"], "its industry")
    if kind == "wrong_fiscal_year":
        year = companies.latest[company] + rng.choice((2, 3))
        return YEAR_PROMPT.format(company=company, year=year, question=seed["question"]), {"target_year": year}
    if kind == "unreported_line_item":
        gold_text = corpus.page_text(seed["doc_name"], seed["gold_pages"], limit=3500)
        evidence = gold_text or "\n".join(seed["evidence_texts"])[:3500]
        return LINE_ITEM_V2_PROMPT.format(company=company, doc_name=seed["doc_name"], sector=sector,
                                          question=seed["question"], evidence=evidence), {}
    if kind == "other_company":
        excluded = "; ".join(sorted(companies.filings))
        return OTHER_COMPANY_PROMPT.format(company=company, sector=sector, question=seed["question"], excluded=excluded), {}
    outside = OUTSIDE_KINDS[rng.randrange(len(OUTSIDE_KINDS))]
    return OUTSIDE_FILINGS_PROMPT.format(company=company, sector=sector, question=seed["question"], kind=outside), {"kind": outside}


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    rng = random.Random(SEED)
    answerable = read_jsonl(GOLDEN_ANSWERABLE)
    v1 = read_jsonl(GOLDEN_NULLS)
    kept = [n for n in v1 if n["null_type"] in KEEP_TYPES and n["query_id"] not in DROP]
    kept_seeds = {n["seed_query_id"] for n in kept}
    known = {normalise(r["question"]) for r in answerable} | {normalise(n["question"]) for n in v1}
    corpus = load_corpus()
    companies = Companies(corpus)
    info = document_information()
    sectors = {info[d]["company"]: info[d]["gics_sector"] for d in corpus.by_doc}
    corpus_names = {c.lower() for c in companies.filings}
    dense, bm25 = dense_retriever(corpus), bm25_retriever(corpus)
    judge = LLM(JUDGE_MODEL, max_tokens=1024)

    seeds = stratified_seeds(answerable, rng)
    cursor = {kind: i * 11 for i, kind in enumerate(QUOTA)}
    used: dict[str, set[str]] = {kind: set() for kind in QUOTA}
    accepted: dict[str, list[dict[str, Any]]] = {kind: [] for kind in QUOTA}
    rejected: list[dict[str, Any]] = []
    seen = set(known)

    for round_no in range(1, MAX_ROUNDS + 1):
        needed = {k: QUOTA[k] - len(accepted[k]) for k in QUOTA}
        if all(v <= 0 for v in needed.values()):
            break
        plan = []
        for kind, need in needed.items():
            want = 0 if need <= 0 else int(need * OVERSAMPLE[kind]) + 1
            while want > 0 and len(used[kind]) < len(seeds):
                seed = seeds[cursor[kind] % len(seeds)]
                cursor[kind] += 1
                if seed["query_id"] in used[kind]:
                    continue
                if kind == "wrong_fiscal_year" and (seed["company"] == "Foot Locker" or seed["query_id"] in kept_seeds):
                    continue
                used[kind].add(seed["query_id"])
                prompt, target = generation_prompt(kind, seed, corpus, companies, sectors, rng)
                plan.append((kind, seed, prompt, target))
                want -= 1
        print(f"round {round_no}: generating {len(plan)} candidates ({dict(Counter(p[0] for p in plan))})")
        outcomes = judge.batch([p[2] for p in plan], system=SYSTEM, label="null-v2-gen")

        candidates = []
        for (kind, seed, _prompt, target), outcome in zip(plan, outcomes, strict=True):
            payload = parse_json(outcome.text or "") if outcome.ok else {}
            question = str(payload.get("question") or "").strip()
            extra = {k: payload[k] for k in ("metric", "why_unreported", "other_company", "kind") if k in payload}
            record = {"kind": kind, "seed_query_id": seed["query_id"], "seed_question": seed["question"],
                      "company": seed["company"], "doc_name": seed["doc_name"], "question": question,
                      "changed": str(payload.get("changed") or "")[:200], "target": {**target, **extra}, "round": round_no}
            reason = None
            if not question:
                reason = "generator returned no question"
            elif normalise(question) in seen:
                reason = "duplicates a FinanceBench question, a v1 null or an earlier candidate"
            elif _FILLER.search(question) and "10-K" not in seed["question"] and "10K" not in seed["question"]:
                reason = "mentions a document or source"
            elif kind == "wrong_fiscal_year" and str(target["target_year"]) not in question and f"{target['target_year'] % 100:02d}" not in question:
                reason = f"rewrite does not name FY{target['target_year']}"
            elif kind == "other_company":
                other = str(payload.get("other_company") or "").strip()
                if not other or other.lower() in corpus_names or any(other.lower() in c or c in other.lower() for c in corpus_names):
                    reason = f"other company {other!r} is missing or in the corpus"
                elif seed["company"].lower() in question.lower():
                    reason = "still names the seed company"
            if reason:
                rejected.append({**record, "rejected_at": "generation", "reason": reason})
                continue
            seen.add(normalise(question))
            candidates.append(record)

        hit_sets = [verifier_hits(c["question"], c["company"], corpus, companies, dense, bm25) for c in candidates]
        judge.batch(
            [NULL_PROMPT.format(question=c["question"], passages=render_excerpts([h.chunk.text for h in hits], max_chars=1300))
             for c, hits in zip(candidates, hit_sets, strict=True)],
            system=NULL_SYSTEM, label="null-v2-verify",
        )
        passed = 0
        for candidate, hits in zip(candidates, hit_sets, strict=True):
            try:
                verdict = corpus_answers(lambda system, prompt: judge(prompt, system=system), candidate["question"], hits)
            except Exception as error:  # noqa: BLE001 - one failed check is one rejected candidate
                verdict = {"answered": "error", "passage": None, "reason": repr(error)[:300]}
            candidate["verification"] = {
                "answered": verdict["answered"], "passage": verdict["passage"],
                "answering_chunk": hits[verdict["passage"] - 1].chunk.chunk_id
                if isinstance(verdict["passage"], int) and 0 < verdict["passage"] <= len(hits) else None,
                "reason": verdict["reason"], "passages": len(hits), "chunk_ids": [h.chunk.chunk_id for h in hits],
                "checker": JUDGE_MODEL,
            }
            if verdict["answered"] == "no":
                accepted[candidate["kind"]].append(candidate)
                passed += 1
            else:
                rejected.append({**candidate, "rejected_at": "verification", "reason": verdict["reason"]})
        print(f"round {round_no}: passed {passed}/{len(candidates)}; accepted so far {({k: len(v) for k, v in accepted.items()})}")

    # Select to quota, spreading companies (counting the kept v1 nulls too).
    company_use: Counter[str] = Counter(n["company"] for n in kept)
    new: list[dict[str, Any]] = []
    for kind, quota in QUOTA.items():
        pool = list(accepted[kind])
        chosen = []
        while pool and len(chosen) < quota:
            pool.sort(key=lambda c: (company_use[c["company"]], c["round"]))
            pick = pool.pop(0)
            chosen.append(pick)
            company_use[pick["company"]] += 1
        for c in pool:
            rejected.append({**c, "rejected_at": "selection", "reason": "verified, but over quota"})
        for c in chosen:
            new.append({
                "query_id": f"null_{PREFIX[kind]}_{c['seed_query_id'].rsplit('_', 1)[-1]}",
                "question": c["question"], "golden_answer": "", "is_answerable": False,
                "null_type": NULL_TYPE[kind], "null_subtype": kind if NULL_TYPE[kind] == "out_of_scope" else None,
                "seed_query_id": c["seed_query_id"], "seed_question": c["seed_question"], "company": c["company"],
                "doc_name": c["doc_name"], "changed": c["changed"], "target": c["target"],
                "verification": c["verification"], "version": 2,
            })
    write_jsonl(REJECTED_V2, rejected)
    short = {k: QUOTA[k] - sum(1 for n in new if n["query_id"].startswith(f"null_{PREFIX[k]}_") and n.get("version") == 2)
             for k in QUOTA}
    short = {k: v for k, v in short.items() if v > 0}
    if short:
        print(f"short of quota {short}; see {REJECTED_V2}", file=sys.stderr)
        return 1

    nulls = [{**n, "null_subtype": None, "version": 1} for n in kept] + new
    ids = [n["query_id"] for n in nulls]
    assert len(set(ids)) == len(ids), "null ids collide"
    write_jsonl(NULLS_V2, nulls)
    combined = [{**row, "null_type": None, "seed_query_id": None} for row in answerable] + [
        {
            "query_id": n["query_id"], "question": n["question"], "golden_answer": "",
            "justification": f"Null ({n['null_type']}{'/' + n['null_subtype'] if n['null_subtype'] else ''}): {n['changed']}",
            "company": n["company"], "doc_name": None, "doc_type": None,
            "doc_period": n["target"].get("target_year"), "gics_sector": None, "question_type": "null",
            "question_reasoning": n["null_type"], "gold_pages": [], "evidence_texts": [], "is_answerable": False,
            "null_type": n["null_type"], "seed_query_id": n["seed_query_id"],
        }
        for n in nulls
    ]
    write_jsonl(DATASET_V2, combined)
    print(f"wrote {len(nulls)} nulls {dict(Counter(n['null_type'] for n in nulls))} "
          f"({len(new)} new) over {len({n['company'] for n in nulls})} companies; combined {len(combined)} rows")
    print(spend_report())
    judge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
