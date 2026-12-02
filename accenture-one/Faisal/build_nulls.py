#!/usr/bin/env python3
"""Step 2: 50 near-miss unanswerable questions over the 84 FinanceBench filings.

Adapts ``evaluation/synthetic/nulls.py`` and
``implementations/agent_native_retrieval/build_near_miss_nulls.py``. Each null
starts from one FinanceBench question (the seed) and changes the one detail that
makes the corpus answer it:

* ``wrong_fiscal_year`` (17). Code picks the year: the company's latest filing
  period in the corpus plus 2 or 3. An earlier year could still be answered
  from a later 10-K's multi-year tables, so it is avoided. The LLM only
  rewrites the question for that year.
* ``unreported_line_item`` (17). The LLM reads the seed and its gold page text
  and asks for a plausible metric this company does not report (net interest
  margin for 3M, same-store sales for Boeing).
* ``nonexistent_segment`` (16). The LLM reads the company's segment text and
  invents a plausible segment it does not have.

Verification is the CRUMQs check (``filters.corpus_answers``, which
``nulls.check_null`` runs): the judge reads the union of the unscoped dense
top 10, the dense top 10 within the company's filings, and the BM25 top 10
within the company's filings, and a candidate is kept only on
``answered == "no"``. Rejections are logged with the judge's reason.

The open sample covers 32 companies, so seeds are stratified to cover all 32.

    python build_nulls.py
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Any

from common import (
    GOLDEN_ANSWERABLE,
    GOLDEN_DATASET,
    GOLDEN_NULLS,
    JUDGE_MODEL,
    K,
    LLM,
    OUT,
    Corpus,
    bm25_retriever,
    dense_retriever,
    document_information,
    load_corpus,
    read_jsonl,
    search_within,
    spend_report,
    write_jsonl,
)

from aieng.advanced_rag.evaluation.synthetic.filters import corpus_answers
from aieng.advanced_rag.evaluation.synthetic.llm import parse_json
from aieng.advanced_rag.evaluation.synthetic.probe import Hit


QUOTA = {"wrong_fiscal_year": 17, "unreported_line_item": 17, "nonexistent_segment": 16}
PREFIX = {"wrong_fiscal_year": "wfy", "unreported_line_item": "uli", "nonexistent_segment": "nxs"}
SEED = 20261201
MAX_ROUNDS = 4

SYSTEM = (
    "You write realistic financial-analyst questions about SEC filings that a given "
    "document collection does not answer. Reply with one JSON object and nothing else."
)

YEAR_PROMPT = """Rewrite this analyst question about {company} so it asks about fiscal year {year} instead of the period it asks about now.

Original question: {question}

Rules:
- Change only the period. Keep the company, the metric, the wording, and any instruction about which statement to use.
- If the question spans several periods (a change from FY2019 to FY2021, a three-year average), shift every period by the same number of years so the latest one is FY{year}.
- If the question asks about a quarter, keep the quarter and change its fiscal year to {year}.
- If the question names no period, add "in FY{year}" where it reads naturally.
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "changed": "what you changed, in a few words"}}"""

LINE_ITEM_PROMPT = """Here is an analyst question about {company}'s {doc_name} filing, with the page text that answers it.

Question: {question}

Page text (excerpt):
{evidence}

Write a new question in the same style about the same company and the same period that asks for a specific, plausible-sounding financial metric or line item that {company} does NOT report, because it does not fit its business model or industry. Examples of the idea: net interest margin for an industrial manufacturer, same-store sales for an aircraft maker, combined ratio for a software company, revenue per available room for a chipmaker.

Rules:
- The metric must sound like something an analyst could ask; not absurd, not a trick.
- It must not be derivable from the page text or from standard financial statements (so not revenue, net income, capex, cash, debt, margins, ratios of those).
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "metric": "the metric", "changed": "what you changed, in a few words", "why_unreported": "one sentence"}}"""

SEGMENT_PROMPT = """Here is an analyst question about {company}'s {doc_name} filing, and text from the company's filings describing its business and segments.

Question: {question}

Filing text (excerpts):
{evidence}

Write a new question in the same style about the same company and the same period that asks about a business segment, division, or reporting unit that {company} does NOT have. Invent a segment name that sounds plausible for this company (a natural adjacent business) but is not one of its actual segments or divisions in the text above.

Rules:
- Ask for a concrete figure or fact about that segment (its revenue, operating income, growth, or headcount).
- The segment must not be a renamed or partial version of a real segment in the text.
- Do not mention any document, filing, or source.

Return JSON: {{"question": "...", "segment": "the invented segment", "actual_segments": ["the real segments you saw"], "changed": "what you changed, in a few words"}}"""

SEGMENT_QUERY = "reportable segments business segments segment information net sales by segment"

_FILLER = re.compile(r"\b(document|filing|10-?k|source|passage)s?\b", re.I)


def normalise(text: str) -> str:
    """Return a question folded for duplicate detection."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class Companies:
    """Filings per company and each company's latest period in the corpus."""

    def __init__(self, corpus: Corpus) -> None:
        info = document_information()
        self.filings: dict[str, list[str]] = defaultdict(list)
        self.latest: dict[str, int] = {}
        for doc in sorted(corpus.by_doc):
            company = info[doc]["company"]
            self.filings[company].append(doc)
            self.latest[company] = max(self.latest.get(company, 0), int(info[doc]["doc_period"]))


def stratified_seeds(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Return seeds round-robin over companies, each company's questions shuffled."""
    by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_company[row["company"]].append(row)
    companies = sorted(by_company)
    rng.shuffle(companies)
    for items in by_company.values():
        rng.shuffle(items)
    order: list[dict[str, Any]] = []
    while any(by_company.values()):
        for company in companies:
            if by_company[company]:
                order.append(by_company[company].pop())
    return order


def generation_prompt(
    kind: str, seed: dict[str, Any], corpus: Corpus, companies: Companies, dense: Any, rng: random.Random
) -> tuple[str, dict[str, Any]]:
    """Return the generator prompt for one candidate and the code-chosen target."""
    company = seed["company"]
    if kind == "wrong_fiscal_year":
        year = companies.latest[company] + rng.choice((2, 3))
        return YEAR_PROMPT.format(company=company, year=year, question=seed["question"]), {"target_year": year}
    gold_text = corpus.page_text(seed["doc_name"], seed["gold_pages"], limit=3500)
    if kind == "unreported_line_item":
        evidence = gold_text or "\n".join(seed["evidence_texts"])[:3500]
        return LINE_ITEM_PROMPT.format(
            company=company, doc_name=seed["doc_name"], question=seed["question"], evidence=evidence
        ), {}
    segment_hits = search_within(dense, f"{company} {SEGMENT_QUERY}", companies.filings[company], k=4)
    evidence = "\n\n---\n\n".join([gold_text[:1500], *(e.text[:1200] for e in segment_hits)])
    return SEGMENT_PROMPT.format(
        company=company, doc_name=seed["doc_name"], question=seed["question"], evidence=evidence
    ), {}


def verifier_hits(question: str, company: str, corpus: Corpus, companies: Companies, dense: Any, bm25: Any) -> list[Hit]:
    """Return the union of the three result sets the plan names, deduplicated."""
    filings = companies.filings[company]
    sets = [
        dense.retrieve(question, k=K, scope=None),
        search_within(dense, question, filings, k=K),
        search_within(bm25, question, filings, k=K),
    ]
    seen: set[str] = set()
    hits: list[Hit] = []
    for results in sets:
        for evidence in results:
            if evidence.chunk_id in seen:
                continue
            seen.add(evidence.chunk_id)
            hits.append(Hit(corpus.by_id[evidence.chunk_id], float(evidence.score or 0.0), len(hits) + 1))
    return hits


def main(argv: list[str] | None = None) -> int:
    """Generate, verify, and select the 50 nulls."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--oversample", type=float, default=1.8, help="candidates per needed null, per round")
    args = parser.parse_args(argv)

    rng = random.Random(SEED)
    answerable = read_jsonl(GOLDEN_ANSWERABLE)
    known = {normalise(r["question"]) for r in answerable}
    corpus = load_corpus()
    companies = Companies(corpus)
    dense = dense_retriever(corpus)
    bm25 = bm25_retriever(corpus)
    judge = LLM(JUDGE_MODEL, max_tokens=1024)

    seeds = stratified_seeds(answerable, rng)
    cursor = {kind: i * 7 for i, kind in enumerate(QUOTA)}  # offset so types use different seeds first
    used: dict[str, set[str]] = {kind: set() for kind in QUOTA}
    accepted: dict[str, list[dict[str, Any]]] = {kind: [] for kind in QUOTA}
    rejected: list[dict[str, Any]] = []
    seen_questions: set[str] = set(known)

    for round_no in range(1, MAX_ROUNDS + 1):
        needed = {k: QUOTA[k] - len(accepted[k]) for k in QUOTA}
        if all(v <= 0 for v in needed.values()):
            break
        plan: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
        for kind, need in needed.items():
            want = 0 if need <= 0 else int(need * args.oversample) + 1
            while want > 0 and len(used[kind]) < len(seeds):
                seed = seeds[cursor[kind] % len(seeds)]
                cursor[kind] += 1
                if seed["query_id"] in used[kind]:
                    continue
                used[kind].add(seed["query_id"])
                prompt, target = generation_prompt(kind, seed, corpus, companies, dense, rng)
                plan.append((kind, seed, prompt, target))
                want -= 1
        print(f"round {round_no}: generating {len(plan)} candidates ({dict(Counter(p[0] for p in plan))})")
        outcomes = judge.batch([p[2] for p in plan], system=SYSTEM, label="null-gen")

        candidates: list[dict[str, Any]] = []
        for (kind, seed, _prompt, target), outcome in zip(plan, outcomes, strict=True):
            payload = parse_json(outcome.text or "") if outcome.ok else {}
            question = str(payload.get("question") or "").strip()
            record = {
                "null_type": kind,
                "seed_query_id": seed["query_id"],
                "seed_question": seed["question"],
                "company": seed["company"],
                "doc_name": seed["doc_name"],
                "question": question,
                "changed": str(payload.get("changed") or "")[:200],
                "target": {**target, **{k: payload[k] for k in ("metric", "segment", "actual_segments", "why_unreported") if k in payload}},
                "round": round_no,
            }
            reason = None
            if not question:
                reason = f"generator returned no question ({outcome.error!r})" if not outcome.ok else "generator returned no question"
            elif normalise(question) in seen_questions:
                reason = "duplicates a FinanceBench question or an earlier candidate"
            elif _FILLER.search(question) and "10-K" not in seed["question"] and "10K" not in seed["question"]:
                reason = "mentions a document or source"
            elif kind == "wrong_fiscal_year" and str(target["target_year"]) not in question and f"{target['target_year'] % 100:02d}" not in question:
                reason = f"rewrite does not name FY{target['target_year']}"
            if reason:
                rejected.append({**record, "rejected_at": "generation", "reason": reason})
                continue
            seen_questions.add(normalise(question))
            candidates.append(record)

        hit_sets = [verifier_hits(c["question"], c["company"], corpus, companies, dense, bm25) for c in candidates]
        verdicts = []

        def checker(system: str, prompt: str) -> str:
            return judge(prompt, system=system)

        # The verifier prompts are independent; send them as one batch through the
        # same cache by pre-warming, then read each verdict through corpus_answers.
        from aieng.advanced_rag.evaluation.synthetic.filters import NULL_PROMPT, NULL_SYSTEM, render_excerpts

        warm = [
            NULL_PROMPT.format(question=c["question"], passages=render_excerpts([h.chunk.text for h in hits], max_chars=1300))
            for c, hits in zip(candidates, hit_sets, strict=True)
        ]
        judge.batch(warm, system=NULL_SYSTEM, label="null-verify")
        for candidate, hits in zip(candidates, hit_sets, strict=True):
            try:
                verdict = corpus_answers(checker, candidate["question"], hits)
            except Exception as error:  # noqa: BLE001 - one failed check is one rejected candidate
                verdict = {"answered": "error", "passage": None, "reason": repr(error)[:300]}
            verdicts.append(verdict)

        for candidate, hits, verdict in zip(candidates, hit_sets, verdicts, strict=True):
            candidate["verification"] = {
                "answered": verdict["answered"],
                "passage": verdict["passage"],
                "answering_chunk": hits[verdict["passage"] - 1].chunk.chunk_id
                if isinstance(verdict["passage"], int) and 0 < verdict["passage"] <= len(hits)
                else None,
                "reason": verdict["reason"],
                "passages": len(hits),
                "chunk_ids": [h.chunk.chunk_id for h in hits],
                "checker": JUDGE_MODEL,
            }
            if verdict["answered"] == "no":
                accepted[candidate["null_type"]].append(candidate)
            else:
                rejected.append({**candidate, "rejected_at": "verification", "reason": verdict["reason"]})
        print(
            f"round {round_no}: passed {sum(1 for v in verdicts if v['answered'] == 'no')}/{len(candidates)}; "
            f"accepted so far {({k: len(v) for k, v in accepted.items()})}"
        )

    # Select to the quota, preferring companies used least so far.
    company_use: Counter[str] = Counter()
    nulls: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    for kind, quota in QUOTA.items():
        pool = list(accepted[kind])
        chosen: list[dict[str, Any]] = []
        while pool and len(chosen) < quota:
            pool.sort(key=lambda c: (company_use[c["company"]], c["round"]))
            pick = pool.pop(0)
            chosen.append(pick)
            company_use[pick["company"]] += 1
        overflow.extend(pool)
        for candidate in chosen:
            nulls.append(
                {
                    "query_id": f"null_{PREFIX[kind]}_{candidate['seed_query_id'].rsplit('_', 1)[-1]}",
                    "question": candidate["question"],
                    "golden_answer": "",
                    "is_answerable": False,
                    "null_type": kind,
                    "seed_query_id": candidate["seed_query_id"],
                    "seed_question": candidate["seed_question"],
                    "company": candidate["company"],
                    "doc_name": candidate["doc_name"],
                    "changed": candidate["changed"],
                    "target": candidate["target"],
                    "verification": candidate["verification"],
                }
            )
    for candidate in overflow:
        rejected.append({**candidate, "rejected_at": "selection", "reason": "verified, but over quota"})

    counts = Counter(n["null_type"] for n in nulls)
    write_jsonl(OUT / "null_candidates_rejected.jsonl", rejected)
    assert counts == Counter(QUOTA), f"type split {dict(counts)} != {QUOTA}; see null_candidates_rejected.jsonl"
    assert len(nulls) == sum(QUOTA.values())
    assert len({n["query_id"] for n in nulls}) == len(nulls), "null ids collide"
    assert not {normalise(n["question"]) for n in nulls} & known, "a null duplicates a FinanceBench question"
    write_jsonl(GOLDEN_NULLS, nulls)

    combined = [
        {**row, "null_type": None, "seed_query_id": None} for row in answerable
    ] + [
        {
            "query_id": n["query_id"],
            "question": n["question"],
            "golden_answer": "",
            "justification": f"Near-miss null ({n['null_type']}): {n['changed']}",
            "company": n["company"],
            "doc_name": None,
            "doc_type": None,
            "doc_period": n["target"].get("target_year"),
            "gics_sector": None,
            "question_type": "null",
            "question_reasoning": n["null_type"],
            "gold_pages": [],
            "evidence_texts": [],
            "is_answerable": False,
            "null_type": n["null_type"],
            "seed_query_id": n["seed_query_id"],
        }
        for n in nulls
    ]
    write_jsonl(GOLDEN_DATASET, combined)
    generation_rejects = sum(1 for r in rejected if r["rejected_at"] == "generation")
    verification_rejects = sum(1 for r in rejected if r["rejected_at"] == "verification")
    print(
        f"wrote {len(nulls)} nulls {dict(counts)} over {len({n['company'] for n in nulls})} companies; "
        f"rejected {generation_rejects} at generation, {verification_rejects} at verification, "
        f"{len(overflow)} over quota; combined dataset {len(combined)} rows"
    )
    print(spend_report())
    judge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
