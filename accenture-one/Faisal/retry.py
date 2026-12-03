#!/usr/bin/env python3
"""Step 2: a retrieval retry before "not stated".

The reasoning reader often declines with a working that names what it could not find ("the FY2019 inventory
figure is not in the sources"). In the reference run 21 answerables are declined, 9 of them with the evidence
retrieved. When a first answer is an abstention (the eval's own check), this module:

1. asks ``gemini-3.5-flash-lite`` (one call, cached) for up to ``MAX_QUERIES`` search queries, each naming one
   figure, line item, table or fact the working says is missing; none, and the abstention stands;
2. searches with each query (dense top 50 in the filtered filings, kept to the filing of the first search's top
   chunk, reordered by the cross-encoder against the query), fuses the rankings by RRF, and adds the whole pages of the best chunks whose pages are not already in
   the context (up to ``EXTRA_PAGES`` pages, ``MAX_CHARS`` characters);
3. answers once more with the original context plus those pages. That answer is final, abstention or not.

It applies to every abstention, null questions included, so the null guard measures what the retry costs. The
scored top 10 (failure@10, MRR) is the first search, so retrieval metrics stay comparable; the judges, RAGAS and
the citation checks see the extended context. ``retry.jsonl`` beside the run and ``scores.json["retry"]`` record
each retry: the queries, the pages added, whether a gold page was among them, and the answer before and after.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MODEL = "gemini-3.5-flash-lite"
MAX_QUERIES = 3
EXTRA_PAGES = 3
MAX_CHARS = 20_000
PER_QUERY = 20  # dense hits per query before fusion

PROMPT = """A reader tried to answer a question from a company filing and said the answer is not stated in its
sources. Its working, below, may say which figures or facts it could not find.

Question: {question}

Reader's working:
<<<
{working}
>>>

Write up to {n} short search queries, each for one specific figure, line item, table or fact that the working
says is missing or that the question needs and the working did not find. Name the company and the period in
each query, in the words a filing would use (for example "Kraft Heinz inventories December 28, 2019 balance
sheet"). Return [] if the working names nothing specific.

Return one JSON object, no other text: {{"queries": [...]}}
"""

STATE: dict[str, Any] = {"records": {}}


def register(stamped: Any, parsed: dict[str, Any], level: str, questions: list[Any], evidence: dict[str, list[Any]],  # noqa: ANN401
             top_doc: dict[str, str], rerank: str | None = None, strategy: str = "plain") -> None:
    """Called by the patched ``retrieve_all``: what a retry needs to search and to rebuild a prompt.

    ``top_doc`` is the filing of each question's top-ranked chunk: the retry searches only that filing (the first
    search ranks the gold filing first for nearly every question, while the filter often keeps several filings of
    the company, and an unrestricted retry drifted to the wrong one). ``rerank`` reorders each query's dense pool
    with the cross-encoder, scored against the retry query.
    """
    STATE.update(stamped=stamped, parsed=parsed, level=level, questions={q.query_id: q for q in questions}, evidence=evidence,
                 top_doc=top_doc, rerank=rerank, strategy=strategy)


POOL = 50  # dense hits per query before the filing restriction and reranking


def _search(stamped: Any, qid: str, query: str) -> list[str]:  # noqa: ANN401
    """One retry query: dense top ``POOL`` in the filtered filings, kept to the top filing, reranked, best ``PER_QUERY``."""
    hits = [c for c, _ in stamped.retrieve(STATE["parsed"][qid], stamped.encode([query])[0], STATE["level"], k=POOL).hits]
    doc = STATE["top_doc"].get(qid)
    hits = [c for c in hits if doc is None or c.split("::")[0] == doc]
    if STATE.get("rerank") and hits:
        if "reranker" not in STATE:
            from retrieval_lab import CachedReranker  # noqa: PLC0415

            STATE["reranker"] = CachedReranker(STATE["rerank"], STATE["strategy"])
            STATE["texts"] = {c.chunk_id: c.text for c in stamped.index.chunks}
        scores = STATE["reranker"].score(f"{qid}#retry:{query}", query, [(c, STATE["texts"][c]) for c in hits])
        hits = sorted(hits, key=lambda c: (-scores[c], c))
    return hits[:PER_QUERY]


def shown_pages(stamped: Any, sources: list[Any]) -> set[tuple[str, int]]:  # noqa: ANN401
    """(filing, 0-based page) of every source: a page source names its page, a chunk source its chunk's pages."""
    out: set[tuple[str, int]] = set()
    for e in sources:
        if e.provenance.page is not None:
            out.add((e.provenance.doc_id, e.provenance.page - 1))
        else:
            out.update((e.provenance.doc_id, int(p)) for p in stamped.payloads.get(e.provenance.chunk_id, {}).get("pages", ()))
    return out


def install(module: Any, config: Any) -> None:  # noqa: ANN401
    """Make ``config.LLM`` retry abstentions after the eval's ``generate`` batch."""
    base = config.LLM

    class RetryLLM(base):  # type: ignore[misc, valid-type]
        def batch_checked(self, prompts, *, system=None, max_tokens=None, label=""):  # noqa: ANN001, ANN202
            outcomes = super().batch_checked(prompts, system=system, max_tokens=max_tokens, label=label)
            if label != "generate" or "stamped" not in STATE:
                return outcomes
            return _retry(module, config, base, self, list(prompts), list(outcomes), max_tokens)

    config.LLM = RetryLLM
    print(f"retry: on abstention, up to {MAX_QUERIES} queries, {EXTRA_PAGES} extra pages", flush=True)


def _retry(module: Any, config: Any, base: Any, generator: Any, prompts: list[str], outcomes: list[Any], max_tokens: int | None) -> list[Any]:  # noqa: ANN401, PLR0914
    from context import page_evidence  # noqa: PLC0415
    from judging import clean_reply  # noqa: PLC0415
    from readers import final_answer  # noqa: PLC0415
    from retrieval_lab import rrf  # noqa: PLC0415

    stamped, evidence, questions = STATE["stamped"], STATE["evidence"], STATE["questions"]
    prompt_of = {module.build_prompt(q.question, evidence[qid], module.INLINE_TEMPLATE, config.MAX_CHARS): qid for qid, q in questions.items()}
    declined = []
    for i, (prompt, outcome) in enumerate(zip(prompts, outcomes, strict=True)):
        qid = prompt_of.get(prompt)
        text = outcome.text or ""
        if qid is not None and module.abstention(text, module.parse_inline(qid, text, evidence[qid])):
            declined.append((i, qid, text))
    print(f"retry: {len(declined)} abstentions", flush=True)
    if not declined:
        return outcomes

    asker = base(MODEL, max_tokens=300)
    asks = asker.batch_checked([PROMPT.format(question=questions[qid].question, working=text[:4000], n=MAX_QUERIES) for _, qid, text in declined], label="retry-queries")
    redo: list[tuple[int, str, str]] = []
    for (i, qid, text), ask in zip(declined, asks, strict=True):
        try:
            queries = [str(x) for x in json.loads(clean_reply(ask.text or "")).get("queries", [])][:MAX_QUERIES]
        except (json.JSONDecodeError, AttributeError):
            queries = []
        record = {"query_id": qid, "queries": queries, "pages_added": [], "before": final_answer("reason", text)[:600]}
        STATE["records"][qid] = record
        if not queries:
            continue
        rankings = [_search(stamped, qid, t) for t in queries]
        fused = rrf(*rankings)
        on_screen = shown_pages(stamped, evidence[qid])
        chunk_pages = {c: stamped.payloads[c]["pages"] for c in fused}
        fresh = [(c, 1.0 / (r + 1)) for r, c in enumerate(fused)
                 if any((c.split("::")[0], int(p)) not in on_screen for p in chunk_pages[c])]
        added = [e for e in page_evidence(fresh, chunk_pages, n=len(fresh), next_page=False, max_chars=MAX_CHARS)
                 if (e.provenance.doc_id, e.provenance.page - 1) not in on_screen][:EXTRA_PAGES]
        if not added:
            continue
        evidence[qid].extend(added)  # the eval's own evidence list: citations, judges and RAGAS see the extended context
        record["pages_added"] = [[e.provenance.doc_id, e.provenance.page - 1] for e in added]
        redo.append((i, qid, module.build_prompt(questions[qid].question, evidence[qid], module.INLINE_TEMPLATE, config.MAX_CHARS)))
    if redo:
        again = super(type(generator), generator).batch_checked([p for _, _, p in redo], max_tokens=max_tokens, label="retry-generate")
        for (i, qid, _), outcome in zip(redo, again, strict=True):
            first = getattr(outcomes[i], "usage", None)  # the eval prices only the final answer: keep the first pass
            STATE["records"][qid]["first_prompt_tokens"] = getattr(first, "prompt_tokens", None)
            STATE["records"][qid]["first_completion_tokens"] = getattr(first, "completion_tokens", None)
            outcomes[i] = outcome
            STATE["records"][qid]["after"] = final_answer("reason", outcome.text or "")[:600]
            usage = getattr(outcome, "usage", None)
            STATE["records"][qid]["retry_prompt_tokens"] = getattr(usage, "prompt_tokens", None)
            STATE["records"][qid]["retry_completion_tokens"] = getattr(usage, "completion_tokens", None)
    if "reranker" in STATE:
        STATE["reranker"].save()
    book = asker.proxy.ledger
    STATE["query_cost_usd"] = config.priced(MODEL, book.prompt_tokens, book.completion_tokens)
    asker.close()
    print(f"retry: {sum(bool(r['queries']) for r in STATE['records'].values())} with queries, {len(redo)} answered again", flush=True)
    return outcomes


def finish(run_dir: Path, golden_path: Path, generation_model: str, priced: Any) -> None:  # noqa: ANN401
    """Write ``retry.jsonl`` and add the ``retry`` summary to ``scores.json``."""
    import pandas as pd  # noqa: PLC0415

    golden = {g["query_id"]: g for g in map(json.loads, golden_path.read_text().splitlines())}
    per = pd.read_csv(run_dir / "per_question.csv").set_index("query_id")
    rows = []
    for qid, r in STATE["records"].items():
        g = golden[qid]
        gold = {(g["doc_name"], int(p)) for p in g.get("gold_pages") or []} if g["is_answerable"] else set()
        r = {**r, "answerable": g["is_answerable"], "gold_page_added": bool(gold & {tuple(x) for x in r["pages_added"]}),
             "abstained_after": bool(per.loc[qid, "abstained"]), "correct_after": per.loc[qid, "correct"] if g["is_answerable"] else None}
        rows.append(r)
    with (run_dir / "retry.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r, default=str) + "\n" for r in rows)
    ans = [r for r in rows if r["answerable"]]
    nul = [r for r in rows if not r["answerable"]]
    retried = [r for r in rows if r["pages_added"]]
    cost = sum(priced(generation_model, r.get("retry_prompt_tokens") or 0, r.get("retry_completion_tokens") or 0) or 0 for r in retried)
    first = sum(priced(generation_model, r.get("first_prompt_tokens") or 0, r.get("first_completion_tokens") or 0) or 0 for r in retried)
    summary = {
        "abstentions": len(rows), "with_queries": sum(bool(r["queries"]) for r in rows), "answered_again": len(retried),
        "answerable": {"abstained": len(ans), "retried": sum(bool(r["pages_added"]) for r in ans),
                       "gold_page_added": sum(r["gold_page_added"] for r in ans),
                       "now_attempted": sum(not r["abstained_after"] for r in ans if r["pages_added"]),
                       "now_correct": sum(r["correct_after"] is True for r in ans if r["pages_added"])},
        "null": {"abstained": len(nul), "retried": sum(bool(r["pages_added"]) for r in nul),
                 "now_answered": sum(not r["abstained_after"] for r in nul if r["pages_added"])},
        "cost_usd": {"queries": STATE.get("query_cost_usd"), "regeneration": round(cost, 4),
                     "first_pass_not_in_cost_latency": round(first, 4)},
    }
    scores_path = run_dir / "scores.json"
    scores = json.loads(scores_path.read_text())
    scores["retry"] = summary
    scores_path.write_text(json.dumps(scores, indent=1) + "\n")
    print(f"retry: {json.dumps(summary)}")
