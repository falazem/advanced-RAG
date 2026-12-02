# FinanceBench: plan to improve the baseline

Written 2026-12-01, after the plain and table-aware baselines (see `README.md`).

## Where we are

| Metric (unscoped, all 84 filings, k = 10) | Plain | Table-aware |
|---|---|---|
| Answer correctness (150) | 0.20 | 0.22 |
| Correct when it attempts an answer | 0.81 | 0.83 |
| False abstention: "not stated" on an answerable question | 0.75 | 0.73 |
| failure@10 | 0.62 | 0.64 |
| failure@10, scoped to the gold filing | 0.36 | 0.41 |
| hit rate: any gold-page chunk in the top 10 (unscoped / scoped) | 0.38 / 0.64 | 0.36 / 0.59 |
| Correct abstention on nulls | 0.98 | 1.00 |

This matches the FinanceBench paper, which reports that GPT-4-Turbo with one
shared retrieval store got 81% of questions wrong or refused them.

**Diagnosis.**
- **Generation is not the bottleneck.** When the model answers, it is right
  about 81% of the time.
- **Missing evidence is the bottleneck.** About three-quarters of answerable
  questions end in "not stated" because the figures never reach the model.
- **Three causes, in measured order:**
  1. **Wrong filing or year.** failure@10 is 0.62 unscoped against 0.36 scoped.
     doc-hit@10 is 0.86, so the right company is usually found, but the chunks
     come from the wrong year, document or table.
  2. **Split tables.** Plain 1,200-character chunks cut a table off from its
     heading. The gold-page chunk can hold only the heading while the figures
     sit in the next chunk. Example: Netflix FY2015 EBITDA margin.
  3. **Ranking within the right filing.** Even scoped, 36% of questions have no
     gold-page chunk in the top 10.

## Ground rules for every experiment

- **The test set:** the 200-question golden set (150 answerable and 50 null).
  The models stay `gemini-3.5-flash-lite` for generation and `gemini-3.8-flash`
  for judging, and the spend cap stays $12 per process.
- **Outputs:** each experiment is a flag on `run_baseline.py`, writing to its
  own folder, for example `outputs/<strategy>/<variant>/`, so every run stays
  comparable.
- **Comparison:** compare against the previous best with paired tests. Use
  exact McNemar on correctness and report the discordant counts.
  - With 150 questions only changes of about 10 points or more are reliable.
    Smaller deltas are treated as noise, as plain vs table-aware was
    (p = 0.69).
- **Metrics to watch:**
  - primary: answer correctness, false abstention, and correct abstention on
    nulls (the guard against confident wrong answers);
  - secondary: failure@10, MRR, ALCE citation precision, cited page is a gold
    page, cost and latency per question.
- **Keeping a change:** a change is kept only if it is significant, or neutral
  on correctness with a clear gain elsewhere at an acceptable cost.
- **No re-embedding unless the step says so.** Today's embeddings are cached,
  and also committed in `../financebench-index/`.

## Phase 0: measure the ceiling (about 30 min, under $1)

1. **Gold-page oracle.** Give the model FinanceBench's gold pages directly
   instead of the retrieved chunks. This is the best correctness reachable
   with this model and prompt.
   - About 0.8 confirms the rest of the plan is about retrieval.
   - Much lower means prompt or generation work moves up the list.
2. **Scoped end to end.** Generate and judge on the existing scoped retrieval
   arm, which so far is scored for retrieval only. This is what perfect
   filing selection would be worth, and the target for Phase 2.

## Phase 1: pass the full page with each chunk (about 2 h, about $5)

Small-to-big, or parent-document, retrieval.
- **Search** on chunks as now.
- **Context** is the full page each chunk came from:
  - map the top 10 chunks to their pages and drop duplicate pages;
  - order pages by their best chunk score;
  - cap the context at about 6 pages or about 12k tokens.
- **Page source:** Docling's per-page markdown (`pages/p###.md`), which
  includes the tables. No re-embedding is needed.
- **Labels:** each source is labelled `[n] 3M_2018_10K, p. 47`, with 1-based
  PDF pages. The page becomes the cited unit, which gives a deterministic
  "cited page is a gold page" metric.
- **Variants:**
  - **1a** page only;
  - **1b** page plus the following page, for tables that cross a page break.
- **Runs:** both plain and table-aware chunking.
- **Expected:** split tables get fixed.
  - The unscoped ceiling is about hit rate × 0.8–0.85, so correctness of
    about 0.30–0.33.
  - Risks: more distractor numbers, and possibly lower correct abstention on
    nulls.
- **Cost:** prompts grow about 3–4 times, to about $0.003 per question for
  generation. The judges read more too, so about $2–3 per full run.

## Phase 2: route questions to the right filing (about 2 h, about $1)

Pull company, fiscal year or quarter, and document type from the question,
then restrict search to the matching filings.
- **Extraction:**
  - rules first: company aliases (`JnJ`, `3M`, `MGM`), patterns such as
    `FY2018` and `Q2 2023`, and `10-K` / `10-Q` / `8-K` / `earnings`;
  - an LLM call as fallback only when the rules find nothing.
- **Matching:** against `financebench-document-information.jsonl`
  (`company`, `doc_type`, `doc_period`).
  - If several filings match, search all of them.
  - If none match, search the company's filings and flag the question.
  - Nulls: a wrong-year question matches no filing, which is a clean reason
    to abstain.
- **Allow the next year's filing.** A 10-K for FY*n*+1 also reports FY*n*, so
  routing should accept it rather than demand an exact year.
- **Measure:** routing accuracy (the gold filing among the routed ones), then
  the end-to-end change. The Phase 0 scoped run is the upper bound.
- **Expected:** most of the unscoped-to-scoped gap. Together with Phase 1,
  correctness of about 0.45–0.55 is plausible (a hypothesis, not a promise).

## Phase 3: hybrid retrieval and reranking (about 2–3 h, mostly CPU time)

- **Candidates:** BM25 and dense search inside the routed filings, merged with
  reciprocal rank fusion into about 50 candidates.
  - BM25 catches exact line-item names, such as "purchases of property, plant
    and equipment".
- **Reranking:** a cross-encoder (`BAAI/bge-reranker-base` locally) takes the
  candidates down to the top 10.
  - Time it on CPU first: about 200 questions × 50 pairs.
- **Expected:** fewer within-filing misses, the 0.36 scoped failure rate.
- **Measure:** failure@10, MRR, recall@10, then end to end with Phase 1 pages.

## Phase 4: context headers on chunks (about 2 h, mostly re-embedding)

- **Header:** prepend a header to each chunk's *embedded* text, for example
  `3M · 10-K · FY2018 · Consolidated Statement of Cash Flows`. The text the
  LLM sees stays unchanged; use `Chunk.embed_text`.
- **Why:** the embedder currently can't see which filing or year a chunk is
  from. This helps most where routing is ambiguous or falls back.
- **Cost:** re-embedding takes about 40 min (plain) and about 35 min
  (table-aware) on CPU.
  - Re-export only if the change is kept: each export adds about 170 MB to
    git history.
  - An API embedding model through the proxy is an option worth pricing:
    about 12M tokens per chunking.

## Phase 5: generation tuning, once retrieval is better (about 1 h, about $2)

- **Calculations:** retest "you may calculate from figures in the sources" on
  the full set. The 6-question test was too small to judge.
- **Stronger generator:** try `gemini-3.8-flash` to check whether `flash-lite`
  abstains too readily. If you do, also try a judge from another model family,
  so the generator is not judged by its own family.
- **Evidence order:** best page first, against filing then page order.

## Phase 6: evaluation fixes (about 1 h, under $0.50)

- **Replace `null_wfy_00839`.** It asks about Foot Locker's CEO "in FY2025",
  and the FY2023 filing reasonably answers it.
- **Harder line-item nulls.** Regenerate them with same-industry metrics. 13 of
  the 17 currently borrow another industry's metric (bank NIM, ARPU, insurance
  ratios), so the 0.98 abstention score is flattering.
- **Re-run all compared variants on the updated nulls,** so the abstention
  figures stay comparable.
- **Hand-check 20 judge verdicts** (correct and incorrect) for judge
  agreement, and report it.
- **Report page-level retrieval** next to chunk qrels. A page counts as a hit
  when any retrieved chunk lies on it. That's fairer once Phase 1 sends whole
  pages.

## Order, effort and budget

| Order | Step | Effort | LLM spend | Depends on |
|---|---|---|---|---|
| 1 | Phase 0: ceiling runs | 0.5 h | under $1 | — |
| 2 | Phase 1: full-page context (plain and table-aware) | 2 h | about $5 | — |
| 3 | Phase 2: filing routing | 2 h | about $1–3 | Phase 1 for the end-to-end runs |
| 4 | Phase 3: hybrid and rerank | 2–3 h | about $3 | Phase 2 |
| 5 | Phase 4: context headers | 2 h | about $3 | keep only if better |
| 6 | Phase 5: generation tuning | 1 h | about $2 | Phases 1–3 |
| 7 | Phase 6: evaluation fixes | 1 h | under $1 | before the final comparison |
| | **Total** | **about 11–12 h** | **about $15–18 across all runs** | |

Each process keeps the $12 cap, and every run is cached, so re-runs are free.
Phase 6 can be done at any point. It must come before the final cross-variant
table, and the variants then need re-running on the new nulls.

## Deliverables

- A results table in `README.md`, one row per variant, with paired tests
  against the previous best.
- Per-variant `per_question.csv` files, for error analysis.
- If a variant wins, its embeddings are exported to `../financebench-index/`,
  with `load.py` support for page-context retrieval, so colleagues get the
  improved pipeline.
