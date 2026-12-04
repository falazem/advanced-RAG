# FinanceBench: golden set and production-like baseline

RI3 (`implementations/table_structured_reasoning`) reports dense failure@10 = 0.34
and MRR = 0.346 on FinanceBench. Every one of those searches is filtered to the
gold filing (`scope=query.doc_id`). In production the filing is unknown, so that
is an upper bound. RI3 also stops at retrieval, and FinanceBench has no
unanswerable questions.

This folder adds three things:

1. **A golden dataset** of 200 questions: the 150 FinanceBench open-sample
   questions, plus 50 verified near-miss questions the corpus cannot answer.
2. **An unscoped baseline** over all 84 filings, otherwise RI3's dense arm:
   plain 1,200-character chunks, `BAAI/bge-small-en-v1.5`, k = 10, then a cited
   answer from `gemini-3.5-flash-lite`.
3. **End-to-end metrics**: failure@10, MRR, answer correctness, faithfulness,
   answer relevance, citation precision, and correct abstention on the nulls.

## Improved pipeline (2026-12-03)

The baseline below, plus Dmitry's metadata filter (`../Dmitry/`), was improved
one paired experiment at a time. `IMPROVEMENT_PLAN.md` records each step, its
McNemar test and its guard check. The frozen stack:

1. **Metadata filter** (Dmitry): a flash-lite parse of company, fiscal year,
   doc type, quarter and filing date limits the search to matching filings.
2. **Query rewriting:** flash-lite writes search queries for each question.
   Their dense rankings and the question's ranking reranked by
   `BAAI/bge-reranker-base` (over the dense top 50) are fused by RRF.
3. **Hybrid context:** the whole page of each of the top 5 chunks, plus the
   next page, plus the next 20 chunks.
4. **Statement router:** when a question needs a primary statement (a
   vocabulary detector) and the year matches the filing, the statement's
   pages are added. The pages were tagged at ingestion by a regex and verified
   by an LLM (`audit_statements.py build`).
5. **Reasoning reader:** `gemini-3.5-flash-lite` writes its working, then the
   answer with citations.
6. **Retry before "not stated":** on an abstention, flash-lite writes up to 3
   queries for what the working says is missing. They are searched in the top
   filing and reranked, up to 3 new pages are added, and the reader answers
   once more.

```bash
$PY -u run_filtered.py --dataset outputs/golden_dataset.jsonl --out k_final_v1 --strategy plain \
  --reader reason --context hybrid --hybrid-extra 20 --rewrite --rerank BAAI/bge-reranker-base \
  --statements verified --retry --judge-template fb --second-judge claude-sonnet-5-5
```

**Final run, 200 questions** (`outputs/k_final_v1/`; v2 nulls in
`outputs/k_final_v2/`):
- **Judging.** Two judges, `gemini-3.8-flash` and `claude-sonnet-5-5`, with a
  numeric-tolerance prompt (`judging.py`). They disagreed on 6 of 150
  questions, and those 6 were settled by hand under one written policy
  (`outputs/adjudication.json`).
- **Bounds.** "Adjudicated" is the headline. The two judges alone give its
  lower and upper bounds.
- **Cost and latency.** $0.0080 and 18.4 s per question, counting every call
  the system makes to answer (see the full accounting below; judging and RAGAS
  are excluded).

| Metric | Baseline, all filings | + metadata filter | **Frozen pipeline** | 3.8-flash reader | Long context, gold filing |
|---|---|---|---|---|---|
| Answer correctness (150) | 0.200 | 0.313 | **0.760 (114)**, judges 0.740–0.780 | 0.780 (117), 0.747–0.787 | 0.793 (119), 0.760–0.780* |
| failure@10 / MRR@10 | 0.617 / 0.165 | 0.403 / 0.299 | **0.248 / 0.414** | same retrieval | no retrieval |
| False "not stated" | 0.753 | 0.607 | **0.107** | 0.120 | 0.053 |
| Wrong answers (attempted, incorrect; primary judge) | 0.047 | 0.080 | **0.113** | 0.093 | 0.167 |
| Nulls declined, v1 (50) / v2 (65) | 0.98 / — | 0.98 / 1.00 | **0.94 / 0.985** | 1.00 / — | 0.92 / — |
| RAGAS faithfulness / answer relevancy | 0.893 / 0.853 | 0.899 / — | **0.854 / 0.869** | 0.920 / 0.873 | not scored |
| ALCE citation precision / recall | 0.692 / 0.770 | 0.697 / — | **0.753 / 0.774** | 0.795 / 0.851 | not scored |
| Cost / latency per question, full (mean) | $0.0012 / 0.7 s | $0.0016 / 1.7 s | **$0.0080 / 18.4 s** | $0.0198 / 24.4 s | $0.0389 / 1.7 s |

\* Above both judges: the hand policy credits two answers both judges
rejected, Corning's standard working capital and American Water's $0.389B
dividends. The pipeline's identical answers were credited too.

The baseline and filter columns were scored by the single harness judge. The
tolerance prompt alone changes 3 verdicts, all rounding.

**How the score moved** (flash-lite reader throughout; correctness on 150, each
step paired against the one before):

| Step | Correctness | failure@10 | Cost / q | Latency / q | What changed |
|---|---|---|---|---|---|
| Baseline, all 84 filings | 0.200 | 0.617 | $0.0012 | 0.7 s | dense top 10, inline cited answer |
| + metadata filter (Dmitry) | 0.313 | 0.403 | $0.0016 | 1.7 s | search only the matching filings |
| + reasoning reader | 0.380 | 0.403 | $0.0019 | 2.1 s | working first, then the answer: fewer false "not stated" |
| + whole pages and the next page | 0.547 | 0.403 | $0.0035 | 2.2 s | tables arrive whole; +30 / −5 |
| + reranker, hybrid pages + chunks | 0.600 | 0.362 | $0.0046 | 11.0 s | the CPU reranker adds 8.9 s |
| + query rewriting (RRF) | 0.653 | 0.248 | $0.0048 | 12.1 s | one flash-lite call, up to 3 more searches |
| + 20 extra chunks instead of 10 | 0.673 | 0.248 | $0.0059 | 12.3 s | |
| + statement router, year rule | 0.733 | 0.248 | $0.0061 | 12.3 s | +8 / −1 on the test split (p = 0.039); no model calls |
| two judges + adjudication | 0.733 | 0.248 | $0.0061 | 12.1 s | measurement only; it survives a cross-family judge |
| + verified statement tags (router v2) | 0.733 | 0.248 | $0.0061 | 12.1 s | accuracy-neutral; it fixes bank and guarantor tags |
| **+ retry before "not stated"** | **0.760** | 0.248 | **$0.0080** | **18.4 s** | +4 / −0 |

### Cost and latency, full accounting

Everything the system does to answer one question, averaged over the 200
questions of `k_final_v1`. The judges, RAGAS and the citation checks are
evaluation and are left out, as is one-time ingestion (the statement-tag
verifier costs about $0.05 for all 84 filings). Latency is the sum of the steps
run one after another on the 8-core Coder workspace, with no GPU.

| Component | Runs on | Per question | Mean latency | Mean cost |
|---|---|---|---|---|
| Read the question for the metadata filter | `gemini-3.5-flash-lite` | 1 call | 0.65 s | $0.00030 |
| Rewrite into search queries | `gemini-3.5-flash-lite` | 1 call | 0.65 s | $0.00016 |
| Search: embed, filtered Qdrant search, pages, router | local CPU | 2.2 searches | 0.72 s | — |
| Rerank the dense top 50 | `bge-reranker-base`, local CPU | 50 pairs | 8.91 s | — |
| First answer | `gemini-3.5-flash-lite` | 1 call | 1.18 s | $0.00563 |
| Retry: write queries | `gemini-3.5-flash-lite` | 0.34 calls (68 of 200) | 0.25 s | $0.00007 |
| Retry: searches | local CPU | 0.77 searches | 0.32 s | — |
| Retry: rerank | `bge-reranker-base`, local CPU | 30.5 pairs | 5.44 s | — |
| Retry: second answer | `gemini-3.5-flash-lite` | 0.29 calls (57 of 200) | 0.30 s | $0.00181 |
| **Total** | | | **18.4 s** | **$0.0080** |

How each figure was measured:
- **Model calls:** latency is the proxy's recorded service time of the call when
  it was first made (re-runs hit the cache). Cost is tokens at the proxy's rates.
- **Retry query calls:** rebuilt and priced from the cache; all 68 prompts hit
  it.
- **Retry second answers:** timed in the live `i_retry_v2` run. The eval prices
  only the final answer, so the first-pass cost of retried questions ($0.31 over
  200 questions) is added here.
- **Search:** timed in the pipeline. The retry's searches are not timed, so they
  are estimated at 0.42 s each, the per-search time the pipeline shows when the
  rewrites add searches.
- **Reranker:** the pipeline reads cached scores, so its time is measured
  separately. `bge-reranker-base` on CPU (batch 32, 512-token pairs) takes 8.9 s
  per 50 real chunks, 0.178 s a pair.
- **Where the time goes:** the reranker is 14.3 of the 18.4 seconds. A GPU would
  remove most of that (not measured here), and the parse and rewrite calls could
  run in parallel.
- **A retried question** (68 of 200) waits about 18 s longer than the average.

The gemini-3.8-flash reader on the same stack costs $0.0198 per question
($0.0143 for the first answer, $0.0049 for the second) and takes 24.4 s
(5.6 s for the first answer). The long-context arm is one call per question:
$0.0389 and 1.7 s, with no filter, search or reranker.

**Read these with care:**
- **The test split is not truly held out.** The steps were chosen on the
  dev/test split, but every one of the 150 questions was examined while
  diagnosing failures. 0.760 is a tuned figure, not an out-of-sample estimate.
- **The sample is small.** Two equivalent runs disagree on about 27 of 150
  questions. Only the filter, the reasoning reader, whole pages, rewriting and
  the router are individually significant.
- **Tried and not adopted:**
  - a definitions sheet, whole or scoped (it fixes formula errors, but raises
    wrong answers and answers a null);
  - LLM need detection for the router (equal accuracy on fewer routed
    questions; it is the production design, not the benchmark default);
  - contextual chunk headers (redundant once the filter and whole pages are in).
- **The 3.8-flash reader is not significantly better:** +9 / −6, p = 0.61. It
  declines all 50 nulls and makes fewer wrong answers, at 2.5× the cost ($0.0198
  against $0.0080 per question) and 24.4 s against 18.4 s per question (its
  answer call alone is about 4.7× slower).
- **Long context is not a better system on these numbers:**
  - The arm (`run_longcontext.py`) gives the same flash-lite reader the whole
    gold filing, a median of 119k tokens, with no retrieval.
  - It scores 0.793 against 0.760: +14 / −9, p = 0.40.
  - It declines far less often (false "not stated" 0.053). The cost is more
    wrong answers (0.167 against 0.113) and more answered nulls (46/50 against
    47/50).
  - It costs about 5× as much per question ($0.0389 against $0.0080).
  - It is also handed the right filing. In production that is the metadata
    filter's job: the filter keeps the gold filing 99.3% of the time, with a
    median of 1 candidate filing.
  - So "filter, then the whole filing" is a viable design for corpora whose
    filings fit in context. Retrieval stays the cheaper and more conservative
    one.

## Results

<!-- RESULTS:START -->
Full run of 2026-12-01: 200 questions in 18 minutes, $1.05 of live calls. All
figures come from `outputs/baseline_scores.json`.

**Retrieval** (149 covered answerables; the strict all-150 figure is in brackets)

| Arm | failure@10 | MRR@10 | recall@10 | nDCG@10 | doc-hit@10 |
|---|---|---|---|---|---|
| RI3 published (scoped) | 0.340 | 0.346 | 0.293 | 0.245 | — |
| Scoped reference (this rebuild) | 0.356 (0.360) | 0.338 (0.336) | 0.287 | 0.240 | 1.00 |
| **Unscoped (production-like)** | **0.617 (0.620)** | **0.165 (0.164)** | 0.131 | 0.107 | 0.86 |

The scoped arm matches RI3 to within 1.6 points of failure@10, and the gap
comes from the parse difference described under Caveats. Removing the
gold-filing filter nearly doubles the failure rate and halves MRR.

**End to end** (`gemini-3.5-flash-lite` generation, `gemini-3.8-flash` judge)

| Metric | Value | Over |
|---|---|---|
| Answer correctness | **0.20** (30/150) | All answerables; abstentions count as wrong |
| … on attempted answers | 0.81 (30/37) | Non-abstained answerables |
| Faithfulness (RAGAS) | 0.893 | 37 non-abstained answerables |
| Answer relevance (RAGAS) | 0.853 | Same 37 |
| Citation precision (ALCE) | 0.692 macro / 0.681 micro (recall 0.770) | 37 answers, 113 citations |
| Gold-page citation precision | 0.543 macro / 0.420 micro | Same 37 |
| Correct abstention on nulls | **0.98** (49/50) | Segment 16/16, line item 17/17, wrong year 16/17 |
| False abstention on answerables | **0.753** (113/150) | All answerables |
| Generation cost / question | $0.0012 | 200 |
| Generation latency | mean 0.65 s, p95 1.30 s | 200 (proxy service time) |
| Retrieval latency | mean 0.066 s | 200 (local, CPU) |

**Reading the numbers:**
- **The bottleneck is retrieval, not generation.** The model abstains on 75%
  of answerables, but when it does answer it is right 81% of the time.
- **Plain 1,200-character chunks break up tables.** They often split a
  financial statement from its heading. The gold-page chunk then counts as a
  qrels hit even though the figures are in the next chunk, so the model
  correctly says "not stated".
- **The 0.98 null score is optimistic.** 13 of the 17 line-item nulls borrow a
  metric from another industry (bank NIM, ARPU, insurance ratios), and those
  are easy to reject.
- **The one null that was answered is ambiguous.** `null_wfy_00839` asks about
  Foot Locker's CEO "in FY2025", and the FY2023 filing reasonably answers it.
  It should be replaced.

### Plain vs table-aware chunking

The table-aware run uses the same 200 questions, models and prompt, with
`chunk_filing(strategy="table_aware")`. That gives 53,773 chunks, and tables
are never split from their headers. It was run as
`run_baseline.py --strategy table_aware`, its outputs are in
`outputs/table_aware/`, and the comparison table comes from
`compare_strategies.py`, which writes `outputs/strategy_comparison.json`.

| Metric | Plain | Table-aware | Δ |
|---|---|---|---|
| Unscoped failure@10 | 0.617 | 0.638 | +0.020 |
| Unscoped MRR@10 | 0.165 | 0.199 | +0.034 |
| Scoped failure@10 (RI3: 0.34 plain, 0.40 table-aware) | 0.356 | 0.409 | +0.054 |
| Scoped MRR@10 (RI3: 0.346, 0.354) | 0.338 | 0.351 | +0.013 |
| **Answer correctness (150)** | 0.200 | 0.220 | +0.020 |
| Correct on attempted | 0.811 (30/37) | 0.825 (33/40) | +0.014 |
| False abstention | 0.753 | 0.733 | −0.020 |
| Correct abstention (nulls) | 0.98 | 1.00 | +0.02 |
| Faithfulness (RAGAS) | 0.893 | 0.863 | −0.031 |
| Answer relevance (RAGAS) | 0.853 | 0.858 | +0.005 |
| **ALCE citation precision** | 0.692 | 0.794 | +0.102 |
| ALCE citation recall | 0.770 | 0.811 | +0.041 |
| Gold-page citation precision | 0.543 | 0.556 | +0.013 |
| Generation cost / question | $0.0012 | $0.0009 | −$0.0003 |

**Paired correctness over the 150 answerables:**
- 19 correct under both, 11 only under plain, 14 only under table-aware, and
  106 under neither.
- The exact McNemar test gives p = 0.69.
- So the +2-point correctness gain is noise at this sample size. The two
  chunkings get *different* questions right rather than one dominating.

**Reading the comparison:**
- **Scoped retrieval matches RI3** for both strategies: 0.409 against 0.40,
  and 0.351 against 0.354.
- **Retrieval moves in opposite directions.** Table-aware chunking ranks the
  first relevant chunk higher (MRR +0.03) but misses more questions
  altogether. This is RI3's finding too: whole-table chunks are larger, so
  fewer gold-page chunks fit in the top 10.
- **The clearest gain is citation precision, +10 points.** When the model
  cites a table-aware chunk, the chunk supports the statement more often,
  because the figures and their headers travel together.
- **Different rows, so read the small deltas loosely.** The faithfulness and
  citation figures are computed on different answered sets (37 and 40 rows).
- **Neither chunking fixes the main problem.** About three-quarters of
  answerable questions still end in "not stated", because unscoped dense
  top-10 retrieval rarely surfaces the needed figures. Retrieval changes such
  as hybrid BM25 + dense, reranking, or filing routing should come before
  further chunking work.
<!-- RESULTS:END -->

## Setup

Run everything from the repository root with the project venv (`.venv`).

```bash
# 1. RAGAS for faithfulness and answer relevance. These are the versions RI1
#    pins. This changes the venv only, not pyproject.toml.
uv pip install --python .venv/bin/python ragas==0.4.1 langchain==0.3.27 \
    langchain-community==0.3.31 langchain-openai==0.3.35

# 2. Docling's OpenCV needs libGL. The Coder workspace image lacks it.
sudo apt-get install -y libgl1

# 3. Vector proxy credentials, already exported in the workspace.
export OPENAI_API_KEY=...  OPENAI_BASE_URL=https://proxy.vectorinstitute.ai/v1
```

`common.py` sets `ADVANCED_RAG_SPEND_LIMIT_USD=12` unless you set it yourself.
The spend guard stops the run if live calls pass that estimate.

## How to run

```bash
cd accenture-one/Faisal
PY=../../.venv/bin/python

# Step 0: rebuild the corpus. CPU only.
#   It fetches and SHA-checks the 84 pinned PDFs, then converts them with
#   Docling table structure.
#   This took about 5 hours on the 8-core workspace across 3 shards
#   (11,678 pages at about 40 pages/min).
for i in 0 1 2; do $PY -u ../../implementations/table_structured_reasoning/ingest_financebench.py --shard $i/3 & done; wait

# Step 1: the 150 answerables and the qrels.
#   This chunks all filings once; the memo goes to outputs/cache.
$PY -u build_golden.py

# Step 2: the 50 nulls.
#   This embeds the corpus once, and the vectors go to the artifact cache.
$PY -u build_nulls.py

# Step 3: smoke run on 3 answerables and 2 nulls (written to outputs/smoke/),
#   then the full run.
$PY -u run_baseline.py --limit 5
$PY -u run_baseline.py
```

Every model call goes through a `ProxyBatch` with a SQLite response cache in
`outputs/cache/responses.sqlite`, so a re-run costs nothing and a killed run
picks up where it stopped. The dense collection is cached with
`QdrantRetriever.load_or_index`, keyed on the chunk-set digest.

## Files

| File | Purpose |
|---|---|
| `common.py` | Paths, model and completer setup (cached, metered `ProxyBatch`), corpus/chunk memo, dense/BM25 retrievers, qrels |
| `build_golden.py` | Step 1: `golden_answerable.jsonl/.csv` (150) and `qrels.json` |
| `build_nulls.py` | Step 2: `golden_nulls.jsonl` (50), `null_candidates_rejected.jsonl`, and `golden_dataset.jsonl` (200) |
| `run_baseline.py` | Step 3: retrieval, generation, judging, and scores |
| `ragas_metrics.py` | RAGAS Faithfulness and ResponseRelevancy, adapted from RI1's `ragas_eval.py` |
| `compare_strategies.py` | Plain against table-aware metric table and paired correctness (`outputs/strategy_comparison.json`) |
| `run_filtered.py` | The improved pipeline: Dmitry's filtered eval, with the readers, context, rewriting, reranking, router, retry and two-judge options |
| `readers.py`, `context.py`, `rewrite.py`, `retrieval_lab.py` | The reasoning reader, whole-page context, query rewriting, and the reranker / RRF retrieval lab |
| `statements.py`, `audit_statements.py`, `needs.py` | The statement router: page tagger, LLM tag verifier (`outputs/statement_tags.json`), LLM need detector |
| `retry.py` | The retrieval retry before "not stated" |
| `judging.py` | Tolerance judge prompt, second judge, hand adjudication (`outputs/adjudication.json`), `report` and paired `compare` |
| `run_longcontext.py` | Control arm: the whole gold filing to the reader, no retrieval |
| `run_oracle.py`, `analyze_run.py`, `build_nulls_v2.py` | Oracle decomposition, per-run failure analysis, the 65-null v2 set |

`run_baseline.py --strategy table_aware` runs the same evaluation on the
table-aware chunks. It reads the qrels from
`../financebench-index/table_aware/qrels.json` and writes to
`outputs/table_aware/`.

| Output | Contents |
|---|---|
| `outputs/golden_dataset.jsonl` | 200 rows: 150 answerable (`is_answerable=true`) and 50 null (`golden_answer=""`, `null_type`, `seed_query_id`) |
| `outputs/qrels.json` | Query id → relevant chunk ids |
| `outputs/retrieval_runs.jsonl` | Top 10 per question for the `unscoped` and `scoped_reference` arms: chunk ids, scores, doc ids, pages |
| `outputs/answers.jsonl` | Raw answer, parsed statements and citations, abstention signal, tokens, cost, latency |
| `outputs/baseline_scores.json` | Aggregates, config, model ids, ragas version, input hashes, spend |
| `outputs/per_question.csv` | One row per question with every metric, for paired comparisons later |
| `outputs/alce_judgements.jsonl`, `outputs/correctness_judgements.jsonl` | Judge verdicts, kept for auditing |

## Method

**Corpus and qrels.**
- The corpus is chunked RI3's way: `chunk_filing(strategy="plain", max_chars=1200)`, which gives 200-character overlap.
- A chunk is relevant when it is in the gold filing **and** covers a gold page (`relevant_chunk_ids`). This is RI3's definition, so the numbers are comparable.
- Gold pages are zero-based.

**Retrieval.**
- The main arm is `QdrantRetriever.retrieve(question, k=10, scope=None)`: one exact dot-product search over every chunk of every filing.
- The scoped reference arm filters to the gold filing, as RI3 does. It has no LLM cost. It must reproduce RI3's 0.34 / 0.346, which confirms the corpus rebuild matches.
- doc-hit@10 is the share of answerables with any chunk of the gold filing in the top 10.

**Generation.**
- `generate_cited(style="inline")`'s prompt (`INLINE_TEMPLATE`), at temperature 0.
- Each sentence must carry `[n]` markers. An abstention must be exactly *"Not stated in the provided sources."*
- Each source label shows the filing's `doc_id` (for example `[3] 3M_2018_10K`), because chunks from several filings and years appear together.

**Metrics.**

| Metric | How | Over |
|---|---|---|
| failure@10, MRR@10 (+ recall@10, nDCG@10) | `score_retrieval(runs, qrels, k=10)` | 150 answerables |
| Answer correctness | `judge_answers` with `gemini-3.8-flash` against the reference answer | All 150. Abstentions and judge failures count as wrong |
| Faithfulness | RAGAS 0.4.1 `Faithfulness`, judge = `gemini-3.8-flash`, contexts = the 10 retrieved chunks | Non-abstained answerables. Excluded rows are reported |
| Answer relevance | RAGAS `ResponseRelevancy`, local bge-small embeddings | Same rows |
| Citation precision (primary) | ALCE `judge_citations` with `LLMSupportChecker` (`gemini-3.8-flash`) | Non-abstained answerables with statements |
| Gold-page citation precision | Share of distinct cited chunks that are in the qrels (deterministic) | Same |
| Correct abstention | Abstained nulls / 50, plus `score_null_detection`; false-abstention rate on the 150 | All 200 |
| Cost / latency | Generation tokens × the proxy's rate; service time; retrieval time | Per question |

Abstention is detected first by the exact not-stated text, then by
`ABSTENTION_MARKERS`. `per_question.csv` records which signal fired
(`abstain_signal`).

**Nulls.** Each null starts from one FinanceBench question and changes the
single detail that makes the corpus answer it. There are three types:
- `wrong_fiscal_year` (17). Code picks the year: the company's latest filing
  period in the corpus plus 2 or 3. An earlier year could still be answered
  from a later 10-K's multi-year tables. The LLM only rewrites the question.
- `unreported_line_item` (17). A plausible metric the company does not report.
- `nonexistent_segment` (16). A plausible segment the company does not have.

Generation and verification both use `gemini-3.8-flash`. Verification is
CRUMQs-style (`filters.corpus_answers`). The judge reads the union of:
- the unscoped dense top 10,
- the dense top 10 within the company's filings,
- the BM25 top 10 within the company's filings.

A candidate is kept only on `answered: "no"`. Rejected candidates and the
judge's reasons are in `null_candidates_rejected.jsonl`.

## Caveats

- **32 companies, not 40+.** The FinanceBench open sample covers 32 companies,
  and the 84 filings belong to those same 32. Null seeds are stratified
  round-robin over all 32.
- **The rebuild is close to RI3's, not identical.** Docling's layout model
  gave 41,322 plain chunks here against RI3's 41,401. On
  `MGMRESORTS_2022Q4_EARNINGS` page 13 it labelled the EBITDAR table as a
  picture, and with OCR off that page produces no text. So
  `financebench_id_00382` has no relevant chunk (`qrels.json` → `uncovered`).
  It stays in the golden set:
  - retrieval metrics score the 149 covered questions, as `score_retrieval`
    does;
  - `*_all` fields count the uncovered question as a failure over all 150;
  - answer correctness is over all 150.
- **The judges are LLMs.** Correctness, faithfulness, relevance, citation
  support and null verification are all `gemini-3.8-flash` judgments, not human
  adjudication. Generator (`flash-lite`) and judge (`flash`) are the same
  family.
- **Strict qrels.** Page-level qrels are strict. A chunk can state the answer
  (for example in MD&A) without lying on the annotated gold page, and that
  counts as a retrieval failure. Answer correctness is the end-to-end check
  that does not depend on qrels.
- **ResponseRelevancy samples.** RAGAS asks for three generated questions per
  row. At temperature 0 with a response cache, those are one cached generation
  read three times, as in RI1.
- **Null truth is verifier-bound.** A null is unanswerable only up to what the
  verifier's 30 passages show. Wrong-year nulls are the safest by
  construction. For the other two types, a hand check of a sample is the
  backstop.
- **Licence.** FinanceBench is CC BY-NC 4.0.
  - `golden_answerable.jsonl/.csv` contains its evidence text, and the answers
    quote filings.
  - The PDFs, the Docling output and the caches stay outside git
    (`outputs/cache/` is git-ignored).
