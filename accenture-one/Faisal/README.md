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
