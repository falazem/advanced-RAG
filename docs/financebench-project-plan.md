# FinanceBench project plan

## Experiment design

- **Question set:** We will use FinanceBench
  ([PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench)), which has
  150 questions with gold evidence pages
  ([golden set](https://github.com/patronus-ai/financebench/blob/cc39aeb4afdf33909ee1412188bf89035950c2eb/data/financebench_open_source.jsonl)).
  It has no unanswerable questions, so we will add near-miss nulls: a fiscal year the filing doesn't
  cover, a line item it doesn't report, or a segment that doesn't exist. We will adapt RI5's
  `build_near_miss_nulls.py` to make them.
- **Baseline:** The RI3 Docling pipeline with plain 1,200-character chunks, dense
  `bge-small-en-v1.5` retrieval, k=10, and retrieval scoped to the question's filing. RI3 already
  measured it at retrieval failure@10 = 0.34 and MRR = 0.346. This baseline is an upper bound for
  filtering, since the filing comes from the gold `doc_name`.
- **Baseline B, extracted filter:** The same pipeline, but the filter comes from the question
  instead of the gold data. Every chunk is stamped with `company`, `fiscal_year`, `doc_type`,
  `fiscal_quarter` and `filing_date`. An LLM pulls those fields out of the question with
  structured output, choosing `company` and `doc_type` from fixed lists. Retrieval keeps the
  chunks that match every extracted field and drops any field the question doesn't state. If no
  filing matches, it relaxes the filter in this order: quarter, then date, then year, then
  company-only. We also run an unfiltered arm that searches all 84 filings. Together the three
  arms show how much of the 0.34 depends on knowing the filing. We report filter accuracy
  separately: how often the gold filing is in the filtered set, and how many filings that set
  holds.
- **Changes:**
  1. **Hybrid retrieval:** BM25 + dense, fused with weighted RRF, then reranked with the
     `bge-reranker-v2` cross-encoder from RI1. This tests whether exact-term matching on company
     names, years and line items fixes the misses that dense retrieval alone has.
  2. **Page expansion:** Map each top-k hit to its page, de-duplicate, and give the reader the whole
     page with its tables in markdown. We will run this on the plain chunks and on the table-aware
     chunks. In RI3, table-aware chunks alone did worse (failure 0.40 vs 0.34).
- **Metrics:** Retrieval failure@10, answer correctness, correct abstention on the null questions,
  citation precision, and cost and latency per question.
- **Model and budget:** Google family, with `gemini-3.5-flash-lite` for generation and
  `gemini-3.8-flash` as the judge. We expect about 30K tokens of context per question, which is
  about $0.01 per question and about $2 for the full run. The run budget is capped at $12.
- **Success:** Retrieval failure@10 below 0.34, higher answer correctness than the baseline,
  correct abstention on at least 80% of the null questions, and under $0.02 per question. We will
  compare paired results question by question, since one question out of 150 is about 0.7 points.

## Reference implementations and components

- **Most relevant RIs:**
  - **RI3, table structured reasoning:** our main starting point, because it uses the same corpus,
    ingestion and gold judgments.
  - **RI1, regulatory policy QA:** the eval harness, the retrieval levers, and answering with
    abstention.
  - **RI5, agent native retrieval:** the agent, the FinanceBench data profile, and the null
    question builder.
- **Reuse as-is:**
  1. `ingest_financebench.py`: Docling ingestion (84 docs, about 11K pages, 7.6K tables), with plain
     and table-aware chunking.
  2. `score_table_retrieval.py` and the RI1 eval harness (failure@k, MRR).
  3. The `bge-small-en-v1.5` embedder, BM25, weighted RRF, and the RI1 reranker.
  4. `choose_models`, `load_or_run`, and the spend guards and metering.
  5. `evaluation.citations` (ALCE judged citation precision and recall).
  6. The filing filter (`retrieval/filings.py`), which scopes retrieval to one filing.
- **Adapt:**
  1. RI1's `own_corpus.py`: point it at the FinanceBench questions and gold pages instead of
     synthetic questions.
  2. RI5's `build_near_miss_nulls.py`: generate finance-specific nulls (wrong fiscal year,
     unreported line item, nonexistent segment).
  3. The answer prompt: make it finance-specific, with rules for units, fiscal periods and
     abstention.
- **New components:**
  1. **Page expansion reader:** maps the top-k hits to pages, de-duplicates them, and passes the
     whole page text with tables in markdown.
  2. **Question parser for the filter:** pulls the Baseline B fields out of the question so the
     filing filter no longer depends on the gold metadata. It uses a company alias table (AMCOR,
     J&J, MMM) and normalises years (FY22 → 2022).
  3. **Filing metadata stamper:** reads each filing's cover page and stamps the Baseline B fields
     on its chunks. We check what it stamps against FinanceBench's document metadata.
  4. **Calculator tool:** does any arithmetic, such as year-over-year change or ratios, in code
     instead of by the LLM.
