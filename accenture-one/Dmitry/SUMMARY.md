# Metadata filtering: what we tried and what it gave

Short record of the experiments. Setup, sample runs and rationale are in `README.md`.

## What was built

The question is parsed by an LLM into five fields (company, year, doc type, quarter, filing date). `resolve()`
matches them against the table of 84 filings and relaxes the filter if nothing matches. The surviving filings
become a payload filter on the stamped chunks, and dense top-10 search runs inside them. Prompt, models and
metrics are the team baseline's, so only retrieval differs.

## Tests and experiments, in order

1. **Reproduced the baseline first.** Unscoped failure@10 / MRR 0.6174 / 0.1652; scoped to the gold filing
   0.3557 / 0.3378; table-aware 0.6376 / 0.1994 and 0.4094 / 0.351. All match Faisal's numbers to four
   decimals, so the filtered numbers are comparable.
2. **Parser approaches.** A regex parser matched companies but read doc types and quarters worse, so it was
   removed: the parser is an LLM only. Pydantic validates field by field, so one bad quarter does not discard a
   good company. Accuracy on 200 questions:
   - company 147 right, 0 wrong
   - year 137 right, 3 wrong
   - doc type 6 right, 0 wrong
   - quarter 17 right, 1 wrong
   - filing date 2 right, 3 wrong
3. **Strictness levels:** `none`, `company`, `company_year`, `full`, each with relaxation.
4. **Stamping every chunk** of the committed index so the store filters by itself. The store's filter agreed
   with the table on 117 of 117 distinct filters.
5. **Plain against table-aware chunking**, retrieval only.
6. **End-to-end run on the plain index**, all 200 questions: RAGAS faithfulness and relevance, ALCE citation
   precision, gold-page citations, cost, latency, and a paired McNemar test.
7. **Offline diagnosis of the remaining failures** (no model calls):
   - Filing-level filtering is saturated: 60 of the 61 remaining failures keep the right filing.
   - Within the filing, the gold chunk is in the dense top 10 for 60% of questions and the top 50 for 89%, so a
     reranker has headroom.
   - BM25 alone reaches 34% at 10, and RRF fusion with dense did not beat dense at 10.
   - 43 questions retrieved the gold chunk but still abstained. The retrieved text held a median 41% of the
     evidence page's numbers, against 83% when answered correctly. Expanding to the pages of the top 5 chunks
     lifts that to 97%, at about 8,100 context tokens instead of about 3,000.
   - Page-level statement tags would help little (29% failure for questions naming a statement, 47% for the
     rest).

## Results: retrieval (failure@10 / MRR / doc-hit@10)

| Arm | Plain | Table-aware |
|---|---|---|
| Unfiltered (baseline) | 0.617 / 0.165 / 0.860 | 0.638 / 0.199 / 0.867 |
| Company | 0.550 / 0.188 / 0.967 | 0.564 / 0.237 / 0.973 |
| Company + year | 0.416 / 0.290 / 0.993 | 0.470 / 0.301 / 0.980 |
| **Full, with relaxation** | **0.403 / 0.296 / 0.993** | **0.450 / 0.311 / 0.980** |
| Oracle (gold filing) | 0.356 / 0.338 / 1.000 | 0.409 / 0.351 / 1.000 |

The full filter closes 82% of the gap to the oracle on both chunkings, and the year does most of the work. On
plain chunks it fixes 33 questions and breaks 1.

## Results: end to end (plain index)

| Metric | Baseline | Filter | Change |
|---|---|---|---|
| Answer correctness (150) | 0.20 | 0.32 | +0.12 (McNemar p = 0.0003) |
| False abstention | 75% | 61% | -15 points |
| Correct abstention (50 nulls) | 0.98 | 0.98 | none |
| Faithfulness (RAGAS) | 0.893 | 0.878 | -0.016 |
| Citation precision (ALCE) | 0.692 | 0.721 | +0.029 |
| Cost per question | $0.0012 | $0.0015 | +$0.0003 |
| Latency per question | 0.71 s | 1.64 s | +0.93 s |

The filter fixes 21 questions and breaks 3. The model answers more questions (59 against 37) but is no more
accurate on the ones it attempts (81% in both). The nulls had no room to improve: the baseline already declined
49 of 50.

## What did not work, or is not proven

- **Regex parser:** removed.
- **BM25 fusion:** no evidence it helps at 10, so it was not built.
- **Table-aware chunking:** ranks the first hit higher but finds one less often. Run for retrieval only.
- **The gain is an upper estimate.** The prompt and relaxation order were tuned on the same 150 questions, with
  no held-out split.
- **One gold filing is lost:** the forward-looking J&J question.
- **Parser instability:** 3 of 200 questions parsed differently across two call paths. `filing_date` is the
  weakest field.
- **Latency:** filtered search takes 0.41 s against 0.07 s unfiltered, because in-process Qdrant has no payload
  index.

## Not built yet

- Page expansion, then a reranker over the top 50: the biggest remaining levers.
- Range and relative-time support ("past 3 years").
- A relevance threshold and out-of-scope detection, which needs out-of-scope test questions first.
