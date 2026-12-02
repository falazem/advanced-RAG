# Dmitry's workstream: metadata filtering for FinanceBench RAG

Work for the Vector Advanced RAG bootcamp build day. FinanceBench has 150 questions over 84 SEC filings, plus
50 unanswerable "null" questions. The baseline searches all 84 filings for every question. This workstream
works the right filing out **from the question alone**, so retrieval searches one or two filings instead, and
measures the effect with the same metrics, models and prompt as the team baseline.

It builds on the team's golden set, committed index and baseline (`accenture-one/Faisal`,
`accenture-one/financebench-index`) and edits nothing outside this folder.

## Quick start

Run everything from this folder with the repository venv.

```bash
cd accenture-one/Dmitry
../../.venv/bin/python -m pytest tests -q                    # 84 tests, about 20 s, no key needed
../../.venv/bin/python ask.py                                # try the filter interactively
../../.venv/bin/python -m eval.run_filter_eval               # retrieval only, about 8 min
../../.venv/bin/python -m eval.run_rag_eval                  # end to end with RAGAS, about 25 min
../../.venv/bin/python -m eval.compare_to_baseline           # against the team baseline
../../.venv/bin/python -m eval.run_rerank_eval               # reranker vs dense at several depths, retrieval only, about 30 min
../../.venv/bin/python -m eval.run_rag_eval --k 20 --rewrite --prompt compute --name k20_rewrite_compute   # the best run so far
../../.venv/bin/python -m eval.compare_to_baseline --k 20 --name k20_rewrite_compute
```

**Needs**
- **The proxy key.** `OPENAI_API_KEY` and `OPENAI_BASE_URL` for anything that calls a model (the parser,
  generation, the judges). A Coder workspace exports them through `onboard`; see `docs/setup.md`. The unit
  tests need no key.
- **RAGAS** for `eval.run_rag_eval` only. It is not a project dependency, so it lives in `.venv` only:
  `uv pip install --python .venv/bin/python ragas==0.4.1 langchain==0.3.27 langchain-community==0.3.31
  langchain-openai==0.3.35`. **`uv sync` removes it again**, and a workspace restart can run one. If a run
  fails with `No module named 'langchain_core'`, run that install again.
- **Nothing else.** `data/filings.json` is committed, so there is no corpus download and no Docling ingest.

**Cost.** Every model call is cached in `outputs/cache/` (git-ignored), so a re-run is free. The first full
end-to-end run cost about $1.40 against a $12 cap (`ADVANCED_RAG_SPEND_LIMIT_USD`).

## Layout

```
config.py       paths, constants, loaders, and the LLM client (our counterpart of Faisal's common.py)
schema.py       data models: Parsed (the five filter fields), Rejection, GoldenQuestion, the Rate type
metadata.py     stamps a filing from its name and the document-information file (FilingMeta)
parser.py       question -> Parsed with a model: parse_batch, ParseOutcome, grade
filtering.py    resolve (relaxation), strictness levels, FilterResult, FilterStats
stamping.py     stamps every chunk in the store, filtered search, StampedIndex, verify
rewrite.py      question -> retrieval query with a model (Rewrite, rewrite_batch)
prompts.py      COMPUTE_TEMPLATE: the reader prompt that allows arithmetic (not the baseline's)
ask.py          interactive terminal for the filter, with retrieval on request
eval/           the evaluations
  run_filter_eval.py       retrieval only: every strictness level on the golden set
  run_rerank_eval.py       retrieval only: cross-encoder reranker against dense at k = 3 to 50
  run_rag_eval.py          end to end: parse, [rewrite], filter, retrieve, [rerank], answer, judge, RAGAS, citations, cost
  compare_to_baseline.py   our run against the baseline, metric by metric and question by question
  scoring.py               retrieval metrics, the abstention rule, aggregates over a run's results
  report.py                result models: QuestionResult per question, RagReport for the aggregate
  ragas_metrics.py         RAGAS faithfulness and relevance (Faisal's, import line changed)
scripts/        optional setup and checks (see below)
data/           filings.json, the stamped filings table (committed)
outputs/        summaries worth keeping: scores.json, comparison_*.json, rerank_eval/*.json
tests/          unit tests; conftest.py and helpers.py hold the shared path and test doubles
```

**Optional scripts.** `data/filings.json` is committed, so you do not need to regenerate it.
`python -m scripts.build_filings_table` rebuilds it, and only matters if the document-information file or the
rules in `metadata.py` change (it needs a cached corpus file that a fresh clone lacks).
`python -m scripts.stamp_index` loads the index, stamps it and checks the result; every script already stamps
on load, so it is a confirmation, not a step.

**Conventions.** Data is a pydantic model (validated, typed, serialisable). A plain dataclass appears only for
a handle on loaded objects or for mutable terminal state (`StampedIndex`, the `ask.py` session). Per-question
values stay raw floats, and the aggregates round to four places through the `Rate` type, so an average is never
an average of rounded numbers. `outputs/**/per_question.csv` and `*.jsonl` are plain data: they are git-ignored
and a re-run regenerates them for free.

## Sample runs

These are real runs, trimmed.

**`ask.py`: a year no filing covers.** The filter finds nothing for FY2012, drops the year, and searches 3M's
other filings. Because the question names a year that is not there, the reader still has to decline.

```
$ python ask.py --once "What was 3M's FY2012 capital expenditure?"

[1] Parse the question
    gemini-3.5-flash-lite: 1.41s, 463 in + 57 out tokens, live call
    raw reply: ```json { "company": "3M", "fiscal_year": 2012, "doc_type": null, ... } ```
    company=3M  fiscal_year=2012  doc_type=-  fiscal_quarter=-  filing_date=-

[2] Filter  (level: full)
    try 1: company + fiscal_year                                -> 0 filings  no filing
           dropping fiscal_year
    try 2: company                                              -> 3 filings  match
    -> 3 filings, dropped: fiscal_year  [relaxed]
      3M_2018_10K                                3M                   FY2018  10-K
      3M_2022_10K                                3M                   FY2022  10-K
      3M_2023Q2_10Q                              3M                   FY2023  10-Q  Q=2

[3] Same question at every strictness level
    level          filings  dropped
    none                84  -
    company              3  -
    company_year         3  fiscal_year
    full                 3  fiscal_year
```

**`ask.py --index plain --compare`: with retrieval.** The unfiltered search puts a chunk from the wrong
period (the 2022Q4 release) in the top 3; the filtered search does not. The index loads and stamps first (about
20 s). Add `--k` to change how many chunks are shown.

```
$ python ask.py --index plain --compare --k 3 --once "What was Johnson & Johnson's revenue in Q2 2023?"

[2] Filter  (level: full)
    try 1: company + fiscal_year + fiscal_quarter               -> 1 filing   match
      JOHNSON_JOHNSON_2023Q2_EARNINGS            Johnson & Johnson    FY2023  EARNINGS  Q=2

[4] Retrieve (dense, top 3, 1 filing searched)
      1. 0.807  JOHNSON_JOHNSON_2023Q2_EARNINGS::0000  Johnson & Johnson FY2023 EARNINGS  pages [0]
         2023 Second-Quarter reported sales growth of 6.3% to $25.5 Billion with operational growth ...
      2. 0.747  JOHNSON_JOHNSON_2023Q2_EARNINGS::0009  ...
      3. 0.733  JOHNSON_JOHNSON_2023Q2_EARNINGS::0012  ...
    the same question with no filter:
      1. 0.807  JOHNSON_JOHNSON_2023Q2_EARNINGS::0000  ...
      2. 0.799  JOHNSON_JOHNSON_2022Q4_EARNINGS::0001  Johnson & Johnson FY2022 EARNINGS  pages [0, 1]
      3. 0.769  JOHNSON_JOHNSON_2023_8K_dated-2023-08-30::0052  Johnson & Johnson FY2023 8-K  pages [21, 22]
    1 of 3 chunks are the same with and without the filter
```

Inside the prompt, `:help` lists the commands: `:q <n|id>` runs a golden question and marks its gold filing and
(with `--index`) its gold chunks, `:find <text>` searches the golden set, `:level`, `:k`, `:compare on|off`,
`:filings [text]`. A failed parse skips the question instead of searching unfiltered.

**`python -m eval.run_filter_eval`: retrieval at every strictness level.** It first reproduces Faisal's
baseline to four decimals, which is what makes the filtered numbers comparable.

```
== 2. parse 200 questions with the model
   company         right 147  wrong   0  empty   3
   fiscal_year     right 137  wrong   3  empty  10
   doc_type        right   6  wrong   0  empty 144
   fiscal_quarter  right  17  wrong   1  empty 132
   filing_date     right   2  wrong   3  empty 145
== 4. score
   arm                      failure@10     MRR fail (150)  doc-hit  filings med/mean  survive     ms
   filter: none                 0.6174  0.1652     0.6200   0.8600         84 / 84.0    1.000     30
   filter: company              0.5503  0.1875     0.5533   0.9667           3 / 4.7    1.000    360
   filter: company_year         0.4161  0.2898     0.4200   0.9933           1 / 2.1    0.993    370
   filter: full                 0.4027  0.2960     0.4067   0.9933           1 / 2.0    0.993    369
   library unscoped             0.6174  0.1652     0.6200   0.8600
   scoped to gold filing        0.3557  0.3378     0.3600   1.0000
   -- reproduction of Faisal's baseline for this chunking (his numbers in brackets)
   library unscoped         failure 0.6174 [0.6174]   MRR 0.1652 [0.1652]   OK
   scoped to gold filing    failure 0.3557 [0.3557]   MRR 0.3378 [0.3378]   OK
== 5. fixed and broken against the unfiltered search (covered answerables)
   full          fixed  33   broken   1   net +32
== 6. the 50 null questions: what the filter does
   wrong_fiscal_year      17 questions, company right 17, relaxed 17, median filings searched 3, unfiltered 0
== 7. does the store's filter agree with the table on every real question?
   117 of 117 distinct filters agree
```

**`python -m eval.run_rag_eval --limit 5`: a smoke run** (3 answerable and 2 null questions, into a `smoke/`
folder) is the quick way to check the pipeline before a full run. The full run prints the same JSON for all 200
questions and writes `scores.json`.

```
5 questions: 3 answerable, 2 null; level full, index plain
loading and stamping the index ...
generated 5 answers; abstained 4
RAGAS on 1 non-abstained answerables
{
 "run": "smoke",
 "retrieval": { "run": { "k": 10, "queries": 3, "retrieval_failure_rate": 1.0, "mrr": 0.0, ... } },
 "answer_correctness": { "correct": 1, "of": 3, "rate": 0.3333, "rate_on_attempted": 1.0, ... },
 ...
}
live calls this process: $0.0000 (cap $12.00)
wrote .../outputs/rag_eval/plain/full/smoke
```

**`python -m eval.compare_to_baseline`: the headline comparison**, from the full run.

```
metric                                       baseline     filter: full     delta
failure@10 (149 covered)                       0.6174           0.4027   -0.2147
MRR@10                                         0.1652           0.2960    0.1308
doc-hit@10                                     0.8600           0.9933    0.1333
Answer correctness (150)                       0.2000           0.3200    0.1200
Correct on attempted                           0.8108           0.8136    0.0028
False abstention (150)                         0.7533           0.6067   -0.1466
Correct abstention (50 nulls)                  0.9800           0.9800    0.0000
Faithfulness (RAGAS)                           0.8934           0.8776   -0.0158
ALCE citation precision (macro)                0.6919           0.7209    0.0290
Total cost / question ($, incl. parser)        0.0012           0.0015    0.0003
End-to-end latency / question (s)              0.7129           1.6408    0.9279

paired correctness over 150: both 27, only baseline 3, only this run 21, neither 99  (exact McNemar p = 0.0003)
paired retrieval_hit_at_10 over 150: both 56, only baseline 1, only this run 33, neither 60  (exact McNemar p = 0.0)
paired null_abstention over 50: both 49, only baseline 0, only this run 0, neither 1  (exact McNemar p = 1.0)
```

## Results

All 200 golden questions, dense search at k = 10, scored with the shared `score_retrieval` and RI3's qrels
(149 covered questions). Same generator (`gemini-3.5-flash-lite`), judge (`gemini-3.8-flash`) and prompt as the
baseline, so only retrieval differs.

**Retrieval** (failure@10 / MRR / doc-hit@10):

| Arm | Plain chunks | Table-aware chunks |
|---|---|---|
| Unfiltered (baseline) | 0.617 / 0.165 / 0.860 | 0.638 / 0.199 / 0.867 |
| Filter: company | 0.550 / 0.188 / 0.967 | 0.564 / 0.237 / 0.973 |
| Filter: company + year | 0.416 / 0.290 / 0.993 | 0.470 / 0.301 / 0.980 |
| **Filter: all fields, with relaxation** | **0.403 / 0.296 / 0.993** | **0.450 / 0.311 / 0.980** |
| Scoped to the gold filing (upper bound) | 0.356 / 0.338 / 1.000 | 0.409 / 0.351 / 1.000 |

The full filter closes **82% of the gap** to the oracle that is told the filing, on both chunkings, and the year
does most of the work. On plain chunks it fixes 33 questions and breaks 1. Table-aware chunking ranks the first
hit higher but finds one less often, as in RI3. Table-aware was run for retrieval only.

**End to end** (plain index, from the comparison above):

- **Answer correctness 0.20 to 0.32** (30 to 48 of 150). Paired, the filter fixes 21 questions and breaks 3
  (exact McNemar p = 0.0003). For scale, plain against table-aware chunking in the baseline has p = 0.69.
- **The model answers more, not better.** It attempts 59 questions against 37 and is right 81% of the time on
  the ones it attempts in both runs. False abstention falls from 75% to 61%.
- **Nulls are unchanged.** The baseline already declined 49 of 50, so there was no room. All 17 wrong-year nulls
  relax and search a median of 3 filings, and the reader declines them from the filing labels.
- **Faithfulness and relevance dip slightly**, but on different rows (59 against 37), and the extra rows are the
  harder questions. Citation precision rises (ALCE 0.692 to 0.721, gold-page 0.543 to 0.600).
- **Cost and latency.** $0.0012 to $0.0015 per question (the parser adds about 490 input and 66 output tokens),
  and 0.71 s to 1.64 s. Of that, the parser call is 0.65 s and a filtered search is 0.41 s against 0.07 s
  unfiltered, because Qdrant's in-process mode has no payload index. That search time is the larger, fixable part.

## Improving the answers: depth, rewrite, reranker, compute prompt

Filtering fixed which filing is searched. The remaining problem was that the reader declined 61% of the
answerable questions. In the k = 20 run, 78 of 150 were declined: 26 because the gold chunk was not retrieved, and
**52 although it was**. Reading those showed why: a chunk counts as a hit by page overlap, so it can be the right
region of the filing without holding the figure (a narrative paragraph beside the table, an auditor's report beside
the balance sheet), and the ratio questions need several line items plus arithmetic that the baseline prompt
forbids. Four changes were tried, each end to end on all 200 questions (plain index, filter `full`).

| Run | Correct (of 150) | Correct on attempted | False abstention | Failure@10 / MRR@10 | s / question | $ / question |
|---|---|---|---|---|---|---|
| Baseline | 30 (0.200) | 0.811 | 75% | 0.617 / 0.165 | 0.71 | 0.0012 |
| Filter, k = 10 | 48 (0.320) | 0.814 | 61% | 0.403 / 0.296 | 1.64 | 0.0015 |
| Filter, k = 20 | 59 (0.393) | 0.819 | 52% | 0.403 / 0.296 | 1.73 | 0.0026 |
| + compute prompt | 71 (0.473) | 0.910 | 48% | 0.403 / 0.296 | 1.75 | 0.0027 |
| **+ query rewrite** | **71 (0.473)** | 0.866 | 45% | **0.282 / 0.436** | 2.33 | 0.0030 |
| + reranker (pool 50) | 74 (0.493) | 0.832 | 41% | 0.309 / 0.354 | 13.8 | 0.0030 |

Each row adds to the one above. Against the baseline the last run fixes 46 questions and breaks 2 (exact McNemar
p < 0.001). Correct abstention on the 50 nulls is 0.98 through the rewrite run and 0.96 with the reranker.

- **Reading 20 chunks instead of 10: +11 correct** (48 to 59), at twice the input tokens (about 8,000) and cost,
  and almost no extra latency. Accuracy on attempted questions is unchanged, so the model answers more and not
  worse. Citation precision (ALCE) falls from 0.721 to 0.652, since the answer cites from more chunks.
- **Compute prompt: +12 correct** (59 to 71), the largest single gain, at no real cost. `prompts.py` keeps the
  baseline's citation format and lets the reader do arithmetic on stated figures, with the inputs shown and
  cited, and decline only when a figure is missing. Accuracy on attempted rises to 0.91. **This is not the
  baseline prompt**: the run's `scores.json` says so, and numbers that use it are a labelled variant.
- **Query rewrite: retrieval much better, answers not yet.** A small model rewrites the question into a search
  query (company and period, the statement the figures live in, the line items a ratio needs). It cuts failure@10
  from 0.403 to 0.282 and lifts MRR from 0.296 to 0.436, the best retrieval of any run, for about 0.6 s and
  $0.0003 per question. Correct answers stay at 71: the extra chunks it finds land mostly on questions that are
  still declined or answered wrongly. The rewrite steers the dense search only; the reader sees the original question.
- **Reranker: +3 correct for 11 s more.** `bge-reranker-base` over the top 50 dense chunks, keeping 20, costs about
  11.5 s per question on this 8-core CPU. It also scores against the original question, which now disagrees with
  the rewritten search, and failure@10 gets worse (0.282 to 0.309). Not worth its latency as built.

**Reranker alone, retrieval only** (`eval.run_rerank_eval`, filter `full`, dense candidates 50, no rewrite):

| k | Dense failure / MRR | Reranked failure / MRR |
|---|---|---|
| 3 | 0.638 / 0.257 | 0.591 / 0.315 |
| 5 | 0.550 / 0.277 | 0.483 / 0.340 |
| 10 | 0.403 / 0.296 | 0.362 / 0.356 |
| 20 | 0.248 / 0.306 | 0.201 / 0.367 |
| 50 | 0.114 / 0.311 | 0.114 / 0.369 |

On its own the reranker helps (failure@10 0.403 to 0.362), but reading dense at k = 20 helps more (0.248), and
the gold chunk is in the dense top 50 for only 88.6% of questions, which caps both.

**Where this leaves the pipeline.** The best trade-off is **filter + rewrite + k = 20 + compute prompt**: 71 correct
(0.47, against 0.20), the best retrieval, 2.3 s and $0.0030 per question, nulls at 0.98. The reranker run
reaches 74 but at 13.8 s.

Caveats: the rewrite prompt, the compute prompt and these settings were all chosen while looking at the same 150
questions, so the gains are upper estimates; each is a single run with no variance estimate; and the judge compares a
computed answer with the golden answer, which was not spot-checked for loose numeric matches.

## How it works, and why

```
question -> parser -> resolve() -> vector store -> top-k chunks -> the baseline's cited-answer prompt
            fills     checks the   payload filter
            company,  filings table on the chunk
            year, ... and relaxes    stamps
```

- **The parser is a model, and only a model.** It picks the company and document type from closed lists,
  normalises years (`FY22` is 2022), takes the latest year when several are named, and leaves unstated fields
  empty. A regex parser was tried and removed: it matched on company but read types and quarters worse. There is no
  offline fallback, and a failed parse skips the question instead of searching unfiltered.
- **`Parsed` is validated one field at a time.** Pydantic rejects a whole object for one bad field, which would
  throw away a good company over a bad quarter, so `parse_reply` nulls just the bad field and returns a
  `Rejection` with the reason (`company='Initech': not in the company list`).
- **Relaxation order: quarter, filing date, document type, year, company last.** The brief fixes quarter, date,
  year, company; placing document type before year is my choice, because a parser mislabels a type more easily
  than a year. Every result records what was dropped, since relaxation fires on real questions as well as nulls.
- **Every chunk carries its filing's fields and pages.** The filings table stays the source of truth, and the
  stamps are derived from it. The store then filters by itself, page-level fields have somewhere to live, and a
  retrieved chunk brings its filing and page with it. `stamping.verify` proves the store's filter and the table
  agree. The library drops extra payload fields when it loads an index, so `open_stamped_index` re-stamps on every
  load (about 20 s, nothing re-embedded).
- **Fields come from the filing's name and the document-information file**, cross-checked, and anything the name
  does not state stays empty. Document types are a closed list of five.

## Known limits

- **The gain is an upper estimate.** The parser prompt and the relaxation order were set while looking at these
  150 questions, and there is no held-out split yet.
- **One gold filing is lost:** the question for `JOHNSON_JOHNSON_2022Q4_EARNINGS` asks about FY2023, which is
  forward-looking, and J&J has other 2023 filings, so relaxation never fires.
- **The parser is not perfectly stable.** Two call paths disagreed on 3 of 200 questions; in one, a filing date
  narrowed the search to the right 8-K, and the next run omitted it. `filing_date` is the weakest field (right 2
  times in 5 attempts). Cache the parse.
- **Three questions never name the company**, so no filter helps there.
- **The reader is not told the asked year.** For a wrong-year null it declines from the filing labels alone.
- **Dense retrieval only** (the reranker is optional and slow), and table-aware was not run end to end.
- **The compute prompt departs from the baseline prompt.** Its numbers are not like for like with Faisal's.
- **The reranker scores against the original question, not the rewrite.** Giving it the rewrite is untested.
- **Citation precision falls with depth** (ALCE 0.721 at k = 10, 0.652 at k = 20): a cost for use cases that
  need traceable answers.

## Where the remaining failures are

The filter has done most of what filing-level filtering can: 60 of the 61 remaining retrieval failures keep the
right filing, and 44 of them searched a single filing. Offline analysis (no model calls) found:

- **Within the filing, the gold chunk is in the dense top 10 for 60% of questions and the top 50 for 89%**, so
  a reranker over the top 50 has headroom. BM25 alone reaches only 34% at 10, and fusing it with dense (RRF) did
  not beat dense at 10, so BM25 fusion has no evidence behind it here.
- **43 questions retrieved the gold chunk but still abstained.** For those, the retrieved text held a median 41%
  of the evidence page's numbers, against 83% when the answer was correct: the chunk covers the page without the
  figures. Expanding to the pages of the top 5 chunks lifts that to 97% of the evidence at about 8,100 context
  tokens (about 3,000 today), and it helps both chunkings.
- **Page-level statement tags would help little**: questions that name a financial statement already fail only
  29% of the time, against 47% for the rest.

These were proxies (numbers present in the context). The runs above then measured the reranker, deeper reading,
the rewrite and the compute prompt directly, and they confirm that context depth and arithmetic were the
bottleneck. **Still untried: page expansion** (the whole page of the top 5 chunks, 97% of the evidence on the
proxy) **and a calculator step** for the ratio questions, which are the next levers for the 76 questions that
are still wrong or declined in the best run.

## Hardening plans

Neither of these is built. Both come from asking what happens to a question the filter cannot use, such as
"What did Faisal contribute in the past 3 years?", which I ran through `ask.py`. With no company named, the
filter has nothing to apply and all 84 filings are searched. With "at PepsiCo" added, it narrows to PepsiCo's 5
filings and the search returns the nearest chunks anyway (an earnings summary, a balance sheet, an executive
biography, all scoring about 0.65). The person is not in the filings, so the reader has to decline.

**1. Range and relative-time support.**
- *Gap.* `Parsed` holds a single `fiscal_year`, and the parser has no reference date. "Past 3 years", "last
  year" and "since 2019" therefore leave the year empty, and the filter falls back to the company alone (or to
  nothing).
- *Plan.* Replace the single year with a validated year range, and have `resolve` match the filings whose year
  falls inside it (relaxation would drop it as before). Resolve relative expressions in code against the
  corpus's latest filing year (FY2024), not today's date, since "last year" means last year of the data. Keep
  the "latest year" rule for comparisons ("FY2017 to FY2018"): the latest filing carries the earlier year's
  figures, and it held the answer in 37 of 38 such questions.
- *Measure.* The 38 golden questions that name several years, plus a handful of relative-time questions. Check
  that the gold filing survives, and how many filings the range adds.

**2. A relevance threshold, and out-of-scope detection.**
- *Gap.* Dense search always returns the top k, so nothing says "nothing relevant was found". A question about
  something outside SEC filings (a person, an opinion, a company we do not hold) depends entirely on the reader
  declining.
- *Plan.* Compare the top-1 score, or the gap to the next chunk, for answerable questions against questions the
  corpus cannot answer, and pick a cut-off. Below it, flag low confidence or skip generation and answer "not
  stated". The cut-off must almost never fire on an answerable question, because the baseline already
  over-abstains (75% false abstention, 61% with the filter), and a threshold that blocks real answers is worse
  than none.
- *Needs data first.* The 50 nulls cover only a wrong year, an unreported line item and a nonexistent segment.
  Add out-of-scope questions (people and their contributions, opinions, companies not in the corpus) before
  tuning anything.
- *Measure.* Correct abstention on the new questions, and false abstention on the 150 answerables.

## Environment notes

- **The venv is not a safe place for extras.** `uv sync` resets it to `uv.lock`, which removes RAGAS and its
  dependencies. `pyproject.toml` and `uv.lock` were not edited.
- **The committed index is large** (63 MB and 83 MB of vectors). Do not rebuild it casually: each rebuild adds
  its size to the repository again.
- **Qdrant's in-process mode** warns above 20,000 points and has no payload index. The warning is harmless, and the
  missing index is the filtered-search latency above.
