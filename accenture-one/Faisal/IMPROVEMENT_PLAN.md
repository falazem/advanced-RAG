# FinanceBench: plan to improve the baseline

Written 2026-12-01 after the plain and table-aware baselines (see `README.md`).
Rewritten 2026-12-02 to start from Dmitry's metadata-filtered run
(`../Dmitry/README.md`), and to correct the diagnosis after a closer look at
the per-question data.

**Target metrics:** answer correctness, false "not stated", failure@10 and
MRR. Correct abstention on nulls is the guard: no change is kept if it buys
correctness with confident wrong answers.

## Where we are

All runs use the 200-question golden set (150 answerable, 50 null), dense
`bge-small-en-v1.5` retrieval at k = 10, `gemini-3.5-flash-lite` for
generation and `gemini-3.8-flash` for judging.

| Metric | Plain, all 84 filings | **Plain + metadata filter (baseline)** | Oracle: told the gold filing |
|---|---|---|---|
| Answer correctness (150) | 0.20 | **0.32** | not run |
| False abstention ("not stated" on an answerable) | 0.75 | **0.61** | not run |
| failure@10 (149 covered) | 0.617 | **0.403** | 0.356 |
| MRR@10 | 0.165 | **0.296** | 0.338 |
| Correct when it attempts an answer | 0.81 | 0.81 | — |
| Correct abstention on nulls | 0.98 | 0.98 | — |
| Cost / latency per question | $0.0012 / 0.71 s | $0.0015 / 1.64 s | — |

The baseline is plain 1,200-character chunks with the filter at level `full`.
Its scores are in `../Dmitry/outputs/rag_eval/plain/full/scores.json`. It fixes
21 questions and breaks 3 against the unfiltered run (exact McNemar
p = 0.0003).

### Rerun in this workspace, both chunkings (2026-12-02)

`run_filtered.py` runs Dmitry's eval unchanged, writing to
`outputs/filtered/rag_eval/<strategy>/full/`. Both runs share one model-call
cache in `outputs/cache/filtered/`, so the parse is identical for all 200
questions and only the chunking differs. The two runs cost $2.49.

| Metric | Dmitry's plain | **Plain, rerun (reference)** | Table-aware |
|---|---|---|---|
| Answer correctness (150) | 0.320 (48) | **0.313 (47)** | 0.307 (46) |
| False abstention | 0.607 | **0.607** | 0.607 |
| Correct abstention on nulls | 0.98 | **0.98** | 0.98 |
| failure@10 | 0.403 | **0.403** | 0.450 |
| MRR@10 | 0.296 | **0.299** | 0.314 |
| Correct when it attempts | 0.81 | 0.80 | 0.78 |
| Wrong answers (attempted, incorrect) | — | 12 | 13 |
| Faithfulness / ALCE citation precision | 0.878 / 0.721 | 0.899 / 0.697 | 0.863 / 0.732 |
| Cost per question / prompt tokens | $0.0015 | $0.0015 / 3,825 | $0.0013 / 3,008 |

- **The baseline reproduces.** Retrieval is identical. Correctness differs by
  one question, which is generation or judge drift at temperature 0.
  **From here on, the reference is the plain rerun (0.313).** Every new arm
  shares its cache, so paired tests compare like with like.
- **Table-aware ties with plain.**
  - **Correctness:** 47 against 46 (both 33, plain only 14, table-aware only
    13, exact McNemar p = 1.0).
  - **Retrieval:** hit@10 89 against 82 (p = 0.31).
  - **Where table-aware helps:** domain-relevant questions (correctness 0.28
    against 0.22, MRR 0.21 against 0.14), and it costs 21% fewer prompt
    tokens.
  - **Where plain helps:** novel-generated (0.40 against 0.34) and the
    retrieval of metrics-generated questions.
- **The two chunkings answer different questions correctly.** Either one gets
  60 right (0.40), against 47 for plain alone, so they retrieve different
  evidence. That suggests fusing both indexes as a candidate pool (Phase E3).
  The 60 is an oracle choice and partly noise, not a reachable score.
- **The reader problem holds with the filter on.** With a gold-page chunk in
  the top 10, plain gets 44% right and says "not stated" on 48% (89
  questions). Without one, it gets 13% right (61 questions).
- **The noise floor:** two equivalent systems disagree on 27 of 150 questions.
  Only paired tests with large discordant splits are worth acting on.

## What the data says

The per-question numbers below are from the unfiltered run
(`outputs/per_question.csv`), because the filtered run's per-question file was
not committed. The shares should carry over, since the filter changes which
filing is searched, not how the reader behaves. Phase A re-measures them on
the filtered run.

### 1. The reader is a bigger bottleneck than we said

> **Corrected by Phase B.** Given the gold pages, today's reader scores 0.68
> against 0.31 in the pipeline. Most of the gap is therefore the *context*
> (fragments of tables plus distractors), not the reader. The "use about 0.44"
> below measures chunked context, not reader skill. The reasoning prompt still
> adds a significant 11 points (see the Phase B results).

The earlier diagnosis said generation is not the bottleneck, because the model
is right 81% of the time when it answers. That figure is selection-biased: the
model only attempts the easy questions.

**When the evidence is retrieved** (57 questions with a gold-page chunk in the
top 10):

| Outcome | Questions | Share |
|---|---|---|
| Correct | 25 | 44% |
| "Not stated" | 29 | 51% |
| Wrong | 3 | 5% |

**When it isn't** (93 questions): 5 correct, 84 "not stated", 4 wrong.

Correctness is therefore about two parts: whether the evidence reaches the
context, and whether the reader uses it.
- **Use is currently about 0.44.**
- **Coverage is about 0.60** with the filter.
- Raising only coverage, at today's use, caps correctness near 0.44.

### 2. The prompt is strict, and the reader declines evidence it has

`INLINE_TEMPLATE` (`aieng/advanced_rag/evaluation/citations.py`):
- says "Use only what the sources state. Add nothing from outside them";
- allows one to three sentences, with no room to work anything out;
- gives an exact fallback string, "Not stated in the provided sources.".

**Correction from the Phase A judge audit.** The model does calculate when the
question itself says "calculate" (fixed asset turnover, COGS margin, revenue
growth: all correct). The prompt does not block arithmetic outright. The
problem is how readily the model declines.

**Metrics-generated questions show it most.** Retrieval is fine (failure@10
0.21 scoped to the gold filing), yet 62% end in "not stated" with the filter
on.

**34 questions had every gold page in the top 10 and still ended in "not
stated":**
- **About two-thirds are split tables.** The retrieved chunks cover the gold
  page but hold only part of its figures: MGM accounts payable has 5 of 65
  evidence numbers in the context, and Block working capital 7 of 67. Phase D
  targets these.
- **About a third are reader failures.** Every evidence number is in the
  context and the model still declines: Amazon net income, Boeing's tax rate,
  JPM's segments. Phases B and C target these.

### 3. A hit is not the same as having the evidence

- **35 of 150 questions need two or more gold pages.** That is 46% of
  metrics-generated questions, such as a D&A margin that needs the income
  statement and the cash flow statement.
- **failure@10 counts a question as a hit when any single gold page is
  retrieved.** Even scoped to the gold filing, only 10 of the 35 have **all**
  their gold pages in the top 10.
- **One dense query for a question that needs two statements usually finds
  one of them.**

### 4. Retrieval failures sit in domain-relevant questions

Scoped to the gold filing:

| Question type | failure@10 | MRR |
|---|---|---|
| Domain-relevant | 0.58 | 0.16 |
| Novel-generated | 0.26 | 0.46 |
| Metrics-generated | 0.21–0.38 | 0.33–0.40 |

Domain-relevant questions are conceptual, for example "Does AMD have a
reasonably healthy liquidity profile based on its quick ratio?". They don't
name the line items the answer needs (cash, receivables, current liabilities),
so a small embedder matches the wrong passages. Some of the 0.58 may also be
the qrels being strict about which page counts, which the judge audit and the
page-level metrics will show.

### 5. The null guard is too weak for what comes next

Every generation change below makes the model more willing to answer. The
0.98 correct abstention comes from easy nulls:
- 13 of the 17 line-item nulls borrow another industry's metric;
- one null (`null_wfy_00839`) is ambiguous;
- there are no out-of-scope questions.

A braver prompt would pass this guard while hallucinating on realistic
near-misses, so **the nulls have to be fixed before generation is tuned, not
after.**

## Ground rules for every experiment

- **The models stay fixed unless the step says otherwise:**
  `gemini-3.5-flash-lite` generates and parses, `gemini-3.8-flash` judges, and
  the cap is $12 per process.
- **The filter stays on at level `full`.** Freeze the parser prompt and the
  relaxation order.
- **One runner.** Add `--filter {none,company,company_year,full}` to
  `run_baseline.py`, importing `filtering` and `stamping` from `../Dmitry/`.
  Every experiment is a flag, writing to `outputs/<strategy>/<variant>/`.
- **Reproduce first.** The runner must reproduce Dmitry's `full` run
  (failure@10 0.4027, correctness 0.32). Cache the parse once and share it
  across arms, since two call paths disagreed on 3 of 200.
- **Both chunkings at every checkpoint.** Run plain and table-aware side by
  side in Phases C, D and E. Both indexes are already built and committed, so
  each extra arm costs about $0.50–1 and no re-embedding.
  - The open question is whether table-aware's better ranking
    (MRR 0.311 against 0.296 with the filter) beats plain's better hit rate
    (failure@10 0.403 against 0.450).
  - Its value should grow with a reader that calculates, because whole tables
    carry every input figure.
  - Its chunk-level qrels differ from plain's, so failure@10 and MRR are not
    strictly comparable across chunkings. Compare the two on the page-level
    metrics from Phase A.
- **Retrieval-only first.** Every retrieval change is scored for failure@10,
  MRR and coverage before any end-to-end run. Those runs cost nothing beyond
  query-side model calls.
- **Dev and test split.** Fix a stratified split now: 51 dev questions (17 per
  question type, fixed seed) and 99 test questions.
  - Iterate prompts and settings on dev only.
  - Report test and all 150 for each kept change.
  - The filter was tuned on all 150, so the split protects only what comes
    after it.
- **Paired tests.** Use exact McNemar on correctness against the previous best,
  and report the discordant counts.
  - The 95% interval on 0.32 over 150 is about ±7.5 points, so treat unpaired
    deltas under about 10 points as noise.
- **Metrics on every run**, with each broken down by question type:
  - **primary:** correctness, false abstention, correct abstention on the
    hardened nulls;
  - **retrieval:** failure@10, MRR, all-gold-pages coverage@k;
  - **answers:** wrong-answer rate (attempted and incorrect);
  - **use:** correct given covered;
  - **secondary:** ALCE citation precision, cited page is a gold page, context
    tokens, cost and latency.
- **Keeping a change:** a change is kept only if it is significant on
  correctness, or neutral on correctness with a clear gain on a target metric
  at an acceptable cost. In both cases correct abstention on the hardened nulls
  must not fall by more than a few points.

## Phase A: measurement and guard (about 2 h, about $1)

Nothing here moves the metrics, but every later decision depends on it.

1. **Reproduction: done** (see the rerun above). `run_filtered.py` is enough
   for now. Add the `--filter` flag to `run_baseline.py` when a phase needs
   the runner's own flags, and check it against the rerun's
   `per_question.csv`.
2. **New metrics** in the runner:
   - all-gold-pages coverage@k for chunks, and later for pages;
   - page-level hit and MRR, where a page is a hit when any retrieved chunk
     lies on it;
   - correct given covered, and abstained given covered;
   - per-type breakdowns.

   Port Kavita's `extra_metrics.py` (precision@k, the judge-based null check,
   the easy/hard null split) from `feature/retrieval-metrics-no-citation-kg`.
   Copy the module, not her folder.
3. **Harden the nulls:**
   - regenerate the 17 line-item nulls with same-industry metrics;
   - replace `null_wfy_00839`;
   - add about 15 out-of-scope questions: people, opinions, and companies not
     in the corpus.

   Re-run the baseline on the new set, which becomes the guard number. Ben's
   tests (`eval-questions-bs`, `accenture-one/bs/tests/`) can be adapted.
4. **Judge audit.** Hand-check 20 verdicts (10 correct, 10 incorrect), half of
   them numerical, and record agreement. Rounding and unit tolerance matter
   once the model calculates.

### Phase A results (2026-12-02)

1. **Reproduction:** done (see the rerun above).
2. **Metrics:** `analyze_run.py RUN [RUN_B]` adds, with no model calls:
   - all-gold-pages coverage@k, page recall and precision@k;
   - correct and "not stated" given covered;
   - the wrong-answer rate;
   - per-type and dev/test breakdowns;
   - paired McNemar between two runs.

   On the plain reference:
   - all_pages@10 is 0.507 (hit@10 0.593);
   - **with every gold page retrieved, correctness is only 0.49**;
   - only 9 of the 35 multi-page questions are fully covered.

   The dev/test split is in `outputs/split.json`: 51 + 27 dev, 99 + 38 test,
   with a fixed seed. Kavita's judge-based null check is deferred to Phase C,
   where answers gain a working section and exact-string abstention detection
   stops being enough.
3. **Null set v2:** `build_nulls_v2.py` writes
   `outputs/golden_dataset_v2.jsonl` (150 + 65 nulls), for $0.50. v1 files are
   untouched.
   - **Kept:** 16 wrong-year nulls (`null_wfy_00839` dropped) and 16
     nonexistent-segment nulls.
   - **New:**
     - 17 line-item nulls that fit the company's own industry (AMD's EPYC
       revenue, Boeing's 737 against 787 revenue, Verizon's prepaid ARPA);
     - 1 wrong-year null;
     - 15 out-of-scope nulls: 7 about peers not in the corpus (Comcast,
       Oracle, Capital One, ...) and 8 about things filings don't contain
       (share price, analyst ratings, private remarks).
   - **All 33 new nulls passed the CRUMQs check** (74 of 76 candidates
     passed). I hand-checked two borderline ones against the corpus.
   - **Today's reader declines all 65,** on both chunkings (1.00). It also
     declines 61% of answerables, so it doesn't stress the guard. v2 earns its
     keep from Phase C on.
   - **The reference on v2:** `outputs/filtered_v2/rag_eval/plain/full`, with
     correctness 0.313 (47) and null abstention 1.00 (65 of 65). Every later
     arm is scored on v2.
4. **Judge audit,** first pass by Claude. 20 attempted answers are in
   `outputs/logs/judge_audit.jsonl` (git-ignored, FinanceBench text).
   - **Judged correct (10):** all 10 agree.
   - **Judged incorrect (10):** 6 agree. One is a clear judge error: CVS legal
     battles, a valid "yes" with examples, marked wrong for omitting others.
     Three are strict but defensible: AmEx regions against countries, Amcor's
     87% employee share omitted, and PepsiCo's two $4.2B facilities not summed.
   - **So the judge leans strict and passes no wrong answers.** Correctness may
     be understated by a few points.
   - **Still to do:** Faisal to confirm the four disputed verdicts.

## Phase B: oracle decomposition (about 1 h, about $2)

Give the reader FinanceBench's gold pages directly, on all 150, as a 2 × 2:

| | Current prompt | Reasoning prompt |
|---|---|---|
| `gemini-3.5-flash-lite` | B1 | B2 |
| `gemini-3.8-flash` | B3 | B4 |

**The reasoning prompt** keeps the citation rules and the exact abstention
string, and adds:
- **calculation is allowed:** figures from the sources may be combined into a
  ratio, margin, growth rate or unit conversion, citing every input;
- **a short working section** before a final `Answer:` line, so the abstention
  check reads only the final line;
- **judgement questions** ("is the liquidity healthy?") get a conclusion
  grounded in the figures;
- **"not stated" only when an input figure is missing**, not when the
  arithmetic is not written out in the sources.

**What it decides:**
- **The ceiling** for each prompt and model: the best correctness that perfect
  retrieval could reach.
- **B2 − B1** is the share of false "not stated" caused by the prompt.
- **B3 − B1** is the share caused by the model.
- **The gate:** the best cell sets the reader for every later phase. If B4 is
  far above B2, the cost of `gemini-3.8-flash` as generator is worth pricing.
  A judge from another model family is then needed, so the generator isn't
  graded by its own family.

### Phase B results (2026-12-02)

`run_oracle.py` covers all 150 answerables, judged by `gemini-3.8-flash`, for
$1.49. The per-question files are in `outputs/oracle/<cell>/`, and
`outputs/oracle/summary.json` has the paired tests.

| Cell | Reader | Correctness | Not stated | Wrong | Cost / q | Domain / metrics / novel |
|---|---|---|---|---|---|---|
| B1 | inline prompt, flash-lite (today's) | 0.680 (102) | 0.240 | 0.080 | $0.0006 | 0.60 / 0.88 / 0.56 |
| **B2** | **reasoning prompt, flash-lite** | **0.787 (118)** | **0.120** | 0.093 | $0.0010 | 0.78 / 0.86 / 0.72 |
| B3 | inline prompt, 3.8-flash | 0.747 (112) | 0.193 | 0.060 | $0.0019 | 0.62 / 0.94 / 0.68 |
| B4 | reasoning prompt, 3.8-flash | 0.827 (124) | 0.107 | 0.067 | $0.0030 | 0.80 / 0.96 / 0.72 |

**Paired tests on correctness:**

| Comparison | Fixed / broken | p |
|---|---|---|
| Prompt, B2 vs B1 | 21 / 5 | **0.003** |
| Model, B3 vs B1 | 17 / 7 | 0.064 |
| Model over the reasoning prompt, B4 vs B2 | 14 / 8 | 0.29 |
| Both, B4 vs B1 | 26 / 4 | 0.0001 |

**What it shows:**
- **Context is the main bottleneck.** The same reader scores 0.68 on gold
  pages and 0.31 on filtered top-10 chunks. That gap of about 37 points
  belongs to retrieval and context, so Phase D (whole pages) and Phase E
  (ranking) carry the most weight.
- **Metrics-generated questions are a context problem only.** With gold pages,
  even today's prompt gets 0.88, against 0.32 in the pipeline. The model
  calculates fine once the whole table is in front of it.
- **Domain-relevant and novel-generated questions are also a reader problem.**
  The reasoning prompt lifts them from 0.60 to 0.78 and from 0.56 to 0.72.
  Today's prompt declines judgement questions ("capital-intensive?",
  "improving margin?").
- **Whole pages work even for multi-page questions.** Correctness is 0.77 for
  B2 and 0.91 for B4, so a reader handles two statements fine when both pages
  are present.
- **The wrong-answer rate barely moves** (0.08 to 0.09) while "not stated"
  halves. The braver prompt does not buy its gains with confident errors on
  answerables. Phase C checks the nulls.

**Gate: B2 becomes the reader** (`readers.REASON_TEMPLATE`, flash-lite).
- The prompt effect is significant.
- `gemini-3.8-flash` over it is not (p = 0.29), at three times the cost.
- B3 and B4 were also judged by their own model.
- Revisit `gemini-3.8-flash` once Phases D–E have closed the context gap, with
  a judge from another family.

**Ceiling with B2:** about 0.79 correctness, if retrieval delivered the gold
pages.

**Caveat:** the reasoning prompt was changed once, after a 6-question smoke run
(the judgement-term rule), so those 6 count as seen.

## Phase C: the better reader on today's retrieval (about 1 h, about $2)

Run the Phase B winner end to end with the filter and dense top 10, unchanged.
- **Expected:**
  - most of the 29 retrieved-but-"not stated" questions, which in Phase A's
    filtered numbers are about 43;
  - fewer false "not stated";
  - more wrong answers, watched through the hardened nulls and the
    wrong-answer rate.
- **Likely the largest single jump in correctness and false abstention.**
  Failure@10 and MRR don't change.

### Phase C results (2026-12-02)

`run_filtered.py --reader reason` uses the B2 reader on the filtered dense
top 10, scored on null set v2. The two runs cost $2.46. Results are in
`outputs/filtered_v2_reason/rag_eval/<strategy>/full/`, and `comparison.json`
pairs each against the inline reference.

| Metric | Plain inline (ref.) | **Plain reason** | Table-aware inline | Table-aware reason |
|---|---|---|---|---|
| Answer correctness (150) | 0.313 (47) | **0.380 (57)** | 0.307 (46) | 0.387 (58) |
| Correctness, test split (99) | 0.333 | 0.404 | 0.283 | 0.364 |
| False "not stated" | 0.607 | **0.507** | 0.607 | 0.533 |
| Wrong answers (attempted, incorrect) | 0.080 | 0.113 | 0.087 | 0.080 |
| Correct abstention, v2 nulls (65) | 1.00 | 0.97 (63) | 1.00 | 1.00 |
| Correct given a gold chunk in the top 10 | 0.44 | 0.51 | 0.40 | 0.55 |
| Correct given all gold pages in the top 10 | 0.49 | 0.57 | 0.46 | 0.63 |
| Faithfulness / ALCE precision | 0.899 / 0.697 | 0.912 / 0.726 | 0.863 / 0.732 | 0.862 / 0.743 |
| Cost / generation latency per question | $0.0015 / 0.62 s | $0.0019 / 0.96 s | $0.0013 / 0.68 s | $0.0016 / 0.86 s |

- **Kept.** Plain fixes 13 and breaks 3 (p = 0.021). Table-aware fixes 14 and
  breaks 2 (p = 0.004).
  - Novel-generated gains most on plain (0.40 to 0.50). Domain-relevant gains
    most on table-aware (0.28 to 0.36).
  - Failure@10 and MRR are unchanged, since retrieval didn't change.
- **The guard holds.** Plain's two "failed" nulls are not hallucinations:
  - `null_wfy_04254` says the figure "cannot be calculated because the sources
    do not provide data for 2024". That is a refusal the exact-string check
    misses.
  - `null_uli2_00460` gives Best Buy's combined "Computing and Mobile Phones"
    figure and says computing alone isn't broken out. That is a hedged
    partial answer.

  Port Kavita's judge-based null check before the next comparison, so these
  are scored as what they are.
- **Wrong answers rise on plain** (12 to 17) but not on table-aware (13 to 12).
  Watch this in Phase D.
- **Far from the ceiling.** 0.38 against B2's 0.79 on gold pages. The 41-point
  gap is the context, which Phase D targets.
- **New reference:** plain with the reason reader,
  `outputs/filtered_v2_reason/rag_eval/plain/full` (0.380). Table-aware ties
  (58 against 57), and keeps running alongside.
- **One quirk:** the scores.json `config.generation.template` still says
  `INLINE_TEMPLATE`, because Dmitry's eval hard-codes the label. The folder
  name records the reader.

## Phase D: whole pages in the context (about 2 h, about $5)

Search chunks as now, and send each chunk's full page from Docling's
`pages/p###.md`, which keeps tables whole. This fixes tables split across
chunks.

**How pages are chosen:**
- map the top chunks to their pages and drop duplicates;
- order pages by their best chunk score;
- cap at the pages of the top 5 chunks, or about 10k tokens.

**Labels:** `[n] 3M_2018_10K, p. 47`, which gives a deterministic "cited page
is a gold page" metric.

**Arms:**
- **D1** page only;
- **D2** page plus the next page, for tables that cross a break;
- **D3, control:** k = 20 chunks with no expansion, at about the same context
  size.

**Expected:** coverage of the figures rises (Dmitry's proxy goes from 41% to
97% of the evidence numbers), and correctness given covered rises with it. The
risks are distractor numbers and more answers on nulls.

### Phase D results (2026-12-02)

`run_filtered.py --context ...` (`context.py`) uses the reasoning reader on
null set v2. Retrieval is unchanged, so failure@10 and MRR equal the
reference. The four runs cost $8.62.

| Arm | Correctness | Test split | Not stated | Wrong | v2 nulls | Prompt tokens | Cost / q | vs reference |
|---|---|---|---|---|---|---|---|---|
| Reference: top 10 chunks | 0.380 (57) | 0.404 | 0.507 | 0.113 | 0.97 | 4,061 | $0.0019 | — |
| D1: pages of the top 5 chunks | 0.520 (78) | 0.515 | 0.393 | 0.087 | 1.00 | 6,797 | $0.0027 | +26 / −5, p = 0.0002 |
| **D2: + the next page** | **0.547 (82)** | **0.545** | **0.353** | 0.100 | 0.985 | 9,276 | $0.0035 | +30 / −5, p < 0.0001 |
| D3: top 20 chunks (control) | 0.493 (74) | 0.535 | 0.433 | 0.073 | 1.00 | 7,698 | $0.0030 | +19 / −2, p = 0.0002 |
| D1 on table-aware | 0.453 (68) | 0.444 | 0.427 | 0.120 | 1.00 | 5,384 | $0.0023 | +21 / −11, p = 0.11 |

- **Whole pages are the largest gain so far:** +17 points with D2.
  - The guard holds: one v2 null missed, and wrong answers are 0.10 against
    0.11.
  - Citation precision rises (ALCE 0.73 to 0.80 for D1).
- **The arms are right on different questions:**
  - D2 does not beat D1 (+8 / −4, p = 0.39) or D3 (+23 / −15, p = 0.26)
    significantly;
  - pages win metrics-generated (D2 0.64 against D3 0.44);
  - 20 chunks win domain-relevant and novel-generated (0.42 and 0.62 against
    0.40 and 0.60);
  - **D2 or D3 is right on 97 questions**, against 82 for D2 alone. That led to
    the `hybrid` context: D2's pages, then the next 10 chunks from pages not
    yet shown.
- **Table-aware with pages is worse than plain with pages** (68 against 78).
  Its chunks map to pages less usefully, so plain is the chunking from here on.

### Phase E, retrieval lab (2026-12-02)

`retrieval_lab.py` runs on retrieval only, inside the filtered filings, with
no model calls. It took 39 minutes of CPU for 9,550 reranker pairs. Plain, 149
covered questions:

| Ranking | failure@10 | MRR@10 | Gold in top 50 | Top-5 pages hold a gold page | …all gold pages |
|---|---|---|---|---|---|
| dense (reference; reproduces 0.4027) | 0.403 | 0.299 | 0.886 | 0.450 | 0.376 |
| BM25 | 0.658 | 0.159 | 0.698 | 0.228 | 0.208 |
| dense + BM25, RRF | 0.450 | 0.262 | 0.852 | 0.383 | 0.342 |
| **`bge-reranker-base` over dense top 50** | **0.362** | **0.356** | 0.886 | **0.517** | **0.436** |
| `bge-reranker-base` over the RRF top 50 | 0.369 | 0.356 | 0.852 | 0.490 | 0.423 |

- **BM25 and fusion are dropped for good.** Fusion is worse at 10 and shrinks
  the pool's recall at 50.
- **The reranker lifts MRR by 0.06 and improves the pages Phase D builds on.**
  The hit@10 change is not significant on its own (+24 / −18).
  - By type it helps metrics-generated most (MRR 0.39 to 0.49) and
    domain-relevant barely (0.14 to 0.16). Query rewriting (E1) is still the
    lever for domain-relevant.
- **In the pipeline:** `run_filtered.py --rerank BAAI/bge-reranker-base`.
  Scores are cached in `outputs/cache/rerank/`.

### Phase E, end to end (2026-12-02)

These runs combine the reranker with the Phase D contexts (plain, reasoning
reader, v2 nulls), for $6.21.

| Arm | Correct | Test split | Not stated | Wrong | v2 nulls | failure@10 | MRR | Cost / q | vs D2 |
|---|---|---|---|---|---|---|---|---|---|
| D2: pages + next page, dense | 0.547 (82) | 0.545 | 0.353 | 0.100 | 0.985 | 0.403 | 0.299 | $0.0035 | — |
| Reranker + pages + next page | 0.567 (85) | 0.596 | 0.287 | 0.147 | 1.00 | 0.362 | 0.356 | $0.0035 | +18 / −15, p = 0.73 |
| **Reranker + hybrid** | **0.600 (90)** | **0.636** | **0.260** | 0.140 | 0.985 | **0.362** | **0.356** | $0.0046 | +18 / −10, p = 0.18 |

- **Reranker + hybrid is the best configuration so far,** in
  `outputs/e_rerank_hybrid/`. Against the Phase C reference (0.380) it fixes 40
  and breaks 7 (p < 0.00001).
  - Its gain over D2 alone is not significant. It leads on every target metric
    and on the test split, at $0.0011 more per question.
  - By type: domain-relevant 0.48, metrics-generated 0.72, novel-generated
    0.60.
- **The reranker moves failure@10 and MRR end to end:** 0.403 to 0.362 and
  0.299 to 0.356. all_pages@10 goes from 0.51 to 0.56.
- **Watch: wrong answers rise from 0.10 to 0.14.** The reader now attempts 111
  of 150, with 90 correct, so precision on attempted is 0.81. The null guard
  holds (64 of 65; `null_wfy_06741` missed).

### Phase E1/E2, query rewriting (2026-12-02)

`rewrite.py` makes one flash-lite call per question and returns one to three
queries that name the statement and line items. `retrieval_lab.py --rewrite`
scores it on retrieval alone, for about $0.05.

| Ranking (149 covered) | failure@10 | MRR@10 | all_pages@10 | Top-5 pages hold a gold page |
|---|---|---|---|---|
| dense | 0.403 | 0.299 | 0.510 | 0.450 |
| reranker over dense | 0.362 | 0.356 | 0.564 | 0.517 |
| **rewrite: RRF of the question + rewritten queries** | 0.289 | 0.404 | 0.638 | **0.584** |
| rewrite, then reranked with the question | 0.329 | 0.370 | 0.597 | 0.524 |
| **rewrite RRF + reranked dense, fused** | **0.248** | **0.414** | **0.658** | 0.577 |

- **Rewrite against dense:** hit@10 +22 / −5 (p = 0.002), MRR p < 0.0001.
  Domain-relevant MRR goes from 0.14 to 0.23, metrics-generated from 0.39 to
  0.59.
- **Reranking the rewrite pool with the original question hurts.** Fusing the
  two rankings helps instead (hit@10 +16 / −10 against rewrite alone).

**End to end, rewrite + hybrid** (`outputs/e_rewrite_hybrid/`, $3.67):

| Metric | Value |
|---|---|
| Correctness | **0.640** (96 of 150), test split 0.647 |
| False "not stated" | 0.260 |
| Wrong answers | 0.100 |
| v2 nulls declined | 64 / 65 |
| failure@10 / MRR | 0.289 / 0.404 |
| Faithfulness | 0.940 |
| Domain / metrics / novel | 0.58 / 0.76 / 0.58 |

- **Against the Phase C reference:** +43 / −4 (p < 10⁻⁸).
- **Against reranker + hybrid:** +14 / −8 (p = 0.29).
- **The two arms are complementary:** reranker + hybrid or rewrite + hybrid is
  right on 104 questions.

**End to end, rewrite and reranker fused + hybrid** (`--rewrite --rerank`,
`outputs/e_fused_hybrid/`, $3.64). The run reproduces the lab's retrieval
exactly:

| Metric | Rewrite + hybrid | Fused + hybrid |
|---|---|---|
| Correctness | 0.640 (96) | **0.653 (98)** |
| Test split (99) | 0.647 | **0.677** |
| False "not stated" | 0.260 | **0.240** |
| Wrong answers | **0.100** | 0.107 |
| v2 nulls declined | 64 / 65 | **65 / 65** |
| failure@10 / MRR | 0.289 / 0.404 | **0.248 / 0.414** |
| all_pages@10 | 0.633 | **0.653** |
| Faithfulness | **0.940** | 0.889 |
| Domain / metrics / novel | 0.58 / 0.76 / 0.58 | 0.58 / 0.74 / 0.64 |
| Cost / question | $0.0047 | $0.0046 + CPU rerank |

- **Against rewrite + hybrid:** +13 / −11 on correctness (p = 0.84), +16 / −10
  on hit@10 (p = 0.33). Every point estimate moves the right way except
  faithfulness, but none of the differences is significant.
- **Against the Phase C reference:** +45 / −4 (p < 10⁻⁸).
- **Decision:** fused + hybrid is the best point estimate and the new reference
  configuration. Rewrite + hybrid is the cheaper equal, since it needs no
  cross-encoder (about 40 min of CPU per pass). Investigate the faithfulness drop
  (0.94 to 0.89) before treating fused as strictly better.

**Deeper context: more chunks after the pages** (`--hybrid-extra`, fused +
hybrid, `outputs/e_fused_hybrid_x20/` $4.67 and `outputs/e_fused_hybrid_x45/`
$6.47). The hybrid context adds 10, 20 or 45 chunks after the pages of the top
5. Retrieval and the scored top 10 are unchanged, so failure@10 and MRR stay at
0.248 / 0.414. The fused ranking holds a gold chunk at rank 10 for 0.752 of the
questions, at rank 20 for 0.839 and at rank 50 for 0.893.

| Metric | +10 chunks (reference) | +20 chunks | +45 chunks |
|---|---|---|---|
| Correctness | 0.653 (98) | 0.673 (101) | **0.687 (103)** |
| Test split (99) | 0.677 | 0.687 | **0.717** |
| False "not stated" | 0.240 | 0.233 | **0.187** |
| Wrong answers | 0.107 | **0.093** | 0.127 |
| v2 nulls declined | **65 / 65** | 64 / 65 | **65 / 65** |
| Faithfulness | 0.889 | **0.894** | 0.865 |
| Prompt tokens / cost per question | 12.8k / $0.0046 | 16.4k / $0.0057 | 23.0k / $0.0077 |
| Domain / metrics / novel | 0.58 / 0.74 / 0.64 | 0.56 / 0.80 / 0.66 | 0.60 / 0.84 / 0.62 |

- **Against +10:** +9 / −6 for +20 (p = 0.61), +12 / −7 for +45 (p = 0.36).
  Neither is significant.
- **The trade:** +45 turns 8 "not stated" into 5 more correct and 3 more wrong
  answers. Its wrong-answer rate (0.127) is the highest of any kept arm, and
  faithfulness falls again. +20 gains less but lowers the wrong-answer rate.
- **Decision:** +45 is the best point estimate on correctness and on the test
  split. +20 is the balanced choice when wrong answers count against us. The
  next experiments (statement router, retry) run on +20, since they add context
  of their own.

### Phase F, statement router and definitions sheet (2026-12-02)

**Why.** On the fused + 10 run, 52 answerable questions were wrong or declined:
- 23 had no gold chunk in the top 10;
- 18 had one, yet the reader said "not stated";
- 11 had one and the reader answered wrongly.

The working of the 18 showed two patterns. Half had one statement but not the other the question needs (cash
from operations but no current liabilities, the income statement but not accounts payable, a balance sheet cut
off before inventories). The other half were judgement or absence questions. A check of every
"expression = result" step in four runs found only 2 real arithmetic slips (one subtraction, one rounding). The
wrong numbers came from wrong inputs and wrong formulas, so a calculator tool was not built.

**Statement router** (`statements.py`, `--statements`), no model calls:
- **Finding the statements.** Every Docling page is scored by how many standard line items of a balance sheet,
  income statement or cash flow statement appear as table rows, plus a bonus when the statement's title is on
  the page. Among pages within a point of the best score, the one nearest the other statements wins, which
  separates the income statement from MD&A summary tables. The page before or after is added when the
  statement's first or last line is on it. 76, 79 and 75 of the 84 filings get a balance sheet, income
  statement and cash flow statement.
- **Deciding which ones a question needs.** `needed` reads the question and its rewrites using general analyst
  vocabulary ("quick ratio" implies the balance sheet; "free cash flow", the cash flow statement).
- **Adding them.** The needed statement pages of the top chunk's filing are added after the retrieved pages,
  capped at 30k characters.
- **Offline gate, using the gold filing:** the router pages hold a gold page for 78 of 150 questions, including
  all 50 metrics-generated ones and 10 of the 18 "evidence retrieved, not stated" questions.
- **The year rule.** The first run answered a wrong-year null: the Walmart FY2021–FY2023 question, answered from
  the FY2019 filing's statements. The router therefore stays off when the filter had to drop the fiscal year,
  which is how all 17 wrong-year nulls resolve. That changed no answerable result.

**Definitions sheet** (`readers.DEFINITIONS`, `--reader defs`): standard formulas, added before the abstention
rule:
- gross margin is not operating margin;
- EBITDA uses the depreciation and amortization line, not content amortization;
- free cash flow conversion is free cash flow / net income;
- averages of balance-sheet items, DPO, DIO, DSO, ROA, CAGR and the cash conversion cycle;
- an N-year average of a ratio is the mean of the yearly values;
- "improving" compares the latest period with the one before;
- round only at the end.

A definition stated in the question wins.

| Metric | +20 chunks (reference) | + statement router (year rule) | + router + definitions |
|---|---|---|---|
| Correctness | 0.673 (101) | **0.733 (110)** | 0.740 (111) |
| Test split (99) | 0.687 | 0.758 | **0.768** |
| False "not stated" | 0.233 | 0.147 | **0.107** |
| Wrong answers | **0.093** | 0.120 | 0.153 |
| v2 nulls declined | **64 / 65** | **64 / 65** | 63 / 65 |
| Faithfulness | **0.894** | 0.872 | 0.835 |
| Prompt tokens / cost per question | 16.4k / $0.0057 | 16.9k / $0.0059 | 17.4k / $0.0060 |
| Domain / metrics / novel | 0.56 / 0.80 / 0.66 | 0.58 / **0.92** / 0.70 | 0.64 / 0.92 / 0.66 |
| Evidence retrieved, "not stated" | 18 | 9 | 8 |

- **The router is significant:** +10 / −1 against +20 (p = 0.012), and on the test split +8 / −1 (p = 0.039).
  Metrics-generated questions go from 0.80 to 0.92. Of the 13 questions it stops declining, 10 become correct
  and 3 wrong. Two of the three are days-payable answers within 0.2% of the reference (93.88 against 93.86,
  63.99 against 63.86), which a judge with a numeric tolerance would accept.
- **The definitions sheet is not significant:** +10 / −9 (p = 1.0). It fixes what it was written for (the
  Netflix EBITDA, Boeing gross margin, Adobe operating margin and Adobe free cash flow conversion questions),
  but loses about as many unrelated qualitative questions. That churn is within the run-to-run noise. The
  wrong-answer rate rises to 0.153 (0.255 on dev), faithfulness falls to 0.835, and a nonexistent-segment null
  is answered.
- **Decision:** keep the router with the year rule (`outputs/f_statements_gated_x20/`, correctness 0.733, test
  0.758) as the new reference. Don't adopt the definitions sheet as written. Its targeted fixes are real, so the
  next attempt should apply it only when the router finds the question needs a statement, and then measure it
  with a judge that has a numeric tolerance.

### Step 1 of the next plan: measurement fix, two judges and adjudication (2026-12-03)

The reference pipeline (`f_statements_gated_x20`'s flags) rerun with `--judge-template fb --second-judge
claude-sonnet-5-5` (`judging.py`), on the 200-question set (v1, 50 nulls, `outputs/g_judged_v1/`) and on v2 (65
nulls, `outputs/g_judged_v2/`). Answers are byte-identical to the reference run; only the judging changed.
RAGAS and ALCE stay on the shared judge. Cost: $6.23 (of which Claude $4.80); v2 came from the cache.

| Metric | Value |
|---|---|
| Correctness, gemini-3.8-flash + tolerance prompt | 0.753 (113) |
| Correctness, claude-sonnet-5-5 + tolerance prompt | 0.713 (107) |
| Judge agreement / Cohen's kappa | 0.96 (6 disagreements) / 0.90 |
| **Adjudicated correctness** (agreed verdicts + 6 hand verdicts, `outputs/adjudication.json`) | **0.733 (110)**; dev 0.686, test 0.758 |
| failure@10 / MRR / recall@10 / nDCG@10 / doc-hit@10 | 0.248 / 0.414 / 0.337 / 0.292 / 0.993 |
| RAGAS faithfulness / answer relevancy (128 non-abstained) | 0.872 / 0.869 |
| ALCE citation precision macro / micro, recall | 0.769 / 0.711, 0.791 |
| Gold-page citation precision (macro) | 0.659 |
| False "not stated" | 0.147 |
| Nulls declined: v1 / v2 | 47 / 50 (0.94) / 64 / 65 (0.985) |

- **The tolerance rule is narrow:** it changes exactly 3 verdicts against the harness prompt, all rounding (Amazon
  DPO 93.88 vs 93.86, Block 381.6 vs 382, Corning DPO 63.99 vs 63.86).
- **The judges disagree in one direction only:** all 6 are Gemini "correct", Claude "wrong", on yes/no or open
  questions whose conclusion matches but whose figures or metric differ. Settled with one policy: a right
  conclusion with a stated figure outside tolerance is wrong (Verizon debt); a different but valid and true
  metric is right (Verizon capital intensity, Corning working capital under the standard definition); an
  answer from the wrong filing or period is wrong (Best Buy margins); hedged answers are not credited (AES ROA);
  MGM's dividend total is on the cash flow statement (correct).
- **Report the adjudicated number** (0.733) with the two judges as its bounds (0.713–0.753). The headline is
  unchanged from Phase F, but it now survives a cross-family judge.
- **The judge's `grounded` field is unreliable with whole pages:** the harness truncates every source to 1,200
  characters in the judge prompt, so Claude called MGM's figure unsupported although it is on page 61. Use RAGAS
  faithfulness (full contexts) for grounding.
- **Parsing:** Claude returned 2 of 150 replies the harness parser rejects (a trailing comma; the JSON written
  twice). `judging.clean_reply` keeps the last valid flat object.
- **v1 null misses:** Foot Locker CEO (the known ambiguous null, dropped in v2), JPM VaR "Q2 2026" (answered with
  2023 figures, a real wrong-year miss), Amcor same-store sales (answered with comparable constant-currency
  sales).

### Router audit (2026-12-03)

`audit_statements.py` shows every page the regex tagger picked (237 pages, 79 filings) to gemini-3.8-flash and
asks, from the page alone, which statement it is, whether it is the document's primary consolidated statement,
whether it is complete, and its period columns ($0.38, `outputs/statement_audit.jsonl`).

- **Tagger precision 228 / 237 (0.96):** balance 78 / 80, income 78 / 79, cash flow 72 / 78.
- **The 9 errors are structural, not random:** 6 are JPMorgan (a bank's statements share few industrial line
  items, so the tagger fell back to parent-company-only statements and a segment note), 1 is Amcor's Deed of
  Cross Guarantee balance sheet, 2 are earnings-release layouts. 13 answerables sit on these filings.
- **Need detection:** 78 of the 79 questions whose gold page is a tagged statement page are routed (recall
  0.99); 115 are routed in all (precision 0.68), at about 700 tokens per routed question.
- **The one regression is a vocabulary false positive:** "performed the best (by top line)" (Best Buy,
  `financebench_id_01902`) matched the income-statement vocabulary; with the income statement added the reader
  read "top line" as revenue share instead of growth.
- **Next (router v2):** the LLM verdicts as an ingestion-time verifier (drop or replace wrong tags), and
  `statements_needed` in the query parser, routed as the union with the regex vocabulary.

### Router v2: verified tags and LLM need detection (2026-12-03)

- **Ingestion-time verifier** (`audit_statements.py build` -> `outputs/statement_tags.json`, about $0.05): keeps
  every regex pick the LLM accepts; re-searches rejects and misses among the top candidates by table rows and,
  new, by line items anywhere in the text. 9 of 252 statement slots change: Amcor's balance sheet (guarantor
  sheet p106 -> p51), JPMorgan 2022 10-K balance / income / cash flow (parent-only and segment pages -> 162 / 160
  / 164), and wrong cash flow tags dropped on three JPMorgan 10-Qs and an Amcor earnings release. **JPMorgan's
  10-K cash flow statement was parsed by Docling as text, not a table**, so the table-row scorer gave it 0; the
  text-level candidates find it. The JPMorgan 10-Q cash flow statements are still not found (no question needs
  them).
- **LLM need detection** (`needs.py`, gemini-3.5-flash-lite, one call per question, $0.02 for 200,
  `outputs/needs_llm.json`). Offline, against the 80 questions whose gold page is a verified statement page:

  | Detector | Answerables routed | Statement-gold caught | Nulls routed (of 50) |
  |---|---|---|---|
  | Regex | 116 | 79 | 43 |
  | LLM | 93 | 77 | 13 |
  | Union | 117 | 79 | 43 |

  The union is the regex in practice, so it was not run.
- **End to end, 200-question set, both judges** (paired against the reference `g_judged_v1`):

  | Run | Gemini | Claude | Adjudicated | Nulls | False "not stated" | Faithfulness | ALCE precision |
  |---|---|---|---|---|---|---|---|
  | Reference (regex tags, regex needs) | 113 | 107 | 110 | 47 / 50 | 0.147 | 0.872 | 0.769 |
  | A: verified tags, regex needs (`h_verified_regex`) | 113 | 107 | 110 | 47 / 50 | 0.140 | 0.865 | 0.767 |
  | B: verified tags, LLM needs (`h_verified_llm`) | 113 | 106 | 109–110 | 47 / 50 | 0.153 | 0.866 | 0.756 |

- **A changes 2 answers, neither verdict:** Amcor's quick ratio now gets the right balance sheet and is attempted
  but uses cash + receivables (0.53 -> 0.57 vs 0.67 -> 0.69: a formula error, the target of the scoped
  definitions sheet); JPMorgan's gross margin question still abstains (the reference says gross margin is not
  relevant for a bank: a judgement no statement page supplies).
- **B swaps 1 for 1 (Gemini; p = 1.0):** it fixes the Best Buy "top line" regression and loses 3M's "which
  segment dragged down growth": both are segment questions that need no primary statement, where an added page
  changed the reader's reading. That is sensitivity, not signal. Claude also splits on 3M's operating-margin
  drivers (`01226`, unsettled).
- **Decision:** router v2 is accuracy-neutral on FinanceBench. Adopt the verified tags (A) as the reference: same
  score, and correct tags on the bank and guarantor filings the benchmark barely covers. LLM need detection (B)
  routes 92 instead of 141 questions and 13 instead of 43 nulls at equal accuracy; it is the production design
  (a field in the parser call), but not the benchmark default, since it is not better here and ALCE precision
  drops 1.3 points.

### Step 2: a retrieval retry before "not stated" (2026-12-03)

`retry.py`, `run_filtered.py --retry`: on an abstention (the eval's own check, nulls included), one flash-lite
call writes up to 3 search queries for what the reader's working could not find; their dense top 50 in the
filtered filings is kept to the filing of the first search's top chunk, reranked by the cross-encoder against
the query and fused by RRF; up to 3 whole pages not already shown are added, and the reader answers once more.
200-question set, both judges, against `h_verified_regex`:

| Run | Gemini | Claude | Adjudicated | Nulls | False "not stated" | Wrong | Faithfulness | ALCE precision | Cost / question |
|---|---|---|---|---|---|---|---|---|---|
| Reference (`h_verified_regex`) | 113 | 107 | 110 | 47 / 50 | 0.140 | 0.107 | 0.865 | 0.767 | $0.0059 |
| Retry v1, unrestricted dense (`i_retry`) | 113 | 107 | 110 | 47 / 50 | 0.133 | 0.113 | 0.861 | 0.761 | $0.0061 |
| **Retry v2, top filing + reranker (`i_retry_v2`)** | **117** | **111** | **114 (0.760)** | 47 / 50 | **0.107** | 0.113 | 0.854 | 0.753 | $0.0062 |

- **v1 was a no-op.** It added a gold page for none of 16 retried answerables: the dense search drifted to
  the company's other filings (the filter often keeps several), and bge-small missed generic queries ("Item 3.
  Legal Proceedings", "customer concentration").
- **v2: +4 / −0 for both judges and adjudicated** (exact p = 0.125, the smallest possible with 4 discordant
  pairs), all on the test split (Gemini test 0.778 -> 0.818), no null answered (42 retried, 0 answered), one
  more wrong answer (AmEx operating margin, 0.107 -> 0.113). Fixed: JPMorgan gross margin ("not relevant for a
  bank"), Adobe free cash flow conversion, Ulta inventory drivers (the retry found the gold page), Best Buy
  acquisitions.
- **Only 1 of the 4 fixes came from a found gold page.** In Adobe and Best Buy the gold page was already in the
  top 10, and JPMorgan needed a judgement: the extra related pages made the reader commit. Of the 21
  declined answerables, 9 already had the gold page in the top 10, so most of what remains is the reader, and
  most remaining declines are qualitative (acquisitions, legal matters, spin-offs, customers), not missing line
  items.
- **Decision:** keep retry v2 in the stack (cost +$0.0003 per question, guards hold). It is re-tested with the
  whole stack in the final frozen run.

### Step 3: the definitions sheet, scoped (2026-12-03)

Two scopes on top of `i_retry_v2` (200-question set, both judges, adjudicated with the hand verdicts):
`--reader defs-scoped` gives the whole Phase F sheet to the questions the statement router added pages for;
`--reader defs-terms` gives those questions only the definitions whose terms they name (`readers.definitions_for`;
chosen after seeing the first run, so tuned on seen questions).

| Run | Adjudicated | Fixed / broken | p | Nulls | Wrong | False "not stated" | Faithfulness | ALCE precision |
|---|---|---|---|---|---|---|---|---|
| Reference (`i_retry_v2`) | 114 | | | 47 / 50 | 0.113 | 0.107 | 0.854 | 0.753 |
| `j_defs_scoped` | 119 | +7 / −2 | 0.18 | **46 / 50** | **0.127** | 0.080 | 0.833 | 0.723 |
| `j_defs_terms` | 116 | +5 / −3 | 0.73 | 47 / 50 | **0.133** | 0.087 | 0.870 | 0.745 |

- **The sheet fixes formula errors**: AMD's quick ratio, Adobe's operating margin, AmEx's gross margin, an EBITDA
  question, AES's ROA, Boeing's gross margin.
- **It also breaks answers, in three ways:** a definition overrides a judgement (JPMorgan: the gross-margin
  definition sent the reader looking for cost of sales at a bank, losing "not relevant for a bank"); it pulls
  "what drove X" answers off the narrative (Ulta SG&A, 3M operating margin); and arithmetic churn (Lockheed CAGR
  0.4% -> 0.5%). The whole sheet also answered a nonexistent-segment null (AMD "Automotive", with Embedded growth).
- **Neither scope passes the guards** (wrong ≤ about 0.12, nulls held): the gain is real but comes with the same
  churn as Phase F's unscoped sheet. **Decision: not adopted**; `i_retry_v2` (0.760) stays the reference.
- **A benchmark ambiguity to report:** the sheet's quick ratio is (cash + short-term investments + receivables) /
  current liabilities; FinanceBench's is (current assets − inventories) / current liabilities. Both are textbook
  definitions; the sheet was not changed to match.
- **Measurement fix:** hand verdicts are now tied to a hash of the exact final answer they were given on
  (`outputs/adjudication.json`, a list per question), and a hand verdict wins over the judges for that answer. Both
  judges called Corning's reworded but unchanged answer wrong in `j_defs_scoped`; a question-keyed verdict was
  never consulted. Earlier comparisons reproduce exactly.

### Step 4: contextual chunk headers (skipped, 2026-12-03)

Not run. Three things the data shows make it redundant here:
- **Company and year:** the metadata filter already restricts the search to the right filing (median 1
  candidate filing, gold-filing survival 0.993), so a company/year header on every chunk adds nothing.
- **Section context:** every top chunk already arrives as its whole page plus the next page.
- **Section headings:** Docling's page markdown has headings on only 14 of 11,649 pages, so a section-title
  header would be mostly empty.

Only 11 answerables are true retrieval misses that the router does not cover. Headers are a production item
for corpora without a reliable metadata filter.

### Step 5: frozen final run and two control arms (2026-12-03)

**Frozen stack:** `i_retry_v2`'s flags, unchanged, rerun from a clean output directory:

```
--reader reason --context hybrid --hybrid-extra 20 --rewrite --rerank BAAI/bge-reranker-base
--statements verified --retry --judge-template fb --second-judge claude-sonnet-5-5 --strategy plain
```

Outputs: `outputs/k_final_v1/` (50 nulls) and `outputs/k_final_v2/` (65 nulls). Both reproduce `i_retry_v2`
exactly (114 adjudicated; nulls 47/50 and 64/65).

**Two control arms, paired against the frozen pipeline:**
- **3.8-flash reader** (`run_filtered.py --generator gemini-3.8-flash`, `outputs/k_flash_v1/`): the same
  retrieval and context, a stronger reader.
- **Long context** (`run_longcontext.py`, `outputs/l_longcontext_v1/`): no retrieval. The flash-lite reader gets
  the whole gold filing (a median of 119k tokens). Each null gets its seed question's filing.

| Run | Adjudicated | Judges (Claude–Gemini) | vs frozen | Nulls (50) | False "not stated" | Wrong (Gemini) | Faithfulness | ALCE precision | Cost / q | Gen. latency (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Frozen pipeline** | **0.760 (114)** | 0.740–0.780 | — | 47 | 0.107 | 0.113 | 0.854 | 0.753 | $0.0062 | 1.1 s |
| 3.8-flash reader | 0.780 (117) | 0.747–0.787 | +9 / −6, p = 0.61 | **50** | 0.120 | **0.093** | **0.920** | **0.795** | $0.0152 | 4.4 s |
| Long context, gold filing | 0.793 (119) | 0.760–0.780 | +14 / −9, p = 0.40 | 46 | **0.053** | 0.167 | not scored | not scored | $0.0389 | 1.7 s |

**Cost and latency, fully counted** (README, "Cost and latency, full accounting"): the table's cost and latency
are the eval's own (parse + final answer, and the answer's service time). Counting every call the system makes,
including the rewrite, the retry's queries and first-pass answers, and the CPU reranker, the frozen pipeline costs
**$0.0080 and 18.4 s per question**; the 3.8-flash reader costs $0.0198 and 24.4 s. The reranker accounts for 14.3 s of
the 18.4 (0.178 s per pair on CPU, measured separately, because the runs read cached scores).

**Adjudication:** 12 hand verdicts were added, all under the step 1 policy and each tied to its answer's hash
(`outputs/adjudication.json`):
- **3.8-flash, 7 verdicts:**
  - correct: Corning (the standard working-capital definition), Verizon (a valid capital-intensity
    metric), Amcor (81 of 93 is the 87% share), 3M and American Water (the same substance or figure as the
    pipeline answers both judges accepted);
  - wrong: Best Buy (wrong period), AES (hedged).
- **Long context, 5 verdicts:**
  - correct: Verizon and CVS (valid capital-intensity bases), Costco (an exact match where Claude's reply
    failed to parse), Corning and American Water (as above).
- **Two of these override both judges** (Corning and American Water in the long-context arm), so its 0.793 sits
  above both judges' bounds. Under the judges alone it ties the pipeline.

**Reading the arms:**
- **Neither arm is significantly better** than the frozen pipeline.
- **The 3.8-flash reader is a quality upgrade rather than an accuracy upgrade:**
  - it declines every null and makes fewer wrong answers;
  - faithfulness rises by 6.6 points and ALCE precision by 4.2;
  - it costs 2.5× as much, with 4× the generation latency;
  - its fixes and breaks barely overlap, which is the same churn seen in every reader change.
- **Long context trades declines for wrong answers.** It almost never says "not stated", but it answers 25
  questions wrongly against 17, and declines 46 nulls against 47.
- **Long context gets filing selection for free.** It is handed the gold filing, which no production system
  is. Even so, it ties the pipeline at 6× the cost.
- **It fixes some period errors:** for example Best Buy, where the whole filing holds the FY2023 margins the
  retrieved pages lacked.
- **It loses narrative questions** that the router and retry pages answer, such as 3M's operating-margin
  drivers.
- **"Metadata filter, then the whole filing" is a viable production design** where filings fit in context.
  The filter keeps the gold filing for 99.3% of questions.

**Caveats for the write-up:**
- **The test split is not truly held out.** Every one of the 150 answerables was read while diagnosing
  failures, and several choices (the router's year rule, the retry's filing restriction, the definition
  scopes) were made after seeing per-question results. 0.760 is a tuned, in-sample figure.
- **A fresh set is needed for an out-of-sample number.** The FinanceBench questions outside the open sample,
  or new nulls, would give one.
- **The sample is small.** Two equivalent runs disagree on about 27 of 150 questions, and of the arms tested
  only the large steps (the filter, the reasoning reader, whole pages, rewriting, the router on the test split)
  are individually significant. The retry's +4 / −0 is consistent but not significant (p = 0.125).

**Final decision:** the frozen pipeline (`k_final_v1`, adjudicated **0.760**, judges 0.740–0.780, nulls
47/50 and 64/65, $0.0062 per question) is the result. The 3.8-flash reader is the upgrade path when null
safety and faithfulness matter more than cost.

## Phase E: retrieval (failure@10 and MRR) (about 3–4 h, under $1)

Each step is scored retrieval-only before it goes end to end.

1. **Rewrite the query for retrieval only.** The reader still sees the
   original question.
   - Strip instructions such as "Assume you are an analyst..." and "Answer in
     USD billions".
   - Expand the concept into the line items and statement it needs. "Quick
     ratio" becomes "cash and equivalents, short-term investments, accounts
     receivable, total current liabilities, balance sheet".
   - It costs one `flash-lite` call per question, which can be merged with the
     filter's parser call. **This targets domain-relevant questions.**
2. **One query per statement for multi-statement questions.** Each line-item
   query from step 1 retrieves on its own, and the results are merged by RRF.
   It is measured on all-gold-pages coverage for the 35 multi-page questions,
   where today only 10 are fully covered scoped.
3. **The candidate pool.** Measure recall@50 for:
   - dense only (89% within the filing today);
   - dense + BM25 with RRF;
   - the multi-query pool from step 2;
   - **plain + table-aware fused.** The same query runs against both
     committed indexes, and the results are merged by RRF and de-duplicated
     by page. The two chunkings get different questions right (60 either way
     against 47 for plain), and no re-embedding is needed.

   Dmitry tested fusion only at k = 10, where it lost. Fusion's job here is
   recall at 50, which hasn't been measured. Keep the best pool, and the
   simplest one on a tie.
4. **Cross-encoder rerank** the pool down to the top 10, and to the top 5
   feeding Phase D's pages.
   - Use `BAAI/bge-reranker-v2-m3`, or `bge-reranker-base` if CPU time is a
     problem. Time 200 questions × 50 pairs first.
   - Score with the original question and with the rewritten one.
   - **This is the main MRR lever:** within the filing the gold chunk is in the
     top 50 for 89% of questions but the top 10 for 60%.
5. **End to end:** one run of the best retrieval stack with the Phase C reader
   and Phase D pages.

## Phase F: only if the gates say so

- **One retrieval retry before "not stated"** (about $1). If the reader
  declines, it names the missing figure, one more filtered search runs for it,
  and the reader answers again. It runs only on abstained questions, so the
  cost is small. It targets multi-page questions that step E2 missed. The
  guard is the hardened nulls, where a retry must still end in "not stated".
  `implementations/agent_native_retrieval/` has patterns to reuse.
- **A stronger embedder.** This applies only if the pool's recall@50 is the
  binding limit after Phase E.
  - Re-embed 41k chunks with `bge-base` or `bge-large` on CPU, which takes
    hours, or with an API embedder through the proxy (about 12M tokens per
    chunking; price it first).
  - Re-export to `../financebench-index/` only if kept, since each export adds
    about 170 MB to git history.

## What is out, and why

- **Soft filtering:**
  - the hard filter keeps the gold filing for 149 of 150 questions;
  - 60 of the 61 retrieval misses are already inside the right filing;
  - a soft year boost would let back in the wrong-year chunks the filter
    removed.

  Revisit for real use, as a widen-when-weak fallback.
- **Context headers on chunks.** They help where routing fails, and routing
  rarely fails now. They would cost about 75 minutes of re-embedding and about
  170 MB of git history.
- **Simply raising k.** It doesn't fix split tables, and it adds distractor
  figures. It is kept only as Phase D's k = 20 control.

## Order, gates and budget

| Order | Step | Moves | Effort | LLM spend | Gate |
|---|---|---|---|---|---|
| 1 | A: measurement, hardened nulls, judge audit | trust in every number | 2 h | ~$1 | baseline reproduced, new guard number |
| 2 | B: oracle 2 × 2 | picks the reader | 1 h | ~$2 | best cell, and its ceiling |
| 3 | C: better reader, current retrieval | correctness, false "not stated" | 1 h | ~$2 | keep if significant, guard holds |
| 4 | D: whole pages (with k = 20 control) | correctness, false "not stated" | 2 h | ~$5 | keep the best arm |
| 5 | E: rewrite, multi-query, pool, rerank | failure@10, MRR, coverage | 3–4 h | <$1 retrieval-only, ~$2 end to end | each step retrieval-only first |
| 6 | F: retry loop, embedder (conditional) | the remaining misses | 2–4 h | ~$1–3 | only if the gates point there |
| | **Total** | | **about 11–14 h** | **about $14–16** | |

Each process keeps the $12 cap, and every call is cached, so re-runs are free.

**The expected path is a hypothesis to test, not a promise:**

| Step | Likely gain | Why |
|---|---|---|
| C, reader | Largest jump in correctness and false "not stated" | Use is the larger loss today (about 0.44 even with the evidence present) |
| D, pages | Further correctness gain | Figures cut off from split tables reach the reader |
| E, retrieval | failure@10 and MRR, and some correctness | Better ranking within the filing, and multi-page coverage |

Phase B's ceiling sets how far it can go.

## Deliverables

- A results table in `README.md`, one row per kept change, on test and on all
  150, with paired tests against the previous best and per-type breakdowns.
- Per-variant `per_question.csv` files, for error analysis.
- The final reader prompt, and the retrieval stack as flags on
  `run_baseline.py`.
- If a variant wins, the shared index in `../financebench-index/` gains page
  context, the filter and the reranker in `load.py`, so colleagues get the
  improved pipeline.
