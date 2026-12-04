#!/usr/bin/env python3
"""Run Dmitry's filtered end-to-end eval, writing to a copy under this folder.

Dmitry's ``config.OUT`` and ``config.CACHE`` point into ``../Dmitry/outputs``, whose
``scores.json`` files are committed. This wrapper redirects both before the eval
runs, so his results stay untouched:

* results go to ``outputs/<out>/rag_eval/<strategy>/<level>/`` (``--out``, default ``filtered``);
* the model-call cache goes to ``outputs/cache/filtered/`` (git-ignored), shared
  by every run, so every arm uses the same parse of each question and re-runs are free;
* ``--dataset`` swaps the golden set (default: v1, ``outputs/golden_dataset.jsonl``);
* ``--reader reason`` swaps the baseline's INLINE_TEMPLATE for ``readers.REASON_TEMPLATE`` (the Phase B
  winner), and makes citation parsing, the abstention check and the judges read only the final ``Answer:``
  section. The per-question ``answer`` column keeps the full reply, working included;
* ``--reader defs`` is the reasoning reader with ``readers.DEFINITIONS`` (standard analyst formulas and a rounding
  rule) added before the abstention rule (Phase F);
* ``--reader defs-scoped`` (step 3) gives the definitions sheet only to the questions the statement router added
  pages for, and the plain reasoning reader to the rest; ``--reader defs-terms`` gives those questions only the
  definitions whose terms they name;
* ``--context {chunks,pages,pages_next}`` and ``--context-n N`` change what the reader sees (``context.py``,
  Phase D): the top N chunks, or the whole pages of the top N chunks. Retrieval and the scored top 10 stay
  as they are, so failure@10 and MRR are comparable across arms;
* ``--rerank MODEL`` (Phase E) fetches the filtered dense top 50 and reorders it with a cross-encoder
  (``retrieval_lab.CachedReranker``, scores cached on disk) before the context is built. The scored top 10
  is then the reranked top 10, so failure@10 and MRR measure the reranker;
* ``--rewrite`` (Phase E1/E2, ``rewrite.py``) searches with the question and with one to three rewritten
  queries (one flash-lite call per question, cached; its cost is not in the per-question cost) and fuses the
  dense rankings by RRF. The reader still sees the original question;
* ``--statements`` (``statements.py``) adds the filing's balance sheet, income statement or cash flow statement
  pages when the question or its rewrites name or imply them, for the filing of the top-ranked chunk, unless the
  filter had to drop the fiscal year;
* ``--statements verified`` reads the LLM-verified tags (``audit_statements.py build``), and ``--needs llm`` or
  ``--needs union`` picks the statements with the LLM need detector (``needs.py``) or with it and the vocabulary;
* ``--retry`` (step 2, ``retry.py``): when an answer abstains, one flash-lite call names what the working could not
  find, a search for it adds up to 3 whole pages, and the reader answers once more;
* ``--generator MODEL`` swaps the reader (step 5's gemini-3.8-flash row); the parser, rewrites and retry queries
  stay on flash-lite;
* ``--hybrid-extra N`` sets how many chunks ``hybrid`` adds after the pages (default 10, ``context.HYBRID_EXTRA``);
* ``--judge-template fb`` judges correctness with ``judging.FB_JUDGE_PROMPT`` (numeric tolerance, units and formats)
  instead of the harness prompt, and ``--second-judge MODEL`` also judges correctness with a second model, e.g.
  ``claude-sonnet-5-5`` (``judging.py``: ``judges.jsonl`` and ``scores.json["judges"]``; RAGAS and ALCE stay on the
  shared judge).

    python run_filtered.py run --strategy plain
    python run_filtered.py run --strategy plain --dataset outputs/golden_dataset_v2.jsonl --out filtered_v2
    python run_filtered.py run --strategy plain --dataset outputs/golden_dataset_v2.jsonl --out filtered_v2_reason --reader reason
    python run_filtered.py run --strategy plain --dataset outputs/golden_dataset_v2.jsonl --out d1_pages --reader reason --context pages
    python run_filtered.py compare --strategy table_aware   # against the unfiltered baseline

Wrapper options go before the eval's own options.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DMITRY = HERE.parent / "Dmitry"
sys.path.insert(0, str(DMITRY))

import config  # noqa: E402  (Dmitry's config)

#: Questions the statement router added pages for; ``--reader defs-scoped`` gives only these the definitions sheet.
ROUTED: set[str] = set()


def use_reasoning_reader(module, definitions: bool = False) -> None:  # noqa: ANN001 - the eval module
    """Patch the eval module's prompt, token limit, citation parser and abstention check, in place."""
    from readers import REASON_DEFS_TEMPLATE, REASON_TEMPLATE, final_answer, is_abstention  # noqa: PLC0415

    original_parse, original_abstention = module.parse_inline, module.abstention
    module.INLINE_TEMPLATE = REASON_DEFS_TEMPLATE if definitions else REASON_TEMPLATE
    module.GEN_MAX_TOKENS = 2048

    def parse_final(query_id, text, evidence):  # noqa: ANN001, ANN202
        return original_parse(query_id, final_answer("reason", text), evidence)

    def abstention_final(raw, parsed):  # noqa: ANN001, ANN202
        final = final_answer("reason", raw)
        return "exact" if is_abstention(final) else original_abstention(final, parsed)

    module.parse_inline, module.abstention = parse_final, abstention_final


def use_scoped_definitions(module, terms: bool = False) -> None:  # noqa: ANN001 - the eval module
    """Step 3: the definitions sheet only for questions the statement router added pages for (``ROUTED``).

    Wraps the eval's ``build_prompt``, so the first answer and the retry's second answer use the same template.
    With ``terms`` (``--reader defs-terms``), only the definitions whose terms the question names
    (``readers.definitions_for``), and none when it names none.
    """
    from readers import REASON_DEFS_TEMPLATE, REASON_TEMPLATE, reason_template_for  # noqa: PLC0415

    original = module.build_prompt

    def build_prompt(question, evidence, template, max_chars):  # noqa: ANN001, ANN202
        if template is REASON_TEMPLATE and question in ROUTED:
            template = reason_template_for(question) if terms else REASON_DEFS_TEMPLATE
        return original(question, evidence, template, max_chars)

    module.build_prompt = build_prompt


def use_context(module, mode: str, n: int | None, rerank: str | None, strategy: str, rewrite: bool = False,  # noqa: ANN001
                hybrid_extra: int | None = None, statements: str | None = None, needs: str = "regex", retry: bool = False) -> None:
    """Replace the eval's ``retrieve_all``: optional reranking, then the reader's sources from ``context``."""
    import context  # noqa: PLC0415
    from context import DEFAULT_N, build_context  # noqa: PLC0415

    if hybrid_extra is not None:
        context.HYBRID_EXTRA = hybrid_extra
    from stamping import Retrieval  # noqa: PLC0415

    n = n or DEFAULT_N[mode]
    if mode != "chunks":
        config.MAX_CHARS = None  # whole pages: no per-source truncation in the prompt
    from retrieval_lab import POOL, CachedReranker, rrf  # noqa: PLC0415

    reranker = CachedReranker(rerank, strategy) if rerank else None

    def retrieve_all(stamped, questions, parsed, level):  # noqa: ANN001, ANN202
        texts = {c.chunk_id: c.text for c in stamped.index.chunks} if reranker else {}
        page_chunk: dict[tuple[str, int], str] = {}
        if statements:
            for cid, payload in sorted(stamped.payloads.items()):
                for page in payload["pages"]:
                    page_chunk.setdefault((cid.split("::")[0], int(page)), cid)
        queries: dict[str, list[str]] = {}
        if rewrite:
            import rewrite as rw  # noqa: PLC0415

            queries = rw.rewrite_all([{"query_id": q.query_id, "question": q.question} for q in questions],
                                     config.LLM(rw.MODEL, max_tokens=300))
        llm_needs: dict[str, set[str]] = {}
        if statements and needs != "regex":
            import needs as nd  # noqa: PLC0415

            llm_needs = nd.needs_all([{"query_id": q.query_id, "question": q.question} for q in questions],
                                     config.LLM(nd.MODEL, max_tokens=200))
        out = {}
        n_routed = [0]
        for i, q in enumerate(questions, 1):
            began = time.perf_counter()
            fetch = POOL if (reranker or rewrite) else max(config.K, n)
            r = stamped.retrieve(parsed[q.query_id], stamped.encode([q.question])[0], level, k=fetch)
            hits = r.hits
            dense = [c for c, _ in hits]
            # Rankings to fuse: the rewrite arm (question + rewritten queries, dense) and the reranked dense
            # pool. With both flags they are fused by RRF (retrieval lab: failure@10 0.248, MRR 0.414), not
            # reranked in sequence (reranking the rewrite pool with the question undid part of its gain).
            rankings: list[list[str]] = []
            if rewrite:
                multi = [dense] + [
                    [c for c, _ in stamped.retrieve(parsed[q.query_id], stamped.encode([t])[0], level, k=POOL).hits]
                    for t in queries[q.query_id]]
                rankings.append(rrf(*multi)[:POOL])
            if reranker:
                rs = reranker.score(q.query_id, q.question, [(c, texts[c]) for c in dense])
                rankings.append(sorted(dense, key=lambda c: (-rs[c], c)))
                if i % 25 == 0:
                    reranker.save()
            if rankings:
                final = rankings[0] if len(rankings) == 1 else rrf(*rankings)[:POOL]
                hits = [(c, 1.0 / (rank + 1)) for rank, c in enumerate(final)]
            routed: list[tuple[str, int]] = []
            # Not when the filter had to drop the fiscal year: the filing then covers another period, and its
            # statements invite an answer about the wrong year (a wrong-year null was answered this way).
            if statements and hits and "fiscal_year" not in r.result.dropped:
                import statements as st  # noqa: PLC0415
                doc = hits[0][0].split("::")[0]
                asked = [q.question, *queries.get(q.query_id, [])]  # not ``texts``: that is the reranker's chunk text
                want = {"regex": None, "llm": llm_needs.get(q.query_id, set()),
                        "union": st.needed(asked) | llm_needs.get(q.query_id, set())}[needs]
                routed = [(doc, p) for p in st.statement_pages(doc, asked, verified=statements == "verified", want=want)]
                n_routed[0] += bool(routed)
                if routed:
                    ROUTED.add(q.question)
            evidence = build_context(stamped, hits, mode, n, routed, page_chunk)
            out[q.query_id] = (Retrieval(r.result, hits[: config.K]), evidence, time.perf_counter() - began)
        if reranker:
            reranker.save()
        if retry:
            import retry as rt  # noqa: PLC0415

            rt.register(stamped, parsed, level, list(questions), {qid: ev for qid, (_, ev, _) in out.items()},
                        {qid: r.hits[0][0].split("::")[0] for qid, (r, _, _) in out.items() if r.hits}, rerank, strategy)
        if statements:
            print(f"statement router added pages for {n_routed[0]} of {len(questions)} questions", flush=True)
        return out

    module.retrieve_all = retrieve_all
    print(f"context: {mode}, n = {n}, hybrid extra = {context.HYBRID_EXTRA}, rerank: {rerank or 'none'}, rewrite: {rewrite}, statements: {statements}, needs: {needs}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False)
    ap.add_argument("command", choices=("run", "compare"))
    ap.add_argument("--out", default="filtered", help="output folder under outputs/")
    ap.add_argument("--dataset", type=Path, default=None, help="golden dataset jsonl")
    ap.add_argument("--reader", choices=("inline", "reason", "defs", "defs-scoped", "defs-terms"), default="inline",
                    help="generation prompt; defs-scoped adds the definitions sheet only where the statement router fired")
    ap.add_argument("--context", choices=("chunks", "pages", "pages_next", "hybrid"), default="chunks", help="what the reader sees")
    ap.add_argument("--context-n", type=int, default=None, help="chunks shown, or chunks whose pages are shown")
    ap.add_argument("--rewrite", action="store_true", help="fuse dense rankings of the question and rewritten queries")
    ap.add_argument("--statements", nargs="?", const="regex", choices=("regex", "verified"), default=None,
                    help="add the filing's primary statement pages a question needs; tags from the regex or LLM-verified")
    ap.add_argument("--needs", choices=("regex", "llm", "union"), default="regex",
                    help="which statements a question needs: the vocabulary, the LLM (needs.py), or both")
    ap.add_argument("--hybrid-extra", type=int, default=None, help="chunks hybrid adds after the pages (default 10)")
    ap.add_argument("--rerank", default=None, help="cross-encoder over the dense top 50, e.g. BAAI/bge-reranker-base")
    ap.add_argument("--generator", default=None, help="the reader model, e.g. gemini-3.8-flash (default: the family's generation role)")
    ap.add_argument("--retry", action="store_true", help="on an abstention, search for what the working says is missing and answer once more")
    ap.add_argument("--judge-template", choices=("harness", "fb"), default="harness", help="correctness judge prompt")
    ap.add_argument("--second-judge", default=None, help="a second correctness judge, e.g. claude-sonnet-5-5")
    args, rest = ap.parse_known_args()
    args.strategy_hint = lambda r: r[r.index("--strategy") + 1] if "--strategy" in r else "plain"

    config.OUT = HERE / "outputs" / args.out
    config.CACHE = HERE / "outputs" / "cache" / "filtered"
    config.LATENCIES = config.CACHE / "latencies.json"
    config.CACHE.mkdir(parents=True, exist_ok=True)
    if args.dataset is not None:
        config.GOLDEN = args.dataset.resolve()
    if args.generator:
        from aieng.advanced_rag.models import choose_models  # noqa: PLC0415

        config.GENERATION_MODEL = args.generator
        config.model_set = lambda: choose_models("google", generation=args.generator)
        print(f"reader: {args.generator}")

    if args.command == "run":
        from eval import run_rag_eval  # noqa: PLC0415

        if args.reader in ("reason", "defs", "defs-scoped", "defs-terms"):
            use_reasoning_reader(run_rag_eval, definitions=args.reader == "defs")
        if args.reader in ("defs-scoped", "defs-terms"):
            if not args.statements:
                ap.error(f"--reader {args.reader} needs --statements: the router decides where the sheet applies")
            use_scoped_definitions(run_rag_eval, terms=args.reader == "defs-terms")
        if args.retry and args.context == "chunks":
            ap.error("--retry adds whole pages: use it with a page context (e.g. --context hybrid)")
        if args.context != "chunks" or args.context_n not in (None, config.K) or args.rerank or args.rewrite or args.statements:
            use_context(run_rag_eval, args.context, args.context_n, args.rerank, args.strategy_hint(rest), args.rewrite,
                        args.hybrid_extra, args.statements, args.needs, args.retry)
        if args.retry:
            import retry as rt  # noqa: PLC0415

            rt.install(run_rag_eval, config)
        judges = None
        if args.judge_template != "harness" or args.second_judge:
            import judging  # noqa: PLC0415

            judges = judging.use_judges(run_rag_eval, config, template=args.judge_template, second=args.second_judge)
        status = run_rag_eval.main(rest)
        level = rest[rest.index("--level") + 1] if "--level" in rest else "full"
        run_dir = config.OUT / "rag_eval" / args.strategy_hint(rest) / level / ("smoke" if "--limit" in rest else "")
        if args.retry and status == 0:
            rt.finish(run_dir, config.GOLDEN, config.GENERATION_MODEL, config.priced)
        if judges is not None and status == 0:
            judging.finish(judges, run_dir)
            print(f"judges: {json.dumps({k: v for k, v in json.loads((run_dir / 'scores.json').read_text())['judges'].items() if not k.startswith('only_')})}")
        return status
    from eval import compare_to_baseline  # noqa: PLC0415

    sys.argv = [sys.argv[0], *rest]
    return compare_to_baseline.main()


if __name__ == "__main__":
    sys.exit(main())
