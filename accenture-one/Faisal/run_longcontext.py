#!/usr/bin/env python3
"""Step 5 control: no retrieval at all. The reader gets the question's whole filing and answers.

The question a reviewer asks of any RAG pipeline: why not give a long-context model the whole document? This runs
that arm with the same reader (gemini-3.5-flash-lite), the same reasoning prompt (``readers.REASON_TEMPLATE``),
and the same correctness judges (``judging``: the tolerance prompt, gemini-3.8-flash and claude-sonnet-5-5), on
the same questions, so ``judging.py compare`` pairs it with a pipeline run.

The filing is the **gold** filing (``doc_name``; for a null, which names none, the filing of the question it
was built from): long context at its
best, with filing selection perfect, as FinanceBench's long-context setting is usually run. Every page of the
filing goes in, in page order, one source per page, so citations name pages.

Not scored here: RAGAS faithfulness / relevance and ALCE citations (their judges would read whole filings and
cost more than the arm itself). The judges see the answer, the reference and the question only; the
``grounded`` field is meaningless for this arm. Writes ``outputs/<out>/rag_eval/plain/full/`` in the pipeline
layout (``per_question.csv``, ``judges.jsonl``, ``scores.json``).

    python run_longcontext.py --dataset outputs/golden_dataset.jsonl --out l_longcontext_v1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Dmitry"))

import config  # noqa: E402
import pandas as pd  # noqa: E402

READER = "gemini-3.5-flash-lite"
SECOND = "claude-sonnet-5-5"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, default=HERE / "outputs" / "golden_dataset.jsonl")
    ap.add_argument("--out", default="l_longcontext_v1")
    ap.add_argument("--limit", type=int, default=None, help="smoke: the first N questions")
    args = ap.parse_args()

    from aieng.advanced_rag.evaluation.answers import AnswerCase, judge_answers  # noqa: PLC0415
    from aieng.advanced_rag.graphrag.evidence import Evidence  # noqa: PLC0415
    from aieng.advanced_rag.graphrag.synthesis import build_prompt  # noqa: PLC0415
    from aieng.advanced_rag.provenance import Provenance  # noqa: PLC0415

    import judging  # noqa: PLC0415
    import statements as st  # noqa: PLC0415
    from readers import REASON_TEMPLATE, final_answer, is_abstention  # noqa: PLC0415

    config.CACHE = HERE / "outputs" / "cache" / "filtered"
    config.LATENCIES = config.CACHE / "latencies.json"
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines()][: args.limit]
    out = HERE / "outputs" / args.out / "rag_eval" / "plain" / "full"
    out.mkdir(parents=True, exist_ok=True)

    def filing(doc: str) -> list[Evidence]:
        return [Evidence(text=text, provenance=Provenance(doc_id=doc, chunk_id=f"{doc}::page{page}", page=page + 1), score=0.0)
                for page, text in sorted(st.filing_pages(doc).items()) if text.strip()]

    began = time.time()
    # A null names no filing: give it the filing it was built from (the seed question's), so the reader must notice
    # the year, segment or line item asked for is not there.
    by_id = {r["query_id"]: r for r in map(json.loads, args.dataset.read_text().splitlines())}
    for r in rows:
        if not r["doc_name"]:
            r["doc_name"] = by_id[r["seed_query_id"]]["doc_name"] if r.get("seed_query_id") in by_id else None
    rows = [r for r in rows if r["doc_name"]]
    prompts = [build_prompt(r["question"], filing(r["doc_name"]), REASON_TEMPLATE, None) for r in rows]
    print(f"{len(rows)} questions; prompt characters median {statistics.median(map(len, prompts)):,.0f}, max {max(map(len, prompts)):,}", flush=True)
    reader = config.LLM(READER, max_tokens=2048)
    outcomes = reader.batch_checked(prompts, label="long-context")

    from eval.run_rag_eval import ABSTENTION_MARKERS  # noqa: PLC0415

    answers, abstained = {}, {}
    for r, o in zip(rows, outcomes, strict=True):
        final = final_answer("reason", o.text or "")
        answers[r["query_id"]] = o.text or ""
        abstained[r["query_id"]] = is_abstention(final) or any(m in final.lower() for m in ABSTENTION_MARKERS) and len(final) < 200

    answerable = [r for r in rows if r["is_answerable"]]
    cases = [AnswerCase(r["query_id"], r["question"], final_answer("reason", answers[r["query_id"]]), r["golden_answer"], []) for r in answerable]
    template = judging._fb_prompt()  # noqa: SLF001
    verdicts = {}
    for model in (config.JUDGE_MODEL, SECOND):
        llm = config.LLM(model, max_tokens=1024)
        got = judge_answers(cases, judging._Cleaned(llm.completer(max_tokens=1024)), template=template)  # noqa: SLF001
        verdicts[model] = dict(zip([c.query_id for c in cases], got, strict=True))
        llm.close()

    per, judged = [], []
    for r, o in zip(rows, outcomes, strict=True):
        qid = r["query_id"]
        v = verdicts[config.JUDGE_MODEL].get(qid)
        usage = o.usage
        per.append({"query_id": qid, "is_answerable": r["is_answerable"], "null_type": r.get("null_type"), "company": r["company"],
                    "doc_name": r["doc_name"], "question_type": r.get("question_type"), "answer": answers[qid], "abstained": abstained[qid],
                    "correct": bool(v and v.correct and not abstained[qid]) if r["is_answerable"] else None,
                    "judge_reason": v.reason if v else None, "gen_prompt_tokens": usage.prompt_tokens, "gen_completion_tokens": usage.completion_tokens,
                    "gen_cost_usd": config.priced(READER, usage.prompt_tokens, usage.completion_tokens),
                    "gen_latency_s": reader.latency_of(prompts[len(per)], o, max_tokens=2048)})
        for model in verdicts:
            if qid in verdicts[model]:
                w = verdicts[model][qid]
                judged.append({"query_id": qid, "judge": model, "failed": w is None, "correct": bool(w and w.correct and not abstained[qid]),
                               "raw_correct": w.correct if w else None, "grounded": None, "reason": w.reason if w else None})
    df = pd.DataFrame(per)
    df.to_csv(out / "per_question.csv", index=False)
    with (out / "judges.jsonl").open("w") as fh:
        fh.writelines(json.dumps(j) + "\n" for j in judged)

    a, n = df[df.is_answerable], df[~df.is_answerable]
    adj = json.loads(judging.ADJUDICATION.read_text()) if judging.ADJUDICATION.is_file() else {}
    final = judging.final_verdicts(out, adj)
    scores = {
        "run": args.out, "arm": "long context: the whole gold filing, no retrieval", "reader": READER, "dataset": args.dataset.name,
        "seconds": round(time.time() - began, 1), "counts": {"questions": len(df), "answerable": len(a), "null": len(n)},
        "answer_correctness": {"correct": int(a.correct.sum()), "of": len(a), "rate": round(float(a.correct.mean()), 4)},
        "judges": judging.summarise(pd.DataFrame(judged), {**adj, "_shas": {q: judging.answer_sha(x) for q, x in zip(df.query_id, df.answer, strict=True)}}),
        "adjudicated_known": int(final.adjudicated.fillna(False).sum()), "adjudicated_unsettled": final.index[final.adjudicated.isna()].tolist(),
        "abstention": {"correct_abstentions": int(n.abstained.sum()), "of_nulls": len(n),
                       "false_abstention_rate": round(float(a.abstained.mean()), 4)},
        "wrong_answer_rate": round(float(((~a.abstained) & (a.correct != True)).mean()), 4),  # noqa: E712
        "cost_per_question_usd": round(float(df.gen_cost_usd.mean()), 4), "prompt_tokens_median": int(df.gen_prompt_tokens.median()),
        "generation_latency_s_median": round(float(df.gen_latency_s.dropna().median()), 1) if df.gen_latency_s.notna().any() else None,
    }
    config.write_json(out / "scores.json", scores)
    reader.close()
    print(json.dumps(scores, indent=1))
    print(config.spend_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
