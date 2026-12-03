#!/usr/bin/env python3
"""Step 1 of the measurement fix: a numeric-tolerance judge prompt, a second (cross-family) judge, and adjudication.

Until now the generator (gemini-3.5-flash-lite) and the only correctness judge (gemini-3.8-flash) came from one
family, and the harness prompt had no rule for numbers, so 93.88 against a reference of 93.86 (DPO) or 381.6
against 382 (Block) was marked wrong. Three pieces fix that:

* ``FB_JUDGE_PROMPT``: the harness ``JUDGE_PROMPT`` with FinanceBench rules for numbers, units and formats added
  under ``"correct"``. Everything else in the prompt is unchanged, so the verdict fields parse the same way;
* ``run_filtered.py --judge-template fb --second-judge MODEL`` judges correctness with the shared judge and the
  second model, from the same prompt. Both verdicts are written beside the run (``judges.jsonl``) and summarised
  in ``scores.json`` under ``judges``. RAGAS and ALCE stay on the shared judge (comparable with the other teams,
  and the whole-page contexts would make a second RAGAS judge expensive);
* ``python judging.py report RUN_DIR``: agreement and Cohen's kappa between the judges, every disagreement with
  the question, the reference and the final answer, and the **adjudicated** correctness: the verdict both judges
  agree on, and for a disagreement the hand verdict in ``outputs/adjudication.json`` (``{query_id: {"correct":
  bool, "note": str}}``, now a list of ``{"answer_sha", "correct", "note"}`` per question: a hand verdict holds
  for the exact answer it was given on). A disagreement without a hand verdict is reported as unsettled and counted both ways
  (lower and upper bound).

An abstention is wrong whatever a judge says, as in the eval.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
ADJUDICATION = HERE / "outputs" / "adjudication.json"

_HARNESS_CORRECT_END = "Missing a required\n    part of the reference, or contradicting it, is false.\n"

TOLERANCE_RULES = """    Numbers in financial answers follow these rules:
    - Rounding: a number matches when both agree after rounding to the precision
      of the less precise one (381.6 matches 382; 39.73% matches 39.7%), or when
      they differ by at most 1% of the reference value, the size of a difference
      from rounded inputs (93.88 matches 93.86). A larger gap is a mismatch.
    - Units and formats: equal values in different units or formats match
      ($1.6 billion = $1,600 million; 0.25 = 25% unless the question fixes the
      format). A wrong sign, a wrong scale (thousands vs millions) or a different
      period is a mismatch.
    - Only the final values count: a different but reasonable working that lands
      within tolerance is correct; a value outside tolerance is false even when
      the method is sound.
"""


def _fb_prompt() -> str:
    from aieng.advanced_rag.evaluation.answers import JUDGE_PROMPT  # noqa: PLC0415

    if _HARNESS_CORRECT_END not in JUDGE_PROMPT:
        raise RuntimeError("the harness JUDGE_PROMPT changed; update judging.TOLERANCE_RULES' anchor")
    return JUDGE_PROMPT.replace(_HARNESS_CORRECT_END, _HARNESS_CORRECT_END + TOLERANCE_RULES)


_FLAT_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


def clean_reply(text: str) -> str:
    """The last flat JSON object in a judge reply, with trailing commas removed; the text itself when none parses.

    The harness parser takes everything between the first ``{`` and the last ``}``, so a reply that restates its JSON
    ("Correction, final JSON: {...}") or ends an object with a trailing comma fails and loses the verdict. Claude
    Sonnet did both once in 150 replies.
    """
    for candidate in reversed(_FLAT_OBJECT.findall(text or "")):
        fixed = re.sub(r",\s*}", "}", candidate)
        try:
            json.loads(fixed)
        except json.JSONDecodeError:
            continue
        return fixed
    return text


class _Cleaned:
    """A judge completer whose replies pass through ``clean_reply`` (single calls and batches)."""

    def __init__(self, inner: Any) -> None:  # noqa: ANN401
        self.inner = inner
        self.model = getattr(inner, "model", "")

    def __call__(self, prompt: str) -> str:
        return clean_reply(self.inner(prompt))

    def batch(self, prompts: list[str], *, on_progress: Any = None) -> list[str | BaseException]:  # noqa: ANN401
        return [r if isinstance(r, BaseException) else clean_reply(r) for r in self.inner.batch(prompts, on_progress=on_progress)]


def use_judges(module: Any, config: Any, *, template: str, second: str | None) -> dict[str, Any]:  # noqa: ANN401
    """Patch ``module.judge_answers``: the chosen prompt for the shared judge, and a second judge over the same cases.

    Returns a dict that fills with ``{"template", "primary", "second", "verdicts": {model: {qid: verdict}}}`` while the
    eval runs; ``finish`` writes it beside the run.
    """
    original = module.judge_answers
    kwargs = {"template": _fb_prompt()} if template == "fb" else {}
    state: dict[str, Any] = {"template": template, "primary": config.JUDGE_MODEL, "second": second, "verdicts": {}}

    def judge_answers(cases, complete, *args, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        cases = list(cases)
        verdicts = original(cases, _Cleaned(complete), *args, **{**kw, **kwargs})
        state["verdicts"][config.JUDGE_MODEL] = dict(zip([c.query_id for c in cases], verdicts, strict=True))
        if second:
            llm = config.LLM(second, max_tokens=module.JUDGE_MAX_TOKENS)
            print(f"second judge {second} on {len(cases)} answers", flush=True)
            other = original(cases, _Cleaned(llm.completer(max_tokens=module.JUDGE_MAX_TOKENS)), *args, **{**kw, **kwargs})
            state["verdicts"][second] = dict(zip([c.query_id for c in cases], other, strict=True))
            book = llm.proxy.ledger
            state["second_cost_usd"] = config.priced(second, book.prompt_tokens, book.completion_tokens)
            llm.close()
        return verdicts

    module.judge_answers = judge_answers
    print(f"judge prompt: {template}; judges: {config.JUDGE_MODEL}" + (f" + {second}" if second else ""))
    return state


def finish(state: dict[str, Any], run_dir: Path) -> None:
    """Write ``judges.jsonl`` and add the ``judges`` summary to ``scores.json``."""
    per = pd.read_csv(run_dir / "per_question.csv")
    abstained = dict(zip(per.query_id, per.abstained, strict=True))
    rows = []
    for model, verdicts in state["verdicts"].items():
        for qid, v in verdicts.items():
            rows.append({"query_id": qid, "judge": model, "failed": v is None,
                         "correct": bool(v and v.correct and not abstained[qid]), "raw_correct": v.correct if v else None,
                         "grounded": v.grounded if v else None, "reason": v.reason if v else None})
    with (run_dir / "judges.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    scores_path = run_dir / "scores.json"
    scores = json.loads(scores_path.read_text())
    scores["judges"] = {"template": state["template"], "primary": state["primary"], "second": state["second"],
                        "second_cost_usd": state.get("second_cost_usd"), **summarise(pd.DataFrame(rows))}
    scores_path.write_text(json.dumps(scores, indent=1) + "\n")


def kappa(a: pd.Series, b: pd.Series) -> float | None:
    """Cohen's kappa of two boolean verdict series."""
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def summarise(rows: pd.DataFrame, adjudication: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Per-judge correctness, agreement, kappa, and the adjudicated correctness."""
    wide = rows.pivot(index="query_id", columns="judge", values="correct")
    out: dict[str, Any] = {"per_judge": {m: {"correct": int(wide[m].sum()), "of": len(wide), "rate": round(float(wide[m].mean()), 4),
                                             "failures": int(rows[(rows.judge == m) & rows.failed].shape[0])} for m in wide.columns}}
    if wide.shape[1] == 2:
        a, b = (wide[c].astype(bool) for c in wide.columns)
        agree = a == b
        adjudication = adjudication or {}
        shas = adjudication.get("_shas", {})
        # As in final_verdicts: a hand verdict on this exact answer wins, agreed judges or not.
        hand = {q: v for q in wide.index if (v := settled(adjudication, q, shas.get(q, ""))) is not None}
        settled_ = {q: v for q, v in hand.items() if not agree[q]}
        overridden = sorted(q for q, v in hand.items() if agree[q] and v != bool(a[q]))
        unsettled = [q for q in wide.index[~agree] if q not in settled_]
        base = int(sum(hand[q] if q in hand else bool(a[q]) for q in wide.index[agree])) + sum(settled_.values())
        n = len(wide)
        out.update({"agreement": round(float(agree.mean()), 4), "kappa": kappa(a, b), "disagreements": int((~agree).sum()),
                    "only_" + wide.columns[0]: sorted(wide.index[a & ~b]), "only_" + wide.columns[1]: sorted(wide.index[b & ~a]),
                    "adjudicated": {"settled": len(settled_), "unsettled": unsettled, "overrides_agreed_judges": overridden,
                                    "correct_low": base, "correct_high": base + len(unsettled), "of": n,
                                    "rate_low": round(base / n, 4), "rate_high": round((base + len(unsettled)) / n, 4)}})
    return out


def report(run_dir: Path, golden_path: Path | None) -> int:
    """Print the judge summary and every disagreement, with the adjudication applied."""
    rows = pd.read_json(run_dir / "judges.jsonl", lines=True)
    adjudication = json.loads(ADJUDICATION.read_text()) if ADJUDICATION.is_file() else {}
    answers = pd.read_csv(run_dir / "per_question.csv").set_index("query_id")["answer"]
    adjudication = {**adjudication, "_shas": {q: answer_sha(a) for q, a in answers.items()}}
    summary = summarise(rows, adjudication)
    print(json.dumps(summary, indent=1))
    golden_path = golden_path or HERE / "outputs" / "golden_dataset_v2.jsonl"
    golden = {g["query_id"]: g for g in map(json.loads, golden_path.read_text().splitlines())}
    per = pd.read_csv(run_dir / "per_question.csv").set_index("query_id")
    from readers import final_answer  # noqa: PLC0415

    wide = rows.pivot(index="query_id", columns="judge", values="correct")
    reasons = rows.pivot(index="query_id", columns="judge", values="reason")
    for qid in wide.index[wide.nunique(axis=1) > 1]:
        g = golden[qid]
        hand = settled(adjudication, qid, adjudication["_shas"].get(qid, ""))
        print(f"\n=== {qid} ({g['company']}, {g['question_type']}) sha {adjudication['_shas'].get(qid)}" + (f"  SETTLED: {hand}" if hand is not None else ""))
        print("Q:", g["question"])
        print("REF:", g["golden_answer"])
        print("ANSWER:", final_answer("reason", str(per.loc[qid, "answer"]))[:800])
        for m in wide.columns:
            print(f"  {m}: {'correct' if wide.loc[qid, m] else 'wrong'}: {reasons.loc[qid, m]}")
    return 0


def answer_sha(answer: str) -> str:
    """A short hash of an answer's final section, whitespace-normalised: what a hand verdict is tied to."""
    import hashlib  # noqa: PLC0415

    from readers import final_answer  # noqa: PLC0415

    return hashlib.sha1(" ".join(final_answer("reason", str(answer)).split()).encode()).hexdigest()[:12]


def settled(adjudication: dict[str, Any], qid: str, sha: str) -> bool | None:
    """The hand verdict for this exact answer, or None. Entries are ``{qid: [{"answer_sha", "correct", "note"}, ...]}``."""
    for entry in adjudication.get(qid, []):
        if entry["answer_sha"] == sha:
            return bool(entry["correct"])
    return None


def final_verdicts(run_dir: Path, adjudication: dict[str, Any]) -> pd.DataFrame:
    """Per question: each judge's verdict, and the adjudicated one.

    A hand verdict given on this exact answer wins, whatever the judges say (judges are not deterministic across
    near-identical wordings); otherwise the judges' agreed verdict; otherwise None (a disagreement, unsettled).
    """
    rows = pd.read_json(run_dir / "judges.jsonl", lines=True)
    wide = rows.pivot(index="query_id", columns="judge", values="correct").astype(bool)
    agree = wide.nunique(axis=1) == 1
    answers = pd.read_csv(run_dir / "per_question.csv").set_index("query_id")["answer"]
    verdicts = []
    for q in wide.index:
        hand = settled(adjudication, q, answer_sha(answers[q]))
        verdicts.append(hand if hand is not None else (bool(wide.loc[q].iloc[0]) if agree[q] else None))
    wide["adjudicated"] = verdicts
    return wide


def compare(run_a: Path, run_b: Path) -> int:
    """Paired comparison of run B against run A, per judge and adjudicated (exact McNemar)."""
    from scipy.stats import binomtest  # noqa: PLC0415

    adjudication = json.loads(ADJUDICATION.read_text()) if ADJUDICATION.is_file() else {}
    a, b = final_verdicts(run_a, adjudication), final_verdicts(run_b, adjudication)
    out: dict[str, Any] = {}
    for col in a.columns:
        both = [q for q in a.index if a.loc[q, col] is not None and b.loc[q, col] is not None]
        unsettled = [q for q in a.index if a.loc[q, col] is None or b.loc[q, col] is None]
        fixed = [q for q in both if b.loc[q, col] and not a.loc[q, col]]
        broken = [q for q in both if a.loc[q, col] and not b.loc[q, col]]
        n = len(fixed) + len(broken)
        out[col] = {"a": int(sum(bool(a.loc[q, col]) for q in both)), "b": int(sum(bool(b.loc[q, col]) for q in both)), "of": len(both),
                    "fixed": fixed, "broken": broken, "p": round(binomtest(len(fixed), n, 0.5).pvalue, 4) if n else 1.0,
                    "unsettled": unsettled}
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("report", "compare"))
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("run_b", type=Path, nargs="?", default=None, help="compare: the run compared against run_dir")
    ap.add_argument("--golden", type=Path, default=None)
    args = ap.parse_args()
    if args.command == "compare":
        return compare(args.run_dir, args.run_b)
    return report(args.run_dir, args.golden)


if __name__ == "__main__":
    sys.exit(main())
