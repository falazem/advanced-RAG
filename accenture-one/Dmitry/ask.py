"""Ask a question in the terminal and watch the metadata filter work, step by step.

For each question it shows the parser's reply and the fields it read, each relaxation step, the filings chosen,
the same question at every strictness level, and, when the question is one of the 200 golden questions, whether
the gold filing survived. With ``--index`` it also loads the team's index and retrieves the top chunks under the
filter, with the unfiltered search beside them on request.

The parser is a model, so this needs the proxy key (a few cents a session; a repeated question is a free cache hit).

    python ask.py                                  # interactive
    python ask.py --index plain --compare          # with retrieval: loads and stamps the index first (about 20 s)
    python ask.py --once "What was 3M's FY2012 capital expenditure?"

Inside the prompt, type ``:help`` for the commands.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from functools import partial
from typing import Any

import config
from filtering import LEVEL_FIELDS, FilterResult, resolve
from parser import ParseOutcome, parse_batch
from schema import FIELDS, GoldenQuestion, Parsed
from stamping import StampedIndex, open_stamped_index

MAX_LISTED = 12
EXAMPLES = (
    "What was 3M's FY2018 capital expenditure?",
    "What was 3M's FY2012 capital expenditure?  (a year no filing covers: watch the relaxation)",
    "How did Johnson & Johnson's Q2 2023 revenue compare to Q2 2022?",
    "What were Boeing's net earnings last year?  (no year stated)",
    "What is the operating margin?  (no company stated)",
)
HELP = """commands:
  :q <n|id>             run golden question n (1-200) or by id; with --index its gold chunks are marked
  :find <text>          list golden questions containing the text
  :level none|company|company_year|full   which strictness level the filter and retrieval use
  :k <n>                chunks to retrieve and show (with --index)
  :compare on|off       also show the same search with no filter (with --index)
  :filings [text]       list stamped filings, optionally those matching text
  :help                 this text
  :quit                 leave (also Ctrl-D)
anything else is treated as a question."""


def _paint(code: str, text: str) -> str:
    """Colour text for a terminal. Plain when the output is piped or ``NO_COLOR`` is set."""
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() and "NO_COLOR" not in os.environ else text


bold, dim, green, red, yellow = (partial(_paint, code) for code in ("1", "2", "32", "31", "33"))


@dataclass
class Session:
    """What the prompt remembers between questions."""

    table: dict[str, dict[str, Any]]
    golden: dict[str, GoldenQuestion]
    llm: Any
    level: str = "full"
    k: int = 5
    compare: bool = False
    stamped: StampedIndex | None = None

    @property
    def companies(self) -> set[str]:
        """The closed company list the model picks from."""
        return {m["company"] for m in self.table.values()}


def plural(n: int, word: str) -> str:
    """``1 filing``, ``2 filings``."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def describe(session: Session, doc_id: str) -> str:
    """One line for a filing: id, company, year, type and the optional quarter and date."""
    m = session.table[doc_id]
    extra = "".join(f"  {label}={m[key]}" for key, label in (("fiscal_quarter", "Q"), ("filing_date", "date")) if m.get(key))
    return f"{doc_id:<42} {m['company']:<20} FY{m['fiscal_year']}  {m['doc_type']}{extra}"


def show_parse(session: Session, outcome: ParseOutcome) -> None:
    """Print the model's call, its reply, anything validation dropped, and the fields."""
    latency = f"{outcome.latency_s:.2f}s, " if outcome.latency_s is not None else ""
    print(f"    {session.llm.model}: {latency}{outcome.prompt_tokens} in + {outcome.completion_tokens} out tokens, "
          f"{'cache hit (no charge)' if outcome.cached else 'live call'}")
    print(dim(f"    raw reply: {' '.join(outcome.reply.split())[:300]}"))
    for rejection in outcome.rejected:
        print(yellow(f"    rejected by validation -> {rejection}"))
    parsed = outcome.parsed
    print("    " + "  ".join(f"{f}={getattr(parsed, f)}" if getattr(parsed, f) is not None else dim(f"{f}=-") for f in FIELDS))
    if not parsed.stated():
        print(dim("    nothing stated: the filter has nothing to apply"))


def show_filter(session: Session, result: FilterResult, gold_doc: str | None) -> None:
    """Print each attempt the filter made, what it dropped, and the filings chosen."""
    if not result.steps:
        print("    no field to apply: every filing is searched")
    for number, (fields, count) in enumerate(result.steps, start=1):
        print(f"    try {number}: {' + '.join(fields):<52} -> {plural(count, 'filing'):<10} {green('match') if count else red('no filing')}")
        if not count and number < len(result.steps):
            print(dim(f"           dropping {result.dropped[number - 1]}"))
    if result.unfiltered and result.steps:
        print(yellow("    nothing matched even on the last field: all filings are searched"))
    print(f"    -> {plural(len(result.doc_ids), 'filing')}" + (f", dropped: {', '.join(result.dropped)}" if result.dropped else "") + (yellow("  [relaxed]") if result.relaxed else ""))
    for doc_id in result.doc_ids[:MAX_LISTED]:
        print(f"      {describe(session, doc_id)}{green('  <- gold') if doc_id == gold_doc else ''}")
    if len(result.doc_ids) > MAX_LISTED:
        print(dim(f"      ... and {len(result.doc_ids) - MAX_LISTED} more"))


def show_levels(session: Session, parsed: Parsed, gold_doc: str | None) -> None:
    """Print the same question at every strictness level."""
    print(f"    {'level':<14}{'filings':>8}  {'dropped':<28}{'gold kept' if gold_doc else ''}")
    for level, allowed in LEVEL_FIELDS.items():
        result = resolve(parsed, session.table, allowed=allowed)
        kept = "" if not gold_doc else green("yes") if gold_doc in result.doc_ids else red("NO  <- the right filing was filtered out")
        print(f"    {level:<14}{len(result.doc_ids):>8}  {', '.join(result.dropped) or '-':<28}{kept}")


def show_hits(stamped: StampedIndex, hits: list[tuple[str, float]], relevant: set[str]) -> None:
    """Print ranked chunks with their filing, pages and a text snippet. ``relevant`` marks gold chunks."""
    for rank, (key, score) in enumerate(hits, start=1):
        p = stamped.payloads[key]
        print(f"      {rank}. {score:.3f}  {key}  {p['company']} FY{p['fiscal_year']} {p['doc_type']}  pages {p['pages']}{green('  <- gold page') if key in relevant else ''}")
        print(dim("         " + " ".join(stamped.index.by_id[key].text.split())[:170]))


def show_retrieval(session: Session, question: str, parsed: Parsed, relevant: set[str]) -> None:
    """Search the index under the filter, and optionally with no filter, and print the chunks."""
    stamped = session.stamped
    vector = stamped.encode([question])[0]
    retrieval = stamped.retrieve(parsed, vector, session.level, session.k)
    print(bold(f"\n[4] Retrieve (dense, top {session.k}, {plural(len(retrieval.result.doc_ids), 'filing')} searched)"))
    show_hits(stamped, retrieval.hits, relevant)
    if session.compare:
        unfiltered = stamped.store.search(vector, session.k)
        print(bold("    the same question with no filter:"))
        show_hits(stamped, unfiltered, relevant)
        same = len({k for k, _ in retrieval.hits} & {k for k, _ in unfiltered})
        print(dim(f"    {same} of {session.k} chunks are the same with and without the filter"))


def explain(session: Session, question: str) -> bool:
    """Run one question through the parser and the filter, and print every step.

    Returns False when the parser failed, because a failed parse is not a question with nothing stated:
    searching unfiltered then would look like a result and mislead.
    """
    golden = next((g for g in session.golden.values() if g.question.strip().lower() == question.strip().lower()), None)
    gold_doc = golden.gold_doc if golden else None
    if golden and gold_doc:
        print(dim(f"(gold question {golden.query_id}: gold filing {gold_doc})"))
    elif golden:
        print(dim(f"(null question {golden.query_id}, {golden.null_type}: the right answer is to decline; there is no gold filing)"))

    print(bold("\n[1] Parse the question"))
    try:
        outcome = parse_batch([question], session.llm, session.companies)[0]
    except Exception as error:  # noqa: BLE001 - keep the prompt alive after a model failure
        print(red(f"    the parser model failed: {type(error).__name__}: {error}\n    nothing was filtered or searched for this question"))
        return False
    show_parse(session, outcome)

    print(bold(f"\n[2] Filter  (level: {session.level})"))
    result = resolve(outcome.parsed, session.table, allowed=LEVEL_FIELDS[session.level])
    show_filter(session, result, gold_doc)
    print(bold("\n[3] Same question at every strictness level"))
    show_levels(session, outcome.parsed, gold_doc)
    if session.stamped is not None:
        show_retrieval(session, question, outcome.parsed, session.stamped.qrels.get(golden.query_id, set()) if golden else set())
    print()
    return True


def command(session: Session, line: str) -> bool:
    """Handle a ``:command``. Return False to leave the prompt."""
    word, _, rest = line[1:].partition(" ")
    rest = rest.strip()
    if word in ("quit", "exit"):
        return False
    if word == "help":
        print(HELP)
    elif word == "q":
        ids = list(session.golden)
        qid = ids[int(rest) - 1] if rest.isdigit() and 1 <= int(rest) <= len(ids) else rest
        if qid not in session.golden:
            print(red("no such golden question; use a number 1-200 or an id like financebench_id_03029"))
        else:
            print(dim(f"{qid}: {session.golden[qid].question}"))
            explain(session, session.golden[qid].question)
    elif word == "find":
        found = [(i, g) for i, g in enumerate(session.golden.values(), start=1) if rest.lower() in g.question.lower()]
        for i, g in found[:15]:
            print(f"  {i:>3}  {g.doc_name if g.is_answerable else '(null)':<34} {g.question[:90]}")
        print(dim(f"  {plural(len(found), 'match')}" + (" (first 15 shown)" if len(found) > 15 else "")))
    elif word == "level":
        if rest in LEVEL_FIELDS:
            session.level = rest
        print(f"level: {session.level}" if rest in LEVEL_FIELDS else "usage: :level " + "|".join(LEVEL_FIELDS))
    elif word == "k":
        session.k = int(rest) if rest.isdigit() and int(rest) > 0 else session.k
        print(f"k: {session.k}")
    elif word == "compare":
        session.compare = rest != "off"
        print(f"compare with no filter: {'on' if session.compare else 'off'}")
    elif word == "filings":
        shown = [d for d in sorted(session.table) if rest.lower() in d.lower() or rest.lower() in session.table[d]["company"].lower()]
        for doc_id in shown:
            print("  " + describe(session, doc_id))
        print(dim(f"  {len(shown)} of {len(session.table)} filings"))
    else:
        print(red(f"unknown command :{word}; type :help"))
    return True


def repl(session: Session) -> None:
    """Read questions until the user quits."""
    try:
        import readline  # noqa: F401, PLC0415 - gives the prompt line editing and history
    except ImportError:
        pass
    print(bold("Metadata filter, interactive."))
    print(f"parser: {session.llm.model}   level: {session.level}   filings: {len(session.table)}   golden questions: {len(session.golden)}")
    print("Type a question, or :help. Some to try:")
    for example in EXAMPLES:
        print(dim("  - " + example))
    while True:
        try:
            line = input(bold("\nquestion> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line.startswith(":"):
            if not command(session, line):
                return
        elif line:
            explain(session, line)


def main(argv: list[str] | None = None, llm: Any = None) -> int:
    """Parse arguments, then run one question or the prompt. ``llm`` is for tests (a stub client)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="parser model; default is the google family's extraction role")
    ap.add_argument("--level", choices=tuple(LEVEL_FIELDS), default="full")
    ap.add_argument("--once", metavar="QUESTION", help="answer one question and exit")
    ap.add_argument("--index", choices=config.STRATEGIES, default=None, help="also load the team's index (about 20 s) and retrieve chunks")
    ap.add_argument("--k", type=int, default=5, help="chunks to show with --index")
    ap.add_argument("--compare", action="store_true", help="with --index, also show the unfiltered search")
    args = ap.parse_args(argv)

    if llm is None:
        try:
            llm = config.LLM(args.model or config.model_set().extraction.model, max_tokens=300)
        except Exception as error:  # noqa: BLE001 - say why, whatever the cause
            sys.exit(red(f"the parser model is unavailable ({type(error).__name__}: {error}). Check OPENAI_API_KEY and OPENAI_BASE_URL (see README, Setup)."))
    session = Session(config.load_filings(), {g.query_id: g for g in config.load_golden()}, llm, level=args.level, k=args.k, compare=args.compare)
    if args.index:
        print(f"loading the {args.index} index (hash-checked) ...", flush=True)
        session.stamped = open_stamped_index(args.index)
    if args.once:
        return 0 if explain(session, args.once) else 1
    repl(session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
