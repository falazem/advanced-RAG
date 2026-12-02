"""Reader prompts and answer parsing shared by the oracle (Phase B) and the pipeline runs (Phase C on).

``REASON_TEMPLATE`` is the Phase B winner's prompt: calculation allowed, a short "Working:" section, then a
final "Answer:" with the baseline's citation rules and exact abstention sentence. The judge and the
abstention check read only ``final_answer(...)``, because the library's abstention markers ("does not
specify", ...) would misfire on the working section.

It was changed once after a 6-question smoke run (the judgement-term rule), so those six count as seen.
"""

from __future__ import annotations

import re

REASON_TEMPLATE = """Answer the question using only the sources below.

Question: {query}

Sources:
{sources}

Rules:
- Use only figures and facts stated in the sources. Add nothing from outside them.
- You may combine figures from the sources when the question needs it: compute ratios, margins, growth
  rates, averages, sums, differences or unit conversions. A figure computed from stated inputs counts as
  supported by the sources it came from.
- First work it out under the heading "Working:". Name each input figure, the source number it comes from,
  and show the arithmetic. Keep it short.
- Then write "Answer:" followed by one to three sentences. Each sentence must make sense without the
  question, so name what it is about. When the question asks for yes or no, begin with Yes or No. End every
  sentence with the numbers of the sources that support it, like [1] or [2][4], before the full stop.
- For a judgement question (for example, whether a margin is improving, whether a business is
  capital-intensive, or which item is largest), give a conclusion and the figures that support it. Apply the
  usual meaning an equity analyst gives such a term; do not decline because the sources do not define it.
- Only if a figure or fact the answer needs is missing from the sources, write exactly:
Answer: Not stated in the provided sources.
"""

_ANSWER_RE = re.compile(r"(?im)^\s*\**answer\**\s*:\s*")
NOT_STATED = "not stated in the provided sources"


def final_answer(prompt: str, text: str) -> str:
    """The part of a reply the judge and the abstention check read: after the last ``Answer:`` for the reasoning prompt."""
    if prompt == "inline":
        return text.strip()
    marks = list(_ANSWER_RE.finditer(text))
    return text[marks[-1].end():].strip() if marks else text.strip()


def is_abstention(final: str) -> bool:
    """The exact abstention sentence, or a short reply that is essentially that sentence."""
    folded = re.sub(r"\s+", " ", final.casefold()).strip().rstrip(".")
    return folded == NOT_STATED or (NOT_STATED in folded and len(folded) < 80)
