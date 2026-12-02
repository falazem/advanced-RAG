"""The reader prompt that allows arithmetic.

The team baseline's ``INLINE_TEMPLATE`` says to use only what the sources state, so a question whose answer is a
ratio or a difference of two stated figures gets "Not stated". This variant keeps the same citation format
(``[1][3]`` before the full stop, so ``parse_inline`` and the citation judges read it unchanged) and lets the
reader compute from stated figures. It is a deliberate change from the baseline prompt, so a run that uses it
says so in its report.
"""

COMPUTE_TEMPLATE = """Answer the question using only the sources below.

Question: {query}

Sources:
{sources}

Rules:
- Use only figures and facts the sources state. Add nothing from outside them.
- You may do arithmetic on stated figures (a sum, difference, ratio, average, margin or growth rate). Follow
  any definition and rounding the question gives. Show the inputs and the result, and cite the source of
  every input figure.
- Write one to four sentences. Each sentence must make sense without the question, so name what it is
  about. When the question asks for yes or no, begin the first sentence with Yes or No.
- End every sentence with the numbers of the sources that support it, like [1] or [2][4], before the full
  stop.
- Reply exactly "Not stated in the provided sources." only when a figure the answer needs is missing from the
  sources. Do not reply that way just because the answer has to be calculated.
"""
