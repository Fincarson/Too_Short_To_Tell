"""Three ways of cutting a long text down to a target word count.

The TA's point: if we only ever keep the FIRST n words, then a "10 word text"
is always a document's opening, and it is usually chopped mid sentence.
Wikipedia articles start "X is a ...". Abstracts start the same handful of
ways. So a collapse at 10 words might be caused by the text being short, or
by it being an opening fragment, and the main experiment cannot tell those
apart.

Cutting the same text three different ways separates them. If the collapse
shows up under all three, length is the cause.

  head      the first n words. What the main experiment uses.
  mid       a random run of n words from somewhere in the middle.
  sentence  whole sentences, added until we reach n words.

All three count WHITESPACE WORDS, not tokens, for the same reason the main
pipeline does: different detectors tokenise differently, so token counts
would not be comparable across detectors.

"sentence" cannot hit small targets exactly. One sentence is usually 15 to 25
words, so asking for 10 gives you one whole sentence and overshoots. That is
expected, it is why the corpus records n_words separately from length, and it
has to be stated in the report rather than hidden.

There is a limit on that overshoot. Badly punctuated text (scraped web pages,
transcripts) can have a single "sentence" hundreds of words long, and without
a cap, asking for 10 words would hand back the whole document and quietly
destroy the comparison. So we stop at MAX_OVERSHOOT times the target and fall
back to a word cut if even one sentence is longer than that.
"""
import hashlib
import random
import re
from typing import List

_SENT = re.compile(r"(?<=[.!?])\s+")

# Never return more than this many times the target. Protects against text
# with no usable sentence breaks.
MAX_OVERSHOOT = 2.0


def _rng_for(text_id: str, n_words: int) -> random.Random:
    """Seeded per (text, length) so everyone's corpus is byte identical."""
    key = f"{text_id}|{n_words}".encode()
    return random.Random(int(hashlib.md5(key).hexdigest()[:8], 16))


def head(text: str, n_words: int, text_id: str = "") -> str:
    return " ".join(text.split()[:n_words])


def mid(text: str, n_words: int, text_id: str = "") -> str:
    """A random contiguous run of n_words, avoiding the first and last 10%.

    The edges are skipped because openings and closings have their own style
    (definitions, conclusions) and we want ordinary middle-of-document text.
    """
    words = text.split()
    if len(words) <= n_words:
        return " ".join(words)
    margin = len(words) // 10
    lo = margin
    hi = len(words) - n_words - margin
    if hi <= lo:                      # text too short for margins, use the lot
        lo, hi = 0, len(words) - n_words
    start = _rng_for(text_id, n_words).randint(lo, hi)
    return " ".join(words[start:start + n_words])


def sentence(text: str, n_words: int, text_id: str = "") -> str:
    """Whole sentences from the start, stopping once we reach n_words.

    Never returns a half sentence. Overshoots on small targets, which is the
    point: it shows what a detector sees when the text is short but complete.

    If the text has no usable sentence breaks, so that even the first sentence
    runs past MAX_OVERSHOOT times the target, falls back to a plain word cut.
    Otherwise one unpunctuated document would come back whole at every length.
    """
    cap = int(n_words * MAX_OVERSHOOT)
    out: List[str] = []
    total = 0
    for s in _SENT.split(text.strip()):
        s = s.strip()
        if not s:
            continue
        n = len(s.split())
        if out and total + n > cap:
            break                 # adding this one would overshoot too far
        out.append(s)
        total += n
        if total >= n_words:
            break
    if not out or total > cap:
        return " ".join(text.split()[:n_words])
    return " ".join(out)


METHODS = {"head": head, "mid": mid, "sentence": sentence}


def apply(method: str, text: str, n_words: int, text_id: str = "") -> str:
    return METHODS[method](text, n_words, text_id)
