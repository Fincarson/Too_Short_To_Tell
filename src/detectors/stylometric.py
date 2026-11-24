"""Daniel. Feature-based detector: stylometric features + a classifier.

This one is fully written and works, so use it as the reference for the shape
of a detector. It needs no GPU and no torch.

Features 1-6 are the original set. Features 7-9 were added for Issue 5 and are
chosen to stay stable as the text gets shorter. Plain type-token ratio rises
from about 0.45 at 400 words to about 0.95 at 10 words for the SAME text,
so a model trained at 400 words sees it as a different kind of text at 10.
The new features are rates or fixed-window measures, so they drift far less
with length than TTR does: at most 0.53 std from 400 to 10 words, against
5.93 for TTR (see results/stylometric_drift.csv).
"""
import re
from typing import List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import Detector

_WORD = re.compile(r"[A-Za-z']+")

# Window for the moving-average type-token ratio. Must not exceed the shortest
# cut (10 words), or the feature is undefined there.
MATTR_WINDOW = 10

# Common English function words. Hard-coded so there is no nltk dependency.
FUNCTION_WORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same
she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when
where which while who whom why will with would you your yours yourself
yourselves
""".split())

FEATURE_NAMES = [
    "mean_word_len",        # 1 mean word length
    "std_word_len",         # 2 word length variation
    "ttr",                  # 3 type-token ratio (length dependent)
    "mean_sent_len",        # 4 mean sentence length
    "std_sent_len",         # 5 burstiness
    "punct_density",        # 6 , ; : per word
    "mattr",                # 7 moving-average TTR over 10-word windows
    "function_word_rate",   # 8 share of words that are function words
    "contraction_rate",     # 9 share of words with an apostrophe (don't, it's)
]
BASELINE_FEATURES = FEATURE_NAMES[:6]
N_FEATURES = len(FEATURE_NAMES)


def _mattr(words: List[str], window: int = MATTR_WINDOW) -> float:
    """Mean type-token ratio over every window of `window` consecutive words.

    Unlike plain TTR, its expected value does not shrink as the text grows.
    Texts shorter than the window fall back to plain TTR.
    """
    n = len(words)
    if n <= window:
        return len(set(words)) / n
    counts = {}
    for w in words[:window]:
        counts[w] = counts.get(w, 0) + 1
    total = len(counts)
    for i in range(window, n):
        new, old = words[i], words[i - window]
        counts[new] = counts.get(new, 0) + 1
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        total += len(counts)
    return total / ((n - window + 1) * window)


def features(text: str) -> List[float]:
    words = _WORD.findall(text.lower())
    if not words:
        return [0.0] * N_FEATURES
    lengths = [len(w) for w in words]
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    sent_lens = [len(s.split()) for s in sentences] or [0]
    n = len(words)
    return [
        float(np.mean(lengths)),                       # mean word length
        float(np.std(lengths)),                        # word length variation
        len(set(words)) / n,                           # type-token ratio
        float(np.mean(sent_lens)),                     # mean sentence length
        float(np.std(sent_lens)),                      # burstiness
        sum(text.count(c) for c in ",;:") / n,         # punctuation density
        _mattr(words),                                 # moving-average TTR
        sum(w in FUNCTION_WORDS for w in words) / n,   # function word rate
        sum("'" in w.strip("'") for w in words) / n,   # contraction rate
    ]


def make_model(seed: int = 42):
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=200, random_state=seed),
    )


class StylometricDetector(Detector):
    name = "stylometric"
    needs_fit = True

    def __init__(self, seed: int = 42, feature_names: Sequence[str] = FEATURE_NAMES):
        self.cols = [FEATURE_NAMES.index(f) for f in feature_names]
        self.model = make_model(seed)

    def _X(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([features(t) for t in texts])[:, self.cols]

    def fit(self, train_texts: Sequence[str], train_labels: Sequence[int]) -> None:
        self.model.fit(self._X(train_texts), list(train_labels))

    def score(self, texts: Sequence[str]) -> List[float]:
        # column 1 = P(machine). Higher = more likely machine, as the contract requires.
        return [float(p) for p in self.model.predict_proba(self._X(texts))[:, 1]]
