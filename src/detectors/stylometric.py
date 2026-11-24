"""Daniel. Feature-based detector: stylometric features + a classifier.

This one is fully written and works, so use it as the reference for the shape
of a detector. It needs no GPU and no torch.
"""
import re
from typing import List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import Detector

_WORD = re.compile(r"[A-Za-z']+")


def features(text: str) -> List[float]:
    words = _WORD.findall(text.lower())
    if not words:
        return [0.0] * 6
    lengths = [len(w) for w in words]
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    sent_lens = [len(s.split()) for s in sentences] or [0]
    return [
        float(np.mean(lengths)),                       # mean word length
        float(np.std(lengths)),                        # word length variation
        len(set(words)) / len(words),                  # type-token ratio
        float(np.mean(sent_lens)),                     # mean sentence length
        float(np.std(sent_lens)),                      # burstiness
        sum(text.count(c) for c in ",;:") / len(words) # punctuation density
    ]


class StylometricDetector(Detector):
    name = "stylometric"
    needs_fit = True

    def __init__(self, seed: int = 42):
        self.model = make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=200, random_state=seed),
        )

    def fit(self, train_texts: Sequence[str], train_labels: Sequence[int]) -> None:
        X = np.array([features(t) for t in train_texts])
        self.model.fit(X, list(train_labels))

    def score(self, texts: Sequence[str]) -> List[float]:
        X = np.array([features(t) for t in texts])
        # column 1 = P(machine). Higher = more likely machine, as the contract requires.
        return [float(p) for p in self.model.predict_proba(X)[:, 1]]
