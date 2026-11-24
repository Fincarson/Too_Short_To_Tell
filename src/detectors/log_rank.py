"""Anan. Log-rank: average log of each token's rank.

TODO(Anan): implement score(). Read src/detectors/base.py first, and
src/detectors/stylometric.py for a working example of the shape.

Remember the one rule: higher score = more likely machine-generated.
Machine text has LOWER average log-rank, so NEGATE it before returning,
otherwise your scores point the wrong way.
"""
from typing import List, Sequence

from .base import Detector


class LogRank(Detector):
    name = "log_rank"
    needs_fit = False

    def __init__(self):
        pass

    def score(self, texts: Sequence[str]) -> List[float]:
        raise NotImplementedError("TODO(Anan)")
