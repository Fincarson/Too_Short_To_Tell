"""Anan. GLTR: where does each token rank in the model's prediction?

TODO(Anan): implement score(). Read src/detectors/base.py first, and
src/detectors/stylometric.py for a working example of the shape.

Remember the one rule: higher score = more likely machine-generated.
Reference: Gehrmann et al., GLTR (ACL 2019).
Score idea: the fraction of tokens that fall in the model's top-k predictions.
Machine text sits in the top-k far more often, so that fraction IS your score
and it already points the right way.
"""
from typing import List, Sequence

from .base import Detector


class GLTR(Detector):
    name = "gltr"
    needs_fit = False

    def __init__(self):
        pass

    def score(self, texts: Sequence[str]) -> List[float]:
        raise NotImplementedError("TODO(Anan)")
