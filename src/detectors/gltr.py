"""Anan. GLTR: where does each token rank in the model's prediction?

Reference: Gehrmann et al., GLTR (ACL 2019).
Score: the fraction of tokens that fall in GPT-2's top-10 predictions (GLTR's
"green" bucket). Machine text sits in the top-k far more often, so that
fraction IS the score and it already points the right way: higher = more
likely machine.
"""
from typing import List, Sequence

import numpy as np

from .base import Detector

TOP_K = 10


def top_k_fraction(ranks: np.ndarray, k: int = TOP_K) -> float:
    """Share of tokens with rank <= k. 0.0 for a text with no tokens."""
    if len(ranks) == 0:
        return 0.0
    return float(np.mean(np.asarray(ranks) <= k))


class GLTR(Detector):
    name = "gltr"
    needs_fit = False

    def __init__(self, k: int = TOP_K):
        from ._token_ranks import TokenRanker
        self.k = k
        self.ranker = TokenRanker()

    def score(self, texts: Sequence[str]) -> List[float]:
        return [top_k_fraction(r, self.k) for r in self.ranker.ranks(texts)]
