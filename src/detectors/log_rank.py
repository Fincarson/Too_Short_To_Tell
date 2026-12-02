"""Anan. Log-rank: average log of each token's rank under GPT-2.

Reference: Mitchell et al., DetectGPT (ICML 2023), the log-rank baseline.
Machine text has LOWER average log-rank (its tokens are the model's top
guesses more often), so the average is NEGATED before returning. After that,
higher = more likely machine, as the contract requires.
"""
from typing import List, Sequence

import numpy as np

from .base import Detector


def mean_log_rank(ranks: np.ndarray) -> float:
    """Mean of log(rank) over 1-based ranks. 0.0 for a text with no tokens."""
    if len(ranks) == 0:
        return 0.0
    return float(np.mean(np.log(np.asarray(ranks, dtype=float))))


class LogRank(Detector):
    name = "log_rank"
    needs_fit = False

    def __init__(self):
        from ._token_ranks import TokenRanker
        self.ranker = TokenRanker()

    def score(self, texts: Sequence[str]) -> List[float]:
        # Negated: lower log-rank means more machine-like.
        return [-mean_log_rank(r) for r in self.ranker.ranks(texts)]
