"""Checks for GLTR and Log-rank scoring. Run: python -m pytest tests/ -q

These test the summary of the ranks, not GPT-2 itself, so they need no torch.
"""
import numpy as np

from src.detectors.gltr import GLTR, top_k_fraction
from src.detectors.log_rank import LogRank, mean_log_rank

# Token ranks a model might give: machine text is mostly top guesses.
MACHINE_RANKS = np.array([1, 1, 2, 1, 3, 1, 5, 1, 2, 1])
HUMAN_RANKS = np.array([1, 40, 3, 900, 12, 1, 250, 7, 60, 2])


class _FakeRanker:
    def ranks(self, texts):
        return [MACHINE_RANKS if t == "machine" else HUMAN_RANKS for t in texts]


def _with_fake_ranker(cls):
    det = cls.__new__(cls)          # skip __init__, which would load GPT-2
    det.ranker = _FakeRanker()
    if cls is GLTR:
        det.k = 10
    return det


def test_top_k_fraction():
    assert top_k_fraction(np.array([1, 5, 10, 11, 500])) == 0.6
    assert top_k_fraction(np.array([])) == 0.0


def test_mean_log_rank():
    assert mean_log_rank(np.array([1, 1, 1])) == 0.0
    assert np.isclose(mean_log_rank(np.array([1, np.e ** 2])), 1.0)
    assert mean_log_rank(np.array([])) == 0.0


def test_gltr_points_the_right_way():
    s_h, s_m = _with_fake_ranker(GLTR).score(["human", "machine"])
    assert s_m > s_h


def test_log_rank_points_the_right_way():
    # the raw log-rank is LOWER for machine text, so the detector must flip it
    assert mean_log_rank(MACHINE_RANKS) < mean_log_rank(HUMAN_RANKS)
    s_h, s_m = _with_fake_ranker(LogRank).score(["human", "machine"])
    assert s_m > s_h
