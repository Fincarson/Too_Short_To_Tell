"""Check that both GPT-2 detectors follow the score direction contract."""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.detectors import gltr, log_rank


def test_gltr_scores_likely_tokens_higher(monkeypatch):
    ranks = ([101, 200], [100, 101], [])
    monkeypatch.setattr(gltr, "token_ranks", lambda texts: map(torch.tensor, ranks))

    human, machine, unscorable = gltr.GLTR().score(["human", "machine", ""])

    assert (human, machine, unscorable) == (0.0, 0.5, 0.0)
    assert machine > human


def test_log_rank_negates_mean_log_rank(monkeypatch):
    ranks = ([16, 64], [1, 4], [])
    monkeypatch.setattr(log_rank, "token_ranks", lambda texts: map(torch.tensor, ranks))

    human, machine, unscorable = log_rank.LogRank().score(["human", "machine", ""])

    assert machine == pytest.approx(-math.log(2))
    assert human == pytest.approx(-math.log(32))
    assert unscorable == pytest.approx(-math.log(50_257))
    assert machine > human > unscorable
