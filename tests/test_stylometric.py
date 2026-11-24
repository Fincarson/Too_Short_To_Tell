"""Checks for the stylometric features. Run: python -m pytest tests/ -q"""
import numpy as np

from src.detectors.stylometric import (
    FEATURE_NAMES, MATTR_WINDOW, N_FEATURES, StylometricDetector, _mattr, features,
)


def test_feature_count_matches_names():
    assert len(features("A short sentence, with a comma. And another one!")) == N_FEATURES
    assert len(FEATURE_NAMES) == N_FEATURES


def test_empty_text_gives_full_width_row():
    # a ragged row here would crash np.array() on the whole corpus
    assert features("") == [0.0] * N_FEATURES
    assert features("123 456 ...") == [0.0] * N_FEATURES


def test_features_finite_at_shortest_cut():
    for t in ["one two three four five six seven eight nine ten",
              "I don't think it's that bad, honestly; whatever.",
              "!!!"]:
        assert np.isfinite(features(t)).all()


def test_mattr_window_fits_shortest_cut():
    from src.contract import LENGTHS
    assert MATTR_WINDOW <= min(LENGTHS)


def test_mattr_short_text_falls_back_to_ttr():
    words = "the cat and the dog".split()
    assert _mattr(words) == len(set(words)) / len(words)


def test_mattr_does_not_drift_with_length_like_ttr():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(300)]
    words = list(rng.choice(vocab, 400))
    ttr = lambda ws: len(set(ws)) / len(ws)
    assert ttr(words[:400]) < ttr(words[:50]) - 0.2       # plain TTR moves a lot
    assert abs(_mattr(words[:400]) - _mattr(words[:50])) < 0.05


def test_detector_scores_point_the_right_way():
    human = ["honestly i don't know, it's fine i guess; whatever you want"] * 20
    machine = ["it is important to note that this approach offers several advantages"] * 20
    det = StylometricDetector()
    det.fit(human + machine, [0] * 20 + [1] * 20)
    s_h, s_m = det.score(human[:1] + machine[:1])
    assert s_m > s_h
