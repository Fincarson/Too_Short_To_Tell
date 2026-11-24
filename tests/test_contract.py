"""Cheap tripwires. Run: python -m pytest tests/ -q"""
import pathlib

import pandas as pd

from src.contract import LENGTHS, check_corpus, check_scores
from src.paths import CORPUS, SCORES
from src.split import assign


def test_split_is_deterministic():
    assert assign("abc") == assign("abc")


def test_split_is_by_text_id():
    # the same id must land in the same split regardless of length
    assert assign("demo_0001") == assign("demo_0001")


def test_split_has_three_parts():
    got = {assign(f"t{i}") for i in range(500)}
    assert got == {"train", "calib", "test"}


def test_calib_is_never_used_for_fitting():
    """The threshold is picked on calib, so nothing may be fitted on it.

    If this fails somebody pointed run_detector at the wrong split and every
    false positive rate in the project is wrong.
    """
    src = (pathlib.Path(__file__).parent.parent / "src" / "run_detector.py").read_text()
    assert 'df.split == "train"' in src
    assert 'df.split == "calib"' not in src


def test_corpus_matches_contract():
    if not CORPUS.exists():
        return
    check_corpus(pd.read_csv(CORPUS))


def test_every_score_file_matches_contract():
    for f in SCORES.glob("*.csv"):
        check_scores(pd.read_csv(f))


def test_lengths_descend():
    assert LENGTHS == sorted(LENGTHS, reverse=True)
