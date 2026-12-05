"""Absolute paths resolved from this file, so code works from any cwd or from Colab."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CORPUS = PROCESSED / "corpus.csv"          # the one shared input
TRUNC_CORPUS = PROCESSED / "corpus_truncation.csv"   # robustness check only
RESULTS = ROOT / "results"
SCORES = RESULTS / "scores"                # one csv per detector
FIGURES = RESULTS / "figures"

for _p in (RAW, PROCESSED, SCORES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
