"""Run one detector over the whole corpus and write its score file.

    python -m src.run_detector --detector stylometric

Nobody needs to write file IO. Implement score() in your detector class and
this handles the corpus, the train/calib/test split, batching and the output.
"""
import argparse

import pandas as pd

from src.contract import SCORE_COLUMNS, check_corpus, check_scores
from src.detectors import AVAILABLE, get
from src.paths import CORPUS, SCORES
from src.split import load_corpus_with_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=AVAILABLE)
    ap.add_argument("--limit", type=int, default=None, help="for quick smoke tests")
    args = ap.parse_args()

    df = load_corpus_with_split()
    check_corpus(df)
    if args.limit:
        df = df.head(args.limit)

    det = get(args.detector)

    if det.needs_fit:
        # Fit on FULL LENGTH, TRAIN split only.
        # Never on calib (the threshold is picked there) and never on test.
        tr = df[(df.split == "train") & (df.length == df.length.max())]
        print(f"fitting on {len(tr)} full-length training texts")
        det.fit(tr.text.tolist(), tr.label.tolist())

    print(f"scoring {len(df)} rows with {det.name}")
    scores = det.score(df.text.tolist())
    if len(scores) != len(df):
        raise ValueError(f"score() returned {len(scores)} values for {len(df)} texts")

    out = pd.DataFrame({
        "text_id": df.text_id.values,
        "length": df.length.values,
        "detector": det.name,
        "score": scores,
    })[SCORE_COLUMNS]
    check_scores(out)

    path = SCORES / f"{det.name}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
