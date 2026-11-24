"""One split, used by everyone, so results are comparable.

THREE parts, and they must stay separate:

  train  the detector is fitted on this. Nothing else touches it.
  calib  the threshold is picked on this. The detector has NEVER seen it.
  test   the false positive rate is measured on this.

Why three and not two: if the threshold is picked on the same texts the
detector was trained on, the detector already has them memorised, scores them
all as confidently human, and the threshold comes out far too low. Then every
unseen human blows through it and the false positive rate is nonsense.

The split is on text_id, never on rows. If one source text appeared in two
different parts at different lengths, information would leak and every number
would be optimistic.
"""
import hashlib

import pandas as pd

from src.paths import CORPUS

TRAIN_PCT = 40        # fit the detector here
CALIB_PCT = 20        # pick the threshold here
# whatever is left (40%) is test


def assign(text_id: str) -> str:
    """Deterministic, so everyone gets the identical split with no shared state."""
    h = int(hashlib.md5(text_id.encode()).hexdigest()[:8], 16) % 100
    if h < TRAIN_PCT:
        return "train"
    if h < TRAIN_PCT + CALIB_PCT:
        return "calib"
    return "test"


def load_corpus_with_split() -> pd.DataFrame:
    df = pd.read_csv(CORPUS)
    df["split"] = df.text_id.map(assign)
    return df
