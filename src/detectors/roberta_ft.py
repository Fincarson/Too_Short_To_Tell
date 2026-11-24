"""Bryan. Fine-tuned RoBERTa classifier.

TODO(Bryan): implement score(). Read src/detectors/base.py first, and
src/detectors/stylometric.py for a working example of the shape.

Remember the one rule: higher score = more likely machine-generated.
Fine-tune roberta-base on the FULL-LENGTH "train" split only, then score
every length with that one model. Do not train a separate model per length.
Return P(machine) from the softmax.
"""
from typing import List, Sequence

from .base import Detector


class RobertaFT(Detector):
    name = "roberta_ft"
    needs_fit = True

    def __init__(self):
        pass

    def score(self, texts: Sequence[str]) -> List[float]:
        raise NotImplementedError("TODO(Bryan)")
