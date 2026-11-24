"""The interface every detector implements.

You write ONE class with ONE method. You never touch file IO, the corpus,
the thresholds or the plots. run_detector.py handles all of that.

    class MyDetector(Detector):
        name = "my_detector"

        def fit(self, train_texts, train_labels):
            pass                       # optional, only if your detector trains

        def score(self, texts):
            return [float(...) for t in texts]

ONE RULE: a higher score must mean MORE LIKELY MACHINE-GENERATED.
If your method naturally outputs the opposite, negate it before returning.
"""
from typing import List, Sequence


class Detector:
    name: str = "unnamed"
    needs_fit: bool = False

    def fit(self, train_texts: Sequence[str], train_labels: Sequence[int]) -> None:
        """Only implement this if needs_fit = True."""
        return None

    def score(self, texts: Sequence[str]) -> List[float]:
        """Return one float per text. Higher = more likely machine."""
        raise NotImplementedError
