"""Albert. Fast-DetectGPT: conditional probability curvature.

TODO(Albert): implement score(). Read src/detectors/base.py first, and
src/detectors/stylometric.py for a working example of the shape.

Remember the one rule: higher score = more likely machine-generated.
Reference: Bao et al., Fast-DetectGPT (ICLR 2024), https://github.com/baoguangsheng/fast-detect-gpt
Use GPT-2 as the scoring model first (small and fast). Move to GPT-Neo-1.3B
only once the pipeline works end to end.
"""
from typing import List, Sequence

from .base import Detector


class FastDetectGPT(Detector):
    name = "fast_detectgpt"
    needs_fit = False

    def __init__(self):
        pass

    def score(self, texts: Sequence[str]) -> List[float]:
        raise NotImplementedError("TODO(Albert)")
