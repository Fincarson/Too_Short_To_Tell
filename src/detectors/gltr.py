"""GLTR score using the fraction of tokens ranked in GPT-2's top 100."""
from typing import List, Sequence

from ._gpt2_ranks import token_ranks
from .base import Detector

TOP_K = 100  # GLTR's boundary between likely tokens and the tail.


class GLTR(Detector):
    name = "gltr"
    needs_fit = False

    def score(self, texts: Sequence[str]) -> List[float]:
        return [
            (ranks <= TOP_K).float().mean().item() if ranks.numel() else 0.0
            for ranks in token_ranks(texts)
        ]
