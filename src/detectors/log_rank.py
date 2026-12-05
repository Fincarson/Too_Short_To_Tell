"""Log-rank score using the negative mean log of GPT-2 token ranks."""
import math
from typing import List, Sequence

from ._gpt2_ranks import GPT2_VOCAB_SIZE, token_ranks
from .base import Detector


class LogRank(Detector):
    name = "log_rank"
    needs_fit = False

    def score(self, texts: Sequence[str]) -> List[float]:
        # Negate so smaller ranks yield higher, more machine-like scores.
        # With no predictable tokens, use the lowest possible score.
        return [
            -ranks.float().log().mean().item() if ranks.numel() else -math.log(GPT2_VOCAB_SIZE)
            for ranks in token_ranks(texts)
        ]
