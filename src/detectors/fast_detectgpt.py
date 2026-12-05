"""Albert. Fast-DetectGPT: conditional probability curvature.

TODO(Albert): implement score(). Read src/detectors/base.py first, and
src/detectors/stylometric.py for a working example of the shape.

Remember the one rule: higher score = more likely machine-generated.
Reference: Bao et al., Fast-DetectGPT (ICLR 2024), https://github.com/baoguangsheng/fast-detect-gpt
Use GPT-2 as the scoring model first (small and fast). Move to GPT-Neo-1.3B
only once the pipeline works end to end.
"""

from typing import List, Sequence

# Importing the base class that standardizes 
# how detectors are structured in our project.
from .base import Detector

import math
import torch

# Importing Hugging Face tools to convert raw text 
# into numerical token IDs and run a causal language model
# (like GPT-2) to predict next-word probabilities.
from transformers import AutoModelForCausalLM, AutoTokenizer 

def curvature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    The function calculates the normalized discrepancy (z-score) 
    for one piece of text.

    - `logits`: (n_tokens, vocab_size), 
        the model's raw prediction scores for every vocabulary,
        logits[i] predicts labels[i]

    - `labels`: (n_tokens,), the token IDs that actually appear
        in the text.
    """

    # Converting raw logits into log-probabilities (log p) 
    # across the vocabulary dimension (dim=-1).
    logp = torch.log_softmax(logits.double(), dim=-1) # Use `.double()` to prevent rounding errors during variance math.
    
    # Obtain standard probabilities
    p = logp.exp()

    # log-probability of each token that was really written
    observed = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    # mean and variance of log p(x~) when x~ is drawn from p, computed exactly
    mean = (p * logp).sum(dim=-1)
    var = (p * logp.square()).sum(dim=-1) - mean.square()

    total_var = var.sum().item()
    if not total_var > 0:  # also catches NaN
        raise ValueError("cannot score: variance is zero or not finite")

    # Computing the final z-score:
    # Σ( {Observed} - {Expected} ) / sqrt({Total_Variance})
    # 
    # If the observed words have much higher probabilities then expected
    # on average, this score would be large and positive.
    # (Indicating AI text.)
    return (observed - mean).sum().item() / math.sqrt(total_var)


class FastDetectGPT(Detector):
    name = "fast_detectgpt"
    needs_fit = False

    def __init__(self, model_name: str = "gpt2", device: str = None):
        # For the later run: model_name="EleutherAI/gpt-neo-1.3B"
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        """Load on first use, so importing this file stays cheap."""
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._model = model.to(self.device).eval()

    @torch.no_grad()
    def score(self, texts: Sequence[str]) -> List[float]:
        self._load()

        # Checks the model's maximum context window
        # so texts are not longer than the model can handle.
        max_len = self._model.config.max_position_embeddings
        
        scores = []
        # One text at a time: no padding, so short texts cannot be
        # affected by whatever else is in the batch.
        for i, text in enumerate(texts):
            ids = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_len
            ).input_ids.to(self.device)

            # The first token has no context, so we need at least two.
            # contract.check_scores rejects NaN, and a made-up number such as
            # 0.0 would be counted as a real judgement, so stop here instead.
            if ids.shape[1] < 2:
                raise ValueError(f"text {i} has fewer than 2 tokens: {text!r}")

            # Position i predicts token i+1: drop last logit, first label.
            logits = self._model(ids).logits[0, :-1]
            labels = ids[0, 1:]
            scores.append(curvature(logits, labels))

            if (i + 1) % 500 == 0:
                print(f"  {self.name}: {i + 1}/{len(texts)}", flush=True)
        return scores