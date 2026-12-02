"""Anan. Shared by GLTR and Log-rank: the rank of every real token under GPT-2.

Both detectors ask the model the same question about each token: how many
vocabulary entries did it rate higher than the token that was actually
written? They only differ in how they summarise the answer, so the model pass
lives here once.

torch and transformers are imported inside TokenRanker, so importing this file
works without them (CI does not install torch).
"""
from typing import List, Optional, Sequence

import numpy as np

MODEL_NAME = "gpt2"
BATCH_SIZE = 8
MAX_TOKENS = 1024     # GPT-2 context window. 400 words is far below this.


class TokenRanker:
    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = BATCH_SIZE,
                 device: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.batch_size = batch_size

    def ranks(self, texts: Sequence[str]) -> List[np.ndarray]:
        """1-based rank of each token given everything before it. Rank 1 = top guess.

        A BOS token is prepended so the first word is scored too. That matters
        at 10 words, where dropping one token throws away a tenth of the text.
        """
        torch = self.torch
        bos = self.tok.bos_token_id
        ids = [[bos] + self.tok(str(t))["input_ids"][: MAX_TOKENS - 1] for t in texts]

        # Similar lengths in one batch means less padding.
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out: List[np.ndarray] = [np.array([])] * len(ids)

        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                width = max(len(ids[i]) for i in batch)
                x = torch.full((len(batch), width), bos, dtype=torch.long)
                mask = torch.zeros_like(x)
                for row, i in enumerate(batch):
                    x[row, :len(ids[i])] = torch.tensor(ids[i])
                    mask[row, :len(ids[i])] = 1
                x, mask = x.to(self.device), mask.to(self.device)
                logits = self.model(x, attention_mask=mask).logits

                for row, i in enumerate(batch):
                    n = len(ids[i]) - 1                  # tokens that get predicted
                    pred = logits[row, :n]               # position p predicts token p+1
                    actual = pred.gather(1, x[row, 1:n + 1, None])
                    out[i] = ((pred > actual).sum(dim=1) + 1).cpu().numpy()
        return out
