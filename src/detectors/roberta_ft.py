"""Anan. Fine-tuned RoBERTa classifier.

roberta-base is fine-tuned on the FULL-LENGTH "train" split only (the runner
passes exactly those texts to fit()), then that one model scores every length.
There is no separate model per length: a short text is scored by a model that
only ever saw 400-word texts, which is the situation the project measures.

Score = P(machine) from the softmax, so higher = more likely machine.

torch and transformers are imported inside the class, so importing this file
works without them (CI does not install torch).
"""
from typing import List, Optional, Sequence

from src.contract import LABEL_MACHINE

from .base import Detector

MODEL_NAME = "roberta-base"
MAX_TOKENS = 512        # RoBERTa's limit. 400 words is ~520 tokens, so the tail is cut.
EPOCHS = 2
LR = 2e-5
WARMUP = 0.1            # share of steps spent warming the learning rate up
TRAIN_BATCH = 8
SCORE_BATCH = 32


class RobertaFT(Detector):
    name = "roberta_ft"
    needs_fit = True

    def __init__(self, model_name: str = MODEL_NAME, epochs: int = EPOCHS,
                 seed: int = 42, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs = epochs
        self.seed = seed
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2).to(self.device)

    def _encode(self, texts: Sequence[str]):
        enc = self.tok([str(t) for t in texts], truncation=True, max_length=MAX_TOKENS,
                       padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def fit(self, train_texts: Sequence[str], train_labels: Sequence[int]) -> None:
        torch = self.torch
        from transformers import get_linear_schedule_with_warmup

        texts, labels = list(train_texts), list(train_labels)
        n_batches = -(-len(texts) // TRAIN_BATCH)
        total = n_batches * self.epochs
        opt = torch.optim.AdamW(self.model.parameters(), lr=LR)
        sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
        gen = torch.Generator().manual_seed(self.seed)

        self.model.train()
        for epoch in range(self.epochs):
            order = torch.randperm(len(texts), generator=gen).tolist()
            running = 0.0
            for b in range(n_batches):
                idx = order[b * TRAIN_BATCH:(b + 1) * TRAIN_BATCH]
                y = torch.tensor([labels[i] for i in idx], device=self.device)
                loss = self.model(**self._encode([texts[i] for i in idx]), labels=y).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                running += loss.item()
            print(f"  epoch {epoch + 1}/{self.epochs}  mean loss {running / n_batches:.4f}")
        self.model.eval()

    def score(self, texts: Sequence[str]) -> List[float]:
        torch = self.torch
        self.model.eval()
        # Similar lengths in one batch means less padding.
        order = sorted(range(len(texts)), key=lambda i: len(str(texts[i])))
        out = [0.0] * len(texts)
        with torch.no_grad():
            for start in range(0, len(order), SCORE_BATCH):
                idx = order[start:start + SCORE_BATCH]
                logits = self.model(**self._encode([texts[i] for i in idx])).logits
                p = torch.softmax(logits, dim=-1)[:, LABEL_MACHINE]
                for i, v in zip(idx, p.tolist()):
                    out[i] = float(v)
        return out
