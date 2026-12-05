"""Check Fast-DetectGPT: score direction, math and token alignment.

Uses a tiny fake model, so nothing is downloaded and no GPU is needed.
"""
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.detectors.fast_detectgpt import FastDetectGPT, curvature

PROBS = [0.7, 0.2, 0.1]


def fake_detector(texts_to_ids, next_token_logits, vocab_size):
    """A FastDetectGPT whose tokenizer and model are stand-ins.

    texts_to_ids: {text: [token ids]}
    next_token_logits: function(token id) -> logits for the following token
    """
    def tokenizer(text, **kwargs):
        ids = torch.tensor([texts_to_ids[text]], dtype=torch.long)
        return SimpleNamespace(input_ids=ids)

    class Model:
        config = SimpleNamespace(max_position_embeddings=1024)

        def __call__(self, ids):
            rows = [next_token_logits(t) for t in ids[0].tolist()]
            logits = torch.tensor(rows, dtype=torch.float32).reshape(1, -1, vocab_size)
            return SimpleNamespace(logits=logits)

    det = FastDetectGPT(device="cpu")
    # _load() does nothing once a model is set, so GPT-2 is never fetched.
    det._tokenizer, det._model = tokenizer, Model()
    return det


def expected_score(labels):
    """The formula written out by hand, same distribution at every position."""
    logp = [math.log(p) for p in PROBS]
    mean = sum(p * lp for p, lp in zip(PROBS, logp))
    var = sum(p * lp**2 for p, lp in zip(PROBS, logp)) - mean**2
    return sum(logp[t] - mean for t in labels) / math.sqrt(len(labels) * var)


def fixed_detector(texts_to_ids):
    logits = [math.log(p) for p in PROBS]
    return fake_detector(texts_to_ids, lambda token: logits, len(PROBS))


def test_likely_tokens_score_higher_and_order_is_kept():
    det = fixed_detector({"human": [0, 2, 2, 2], "machine": [0, 0, 0, 0]})

    human, machine = det.score(["human", "machine"])

    assert machine > 0 > human
    # The first token has no context, so only the last three are scored.
    assert machine == pytest.approx(expected_score([0, 0, 0]), rel=1e-5)
    assert human == pytest.approx(expected_score([2, 2, 2]), rel=1e-5)


def test_each_position_predicts_the_next_token():
    # The fake model always expects token t to be followed by t + 1.
    def logits(token):
        return [3.0 if v == (token + 1) % 4 else 0.0 for v in range(4)]

    det = fake_detector({"follows": [0, 1, 2, 3], "breaks": [3, 2, 1, 0]}, logits, 4)

    follows, breaks = det.score(["follows", "breaks"])

    # An off-by-one between logits and labels would make "follows" negative.
    assert follows > 0 > breaks


@pytest.mark.parametrize("ids", [[], [0]])
def test_too_short_text_raises(ids):
    det = fixed_detector({"short": ids})

    with pytest.raises(ValueError, match="fewer than 2 tokens"):
        det.score(["short"])


def test_zero_variance_raises():
    # All the probability on one token: nothing to normalize by.
    logits = torch.tensor([[1000.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="variance"):
        curvature(logits, torch.tensor([0]))
