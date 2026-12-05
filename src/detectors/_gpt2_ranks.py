"""Shared next-token ranks for the GPT-2 detectors."""
from functools import lru_cache
from typing import Iterator, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GPT2_VOCAB_SIZE = 50_257


@lru_cache(maxsize=1)
def _load_gpt2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    return tokenizer, model, device


def _window_ranks(model, input_ids: torch.Tensor, first_target: int) -> torch.Tensor:
    # The logit at position i predicts the observed token at i + 1.
    logits = model(input_ids[:, :-1], use_cache=False).logits[0, first_target - 1:]
    targets = input_ids[0, first_target:].unsqueeze(-1)
    observed_logits = logits.gather(-1, targets)
    # Count strictly higher logits to avoid sorting the vocabulary.
    return 1 + (logits > observed_logits).sum(dim=-1, dtype=torch.int32)


def token_ranks(texts: Sequence[str]) -> Iterator[torch.Tensor]:
    """Yield one-based ranks for each text's predictable tokens."""
    if len(texts) == 0:
        return

    tokenizer, model, device = _load_gpt2()
    context_size = model.config.max_position_embeddings
    stride = context_size // 2
    for text in texts:
        input_ids = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            verbose=False,
        ).input_ids.to(device)
        token_count = input_ids.size(1)
        if token_count < 2:
            yield input_ids.new_empty(0)
            continue

        with torch.inference_mode():
            first_end = min(token_count, context_size + 1)
            parts = [_window_ranks(model, input_ids[:, :first_end], first_target=1)]
            # For long inputs, overlap context and score each target exactly once.
            for target_start in range(first_end, token_count, stride):
                target_end = min(token_count, target_start + stride)
                window_start = target_end - context_size - 1
                window = input_ids[:, window_start:target_end]
                parts.append(_window_ranks(model, window, target_start - window_start))
            ranks = torch.cat(parts) if len(parts) > 1 else parts[0]
        yield ranks
