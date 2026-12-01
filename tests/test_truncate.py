"""Checks for the three truncation methods. Run: python -m pytest tests/ -q"""
from src.contract import LENGTHS, TRUNCATIONS
from src.truncate import METHODS, apply, head, mid, sentence

TEXT = " ".join(f"w{i}" for i in range(400))
PROSE = ("This is one. This is a second sentence, somewhat longer than the "
         "first. Third one here. And a fourth to finish it off properly.")


def test_every_named_method_exists():
    assert set(TRUNCATIONS) == set(METHODS)


def test_head_takes_the_opening():
    assert head(TEXT, 5) == "w0 w1 w2 w3 w4"


def test_head_hits_the_target_exactly():
    for L in LENGTHS:
        assert len(head(TEXT, L).split()) == L


def test_mid_is_deterministic_per_text_id():
    # everyone must build a byte identical corpus, so the same id and length
    # has to give the same span every time, on every machine
    assert mid(TEXT, 20, "abc") == mid(TEXT, 20, "abc")


def test_mid_differs_by_text_id():
    assert mid(TEXT, 20, "abc") != mid(TEXT, 20, "zzz")


def test_mid_is_not_the_opening():
    assert not mid(TEXT, 20, "abc").startswith("w0 ")


def test_mid_is_contiguous_and_right_length():
    span = mid(TEXT, 20, "abc").split()
    assert len(span) == 20
    nums = [int(w[1:]) for w in span]
    assert nums == list(range(nums[0], nums[0] + 20))


def test_sentence_never_cuts_mid_sentence():
    out = sentence(PROSE, 10)
    assert out.endswith((".", "!", "?"))


def test_sentence_overshoots_small_targets():
    # expected, not a bug: one sentence is longer than 10 words, which is why
    # the corpus records n_words separately from length
    assert len(sentence(PROSE, 10).split()) >= 10


def test_apply_dispatches():
    for m in TRUNCATIONS:
        assert apply(m, TEXT, 25, "abc").split()
