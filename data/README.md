# Data

Nothing in this folder is committed. Rebuild it:

```bash
python -m src.build_dataset --demo      # synthetic, instant, for testing
python -m src.build_dataset --source m4 # real
```

## M4, the main dataset

`--source m4` handles the download itself. No form, no login. It pulls the
SemEval-2024 Task 8 copy of M4 from HuggingFace, caches about 240 MB on first
run, and later runs are instant.

```
d0rj/SemEval2024-task8, config subtaskA_monolingual, train split
119,757 rows | columns: text, label, model, source, id, domain
label 0 = human written, label 1 = machine generated
```

Their label values already match `src/contract.py`, so nothing is remapped.

Only texts of 400 words or more are kept, because a text has to survive every
cut in `LENGTHS` or it would show up at some lengths and not others. That
throws most of M4 away, which is fine. We keep 3,000 per label, set by
`M4_PER_LABEL` in `src/build_dataset.py`.

Cite the original M4 paper (EACL 2024), not the HuggingFace mirror.

## The truncation robustness file

The main corpus always keeps the FIRST n words, so a short sample is always a
document's opening and usually chopped mid sentence. A TA pointed out that
this is a confound: the detector might fail because the text is short, or
because it is an opening fragment.

`corpus_truncation.csv` is a separate, smaller file that cuts the same texts
three ways so we can tell those apart.

```
python -m src.build_dataset --source m4 --truncation-check
python -m src.experiments.truncation_check --detector stylometric
```

| Method | What it keeps |
|---|---|
| head | the first n words, what the main corpus uses |
| mid | a random run of n words from the middle, skipping the first and last 10% |
| sentence | whole sentences until it reaches n words, never a half sentence |

It uses 1000 texts per label rather than 3000, because three methods triples
the rows and a robustness check does not need the headline sample size.

`sentence` cannot hit small targets exactly. One sentence is usually 15 to 25
words, so a target of 10 overshoots. That is why the corpus records `n_words`
separately from `length`, and the script prints the median words actually
kept so it can go in the report. Overshoot is capped at twice the target, and
text with no usable sentence breaks falls back to a word cut.

This file is separate on purpose. `corpus.csv` and the five score files keep
exactly the shape they already had, so nobody's in-flight detector work is
disturbed.

## Other datasets, if we have time

| Name | What | Where | Status |
|---|---|---|---|
| **TweepFake** | Human and machine tweets, naturally short | Kaggle / HuggingFace | not checked |
| **GPABench2** | 20,000 academic abstracts per subset, four labels: human, machine, machine-polished, machine-completed | CheckGPT repo | access unconfirmed |

Neither is needed for the main result. M4 on its own is enough. If GPABench2
needs a request form, drop it and say so in the report.

## Why we cut by words, not tokens

Different detectors use different tokenizers. GPT-2 and RoBERTa give different
lengths for the same text, so "100 tokens" would not be the same text across
detectors and the comparison would be invalid. Whitespace words are identical
for everyone.
