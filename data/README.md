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
