# Too Short To Tell

Checking where AI text detectors stop being reliable on short text, and working out a minimum length you can actually trust them at.

## Why

Detectors get used to screen student work and to moderate posts online. They are wrong more often than people assume. A 2026 benchmark put the false positive rate between 15.6% and 30.6% across five popular tools, on writing that no AI touched.

The thing is, those tools all get tested on long essays. A lot of what people write online is short. A comment, a reply, a two sentence answer on a discussion board.

Some prior work has looked at text length, but it reports AUROC, which is a ranking score. It tells you the detector can sort AI text above human text. It does not tell you how many innocent people get flagged once somebody picks an actual cutoff and ships it.

Turnitin will not score anything under 300 words, and we could not find a reason for that number on its page. So we measured the limit ourselves.

## What we do

Take human written text. Cut the same text down to 400, 200, 100, 50, 25 and 10 words. Run every detector at every length, using one threshold that we pick once and then freeze. Count how often each one wrongly says AI.

Because it is the same text at every length, anything that changes is caused by length and nothing else.

## Running it

```bash
git clone https://github.com/Fincarson/Too_Short_To_Tell.git
cd Too_Short_To_Tell
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.build_dataset --demo
python -m src.run_detector --detector stylometric
python -m src.analyze
```

That runs on synthetic text, takes about a minute, and writes
`results/figures/fpr_by_length.png`. Do this before you touch real data, so you
know your environment works.

### Real data

The demo writes over some files in `results/`. If you ran it, get our real
results back first:

```bash
git checkout -- results
```

One command downloads the dataset and builds all 36,000 rows. No login needed.
It takes about 240 MB the first time.

```bash
python -m src.build_dataset --source m4
```

Then run each detector and the analysis:

```bash
python -m src.run_detector --detector stylometric
python -m src.run_detector --detector gltr
python -m src.run_detector --detector log_rank
python -m src.run_detector --detector fast_detectgpt
python -m src.run_detector --detector roberta_ft      # use a GPU for this one
python -m src.analyze
```

You don't have to rerun the detectors to check our numbers. Our scores are
already in `results/scores/`, so building the dataset and running
`src.analyze` is enough.

The check with three ways of cutting the text is separate:

```bash
python -m src.build_dataset --source m4 --truncation-check
python -m src.experiments.truncation_check --detector stylometric
```

More about the data is in `data/README.md`.

## How the parts connect

```
data/processed/corpus.csv       built once by src/build_dataset.py, everyone reads it
        |
        v
src/detectors/<yours>.py        you write one method: score(texts) -> list of floats
        |
        v                       src/run_detector.py does the file handling
results/scores/<yours>.csv      text_id, length, detector, score
        |
        v
src/analyze.py                  thresholds, curves, plots
```

If you are adding a detector, you only write `score()`. You do not touch the
corpus, the split, the thresholds or the plots. Read `src/contract.py` first.

## Where things are

| Area | File |
|---|---|
| Repo, data pipeline, cutting | `src/build_dataset.py`, `src/truncate.py` |
| Fast-DetectGPT | `src/detectors/fast_detectgpt.py` |
| GLTR and Log-rank | `src/detectors/gltr.py`, `src/detectors/log_rank.py` |
| Fine-tuned RoBERTa | `src/detectors/roberta_ft.py` |
| Feature based detector | `src/detectors/stylometric.py` |
| Metrics, thresholds, figures | `src/analyze.py` |

## Results

Full table lives in `results/fpr_by_length.csv`.

| Detector | FPR at 400w | FPR at 100w | FPR at 25w | Safe minimum (FPR <= 5%) | Usable minimum (FPR <= 5% and AUROC >= 0.7) | AUROC < 0.7 at |
|---|---|---|---|---|---|---|
| fast_detectgpt | 3.3% | 0.0% | 0.0% | 10 words | 50 words | 25 words |
| gltr | 4.1% | 5.3% | 5.6% | 200 words | 200 words | 50 words |
| log_rank | 2.7% | 2.8% | 2.8% | 10 words | 50 words | 25 words |
| roberta_ft | 5.3% | 21.3% | 22.4% | none | none | 10 words |
| stylometric | 4.1% | 0.0% | 0.0% | 10 words | 200 words | 100 words |

Thresholds are picked once on the calib split at 400 words (target FPR 5%) and
frozen. "Safe minimum" only checks FPR <= 5%. "Usable minimum" also requires
AUROC >= 0.7, and is the length we recommend.

- Safe minimum alone is misleading. fast_detectgpt and stylometric reach 0% FPR
  on very short text because they stop flagging anything, so they catch no AI
  text either. log_rank stays around 3% FPR but only catches 2.7% of AI text at
  10 words. Usable minimum rules those lengths out.
- roberta_ft is the clearest failure: FPR rises from 5.3% at 400 words to
  21-27% at 100 words and below, in the same range as the 15.6-30.6% reported
  for commercial tools. It is slightly over target even at 400 words.
- gltr goes over 5% FPR from 100 words down.

## Folders

```
data/        local only, not committed. Rebuild with src/build_dataset.py
src/
  contract.py        the two file formats everything uses. Read this first.
  build_dataset.py   loads text and cuts it to each length
  split.py           the shared train/calib/test split
  run_detector.py    runs any detector, handles the file IO
  analyze.py         thresholds, curves, plots
  detectors/         one file per detector
results/     scores and figures. These are committed.
tests/       checks that the file formats are still correct
```

## Before you commit anything

Read `CONTRIBUTING.md`. It is two pages and it covers the two rules that will
break our results if anyone ignores them.
