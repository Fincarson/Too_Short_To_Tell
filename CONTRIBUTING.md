# How we work

Two rules first, because these are the ones that will quietly ruin the results.

## Rule 1: do not re-pick the threshold

We choose one threshold per detector, on the calib split, at full length.
Then we freeze it and use that same number at every length.

The corpus is split three ways. Detectors are fitted on `train`. The threshold
is picked on `calib`, which the detector has never seen. The false positive
rate is measured on `test`. Never fit on calib or test.

If you re-tune it at 25 words because it looks like it is flagging everything,
you have tuned away the exact thing we are trying to measure, and the curve
comes out flat for no real reason. `src/analyze.py` already does this properly,
so just do not work around it.

## Rule 2: higher score means more likely machine

Every detector has to point the same way. Some methods naturally output the
opposite (log-rank is one), so flip the sign inside your own file before you
return anything.

If one file points the wrong way, everything downstream is wrong and we
probably will not catch it for weeks.

## Branches

Do not commit straight to `main`.

```
yourname/what-you-are-doing

jchen/fast-detectgpt-scoring
jchen/fpr-curve-plot
```

Your name goes in the branch because this project is graded on individual
contribution and the git history is what shows it.

## Commits

```
feat: add GLTR top-k scoring
fix: flip log-rank sign
exp: run stylometric over full corpus
docs: write up how we picked the threshold
```

Lots of small commits is better than one big one, both for reviewing and for
showing that you actually did the work.

## Pull requests

Push your branch, open a PR into `main`, get one person to approve, squash and
merge.

Run these before you open it:

```bash
python -m pytest tests/ -q
python -m src.run_detector --detector <yours> --limit 60
```

## Adding your detector

1. Read `src/contract.py`
2. Look at `src/detectors/stylometric.py`, it is finished and working so copy
   the shape from there
3. Fill in your own file in `src/detectors/`
4. `python -m src.run_detector --detector <yours>`
5. Commit the score file it writes into `results/scores/`

You are only writing one method. The runner handles reading the corpus,
splitting, batching and writing the output.

## Data

Do not `git add` anything inside `data/`. That is what `src/build_dataset.py`
is for. If a dataset gets committed by accident it stays in the history forever
and it is painful to remove.

Score files and figures do get committed. They are small and they are the
actual result.

## Notebooks

Name yours `NN-yourname-topic.ipynb`, one per person, and do not edit anyone
else's. Notebook files are JSON, so two people editing the same one gives you a
conflict you basically cannot merge.

Clear the outputs before committing or the diff is thousands of lines of
encoded images.

Notebooks are for poking around. If something produces a number that goes in
the report, move it into `src/`.
