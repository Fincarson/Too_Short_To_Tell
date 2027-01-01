# Too Short To Tell

Can we still trust an AI text detector when the text is really short? We tested five of them to find out, and worked out the minimum length where each one is still usable.

<br>

## Description

AI text detectors are used to check student work, and they get it wrong more than you'd think. A 2026 study tested five popular tools on academic writing, and they wrongly flagged 15.6% to 30.6% of the human texts.

And that was on long text, 400 to 600 words. A lot of what people really write is short, like a comment, a reply, or a two-sentence answer for a class. There's less to look at, so it should be even harder.

Other people have looked at text length before, but they mostly report AUROC. That tells us how well a detector ranks AI text above human text. It doesn't tell us how many real people get accused once someone picks a cutoff and starts using it.

Turnitin won't give an AI score under 300 words, but we couldn't find a reason for that number on its page. So we measured the limit ourselves.

<br>

## What we do

We take a text and cut it down to 400, 200, 100, 50, 25 and 10 words. Then we run every detector on every length and count how many human texts get called AI.

Each detector gets one cutoff. We pick it at 400 words and never change it after that, because that's how people really use these tools. They set it up once, then use it on everything.

Since it's the same text every time, the topic and the writer stay the same, and only the length changes. We used 3,000 human texts and 3,000 AI texts from the M4 dataset.

<br>

## The models

We picked five detectors that work in different ways, so we can see if the problem comes from one method or from short text in general.

### Fast-DetectGPT

It checks how much more likely the text is than what GPT-2 would expect. AI text usually uses more predictable words, so it gets a higher score. It doesn't need any training.

Code: `src/detectors/fast_detectgpt.py`

### GLTR

It asks GPT-2 to guess every next word, then counts how many of the real words are in its top 100 guesses. The more words GPT-2 could guess, the more the text looks like AI. No training needed here either.

Code: `src/detectors/gltr.py`

### Log-rank

It's similar to GLTR, but it looks at the exact rank of every word, not only if it's in the top 100. In "I missed the last bus", if "bus" is GPT-2's second guess, its rank is 2. We take the average log rank and flip the sign, so a higher score means more like AI.

Code: `src/detectors/log_rank.py`

### RoBERTa

This one learns from examples. We took RoBERTa-base and fine-tuned it on our own training texts for 2 epochs. It only ever saw 400-word texts in training.

Code: `src/detectors/roberta_ft.py`

### Stylometric

It doesn't use a language model at all. It looks at nine simple things about the writing style, like average word length, sentence length, punctuation, and how often words repeat. Then a random forest with 200 trees decides.

Code: `src/detectors/stylometric.py`

<br>

## How to Run

```bash
git clone https://github.com/Fincarson/Too_Short_To_Tell.git
cd Too_Short_To_Tell
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.build_dataset --demo
python -m src.run_detector --detector stylometric
python -m src.analyze
```

This runs on fake text, takes about a minute, and saves a plot in
`results/figures/fpr_by_length.png`. Try this one first, so you know everything
works before you touch the real data.

### Real data

The demo writes over some files in `results/`. If you ran it, get our real
results back first:

```bash
git checkout -- results
```

Then this one command downloads the dataset and builds all 36,000 rows. You
don't need to log in. It's about 240 MB the first time.

```bash
python -m src.build_dataset --source m4
```

After that, run each detector and the analysis:

```bash
python -m src.run_detector --detector stylometric
python -m src.run_detector --detector gltr
python -m src.run_detector --detector log_rank
python -m src.run_detector --detector fast_detectgpt
python -m src.run_detector --detector roberta_ft      # use a GPU for this one
python -m src.analyze
```

If you only want to check our numbers, you don't have to run the detectors
again. Our scores are already in `results/scores/`, so just build the dataset
and run `src.analyze`.

We also checked if it matters how we cut the text. That one is separate:

```bash
python -m src.build_dataset --source m4 --truncation-check
python -m src.experiments.truncation_check --detector stylometric
```

There's more about the data in `data/README.md`.

<br>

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

If you want to add your own detector, you only have to write `score()`. You
don't need to touch the dataset, the split, the cutoffs or the plots. Just read
`src/contract.py` first.

<br>

## Results

The full table is in `results/fpr_by_length.csv`. FPR is the share of human texts that get wrongly flagged as AI.

| Detector | FPR at 400w | FPR at 100w | FPR at 25w | Safe minimum (FPR <= 5%) | Usable minimum (FPR <= 5% and AUROC >= 0.7) | AUROC < 0.7 at |
|---|---|---|---|---|---|---|
| fast_detectgpt | 3.3% | 0.0% | 0.0% | 10 words | 50 words | 25 words |
| gltr | 4.1% | 5.3% | 5.6% | 200 words | 200 words | 50 words |
| log_rank | 2.7% | 2.8% | 2.8% | 10 words | 50 words | 25 words |
| roberta_ft | 5.3% | 21.3% | 22.4% | none | none | 10 words |
| stylometric | 4.1% | 0.0% | 0.0% | 10 words | 200 words | 100 words |

"Safe minimum" only checks if the FPR is at most 5%. "Usable minimum" also needs an AUROC of at least 0.7, and that's the one we recommend.

- Don't trust the safe minimum alone. Fast-DetectGPT and stylometric get 0% FPR on very short text, but only because they stop flagging anything, so they don't catch any AI text either. Log-rank stays around 3%, but at 10 words it only catches 2.7% of the AI texts.
- RoBERTa is the worst one for false alarms. It goes from 5.3% at 400 words to between 21% and 27% at 100 words and below. That's more than one in five people getting accused for something they wrote themselves.
- GLTR goes a bit over 5% from 100 words down.
- No detector is usable at 25 or 10 words. For text that short, we think a detector should just say "too short to tell".

<br>

## Before you commit anything

Please read `CONTRIBUTING.md` first. It's short, and it has the two rules that will break our results if you skip them.

<br>

## Credits

Made by our group members:

- [@Fincarson](https://github.com/Fincarson)
- [@faaberling-0st1d](https://github.com/faaberling-0st1d)
- [@AnanDahal](https://github.com/AnanDahal)
- [@BryanGilbert-T](https://github.com/BryanGilbert-T)
- [@machomochi](https://github.com/machomochi)
- [@Claudius559](https://github.com/Claudius559)

<br>

## Check out other projects

Check out these projects too!

- [`Beyond Beige Babies`](https://github.com/yuhsiang1117/ML_Final_project) by [@yuhsiang1117](https://github.com/yuhsiang1117): parents take a photo of a toy or furniture, and it checks if the colors are good for a baby's eyesight
- [`Real, AI, or Uncertain?`](https://github.com/WilbertKennethChen/Real-ai-or-uncertain) by [@WilbertKennethChen](https://github.com/WilbertKennethChen): checks if a photo or scanned document is real or made by AI, and says "uncertain" when a person should take a look
- [`OOPS`](https://github.com/jthiadi/OOPS-ML-Project) by [@jthiadi](https://github.com/jthiadi): a smart lost-and-found that uses cameras to spot items people left behind and match them to their owner
- [`Image Captioning With Face Recognition`](https://github.com/kentselwyn/Image-Captioning) by [@kentselwyn](https://github.com/kentselwyn): describes a photo and names the people it recognizes, to help visually impaired people know what is in it
