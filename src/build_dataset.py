"""Build data/processed/corpus.csv: the one file every detector reads.

    python -m src.build_dataset --demo          # 200 texts, no download, for smoke tests
    python -m src.build_dataset --source m4     # the real thing

Cutting is by WHITESPACE WORDS, not tokens. Different detectors use different
tokenizers, so "100 tokens" would not be the same text across detectors and the
comparison would be meaningless. Words are the same for everyone.
"""
import argparse
import csv
import random

import pandas as pd

from src.contract import CORPUS_COLUMNS, LENGTHS, LABEL_HUMAN, LABEL_MACHINE
from src.paths import CORPUS, RAW


def cut(text: str, n_words: int) -> str:
    return " ".join(text.split()[:n_words])


def expand(records):
    """One record per (text, length). Same text_id across all lengths."""
    rows = []
    for rec in records:
        full = rec["text"].split()
        for L in LENGTHS:
            if len(full) < L:
                continue          # skip lengths the source text cannot fill
            cut_text = " ".join(full[:L])
            rows.append({
                "text_id": rec["text_id"],
                "source": rec["source"],
                "label": rec["label"],
                "length": L,
                "n_words": len(cut_text.split()),
                "text": cut_text,
            })
    return rows


def load_demo(n=200, seed=0):
    """Synthetic stand-in so the pipeline can be tested before any download."""
    rng = random.Random(seed)
    human_bits = ("honestly i think the whole thing got blown out of proportion but "
                  "nobody asked me so here we are anyway moving on to the next point ").split()
    machine_bits = ("it is important to note that this approach offers several key "
                    "advantages while also presenting certain limitations worth considering ").split()
    recs = []
    for i in range(n):
        is_machine = i % 2
        pool = machine_bits if is_machine else human_bits
        words = [rng.choice(pool) for _ in range(450)]
        recs.append({
            "text_id": f"demo_{i:04d}",
            "source": "demo",
            "label": LABEL_MACHINE if is_machine else LABEL_HUMAN,
            "text": " ".join(words),
        })
    return recs


# How many original texts to keep per label. Every kept text has to survive
# being cut to all six lengths, so the filter below is strict and most of M4
# gets thrown away. A few thousand per label is plenty for an FPR curve.
M4_PER_LABEL = 3000
M4_MIN_WORDS = max(LENGTHS)      # 400. Shorter texts cannot fill every bucket.
M4_SEED = 0

M4_DATASET = "d0rj/SemEval2024-task8"
M4_CONFIG = "subtaskA_monolingual"
M4_SPLIT = "train"


def load_m4():
    """Real data: the M4 corpus, via the SemEval-2024 Task 8 copy on HuggingFace.

    Downloads about 240 MB the first time and caches it, so later runs are fast.
    Keeps only texts of at least 400 whitespace words, because a text has to
    survive every cut in LENGTHS or it would appear at some lengths and not
    others and the comparison across lengths would not be like for like.

    label 0 is human written, label 1 is machine generated, same as our contract.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "the 'datasets' package is missing. run: pip install -r requirements.txt"
        ) from e

    print(f"loading {M4_DATASET} [{M4_CONFIG}/{M4_SPLIT}] ...")
    ds = load_dataset(M4_DATASET, M4_CONFIG, split=M4_SPLIT)

    kept = {LABEL_HUMAN: [], LABEL_MACHINE: []}
    n_short = 0

    for row in ds:
        label = int(row["label"])
        if label not in kept:
            continue
        text = (row["text"] or "").strip()
        if len(text.split()) < M4_MIN_WORDS:
            n_short += 1
            continue
        domain = row.get("domain") or "unknown"
        kept[label].append({
            "text_id": f"m4_{row['id']}",
            "source": f"m4_{domain}",
            "label": label,
            "text": text,
        })

    rng = random.Random(M4_SEED)
    records = []
    for label, pool in kept.items():
        pool.sort(key=lambda r: r["text_id"])      # deterministic before sampling
        if len(pool) > M4_PER_LABEL:
            pool = rng.sample(pool, M4_PER_LABEL)
        name = "human" if label == LABEL_HUMAN else "machine"
        print(f"  {name}: keeping {len(pool)}")
        records.extend(pool)

    print(f"  dropped {n_short} texts under {M4_MIN_WORDS} words")
    if not records:
        raise SystemExit(
            f"nothing survived the {M4_MIN_WORDS} word filter. "
            "check the dataset downloaded properly."
        )

    records.sort(key=lambda r: r["text_id"])
    return records


LOADERS = {"demo": load_demo, "m4": load_m4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="demo", choices=sorted(LOADERS))
    ap.add_argument("--demo", action="store_true", help="shorthand for --source demo")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    source = "demo" if args.demo else args.source
    records = LOADERS[source]()
    if args.limit:
        records = records[: args.limit]

    rows = expand(records)
    df = pd.DataFrame(rows, columns=CORPUS_COLUMNS)
    df.to_csv(CORPUS, index=False, quoting=csv.QUOTE_MINIMAL)

    print(f"wrote {CORPUS}")
    print(f"  {df['text_id'].nunique()} source texts -> {len(df)} rows")
    print(df.groupby(["length", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
