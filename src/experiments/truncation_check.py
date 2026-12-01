"""Is the collapse caused by text length, or by how we cut the text?

    python -m src.experiments.truncation_check --detector stylometric

The main experiment always keeps the FIRST n words, so a short sample is
always a document's opening and is usually chopped mid sentence. That is a
confound: the detector might be failing because the text is short, or because
it is an opening fragment.

This runs the same detector over the same texts cut three ways (head, mid,
sentence) and reports FPR and AUROC for each. If the curves lie on top of one
another, length is the cause and the main result stands.

Same rules as the main experiment so the numbers are comparable:
  - fit on the train split at full length, head truncation only
  - threshold picked once on calib humans at full length, then frozen
  - everything reported on the test split

Needs data/processed/corpus_truncation.csv:
    python -m src.build_dataset --source m4 --truncation-check
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analyze import TARGET_FPR, pick_threshold
from src.contract import LABEL_HUMAN, LENGTHS, TRUNCATIONS
from src.detectors import AVAILABLE, get
from src.paths import FIGURES, RESULTS, TRUNC_CORPUS
from src.split import assign

FULL = max(LENGTHS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=AVAILABLE)
    args = ap.parse_args()

    if not TRUNC_CORPUS.exists():
        raise SystemExit(
            f"{TRUNC_CORPUS} not found. Build it first:\n"
            "  python -m src.build_dataset --source m4 --truncation-check")

    df = pd.read_csv(TRUNC_CORPUS)
    df["split"] = df.text_id.map(assign)
    print(f"{len(df)} rows, {df.text_id.nunique()} texts, methods {sorted(df.method.unique())}")

    det = get(args.detector)
    if det.needs_fit:
        # Fit on head only. The detector must not learn the other two methods,
        # or this stops being "what happens to a model we already deployed".
        tr = df[(df.split == "train") & (df.length == FULL) & (df.method == "head")]
        print(f"fitting on {len(tr)} full-length head texts")
        det.fit(tr.text.tolist(), tr.label.tolist())

    print(f"scoring {len(df)} rows ...")
    df["score"] = det.score(df.text.tolist())

    calib_h = df[(df.split == "calib") & (df.length == FULL)
                 & (df.method == "head") & (df.label == LABEL_HUMAN)]
    thr = pick_threshold(calib_h.score.values)
    print(f"threshold {thr:.4f} (frozen at {FULL} words, head, calib humans)")

    test = df[df.split == "test"]
    rows = []
    for m in TRUNCATIONS:
        for L in LENGTHS:
            g = test[(test.method == m) & (test.length == L)]
            hum = g[g.label == LABEL_HUMAN]
            mac = g[g.label != LABEL_HUMAN]
            if hum.empty or mac.empty:
                continue
            rows.append({
                "detector": det.name,
                "method": m,
                "length": L,
                "n_human": len(hum),
                "median_words": float(g.n_words.median()),
                "fpr": float((hum.score > thr).mean()),
                "tpr": float((mac.score > thr).mean()),
                "auroc": float(roc_auc_score(g.label.values, g.score.values)),
            })

    res = pd.DataFrame(rows)
    out = RESULTS / f"truncation_check_{det.name}.csv"
    res.to_csv(out, index=False)
    print(f"\nwrote {out}")
    for metric in ("auroc", "fpr", "median_words"):
        print(f"\n{metric}:")
        print(res.pivot(index="method", columns="length", values=metric)
              .reindex(TRUNCATIONS)[LENGTHS].round(3).to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for m, g in res.groupby("method"):
        g = g.sort_values("length")
        ax1.plot(g.length, g.fpr * 100, marker="o", label=m)
        ax2.plot(g.length, g.auroc, marker="o", label=m)
    ax1.axhline(TARGET_FPR * 100, ls="--", lw=1, color="grey", label=f"target ({TARGET_FPR:.0%})")
    ax1.set_ylabel("false positive rate (%)")
    ax1.set_title("Humans wrongly flagged")
    ax2.axhline(0.5, ls="--", lw=1, color="grey", label="random guessing")
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.4, 1.02)
    ax2.set_title("Can it still tell them apart?")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(LENGTHS)
        ax.set_xticklabels(LENGTHS)
        ax.invert_xaxis()
        ax.set_xlabel("target length (words)")
        ax.legend(fontsize=8)
    fig.suptitle(f"{det.name}: does the truncation method change the result?")
    fig.tight_layout()
    path = FIGURES / f"truncation_check_{det.name}.png"
    fig.savefig(path, dpi=150)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
