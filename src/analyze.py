"""Raul. Thresholds, false positive curves, AUROC, plots.

    python -m src.analyze

THE RULE THAT MAKES THIS EXPERIMENT VALID:
the threshold is chosen ONCE, on the CALIB split, at FULL LENGTH, and then
frozen. It is never re-chosen per length. If you re-tune at each length you
tune the effect away and the curve comes out flat by construction.

The calib split is text the detector was never fitted on. See src/split.py.
A threshold picked on a detector's own training data comes out far too low
and the false positive rate is meaningless.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.contract import LABEL_HUMAN, LENGTHS
from src.paths import FIGURES, RESULTS, SCORES
from src.split import load_corpus_with_split

TARGET_FPR = 0.05     # the operating point we calibrate to at full length


def pick_threshold(human_scores: np.ndarray, target_fpr: float = TARGET_FPR) -> float:
    """Smallest cutoff whose false positive rate on calibration humans <= target."""
    return float(np.quantile(human_scores, 1.0 - target_fpr))


def analyze():
    corpus = load_corpus_with_split()
    files = sorted(SCORES.glob("*.csv"))
    if not files:
        raise SystemExit("no score files in results/scores/. Run src.run_detector first.")

    rows = []
    for f in files:
        sc = pd.read_csv(f)
        df = sc.merge(corpus[["text_id", "length", "label", "split"]],
                      on=["text_id", "length"], how="left")
        name = df.detector.iloc[0]
        full = max(LENGTHS)

        calib_human = df[(df.split == "calib") & (df.label == LABEL_HUMAN) & (df.length == full)]
        if calib_human.empty:
            print(f"skipping {name}: no full-length calib humans")
            continue
        thr = pick_threshold(calib_human.score.values)
        print(f"{name}: threshold {thr:.4f} (frozen at {full} words)")

        test = df[df.split == "test"]
        for L in sorted(test.length.unique()):
            at_L = test[test.length == L]
            hum = at_L[at_L.label == LABEL_HUMAN]
            mac = at_L[at_L.label != LABEL_HUMAN]
            if hum.empty:
                continue
            # AUROC is threshold free. It answers a different question:
            # can the detector still TELL human and machine apart at all,
            # whatever cutoff you pick? 0.5 means it is guessing.
            if len(mac):
                auroc = float(roc_auc_score(at_L.label.values, at_L.score.values))
                tpr = float((mac.score > thr).mean())
            else:
                auroc = np.nan
                tpr = np.nan

            rows.append({
                "detector": name,
                "length": int(L),
                "threshold": thr,
                "n_human": len(hum),
                "fpr": float((hum.score > thr).mean()),
                "tpr": tpr,
                "auroc": auroc,
            })

    res = pd.DataFrame(rows).sort_values(["detector", "length"], ascending=[True, False])
    out = RESULTS / "fpr_by_length.csv"
    res.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print(res.to_string(index=False))

    # Two panels, because a detector can fail in two opposite ways and one
    # panel only shows one of them. Left: does it wrongly flag humans?
    # Right: can it still tell the two apart at all?
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for name, g in res.groupby("detector"):
        g = g.sort_values("length")
        ax1.plot(g.length, g.fpr * 100, marker="o", label=name)
        ax2.plot(g.length, g.auroc, marker="o", label=name)

    ax1.axhline(TARGET_FPR * 100, ls="--", lw=1, color="grey",
                label=f"calibrated target ({TARGET_FPR:.0%})")
    ax1.set_ylabel("false positive rate (%)")
    ax1.set_title("Humans wrongly flagged as AI")

    ax2.axhline(0.5, ls="--", lw=1, color="grey", label="random guessing")
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.4, 1.02)
    ax2.set_title("Can it still tell them apart?")

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(LENGTHS)
        ax.set_xticklabels(LENGTHS)
        ax.invert_xaxis()
        ax.set_xlabel("text length (words)")
        ax.legend(fontsize=8)

    fig.tight_layout()
    path = FIGURES / "fpr_by_length.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    analyze()
