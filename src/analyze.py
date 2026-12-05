"""Raul. Thresholds, false positive curves, AUROC, plots.

    python -m src.analyze

THE RULE THAT MAKES THIS EXPERIMENT VALID:
the threshold is chosen ONCE, on the CALIB split, at FULL LENGTH, and then
frozen. It is never re-chosen per length. If you re-tune at each length you
tune the effect away and the curve comes out flat by construction.

The calib split is text the detector was never fitted on. See src/split.py.
A threshold picked on a detector's own training data comes out far too low
and the false positive rate is meaningless.

Outputs:
    results/fpr_by_length.csv         one row per detector x length
    results/summary_by_detector.csv   safe / usable minimum length, AUROC < 0.7 length
    results/figures/fpr_by_length.png two panels: FPR and AUROC by length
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
AUROC_FLOOR = 0.7     # below this we say the detector can no longer tell them apart


def pick_threshold(human_scores: np.ndarray, target_fpr: float = TARGET_FPR) -> float:
    """Smallest cutoff whose false positive rate on calibration humans <= target."""
    return float(np.quantile(human_scores, 1.0 - target_fpr))


def safe_min_length(g: pd.DataFrame, target_fpr: float = TARGET_FPR):
    """Shortest length where the false positive rate is still acceptable.

    Walks down from full length and stops at the first length whose FPR is
    above the target, so a lucky dip further down does not count as safe.
    Returns None if even full length fails.
    """
    safe = None
    for _, r in g.sort_values("length", ascending=False).iterrows():
        if r.fpr > target_fpr:
            break
        safe = int(r.length)
    return safe


def usable_min_length(g: pd.DataFrame, target_fpr: float = TARGET_FPR,
                      floor: float = AUROC_FLOOR):
    """Shortest length where the detector is still both safe AND working:
    FPR <= target and AUROC >= floor.

    safe_min_length alone can be misleading: a detector that stops flagging
    anything on short text gets FPR 0% (and TPR 0%) and looks "safe". Requiring
    AUROC >= floor rules that out. Walks down from full length and stops at the
    first length that fails either condition. Returns None if full length fails.
    """
    usable = None
    for _, r in g.sort_values("length", ascending=False).iterrows():
        if r.fpr > target_fpr or not (r.auroc >= floor):
            break
        usable = int(r.length)
    return usable


def auroc_drop_length(g: pd.DataFrame, floor: float = AUROC_FLOOR):
    """Length where AUROC first drops below the floor, walking down from full
    length. Returns None if it never drops below."""
    below = g[g.auroc < floor]
    return int(below.length.max()) if len(below) else None


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in res.groupby("detector"):
        rows.append({
            "detector": name,
            "threshold": round(float(g.threshold.iloc[0]), 4),
            "auroc_at_full_length": round(float(g.loc[g.length.idxmax(), "auroc"]), 3),
            "safe_min_length": safe_min_length(g),
            "usable_min_length": usable_min_length(g),
            "auroc_below_0.7_at": auroc_drop_length(g),
        })
    return pd.DataFrame(rows, dtype=object)


def readme_table(summary: pd.DataFrame, res: pd.DataFrame) -> str:
    """The README results table, in the same columns the README uses."""
    fpr = res.pivot(index="detector", columns="length", values="fpr")
    pct = lambda d, L: f"{fpr.loc[d, L]:.1%}" if L in fpr.columns and pd.notna(fpr.loc[d, L]) else "n/a"
    words = lambda v, missing: missing if v is None or pd.isna(v) else f"{int(v)} words"
    lines = [
        "| Detector | FPR at 400w | FPR at 100w | FPR at 25w "
        f"| Safe minimum (FPR <= {TARGET_FPR:.0%}) "
        f"| Usable minimum (FPR <= {TARGET_FPR:.0%} and AUROC >= {AUROC_FLOOR}) "
        f"| AUROC < {AUROC_FLOOR} at |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        d = r.detector
        lines.append(
            f"| {d} | {pct(d, 400)} | {pct(d, 100)} | {pct(d, 25)} "
            f"| {words(r.safe_min_length, 'none')} "
            f"| {words(r.usable_min_length, 'none')} "
            f"| {words(r['auroc_below_0.7_at'], 'never')} |"
        )
    return "\n".join(lines)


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

    if not rows:
        raise SystemExit(
            "every detector was skipped. The score files probably do not match "
            "data/processed/corpus.csv. Rebuild it with: python -m src.build_dataset --source m4"
        )

    res = pd.DataFrame(rows).sort_values(["detector", "length"], ascending=[True, False])
    out = RESULTS / "fpr_by_length.csv"
    res.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print(res.to_string(index=False))

    summary = summarize(res)
    sout = RESULTS / "summary_by_detector.csv"
    summary.to_csv(sout, index=False)
    print(f"\nwrote {sout}")
    print("\nREADME results table (paste this in):\n")
    print(readme_table(summary, res))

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

    ax2.axhline(AUROC_FLOOR, ls=":", lw=1, color="firebrick",
                label=f"usable cutoff ({AUROC_FLOOR})")
    ax2.axhline(0.5, ls="--", lw=1, color="grey", label="random guessing")
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.4, 1.02)
    ax2.set_title("Can it still tell them apart?")

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(LENGTHS)
        ax.set_xticklabels(LENGTHS)
        ax.minorticks_off()
        ax.invert_xaxis()
        ax.set_xlabel("text length (words)")
        ax.legend(fontsize=8)

    fig.tight_layout()
    path = FIGURES / "fpr_by_length.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    analyze()
