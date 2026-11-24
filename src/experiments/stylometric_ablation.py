"""Daniel, Issue 5. Do the new stylometric features help, and at which lengths?

    python -m src.experiments.stylometric_ablation

Writes two tables:

  results/stylometric_drift.csv     how far each feature moves as the SAME human
                                    text is cut shorter (train split only)
  results/stylometric_ablation.csv  AUROC, FPR and TPR per feature set per length

Same rules as the main experiment, so the numbers are comparable:
  - fit on the train split at full length (400 words) only
  - threshold picked once on calib humans at 400 words, then frozen
  - everything reported on the test split
The feature sets were fixed before this was run and are not tuned on test.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analyze import TARGET_FPR, pick_threshold
from src.contract import LABEL_HUMAN, LENGTHS
from src.detectors.stylometric import BASELINE_FEATURES, FEATURE_NAMES, features, make_model
from src.paths import RESULTS
from src.split import load_corpus_with_split

SEED = 42
N_BOOT = 300

FEATURE_SETS = {
    "baseline (6)": BASELINE_FEATURES,
    "+ mattr": BASELINE_FEATURES + ["mattr"],
    "+ function_word_rate": BASELINE_FEATURES + ["function_word_rate"],
    "+ contraction_rate": BASELINE_FEATURES + ["contraction_rate"],
    "all (9)": FEATURE_NAMES,
    "all, ttr dropped (8)": [f for f in FEATURE_NAMES if f != "ttr"],
}


def drift_table(F: pd.DataFrame) -> pd.DataFrame:
    """Shift of the human mean from 400 words, in units of the 400-word std.

    Also the human-vs-machine gap at 400 words in the same units, so you can
    see a feature's signal next to how much length alone moves it.
    """
    tr = F[F.split == "train"]
    full = tr[tr.length == max(LENGTHS)]
    sd = full[FEATURE_NAMES].std().replace(0, np.nan)
    gap = (full[full.label != LABEL_HUMAN][FEATURE_NAMES].mean()
           - full[full.label == LABEL_HUMAN][FEATURE_NAMES].mean()) / sd
    hum = tr[tr.label == LABEL_HUMAN].groupby("length")[FEATURE_NAMES].mean()
    rows = []
    for f in FEATURE_NAMES:
        row = {"feature": f, "gap_at_400": gap[f]}
        for L in LENGTHS[1:]:
            row[f"drift_{L}"] = (hum.loc[L, f] - hum.loc[max(LENGTHS), f]) / sd[f]
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(f"drift_{min(LENGTHS)}", key=abs, ascending=False)


def boot_auroc_ci(y: np.ndarray, s: np.ndarray, rng: np.random.Generator):
    vals = []
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    df = load_corpus_with_split()
    print(f"computing {len(FEATURE_NAMES)} features for {len(df)} rows ...")
    X = np.array([features(t) for t in df.text])
    if not np.isfinite(X).all():
        raise SystemExit("non-finite feature values, fix features() first")
    F = pd.DataFrame(X, columns=FEATURE_NAMES)
    for c in ("length", "label", "split"):
        F[c] = df[c].values

    drift = drift_table(F)
    drift.to_csv(RESULTS / "stylometric_drift.csv", index=False)
    print("\nfeature drift with length (std units, train humans):")
    print(drift.round(2).to_string(index=False))

    full = max(LENGTHS)
    train = F[(F.split == "train") & (F.length == full)]
    calib_h = F[(F.split == "calib") & (F.length == full) & (F.label == LABEL_HUMAN)]
    test = F[F.split == "test"]

    rows = []
    for set_name, cols in FEATURE_SETS.items():
        model = make_model(SEED)
        model.fit(train[cols].values, train.label.values)
        thr = pick_threshold(model.predict_proba(calib_h[cols].values)[:, 1])
        rng = np.random.default_rng(SEED)
        for L in LENGTHS:
            g = test[test.length == L]
            s = model.predict_proba(g[cols].values)[:, 1]
            y = g.label.values
            lo, hi = boot_auroc_ci(y, s, rng)
            rows.append({
                "feature_set": set_name,
                "length": L,
                "threshold": thr,
                "auroc": roc_auc_score(y, s),
                "auroc_lo": lo,
                "auroc_hi": hi,
                "fpr": float((s[y == LABEL_HUMAN] > thr).mean()),
                "tpr": float((s[y != LABEL_HUMAN] > thr).mean()),
            })
        print(f"  done: {set_name}")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "stylometric_ablation.csv", index=False)
    print(f"\nthreshold frozen at {full} words, target FPR {TARGET_FPR:.0%}, test split")
    for metric in ("auroc", "fpr", "tpr"):
        print(f"\n{metric}:")
        print(res.pivot(index="feature_set", columns="length", values=metric)
              .reindex(list(FEATURE_SETS))[LENGTHS].round(3).to_string())


if __name__ == "__main__":
    main()
