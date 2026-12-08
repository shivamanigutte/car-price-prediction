"""Bring in newer listings: validate, check for drift against the training data, optionally retrain.

    python -m src.refresh path/to/new_listings.csv            # validate + drift report
    python -m src.refresh path/to/new_listings.csv --retrain  # also merge and retrain

New data must have the same columns as data/train.csv. This does not scrape websites; it is the
hook where exported or scraped listings (collected within each site's terms) enter the pipeline.
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd
from scipy.stats import ks_2samp

from .config import ALL_FEATURES, DATA, ID_COL, REPORTS, ROOT, TARGET


def validate(new: pd.DataFrame, old: pd.DataFrame) -> list:
    problems = []
    missing = [c for c in ALL_FEATURES + [TARGET] if c not in new.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if new[ALL_FEATURES + [TARGET]].isna().any().any():
        problems.append("contains missing values")
    if (new["km"] < 0).any() or (new["years"] < 0).any():
        problems.append("negative km or years")
    for c in ALL_FEATURES + [TARGET]:
        lo, hi = old[c].min(), old[c].max()
        pad = 0.25 * (hi - lo)
        share = ((new[c] < lo - pad) | (new[c] > hi + pad)).mean()
        if share > 0.02:
            problems.append(f"{c}: {share:.0%} of rows far outside the training range")
    return problems


def drift_report(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ALL_FEATURES + [TARGET]:
        ks = ks_2samp(old[c], new[c])
        shift = (new[c].mean() - old[c].mean()) / old[c].std()
        rows.append({"column": c, "mean_shift_in_std": round(float(shift), 3),
                     "ks_stat": round(float(ks.statistic), 3), "p_value": float(ks.pvalue),
                     "drift": bool(ks.pvalue < 0.01 and abs(shift) > 0.2)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_csv")
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()

    old = pd.read_csv(DATA)
    new = pd.read_csv(a.new_csv)
    new.columns = [c.strip() for c in new.columns]

    problems = validate(new, old)
    if problems:
        print("Validation failed:\n  - " + "\n  - ".join(problems))
        sys.exit(1)

    rep = drift_report(old, new)
    REPORTS.mkdir(exist_ok=True)
    rep.to_csv(REPORTS / "drift_report.csv", index=False)
    print(rep.to_string(index=False))
    flagged = rep[rep.drift].column.tolist()
    print("\nDrift flagged in:", flagged if flagged else "none")

    if a.retrain:
        cols = [c for c in old.columns if c in new.columns]
        merged = pd.concat([old[cols], new[cols]], ignore_index=True)
        if ID_COL in merged.columns:
            merged[ID_COL] = range(1, len(merged) + 1)
        merged = merged.drop_duplicates(subset=[c for c in cols if c != ID_COL])
        out = ROOT / "data" / "train_updated.csv"
        merged.to_csv(out, index=False)
        print(f"\nMerged {len(old)} + {len(new)} rows -> {len(merged)}; retraining...")
        subprocess.run([sys.executable, "-m", "src.train"], cwd=ROOT, check=True,
                       env={**os.environ, "CAR_DATA": str(out)})


if __name__ == "__main__":
    main()
