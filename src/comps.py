"""Comparable cars: nearest neighbours in the training data on the features that matter most.
(The dataset has no make/model, so 'similar' means similar specs, not same brand.)"""
import numpy as np

from .config import TARGET
from .data import load

COMP_FEATURES = ["km", "years", "condition", "on road now"]


def similar(values: dict, k: int = 5):
    df = load()
    mu, sd = df[COMP_FEATURES].mean(), df[COMP_FEATURES].std()
    Z = ((df[COMP_FEATURES] - mu) / sd).values
    q = ((np.array([values[c] for c in COMP_FEATURES], dtype=float) - mu.values) / sd.values)
    d = np.linalg.norm(Z - q, axis=1)
    idx = np.argsort(d)[:k]
    comps = df.iloc[idx][COMP_FEATURES + [TARGET]].copy()
    comps["distance"] = d[idx].round(3)
    summary = {"mean": float(comps[TARGET].mean()), "median": float(comps[TARGET].median()),
               "min": float(comps[TARGET].min()), "max": float(comps[TARGET].max())}
    return comps.reset_index(drop=True), summary
