"""Which inputs pushed this estimate up or down?

Effect of a feature = prediction for this car minus the prediction when that one feature is
replaced by the dataset average (engineered columns are recomputed). Works for any model.
Effects are not exactly additive for non-linear models, so they are an explanation, not a decomposition.
"""
import pandas as pd

from .config import ALL_FEATURES
from .data import load
from .features import engineer
from .predict import load_bundle


def explain(values: dict):
    b = load_bundle()
    mean_row = load()[ALL_FEATURES].mean().to_dict()

    def f(row):
        X = engineer(pd.DataFrame([{k: row[k] for k in ALL_FEATURES}]))[b["features"]]
        return float(b["model"].predict(X)[0])

    price, avg_price = f(values), f(mean_row)
    effects = {}
    for k in ALL_FEATURES:
        alt = dict(values)
        alt[k] = mean_row[k]
        effects[k] = price - f(alt)
    s = pd.Series(effects)
    return price, avg_price, s.reindex(s.abs().sort_values(ascending=False).index)
