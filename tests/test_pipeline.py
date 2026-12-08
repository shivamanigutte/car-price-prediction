import json

import numpy as np
import pandas as pd

from src import config
from src.comps import similar
from src.data import load, split
from src.explain import explain
from src.features import engineer
from src.predict import DEFAULTS, predict_price


def test_data_loads_clean():
    df = load()
    assert len(df) > 900 and df.isna().sum().sum() == 0 and config.TARGET in df.columns


def test_split_has_no_overlap():
    X_tr, X_te, _, _ = split()
    assert set(X_tr.index).isdisjoint(X_te.index)


def test_engineering():
    X = engineer(load())
    assert np.allclose(X["condition_sq"], X["condition"] ** 2)
    assert np.isfinite(X.values).all()


def test_model_quality_and_prediction():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    assert m["test_r2"] > 0.99
    o = predict_price(DEFAULTS)
    assert o["low_90"] < o["price"] < o["high_90"]


def test_monotonic_in_km():
    lo = predict_price({**DEFAULTS, "km": 60000})["price"]
    hi = predict_price({**DEFAULTS, "km": 140000})["price"]
    assert lo > hi


def test_explain_and_comps():
    price, avg, eff = explain(DEFAULTS)
    assert eff.index[0] in config.ALL_FEATURES and np.isfinite(price + avg)
    comps, s = similar(DEFAULTS, 5)
    assert len(comps) == 5 and s["min"] <= s["median"] <= s["max"]
