"""Predict a car's current price.

    python -m src.predict --km 90000 --condition 7 --years 4
"""
import argparse

import joblib
import pandas as pd

from .config import ALL_FEATURES, MODELS
from .features import engineer


def load_bundle():
    return joblib.load(MODELS / "best_model.joblib")


def predict_price(values: dict) -> dict:
    b = load_bundle()
    X = engineer(pd.DataFrame([{k: values[k] for k in ALL_FEATURES}]))[b["features"]]
    p = float(b["model"].predict(X)[0])
    lo, hi = b["interval"]
    return {"price": p, "low_90": p + lo, "high_90": p + hi}


DEFAULTS = {"on road old": 600000, "on road now": 800000, "years": 4, "km": 100000, "rating": 3,
            "condition": 6, "economy": 12, "top speed": 167, "hp": 85, "torque": 103}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, d in DEFAULTS.items():
        ap.add_argument(f"--{k.replace(' ', '_')}", type=float, default=d)
    a = {k.replace("_", " "): v for k, v in vars(ap.parse_args()).items()}
    o = predict_price(a)
    print(f"Estimated price: {o['price']:,.0f}  (90% range {o['low_90']:,.0f} to {o['high_90']:,.0f})")
