"""Benchmark models x feature sets (5-fold CV on the training rows), pick the winner by CV MAE,
then report it on the held-out test set.

    python -m src.train
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (ALL_FEATURES, ENGINEERED_FEATURES, FIGS, MODELS, ORIGINAL_FEATURES,
                     REPORTS, SEED)
from .data import split

try:
    from xgboost import XGBRegressor
except ImportError:  # optional
    XGBRegressor = None


def candidates():
    m = {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "Lasso": make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=100000)),
        "RandomForest": RandomForestRegressor(300, random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=SEED),
        "HistGradBoost": HistGradientBoostingRegressor(random_state=SEED),
    }
    if XGBRegressor is not None:
        m["XGBoost"] = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                    random_state=SEED, n_jobs=-1)
    return m


FEATURE_SETS = {
    "original 8": ORIGINAL_FEATURES,
    "all 10": ALL_FEATURES,
    "10 + engineered": ENGINEERED_FEATURES,
}


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    kf = KFold(5, shuffle=True, random_state=SEED)

    rows = []
    for fs_name, cols in FEATURE_SETS.items():
        X_tr, X_te, y_tr, y_te = split(cols)
        for name, model in candidates().items():
            cv = cross_validate(model, X_tr, y_tr, cv=kf, scoring=(
                "r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"))
            p = model.fit(X_tr, y_tr).predict(X_te)
            rows.append({
                "features": fs_name, "model": name,
                "cv_r2": cv["test_r2"].mean(),
                "cv_mae": -cv["test_neg_mean_absolute_error"].mean(),
                "cv_rmse": -cv["test_neg_root_mean_squared_error"].mean(),
                "test_r2": r2_score(y_te, p),
                "test_mae": mean_absolute_error(y_te, p),
                "test_rmse": root_mean_squared_error(y_te, p),
            })
    results = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    results.to_csv(REPORTS / "cv_results.csv", index=False)
    print(results.round(4).to_string(index=False))

    # selection uses CV only; the test columns are reported, never used to choose
    best = results.iloc[0]
    cols = FEATURE_SETS[best["features"]]
    X_tr, X_te, y_tr, y_te = split(cols)
    model = candidates()[best["model"]].fit(X_tr, y_tr)
    pred = model.predict(X_te)
    test = {
        "model": best["model"], "feature_set": best["features"], "features": cols,
        "test_r2": r2_score(y_te, pred),
        "test_mae": mean_absolute_error(y_te, pred),
        "test_rmse": root_mean_squared_error(y_te, pred),
    }
    oof = cross_val_predict(candidates()[best["model"]], X_tr, y_tr, cv=kf)
    lo, hi = np.quantile(y_tr - oof, [0.05, 0.95])
    test["interval_90_low"], test["interval_90_high"] = float(lo), float(hi)
    test["interval_coverage_on_test"] = float(np.mean((y_te - pred >= lo) & (y_te - pred <= hi)))
    (REPORTS / "metrics.json").write_text(json.dumps(test, indent=2))
    print(json.dumps(test, indent=2))
    joblib.dump({"model": model, "features": cols, "interval": (float(lo), float(hi))},
                MODELS / "best_model.joblib")

    # permutation importance on test set
    pi = permutation_importance(model, X_te, y_te, n_repeats=30, random_state=SEED, scoring="r2")
    imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
    imp.to_csv(REPORTS / "feature_importance.csv", header=["r2_drop"])
    pd.DataFrame({"y_true": y_te.values, "y_pred": pred}).to_csv(REPORTS / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
