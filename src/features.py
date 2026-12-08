import pandas as pd

from .config import ALL_FEATURES


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns to a frame that has the 10 raw features.

    condition_sq  : price is non-linear in condition (found via residual analysis)
    km_per_year   : usage intensity; `years` is already the car's age
    years_sq      : mild curvature in depreciation with age
    """
    X = X[ALL_FEATURES].copy()
    X["km_per_year"] = X["km"] / X["years"].clip(lower=1)
    X["condition_sq"] = X["condition"] ** 2
    X["years_sq"] = X["years"] ** 2
    return X
