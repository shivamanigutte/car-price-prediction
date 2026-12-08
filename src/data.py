import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ALL_FEATURES, DATA, SEED, TARGET, TEST_SIZE
from .features import engineer


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df.columns = [c.strip() for c in df.columns]
    return df


def split(features=ALL_FEATURES):
    """Single held-out test split shared by every script (fixed seed).
    `features` may include engineered column names."""
    df = load()
    X, y = engineer(df), df[TARGET]
    return train_test_split(X[features], y, test_size=TEST_SIZE, random_state=SEED)
