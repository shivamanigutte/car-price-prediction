import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# CAR_DATA lets src.refresh retrain on an updated file without editing code
DATA = Path(os.environ.get("CAR_DATA", ROOT / "data" / "train.csv"))
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

TARGET = "current price"
ID_COL = "v.id"  # row identifier, carries no information

# What the original notebook used (it silently dropped the two on-road prices)
ORIGINAL_FEATURES = ["years", "km", "rating", "condition", "economy", "top speed", "hp", "torque"]
ALL_FEATURES = ["on road old", "on road now"] + ORIGINAL_FEATURES
ENGINEERED = ["km_per_year", "condition_sq", "years_sq"]
ENGINEERED_FEATURES = ALL_FEATURES + ENGINEERED

SEED = 42
TEST_SIZE = 0.2
