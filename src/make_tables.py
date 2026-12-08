"""Rewrite the results tables in README.md from reports/cv_results.csv.
Run after `python -m src.train` so any extra model (e.g. XGBoost) shows up.

    python -m src.make_tables
"""
import re

import pandas as pd

from .config import REPORTS, ROOT

res = pd.read_csv(REPORTS / "cv_results.csv")


def models_table():
    e = res[res.features == "10 + engineered"].sort_values("test_mae")
    rows = [f"| {x.model} | {x.cv_mae:,.0f} | {x.test_r2:.4f} | {x.test_mae:,.0f} | {x.test_rmse:,.0f} |"
            for x in e.itertuples()]
    return "| Model | CV MAE | Test R² | Test MAE | Test RMSE |\n|---|---|---|---|---|\n" + "\n".join(rows)


def featuresets_table():
    p = res[res.model == "Ridge"].set_index("features").loc[["original 8", "all 10", "10 + engineered"]]
    rows = [f"| {i} | {x.test_r2:.4f} | {x.test_mae:,.0f} | {x.test_rmse:,.0f} |" for i, x in p.iterrows()]
    return "| Feature set (Ridge) | Test R² | Test MAE | Test RMSE |\n|---|---|---|---|\n" + "\n".join(rows)


def replace(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}:start -->\n).*?(\n<!-- {tag}:end -->)", re.S)
    return pat.sub(lambda m: m.group(1) + body + m.group(2), text)


p = ROOT / "README.md"
t = p.read_text()
t = replace(t, "models", models_table())
t = replace(t, "featuresets", featuresets_table())
t = replace(t, "modellist", "Models: " + ", ".join(sorted(res.model.unique())) + ".")
p.write_text(t)
print("README tables updated; models:", sorted(res.model.unique()))
