"""EDA and results figures.   python -m src.visualize   (run after python -m src.train)"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

from .comps import similar
from .config import ALL_FEATURES, FIGS, REPORTS, TARGET
from .data import load
from .explain import explain

sns.set_theme(style="whitegrid", context="notebook")
FIGS.mkdir(parents=True, exist_ok=True)
df = load()
m = json.loads((REPORTS / "metrics.json").read_text())
res = pd.read_csv(REPORTS / "cv_results.csv")
tp = pd.read_csv(REPORTS / "test_predictions.csv")
imp = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0)["r2_drop"]
y_te, pred = tp.y_true, tp.y_pred
ORIG_NOTEBOOK = {"r2": 0.873, "mae": 34558}  # printed in the original notebook's last cell
best_fs = m["feature_set"]


def save(name):
    plt.tight_layout(); plt.savefig(FIGS / name, dpi=150); plt.close()


# 01 target distribution
fig, ax = plt.subplots(figsize=(6.5, 4))
sns.histplot(df[TARGET], bins=30, kde=True, ax=ax)
ax.set(xlabel="Current price", title="Target distribution")
save("01_price_distribution.png")

# 02 correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(df.drop(columns="v.id").corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlation matrix")
save("02_correlation_heatmap.png")

# 03 km vs price coloured by condition
fig, ax = plt.subplots(figsize=(7, 4.5))
sc = ax.scatter(df["km"], df[TARGET], c=df["condition"], cmap="viridis", s=14, alpha=0.8)
plt.colorbar(sc, label="condition (1-10)")
ax.set(xlabel="km driven", ylabel="Current price", title="Price falls with km; condition shifts the band")
save("03_km_vs_price.png")

# 04 before vs after
labels = ["Original notebook\n(Keras, 8 features)", f"This repo\n({m['model']}, engineered)"]
r2, mae = [ORIG_NOTEBOOK["r2"], m["test_r2"]], [ORIG_NOTEBOOK["mae"], m["test_mae"]]
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
for ax, vals, title, fmt in [(axs[0], r2, "Test R² (higher is better)", "{:.4f}"),
                             (axs[1], mae, "Test MAE (lower is better)", "{:,.0f}")]:
    bars = ax.bar(labels, vals, color=["tab:gray", "tab:blue"])
    ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=3)
    ax.set_title(title); ax.margins(y=0.15)
save("04_before_vs_after.png")

# 05 model comparison on the winning feature set (sorted by CV MAE)
d = res[res.features == best_fs].sort_values("cv_mae", ascending=False)
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(d["model"], d["cv_mae"], color="tab:blue")
ax.bar_label(bars, labels=[f"{a:,.0f}  | R² {b:.4f}" for a, b in zip(d["cv_mae"], d["cv_r2"])], padding=3)
ax.set(xlabel="5-fold CV MAE (lower is better)", title=f"Model comparison ({best_fs})"); ax.margins(x=0.35)
save("05_model_comparison.png")

# 06 feature set effect
piv = res.pivot(index="model", columns="features", values="cv_mae")[["original 8", "all 10", "10 + engineered"]]
piv = piv.sort_values("10 + engineered")
ax = piv.plot.bar(figsize=(9, 4.5), rot=20, color=["tab:gray", "tab:cyan", "tab:blue"])
ax.set(ylabel="5-fold CV MAE", xlabel="", title="Feature sets: restoring on-road prices, then engineering")
save("06_feature_set_effect.png")

# 07 why condition_sq: residual of the plain linear model by condition level
lin = LinearRegression().fit(df[ALL_FEATURES], df[TARGET])
r = df[TARGET] - lin.predict(df[ALL_FEATURES])
g = r.groupby(df["condition"]).agg(["mean", "std", "count"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(g.index, g["mean"], yerr=g["std"] / np.sqrt(g["count"]) * 1.96, fmt="o-", capsize=3)
ax.axhline(0, color="k", lw=1)
ax.set(xlabel="condition", ylabel="Mean residual of linear model",
       title="Residual pattern revealed a curve in condition")
save("07_condition_nonlinearity.png")

# 08 predicted vs actual
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y_te, pred, s=18, alpha=0.7)
lim = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
ax.plot(lim, lim, "k--", lw=1)
ax.set(xlabel="Actual price", ylabel="Predicted price", title=f"Held-out test: R² = {m['test_r2']:.4f}")
save("08_pred_vs_actual.png")

# 09 residuals
resid = y_te - pred
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].hist(resid, bins=25, edgecolor="k"); axs[0].set_title("Residual distribution")
axs[1].scatter(pred, resid, s=18, alpha=0.7); axs[1].axhline(0, color="k", lw=1)
axs[1].set(xlabel="Predicted price", ylabel="Residual", title="Residuals vs prediction")
save("09_residuals.png")

# 10 permutation importance
top = imp.head(8)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh(top.index, top.values)
ax.set(xlabel="Drop in R² when shuffled", title="Permutation importance (test set)")
save("10_feature_importance.png")

# 11 error by price band
band = pd.qcut(y_te, 4, labels=["lowest 25%", "25-50%", "50-75%", "top 25%"])
err = pd.Series(np.abs(resid).values).groupby(band.values, observed=True).mean()
fig, ax = plt.subplots(figsize=(6.5, 4))
bars = ax.bar(err.index.astype(str), err.values, color="tab:blue")
ax.bar_label(bars, labels=[f"{v:,.0f}" for v in err.values], padding=3)
ax.set(xlabel="Actual price band", ylabel="Mean absolute error", title="Error by price band"); ax.margins(y=0.15)
save("11_error_by_price_band.png")

# 12 / 13 example explanation and comps for one example car
car = df[ALL_FEATURES].median().to_dict()
car.update({"km": 60000, "condition": 8, "years": 2})
price, avg, eff = explain(car)
fig, ax = plt.subplots(figsize=(7, 4.2))
e = eff.head(6)[::-1]
ax.barh(e.index, e.values, color=["tab:green" if v > 0 else "tab:red" for v in e.values])
ax.axvline(0, color="k", lw=1)
ax.set(xlabel="Effect on price vs an average car",
       title=f"Example car: estimate {price:,.0f} (average car {avg:,.0f})")
save("12_example_explanation.png")

comps, summ = similar(car, 8)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(df["km"], df[TARGET], s=8, c="lightgrey", label="all cars")
ax.scatter(comps["km"], comps[TARGET], s=50, c="tab:orange", label="8 nearest comps")
ax.scatter([car["km"]], [price], marker="*", s=250, c="tab:blue", label="model estimate")
ax.set(xlabel="km driven", ylabel="Price", title="Estimate vs comparable cars"); ax.legend()
save("13_example_comps.png")

# 00 dashboard
fig = plt.figure(figsize=(12, 7))
gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[0, 0]); ax.scatter(df["km"], df[TARGET], s=6, alpha=.6); ax.set_title("km vs price")
ax = fig.add_subplot(gs[0, 1]); ax.scatter(y_te, pred, s=10); ax.plot(lim, lim, "k--", lw=1)
ax.set_title(f"Predicted vs actual (R²={m['test_r2']:.4f})"); ax.tick_params(axis="x", labelsize=8)
ax = fig.add_subplot(gs[0, 2]); ax.hist(resid, bins=20, edgecolor="k"); ax.set_title("Residuals")
ax = fig.add_subplot(gs[1, 0]); t = imp.head(5)[::-1]; ax.barh(t.index, t.values); ax.set_title("Top drivers")
ax = fig.add_subplot(gs[1, 1]); b = ax.bar(["Original", "Final"], mae, color=["tab:gray", "tab:blue"])
ax.bar_label(b, labels=[f"{v:,.0f}" for v in mae], padding=3); ax.set_title("Test MAE: before vs after"); ax.margins(y=.15)
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
ax.text(0, .9, f"Final model: {m['model']}\nFeatures: {m['feature_set']}\nTest R²: {m['test_r2']:.4f}\n"
        f"Test MAE: {m['test_mae']:,.0f}\nTest RMSE: {m['test_rmse']:,.0f}\n"
        f"90% interval coverage: {m['interval_coverage_on_test']:.0%}", va="top", fontsize=12)
fig.suptitle("Used-car price prediction: summary", fontsize=14)
save("00_summary_dashboard.png")

print(sorted(p.name for p in FIGS.glob("*.png")))
print(g.round(0).to_string())
print(eff.round(0).to_dict()); print(summ)
print("resid skew", round(float(resid.skew()), 2), "std", round(float(resid.std())))
