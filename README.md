[![CI](https://github.com)](https://github.com)

[![Streamlit App](https://shields.io)](https://streamlit.app)
![Python](https://shields.io)
![Model](https://shields.io²%200.9995-brightgreen)
![License](https://shields.io)

**Live Web App:** [shiva-car-price.streamlit.app](https://streamlit.app)

---
---
---

# Used-Car Price Prediction

Predict a used car's current price from 10 vehicle attributes (1,000 vehicles).
It started as a Keras notebook. This repo fixes that notebook, benchmarks classical and boosted models against it, engineers new features, and adds an explainable web app, comparable-car lookup and a data-refresh hook.

![Summary](reports/figures/00_summary_dashboard.png)

## Headline result

| | Test R² | Test MAE |
|---|---|---|
| Original notebook (Keras, 8 features) | 0.873 | 34,558 |
| **This repo (Ridge, 10 features + engineered)** | **0.9995** | **2,549** |

MAE fell about 14x. Typical error is now roughly 1% of a car's price, with a 90% prediction range of about -4,221 to +5,039 around the estimate (it covered 91% of test cars).

How the test is run: 200 rows are held out once with a fixed seed. Every model and feature set is compared by 5-fold CV on the other 800 rows, and the winner is chosen by CV MAE only. The original notebook's number comes from its own, different split, so it is indicative rather than exact.

![Before vs after](reports/figures/04_before_vs_after.png)

## Understanding the data

![Price distribution](reports/figures/01_price_distribution.png)
![Correlation heatmap](reports/figures/02_correlation_heatmap.png)
![km vs price](reports/figures/03_km_vs_price.png)

`km` is by far the strongest single driver (correlation about -0.94 with price). The two on-road prices matter next. `rating`, `economy`, `top speed`, `hp` and `torque` carry almost no signal.

## Model comparison (all models, 10 + engineered features)

<!-- models:start -->
| Model | CV MAE | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Linear | 2,605 | 0.9995 | 2,549 | 2,917 |
| Ridge | 2,605 | 0.9995 | 2,549 | 2,918 |
| Lasso | 2,632 | 0.9994 | 2,613 | 3,218 |
| HistGradBoost | 8,526 | 0.9947 | 7,286 | 9,443 |
| XGBoost | 7,577 | 0.9945 | 7,724 | 9,654 |
| GradientBoosting | 8,680 | 0.9934 | 8,351 | 10,556 |
| RandomForest | 14,638 | 0.9787 | 14,807 | 18,913 |
<!-- models:end -->

![Model comparison](reports/figures/05_model_comparison.png)

<!-- modellist:start -->
Models: GradientBoosting, HistGradBoost, Lasso, Linear, RandomForest, Ridge, XGBoost.
<!-- modellist:end -->

## Where the improvement came from

<!-- featuresets:start -->
| Feature set (Ridge) | Test R² | Test MAE | Test RMSE |
|---|---|---|---|
| original 8 | 0.8951 | 34,887 | 41,989 |
| all 10 | 0.9952 | 7,570 | 9,002 |
| 10 + engineered | 0.9995 | 2,549 | 2,918 |
<!-- featuresets:end -->

![Feature sets](reports/figures/06_feature_set_effect.png)

1. **Restoring `on road old` and `on road now`** (dropped by the original notebook): MAE 34,900 to 7,570.
2. **Adding `condition_sq`**: MAE 7,570 to 2,549. A residual check of the plain linear model showed a clear U-shape in condition: cars at both ends of the 1 to 10 scale are worth more than a straight line predicts, by up to about 18,000 at condition 10.
3. `km_per_year` and `years_sq` helped only marginally. `years` is already the car's age.

![Condition curve](reports/figures/07_condition_nonlinearity.png)

## Diagnostics

![Predicted vs actual](reports/figures/08_pred_vs_actual.png)
![Residuals](reports/figures/09_residuals.png)
![Permutation importance](reports/figures/10_feature_importance.png)
![Error by price band](reports/figures/11_error_by_price_band.png)

Residuals are within about ±6,000, have no visible trend against the prediction, and the error is similar across price bands.

## App features

`streamlit run app/streamlit_app.py` gives:

- **Instant estimate** from sliders for all 10 inputs.
- **Price range:** a 90% band built from out-of-fold residuals.
- **Explanation:** which inputs pushed the estimate up or down compared with an average car (`src/explain.py`).
- **Comparable cars:** the 5 nearest cars in the data by km, age, condition and on-road price, with their median and range (`src/comps.py`).

![Example explanation](reports/figures/12_example_explanation.png)
![Example comps](reports/figures/13_example_comps.png)

The explanation and comps logic is tested; the Streamlit page itself has not been run in the environment where this repo was built.

## Fresh market data

`python -m src.refresh new_listings.csv` validates a new file (same columns as `data/train.csv`), runs a drift report per column (KS test and mean shift) and, with `--retrain`, merges the data and retrains. `data/sample_new_listings_SIMULATED.csv` is a made-up file (resampled rows with km +12% and prices -10%) used only to exercise this code; retraining on it lowers accuracy because the edited prices no longer match the other columns.

This is the entry point for real exported or scraped listings. The repo does not scrape any website.

## Conclusion

- The largest error came from a data-handling mistake, not from the model: the original notebook discarded the two most informative columns after `km`.
- The second came from a missed non-linearity. Residual analysis found it, and one squared term did more than any change of algorithm.
- With the right features a regularised linear model is best here, ahead of XGBoost, Histogram Gradient Boosting, Gradient Boosting and Random Forest. The price looks smooth and close to additive, and 800 training rows favour a simple model. Tree models were 3x to 6x worse in MAE.
- Remaining error looks like noise rather than missed structure, but that is a judgement from the plots, not a proof.

## Limitations

- The data looks synthetic (very clean, near-linear), so these scores are unlikely to hold on real listings. Treat the pipeline as the reusable part, not the numbers.
- The suggested features make, model, fuel type, transmission, owner count, brand tier and manufacturing year do not exist in this dataset, so they could not be built or tested. `years` already serves as car age.
- 1,000 rows is small, and the prediction interval is empirical and rough.
- `src/train_keras.py` (fixed neural-network baseline) and the Streamlit page were written but not run here.

## Next steps

Collect real listings with make, model, fuel, transmission and owner count; benchmark LightGBM on that richer data; add a scheduled refresh with drift alerts; add conformal prediction intervals.

## Usage

```bash
pip install -r requirements.txt
python -m src.train        # benchmark, save best model and metrics
python -m src.visualize    # regenerate all figures
python -m src.make_tables  # refresh README result tables
python -m src.predict --km 90000 --condition 7 --years 4
streamlit run app/streamlit_app.py
python -m src.refresh data/sample_new_listings_SIMULATED.csv
python -m src.train_keras  # needs TensorFlow
pytest
```

## Structure

```
data/                 train.csv, simulated new-listings demo
src/                  config, features, data, train, predict, explain, comps, refresh, visualize, train_keras
app/streamlit_app.py  web app
tests/                data, features, model quality, explain, comps
reports/              cv_results.csv, metrics.json, drift/importance tables, figures/
notebooks/            original notebook, kept for reference
CHANGES.md            bugs found in the original notebook
```

## Author

Shivamani Ravishanker Gutte, [GitHub](https://github.com/shivamanigutte)

---

## Project Structure
```text
car-price-prediction/
├── app/            # Streamlit web application (streamlit_app.py)
├── data/           # Raw and processed vehicle datasets
├── models/         # Saved Ridge regression pipeline & artifacts
├── notebooks/      # Exploratory analysis & original Keras baseline
├── reports/        # Benchmark visualizations & summary charts
├── src/            # Feature engineering, training & evaluation scripts
├── tests/          # Unit tests for pipeline & predictions
└── requirements.txt
```

## Quick Start
```bash
# 1. Clone the repository
git clone https://github.com/shivamanigutte/car-price-prediction.git
cd car-price-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app locally
streamlit run app/streamlit_app.py
```
