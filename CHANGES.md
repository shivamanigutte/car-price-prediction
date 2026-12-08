# What was fixed in the original notebook

| # | Problem in `notebooks/00_original_keras_notebook.ipynb` | Effect | Fix |
|---|---|---|---|
| 1 | `X = tensor_data[:, 3:-1]` silently dropped `on road old` and `on road now` | Largest source of error: R² 0.87 vs 0.995 | Use all 10 features |
| 2 | Validation set `X[100:900]` overlaps training set `X[:800]` (800 rows each) | Validation loss was not an honest signal; early stopping and LR schedule were guided by training data | Proper train / validation / test split |
| 3 | Target in raw units (~300k) with `clipvalue=1.0` | Loss stayed flat (~31.9k) and early stopping ended at 11 epochs | Standardise the target |
| 4 | `ReduceLROnPlateau(pateince=5)` typo | Argument was never applied | `patience` |
| 5 | No random seeds; `tf.random.shuffle` | Different results each run | Fixed seeds |
| 6 | `tf.constant(df)` / manual tensor slicing | Fragile and hard to read | pandas + scikit-learn split |
| 7 | Evaluated one model only, one split | No baseline to judge a neural net against | Linear / Ridge / RF / GBM compared by 5-fold CV |
