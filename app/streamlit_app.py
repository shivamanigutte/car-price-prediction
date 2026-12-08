"""Interactive price estimator.   streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.comps import similar  # noqa: E402
from src.config import ALL_FEATURES  # noqa: E402
from src.data import load  # noqa: E402
from src.explain import explain  # noqa: E402
from src.predict import predict_price  # noqa: E402

st.set_page_config(page_title="Used-car price estimator", layout="centered")
df = load()
st.title("Used-car price estimator")
st.caption("Ridge regression with engineered features, trained on 1,000 vehicles.")

vals, cols = {}, st.columns(2)
for i, name in enumerate(ALL_FEATURES):
    lo, hi, med = int(df[name].min()), int(df[name].max()), int(df[name].median())
    vals[name] = cols[i % 2].slider(name, lo, hi, med)

out = predict_price(vals)
c1, c2 = st.columns(2)
c1.metric("Estimated price", f"{out['price']:,.0f}")
c2.metric("90% range", f"{out['low_90']:,.0f} to {out['high_90']:,.0f}")

st.subheader("What moved the estimate")
_, avg, eff = explain(vals)
st.caption(f"Effect of each input compared with an average car (estimate {avg:,.0f}).")
st.bar_chart(eff.head(6).rename("effect on price"))

st.subheader("Comparable cars in the data")
comps, s = similar(vals, 5)
st.dataframe(comps, hide_index=True)
st.write(f"Comparable cars: median {s['median']:,.0f}, range {s['min']:,.0f} to {s['max']:,.0f}.")
