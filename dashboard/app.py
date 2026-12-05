"""Streamlit dashboard: thin layer over src.drift and src.request_log."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.config import load_config
from src.drift import NotEnoughDataError, generate_report
from src.request_log import read_predictions, read_train_requests

cfg = load_config()

st.set_page_config(page_title="MLOps dashboard", layout="wide")
st.title("MLOps dashboard")

predictions = read_predictions(cfg.request_db)
trains = read_train_requests(cfg.request_db)
left, right = st.columns(2)
left.metric("Predikciós kérések", len(predictions))
right.metric("Tanítási kérések", len(trains))
if predictions.empty:
    st.info("Még nincs logolt predikció. Küldj kéréseket a /predict végpontra.")
else:
    st.subheader("Predikciók eloszlása")
    st.bar_chart(predictions["prediction"].astype(str).value_counts())

st.header("Data drift")
if st.button("Report generálása"):
    try:
        with st.spinner("Evidently report készítése..."):
            summary = generate_report(cfg)
    except NotEnoughDataError as exc:
        st.warning(f"Nincs elég logolt adat a drift számításhoz: {exc}")
    else:
        st.metric("Driftelt oszlopok", f"{summary['drifted_columns']} ({summary['share']:.0%})")
        components.html(Path(cfg.drift_report).read_text(encoding="utf-8"), height=1200, scrolling=True)
