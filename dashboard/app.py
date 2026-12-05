"""Streamlit dashboard: thin layer over src.drift and src.request_log."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.config import load_config
from src.drift import NotEnoughDataError, generate_report

cfg = load_config()

st.set_page_config(page_title="MLOps dashboard", layout="wide")
st.title("MLOps dashboard")

st.header("Data drift")
if st.button("Report generálása"):
    try:
        summary = generate_report(cfg)
    except NotEnoughDataError as exc:
        st.warning(f"Nincs elég logolt adat a drift számításhoz: {exc}")
    else:
        st.metric("Driftelt oszlopok", f"{summary['drifted_columns']} ({summary['share']:.0%})")
        components.html(Path(cfg.drift_report).read_text(encoding="utf-8"), height=1200, scrolling=True)
