"""Streamlit dashboard: thin layer over src.drift and src.request_log."""
import streamlit as st

from src.config import load_config

cfg = load_config()

st.set_page_config(page_title="MLOps dashboard", layout="wide")
st.title("MLOps dashboard")
