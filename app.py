"""Heart disease risk assessment — Streamlit entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(
    page_title="Heart disease risk assessment",
    page_icon=":material/cardiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import MODEL_PATH  # noqa: E402

if not MODEL_PATH.exists():
    st.title("Heart disease risk assessment")
    st.error(
        "No trained model found. Run the two commands below from the project root, "
        "then reload this page.",
        icon=":material/error:",
    )
    st.code("python src/download_data.py\npython src/train.py", language="bash")
    st.stop()

pages = [
    st.Page("app_pages/assess.py", title="Risk assessment",
            icon=":material/monitor_heart:", default=True),
    st.Page("app_pages/batch.py", title="Batch screening", icon=":material/table_chart:"),
    st.Page("app_pages/performance.py", title="Model performance", icon=":material/analytics:"),
    st.Page("app_pages/about.py", title="About", icon=":material/info:"),
]

with st.sidebar:
    st.markdown("### :material/cardiology: Heart disease prediction")
    st.caption("Machine learning risk assessment from 11 routine clinical measurements.")

st.navigation(pages).run()

with st.sidebar:
    st.space("small")
    st.caption(
        "Educational project built on a public research dataset. "
        "Not a medical device and not a substitute for clinical judgement."
    )
