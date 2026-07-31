"""Project background, data provenance and limitations."""

from __future__ import annotations

import streamlit as st

from ui import get_metrics

st.title("About this project")

metrics = get_metrics()
dataset = metrics.get("dataset", {})

st.markdown(
    "This app estimates the probability that a patient has heart disease from eleven "
    "measurements taken during a standard cardiac workup. It is a portfolio project "
    "built end to end: data acquisition, cleaning, model selection, evaluation and "
    "this interface."
)

with st.container(border=True):
    st.subheader("Dataset")
    st.markdown(
        f"**{dataset.get('source', 'fedesoriano/heart-failure-prediction')}** — "
        f"{dataset.get('description', '')}"
    )
    with st.container(horizontal=True):
        st.metric("Patients", f"{dataset.get('rows', 0):,}", border=True)
        st.metric("Features", dataset.get("features", 0), border=True)
        st.metric("Positive rate", f"{dataset.get('positive_rate', 0):.1%}", border=True)
    st.link_button(
        "View dataset on Kaggle",
        "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction",
        icon=":material/open_in_new:",
    )

with st.container(border=True):
    st.subheader("How it was built")
    st.markdown(
        """
        1. **Acquisition** — downloaded from Kaggle's public endpoint and verified
           against an expected shape of 918 x 12 before anything else runs.
        2. **Cleaning** — 172 patients (18.7%) record a cholesterol of 0 and one records
           a resting blood pressure of 0. Neither is survivable; both encode
           "not measured". They are recoded to missing and imputed *inside* the
           pipeline, so imputation statistics are learned per training fold and
           never leak across a split.
        3. **Selection** — seven candidates compared under RepeatedStratifiedKFold
           (5 folds x 3 repeats). At this sample size a single split reorders the
           leaderboard between seeds, so the mean and spread decide the winner.
        4. **Evaluation** — a stratified 20% test split, scored exactly once.
        5. **Explainability** — SHAP for individual predictions, permutation
           importance for the model overall.
        """
    )

with st.container(border=True):
    st.subheader("Limitations")
    st.markdown(
        """
        - **918 patients** is small. The confidence interval around every metric on
          the performance page is wider than the headline number suggests.
        - The five source cohorts were collected in the **late 1980s** across Europe
          and the United States. Populations, diagnostic criteria and treatment
          have all moved on since.
        - The label means "heart disease present at angiography", not "will have a
          cardiac event". This is a **diagnostic** aid, not a prognostic one.
        - Cholesterol is imputed for nearly a fifth of patients. Predictions for
          patients missing that measurement rest on a median substitution.
        - Nothing here is validated for clinical use. It is a demonstration of
          method, not a medical device.
        """
    )

with st.container(border=True):
    st.subheader("Reproduce it")
    st.code(
        "pip install -r requirements.txt\n"
        "python src/download_data.py\n"
        "python src/train.py\n"
        "python src/evaluate.py\n"
        "pytest tests/ -q\n"
        "streamlit run app.py",
        language="bash",
    )
    st.caption(
        "`evaluate.py` reloads the saved model from disk and re-scores the held-out "
        "split, confirming the artefact reproduces the reported numbers."
    )
