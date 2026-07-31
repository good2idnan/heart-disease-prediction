"""Measured model performance, read straight from reports/metrics.json."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ui import figure_path, get_metrics

st.title("Model performance")

metrics = get_metrics()
if not metrics:
    st.warning("No metrics found. Run `python src/train.py` first.", icon=":material/warning:")
    st.stop()

test = metrics["test"]
dataset = metrics["dataset"]

st.caption(
    f"Winner: **{metrics['best_model']}**, selected on cross-validated ROC-AUC across "
    f"{len(metrics['cross_validation'])} candidate models. Every figure below comes from "
    f"the {metrics['split']['test']}-patient test split, which was scored exactly once."
)

with st.container(horizontal=True):
    st.metric("ROC-AUC", f"{test['roc_auc']:.3f}", border=True)
    st.metric("Accuracy", f"{test['accuracy']:.1%}", border=True)
    st.metric("Recall", f"{test['recall']:.1%}",
              help="Share of true heart disease cases the model catches", border=True)
    st.metric("Precision", f"{test['precision']:.1%}", border=True)
    st.metric("F1", f"{test['f1']:.3f}", border=True)
    st.metric("Brier score", f"{test['brier']:.4f}",
              help="Calibration error — lower is better", border=True)

with st.container(border=True):
    st.subheader("Candidate comparison")
    st.caption(
        "With only 918 patients a single split is noisy, so ranking used "
        "RepeatedStratifiedKFold (5 folds x 3 repeats) on the training portion. "
        "Bars show the mean, whiskers one standard deviation."
    )
    comparison = pd.DataFrame([
        {"model": name,
         "roc_auc": values["cv_roc_auc_mean"],
         "std": values["cv_roc_auc_std"],
         "accuracy": values["cv_accuracy_mean"]}
        for name, values in metrics["cross_validation"].items()
    ]).sort_values("roc_auc", ascending=False)

    # Derive the whisker bounds before building any chart: layering in Altair
    # snapshots the data at construction time, and an explicit sort order keeps
    # both layers aligned instead of falling back to alphabetical.
    comparison["lower"] = comparison["roc_auc"] - comparison["std"]
    comparison["upper"] = comparison["roc_auc"] + comparison["std"]
    order = comparison["model"].tolist()

    base = alt.Chart(comparison).encode(
        y=alt.Y("model:N", sort=order, title=None),
    )
    bars = base.mark_bar(cornerRadius=3, color="#dc2626").encode(
        x=alt.X("roc_auc:Q", title="Cross-validated ROC-AUC",
                scale=alt.Scale(domain=[0.85, 0.95])),
        tooltip=[alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("roc_auc:Q", format=".4f", title="ROC-AUC"),
                 alt.Tooltip("std:Q", format=".4f", title="Std dev")],
    )
    error = base.mark_errorbar(color="#334155").encode(
        x=alt.X("lower:Q", title="Cross-validated ROC-AUC"), x2="upper:Q")
    st.altair_chart((bars + error).properties(height=260), width="stretch")

    st.dataframe(
        comparison[["model", "roc_auc", "std", "accuracy"]],
        hide_index=True,
        column_config={
            "model": "Model",
            "roc_auc": st.column_config.NumberColumn("CV ROC-AUC", format="%.4f"),
            "std": st.column_config.NumberColumn("Std dev", format="%.4f"),
            "accuracy": st.column_config.NumberColumn("CV accuracy", format="%.4f"),
        },
    )

left, right = st.columns(2)
figures = [
    ("roc_pr_curves.png", "ROC and precision-recall curves", left),
    ("confusion_matrix.png", "Confusion matrix", right),
    ("calibration_curve.png", "Calibration", left),
    ("permutation_importance.png", "Permutation importance", right),
]
for filename, title, column in figures:
    path = figure_path(filename)
    if path:
        with column, st.container(border=True):
            st.subheader(title)
            st.image(str(path), width="stretch")

if metrics.get("permutation_importance"):
    with st.container(border=True):
        st.subheader("What the model relies on")
        st.caption(
            "Drop in ROC-AUC when a single column is randomly shuffled on the test set."
        )
        importance = pd.DataFrame(metrics["permutation_importance"])
        chart = (
            alt.Chart(importance.head(11))
            .mark_bar(cornerRadius=3, color="#2563eb")
            .encode(
                x=alt.X("importance:Q", title="Drop in ROC-AUC when shuffled"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=[alt.Tooltip("feature:N"),
                         alt.Tooltip("importance:Q", format=".4f")],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")

with st.container(border=True):
    st.subheader("Data quality handling")
    for note in dataset["data_quality"]:
        st.markdown(f"- {note}")
