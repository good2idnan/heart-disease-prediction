"""Shared helpers for the Streamlit app.

Keeps the page scripts declarative: they lay out widgets and call into here for
anything involving the model, the metrics file or SHAP.
"""

from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from config import CATEGORICAL_FEATURES, FIGURES, METRICS_PATH, VALUE_LABELS
from predict import load_artifact, load_schema
from preprocess import engineer_features

POSITIVE = "#dc2626"   # pushes risk up
NEGATIVE = "#2563eb"   # pushes risk down


@st.cache_resource(show_spinner="Loading model...")
def get_artifact() -> dict:
    return load_artifact()


@st.cache_resource
def get_schema() -> dict:
    return load_schema()


@st.cache_data
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def figure_path(name: str):
    path = FIGURES / name
    return path if path.exists() else None


def pretty(column: str, value) -> str:
    """Turn an encoded value into something a clinician would recognise."""
    return VALUE_LABELS.get(column, {}).get(value, str(value))


def label_options(column: str) -> tuple[list, callable]:
    """Selectbox options plus a formatter, driven by the saved schema."""
    options = get_schema()["categorical"][column]
    return options, lambda value: pretty(column, value)


def risk_summary(result: dict) -> None:
    """Headline risk read-out: score, band, and the recommended next step."""
    probability = result["probability"]
    colour_map = {"High": "red", "Elevated": "orange", "Moderate": "blue", "Low": "green"}

    with st.container(border=True):
        left, right = st.columns([1, 1.6], vertical_alignment="center")
        with left:
            st.metric("Estimated risk of heart disease", f"{probability:.1%}")
            st.progress(min(probability, 1.0))
        with right:
            st.badge(f"{result['risk_band']} risk",
                     color=colour_map.get(result["risk_band"], "blue"),
                     icon=":material/monitor_heart:")
            st.markdown(f"**{result['recommended_action']}**")
            st.caption(
                f"Model: {result['model']} · classification threshold "
                f"{result['threshold']:.2f} · "
                f"predicted class: "
                f"{'heart disease' if result['prediction'] else 'no heart disease'}"
            )


@st.cache_resource
def _explainer():
    """TreeExplainer over the fitted estimator, built once per session."""
    import shap

    artifact = get_artifact()
    model = artifact["pipeline"].named_steps["model"]
    try:
        return shap.TreeExplainer(model)
    except Exception:  # noqa: BLE001 — non-tree winners have no tree explainer
        return None


def shap_contributions(record: dict, top_n: int = 10) -> pd.DataFrame | None:
    """Per-feature SHAP contributions for a single patient.

    Returned as a tidy frame so the page can draw it with Altair rather than
    embedding a matplotlib SHAP plot, which renders poorly in a web layout.
    """
    explainer = _explainer()
    if explainer is None:
        return None

    artifact = get_artifact()
    preprocessor = artifact["pipeline"].named_steps["preprocessor"]
    features = engineer_features(pd.DataFrame([record]))
    transformed = preprocessor.transform(features)
    names = preprocessor.get_feature_names_out()

    try:
        values = explainer.shap_values(pd.DataFrame(transformed, columns=names))
    except Exception:  # noqa: BLE001
        return None

    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    values = values.reshape(-1)

    frame = pd.DataFrame({
        "feature": [str(n) for n in names],
        "contribution": values.astype(float),
        # The encoded value matters for reading the chart: a one-hot column at 0
        # contributing negatively means "this risk factor is absent", which is
        # very different from "this patient's value lowers their risk".
        "encoded_value": np.asarray(transformed).reshape(-1).astype(float),
    })
    frame["magnitude"] = frame["contribution"].abs()
    frame = frame.nlargest(top_n, "magnitude").sort_values("contribution")
    frame["direction"] = np.where(frame["contribution"] >= 0, "Increases risk", "Reduces risk")
    return frame


def contribution_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("contribution:Q", title="Effect on predicted risk (log-odds)"),
            y=alt.Y("feature:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["Increases risk", "Reduces risk"],
                                range=[POSITIVE, NEGATIVE]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[alt.Tooltip("feature:N", title="Feature"),
                     alt.Tooltip("encoded_value:Q", format=".2f", title="Encoded value"),
                     alt.Tooltip("contribution:Q", format="+.4f", title="Contribution")],
        )
        .properties(height=max(240, 26 * len(frame)))
    )


def what_if_chart(frame: pd.DataFrame, column: str, current_value) -> alt.Chart:
    """Risk curve as a single clinical value is swept."""
    line = (
        alt.Chart(frame)
        .mark_line(point=True, strokeWidth=2.5, color=POSITIVE)
        .encode(
            x=alt.X(f"{column}:Q", title=column),
            y=alt.Y("probability:Q", title="Predicted risk",
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip(f"{column}:Q"),
                     alt.Tooltip("probability:Q", format=".1%", title="Risk")],
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({column: [current_value]}))
        .mark_rule(strokeDash=[5, 4], color="#64748b")
        .encode(x=f"{column}:Q")
    )
    return (line + marker).properties(height=300)


def encoded_frame_from_upload(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded CSV against the columns the model needs."""
    from config import FEATURES

    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(
            "The uploaded file is missing required columns: " + ", ".join(missing)
        )
    return frame


def sample_csv() -> bytes:
    """A small, valid CSV so the batch page can be tried without real data."""
    from predict import example_record

    rows = []
    for age, slope, angina in [(58, "Flat", "Y"), (41, "Up", "N"), (66, "Down", "Y"),
                               (49, "Flat", "N"), (37, "Up", "N")]:
        record = dict(example_record())
        record.update({"Age": age, "ST_Slope": slope, "ExerciseAngina": angina})
        rows.append(record)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


__all__ = [
    "CATEGORICAL_FEATURES", "contribution_chart", "encoded_frame_from_upload",
    "figure_path", "get_artifact", "get_metrics", "get_schema", "label_options",
    "pretty", "risk_summary", "sample_csv", "shap_contributions", "what_if_chart",
]
