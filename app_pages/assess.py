"""Single-patient risk assessment with explanation and what-if analysis."""

from __future__ import annotations

import streamlit as st

from config import FEATURE_HELP
from predict import example_record, predict_one, what_if
from ui import (
    contribution_chart,
    get_schema,
    label_options,
    risk_summary,
    shap_contributions,
    what_if_chart,
)

st.title("Risk assessment")
st.caption(
    "Enter the results of a routine cardiac workup. All eleven inputs come from "
    "standard examination and exercise ECG testing."
)

schema = get_schema()
numeric = schema["numeric"]
defaults = example_record()

if st.session_state.get("_load_example"):
    st.session_state["_load_example"] = False
    for key, value in defaults.items():
        st.session_state[f"in_{key}"] = value


def _number(column: str, step, fmt=None, label=None):
    bounds = numeric[column]
    # Widen the trained range slightly so a plausible out-of-sample value is
    # still enterable rather than silently clamped.
    return st.number_input(
        label or column,
        min_value=float(bounds["min"]) - abs(float(bounds["min"])) * 0.2 - 1,
        max_value=float(bounds["max"]) * 1.2 + 1,
        value=float(st.session_state.get(f"in_{column}", defaults[column])),
        step=step,
        format=fmt,
        help=FEATURE_HELP[column],
        key=f"in_{column}",
    )


def _choice(column: str, label: str):
    """Selectbox seeded from the example record.

    Without an explicit index a selectbox silently lands on the first sorted
    option, which would leave the form describing a different patient from the
    one the numeric fields were populated with.
    """
    options, formatter = label_options(column)
    current = st.session_state.get(f"in_{column}", defaults.get(column))
    index = options.index(current) if current in options else 0
    return st.selectbox(label, options, index=index, format_func=formatter,
                        help=FEATURE_HELP[column], key=f"in_{column}")


with st.sidebar:
    st.subheader("Patient details")
    if st.button("Load example patient", icon=":material/refresh:", width="stretch"):
        st.session_state["_load_example"] = True
        st.rerun()

    with st.form("patient", border=False):
        st.markdown("**Demographics**")
        age = _number("Age", step=1.0, fmt="%.0f", label="Age (years)")
        sex = _choice("Sex", "Sex")

        st.markdown("**Presentation**")
        chest_pain = _choice("ChestPainType", "Chest pain type")
        resting_bp = _number("RestingBP", step=1.0, fmt="%.0f",
                             label="Resting blood pressure (mm Hg)")
        cholesterol = _number("Cholesterol", step=1.0, fmt="%.0f",
                              label="Cholesterol (mm/dl)")
        st.caption(
            "Enter 0 for cholesterol if it was not measured — the model imputes it "
            "rather than reading zero as a healthy result."
        )
        fasting_bs = st.selectbox(
            "Fasting blood sugar > 120 mg/dl", [0, 1],
            index=int(st.session_state.get("in_FastingBS", defaults["FastingBS"])),
            format_func=lambda v: "Yes" if v else "No",
            help=FEATURE_HELP["FastingBS"], key="in_FastingBS")

        st.markdown("**Exercise ECG**")
        resting_ecg = _choice("RestingECG", "Resting ECG")
        max_hr = _number("MaxHR", step=1.0, fmt="%.0f", label="Max heart rate achieved")
        exercise_angina = _choice("ExerciseAngina", "Exercise-induced angina")
        oldpeak = _number("Oldpeak", step=0.1, fmt="%.1f", label="Oldpeak (ST depression)")
        st_slope = _choice("ST_Slope", "ST slope")

        submitted = st.form_submit_button(
            "Assess risk", icon=":material/play_arrow:", width="stretch", type="primary")

record = {
    "Age": int(age), "Sex": sex, "ChestPainType": chest_pain,
    "RestingBP": int(resting_bp), "Cholesterol": int(cholesterol),
    "FastingBS": int(fasting_bs), "RestingECG": resting_ecg, "MaxHR": int(max_hr),
    "ExerciseAngina": exercise_angina, "Oldpeak": float(oldpeak), "ST_Slope": st_slope,
}

result = predict_one(record)
risk_summary(result)

left, right = st.columns([1.15, 1])

with left:
    with st.container(border=True):
        st.subheader("Why this score")
        st.caption(
            "SHAP values decompose this individual prediction. Bars to the right "
            "raise the estimate, bars to the left lower it."
        )
        contributions = shap_contributions(record)
        if contributions is None or contributions.empty:
            st.caption("Per-patient attribution is unavailable for the selected model.")
        else:
            st.altair_chart(contribution_chart(contributions), width="stretch")

with right:
    with st.container(border=True):
        st.subheader("What-if analysis")
        st.caption("Sweep one measurement while everything else stays fixed.")
        sweep_column = st.selectbox(
            "Measurement to vary", ["MaxHR", "Age", "Cholesterol", "RestingBP", "Oldpeak"],
            key="sweep_column")

        bounds = get_schema()["numeric"][sweep_column]
        step = 0.5 if sweep_column == "Oldpeak" else max(
            1, int((bounds["max"] - bounds["min"]) / 14))
        values = [round(bounds["min"] + i * step, 2)
                  for i in range(int((bounds["max"] - bounds["min"]) / step) + 1)]
        values = values[:40] or [bounds["min"], bounds["max"]]

        sweep = what_if(record, sweep_column, values)
        st.altair_chart(
            what_if_chart(sweep, sweep_column, record[sweep_column]), width="stretch")
        st.caption("The dashed line marks this patient's current value.")

with st.expander("Inputs sent to the model", icon=":material/data_object:"):
    st.json(record)
