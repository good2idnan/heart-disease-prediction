"""Score a whole cohort from an uploaded CSV."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from config import FEATURES
from predict import predict_frame
from ui import encoded_frame_from_upload, sample_csv

st.title("Batch screening")
st.caption("Upload a CSV of patients to score them all at once.")

with st.container(border=True):
    st.markdown("**Required columns**")
    st.code(", ".join(FEATURES), language=None)
    st.download_button(
        "Download a sample CSV",
        data=sample_csv(),
        file_name="sample_patients.csv",
        mime="text/csv",
        icon=":material/download:",
    )

upload = st.file_uploader("Patient CSV", type=["csv"], label_visibility="collapsed")

if upload is None:
    st.info("Upload a CSV to begin, or download the sample above to see the format.",
            icon=":material/upload_file:")
    st.stop()

try:
    frame = pd.read_csv(upload)
    frame = encoded_frame_from_upload(frame)
except ValueError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()
except Exception as error:  # noqa: BLE001
    st.error(f"Could not read that file: {error}", icon=":material/error:")
    st.stop()

scored = predict_frame(frame)
results = pd.concat([frame.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)

flagged = int(results["prediction"].sum())
with st.container(horizontal=True):
    st.metric("Patients scored", f"{len(results):,}", border=True)
    st.metric("Predicted positive", f"{flagged:,}",
              delta=f"{flagged / len(results):.0%} of cohort",
              delta_color="off", border=True)
    st.metric("Mean risk", f"{results['disease_probability'].mean():.1%}", border=True)
    st.metric("High-risk band",
              f"{int((results['risk_band'] == 'High').sum()):,}", border=True)

left, right = st.columns([1.3, 1])

with left:
    with st.container(border=True):
        st.subheader("Results")
        display = results.copy()
        display["disease_probability"] = display["disease_probability"].round(4)
        st.dataframe(
            display,
            hide_index=True,
            height=420,
            column_config={
                "disease_probability": st.column_config.ProgressColumn(
                    "Risk", min_value=0.0, max_value=1.0, format="%.1f%%"),
                "prediction": st.column_config.CheckboxColumn("Positive"),
                "risk_band": st.column_config.TextColumn("Band"),
            },
        )
        st.download_button(
            "Download scored results",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="scored_patients.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
        )

with right:
    with st.container(border=True):
        st.subheader("Risk distribution")
        histogram = (
            alt.Chart(results)
            .mark_bar(cornerRadius=2, color="#dc2626")
            .encode(
                x=alt.X("disease_probability:Q", bin=alt.Bin(maxbins=20),
                        title="Predicted risk", axis=alt.Axis(format="%")),
                y=alt.Y("count()", title="Patients"),
                tooltip=[alt.Tooltip("count()", title="Patients")],
            )
            .properties(height=200)
        )
        st.altair_chart(histogram, width="stretch")

    with st.container(border=True):
        st.subheader("Risk bands")
        order = ["Low", "Moderate", "Elevated", "High"]
        counts = (
            results["risk_band"].value_counts()
            .reindex(order, fill_value=0)
            .rename_axis("band").reset_index(name="patients")
        )
        bars = (
            alt.Chart(counts)
            .mark_bar(cornerRadius=3)
            .encode(
                x=alt.X("patients:Q", title="Patients"),
                y=alt.Y("band:N", sort=order, title=None),
                color=alt.Color("band:N", sort=order, legend=None,
                                scale=alt.Scale(domain=order,
                                                range=["#10b981", "#3b82f6",
                                                       "#f59e0b", "#dc2626"])),
                tooltip=["band:N", "patients:Q"],
            )
            .properties(height=180)
        )
        st.altair_chart(bars, width="stretch")
