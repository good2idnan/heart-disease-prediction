"""Inference entry point shared by the CLI, the tests and the Streamlit app."""

from __future__ import annotations

import functools
import json

import pandas as pd

from config import FEATURES, MODEL_PATH, SCHEMA_PATH
from preprocess import engineer_features

RISK_BANDS = [
    (0.70, "High", "#dc2626", "Urgent cardiology referral recommended"),
    (0.45, "Elevated", "#f59e0b", "Schedule diagnostic follow-up"),
    (0.20, "Moderate", "#3b82f6", "Monitor and review modifiable risk factors"),
    (0.00, "Low", "#10b981", "Routine care"),
]


@functools.lru_cache(maxsize=1)
def load_artifact() -> dict:
    import joblib

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No model at {MODEL_PATH}. Run `python src/train.py` first.")
    return joblib.load(MODEL_PATH)


@functools.lru_cache(maxsize=1)
def load_schema() -> dict:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"No schema at {SCHEMA_PATH}. Run `python src/train.py` first.")
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def risk_band(probability: float) -> tuple[str, str, str]:
    for floor, label, colour, action in RISK_BANDS:
        if probability >= floor:
            return label, colour, action
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2], RISK_BANDS[-1][3]


def predict_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Score a frame of patients given in the raw dataset schema."""
    artifact = load_artifact()
    features = engineer_features(raw)
    probabilities = artifact["pipeline"].predict_proba(features)[:, 1]

    result = pd.DataFrame(index=raw.index)
    result["disease_probability"] = probabilities
    result["prediction"] = (probabilities >= artifact["threshold"]).astype(int)
    bands = [risk_band(p) for p in probabilities]
    result["risk_band"] = [b[0] for b in bands]
    result["recommended_action"] = [b[2] for b in bands]
    return result


def predict_one(record: dict) -> dict:
    scored = predict_frame(pd.DataFrame([record])).iloc[0]
    artifact = load_artifact()
    probability = float(scored["disease_probability"])
    label, colour, action = risk_band(probability)
    return {
        "probability": probability,
        "prediction": int(scored["prediction"]),
        "risk_band": label,
        "colour": colour,
        "recommended_action": action,
        "threshold": float(artifact["threshold"]),
        "model": artifact["model_name"],
    }


def what_if(record: dict, column: str, values: list) -> pd.DataFrame:
    """Sweep one clinical value while holding everything else fixed.

    Powers the what-if panel in the UI: it shows how the predicted risk moves
    as a single modifiable factor changes, which is far more useful to a
    clinician than a single opaque number.
    """
    rows = []
    for value in values:
        variant = dict(record)
        variant[column] = value
        rows.append(variant)
    frame = pd.DataFrame(rows)
    scored = predict_frame(frame)
    return pd.DataFrame({column: values,
                         "probability": scored["disease_probability"].to_numpy()})


def example_record() -> dict:
    """A 58-year-old with asymptomatic chest pain and a flat ST slope."""
    return {
        "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
        "Cholesterol": 250, "FastingBS": 0, "RestingECG": "Normal",
        "MaxHR": 130, "ExerciseAngina": "Y", "Oldpeak": 2.0, "ST_Slope": "Flat",
    }


if __name__ == "__main__":
    outcome = predict_one(example_record())
    print(f"Model:        {outcome['model']}")
    print(f"Probability:  {outcome['probability']:.4f}")
    print(f"Prediction:   {'Heart disease' if outcome['prediction'] else 'No disease'}")
    print(f"Risk band:    {outcome['risk_band']}")
    print(f"Action:       {outcome['recommended_action']}")

    print("\nWhat-if — sweeping MaxHR:")
    print(what_if(example_record(), "MaxHR", [100, 120, 140, 160, 180]).to_string(index=False))
    assert set(FEATURES)
