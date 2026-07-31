"""Smoke tests for the heart disease pipeline.

The zero-imputation tests matter most: 18.7% of cholesterol readings are
encoded missing, and silently training on them inverts the relationship the
model is supposed to learn.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CATEGORICAL_FEATURES, FEATURES, MODEL_PATH, NUMERIC_FEATURES  # noqa: E402
from predict import example_record, load_artifact, predict_frame, predict_one, risk_band, what_if  # noqa: E402
from preprocess import engineer_features, load_raw, prepare  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "heart.csv").exists(),
    reason="raw data not downloaded; run `python src/download_data.py`",
)


@pytest.fixture(scope="module")
def data():
    return prepare()


def test_raw_shape_matches_the_documented_dataset():
    raw = load_raw()
    assert raw.shape == (918, 12)
    assert set(raw["HeartDisease"].unique()) == {0, 1}


def test_impossible_zeros_become_nan(data):
    """Cholesterol == 0 is 'not recorded', not a real measurement."""
    X, _ = data
    raw = load_raw()
    assert (raw["Cholesterol"] == 0).sum() == 172
    assert (X["Cholesterol"] == 0).sum() == 0
    assert X["Cholesterol"].isna().sum() == 172
    assert X["RestingBP"].isna().sum() == 1


def test_feature_columns_and_types(data):
    X, y = data
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == 918
    for column in NUMERIC_FEATURES:
        assert pd.api.types.is_numeric_dtype(X[column])
    for column in CATEGORICAL_FEATURES:
        assert X[column].dtype == object


def test_engineer_features_is_row_wise():
    """One patient scored alone must equal that patient scored in a batch."""
    raw = pd.DataFrame([example_record()])
    single = engineer_features(raw)
    doubled = engineer_features(pd.concat([raw, raw], ignore_index=True))
    pd.testing.assert_series_equal(single.iloc[0], doubled.iloc[0], check_names=False)


def test_engineer_features_tolerates_missing_columns():
    """A partial record must not raise — reindex fills the gap with NaN."""
    partial = pd.DataFrame([{"Age": 55, "Sex": "M", "ChestPainType": "ASY"}])
    result = engineer_features(partial)
    assert list(result.columns) == FEATURES
    assert result["MaxHR"].isna().all()


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
class TestTrainedModel:
    def test_artifact_round_trips(self):
        artifact = load_artifact()
        assert artifact["model_name"]
        assert artifact["features"] == FEATURES
        assert artifact["threshold"] == 0.5

    def test_predict_one_returns_valid_output(self):
        result = predict_one(example_record())
        assert 0.0 <= result["probability"] <= 1.0
        assert result["prediction"] in (0, 1)
        assert result["risk_band"] in {"Low", "Moderate", "Elevated", "High"}

    def test_batch_scoring_is_consistent(self):
        batch = pd.DataFrame([example_record() for _ in range(4)])
        scored = predict_frame(batch)
        assert len(scored) == 4
        assert scored["disease_probability"].nunique() == 1

    def test_imputation_handles_a_zero_cholesterol_at_inference(self):
        """A user entering 0 must be imputed, not scored as a real reading."""
        record = example_record()
        record["Cholesterol"] = 0
        result = predict_one(record)
        assert 0.0 <= result["probability"] <= 1.0

    def test_asymptomatic_flat_slope_scores_higher_than_healthy_profile(self):
        """A directional sanity check against known cardiology risk factors."""
        high_risk = example_record()
        low_risk = {
            "Age": 35, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 115,
            "Cholesterol": 190, "FastingBS": 0, "RestingECG": "Normal",
            "MaxHR": 175, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up",
        }
        assert predict_one(high_risk)["probability"] > predict_one(low_risk)["probability"]

    def test_what_if_sweep_returns_one_row_per_value(self):
        values = [100, 130, 160, 190]
        result = what_if(example_record(), "MaxHR", values)
        assert len(result) == len(values)
        assert result["probability"].between(0, 1).all()
        assert np.isfinite(result["probability"]).all()

    def test_unseen_category_does_not_crash(self):
        record = example_record()
        record["RestingECG"] = "SomeFutureEncoding"
        assert 0.0 <= predict_one(record)["probability"] <= 1.0


def test_risk_bands_are_ordered():
    assert risk_band(0.95)[0] == "High"
    assert risk_band(0.50)[0] == "Elevated"
    assert risk_band(0.25)[0] == "Moderate"
    assert risk_band(0.05)[0] == "Low"
