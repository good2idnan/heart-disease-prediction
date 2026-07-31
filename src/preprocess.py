"""Cleaning and feature preparation for the heart disease cohort.

The one substantive data-quality decision here concerns zero-valued
measurements. 172 of 918 patients (18.7%) carry ``Cholesterol == 0`` and one
carries ``RestingBP == 0``. Neither is survivable; both are this dataset's
encoding for "not recorded". Left as-is they teach the model that a cholesterol
of zero is a healthy reading, which inverts the true relationship.

They are converted to NaN here and imputed *inside* the sklearn Pipeline, so
the imputation statistics are learned from training folds only and never leak
across a split.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RAW_CSV,
    SCHEMA_PATH,
    TARGET,
    ZERO_MEANS_MISSING,
)


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise preparation, shared verbatim by training and inference.

    Deliberately light: with 918 rows, aggressive feature construction buys
    variance rather than signal. The only transformation is recoding the
    impossible zeros so the in-pipeline imputer can handle them.
    """
    output = frame.reindex(columns=FEATURES).copy()

    for column in ZERO_MEANS_MISSING:
        output[column] = output[column].replace(0, np.nan)

    for column in NUMERIC_FEATURES:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        output[column] = output[column].astype(str)

    return output


def build_schema(raw: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Category levels and numeric ranges, so the UI form matches the encoder."""
    schema = {"categorical": {}, "numeric": {}}

    for column in CATEGORICAL_FEATURES:
        schema["categorical"][column] = sorted(raw[column].astype(str).unique().tolist())

    for column in NUMERIC_FEATURES:
        series = features[column].dropna()
        schema["numeric"][column] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": round(float(series.mean()), 2),
        }

    schema["missing_encoded_as_zero"] = {
        column: int((raw[column] == 0).sum()) for column in ZERO_MEANS_MISSING
    }
    return schema


def prepare(path=RAW_CSV, save_schema: bool = False):
    raw = load_raw(path)
    features = engineer_features(raw)
    target = raw[TARGET].astype(int)

    missing = features.isna().sum()
    print(f"  loaded {len(raw)} patients; recoded impossible zeros to NaN for imputation:")
    for column in ZERO_MEANS_MISSING:
        print(f"    {column}: {int(missing[column])} values ({missing[column] / len(raw):.1%})")

    if save_schema:
        SCHEMA_PATH.write_text(
            json.dumps(build_schema(raw, features), indent=2), encoding="utf-8"
        )
        print(f"  schema written to {SCHEMA_PATH.name}")

    return features, target


if __name__ == "__main__":
    X, y = prepare(save_schema=True)
    print(f"\nFeature matrix: {X.shape}")
    print(f"Target balance: {y.value_counts(normalize=True).round(3).to_dict()}")
    print(f"\nMissing per column:\n{X.isna().sum()[lambda s: s > 0].to_string()}")
