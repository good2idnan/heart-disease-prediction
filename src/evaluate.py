"""Reload the persisted model and re-score the held-out test split.

Imports nothing from the training run except the saved ``.joblib``. If the
numbers here match ``reports/metrics.json``, the artefact is self-contained and
the Streamlit app will behave exactly as the reported metrics claim.
"""

from __future__ import annotations

import json
import sys

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import METRICS_PATH, RANDOM_STATE, TEST_SIZE
from predict import load_artifact
from preprocess import prepare

TOLERANCE = 1e-6


def main() -> int:
    print("Reloading artefact and reconstructing the held-out split...\n")
    artifact = load_artifact()
    pipeline, threshold = artifact["pipeline"], artifact["threshold"]

    X, y = prepare()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, probabilities)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Model:      {artifact['model_name']}")
    print(f"Test rows:  {len(X_test)}")
    print(f"Threshold:  {threshold:.2f}\n")
    print(f"ROC-AUC:    {roc_auc:.4f}")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"F1:         {f1:.4f}\n")
    print(classification_report(y_test, predictions,
                                target_names=["No disease", "Heart disease"],
                                digits=3, zero_division=0))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, predictions))

    if not METRICS_PATH.exists():
        print("\nNo metrics.json to compare against — run train.py first.")
        return 0

    recorded = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["test"]
    drift_roc = abs(recorded["roc_auc"] - roc_auc)
    drift_accuracy = abs(recorded["accuracy"] - accuracy)
    print(f"\nAgainst metrics.json:  ROC-AUC drift {drift_roc:.2e}   "
          f"accuracy drift {drift_accuracy:.2e}")

    if drift_roc > TOLERANCE or drift_accuracy > TOLERANCE:
        print("MISMATCH — the saved artefact does not reproduce the recorded metrics.")
        return 1

    print("Reproduced the recorded test metrics exactly. Artefact is self-contained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
