"""Train, compare and persist the heart disease classifier.

With only 918 patients a single train/test split is noisy enough that model
ranking flips between random seeds. Selection therefore runs on
RepeatedStratifiedKFold (5 folds x 3 repeats = 15 fits per candidate) over the
training portion, and the mean +/- std is what decides the winner.

The 20% test split is scored exactly once, at the end.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from config import (
    CATEGORICAL_FEATURES,
    FIGURES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
)
from preprocess import prepare

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

ACCENT = "#dc2626"
ACCENT_ALT = "#2563eb"


def build_preprocessor() -> ColumnTransformer:
    """Impute inside the pipeline so fold statistics never leak."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, C=1.0, random_state=RANDOM_STATE),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=21, weights="distance"),
        "Support Vector Machine": SVC(
            C=1.0, kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_depth=8, min_samples_leaf=4,
            random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=350, learning_rate=0.04, max_depth=3, subsample=0.9,
            colsample_bytree=0.9, min_child_weight=3, reg_lambda=2.0,
            eval_metric="logloss", tree_method="hist",
            random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=15,
            subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=2.0,
            verbose=-1, random_state=RANDOM_STATE),
    }


def make_voting_ensemble() -> VotingClassifier:
    """Soft voting across three decorrelated families."""
    from xgboost import XGBClassifier

    return VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
            ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
            ("xgb", XGBClassifier(
                n_estimators=350, learning_rate=0.04, max_depth=3, subsample=0.9,
                colsample_bytree=0.9, min_child_weight=3, reg_lambda=2.0,
                eval_metric="logloss", tree_method="hist",
                random_state=RANDOM_STATE)),
        ],
        voting="soft",
    )


def plot_cv_comparison(results: dict) -> None:
    names = list(results)
    means = [results[n]["cv_roc_auc_mean"] for n in names]
    stds = [results[n]["cv_roc_auc_std"] for n in names]
    order = np.argsort(means)

    figure, axis = plt.subplots(figsize=(8, 4.4))
    positions = np.arange(len(names))
    axis.barh(positions, [means[i] for i in order],
              xerr=[stds[i] for i in order], color=ACCENT_ALT, alpha=0.85,
              error_kw={"ecolor": "#475569", "capsize": 3, "lw": 1})
    axis.set_yticks(positions, [names[i] for i in order])
    axis.set_xlim(0.80, 1.0)
    axis.set_xlabel("ROC-AUC — RepeatedStratifiedKFold (5x3) on training data")
    axis.set_title("Model comparison with cross-validation spread")
    for position, index in enumerate(order):
        axis.text(means[index] + stds[index] + 0.004, position,
                  f"{means[index]:.3f} ± {stds[index]:.3f}", va="center", fontsize=8)
    figure.savefig(FIGURES / "model_comparison.png")
    plt.close(figure)


def plot_curves(y_test, probabilities) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    axes[0].plot(fpr, tpr, color=ACCENT, lw=2,
                 label=f"ROC-AUC = {roc_auc_score(y_test, probabilities):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#cbd5e1", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test)")
    axes[0].legend(frameon=False)

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    axes[1].plot(recall, precision, color=ACCENT, lw=2)
    axes[1].axhline(float(np.mean(y_test)), ls="--", color="#94a3b8", lw=1.2,
                    label=f"No skill = {np.mean(y_test):.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test)")
    axes[1].legend(frameon=False)

    figure.savefig(FIGURES / "roc_pr_curves.png")
    plt.close(figure)


def plot_confusion(y_test, predictions) -> None:
    matrix = confusion_matrix(y_test, predictions)
    figure, axis = plt.subplots(figsize=(4.6, 4))
    axis.imshow(matrix, cmap="Reds")
    axis.grid(False)
    labels = ["No disease", "Heart disease"]
    axis.set_xticks([0, 1], labels, fontsize=9)
    axis.set_yticks([0, 1], labels, rotation=90, va="center", fontsize=9)
    axis.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix (test)")
    peak = matrix.max()
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]}", ha="center", va="center",
                      color="white" if matrix[row, column] > peak / 2 else "#1e293b",
                      fontsize=13, fontweight="bold")
    figure.savefig(FIGURES / "confusion_matrix.png")
    plt.close(figure)


def plot_calibration(y_test, probabilities) -> None:
    fraction, mean_predicted = calibration_curve(y_test, probabilities, n_bins=8, strategy="quantile")
    figure, axis = plt.subplots(figsize=(5, 4.2))
    axis.plot([0, 1], [0, 1], "--", color="#cbd5e1", lw=1, label="Perfectly calibrated")
    axis.plot(mean_predicted, fraction, "o-", color=ACCENT, lw=2, label="Model")
    axis.set(xlabel="Mean predicted risk", ylabel="Observed disease rate",
             title=f"Calibration (Brier = {brier_score_loss(y_test, probabilities):.4f})")
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "calibration_curve.png")
    plt.close(figure)


def plot_permutation_importance(pipeline, X_test, y_test) -> list:
    """Model-agnostic importance on the original (pre-encoding) columns."""
    result = permutation_importance(
        pipeline, X_test, y_test, n_repeats=25,
        random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=1)
    order = np.argsort(result.importances_mean)

    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    axis.barh(np.arange(len(order)), result.importances_mean[order],
              xerr=result.importances_std[order], color=ACCENT_ALT, alpha=0.85,
              error_kw={"ecolor": "#475569", "capsize": 3, "lw": 1})
    axis.set_yticks(np.arange(len(order)), [X_test.columns[i] for i in order])
    axis.set_xlabel("Drop in ROC-AUC when the column is shuffled")
    axis.set_title("Permutation importance (test set)")
    figure.savefig(FIGURES / "permutation_importance.png")
    plt.close(figure)

    return [
        {"feature": str(X_test.columns[i]),
         "importance": round(float(result.importances_mean[i]), 5),
         "std": round(float(result.importances_std[i]), 5)}
        for i in order[::-1]
    ]


def plot_shap(pipeline, X_sample: pd.DataFrame, model_name: str) -> list | None:
    if model_name not in {"XGBoost", "LightGBM", "Random Forest"}:
        return None
    try:
        import shap
    except ImportError:
        return None

    transformed = pipeline.named_steps["preprocessor"].transform(X_sample)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    frame = pd.DataFrame(transformed, columns=names)

    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = explainer.shap_values(frame)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]

    shap.summary_plot(values, frame, max_display=15, show=False, plot_size=(8.5, 5.5))
    plt.title(f"SHAP feature impact — {model_name}", fontsize=11)
    plt.savefig(FIGURES / "shap_summary.png", bbox_inches="tight")
    plt.close("all")

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:15]
    return [{"feature": str(names[i]), "mean_abs_shap": float(importance[i])} for i in order]


def main() -> int:
    started = time.time()
    print("=" * 74)
    print("HEART DISEASE PREDICTION")
    print("=" * 74)

    print("\n[1/6] Preparing data")
    X, y = prepare(save_schema=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"  train {X_train.shape}   test {X_test.shape}")
    print(f"  train positive rate {y_train.mean():.3f}   test {y_test.mean():.3f}")

    print("\n[2/6] Cross-validating candidates (5 folds x 3 repeats)")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    results, pipelines = {}, {}

    models = candidate_models()
    models["Soft-Voting Ensemble"] = make_voting_ensemble()

    for name, estimator in models.items():
        clock = time.time()
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        # Single pass for both metrics, single-threaded: on 734 training rows the
        # loky process-spawn cost is ~27x the actual fit time.
        cv_result = cross_validate(pipeline, X_train, y_train, cv=cv,
                                   scoring=["roc_auc", "accuracy"], n_jobs=1)
        scores = cv_result["test_roc_auc"]
        accuracies = cv_result["test_accuracy"]
        results[name] = {
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
            "cv_accuracy_mean": float(accuracies.mean()),
        }
        pipelines[name] = pipeline
        print(f"  {name:<24} ROC-AUC {scores.mean():.4f} ± {scores.std():.4f}"
              f"   acc {accuracies.mean():.4f}   ({time.time() - clock:.1f}s)")

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    best_pipeline = pipelines[best_name]
    print(f"\n[3/6] Winner on cross-validated ROC-AUC: {best_name}")
    plot_cv_comparison(results)

    print("\n[4/6] Fitting winner on the full training split, scoring test once")
    best_pipeline.fit(X_train, y_train)
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    test_metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "threshold": 0.5,
    }
    print(f"  TEST  ROC-AUC {test_metrics['roc_auc']:.4f}   accuracy {test_metrics['accuracy']:.4f}"
          f"   F1 {test_metrics['f1']:.4f}   recall {test_metrics['recall']:.4f}")
    print("\n" + classification_report(y_test, predictions,
                                       target_names=["No disease", "Heart disease"],
                                       digits=3, zero_division=0))

    print("[5/6] Generating figures and explanations")
    plot_curves(y_test, probabilities)
    plot_confusion(y_test, predictions)
    plot_calibration(y_test, probabilities)
    importance = plot_permutation_importance(best_pipeline, X_test, y_test)
    shap_features = plot_shap(best_pipeline, X_test, best_name)
    print(f"  top drivers: {', '.join(item['feature'] for item in importance[:5])}")

    print("\n[6/6] Saving artefacts")
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": 0.5,
        "features": list(X.columns),
        "trained_rows": int(len(X_train)),
    }, MODEL_PATH, compress=3)

    payload = {
        "project": "Heart Disease Prediction",
        "task": "Binary classification — presence of heart disease",
        "dataset": {
            "source": "Kaggle fedesoriano/heart-failure-prediction",
            "description": "Five classic cardiology cohorts (Cleveland, Hungarian, "
                           "Switzerland, Long Beach VA, Statlog) merged and deduplicated",
            "rows": int(len(X)),
            "features": int(X.shape[1]),
            "positive_rate": round(float(y.mean()), 4),
            "data_quality": [
                "172 patients (18.7%) had Cholesterol == 0 and 1 had RestingBP == 0; "
                "these encode 'not recorded' rather than a real measurement",
                "Recoded to NaN and imputed inside the pipeline so fold statistics never leak",
            ],
        },
        "split": {"train": int(len(X_train)), "test": int(len(X_test)),
                  "strategy": f"Stratified hold-out ({int(TEST_SIZE * 100)}% test), "
                              "selection via RepeatedStratifiedKFold 5x3 on train"},
        "best_model": best_name,
        "cross_validation": results,
        "test": test_metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "permutation_importance": importance,
        "top_features": shap_features,
        "runtime_seconds": round(time.time() - started, 1),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"  model   -> {MODEL_PATH.name}")
    print(f"  metrics -> {METRICS_PATH.name}")
    print(f"  figures -> {len(list(FIGURES.glob('*.png')))} png in reports/figures/")
    print(f"\nDone in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
