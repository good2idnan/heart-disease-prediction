# Heart Disease Prediction

Estimating the probability of heart disease from **eleven measurements taken during a routine cardiac workup**, across 918 patients pooled from five classic cardiology cohorts.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.924-success)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Results

Measured on a **stratified 184-patient test split, scored exactly once**.

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.924** |
| Accuracy | 86.4% |
| Recall | 89.2% |
| Precision | 86.7% |
| F1 | 0.879 |
| Brier score | 0.107 |

Confusion matrix — recall matters most here, since a missed case is more costly than an unnecessary follow-up:

|  | Predicted: no disease | Predicted: disease |
|---|---|---|
| **Actual: no disease** | 68 | 14 |
| **Actual: disease** | 11 | 91 |

![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)

### Model selection

With only 918 patients a single train/test split is noisy enough that the leaderboard reorders between random seeds. Selection therefore ran on **RepeatedStratifiedKFold (5 folds × 3 repeats = 15 fits per candidate)** over the training portion:

| Model | CV ROC-AUC | Std dev |
|---|---|---|
| **Random Forest** | **0.9291** | ±0.0245 |
| Soft-Voting Ensemble | 0.9268 | ±0.0244 |
| XGBoost | 0.9261 | ±0.0243 |
| LightGBM | 0.9203 | ±0.0233 |
| Logistic Regression | 0.9199 | ±0.0263 |
| Support Vector Machine | 0.9143 | ±0.0251 |
| K-Nearest Neighbours | 0.9084 | ±0.0217 |

Note the standard deviations: the top four models are **within one standard deviation of each other**. Random Forest wins, but claiming it is meaningfully better than the ensemble or XGBoost would be over-reading 918 rows.

---

## The data-quality issue that decides this model

**172 patients (18.7%) have `Cholesterol == 0`, and one has `RestingBP == 0`.**

Neither value is survivable. Both are this dataset's encoding for *"not recorded"*. Training on them as real measurements teaches the model that a cholesterol of zero is a healthy reading — inverting the relationship it is supposed to learn.

The fix has two parts, and the second matters as much as the first:

1. Recode the impossible zeros to `NaN`.
2. **Impute inside the `Pipeline`**, not before splitting — so imputation statistics are learned per training fold and never leak across a split.

```python
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
```

Doing the imputation up front on the full frame would leak test-set information into training and quietly inflate every number on this page.

---

## What drives the prediction

Permutation importance on the test set — the drop in ROC-AUC when a single column is shuffled:

| Feature | Importance |
|---|---|
| ST_Slope | 0.125 |
| ChestPainType | 0.036 |
| Sex | 0.016 |
| Oldpeak | 0.010 |
| ExerciseAngina | 0.009 |

`ST_Slope` dominating is a good sign, not a suspicious one: the slope of the peak exercise ST segment is one of the strongest established predictors in exercise-ECG cardiology. The model is leaning on the same signal a cardiologist would.

![Permutation importance](reports/figures/permutation_importance.png)

---

## The app

```bash
streamlit run app.py
```

- **Risk assessment** — a clinical intake form with the actual measurement ranges, returning a calibrated probability, a risk band, and a **SHAP decomposition of that individual prediction**.
- **What-if analysis** — sweep one measurement while everything else stays fixed, and watch the risk curve move. Far more useful to a clinician than a single opaque number.
- **Batch screening** — upload a CSV, score a cohort, download results.
- **Model performance** — read live from `reports/metrics.json`.

The form defaults to a realistic example patient (58, male, asymptomatic chest pain, exercise angina, flat ST slope) which the model scores at **96.6% — High risk**.

---

## Quickstart

```bash
git clone <this-repo>
cd heart-disease-prediction
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
python src/download_data.py    # ~9 KB, no API key needed
python src/train.py            # ~40 s
python src/evaluate.py
pytest tests/ -q
streamlit run app.py
```

**No Kaggle credentials required** — Kaggle's public dataset endpoint serves this anonymously. `download_data.py` asserts the shape is exactly 918 × 12 before writing.

---

## Project structure

```
heart-disease-prediction/
├── app.py                    # Streamlit entry point (st.navigation)
├── app_pages/                # assess · batch · performance · about
├── src/
│   ├── config.py             # paths, feature lists, clinical labels
│   ├── download_data.py      # fetch + shape verification
│   ├── preprocess.py         # zero-recoding, feature prep, schema
│   ├── train.py              # 7-model comparison, figures, metrics.json
│   ├── evaluate.py           # reload artefact, reproduce test metrics
│   ├── predict.py            # shared inference + what-if sweep
│   └── ui.py                 # Streamlit helpers
├── models/                   # heart_pipeline.joblib + feature_schema.json
├── reports/                  # metrics.json + figures/
└── tests/test_pipeline.py    # 13 tests
```

`models/feature_schema.json` records every category level and numeric range the encoder was fitted on, so the Streamlit form offers exactly those values rather than hard-coding them a second time.

---

## Verification

```
ROC-AUC:    0.9243
Accuracy:   0.8641
Against metrics.json:  ROC-AUC drift 0.00e+00   accuracy drift 0.00e+00
Reproduced the recorded test metrics exactly. Artefact is self-contained.
```

The test suite includes a **directional sanity check** — a 58-year-old male with asymptomatic chest pain, exercise angina and a flat ST slope must score higher than a 35-year-old woman with atypical angina and an upsloping slope. A model can hit 0.92 ROC-AUC and still have a wiring bug; this catches it.

---

## Limitations

- **918 patients is small.** The confidence interval around every metric above is wider than the headline suggests — see the CV standard deviations.
- **The source cohorts date from the late 1980s** (Cleveland, Hungarian, Switzerland, Long Beach VA, Statlog). Populations, diagnostic criteria and treatment have all changed.
- **The label means "disease present at angiography", not "will have a cardiac event".** This is a diagnostic aid, not a prognostic one.
- **Cholesterol is imputed for 18.7% of patients**, so predictions for patients missing that measurement rest on a median substitution.
- **Not validated for clinical use.** A demonstration of method, not a medical device.

## Data and licence

Dataset: [fedesoriano — Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), a deduplicated merge of five UCI cardiology datasets (ODbL).

Code released under the MIT Licence.
