"""Central configuration and path handling for the Heart Disease project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _directory in (DATA_RAW, DATA_PROCESSED, MODELS, FIGURES):
    _directory.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / "heart.csv"
MODEL_PATH = MODELS / "heart_pipeline.joblib"
SCHEMA_PATH = MODELS / "feature_schema.json"
METRICS_PATH = REPORTS / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Verified against the live source on 2026-07-31.
EXPECTED_RAW_ROWS = 918
EXPECTED_RAW_COLS = 12

# Kaggle's public dataset endpoint serves this without any API key.
PRIMARY_URL = "https://www.kaggle.com/api/v1/datasets/download/fedesoriano/heart-failure-prediction"

TARGET = "HeartDisease"

NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "FastingBS"]
CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Zero is not a survivable value for either measurement — it is this dataset's
# encoding for "not recorded". Treating it as real data drags the model toward
# a cholesterol of 0 meaning healthy, which is exactly backwards.
ZERO_MEANS_MISSING = ["Cholesterol", "RestingBP"]

# Human-readable labels for the UI, keyed by the raw encoded value.
VALUE_LABELS = {
    "Sex": {"M": "Male", "F": "Female"},
    "ChestPainType": {
        "TA": "Typical angina",
        "ATA": "Atypical angina",
        "NAP": "Non-anginal pain",
        "ASY": "Asymptomatic",
    },
    "RestingECG": {
        "Normal": "Normal",
        "ST": "ST-T wave abnormality",
        "LVH": "Left ventricular hypertrophy",
    },
    "ExerciseAngina": {"Y": "Yes", "N": "No"},
    "ST_Slope": {"Up": "Upsloping", "Flat": "Flat", "Down": "Downsloping"},
}

FEATURE_HELP = {
    "Age": "Patient age in years",
    "RestingBP": "Resting blood pressure (mm Hg)",
    "Cholesterol": "Serum cholesterol (mm/dl)",
    "FastingBS": "Fasting blood sugar > 120 mg/dl",
    "MaxHR": "Maximum heart rate achieved during exercise testing",
    "Oldpeak": "ST depression induced by exercise relative to rest",
    "Sex": "Biological sex recorded at examination",
    "ChestPainType": "Chest pain presentation at intake",
    "RestingECG": "Resting electrocardiogram result",
    "ExerciseAngina": "Angina induced by exercise",
    "ST_Slope": "Slope of the peak exercise ST segment",
}
