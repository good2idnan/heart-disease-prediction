"""Fetch the Heart Failure Prediction dataset and verify it before use.

Kaggle's public dataset endpoint serves this anonymously, so no kaggle.json or
API token is needed. The dataset is fedesoriano's consolidation of five classic
cardiology cohorts (Cleveland, Hungarian, Switzerland, Long Beach VA, Statlog)
deduplicated down to 918 unique patients across 11 shared clinical features.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile

import pandas as pd

from config import EXPECTED_RAW_COLS, EXPECTED_RAW_ROWS, PRIMARY_URL, RAW_CSV, TARGET

USER_AGENT = "Mozilla/5.0 (compatible; heart-disease-ml/1.0)"
TIMEOUT = 120


def download() -> pd.DataFrame:
    if RAW_CSV.exists():
        print(f"[cached] {RAW_CSV}")
        return pd.read_csv(RAW_CSV)

    print(f"  fetching {PRIMARY_URL}")
    request = urllib.request.Request(PRIMARY_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        payload = response.read()

    archive = zipfile.ZipFile(io.BytesIO(payload))
    name = next(n for n in archive.namelist() if n.endswith(".csv"))
    frame = pd.read_csv(archive.open(name))

    rows, cols = frame.shape
    if rows != EXPECTED_RAW_ROWS or cols != EXPECTED_RAW_COLS:
        raise ValueError(
            f"unexpected shape {frame.shape}; "
            f"expected ({EXPECTED_RAW_ROWS}, {EXPECTED_RAW_COLS}). "
            "The upstream dataset may have changed."
        )

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RAW_CSV, index=False)
    print(f"[saved] {RAW_CSV}  shape={frame.shape}")
    return frame


def main() -> int:
    frame = download()
    print(f"\nRows: {len(frame):,}   Columns: {frame.shape[1]}")
    print(f"\nTarget balance ({TARGET}):")
    print(frame[TARGET].value_counts().rename({0: "No disease", 1: "Disease"}).to_string())

    zeros = {c: int((frame[c] == 0).sum()) for c in ("Cholesterol", "RestingBP")}
    print(f"\nPhysiologically impossible zeros (encoded missing): {zeros}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
