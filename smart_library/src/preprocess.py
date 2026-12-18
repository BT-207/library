# Smart Library – Data Preprocessing
# Phase 3a: Load the raw dataset, verify data quality, and drop columns that
# would cause data leakage before passing the data to feature engineering.
#
# LEAKAGE PREVENTION:
#   'occupied_seats' and 'total_seats' are dropped here.
#   The model must never see occupied_seats — it is derived directly from
#   available_seats (the target), so including it would let the model
#   "cheat" and would be useless in a real prediction scenario.
#
# Run order: generate_data.py → explore_data.py → preprocess.py → features.py

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..")
INPUT_PATH = os.path.join(BASE_DIR, "data", "library_occupancy.csv")

# Columns that must be dropped to prevent leakage
LEAKAGE_COLUMNS = ["occupied_seats", "total_seats"]

# The target column — kept in the dataframe but never used as a feature
TARGET_COLUMN = "available_seats"


def load_and_clean(path: str = INPUT_PATH) -> pd.DataFrame:
    """
    Load the raw CSV, enforce correct dtypes, check for nulls/anomalies,
    and drop leakage columns.

    Returns a clean DataFrame ready for feature engineering.
    """
    df = pd.read_csv(path, parse_dates=["timestamp"])

    # ---- 1. Null check -------------------------------------------------
    null_counts = df.isnull().sum()
    if null_counts.any():
        print("  [WARNING] Null values found — dropping affected rows:")
        print(null_counts[null_counts > 0])
        df = df.dropna()
    else:
        print("  [OK] No null values found.")

    # ---- 2. dtype enforcement ------------------------------------------
    int_cols = [
        "hour", "day_of_week", "month", "is_weekend",
        "is_exam_period", "is_holiday", "semester_week",
        "total_seats", "occupied_seats", "available_seats",
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)
    print("  [OK] dtypes enforced.")

    # ---- 3. Range checks -----------------------------------------------
    assert df["hour"].between(0, 23).all(), "hour out of range [0,23]"
    assert df["day_of_week"].between(0, 6).all(), "day_of_week out of range [0,6]"
    assert df["month"].between(1, 12).all(), "month out of range [1,12]"
    assert (df["available_seats"] >= 0).all(), "negative available_seats found"
    assert (df["available_seats"] <= df["total_seats"]).all(), \
        "available_seats exceeds total_seats"
    print("  [OK] Range checks passed.")

    # ---- 4. Sort chronologically (required for time-series split) ------
    df = df.sort_values("timestamp").reset_index(drop=True)
    print("  [OK] Data sorted chronologically.")

    # ---- 5. Drop leakage columns ---------------------------------------
    df = df.drop(columns=LEAKAGE_COLUMNS)
    print(f"  [OK] Leakage columns dropped: {LEAKAGE_COLUMNS}")
    print(f"  Remaining columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    print("=" * 55)
    print("  Smart Library — Preprocessing")
    print("=" * 55)
    df = load_and_clean()
    print(f"\n  Shape after cleaning: {df.shape}")
    print("=" * 55)
