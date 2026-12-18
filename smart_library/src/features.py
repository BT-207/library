# Smart Library – Feature Engineering
# Phase 3b: Add derived features that give the model stronger signals,
# then save the processed dataset ready for model training.
#
# New features added here:
#   is_peak_hour  — 1 if the hour falls in the two busy windows, else 0
#   hour_sin      — sine encoding of hour (cyclical: hour 23 ~ hour 0)
#   hour_cos      — cosine encoding of hour (cyclical)
#
# Why cyclical encoding?
#   Numerically, hour 23 and hour 0 are 23 apart, but on a clock they are
#   only 1 hour apart. Sine/cosine encoding wraps the hour around a circle
#   so the model understands that relationship.
#
# Run order: generate_data.py → preprocess.py → features.py

import os
import math
import pandas as pd

from preprocess import load_and_clean

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed_library_data.csv")

# Peak hour windows (both inclusive) — library is typically busiest here
PEAK_WINDOWS = [(9, 13), (14, 17)]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer new features from existing columns.
    No future data is used — every feature can be computed
    from the timestamp and calendar flags alone.
    """
    # ---- is_peak_hour --------------------------------------------------
    def _is_peak(hour: int) -> int:
        return int(any(lo <= hour <= hi for lo, hi in PEAK_WINDOWS))

    df["is_peak_hour"] = df["hour"].apply(_is_peak)
    print("  [OK] Added: is_peak_hour")

    # ---- Cyclical hour encoding ----------------------------------------
    df["hour_sin"] = df["hour"].apply(lambda h: round(math.sin(2 * math.pi * h / 24), 6))
    df["hour_cos"] = df["hour"].apply(lambda h: round(math.cos(2 * math.pi * h / 24), 6))
    print("  [OK] Added: hour_sin, hour_cos")

    return df


def build_processed_dataset() -> pd.DataFrame:
    """
    Full pipeline: clean → engineer features → save.
    Returns the final processed DataFrame.
    """
    print("=" * 55)
    print("  Smart Library — Feature Engineering")
    print("=" * 55)

    # Step 1: clean
    df = load_and_clean()

    # Step 2: add features
    print("\n  Engineering features...")
    df = add_features(df)

    # Step 3: final column report
    feature_cols = [c for c in df.columns
                    if c not in ("timestamp", "available_seats")]
    print(f"\n  Feature columns ({len(feature_cols)}):")
    for col in feature_cols:
        print(f"    {col}")
    print(f"\n  Target column  : available_seats")
    print(f"  Shape          : {df.shape}")

    # Step 4: save
    out_dir = os.path.dirname(OUTPUT_PATH)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n  Saved: {os.path.abspath(OUTPUT_PATH)}")
    print("=" * 55)

    return df


if __name__ == "__main__":
    build_processed_dataset()
