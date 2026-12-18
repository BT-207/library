# Smart Library – Model Training
# Phase 4: Train a Random Forest Regressor on the processed dataset and save
# the trained model and feature column list for use in evaluation and the app.
#
# KEY DESIGN DECISIONS:
#   1. Chronological split — data is sorted by timestamp and split at the 80th
#      percentile row index. The model trains on the PAST and is tested on the
#      FUTURE. Using a random split on time-series data would leak future
#      patterns into training and produce falsely optimistic results.
#
#   2. 'timestamp' is excluded from features — it is a row identifier, not a
#      learnable signal. The model must work from calendar features alone.
#
#   3. The feature column list is saved alongside the model so that the
#      prediction script and Streamlit app always use exactly the same columns
#      in exactly the same order.
#
# Run order: features.py → train_model.py

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Add src/ to path so we can import features.py
sys.path.insert(0, os.path.dirname(__file__))
from features import build_processed_dataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR      = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH     = os.path.join(BASE_DIR, "data", "processed_library_data.csv")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
MODEL_PATH    = os.path.join(MODELS_DIR, "random_forest_model.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")
TEST_SET_PATH = os.path.join(MODELS_DIR, "test_set.pkl")   # saved for Phase 5

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_RATIO    = 0.80          # first 80% of rows = train, last 20% = test
TARGET_COLUMN  = "available_seats"
EXCLUDE_COLS   = {"timestamp", TARGET_COLUMN}   # never used as features

RF_PARAMS = {
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs":       -1,         # use all available CPU cores
}


def load_data(path: str) -> pd.DataFrame:
    """Load the processed dataset; re-generate it if not found."""
    if not os.path.exists(path):
        print("  Processed dataset not found — running feature engineering...")
        build_processed_dataset()
    df = pd.read_csv(path, parse_dates=["timestamp"])
    # Ensure chronological order (preprocess.py sorts, but be defensive)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def chronological_split(df: pd.DataFrame, train_ratio: float = TRAIN_RATIO):
    """
    Split the DataFrame into train and test sets by row position.
    Earlier rows → train.  Later rows → test.
    This preserves the time ordering required for a valid time-series evaluation.
    """
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()
    return train, test


def train(df: pd.DataFrame):
    """
    Train a RandomForestRegressor and return (model, feature_columns).
    """
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]

    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X, y)

    return model, feature_cols


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 55)
    print("  Smart Library — Model Training")
    print("=" * 55)

    # 1. Load
    df = load_data(DATA_PATH)
    print(f"\n  Loaded: {len(df):,} rows")
    print(f"  Date range: {df['timestamp'].iloc[0].date()} to "
          f"{df['timestamp'].iloc[-1].date()}")

    # 2. Split
    train_df, test_df = chronological_split(df)
    split_date = test_df["timestamp"].iloc[0].date()
    print(f"\n  Train rows : {len(train_df):,}  "
          f"({df['timestamp'].iloc[0].date()} to "
          f"{train_df['timestamp'].iloc[-1].date()})")
    print(f"  Test rows  : {len(test_df):,}  "
          f"({split_date} to {df['timestamp'].iloc[-1].date()})")

    # 3. Train
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    print(f"\n  Training RandomForestRegressor on {len(feature_cols)} features...")
    print(f"  Features: {feature_cols}")

    model, feature_cols = train(train_df)
    print("  Training complete.")

    # 4. Save model
    joblib.dump(model, MODEL_PATH)
    print(f"\n  Model saved  : {os.path.abspath(MODEL_PATH)}")

    # 5. Save feature column list
    joblib.dump(feature_cols, FEATURES_PATH)
    print(f"  Features saved: {os.path.abspath(FEATURES_PATH)}")

    # 6. Save test set (used by evaluate_model.py)
    joblib.dump(test_df, TEST_SET_PATH)
    print(f"  Test set saved: {os.path.abspath(TEST_SET_PATH)}")

    print("\n  Next step: run evaluate_model.py (Phase 5)")
    print("=" * 55)


if __name__ == "__main__":
    main()
