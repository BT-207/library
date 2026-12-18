# Smart Library – Prediction Script
# Phase 7: Accepts a date, hour and calendar flags, assembles the same
# feature vector used during training, and returns a predicted available-seat
# count. This module is imported by the Streamlit app (Phase 8).
#
# IMPORTANT: The feature assembly here must exactly mirror Phase 3 (features.py).
#   Same column names, same transformations, same order — enforced by loading
#   the saved feature_columns.pkl list and aligning the DataFrame to it.
#
# CLI usage:
#   python -X utf8 smart_library/src/predict.py
#   python -X utf8 smart_library/src/predict.py --date 2025-04-28 --hour 11
#                  --exam 1 --holiday 0

import os
import sys
import math
import argparse
import joblib
import pandas as pd
from datetime import date, datetime

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR      = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
MODEL_PATH    = os.path.join(MODELS_DIR, "random_forest_model.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")

# Academic calendar config — keep in sync with generate_data.py CONFIG
# These define which dates the app treats as exam periods or holidays.
# Edit here if you have a real university calendar.
_EXAM_WEEKS = [
    (date(2023, 4, 24), date(2023, 5,  5)),
    (date(2023, 12, 4), date(2023, 12, 15)),
    (date(2024, 4, 22), date(2024, 5,  3)),
    (date(2024, 12, 2), date(2024, 12, 13)),
    # Extend here for future years
    (date(2025, 4, 28), date(2025, 5,  9)),
    (date(2025, 12, 1), date(2025, 12, 12)),
]

_HOLIDAYS = {
    date(2023, 1,  2), date(2023, 4,  7), date(2023, 4, 10),
    date(2023, 5,  1), date(2023, 8, 28), date(2023, 12, 25), date(2023, 12, 26),
    date(2024, 1,  1), date(2024, 3, 29), date(2024, 4,  1),
    date(2024, 5,  6), date(2024, 8, 26), date(2024, 12, 25), date(2024, 12, 26),
    date(2025, 1,  1), date(2025, 4, 18), date(2025, 4, 21),
    date(2025, 5,  5), date(2025, 8, 25), date(2025, 12, 25), date(2025, 12, 26),
}

_SEMESTERS = [
    (date(2023, 1, 16), date(2023, 5,  5)),
    (date(2023, 9,  4), date(2023, 12, 15)),
    (date(2024, 1, 15), date(2024, 5,  3)),
    (date(2024, 9,  2), date(2024, 12, 13)),
    (date(2025, 1, 13), date(2025, 5,  2)),
    (date(2025, 9,  1), date(2025, 12, 12)),
]

PEAK_WINDOWS  = [(9, 13), (14, 17)]   # mirrors features.py


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------
def _in_ranges(d: date, ranges: list) -> bool:
    return any(start <= d <= end for start, end in ranges)


def _semester_week(d: date, semesters: list) -> int:
    for start, end in semesters:
        if start <= d <= end:
            return (d - start).days // 7 + 1
    return 0


# ---------------------------------------------------------------------------
# Core prediction function (imported by the Streamlit app)
# ---------------------------------------------------------------------------
_model        = None
_feature_cols = None


def _load_model():
    """Lazy-load model and feature columns once; cache in module globals."""
    global _model, _feature_cols
    if _model is None:
        _model        = joblib.load(MODEL_PATH)
        _feature_cols = joblib.load(FEATURES_PATH)


def predict(
    query_date: date,
    hour: int,
    is_exam_period: int = -1,   # -1 = auto-detect from calendar
    is_holiday: int     = -1,   # -1 = auto-detect from calendar
) -> dict:
    """
    Predict the number of available library seats for a given date and hour.

    Parameters
    ----------
    query_date     : date object (e.g. date(2025, 4, 28))
    hour           : integer 0–23
    is_exam_period : 0 or 1 (pass -1 to auto-detect from built-in calendar)
    is_holiday     : 0 or 1 (pass -1 to auto-detect from built-in calendar)

    Returns
    -------
    dict with keys:
        predicted_seats  — rounded integer prediction
        pct_available    — available seats as % of 200-seat capacity
        status           — "High availability" / "Moderate" / "Busy"
        features_used    — the feature dict sent to the model
    """
    _load_model()

    # Auto-detect calendar flags if not explicitly supplied
    if is_exam_period == -1:
        is_exam_period = int(_in_ranges(query_date, _EXAM_WEEKS))
    if is_holiday == -1:
        is_holiday = int(query_date in _HOLIDAYS)

    dow        = query_date.weekday()          # 0=Mon … 6=Sun
    is_weekend = int(dow >= 5)
    sw         = _semester_week(query_date, _SEMESTERS)

    is_peak = int(any(lo <= hour <= hi for lo, hi in PEAK_WINDOWS))
    hour_sin = round(math.sin(2 * math.pi * hour / 24), 6)
    hour_cos = round(math.cos(2 * math.pi * hour / 24), 6)

    features = {
        "hour":           hour,
        "day_of_week":    dow,
        "month":          query_date.month,
        "is_weekend":     is_weekend,
        "is_exam_period": is_exam_period,
        "is_holiday":     is_holiday,
        "semester_week":  sw,
        "is_peak_hour":   is_peak,
        "hour_sin":       hour_sin,
        "hour_cos":       hour_cos,
    }

    # Build a single-row DataFrame aligned to the saved feature column order
    row = pd.DataFrame([features])[_feature_cols]
    raw_pred = _model.predict(row)[0]

    # Clip to [0, 200] and round to nearest integer
    predicted_seats = int(round(max(0, min(200, raw_pred))))
    pct_available   = round(predicted_seats / 200 * 100, 1)

    if pct_available > 60:
        status = "High availability"
    elif pct_available >= 30:
        status = "Moderate"
    else:
        status = "Busy"

    return {
        "predicted_seats": predicted_seats,
        "pct_available":   pct_available,
        "status":          status,
        "features_used":   features,
    }


def predict_full_day(query_date: date, is_exam_period: int = -1,
                     is_holiday: int = -1,
                     open_hour: int = 8, close_hour: int = 22) -> list:
    """
    Return a list of predictions for every opening hour of query_date.
    Used by the Streamlit app to draw the full-day line chart.
    """
    return [
        {"hour": h, **predict(query_date, h, is_exam_period, is_holiday)}
        for h in range(open_hour, close_hour + 1)
    ]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def _parse_args():
    parser = argparse.ArgumentParser(
        description="Predict library seat availability for a given date and hour."
    )
    parser.add_argument("--date",    default=str(date.today()),
                        help="Date in YYYY-MM-DD format (default: today)")
    parser.add_argument("--hour",    type=int, default=datetime.now().hour,
                        help="Hour of day 0-23 (default: current hour)")
    parser.add_argument("--exam",    type=int, default=-1, choices=[-1, 0, 1],
                        help="Is exam period? 1=yes 0=no -1=auto (default: -1)")
    parser.add_argument("--holiday", type=int, default=-1, choices=[-1, 0, 1],
                        help="Is holiday? 1=yes 0=no -1=auto (default: -1)")
    return parser.parse_args()


def main():
    args  = _parse_args()
    qdate = datetime.strptime(args.date, "%Y-%m-%d").date()

    result = predict(qdate, args.hour, args.exam, args.holiday)

    print("=" * 50)
    print("  Smart Library — Seat Availability Prediction")
    print("=" * 50)
    print(f"  Date    : {qdate}  ({qdate.strftime('%A')})")
    print(f"  Hour    : {args.hour:02d}:00")
    print(f"  Result  : {result['predicted_seats']} seats available "
          f"({result['pct_available']}%)")
    print(f"  Status  : {result['status']}")
    print()
    print("  Features used:")
    for k, v in result["features_used"].items():
        print(f"    {k:<20} {v}")
    print("=" * 50)


if __name__ == "__main__":
    main()
