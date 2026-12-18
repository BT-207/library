# SYNTHETIC DATA — does not represent real library records.
# This script generates a simulated dataset for the Smart Library project.
# All patterns (occupancy curves, exam periods, holidays) are plausible assumptions
# and are NOT based on any real university's data.
#
# To customise for a real library, edit the CONFIG dict below.

import os
import math
import random
import pandas as pd
from datetime import date, timedelta

# ---------------------------------------------------------------------------
# CONFIG — change any value here to match your actual library
# ---------------------------------------------------------------------------
CONFIG = {
    # ----- Library capacity ------------------------------------------------
    "TOTAL_SEATS": 200,          # Total number of seats in the library

    # ----- Opening hours ---------------------------------------------------
    "WEEKDAY_OPEN": 8,           # First open hour on Monday–Friday (inclusive)
    "WEEKDAY_CLOSE": 22,         # Last open hour on Monday–Friday (inclusive)
    "WEEKEND_OPEN": 10,          # First open hour on Saturday–Sunday (inclusive)
    "WEEKEND_CLOSE": 18,         # Last open hour on Saturday–Sunday (inclusive)

    # ----- Simulation period -----------------------------------------------
    "START_DATE": date(2023, 1, 1),
    "END_DATE":   date(2024, 12, 31),

    # ----- Noise -----------------------------------------------------------
    "NOISE_STD": 15,             # Standard deviation of Gaussian noise (seats)

    # ----- Simulated academic calendar ------------------------------------
    # NOTE: These are SIMULATED assumptions, not a real university calendar.
    # Each entry is a (start_date, end_date) tuple (both inclusive).
    # Adjust these ranges to match your institution's actual term dates.
    "SEMESTERS": [
        # Year 1
        (date(2023, 1, 16), date(2023, 5, 5)),    # Spring semester 2023
        (date(2023, 9,  4), date(2023, 12, 15)),   # Autumn semester 2023
        # Year 2
        (date(2024, 1, 15), date(2024, 5, 3)),    # Spring semester 2024
        (date(2024, 9,  2), date(2024, 12, 13)),   # Autumn semester 2024
    ],

    # Exam weeks: subset of semester end — highest occupancy multiplier
    # Each entry is a (start_date, end_date) tuple (both inclusive).
    "EXAM_WEEKS": [
        (date(2023, 4, 24), date(2023, 5,  5)),
        (date(2023, 12, 4), date(2023, 12, 15)),
        (date(2024, 4, 22), date(2024, 5,  3)),
        (date(2024, 12, 2), date(2024, 12, 13)),
    ],

    # University holidays: library closed or very low occupancy
    # List of individual dates.
    "HOLIDAYS": [
        date(2023, 1,  2),  # New Year (observed)
        date(2023, 4,  7),  # Good Friday (simulated)
        date(2023, 4, 10),  # Easter Monday (simulated)
        date(2023, 5,  1),  # May Day
        date(2023, 8, 28),  # Summer bank holiday (simulated)
        date(2023, 12, 25), # Christmas Day
        date(2023, 12, 26), # Boxing Day
        date(2024, 1,  1),  # New Year's Day
        date(2024, 3, 29),  # Good Friday (simulated)
        date(2024, 4,  1),  # Easter Monday (simulated)
        date(2024, 5,  6),  # May bank holiday (simulated)
        date(2024, 8, 26),  # Summer bank holiday (simulated)
        date(2024, 12, 25), # Christmas Day
        date(2024, 12, 26), # Boxing Day
    ],
}
# ---------------------------------------------------------------------------


def _in_ranges(d: date, ranges: list) -> bool:
    """Return True if date d falls within any (start, end) range."""
    return any(start <= d <= end for start, end in ranges)


def _semester_week(d: date, semesters: list) -> int:
    """Return the week number within the current semester (1-based), or 0 if outside."""
    for start, end in semesters:
        if start <= d <= end:
            return (d - start).days // 7 + 1
    return 0


def _base_occupancy(hour: int, day_of_week: int, is_exam: bool,
                    is_holiday: bool, in_semester: bool,
                    total_seats: int) -> float:
    """
    Compute a base (noise-free) occupied seat count.

    Occupancy curve assumptions (simulated):
    - Peak hours: 10:00–13:00 and 14:00–17:00
    - Weekday occupancy is higher than weekend
    - Exam periods push occupancy close to capacity
    - Holidays have very low occupancy
    - Outside semester, occupancy is lower overall
    """

    if is_holiday:
        # Library open but very quiet on holidays
        base_ratio = 0.05
    elif is_exam:
        # Exam periods: near-capacity throughout the day
        if 8 <= hour <= 22:
            base_ratio = 0.70 + 0.20 * math.sin(math.pi * (hour - 8) / 14)
        else:
            base_ratio = 0.30
    elif in_semester:
        if day_of_week < 5:  # Weekday
            # Double-peak curve centred on 11:00 and 15:00
            morning_peak = math.exp(-0.5 * ((hour - 11) / 2.0) ** 2)
            afternoon_peak = math.exp(-0.5 * ((hour - 15) / 2.0) ** 2)
            base_ratio = 0.25 + 0.55 * max(morning_peak, afternoon_peak)
        else:  # Weekend
            peak = math.exp(-0.5 * ((hour - 13) / 2.5) ** 2)
            base_ratio = 0.10 + 0.35 * peak
    else:
        # Out-of-semester (summer / winter break)
        if day_of_week < 5:
            base_ratio = 0.08 + 0.20 * math.exp(-0.5 * ((hour - 12) / 3.0) ** 2)
        else:
            base_ratio = 0.04 + 0.10 * math.exp(-0.5 * ((hour - 13) / 3.0) ** 2)

    return base_ratio * total_seats


def generate_dataset(config: dict = CONFIG, seed: int = 42) -> pd.DataFrame:
    """
    Generate a simulated library occupancy dataset.

    Returns a DataFrame where each row is one hourly observation.
    """
    rng = random.Random(seed)

    total_seats = config["TOTAL_SEATS"]
    start_date  = config["START_DATE"]
    end_date    = config["END_DATE"]
    semesters   = config["SEMESTERS"]
    exam_weeks  = config["EXAM_WEEKS"]
    holidays    = set(config["HOLIDAYS"])
    noise_std   = config["NOISE_STD"]
    weekday_open  = config["WEEKDAY_OPEN"]
    weekday_close = config["WEEKDAY_CLOSE"]
    weekend_open  = config["WEEKEND_OPEN"]
    weekend_close = config["WEEKEND_CLOSE"]

    rows = []
    current_date = start_date

    while current_date <= end_date:
        dow = current_date.weekday()          # 0=Monday … 6=Sunday
        is_weekend = dow >= 5
        is_holiday = current_date in holidays
        is_exam    = _in_ranges(current_date, exam_weeks)
        in_semester = _in_ranges(current_date, semesters)
        sw         = _semester_week(current_date, semesters)

        open_hour  = weekend_open  if is_weekend else weekday_open
        close_hour = weekend_close if is_weekend else weekday_close

        for hour in range(open_hour, close_hour + 1):
            base = _base_occupancy(
                hour, dow, is_exam, is_holiday, in_semester, total_seats
            )
            # Add Gaussian noise, then round and clip
            noise = rng.gauss(0, noise_std)
            occupied = int(round(max(0, min(total_seats, base + noise))))
            available = total_seats - occupied

            timestamp = f"{current_date} {hour:02d}:00"

            rows.append({
                "timestamp":      timestamp,
                "hour":           hour,
                "day_of_week":    dow,
                "month":          current_date.month,
                "is_weekend":     int(is_weekend),
                "is_exam_period": int(is_exam),
                "is_holiday":     int(is_holiday),
                "semester_week":  sw,
                "total_seats":    total_seats,
                "occupied_seats": occupied,
                "available_seats": available,
            })

        current_date += timedelta(days=1)

    df = pd.DataFrame(rows)
    return df


def main():
    df = generate_dataset()

    # Create output directory if it doesn't exist
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "library_occupancy.csv")

    df.to_csv(out_path, index=False)

    # ---- Summary report ------------------------------------------------
    print("=" * 55)
    print("  Smart Library — Synthetic Dataset Generated")
    print("=" * 55)
    print(f"  Output file   : {os.path.abspath(out_path)}")
    print(f"  Total rows    : {len(df):,}")
    print(f"  Date range    : {df['timestamp'].iloc[0][:10]} to "
          f"{df['timestamp'].iloc[-1][:10]}")
    print(f"  Library capacity (TOTAL_SEATS) : {CONFIG['TOTAL_SEATS']} seats")
    print("-" * 55)
    print(f"  avg available_seats : {df['available_seats'].mean():.1f}")
    print(f"  min available_seats : {df['available_seats'].min()}")
    print(f"  max available_seats : {df['available_seats'].max()}")
    print(f"  exam period rows    : {df['is_exam_period'].sum():,}")
    print(f"  holiday rows        : {df['is_holiday'].sum():,}")
    print(f"  weekend rows        : {df['is_weekend'].sum():,}")
    print("-" * 55)
    print("  NOTE: This is SYNTHETIC data — not real library records.")
    print("=" * 55)


if __name__ == "__main__":
    main()
