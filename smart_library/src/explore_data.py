# Smart Library – Exploratory Data Analysis
# Phase 2: Load the synthetic dataset and produce visualizations that reveal
# occupancy patterns. Run this script after generate_data.py.
#
# Output: console summary + 4 plots saved to data/plots/

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "library_occupancy.csv")
PLOT_DIR  = os.path.join(BASE_DIR, "data", "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

# Style shared across all plots
sns.set_theme(style="whitegrid", palette="muted")
FIGSIZE = (10, 5)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


# ---------------------------------------------------------------------------
# 1. Console summary
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("  Smart Library — EDA Summary")
    print("=" * 60)
    print(f"\n  Shape      : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Date range : {df['timestamp'].min().date()} to "
          f"{df['timestamp'].max().date()}")
    print("\n  Column dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"    {col:<20} {dtype}")
    print("\n  Missing values per column:")
    nulls = df.isnull().sum()
    for col, n in nulls.items():
        flag = "  <-- MISSING" if n > 0 else ""
        print(f"    {col:<20} {n}{flag}")
    print("\n  Descriptive statistics (available_seats):")
    stats = df["available_seats"].describe()
    for k, v in stats.items():
        print(f"    {k:<8} {v:.2f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Plot 1 — Average available seats by hour of day
# ---------------------------------------------------------------------------
def plot_by_hour(df: pd.DataFrame, out_dir: str) -> None:
    hourly = df.groupby("hour")["available_seats"].mean().reset_index()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(hourly["hour"], hourly["available_seats"],
            marker="o", linewidth=2, color="#3b82d4")
    ax.axhline(100, color="grey", linestyle="--", linewidth=0.8,
               label="50% capacity (100 seats)")
    ax.set_title("Average Available Seats by Hour of Day", fontsize=14)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Available Seats")
    ax.set_xticks(hourly["hour"])
    ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "plot1_by_hour.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 2 — Average available seats by day of week
# ---------------------------------------------------------------------------
def plot_by_day(df: pd.DataFrame, out_dir: str) -> None:
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily = df.groupby("day_of_week")["available_seats"].mean().reset_index()
    daily["day_name"] = daily["day_of_week"].map(lambda d: day_names[d])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.bar(daily["day_name"], daily["available_seats"],
                  color=["#3b82d4"] * 5 + ["#7c5cd8"] * 2)
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.axhline(100, color="grey", linestyle="--", linewidth=0.8,
               label="50% capacity")
    ax.set_title("Average Available Seats by Day of Week", fontsize=14)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Available Seats")
    ax.set_ylim(0, 200)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "plot2_by_day.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 3 — Exam period vs normal vs out-of-semester (box plot)
# ---------------------------------------------------------------------------
def plot_exam_vs_normal(df: pd.DataFrame, out_dir: str) -> None:
    def label(row):
        if row["is_exam_period"] == 1:
            return "Exam Period"
        if row["semester_week"] > 0:
            return "Normal Semester"
        return "Out of Semester"

    df2 = df.copy()
    df2["Period"] = df2.apply(label, axis=1)

    order = ["Exam Period", "Normal Semester", "Out of Semester"]
    palette = {"Exam Period": "#e74c3c",
               "Normal Semester": "#3b82d4",
               "Out of Semester": "#27ae60"}

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.boxplot(data=df2, x="Period", y="available_seats",
                order=order, hue="Period", palette=palette,
                legend=False, ax=ax, width=0.5)
    ax.set_title("Available Seats: Exam Period vs Normal Semester vs Out of Semester",
                 fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Available Seats")
    ax.set_ylim(0, 220)
    fig.tight_layout()
    path = os.path.join(out_dir, "plot3_exam_vs_normal.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 4 — Two-week time-series sample
# ---------------------------------------------------------------------------
def plot_time_series_sample(df: pd.DataFrame, out_dir: str) -> None:
    # Pick the first two full weeks of the first exam period for variety
    sample_start = pd.Timestamp("2023-04-24")
    sample_end   = pd.Timestamp("2023-05-07")
    sample = df[(df["timestamp"] >= sample_start) &
                (df["timestamp"] <= sample_end)].copy()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sample["timestamp"], sample["available_seats"],
            linewidth=1.5, color="#3b82d4")
    ax.fill_between(sample["timestamp"], sample["available_seats"],
                    alpha=0.15, color="#3b82d4")
    ax.axhline(100, color="grey", linestyle="--", linewidth=0.8,
               label="50% capacity (100 seats)")
    ax.set_title("Available Seats — 2-Week Sample (Exam Period)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Available Seats")
    ax.set_ylim(0, 220)
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    path = os.path.join(out_dir, "plot4_time_series_sample.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data(DATA_PATH)

    print_summary(df)

    print("\n  Generating plots...")
    plot_by_hour(df, PLOT_DIR)
    plot_by_day(df, PLOT_DIR)
    plot_exam_vs_normal(df, PLOT_DIR)
    plot_time_series_sample(df, PLOT_DIR)

    print("\n  EDA complete. All plots saved to:", os.path.abspath(PLOT_DIR))


if __name__ == "__main__":
    main()
