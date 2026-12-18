# Smart Library – AI-Powered Seat Availability Prediction System

> **Dataset notice:** This project uses a **synthetic (simulated) dataset**.
> No real university library occupancy data was freely available at the time of
> development. All occupancy patterns are plausible assumptions, not empirical
> records. See the [Limitations](#limitations) section for details.

---

## Overview

This system predicts the number of available seats in a university library at
any given hour, based on the time of day, day of the week, and academic
calendar context (exam period, holiday, semester week).

A **Random Forest Regressor** was trained on two years of simulated hourly
occupancy data. Students can query predictions through an interactive
**Streamlit web application** without any technical knowledge.

**Model performance (on held-out test data):**

| Metric | Value |
|--------|-------|
| MAE    | 13.94 seats (~7% of capacity) |
| RMSE   | 17.34 seats |
| R²     | 0.8976 (explains ~90% of variance) |

---

## Project Structure

```
smart_library/
├── data/
│   ├── library_occupancy.csv        ← raw synthetic dataset (generated)
│   ├── processed_library_data.csv   ← cleaned + feature-engineered dataset
│   └── plots/                       ← EDA and evaluation charts
├── models/
│   ├── random_forest_model.pkl      ← trained Random Forest model
│   ├── feature_columns.pkl          ← ordered feature list (used by app)
│   └── test_set.pkl                 ← held-out test rows for evaluation
├── src/
│   ├── generate_data.py             ← Step 1: generate synthetic dataset
│   ├── explore_data.py              ← Step 2: EDA and visualisations
│   ├── preprocess.py                ← Step 3: cleaning (used by features.py)
│   ├── features.py                  ← Step 3: feature engineering
│   ├── train_model.py               ← Step 4: model training
│   ├── evaluate_model.py            ← Step 5: MAE / RMSE / R² evaluation
│   └── predict.py                   ← Step 6: prediction function + CLI
├── app/
│   └── streamlit_app.py             ← Step 7: interactive web application
├── requirements.txt                 ← Python package dependencies
└── README.md                        ← this file
```

---

## Setup

### Requirements

- **Python 3.9 or later** — download from https://www.python.org/downloads/
- **pip** — comes bundled with Python

Check your Python version:
```bash
python --version
```

### Install dependencies

From inside the `smart_library/` folder (or the folder that contains
`requirements.txt`):

```bash
pip install -r requirements.txt
```

This installs: pandas, numpy, scikit-learn, matplotlib, seaborn, streamlit,
and joblib.

---

## Run Order

Run each script **in this exact order**, from the `tennis_predictor/` root
folder (the folder that contains `smart_library/`).

> **Windows users:** Add `-X utf8` to avoid encoding errors, as shown below.

---

### Step 1 — Generate the synthetic dataset

```bash
python -X utf8 smart_library/src/generate_data.py
```

**What it does:** Creates `data/library_occupancy.csv` — 9,711 rows of
simulated hourly library occupancy across two years (2023–2024).

**Expected output:**
```
Total rows    : 9,711
Date range    : 2023-01-01 to 2024-12-31
```

---

### Step 2 — Explore the data *(optional)*

```bash
python -X utf8 smart_library/src/explore_data.py
```

**What it does:** Prints a data summary and saves 4 charts to
`data/plots/`:
- Average available seats by hour of day
- Average available seats by day of week
- Exam period vs normal vs out-of-semester (box plot)
- 2-week time-series sample

---

### Step 3 — Clean and engineer features

```bash
python -X utf8 smart_library/src/features.py
```

**What it does:** Loads the raw CSV, removes columns that would cause data
leakage (`occupied_seats`, `total_seats`), adds three new features
(`is_peak_hour`, `hour_sin`, `hour_cos`), and saves
`data/processed_library_data.csv`.

**Expected output:**
```
[OK] Leakage columns dropped: ['occupied_seats', 'total_seats']
Shape : (9711, 12)
```

---

### Step 4 — Train the model

```bash
python -X utf8 smart_library/src/train_model.py
```

**What it does:** Splits the data chronologically (oldest 80% = train,
newest 20% = test), trains a Random Forest Regressor, and saves
`models/random_forest_model.pkl` and `models/feature_columns.pkl`.

**Expected output:**
```
Train rows : 7,768  (2023-01-01 to 2024-08-07)
Test rows  : 1,943  (2024-08-07 to 2024-12-31)
Training complete.
```

---

### Step 5 — Evaluate the model

```bash
python -X utf8 smart_library/src/evaluate_model.py
```

**What it does:** Loads the trained model and test set, computes MAE, RMSE
and R², prints a plain-language interpretation, and saves 2 evaluation
charts to `data/plots/`.

**Expected output:**
```
MAE   : 13.94 seats
RMSE  : 17.34 seats
R²    : 0.8976
```

---

### Step 6 — Test a single prediction *(optional)*

```bash
python -X utf8 smart_library/src/predict.py --date 2025-04-28 --hour 11 --exam 1
```

Flags:
- `--date`    Date in `YYYY-MM-DD` format (default: today)
- `--hour`    Hour 0–23 (default: current hour)
- `--exam`    `1` = exam period, `0` = not, `-1` = auto-detect (default)
- `--holiday` `1` = holiday, `0` = not, `-1` = auto-detect (default)

---

### Step 7 — Launch the Streamlit web app

```bash
python -m streamlit run smart_library/app/streamlit_app.py
```

Then open your browser at: **http://localhost:8501**

**What you will see:**
- A date picker and hour slider
- Exam period and university holiday checkboxes
- A colour-coded prediction result (🟢 green / 🟡 amber / 🔴 red)
- An occupancy progress bar
- A line chart showing predicted availability for every hour of the day
- Quietest and busiest hour summaries
- An expandable panel showing the exact features sent to the model

To stop the app, press `Ctrl + C` in the terminal.

---

## Configuring for a Real Library

All key settings live in a single `CONFIG` dictionary at the top of
`src/generate_data.py`. To adapt the project for a real library:

| Setting | Default | How to change |
|---------|---------|---------------|
| Total seats | 200 | Edit `TOTAL_SEATS` in `CONFIG` |
| Weekday opening hours | 08:00–22:00 | Edit `WEEKDAY_OPEN` / `WEEKDAY_CLOSE` |
| Weekend opening hours | 10:00–18:00 | Edit `WEEKEND_OPEN` / `WEEKEND_CLOSE` |
| Semester dates | Simulated 2023–2024 | Edit `SEMESTERS` list |
| Exam weeks | Simulated | Edit `EXAM_WEEKS` list |
| Holidays | Simulated UK bank holidays | Edit `HOLIDAYS` list |

After editing `CONFIG`, re-run all steps from Step 1 to retrain the model
on the new settings.

---

## Leakage Prevention Checklist

Data leakage occurs when information that would not be available at prediction
time is accidentally included during training. The following checks were
verified against the actual source code:

- [x] **`occupied_seats` dropped before training**
  `preprocess.py:71` — `df.drop(columns=["occupied_seats", "total_seats"])`.
  `occupied_seats = total_seats − available_seats`, so using it as a feature
  would let the model trivially learn the answer — useless in practice.

- [x] **`total_seats` dropped before training**
  Also dropped at `preprocess.py:71`. Including it alongside `available_seats`
  would implicitly encode `occupied_seats`.

- [x] **Train/test split is chronological, not random**
  `train_model.py:71-73` — data sorted by `timestamp`, split at the 80th
  percentile row index. The model trains on past data only and is tested on
  future data it has never seen.

- [x] **All engineered features computable from the timestamp alone**
  `features.py:36` — `is_peak_hour`, `hour_sin`, `hour_cos` are derived from
  the `hour` column only. No other row or future data is referenced.

- [x] **`timestamp` column excluded from model features**
  `train_model.py:45` — `EXCLUDE_COLS = {"timestamp", "available_seats"}`.

- [x] **Feature column list saved and reloaded consistently**
  `feature_columns.pkl` is saved during training and reloaded by both
  `predict.py` and `streamlit_app.py`, ensuring the app always sends features
  in the exact same order and with the exact same names as training.

---

## Limitations

1. **Synthetic data** — Occupancy patterns were designed from plausible
   assumptions about university library behaviour. They are not based on real
   sensor measurements or booking records. A model retrained on actual data
   would be needed before real deployment.

2. **Fixed 200-seat capacity** — The capacity is configurable but assumed
   constant. Real libraries may open sections at different times.

3. **No external factors** — Weather, coursework deadlines, and special events
   are not modelled.

4. **Academic calendar is simulated** — Semester dates, exam weeks, and
   holidays are illustrative. Accuracy improves with a real institution's
   calendar.

5. **Local deployment only** — The app runs on your own computer. Sharing it
   publicly requires additional configuration (e.g. Streamlit Community Cloud).

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'pandas'` | Run `pip install -r requirements.txt` first |
| `FileNotFoundError: library_occupancy.csv` | Run `generate_data.py` before any other script |
| `FileNotFoundError: random_forest_model.pkl` | Run `train_model.py` before `evaluate_model.py` or the app |
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install streamlit` |
| Streamlit command not found | Use `python -m streamlit run ...` instead of `streamlit run ...` |
| Port 8501 already in use | Add `--server.port 8502` to the streamlit command |
| Unicode/encoding errors on Windows | Add `-X utf8` flag: `python -X utf8 script.py` |
| Predictions seem wrong after editing CONFIG | Re-run all steps from Step 1 to retrain the model |

---

## Technology Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.9+ | Core language |
| pandas | 3.1.2 | Data loading and manipulation |
| NumPy | 2.5.5 | Numerical operations |
| scikit-learn | 1.9.1 | Random Forest model, evaluation metrics |
| Matplotlib | 3.11.2 | Visualisations |
| Seaborn | 0.13.2 | Statistical chart styling |
| Streamlit | 1.68.0 | Interactive web application |
| joblib | 1.6.0 | Model serialisation |
