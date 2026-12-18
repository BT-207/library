# Smart Library – Streamlit Web Application (Redesigned Dashboard)
#
# Launch with:
#   python -m streamlit run smart_library/app/streamlit_app.py
#
# All ML prediction logic is unchanged — only the layout and visual design
# have been updated. The Random Forest model, predict() and predict_full_day()
# are used exactly as before.

import sys
import os
import random

_SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(_SRC_DIR))

import streamlit as st
import pandas as pd
from datetime import date

from predict import predict, predict_full_day, _load_model

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Library",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Global CSS — light dashboard styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ── Page background ─────────────────────────────────── */
[data-testid="stAppViewContainer"] {
    background-color: #f0f2f6;
}

/* ── Force dark text on the main content area ───────── */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] div,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] li {
    color: #1a1a2e;
}

/* ── Headings — charcoal black ───────────────────────── */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {
    color: #111827 !important;
    font-weight: 700;
}

/* ── Markdown body text ──────────────────────────────── */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] li {
    color: #1f2937 !important;
}

/* ── Metric cards ────────────────────────────────────── */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.10);
}
/* Metric label */
div[data-testid="metric-container"] label,
div[data-testid="metric-container"] [data-testid="stMetricLabel"] p {
    color: #374151 !important;
    font-weight: 600;
    font-size: 0.85rem;
}
/* Metric value (the big number) */
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #111827 !important;
    font-weight: 700;
}
/* Metric delta */
div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    color: #374151 !important;
}

/* ── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #ffffff;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #1f2937 !important;
}
[data-testid="stSidebar"] .stCaption p {
    color: #4b5563 !important;
}

/* ── Widget labels (inputs, sliders, checkboxes) ─────── */
.stDateInput label,
.stSlider label,
.stCheckbox label,
.stRadio label,
div[data-testid="stWidgetLabel"] p {
    color: #1f2937 !important;
    font-weight: 500;
}

/* ── Expander header ─────────────────────────────────── */
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
    color: #1f2937 !important;
    font-weight: 600;
}

/* ── Progress bar text ───────────────────────────────── */
[data-testid="stProgress"] p {
    color: #374151 !important;
}

/* ── Caption / footer ────────────────────────────────── */
.stCaption p,
[data-testid="stCaptionContainer"] p {
    color: #4b5563 !important;
}

/* ── Divider ─────────────────────────────────────────── */
hr {
    border-color: #d1d5db;
}

/* ── Section card wrapper ────────────────────────────── */
.card {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 20px 24px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    margin-bottom: 16px;
    color: #1f2937;
}

/* ── Simulated data notice ───────────────────────────── */
.sim-notice {
    font-size: 0.78rem;
    color: #555e6e !important;
    font-style: italic;
}

/* ── Legend text ─────────────────────────────────────── */
.legend-text {
    color: #1f2937;
    font-size: 0.9rem;
}

/* ── Legend dot ──────────────────────────────────────── */
.dot {
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 3px;
    margin-right: 6px;
    vertical-align: middle;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load model once (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_once():
    _load_model()

load_model_once()

# ---------------------------------------------------------------------------
# Sidebar — navigation + info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("# 📚")
    st.title("Smart Library")
    st.caption("AI-Powered Seat Availability")
    st.divider()

    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "🔮 Seat Prediction", "📈 Hourly Forecast"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**About**")
    st.markdown(
        "Predictions use a Random Forest model trained on two years of "
        "simulated occupancy data. The model uses time of day, day of week, "
        "and academic calendar context."
    )
    st.divider()
    st.caption("Smart Library · v2.0 · Built with Scikit-learn & Streamlit")

# ---------------------------------------------------------------------------
# Shared inputs — always computed so all pages stay in sync
# ---------------------------------------------------------------------------
# We place inputs inside a collapsed expander on non-prediction pages,
# or in the main panel on the prediction page.

# Defaults
_today   = date.today()
_def_hour = 11

# Use session state to persist inputs across page switches
if "query_date" not in st.session_state:
    st.session_state.query_date = _today
if "hour" not in st.session_state:
    st.session_state.hour = _def_hour
if "is_exam" not in st.session_state:
    st.session_state.is_exam = False
if "is_holiday" not in st.session_state:
    st.session_state.is_holiday = False

# ---------------------------------------------------------------------------
# Run prediction (always, so all pages can use the result)
# ---------------------------------------------------------------------------
result = predict(
    query_date=st.session_state.query_date,
    hour=st.session_state.hour,
    is_exam_period=int(st.session_state.is_exam),
    is_holiday=int(st.session_state.is_holiday),
)

seats  = result["predicted_seats"]
pct    = result["pct_available"]
status = result["status"]
TOTAL  = 200

occupied = TOTAL - seats

# Status colour
if status == "High availability":
    status_color = "#27ae60"
    status_icon  = "🟢"
elif status == "Moderate":
    status_color = "#f39c12"
    status_icon  = "🟡"
else:
    status_color = "#e74c3c"
    status_icon  = "🔴"

# ---------------------------------------------------------------------------
# Simulated bookings — fixed seed so it doesn't change on every re-run
# NOTE: This is NOT real booking data. Labelled clearly wherever displayed.
# ---------------------------------------------------------------------------
_rng = random.Random(42 + st.session_state.query_date.toordinal())
simulated_bookings = _rng.randint(15, 60)

# ---------------------------------------------------------------------------
# Simulated reserved seats — 5% of total, fixed per date
# ---------------------------------------------------------------------------
RESERVED_COUNT = 10   # 5% of 200
_rng2 = random.Random(99 + st.session_state.query_date.toordinal())
all_seats = list(range(TOTAL))
reserved_seats = set(_rng2.sample(all_seats, RESERVED_COUNT))

# Remaining non-reserved seats split into available / occupied
non_reserved = [s for s in all_seats if s not in reserved_seats]
available_seats_set = set(non_reserved[:seats])
occupied_seats_set  = set(non_reserved[seats:])


# ===========================================================================
# PAGE: DASHBOARD
# ===========================================================================
if page == "📊 Dashboard":
    st.markdown("## 📊 Dashboard")
    st.markdown(
        f"Showing predictions for **{st.session_state.query_date.strftime('%A, %d %B %Y')}** "
        f"at **{st.session_state.hour:02d}:00**"
    )

    # Quick-change inputs at the top of dashboard
    with st.expander("⚙️ Change date / time", expanded=False):
        dc1, dc2, dc3, dc4 = st.columns(4)
        with dc1:
            st.session_state.query_date = st.date_input(
                "Date", value=st.session_state.query_date,
                min_value=date(2023, 1, 1), max_value=date(2026, 12, 31),
                key="dash_date"
            )
        with dc2:
            st.session_state.hour = st.slider(
                "Hour", 8, 22, st.session_state.hour, format="%d:00", key="dash_hour"
            )
        with dc3:
            st.session_state.is_exam = st.checkbox(
                "Exam period", value=st.session_state.is_exam, key="dash_exam"
            )
        with dc4:
            st.session_state.is_holiday = st.checkbox(
                "University holiday", value=st.session_state.is_holiday, key="dash_hol"
            )

    st.markdown("---")

    # --- Metric cards row ---
    st.markdown("### Library at a Glance")
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric(label="🏛️ Total Library Seats", value=TOTAL)

    with m2:
        delta_label = f"{'+' if seats > 100 else ''}{seats - 100} vs 50% capacity"
        st.metric(
            label=f"{status_icon} Predicted Available",
            value=seats,
            delta=delta_label,
            delta_color="normal",
        )

    with m3:
        st.metric(
            label="📋 Today's Bookings",
            value=simulated_bookings,
            help="Simulated figure — not connected to real booking records.",
        )
        st.markdown('<p class="sim-notice">ℹ️ Simulated data</p>', unsafe_allow_html=True)

    with m4:
        pct_delta = f"{'+' if pct > 50 else ''}{round(pct - 50, 1)}% vs 50%"
        st.metric(
            label="📊 Availability",
            value=f"{pct}%",
            delta=pct_delta,
            delta_color="normal",
        )

    st.markdown("---")

    # --- Seat grid ---
    st.markdown("### 🪑 Seat Availability Overview")
    st.markdown(
        '<p class="sim-notice">'
        'ℹ️ Seat positions are illustrative. Colours reflect AI predictions, '
        'not real-time sensor data. Reserved seats are simulated.'
        '</p>',
        unsafe_allow_html=True,
    )

    # Legend
    legend_html = """
    <div style="display:flex; gap:24px; margin:10px 0 16px 0; flex-wrap:wrap; color:#1f2937; font-size:0.9rem;">
        <span style="color:#1f2937;"><span class="dot" style="background:#27ae60;"></span> Available (AI predicted)</span>
        <span style="color:#1f2937;"><span class="dot" style="background:#e74c3c;"></span> Occupied (AI predicted)</span>
        <span style="color:#1f2937;"><span class="dot" style="background:#f39c12;"></span> Reserved <em>(simulated)</em></span>
    </div>
    """
    st.markdown(legend_html, unsafe_allow_html=True)

    # Build grid HTML — 20 columns × 10 rows = 200 seats
    COLS = 20
    grid_html = '<div style="display:grid; grid-template-columns: repeat(20, 28px); gap:4px; margin-bottom:12px;">'
    for i in range(TOTAL):
        if i in reserved_seats:
            color = "#f39c12"
            title = f"Seat {i+1}: Reserved (simulated)"
        elif i in available_seats_set:
            color = "#27ae60"
            title = f"Seat {i+1}: Available"
        else:
            color = "#e74c3c"
            title = f"Seat {i+1}: Occupied"
        grid_html += (
            f'<div title="{title}" style="'
            f'width:24px; height:24px; border-radius:4px; '
            f'background-color:{color}; opacity:0.85;'
            f'"></div>'
        )
    grid_html += "</div>"
    st.markdown(grid_html, unsafe_allow_html=True)

    # Summary row below grid
    g1, g2, g3 = st.columns(3)
    g1.markdown(f"🟢 **{len(available_seats_set)}** available")
    g2.markdown(f"🔴 **{len(occupied_seats_set)}** occupied")
    g3.markdown(f"🟡 **{RESERVED_COUNT}** reserved *(simulated)*")


# ===========================================================================
# PAGE: SEAT PREDICTION
# ===========================================================================
elif page == "🔮 Seat Prediction":
    st.markdown("## 🔮 AI Seat Availability Prediction")
    st.markdown("Select a date and time to get a seat availability forecast.")

    # Inputs
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.query_date = st.date_input(
            "Date",
            value=st.session_state.query_date,
            min_value=date(2023, 1, 1),
            max_value=date(2026, 12, 31),
            key="pred_date",
        )
    with col2:
        st.session_state.hour = st.slider(
            "Hour of day", min_value=8, max_value=22,
            value=st.session_state.hour, format="%d:00", key="pred_hour"
        )

    col3, col4 = st.columns(2)
    with col3:
        st.session_state.is_exam = st.checkbox(
            "Exam period", value=st.session_state.is_exam, key="pred_exam",
            help="Tick if this date falls in an examination week."
        )
    with col4:
        st.session_state.is_holiday = st.checkbox(
            "University holiday", value=st.session_state.is_holiday, key="pred_hol",
            help="Tick if the library is on a holiday schedule."
        )

    st.markdown("---")

    # Re-run prediction with updated inputs
    result2 = predict(
        query_date=st.session_state.query_date,
        hour=st.session_state.hour,
        is_exam_period=int(st.session_state.is_exam),
        is_holiday=int(st.session_state.is_holiday),
    )
    seats2  = result2["predicted_seats"]
    pct2    = result2["pct_available"]
    status2 = result2["status"]

    if status2 == "High availability":
        bc = "#27ae60"; bi = "🟢"
    elif status2 == "Moderate":
        bc = "#f39c12"; bi = "🟡"
    else:
        bc = "#e74c3c"; bi = "🔴"

    # Result card
    st.markdown("### Prediction Result")
    st.markdown(
        f"""
        <div style="background-color:{bc}18; border-left:6px solid {bc};
             border-radius:10px; padding:20px 24px; margin-bottom:16px;
             box-shadow:0 1px 4px rgba(0,0,0,0.08);">
            <span style="font-size:1.8rem; font-weight:700; color:{bc};">
                {bi} {seats2} seats available
            </span><br>
            <span style="color:#374151; font-size:0.95rem;">
                {pct2}% of capacity free &nbsp;·&nbsp;
                {st.session_state.query_date.strftime('%A, %d %B %Y')}
                at {st.session_state.hour:02d}:00 &nbsp;·&nbsp;
                <strong style="color:{bc};">{status2}</strong>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Progress bar
    occ_pct2 = 1.0 - (pct2 / 100)
    st.progress(occ_pct2, text=f"{TOTAL - seats2} of {TOTAL} seats occupied")

    st.markdown("---")

    # Feature debug expander
    with st.expander("Show features sent to the model"):
        feat_df = pd.DataFrame(
            [{"Feature": k, "Value": v} for k, v in result2["features_used"].items()]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE: HOURLY FORECAST
# ===========================================================================
elif page == "📈 Hourly Forecast":
    st.markdown("## 📈 Hourly Availability Forecast")

    # Compact inputs
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        st.session_state.query_date = st.date_input(
            "Date", value=st.session_state.query_date,
            min_value=date(2023, 1, 1), max_value=date(2026, 12, 31),
            key="fore_date"
        )
    with fc2:
        st.session_state.hour = st.slider(
            "Selected hour", 8, 22, st.session_state.hour,
            format="%d:00", key="fore_hour"
        )
    with fc3:
        st.session_state.is_exam = st.checkbox(
            "Exam period", value=st.session_state.is_exam, key="fore_exam"
        )
    with fc4:
        st.session_state.is_holiday = st.checkbox(
            "University holiday", value=st.session_state.is_holiday, key="fore_hol"
        )

    st.markdown(
        f"Predicted seat availability for every opening hour on "
        f"**{st.session_state.query_date.strftime('%A, %d %B %Y')}**."
    )
    st.markdown("---")

    # Full-day predictions
    day_results = predict_full_day(
        query_date=st.session_state.query_date,
        is_exam_period=int(st.session_state.is_exam),
        is_holiday=int(st.session_state.is_holiday),
        open_hour=8,
        close_hour=22,
    )

    chart_df = pd.DataFrame([
        {"Hour": f"{r['hour']:02d}:00", "Available Seats": r["predicted_seats"]}
        for r in day_results
    ]).set_index("Hour")

    st.line_chart(chart_df, y="Available Seats", height=300)

    # Best / worst hour metrics
    best  = max(day_results, key=lambda r: r["predicted_seats"])
    worst = min(day_results, key=lambda r: r["predicted_seats"])

    mm1, mm2, mm3 = st.columns(3)
    with mm1:
        st.metric(
            label="🟢 Quietest hour",
            value=f"{best['hour']:02d}:00",
            delta=f"{best['predicted_seats']} seats free",
            delta_color="normal",
        )
    with mm2:
        st.metric(
            label="🔴 Busiest hour",
            value=f"{worst['hour']:02d}:00",
            delta=f"{worst['predicted_seats']} seats free",
            delta_color="inverse",
        )
    with mm3:
        avg_avail = round(sum(r["predicted_seats"] for r in day_results) / len(day_results))
        st.metric(
            label="📊 Day average",
            value=f"{avg_avail} seats",
            delta=f"{round(avg_avail / TOTAL * 100)}% of capacity",
            delta_color="off",
        )

    st.markdown("---")

    # Hourly breakdown table
    with st.expander("Show full hourly breakdown table"):
        table_df = pd.DataFrame([
            {
                "Hour": f"{r['hour']:02d}:00",
                "Available Seats": r["predicted_seats"],
                "Availability %": f"{r['pct_available']}%",
                "Status": r["status"],
            }
            for r in day_results
        ])
        st.dataframe(table_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Footer — shown on all pages
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Smart Library · AI-Powered Seat Availability Prediction · "
    "Built with Python, Scikit-learn and Streamlit · "
    "Seat grid and booking counts are illustrative simulations."
)
