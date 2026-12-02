"""Streamlit serving application for the Mobile Addiction MLOps Pipeline.

Features:
- Live model inference with gauge visualization, preset profiles, and personalized recommendations.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, ranked Champion/Runner-Up benchmark, and lineage inspector.
- Real-time data drift monitoring dashboard (Kolmogorov-Smirnov test).
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    analyze_drift,
    generate_sample_inferences,
    load_inference_logs,
    load_reference_data,
    log_inference,
)

BASE = Path(__file__).parent

st.set_page_config(
    page_title="Mobile Addiction MLOps Portal",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Global Styling (cohesive light MLOps theme matching .streamlit/config.toml)
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp div[data-testid="stMarkdownContainer"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}
code, pre, .mono { font-family: 'JetBrains Mono', monospace; }

.block-container { max-width: 1140px; padding-top: 1.5rem; padding-bottom: 4rem; }
[data-testid="stVerticalBlock"] { gap: 1.15rem; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F7F9FE 100%);
    border-right: 1px solid #E2E8F0;
}
.sb-brand {
    display: flex; align-items: center; gap: 0.75rem;
    padding: 0.3rem 0 0.85rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 0.75rem;
}
.sb-logo {
    width: 40px; height: 40px; border-radius: 12px;
    background: linear-gradient(135deg, #3D5AFE 0%, #2A9D8F 100%);
    display: flex; align-items: center; justify-content: center; font-size: 1.25rem;
    box-shadow: 0 4px 12px rgba(61,90,254,0.22);
}
.sb-title { font-size: 1.08rem; font-weight: 800; color: #0F172A; margin: 0; line-height: 1.15; }
.sb-sub { font-size: 0.78rem; color: #64748B; margin: 0.1rem 0 0 0; }
.sb-champ-card {
    background: linear-gradient(135deg, rgba(61,90,254,0.09) 0%, rgba(42,157,143,0.08) 100%);
    border: 1px solid rgba(61,90,254,0.22); border-radius: 14px; padding: 0.85rem 1rem; margin-bottom: 0.75rem;
}
.sb-champ-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #3D5AFE; margin: 0; }
.sb-champ-name { font-size: 1.08rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0 0 0; }
.sb-pill {
    display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.75rem; font-weight: 700;
    padding: 0.25rem 0.65rem; border-radius: 999px; background: #ECFDF5; color: #059669; border: 1px solid #A7F3D0;
}

/* ---------- pill tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem; background: #E9EFFB; padding: 0.38rem; border-radius: 16px;
    border: 1px solid #DCE5F5; width: fit-content;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px; padding: 0.52rem 1.1rem; font-weight: 600; font-size: 0.92rem;
    color: #475569; border: none; background: transparent; transition: all 0.15s ease;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important; color: #3D5AFE !important; font-weight: 700;
    box-shadow: 0 2px 8px rgba(15,23,42,0.08);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- hero & page headers ---------- */
.hero {
    display: flex; align-items: center; justify-content: space-between; gap: 2rem;
    padding: 2.1rem 2.5rem; border-radius: 24px; border: 1px solid #DCE5F5;
    background: linear-gradient(125deg, #FFFFFF 0%, rgba(61,90,254,0.09) 55%, rgba(42,157,143,0.09) 100%);
    box-shadow: 0 8px 24px rgba(15,23,42,0.04);
}
.hero-badge {
    display: inline-block; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.08em;
    text-transform: uppercase; color: #3D5AFE; background: rgba(61,90,254,0.10);
    padding: 0.32rem 0.75rem; border-radius: 999px; margin-bottom: 0.85rem;
}
.hero-title { font-size: 2.4rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.08; margin: 0; color: #0F172A; }
.hero-sub { font-size: 1.02rem; line-height: 1.55; color: #475569; margin: 0.75rem 0 1.1rem 0; max-width: 34rem; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-chip {
    font-size: 0.78rem; font-weight: 600; color: #334155; background: rgba(255,255,255,0.88);
    border: 1px solid #E2E8F0; border-radius: 999px; padding: 0.28rem 0.75rem;
}
.hero-art { flex: 0 0 auto; color: #0F172A; }
@media (max-width: 760px) { .hero { padding: 1.5rem; } .hero-title { font-size: 1.85rem; } .hero-art { display: none; } }

.page-banner {
    padding: 1.45rem 1.8rem; border-radius: 20px; border: 1px solid #DCE5F5;
    background: linear-gradient(120deg, #FFFFFF 0%, rgba(61,90,254,0.06) 100%);
    box-shadow: 0 4px 14px rgba(15,23,42,0.03);
}
.page-banner h2 { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: #0F172A; }
.page-banner p { font-size: 0.96rem; color: #475569; margin: 0.35rem 0 0 0; }

/* ---------- section cards ---------- */
div[class*="st-key-sec_"] {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 20px; padding: 1.25rem 1.45rem 1.55rem 1.45rem;
    box-shadow: 0 4px 14px rgba(15,23,42,0.03);
}
.sec-head { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 0.45rem; }
.sec-icon {
    width: 44px; height: 44px; border-radius: 13px; display: flex; align-items: center; justify-content: center;
    font-size: 1.35rem; background: rgba(61,90,254,0.10); border: 1px solid rgba(61,90,254,0.14);
}
.sec-title { font-size: 1.18rem; font-weight: 700; margin: 0; line-height: 1.2; color: #0F172A; }
.sec-sub { font-size: 0.88rem; color: #64748B; margin: 0.12rem 0 0 0; }
.stApp label p { font-weight: 600; color: #1E293B; }

/* ---------- buttons ---------- */
.stApp button[kind="primaryFormSubmit"], .stApp button[kind="primary"] {
    height: 3.15rem; border-radius: 14px; font-size: 1rem; font-weight: 700; letter-spacing: 0.01em;
    box-shadow: 0 6px 16px rgba(61,90,254,0.22);
}
.stApp button[kind="secondary"] { border-radius: 12px; font-weight: 600; }

/* ---------- result card ---------- */
.result {
    display: grid; grid-template-columns: minmax(250px, 340px) 1fr; gap: 2.4rem; align-items: center;
    padding: 2.1rem 2.5rem; border-radius: 24px; border: 1px solid #DCE5F5;
    background: linear-gradient(125deg, #FFFFFF 0%, rgba(61,90,254,0.06) 100%);
    box-shadow: 0 10px 28px rgba(15,23,42,0.06);
}
@media (max-width: 760px) { .result { grid-template-columns: 1fr; padding: 1.5rem; gap: 1.2rem; } }
.result-badge {
    display: inline-block; font-size: 0.74rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 0.28rem 0.7rem; border-radius: 999px; margin-bottom: 0.55rem; color: #FFFFFF;
}
.result-level { font-size: 1.95rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; line-height: 1.12; }
.result-advice { font-size: 1.02rem; line-height: 1.55; color: #334155; margin: 0.6rem 0 0 0; }
.mini-stats {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.65rem; margin-top: 1.1rem;
}
@media (max-width: 760px) { .mini-stats { grid-template-columns: repeat(2, 1fr); } }
.mini-stat {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 0.55rem 0.75rem;
}
.mini-stat-k { font-size: 0.72rem; color: #64748B; font-weight: 600; }
.mini-stat-v { font-size: 0.98rem; color: #0F172A; font-weight: 800; margin-top: 0.1rem; }
.tips { list-style: none; padding: 0; margin: 1.2rem 0 0 0; }
.tips li {
    padding: 0.58rem 0 0.58rem 1.65rem; position: relative; font-size: 0.95rem; line-height: 1.45;
    color: #1E293B; border-top: 1px solid #E2E8F0;
}
.tips li::before {
    content: ""; position: absolute; left: 0; top: 1rem; width: 9px; height: 9px;
    border-radius: 50%; background: var(--dot, #3d5afe);
}
.note { font-size: 0.82rem; color: #64748B; margin: 1rem 0 0 0; }

/* ---------- model podium & KPI cards ---------- */
.podium-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; margin: 0.25rem 0 0.5rem 0; }
@media (max-width: 760px) { .podium-grid { grid-template-columns: 1fr; } }
.podium-card {
    border-radius: 18px; padding: 1.25rem 1.4rem; background: #FFFFFF; border: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15,23,42,0.04);
}
.podium-champ { border-color: rgba(16,185,129,0.45); background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 100%); }
.podium-runner { border-color: rgba(61,90,254,0.30); background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 100%); }
.podium-tag { font-size: 0.75rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; margin: 0; }
.podium-champ .podium-tag { color: #059669; }
.podium-runner .podium-tag { color: #3D5AFE; }
.podium-name { font-size: 1.32rem; font-weight: 800; color: #0F172A; margin: 0.25rem 0 0.85rem 0; }
.podium-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; }
.pm-box { background: rgba(255,255,255,0.85); border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.45rem 0.6rem; }
.pm-k { font-size: 0.7rem; color: #64748B; font-weight: 600; }
.pm-v { font-size: 0.95rem; color: #0F172A; font-weight: 800; }

.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.9rem; margin: 0.5rem 0; }
@media (max-width: 760px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
.kpi-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 1rem 1.1rem;
    box-shadow: 0 3px 10px rgba(15,23,42,0.03);
}
.kpi-label { font-size: 0.76rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-val { font-size: 1.45rem; font-weight: 800; color: #0F172A; margin-top: 0.25rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Load model, schema, and reports
# ----------------------------------------------------------------------------
def find_file(name: str) -> Path | None:
    for path in (
        BASE / "models" / name,
        BASE / "reports" / name,
        BASE / "deploy" / name,
        BASE / name,
    ):
        if path.exists():
            return path
    return None


@st.cache_data
def load_schema():
    schema_path = find_file("feature_schema.json")
    if schema_path is None:
        return None
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    model_path = find_file("best_model.pkl")
    if model_path is None:
        return None
    return joblib.load(model_path)


@st.cache_data
def load_reports():
    model_info, metrics = None, None
    info_path = find_file("model_info.json")
    if info_path is not None:
        with open(info_path, "r", encoding="utf-8") as f:
            model_info = json.load(f)
    metrics_path = find_file("metrics.json")
    if metrics_path is not None:
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model_info, metrics


schema = load_schema()
try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

model_info, metrics = load_reports()

# ----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-logo">📱</div>
            <div>
                <p class="sb-title">MLOps Platform</p>
                <p class="sb-sub">Mobile Addiction Serving</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_name = None
    if metrics and "best_model" in metrics:
        best_name = metrics["best_model"]
    elif model_info and "best_model" in model_info:
        best_name = model_info["best_model"]
    elif schema and "best_model" in schema:
        best_name = schema["best_model"]

    if best_name:
        st.markdown(
            f"""
            <div class="sb-champ-card">
                <p class="sb-champ-label">🏆 Active Champion</p>
                <p class="sb-champ-name">{best_name}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        champ_info = (model_info or {}).get("models", {}).get(best_name, {})
        col_a, col_b = st.columns(2)
        with col_a:
            cv_r2 = (metrics or {}).get("cv_r2", champ_info.get("cv_r2", 0.0))
            st.metric("CV R²", f"{cv_r2:.3f}")
            rmse_val = (metrics or {}).get("rmse", 0.0)
            st.metric("Test RMSE", f"{rmse_val:.3f}")
        with col_b:
            test_r2 = (metrics or {}).get("test_r2", 0.0)
            st.metric("Test R²", f"{test_r2:.3f}")
            size_kb = champ_info.get("model_size_kb", 0.0)
            if not size_kb:
                model_file = find_file("best_model.pkl")
                if model_file is not None:
                    size_kb = model_file.stat().st_size / 1024.0
            size_mb = size_kb / 1024.0
            st.metric("Size", f"{size_mb:.2f} MB")

        with st.expander("Selection Rationale & Params"):
            st.write("Selected via highest 3-fold CV R² among 5 Optuna-tuned regressors.")
            if champ_info.get("best_params"):
                st.json(champ_info["best_params"])
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.markdown('<span class="sb-pill">● Monitoring Active</span>', unsafe_allow_html=True)
    st.metric("Logged Inferences", len(log_df))
    st.caption("Powered by DVC · MLflow · Optuna · Streamlit")

# ----------------------------------------------------------------------------
# Fields: sections, icons, presets and friendly labels
# ----------------------------------------------------------------------------
SECTIONS = [
    ("sec_about", "👤", "About you", "Basic demographic context.",
     ["Age", "Gender"]),
    ("sec_phone", "📱", "Phone habits", "Daily frequency, weekend spikes, and primary intent.",
     ["Daily_Usage_Hours", "Weekend_Usage_Hours", "Phone_Checks_Per_Day",
      "Apps_Used_Daily", "Screen_Time_Before_Bed", "Phone_Usage_Purpose"]),
    ("sec_time", "⏱️", "Screen time breakdown", "How your daily hours are split across activities.",
     ["Time_on_Social_Media", "Time_on_Gaming", "Time_on_Education"]),
    ("sec_health", "🌙", "Health & wellbeing", "Sleep quality, physical activity, and mood indicators.",
     ["Sleep_Hours", "Exercise_Hours", "Anxiety_Level", "Depression_Level",
      "Self_Esteem", "Intellectual_Performance", "Social_Interactions",
      "Family_Communication"]),
]

LABELS = {
    "Daily_Usage_Hours": "Phone use per day (hours)",
    "Weekend_Usage_Hours": "Phone use on weekends (hours)",
    "Phone_Checks_Per_Day": "Times you check your phone per day",
    "Apps_Used_Daily": "Apps used per day",
    "Screen_Time_Before_Bed": "Screen time before bed (hours)",
    "Phone_Usage_Purpose": "Main reason for phone use",
    "Time_on_Social_Media": "Time on social media (hours)",
    "Time_on_Gaming": "Time on gaming (hours)",
    "Time_on_Education": "Time on learning (hours)",
    "Sleep_Hours": "Sleep per night (hours)",
    "Exercise_Hours": "Exercise per day (hours)",
    "Intellectual_Performance": "Intellectual performance",
}

PRESETS = {
    "balanced": {
        "Age": 24, "Gender": "Female", "Daily_Usage_Hours": 1.8, "Weekend_Usage_Hours": 2.2,
        "Phone_Checks_Per_Day": 25, "Apps_Used_Daily": 6, "Screen_Time_Before_Bed": 0.2,
        "Phone_Usage_Purpose": "Education", "Time_on_Social_Media": 0.4, "Time_on_Gaming": 0.0,
        "Time_on_Education": 1.0, "Sleep_Hours": 8.2, "Exercise_Hours": 1.5,
        "Anxiety_Level": 2, "Depression_Level": 2, "Self_Esteem": 8,
        "Intellectual_Performance": 90, "Social_Interactions": 8, "Family_Communication": 8,
    },
    "moderate": {
        "Age": 19, "Gender": "Male", "Daily_Usage_Hours": 4.2, "Weekend_Usage_Hours": 5.5,
        "Phone_Checks_Per_Day": 70, "Apps_Used_Daily": 12, "Screen_Time_Before_Bed": 0.9,
        "Phone_Usage_Purpose": "Browsing", "Time_on_Social_Media": 1.8, "Time_on_Gaming": 1.0,
        "Time_on_Education": 1.0, "Sleep_Hours": 6.8, "Exercise_Hours": 1.0,
        "Anxiety_Level": 5, "Depression_Level": 4, "Self_Esteem": 6,
        "Intellectual_Performance": 76, "Social_Interactions": 6, "Family_Communication": 6,
    },
    "heavy": {
        "Age": 16, "Gender": "Other", "Daily_Usage_Hours": 9.8, "Weekend_Usage_Hours": 12.0,
        "Phone_Checks_Per_Day": 140, "Apps_Used_Daily": 19, "Screen_Time_Before_Bed": 2.3,
        "Phone_Usage_Purpose": "Social Media", "Time_on_Social_Media": 4.6, "Time_on_Gaming": 3.2,
        "Time_on_Education": 0.2, "Sleep_Hours": 4.2, "Exercise_Hours": 0.2,
        "Anxiety_Level": 9, "Depression_Level": 9, "Self_Esteem": 3,
        "Intellectual_Performance": 55, "Social_Interactions": 2, "Family_Communication": 2,
    },
}


def label_for(name):
    return LABELS.get(name, name.replace("_", " "))


def apply_preset(preset_key: str) -> None:
    if schema is None:
        return
    values = PRESETS[preset_key]
    for field, val in values.items():
        if field in schema["categorical"]:
            if val in schema["categorical"][field]:
                st.session_state[field] = val
        elif field in schema["numeric"]:
            info = schema["numeric"][field]
            if info["is_int"]:
                st.session_state[field] = int(min(max(int(val), int(info["min"])), int(info["max"])))
            else:
                lo, hi = round(float(info["min"]), 1), round(float(info["max"]), 1)
                st.session_state[field] = round(min(max(float(val), lo), hi), 1)


def render_field(name, container):
    """Draw one input widget and return its value."""
    with container:
        if name in schema["categorical"]:
            options = schema["categorical"][name]
            if name not in st.session_state and options:
                st.session_state[name] = options[0]
            return st.selectbox(label_for(name), options, key=name)

        info = schema["numeric"][name]
        lo, hi, med = info["min"], info["max"], info["median"]
        if info["is_int"]:
            lo, hi, med = int(lo), int(hi), int(round(med))
            st.session_state.setdefault(name, min(max(med, lo), hi))
            if lo == hi:
                return st.number_input(label_for(name), key=name)
            return st.slider(label_for(name), min_value=lo, max_value=hi, step=1, key=name)

        lo, hi, med = round(float(lo), 1), round(float(hi), 1), round(float(med), 1)
        st.session_state.setdefault(name, min(max(med, lo), hi))
        if lo >= hi:
            return st.number_input(label_for(name), key=name)
        return st.slider(
            label_for(name), min_value=lo, max_value=hi, step=0.1, format="%.1f", key=name
        )


def bordered(key):
    try:
        return st.container(border=True, key=key)
    except TypeError:
        return st.container(border=True)


# ----------------------------------------------------------------------------
# Result helpers
# ----------------------------------------------------------------------------
LEVELS = [
    (0.25, "Low", "#2a9d8f", "Your habits look balanced. Keep it up.",
     ["Keep screens out of the bedroom at night.",
      "Stay active away from your phone.",
      "Check in on your habits every few months."]),
    (0.50, "Moderate", "#c9a227", "Some signs of heavy use. Late-night screen time and daily hours matter most.",
     ["Set a daily limit with your phone's screen-time tool.",
      "Stop using your phone 30 minutes before bed.",
      "Turn off notifications from apps you don't need."]),
    (0.75, "High", "#e08a3c", "Your habits point to heavy use. Less screen time before bed and fewer daily hours would help most.",
     ["Cut social media and gaming time first.",
      "Keep your phone out of reach while you sleep.",
      "Swap one daily scroll session for exercise or time with a friend."]),
    (1.01, "Very high", "#e76f51", "Your habits point to very heavy use. Small limits now can make a big difference.",
     ["Set firm daily limits and turn off non-essential notifications.",
      "Keep the phone out of the bedroom.",
      "If it affects your sleep, mood, school or work, talk to a doctor or counsellor."]),
]


def level_for(pct):
    for limit, name, color, advice, tips in LEVELS:
        if pct < limit:
            return name, color, advice, tips
    return LEVELS[-1][1:]


def gauge_svg(pred, hi, pct):
    cx, cy, r = 150, 150, 120
    a = math.pi * (1 - pct)
    px, py = cx + r * math.cos(a), cy - r * math.sin(a)
    arc = "M 30 150 A 120 120 0 0 1 270 150"
    return (
        '<svg viewBox="0 0 300 185" width="100%" role="img" aria-label="Addiction level gauge">'
        '<defs><linearGradient id="ramp" gradientUnits="userSpaceOnUse" x1="30" y1="0" x2="270" y2="0">'
        '<stop offset="0" stop-color="#2a9d8f"/><stop offset="0.4" stop-color="#e9c46a"/>'
        '<stop offset="0.7" stop-color="#f4a261"/><stop offset="1" stop-color="#e76f51"/>'
        '</linearGradient></defs>'
        f'<path d="{arc}" fill="none" stroke="url(#ramp)" stroke-width="22" stroke-linecap="round" opacity="0.22"/>'
        f'<path d="{arc}" pathLength="100" fill="none" stroke="url(#ramp)" stroke-width="22" '
        f'stroke-linecap="round" stroke-dasharray="{max(pct * 100, 0.5):.1f} 100"/>'
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="15" fill="#ffffff" stroke="#0f172a" stroke-width="5"/>'
        f'<text x="150" y="138" text-anchor="middle" font-size="58" font-weight="800" fill="#0F172A">{pred:.1f}</text>'
        f'<text x="150" y="168" text-anchor="middle" font-size="15" fill="#64748B">out of {hi:g}</text>'
        '</svg>'
    )


PHONE_ART = (
    '<svg class="hero-art" width="126" height="204" viewBox="0 0 132 214" fill="none" role="img" aria-label="Phone">'
    '<rect x="4" y="4" width="124" height="206" rx="26" fill="#FFFFFF" stroke="#0F172A" stroke-width="4.5" opacity="0.9"/>'
    '<rect x="46" y="14" width="40" height="7" rx="3.5" fill="#CBD5E1"/>'
    '<rect x="26" y="120" width="16" height="56" rx="6" fill="#2a9d8f"/>'
    '<rect x="50" y="92" width="16" height="84" rx="6" fill="#e9c46a"/>'
    '<rect x="74" y="64" width="16" height="112" rx="6" fill="#f4a261"/>'
    '<rect x="98" y="40" width="16" height="136" rx="6" fill="#e76f51"/>'
    '<rect x="42" y="190" width="48" height="5" rx="2.5" fill="#CBD5E1"/>'
    '</svg>'
)

# ----------------------------------------------------------------------------
# Main Application Tabs
# ----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "📱 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    champion_label = best_name or "Gradient Boosting"
    st.markdown(
        f"""
<div class="hero">
  <div>
    <span class="hero-badge">MLOps Production Portal · Live Scoring</span>
    <p class="hero-title">Phone addiction check</p>
    <p class="hero-sub">Enter your daily screen habits, sleep, and mood indicators to estimate your addiction score and receive tailored recommendations.</p>
    <div class="hero-chips">
      <span class="hero-chip">🏆 {champion_label}</span>
      <span class="hero-chip">⚡ Real-Time Prediction</span>
      <span class="hero-chip">🛡️ Auto Drift Logging</span>
    </div>
  </div>
  {PHONE_ART}
</div>
""",
        unsafe_allow_html=True,
    )

    if schema is None or model is None:
        st.error(
            "Model artifacts (`models/best_model.pkl` and `models/feature_schema.json`) were not found. "
            "Please run `dvc repro` first."
        )
        st.stop()

    p_col0, p_col1, p_col2, p_col3 = st.columns([1.4, 1, 1, 1])
    with p_col0:
        st.markdown("**Quick-fill sample profile:**")
    with p_col1:
        if st.button("🌿 Balanced User", width="stretch"):
            apply_preset("balanced")
            st.rerun()
    with p_col2:
        if st.button("⚖️ Moderate Use", width="stretch"):
            apply_preset("moderate")
            st.rerun()
    with p_col3:
        if st.button("🔥 Heavy Scroller", width="stretch"):
            apply_preset("heavy")
            st.rerun()

    inputs = {}
    with st.form("predict_form", border=False):
        all_fields = list(schema["numeric"].keys()) + list(schema["categorical"].keys())

        sections = [(k, i, t, s, [f for f in fields if f in all_fields]) for k, i, t, s, fields in SECTIONS]
        used = {f for *_, fields in sections for f in fields}
        leftover = [f for f in all_fields if f not in used]
        if leftover:
            sections.append(("sec_other", "➕", "Other details", "Everything else the model uses.", leftover))

        for key, icon, title, sub, fields in sections:
            if not fields:
                continue
            with bordered(key):
                st.markdown(
                    f'<div class="sec-head"><div class="sec-icon">{icon}</div>'
                    f'<div><p class="sec-title">{title}</p><p class="sec-sub">{sub}</p></div></div>',
                    unsafe_allow_html=True,
                )
                cols = st.columns(3, gap="large")
                for i, name in enumerate(fields):
                    inputs[name] = render_field(name, cols[i % 3])

        submitted = st.form_submit_button(
            "Predict Addiction Level", type="primary", width="stretch"
        )

    if submitted:
        row = dict(schema["defaults"])
        row.update(inputs)

        eps = float(schema.get("epsilon", 1e-5))
        for new_col, (num, den) in schema.get("ratio_features", {}).items():
            row[new_col] = float(row[num]) / (float(row[den]) + eps)

        X_new = pd.DataFrame([row])[schema["all_columns"]]
        pred = float(model.predict(X_new)[0])
        lo, hi = schema["target_min"], schema["target_max"]
        pred = min(max(pred, lo), hi)
        pct = (pred - lo) / (hi - lo) if hi > lo else 0.0
        level, color, advice, tips = level_for(pct)

        log_inference(X_new, pred, risk_level=level)

        social_pct = min(row.get("Social_Media_Ratio", 0.0) * 100, 100.0)
        gaming_pct = min(row.get("Gaming_Ratio", 0.0) * 100, 100.0)
        edu_pct = min(row.get("Education_Ratio", 0.0) * 100, 100.0)
        sleep_hrs = float(row.get("Sleep_Hours", 0.0))

        tips_html = "".join(f"<li>{t}</li>" for t in tips)
        st.markdown(
            f"""
<div class="result" id="result" style="--dot:{color}">
  <div>{gauge_svg(pred, hi, pct)}</div>
  <div>
    <span class="result-badge" style="background:{color}">Score Logged to Monitoring</span>
    <p class="result-level" style="color:{color}">{level} addiction level</p>
    <p class="result-advice">{advice}</p>
    <div class="mini-stats">
      <div class="mini-stat"><div class="mini-stat-k">Social Share</div><div class="mini-stat-v">{social_pct:.0f}%</div></div>
      <div class="mini-stat"><div class="mini-stat-k">Gaming Share</div><div class="mini-stat-v">{gaming_pct:.0f}%</div></div>
      <div class="mini-stat"><div class="mini-stat-k">Learning Share</div><div class="mini-stat-v">{edu_pct:.0f}%</div></div>
      <div class="mini-stat"><div class="mini-stat-k">Sleep</div><div class="mini-stat-v">{sleep_hrs:.1f} hrs</div></div>
    </div>
    <ul class="tips">{tips_html}</ul>
    <p class="note">This is a model estimate based on your answers, not a medical diagnosis.</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        try:
            import streamlit.components.v1 as components
            components.html(
                "<script>const el = window.parent.document.getElementById('result');"
                "if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});</script>",
                height=0,
            )
        except Exception:
            pass

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.markdown(
        """
        <div class="page-banner">
            <h2>📊 Model Lineage & Multi-Criteria Benchmark</h2>
            <p>All 5 candidate regression models were tuned with Optuna (3-fold CV), ranked by CV R², and evaluated on the held-out test set.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_csv = find_file("model_comparison.csv")
    comparison_chart = find_file("model_comparison_chart.png")

    if comparison_csv is not None:
        comp_df = pd.read_csv(comparison_csv)
        sort_cols = [c for c in ("CV R2", "Testing R2") if c in comp_df.columns]
        if sort_cols:
            comp_df = comp_df.sort_values(
                by=sort_cols, ascending=[False] * len(sort_cols)
            ).reset_index(drop=True)

        def _standing(idx: int, model_name: str) -> str:
            if best_name and model_name == best_name:
                return "🏆 Champion"
            if idx == 0 and not best_name:
                return "🏆 Champion"
            if idx == 1:
                return "🥈 Runner-Up"
            if idx == 2:
                return "🥉 3rd Place"
            return f"#{idx + 1}"

        standings = [_standing(i, str(row["Model"])) for i, row in comp_df.iterrows()]
        comp_df.insert(0, "Rank", range(1, len(comp_df) + 1))
        comp_df.insert(1, "Standing", standings)

        if len(comp_df) >= 2:
            champ_row = comp_df.iloc[0]
            runner_row = comp_df.iloc[1]
            st.markdown(
                f"""
                <div class="podium-grid">
                    <div class="podium-card podium-champ">
                        <p class="podium-tag">🏆 Production Champion · Rank #1</p>
                        <p class="podium-name">{champ_row['Model']}</p>
                        <div class="podium-metrics">
                            <div class="pm-box"><div class="pm-k">CV R²</div><div class="pm-v">{champ_row['CV R2']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">Test R²</div><div class="pm-v">{champ_row['Testing R2']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">RMSE</div><div class="pm-v">{champ_row['RMSE']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">MAE</div><div class="pm-v">{champ_row['MAE']:.4f}</div></div>
                        </div>
                    </div>
                    <div class="podium-card podium-runner">
                        <p class="podium-tag">🥈 Runner-Up · Rank #2</p>
                        <p class="podium-name">{runner_row['Model']}</p>
                        <div class="podium-metrics">
                            <div class="pm-box"><div class="pm-k">CV R²</div><div class="pm-v">{runner_row['CV R2']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">Test R²</div><div class="pm-v">{runner_row['Testing R2']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">RMSE</div><div class="pm-v">{runner_row['RMSE']:.4f}</div></div>
                            <div class="pm-box"><div class="pm-k">MAE</div><div class="pm-v">{runner_row['MAE']:.4f}</div></div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.dataframe(
            comp_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
                "Training R2": st.column_config.NumberColumn("Training R²", format="%.4f"),
                "Testing R2": st.column_config.NumberColumn("Testing R²", format="%.4f"),
                "CV R2": st.column_config.ProgressColumn("CV R²", min_value=0.0, max_value=1.0, format="%.4f"),
                "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
                "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
                "Overfit gap": st.column_config.NumberColumn("Overfit Gap", format="%+.4f"),
            },
        )
        if comparison_chart is not None:
            with bordered("sec_chart"):
                st.image(str(comparison_chart), caption="Model Comparison (R², Error, Overfit Gap)")

        if model_info and "models" in model_info:
            with st.expander("View Optuna Tuning Details & Hyperparameters"):
                detail_rows = []
                for m_name, details in model_info["models"].items():
                    detail_rows.append({
                        "Model": m_name,
                        "CV R²": round(details.get("cv_r2", 0.0), 4),
                        "Trials": details.get("n_trials", 0),
                        "Search Time (s)": round(details.get("search_time_s", 0.0), 2),
                        "Size (KB)": round(details.get("model_size_kb", 0.0), 1),
                        "Best Params": json.dumps(details.get("best_params", {})),
                    })
                detail_df = pd.DataFrame(detail_rows).sort_values("CV R²", ascending=False)
                st.dataframe(detail_df, hide_index=True, width="stretch")
    elif model_info:
        st.json(model_info)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.markdown(
        """
        <div class="page-banner">
            <h2>🛡️ Production Data Drift & Quality Monitoring</h2>
            <p>Compares live production inference logs against the baseline training distribution using the <b>Kolmogorov-Smirnov (KS) two-sample test</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        run_check = st.button("🔍 Run Drift Check", type="primary", width="stretch")
    with btn_col2:
        gen_healthy = st.button("✅ Generate Healthy Sample (50)", width="stretch")
    with btn_col3:
        gen_drift = st.button("🚨 Simulate Drift (50)", width="stretch")

    if gen_healthy:
        generate_sample_inferences(n_samples=50, drift=False, log_path=INFERENCE_LOG_PATH)
        st.rerun()
    if gen_drift:
        generate_sample_inferences(n_samples=50, drift=True, log_path=INFERENCE_LOG_PATH)
        st.rerun()

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        if run_check or len(log_df) >= 5:
            try:
                ref_df = load_reference_data()
                report = analyze_drift(ref_df, log_df)

                status_color = "#DC2626" if report["dataset_drift_detected"] else "#059669"
                status_msg = "DRIFT DETECTED ⚠️" if report["dataset_drift_detected"] else "HEALTHY ✅"

                st.markdown(
                    f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">Distribution Status</div>
                            <div class="kpi-val" style="color:{status_color}; font-size:1.18rem;">{status_msg}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Reference Samples</div>
                            <div class="kpi-val">{report['reference_samples']:,}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Production Logs</div>
                            <div class="kpi-val">{report['current_samples']:,}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Drifted Features</div>
                            <div class="kpi-val">{report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2),
                        "Production Mean": round(d["current_mean"], 2),
                        "Mean Shift": round(d["mean_shift"], 2),
                    })
                st.dataframe(
                    pd.DataFrame(drift_rows),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "p-value": st.column_config.NumberColumn("p-value", format="%.4f"),
                        "KS Statistic": st.column_config.ProgressColumn("KS Stat", min_value=0.0, max_value=1.0, format="%.4f"),
                        "Mean Shift": st.column_config.NumberColumn("Mean Shift", format="%+.2f"),
                    },
                )
            except FileNotFoundError as exc:
                st.warning(str(exc))
        else:
            st.info(f"Currently `{len(log_df)}` production logs recorded. Submit at least 5 predictions or click **Run Drift Check** / **Generate Healthy Sample (50)**.")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), hide_index=True, width="stretch")
    else:
        st.info("No production inferences logged yet. Submit a prediction in **Live Inference** or click **Generate Healthy Sample (50)** above.")
