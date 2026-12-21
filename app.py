"""Streamlit serving application for the Mobile Addiction MLOps Pipeline.

Features:
- Live model inference with gauge visualization and personalized recommendations.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata and lineage inspector.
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
    page_title="Mobile Addiction MLOps Production Portal",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Styling (works with light or dark theme; .streamlit/config.toml sets the look)
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp div[data-testid="stMarkdownContainer"] {
    font-family: 'Manrope', sans-serif;
}
.block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stVerticalBlock"] { gap: 1.25rem; }

/* ---------- hero ---------- */
.hero { display: flex; align-items: center; justify-content: space-between; gap: 2rem;
        padding: 2.2rem 2.6rem; border-radius: 24px; border: 1px solid rgba(128,128,128,0.22);
        background: linear-gradient(120deg, rgba(61,90,254,0.16) 0%, rgba(42,157,143,0.10) 55%, rgba(233,196,106,0.12) 100%); }
.hero-title { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.08; margin: 0; }
.hero-sub { font-size: 1.06rem; line-height: 1.55; opacity: 0.78; margin: 0.9rem 0 0 0; max-width: 31rem; }
.hero-art { flex: 0 0 auto; color: inherit; }
@media (max-width: 760px) { .hero { padding: 1.6rem; } .hero-title { font-size: 2rem; } .hero-art { display: none; } }

/* ---------- section cards ---------- */
div[class*="st-key-sec_"] { background: rgba(255,255,255,0.6); border: 1px solid rgba(128,128,128,0.22);
                            border-radius: 20px; padding: 1.2rem 1.4rem 1.6rem 1.4rem; }
.sec-head { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 0.4rem; }
.sec-icon { width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
            font-size: 1.4rem; background: rgba(61,90,254,0.12); }
.sec-title { font-size: 1.25rem; font-weight: 700; margin: 0; line-height: 1.2; }
.sec-sub { font-size: 0.92rem; opacity: 0.62; margin: 0.1rem 0 0 0; }
.stApp label p { font-weight: 600; }

/* ---------- button ---------- */
.stApp button[kind="primaryFormSubmit"], .stApp button[kind="primary"] {
    height: 3.2rem; border-radius: 14px; font-size: 1.02rem; font-weight: 700; letter-spacing: 0.01em; }

/* ---------- result ---------- */
.result { display: grid; grid-template-columns: minmax(260px, 360px) 1fr; gap: 2.6rem; align-items: center;
          padding: 2.2rem 2.6rem; border-radius: 24px; border: 1px solid rgba(128,128,128,0.25);
          background: linear-gradient(120deg, rgba(61,90,254,0.10), rgba(128,128,128,0.04)); }
@media (max-width: 760px) { .result { grid-template-columns: 1fr; padding: 1.5rem; gap: 1.2rem; } }
.result-level { font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; line-height: 1.1; }
.result-advice { font-size: 1.05rem; line-height: 1.55; opacity: 0.8; margin: 0.7rem 0 0 0; }
.tips { list-style: none; padding: 0; margin: 1.3rem 0 0 0; }
.tips li { padding: 0.6rem 0 0.6rem 1.7rem; position: relative; font-size: 0.98rem; line-height: 1.45;
           border-top: 1px solid rgba(128,128,128,0.2); }
.tips li::before { content: ""; position: absolute; left: 0; top: 1.05rem; width: 10px; height: 10px;
                   border-radius: 50%; background: var(--dot, #3d5afe); }
.note { font-size: 0.84rem; opacity: 0.55; margin: 1.1rem 0 0 0; }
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
    st.title("📱 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    best_name = None
    if metrics and "best_model" in metrics:
        best_name = metrics["best_model"]
    elif model_info and "best_model" in model_info:
        best_name = model_info["best_model"]
    elif schema and "best_model" in schema:
        best_name = schema["best_model"]

    if best_name:
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {best_name}")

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

        with st.expander("Selection Rationale"):
            st.write("Selected via highest 3-fold CV R² among 5 Optuna-tuned regressors.")
            if champ_info.get("best_params"):
                st.json(champ_info["best_params"])
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))
    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# ----------------------------------------------------------------------------
# Fields: sections, icons and friendly labels
# ----------------------------------------------------------------------------
SECTIONS = [
    ("sec_about", "👤", "About you", "A few basic details.",
     ["Age", "Gender"]),
    ("sec_phone", "📱", "Phone habits", "How often and why you use your phone.",
     ["Daily_Usage_Hours", "Weekend_Usage_Hours", "Phone_Checks_Per_Day",
      "Apps_Used_Daily", "Screen_Time_Before_Bed", "Phone_Usage_Purpose"]),
    ("sec_time", "⏱️", "Screen time breakdown", "How your daily hours are split.",
     ["Time_on_Social_Media", "Time_on_Gaming", "Time_on_Education"]),
    ("sec_health", "🌙", "Health and wellbeing", "Sleep, mood and daily life.",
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


def label_for(name):
    return LABELS.get(name, name.replace("_", " "))


def render_field(name, container):
    """Draw one input widget and return its value."""
    with container:
        if name in schema["categorical"]:
            return st.selectbox(label_for(name), schema["categorical"][name], key=name)

        info = schema["numeric"][name]
        lo, hi, med = info["min"], info["max"], info["median"]
        if info["is_int"]:
            lo, hi, med = int(lo), int(hi), int(round(med))
            if lo == hi:
                return st.number_input(label_for(name), value=lo, key=name)
            return st.slider(label_for(name), lo, hi, med, step=1, key=name)
        lo, hi, med = round(float(lo), 1), round(float(hi), 1), round(float(med), 1)
        if lo >= hi:
            return st.number_input(label_for(name), value=float(lo), key=name)
        return st.slider(
            label_for(name), lo, hi, min(max(med, lo), hi), step=0.1, format="%.1f", key=name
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
        f'<text x="150" y="138" text-anchor="middle" font-size="58" font-weight="800" fill="currentColor">{pred:.1f}</text>'
        f'<text x="150" y="168" text-anchor="middle" font-size="15" fill="currentColor" opacity="0.6">out of {hi:g}</text>'
        '</svg>'
    )


PHONE_ART = (
    '<svg class="hero-art" width="132" height="214" viewBox="0 0 132 214" fill="none" role="img" aria-label="Phone">'
    '<rect x="4" y="4" width="124" height="206" rx="26" stroke="currentColor" stroke-width="5" opacity="0.85"/>'
    '<rect x="46" y="14" width="40" height="7" rx="3.5" fill="currentColor" opacity="0.35"/>'
    '<rect x="26" y="120" width="16" height="56" rx="6" fill="#2a9d8f"/>'
    '<rect x="50" y="92" width="16" height="84" rx="6" fill="#e9c46a"/>'
    '<rect x="74" y="64" width="16" height="112" rx="6" fill="#f4a261"/>'
    '<rect x="98" y="40" width="16" height="136" rx="6" fill="#e76f51"/>'
    '<rect x="42" y="190" width="48" height="5" rx="2.5" fill="currentColor" opacity="0.35"/>'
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
    st.markdown(
        f"""
<div class="hero">
  <div>
    <p class="hero-title">Phone addiction check</p>
    <p class="hero-sub">Answer a few questions about your daily habits and get an estimate of your addiction level. It takes about a minute.</p>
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
            "Predict addiction level", type="primary", use_container_width=True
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

        tips_html = "".join(f"<li>{t}</li>" for t in tips)
        st.markdown(
            f"""
<div class="result" id="result" style="--dot:{color}">
  <div>{gauge_svg(pred, hi, pct)}</div>
  <div>
    <p class="result-level" style="color:{color}">{level} addiction level</p>
    <p class="result-advice">{advice}</p>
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
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All 5 candidate regression models were tuned with Optuna, ranked by best **CV R²**, and evaluated on the held-out test set:")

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
            c_champ, c_runner = st.columns(2)
            champ_row = comp_df.iloc[0]
            runner_row = comp_df.iloc[1]
            with c_champ:
                st.success(
                    f"🏆 **Champion:** **{champ_row['Model']}**\n\n"
                    f"CV R²: `{champ_row['CV R2']:.4f}` · Test R²: `{champ_row['Testing R2']:.4f}` · "
                    f"RMSE: `{champ_row['RMSE']:.4f}` · MAE: `{champ_row['MAE']:.4f}`"
                )
            with c_runner:
                st.info(
                    f"🥈 **Runner-Up:** **{runner_row['Model']}**\n\n"
                    f"CV R²: `{runner_row['CV R2']:.4f}` · Test R²: `{runner_row['Testing R2']:.4f}` · "
                    f"RMSE: `{runner_row['RMSE']:.4f}` · MAE: `{runner_row['MAE']:.4f}`"
                )

        st.dataframe(comp_df, hide_index=True, width="stretch")
        if comparison_chart is not None:
            st.image(str(comparison_chart), caption="Model Comparison (R², Error, Overfit Gap)")
    elif model_info:
        st.json(model_info)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test**."
    )

    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
    with btn_col1:
        run_check = st.button("Run Drift Check", type="primary", width="stretch")
    with btn_col2:
        gen_healthy = st.button("Generate Healthy Sample (50)", width="stretch")
    with btn_col3:
        gen_drift = st.button("Simulate Drift (50)", width="stretch")
    with btn_col4:
        clear_logs = st.button("Clear Logs", width="stretch")

    if gen_healthy:
        generate_sample_inferences(n_samples=50, drift=False, log_path=INFERENCE_LOG_PATH)
        st.rerun()
    if gen_drift:
        generate_sample_inferences(n_samples=50, drift=True, log_path=INFERENCE_LOG_PATH)
        st.rerun()
    if clear_logs:
        if INFERENCE_LOG_PATH.exists():
            INFERENCE_LOG_PATH.unlink()
        st.rerun()

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            try:
                ref_df = load_reference_data()
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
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
                st.dataframe(pd.DataFrame(drift_rows), hide_index=True, width="stretch")
            except FileNotFoundError as exc:
                st.warning(str(exc))

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), width="stretch")
    else:
        st.info("No production inferences logged yet. Submit a prediction in 'Live Inference' or click 'Generate Healthy Sample (50)' above.")
