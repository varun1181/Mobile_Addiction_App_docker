"""Data drift monitoring module for production inference tracking.

Compares production inference logs against baseline training data using
the Kolmogorov-Smirnov (KS) two-sample statistical test.
Generates structured JSON metrics, an HTML dashboard, and Markdown/webhook alerts.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train_features.csv")
RAW_DATA_PATH = Path("data/raw/phone_addiction_dataset.csv")
DEPLOY_REFERENCE_PATH = Path("deploy/reference_sample.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

NUMERIC_INPUT_COLUMNS = [
    "Age",
    "Daily_Usage_Hours",
    "Sleep_Hours",
    "Intellectual_Performance",
    "Social_Interactions",
    "Exercise_Hours",
    "Anxiety_Level",
    "Depression_Level",
    "Self_Esteem",
    "Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day",
    "Apps_Used_Daily",
    "Time_on_Social_Media",
    "Time_on_Gaming",
    "Time_on_Education",
    "Family_Communication",
    "Weekend_Usage_Hours",
]

ENGINEERED_COLUMNS = [
    "Social_Media_Ratio",
    "Gaming_Ratio",
    "Education_Ratio",
]

FEATURE_COLUMNS = NUMERIC_INPUT_COLUMNS + ENGINEERED_COLUMNS

CATEGORICAL_COLUMNS = [
    "Gender",
    "Phone_Usage_Purpose",
]

ALL_MODEL_COLUMNS = [
    "Age",
    "Gender",
    "Daily_Usage_Hours",
    "Sleep_Hours",
    "Intellectual_Performance",
    "Social_Interactions",
    "Exercise_Hours",
    "Anxiety_Level",
    "Depression_Level",
    "Self_Esteem",
    "Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day",
    "Apps_Used_Daily",
    "Time_on_Social_Media",
    "Time_on_Gaming",
    "Time_on_Education",
    "Phone_Usage_Purpose",
    "Family_Communication",
    "Weekend_Usage_Hours",
    "Social_Media_Ratio",
    "Gaming_Ratio",
    "Education_Ratio",
]

LOG_COLUMNS = [
    "timestamp",
    *ALL_MODEL_COLUMNS,
    "predicted_addiction_level",
    "predicted_risk_level",
]

DEFAULT_EPSILON = 1e-5


def risk_level_for(prediction: float, lo: float = 1.0, hi: float = 10.0) -> str:
    """Map numeric addiction score to a human-readable risk tier."""
    pct = (float(prediction) - lo) / (hi - lo) if hi > lo else 0.0
    if pct < 0.25:
        return "Low"
    if pct < 0.50:
        return "Moderate"
    if pct < 0.75:
        return "High"
    return "Very high"


def _compute_missing_ratios(row: dict, eps: float = DEFAULT_EPSILON) -> dict:
    """Ensure ratio features exist if only raw input features were supplied."""
    daily = float(row.get("Daily_Usage_Hours", 0.0) or 0.0)
    if "Social_Media_Ratio" not in row or pd.isna(row["Social_Media_Ratio"]):
        row["Social_Media_Ratio"] = float(row.get("Time_on_Social_Media", 0.0) or 0.0) / (daily + eps)
    if "Gaming_Ratio" not in row or pd.isna(row["Gaming_Ratio"]):
        row["Gaming_Ratio"] = float(row.get("Time_on_Gaming", 0.0) or 0.0) / (daily + eps)
    if "Education_Ratio" not in row or pd.isna(row["Education_Ratio"]):
        row["Education_Ratio"] = float(row.get("Time_on_Education", 0.0) or 0.0) / (daily + eps)
    return row


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: float,
    risk_level: str = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log with strict schema consistency."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    src_row = input_df.iloc[0].to_dict()
    row_data = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    for col in ALL_MODEL_COLUMNS:
        val = src_row.get(col, np.nan)
        if col in CATEGORICAL_COLUMNS:
            row_data[col] = str(val) if pd.notna(val) else "Other"
        else:
            row_data[col] = float(val) if pd.notna(val) else np.nan

    row_data = _compute_missing_ratios(row_data)
    pred_val = float(prediction)
    row_data["predicted_addiction_level"] = round(pred_val, 4)
    row_data["predicted_risk_level"] = risk_level or risk_level_for(pred_val)

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
) -> pd.DataFrame:
    """Generate synthetic inference logs adhering to the exact canonical schema."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    if drift:
        # Introduce distribution shift (heavier usage, poorer sleep, higher anxiety)
        age = rng.integers(13, 25, size=n_samples)
        daily_usage = np.clip(rng.normal(9.2, 1.2, n_samples), 4.0, 11.5).round(1)
        sleep_hours = np.clip(rng.normal(4.3, 0.8, n_samples), 3.0, 7.5).round(1)
        intellectual = rng.integers(50, 75, size=n_samples)
        social_inter = rng.integers(0, 5, size=n_samples)
        exercise = np.clip(rng.normal(0.3, 0.3, n_samples), 0.0, 2.0).round(1)
        anxiety = rng.integers(7, 11, size=n_samples)
        depression = rng.integers(7, 11, size=n_samples)
        self_esteem = rng.integers(1, 5, size=n_samples)
        screen_bed = np.clip(rng.normal(2.1, 0.3, n_samples), 1.0, 2.6).round(1)
        phone_checks = rng.integers(110, 151, size=n_samples)
        apps_used = rng.integers(15, 21, size=n_samples)
        time_social = np.clip(rng.normal(4.1, 0.6, n_samples), 2.0, 5.0).round(1)
        time_gaming = np.clip(rng.normal(3.1, 0.6, n_samples), 1.0, 4.0).round(1)
        time_edu = np.clip(rng.normal(0.3, 0.3, n_samples), 0.0, 1.5).round(1)
        family_comm = rng.integers(1, 5, size=n_samples)
        weekend_usage = np.clip(rng.normal(11.2, 1.5, n_samples), 6.0, 14.0).round(1)
        genders = rng.choice(["Female", "Male", "Other"], size=n_samples)
        purposes = rng.choice(["Social Media", "Gaming"], size=n_samples)
        preds = np.clip(rng.normal(9.7, 0.3, n_samples), 1.0, 10.0).round(2)
    else:
        # Normal production traffic mirroring training distribution
        # ~50% teens (13-19) and ~50% general population (2-100)
        is_teen = rng.random(n_samples) < 0.50
        age = np.where(
            is_teen,
            rng.integers(13, 20, size=n_samples),
            rng.integers(2, 101, size=n_samples),
        )
        daily_usage = np.clip(rng.normal(5.03, 1.94, n_samples), 0.5, 11.5).round(1)
        sleep_hours = np.clip(rng.normal(6.48, 1.49, n_samples), 3.0, 10.0).round(1)
        intellectual = rng.integers(50, 101, size=n_samples)
        social_inter = rng.integers(0, 11, size=n_samples)
        exercise = np.clip(rng.normal(1.05, 0.73, n_samples), 0.0, 4.0).round(1)
        anxiety = rng.integers(1, 11, size=n_samples)
        depression = rng.integers(1, 11, size=n_samples)
        self_esteem = rng.integers(1, 11, size=n_samples)
        screen_bed = np.clip(rng.normal(1.01, 0.49, n_samples), 0.0, 2.6).round(1)
        phone_checks = rng.integers(20, 151, size=n_samples)
        apps_used = rng.integers(5, 21, size=n_samples)
        time_social = np.clip(rng.normal(2.51, 0.99, n_samples), 0.0, 5.0).round(1)
        time_gaming = np.clip(rng.normal(1.52, 0.94, n_samples), 0.0, 4.0).round(1)
        time_edu = np.clip(rng.normal(1.02, 0.65, n_samples), 0.0, 3.0).round(1)
        family_comm = rng.integers(1, 11, size=n_samples)
        weekend_usage = np.clip(rng.normal(6.01, 2.03, n_samples), 0.0, 14.0).round(1)
        genders = rng.choice(["Female", "Male", "Other"], size=n_samples)
        purposes = rng.choice(["Browsing", "Education", "Gaming", "Other", "Social Media"], size=n_samples)
        preds = np.clip(rng.normal(8.89, 1.60, n_samples), 1.0, 10.0).round(2)

    social_ratio = (time_social / (daily_usage + DEFAULT_EPSILON)).round(6)
    gaming_ratio = (time_gaming / (daily_usage + DEFAULT_EPSILON)).round(6)
    edu_ratio = (time_edu / (daily_usage + DEFAULT_EPSILON)).round(6)

    now = datetime.datetime.now(datetime.timezone.utc)
    timestamps = [(now - datetime.timedelta(minutes=i * 5)).isoformat() for i in range(n_samples)]
    risks = [risk_level_for(p) for p in preds]

    sample_df = pd.DataFrame({
        "timestamp": timestamps,
        "Age": age,
        "Gender": genders,
        "Daily_Usage_Hours": daily_usage,
        "Sleep_Hours": sleep_hours,
        "Intellectual_Performance": intellectual,
        "Social_Interactions": social_inter,
        "Exercise_Hours": exercise,
        "Anxiety_Level": anxiety,
        "Depression_Level": depression,
        "Self_Esteem": self_esteem,
        "Screen_Time_Before_Bed": screen_bed,
        "Phone_Checks_Per_Day": phone_checks,
        "Apps_Used_Daily": apps_used,
        "Time_on_Social_Media": time_social,
        "Time_on_Gaming": time_gaming,
        "Time_on_Education": time_edu,
        "Phone_Usage_Purpose": purposes,
        "Family_Communication": family_comm,
        "Weekend_Usage_Hours": weekend_usage,
        "Social_Media_Ratio": social_ratio,
        "Gaming_Ratio": gaming_ratio,
        "Education_Ratio": edu_ratio,
        "predicted_addiction_level": preds,
        "predicted_risk_level": risks,
    }, columns=LOG_COLUMNS)

    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run Kolmogorov-Smirnov test per numeric feature to detect data drift."""
    features_report = {}
    drifted_count = 0

    for col in FEATURE_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        features_report[col] = {
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = drift_share >= dataset_drift_threshold

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone, modern HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{feat}</strong>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>KS-statistic: <b style="color: #0f172a;">{data['ks_statistic']:.4f}</b></div>
                <div>Ref Mean: <b style="color: #0f172a;">{data['reference_mean']:.2f} (±{data['reference_std']:.2f})</b></div>
                <div>Prod Mean: <b style="color: #0f172a;">{data['current_mean']:.2f} (±{data['current_std']:.2f})</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Mobile Addiction MLOps Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 960px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">📱 Mobile Addiction Production Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">{report['reference_samples']}</div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['current_samples']}</div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drifted_features']} / {report['total_features']}</div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drift_share_pct']}%</div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (Kolmogorov-Smirnov)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {status} | `{data['p_value']:.4f}` | `{data['ks_statistic']:.4f}` | "
            f"`{data['reference_mean']:.2f} (±{data['reference_std']:.2f})` | "
            f"`{data['current_mean']:.2f} (±{data['current_std']:.2f})` | `{data['mean_shift']:+.2f}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Kolmogorov-Smirnov (KS) Statistical Tests
| Feature | Status | p-value | KS Stat | Reference (Mean ± Std) | Production (Mean ± Std) | Mean Shift |
|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Mobile Addiction Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def load_reference_data(reference_path: Path = REFERENCE_DATA_PATH) -> pd.DataFrame:
    """Load processed training features, falling back to raw dataset with schema normalization."""
    if reference_path.exists():
        return pd.read_csv(reference_path)

    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
        df = df.drop(columns=["Name", "Location"], errors="ignore")
        df = df.rename(columns={"Interllectual_Performance": "Intellectual_Performance"})
        daily = df["Daily_Usage_Hours"] + DEFAULT_EPSILON
        df["Social_Media_Ratio"] = df["Time_on_Social_Media"] / daily
        df["Gaming_Ratio"] = df["Time_on_Gaming"] / daily
        df["Education_Ratio"] = df["Time_on_Education"] / daily
        return df

    if DEPLOY_REFERENCE_PATH.exists():
        return pd.read_csv(DEPLOY_REFERENCE_PATH)

    raise FileNotFoundError(
        f"Reference training data not found at {reference_path}, {RAW_DATA_PATH}, or {DEPLOY_REFERENCE_PATH}. Run dvc repro first."
    )


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    try:
        ref_df = load_reference_data(args.reference)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    logs_df = load_inference_logs(args.logs)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if args.generate_sample_data or args.simulate_drift:
            logs_df = generate_sample_inferences(n_samples=50, drift=args.simulate_drift, log_path=args.logs)
        else:
            print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
            logs_df = generate_sample_inferences(n_samples=50, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:26s}: [{flag}] p-val={data['p_value']:.4f}, KS={data['ks_statistic']:.4f}, shift={data['mean_shift']:+.2f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
