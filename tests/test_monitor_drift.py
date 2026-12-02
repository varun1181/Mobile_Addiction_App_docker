import numpy as np
import pandas as pd

from src.monitor_drift import (
    ALL_MODEL_COLUMNS,
    FEATURE_COLUMNS,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def _make_sample_df(n_rows: int = 100, mean: float = 5.0, std: float = 0.5) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    data = {}
    for col in ALL_MODEL_COLUMNS:
        if col == "Gender":
            data[col] = rng.choice(["Female", "Male", "Other"], size=n_rows)
        elif col == "Phone_Usage_Purpose":
            data[col] = rng.choice(["Browsing", "Education", "Gaming", "Other", "Social Media"], size=n_rows)
        else:
            data[col] = rng.normal(mean, std, n_rows)
    return pd.DataFrame(data)


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = _make_sample_df(n_rows=1, mean=5.0, std=0.2)

    log_inference(input_sample, 7.8, risk_level="Very high", log_path=test_log)

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert np.isclose(logged_df.iloc[0]["predicted_addiction_level"], 7.8)
    assert logged_df.iloc[0]["predicted_risk_level"] == "Very high"
    assert "timestamp" in logged_df.columns


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    ref_df = _make_sample_df(n_rows=100, mean=5.0, std=1.0)
    curr_df = ref_df.copy()

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts are detected by the KS test."""
    ref_df = _make_sample_df(n_rows=150, mean=5.0, std=0.5)
    curr_df = _make_sample_df(n_rows=150, mean=15.0, std=0.5)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURE_COLUMNS)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    ref_df = _make_sample_df(n_rows=100, mean=5.0, std=0.5)
    curr_df = _make_sample_df(n_rows=100, mean=10.0, std=0.5)

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify send_drift_alert handles missing webhook without crashing."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": len(FEATURE_COLUMNS),
        "total_features": len(FEATURE_COLUMNS),
        "drift_share_pct": 100.0,
    }
    result = send_drift_alert(report, webhook_url=None)
    assert result is False
