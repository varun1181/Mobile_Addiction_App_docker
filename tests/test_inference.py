import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/best_model.pkl")
SCHEMA_PATH = Path("models/feature_schema.json")


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def schema():
    assert SCHEMA_PATH.exists(), f"Feature schema not found at {SCHEMA_PATH}"
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_row(schema: dict, overrides: dict) -> dict:
    row = dict(schema["defaults"])
    row.update(overrides)
    eps = float(schema.get("epsilon", 1e-5))
    for new_col, (num, den) in schema.get("ratio_features", {}).items():
        row[new_col] = float(row[num]) / (float(row[den]) + eps)
    return row


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with preprocessor and regressor stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "preprocessor" in step_names, "Pipeline missing 'preprocessor' stage"
    assert "regressor" in step_names, "Pipeline missing 'regressor' stage"


def test_single_row_inference(model, schema):
    """Test inference on a typical user profile."""
    row = _build_row(schema, {
        "Age": 18,
        "Gender": "Female",
        "Daily_Usage_Hours": 5.0,
        "Sleep_Hours": 6.5,
        "Intellectual_Performance": 75,
        "Social_Interactions": 5,
        "Exercise_Hours": 1.0,
        "Anxiety_Level": 6,
        "Depression_Level": 5,
        "Self_Esteem": 6,
        "Screen_Time_Before_Bed": 1.0,
        "Phone_Checks_Per_Day": 82,
        "Apps_Used_Daily": 13,
        "Time_on_Social_Media": 2.5,
        "Time_on_Gaming": 1.5,
        "Time_on_Education": 1.0,
        "Phone_Usage_Purpose": "Social Media",
        "Family_Communication": 5,
        "Weekend_Usage_Hours": 6.0,
    })
    sample = pd.DataFrame([row])[schema["all_columns"]]
    pred = model.predict(sample)
    assert len(pred) == 1
    assert np.isfinite(pred[0])
    assert 0.0 <= float(pred[0]) <= 11.0


def test_batch_inference_and_profile_ordering(model, schema):
    """Test batch inference across low-risk, moderate-risk, and high-risk profiles."""
    low_risk = _build_row(schema, {
        "Daily_Usage_Hours": 1.0,
        "Weekend_Usage_Hours": 1.5,
        "Phone_Checks_Per_Day": 22,
        "Apps_Used_Daily": 5,
        "Screen_Time_Before_Bed": 0.1,
        "Time_on_Social_Media": 0.3,
        "Time_on_Gaming": 0.0,
        "Time_on_Education": 0.7,
        "Sleep_Hours": 8.5,
        "Anxiety_Level": 2,
        "Depression_Level": 2,
        "Phone_Usage_Purpose": "Education",
    })
    moderate_risk = _build_row(schema, {
        "Daily_Usage_Hours": 4.0,
        "Weekend_Usage_Hours": 5.0,
        "Phone_Checks_Per_Day": 65,
        "Apps_Used_Daily": 11,
        "Screen_Time_Before_Bed": 0.8,
        "Time_on_Social_Media": 1.8,
        "Time_on_Gaming": 1.0,
        "Time_on_Education": 1.0,
        "Sleep_Hours": 7.0,
        "Anxiety_Level": 5,
        "Depression_Level": 4,
        "Phone_Usage_Purpose": "Browsing",
    })
    high_risk = _build_row(schema, {
        "Daily_Usage_Hours": 10.0,
        "Weekend_Usage_Hours": 12.5,
        "Phone_Checks_Per_Day": 145,
        "Apps_Used_Daily": 19,
        "Screen_Time_Before_Bed": 2.4,
        "Time_on_Social_Media": 4.8,
        "Time_on_Gaming": 3.5,
        "Time_on_Education": 0.2,
        "Sleep_Hours": 4.0,
        "Anxiety_Level": 9,
        "Depression_Level": 9,
        "Phone_Usage_Purpose": "Social Media",
    })

    batch = pd.DataFrame([low_risk, moderate_risk, high_risk])[schema["all_columns"]]
    preds = model.predict(batch)
    assert preds.shape == (3,)
    assert np.all(np.isfinite(preds))
    assert float(preds[2]) > float(preds[0])


def test_prediction_determinism(model, schema):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    row = _build_row(schema, {"Daily_Usage_Hours": 4.5, "Sleep_Hours": 7.0})
    sample = pd.DataFrame([row])[schema["all_columns"]]
    pred_1 = float(model.predict(sample)[0])
    pred_2 = float(model.predict(sample)[0])
    assert pred_1 == pred_2
