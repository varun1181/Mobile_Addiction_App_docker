from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path("data/raw/phone_addiction_dataset.csv")
TRAIN_DATA_PATH = Path("data/processed/train_features.csv")
TEST_DATA_PATH = Path("data/processed/test_features.csv")

EXPECTED_RAW_COLUMNS = [
    "Name",
    "Age",
    "Gender",
    "Location",
    "Daily_Usage_Hours",
    "Sleep_Hours",
    "Interllectual_Performance",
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
    "Addiction_Level",
]

EXPECTED_PROCESSED_FEATURES = [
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

EXPECTED_TARGET = "Addiction_Level"
VALID_GENDERS = {"Female", "Male", "Other"}
VALID_PURPOSES = {"Browsing", "Education", "Gaming", "Other", "Social Media"}


def test_raw_dataset_exists_and_valid():
    """Verify raw mobile addiction dataset exists, has expected columns, and no nulls."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 6000, f"Expected 6000 rows in raw dataset, got {len(df)}"
    for col in EXPECTED_RAW_COLUMNS:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df.isnull().sum().sum() == 0, "Null values found in raw dataset"
    assert set(df["Gender"].str.strip().unique()) == VALID_GENDERS
    assert set(df["Phone_Usage_Purpose"].str.strip().unique()) == VALID_PURPOSES
    assert df[EXPECTED_TARGET].between(1.0, 10.0).all()


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test feature splits exist, drop identifiers, and match deduplicated total."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # 6000 raw rows - 32 exact duplicate rows = 5968 distinct rows
    total_rows = len(train_df) + len(test_df)
    assert total_rows == 5968, f"Expected 5968 deduplicated rows across splits, got {total_rows}"

    for split_df in (train_df, test_df):
        assert "Name" not in split_df.columns
        assert "Location" not in split_df.columns
        assert "Interllectual_Performance" not in split_df.columns
        for col in EXPECTED_PROCESSED_FEATURES + [EXPECTED_TARGET]:
            assert col in split_df.columns, f"Missing column {col}"
        assert split_df.isnull().sum().sum() == 0
        assert set(split_df["Gender"].unique()) == VALID_GENDERS
        assert set(split_df["Phone_Usage_Purpose"].unique()) == VALID_PURPOSES
        assert split_df[EXPECTED_TARGET].between(1.0, 10.0).all()
