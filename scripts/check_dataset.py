from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_ROOT / "dataset" / "isl_landmarks_normalized.csv"
EXPECTED_CLASSES = {
    *[str(number) for number in range(1, 10)],
    *list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
}


def main() -> None:
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    dataframe = pd.read_csv(DATASET_FILE, dtype={"label": str})
    feature_columns = [column for column in dataframe.columns if column != "label"]
    numeric = dataframe[feature_columns]
    labels = set(dataframe["label"].dropna())

    print(f"Rows: {len(dataframe)}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Classes: {len(labels)}")
    print(f"Labels: {sorted(labels)}")
    print(f"Unexpected classes: {sorted(labels - EXPECTED_CLASSES)}")
    print(f"Missing expected classes: {sorted(EXPECTED_CLASSES - labels)}")
    print(f"Unexpected NaN values: {int(dataframe.isna().sum().sum())}")
    print(f"Duplicate rows: {int(dataframe.duplicated().sum())}")

    print("\nClass distribution:")
    print(dataframe["label"].value_counts().sort_index().to_string())
    print("\nFeature ranges:")
    print(pd.DataFrame({"min": numeric.min(), "max": numeric.max(), "mean": numeric.mean()}).to_string())

    if len(feature_columns) != 126:
        raise ValueError(f"Expected 126 features, found {len(feature_columns)}")
    if labels != EXPECTED_CLASSES:
        raise ValueError("Dataset does not contain exactly the expected 35 classes")
    if dataframe.isna().any().any():
        raise ValueError("Dataset contains NaN values")


if __name__ == "__main__":
    main()
