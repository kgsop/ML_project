from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_ROOT / "dataset" / "isl_landmarks_normalized.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42


def make_models() -> dict[str, object]:
    return {
        "Random Forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=250,
                max_features="sqrt",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=RANDOM_STATE),
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128,),
                early_stopping=True,
                validation_fraction=0.1,
                max_iter=60,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def evaluate(model: object, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    labels = sorted(y_test.unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels).tolist()
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix,
    }


def print_result(name: str, result: dict, split_name: str) -> None:
    print(
        f"{split_name} | {name}: "
        f"accuracy={result['accuracy']:.4f}, "
        f"macro_precision={result['macro_precision']:.4f}, "
        f"macro_recall={result['macro_recall']:.4f}, "
        f"macro_f1={result['macro_f1']:.4f}"
    )


def main() -> None:
    dataframe = pd.read_csv(DATASET_FILE, dtype={"label": str})
    feature_names = [column for column in dataframe.columns if column != "label"]
    x = dataframe[feature_names]
    y = dataframe["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    models = make_models()
    results: dict[str, dict] = {"random_split": {}, "grouped_split": {}}

    print(f"Dataset: {len(dataframe)} rows, {len(feature_names)} features, {y.nunique()} classes")
    print("\nRandom stratified split")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        results["random_split"][name] = evaluate(model, x_test, y_test)
        print_result(name, results["random_split"][name], "random")

    best_name = max(
        results["random_split"],
        key=lambda name: (
            results["random_split"][name]["macro_f1"],
            results["random_split"][name]["accuracy"],
        ),
    )
    print(f"\nSelected for final grouped validation: {best_name}")

    # Adjacent rows often come from visually similar images. Keep blocks together.
    row_numbers = dataframe.groupby("label", sort=False).cumcount()
    groups = dataframe["label"] + "_block_" + (row_numbers // 10).astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_indices, test_indices = next(splitter.split(x, y, groups=groups))
    grouped_model = make_models()[best_name]
    grouped_model.fit(x.iloc[train_indices], y.iloc[train_indices])
    grouped_result = evaluate(grouped_model, x.iloc[test_indices], y.iloc[test_indices])
    results["grouped_split"][best_name] = grouped_result
    print_result(best_name, grouped_result, "grouped blocks")

    final_pipeline = models[best_name]
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    scaler = final_pipeline.named_steps["standardscaler"]
    classifier = final_pipeline.steps[-1][1]
    joblib.dump(classifier, MODEL_DIR / "isl_final_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "isl_scaler.pkl")
    (MODEL_DIR / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    (REPORT_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nSaved:")
    print(f"  {MODEL_DIR / 'isl_final_model.pkl'}")
    print(f"  {MODEL_DIR / 'isl_scaler.pkl'}")
    print(f"  {MODEL_DIR / 'feature_names.json'}")
    print(f"  {REPORT_DIR / 'model_metrics.json'}")
    print("\nPer-class performance for selected model, random split:")
    for label, metrics in results["random_split"][best_name]["per_class"].items():
        print(f"{label}: precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}")


if __name__ == "__main__":
    main()
