from __future__ import annotations

import csv
import os
import argparse
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

try:
    from scripts.feature_utils import landmarks_to_features, make_header
except ModuleNotFoundError:
    from feature_utils import landmarks_to_features, make_header

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = Path(r"C:\Users\kevin\Downloads\archive\Indian")
OUTPUT_FILE = PROJECT_ROOT / "dataset" / "isl_landmarks_normalized.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "hand_landmarker.task"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-index", type=int)
    parser.add_argument("--part-count", type=int)
    parser.add_argument("--part-output", type=Path)
    arguments = parser.parse_args()
    if not DATASET_PATH.is_dir():
        raise FileNotFoundError(f"Raw dataset not found: {DATASET_PATH}")
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"MediaPipe model not found: {MODEL_FILE}")

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    labels = sorted(path for path in DATASET_PATH.iterdir() if path.is_dir())
    if arguments.part_index is not None:
        if arguments.part_count is None or arguments.part_output is None:
            raise ValueError("Shard mode requires --part-count and --part-output")
        labels = labels[arguments.part_index :: arguments.part_count]
        output_file = arguments.part_output
    else:
        output_file = OUTPUT_FILE
    total = successful = failed = 0
    class_counts: Counter[str] = Counter()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_FILE)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with output_file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(make_header())
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            for label_path in labels:
                label = label_path.name
                for image_path in sorted(label_path.iterdir()):
                    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    total += 1
                    image = cv2.imread(os.fspath(image_path))
                    if image is None:
                        failed += 1
                        continue
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    result = landmarker.detect(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    )
                    if not result.hand_landmarks:
                        failed += 1
                        continue
                    features = landmarks_to_features(
                        result.hand_landmarks, result.handedness
                    )
                    writer.writerow([*features.tolist(), label])
                    successful += 1
                    class_counts[label] += 1
                print(f"{label}: {class_counts[label]} saved")

    percentage = successful / total * 100 if total else 0.0
    print("\n================================")
    print("NORMALIZED DATASET COMPLETE")
    print("================================")
    print(f"Total images: {total}")
    print(f"Successful images: {successful}")
    print(f"Failed images: {failed}")
    print(f"Success percentage: {percentage:.2f}%")
    print(f"Classes: {len(class_counts)}")
    print(f"CSV saved to: {output_file}")


if __name__ == "__main__":
    main()
