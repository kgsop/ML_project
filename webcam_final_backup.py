from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from scripts.feature_utils import HAND_FEATURES, FEATURE_NAMES, landmarks_to_features

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODEL_DIR / "isl_final_model.pkl"
SCALER_FILE = MODEL_DIR / "isl_scaler.pkl"
FEATURE_FILE = MODEL_DIR / "feature_names.json"
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
SMOOTHING_WINDOW = 10
PREDICT_EVERY = 3


def draw_hands(frame: np.ndarray, result: object) -> None:
    height, width = frame.shape[:2]
    for hand in result.hand_landmarks:
        points = []
        for landmark in hand:
            point = (int(landmark.x * width), int(landmark.y * height))
            points.append(point)
            cv2.circle(frame, point, 5, (0, 220, 100), -1)
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (255, 160, 0), 2)


def main() -> None:
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_names = json.loads(FEATURE_FILE.read_text(encoding="utf-8"))
    if feature_names != FEATURE_NAMES:
        raise ValueError("Saved feature order does not match the shared extractor")
    if len(feature_names) != HAND_FEATURES * 2:
        raise ValueError(f"Expected 126 saved features, found {len(feature_names)}")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_DIR / "hand_landmarker.task")
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam")

    predictions: deque[str] = deque(maxlen=SMOOTHING_WINDOW)
    displayed_prediction = "No hand detected"
    frame_number = 0
    timestamp_ms = 0

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = capture.read()
                if not success:
                    print("Failed to read webcam")
                    break

                frame_number += 1
                timestamp_ms += 33
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    timestamp_ms,
                )
                draw_hands(frame, result)

                if result.hand_landmarks:
                    if frame_number % PREDICT_EVERY == 0:
                        features = landmarks_to_features(
                            result.hand_landmarks,
                            result.handedness,
                        )
                        scaled_features = scaler.transform(features.reshape(1, -1))
                        prediction = str(model.predict(scaled_features)[0])
                        predictions.append(prediction)
                        most_common = Counter(predictions).most_common(1)[0]
                        if most_common[1] >= max(2, len(predictions) // 2):
                            displayed_prediction = most_common[0]
                else:
                    predictions.clear()
                    displayed_prediction = "No hand detected"

                stability = 0
                if predictions:
                    stability = Counter(predictions).get(displayed_prediction, 0)
                display = cv2.flip(frame, 1)
                cv2.putText(
                    display,
                    f"ISL Prediction: {displayed_prediction}",
                    (25, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 255, 0),
                    3,
                )
                cv2.putText(
                    display,
                    f"Stability: {stability}/{SMOOTHING_WINDOW}",
                    (25, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    display,
                    "Press Q to quit",
                    (25, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (220, 220, 220),
                    2,
                )
                cv2.imshow("ISL Recognition", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
