from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from scripts.feature_utils import HAND_FEATURES, FEATURE_NAMES, landmarks_to_features
from speech import SpeechEngine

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
STABILITY_THRESHOLD = 7
PREDICT_EVERY = 3
RELEASE_FRAMES = 5
MAX_TEXT_LENGTH = 80


class PredictionSmoother:
    def __init__(self) -> None:
        self.history: deque[str] = deque(maxlen=SMOOTHING_WINDOW)
        self.accepted = False
        self.last_accepted: str | None = None
        self.unstable_frames = 0

    def update(self, prediction: str | None) -> tuple[str, int, str | None]:
        if prediction is None:
            self.history.clear()
            self.accepted = False
            self.last_accepted = None
            self.unstable_frames = 0
            return "No hand detected", 0, None

        self.history.append(prediction)
        counts = Counter(self.history)
        winner, votes = counts.most_common(1)[0]
        stable = votes >= STABILITY_THRESHOLD
        if stable:
            self.unstable_frames = 0
        else:
            self.unstable_frames += 1
            if self.unstable_frames >= RELEASE_FRAMES:
                self.accepted = False

        accepted_character = None
        if stable and not self.accepted and winner != self.last_accepted:
            accepted_character = winner
            self.accepted = True
            self.last_accepted = winner

        return (winner if stable else "?"), votes, accepted_character

    def reset_for_release(self) -> None:
        self.history.clear()
        self.accepted = False
        self.unstable_frames = 0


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


def add_character(text: str, character: str, mode: str) -> str:
    if mode == "WORD":
        return (text + character)[-MAX_TEXT_LENGTH:]
    return (text + character)[-MAX_TEXT_LENGTH:]


def add_space(text: str, current_word: str, mode: str) -> tuple[str, str]:
    if mode == "WORD":
        return ((text + current_word + " ").strip() + " ")[-MAX_TEXT_LENGTH:], ""
    return (text + " ")[-MAX_TEXT_LENGTH:], current_word


def main() -> None:
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_names = json.loads(FEATURE_FILE.read_text(encoding="utf-8"))
    if feature_names != FEATURE_NAMES or len(feature_names) != HAND_FEATURES * 2:
        raise ValueError("Saved feature order does not match the shared 126-feature extractor")

    speech = SpeechEngine()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam")

    smoother = PredictionSmoother()
    sentence = ""
    current_word = ""
    mode = "CHARACTER"
    frame_number = timestamp_ms = 0
    prediction = "No hand detected"
    stability = 0
    speech_status = ""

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
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                )
                draw_hands(frame, result)

                accepted_character = None
                if result.hand_landmarks:
                    if frame_number % PREDICT_EVERY == 0:
                        features = landmarks_to_features(result.hand_landmarks, result.handedness)
                        scaled_features = scaler.transform(features.reshape(1, -1))
                        raw_prediction = str(model.predict(scaled_features)[0])
                        prediction, stability, accepted_character = smoother.update(raw_prediction)
                else:
                    prediction, stability, _ = smoother.update(None)

                if accepted_character is not None:
                    if mode == "WORD":
                        current_word += accepted_character
                    else:
                        sentence = add_character(sentence, accepted_character, mode)

                display = cv2.flip(frame, 1)
                sentence_display = sentence + (current_word if mode == "WORD" else "")
                lines = [
                    "ISL RECOGNITION",
                    f"Prediction: {prediction}",
                    f"Stability: {stability}/{SMOOTHING_WINDOW}",
                    f"Text: {sentence_display or '(empty)'}",
                    f"Mode: {mode}",
                    "M Mode   SPACE Space   BACKSPACE Delete   C Clear",
                    "P Speak   Q Quit",
                ]
                y = 38
                for index, line in enumerate(lines):
                    scale = 0.95 if index == 0 else 0.62
                    color = (0, 255, 0) if index in (0, 1) else (235, 235, 235)
                    thickness = 2 if index == 0 else 1
                    cv2.putText(display, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
                    y += 31 if index == 0 else 27
                if not speech.available:
                    cv2.putText(display, "Speech unavailable: pip install pyttsx3", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 1)
                elif speech_status:
                    cv2.putText(display, speech_status, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 220), 1)
                cv2.imshow("ISL Recognition", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    mode = "WORD" if mode == "CHARACTER" else "CHARACTER"
                    current_word = ""
                elif key == 32:
                    sentence, current_word = add_space(sentence, current_word, mode)
                    smoother.reset_for_release()
                elif key in (8, 127):
                    if mode == "WORD" and current_word:
                        current_word = current_word[:-1]
                    else:
                        sentence = sentence[:-1]
                elif key == ord("c"):
                    sentence = ""
                    current_word = ""
                    smoother.reset_for_release()
                elif key == ord("p"):
                    text_to_speak = sentence + (current_word if mode == "WORD" else "")
                    if not text_to_speak.strip():
                        speech_status = "Nothing to speak"
                    elif speech.speak(text_to_speak):
                        speech_status = "Speech queued"
                    else:
                        speech_status = "Speech already queued or playing"
    finally:
        speech.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
