"""Shared MediaPipe landmark normalization used by dataset and webcam code."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

LANDMARK_COUNT = 21
COORDINATES = 3
HAND_FEATURES = LANDMARK_COUNT * COORDINATES
FEATURE_NAMES = [
    f"{hand}_{axis}{index}"
    for hand in ("left", "right")
    for index in range(LANDMARK_COUNT)
    for axis in ("x", "y", "z")
]


def normalize_hand(landmarks: Sequence[Any]) -> np.ndarray:
    """Return 63 wrist-relative, scale-normalized landmark values."""
    points = np.asarray(
        [[landmark.x, landmark.y, landmark.z] for landmark in landmarks],
        dtype=np.float32,
    )
    if points.shape != (LANDMARK_COUNT, COORDINATES):
        raise ValueError(f"Expected 21 landmarks, got shape {points.shape}")

    points = points - points[0]
    scale = float(np.linalg.norm(points[9]))
    if scale < 1e-6:
        scale = float(np.linalg.norm(points[5]))
    if scale < 1e-6:
        scale = 1.0
    return (points / scale).reshape(-1)


def landmarks_to_features(
    hand_landmarks: Sequence[Sequence[Any]],
    handedness: Sequence[Sequence[Any]],
) -> np.ndarray:
    """Place normalized detections into fixed left/right 126-feature slots."""
    features = np.zeros(HAND_FEATURES * 2, dtype=np.float32)

    for index, landmarks in enumerate(hand_landmarks):
        if index >= len(handedness) or len(handedness[index]) == 0:
            continue
        side = handedness[index][0].category_name.lower()
        if side not in ("left", "right"):
            continue
        offset = 0 if side == "left" else HAND_FEATURES
        features[offset : offset + HAND_FEATURES] = normalize_hand(landmarks)

    return features


def make_header() -> list[str]:
    return FEATURE_NAMES + ["label"]
