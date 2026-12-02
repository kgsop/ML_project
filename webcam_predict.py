import cv2
import mediapipe as mp
import joblib
import numpy as np

# ==============================
# LOAD MODEL
# ==============================

model = joblib.load("models/isl_model.pkl")

# ==============================
# MEDIAPIPE SETUP
# ==============================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

# ==============================
# DRAWING CONNECTIONS
# ==============================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ==============================
# WEBCAM
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

print("Webcam started!")
print("Press Q to quit.")

timestamp = 0
frame_count = 0
last_prediction = "No hand detected"

# ==============================
# MEDIAPIPE
# ==============================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to read webcam")
            break

        original_frame = frame.copy()

        # RGB
        rgb = cv2.cvtColor(
            original_frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp += 1
        frame_count += 1

        # Detect hands
        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        # ==============================
        # DRAW HAND LANDMARKS
        # ==============================

        for hand_landmarks in result.hand_landmarks:

            # Draw dots
            for landmark in hand_landmarks:

                x = int(
                    landmark.x * original_frame.shape[1]
                )

                y = int(
                    landmark.y * original_frame.shape[0]
                )

                cv2.circle(
                    original_frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Draw connecting lines
            for start_idx, end_idx in HAND_CONNECTIONS:

                start = hand_landmarks[start_idx]
                end = hand_landmarks[end_idx]

                x1 = int(
                    start.x * original_frame.shape[1]
                )

                y1 = int(
                    start.y * original_frame.shape[0]
                )

                x2 = int(
                    end.x * original_frame.shape[1]
                )

                y2 = int(
                    end.y * original_frame.shape[0]
                )

                cv2.line(
                    original_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

        # ==============================
        # CREATE 126 FEATURES
        # ==============================

        features = np.zeros(
            126,
            dtype=np.float32
        )

        if result.hand_landmarks:

            for i, hand_landmarks in enumerate(
                result.hand_landmarks
            ):

                if i >= len(result.handedness):
                    continue

                handedness = (
                    result.handedness[i][0].category_name
                )

                if handedness == "Left":
                    start = 0
                else:
                    start = 63

                for j, landmark in enumerate(
                    hand_landmarks
                ):

                    features[start + j * 3] = landmark.x
                    features[start + j * 3 + 1] = landmark.y
                    features[start + j * 3 + 2] = landmark.z

            # ==============================
            # PREDICT EVERY 5TH FRAME
            # ==============================

            if frame_count % 5 == 0:

                last_prediction = model.predict(
                    features.reshape(1, -1)
                )[0]

        else:

            last_prediction = "No hand detected"

        # ==============================
        # MIRROR DISPLAY
        # ==============================

        display_frame = cv2.flip(
            original_frame,
            1
        )

        # Prediction
        cv2.putText(
            display_frame,
            f"Prediction: {last_prediction}",
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

        cv2.putText(
            display_frame,
            "Press Q to quit",
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "ISL Recognition",
            display_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()