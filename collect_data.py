import cv2
import mediapipe as mp
import csv
import os

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# -----------------------------
# SETTINGS
# -----------------------------

LABEL = "No"  
SAMPLES = 300

os.makedirs("dataset", exist_ok=True)

csv_file = f"dataset/{LABEL}.csv"

# -----------------------------
# MEDIAPIPE SETUP
# -----------------------------

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

cap = cv2.VideoCapture(0)

# -----------------------------
# CSV SETUP
# -----------------------------

with open(csv_file, "w", newline="") as file:

    writer = csv.writer(file)

    # Header
    header = []

    for i in range(21):
        header.append(f"x{i}")
        header.append(f"y{i}")
        header.append(f"z{i}")

    header.append("label")

    writer.writerow(header)

    # -----------------------------
    # START MEDIAPIPE
    # -----------------------------

    with HandLandmarker.create_from_options(options) as landmarker:

        count = 0

        while count < SAMPLES:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect(mp_image)

            # -----------------------------
            # HAND DETECTED
            # -----------------------------

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                row = []

                for landmark in hand:

                    row.append(landmark.x)
                    row.append(landmark.y)
                    row.append(landmark.z)

                row.append(LABEL)

                writer.writerow(row)

                count += 1

                cv2.putText(
                    frame,
                    f"Samples: {count}/{SAMPLES}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Show your hand!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Collecting HELLO",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

cap.release()
cv2.destroyAllWindows()

print("Dataset collection complete!")
print(f"Saved to: {csv_file}")
