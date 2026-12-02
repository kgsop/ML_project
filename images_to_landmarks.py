import cv2
import mediapipe as mp
import os
import csv

# --------------------------------
# PATHS
# --------------------------------

dataset_path = r"C:\Users\kevin\Downloads\archive\Indian"
output_file = "dataset/isl_landmarks.csv"

# --------------------------------
# MEDIAPIPE SETUP
# --------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

# --------------------------------
# CSV HEADER
# --------------------------------

header = []

for hand in ["hand1", "hand2"]:
    for i in range(21):
        header.extend([
            f"{hand}_x{i}",
            f"{hand}_y{i}",
            f"{hand}_z{i}"
        ])

header.append("label")

os.makedirs("dataset", exist_ok=True)

total_images = 0
saved_images = 0
failed_images = 0

class_stats = {}

# --------------------------------
# START PROCESSING
# --------------------------------

with open(output_file, "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(header)

    with HandLandmarker.create_from_options(options) as landmarker:

        for label in sorted(os.listdir(dataset_path)):

            folder = os.path.join(dataset_path, label)

            if not os.path.isdir(folder):
                continue

            images = [
                f for f in os.listdir(folder)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                )
            ]

            class_saved = 0
            class_failed = 0

            print(f"\nProcessing class: {label}")

            for index, filename in enumerate(images):

                path = os.path.join(folder, filename)

                image = cv2.imread(path)

                if image is None:
                    failed_images += 1
                    class_failed += 1
                    continue

                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect(mp_image)

                total_images += 1

                # No hand detected
                if not result.hand_landmarks:
                    failed_images += 1
                    class_failed += 1
                    continue

                row = []

                # -------------------------
                # HAND 1
                # -------------------------

                hand1 = result.hand_landmarks[0]

                for landmark in hand1:
                    row.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                # -------------------------
                # HAND 2
                # -------------------------

                if len(result.hand_landmarks) >= 2:

                    hand2 = result.hand_landmarks[1]

                    for landmark in hand2:
                        row.extend([
                            landmark.x,
                            landmark.y,
                            landmark.z
                        ])

                else:

                    # No second hand
                    row.extend([0.0] * 63)

                # Label
                row.append(label)

                writer.writerow(row)

                saved_images += 1
                class_saved += 1

                # Progress
                if (index + 1) % 200 == 0:
                    print(
                        f"  {index + 1}/{len(images)} processed"
                    )

            class_stats[label] = (
                class_saved,
                class_failed
            )

            print(
                f"{label}: "
                f"{class_saved} saved, "
                f"{class_failed} failed"
            )

# --------------------------------
# FINAL REPORT
# --------------------------------

print("\n================================")
print("DATASET CREATION COMPLETE")
print("================================")

print(f"Total images: {total_images}")
print(f"Saved: {saved_images}")
print(f"Failed: {failed_images}")

if total_images > 0:
    print(
        f"Success rate: "
        f"{saved_images / total_images * 100:.2f}%"
    )

print("\nCLASS STATISTICS")
print("--------------------------------")

for label, stats in class_stats.items():

    saved, failed = stats

    print(
        f"{label}: "
        f"{saved} saved | "
        f"{failed} failed"
    )

print("--------------------------------")
print(f"CSV saved to: {output_file}")