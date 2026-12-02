# Indian Sign Language Recognition

This project recognizes isolated Indian Sign Language (ISL) characters from a webcam using MediaPipe hand landmarks and classical machine-learning classifiers.

## Pipeline

Raw ISL images are processed one at a time:

1. MediaPipe Hand Landmarker detects up to two hands.
2. MediaPipe handedness places detections into fixed left and right slots.
3. Each hand is normalized around the wrist and divided by its wrist-to-middle-finger MCP scale.
4. The two 63-value hand vectors form exactly 126 numeric features.
5. A stratified train/test split evaluates Random Forest, linear SVM, KNN, and MLP classifiers.
6. The selected model and scaler are used by the real-time webcam application.

This normalization removes most sensitivity to image translation, hand size, and camera distance. Missing hands are represented by 63 zero values.

## Dataset

The source dataset is expected at `C:\Users\kevin\Downloads\archive\Indian`, with one folder for each of the 35 classes:

`1` through `9` and `A` through `Z`.

The original files remain unchanged. The new generated file is:

`dataset/isl_landmarks_normalized.csv`

The existing `dataset/isl_landmarks.csv`, `dataset/hand_angles_datasets.csv`, and model files are retained as benchmarks/backups.

## Setup

Use the project virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies if needed:

```powershell
pip install opencv-python mediapipe numpy pandas scikit-learn joblib
```

## Run the pipeline

From the project root:

```powershell
.\venv\Scripts\python.exe scripts\build_normalized_dataset.py
.\venv\Scripts\python.exe scripts\check_dataset.py
.\venv\Scripts\python.exe scripts\train_models.py
```

The training command creates:

- `models/isl_final_model.pkl`: the selected classifier
- `models/isl_scaler.pkl`: the fitted feature scaler
- `models/feature_names.json`: the exact training feature order
- `reports/model_metrics.json`: metrics and confusion matrices

Launch the final webcam communication demo with:

```powershell
.\venv\Scripts\python.exe webcam_final.py
```

Press `Q` to quit. The app predicts every third frame and uses a ten-prediction majority history. A character is accepted only after at least seven of ten recent predictions agree. The acceptance lock prevents a held sign from being appended repeatedly; release the hand or make the prediction unstable before entering the next character.

## Communication demo

The webcam UI includes two modes:

- **CHARACTER**: each accepted stable sign appends one character.
- **WORD**: accepted signs form a current word; `SPACE` commits that word to the sentence.

The sentence is limited to the last 80 characters. Speech is manual only: press `P` to speak the current text, and a two-second cooldown prevents overlapping repeated requests. Speech is optional; install `pyttsx3` when it is not already available:

```powershell
.\venv\Scripts\python.exe -m pip install pyttsx3
```

The application remains usable without that package and shows a speech-unavailable notice.

### Architecture

```text
Camera
	↓
MediaPipe
	↓
Landmark Normalization
	↓
SVM
	↓
Temporal Smoothing
	↓
Stable Character
	↓
Sentence Builder
	↓
Text-to-Speech (manual P key)
```

### Keyboard controls

| Key | Action |
| --- | --- |
| `M` | Switch CHARACTER / WORD mode |
| `SPACE` | Add a space, or commit the current word |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the sentence |
| `P` | Speak current text manually |
| `Q` | Quit |

## Evaluation notes

A random split can overestimate real-world performance when neighboring images are visually similar. `train_models.py` also evaluates the selected model using grouped blocks of adjacent samples, which is a stricter leakage check for this dataset. Neither score is a substitute for testing with new people, backgrounds, lighting, cameras, and hand poses.

Accuracy, macro precision, macro recall, macro F1, per-class metrics, and confusion matrices are printed and saved in `reports/model_metrics.json`.

The current validated SVM benchmark is approximately 99.95% accuracy on the random split and 99.92% on the grouped validation split, across 41,672 samples and 35 classes. These are dataset validation results, not a guarantee of webcam accuracy.

## Limitations

- The dataset contains isolated character images, not continuous words or sentences.
- MediaPipe handedness and detection quality can vary with occlusion, lighting, image orientation, and camera quality.
- A webcam test with people and conditions absent from the training data is still required.
- The application recognizes isolated signs; it does not infer word boundaries automatically in character mode.
- Speech depends on the locally installed `pyttsx3` engine and operating-system voice configuration.
- Temporal stability reduces jitter but cannot correct signs that are consistently misclassified by the model.
