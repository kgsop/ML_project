import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load our MediaPipe dataset
df = pd.read_csv(
    "dataset/isl_landmarks.csv",
    dtype={"label": str}
)

print("Dataset shape:", df.shape)

# Separate features and labels
X = df.drop("label", axis=1)
y = df["label"]

print("Features:", X.shape)
print("Classes:", y.nunique())
print("Labels:", sorted(y.unique()))

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training complete!")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("==============================")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import joblib

joblib.dump(model, "models/isl_model.pkl")

print("\nModel saved to models/isl_model.pkl")