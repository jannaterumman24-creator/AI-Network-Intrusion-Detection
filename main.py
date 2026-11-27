
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load Dataset
data = pd.read_csv(
    BASE_DIR / "dataset" / "network_data.csv"
)

print("===================================")
print(" AI NETWORK INTRUSION DETECTION ")
print("===================================")

print("\nDataset Preview:")
print(data.head())

# Traffic Summary
print("\nNetwork Traffic Summary:")
print(data["label"].value_counts())


# Convert Protocol into Numbers
data["protocol"] = data["protocol"].map({
    "TCP": 0,
    "UDP": 1
})


# Convert Labels into Numbers
data["label"] = data["label"].map({
    "Normal": 0,
    "Attack": 1
})


# Check Dataset
if data.isnull().any().any():
    raise ValueError(
        "Dataset contains missing or invalid values!"
    )

# Select Features and Labels
X = data.drop("label", axis=1)
y = data["label"]

# Check Labels
if set(y.unique()) != {0, 1}:
    raise ValueError(
        "Labels must be 0 = Normal and 1 = Attack"
    )

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Calculate Performance
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)

# Save AI Model
joblib.dump(
    model,
    BASE_DIR / "intrusion_detection_model.pkl"
)

# Save Feature Columns
joblib.dump(
    list(X.columns),
    BASE_DIR / "feature_columns.pkl"
)

# Save Model Performance
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "confusion_matrix": confusion_matrix(
        y_test, predictions
    ).tolist()
}

joblib.dump(
    metrics,
    BASE_DIR / "model_metrics.pkl"
)

# Display Performance
print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test, predictions, zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\n===================================")
print("AI MODEL TRAINED SUCCESSFULLY!")
print("All Model Files Saved Successfully!")
print("===================================")

