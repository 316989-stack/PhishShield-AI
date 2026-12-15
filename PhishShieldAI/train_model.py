
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

print("===================================")
print("       PHISHSHIELD AI TRAINING")
print("===================================")

# STEP 1: Load dataset

print("\nLoading dataset...")

data = pd.read_csv("phishshield_training_dataset.csv")

# STEP 2: Check required columns

required = ["subject", "body", "label"]

for column in required:
    if column not in data.columns:
        raise ValueError(f"Missing column: {column}")

# STEP 3: Clean data

data["subject"] = data["subject"].fillna("").astype(str)
data["body"] = data["body"].fillna("").astype(str)

data["text"] = data["subject"] + " " + data["body"]

data["label"] = (
    data["label"].astype(str).str.strip().str.lower()
)

data["label"] = data["label"].map({
    "phishing": "Phishing",
    "legitimate": "Legitimate"
})

data = data.dropna(subset=["label"])
data = data[data["text"].str.strip() != ""]

print("\nDataset categories:")
print(data["label"].value_counts())

# STEP 4: Separate training and testing data

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining emails:", len(X_train))
print("Testing emails:", len(X_test))

# STEP 5: Build machine learning pipeline

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# STEP 6: Train AI

print("\nTraining AI model...")

model.fit(X_train, y_train)

print("AI training completed!")

# STEP 7: Test model

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    pos_label="Phishing",
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    pos_label="Phishing",
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    pos_label="Phishing",
    zero_division=0
)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")
print(f"F1 Score:  {f1:.2%}")

print("\nDetailed Report:")

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print(report)

# STEP 8: Create results folder

Path("results").mkdir(exist_ok=True)

# STEP 9: Save evaluation report

with open("results/evaluation_report.txt", "w") as file:
    file.write("PHISHSHIELD AI EVALUATION\n\n")
    file.write(f"Accuracy: {accuracy:.2%}\n")
    file.write(f"Precision: {precision:.2%}\n")
    file.write(f"Recall: {recall:.2%}\n")
    file.write(f"F1 Score: {f1:.2%}\n\n")
    file.write(report)

# STEP 10: Create confusion matrix

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=["Legitimate", "Phishing"],
    cmap="Blues"
)

plt.title("PhishShield AI Confusion Matrix")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.close()

# STEP 11: Save trained model

joblib.dump(model, "phishshield_model.joblib")

print("\n===================================")
print("PHISHSHIELD AI TRAINING SUCCESSFUL!")
print("===================================")

print("\nFiles created:")
print("1. phishshield_model.joblib")
print("2. results/evaluation_report.txt")
print("3. results/confusion_matrix.png")
