import os
import time
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

print("NETWORK ATTACK DETECTION")
print("RANDOM FOREST MODEL TRAINING")
print("=" * 50)

# Load processed datasets
train = pd.read_csv("dataset/train_processed.csv")
test = pd.read_csv("dataset/test_processed.csv")

# Separate input features and target labels
X_train = train.drop(columns=["Label", "BinaryLabel"])
X_test = test.drop(columns=["Label", "BinaryLabel"])

# Convert target labels into numbers
y_train = train["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

y_test = test["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

# Check target labels
if y_train.isna().any() or y_test.isna().any():
    raise ValueError("Unexpected target labels found!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of features:", X_train.shape[1])

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=2
)

print("\nStarting model training...")
start_time = time.time()

model.fit(X_train, y_train)

end_time = time.time()

print("\nMODEL TRAINING COMPLETED!")
print("Training time:", round(end_time - start_time, 2), "seconds")

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("Model saved successfully!")
print("Saved at: models/random_forest_model.pkl")