import os
import time
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

print("NETWORK ATTACK DETECTION")
print("SELECTED FEATURE RANDOM FOREST TRAINING")
print("=" * 50)

# Load processed datasets
train = pd.read_csv("dataset/train_processed.csv")

# Load selected top 15 features
selected = pd.read_csv(
    "feature_selection/selected_features.csv"
)

features = selected["Selected Features"].tolist()

# Prepare training data
X_train = train[features]

y_train = train["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

if y_train.isna().any():
    raise ValueError("Unexpected target labels found!")

print("Training records:", len(X_train))
print("Selected features:", len(features))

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

print("\nStarting training...")

start_time = time.time()
model.fit(X_train, y_train)
end_time = time.time()

print("\nTRAINING COMPLETED!")
print("Training time:", round(end_time - start_time, 2), "seconds")

# Save the selected-feature model separately
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_selected_model.pkl"
)

print("\nSelected-feature model saved successfully!")