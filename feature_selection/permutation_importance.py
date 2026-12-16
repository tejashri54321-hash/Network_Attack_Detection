import os
import joblib
import pandas as pd

from sklearn.inspection import permutation_importance

print("NETWORK ATTACK DETECTION")
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 50)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Load testing dataset
test = pd.read_csv("dataset/test_processed.csv")

# Separate features and target
X_test = test.drop(columns=["Label", "BinaryLabel"])

y_test = test["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

print("Testing records:", len(X_test))
print("Features:", X_test.shape[1])

print("\nCalculating feature importance...")

# Use a reproducible sample to reduce computation time
sample_size = min(10000, len(X_test))
X_sample = X_test.sample(n=sample_size, random_state=42)
y_sample = y_test.loc[X_sample.index]

result = permutation_importance(
    model,
    X_sample,
    y_sample,
    n_repeats=5,
    random_state=42,
    scoring="f1",
    n_jobs=2
)

# Create importance table
importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": result.importances_mean,
    "Standard Deviation": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Save results
os.makedirs("feature_selection", exist_ok=True)

importance_df.to_csv(
    "feature_selection/feature_importance_results.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

print("\nResults saved successfully!")
print("PERMUTATION IMPORTANCE COMPLETED!")