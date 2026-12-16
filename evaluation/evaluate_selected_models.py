import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("NETWORK ATTACK DETECTION")
print("SELECTED FEATURE MODEL EVALUATION")
print("=" * 50)

# Load test dataset
test = pd.read_csv("dataset/test_processed.csv")

# Load selected features
selected = pd.read_csv(
    "feature_selection/selected_features.csv"
)

features = selected["Selected Features"].tolist()

# Prepare testing data
X_test = test[features]

y_test = test["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

if y_test.isna().any():
    raise ValueError("Unexpected target labels found!")

# Load selected-feature model
model = joblib.load(
    "models/random_forest_selected_model.pkl"
)

# Predict
predictions = model.predict(X_test)

# Evaluation
print("\nACCURACY:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["BENIGN", "ATTACK"]
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nSELECTED FEATURE MODEL EVALUATION COMPLETED!")