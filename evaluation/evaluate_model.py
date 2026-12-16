import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("NETWORK ATTACK DETECTION")
print("MODEL EVALUATION")
print("=" * 50)

# Load testing data
test = pd.read_csv("dataset/test_processed.csv")

X_test = test.drop(columns=["Label", "BinaryLabel"])

y_test = test["BinaryLabel"].astype(str).str.strip().str.upper().map({
    "BENIGN": 0,
    "ATTACK": 1
})

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Predict network traffic
print("Predicting test data...")
y_pred = model.predict(X_test)

# Calculate evaluation metrics
print("\nACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["BENIGN", "ATTACK"]
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nMODEL EVALUATION COMPLETED!")