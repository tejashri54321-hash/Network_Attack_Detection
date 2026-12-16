import os
import pandas as pd
from sklearn.impute import SimpleImputer

train_path = "dataset/train_dataset.csv"
test_path = "dataset/test_dataset.csv"

print("HANDLING MISSING VALUES")
print("=" * 45)

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

# Select numerical feature columns
exclude_columns = ["Label", "BinaryLabel"]

feature_columns = [
    col for col in train.select_dtypes(include="number").columns
    if col not in exclude_columns
]

# Calculate medians using training data only
imputer = SimpleImputer(strategy="median")

train[feature_columns] = imputer.fit_transform(
    train[feature_columns]
)

# Apply training medians to testing data
test[feature_columns] = imputer.transform(
    test[feature_columns]
)

# Save processed datasets
train.to_csv("dataset/train_processed.csv", index=False)
test.to_csv("dataset/test_processed.csv", index=False)

print("Training missing values:", train[feature_columns].isna().sum().sum())
print("Testing missing values:", test[feature_columns].isna().sum().sum())

print("Training records:", len(train))
print("Testing records:", len(test))

print("\nMISSING VALUE HANDLING COMPLETED!")