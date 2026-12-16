import os
import pandas as pd

file_path = os.path.join("dataset", "combined_dataset.csv")

print("VERIFYING COMBINED DATASET")
print("=" * 40)

data = pd.read_csv(file_path, nrows=5)

print("Number of columns:", len(data.columns))
print("Column names:")
print(data.columns.tolist())

# Count total records without loading everything into memory
total_rows = sum(
    len(chunk)
    for chunk in pd.read_csv(file_path, chunksize=100000)
)

print("\nTotal records:", total_rows)
print("\nVerification completed!")