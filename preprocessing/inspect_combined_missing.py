import pandas as pd
import os

file_path = os.path.join("dataset", "combined_dataset.csv")

missing_counts = {}

print("CHECKING MISSING VALUES")
print("=" * 40)

for chunk in pd.read_csv(file_path, chunksize=100000):
    counts = chunk.isna().sum()

    for column, count in counts.items():
        missing_counts[column] = (
            missing_counts.get(column, 0) + count
        )

print("\nColumns containing missing values:")

for column, count in missing_counts.items():
    if count > 0:
        print(column, ":", count)

print("\nMISSING VALUE ANALYSIS COMPLETED!")