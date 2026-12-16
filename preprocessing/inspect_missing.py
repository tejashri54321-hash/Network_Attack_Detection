import os
import pandas as pd

cleaned_path = os.path.join("dataset", "cleaned")

print("NETWORK ATTACK DETECTION")
print("MISSING VALUE ANALYSIS")
print("=" * 60)

for file in os.listdir(cleaned_path):

    if file.endswith(".csv"):

        file_path = os.path.join(cleaned_path, file)

        missing_counts = {}

        for chunk in pd.read_csv(file_path, chunksize=100000):

            counts = chunk.isna().sum()

            for column, count in counts.items():
                missing_counts[column] = (
                    missing_counts.get(column, 0) + count
                )

        print("\nFile:", file)

        found = False

        for column, count in missing_counts.items():
            if count > 0:
                print(column, ":", count)
                found = True

        if not found:
            print("No missing values found.")

print("\nMISSING VALUE ANALYSIS COMPLETED!")