import os
import numpy as np
import pandas as pd

cleaned_path = os.path.join("dataset", "cleaned")

print("NETWORK ATTACK DETECTION")
print("VERIFYING CLEANED DATA")
print("=" * 50)

for file in os.listdir(cleaned_path):

    if file.endswith(".csv"):

        file_path = os.path.join(cleaned_path, file)

        total_rows = 0
        missing_values = 0
        infinite_values = 0

        for chunk in pd.read_csv(file_path, chunksize=100000):

            total_rows += len(chunk)
            missing_values += chunk.isna().sum().sum()

            numeric_data = chunk.select_dtypes(include="number")
            infinite_values += np.isinf(numeric_data).sum().sum()

        print("\nFile:", file)
        print("Records:", total_rows)
        print("Missing values:", missing_values)
        print("Infinite values:", infinite_values)

print("\nVERIFICATION COMPLETED!")