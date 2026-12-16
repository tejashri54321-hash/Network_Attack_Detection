import os
import pandas as pd

dataset_path = os.path.join("dataset", "MachineLearningCVE")

print("NETWORK ATTACK DETECTION")
print("Inspecting Attack Categories")
print("-" * 50)

for file in os.listdir(dataset_path):
    if file.endswith(".csv"):
        file_path = os.path.join(dataset_path, file)

        # Read column headings
        headers = pd.read_csv(file_path, nrows=0).columns

        # Find the Label column, ignoring extra spaces
        label_column = next(
            (col for col in headers if col.strip().lower() == "label"),
            None
        )

        if label_column is None:
            print("\nLabel column not found in:", file)
            continue

        # Read and clean labels
        data = pd.read_csv(file_path, usecols=[label_column])
        data[label_column] = data[label_column].astype(str).str.strip()

        print("\nFile:", file)
        print(data[label_column].value_counts())