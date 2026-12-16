import os
import pandas as pd

dataset_path = os.path.join("dataset","MachineLearningCVE")
print("Current location:",os.getcwd())
print("Files found:",os.listdir(dataset_path))

print("NETWORK ATTACK DETECTION")
print("Checking CICIDS2017 Dataset")
print("-" * 50)

for file in os.listdir(dataset_path):
    if file.endswith(".csv"):
        file_path = os.path.join(dataset_path, file)
        data = pd.read_csv(file_path, nrows=5)

        print("\nFile:", file)
        print("Number of columns:", len(data.columns))
        print("Columns:", list(data.columns))