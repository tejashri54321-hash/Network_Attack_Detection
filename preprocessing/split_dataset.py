import os
import pandas as pd
from sklearn.model_selection import train_test_split

input_path = os.path.join("dataset", "sampled_dataset.csv")
output_folder = "dataset"

print("NETWORK ATTACK DETECTION")
print("TRAIN TEST SPLITTING")
print("=" * 50)

data = pd.read_csv(input_path)

train_data, test_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["BinaryLabel"]
)

train_path = os.path.join(output_folder, "train_dataset.csv")
test_path = os.path.join(output_folder, "test_dataset.csv")

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)

print("\nTraining records:", len(train_data))
print("Testing records:", len(test_data))

print("\nTraining label distribution:")
print(train_data["BinaryLabel"].value_counts())

print("\nTesting label distribution:")
print(test_data["BinaryLabel"].value_counts())

print("\nTraining and testing datasets saved!")