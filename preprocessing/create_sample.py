import os
import pandas as pd
from sklearn.model_selection import train_test_split

input_path = os.path.join("dataset", "binary_dataset.csv")
output_path = os.path.join("dataset", "sampled_dataset.csv")

print("NETWORK ATTACK DETECTION")
print("CREATING 10% SAMPLE")
print("=" * 50)

# Read the binary dataset
data = pd.read_csv(input_path)

print("Original records:", len(data))

# Create a 10% stratified sample
sample_data, _ = train_test_split(
    data,
    train_size=0.10,
    random_state=42,
    stratify=data["BinaryLabel"]
)

# Save the sample
sample_data.to_csv(output_path, index=False)

print("\nSample records:", len(sample_data))
print("\nSample label distribution:")
print(sample_data["BinaryLabel"].value_counts())

print("\nSaved at:", output_path)
print("SAMPLING COMPLETED!")