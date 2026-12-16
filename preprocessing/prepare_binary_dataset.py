import os
import pandas as pd

input_path = os.path.join("dataset", "combined_dataset.csv")
output_path = os.path.join("dataset", "binary_dataset.csv")

print("NETWORK ATTACK DETECTION")
print("PREPARING BINARY CLASSIFICATION DATA")
print("=" * 50)

first_chunk = True
total_rows = 0
label_counts = {}

for chunk in pd.read_csv(input_path, chunksize=100000):

    chunk.columns = chunk.columns.str.strip()

    if "Label" not in chunk.columns:
        raise ValueError("Label column not found!")

    # Preserve original labels
    original_labels = chunk["Label"].astype(str).str.strip()

    # Create binary target
    chunk["BinaryLabel"] = original_labels.apply(
        lambda label: "BENIGN" if label == "BENIGN" else "ATTACK"
    )

    counts = chunk["BinaryLabel"].value_counts()

    for label, count in counts.items():
        label_counts[label] = label_counts.get(label, 0) + count

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    total_rows += len(chunk)
    first_chunk = False

print("\nBINARY CLASSIFICATION COUNTS")

for label, count in label_counts.items():
    print(label, ":", count)

print("\nTotal records:", total_rows)
print("Saved at:", output_path)
print("\nBINARY DATASET PREPARATION COMPLETED!")