import os
import pandas as pd

file_path = os.path.join("dataset", "combined_dataset.csv")

label_counts = {}

print("NETWORK ATTACK DETECTION")
print("COMBINED DATASET LABEL ANALYSIS")
print("=" * 50)

for chunk in pd.read_csv(
    file_path,
    usecols=["Label"],
    chunksize=100000
):
    chunk["Label"] = chunk["Label"].astype(str).str.strip()

    counts = chunk["Label"].value_counts()

    for label, count in counts.items():
        label_counts[label] = label_counts.get(label, 0) + count

print("\nATTACK CATEGORY COUNTS")
print("=" * 50)

for label, count in sorted(
    label_counts.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{label}: {count:,}")

print("\nTotal records:", sum(label_counts.values()))
print("Total categories:", len(label_counts))
print("\nLABEL ANALYSIS COMPLETED!")