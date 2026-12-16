import os
import pandas as pd

cleaned_path = os.path.join("dataset", "cleaned")
output_path = os.path.join("dataset", "combined_dataset.csv")

print("NETWORK ATTACK DETECTION")
print("COMBINING CLEANED DATASETS")
print("=" * 50)

files = sorted(
    file for file in os.listdir(cleaned_path)
    if file.lower().endswith(".csv")
)

if len(files) != 8:
    raise ValueError(f"Expected 8 CSV files, but found {len(files)}")

print("Number of files found:", len(files))

# Check that all files have the same columns
first_file = os.path.join(cleaned_path, files[0])
expected_columns = pd.read_csv(first_file, nrows=0).columns.tolist()

for file in files:
    file_path = os.path.join(cleaned_path, file)
    columns = pd.read_csv(file_path, nrows=0).columns.tolist()

    if columns != expected_columns:
        raise ValueError(f"Column mismatch: {file}")

# Combine using chunks to save memory
first_chunk = True
total_rows = 0

for file in files:
    file_path = os.path.join(cleaned_path, file)
    print("\nCombining:", file)

    for chunk in pd.read_csv(file_path, chunksize=100000):
        chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        total_rows += len(chunk)
        first_chunk = False

print("\n" + "=" * 50)
print("DATASET COMBINATION COMPLETED!")
print("Total records combined:", total_rows)
print("Saved at:", output_path)