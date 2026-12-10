
from pathlib import Path
import pandas as pd

MANIFEST_PATH = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system\data\processed\target_only_manifest.csv"
)

df = pd.read_csv(MANIFEST_PATH)

print("\nMANIFEST VALIDATION")
print("=" * 50)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate image paths:")
print(df["image_path"].duplicated().sum())

print("\nDuplicate filenames:")
print(df["filename"].duplicated().sum())

print("\nCountry distribution:")
print(df["country"].value_counts())

class_columns = [
    "D00_count",
    "D10_count",
    "D20_count",
    "D40_count"
]

print("\nClass totals:")
print(df[class_columns].sum())

print("\nTotal boxes:")
print(df["total_boxes"].sum())

print("\nImage dimension distribution:")
print(
    df.groupby(["width", "height"])
    .size()
    .sort_values(ascending=False)
)

print("\nManifest validation completed!")
