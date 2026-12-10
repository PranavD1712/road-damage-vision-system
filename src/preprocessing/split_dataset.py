
from pathlib import Path
import pandas as pd

SEED = 42

PROJECT_ROOT = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "target_only_manifest.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

df = pd.read_csv(MANIFEST_PATH)

df["split"] = ""

split_counts = {}

for country in df["country"].unique():

    # Keep original DataFrame indices!
    group = df[df["country"] == country].sample(
        frac=1,
        random_state=SEED
    )

    total = len(group)

    train_count = round(total * 0.70)
    val_count = round(total * 0.15)
    test_count = total - train_count - val_count

    # These are the original DataFrame indices.
    indices = group.index

    train_indices = indices[:train_count]
    val_indices = indices[train_count:train_count + val_count]
    test_indices = indices[train_count + val_count:]

    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "val"
    df.loc[test_indices, "split"] = "test"

    split_counts[country] = {
        "total": total,
        "train": train_count,
        "val": val_count,
        "test": test_count
    }


# Shuffle final rows without changing their assignments.
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

# Safety checks
assert len(df) == 19220
assert df["split"].notna().all()
assert (df["split"] != "").all()

assert set(df["split"].unique()) == {
    "train", "val", "test"
}

assert not df["image_path"].duplicated().any()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)


print("\nCOUNTRY-WISE SPLIT REPORT")
print("=" * 55)

for country, counts in split_counts.items():

    print(f"\n{country}")

    for key, value in counts.items():
        print(f"{key}: {value}")


print("\nOVERALL SPLIT DISTRIBUTION")
print("=" * 55)

print(df["split"].value_counts())


print("\nCOUNTRY DISTRIBUTION BY SPLIT")
print("=" * 55)

print(pd.crosstab(df["split"], df["country"]))


print("\nCLASS DISTRIBUTION BY SPLIT")
print("=" * 55)

class_columns = [
    "D00_count",
    "D10_count",
    "D20_count",
    "D40_count"
]

print(df.groupby("split")[class_columns].sum())


print("\nVALIDATION")
print("=" * 55)

print("Missing split assignments:", (df["split"] == "").sum())
print("Duplicate image paths:", df["image_path"].duplicated().sum())
print("Total images:", len(df))

print("\nSplit manifest saved:")
print(OUTPUT_PATH)
