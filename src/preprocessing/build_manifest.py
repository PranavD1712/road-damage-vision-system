
from pathlib import Path
from collections import Counter
import csv
import xml.etree.ElementTree as ET

from convert_voc_to_yolo import parse_voc_xml


DATASET_ROOT = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system\data\raw\RDD2022"
)

OUTPUT_PATH = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system\data\processed\target_only_manifest.csv"
)

COUNTRIES = [
    "India",
    "Japan",
    "Czech",
    "Norway",
    "United_States",
    "China_MotorBike",
    "China_Drone"
]

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}

CLASS_COLUMNS = ["D00", "D10", "D20", "D40"]

manifest = []
stats = Counter()


for country in COUNTRIES:

    xml_dir = (
        DATASET_ROOT
        / country
        / "train"
        / "annotations"
        / "xmls"
    )

    print(f"Processing {country}...")

    for xml_path in xml_dir.glob("*.xml"):

        root = ET.parse(xml_path).getroot()

        classes = {
            obj.findtext("name", "").strip()
            for obj in root.findall("object")
        }

        # Skip empty XML files.
        if not classes:
            stats["empty_skipped"] += 1
            continue

        # Keep only images that contain target classes
        # and no non-target classes.
        if not classes.issubset(TARGET_CLASSES):
            stats["mixed_or_non_target_skipped"] += 1
            continue

        result = parse_voc_xml(xml_path)

        if result["error"] is not None:
            stats["xml_errors_skipped"] += 1
            continue

        # Reject images with invalid target boxes
        # for this clean baseline.
        if result["invalid_target_boxes"] > 0:
            stats["invalid_images_skipped"] += 1
            continue

        filename = result["filename"]

        if not filename:
            stats["missing_filename_skipped"] += 1
            continue

        image_path = (
            xml_path.parents[2]
            / "images"
            / filename
        )

        if not image_path.exists():
            stats["missing_images_skipped"] += 1
            continue

        # Verify image dimensions.
        from PIL import Image

        try:
            with Image.open(image_path) as image:
                actual_width, actual_height = image.size

        except Exception:
            stats["unreadable_images_skipped"] += 1
            continue

        if (
            actual_width != result["width"]
            or actual_height != result["height"]
        ):
            stats["dimension_mismatch_skipped"] += 1
            continue

        # Count target classes in this image.
        class_counts = Counter(
            obj["class_name"]
            for obj in result["objects"]
        )

        if not result["objects"]:
            stats["no_valid_target_boxes_skipped"] += 1
            continue

        row = {
            "country": country,
            "filename": filename,
            "image_path": str(image_path.resolve()),
            "xml_path": str(xml_path.resolve()),
            "width": result["width"],
            "height": result["height"],
            "D00_count": class_counts["D00"],
            "D10_count": class_counts["D10"],
            "D20_count": class_counts["D20"],
            "D40_count": class_counts["D40"],
            "total_boxes": sum(class_counts.values())
        }

        manifest.append(row)
        stats["included_images"] += 1

        for class_name in CLASS_COLUMNS:
            stats[f"{class_name}_boxes"] += class_counts[class_name]


OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "country",
    "filename",
    "image_path",
    "xml_path",
    "width",
    "height",
    "D00_count",
    "D10_count",
    "D20_count",
    "D40_count",
    "total_boxes"
]

with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(manifest)


print("\n" + "=" * 50)
print("MANIFEST BUILD REPORT")
print("=" * 50)

for key, value in stats.items():
    print(f"{key}: {value}")

print(f"\nManifest saved to:\n{OUTPUT_PATH}")
