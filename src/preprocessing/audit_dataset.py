
from pathlib import Path
from collections import Counter
from PIL import Image
import xml.etree.ElementTree as ET

from convert_voc_to_yolo import parse_voc_xml


DATASET_ROOT = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system\data\raw\RDD2022"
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

stats = Counter()
class_counts = Counter()
invalid_reasons = Counter()
country_stats = {}

for country in COUNTRIES:

    annotation_dir = (
        DATASET_ROOT
        / country
        / "train"
        / "annotations"
        / "xmls"
    )

    if not annotation_dir.exists():
        print(f"WARNING: Annotation directory missing: {country}")
        continue

    country_stats[country] = Counter()

    xml_files = list(annotation_dir.glob("*.xml"))

    print(f"\nAuditing {country}: {len(xml_files)} XML files")

    for xml_path in xml_files:

        stats["total_xml"] += 1
        country_stats[country]["total_xml"] += 1

        # Check whether the XML is structurally readable.
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            stats["malformed_xml"] += 1
            country_stats[country]["malformed_xml"] += 1
            continue

        result = parse_voc_xml(xml_path)

        if result["error"] is not None:
            stats["xml_errors"] += 1
            country_stats[country]["xml_errors"] += 1
            continue

        if result["is_empty"]:
            stats["empty_xml"] += 1
            country_stats[country]["empty_xml"] += 1

        stats["valid_target_boxes"] += result["valid_target_boxes"]
        stats["invalid_target_boxes"] += result["invalid_target_boxes"]
        stats["excluded_non_target"] += result["excluded_non_target"]

        country_stats[country]["valid_target_boxes"] += (
            result["valid_target_boxes"]
        )
        country_stats[country]["invalid_target_boxes"] += (
            result["invalid_target_boxes"]
        )
        country_stats[country]["excluded_non_target"] += (
            result["excluded_non_target"]
        )

        for reason, count in result["invalid_reasons"].items():
            invalid_reasons[reason] += count

        for obj in result["objects"]:
            class_counts[obj["class_name"]] += 1

        # Resolve the corresponding image.
        filename = result["filename"] or f"{xml_path.stem}.jpg"

        image_path = (
            xml_path.parents[2]
            / "images"
            / filename
        )

        if not image_path.exists():
            stats["missing_images"] += 1
            country_stats[country]["missing_images"] += 1
            continue

        # Compare actual image dimensions with XML dimensions.
        try:
            with Image.open(image_path) as image:
                actual_width, actual_height = image.size

            if (
                actual_width != result["width"]
                or actual_height != result["height"]
            ):
                stats["dimension_mismatches"] += 1
                country_stats[country]["dimension_mismatches"] += 1

        except Exception:
            stats["unreadable_images"] += 1
            country_stats[country]["unreadable_images"] += 1


print("\n" + "=" * 55)
print("RDD2022 DATASET AUDIT REPORT")
print("=" * 55)

for key, value in stats.items():
    print(f"{key}: {value}")

print("\nCLASS DISTRIBUTION")
print("-" * 55)

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name}: {count}")

print("\nINVALID BOX REASONS")
print("-" * 55)

if invalid_reasons:
    for reason, count in invalid_reasons.items():
        print(f"{reason}: {count}")
else:
    print("No invalid target bounding boxes found.")

print("\nCOUNTRY-WISE AUDIT")
print("-" * 55)

for country, country_data in country_stats.items():
    print(f"\n{country}")

    for key, value in country_data.items():
        print(f"  {key}: {value}")

print("\nDataset audit completed!")

