from pathlib import Path
import pandas as pd
import shutil
import xml.etree.ElementTree as ET

# Project directory
PROJECT_ROOT = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system"
)

# Input manifest
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

# Output YOLO dataset directory
OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "rdd2022_yolo"
)

# Class mapping
CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

# Dataset splits
SPLITS = ["train", "val", "test"]

def create_yolo_directories():
    """
    Create image and label directories for train, val, and test.
    """

    for split in SPLITS:

        image_dir = OUTPUT_DIR / "images" / split
        label_dir = OUTPUT_DIR / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

    print("YOLO directory structure created successfully.")


def convert_box_to_yolo(xmin, ymin, xmax, ymax, image_width, image_height):
    """
    Convert Pascal VOC bounding box coordinates
    into normalized YOLO format.
    """

    x_center = ((xmin + xmax) / 2) / image_width
    y_center = ((ymin + ymax) / 2) / image_height

    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height

    return x_center, y_center, width, height 

def convert_xml_to_yolo(xml_path, label_path):
    """
    Read Pascal VOC XML and save annotations
    in YOLO format.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")

    image_width = int(size.find("width").text)
    image_height = int(size.find("height").text)

    yolo_annotations = []

    for obj in root.findall("object"):

        class_name = obj.find("name").text

        # Ignore classes outside our four target classes
        if class_name not in CLASS_MAP:
            continue

        class_id = CLASS_MAP[class_name]

        box = obj.find("bndbox")

        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)

        # Convert VOC coordinates into YOLO format
        x_center, y_center, width, height = convert_box_to_yolo(
            xmin, ymin, xmax, ymax,
            image_width, image_height
        )

        annotation = (
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

        yolo_annotations.append(annotation)

    # Save YOLO annotations
    with open(label_path, "w") as file:
        file.write("\n".join(yolo_annotations))

    return len(yolo_annotations)

def process_dataset():

    df = pd.read_csv(MANIFEST_PATH)

    total_images = 0
    total_boxes = 0

    for _, row in df.iterrows():

        split = row["split"]

        # Source paths
        image_path = Path(row["image_path"])
        xml_path = Path(row["xml_path"])

        # Destination paths
        image_destination = OUTPUT_DIR / "images" / split / image_path.name

        label_filename = image_path.stem + ".txt"
        label_destination = OUTPUT_DIR / "labels" / split / label_filename

        # Copy original image
        shutil.copy2(image_path, image_destination)

        # Convert XML annotation into YOLO format
        box_count = convert_xml_to_yolo(
            xml_path,
            label_destination
        )

        total_images += 1
        total_boxes += box_count

        if total_images % 1000 == 0:
            print(f"Processed {total_images} images...")

    print("\nDATASET PROCESSING COMPLETED")
    print("=" * 45)
    print("Total images:", total_images)
    print("Total bounding boxes:", total_boxes)

def create_data_yaml():

    yaml_content = f"""
path: {OUTPUT_DIR.as_posix()}

train: images/train
val: images/val
test: images/test

nc: 4

names:
  0: D00
  1: D10
  2: D20
  3: D40
"""

    yaml_path = OUTPUT_DIR / "data.yaml"

    with open(yaml_path, "w") as file:
        file.write(yaml_content.strip())

    print("\ndata.yaml created successfully.")

if __name__ == "__main__":

    create_yolo_directories()

    process_dataset()

    create_data_yaml()