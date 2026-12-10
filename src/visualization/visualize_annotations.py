
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "RDD2022"

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}


def get_image_path(xml_file):
    root = ET.parse(xml_file).getroot()

    filename = root.findtext("filename")

    if filename:
        image_path = xml_file.parents[2] / "images" / filename
        if image_path.exists():
            return image_path

    # Fallback: use XML filename with a common image extension
    image_dir = xml_file.parents[2] / "images"

    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = image_dir / f"{xml_file.stem}{extension}"
        if candidate.exists():
            return candidate

    return None


def visualize_sample(xml_file, title):

    root = ET.parse(xml_file).getroot()
    image_path = get_image_path(xml_file)

    if image_path is None:
        print(f"Image not found for {xml_file}")
        return

    image = Image.open(image_path).convert("RGB")

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image)

    for obj in root.findall("object"):

        class_name = obj.findtext("name", default="Unknown")

        # Display all original labels, including excluded ones
        box = obj.find("bndbox")

        if box is None:
            continue

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        rectangle = patches.Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=2,
            edgecolor="lime" if class_name in TARGET_CLASSES else "red",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        ax.text(
            xmin,
            max(0, ymin - 5),
            class_name,
            color="white",
            fontsize=10,
            bbox=dict(facecolor="black", alpha=0.7)
        )

    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def main():

    target_samples = []
    empty_samples = []
    non_target_samples = []

    for country_dir in DATASET_ROOT.iterdir():

        annotation_dir = (
            country_dir / "train" / "annotations" / "xmls"
        )

        if not annotation_dir.exists():
            continue

        for xml_file in annotation_dir.glob("*.xml"):

            root = ET.parse(xml_file).getroot()
            objects = root.findall("object")

            classes = {
                obj.findtext("name", default="").strip()
                for obj in objects
            }

            if not objects:
                empty_samples.append(xml_file)

            elif classes.intersection(TARGET_CLASSES):
                target_samples.append(xml_file)

            else:
                non_target_samples.append(xml_file)

    samples = [
        (target_samples, "Target damage example"),
        (empty_samples, "Empty annotation example"),
        (non_target_samples, "Non-target-only example")
    ]

    for collection, title in samples:

        if collection:
            selected = random.choice(collection)
            visualize_sample(selected, title)
        else:
            print(f"No sample found for: {title}")


if __name__ == "__main__":
    main()
