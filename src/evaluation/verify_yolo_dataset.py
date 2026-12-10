from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(
    r"F:\Projects\Data_science\computer-vision\road-damage-vision-system"
)

DATASET_DIR = (
    PROJECT_ROOT / "data" / "processed" / "rdd2022_yolo"
)

SPLITS = ["train", "val", "test"]

CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}


def verify_split(split):

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {img.stem for img in images}
    label_stems = {label.stem for label in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    class_counts = Counter()

    invalid_lines = 0
    empty_labels = 0
    invalid_coordinates = 0
    invalid_examples = []

    for label_path in labels:

        with open(label_path, "r") as file:
            lines = file.readlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:

            parts = line.strip().split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])

                coordinates = [
                    float(value) for value in parts[1:]
                ]

            except ValueError:
                invalid_lines += 1
                continue

            if class_id not in CLASS_NAMES:
                invalid_lines += 1
                continue

            if not all(
                0 <= value <= 1 for value in coordinates
            ):
                invalid_coordinates += 1
                continue

            x_center, y_center, width, height = coordinates

            if width <= 0 or height <= 0:
                invalid_coordinates += 1
                continue

            left = x_center - width / 2
            right = x_center + width / 2
            top = y_center - height / 2
            bottom = y_center + height / 2

            EPSILON = 1e-6

            if (
                left < -EPSILON
                or right > 1 + EPSILON
                or top < -EPSILON
                or bottom > 1 + EPSILON
            ):

                invalid_coordinates += 1

                if len(invalid_examples) < 10:

                    invalid_examples.append({
                        "file": label_path.name,
                        "line": line.strip(),
                        "left": left,
                        "right": right,
                        "top": top,
                        "bottom": bottom
                    })

                continue

            class_counts[class_id] += 1

    print(f"\n{split.upper()} REPORT")
    print("=" * 40)

    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))
    print("Empty labels:", empty_labels)
    print("Invalid lines:", invalid_lines)
    print("Invalid coordinates:", invalid_coordinates)

    print("\nInvalid coordinate examples:")

    for example in invalid_examples:
        print(example)

    print("\nClass counts:")

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_name}: "
            f"{class_counts[class_id]}"
        )

    return {
        "images": len(images),
        "labels": len(labels),
        "missing_labels": len(missing_labels),
        "missing_images": len(missing_images),
        "empty_labels": empty_labels,
        "invalid_lines": invalid_lines,
        "invalid_coordinates": invalid_coordinates,
        "class_counts": class_counts
    }


if __name__ == "__main__":

    overall_class_counts = Counter()

    for split in SPLITS:

        results = verify_split(split)

        overall_class_counts.update(
            results["class_counts"]
        )

    print("\nOVERALL CLASS DISTRIBUTION")
    print("=" * 40)

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_name}: "
            f"{overall_class_counts[class_id]}"
        )

    print(
        "\nTotal bounding boxes:",
        sum(overall_class_counts.values())
    )