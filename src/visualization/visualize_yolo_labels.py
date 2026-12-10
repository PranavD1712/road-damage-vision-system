
from pathlib import Path
import cv2
import random
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "rdd2022_yolo"

IMAGE_DIR = DATASET_DIR / "images" / "train"
LABEL_DIR = DATASET_DIR / "labels" / "train"

CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}

TILE_WIDTH = 420
TILE_HEIGHT = 300
HEADER_HEIGHT = 30


def visualize_samples(num_samples=6):

    image_paths = [
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    selected_images = random.sample(
        image_paths,
        min(num_samples, len(image_paths))
    )

    tiles = []

    for image_path in selected_images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None or not label_path.exists():
            print(f"Skipping: {image_path.name}")
            continue

        height, width = image.shape[:2]

        with open(label_path, "r") as file:

            for line in file:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id = int(values[0])

                x_center = float(values[1]) * width
                y_center = float(values[2]) * height
                box_width = float(values[3]) * width
                box_height = float(values[4]) * height

                x1 = int(x_center - box_width / 2)
                y1 = int(y_center - box_height / 2)
                x2 = int(x_center + box_width / 2)
                y2 = int(y_center + box_height / 2)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                class_name = CLASS_NAMES[class_id]

                cv2.putText(
                    image,
                    class_name,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        # Resize while preserving aspect ratio
        scale = min(
            TILE_WIDTH / width,
            (TILE_HEIGHT - HEADER_HEIGHT) / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(
            image,
            (new_width, new_height)
        )

        # Create a blank tile
        tile = np.zeros(
            (TILE_HEIGHT, TILE_WIDTH, 3),
            dtype=np.uint8
        )

        x_offset = (TILE_WIDTH - new_width) // 2
        y_offset = HEADER_HEIGHT + (
            TILE_HEIGHT - HEADER_HEIGHT - new_height
        ) // 2

        tile[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = resized

        cv2.putText(
            tile,
            image_path.name,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        tiles.append(tile)

    if not tiles:
        print("No images could be visualized.")
        return

    # Arrange images into a 2 x 3 contact sheet
    while len(tiles) < 6:
        tiles.append(
            np.zeros(
                (TILE_HEIGHT, TILE_WIDTH, 3),
                dtype=np.uint8
            )
        )

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:6])

    contact_sheet = np.vstack([row1, row2])

    cv2.imshow("RDD2022 YOLO Annotation Inspection", contact_sheet)

    print(f"Displayed {min(num_samples, len(selected_images))} samples.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    visualize_samples(num_samples=6)
