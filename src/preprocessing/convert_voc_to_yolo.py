
from pathlib import Path
import xml.etree.ElementTree as ET
import math

CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}


def validate_voc_box(box, image_width, image_height):
    xmin, ymin, xmax, ymax = box

    if not all(math.isfinite(value) for value in box):
        return False, "Non-finite coordinates"

    if xmin < 0 or ymin < 0:
        return False, "Negative coordinates"

    if xmax > image_width or ymax > image_height:
        return False, "Coordinates exceed image dimensions"

    if xmax <= xmin or ymax <= ymin:
        return False, "Invalid box dimensions"

    return True, "Valid"


def parse_voc_xml(xml_path):
    xml_path = Path(xml_path)

    result = {
        "filename": None,
        "width": None,
        "height": None,
        "objects": [],
        "total_objects": 0,
        "valid_target_boxes": 0,
        "invalid_target_boxes": 0,
        "excluded_non_target": 0,
        "invalid_reasons": {},
        "is_empty": False,
        "error": None
    }

    try:
        root = ET.parse(xml_path).getroot()

        result["filename"] = root.findtext("filename")

        size = root.find("size")
        if size is None:
            raise ValueError("Missing image size information")

        width = int(size.findtext("width"))
        height = int(size.findtext("height"))

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")

        result["width"] = width
        result["height"] = height

        xml_objects = root.findall("object")
        result["total_objects"] = len(xml_objects)
        result["is_empty"] = len(xml_objects) == 0

        for obj in xml_objects:
            class_name = obj.findtext("name")

            if class_name is None:
                result["excluded_non_target"] += 1
                continue

            class_name = class_name.strip()

            # Ignore classes outside our four-class scope.
            if class_name not in CLASS_MAP:
                result["excluded_non_target"] += 1
                continue

            box = obj.find("bndbox")

            try:
                if box is None:
                    raise ValueError("Missing bounding box")

                coordinates = (
                    float(box.findtext("xmin")),
                    float(box.findtext("ymin")),
                    float(box.findtext("xmax")),
                    float(box.findtext("ymax"))
                )

                is_valid, reason = validate_voc_box(
                    coordinates, width, height
                )

                if not is_valid:
                    raise ValueError(reason)

                result["objects"].append({
                    "class_name": class_name,
                    "class_id": CLASS_MAP[class_name],
                    "bbox": coordinates
                })

                result["valid_target_boxes"] += 1

            except (TypeError, ValueError) as error:
                result["invalid_target_boxes"] += 1

                reason = str(error)
                result["invalid_reasons"][reason] = (
                    result["invalid_reasons"].get(reason, 0) + 1
                )

    except (ET.ParseError, ValueError, TypeError, AttributeError) as error:
        result["error"] = str(error)

    return result


def voc_to_yolo_box(box, image_width, image_height):
    xmin, ymin, xmax, ymax = box

    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2

    box_width = xmax - xmin
    box_height = ymax - ymin

    x_center /= image_width
    y_center /= image_height
    box_width /= image_width
    box_height /= image_height

    return x_center, y_center, box_width, box_height


if __name__ == "__main__":
    print("VOC to YOLO conversion module")
    print("Target classes:", CLASS_MAP)
