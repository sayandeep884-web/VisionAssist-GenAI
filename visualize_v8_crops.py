
import cv2
from pathlib import Path

from computer_vision.detector import detect_objects


IMAGE_DIR = Path("datasets/navigation_test_v5/images")
OUTPUT_DIR = Path("runs/v8_development/crops")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_CASES = [
    ("outdoor_23.jpg", "skateboard"),
    ("outdoor_23.jpg", "person"),
    ("outdoor_02.jpg", "airplane"),
]


def main():
    for image_name, target_class in TEST_CASES:

        image_path = IMAGE_DIR / image_name
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        height, width = image.shape[:2]

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )

        matches = [
            d for d in detections
            if d["object"] == target_class
        ]

        if not matches:
            print("Detection not found:", image_name, target_class)
            continue

        detection = matches[0]

        x1, y1, x2, y2 = map(
            float, detection["box"]
        )

        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = max(20, int(box_width * 0.30))
        pad_y = max(20, int(box_height * 0.30))

        left = max(0, int(x1) - pad_x)
        top = max(0, int(y1) - pad_y)
        right = min(width, int(x2) + pad_x)
        bottom = min(height, int(y2) + pad_y)

        crop = image[top:bottom, left:right]

        if crop.size == 0:
            raise ValueError("Empty crop")

        output_path = (
            OUTPUT_DIR
            / f"{Path(image_name).stem}_{target_class}.jpg"
        )

        cv2.imwrite(str(output_path), crop)

        print("Saved:", output_path)
        print("Crop dimensions:", crop.shape[1], "x", crop.shape[0])


if __name__ == "__main__":
    main()
