from pathlib import Path

from computer_vision.detector import detect_objects
from genai.physical_obstruction_analyzer import (
    analyze_physical_obstruction
)


IMAGE_DIR = Path("datasets/navigation_test_v5/images")

TEST_CASES = [
    ("outdoor_23.jpg", "skateboard"),
    ("outdoor_23.jpg", "person"),
    ("outdoor_02.jpg", "airplane"),
]


def main():
    for image_name, target_class in TEST_CASES:

        image_path = IMAGE_DIR / image_name

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )

        matches = [
            detection
            for detection in detections
            if detection["object"] == target_class
        ]

        if not matches:
            print(
                f"\nNo {target_class} detected "
                f"in {image_name}"
            )
            continue

        detection = matches[0]

        result = analyze_physical_obstruction(
            image_path,
            detection["box"]
        )

        print("\n" + "=" * 60)
        print("Image:", image_name)
        print("YOLO class:", target_class)
        print("Status:", result["status"])
        print("Physical type:", result["physical_type"])
        print("Description:", result["description"])
        print("Latency:", result["latency"], "seconds")


if __name__ == "__main__":
    main()