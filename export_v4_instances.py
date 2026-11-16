import csv
from pathlib import Path

from computer_vision.detector import detect_objects


IMAGE_DIR = Path("datasets/navigation_relevance/images")
OUTPUT_FILE = Path("datasets/navigation_relevance/instances.csv")

CONFIDENCE = 0.50


def main():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    results = []

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    for image_path in images:

        detections = detect_objects(
            str(image_path),
            confidence=CONFIDENCE
        )

        # Give each class its own instance numbering.
        class_counts = {}

        for detection in detections:

            object_name = detection["object"]

            class_counts[object_name] = (
                class_counts.get(object_name, 0) + 1
            )

            instance_id = class_counts[object_name]

            x1, y1, x2, y2 = detection["box"]

            results.append({
                "image": image_path.name,
                "object": object_name,
                "instance_id": instance_id,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "confidence": round(
                    detection["confidence"], 4
                )
            })

        print(
            f"{image_path.name}: "
            f"{len(detections)} detections"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "object",
                "instance_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 50)
    print("V4 INSTANCE EXPORT COMPLETE")
    print("=" * 50)
    print(f"Images processed: {len(images)}")
    print(f"Total detections: {len(results)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()