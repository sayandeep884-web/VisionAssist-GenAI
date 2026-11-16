import csv
import cv2
from pathlib import Path

DATASET_DIR = Path("datasets/navigation_relevance")
IMAGE_DIR = DATASET_DIR / "images"
LABEL_FILE = DATASET_DIR / "labels_instances.csv"
OUTPUT_DIR = DATASET_DIR / "visualizations"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with LABEL_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        annotations = list(csv.DictReader(file))

    images = {}

    for row in annotations:
        images.setdefault(row["image"], []).append(row)

    for image_name, objects in images.items():

        image_path = IMAGE_DIR / image_name
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Cannot load: {image_name}")
            continue

        for obj in objects:

            x1 = int(float(obj["x1"]))
            y1 = int(float(obj["y1"]))
            x2 = int(float(obj["x2"]))
            y2 = int(float(obj["y2"]))

            label = (
                f"{obj['object']} "
                f"#{obj['instance_id']}"
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (max(0, x1), max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        output_path = OUTPUT_DIR / image_name

        cv2.imwrite(str(output_path), image)

        print(
            f"Saved: {output_path} "
            f"| Instances: {len(objects)}"
        )

    print("\nV4 instance visualization complete.")


if __name__ == "__main__":
    main()

