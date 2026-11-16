import csv
from pathlib import Path

import cv2


IMAGE_DIR = Path("datasets/navigation_validation/images")
ANNOTATION_FILE = Path(
    "datasets/navigation_validation/annotations/labels_instances.csv"
)
OUTPUT_DIR = Path(
    "datasets/navigation_validation/visualizations"
)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with ANNOTATION_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        annotations = list(csv.DictReader(file))

    grouped = {}

    for row in annotations:
        grouped.setdefault(row["image"], []).append(row)

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        for row in grouped.get(image_path.name, []):

            x1 = int(float(row["x1"]))
            y1 = int(float(row["y1"]))
            x2 = int(float(row["x2"]))
            y2 = int(float(row["y2"]))

            label = (
                f'{row["object"]} #{row["instance_id"]}'
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            text_y = max(y1 - 8, 18)

            cv2.putText(
                image,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        output_path = OUTPUT_DIR / image_path.name

        cv2.imwrite(str(output_path), image)

        print(f"Saved: {output_path.name}")

    print("\nVisualization complete.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
