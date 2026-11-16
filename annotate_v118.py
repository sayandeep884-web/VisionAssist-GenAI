import csv
from pathlib import Path

import cv2


IMAGE_DIR = Path("datasets/v118_validation/images")

ANNOTATION_CSV = Path(
    "datasets/v118_validation/annotations/ground_truth.csv"
)

CATEGORIES = {
    "1": "raised_object",
    "2": "ground_hazard",
    "3": "flat_marking",
    "4": "shadow",
}

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png"
}


def load_existing_annotations():
    annotations = {}

    if ANNOTATION_CSV.exists():
        with ANNOTATION_CSV.open(
            "r", newline="", encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                annotations[row["image"]] = row

    return annotations


def save_annotations(annotations):

    ANNOTATION_CSV.parent.mkdir(
        parents=True, exist_ok=True
    )

    with ANNOTATION_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image", "label", "x1", "y1", "x2", "y2"
        ])

        for filename in sorted(annotations):
            row = annotations[filename]

            writer.writerow([
                row["image"],
                row["label"],
                row["x1"],
                row["y1"],
                row["x2"],
                row["y2"],
            ])


def main():

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        print("No images found.")
        print(f"Add images to: {IMAGE_DIR}")
        return

    annotations = load_existing_annotations()

    print("\nVISIONASSIST V11.8 ANNOTATION TOOL")
    print("=" * 50)

    print("Categories:")
    for key, name in CATEGORIES.items():
        print(f"  {key}: {name}")

    print("\nDraw a rectangle and press ENTER.")
    print("Press C to cancel the current rectangle.")
    print("Press ESC to exit the tool.")

    for index, image_path in enumerate(images, start=1):

        if image_path.name in annotations:
            print(f"Skipping annotated: {image_path.name}")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Cannot read: {image_path.name}")
            continue

        print(
            f"\nImage {index}/{len(images)}: "
            f"{image_path.name}"
        )

        print("Select category (1-4), or Q to quit:")

        category_key = input("> ").strip().lower()

        if category_key == "q":
            break

        if category_key not in CATEGORIES:
            print("Invalid category. Skipping image.")
            continue

        category = CATEGORIES[category_key]

        box = cv2.selectROI(
            "Draw Ground Truth Box",
            image,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyAllWindows()

        x, y, width, height = map(int, box)

        if width <= 0 or height <= 0:
            print("No valid box selected.")
            continue

        annotations[image_path.name] = {
            "image": image_path.name,
            "label": category,
            "x1": x,
            "y1": y,
            "x2": x + width,
            "y2": y + height,
        }

        save_annotations(annotations)

        print(
            f"Saved: {image_path.name} | "
            f"{category} | "
            f"({x}, {y}, {x + width}, {y + height})"
        )

    print("\nAnnotation session finished.")
    print(f"Total annotated: {len(annotations)}")
    print(f"CSV: {ANNOTATION_CSV}")


if __name__ == "__main__":
    main()

