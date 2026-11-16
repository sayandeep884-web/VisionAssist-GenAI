
from pathlib import Path
from collections import Counter
import csv
import cv2

ROOT = Path("datasets/v122_independent_test")
IMAGE_DIR = ROOT / "images"
CSV_PATH = ROOT / "annotations" / "ground_truth.csv"

CATEGORIES = {
    "raised_object",
    "ground_hazard",
    "flat_marking",
    "shadow",
}

EXPECTED_PER_CATEGORY = 15


def main():
    if not CSV_PATH.exists():
        print("ERROR: ground_truth.csv not found.")
        return

    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"image", "label", "x1", "y1", "x2", "y2"}

        if not required.issubset(reader.fieldnames or []):
            print("ERROR: Invalid CSV header.")
            return

        rows = list(reader)

    errors = []
    counts = Counter()
    seen = set()

    for index, row in enumerate(rows, start=2):
        name = row["image"].strip()
        label = row["label"].strip()

        if name in seen:
            errors.append(f"Row {index}: duplicate image {name}")
        seen.add(name)

        if label not in CATEGORIES:
            errors.append(f"Row {index}: invalid category {label}")
        else:
            counts[label] += 1

        path = IMAGE_DIR / name

        image = cv2.imread(str(path))

        if image is None:
            errors.append(f"Row {index}: image missing/unreadable")
            continue

        height, width = image.shape[:2]

        try:
            x1, y1, x2, y2 = [
                int(row[key])
                for key in ("x1", "y1", "x2", "y2")
            ]
        except (ValueError, TypeError):
            errors.append(f"Row {index}: invalid coordinates")
            continue

        if not (0 <= x1 < x2 <= width and
                0 <= y1 < y2 <= height):
            errors.append(
                f"Row {index}: bounding box outside image"
            )

    print("\nVISIONASSIST V12.2 DATASET VALIDATION")
    print("=" * 50)

    print(f"Annotated images: {len(rows)}")

    for category in sorted(CATEGORIES):
        count = counts[category]
        print(f"{category}: {count}/{EXPECTED_PER_CATEGORY}")

    image_files = {
        p.name for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower()
        in {".jpg", ".jpeg", ".png"}
    } if IMAGE_DIR.exists() else set()

    unannotated = image_files - seen
    if unannotated:
        errors.append(
            f"{len(unannotated)} images have no annotations"
        )

    if errors:
        print("\nVALIDATION ISSUES:")
        for error in errors:
            print("-", error)
    elif (
        len(rows) == 60
        and all(counts[c] == 15 for c in CATEGORIES)
    ):
        print("\nPASS: Dataset structure and boxes validated.")
    else:
        print("\nINCOMPLETE: Continue collecting images.")


if __name__ == "__main__":
    main()

