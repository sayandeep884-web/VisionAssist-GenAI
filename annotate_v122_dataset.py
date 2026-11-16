import csv
from pathlib import Path

import cv2


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path("datasets/v122_independent_test")
IMAGE_DIR = ROOT / "images"
CSV_PATH = ROOT / "annotations" / "ground_truth.csv"

CATEGORIES = {
    "1": "ground_hazard",
    "2": "raised_object",
    "3": "flat_marking",
    "4": "shadow",
}

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

WINDOW_NAME = "VisionAssist V12.2 Annotation"


# =====================================================
# LOAD EXISTING ANNOTATIONS
# =====================================================

def load_annotations():

    annotations = {}

    if not CSV_PATH.exists():
        return annotations

    with CSV_PATH.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            if row.get("image"):
                annotations[row["image"]] = row

    return annotations


# =====================================================
# SAVE ANNOTATIONS
# =====================================================

def save_annotations(annotations):

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "image", "label",
        "x1", "y1", "x2", "y2"
    ]

    temp_path = CSV_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()

        for name in sorted(annotations):
            writer.writerow(annotations[name])

    temp_path.replace(CSV_PATH)


# =====================================================
# ANNOTATE IMAGES
# =====================================================

def main():

    if not IMAGE_DIR.exists():
        print("ERROR: Image folder not found.")
        return

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        print("ERROR: No images found.")
        return

    annotations = load_annotations()

    print("\nVISIONASSIST V12.2 ANNOTATION TOOL")
    print("=" * 55)

    print("Images found:", len(images))
    print("Already annotated:", len(annotations))

    print("\nCategory keys:")
    for key, category in CATEGORIES.items():
        print(f"  {key} = {category}")

    print("\nControls:")
    print("  Draw rectangle with mouse")
    print("  ENTER or SPACE = confirm rectangle")
    print("  C = cancel rectangle")
    print("  ESC = close rectangle selector")
    print("  Q = quit annotation tool")

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    for index, image_path in enumerate(images, start=1):

        if image_path.name in annotations:
            print(
                f"[SKIP] Already annotated: "
                f"{image_path.name}"
            )
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"[ERROR] Cannot open: "
                f"{image_path.name}"
            )
            continue

        print(
            f"\nImage {index}/{len(images)}: "
            f"{image_path.name}"
        )

        print("Select category:")
        print("1 = ground_hazard")
        print("2 = raised_object")
        print("3 = flat_marking")
        print("4 = shadow")
        print("Q = quit")

        while True:
            category_key = input(
                "Enter category (1-4 or Q): "
            ).strip().lower()

            if category_key == "q":
                cv2.destroyAllWindows()
                print("Annotation stopped.")
                return

            if category_key in CATEGORIES:
                break

            print("Invalid category. Try again.")

        label = CATEGORIES[category_key]

        print(
            "Draw a bounding box around the hazard."
        )

        cv2.imshow(WINDOW_NAME, image)
        cv2.waitKey(1)

        roi = cv2.selectROI(
            WINDOW_NAME,
            image,
            showCrosshair=True,
            fromCenter=False
        )

        x, y, w, h = map(int, roi)

        if w <= 0 or h <= 0:
            print(
                "[SKIP] No valid bounding box selected."
            )
            continue

        height, width = image.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            print("[ERROR] Invalid bounding box.")
            continue

        annotations[image_path.name] = {
            "image": image_path.name,
            "label": label,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }

        save_annotations(annotations)

        print(
            f"[SAVED] {image_path.name}"
            f" | {label}"
            f" | ({x1}, {y1}, {x2}, {y2})"
        )

    cv2.destroyAllWindows()

    print("\nAnnotation session completed.")
    print(f"Total annotated: {len(annotations)}")
    print(f"CSV saved: {CSV_PATH}")


if __name__ == "__main__":
    main()
    