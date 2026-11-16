import csv
import shutil
from pathlib import Path
from datetime import datetime

import cv2

BASE = Path("datasets/v122_balanced_candidate")
IMAGES = BASE / "images"
CSV_PATH = BASE / "annotations" / "ground_truth.csv"

# Only these annotations will be reviewed.
TARGETS = [
    "v122_016.jpg",
    "replacement_shadow_01.jpeg",
    "v122_075.jpg",
]

def load_annotations():
    with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    required = {"image", "label", "x1", "y1", "x2", "y2"}
    if not required.issubset(fields):
        raise ValueError("Unexpected ground_truth.csv format")

    return fields, rows


def save_annotations(fields, rows):
    temporary = CSV_PATH.with_suffix(".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(CSV_PATH)


def main():
    fields, rows = load_annotations()

    # Check everything before editing.
    for name in TARGETS:
        matches = [r for r in rows if r["image"] == name]

        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one annotation for {name}"
            )

        if not (IMAGES / name).is_file():
            raise FileNotFoundError(IMAGES / name)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = CSV_PATH.parent / f"ground_truth_before_roi_{timestamp}.csv"

    shutil.copy2(CSV_PATH, backup)
    print("Backup:", backup)

    for index, name in enumerate(TARGETS, 1):
        row = next(r for r in rows if r["image"] == name)

        image = cv2.imread(str(IMAGES / name))
        if image is None:
            print("Could not open:", name)
            continue

        height, width = image.shape[:2]

        # Show the original annotation.
        preview = image.copy()

        x1 = int(float(row["x1"]))
        y1 = int(float(row["y1"]))
        x2 = int(float(row["x2"]))
        y2 = int(float(row["y2"]))

        cv2.rectangle(
            preview, (x1, y1), (x2, y2), (0, 255, 255), 3
        )

        print(f"\n[{index}/{len(TARGETS)}] {name}")
        print("Category:", row["label"])
        print("Existing box:", (x1, y1, x2, y2))

        cv2.imshow("Existing annotation - press any key", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Resize only for display, not for saved coordinates.
        scale = min(1.0, 1100 / width, 750 / height)
        display = cv2.resize(
            image,
            (round(width * scale), round(height * scale))
        )

        while True:
            roi = cv2.selectROI(
                f"Redraw ROI: {name}",
                display,
                showCrosshair=True,
                fromCenter=False
            )

            cv2.destroyAllWindows()

            rx, ry, rw, rh = roi

            if rw == 0 or rh == 0:
                print("Selection cancelled; keeping original.")
                break

            new_box = (
                max(0, round(rx / scale)),
                max(0, round(ry / scale)),
                min(width, round((rx + rw) / scale)),
                min(height, round((ry + rh) / scale))
            )

            print("New box:", new_box)

            answer = input(
                "S = save, R = redraw, K = keep original, Q = quit: "
            ).strip().lower()

            if answer == "r":
                continue

            if answer == "q":
                print("Stopping correction.")
                return

            if answer == "s":
                row["x1"], row["y1"], row["x2"], row["y2"] = map(
                    str, new_box
                )
                save_annotations(fields, rows)
                print("SAVED:", name)
            else:
                print("Original annotation preserved.")

            break

    print("\nROI correction session completed.")


if __name__ == "__main__":
    main()