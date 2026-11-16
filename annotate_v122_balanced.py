import csv
import cv2
import os
import shutil
from pathlib import Path
from datetime import datetime

BASE = Path("datasets/v122_balanced_candidate")
IMAGE_DIR = BASE / "images"
GT_PATH = BASE / "annotations" / "ground_truth.csv"
REPORT_PATH = BASE / "selection_report.csv"

FIELDS = ["image", "label", "x1", "y1", "x2", "y2"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def atomic_write(path, fields, rows):
    temp = path.with_name(path.name + ".tmp")

    with open(temp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp, path)


def backup(path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = path.with_name(
        f"{path.stem}_backup_{stamp}{path.suffix}"
    )
    shutil.copy2(path, target)
    print("Backup:", target)


def main():
    gt_rows = read_csv(GT_PATH)
    report_rows = read_csv(REPORT_PATH)

    if len(report_rows) != 60:
        raise ValueError("Expected 60 selection-report entries.")

    annotated = {row["image"] for row in gt_rows}

    if len(annotated) != len(gt_rows):
        raise ValueError("Duplicate ground-truth annotations.")

    pending = [
        row for row in report_rows
        if row["image"] not in annotated
    ]

    print("\nV12.2 BALANCED DATASET ANNOTATION")
    print("=" * 50)
    print("Already annotated:", len(annotated))
    print("Remaining:", len(pending))

    if not pending:
        print("All images already have annotations.")
        return

    backup(GT_PATH)

    for index, item in enumerate(pending, 1):
        filename = item["image"]
        label = item["category"]
        path = IMAGE_DIR / filename

        if not path.exists():
            print("Missing image:", filename)
            continue

        image = cv2.imread(str(path))

        if image is None:
            print("Cannot read image:", filename)
            continue

        height, width = image.shape[:2]

        # Resize only for display.
        scale = min(
            1.0,
            1100 / width,
            750 / height
        )

        display = cv2.resize(
            image,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            )
        )

        window = "VisionAssist V12.2 Annotation"

        print(
            f"\n[{index}/{len(pending)}] "
            f"{filename} | {label}"
        )

        while True:
            cv2.namedWindow(
                window,
                cv2.WINDOW_NORMAL
            )

            roi = cv2.selectROI(
                window,
                display,
                showCrosshair=True,
                fromCenter=False
            )

            x, y, w, h = map(int, roi)

            if w == 0 or h == 0:
                print("No valid box selected.")
                print("Press Q to quit or R to retry.")

                key = cv2.waitKey(0) & 0xFF

                if key in (ord("q"), 27):
                    cv2.destroyAllWindows()
                    return

                continue

            x1 = max(0, round(x / scale))
            y1 = max(0, round(y / scale))
            x2 = min(width, round((x + w) / scale))
            y2 = min(height, round((y + h) / scale))

            preview = display.copy()

            cv2.rectangle(
                preview,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            cv2.putText(
                preview,
                f"{label} | S=save R=retry Q=quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.imshow(window, preview)

            print("S = save | R = redraw | Q = quit")

            key = cv2.waitKey(0) & 0xFF

            if key == ord("s"):
                if x2 <= x1 or y2 <= y1:
                    print("Invalid coordinates. Retry.")
                    continue

                gt_rows.append({
                    "image": filename,
                    "label": label,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

                atomic_write(GT_PATH, FIELDS, gt_rows)

                print(
                    f"SAVED: {filename} "
                    f"({x1}, {y1}, {x2}, {y2})"
                )
                break

            elif key == ord("r"):
                print("Redrawing box...")
                continue

            elif key in (ord("q"), 27):
                print("Annotation session stopped.")
                cv2.destroyAllWindows()
                return

            else:
                print("Press S, R, or Q.")

        cv2.destroyAllWindows()

    print("\nAll pending images processed.")
    print("Run the validation after completing annotations.")


if __name__ == "__main__":
    main()
