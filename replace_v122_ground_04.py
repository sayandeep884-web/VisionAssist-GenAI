import csv
import shutil
from pathlib import Path
from datetime import datetime

BASE = Path("datasets/v122_balanced_candidate")
IMAGES = BASE / "images"
CANDIDATES = BASE / "replacement_candidates"
GT = BASE / "annotations" / "ground_truth.csv"
REPORT = BASE / "selection_report.csv"

OLD = "replacement_ground_03.jpeg"
NEW = "replacement_ground_04.jpeg"
CATEGORY = "ground_hazard"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")

    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def main():
    gt_fields, gt_rows = read_csv(GT)
    report_fields, report_rows = read_csv(REPORT)

    source = CANDIDATES / NEW
    old_path = IMAGES / OLD
    new_path = IMAGES / NEW

    if not source.is_file():
        raise FileNotFoundError(source)

    if not old_path.is_file():
        raise FileNotFoundError(old_path)

    if new_path.exists():
        raise FileExistsError(new_path)

    gt_matches = [r for r in gt_rows if r["image"] == OLD]
    report_matches = [r for r in report_rows if r["image"] == OLD]

    if len(gt_matches) != 1 or len(report_matches) != 1:
        raise ValueError("Expected exactly one matching row in each CSV")

    if (
        gt_matches[0]["label"] != CATEGORY
        or report_matches[0]["category"] != CATEGORY
    ):
        raise ValueError("Category mismatch")

    if len(gt_rows) != 60 or len(report_rows) != 60:
        raise ValueError("Expected 60 annotations and 60 selected images")

    # Backup before making any changes.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = BASE / "replacement_backups" / f"ground04_{stamp}"
    backup.mkdir(parents=True)

    shutil.copy2(GT, backup / "ground_truth.csv")
    shutil.copy2(REPORT, backup / "selection_report.csv")
    shutil.copy2(old_path, backup / OLD)

    print("[BACKUP]", backup)

    # Remove old annotation; new image needs a new ROI.
    gt_rows = [r for r in gt_rows if r["image"] != OLD]

    for row in report_rows:
        if row["image"] == OLD:
            row["image"] = NEW

            if "annotation_status" in report_fields:
                row["annotation_status"] = "needs_annotation"

    # Copy replacement before removing old photograph.
    shutil.copy2(source, new_path)

    write_csv(GT, gt_fields, gt_rows)
    write_csv(REPORT, report_fields, report_rows)

    old_path.unlink()

    print(f"[REPLACED] {OLD} -> {NEW}")
    print("Selected images:", len(report_rows))
    print("Existing annotations:", len(gt_rows))
    print("New annotations required: 1")
    print("Other 59 annotations preserved.")


if __name__ == "__main__":
    main()