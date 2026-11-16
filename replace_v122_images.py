import csv
import shutil
from pathlib import Path
from datetime import datetime

BASE = Path("datasets/v122_balanced_candidate")
IMAGES = BASE / "images"
REPLACEMENTS = BASE / "replacement_candidates"
ANNOTATIONS = BASE / "annotations" / "ground_truth.csv"
REPORT = BASE / "selection_report.csv"

# Existing image -> (replacement image, category)
CHANGES = {
    "v122_001.jpg": ("replacement_ground_01.jpeg", "ground_hazard"),
    "v122_004.jpeg": ("replacement_ground_02.jpeg", "ground_hazard"),
    "v122_014.jpg": ("replacement_ground_03.jpeg", "ground_hazard"),
    "v122_042.jpg": ("replacement_raised_01.jpeg", "raised_object"),
    "v122_074.jpg": ("replacement_shadow_01.jpeg", "shadow"),
}

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    gt = read_csv(ANNOTATIONS)
    report = read_csv(REPORT)

    gt_fields = list(gt[0].keys())
    report_fields = list(report[0].keys())

    # Validate before changing anything.
    if "image" not in gt_fields or "label" not in gt_fields:
        raise ValueError("Unexpected ground-truth CSV columns.")

    if "image" not in report_fields or "category" not in report_fields:
        raise ValueError("Unexpected selection report columns.")

    for old, (new, category) in CHANGES.items():
        if not (IMAGES / old).is_file():
            raise FileNotFoundError(IMAGES / old)

        if not (REPLACEMENTS / new).is_file():
            raise FileNotFoundError(REPLACEMENTS / new)

        matches_gt = [r for r in gt if r["image"] == old]
        matches_report = [r for r in report if r["image"] == old]

        if len(matches_gt) != 1 or len(matches_report) != 1:
            raise ValueError(f"Missing or duplicate CSV entry: {old}")

        if matches_gt[0]["label"] != category:
            raise ValueError(f"Ground-truth category mismatch: {old}")

        if matches_report[0]["category"] != category:
            raise ValueError(f"Report category mismatch: {old}")

        if (IMAGES / new).exists():
            raise FileExistsError(f"Target already exists: {new}")

    # Backup CSV files and replaced photographs.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = BASE / "replacement_backups" / stamp
    backup.mkdir(parents=True, exist_ok=False)

    shutil.copy2(ANNOTATIONS, backup / "ground_truth.csv")
    shutil.copy2(REPORT, backup / "selection_report.csv")

    for old in CHANGES:
        shutil.copy2(IMAGES / old, backup / old)

    print("[BACKUP]", backup)

    # Update ground truth.
    # Replacement images remain unannotated until ROI selection.
    gt = [r for r in gt if r["image"] not in CHANGES]

    # Update selection report.
    for row in report:
        old = row["image"]
        if old in CHANGES:
            new, category = CHANGES[old]
            row["image"] = new
            row["category"] = category

            if "annotation_status" in report_fields:
                row["annotation_status"] = "needs_annotation"

    # Copy replacement photographs into selected images.
    for old, (new, _) in CHANGES.items():
        shutil.copy2(REPLACEMENTS / new, IMAGES / new)
        (IMAGES / old).unlink()
        print(f"[REPLACED] {old} -> {new}")

    write_csv(ANNOTATIONS, gt, gt_fields)
    write_csv(REPORT, report, report_fields)

    print("\nV12.2 REPLACEMENT COMPLETE")
    print("=" * 45)
    print("Selected images:", len(report))
    print("Existing annotations:", len(gt))
    print("New annotations required:", len(CHANGES))
    print("Other annotations preserved.")
    print("Original source dataset unchanged.")

if __name__ == "__main__":
    main()