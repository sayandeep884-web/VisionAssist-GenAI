import csv
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path("datasets/v122_independent_test")

GT_PATH = BASE / "annotations" / "ground_truth.csv"
REVIEW_PATH = BASE / "v122_category_review.csv"

CATEGORIES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]

# Corrections from our visual audit.
# These 14 images had incorrect category labels.
CORRECTIONS = {
    "v122_002.jpg": "ground_hazard",
    "v122_003.jpg": "ground_hazard",
    "v122_004.jpeg": "ground_hazard",
    "v122_006.jpg": "shadow",
    "v122_007.jpeg": "ground_hazard",
    "v122_008.jpeg": "ground_hazard",
    "v122_009.jpeg": "ground_hazard",
    "v122_010.jpeg": "shadow",
    "v122_012.jpg": "ground_hazard",
    "v122_013.jpeg": "raised_object",
    "v122_015.jpeg": "flat_marking",
    "v122_017.jpg": "ground_hazard",
    "v122_019.jpg": "shadow",
    "v122_020.jpg": "ground_hazard",
    "v122_021.jpg": "ground_hazard",
}

# Some photographs are ambiguous or may not
# represent a strong walking hazard.
# Do not treat these as fully verified yet.
NEEDS_REVIEW = {
    "v122_001.jpg",
    "v122_007.jpeg",
    "v122_009.jpeg",
    "v122_014.jpg",
    "v122_016.jpg",
    "v122_021.jpg",
}


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError(f"Empty CSV: {path}")

    return fields, rows


def save_csv(path, fields, rows):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    gt_fields, gt_rows = load_csv(GT_PATH)
    review_fields, review_rows = load_csv(REVIEW_PATH)

    gt_names = {row["image"] for row in gt_rows}
    review_names = {
        row["image"] for row in review_rows
    }

    missing_gt = set(CORRECTIONS) - gt_names
    missing_review = set(CORRECTIONS) - review_names

    if missing_gt or missing_review:
        print("Missing in ground truth:", sorted(missing_gt))
        print("Missing in category review:", sorted(missing_review))
        print("No files were changed.")
        return

    # Unique timestamped backups.
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    for path in [GT_PATH, REVIEW_PATH]:
        backup = path.with_name(
            f"{path.stem}_before_correction_"
            f"{timestamp}.csv"
        )

        shutil.copy2(path, backup)
        print("[BACKUP]", backup)

    changed = 0

    for row in gt_rows:
        filename = row["image"]

        if filename in CORRECTIONS:
            new_label = CORRECTIONS[filename]

            if row["label"] != new_label:
                print(
                    f"[CORRECTED] {filename}: "
                    f"{row['label']} -> {new_label}"
                )
                row["label"] = new_label
                changed += 1

    for row in review_rows:
        filename = row["image"]

        if filename in CORRECTIONS:
            row["verified_category"] = (
                CORRECTIONS[filename]
            )

        if filename in gt_names:
            row["status"] = (
                "existing_annotation_needs_audit"
                if filename in NEEDS_REVIEW
                else "existing_annotation_audited"
            )

    save_csv(GT_PATH, gt_fields, gt_rows)
    save_csv(REVIEW_PATH, review_fields, review_rows)

    counts = Counter(
        row["label"] for row in gt_rows
    )

    print("\nV12.2 GROUND-TRUTH CORRECTION REPORT")
    print("=" * 55)

    print("Labels actually changed:", changed)
    print("Total annotated images:", len(gt_rows))

    for category in CATEGORIES:
        print(
            f"{category:16s}: "
            f"{counts[category]}/15"
        )

    print("\nImages requiring further review:")
    for filename in sorted(NEEDS_REVIEW):
        print(" -", filename)

    print("\nBounding-box coordinates preserved.")
    print("Existing annotations preserved.")
    print("Corrections completed.")


if __name__ == "__main__":
    main()
