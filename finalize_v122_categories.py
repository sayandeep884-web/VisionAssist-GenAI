import csv
from collections import Counter
from pathlib import Path

BASE = Path("datasets/v122_independent_test")
REVIEW_CSV = BASE / "v122_category_review.csv"
GROUND_TRUTH = BASE / "annotations" / "ground_truth.csv"
BACKUP_CSV = BASE / "v122_category_review_backup.csv"
REPORT_CSV = BASE / "v122_final_category_report.csv"

CATEGORIES = (
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
)

TARGET = 15

# Human visual assessments from the three
# contact sheets reviewed together.
# These are provisional until original-resolution
# images and bounding boxes are checked.

REVIEWED = {
    "ground_hazard": [
        22, 23, 26, 29, 30, 47,
    ],
    "raised_object": [
        27, 28, 32, 34, 35, 36, 38,
        40, 41, 42, 43, 44, 45, 46,
        48, 50, 60,
    ],
    "flat_marking": [
        51, 52, 54, 55, 56, 57, 58, 59,
    ],
    "shadow": [
        24, 33, 37, 53,
    ],
    "exclude": [
        25, 31, 39, 49,
    ],
}


def read_csv(path):
    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not REVIEW_CSV.exists():
        raise FileNotFoundError(REVIEW_CSV)

    rows = read_csv(REVIEW_CSV)

    if not rows:
        raise ValueError("Category review CSV is empty.")

    required = {
        "image", "existing_label",
        "predicted_category",
        "verified_category", "status",
    }

    if not required.issubset(rows[0]):
        raise ValueError(
            "Unexpected category review CSV format."
        )

    # Read existing annotations, without modifying them.
    gt_rows = (
        read_csv(GROUND_TRUTH)
        if GROUND_TRUTH.exists()
        else []
    )

    gt_labels = {
        row["image"]: row["label"]
        for row in gt_rows
    }

    # Build lookup by image number.
    decisions = {}

    for category, numbers in REVIEWED.items():
        for number in numbers:
            if number in decisions:
                raise ValueError(
                    f"Duplicate review decision: {number}"
                )
            decisions[number] = category

    # Match numbered filenames, regardless of
    # JPG/JPEG extension.
    by_number = {}

    for row in rows:
        name = Path(row["image"]).stem

        if not name.startswith("v122_"):
            continue

        try:
            number = int(name.split("_")[1])
        except ValueError:
            continue

        if number in by_number:
            raise ValueError(
                f"Duplicate image number: {number}"
            )

        by_number[number] = row

    missing = sorted(
        set(decisions) - set(by_number)
    )

    if missing:
        raise ValueError(
            f"Reviewed images missing: {missing}"
        )

    # Backup the original review file.
    if not BACKUP_CSV.exists():
        write_csv(
            BACKUP_CSV,
            rows,
            list(rows[0].keys()),
        )

    # Apply visual-review decisions.
    for number, category in decisions.items():
        row = by_number[number]

        if row["image"] in gt_labels:
            raise ValueError(
                "A reviewed image already has a "
                "ground-truth annotation: "
                + row["image"]
            )

        row["verified_category"] = (
            "" if category == "exclude"
            else category
        )

        row["status"] = (
            "review_exclude"
            if category == "exclude"
            else "visual_review_provisional"
        )

    # Existing annotations remain as-is.
    # They still need an independent visual check.
    for row in rows:
        if row["image"] in gt_labels:
            row["verified_category"] = gt_labels[
                row["image"]
            ]
            row["status"] = (
                "existing_annotation_needs_audit"
            )

    fields = list(rows[0].keys())

    # Save corrected category review.
    write_csv(REVIEW_CSV, rows, fields)

    # Save a separate readable report.
    write_csv(REPORT_CSV, rows, fields)

    counts = Counter(
        row["verified_category"]
        for row in rows
        if row["verified_category"] in CATEGORIES
    )

    print("\nVISIONASSIST V12.2 CATEGORY REPORT")
    print("=" * 55)

    for category in CATEGORIES:
        count = counts[category]
        print(
            f"{category:16s}: "
            f"{count:2d}/{TARGET} "
            f"(difference: {count - TARGET:+d})"
        )

    excluded = sum(
        row["status"] == "review_exclude"
        for row in rows
    )

    print("\nTotal images:", len(rows))
    print("Provisional exclusions:", excluded)
    print("Existing annotations:", len(gt_labels))

    print("\nSaved:", REVIEW_CSV)
    print("Report:", REPORT_CSV)
    print("Backup:", BACKUP_CSV)

    print(
        "\nGround-truth annotations were NOT changed."
    )

    print(
        "Next: audit existing annotations and "
        "confirm the final category balance."
    )


if __name__ == "__main__":
    main()
