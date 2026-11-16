import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_02.csv"
)

# Approved annotations for outdoor_02.jpg
APPROVED = {
    ("person", "1"): "uncertain",
    ("person", "2"): "uncertain",
    ("car", "1"): "not_path_obstacle",
    ("airplane", "1"): "potential_obstacle",
}

TARGET_IMAGE = "outdoor_02.jpg"

# Read existing annotations
with CSV_PATH.open(
    "r", newline="", encoding="utf-8"
) as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames:
    raise ValueError("CSV header is missing.")

required = {
    "image",
    "object",
    "instance_id",
    "relevance_label",
    "review_status"
}

if not required.issubset(fieldnames):
    raise ValueError("Required CSV columns are missing.")

# Find only outdoor_02.jpg rows
target_rows = [
    row for row in rows
    if row["image"] == TARGET_IMAGE
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

# Validate before modifying the file
if (
    len(target_rows) != 4
    or len(set(actual_keys)) != 4
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 02 detections do not match approved annotations."
    )

# Prevent accidental overwriting of reviewed labels
if any(
    row["review_status"] == "reviewed"
    for row in target_rows
):
    raise ValueError(
        "Image 02 already contains reviewed annotations."
    )

# Create backup
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Update only the four approved rows
updated = 0

for row in rows:
    if row["image"] != TARGET_IMAGE:
        continue

    key = (row["object"], row["instance_id"])

    row["relevance_label"] = APPROVED[key]
    row["review_status"] = "reviewed"

    updated += 1

# Save updated CSV
with CSV_PATH.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )
    writer.writeheader()
    writer.writerows(rows)

reviewed = sum(
    row["review_status"] == "reviewed"
    for row in rows
)

pending = sum(
    row["review_status"] == "pending"
    for row in rows
)

print("\nV5 ANNOTATION UPDATE")
print("=" * 45)
print("Image:", TARGET_IMAGE)
print("Annotations updated:", updated)
print("Total reviewed:", reviewed)
print("Remaining pending:", pending)
print("Backup:", BACKUP_PATH)
print("CSV:", CSV_PATH)
