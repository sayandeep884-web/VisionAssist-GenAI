import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_12.csv"
)

TARGET_IMAGE = "outdoor_12.jpg"

# Approved annotations
APPROVED = {
    ("person", "1"): "potential_obstacle",
    ("cell phone", "1"): "not_path_obstacle",
}

# Read existing CSV
with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames:
    raise ValueError("CSV header is missing.")

required_columns = {
    "image",
    "object",
    "instance_id",
    "relevance_label",
    "review_status",
}

if not required_columns.issubset(fieldnames):
    raise ValueError("Required CSV columns are missing.")

# Find only outdoor_12.jpg rows
target_rows = [
    row for row in rows
    if row["image"] == TARGET_IMAGE
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

# Verify the exact two detections
if (
    len(target_rows) != 2
    or len(set(actual_keys)) != 2
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 12 detections do not match approved annotations. "
        "No changes made."
    )

# Prevent overwriting previously reviewed annotations
if any(
    row["review_status"] != "pending"
    or row["relevance_label"].strip()
    for row in target_rows
):
    raise ValueError(
        "Image 12 already contains annotations. "
        "No changes made."
    )

# Create backup
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Update only outdoor_12.jpg
updated = 0

for row in rows:
    if row["image"] != TARGET_IMAGE:
        continue

    key = (row["object"], row["instance_id"])

    row["relevance_label"] = APPROVED[key]
    row["review_status"] = "reviewed"

    updated += 1

# Save CSV
with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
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