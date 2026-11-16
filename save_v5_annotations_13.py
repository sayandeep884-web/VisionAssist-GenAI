import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_13.csv"
)

TARGET_IMAGE = "outdoor_13.jpg"

# Approved annotations
APPROVED = {
    ("car", "1"): "not_path_obstacle",
    ("person", "1"): "potential_obstacle",
    ("car", "2"): "not_path_obstacle",
    ("car", "3"): "not_path_obstacle",
    ("car", "4"): "not_path_obstacle",
    ("car", "5"): "not_path_obstacle",
    ("car", "6"): "not_path_obstacle",
    ("stop sign", "1"): "not_path_obstacle",
    ("car", "7"): "not_path_obstacle",
    ("car", "8"): "not_path_obstacle",
    ("car", "9"): "not_path_obstacle",
}

# Read the existing CSV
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

# Select only outdoor_13.jpg
target_rows = [
    row for row in rows
    if row["image"] == TARGET_IMAGE
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

# Verify all 11 detections before editing
if (
    len(target_rows) != 11
    or len(set(actual_keys)) != 11
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 13 detections do not match the approved annotations. "
        "No changes made."
    )

# Prevent overwriting existing reviews
if any(
    row["review_status"] != "pending"
    or row["relevance_label"].strip()
    for row in target_rows
):
    raise ValueError(
        "Image 13 already contains annotations. "
        "No changes made."
    )

# Create a backup before editing
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Update only the approved image
updated = 0

for row in rows:
    if row["image"] != TARGET_IMAGE:
        continue

    key = (row["object"], row["instance_id"])

    row["relevance_label"] = APPROVED[key]
    row["review_status"] = "reviewed"

    updated += 1

# Save all rows, preserving other annotations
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