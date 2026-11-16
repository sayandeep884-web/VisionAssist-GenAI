import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_11.csv"
)

TARGET_IMAGE = "outdoor_11.jpg"

# Approved annotations
APPROVED = {
    ("person", "1"): "not_path_obstacle",
    ("person", "2"): "not_path_obstacle",
    ("car", "1"): "not_path_obstacle",
    ("car", "2"): "not_path_obstacle",
    ("traffic light", "1"): "not_path_obstacle",
}

# Read existing annotations
with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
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
    "review_status",
}

if not required.issubset(fieldnames):
    raise ValueError("Required CSV columns are missing.")

# Verify the exact five detections
target_rows = [
    row for row in rows
    if row["image"] == TARGET_IMAGE
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

if (
    len(target_rows) != 5
    or len(set(actual_keys)) != 5
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 11 detections do not match approved annotations. "
        "No changes made."
    )

# Prevent overwriting existing reviews
if any(
    row["review_status"] != "pending"
    or row["relevance_label"].strip()
    for row in target_rows
):
    raise ValueError(
        "Image 11 already contains annotations. "
        "No changes made."
    )

# Back up the original CSV
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Update only outdoor_11.jpg
updated = 0

for row in rows:
    if row["image"] != TARGET_IMAGE:
        continue

    key = (row["object"], row["instance_id"])

    row["relevance_label"] = APPROVED[key]
    row["review_status"] = "reviewed"

    updated += 1

# Write updated CSV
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
