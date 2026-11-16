import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_08.csv"
)

TARGET_IMAGE = "outdoor_08.jpg"

# Approved annotation
APPROVED = {
    ("person", "1"): "uncertain"
}

# Read existing CSV
with CSV_PATH.open(
    "r", newline="", encoding="utf-8"
) as f:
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
    "review_status"
}

if not required_columns.issubset(fieldnames):
    raise ValueError("Required CSV columns are missing.")

# Select only outdoor_08.jpg
target_rows = [
    row for row in rows
    if row["image"] == TARGET_IMAGE
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

# Verify the exact detection
if (
    len(target_rows) != 1
    or len(set(actual_keys)) != 1
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 08 detections do not match approved annotations. "
        "No changes made."
    )

# Prevent overwriting existing annotations
if any(
    row["review_status"] != "pending"
    or row["relevance_label"].strip()
    for row in target_rows
):
    raise ValueError(
        "Image 08 already contains annotations. "
        "No changes made."
    )

# Create backup before editing
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Update only Image 08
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