import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_22.csv"
)

target_image = "outdoor_22.jpg"

# Approved annotations
annotations = {
    ("car", 1): "uncertain",
    ("car", 2): "uncertain",
    ("person", 1): "uncertain",
    ("person", 2): "uncertain",
}

# Read existing CSV
with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

required_columns = {
    "image",
    "object",
    "instance_id",
    "relevance_label",
    "review_status",
}

if not fieldnames or not required_columns.issubset(fieldnames):
    raise ValueError("Unexpected CSV columns.")

# Find the exact target rows
target_rows = [
    row for row in rows
    if row["image"] == target_image
]

actual_keys = [
    (row["object"].strip().lower(), int(row["instance_id"]))
    for row in target_rows
]

# Validate before making any changes
if (
    len(target_rows) != 4
    or len(set(actual_keys)) != 4
    or set(actual_keys) != set(annotations)
):
    raise ValueError(
        "The CSV detections do not match the 4 approved annotations."
    )

if any(
    row["review_status"].strip().lower() != "pending"
    for row in target_rows
):
    raise ValueError(
        "Some annotations are already reviewed. Refusing to overwrite."
    )

# Create backup
shutil.copy2(csv_path, backup_path)

# Update only outdoor_22.jpg
updated = 0

for row in rows:
    if row["image"] != target_image:
        continue

    key = (
        row["object"].strip().lower(),
        int(row["instance_id"])
    )

    row["relevance_label"] = annotations[key]
    row["review_status"] = "reviewed"
    updated += 1

# Save all rows, preserving previous annotations
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

reviewed = sum(
    row["review_status"].strip().lower() == "reviewed"
    for row in rows
)

pending = sum(
    row["review_status"].strip().lower() == "pending"
    for row in rows
)

print("Annotations updated:", updated)
print("Total reviewed:", reviewed)
print("Remaining pending:", pending)
print("Backup:", backup_path)
print("CSV:", csv_path)
