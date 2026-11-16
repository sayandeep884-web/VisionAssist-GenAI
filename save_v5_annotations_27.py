import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_27.csv"
)

target_image = "outdoor_27.jpg"

# Approved annotations
annotations = {
    ("potted plant", 1): "not_path_obstacle",
    ("bicycle", 1): "not_path_obstacle",
    ("person", 1): "uncertain",
    ("potted plant", 2): "not_path_obstacle",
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

# Validate before modifying anything
if (
    len(target_rows) != 5
    or len(set(actual_keys)) != 5
    or set(actual_keys) != set(annotations)
):
    raise ValueError(
        "CSV detections do not match the 5 approved annotations."
    )

# Protect previously reviewed annotations
if any(
    row["review_status"].strip().lower() != "pending"
    for row in target_rows
):
    raise ValueError(
        "Some annotations are already reviewed. Refusing to overwrite."
    )

# Create backup
shutil.copy2(csv_path, backup_path)

# Update only outdoor_27.jpg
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

# Save CSV while preserving all other annotations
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
