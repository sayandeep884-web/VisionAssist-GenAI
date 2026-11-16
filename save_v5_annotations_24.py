import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_24.csv"
)

target_image = "outdoor_24.jpg"

# Approved instance-level annotations
annotations = {
    ("car", 1): "not_path_obstacle",
    ("person", 1): "uncertain",
    ("person", 2): "uncertain",
    ("car", 2): "not_path_obstacle",
    ("person", 3): "uncertain",
    ("car", 3): "not_path_obstacle",
    ("car", 4): "not_path_obstacle",
    ("motorcycle", 1): "not_path_obstacle",
    ("person", 4): "uncertain",
    ("truck", 1): "not_path_obstacle",
    ("person", 5): "uncertain",
    ("person", 6): "uncertain",
    ("person", 7): "uncertain",
    ("car", 5): "not_path_obstacle",
    ("car", 6): "not_path_obstacle",
    ("car", 7): "not_path_obstacle",
}

# Read the existing CSV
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

# Locate the exact target rows
target_rows = [
    row for row in rows
    if row["image"] == target_image
]

actual_keys = [
    (row["object"].strip().lower(), int(row["instance_id"]))
    for row in target_rows
]

# Validate before changing anything
if (
    len(target_rows) != 16
    or len(set(actual_keys)) != 16
    or set(actual_keys) != set(annotations)
):
    raise ValueError(
        "CSV detections do not match the 16 approved annotations."
    )

# Never overwrite previously reviewed annotations
if any(
    row["review_status"].strip().lower() != "pending"
    for row in target_rows
):
    raise ValueError(
        "Some annotations are already reviewed. Refusing to overwrite."
    )

# Create backup
shutil.copy2(csv_path, backup_path)

# Update only outdoor_24.jpg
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