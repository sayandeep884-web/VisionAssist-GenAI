
import csv
import shutil
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

BACKUP_PATH = CSV_PATH.with_name(
    "labels_instances_backup_before_01.csv"
)

# Approved annotations for outdoor_01.jpg
APPROVED = {
    ("car", "1"): "not_path_obstacle",
    ("car", "2"): "not_path_obstacle",
    ("car", "3"): "uncertain",
    ("car", "4"): "uncertain",

    ("person", "1"): "uncertain",
    ("person", "2"): "uncertain",
    ("person", "3"): "uncertain",

    ("fire hydrant", "1"): "not_path_obstacle",
    ("fire hydrant", "2"): "not_path_obstacle",
    ("fire hydrant", "3"): "not_path_obstacle",
}

with CSV_PATH.open(
    "r", newline="", encoding="utf-8"
) as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames:
    raise ValueError("Annotation CSV has no header.")

required = {
    "image", "object", "instance_id",
    "relevance_label", "review_status"
}

if not required.issubset(fieldnames):
    raise ValueError("Required CSV columns are missing.")

# Validate all target rows before changing anything.
target_rows = [
    row for row in rows
    if row["image"] == "outdoor_01.jpg"
]

actual_keys = [
    (row["object"], row["instance_id"])
    for row in target_rows
]

if (
    len(target_rows) != 10
    or len(set(actual_keys)) != 10
    or set(actual_keys) != set(APPROVED)
):
    raise ValueError(
        "Image 01 detections do not match approved annotations."
    )

# Preserve the original CSV before writing.
shutil.copy2(CSV_PATH, BACKUP_PATH)

updated = 0

for row in rows:
    if row["image"] != "outdoor_01.jpg":
        continue

    key = (row["object"], row["instance_id"])

    row["relevance_label"] = APPROVED[key]
    row["review_status"] = "reviewed"
    updated += 1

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

print("Annotations updated:", updated)
print("Total reviewed:", reviewed)
print("Remaining pending:", pending)
print("Backup:", BACKUP_PATH)
print("CSV:", CSV_PATH)
