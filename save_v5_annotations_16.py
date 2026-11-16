import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_16.csv"
)

# Approved annotations for outdoor_16.jpg
annotations = {
    ("car", 1): "not_path_obstacle",
    ("car", 2): "not_path_obstacle",
    ("motorcycle", 1): "uncertain",
    ("person", 1): "uncertain",
    ("person", 2): "uncertain",
    ("car", 3): "not_path_obstacle",
    ("car", 4): "not_path_obstacle",
    ("truck", 1): "not_path_obstacle",
    ("car", 5): "not_path_obstacle",
    ("person", 3): "uncertain",
    ("car", 6): "not_path_obstacle",
}

with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

required = {
    "image", "object", "instance_id",
    "relevance_label", "review_status"
}

if not fieldnames or not required.issubset(fieldnames):
    raise ValueError("Unexpected CSV columns.")

target_rows = [
    row for row in rows
    if row["image"] == "outdoor_16.jpg"
]

actual_keys = [
    (row["object"].strip().lower(), int(row["instance_id"]))
    for row in target_rows
]

if (
    len(target_rows) != 11
    or len(set(actual_keys)) != 11
    or set(actual_keys) != set(annotations)
):
    raise ValueError("The 11 detections do not match the approved list.")

if any(
    row["review_status"].strip().lower() == "reviewed"
    for row in target_rows
):
    raise ValueError(
        "Some outdoor_16.jpg rows are already reviewed. "
        "Stopping to prevent overwriting."
    )

# Back up the original CSV
shutil.copy2(csv_path, backup_path)

updated = 0

for row in rows:
    if row["image"] != "outdoor_16.jpg":
        continue

    key = (row["object"].strip().lower(), int(row["instance_id"]))
    row["relevance_label"] = annotations[key]
    row["review_status"] = "reviewed"
    updated += 1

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
