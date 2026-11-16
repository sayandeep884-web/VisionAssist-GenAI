import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_15.csv"
)

# Approved annotations for outdoor_15.jpg
annotations = {
    ("car", 1): "not_path_obstacle",
    ("car", 2): "not_path_obstacle",
    ("car", 3): "not_path_obstacle",
    ("car", 4): "not_path_obstacle",
    ("car", 5): "not_path_obstacle",
    ("car", 6): "not_path_obstacle",
    ("car", 7): "not_path_obstacle",
    ("car", 8): "not_path_obstacle",
    ("car", 9): "not_path_obstacle",
    ("car", 10): "not_path_obstacle",
    ("person", 1): "uncertain",
    ("car", 11): "not_path_obstacle",
}

with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames or not {"image", "object", "instance_id",
                           "relevance_label", "review_status"}.issubset(fieldnames):
    raise ValueError("Unexpected CSV columns.")

# Validate all 12 targets before modifying anything.
matches = [
    row for row in rows
    if row["image"] == "outdoor_15.jpg"
]

actual_keys = [
    (row["object"].strip().lower(), int(row["instance_id"]))
    for row in matches
]

if len(matches) != 12 or set(actual_keys) != set(annotations):
    raise ValueError(
        "Annotation rows do not match the 12 approved detections."
    )

if len(actual_keys) != len(set(actual_keys)):
    raise ValueError("Duplicate instance IDs detected.")

for row in matches:
    if row["review_status"].strip().lower() == "reviewed":
        raise ValueError(
            "Some outdoor_15.jpg annotations are already reviewed. "
            "Stopping to avoid overwriting them."
        )

# Preserve the original CSV before updating.
shutil.copy2(csv_path, backup_path)

updated = 0

for row in rows:
    if row["image"] != "outdoor_15.jpg":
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