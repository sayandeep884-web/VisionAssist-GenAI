import csv
import shutil
from pathlib import Path

csv_path = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

backup_path = csv_path.with_name(
    "labels_instances_backup_before_17.csv"
)

# Approved annotation
target_image = "outdoor_17.jpg"
target_object = "parking meter"
target_instance = 1
approved_label = "uncertain"

# Read existing annotations
with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

required = {
    "image",
    "object",
    "instance_id",
    "relevance_label",
    "review_status"
}

if not fieldnames or not required.issubset(fieldnames):
    raise ValueError("Unexpected CSV columns.")

# Locate the exact annotation
matches = [
    row for row in rows
    if row["image"] == target_image
    and row["object"].strip().lower() == target_object
    and int(row["instance_id"]) == target_instance
]

if len(matches) != 1:
    raise ValueError(
        f"Expected exactly one matching annotation, found {len(matches)}."
    )

row = matches[0]

if row["review_status"].strip().lower() != "pending":
    raise ValueError(
        "Annotation is not pending. Refusing to overwrite."
    )

# Create backup before modification
shutil.copy2(csv_path, backup_path)

# Update only the approved annotation
row["relevance_label"] = approved_label
row["review_status"] = "reviewed"

# Save the CSV
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

reviewed = sum(
    r["review_status"].strip().lower() == "reviewed"
    for r in rows
)

pending = sum(
    r["review_status"].strip().lower() == "pending"
    for r in rows
)

print("Annotations updated: 1")
print("Total reviewed:", reviewed)
print("Remaining pending:", pending)
print("Backup:", backup_path)
print("CSV:", csv_path)
