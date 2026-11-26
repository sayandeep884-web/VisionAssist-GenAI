import csv
import math
from pathlib import Path
from collections import Counter

BASE = Path("datasets")

SOURCE = BASE / (
    "v1674_annotation_recovery/annotation_review_v1674.csv"
)

LABEL = BASE / (
    "v1675_annotation_recovery/labels/BL024.txt"
)

OUTPUT = BASE / (
    "v1675_annotation_recovery/annotation_review_v1675.csv"
)

# Load the previous recovery register.
with SOURCE.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

if not fields or len(rows) != 51:
    raise ValueError("Invalid V16.74 recovery register")

matches = [r for r in rows if r["image_id"] == "BL024"]

if len(matches) != 1:
    raise ValueError("Expected exactly one BL024 record")

record = matches[0]

if record["review_decision"] != "conditional":
    raise ValueError("BL024 must currently be conditional")

if record["training_eligible"] != "no":
    raise ValueError("Unexpected BL024 eligibility")

# Independently validate the staged annotation.
lines = [
    line.strip()
    for line in LABEL.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

if len(lines) != 4:
    raise ValueError("Expected exactly four bollard boxes")

for line in lines:
    parts = line.split()

    if len(parts) != 5 or parts[0] != "6":
        raise ValueError("Invalid bollard annotation")

    xc, yc, w, h = map(float, parts[1:])

    if not all(math.isfinite(v) for v in (xc, yc, w, h)):
        raise ValueError("Non-finite coordinate")

    if not (
        w > 0 and h > 0
        and xc - w / 2 >= 0
        and xc + w / 2 <= 1
        and yc - h / 2 >= 0
        and yc + h / 2 <= 1
    ):
        raise ValueError("Invalid bounding box")

# Update BL024 only.
record["review_decision"] = "accepted"
record["training_eligible"] = "yes"
record["review_reason"] = (
    "Four black-and-yellow bollards annotated; "
    "visual and YOLO-format validation passed"
)
record["required_action"] = (
    "Use corrected V16.75 BL024 label for training; "
    "do not use original single-object label"
)

counts = Counter(r["review_decision"] for r in rows)

if counts != Counter({
    "accepted": 35,
    "conditional": 13,
    "hold": 3
}):
    raise ValueError(f"Unexpected review counts: {counts}")

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}"
    )

# Save a new register without overwriting earlier versions.
with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("=" * 60)
print("V16.75 BL024 RECOVERY REGISTER")
print("=" * 60)

print("BL024:", record["review_decision"])
print("Accepted:", counts["accepted"])
print("Conditional:", counts["conditional"])
print("Hold:", counts["hold"])
print("Total:", len(rows))
print("Output:", OUTPUT)

print("Original YOLO export modified: NO")
print("V16.74 recovery register modified: NO")
print("STATUS: RECORDED - FINAL AUDIT PENDING")