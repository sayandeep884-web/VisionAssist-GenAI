import csv
from pathlib import Path
from collections import Counter

base = Path("datasets")

source = base / "v1672_consolidated_review/annotation_review_v1672.csv"
label = base / "v1674_annotation_recovery/labels/BL021.txt"
output = base / "v1674_annotation_recovery/annotation_review_v1674.csv"

with source.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

assert fields is not None
assert len(rows) == 51, "Expected 51 review records"

matches = [r for r in rows if r["image_id"] == "BL021"]
assert len(matches) == 1, "Expected one BL021 record"

record = matches[0]
assert record["review_decision"] == "conditional"
assert record["training_eligible"] == "no"

lines = label.read_text(encoding="utf-8").strip().splitlines()
assert len(lines) == 2, "Expected two corrected bollard labels"

for line in lines:
    parts = line.split()
    assert len(parts) == 5 and parts[0] == "6"

record["review_decision"] = "accepted"
record["training_eligible"] = "yes"
record["review_reason"] = (
    "Both bollards annotated; visual and label validation passed"
)
record["required_action"] = (
    "Use corrected V16.74 label, not original export label"
)

if output.exists():
    raise FileExistsError(f"Output already exists: {output}")

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(r["review_decision"] for r in rows)

print("=" * 55)
print("V16.74 BL021 RECOVERY REGISTER")
print("=" * 55)
print("Accepted:", counts["accepted"])
print("Conditional:", counts["conditional"])
print("Hold:", counts["hold"])
print("Total:", len(rows))
print("Output:", output)
print("Original files modified: NO")
print("STATUS: RECORDED - FINAL AUDIT PENDING")
