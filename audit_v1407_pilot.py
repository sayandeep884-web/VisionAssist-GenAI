from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
OUTPUT = Path("runs/v1407_pilot_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "P001": ("ground_hazard", "pothole"),
    "P002": ("ground_hazard", "broken_pavement"),
    "P003": ("ground_hazard", "uneven_bricks"),
    "P004": ("ground_hazard", "open_drain"),
    "P005": ("ground_hazard", "water_or_puddle"),
    "P006": ("raised_object", "bicycle"),
    "P007": ("raised_object", "bollard"),
    "P008": ("raised_object", "traffic_cone"),
    "P009": ("raised_object", "suitcase"),
    "P010": ("raised_object", "chair"),
}

ALLOWED_STATUSES = {
    "pilot_accepted",
    "pilot_qualified",
    "pilot_provisional",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

results = []
hashes = {}

for image_id, (category, subtype) in EXPECTED.items():
    rows = df[df["image_id"] == image_id]
    issues = []

    if len(rows) != 1:
        results.append({
            "image_id": image_id,
            "subtype": subtype,
            "status": "",
            "result": "FAIL",
            "issues": "Expected exactly one manifest record",
        })
        continue

    row = rows.iloc[0]
    path = Path(row["filename"])

    if row["category"] != category:
        issues.append("Incorrect category")

    if row["subtype"] != subtype:
        issues.append("Incorrect subtype")

    if row["status"] not in ALLOWED_STATUSES:
        issues.append("Review not finalized")

    if not path.is_file():
        issues.append("Image missing")
    else:
        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                width, height = img.size

            coords = [
                row["x1"], row["y1"],
                row["x2"], row["y2"],
            ]

            if any(not value for value in coords):
                issues.append("Bounding box missing")
            else:
                x1, y1, x2, y2 = map(int, coords)

                if not (
                    0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                ):
                    issues.append("Invalid bounding box")

            actual_hash = sha256(path)

            if actual_hash != row["sha256"]:
                issues.append("SHA-256 mismatch")

            if actual_hash in hashes:
                issues.append(
                    f"Duplicate hash with {hashes[actual_hash]}"
                )
            else:
                hashes[actual_hash] = image_id

        except Exception as e:
            issues.append(f"Image/annotation error: {e}")

    for field in (
        "source_page_url",
        "photographer",
        "license",
        "license_url",
    ):
        if not row[field]:
            issues.append(f"Missing {field}")

    results.append({
        "image_id": image_id,
        "subtype": subtype,
        "status": row["status"],
        "result": "PASS" if not issues else "FAIL",
        "issues": "; ".join(issues),
    })

report = pd.DataFrame(results)
report_path = OUTPUT / "quality_report.csv"
report.to_csv(report_path, index=False)

passed = (report["result"] == "PASS").sum()
failed = (report["result"] == "FAIL").sum()

print("\nV14.07 - CONSOLIDATED PILOT QUALITY AUDIT")
print("=" * 75)
print(report.to_string(index=False))

print("\nPassed:", passed)
print("Failed:", failed)
print("Report:", report_path)
print("Manifest unchanged.")

if failed:
    raise SystemExit(1)
