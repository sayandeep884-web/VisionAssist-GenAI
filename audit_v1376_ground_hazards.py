from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
OUTPUT = Path("runs/v1376_ground_hazard_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "P001": "pothole",
    "P002": "broken_pavement",
    "P003": "uneven_bricks",
    "P004": "open_drain",
    "P005": "water_or_puddle",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
results = []

for image_id, subtype in EXPECTED.items():
    rows = df[df["image_id"] == image_id]
    issues = []

    if len(rows) != 1:
        results.append({
            "image_id": image_id,
            "subtype": subtype,
            "result": "FAIL",
            "issues": "Expected exactly one manifest record"
        })
        continue

    row = rows.iloc[0]
    path = Path(row["filename"])

    if row["category"] != "ground_hazard":
        issues.append("Incorrect category")

    if row["subtype"] != subtype:
        issues.append("Incorrect subtype")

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
                row["x2"], row["y2"]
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

            if sha256(path) != row["sha256"]:
                issues.append("SHA-256 mismatch")

        except Exception as e:
            issues.append(f"Image/annotation error: {e}")

    for field in [
        "source_page_url",
        "photographer",
        "license",
        "license_url"
    ]:
        if not row[field]:
            issues.append(f"Missing {field}")

    results.append({
        "image_id": image_id,
        "subtype": subtype,
        "result": "PASS" if not issues else "FAIL",
        "issues": "; ".join(issues)
    })

report = pd.DataFrame(results)
report_path = OUTPUT / "quality_report.csv"
report.to_csv(report_path, index=False)

print("\nV13.76 - GROUND HAZARD QUALITY AUDIT")
print("=" * 60)
print(report.to_string(index=False))

print("\nPassed:", (report["result"] == "PASS").sum())
print("Failed:", (report["result"] == "FAIL").sum())
print("Report:", report_path)
print("Manifest unchanged.")
