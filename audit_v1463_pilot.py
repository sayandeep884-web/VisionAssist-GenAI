from pathlib import Path
from PIL import Image, ImageOps
from collections import Counter
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

EXPECTED = {
    "ground_hazard": [
        "pothole", "broken_pavement", "uneven_bricks",
        "open_drain", "water_or_puddle"
    ],
    "raised_object": [
        "bicycle", "bollard", "traffic_cone",
        "suitcase", "chair"
    ],
    "flat_marking": [
        "pedestrian_crossing", "road_arrow",
        "stop_line", "bicycle_symbol", "painted_text"
    ],
    "shadow": [
        "person_shadow", "tree_shadow", "pole_shadow",
        "building_shadow", "vehicle_shadow"
    ]
}

VALID_STATUSES = {
    "pilot_accepted",
    "pilot_qualified",
    "pilot_provisional"
}

errors = []
warnings = []
results = []

print("\nV14.63 - COMPLETE PILOT DATASET AUDIT")
print("=" * 65)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

required = [
    "image_id", "category", "subtype", "filename",
    "source_page_url", "photographer", "license",
    "license_url", "sha256",
    "x1", "y1", "x2", "y2", "status"
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

pilot = df[
    df["image_id"].str.fullmatch(r"P\d{3}")
].copy()

expected_ids = {
    f"P{i:03d}" for i in range(1, 21)
}

actual_ids = set(pilot["image_id"])

for image_id in sorted(expected_ids - actual_ids):
    errors.append(f"Missing record: {image_id}")

for image_id in sorted(actual_ids - expected_ids):
    warnings.append(f"Unexpected pilot ID: {image_id}")

duplicates = pilot[
    pilot["image_id"].duplicated(keep=False)
]

if not duplicates.empty:
    errors.append("Duplicate pilot image IDs detected")

hashes = {}

for _, row in pilot.iterrows():

    image_id = row["image_id"]
    issues = []

    category = row["category"]
    subtype = row["subtype"]

    if subtype not in EXPECTED.get(category, []):
        issues.append("Invalid category/subtype")

    if row["status"] not in VALID_STATUSES:
        issues.append("Invalid or unfinished status")

    for field in [
        "source_page_url", "photographer",
        "license", "license_url", "sha256"
    ]:
        if not row[field].strip():
            issues.append(f"Missing {field}")

    path = Path(row["filename"])

    if not path.is_file():
        issues.append("Image file missing")
    else:
        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                width, height = ImageOps.exif_transpose(img).size

            actual_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if actual_hash != row["sha256"]:
                issues.append("SHA-256 mismatch")

            if actual_hash in hashes:
                issues.append(
                    f"Duplicate hash with {hashes[actual_hash]}"
                )
            else:
                hashes[actual_hash] = image_id

            try:
                x1, y1, x2, y2 = [
                    int(row[key])
                    for key in ("x1", "y1", "x2", "y2")
                ]

                if not (
                    0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                ):
                    issues.append("Invalid bounding box")

            except (ValueError, TypeError):
                issues.append("Missing/invalid box coordinates")

        except Exception as exc:
            issues.append(f"Image validation failed: {exc}")

    if issues:
        errors.extend(
            f"{image_id}: {issue}" for issue in issues
        )

    results.append({
        "image_id": image_id,
        "category": category,
        "subtype": subtype,
        "status": row["status"],
        "audit": "PASS" if not issues else "FAIL",
        "issues": "; ".join(issues)
    })

print("\nCATEGORY COVERAGE")
print("-" * 65)

for category, subtypes in EXPECTED.items():
    found = set(
        pilot.loc[
            pilot["category"] == category, "subtype"
        ]
    )

    count = len(found.intersection(subtypes))

    print(f"{category}: {count}/{len(subtypes)}")

    for subtype in subtypes:
        n = (
            (pilot["category"] == category)
            & (pilot["subtype"] == subtype)
        ).sum()

        if n != 1:
            errors.append(
                f"{category}/{subtype}: expected 1, found {n}"
            )

print("\nSTATUS DISTRIBUTION")
print("-" * 65)

for status, count in Counter(pilot["status"]).items():
    print(f"{status}: {count}")

print("\nAUDIT RESULTS")
print("-" * 65)

for item in results:
    print(
        f"{item['image_id']} | "
        f"{item['subtype']} | "
        f"{item['audit']}"
    )

print("\nSUMMARY")
print("-" * 65)
print("Records found:", len(pilot))
print("Passed:", sum(r["audit"] == "PASS" for r in results))
print("Failed:", sum(r["audit"] == "FAIL" for r in results))
print("Errors:", len(errors))
print("Warnings:", len(warnings))

for error in errors:
    print("ERROR:", error)

for warning in warnings:
    print("WARNING:", warning)

if not errors and len(pilot) == 20:
    print("\nPILOT DATASET STRUCTURAL AUDIT: PASSED")
else:
    print("\nPILOT DATASET STRUCTURAL AUDIT: NEEDS REVIEW")

print("Manifest unchanged.")
print("Image files unchanged.")
