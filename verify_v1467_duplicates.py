from pathlib import Path
from PIL import Image, ImageOps
import hashlib
import csv

ROOT = Path("datasets/v1355_hazard_collection")
SOURCE = ROOT / "staging/downloads/openimages"
REPORT = ROOT / "staging/metadata/v1467_duplicates.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLD = 5

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        img = img.resize((9, 8))
        pixels = list(img.getdata())

    value = 0

    for row in range(8):
        for col in range(8):
            left = pixels[row * 9 + col]
            right = pixels[row * 9 + col + 1]
            value = (value << 1) | int(left > right)

    return value

def distance(a, b):
    return (a ^ b).bit_count()

def image_files(folder):
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

print("\nV14.67 - DUPLICATE SCREENING")
print("=" * 60)

candidates = image_files(SOURCE)

# Compare against existing images elsewhere in datasets,
# excluding the candidate download folder itself.
existing = [
    p for p in image_files(Path("datasets"))
    if SOURCE.resolve() not in p.resolve().parents
]

print("Candidate images:", len(candidates))
print("Existing reference images:", len(existing))

reference_hashes = {}
reference_visual = []
unreadable = []

for path in existing:
    try:
        exact = sha256(path)
        visual = dhash(path)

        reference_hashes.setdefault(exact, path)
        reference_visual.append((path, visual))
    except Exception as error:
        unreadable.append((str(path), str(error)))

records = []
seen_hashes = {}
seen_visual = []

for path in candidates:
    issues = []
    exact_matches = []
    near_matches = []

    try:
        exact = sha256(path)
        visual = dhash(path)

        if exact in reference_hashes:
            exact_matches.append(str(reference_hashes[exact]))

        if exact in seen_hashes:
            exact_matches.append(str(seen_hashes[exact]))

        for other, other_hash in reference_visual:
            if distance(visual, other_hash) <= THRESHOLD:
                near_matches.append(str(other))

        for other, other_hash in seen_visual:
            if distance(visual, other_hash) <= THRESHOLD:
                near_matches.append(str(other))

        if exact_matches:
            status = "EXACT_DUPLICATE"
        elif near_matches:
            status = "NEAR_DUPLICATE_REVIEW"
        else:
            status = "UNIQUE_CANDIDATE"

        seen_hashes.setdefault(exact, path)
        seen_visual.append((path, visual))

    except Exception as error:
        status = "ERROR"
        issues.append(str(error))

    records.append({
        "image": str(path),
        "status": status,
        "exact_matches": " | ".join(exact_matches),
        "near_matches": " | ".join(near_matches[:10]),
        "issues": " | ".join(issues)
    })

REPORT.parent.mkdir(parents=True, exist_ok=True)

with REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "status",
            "exact_matches",
            "near_matches",
            "issues"
        ]
    )
    writer.writeheader()
    writer.writerows(records)

print("\nSCREENING RESULTS")
print("-" * 60)

for status in [
    "UNIQUE_CANDIDATE",
    "NEAR_DUPLICATE_REVIEW",
    "EXACT_DUPLICATE",
    "ERROR"
]:
    count = sum(r["status"] == status for r in records)
    print(f"{status}: {count}")

print("Unreadable reference images:", len(unreadable))
print("Report:", REPORT)
print("No files modified or deleted.")