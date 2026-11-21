
from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/building_shadow/P019.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1456_p019_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "8c1806c99b89154ffef9b114ca5292c29d34823768e96bcec01a414c8fad5f89"
)

print("\nV14.56 - P019 BUILDING SHADOW ANNOTATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P019"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P019 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "building_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] not in {
    "pending_visual_review",
    "pending_annotation_review"
}:
    raise ValueError("Unexpected status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image SHA-256 mismatch")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest SHA-256 mismatch")

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("Original resolution:", (width, height))
print("Select the MAIN BUILDING SHADOW on the sidewalk.")
print("Focus on the dark LEFT portion of the walking surface.")
print("Exclude the pedestrian and their shadow.")
print("Exclude bicycles and unrelated objects where possible.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Resize display for easier selection
display_width = min(width, 1200)
scale = display_width / width

display_height = round(height * scale)

display = cv2.resize(
    image,
    (display_width, display_height)
)

roi = cv2.selectROI(
    "P019 - Select Building Shadow",
    display,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)

if w <= 0 or h <= 0:
    raise SystemExit(
        "Selection cancelled. Manifest unchanged."
    )

# Convert selection to original resolution
x1 = max(0, round(x / scale))
y1 = max(0, round(y / scale))
x2 = min(width, round((x + w) / scale))
y2 = min(height, round((y + h) / scale))

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

annotated = image.copy()

cv2.rectangle(
    annotated,
    (x1, y1),
    (x2 - 1, y2 - 1),
    (0, 255, 0),
    4
)

cv2.putText(
    annotated,
    "P019 - BUILDING SHADOW",
    (20, 45),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.1,
    (0, 255, 0),
    3
)

preview_path = OUTPUT / "p019_annotated.jpg"

if not cv2.imwrite(str(preview_path), annotated):
    raise RuntimeError("Unable to save annotation preview")

for key, value in zip(
    ["x1", "y1", "x2", "y2"],
    [x1, y1, x2, y2]
):
    df.loc[mask, key] = str(value)

df.loc[mask, "status"] = "pending_annotation_review"

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
print("Original image unchanged.")
