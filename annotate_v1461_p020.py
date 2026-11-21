from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/vehicle_shadow/P020.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1461_p020_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "ba520d9f50099f7412959a83bc796931"
    "36fd97f667f30622a0ead1b49750c35b"
)

print("\nV14.61 - P020 VEHICLE SHADOW ANNOTATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P020"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P020 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "vehicle_shadow":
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

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("Original resolution:", (width, height))
print("Select the large CABLE-CAR SHADOW.")
print("Focus on the dark rounded region in the center-right.")
print("Exclude human shadows on the left.")
print("Avoid railing shadows where possible.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Resize for selection
display_width = min(width, 1200)
scale = display_width / width
display_height = round(height * scale)

display = cv2.resize(
    image,
    (display_width, display_height)
)

roi = cv2.selectROI(
    "P020 - Select Vehicle Shadow",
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

# Convert ROI to original coordinates
x1 = max(0, round(x / scale))
y1 = max(0, round(y / scale))
x2 = min(width, round((x + w) / scale))
y2 = min(height, round((y + h) / scale))

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

# Generate annotated preview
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
    "P020 - VEHICLE SHADOW",
    (20, 45),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.1,
    (0, 255, 0),
    3
)

preview_path = OUTPUT / "p020_annotated.jpg"

if not cv2.imwrite(str(preview_path), annotated):
    raise RuntimeError("Unable to save annotation preview")

# Update P020 only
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
