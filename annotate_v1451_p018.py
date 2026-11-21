from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/pole_shadow/P018.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1451_p018_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "506a69d6f2f784198195600f25a9026b188f45b02a261b53be837803e25a47c1"
)

print("\nV14.51 - P018 POLE SHADOW ANNOTATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P018"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P018 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "pole_shadow":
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
print("Select the STREETLAMP SHADOW on the right.")
print("Include the lamp head, bracket, and vertical pole shadow.")
print("Exclude the unrelated dark wall shadow on the left.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

roi = cv2.selectROI(
    "P018 - Select Pole Shadow",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)

if w <= 0 or h <= 0:
    raise SystemExit(
        "Selection cancelled. Manifest unchanged."
    )

x1 = max(0, x)
y1 = max(0, y)
x2 = min(width, x + w)
y2 = min(height, y + h)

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
    3
)

cv2.putText(
    annotated,
    "P018 - POLE SHADOW",
    (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p018_annotated.jpg"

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
