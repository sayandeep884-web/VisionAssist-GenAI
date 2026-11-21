from pathlib import Path
from PIL import Image
import pandas as pd
import cv2
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/flat_marking/road_arrow/P012.jpg"

OUTPUT = Path("runs/v1421_p012_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "42aa78bd0f7cd5abed0029a70d4c49cc5966f7667776985b5f16811d4408a504"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P012"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P012 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "road_arrow":
    raise ValueError("Incorrect subtype")

if row["status"] not in {
    "pending_visual_review",
    "pending_annotation_review"
}:
    raise ValueError("Unexpected review status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Unexpected image hash")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

with Image.open(IMAGE) as img:
    img.verify()

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("\nV14.21 - P012 ROAD ARROW ANNOTATION")
print("=" * 60)
print("Draw a box around the WHITE PAINTED ROAD ARROW.")
print("Include its curved shaft and full arrowhead.")
print("Avoid excessive road surface.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

roi = cv2.selectROI(
    "P012 - Select Road Arrow",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)

if w <= 0 or h <= 0:
    raise SystemExit("Selection cancelled. Manifest unchanged.")

x1, y1 = x, y
x2, y2 = x + w, y + h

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
    2
)

cv2.putText(
    annotated,
    "P012 - ROAD ARROW",
    (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p012_annotated.jpg"
cv2.imwrite(str(preview_path), annotated)

for key, value in zip(
    ["x1", "y1", "x2", "y2"],
    [x1, y1, x2, y2]
):
    df.loc[mask, key] = str(value)

df.loc[mask, "status"] = "pending_annotation_review"

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Original resolution:", (width, height))
print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
print("Original image unchanged.")
