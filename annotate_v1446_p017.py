from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/tree_shadow/P017.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1446_p017_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "456bcc2a3c17bb68519cf46a407b119dc0657e6668d21fbd07f9511a61a08c63"
)

print("\nV14.46 - P017 TREE SHADOW ANNOTATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P017"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P017 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "tree_shadow":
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
    raise ValueError("Image hash mismatch")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("Original resolution:", (width, height))
print("Select the prominent TREE SHADOW on the walkway.")
print("Focus on the lower-right foreground.")
print("Include the main connected shadow region.")
print("Exclude trees, grass, and unrelated objects.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Resize image for display
max_width = 1000
max_height = 750

scale = min(
    max_width / width,
    max_height / height,
    1.0
)

display = cv2.resize(
    image,
    (
        round(width * scale),
        round(height * scale)
    )
)

roi = cv2.selectROI(
    "P017 - Select Tree Shadow",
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

x1 = round(x / scale)
y1 = round(y / scale)
x2 = round((x + w) / scale)
y2 = round((y + h) / scale)

x1 = max(0, min(x1, width))
x2 = max(0, min(x2, width))
y1 = max(0, min(y1, height))
y2 = max(0, min(y2, height))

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
    "P017 - TREE SHADOW",
    (15, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p017_annotated.jpg"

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
