from pathlib import Path
from PIL import Image, ImageDraw

# ==================================================
# V16.75 - BL024 Bollard Annotation Recovery
# ==================================================

BASE = Path("datasets")

IMAGE_PATH = BASE / "v1668_yolo_export/images/BL024.jpg"
ORIGINAL_PATH = BASE / "v1668_yolo_export/labels/BL024.txt"

OUTPUT_DIR = BASE / "v1675_annotation_recovery"
LABEL_PATH = OUTPUT_DIR / "labels/BL024.txt"
PREVIEW_PATH = OUTPUT_DIR / "visuals/BL024_review.jpg"

CLASS_ID = 6  # bollard

# Approximate bounding boxes for 1280 x 960 image
# Format: (x1, y1, x2, y2)

BOXES = [
    (309, 461, 382, 601),  # Bollard 1 - leftmost
    (404, 487, 494, 660),  # Bollard 2
    (559, 529, 672, 747),  # Bollard 3
    (826, 594, 976, 890),  # Bollard 4 - rightmost
]

# ==================================================
# Step 1 - Validate input files
# ==================================================

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Image missing: {IMAGE_PATH}")

if not ORIGINAL_PATH.is_file():
    raise FileNotFoundError(
        f"Original label missing: {ORIGINAL_PATH}"
    )

if LABEL_PATH.exists() or PREVIEW_PATH.exists():
    raise FileExistsError(
        "Staged output already exists. "
        "Refusing to overwrite existing files."
    )

# ==================================================
# Step 2 - Load image
# ==================================================

with Image.open(IMAGE_PATH) as source:
    image = source.convert("RGB")

width, height = image.size

if (width, height) != (1280, 960):
    raise ValueError(
        f"Unexpected dimensions: {width} x {height}"
    )

print("=" * 60)
print("V16.75 BL024 ANNOTATION STAGING")
print("=" * 60)

print(f"Image dimensions: {width} x {height}")
print("Original annotation:")
print(ORIGINAL_PATH.read_text(encoding="utf-8").strip())

# ==================================================
# Step 3 - Convert boxes to YOLO format
# ==================================================

draw = ImageDraw.Draw(image)
lines = []

for index, (x1, y1, x2, y2) in enumerate(BOXES, start=1):

    if not (0 <= x1 < x2 <= width):
        raise ValueError(f"Invalid X coordinates: box {index}")

    if not (0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid Y coordinates: box {index}")

    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    yolo_line = (
        f"{CLASS_ID} "
        f"{x_center:.8f} "
        f"{y_center:.8f} "
        f"{box_width:.8f} "
        f"{box_height:.8f}"
    )

    lines.append(yolo_line)

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="red",
        width=4
    )

    draw.text(
        (x1, max(0, y1 - 20)),
        f"Bollard {index}",
        fill="red"
    )

    print(f"Bollard {index}: {yolo_line}")

# ==================================================
# Step 4 - Save staged annotations and preview
# ==================================================

LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)
PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

LABEL_PATH.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

image.save(PREVIEW_PATH, quality=95)

# ==================================================
# Step 5 - Summary
# ==================================================

print("\n" + "=" * 60)
print("STAGING SUMMARY")
print("=" * 60)

print("Staged annotations:", len(lines))
print("Label file:", LABEL_PATH)
print("Preview image:", PREVIEW_PATH)

print("Original YOLO export modified: NO")
print("V16.74 recovery register modified: NO")

print("STATUS: STAGED - VISUAL REVIEW REQUIRED")
