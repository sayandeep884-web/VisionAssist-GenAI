from pathlib import Path
from PIL import Image, ImageDraw
import math

# ==========================================
# V16.85 - P010 CHAIR ANNOTATION RECOVERY
# ==========================================

BASE = Path("datasets")

IMAGE_PATH = BASE / "v1668_yolo_export/images/P010.jpg"
ORIGINAL_PATH = BASE / "v1668_yolo_export/labels/P010.txt"

OUTPUT_DIR = BASE / "v1685_annotation_recovery"
LABEL_PATH = OUTPUT_DIR / "labels/P010.txt"
PREVIEW_PATH = OUTPUT_DIR / "visuals/P010_review.jpg"

CLASS_ID = 7

# Preliminary bounding boxes for three additional chairs.
# Coordinates: (left, top, right, bottom)
# These must be visually reviewed before acceptance.
NEW_BOXES = [
    (174, 377, 333, 555),  # Chair 2
    (249, 362, 397, 497),  # Chair 3
    (340, 335, 462, 430),  # Chair 4
]

# ==========================================
# 1. VERIFY INPUT FILES
# ==========================================

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)

if not ORIGINAL_PATH.is_file():
    raise FileNotFoundError(ORIGINAL_PATH)

if LABEL_PATH.exists() or PREVIEW_PATH.exists():
    raise FileExistsError(
        "Staged output already exists. Refusing to overwrite."
    )

# ==========================================
# 2. LOAD IMAGE
# ==========================================

with Image.open(IMAGE_PATH) as source:
    image = source.convert("RGB")

width, height = image.size

if (width, height) != (960, 720):
    raise ValueError(
        f"Unexpected image dimensions: {width}x{height}"
    )

# ==========================================
# 3. READ ORIGINAL ANNOTATION
# ==========================================

original_lines = [
    line.strip()
    for line in ORIGINAL_PATH.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(original_lines) != 1:
    raise ValueError(
        "Expected exactly one original annotation"
    )

parts = original_lines[0].split()

if len(parts) != 5 or int(parts[0]) != CLASS_ID:
    raise ValueError(
        "Invalid original chair annotation"
    )

xc, yc, bw, bh = map(float, parts[1:])

if not all(
    math.isfinite(v)
    for v in (xc, yc, bw, bh)
):
    raise ValueError(
        "Non-finite original coordinates"
    )

if not (
    bw > 0
    and bh > 0
    and xc - bw / 2 >= 0
    and xc + bw / 2 <= 1
    and yc - bh / 2 >= 0
    and yc + bh / 2 <= 1
):
    raise ValueError(
        "Original bounding box outside image"
    )

# ==========================================
# 4. ADD NEW CHAIR ANNOTATIONS
# ==========================================

lines = [original_lines[0]]

for index, (x1, y1, x2, y2) in enumerate(
    NEW_BOXES, 2
):
    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid coordinates for chair {index}"
        )

    new_xc = ((x1 + x2) / 2) / width
    new_yc = ((y1 + y2) / 2) / height
    new_bw = (x2 - x1) / width
    new_bh = (y2 - y1) / height

    lines.append(
        f"{CLASS_ID} "
        f"{new_xc:.8f} {new_yc:.8f} "
        f"{new_bw:.8f} {new_bh:.8f}"
    )

# ==========================================
# 5. DRAW ANNOTATION PREVIEW
# ==========================================

draw = ImageDraw.Draw(image)

for index, line in enumerate(lines, 1):
    parts = line.split()

    cx, cy, w, h = map(float, parts[1:])

    x1 = round((cx - w / 2) * width)
    y1 = round((cy - h / 2) * height)
    x2 = round((cx + w / 2) * width)
    y2 = round((cy + h / 2) * height)

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="red",
        width=4
    )

    draw.text(
        (x1, max(0, y1 - 18)),
        f"Chair {index}",
        fill="red"
    )

# ==========================================
# 6. SAVE STAGED OUTPUTS
# ==========================================

LABEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

PREVIEW_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

LABEL_PATH.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

image.save(
    PREVIEW_PATH,
    quality=95
)

# ==========================================
# 7. PRINT RESULTS
# ==========================================

print("=" * 60)
print("V16.85 P010 ANNOTATION STAGING")
print("=" * 60)

print("Image dimensions:", width, "x", height)
print("Original annotations:", len(original_lines))
print("Staged annotations:", len(lines))

print("\nYOLO labels:")

for line in lines:
    print(line)

print("\nLabel:", LABEL_PATH)
print("Preview:", PREVIEW_PATH)

print("\nOriginal YOLO export modified: NO")
print("V16.83 recovery register modified: NO")

print("\nSTATUS: STAGED - VISUAL REVIEW REQUIRED")
