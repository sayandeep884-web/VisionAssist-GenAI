from pathlib import Path
from PIL import Image, ImageDraw

BASE = Path("datasets")
IMAGE_PATH = BASE / "v1668_yolo_export/images/P010.jpg"
OUTPUT_DIR = BASE / "v1686_annotation_recovery"

LABEL_PATH = OUTPUT_DIR / "labels/P010.txt"
PREVIEW_PATH = OUTPUT_DIR / "visuals/P010_review.jpg"

CLASS_ID = 7

# Preliminary boxes, ordered from nearest to farthest.
# Pixel coordinates: left, top, right, bottom.
CHAIRS = [
    (81, 401, 305, 625),
    (171, 376, 356, 555),
    (247, 362, 398, 526),
    (334, 340, 431, 432),
    (365, 336, 447, 418),
    (386, 334, 464, 406),
]

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)

if LABEL_PATH.exists() or PREVIEW_PATH.exists():
    raise FileExistsError(
        "V16.86 outputs already exist; refusing to overwrite."
    )

with Image.open(IMAGE_PATH) as im:
    image = im.convert("RGB")

width, height = image.size

if (width, height) != (960, 720):
    raise ValueError(f"Unexpected dimensions: {width}x{height}")

draw = ImageDraw.Draw(image)
labels = []

for index, (x1, y1, x2, y2) in enumerate(CHAIRS, 1):
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box for chair {index}")

    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    labels.append(
        f"{CLASS_ID} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"
    )

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="yellow",
        width=3
    )
    draw.text(
        (x1, max(0, y1 - 16)),
        f"Chair {index}",
        fill="yellow"
    )

LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)
PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

LABEL_PATH.write_text(
    "\n".join(labels) + "\n",
    encoding="utf-8"
)
image.save(PREVIEW_PATH, quality=95)

print("V16.86 P010 staging complete")
print("Image size:", image.size)
print("Chair annotations:", len(labels))
print("Label:", LABEL_PATH)
print("Preview:", PREVIEW_PATH)
print("Status: STAGED - VISUAL REVIEW REQUIRED")
print("Original export unchanged")
print("Previous recovery versions unchanged")
