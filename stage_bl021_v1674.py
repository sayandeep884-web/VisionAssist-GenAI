from pathlib import Path
from PIL import Image

IMAGE = Path("datasets/v1668_yolo_export/images/BL021.jpg")
ORIGINAL = Path("datasets/v1668_yolo_export/labels/BL021.txt")
OUTPUT = Path("datasets/v1674_annotation_recovery/labels/BL021.txt")

CLASS_ID = 6

# Coordinates estimated from visual inspection.
BOXES = [
    (202, 845, 235, 1041),   # Left bollard
    (919, 839, 945, 1056),   # Right bollard
]

if not IMAGE.is_file() or not ORIGINAL.is_file():
    raise FileNotFoundError("Original image or label missing")

with Image.open(IMAGE) as img:
    width, height = img.size

print(f"Image dimensions: {width} x {height}")
print("Original label:")
print(ORIGINAL.read_text(encoding="utf-8").strip())

# Coordinates were estimated for a 1056x1408 image.
if (width, height) != (1280, 1707):
    raise ValueError(
        "Image dimensions differ from the reviewed image. "
        "Do not apply these coordinates."
    )

lines = []

for x1, y1, x2, y2 in BOXES:
    if not (0 <= x1 < x2 <= width):
        raise ValueError("Invalid horizontal box coordinates")

    if not (0 <= y1 < y2 <= height):
        raise ValueError("Invalid vertical box coordinates")

    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    lines.append(
        f"{CLASS_ID} "
        f"{x_center:.8f} "
        f"{y_center:.8f} "
        f"{box_width:.8f} "
        f"{box_height:.8f}"
    )

if OUTPUT.exists():
    raise FileExistsError(
        f"Staged annotation already exists: {OUTPUT}"
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\nProposed corrected labels:")
for line in lines:
    print(line)

print("\nStaged file:", OUTPUT)
print("Original YOLO annotation modified: NO")
print("Status: STAGED — VISUAL VALIDATION REQUIRED")