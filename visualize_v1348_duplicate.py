from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

pilot_folder = Path(
    "datasets/v1338_hazard_expansion/images/"
    "ground_hazard/uneven_bricks"
)

matches = [
    p for p in pilot_folder.iterdir()
    if p.is_file()
    and p.stem == "P003"
    and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
]

if len(matches) != 1:
    raise RuntimeError("Expected exactly one P003 image")

pilot_path = matches[0]

reference_path = Path(
    "datasets/v122_balanced_frozen/images/v122_002.jpg"
)

if not reference_path.exists():
    raise FileNotFoundError(reference_path)

output_dir = Path("runs/v1348_duplicate_inspection")
output_dir.mkdir(parents=True, exist_ok=True)

CELL_W = 520
IMAGE_H = 400
TEXT_H = 70

sheet = Image.new(
    "RGB",
    (CELL_W * 2, IMAGE_H + TEXT_H),
    "white"
)

draw = ImageDraw.Draw(sheet)

items = [
    (pilot_path, "P003 - New pilot image"),
    (reference_path, "v122_002.jpg - Frozen V12"),
]

for index, (path, label) in enumerate(items):

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_size = image.size

    image.thumbnail((CELL_W - 20, IMAGE_H - 20))

    x = index * CELL_W + (CELL_W - image.width) // 2
    y = (IMAGE_H - image.height) // 2

    sheet.paste(image, (x, y))

    draw.text(
        (index * CELL_W + 10, IMAGE_H),
        label,
        fill="black"
    )

    draw.text(
        (index * CELL_W + 10, IMAGE_H + 25),
        f"Resolution: {original_size[0]}x{original_size[1]}",
        fill="black"
    )

output_path = output_dir / "duplicate_comparison.jpg"

sheet.save(output_path, quality=95)

print("\nV13.48 NEAR-DUPLICATE VISUAL INSPECTION")
print("=" * 65)

print("Pilot:", pilot_path)
print("Reference:", reference_path)
print("Contact sheet:", output_path)
print("Original images unchanged.")