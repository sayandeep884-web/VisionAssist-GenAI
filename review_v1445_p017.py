from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/tree_shadow/P017.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1445_p017_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "456bcc2a3c17bb68519cf46a407b119dc0657e6668d21fbd07f9511a61a08c63"
)

print("\nV14.45 - P017 TREE SHADOW VISUAL REVIEW")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

rows = df[df["image_id"] == "P017"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P017 record")

row = rows.iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "tree_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected review status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image hash mismatch")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

# Resize preview only; original stays unchanged
preview = ImageOps.contain(
    original,
    (1100, 800)
)

canvas_width = max(1150, preview.width + 50)
canvas_height = preview.height + 110

canvas = Image.new(
    "RGB",
    (canvas_width, canvas_height),
    "white"
)

draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.45 - P017 TREE SHADOW VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    (
        (canvas_width - preview.width) // 2,
        85
    )
)

preview_path = OUTPUT / "p017_visual_review.jpg"

canvas.save(preview_path, quality=95)

print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
