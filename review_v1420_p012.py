from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/road_arrow/P012.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1420_p012_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "42aa78bd0f7cd5abed0029a70d4c49cc5966f7667776985b5f16811d4408a504"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P012"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P012 record")

row = rows.iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "road_arrow":
    raise ValueError("Incorrect subtype")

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
    raise ValueError("Unexpected image hash")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

# Enlarge preview only; original remains unchanged
preview = ImageOps.contain(
    original,
    (960, 720)
)

canvas = Image.new("RGB", (1050, 850), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.20 - P012 ROAD ARROW VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    ((1050 - preview.width) // 2, 80)
)

preview_path = OUTPUT / "p012_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV14.20 - P012 ROAD ARROW VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
