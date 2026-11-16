
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import math

BASE = Path("datasets/v122_independent_test")
SOURCE = BASE / "recovered_candidates"
OUTPUT = BASE / "review_sheets"

OUTPUT.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

COLUMNS = 4
CELL_WIDTH = 320
CELL_HEIGHT = 270
IMAGE_HEIGHT = 235
PER_PAGE = 16


def main():
    images = sorted(
        p for p in SOURCE.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    print("\nV12.2 RECOVERED IMAGE REVIEW")
    print("=" * 45)
    print("Images found:", len(images))

    if not images:
        print("No images found. Check recovered_candidates.")
        return

    for start in range(0, len(images), PER_PAGE):
        batch = images[start:start + PER_PAGE]
        page = start // PER_PAGE + 1

        rows = math.ceil(len(batch) / COLUMNS)

        sheet = Image.new(
            "RGB",
            (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
            "white",
        )

        draw = ImageDraw.Draw(sheet)

        for index, path in enumerate(batch):
            col = index % COLUMNS
            row = index // COLUMNS

            x = col * CELL_WIDTH
            y = row * CELL_HEIGHT

            try:
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img)
                    img = img.convert("RGB")
                    img.thumbnail(
                        (CELL_WIDTH - 16, IMAGE_HEIGHT - 12)
                    )

                    px = x + (CELL_WIDTH - img.width) // 2
                    py = y + (IMAGE_HEIGHT - img.height) // 2

                    sheet.paste(img, (px, py))

            except Exception as error:
                print("[ERROR]", path.name, error)

            draw.text(
                (x + 10, y + IMAGE_HEIGHT + 8),
                path.name,
                fill="black",
            )

        output_path = OUTPUT / (
            f"recovered_review_{page:02d}.jpg"
        )

        sheet.save(output_path, quality=92)
        print("[SAVED]", output_path)

    print("\nReview sheets generated successfully.")


if __name__ == "__main__":
    main()