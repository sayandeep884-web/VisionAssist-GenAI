from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path("datasets/v1324_hazard_crops")
OUTPUT = Path("runs/v1325_crop_inspection")
OUTPUT.mkdir(parents=True, exist_ok=True)

CELL_W = 260
CELL_H = 240
IMAGE_H = 190

CATEGORIES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]


def make_tile(row):
    image = cv2.imread(str(row.crop_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read: {row.crop_path}"
        )

    h, w = image.shape[:2]

    scale = min(
        (CELL_W - 20) / w,
        IMAGE_H / h
    )

    resized = cv2.resize(
        image,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale))
        )
    )

    tile = np.full(
        (CELL_H, CELL_W, 3),
        245,
        dtype=np.uint8
    )

    x = (CELL_W - resized.shape[1]) // 2
    y = (IMAGE_H - resized.shape[0]) // 2

    tile[
        y:y + resized.shape[0],
        x:x + resized.shape[1]
    ] = resized

    filename = str(row.image)

    if len(filename) > 32:
        filename = filename[:29] + "..."

    cv2.putText(
        tile,
        filename,
        (8, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (0, 0, 0),
        1
    )

    cv2.putText(
        tile,
        row.split,
        (8, 229),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (60, 60, 60),
        1
    )

    return tile


def main():
    df = pd.read_csv(ROOT / "crop_manifest.csv")

    sheets = []

    for category in CATEGORIES:
        subset = df[df["label"] == category].copy()

        subset["split_order"] = subset["split"].map({
            "train": 0,
            "validation": 1
        })

        subset = subset.sort_values(
            ["split_order", "image"]
        )

        tiles = [
            make_tile(row)
            for row in subset.itertuples(index=False)
        ]

        while len(tiles) < 6:
            tiles.append(
                np.full(
                    (CELL_H, CELL_W, 3),
                    245,
                    dtype=np.uint8
                )
            )

        category_sheet = np.vstack([
            np.hstack(tiles[:3]),
            np.hstack(tiles[3:6])
        ])

        header = np.full(
            (45, CELL_W * 3, 3),
            225,
            dtype=np.uint8
        )

        cv2.putText(
            header,
            category.upper(),
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

        sheets.append(
            np.vstack([header, category_sheet])
        )

    contact_sheet = np.vstack(sheets)

    destination = OUTPUT / "contact_sheet.jpg"

    if not cv2.imwrite(str(destination), contact_sheet):
        raise RuntimeError("Could not save contact sheet")

    print("\nV13.25 CROP INSPECTION")
    print("=" * 60)
    print("Crops visualized:", len(df))
    print("Contact sheet:", destination)
    print("Image dimensions:", contact_sheet.shape[1], "x", contact_sheet.shape[0])


if __name__ == "__main__":
    main()