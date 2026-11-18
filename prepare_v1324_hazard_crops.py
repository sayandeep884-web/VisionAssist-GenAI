from pathlib import Path

import cv2
import pandas as pd


SOURCE = Path(
    "datasets/v1322_hazard_development/development_manifest.csv"
)

OUTPUT = Path("datasets/v1324_hazard_crops")


def main():

    df = pd.read_csv(SOURCE)

    eligible = df[df["status"] == "eligible"].copy()

    records = []

    for row in eligible.itertuples(index=False):

        image = cv2.imread(row.image_path)

        if image is None:
            raise RuntimeError(
                f"Cannot read: {row.image_path}"
            )

        height, width = image.shape[:2]

        x1, y1, x2, y2 = map(
            int,
            [row.x1, row.y1, row.x2, row.y2]
        )

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                f"Invalid annotation: {row.image}"
            )

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            raise RuntimeError(
                f"Empty crop: {row.image}"
            )

        destination = (
            OUTPUT
            / row.split
            / row.label
            / f"{Path(row.image).stem}.png"
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        success = cv2.imwrite(
            str(destination),
            crop
        )

        if not success:
            raise RuntimeError(
                f"Cannot save: {destination}"
            )

        records.append({
            "image": row.image,
            "split": row.split,
            "label": row.label,
            "crop_path": str(destination),
            "crop_width": crop.shape[1],
            "crop_height": crop.shape[0],
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT / "crop_manifest.csv",
        index=False
    )

    print("\nV13.24 HAZARD CROP PREPARATION")
    print("=" * 65)

    print("Total crops:", len(result))

    print("\nCROPS BY SPLIT AND CATEGORY")

    print(
        result.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nCROP DIMENSIONS")

    print(
        result[
            ["crop_width", "crop_height"]
        ].describe().round(2).to_string()
    )

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()