from pathlib import Path

import cv2
import numpy as np
import pandas as pd


SOURCE = Path(
    "datasets/v1324_hazard_crops/crop_manifest.csv"
)

OUTPUT = Path("runs/v1327_hazard_features")
OUTPUT.mkdir(parents=True, exist_ok=True)


def extract_visual_features(image):

    # Normalize resolution for feature extraction.
    image = cv2.resize(
        image,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    edge_density = (
        np.count_nonzero(edges) / edges.size
    )

    contrast = (
        np.std(gray) / 255.0
    )

    brightness = (
        np.mean(gray) / 255.0
    )

    texture = (
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    saturation = (
        np.mean(hsv[:, :, 1]) / 255.0
    )

    return {
        "edge_density": float(edge_density),
        "contrast": float(contrast),
        "brightness": float(brightness),
        "texture": float(texture),
        "saturation": float(saturation),
    }


def main():

    df = pd.read_csv(SOURCE)

    records = []

    for row in df.itertuples(index=False):

        image = cv2.imread(
            str(row.crop_path)
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read: {row.crop_path}"
            )

        features = extract_visual_features(image)

        records.append({
            "image": row.image,
            "split": row.split,
            "label": row.label,
            **features,
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT / "features.csv",
        index=False
    )

    print("\nV13.27 VISUAL FEATURE EXTRACTION")
    print("=" * 75)

    print("Total images:", len(result))

    feature_columns = [
        "edge_density",
        "contrast",
        "brightness",
        "texture",
        "saturation",
    ]

    print("\nCATEGORY-WISE MEAN FEATURES")
    print("=" * 75)

    summary = (
        result.groupby("label")[feature_columns]
        .mean()
    )

    print(summary.round(4).to_string())

    print("\nFEATURE RANGES")
    print("=" * 75)

    print(
        result[feature_columns]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nSaved to:", OUTPUT / "features.csv")


if __name__ == "__main__":
    main()
