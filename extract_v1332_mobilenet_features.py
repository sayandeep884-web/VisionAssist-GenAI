from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)


SOURCE = Path(
    "datasets/v1324_hazard_crops/crop_manifest.csv"
)

OUTPUT = Path("runs/v1332_mobilenet_features")
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    print("\nV13.32 MOBILENET FEATURE EXTRACTION")
    print("=" * 70)

    torch.set_num_threads(4)

    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(
        weights=weights
    )

    model.classifier = torch.nn.Identity()

    model.eval()
    model.to("cpu")

    transform = weights.transforms()

    manifest = pd.read_csv(SOURCE)

    embeddings = []
    records = []

    for row in manifest.itertuples(index=False):

        path = Path(row.crop_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as img:
            image = img.convert("RGB")

        tensor = transform(image).unsqueeze(0)

        with torch.inference_mode():
            features = model(tensor)

        vector = (
            features.squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        if vector.shape != (576,):
            raise RuntimeError(
                f"Unexpected feature shape: {vector.shape}"
            )

        if not np.isfinite(vector).all():
            raise RuntimeError(
                f"Invalid features: {row.image}"
            )

        embeddings.append(vector)

        records.append({
            "image": row.image,
            "split": row.split,
            "label": row.label,
            "crop_path": str(path),
        })

        print(
            f"{len(embeddings):02d} | "
            f"{row.split:10s} | "
            f"{row.label:15s} | "
            f"{row.image}"
        )

    X = np.stack(embeddings)

    metadata = pd.DataFrame(records)

    assert X.shape == (23, 576), X.shape

    assert (
        (metadata["split"] == "train").sum()
        == 19
    )

    assert (
        (metadata["split"] == "validation").sum()
        == 4
    )

    np.save(
        OUTPUT / "embeddings.npy",
        X
    )

    metadata.to_csv(
        OUTPUT / "metadata.csv",
        index=False
    )

    print("\nFEATURE EXTRACTION SUMMARY")
    print("=" * 70)

    print("Total images:", len(metadata))
    print("Embedding shape:", X.shape)

    print("\nSplit distribution:")
    print(
        metadata["split"]
        .value_counts()
        .to_string()
    )

    print("\nCategory distribution:")
    print(
        pd.crosstab(
            metadata["label"],
            metadata["split"]
        ).to_string()
    )

    print("\nAll features finite:", np.isfinite(X).all())

    print("\nSaved files:")
    print(OUTPUT / "embeddings.npy")
    print(OUTPUT / "metadata.csv")


if __name__ == "__main__":
    main()
