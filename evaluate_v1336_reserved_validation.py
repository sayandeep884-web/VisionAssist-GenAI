from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)

SOURCE = Path("runs/v1332_mobilenet_features")
OUTPUT = Path("runs/v1336_reserved_validation")
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]


def main():

    X = np.load(SOURCE / "embeddings.npy")
    metadata = pd.read_csv(SOURCE / "metadata.csv")

    assert X.shape == (23, 576)
    assert len(metadata) == 23
    assert np.isfinite(X).all()

    train_mask = (
        metadata["split"] == "train"
    ).to_numpy()

    val_mask = (
        metadata["split"] == "validation"
    ).to_numpy()

    assert train_mask.sum() == 19
    assert val_mask.sum() == 4

    X_train = X[train_mask]
    X_val = X[val_mask]

    y_train = metadata.loc[
        train_mask, "label"
    ].to_numpy()

    y_val = metadata.loc[
        val_mask, "label"
    ].to_numpy()

    assert set(y_train) == set(CLASSES)
    assert set(y_val) == set(CLASSES)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.01,
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    results = metadata.loc[
        val_mask, ["image", "label"]
    ].copy().reset_index(drop=True)

    results["predicted"] = predictions
    results["correct"] = (
        results["label"] == results["predicted"]
    )

    accuracy = accuracy_score(
        y_val, predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val, predictions
    )

    print("\nV13.36 RESERVED VALIDATION")
    print("=" * 70)

    print("Training examples:", len(y_train))
    print("Validation examples:", len(y_val))

    print("\nINDIVIDUAL PREDICTIONS")
    print("=" * 70)

    print(results.to_string(index=False))

    print("\nVALIDATION METRICS")
    print("=" * 70)

    print(
        "Correct:",
        int(results["correct"].sum()),
        "/",
        len(results),
    )

    print("Accuracy:", round(accuracy, 4))
    print(
        "Balanced accuracy:",
        round(balanced_accuracy, 4),
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=CLASSES,
    )

    print("\nCONFUSION MATRIX")

    print(
        pd.DataFrame(
            matrix,
            index=CLASSES,
            columns=CLASSES,
        ).to_string()
    )

    results.to_csv(
        OUTPUT / "validation_predictions.csv",
        index=False,
    )

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()