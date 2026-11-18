from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    LeaveOneOut,
    cross_val_predict,
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


SOURCE = Path("runs/v1332_mobilenet_features")
OUTPUT = Path("runs/v1333_mobilenet_classifier")

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]


def main():

    print("\nV13.33 MOBILENET CLASSIFIER EVALUATION")
    print("=" * 70)

    embeddings = np.load(
        SOURCE / "embeddings.npy"
    )

    metadata = pd.read_csv(
        SOURCE / "metadata.csv"
    )

    assert len(embeddings) == len(metadata)
    assert embeddings.shape[1] == 576

    train_mask = (
        metadata["split"] == "train"
    ).to_numpy()

    X_train = embeddings[train_mask]

    train = metadata.loc[train_mask].reset_index(
        drop=True
    )

    y_train = train["label"].to_numpy()

    assert X_train.shape == (19, 576)
    assert len(set(y_train)) == 4
    assert np.isfinite(X_train).all()

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.01,
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
    )

    predictions = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=LeaveOneOut(),
        n_jobs=1,
    )

    accuracy = accuracy_score(
        y_train,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_train,
        predictions,
    )

    print("\nRESULTS")
    print("=" * 70)

    print("Training images:", len(X_train))
    print("Embedding dimensions:", X_train.shape[1])

    print("Correct predictions:", int(
        np.sum(y_train == predictions)
    ))

    print("Accuracy:", round(accuracy, 4))
    print(
        "Balanced accuracy:",
        round(balanced_accuracy, 4),
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_train,
            predictions,
            labels=CLASSES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_train,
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

    results = train[[
        "image",
        "label",
    ]].copy()

    results["predicted"] = predictions
    results["correct"] = (
        results["label"] == results["predicted"]
    )

    results.to_csv(
        OUTPUT / "loocv_predictions.csv",
        index=False,
    )

    summary = pd.DataFrame([{
        "model": "mobilenet_logistic_regression",
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "correct": int(np.sum(y_train == predictions)),
        "total": len(y_train),
    }])

    summary.to_csv(
        OUTPUT / "model_summary.csv",
        index=False,
    )

    print("\nV13.28 COMPARISON")
    print("=" * 70)

    print("Handcrafted Logistic Regression: 0.1579")
    print("Handcrafted Random Forest:       0.0526")
    print(
        "MobileNet Logistic Regression:  ",
        round(accuracy, 4),
    )

    print("\nValidation images were not used.")
    print("Frozen V12 dataset was not used.")

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
