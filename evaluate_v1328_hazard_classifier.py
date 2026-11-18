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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


SOURCE = Path("runs/v1327_hazard_features/features.csv")
OUTPUT = Path("runs/v1328_hazard_classifier")
OUTPUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "edge_density",
    "contrast",
    "brightness",
    "texture",
    "saturation",
]

CLASSES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]


def main():

    df = pd.read_csv(SOURCE)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()

    assert len(train) == 19
    assert len(validation) == 4

    X = train[FEATURES]
    y = train["label"]

    assert np.isfinite(X.to_numpy()).all()

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
    }

    loo = LeaveOneOut()

    summary = []
    predictions = []

    for name, model in models.items():

        predicted = cross_val_predict(
            model,
            X,
            y,
            cv=loo,
            n_jobs=1,
        )

        accuracy = accuracy_score(y, predicted)

        balanced_accuracy = balanced_accuracy_score(
            y, predicted
        )

        summary.append({
            "model": name,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "correct": int(np.sum(y.to_numpy() == predicted)),
            "total": len(y),
        })

        for image, actual, prediction in zip(
            train["image"],
            y,
            predicted,
        ):
            predictions.append({
                "model": name,
                "image": image,
                "actual": actual,
                "predicted": prediction,
                "correct": actual == prediction,
            })

        print(f"\nMODEL: {name}")
        print("=" * 70)

        print("Accuracy:", round(accuracy, 4))
        print(
            "Balanced accuracy:",
            round(balanced_accuracy, 4),
        )

        print("\nClassification report:")

        print(
            classification_report(
                y,
                predicted,
                labels=CLASSES,
                zero_division=0,
            )
        )

        print("Confusion matrix:")
        print(
            pd.DataFrame(
                confusion_matrix(
                    y,
                    predicted,
                    labels=CLASSES,
                ),
                index=CLASSES,
                columns=CLASSES,
            ).to_string()
        )

    summary_df = pd.DataFrame(summary)
    predictions_df = pd.DataFrame(predictions)

    summary_df.to_csv(
        OUTPUT / "model_summary.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT / "loocv_predictions.csv",
        index=False,
    )

    print("\nV13.28 MODEL COMPARISON")
    print("=" * 70)

    print(summary_df.round(4).to_string(index=False))

    print("\nValidation images were not used.")
    print("Frozen V12 dataset was not used.")
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()