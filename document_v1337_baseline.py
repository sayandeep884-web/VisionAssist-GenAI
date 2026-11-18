from pathlib import Path
import json
import pandas as pd
import torch
import torchvision
import sklearn

OUTPUT = Path("runs/v1337_frozen_baseline")
OUTPUT.mkdir(parents=True, exist_ok=True)

loocv = pd.read_csv(
    "runs/v1333_mobilenet_classifier/model_summary.csv"
)

validation = pd.read_csv(
    "runs/v1336_reserved_validation/validation_predictions.csv"
)

assert len(validation) == 4

baseline = {
    "experiment": "V13.37",
    "status": "experimental_baseline_frozen",
    "task": "Four-category annotated-crop classification",
    "categories": [
        "ground_hazard",
        "raised_object",
        "flat_marking",
        "shadow",
    ],
    "feature_extractor": {
        "architecture": "MobileNetV3-Small",
        "weights": "IMAGENET1K_V1",
        "pretrained": True,
        "frozen": True,
        "embedding_dimensions": 576,
    },
    "classifier": {
        "algorithm": "LogisticRegression",
        "C": 0.01,
        "max_iter": 3000,
        "class_weight": "balanced",
        "random_state": 42,
        "preprocessing": "StandardScaler",
    },
    "dataset": {
        "training_images": 19,
        "validation_images": 4,
        "frozen_v12_images_used": 0,
    },
    "evaluation": {
        "loocv_accuracy": float(
            loocv.iloc[0]["accuracy"]
        ),
        "loocv_balanced_accuracy": float(
            loocv.iloc[0]["balanced_accuracy"]
        ),
        "validation_accuracy": float(
            validation["correct"].mean()
        ),
        "validation_correct": int(
            validation["correct"].sum()
        ),
    },
    "environment": {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__,
        "device": "cpu",
    },
    "limitations": [
        "Only 19 training images",
        "Only four validation images",
        "Manual ground-truth crops used",
        "No full-frame hazard localization evaluation",
        "No real-world navigation safety validation",
        "Validation set has already been evaluated",
    ],
    "deployment_status": "research_only",
}

path = OUTPUT / "baseline_manifest.json"

with open(path, "w", encoding="utf-8") as f:
    json.dump(baseline, f, indent=4)

print("\nV13.37 EXPERIMENTAL BASELINE")
print("=" * 70)
print("LOOCV accuracy:",
      round(baseline["evaluation"]["loocv_accuracy"], 4))
print("Validation accuracy:",
      round(baseline["evaluation"]["validation_accuracy"], 4))
print("Deployment status: research_only")
print("Manifest saved:", path)
