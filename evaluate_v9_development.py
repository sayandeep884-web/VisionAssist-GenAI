import csv
import json
import statistics
from pathlib import Path

from genai.physical_obstruction_analyzer_v9 import (
    analyze_physical_obstruction_v9
)

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v9_development/images")

GT_CSV = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = OUTPUT_DIR / "v9_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "v9_summary.json"

LABELS = [
    "raised_object",
    "flat_marking",
    "shadow",
    "ground_hazard",
]

FIELDS = [
    "image",
    "ground_truth",
    "prediction",
    "status",
    "correct",
    "latency",
    "raw_response",
    "description",
]

# =====================================================
# LOAD AND CHECK ANNOTATIONS
# =====================================================

with GT_CSV.open(
    "r", newline="", encoding="utf-8"
) as f:
    annotations = sorted(
        csv.DictReader(f),
        key=lambda row: row["image"]
    )

if len(annotations) != 20:
    raise ValueError(
        f"Expected 20 annotations, found {len(annotations)}"
    )

names = [row["image"] for row in annotations]

if len(names) != len(set(names)):
    raise ValueError("Duplicate image annotations found")

for row in annotations:
    if row["label"] not in LABELS:
        raise ValueError(
            f"Invalid label for {row['image']}: {row['label']}"
        )

    if not (IMAGE_DIR / row["image"]).is_file():
        raise FileNotFoundError(
            IMAGE_DIR / row["image"]
        )

print("\nVISIONASSIST V9 DEVELOPMENT EXPERIMENT")
print("=" * 65)
print("Images:", len(annotations))
print("Model: moondream:latest")
print("Crop padding: 100%")
print("Categories:", ", ".join(LABELS))
print("=" * 65)

# =====================================================
# SAVE RESULTS AFTER EACH IMAGE
# =====================================================

results = []

def save_results():
    with RESULTS_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )
        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RUN CLASSIFICATION
# =====================================================

for index, row in enumerate(annotations, start=1):

    filename = row["image"]
    expected = row["label"]

    box = [
        int(row["x1"]),
        int(row["y1"]),
        int(row["x2"]),
        int(row["y2"]),
    ]

    print(f"\n[{index}/20] {filename}")
    print("Ground truth:", expected)

    output = analyze_physical_obstruction_v9(
        str(IMAGE_DIR / filename),
        box
    )

    status = output.get("status", "failed")

    prediction = (
        output.get("physical_type", "uncertain")
        if status == "success"
        else "failed"
    )

    if prediction not in LABELS:
        prediction = "failed"
        status = "failed"

    correct = (
        status == "success"
        and prediction == expected
    )

    result = {
        "image": filename,
        "ground_truth": expected,
        "prediction": prediction,
        "status": status,
        "correct": int(correct),
        "latency": output.get("latency", 0.0),
        "raw_response": output.get("raw_response", ""),
        "description": output.get("description", ""),
    }

    results.append(result)
    save_results()

    print("Prediction:", prediction)
    print("Status:", status)
    print("Correct:", correct)
    print("Latency:", result["latency"], "seconds")
    print("Raw response:", result["raw_response"])

# =====================================================
# METRICS
# =====================================================

total = len(results)
correct_count = sum(r["correct"] for r in results)

successful = [
    r for r in results
    if r["status"] == "success"
]

failed_count = total - len(successful)

accuracy = correct_count / total if total else 0

latencies = [
    float(r["latency"])
    for r in successful
]

mean_latency = (
    statistics.mean(latencies)
    if latencies else None
)

median_latency = (
    statistics.median(latencies)
    if latencies else None
)

# Rows = ground truth, columns = predictions.
matrix = {
    actual: {
        predicted: 0
        for predicted in LABELS + ["failed"]
    }
    for actual in LABELS
}

for r in results:
    matrix[r["ground_truth"]][r["prediction"]] += 1

# Failed predictions count as false negatives for
# the true category, but never as true positives.

per_class = {}

for label in LABELS:

    tp = sum(
        r["ground_truth"] == label
        and r["prediction"] == label
        for r in results
    )

    fp = sum(
        r["ground_truth"] != label
        and r["prediction"] == label
        for r in results
    )

    fn = sum(
        r["ground_truth"] == label
        and r["prediction"] != label
        for r in results
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    per_class[label] = {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "F1": round(f1, 4),
    }

macro_f1 = statistics.mean(
    metrics["F1"]
    for metrics in per_class.values()
)

summary = {
    "experiment": "V9 four-category development",
    "total_images": total,
    "successful_requests": len(successful),
    "failed_requests": failed_count,
    "correct_predictions": correct_count,
    "accuracy": round(accuracy, 4),
    "macro_F1": round(macro_f1, 4),
    "mean_latency_seconds": (
        round(mean_latency, 3)
        if mean_latency is not None else None
    ),
    "median_latency_seconds": (
        round(median_latency, 3)
        if median_latency is not None else None
    ),
    "confusion_matrix": matrix,
    "per_class": per_class,
}

with SUMMARY_JSON.open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

# =====================================================
# PRINT SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9 DEVELOPMENT SUMMARY")
print("=" * 65)

print("Total images:", total)
print("Successful requests:", len(successful))
print("Failed requests:", failed_count)
print("Correct predictions:", correct_count)
print(f"Accuracy: {accuracy:.2%}")
print(f"Macro F1: {macro_f1:.4f}")

if mean_latency is not None:
    print(
        f"Average latency: {mean_latency:.3f} seconds"
    )

print("\nCONFUSION MATRIX")
print("Rows = actual, columns = predicted")

headers = LABELS + ["failed"]

print(
    f"{'Actual':<17}"
    + "".join(f"{h:<16}" for h in headers)
)

for actual in LABELS:
    print(
        f"{actual:<17}"
        + "".join(
            f"{matrix[actual][pred]:<16}"
            for pred in headers
        )
    )

print("\nPER-CLASS METRICS")

for label, m in per_class.items():
    print(
        f"{label:<16} "
        f"P={m['precision']:.4f} "
        f"R={m['recall']:.4f} "
        f"F1={m['F1']:.4f} "
        f"TP={m['TP']} FP={m['FP']} FN={m['FN']}"
    )

print("\nResults saved:", RESULTS_CSV)
print("Summary saved:", SUMMARY_JSON)
print("=" * 65)

