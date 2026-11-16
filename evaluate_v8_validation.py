import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from genai.physical_obstruction_analyzer import (
    analyze_physical_obstruction,
)

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v8_validation/images")
GT_CSV = Path(
    "datasets/v8_validation/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v8_validation")
RESULTS_CSV = OUTPUT_DIR / "v8_validation_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "v8_validation_summary.json"

LABELS = [
    "raised_object",
    "flat_marking",
    "uncertain",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD GROUND TRUTH
# =====================================================

with GT_CSV.open(
    "r", newline="", encoding="utf-8"
) as f:
    ground_truth = list(csv.DictReader(f))

if len(ground_truth) != 15:
    raise ValueError(
        f"Expected 15 annotations, found {len(ground_truth)}"
    )

names = [row["image"] for row in ground_truth]

if len(names) != len(set(names)):
    raise ValueError("Duplicate image annotations found")

for row in ground_truth:
    if row["label"] not in LABELS:
        raise ValueError(
            f"Invalid ground-truth label: {row['label']}"
        )

print("\nVISIONASSIST V8 VALIDATION")
print("=" * 60)
print("Images:", len(ground_truth))
print("Crop padding: 100%")
print("Model: Moondream")
print("Ground truth: manually annotated")
print("=" * 60)


# =====================================================
# PREPARE RESULTS
# =====================================================

results = []

fieldnames = [
    "image",
    "ground_truth",
    "prediction",
    "status",
    "correct",
    "latency",
    "raw_response",
    "description",
]

def save_results():
    with RESULTS_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RUN VALIDATION
# =====================================================

for index, row in enumerate(ground_truth, start=1):

    image_name = row["image"]
    image_path = IMAGE_DIR / image_name
    expected = row["label"]

    box = [
        int(row["x1"]),
        int(row["y1"]),
        int(row["x2"]),
        int(row["y2"]),
    ]

    print(f"\n[{index}/15] {image_name}")
    print("Ground truth:", expected)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    output = analyze_physical_obstruction(
        str(image_path),
        box,
    )

    status = output.get("status", "failed")

    # Failed requests must not be counted as a
    # successful prediction of "uncertain".
    prediction = (
        output.get("physical_type", "uncertain")
        if status == "success"
        else "failed"
    )

    if prediction not in LABELS and prediction != "failed":
        prediction = "failed"
        status = "failed"

    correct = (
        status == "success"
        and prediction == expected
    )

    result = {
        "image": image_name,
        "ground_truth": expected,
        "prediction": prediction,
        "status": status,
        "correct": int(correct),
        "latency": output.get("latency", 0.0),
        "raw_response": output.get("raw_response", ""),
        "description": output.get("description", ""),
    }

    results.append(result)

    # Save after each image to preserve progress
    # if the evaluation is interrupted.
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
successful = [
    r for r in results
    if r["status"] == "success"
]

correct_count = sum(r["correct"] for r in results)
failed_count = total - len(successful)

overall_accuracy = (
    correct_count / total if total else 0
)

success_accuracy = (
    correct_count / len(successful)
    if successful else 0
)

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

# Rows = actual labels
# Columns = predicted labels
matrix = {
    actual: {
        predicted: 0
        for predicted in LABELS + ["failed"]
    }
    for actual in LABELS
}

for r in results:
    matrix[r["ground_truth"]][r["prediction"]] += 1

per_class = {}

for label in LABELS:
    support = sum(
        r["ground_truth"] == label
        for r in results
    )
    correct_class = sum(
        r["ground_truth"] == label
        and r["prediction"] == label
        and r["status"] == "success"
        for r in results
    )
    per_class[label] = {
        "support": support,
        "correct": correct_class,
        "recall": (
            correct_class / support
            if support else None
        ),
    }

summary = {
    "total_images": total,
    "successful_requests": len(successful),
    "failed_requests": failed_count,
    "correct_predictions": correct_count,
    "overall_accuracy_including_failures": round(
        overall_accuracy, 4
    ),
    "accuracy_on_successful_requests": round(
        success_accuracy, 4
    ),
    "mean_success_latency_seconds": (
        round(mean_latency, 3)
        if mean_latency is not None else None
    ),
    "median_success_latency_seconds": (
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
# DISPLAY SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("V8 VALIDATION SUMMARY")
print("=" * 60)

print("Total images:", total)
print("Successful requests:", len(successful))
print("Failed requests:", failed_count)
print("Correct predictions:", correct_count)

print(
    "Overall accuracy (including failures):",
    f"{overall_accuracy:.2%}"
)

print(
    "Accuracy on successful requests:",
    f"{success_accuracy:.2%}"
)

if mean_latency is not None:
    print(
        "Average successful-request latency:",
        f"{mean_latency:.3f} seconds"
    )

print("\nCONFUSION MATRIX")
print("Rows = Ground Truth")
print("Columns = Predictions")

header = LABELS + ["failed"]

print(
    f"{'Actual':<17}" +
    "".join(f"{x:<16}" for x in header)
)

for actual in LABELS:
    print(
        f"{actual:<17}" +
        "".join(
            f"{matrix[actual][pred]:<16}"
            for pred in header
        )
    )

print("\nPER-CLASS RECALL")

for label, metrics in per_class.items():
    recall = metrics["recall"]
    recall_text = (
        f"{recall:.2%}"
        if recall is not None else "N/A"
    )
    print(
        f"{label}: {metrics['correct']}/"
        f"{metrics['support']} = {recall_text}"
    )

print("\nResults saved:", RESULTS_CSV)
print("Summary saved:", SUMMARY_JSON)
print("=" * 60)