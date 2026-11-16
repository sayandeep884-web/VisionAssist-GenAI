import csv
import json
from pathlib import Path

from genai.physical_obstruction_analyzer_v91 import (
    analyze_physical_obstruction_v91
)

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v9_development/images")

ANNOTATION_FILE = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "v91_diagnostic_results.json"

TEST_IMAGES = [
    "v9_03.jpg",
    "v9_06.jpg",
    "v9_12.jpg",
    "v9_17.jpg",
]

# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    annotations = {
        row["image"]: row
        for row in csv.DictReader(file)
    }

# =====================================================
# RUN DIAGNOSTIC
# =====================================================

results = []

print("\nVISIONASSIST V9.1 DIAGNOSTIC")
print("=" * 65)

for index, filename in enumerate(TEST_IMAGES, start=1):

    annotation = annotations[filename]

    ground_truth = annotation["label"]

    box = [
        int(annotation["x1"]),
        int(annotation["y1"]),
        int(annotation["x2"]),
        int(annotation["y2"]),
    ]

    print(f"\n[{index}/4] {filename}")
    print("Ground truth:", ground_truth)

    result = analyze_physical_obstruction_v91(
        str(IMAGE_DIR / filename),
        box
    )

    prediction = result["physical_type"]

    correct = (
        result["status"] == "success"
        and prediction == ground_truth
    )

    print("Status:", result["status"])
    print("Prediction:", prediction)
    print("Correct:", correct)

    print("\nIndividual question responses:")

    for category, answer in result["answers"].items():

        raw = result["raw_responses"].get(
            category, ""
        )

        print(
            f"  {category:<16} "
            f"Parsed={str(answer):<6} "
            f"Raw={raw!r}"
        )

    print(
        f"\nLatency: {result['latency']} seconds"
    )

    if result["description"]:
        print("Error:", result["description"])

    results.append({
        "image": filename,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "correct": correct,
        **result,
    })

    # Save progress after every image.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

# =====================================================
# SUMMARY
# =====================================================

correct_count = sum(
    result["correct"]
    for result in results
)

uncertain_count = sum(
    result["prediction"] == "uncertain"
    for result in results
)

print("\n" + "=" * 65)
print("V9.1 DIAGNOSTIC SUMMARY")
print("=" * 65)

print("Images tested:", len(results))
print("Correct predictions:", correct_count)
print("Uncertain predictions:", uncertain_count)

print(
    f"Accuracy: "
    f"{correct_count / len(results) * 100:.2f}%"
)

print("\nResults saved:", OUTPUT_FILE)
print("=" * 65)