import csv
import time
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation import make_navigation_decision


IMAGE_DIR = Path("datasets/coco_eval/images/val")
OUTPUT_FILE = Path("runs/class_navigation_comparison.csv")

# Low global threshold: collect candidate detections.
GLOBAL_CONFIDENCE = 0.01

# Baseline: every class uses 0.50.
BASELINE_THRESHOLD = 0.50

# Experimental class-specific thresholds.
CLASS_THRESHOLDS = {
    "person": 0.35,
    "chair": 0.25,
    "backpack": 0.30,
    "suitcase": 0.30,
    "bottle": 0.30,
    "couch": 0.30,
}


def filter_detections(detections, experiment):

    filtered = []

    for detection in detections:

        class_name = detection["object"].lower()
        confidence = float(detection["confidence"])

        if experiment == "baseline":
            threshold = BASELINE_THRESHOLD
        else:
            threshold = CLASS_THRESHOLDS.get(
                class_name,
                BASELINE_THRESHOLD
            )

        if confidence >= threshold:
            filtered.append(detection)

    return filtered


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image_paths = sorted(
        list(IMAGE_DIR.glob("*.jpg")) +
        list(IMAGE_DIR.glob("*.jpeg")) +
        list(IMAGE_DIR.glob("*.png"))
    )

    if not image_paths:
        print("No evaluation images found.")
        return

    print(f"Images found: {len(image_paths)}")

    rows = []

    direction_changes = 0
    urgency_changes = 0
    closest_object_changes = 0

    baseline_zero = 0
    custom_zero = 0

    for index, image_path in enumerate(image_paths, 1):

        print(
            f"\nImage {index}/{len(image_paths)}: "
            f"{image_path.name}"
        )

        # MiDaS runs once per image.
        depth_map = estimate_depth(str(image_path))

        # YOLO also runs once per image.
        start = time.perf_counter()

        raw_detections = detect_objects(
            str(image_path),
            confidence=GLOBAL_CONFIDENCE
        )

        yolo_time = time.perf_counter() - start

        # Create both configurations from identical predictions.
        baseline_detections = filter_detections(
            raw_detections,
            "baseline"
        )

        custom_detections = filter_detections(
            raw_detections,
            "custom"
        )

        configurations = {
            "baseline_0.50": baseline_detections,
            "class_specific": custom_detections
        }

        decisions = {}

        for config_name, detections in configurations.items():

            navigation = make_navigation_decision(
                detections,
                depth_map
            )

            decisions[config_name] = navigation

            closest = navigation.get("closest_detection")

            object_summary = "; ".join(
                f'{d["object"]}:{d["confidence"]:.4f}'
                for d in detections
            )

            rows.append({
                "image": image_path.name,
                "configuration": config_name,
                "detection_count": len(detections),
                "detected_objects": object_summary,
                "closest_object": (
                    closest["object"] if closest else ""
                ),
                "closest_position": (
                    closest["position"] if closest else ""
                ),
                "direction": navigation["direction"],
                "urgency": navigation["urgency"],
                "reason": navigation["reason"],
                "yolo_time": round(yolo_time, 4)
            })

            print(
                f"{config_name} | "
                f"Detections={len(detections)} | "
                f"Direction={navigation['direction']} | "
                f"Urgency={navigation['urgency']}"
            )

        # Compare navigation decisions.
        baseline = decisions["baseline_0.50"]
        custom = decisions["class_specific"]

        if baseline["direction"] != custom["direction"]:
            direction_changes += 1

        if baseline["urgency"] != custom["urgency"]:
            urgency_changes += 1

        baseline_closest = baseline.get("closest_detection")
        custom_closest = custom.get("closest_detection")

        baseline_object = (
            baseline_closest["object"]
            if baseline_closest else None
        )

        custom_object = (
            custom_closest["object"]
            if custom_closest else None
        )

        if baseline_object != custom_object:
            closest_object_changes += 1

        if not baseline_detections:
            baseline_zero += 1

        if not custom_detections:
            custom_zero += 1

    # Save detailed results.
    fieldnames = [
        "image",
        "configuration",
        "detection_count",
        "detected_objects",
        "closest_object",
        "closest_position",
        "direction",
        "urgency",
        "reason",
        "yolo_time"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # Print summary.
    total = len(image_paths)

    print("\n" + "=" * 55)
    print("CLASS-SPECIFIC NAVIGATION COMPARISON")
    print("=" * 55)

    print(f"Images evaluated: {total}")

    print("\nNavigation direction changes:")
    print(
        f"{direction_changes}/{total} "
        f"({direction_changes / total * 100:.2f}%)"
    )

    print("\nUrgency changes:")
    print(
        f"{urgency_changes}/{total} "
        f"({urgency_changes / total * 100:.2f}%)"
    )

    print("\nClosest object changes:")
    print(
        f"{closest_object_changes}/{total} "
        f"({closest_object_changes / total * 100:.2f}%)"
    )

    print("\nZero detection images:")
    print(f"Baseline: {baseline_zero}")
    print(f"Class-specific: {custom_zero}")

    print("\nDetailed CSV saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()