import csv
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles


DATA_DIR = Path("datasets/navigation_relevance")
IMAGE_DIR = DATA_DIR / "images"

ANNOTATIONS_FILE = DATA_DIR / "labels_instances.csv"
CONTEXT_FILE = Path("runs/navigation_v4_context.csv")
OUTPUT_FILE = Path("runs/navigation_v4_instances.csv")

CONFIDENCE = 0.50
IOU_THRESHOLD = 0.50


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def v3_candidate(obj):
    depth = obj["normalized_depth"]

    return (
        depth is not None
        and obj["region_overlap"]["center"] >= 0.5
        and depth >= 0.7
        and obj["bottom_ratio"] >= 0.7
    )


# Experimental rules designed on these development images.
NON_PATH_CONTEXTS = {
    "sandwich": ("table", "plate", "counter"),
    "knife": ("table", "plate", "counter"),
    "cake": ("cake stand", "table", "plate"),
    "cell phone": ("table", "desk", "counter"),
    "wine glass": ("table", "counter"),
    "bowl": ("table", "counter"),
    "bottle": ("table", "counter"),
    "dining table": ("table",),
}


def v4_classify(obj, description):

    name = obj["object"].lower()
    description = description.lower()

    # STEP 1: Check scene context first.
    # Experimental non-path rules.
    if name in NON_PATH_CONTEXTS:

        if any(
            term in description
            for term in NON_PATH_CONTEXTS[name]
        ):
            return (
                "not_path_obstacle",
                "Scene context suggests non-path placement"
            )

    # STEP 2: Check potential ground obstacles.
    # Spatial evidence alone is insufficient.
    if name == "fire hydrant":

        if v3_candidate(obj) and any(
            term in description
            for term in ("sidewalk", "pavement", "footpath")
        ):
            return (
                "potential_obstacle",
                "Hydrant described near pedestrian surface"
            )

    # STEP 3: Preserve uncertainty.
    return (
        "uncertain",
        "Walking-path relevance not established"
    )



def main():

    annotations = read_csv(ANNOTATIONS_FILE)
    context_rows = read_csv(CONTEXT_FILE)

    context_by_image = {}

    for row in context_rows:
        if row["moondream_status"] == "success":
            context_by_image[row["image"]] = (
                row["moondream_description"]
            )

    grouped = {}

    for annotation in annotations:
        grouped.setdefault(
            annotation["image"], []
        ).append(annotation)

    results = []

    for image_name, image_annotations in grouped.items():

        image_path = IMAGE_DIR / image_name

        detections = detect_objects(
            str(image_path),
            confidence=CONFIDENCE
        )

        depth_map = estimate_depth(str(image_path))

        objects = analyze_obstacles(
            detections,
            depth_map
        )

        description = context_by_image.get(
            image_name, ""
        )

        used_detection_indices = set()

        for annotation in image_annotations:

            annotation_box = [
                annotation["x1"],
                annotation["y1"],
                annotation["x2"],
                annotation["y2"]
            ]

            best_index = None
            best_iou = 0.0

            for index, obj in enumerate(objects):

                if index in used_detection_indices:
                    continue

                if obj["object"] != annotation["object"]:
                    continue

                iou = calculate_iou(
                    annotation_box,
                    obj["box"]
                )

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if (
                best_index is None
                or best_iou < IOU_THRESHOLD
            ):
                prediction = "uncertain"
                v3_prediction = "unmatched"
                reason = "No matching detection"
                match_status = "unmatched"

            else:
                used_detection_indices.add(best_index)

                obj = objects[best_index]
                match_status = "matched"

                v3_prediction = (
                    "candidate"
                    if v3_candidate(obj)
                    else "not_candidate"
                )

                if image_name not in context_by_image:
                    prediction = "uncertain"
                    reason = "Moondream context unavailable"
                else:
                    prediction, reason = v4_classify(
                        obj, description
                    )

            results.append({
                "image": image_name,
                "object": annotation["object"],
                "instance_id": annotation["instance_id"],
                "manual_label": annotation["relevance_label"],
                "review_status": annotation["review_status"],
                "match_status": match_status,
                "match_iou": round(best_iou, 4),
                "v3_prediction": v3_prediction,
                "v4_prediction": prediction,
                "reason": reason
            })

        print(
            f"Processed: {image_name} | "
            f"Instances: {len(image_annotations)}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    fieldnames = [
        "image",
        "object",
        "instance_id",
        "manual_label",
        "review_status",
        "match_status",
        "match_iou",
        "v3_prediction",
        "v4_prediction",
        "reason"
    ]

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    eligible = [
        row for row in results
        if row["review_status"] == "reviewed"
        and row["match_status"] == "matched"
        and row["manual_label"] in (
            "potential_obstacle",
            "not_path_obstacle"
        )
    ]

    correct = sum(
        row["manual_label"] == row["v4_prediction"]
        for row in eligible
    )

    print("\n" + "=" * 60)
    print("NAVIGATION V4 INSTANCE-LEVEL EVALUATION")
    print("=" * 60)

    print(f"Total annotations: {len(results)}")
    print(
        "Matched detections:",
        sum(row["match_status"] == "matched" for row in results)
    )
    print(f"Definite-label matches: {correct}/{len(eligible)}")

    if eligible:
        print(
            f"Exploratory exact-match rate: "
            f"{100 * correct / len(eligible):.2f}%"
        )

    print("\nIndividual results:")

    for row in results:
        print(
            f"{row['object']:<15} "
            f"#{row['instance_id']:<2} | "
            f"V3: {row['v3_prediction']:<13} | "
            f"V4: {row['v4_prediction']:<20} | "
            f"Manual: {row['manual_label']}"
        )

    print(f"\nSaved to: {OUTPUT_FILE}")

    print(
        "\nWARNING: These labels and rules were developed "
        "using the same six images."
    )
    print(
        "This is an in-sample implementation check, "
        "not independent model accuracy."
    )


if __name__ == "__main__":
    main()
