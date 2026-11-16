import csv
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles


DATASET_DIR = Path("datasets/navigation_relevance")
IMAGE_DIR = DATASET_DIR / "images"
LABEL_FILE = DATASET_DIR / "labels.csv"
OUTPUT_FILE = Path("runs/navigation_v4_evaluation.csv")

CONFIDENCE = 0.50


def passes_v3_filters(obj):
    """
    Experimental spatial/depth filter.
    Not a verified walking-hazard classifier.
    """
    depth = obj["normalized_depth"]

    return (
        depth is not None
        and obj["region_overlap"]["center"] >= 0.5
        and depth >= 0.7
        and obj["bottom_ratio"] >= 0.7
    )


def main():

    with LABEL_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        labels = list(csv.DictReader(file))

    if not labels:
        raise ValueError("No labels found.")

    # Group annotations by image.
    labels_by_image = {}

    for label in labels:
        labels_by_image.setdefault(
            label["image"], []
        ).append(label)

    results = []

    for image_name, annotations in labels_by_image.items():

        image_path = IMAGE_DIR / image_name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        detections = detect_objects(
            str(image_path),
            confidence=CONFIDENCE
        )

        depth_map = estimate_depth(str(image_path))

        objects = analyze_obstacles(
            detections,
            depth_map
        )

        for annotation in annotations:

            # Match by class name.
            # Only unambiguous matches are evaluated.
            matches = [
                obj for obj in objects
                if obj["object"] == annotation["object"]
            ]

            if len(matches) == 1:
                obj = matches[0]

                predicted = (
                    "candidate"
                    if passes_v3_filters(obj)
                    else "not_candidate"
                )

                match_status = "matched"

            elif len(matches) == 0:
                obj = None
                predicted = "not_detected"
                match_status = "missing"

            else:
                obj = None
                predicted = "not_evaluated"
                match_status = "ambiguous"

            results.append({
                "image": image_name,
                "object": annotation["object"],
                "scene_category": annotation["scene_category"],
                "relevance_label": annotation["relevance_label"],
                "match_status": match_status,
                "v3_prediction": predicted,
                "confidence": (
                    obj["confidence"] if obj else ""
                ),
                "normalized_depth": (
                    obj["normalized_depth"] if obj else ""
                ),
                "bottom_ratio": (
                    obj["bottom_ratio"] if obj else ""
                ),
                "center_overlap": (
                    obj["region_overlap"]["center"]
                    if obj else ""
                )
            })

        print(
            f"Processed: {image_name} | "
            f"Detections: {len(objects)}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "object",
                "scene_category",
                "relevance_label",
                "match_status",
                "v3_prediction",
                "confidence",
                "normalized_depth",
                "bottom_ratio",
                "center_overlap"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("NAVIGATION V4 PRELIMINARY EVALUATION")
    print("=" * 55)

    print(f"Images evaluated: {len(labels_by_image)}")
    print(f"Annotations: {len(results)}")

    for status in ("matched", "missing", "ambiguous"):
        count = sum(
            row["match_status"] == status
            for row in results
        )
        print(f"{status.capitalize()}: {count}")

    print("\nMatched annotation results:")

    for row in results:
        if row["match_status"] == "matched":
            print(
                f"{row['object']:<15} | "
                f"Label: {row['relevance_label']:<20} | "
                f"V3: {row['v3_prediction']}"
            )

    print(f"\nResults saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
