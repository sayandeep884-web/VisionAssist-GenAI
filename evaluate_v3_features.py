import csv
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles


IMAGE_DIR = Path("datasets/coco_eval/images/val")
OUTPUT_FILE = Path("runs/navigation_v3_object_features.csv")

CONFIDENCE = 0.50


def main():

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    if not images:
        raise FileNotFoundError("No evaluation images found.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, image_path in enumerate(images, 1):

        detections = detect_objects(
            str(image_path),
            confidence=CONFIDENCE
        )

        depth_map = estimate_depth(str(image_path))

        obstacles = analyze_obstacles(
            detections,
            depth_map
        )

        for obj in obstacles:

            rows.append({
                "image": image_path.name,
                "object": obj["object"],
                "confidence": obj["confidence"],
                "area_ratio": obj["area_ratio"],
                "bottom_ratio": obj["bottom_ratio"],
                "relative_depth": obj["relative_depth"],
                "normalized_depth": obj["normalized_depth"],
                "left_overlap": obj["region_overlap"]["left"],
                "center_overlap": obj["region_overlap"]["center"],
                "right_overlap": obj["region_overlap"]["right"]
            })

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name} | "
            f"Objects: {len(obstacles)}"
        )

    fieldnames = [
        "image",
        "object",
        "confidence",
        "area_ratio",
        "bottom_ratio",
        "relative_depth",
        "normalized_depth",
        "left_overlap",
        "center_overlap",
        "right_overlap"
    ]

    with OUTPUT_FILE.open(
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

    valid_depth = [
        row for row in rows
        if row["normalized_depth"] is not None
    ]

    # Exploratory feature conditions, not safety thresholds.
    center_objects = [
        row for row in valid_depth
        if row["center_overlap"] >= 0.5
    ]

    high_relative_depth = [
        row for row in center_objects
        if row["normalized_depth"] >= 0.7
    ]

    lower_image_objects = [
        row for row in high_relative_depth
        if row["bottom_ratio"] >= 0.7
    ]

    print("\n" + "=" * 55)
    print("NAVIGATION V3 OBJECT FEATURE EVALUATION")
    print("=" * 55)

    print(f"Images evaluated: {len(images)}")
    print(f"Total detected objects: {len(rows)}")
    print(f"Objects with valid normalized depth: {len(valid_depth)}")
    print(f"Objects with >=50% center overlap: {len(center_objects)}")
    print(f"Center objects with normalized depth >=0.7: {len(high_relative_depth)}")
    print(f"Also reaching bottom ratio >=0.7: {len(lower_image_objects)}")

    print(f"\nResults saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
