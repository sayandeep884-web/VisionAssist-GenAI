import csv
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import (
    analyze_obstacles,
    analyze_regions
)

IMAGE_DIR = Path("datasets/coco_eval/images/val")
OUTPUT_FILE = Path("runs/navigation_v3_evaluation.csv")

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

        regions = analyze_regions(obstacles)

        row = {
            "image": image_path.name,
            "detection_count": len(detections),
            "analyzed_objects": len(obstacles),
            "left_count": regions["left"]["object_count"],
            "center_count": regions["center"]["object_count"],
            "right_count": regions["right"]["object_count"],
            "left_occupancy": regions["left"]["weighted_occupancy"],
            "center_occupancy": regions["center"]["weighted_occupancy"],
            "right_occupancy": regions["right"]["weighted_occupancy"]
        }

        rows.append(row)

        print(
            f"[{index}/{len(images)}] {image_path.name} | "
            f"L={row['left_occupancy']:.4f} | "
            f"C={row['center_occupancy']:.4f} | "
            f"R={row['right_occupancy']:.4f}"
        )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)

    zero_detections = sum(
        row["detection_count"] == 0
        for row in rows
    )

    center_occupied = sum(
        row["center_count"] > 0
        for row in rows
    )

    all_regions_occupied = sum(
        row["left_count"] > 0
        and row["center_count"] > 0
        and row["right_count"] > 0
        for row in rows
    )

    avg_left = sum(
        row["left_occupancy"] for row in rows
    ) / total

    avg_center = sum(
        row["center_occupancy"] for row in rows
    ) / total

    avg_right = sum(
        row["right_occupancy"] for row in rows
    ) / total

    print("\n" + "=" * 50)
    print("NAVIGATION V3 REGION EVALUATION")
    print("=" * 50)

    print(f"Images evaluated: {total}")
    print(f"Images with zero detections: {zero_detections}")
    print(f"Images with center-region detections: {center_occupied}")
    print(f"Images with detections in all regions: {all_regions_occupied}")

    print("\nAverage weighted occupancy:")
    print(f"Left:   {avg_left:.4f}")
    print(f"Center: {avg_center:.4f}")
    print(f"Right:  {avg_right:.4f}")

    print(f"\nResults saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()