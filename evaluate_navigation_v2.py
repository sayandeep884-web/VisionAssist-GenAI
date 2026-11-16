import csv
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_baseline import (
    make_navigation_decision as navigation_v1
)
from computer_vision.navigation_v2 import (
    make_navigation_decision as navigation_v2
)

IMAGE_DIR = Path("datasets/coco_eval/images/val")
OUTPUT = Path("runs/navigation_v1_vs_v2.csv")

CONFIDENCE = 0.50


def main():
    images = sorted(IMAGE_DIR.glob("*.jpg"))

    if not images:
        raise FileNotFoundError("No evaluation images found.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, image_path in enumerate(images, 1):

        # Same detections and depth map for both algorithms
        detections = detect_objects(
            str(image_path),
            confidence=CONFIDENCE
        )

        depth_map = estimate_depth(str(image_path))

        v1 = navigation_v1(detections, depth_map)
        v2 = navigation_v2(detections, depth_map)

        counts = v2["region_counts"]

        rows.append({
            "image": image_path.name,
            "detection_count": len(detections),
            "v1_direction": v1["direction"],
            "v2_direction": v2["direction"],
            "v1_urgency": v1["urgency"],
            "v2_urgency": v2["urgency"],
            "v1_closest_object": v1["closest_object"],
            "v2_closest_object": v2["closest_object"],
            "left_count": counts["left"],
            "center_count": counts["center"],
            "right_count": counts["right"],
            "v1_reason": v1["reason"],
            "v2_reason": v2["reason"]
        })

        print(
            f"[{index}/{len(images)}] {image_path.name} | "
            f"V1={v1['direction']} | "
            f"V2={v2['direction']}"
        )

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)

    direction_changes = sum(
        row["v1_direction"] != row["v2_direction"]
        for row in rows
    )

    v1_stops = sum(
        row["v1_direction"] == "stop"
        for row in rows
    )

    v2_stops = sum(
        row["v2_direction"] == "stop"
        for row in rows
    )

    v1_high = sum(
        row["v1_urgency"] == "high"
        for row in rows
    )

    v2_high = sum(
        row["v2_urgency"] == "high"
        for row in rows
    )

    relevant_zero = sum(
        row["left_count"]
        + row["center_count"]
        + row["right_count"] == 0
        for row in rows
    )

    print("\n" + "=" * 50)
    print("NAVIGATION V1 VS V2")
    print("=" * 50)

    print(f"Images evaluated: {total}")
    print(f"Direction changes: {direction_changes}/{total}")
    print(f"V1 stop decisions: {v1_stops}")
    print(f"V2 stop decisions: {v2_stops}")
    print(f"V1 high urgency: {v1_high}")
    print(f"V2 high urgency: {v2_high}")
    print(f"Images with zero relevant detections: {relevant_zero}")
    print(f"\nResults saved: {OUTPUT}")


if __name__ == "__main__":
    main()