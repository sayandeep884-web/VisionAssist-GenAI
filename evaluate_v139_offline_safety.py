import csv
import time
from pathlib import Path

import numpy as np

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.safe_navigation import (
    make_safe_navigation_decision,
)
from genai.safe_response_adapter import generate_safe_response


OUTPUT = Path("runs/v1310_full_offline_safety")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def select_images():
    selected = []

    camera = Path("camera_frame.jpg")

    if camera.is_file():
        selected.append(camera)

    coco = Path("datasets/coco_eval/images/val")

    if coco.is_dir():
        selected.extend(
            sorted(
                p for p in coco.iterdir()
                if p.suffix.lower() in EXTENSIONS
            )
        )

    v12 = Path("datasets/v122_balanced_frozen/images")

    if v12.is_dir():
        selected.extend(
            sorted(
                p for p in v12.iterdir()
                if p.suffix.lower() in EXTENSIONS
            )
        )

    return selected


def main():
    images = select_images()

    if not images:
        raise RuntimeError("No evaluation images found.")

    results = []

    print(f"\nV13.9 Offline Safety Evaluation")
    print(f"Images selected: {len(images)}")
    print("=" * 70)

    for index, image_path in enumerate(images, start=1):
        print(
            f"\n[{index}/{len(images)}] {image_path.name}",
            flush=True,
        )

        start = time.perf_counter()

        try:
            detections = detect_objects(str(image_path))
            yolo_time = time.perf_counter() - start

            depth_start = time.perf_counter()
            depth_map = estimate_depth(str(image_path))
            midas_time = time.perf_counter() - depth_start

            navigation_start = time.perf_counter()

            navigation = make_safe_navigation_decision(
                detections,
                depth_map,
            )

            response = generate_safe_response(navigation)

            navigation_time = (
                time.perf_counter() - navigation_start
            )

            total_time = time.perf_counter() - start

            if navigation["direction"] != "stop":
                raise AssertionError(
                    "Conservative navigation returned movement."
                )

            if "stop" not in response.lower():
                raise AssertionError(
                    "Speech adapter omitted stop warning."
                )

            row = {
                "image": image_path.name,
                "dataset": image_path.parent.name,
                "status": "success",
                "detections": len(detections),
                "direction": navigation["direction"],
                "urgency": navigation["urgency"],
                "reason": navigation["reason"],
                "response": response,
                "yolo_time": round(yolo_time, 4),
                "midas_time": round(midas_time, 4),
                "navigation_time": round(navigation_time, 4),
                "total_time": round(total_time, 4),
            }

            print("Detections:", len(detections))
            print("Decision:", navigation["direction"])
            print("Reason:", navigation["reason"])
            print("Response:", response)
            print("Total time:", round(total_time, 3), "s")

        except Exception as error:
            row = {
                "image": image_path.name,
                "dataset": image_path.parent.name,
                "status": "error",
                "detections": "",
                "direction": "",
                "urgency": "",
                "reason": str(error),
                "response": "",
                "yolo_time": "",
                "midas_time": "",
                "navigation_time": "",
                "total_time": round(
                    time.perf_counter() - start, 4
                ),
            }

            print("ERROR:", error)

        results.append(row)

    csv_path = OUTPUT / "per_image_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    successful = [
        row for row in results
        if row["status"] == "success"
    ]

    print("\n" + "=" * 70)
    print("V13.9 SUMMARY")
    print("=" * 70)

    print("Images evaluated:", len(results))
    print("Successful:", len(successful))
    print("Errors:", len(results) - len(successful))

    if successful:
        print(
            "Mean total time:",
            round(
                float(np.mean([
                    row["total_time"]
                    for row in successful
                ])),
                3,
            ),
            "seconds",
        )

    print("\nResults saved to:", csv_path)


if __name__ == "__main__":
    main()