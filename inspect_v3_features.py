from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles

IMAGE_DIR = Path("datasets/coco_eval/images/val")

IMAGES = [
    "000000533206.jpg",
    "000000550714.jpg",
    "000000563470.jpg",
    "000000039405.jpg",
]

for image_name in IMAGES:
    image_path = IMAGE_DIR / image_name

    detections = detect_objects(
        str(image_path),
        confidence=0.50
    )

    depth_map = estimate_depth(str(image_path))

    obstacles = analyze_obstacles(
        detections,
        depth_map
    )

    print("\n" + "=" * 65)
    print("IMAGE:", image_name)
    print("=" * 65)

    for obj in obstacles:
        print(
            f"Object: {obj['object']:<15} "
            f"Conf: {obj['confidence']:.3f} | "
            f"Area: {obj['area_ratio']:.4f} | "
            f"Bottom: {obj['bottom_ratio']:.3f} | "
            f"Depth: {obj['relative_depth']:.2f} | "
            f"Normalized: {obj['normalized_depth'] if obj['normalized_depth'] is not None else 'N/A'} | "
            f"Center overlap: {obj['region_overlap']['center']:.3f}"
        )