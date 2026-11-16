import numpy as np
from computer_vision.navigation_v2 import make_navigation_decision

depth_map = np.ones((480, 640), dtype=np.float32) * 500

test_cases = [
    {
        "name": "Obstacle on left",
        "positions": ["left"],
        "expected_counts": [1, 0, 0]
    },
    {
        "name": "Obstacle in center",
        "positions": ["center"],
        "expected_counts": [0, 1, 0]
    },
    {
        "name": "Obstacles on both sides",
        "positions": ["left", "right"],
        "expected_counts": [1, 0, 1]
    },
    {
        "name": "Obstacles in all regions",
        "positions": ["left", "center", "right"],
        "expected_counts": [1, 1, 1]
    },
    {
        "name": "No detections",
        "positions": [],
        "expected_counts": [0, 0, 0]
    }
]

for case in test_cases:
    detections = []

    for i, position in enumerate(case["positions"]):
        x = {"left": 80, "center": 280, "right": 480}[position]

        detections.append({
            "object": "chair",
            "confidence": 0.85,
            "box": [x, 150, x + 60, 250],
            "position": position
        })

    result = make_navigation_decision(detections, depth_map)

    counts = result["region_counts"]
    actual = [counts["left"], counts["center"], counts["right"]]

    passed = (
        result["direction"] == "stop"
        and result["urgency"] == "high"
        and actual == case["expected_counts"]
    )

    print(
        f"{case['name']}: "
        f"{'PASS' if passed else 'FAIL'} | "
        f"direction={result['direction']} | "
        f"regions={actual}"
    )

    assert passed, f"Test failed: {case['name']}"

print("\nAll Navigation V2 tests passed!")