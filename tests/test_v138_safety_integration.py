import numpy as np

from computer_vision.safe_navigation import (
    make_safe_navigation_decision
)
from genai.safe_response_adapter import (
    generate_safe_response
)


def detection(obj, position, box):
    return {
        "object": obj,
        "position": position,
        "box": box,
    }


depth = np.full((100, 100), 500.0)

tests = {
    "no_detections": ([], depth),

    "person_ahead": (
        [detection("person", "center", [40, 20, 60, 60])],
        depth,
    ),

    "person_left": (
        [detection("person", "left", [10, 20, 30, 60])],
        depth,
    ),

    "chair_right": (
        [detection("chair", "right", [70, 20, 90, 60])],
        depth,
    ),

    "multiple_obstacles": (
        [
            detection("person", "left", [10, 20, 30, 60]),
            detection("chair", "right", [70, 20, 90, 60]),
        ],
        depth,
    ),

    "missing_depth": (
        [detection("person", "center", [40, 20, 60, 60])],
        None,
    ),

    "nan_depth": (
        [detection("person", "center", [40, 20, 60, 60])],
        np.full((100, 100), np.nan),
    ),

    "invalid_box": (
        [detection("person", "center", [60, 60, 40, 20])],
        depth,
    ),
}


for name, (detections, depth_map) in tests.items():

    navigation = make_safe_navigation_decision(
        detections,
        depth_map,
    )

    response = generate_safe_response(navigation)

    assert navigation["direction"] == "stop"
    assert navigation["urgency"] == "high"

    assert "stop" in response.lower()

    forbidden = [
        "move left",
        "move right",
        "turn left",
        "turn right",
        "continue forward",
        "go straight",
    ]

    assert not any(
        phrase in response.lower()
        for phrase in forbidden
    )

    if name == "person_left":
        assert "left" in response.lower()

    if name == "chair_right":
        assert "right" in response.lower()

    if name == "person_ahead":
        assert "ahead" in response.lower()

    print(
        f"{name:20s} | "
        f"{navigation['direction']:5s} | "
        f"{response}"
    )


print("\nAll 8 V13.8 integration tests passed.")