from computer_vision.navigation_v5 import classify_obstacle_v5


def make_object(name, depth, bottom, center):
    return {
        "object": name,
        "normalized_depth": depth,
        "bottom_ratio": bottom,
        "region_overlap": {
            "center": center
        }
    }


cases = [
    (
        "Bicycle",
        make_object("bicycle", 0.661, 0.931, 0.899),
        "A bicycle is leaning against a wall "
        "in a pedestrian zone."
    ),
    (
        "Teddy bear",
        make_object("teddy bear", 0.877, 0.745, 0.610),
        "A teddy bear is sitting on a wooden bench."
    ),
    (
        "Motorcycle",
        make_object("motorcycle", 0.959, 0.941, 0.160),
        "A motorcycle is parked on the side of a road."
    ),
]


for name, obj, description in cases:
    label, reason = classify_obstacle_v5(
        obj,
        description
    )

    print(f"\nObject: {name}")
    print(f"Prediction: {label}")
    print(f"Reason: {reason}")