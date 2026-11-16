"""
VisionAssist V6 - Experimental obstacle relevance classifier.

Uses V3 object-level features.
Does not generate walking directions or claim path safety.

Outputs:
- potential_obstacle
- not_path_obstacle
- uncertain
"""

GROUND_OBJECTS = {
    "person",
    "bicycle",
    "motorcycle",
    "car",
    "truck",
    "bus",
    "chair",
    "bench",
    "suitcase",
    "backpack",
    "fire hydrant",
}

SMALL_OBJECTS = {
    "bottle",
    "bowl",
    "cake",
    "pizza",
    "sandwich",
    "cell phone",
    "teddy bear",
    "sports ball",
}


def classify_obstacle_v6(obj):
    """
    Classify one YOLO detection using V3 features.

    This is an experimental heuristic, not a
    calibrated safety or distance estimator.

    Returns:
        (label, reason)
    """

    name = str(obj.get("object", "")).lower()

    depth = obj.get("normalized_depth")
    bottom = float(obj.get("bottom_ratio", 0.0))
    area = float(obj.get("area_ratio", 0.0))

    overlap = obj.get("region_overlap") or {}
    center = float(overlap.get("center", 0.0))

    if depth is None:
        return (
            "uncertain",
            "Relative depth unavailable"
        )

    depth = float(depth)

    # Experimental spatial indicators.
    # These are hypotheses, not validated thresholds.
    near_evidence = depth >= 0.45
    lower_image = bottom >= 0.55
    center_evidence = center >= 0.35
    size_evidence = area >= 0.02

    if name in GROUND_OBJECTS:

        # Require multiple indicators rather than
        # relying on one depth threshold.
        spatial_count = sum([
            near_evidence,
            lower_image,
            center_evidence,
            size_evidence,
        ])

        if spatial_count >= 3:
            return (
                "potential_obstacle",
                "Ground-capable object with multiple spatial indicators"
            )

        return (
            "uncertain",
            "Insufficient spatial evidence for ground-capable object"
        )

    if name in SMALL_OBJECTS:
        return (
            "uncertain",
            "Small object placement cannot be verified"
        )

    return (
        "uncertain",
        "Object relevance cannot be established"
    )
