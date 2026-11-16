import numpy as np

# COCO objects potentially relevant to walking obstacles.
# This is an experimental relevance filter, not a complete
# hazard detector.
OBSTACLE_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus",
    "truck", "train", "bench", "chair", "couch",
    "dining table", "backpack", "suitcase",
    "bottle", "potted plant", "dog", "cat"
}

REGIONS = ("left", "center", "right")


def get_object_depth(depth_map, box):
    """Estimate relative depth near the box center."""
    height, width = depth_map.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    cx = max(0, min(width - 1, (x1 + x2) // 2))
    cy = max(0, min(height - 1, (y1 + y2) // 2))

    region = depth_map[
        max(0, cy - 10):min(height, cy + 10),
        max(0, cx - 10):min(width, cx + 10)
    ]

    if region.size == 0:
        return None

    values = region[np.isfinite(region)]

    if values.size == 0:
        return None

    return float(np.median(values))


def make_navigation_decision(detections, depth_map):
    """
    Conservative experimental navigation V2.

    Uses region occupancy to detect potential obstructions.
    Does not certify any direction as safe to walk.
    """

    def stop(reason, closest=None):
        return {
            "direction": "stop",
            "urgency": "high",
            "reason": reason,
            "closest_object": (
                closest["object"] if closest else None
            ),
            "closest_detection": closest,
            "depth": (
                round(closest["depth"], 2)
                if closest else None
            ),
            "region_counts": counts.copy(),
            "navigation_version": "v2"
        }

    counts = {region: 0 for region in REGIONS}

    if depth_map is None or np.size(depth_map) == 0:
        return stop("depth information unavailable")

    if not detections:
        return stop("path not verified - no objects detected")

    relevant = []

    for detection in detections:
        if detection["object"] not in OBSTACLE_CLASSES:
            continue

        depth = get_object_depth(
            depth_map,
            detection["box"]
        )

        if depth is None:
            continue

        item = detection.copy()
        item["depth"] = depth

        position = item.get("position")

        if position not in REGIONS:
            continue

        counts[position] += 1
        relevant.append(item)

    if not relevant:
        return stop("path not verified - no relevant obstacles detected")

    # Preserve closest-detection metadata for the GenAI layer.
    # This assumes larger MiDaS values represent nearer objects,
    # as in the existing navigation implementation.
    closest = max(relevant, key=lambda item: item["depth"])

    center_blocked = counts["center"] > 0
    left_blocked = counts["left"] > 0
    right_blocked = counts["right"] > 0

    if center_blocked:
        if left_blocked and right_blocked:
            reason = "obstacles detected across all regions"
        elif left_blocked:
            reason = "obstacles detected ahead and on the left"
        elif right_blocked:
            reason = "obstacles detected ahead and on the right"
        else:
            reason = "obstacle detected ahead - side paths not verified"

        return stop(reason, closest)

    # An obstacle outside the center does not prove
    # the central walking path is traversable.
    if left_blocked and right_blocked:
        reason = "obstacles detected on both sides"
    elif left_blocked:
        reason = "obstacle detected on the left - path not verified"
    elif right_blocked:
        reason = "obstacle detected on the right - path not verified"
    else:
        reason = "walking path not verified"

    return stop(reason, closest)