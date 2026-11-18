import numpy as np


def get_safe_object_depth(depth_map, box, radius=10):
    """
    Estimate relative depth around the center of a box.

    Returns None when the depth map, box, or sampled
    depth values are invalid.

    Does not estimate physical distance.
    """

    if depth_map is None:
        return None

    depth_map = np.asarray(depth_map)

    if depth_map.ndim != 2:
        return None

    height, width = depth_map.shape

    if height == 0 or width == 0:
        return None

    try:
        x1, y1, x2, y2 = map(float, box)
    except (TypeError, ValueError):
        return None

    if not np.isfinite([x1, y1, x2, y2]).all():
        return None

    if x2 <= x1 or y2 <= y1:
        return None

    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)

    if not (0 <= center_x < width):
        return None

    if not (0 <= center_y < height):
        return None

    left = max(0, center_x - radius)
    right = min(width, center_x + radius)

    top = max(0, center_y - radius)
    bottom = min(height, center_y + radius)

    region = depth_map[top:bottom, left:right]

    if region.size == 0:
        return None

    valid_values = region[np.isfinite(region)]

    if valid_values.size == 0:
        return None

    # Reject samples containing invalid pixels rather
    # than silently accepting unreliable measurements.
    if valid_values.size != region.size:
        return None

    return float(np.mean(valid_values))
