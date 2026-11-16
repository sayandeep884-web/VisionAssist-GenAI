import numpy as np


REGIONS = ("left", "center", "right")


def analyze_obstacles(detections, depth_map):
    """
    Analyze potential obstacles without generating
    walking instructions.
    """

    if depth_map is None or np.size(depth_map) == 0:
        raise ValueError("Valid depth map required")

    height, width = depth_map.shape[:2]
    # Normalize MiDaS values within the current image.
    # This is relative proximity, not distance in meters.
    valid_pixels = depth_map[np.isfinite(depth_map)]

    if valid_pixels.size > 0:
        depth_min = float(np.percentile(valid_pixels, 5))
        depth_max = float(np.percentile(valid_pixels, 95))
    else:
        depth_min = 0.0
        depth_max = 0.0

    depth_range = depth_max - depth_min

    obstacles = []

    for detection in detections:
        box = detection["box"]
        x1, y1, x2, y2 = map(float, box)

        # Clip bounding box to image boundaries
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))

        if x2 <= x1 or y2 <= y1:
            continue

        # Bounding-box area relative to image
        area_ratio = (
            (x2 - x1) * (y2 - y1)
        ) / (width * height)

        bottom_ratio = y2 / height

        # Sample central portion of the bounding box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        sample_width = max(1, int((x2 - x1) * 0.25))
        sample_height = max(1, int((y2 - y1) * 0.25))

        sx1 = max(0, int(cx - sample_width / 2))
        sx2 = min(width, max(sx1 + 1, int(cx + sample_width / 2)))
        sy1 = max(0, int(cy - sample_height / 2))
        sy2 = min(height, max(sy1 + 1, int(cy + sample_height / 2)))

        patch = depth_map[sy1:sy2, sx1:sx2]
        valid_depth = patch[np.isfinite(patch)]

        relative_depth = (
            float(np.median(valid_depth))
            if valid_depth.size else None
        )
        if relative_depth is not None and depth_range > 1e-6:
            normalized_depth = float(np.clip(
                (relative_depth - depth_min) / depth_range,
                0.0,
                1.0
            ))
        else:
            normalized_depth = None

        # Measure overlap with left, center, right
        region_overlap = {}

        boundaries = {
            "left": (0, width / 3),
            "center": (width / 3, 2 * width / 3),
            "right": (2 * width / 3, width)
        }

        for region, (rx1, rx2) in boundaries.items():
            overlap = max(
                0.0,
                min(x2, rx2) - max(x1, rx1)
            )

            region_overlap[region] = round(
                overlap / (x2 - x1), 4
            )

        obstacles.append({
            "object": detection["object"],
            "confidence": float(detection["confidence"]),
            "box": [x1, y1, x2, y2],
            "area_ratio": round(area_ratio, 4),
            "bottom_ratio": round(bottom_ratio, 4),
            "relative_depth": relative_depth,
            "normalized_depth": normalized_depth,
            "region_overlap": region_overlap
        })

    return obstacles

def analyze_regions(obstacles):
    """
    Summarize detected objects across three image regions.

    Region occupancy indicates visible objects, NOT
    whether a walking direction is safe.
    """

    regions = {
        name: {
            "object_count": 0,
            "weighted_occupancy": 0.0,
            "objects": []
        }
        for name in REGIONS
    }

    for obstacle in obstacles:
        for region in REGIONS:
            overlap = obstacle["region_overlap"][region]

            if overlap <= 0:
                continue

            regions[region]["object_count"] += 1

            # Experimental indicator based on box area,
            # confidence and horizontal overlap.
            contribution = (
                obstacle["area_ratio"]
                * obstacle["confidence"]
                * overlap
            )

            regions[region]["weighted_occupancy"] += contribution

            regions[region]["objects"].append(
                obstacle["object"]
            )

    for region in REGIONS:
        regions[region]["weighted_occupancy"] = round(
            regions[region]["weighted_occupancy"], 4
        )

    return regions