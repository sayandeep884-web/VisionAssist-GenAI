
import numpy as np

from computer_vision.navigation_v3 import (
    analyze_obstacles,
    analyze_regions
)


# =====================================================
# TEST DATA
# =====================================================

# Create a synthetic depth map with constant depth
depth_map = np.ones(
    (480, 640),
    dtype=np.float32
) * 500

# Sample YOLO detections
detections = [
    {
        "object": "chair",
        "confidence": 0.85,
        "box": [250, 200, 390, 450],
        "position": "center"
    },
    {
        "object": "person",
        "confidence": 0.92,
        "box": [30, 100, 160, 470],
        "position": "left"
    }
]


# =====================================================
# TEST 1: OBSTACLE FEATURE EXTRACTION
# =====================================================

results = analyze_obstacles(
    detections,
    depth_map
)

print("\nOBSTACLE ANALYSIS")
print("=" * 50)

for obstacle in results:

    print("\nObject:", obstacle["object"])
    print("Confidence:", obstacle["confidence"])
    print("Area ratio:", obstacle["area_ratio"])
    print("Bottom ratio:", obstacle["bottom_ratio"])
    print("Relative depth:", obstacle["relative_depth"])
    print("Normalized depth:", obstacle["normalized_depth"])
    print("Region overlap:", obstacle["region_overlap"])


# Validate object analysis
assert len(results) == 2

assert results[0]["object"] == "chair"
assert results[1]["object"] == "person"

assert results[0]["region_overlap"]["center"] == 1.0
assert results[1]["region_overlap"]["left"] == 1.0

assert results[0]["relative_depth"] == 500.0
assert results[1]["relative_depth"] == 500.0

print("\nAll Navigation V3 obstacle analysis tests passed!")


# =====================================================
# TEST 2: REGION ANALYSIS
# =====================================================

regions = analyze_regions(results)

print("\nREGION ANALYSIS")
print("=" * 50)

for name, info in regions.items():

    print(f"\nRegion: {name}")
    print("Object count:", info["object_count"])
    print("Weighted occupancy:", info["weighted_occupancy"])
    print("Objects:", info["objects"])


# Validate region object counts
assert regions["left"]["object_count"] == 1
assert regions["center"]["object_count"] == 1
assert regions["right"]["object_count"] == 0

# Validate weighted occupancy
assert regions["left"]["weighted_occupancy"] > 0
assert regions["center"]["weighted_occupancy"] > 0
assert regions["right"]["weighted_occupancy"] == 0

# Validate detected objects
assert regions["left"]["objects"] == ["person"]
assert regions["center"]["objects"] == ["chair"]
assert regions["right"]["objects"] == []

print("\nAll Navigation V3 region analysis tests passed!")


# =====================================================
# TEST 3: NORMALIZED DEPTH
# =====================================================

print("\nNORMALIZED DEPTH ANALYSIS")
print("=" * 50)

# Constant depth map has no meaningful depth range.
# Therefore normalized depth should be None.

for obstacle in results:

    print(
        f"{obstacle['object']}: "
        f"{obstacle['normalized_depth']}"
    )

    assert obstacle["normalized_depth"] is None

print("\nAll Navigation V3 normalized depth tests passed!")


# =====================================================
# TEST 4: VARIABLE DEPTH MAP
# =====================================================

print("\nVARIABLE DEPTH TEST")
print("=" * 50)

# Create a depth map whose values increase horizontally.
variable_depth_map = np.tile(
    np.linspace(100, 900, 640, dtype=np.float32),
    (480, 1)
)

variable_results = analyze_obstacles(
    detections,
    variable_depth_map
)

for obstacle in variable_results:

    normalized_depth = obstacle["normalized_depth"]

    print(
        f"{obstacle['object']}: "
        f"Normalized depth = {normalized_depth:.4f}"
    )

    assert normalized_depth is not None
    assert 0.0 <= normalized_depth <= 1.0

# Chair is positioned farther right in this synthetic map,
# where the depth values are higher.
assert (
    variable_results[0]["normalized_depth"]
    >
    variable_results[1]["normalized_depth"]
)

print("\nAll Navigation V3 variable depth tests passed!")


# =====================================================
# FINAL RESULT
# =====================================================

print("\n" + "=" * 50)
print("ALL NAVIGATION V3 TESTS PASSED!")
print("=" * 50)
