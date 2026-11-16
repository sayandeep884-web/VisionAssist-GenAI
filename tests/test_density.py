import sys
import os

# Add project root to Python path
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from computer_vision.density_checker import classify_scene
import numpy as np


# -------------------------------------------------
# TEST 1: 3 PEOPLE
# -------------------------------------------------

detections_3_people = [
    {"object": "person"},
    {"object": "person"},
    {"object": "person"},
]

depth_map = np.random.rand(480, 640)

print("\n==============================")
print("TEST 1: THREE PEOPLE")
print("==============================")

result = classify_scene(
    depth_map,
    detections_3_people
)

print("Expected scene: crowded")
print("Actual scene  :", result["scene_type"])
print("Person count  :", result["person_count"])

if result["scene_type"] == "crowded":
    print("PASS")
else:
    print("FAIL")


# -------------------------------------------------
# TEST 2: TWO PEOPLE
# -------------------------------------------------

detections_2_people = [
    {"object": "person"},
    {"object": "person"},
]

print("\n==============================")
print("TEST 2: TWO PEOPLE")
print("==============================")

result = classify_scene(
    depth_map,
    detections_2_people
)

print("Expected scene: normal")
print("Actual scene  :", result["scene_type"])
print("Person count  :", result["person_count"])

if result["scene_type"] == "normal":
    print("PASS")
else:
    print("FAIL")


# -------------------------------------------------
# TEST 3: NO PEOPLE
# -------------------------------------------------

detections_no_people = [
    {"object": "chair"},
    {"object": "table"},
]

print("\n==============================")
print("TEST 3: NO PEOPLE")
print("==============================")

result = classify_scene(
    depth_map,
    detections_no_people
)

print("Expected scene: normal")
print("Actual scene  :", result["scene_type"])
print("Person count  :", result["person_count"])

if result["scene_type"] == "normal":
    print("PASS")
else:
    print("FAIL")