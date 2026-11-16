import time

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation import make_navigation_decision
from genai.response_generator import generate_navigation_response
from genai.tts import speak


IMAGE_PATH = "camera_frame.jpg"


print("\nVisionAssist Full Pipeline Latency Test")
print("========================================")


for i in range(3):

    print(f"\n========== Test {i + 1} ==========")

    total_start = time.perf_counter()

    # -------------------------
    # YOLO
    # -------------------------
    start = time.perf_counter()

    detections = detect_objects(IMAGE_PATH)

    yolo_time = time.perf_counter() - start

    print(f"YOLO        : {yolo_time:.3f} s")

    # -------------------------
    # MiDaS
    # -------------------------
    start = time.perf_counter()

    depth_map = estimate_depth(IMAGE_PATH)

    midas_time = time.perf_counter() - start

    print(f"MiDaS       : {midas_time:.3f} s")

    # -------------------------
    # Navigation
    # -------------------------
    start = time.perf_counter()

    navigation = make_navigation_decision(
        detections,
        depth_map
    )

    navigation_time = time.perf_counter() - start

    print(f"Navigation  : {navigation_time:.3f} s")

    # -------------------------
    # Qwen
    # -------------------------
    start = time.perf_counter()

    response = generate_navigation_response(
        navigation
    )

    qwen_time = time.perf_counter() - start

    print(f"Qwen        : {qwen_time:.3f} s")

    # -------------------------
    # TTS
    # -------------------------
    start = time.perf_counter()

    speak(response)

    tts_time = time.perf_counter() - start

    print(f"TTS         : {tts_time:.3f} s")

    # -------------------------
    # TOTAL
    # -------------------------
    total_time = time.perf_counter() - total_start

    print("----------------------------------------")
    print(f"TOTAL       : {total_time:.3f} s")