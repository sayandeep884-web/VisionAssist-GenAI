import time
import cv2

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.density_checker import classify_scene
from computer_vision.navigation import make_navigation_decision
from genai.response_generator import generate_navigation_response
from genai.tts import speak


IMAGE_PATH = "camera_frame.jpg"

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera.")

print("\nVisionAssist Live Pipeline Latency Test")
print("========================================")
print("Press SPACE to capture a frame.")
print("Press Q to quit.")


while True:

    ret, frame = camera.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # Same orientation correction as live_camera.py
    frame = cv2.flip(frame, 1)

    cv2.imshow("VisionAssist Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == 32:  # SPACE

        cv2.imwrite(IMAGE_PATH, frame)

        print("\n========== New Test ==========")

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
        # Density
        # -------------------------
        start = time.perf_counter()

        scene_info = classify_scene(
            depth_map,
            detections
        )

        density_time = time.perf_counter() - start

        print(f"Density     : {density_time:.3f} s")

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

        print(f"Direction   : {navigation['direction']}")
        print(f"Urgency     : {navigation['urgency']}")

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

        print("\nScene Information")
        print("-----------------------")
        print(scene_info)

        print("\nDetection Information")
        print("-----------------------")

        for detection in detections:
            print(
                f"- {detection['object']} "
                f"({detection['confidence']}, "
                f"{detection['position']})"
            )


camera.release()
cv2.destroyAllWindows()