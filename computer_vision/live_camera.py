import cv2
import time
import csv
import json
import os
import tempfile
import threading

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.density_checker import classify_scene
from computer_vision.navigation import make_navigation_decision
from computer_vision.alert_manager import AlertManager
from computer_vision.ground_hazard_shadow_worker import (
    GroundHazardShadowWorker
)

from genai.response_generator import generate_navigation_response
from genai.moondream_analyzer import analyze_scene
from genai.tts import speak, TTSError
from hazard_detector import detect_road_hazards
HAZARD_COOLDOWN_SEC = float(os.getenv("VISIONASSIST_HAZARD_COOLDOWN", "5.0"))
_last_hazard_alert_time = 0.0

# =====================================================
# BACKGROUND MOONDREAM EXECUTOR
# =====================================================

# Only one Moondream request at a time.
moondream_executor = ThreadPoolExecutor(max_workers=1)

# Prevent simultaneous CSV read/write operations.
csv_lock = threading.Lock()

# Prevent unbounded background task accumulation.
moondream_slot = threading.BoundedSemaphore(1)

MOONDREAM_ROW_WAIT_SECONDS = 45


def cleanup_capture(image_path):

    try:
        if os.path.exists(image_path):
            os.remove(image_path)

    except OSError as error:

        print(
            "[Capture Cleanup] Could not remove image:",
            error
        )



# =====================================================
# SAVE EVALUATION RESULTS
# =====================================================

def log_evaluation(
    detections,
    navigation,
    scene_info,
    moondream_info,
    response_metadata,
    yolo_time,
    midas_time,
    scene_time,
    moondream_time,
    navigation_time,
    qwen_time,
    tts_time,
    total_ai_time,
    total_time
):

    csv_path = os.path.join(
        "docs",
        "evaluation_results_v2.csv"
    )

    os.makedirs("docs", exist_ok=True)

    detection_data = []

    for detection in detections:
        detection_data.append({
            "object": detection["object"],
            "confidence": detection["confidence"],
            "position": detection["position"]
        })

    fieldnames = [
        "trial",
        "timestamp",
        "detections",
        "direction",
        "urgency",
        "reason",
        "scene_type",
        "near_ratio",
        "person_count",
        "moondream_status",
        "moondream_description",
        "moondream_latency",
        "qwen_status",
        "fallback_used",
        "yolo_time",
        "midas_time",
        "scene_time",
        "navigation_time",
        "moondream_time",
        "qwen_time",
        "tts_time",
        "total_ai_time",
        "total_time"
    ]

    row_timestamp = datetime.now().isoformat(
        timespec="microseconds"
    )

    with csv_lock:

        if os.path.exists(csv_path):

            with open(
                csv_path,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                trial_number = (
                    sum(1 for _ in csv.DictReader(file)) + 1
                )

        else:
            trial_number = 1

        row = {
            "trial": trial_number,
            "timestamp": row_timestamp,
            "detections": json.dumps(detection_data),

            "direction": navigation["direction"],
            "urgency": navigation["urgency"],
            "reason": navigation["reason"],

            "scene_type": scene_info["scene_type"],
            "near_ratio": scene_info["near_ratio"],
            "person_count": scene_info["person_count"],

            # Moondream is still running in the background.
            "moondream_status": moondream_info["status"],
            "moondream_description": moondream_info["description"],
            "moondream_latency": moondream_time,
            
            "qwen_status": response_metadata.get(
                "qwen_status",
                "unknown"
            ),

            "fallback_used": response_metadata.get(
                "fallback_used",
                "unknown"
            ),

            "yolo_time": round(yolo_time, 3),
            "midas_time": round(midas_time, 3),
            "scene_time": round(scene_time, 3),
            "navigation_time": round(navigation_time, 3),

            "moondream_time": moondream_time,

            "qwen_time": round(qwen_time, 3),
            "tts_time": round(tts_time, 3),
            "total_ai_time": round(total_ai_time, 3),
            "total_time": round(total_time, 3)
        }

        file_exists = os.path.exists(csv_path)

        with open(
            csv_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(row)

    print(
        f"\nEvaluation saved: Trial {trial_number}"
    )

    return row_timestamp


# =====================================================
# UPDATE MOONDREAM RESULTS IN CSV
# =====================================================

def update_moondream_log(row_timestamp, moondream_info):

    csv_path = os.path.join(
        "docs",
        "evaluation_results_v2.csv"
    )

    temp_path = None

    try:

        with csv_lock:

            if not os.path.exists(csv_path):
                return

            with open(
                csv_path,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                reader = csv.DictReader(file)

                fieldnames = reader.fieldnames
                rows = list(reader)

            updated = False

            for row in rows:

                if row["timestamp"] == row_timestamp:

                    row["moondream_status"] = (
                        moondream_info["status"]
                    )

                    row["moondream_description"] = (
                        moondream_info["description"]
                    )

                    row["moondream_latency"] = round(
                        moondream_info["latency"],
                        3
                    )

                    row["moondream_time"] = round(
                        moondream_info["latency"],
                        3
                    )

                    updated = True
                    break

            if not updated:
                print(
                    "Could not find the CSV row for Moondream."
                )
                return

            # Write updated CSV to a temporary file first.
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir="docs",
                delete=False,
                suffix=".tmp"
            ) as temp_file:

                temp_path = temp_file.name

                writer = csv.DictWriter(
                    temp_file,
                    fieldnames=fieldnames
                )

                writer.writeheader()
                writer.writerows(rows)

            os.replace(temp_path, csv_path)

    except Exception as error:

        print(
            "\nCould not update Moondream CSV results:",
            error
        )

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================
# BACKGROUND MOONDREAM ANALYSIS
# =====================================================

def run_moondream_background(
    image_path,
    row_saved_event,
    timestamp_holder
):

    try:

        try:

            print(
                "\n[Background] Moondream analysis started."
            )

            moondream_info = analyze_scene(image_path)

        except Exception as error:

            print(
                "[Background] Moondream failed:",
                error
            )

            moondream_info = {
                "status": "failed",
                "description": "",
                "possible_hazards": [],
                "uncertainties": [],
                "latency": 0.0
            }

        if not row_saved_event.wait(
            timeout=MOONDREAM_ROW_WAIT_SECONDS
        ):

            print(
                "[Background] Evaluation row wait timed out."
            )

            return

        row_timestamp = timestamp_holder.get(
            "timestamp"
        )

        if not row_timestamp:

            print(
                "[Background] Main analysis failed. "
                "CSV update skipped."
            )

            return

        update_moondream_log(
            row_timestamp,
            moondream_info
        )

        print("\nBackground Moondream Result")
        print("-----------------------")
        print("Status:", moondream_info["status"])
        print("Description:", moondream_info["description"])
        print("Latency:", moondream_info["latency"], "s")

    except Exception as error:

        print(
            "[Background] Moondream worker error:",
            error
        )

    finally:

        cleanup_capture(image_path)
        moondream_slot.release()


# =====================================================
# ANALYZE CAPTURED FRAME
# =====================================================


def select_warning_response(navigation, metadata):

    # This restricted prototype has no verified
    # movement authorization.

    if not isinstance(navigation, dict):
        navigation = {}

    closest = navigation.get("closest_detection")

    import os
    if (
        os.getenv("VISIONASSIST_EXPERIMENTAL_NAV") == "1"
        and navigation.get("mode") == "experimental_directional"
    ):
        direction = navigation.get("direction", "stop")
        reason = navigation.get("reason", "")
        if direction == "forward":
            response = "Experimental: move forward."
        elif direction == "left":
            response = "Experimental: move left."
        elif direction == "right":
            response = "Experimental: move right."
        else:
            reason_l = str(reason).lower()
            if "near-field" in reason_l:
                response = "Experimental: stop. Path may be blocked."
            elif "verify manually" in reason_l:
                response = "Experimental: stop. Obstacle ahead, verify sides."
            else:
                response = "Experimental: stop. All zones blocked."
        metadata.update({
            "qwen_status": "skipped",
            "fallback_used": True,
            "warning_source": "experimental_directional",
            "experimental_reason": reason,
        })
        return response

    if (
        navigation.get("direction") == "stop"
        and navigation.get("urgency") == "high"
        and isinstance(closest, dict)
        and closest.get("position") == "center"
        and "path not verified" not in str(
            navigation.get("reason", "")
        ).lower()
    ):

        response = "Stop. Obstacle ahead."

    else:

        response = "Stop. Path not verified."

    metadata.update({
        "qwen_status": "skipped",
        "fallback_used": True,
        "warning_source": "deterministic_priority"
    })

    return response


def analyze_frame(image_path, alert_manager=None):

    try:

        total_start = time.perf_counter()

        # -------------------------------------------------
        # YOLO OBJECT DETECTION
        # -------------------------------------------------

        print("\nYOLO Object Detection")
        print("-----------------------")

        start = time.perf_counter()

        detections = detect_objects(image_path)

        yolo_time = time.perf_counter() - start

        # -------------------------------------------------
        # MIDAS DEPTH ESTIMATION
        # -------------------------------------------------

        print("\nMiDaS Depth Estimation")
        print("-----------------------")

        start = time.perf_counter()

        depth_map = estimate_depth(image_path)

        midas_time = time.perf_counter() - start

        # -------------------------------------------------
        # SCENE CLASSIFICATION
        # -------------------------------------------------

        print("\nScene Classification")
        print("-----------------------")

        start = time.perf_counter()

        scene_info = classify_scene(
            depth_map,
            detections
        )

        scene_time = time.perf_counter() - start

        # -------------------------------------------------
        # START MOONDREAM IN BACKGROUND
        # -------------------------------------------------

        print("\nMoondream Scene Analysis")
        print("-----------------------")

        print(
            "Moondream is running independently in the background."
        )

        moondream_info = {
            "status": "pending",
            "description": "",
            "possible_hazards": [],
            "uncertainties": [],
            "latency": 0.0
        }

        row_saved_event = threading.Event()
        timestamp_holder = {}

    except BaseException:

        cleanup_capture(image_path)
        raise

    moondream_submitted = False

    if moondream_slot.acquire(blocking=False):

        try:

            moondream_executor.submit(
                run_moondream_background,
                image_path,
                row_saved_event,
                timestamp_holder
            )

            moondream_submitted = True

        except Exception as error:

            moondream_slot.release()

            moondream_info["status"] = "failed"

            print(
                "[Background] Submission failed:",
                error
            )

    else:

        moondream_info["status"] = "skipped_busy"

        print(
            "[Background] Moondream busy. "
            "Additional request skipped."
        )

    try:

        # -------------------------------------------------
        # DETERMINISTIC NAVIGATION
        # -------------------------------------------------

        print("\nDeterministic Navigation")
        print("-----------------------")

        start = time.perf_counter()

        import os
        if os.getenv("VISIONASSIST_EXPERIMENTAL_NAV") == "1":
            from computer_vision.navigation_experimental import (
                make_experimental_navigation_decision,
            )
            navigation = make_experimental_navigation_decision(
                detections,
                depth_map
            )
        else:
            navigation = make_navigation_decision(
                detections,
                depth_map
            )

        navigation_time = time.perf_counter() - start
        global _last_hazard_alert_time
        hazards_frame = cv2.imread("camera_frame.jpg")
        if hazards_frame is not None:
            hazards = detect_road_hazards(hazards_frame)
            if hazards:
                top = max(hazards, key=lambda h: h["conf"])
                x1, y1, x2, y2 = top["box"]
                frame_w = hazards_frame.shape[1]
                center_x = (x1 + x2) / 2.0
                if center_x < frame_w / 3.0:
                    zone = "on the left"
                elif center_x > (2.0 * frame_w) / 3.0:
                    zone = "on the right"
                else:
                    zone = "ahead"
                hazard_msg = f"Caution, {top['label'].replace('_', ' ')} {zone}."
                print(f"[HazardLayer] {hazard_msg} (conf={top['conf']})")
                now = time.perf_counter()
                if now - _last_hazard_alert_time >= HAZARD_COOLDOWN_SEC:
                    _last_hazard_alert_time = now
                    try:
                        speak(hazard_msg)
                    except TTSError as tts_err:
                        print(f"[HazardLayer] TTS skipped: {tts_err}")
        

        # -------------------------------------------------
        # QWEN GENAI RESPONSE GENERATION
        # -------------------------------------------------

        print("\nPriority Safety Warning Generation")
        print("-----------------------")

        start = time.perf_counter()

        response_metadata = {}

        response = select_warning_response(
            navigation,
            response_metadata
        )

        print(
            "Deterministic warning priority: ACTIVE"
        )

        print(
            "Qwen bypassed for immediate warning."
        )

        qwen_time = time.perf_counter() - start

        print(
            "Qwen Status:",
            response_metadata.get("qwen_status")
        )

        print(
            "Fallback Used:",
            response_metadata.get("fallback_used")
        )

        # -------------------------------------------------
        # PRINT NAVIGATION RESULT
        # -------------------------------------------------

        print("\nNavigation Decision")
        print("-----------------------")

        print(
            "Direction:",
            navigation["direction"]
        )

        print(
            "Urgency:",
            navigation["urgency"]
        )

        print(
            "Reason:",
            navigation["reason"]
        )

        # -------------------------------------------------
        # PRINT SCENE INFORMATION
        # -------------------------------------------------

        print("\nScene Information")
        print("-----------------------")

        print(
            "Scene type:",
            scene_info["scene_type"]
        )

        print(
            "Near-field ratio:",
            scene_info["near_ratio"]
        )

        print(
            "Person count:",
            scene_info["person_count"]
        )

        # -------------------------------------------------
        # PRINT YOLO INFORMATION
        # -------------------------------------------------

        print("\nVerified YOLO Information")
        print("-----------------------")

        if detections:

            for detection in detections:

                print(
                    f'- {detection["object"]} '
                    f'(confidence {detection["confidence"]}, '
                    f'{detection["position"]})'
                )

        else:

            print("- No objects detected")

        # -------------------------------------------------
        # PRINT GENAI RESPONSE
        # -------------------------------------------------

        print("\nSafety Voice Response")
        print("-----------------------")

        print(response)

        # -------------------------------------------------
        # TEXT TO SPEECH
        # -------------------------------------------------

        print("\nText-to-Speech")
        print("-----------------------")

        tts_error = None

        # All warnings in this restricted prototype
        # are deterministic STOP instructions.
        # Do not suppress these warnings.

        start = time.perf_counter()

        try:

            speak(response)

            response_metadata["tts_status"] = "completed"

        except TTSError as error:

            tts_error = error

            response_metadata["tts_status"] = "failed"

            print(
                "[CRITICAL] Audio warning delivery failed."
            )

            print(
                "[CRITICAL] Do not rely on this system."
            )

            navigation = dict(navigation)

            navigation["reason"] = (
                str(navigation.get("reason", ""))
                + " | TTS_FAILED"
            )

        finally:

            tts_time = time.perf_counter() - start

        # -------------------------------------------------
        # PERFORMANCE CALCULATION
        # -------------------------------------------------

        # Moondream is excluded because it runs independently.
        total_ai_time = (
            yolo_time
            + midas_time
            + scene_time
            + navigation_time
            + qwen_time
        )

        # Time until navigation speech is completed.
        total_time = time.perf_counter() - total_start

        # -------------------------------------------------
        # SAVE EVALUATION RESULTS
        # -------------------------------------------------

        row_timestamp = log_evaluation(
            detections,
            navigation,
            scene_info,
            moondream_info,
            response_metadata,
            yolo_time,
            midas_time,
            scene_time,
            0.0,  # Moondream is still running.
            navigation_time,
            qwen_time,
            tts_time,
            total_ai_time,
            total_time
        )
        timestamp_holder["timestamp"] = row_timestamp
        row_saved_event.set()

        # Allow the background worker to update this CSV row.
        # The event prevents a race if Moondream finishes early.
        # The worker needs the actual timestamp, so start a
        # separate wrapper with the correct timestamp below.

        # -------------------------------------------------
        # PERFORMANCE REPORT
        # -------------------------------------------------

        print("\nPerformance / Latency")
        print("-----------------------")

        print(
            f"YOLO                 : {yolo_time:.3f} s"
        )

        print(
            f"MiDaS                : {midas_time:.3f} s"
        )

        print(
            f"Scene Classification : {scene_time:.3f} s"
        )

        print(
            "Moondream            :",
            moondream_info["status"]
        )

        print(
            f"Navigation           : {navigation_time:.3f} s"
        )

        print(
            f"Qwen GenAI           : {qwen_time:.3f} s"
        )

        print(
            f"TTS                  : {tts_time:.3f} s"
        )

        print("-----------------------")

        print(
            f"AI Processing        : {total_ai_time:.3f} s"
        )

        print(
            f"Total End-to-End     : {total_time:.3f} s"
        )

        # Note: The background task continues independently.
        print(
            "TTS Status:",
            response_metadata.get("tts_status")
        )

        if tts_error is not None:

            raise TTSError(
                "Audio warning failed; session halted."
            ) from tts_error

        return row_timestamp

    finally:

        row_saved_event.set()

        if not moondream_submitted:
            cleanup_capture(image_path)



# =====================================================
# MAIN CAMERA FUNCTION
# =====================================================

def main():

    camera = cv2.VideoCapture(1)

    if not camera.isOpened():

        print(
            "Could not open phone camera."
        )

        return

    alert_manager = None

    shadow_worker = GroundHazardShadowWorker(
        enabled=(
            os.environ.get(
                "VISIONASSIST_SHADOW_MODE", "0"
            ) == "1"
        )
    )

    print(
        "Ground Hazard Shadow Mode:",
        "ENABLED" if shadow_worker.enabled else "DISABLED"
    )

    print(
        "VisionAssist camera started."
    )

    print(
        "Press SPACE to capture and analyze."
    )

    print(
        "Press Q to quit."
    )

    try:

        while True:

            ret, frame = camera.read()

            if not ret:

                print(
                    "Could not read camera frame."
                )

                break

            frame = cv2.flip(frame, 1)

            cv2.imshow(
                "VisionAssist Camera",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # SPACE -> CAPTURE
            if key == 32:

                unique_name = datetime.now().strftime(
                    "camera_frame_%Y%m%d_%H%M%S_%f.jpg"
                )

                image_path = unique_name

                success = cv2.imwrite(
                    image_path,
                    frame
                )

                if not success:

                    print("Could not save captured image.")
                    continue

                print(
                    "\nImage captured."
                )

                try:
                    row_timestamp = analyze_frame(
                        image_path,
                        alert_manager
                    )

                except TTSError as error:
                    print(
                        "[CRITICAL] Camera session stopped:",
                        error
                    )
                    break

                # Experimental inference is submitted only
                # after navigation and speech have completed.
                # The worker owns a separate frame copy.

                shadow_status = shadow_worker.submit(
                    frame,
                    row_timestamp
                )

                if shadow_worker.enabled:
                    print(
                        "[Ground Hazard Shadow] Submission:",
                        shadow_status
                    )

                print(
                    "\nReady for next capture."
                )

            # Q -> QUIT
            elif key == ord("q"):

                break

    finally:

        shadow_worker.close()

        moondream_executor.shutdown(
            wait=False,
            cancel_futures=False
        )

        camera.release()
        cv2.destroyAllWindows()


# =====================================================
# PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()