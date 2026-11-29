from pathlib import Path
import hashlib
import math

import cv2
import torch

from ultralytics import YOLO


# V19 independently validated detector configuration.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "yolo11s.pt"

MODEL_SHA256 = (
    "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
)

IMAGE_SIZE = 640
DEFAULT_CONFIDENCE = 0.50
INFERENCE_CONFIDENCE = 0.10
NMS_IOU = 0.70
MAX_DETECTIONS = 300
DEVICE = "cpu"
CPU_THREADS = 4

CLASS_CONFIDENCE_OVERRIDES = {
    0: 0.15,   # person
    2: 0.25,   # car
    24: 0.10,  # backpack
    28: 0.10,  # suitcase
    39: 0.15,  # bottle
    56: 0.10   # chair
}

EXPECTED_CLASS_NAMES = {
    0: "person",
    2: "car",
    24: "backpack",
    28: "suitcase",
    39: "bottle",
    56: "chair"
}

model = None


def _get_model():

    global model

    if model is None:

        if not MODEL_PATH.is_file():

            raise FileNotFoundError(
                f"Required model missing: {MODEL_PATH}"
            )

        digest = hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest()

        if digest != MODEL_SHA256:

            raise RuntimeError(
                "YOLO11s model integrity check failed"
            )

        torch.set_num_threads(CPU_THREADS)

        loaded = YOLO(str(MODEL_PATH))

        if len(loaded.names) != 80:

            raise RuntimeError(
                "Unexpected model class count"
            )

        for class_id, name in EXPECTED_CLASS_NAMES.items():

            if loaded.names.get(class_id) != name:

                raise RuntimeError(
                    "Model class mapping mismatch"
                )

        model = loaded

    return model


def _validate_confidence(confidence):

    if isinstance(confidence, bool):

        raise ValueError(
            "Confidence must be a numeric value"
        )

    try:

        value = float(confidence)

    except (TypeError, ValueError):

        raise ValueError(
            "Confidence must be numeric"
        )

    if not math.isfinite(value) or not 0 < value <= 1:

        raise ValueError(
            "Confidence must be in the interval (0, 1]"
        )

    return value


def detect_objects(image_path, confidence=None):

    # Default calls use the independently validated hybrid policy.
    # Explicit confidence calls retain global-threshold behavior.

    if confidence is None:

        hybrid_policy = True
        inference_confidence = INFERENCE_CONFIDENCE

    else:

        hybrid_policy = False

        inference_confidence = _validate_confidence(
            confidence
        )

    image_path = str(image_path)

    image = cv2.imread(image_path)

    if image is None:

        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    detector = _get_model()

    results = detector.predict(
        source=image_path,
        imgsz=IMAGE_SIZE,
        conf=inference_confidence,
        iou=NMS_IOU,
        max_det=MAX_DETECTIONS,
        rect=True,
        augment=False,
        device=DEVICE,
        verbose=False,
        save=False
    )

    detections = []

    for result in results:

        if result.boxes is None:

            continue

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence_score = float(box.conf[0])

            if class_id not in result.names:

                raise RuntimeError(
                    "Unknown detection class"
                )

            if (
                not math.isfinite(confidence_score)
                or not 0 <= confidence_score <= 1
            ):

                raise RuntimeError(
                    "Invalid detection confidence"
                )

            if hybrid_policy:

                threshold = CLASS_CONFIDENCE_OVERRIDES.get(
                    class_id,
                    DEFAULT_CONFIDENCE
                )

            else:

                threshold = inference_confidence

            if confidence_score < threshold:

                continue

            box_coordinates = [
                float(value)
                for value in box.xyxy[0].tolist()
            ]

            if len(box_coordinates) != 4:

                raise RuntimeError(
                    "Invalid detection bounding box"
                )

            if not all(
                math.isfinite(value)
                for value in box_coordinates
            ):

                raise RuntimeError(
                    "Non-finite detection coordinates"
                )

            x1, y1, x2, y2 = box_coordinates

            if not (
                0 <= x1 < x2 <= image_width
                and 0 <= y1 < y2 <= image_height
            ):

                raise RuntimeError(
                    "Invalid detection bounding-box geometry"
                )

            center_x = (x1 + x2) / 2

            if center_x < image_width / 3:

                position = "left"

            elif center_x < (2 * image_width / 3):

                position = "center"

            else:

                position = "right"

            detections.append({
                "object": result.names[class_id],
                "confidence": confidence_score,
                "box": box_coordinates,
                "position": position
            })

    return detections
