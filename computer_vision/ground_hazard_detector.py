"""Experimental ground hazard detector.

Shadow mode only.
Never use its predictions to authorize movement,
override navigation or generate voice warnings.
"""

import json
import hashlib
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DECISION_PATH = ROOT / (
    "runs/v1825_model_suitability/"
    "model_suitability_v1825.json"
)


class GroundHazardShadowDetector:

    def __init__(self):
        self._model = None
        self._load_error = None

    def _load_model(self):
        if self._model is not None:
            return

        if self._load_error is not None:
            raise RuntimeError(self._load_error)

        try:
            from ultralytics import YOLO

            decision = json.loads(
                DECISION_PATH.read_text(
                    encoding="utf-8-sig"
                )
            )

            if decision["integration_mode"] != "shadow_only":
                raise RuntimeError("Shadow approval missing")

            for key in [
                "navigation_authority",
                "voice_warning_authority",
                "direction_override_allowed",
                "urgency_override_allowed",
                "clear_path_inference_allowed",
                "deployment_approved"
            ]:
                if decision.get(key) is not False:
                    raise RuntimeError(
                        f"Unsafe permission: {key}"
                    )

            path = ROOT / decision["model_path"]

            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if digest != decision["model_sha256"]:
                raise RuntimeError("Model hash mismatch")

            model = YOLO(str(path))

            if model.names != {0: "ground_hazard"}:
                raise RuntimeError("Unexpected model classes")

            self._model = model

        except Exception as exc:
            self._load_error = str(exc)
            raise

    def detect(self, image):
        start = time.perf_counter()

        output = {
            "mode": "shadow_only",
            "status": "pending",
            "model": "optimized_v2",
            "confidence_threshold": 0.20,
            "detections": [],
            "detection_count": 0,
            "navigation_authority": False,
            "voice_warning_authority": False,
            "clear_path_verified": False,
            "latency_ms": None,
            "error": None
        }

        try:
            self._load_model()

            if isinstance(image, Path):
                image = str(image)

            results = self._model.predict(
                source=image,
                conf=0.20,
                iou=0.70,
                imgsz=640,
                device="cpu",
                max_det=300,
                verbose=False,
                save=False
            )

            if len(results) != 1:
                raise RuntimeError(
                    "Expected exactly one image result"
                )

            result = results[0]

            height, width = result.orig_shape

            detections = []

            if result.boxes is not None:
                for box in result.boxes:

                    x1, y1, x2, y2 = (
                        box.xyxy[0].tolist()
                    )

                    confidence = float(box.conf[0])
                    center_x = (x1 + x2) / 2

                    if center_x < width / 3:
                        position = "left"
                    elif center_x > 2 * width / 3:
                        position = "right"
                    else:
                        position = "center"

                    detections.append({
                        "class_name": "ground_hazard",
                        "confidence": round(confidence, 6),
                        "bbox": [
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2)
                        ],
                        "position": position,
                        "experimental": True
                    })

            output["detections"] = detections
            output["detection_count"] = len(detections)
            output["status"] = "completed"

        except Exception as exc:
            output["status"] = "error"
            output["error"] = str(exc)

        finally:
            output["latency_ms"] = round(
                (time.perf_counter() - start) * 1000,
                2
            )

        return output
