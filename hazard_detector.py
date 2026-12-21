import os
from pathlib import Path
from ultralytics import YOLO

HAZARD_MODEL_ENABLED = os.getenv("VISIONASSIST_HAZARD_MODEL", "0") == "1"
HAZARD_MODEL_PATH = Path(
    os.getenv(
        "VISIONASSIST_HAZARD_WEIGHTS",
        r"runs\detect\runs\hazard_train\v20_full_rdd_60ep\weights\best.pt",
    )
)
HAZARD_CONF = float(os.getenv("VISIONASSIST_HAZARD_CONF", "0.15"))

hazard_model = None
if HAZARD_MODEL_ENABLED and HAZARD_MODEL_PATH.exists():
    hazard_model = YOLO(str(HAZARD_MODEL_PATH))
    print(f"[HazardLayer] Loaded {HAZARD_MODEL_PATH} (conf={HAZARD_CONF})")
elif HAZARD_MODEL_ENABLED:
    print(f"[HazardLayer] Weights not found at {HAZARD_MODEL_PATH}; running disabled.")


def detect_road_hazards(frame, conf: float = HAZARD_CONF):
    """Run optional secondary pothole / alligator_crack detection on a frame."""
    if hazard_model is None:
        return []
    results = hazard_model.predict(
        source=frame, conf=conf, imgsz=640, device="cpu", verbose=False
    )
    hazards = []
    if not results:
        return hazards
    res = results[0]
    if res.boxes is None or len(res.boxes) == 0:
        return hazards
    names = res.names or {0: "pothole", 1: "alligator_crack"}
    for cls_t, conf_t, xyxy_t in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy):
        x1, y1, x2, y2 = [int(v) for v in xyxy_t.tolist()]
        hazards.append(
            {
                "label": names.get(int(cls_t.item()), str(int(cls_t.item()))),
                "conf": round(float(conf_t.item()), 3),
                "box": (x1, y1, x2, y2),
            }
        )
    return hazards
