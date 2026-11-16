from ultralytics import YOLO

# Load your existing trained/pretrained YOLO11n weights
model = YOLO("models/yolo11n.pt")

print("\nStarting YOLO11n evaluation...")
print("Dataset: 100 COCO validation images")
print("Device: CPU")

metrics = model.val(
    data="datasets/coco_eval/data.yaml",
    imgsz=640,
    batch=8,
    device="cpu",
    conf=0.50,
    plots=True,
    project="runs/val",
    name="coco_eval_100",
    exist_ok=True
)

# Display evaluation metrics
print("\n========== YOLO11n EVALUATION RESULTS ==========")

print(f"Precision (mP): {metrics.box.mp:.4f}")
print(f"Recall (mR):    {metrics.box.mr:.4f}")
print(f"mAP@50:         {metrics.box.map50:.4f}")
print(f"mAP@50-95:      {metrics.box.map:.4f}")

print("\nEvaluation completed!")
