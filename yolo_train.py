"""
Train YOLOv8 directly on mask / no-mask boxes (Approach 2).

    python prepare_data.py yolo --raw raw --out data/yolo
    python yolo_train.py --data data/yolo/data.yaml
"""
import argparse

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/yolo/data.yaml")
p.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m .pt (n is fastest)")
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU")
a = p.parse_args()

model = YOLO(a.model)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=a.device, patience=15, project="runs", name="mask_yolov8")

m = model.val(split="test")   # evaluate on the held-out test split
print(f"\nTest  mAP@0.5: {m.box.map50:.3f} | mAP@0.5:0.95: {m.box.map:.3f} | "
      f"precision: {m.box.mp:.3f} | recall: {m.box.mr:.3f}")
print("Best weights: runs/mask_yolov8/weights/best.pt")
