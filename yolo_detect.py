"""
Real-time YOLOv8 mask detection.

    python yolo_detect.py                                  # webcam
    python yolo_detect.py --source video.mp4 --save out.mp4
    python yolo_detect.py --source photo.jpg --save out.jpg
"""
import argparse
import time

import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", default="runs/mask_yolov8/weights/best.pt")
p.add_argument("--source", default="0")
p.add_argument("--conf", type=float, default=0.4)
p.add_argument("--save", default=None)
p.add_argument("--no-display", action="store_true")
a = p.parse_args()

model = YOLO(a.weights)

if a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
    frame = cv2.imread(a.source)
    out = model.predict(frame, conf=a.conf, verbose=False)[0].plot()
    if a.save:
        cv2.imwrite(a.save, out)
    if not a.no_display:
        cv2.imshow("YOLOv8 Mask Detection", out)
        cv2.waitKey(0)
    raise SystemExit

cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
if not cap.isOpened():
    raise SystemExit(f"Cannot open source: {a.source}")

writer, prev, fps = None, time.time(), 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out = model.predict(frame, conf=a.conf, verbose=False)[0].plot()
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
    prev = now
    cv2.putText(out, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if a.save:
        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
        writer.write(out)
    if not a.no_display:
        cv2.imshow("YOLOv8 Mask Detection (press q to quit)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()
