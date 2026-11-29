"""
Real-time face mask detection (two-stage):
    OpenCV DNN face detector (ResNet-SSD)  ->  MobileNetV2 mask classifier

Run `python download_face_detector.py` once to fetch the face detector files.

Examples:
    python detect_mask.py                              # webcam
    python detect_mask.py --source video.mp4 --save out.mp4
    python detect_mask.py --source photo.jpg --save result.jpg
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import tensorflow as tf

COLORS = {                      # BGR
    "with_mask": (0, 200, 0),
    "without_mask": (0, 0, 230),
    "mask_weared_incorrect": (0, 165, 255),
}
DEFAULT_COLOR = (255, 200, 0)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", default="0",
                   help="0 for webcam, or a video / image path")
    p.add_argument("--model", default="outputs/mask_classifier.keras")
    p.add_argument("--classes", default="outputs/class_names.json")
    p.add_argument("--proto", default="models/deploy.prototxt")
    p.add_argument("--weights", default="models/res10_300x300_ssd_iter_140000.caffemodel")
    p.add_argument("--conf", type=float, default=0.5, help="face detection threshold")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--save", default=None, help="write annotated output here")
    p.add_argument("--no-display", action="store_true")
    return p.parse_args()


def detect_faces(net, frame, conf_thr):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_thr:
            continue
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 - x1 > 10 and y2 - y1 > 10:
            boxes.append((x1, y1, x2, y2))
    return boxes


def classify_faces(model, frame, boxes, class_names, img_size):
    if not boxes:
        return []
    crops = []
    for x1, y1, x2, y2 in boxes:
        face = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        crops.append(cv2.resize(face, (img_size, img_size)).astype("float32"))
    probs = model.predict(np.stack(crops), verbose=0)   # model rescales internally
    results = []
    for p in probs:
        k = int(np.argmax(p))
        results.append((class_names[k], float(p[k])))
    return results


def draw(frame, boxes, results):
    for (x1, y1, x2, y2), (label, score) in zip(boxes, results):
        color = COLORS.get(label, DEFAULT_COLOR)
        text = f"{label.replace('_', ' ')} {score * 100:.0f}%"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - 8)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def process(frame, net, model, class_names, args):
    boxes = detect_faces(net, frame, args.conf)
    results = classify_faces(model, frame, boxes, class_names, args.img_size)
    return draw(frame, boxes, results)


def main():
    args = parse_args()
    for path in (args.model, args.classes, args.proto, args.weights):
        if not os.path.exists(path):
            raise SystemExit(f"Missing file: {path}\n"
                             "Train the classifier and run download_face_detector.py first.")

    net = cv2.dnn.readNetFromCaffe(args.proto, args.weights)
    model = tf.keras.models.load_model(args.model)
    with open(args.classes) as f:
        class_names = json.load(f)

    # Single image
    if args.source.lower().endswith(IMAGE_EXT):
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Cannot read image: {args.source}")
        out = process(frame, net, model, class_names, args)
        if args.save:
            cv2.imwrite(args.save, out)
        if not args.no_display:
            cv2.imshow("Face Mask Detection", out)
            cv2.waitKey(0)
        return

    # Webcam or video
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    writer = None
    prev = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = process(frame, net, model, class_names, args)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (w, h))
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("Face Mask Detection (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
