# Face Mask Detection (AI project)

Detects faces in an image, video or webcam stream and labels each one as
**with_mask**, **without_mask** or **mask_weared_incorrect**.

Two approaches are included:

| | Approach 1: Two-stage | Approach 2: One-stage |
|---|---|---|
| Pipeline | OpenCV face detector, then MobileNetV2 classifier | YOLOv8 predicts boxes and classes directly |
| Scripts | `train_mask_classifier.py`, `detect_mask.py` | `yolo_train.py`, `yolo_detect.py` |
| Main metrics | accuracy, precision, recall, F1, confusion matrix | mAP@0.5, precision, recall |

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

Download the Kaggle dataset **"Face Mask Detection"** (by Larxel / andrewmvd) and unzip it so that you have:

```
raw/images/*.png
raw/annotations/*.xml
```

Then convert it:

```bash
python prepare_data.py crops --raw raw --out data/crops   # for Approach 1
python prepare_data.py yolo  --raw raw --out data/yolo    # for Approach 2
```

The Kaggle set is small (about 850 images) and imbalanced (few "incorrect" masks).
For a stronger classifier, add images from the larger "with mask / without mask"
dataset or MaskedFace-Net by dropping them into the matching class folders in `data/crops/`.

## 3A. Approach 1: two-stage

```bash
python download_face_detector.py                          # once
python train_mask_classifier.py --data-dir data/crops     # trains and evaluates
python detect_mask.py                                     # webcam (press q to quit)
python detect_mask.py --source photo.jpg --save result.jpg
python detect_mask.py --source video.mp4 --save result.mp4
```

Training writes to `outputs/`:
`mask_classifier.keras`, `class_names.json`, `training_curves.png`,
`confusion_matrix.png`, `metrics.json` (use these numbers in your report).
Add `--export-tflite` for a Raspberry Pi / mobile model.

## 3B. Approach 2: YOLOv8

```bash
python yolo_train.py --data data/yolo/data.yaml --epochs 50
python yolo_detect.py                                     # webcam
python yolo_detect.py --source video.mp4 --save result.mp4
```

Weights are saved to `runs/mask_yolov8/weights/best.pt`; curves, PR curve and
confusion matrix are in `runs/mask_yolov8/`. Use `--device 0` for a GPU.

## Tips

- Training on CPU works for the classifier (small data) but a free Google Colab GPU is much faster for YOLOv8.
- If a class is rare, the classifier already uses class weights; also check the confusion matrix.
- Lower `--conf` in `detect_mask.py` (for example 0.3) if small or far faces are missed.
- If the webcam does not open, try `--source 1`.
- Always report results measured on the held-out **test** split, not training or validation.

## Project files

```
train_mask_classifier.py   MobileNetV2 transfer learning + evaluation
detect_mask.py             real-time two-stage detection
yolo_train.py / yolo_detect.py   YOLOv8 variant
prepare_data.py            VOC -> YOLO labels or face crops
download_face_detector.py  fetches the OpenCV face detector
requirements.txt
```
