<!--
GITHUB "ABOUT" BOX (paste into the repo's gear icon next to About):

Description:
Real-time face mask detection using Python, OpenCV, MobileNetV2 transfer learning and YOLOv8. Classifies faces as with mask, without mask, or mask worn incorrectly.

Topics:
face-mask-detection, deep-learning, computer-vision, opencv, tensorflow, keras, mobilenetv2, yolov8, transfer-learning, object-detection, real-time, artificial-intelligence, python
-->

# 😷 Face Mask Detection

Real-time face mask detection using **Python, OpenCV, TensorFlow/Keras and YOLOv8**.
The system finds every face in an image, video file or webcam stream and labels it as:

- 🟢 `with_mask`
- 🔴 `without_mask`
- 🟠 `mask_weared_incorrect`

Two approaches are included so you can compare them on the same data.

| | Approach 1: Two-stage | Approach 2: One-stage |
|---|---|---|
| Pipeline | OpenCV ResNet-SSD face detector, then MobileNetV2 classifier | YOLOv8 predicts boxes and classes directly |
| Best for | Simplicity, edge devices | Crowds, multiple faces |
| Main metrics | Accuracy, precision, recall, F1, confusion matrix | mAP@0.5, precision, recall |

## Features

- Transfer learning with MobileNetV2 (frozen head training, then fine-tuning)
- Data augmentation and class weights for small, imbalanced datasets
- Converter from Pascal VOC annotations to YOLO labels or per-class face crops
- Real-time inference on webcam, video or image, with a live FPS counter
- Automatic evaluation: classification report, confusion matrix, training curves
- Optional TensorFlow Lite export for Raspberry Pi or mobile

## How it works

```
Frame -> Face detector (ResNet-SSD) -> Crop 224x224 -> MobileNetV2 -> Coloured box + label
```

**Classifier:** Input 224×224×3 → augmentation → rescale to [-1, 1] → MobileNetV2 (ImageNet weights) → global average pooling → dropout 0.5 → dense softmax.
Phase 1 trains the head (Adam, lr 1e-3). Phase 2 fine-tunes the upper backbone layers (lr 1e-5).

## Project structure

```
.
├── code/
│   ├── prepare_data.py            # VOC -> YOLO labels or face crops
│   ├── train_mask_classifier.py   # MobileNetV2 training + evaluation
│   ├── download_face_detector.py  # fetches OpenCV face detector files
│   ├── detect_mask.py             # real-time two-stage detection
│   ├── yolo_train.py              # YOLOv8 training
│   ├── yolo_detect.py             # real-time YOLOv8 detection
│   └── requirements.txt
├── docs/
│   ├── Face_Mask_Detection_Report.docx
│   └── Face_Mask_Detection_Presentation.pptx
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/face-mask-detection.git
cd face-mask-detection/code
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.9 or later. A GPU is optional (recommended for YOLOv8; Google Colab works well).

## Dataset

The dataset is **not included** in this repository. Download
[Face Mask Detection on Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
and unzip it into `code/raw/` so you have `raw/images/` and `raw/annotations/`.

For better results on the rare incorrect-mask class, add images from
[MaskedFace-Net](https://github.com/cabani/MaskedFace-Net) or a larger with/without-mask dataset.

```bash
python prepare_data.py crops --raw raw --out data/crops   # for Approach 1
python prepare_data.py yolo  --raw raw --out data/yolo    # for Approach 2
```

## Usage

### Approach 1: MobileNetV2 two-stage

```bash
python download_face_detector.py                          # once
python train_mask_classifier.py --data-dir data/crops     # train + evaluate
python detect_mask.py                                     # webcam (q to quit)
python detect_mask.py --source photo.jpg --save result.jpg
python detect_mask.py --source video.mp4 --save result.mp4
```

Outputs are saved in `outputs/`: model, `class_names.json`, `training_curves.png`,
`confusion_matrix.png` and `metrics.json`.

### Approach 2: YOLOv8

```bash
python yolo_train.py --data data/yolo/data.yaml --epochs 50
python yolo_detect.py                                     # webcam
python yolo_detect.py --source video.mp4 --save result.mp4
```

Best weights are saved to `runs/mask_yolov8/weights/best.pt`.

## Results

Fill this in after training, using your own test-split numbers
(`outputs/metrics.json` and `runs/mask_yolov8/`).

| Metric (test split) | MobileNetV2 two-stage | YOLOv8n |
|---|---|---|
| Accuracy | _fill in_ | n/a |
| Precision (macro) | _fill in_ | _fill in_ |
| Recall (macro) | _fill in_ | _fill in_ |
| F1-score (macro) | _fill in_ | n/a |
| mAP@0.5 | n/a | _fill in_ |
| FPS (your hardware) | _fill in_ | _fill in_ |

You can add `outputs/confusion_matrix.png` and a demo GIF here:

```md
![Confusion matrix](outputs/confusion_matrix.png)
![Demo](demo.gif)
```

## Limitations

- Occlusion, poor lighting and extreme head angles reduce accuracy.
- Masks worn below the nose or chin are hard to separate from other classes, and training data for them is scarce.
- Public datasets are limited in skin tones, mask types and camera conditions, so performance can vary across groups.
- In the two-stage pipeline, a missed face detection cannot be recovered by the classifier.

## Privacy and ethics

This project checks whether a mask is worn; it does **not** identify people. If you deploy it,
inform people, avoid storing images, process video on-device where possible, and keep a human
in the loop for any decision that affects someone.

## Future work

- Train on more diverse data for the incorrect-mask class
- Sound or e-mail alerts and anonymous count logging
- Gate or attendance-system integration
- Streamlit or Flask web interface
- Quantised TensorFlow Lite deployment on Raspberry Pi or Jetson Nano

## References

- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018
- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016
- Liu et al., *SSD: Single Shot MultiBox Detector*, ECCV 2016
- Cabani et al., *MaskedFace-Net*, Smart Health 2021
- Jocher et al., *Ultralytics YOLOv8*, 2023

## License

Released under the MIT License. Add a `LICENSE` file (GitHub offers an MIT template when you create one).

## Author

**[Your Name]** · [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-profile>)
