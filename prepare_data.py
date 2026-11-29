"""
Prepare the Kaggle "Face Mask Detection" dataset (Pascal VOC annotations).

Expected raw layout:
    raw/images/*.png
    raw/annotations/*.xml

Two modes:
  yolo   -> YOLO-format dataset (images + txt labels + data.yaml) for YOLOv8
  crops  -> one cropped-face folder per class for the MobileNetV2 classifier

    python prepare_data.py yolo  --raw raw --out data/yolo
    python prepare_data.py crops --raw raw --out data/crops
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    size = root.find("size")
    w, h = int(size.findtext("width")), int(size.findtext("height"))
    objects = []
    for obj in root.iter("object"):
        name = obj.findtext("name")
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        box = [int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
        objects.append((name, *box))
    return filename, w, h, objects


def find_image(img_dir, filename, stem):
    cand = img_dir / filename if filename else None
    if cand and cand.exists():
        return cand
    for ext in (".png", ".jpg", ".jpeg"):
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def to_yolo(args):
    raw, out = Path(args.raw), Path(args.out)
    xmls = sorted((raw / "annotations").glob("*.xml"))
    random.Random(42).shuffle(xmls)
    n = len(xmls)
    splits = {"train": xmls[:int(0.70 * n)],
              "val": xmls[int(0.70 * n):int(0.85 * n)],
              "test": xmls[int(0.85 * n):]}
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for xml in items:
            filename, w, h, objects = parse_voc(xml)
            img = find_image(raw / "images", filename, xml.stem)
            if img is None:
                continue
            shutil.copy(img, out / "images" / split / img.name)
            lines = []
            for name, x1, y1, x2, y2 in objects:
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n{names}\n")
    print(f"YOLO dataset written to {out}  (config: {out / 'data.yaml'})")


def to_crops(args):
    raw, out = Path(args.raw), Path(args.out)
    for c in CLASSES:
        (out / c).mkdir(parents=True, exist_ok=True)
    count = 0
    for xml in sorted((raw / "annotations").glob("*.xml")):
        filename, w, h, objects = parse_voc(xml)
        img_path = find_image(raw / "images", filename, xml.stem)
        if img_path is None:
            continue
        img = Image.open(img_path).convert("RGB")
        for i, (name, x1, y1, x2, y2) in enumerate(objects):
            if (x2 - x1) < args.min_size or (y2 - y1) < args.min_size:
                continue  # skip tiny faces; they hurt the classifier
            img.crop((x1, y1, x2, y2)).save(out / name / f"{img_path.stem}_{i}.jpg")
            count += 1
    print(f"Saved {count} face crops to {out}")
    for c in CLASSES:
        print(f"  {c}: {len(list((out / c).glob('*.jpg')))}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=["yolo", "crops"])
    p.add_argument("--raw", default="raw")
    p.add_argument("--out", default=None)
    p.add_argument("--min-size", type=int, default=20)
    a = p.parse_args()
    if a.out is None:
        a.out = "data/yolo" if a.mode == "yolo" else "data/crops"
    to_yolo(a) if a.mode == "yolo" else to_crops(a)
