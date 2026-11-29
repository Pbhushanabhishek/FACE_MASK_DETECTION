"""
Train a MobileNetV2 mask classifier (Approach 1, stage 2) with transfer learning.

Expected dataset layout (one sub-folder per class):
    data/crops/
        with_mask/            *.jpg
        without_mask/         *.jpg
        mask_weared_incorrect/ *.jpg   (optional third class)

Usage:
    python train_mask_classifier.py --data-dir data/crops
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", default="data/crops")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=10,
                   help="Phase 1: train only the new classification head")
    p.add_argument("--epochs-finetune", type=int, default=10,
                   help="Phase 2: fine-tune the top of MobileNetV2")
    p.add_argument("--fine-tune-at", type=int, default=100,
                   help="Layers below this index stay frozen in phase 2")
    p.add_argument("--export-tflite", action="store_true")
    return p.parse_args()


def list_images(data_dir):
    class_names = sorted(d for d in os.listdir(data_dir)
                         if os.path.isdir(os.path.join(data_dir, d)))
    if len(class_names) < 2:
        raise SystemExit(f"Need at least 2 class folders inside {data_dir}")
    per_class = {}
    for name in class_names:
        folder = os.path.join(data_dir, name)
        files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                 if f.lower().endswith(IMG_EXT)]
        if files:                       # ignore empty class folders
            per_class[name] = files
    class_names = sorted(per_class)
    if len(class_names) < 2:
        raise SystemExit(f"Need at least 2 non-empty class folders inside {data_dir}")
    paths, labels = [], []
    for idx, name in enumerate(class_names):
        paths += per_class[name]
        labels += [idx] * len(per_class[name])
    return class_names, np.array(paths), np.array(labels)


def make_ds(paths, labels, img_size, batch_size, training):
    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def build_model(num_classes, img_size):
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.2),
    ], name="augmentation")  # active only during training

    base = MobileNetV2(input_shape=(img_size, img_size, 3),
                       include_top=False, weights="imagenet")
    base.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3))      # raw RGB, 0-255
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)           # MobileNetV2 range [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mask_classifier"), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def plot_history(histories, out_path):
    acc = sum((h.history["accuracy"] for h in histories), [])
    val_acc = sum((h.history["val_accuracy"] for h in histories), [])
    loss = sum((h.history["loss"] for h in histories), [])
    val_loss = sum((h.history["val_loss"] for h in histories), [])
    boundary = len(histories[0].history["loss"]) - 0.5

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, tr, va, title in ((ax[0], acc, val_acc, "Accuracy"),
                             (ax[1], loss, val_loss, "Loss")):
        a.plot(tr, label="train")
        a.plot(va, label="validation")
        a.axvline(boundary, color="gray", linestyle="--", label="fine-tuning starts")
        a.set_title(title)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(args.out_dir, exist_ok=True)

    class_names, paths, labels = list_images(args.data_dir)
    print(f"Classes: {class_names}  |  images: {len(paths)}")

    # Stratified 70 / 15 / 15 split
    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    train_ds = make_ds(p_train, y_train, args.img_size, args.batch_size, True)
    val_ds = make_ds(p_val, y_val, args.img_size, args.batch_size, False)
    test_ds = make_ds(p_test, y_test, args.img_size, args.batch_size, False)

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(np.unique(y_train), weights)}
    print("Class weights:", class_weight)

    model, base = build_model(len(class_names), args.img_size)
    ckpt = os.path.join(args.out_dir, "mask_classifier.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy",
                                           save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                             patience=2, min_lr=1e-7),
    ]

    # Phase 1: train the head only
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
                   class_weight=class_weight, callbacks=callbacks)

    # Phase 2: fine-tune the top layers of MobileNetV2 with a small learning rate
    base.trainable = True
    for layer in base.layers[:args.fine_tune_at]:
        layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune,
                   class_weight=class_weight, callbacks=callbacks)

    plot_history([h1, h2], os.path.join(args.out_dir, "training_curves.png"))

    # Final evaluation on the untouched test split
    probs = model.predict(test_ds)
    y_pred = probs.argmax(axis=1)
    y_true = np.concatenate([y for _, y in test_ds])

    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, target_names=class_names,
                                zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    model.save(ckpt)
    with open(os.path.join(args.out_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"accuracy": report["accuracy"], "report": report,
                   "confusion_matrix": cm.tolist()}, f, indent=2)

    if args.export_tflite:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        with open(os.path.join(args.out_dir, "mask_classifier.tflite"), "wb") as f:
            f.write(converter.convert())

    print(f"\nSaved model, curves, confusion matrix and metrics to: {args.out_dir}/")


if __name__ == "__main__":
    main()
