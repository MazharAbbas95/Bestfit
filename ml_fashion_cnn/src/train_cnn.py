"""Train and evaluate the TensorFlow/Keras CNN for Fashion-MNIST garment & BestFit pairing."""

from __future__ import annotations

import gzip
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import (
    CACHE_DIR,
    CLASS_TO_BESTFIT,
    FASHION_MNIST_CLASSES,
    IMG_COLS,
    IMG_ROWS,
    MODELS_DIR,
    NUM_CLASSES,
    RANDOM_STATE,
    REPORTS_DIR,
)

ZALANDO_MIRROR = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion"


def _load_fashion_mnist_from_mirror(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train_x": "train-images-idx3-ubyte.gz",
        "train_y": "train-labels-idx1-ubyte.gz",
        "test_x": "t10k-images-idx3-ubyte.gz",
        "test_y": "t10k-labels-idx1-ubyte.gz",
    }
    paths: Dict[str, Path] = {}
    for key, fname in files.items():
        dest = cache_dir / fname
        if not dest.exists():
            urllib.request.urlretrieve(f"{ZALANDO_MIRROR}/{fname}", dest)
        paths[key] = dest

    with gzip.open(paths["train_y"], "rb") as f:
        y_train = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with gzip.open(paths["train_x"], "rb") as f:
        x_train = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y_train), IMG_ROWS, IMG_COLS)
    with gzip.open(paths["test_y"], "rb") as f:
        y_test = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with gzip.open(paths["test_x"], "rb") as f:
        x_test = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y_test), IMG_ROWS, IMG_COLS)
    return x_train, y_train, x_test, y_test


def load_fashion_mnist_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "fashion_mnist.npz"
    try:
        (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
        np.savez_compressed(npz_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
        return x_train, y_train, x_test, y_test
    except Exception:
        if npz_path.exists():
            data = np.load(npz_path)
            return data["x_train"], data["y_train"], data["x_test"], data["y_test"]
        return _load_fashion_mnist_from_mirror(CACHE_DIR)


def build_regularized_fashion_cnn() -> keras.Model:
    """Build the regularized Fashion-MNIST Conv2D model matching the Kaggle notebook specification."""
    inputs = keras.Input(shape=(IMG_ROWS, IMG_COLS, 1), name="garment_gray_28x28")
    x = layers.Conv2D(32, kernel_size=(3, 3), activation="relu", kernel_initializer="he_normal")(inputs)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, kernel_size=(3, 3), activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, kernel_size=(3, 3), activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Flatten()(x)
    embedding = layers.Dense(128, activation="relu", name="style_embedding")(x)
    x = layers.Dropout(0.3)(embedding)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="bestfit_fashion_mnist_cnn")
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    return model


def _save_training_curves(history: Dict[str, list], out_path: Path) -> None:
    epochs = list(range(1, len(history["accuracy"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["accuracy"], label="Train Accuracy", color="#101329", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], label="Validation Accuracy", color="#9E62C6", linewidth=2)
    axes[0].set_title("Fashion-MNIST CNN Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["loss"], label="Train Loss", color="#101329", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], label="Validation Loss", color="#E05A47", linewidth=2)
    axes[1].set_title("Fashion-MNIST CNN Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Cross-Entropy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=FASHION_MNIST_CLASSES,
        yticklabels=FASHION_MNIST_CLASSES,
        ylabel="True Class",
        xlabel="Predicted Class",
        title="Fashion-MNIST CNN Test Confusion Matrix (n=10,000)",
    )
    plt.setp(ax.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > thresh else "#101329",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def train_and_evaluate(epochs: int = 20, batch_size: int = 128) -> Dict[str, object]:
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    x_raw, y_raw, x_test_raw, y_test = load_fashion_mnist_data()

    x_all = (x_raw.astype(np.float32) / 255.0).reshape(-1, IMG_ROWS, IMG_COLS, 1)
    x_test = (x_test_raw.astype(np.float32) / 255.0).reshape(-1, IMG_ROWS, IMG_COLS, 1)

    x_train, x_val, y_train, y_val = train_test_split(
        x_all,
        y_raw,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_raw,
    )

    model = build_regularized_fashion_cnn()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    probs = model.predict(x_test, batch_size=256, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    top2_preds = np.argsort(probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_test[i] in top2_preds[i] for i in range(len(y_test))]))

    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(
        y_test,
        y_pred,
        target_names=FASHION_MNIST_CLASSES,
        output_dict=True,
    )
    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=FASHION_MNIST_CLASSES,
    )

    t_inf0 = time.perf_counter()
    _ = model.predict(x_test[:100], batch_size=100, verbose=0)
    inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / 100.0

    model_path = MODELS_DIR / "fashion_mnist_cnn.keras"
    model.save(model_path)

    curves_path = REPORTS_DIR / "fashion_cnn_training_curves.png"
    cm_path = REPORTS_DIR / "fashion_cnn_confusion_matrix.png"
    _save_training_curves(history.history, curves_path)
    _save_confusion_matrix(cm, cm_path)

    total_train_sec = round(time.perf_counter() - t0, 2)
    best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)

    metadata = {
        "model_version": "bestfit-fashion-cnn-v1",
        "architecture": "Conv2D(32)->MaxPool->Drop(0.25)->Conv2D(64)->MaxPool->Drop(0.25)->Conv2D(128)->Drop(0.4)->Flatten->Dense(128)->Drop(0.3)->Dense(10)",
        "input_shape": [IMG_ROWS, IMG_COLS, 1],
        "num_classes": NUM_CLASSES,
        "classes": FASHION_MNIST_CLASSES,
        "class_to_bestfit": CLASS_TO_BESTFIT,
        "dataset": {
            "name": "Zalando Fashion-MNIST (60,000 train + 10,000 test, 28x28 grayscale)",
            "train_samples": int(len(x_train)),
            "val_samples": int(len(x_val)),
            "test_samples": int(len(x_test)),
        },
        "training": {
            "epochs_ran": int(len(history.history["accuracy"])),
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "best_val_accuracy": round(float(max(history.history["val_accuracy"])), 4),
            "duration_sec": total_train_sec,
        },
        "test_metrics": {
            "test_loss": round(float(test_loss), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "top2_accuracy": round(top2_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "inference_ms_per_sample": round(float(inf_ms), 3),
        },
        "per_class_metrics": {
            cls_name: {
                "precision": round(float(cls_report[cls_name]["precision"]), 4),
                "recall": round(float(cls_report[cls_name]["recall"]), 4),
                "f1": round(float(cls_report[cls_name]["f1-score"]), 4),
                "support": int(cls_report[cls_name]["support"]),
            }
            for cls_name in FASHION_MNIST_CLASSES
        },
    }

    meta_path = MODELS_DIR / "cnn_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_md = [
        "# BestFit Fashion-MNIST CNN Training & Evaluation Report",
        "",
        f"- **Model Version**: `{metadata['model_version']}`",
        f"- **Architecture**: `{metadata['architecture']}`",
        f"- **Dataset Split**: Train `{len(x_train):,}` / Val `{len(x_val):,}` / Test `{len(x_test):,}`",
        f"- **Epochs Ran**: `{metadata['training']['epochs_ran']}` (Best epoch `{best_epoch}`, val accuracy `{metadata['training']['best_val_accuracy']:.4f}`)",
        f"- **Test Accuracy**: `{metadata['test_metrics']['accuracy']:.4f}`",
        f"- **Test Top-2 Accuracy**: `{metadata['test_metrics']['top2_accuracy']:.4f}`",
        f"- **Macro F1**: `{metadata['test_metrics']['macro_f1']:.4f}`",
        f"- **Test Loss**: `{metadata['test_metrics']['test_loss']:.4f}`",
        f"- **CPU Inference Latency**: `{metadata['test_metrics']['inference_ms_per_sample']:.3f} ms/sample`",
        "",
        "## Per-Class Classification Report",
        "```text",
        cls_report_text.strip(),
        "```",
    ]
    (REPORTS_DIR / "fashion_cnn_evaluation_report.md").write_text("\n".join(report_md), encoding="utf-8")
    print(json.dumps(metadata["test_metrics"], indent=2))
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
