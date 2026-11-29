"""Evaluate EcoSort on the held-out test split and create report assets.

Outputs (all based on real measurements, never invented):
    ml/model/metrics.json
    ml/model/model_meta.json  (demo flag cleared)
    static/img/confusion_matrix.png
    static/img/training_curves.png

Usage:
    python ml/evaluate.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from database.db import CLASS_DISPLAY, CLASS_NAMES
from ml.predict import apply_temperature
from ml.preprocess import IMAGE_SIZE, build_tta_views, load_rgb, resize_rgb

MODEL_DIR = ROOT / "ml" / "model"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGE_DIR = ROOT / "static" / "img"
MAIN_MODEL = MODEL_DIR / "ecosort_model.keras"
BASELINE_MODEL = MODEL_DIR / "baseline_cnn.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
META_PATH = MODEL_DIR / "model_meta.json"

FOREST = "#0F4C3A"
TEAL = "#14B8A6"
AMBER = "#D97706"

BACKBONE_DISPLAY_NAMES = {
    "efficientnetv2-b0": "EfficientNetV2B0 transfer learning",
    "efficientnetv2-b2": "EfficientNetV2B2 transfer learning",
    "mobilenetv2": "MobileNetV2 transfer learning",
}


def resolve_input_size(model: tf.keras.Model) -> tuple[int, int]:
    """Return (width, height) expected by ``model``."""
    shape = getattr(model, "input_shape", None)
    if shape and len(shape) == 4 and shape[1] and shape[2]:
        return (int(shape[2]), int(shape[1]))
    return IMAGE_SIZE


def _source_from_filename(path: Path) -> str:
    stem = path.stem.lower()
    if "_tn_" in stem:
        return "trashnet"
    if "_g12_" in stem:
        return "garbage12"
    return "other"


def load_split_with_sources(
    split_name: str, image_size: tuple[int, int] = IMAGE_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[str] = []
    for index, name in enumerate(CLASS_NAMES):
        files = sorted((PROCESSED_DIR / split_name / name).glob("*"))
        print(f"  {split_name}/{name:<10} {len(files):4d} images")
        for path in files:
            try:
                images.append(resize_rgb(load_rgb(path), size=image_size))
                labels.append(index)
                sources.append(_source_from_filename(path))
            except Exception as exc:  # noqa: BLE001
                print(f"  Skipping {path}: {exc}")
    if not images:
        raise SystemExit(f"No {split_name} images found. Run ml/prepare_data.py first.")
    return np.stack(images), np.asarray(labels, dtype=np.int32), np.asarray(sources)


def load_test_set(
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    images, labels, _ = load_split_with_sources("test", image_size=image_size)
    return images, labels


def _make_forward_fn(model: tf.keras.Model, image_size: tuple[int, int]):
    width, height = image_size
    signature = [tf.TensorSpec(shape=[None, height, width, 3], dtype=tf.float32)]

    @tf.function(input_signature=signature, reduce_retracing=True)
    def _forward(batch_tensor):
        return model(batch_tensor, training=False)

    return _forward


def predict_batches(
    model: tf.keras.Model,
    images: np.ndarray,
    batch_size: int = 32,
    use_tta: bool = False,
) -> np.ndarray:
    image_size = resolve_input_size(model)
    forward = _make_forward_fn(model, image_size)
    probabilities = []
    if not use_tta:
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].astype(np.float32) / 255.0
            preds = forward(tf.convert_to_tensor(batch, dtype=tf.float32)).numpy()
            probabilities.append(preds)
        return np.concatenate(probabilities, axis=0)

    tta_chunk = max(1, batch_size // 4)
    for start in range(0, len(images), tta_chunk):
        subset = images[start : start + tta_chunk].astype(np.float32) / 255.0
        views = np.stack([build_tta_views(img) for img in subset], axis=0)
        flat = views.reshape((-1, views.shape[2], views.shape[3], 3))
        preds = forward(tf.convert_to_tensor(flat, dtype=tf.float32)).numpy()
        preds = preds.reshape((len(subset), views.shape[1], -1)).mean(axis=1)
        probabilities.append(preds)
    return np.concatenate(probabilities, axis=0)


def negative_log_likelihood(labels: np.ndarray, probabilities: np.ndarray) -> float:
    chosen = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, n_bins: int = 15
) -> float:
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(labels))
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        if low == 0.0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if not np.any(mask):
            continue
        acc = float(np.mean(correct[mask]))
        conf = float(np.mean(confidences[mask]))
        ece += (float(np.sum(mask)) / total) * abs(acc - conf)
    return float(ece)


def fit_temperature(
    val_labels: np.ndarray, val_probabilities: np.ndarray
) -> tuple[float, float, float]:
    """Fit temperature scaling scalar on the validation split only."""
    nll_before = negative_log_likelihood(val_labels, val_probabilities)
    result = minimize_scalar(
        lambda t: negative_log_likelihood(
            val_labels, apply_temperature(val_probabilities, float(t))
        ),
        bounds=(0.35, 3.0),
        method="bounded",
    )
    candidate_t = float(result.x) if result.success else 1.0
    nll_after = negative_log_likelihood(
        val_labels, apply_temperature(val_probabilities, candidate_t)
    )
    if nll_after >= nll_before:
        return 1.0, nll_before, nll_before
    return candidate_t, nll_before, nll_after


def bootstrap_confidence_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute 95% percentile bootstrap intervals on held-out predictions."""
    rng = np.random.default_rng(seed)
    preds = np.argmax(probabilities, axis=1)
    n = len(labels)
    present_labels = sorted(set(labels.tolist()))
    accs = np.empty(n_resamples, dtype=np.float64)
    f1s = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y_true = labels[idx]
        y_pred = preds[idx]
        accs[i] = float(np.mean(y_true == y_pred))
        f1s[i] = float(
            f1_score(
                y_true,
                y_pred,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        )
    return {
        "accuracy": [
            round(float(np.percentile(accs, 2.5)), 4),
            round(float(np.percentile(accs, 97.5)), 4),
        ],
        "macro_f1": [
            round(float(np.percentile(f1s, 2.5)), 4),
            round(float(np.percentile(f1s, 97.5)), 4),
        ],
    }


def metrics_by_source(
    labels: np.ndarray, probabilities: np.ndarray, sources: np.ndarray
) -> dict:
    preds = np.argmax(probabilities, axis=1)
    slices: dict = {}
    for src in ("trashnet", "garbage12", "other"):
        mask = sources == src
        count = int(np.sum(mask))
        if count == 0:
            continue
        y_true = labels[mask]
        y_pred = preds[mask]
        present = sorted(set(y_true.tolist()))
        slices[src] = {
            "total": count,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(
                float(
                    f1_score(
                        y_true,
                        y_pred,
                        labels=present,
                        average="macro",
                        zero_division=0,
                    )
                ),
                4,
            ),
        }
    return slices


def metrics_for_predictions(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = np.argmax(probabilities, axis=1)
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(
        matrix.astype(float),
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    per_class = {}
    for name in CLASS_NAMES:
        row = report[name]
        per_class[name] = {
            "precision": round(float(row["precision"]), 4),
            "recall": round(float(row["recall"]), 4),
            "f1": round(float(row["f1-score"]), 4),
            "support": int(row["support"]),
        }

    return {
        "total": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_precision": round(float(report["weighted avg"]["precision"]), 4),
        "weighted_recall": round(float(report["weighted avg"]["recall"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_normalized": np.round(normalised, 4).tolist(),
    }


def plot_confusion(matrix: list[list[int]], path: Path) -> None:
    labels = [CLASS_DISPLAY[name] for name in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=True,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title("EcoSort confusion matrix - held-out test set", fontsize=13, pad=14)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_training(
    history_path: Path, path: Path, model_title: str = "Transfer model"
) -> None:
    if not history_path.exists():
        return
    record = json.loads(history_path.read_text(encoding="utf-8"))
    head = record.get("transfer", {}).get("head", {})
    fine = record.get("transfer", {}).get("finetune", {})
    if not head:
        return

    def join(key):
        return list(head.get(key, [])) + list(fine.get(key, []))

    train_acc = join("accuracy")
    val_acc = join("val_accuracy")
    train_loss = join("loss")
    val_loss = join("val_loss")
    if not train_acc:
        return
    epochs = list(range(1, len(train_acc) + 1))
    head_epochs = len(head.get("accuracy", []))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, train_values, val_values, title in (
        (axes[0], train_acc, val_acc, "Accuracy"),
        (axes[1], train_loss, val_loss, "Loss"),
    ):
        ax.plot(epochs, train_values, color=FOREST, linewidth=2, label="Training")
        ax.plot(epochs, val_values, color=TEAL, linewidth=2, label="Validation")
        if fine:
            boundary = head_epochs + 0.5
            ax.axvline(boundary, color=AMBER, linestyle="--", linewidth=1.2)
            ax.text(
                boundary + 0.2,
                ax.get_ylim()[1] * 0.96,
                "fine-tuning",
                color=AMBER,
                fontsize=8,
                va="top",
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle(f"EcoSort {model_title} training", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    if not MAIN_MODEL.exists():
        raise SystemExit("ml/model/ecosort_model.keras not found. Run ml/train.py first.")
    if not CLASS_NAMES_PATH.exists():
        raise SystemExit("ml/model/class_names.json not found. Run ml/train.py first.")

    if not (PROCESSED_DIR / "test").exists():
        raise SystemExit("data/processed/test not found. Run ml/prepare_data.py first.")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    training_record = {}
    if (MODEL_DIR / "training_history.json").exists():
        training_record = json.loads(
            (MODEL_DIR / "training_history.json").read_text(encoding="utf-8")
        )
    settings = training_record.get("settings", {})
    backbone_key = str(settings.get("backbone") or meta.get("backbone") or "mobilenetv2")
    backbone_name = BACKBONE_DISPLAY_NAMES.get(
        backbone_key, meta.get("model_name", "Transfer learning CNN")
    )

    print("Loading model ...")
    model = tf.keras.models.load_model(MAIN_MODEL, compile=False, safe_mode=True)
    image_size = resolve_input_size(model)
    print(f"Resolved model input size: {image_size}")

    print("Loading validation and held-out test sets ...")
    val_images, val_labels, _ = load_split_with_sources("val", image_size=image_size)
    images, labels, test_sources = load_split_with_sources("test", image_size=image_size)
    print(f"Validation images: {len(val_images)} | Test images: {len(images)}")

    print("Running single-view and 4-view TTA predictions ...")
    single_probs = predict_batches(model, images, use_tta=False)
    tta_val_probs = predict_batches(model, val_images, use_tta=True)
    tta_test_raw = predict_batches(model, images, use_tta=True)

    temperature, nll_val_before, nll_val_after = fit_temperature(
        val_labels, tta_val_probs
    )
    tta_val_cal = apply_temperature(tta_val_probs, temperature)
    tta_test_cal = apply_temperature(tta_test_raw, temperature)

    single_metrics = metrics_for_predictions(labels, single_probs)
    test_metrics = metrics_for_predictions(labels, tta_test_cal)
    test_metrics["ci_95"] = bootstrap_confidence_intervals(labels, tta_test_cal)
    slice_metrics = metrics_by_source(labels, tta_test_cal, test_sources)

    confs = np.max(tta_test_cal, axis=1)
    preds = np.argmax(tta_test_cal, axis=1)
    mask_60 = confs >= 0.60
    selective_cov_60 = float(np.mean(mask_60))
    selective_acc_60 = float(np.mean(preds[mask_60] == labels[mask_60])) if np.any(mask_60) else 0.0

    calibration = {
        "method": "temperature_scaling",
        "fit_split": "val",
        "temperature": round(temperature, 4),
        "nll_val_before": round(nll_val_before, 4),
        "nll_val_after": round(nll_val_after, 4),
        "nll_test_before": round(negative_log_likelihood(labels, tta_test_raw), 4),
        "nll_test_after": round(negative_log_likelihood(labels, tta_test_cal), 4),
        "ece_val_before": round(expected_calibration_error(val_labels, tta_val_probs), 4),
        "ece_val_after": round(expected_calibration_error(val_labels, tta_val_cal), 4),
        "ece_test_before": round(expected_calibration_error(labels, tta_test_raw), 4),
        "ece_test_after": round(expected_calibration_error(labels, tta_test_cal), 4),
        "selective_coverage_60": round(selective_cov_60, 4),
        "selective_accuracy_60": round(selective_acc_60, 4),
    }

    print(
        f"Single-view : acc {single_metrics['accuracy']:.4f} | macro F1 {single_metrics['macro_f1']:.4f}"
    )
    print(
        f"4-view TTA  : acc {test_metrics['accuracy']:.4f} "
        f"(95% CI {test_metrics['ci_95']['accuracy'][0]:.4f}-{test_metrics['ci_95']['accuracy'][1]:.4f}) | "
        f"macro F1 {test_metrics['macro_f1']:.4f}"
    )
    print(
        f"Calibration : T={calibration['temperature']:.4f} | "
        f"test ECE {calibration['ece_test_before']:.4f} -> {calibration['ece_test_after']:.4f} | "
        f"@60% cov={calibration['selective_coverage_60']:.3f} acc={calibration['selective_accuracy_60']:.3f}"
    )
    for src, row in slice_metrics.items():
        print(f"  Slice {src:<10}: n={row['total']} acc={row['accuracy']:.4f} f1={row['macro_f1']:.4f}")

    baseline_metrics = None
    if BASELINE_MODEL.exists():
        print("Evaluating custom CNN baseline ...")
        baseline = tf.keras.models.load_model(
            BASELINE_MODEL, compile=False, safe_mode=True
        )
        base_size = resolve_input_size(baseline)
        base_images = (
            images
            if base_size == image_size
            else load_test_set(image_size=base_size)[0]
        )
        baseline_probabilities = predict_batches(baseline, base_images, use_tta=False)
        baseline_metrics = metrics_for_predictions(labels, baseline_probabilities)
        print(
            f"Baseline accuracy {baseline_metrics['accuracy']:.4f} | "
            f"macro F1 {baseline_metrics['macro_f1']:.4f}"
        )

    print("Creating confusion matrix and training curves ...")
    plot_confusion(test_metrics["confusion_matrix"], IMAGE_DIR / "confusion_matrix.png")
    plot_training(
        MODEL_DIR / "training_history.json",
        IMAGE_DIR / "training_curves.png",
        model_title=backbone_name.replace(" transfer learning", ""),
    )

    summary_path = PROCESSED_DIR / "split_counts.json"
    dataset_summary = {}
    if summary_path.exists():
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    metrics = {
        "demo": False,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "name": f"{backbone_name} (head + fine-tuned, 4-view TTA)",
            "backbone": backbone_key,
            "file": MAIN_MODEL.name,
            "input_size": list(image_size),
            "parameters": int(model.count_params()),
            "tta_enabled": True,
            "tta_views": 4,
            "temperature": calibration["temperature"],
            "classes": list(CLASS_NAMES),
        },
        "dataset": {
            "sources": dataset_summary.get("sources", {}),
            "total_images": dataset_summary.get("total_images"),
            "split_totals": dataset_summary.get("split_totals", {}),
            "class_totals": dataset_summary.get("class_totals", {}),
            "test_per_class": {
                name: int(sum(1 for label in labels if CLASS_NAMES[int(label)] == name))
                for name in CLASS_NAMES
            },
        },
        "test": test_metrics,
        "single_view": {
            "accuracy": single_metrics["accuracy"],
            "macro_f1": single_metrics["macro_f1"],
            "macro_precision": single_metrics["macro_precision"],
            "macro_recall": single_metrics["macro_recall"],
            "per_class": single_metrics["per_class"],
        },
        "by_source": slice_metrics,
        "calibration": calibration,
        "baseline": baseline_metrics,
        "training": {
            "backbone": backbone_key,
            "selected_phase": settings.get("selected_phase"),
            "validation_accuracy": settings.get("selected_val_accuracy"),
            "baseline_validation_accuracy": settings.get("baseline_val_accuracy"),
            "head_epochs": settings.get("head_epochs"),
            "finetune_epochs": settings.get("finetune_epochs"),
            "training_seconds": settings.get("training_seconds"),
            "class_weights": settings.get("class_weights"),
            "label_smoothing": settings.get("label_smoothing"),
            "mixup_alpha": settings.get("mixup_alpha"),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Only now, after a real held-out evaluation succeeded, is the model no
    # longer a demo. The About page reads these values and the banner disappears.
    meta.update(
        {
            "demo": False,
            "metrics_available": True,
            "backbone": backbone_key,
            "model_name": backbone_name,
            "model_file": MAIN_MODEL.name,
            "input_size": list(image_size),
            "tta_enabled": True,
            "tta_views": 4,
            "temperature": calibration["temperature"],
            "uncertain_threshold": 0.60,
            "test_accuracy": test_metrics["accuracy"],
            "single_view_accuracy": single_metrics["accuracy"],
            "test_accuracy_ci95": test_metrics["ci_95"]["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "evaluated_at": metrics["evaluated_at"],
            "evaluation_test_size": test_metrics["total"],
            "gradcam_layer": meta.get("gradcam_layer", "feature_extractor"),
        }
    )
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nPer-class results (4-view TTA + temperature calibration)")
    print(f"{'class':<12}{'precision':>10}{'recall':>8}{'f1':>8}{'support':>9}")
    for name in CLASS_NAMES:
        row = test_metrics["per_class"][name]
        print(
            f"{name:<12}{row['precision']:>10.3f}{row['recall']:>8.3f}"
            f"{row['f1']:>8.3f}{row['support']:>9d}"
        )
    print(f"\nMetrics JSON      : {METRICS_PATH}")
    print(f"Confusion matrix  : {IMAGE_DIR / 'confusion_matrix.png'}")
    print(f"Training curves   : {IMAGE_DIR / 'training_curves.png'}")
    print("The DEMO banner is now disabled because real test metrics exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
