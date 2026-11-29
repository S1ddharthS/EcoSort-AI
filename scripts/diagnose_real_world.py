"""Diagnose EcoSort AI on an external non-TrashNet image archive."""

from __future__ import annotations

import argparse
import random
import sys
import zipfile
import hashlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from database.db import CLASS_NAMES
from ml.predict import ModelService

DEFAULT_MODEL = ROOT / "ml" / "model" / "ecosort_model.keras"
DEFAULT_CLASSES = ROOT / "ml" / "model" / "class_names.json"
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_ZIP = ROOT / "data" / "raw" / "garbage12b.zip"

FOLDER_MAPPING = {
    "glass": [
        "garbage_classification/brown-glass",
        "garbage_classification/green-glass",
        "garbage_classification/white-glass",
    ],
    "cardboard": ["garbage_classification/cardboard"],
    "paper": ["garbage_classification/paper"],
    "metal": ["garbage_classification/metal"],
    "plastic": ["garbage_classification/plastic"],
    "organic": ["garbage_classification/biological"],
}


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def collect_excluded_hashes(processed_dir: Path) -> set[str]:
    """Collect MD5 hashes from train/val splits so external sampling stays leak-free."""
    hashes: set[str] = set()
    for split_name in ("train", "val"):
        split_root = processed_dir / split_name
        if not split_root.is_dir():
            continue
        for file_path in split_root.rglob("*"):
            if file_path.is_file():
                hashes.add(hashlib.md5(file_path.read_bytes()).hexdigest())
    return hashes


def evaluate_archive(
    model_path: Path,
    class_names_path: Path,
    zip_path: Path,
    samples: int,
    seed: int,
    excluded_hashes: set[str] | None = None,
    use_tta: bool | None = None,
) -> tuple[dict, list[tuple[str, str, str, float]], list[int], list[int]]:
    service = ModelService(str(model_path), str(class_names_path))
    service.load()
    if not service.loaded:
        raise RuntimeError(service.load_error or f"Failed to load {model_path}")
    if use_tta is not None:
        service.tta_enabled = use_tta

    excluded = excluded_hashes or set()
    results = defaultdict(
        lambda: {"total": 0, "correct": 0, "predictions": defaultdict(int)}
    )
    glass_details: list[tuple[str, str, str, float]] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        all_files = archive.namelist()
        for idx, target_class in enumerate(CLASS_NAMES):
            folders = FOLDER_MAPPING[target_class]
            class_files = sorted(
                f
                for f in all_files
                if any(f.startswith(fld + "/") for fld in folders)
                and f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            )
            unseen_files = []
            for candidate in class_files:
                digest = hashlib.md5(archive.read(candidate)).hexdigest()
                if digest not in excluded:
                    unseen_files.append(candidate)

            rng = random.Random(seed)
            selected = rng.sample(unseen_files, min(samples, len(unseen_files)))

            for filename in selected:
                data = archive.read(filename)
                output = service.predict(data)
                pred_class = output["category"]
                conf = float(output["confidence"])

                results[target_class]["total"] += 1
                if pred_class == target_class:
                    results[target_class]["correct"] += 1
                results[target_class]["predictions"][pred_class] += 1
                y_true.append(idx)
                y_pred.append(CLASS_NAMES.index(pred_class))

                if target_class == "glass":
                    subfolder = filename.split("/")[1]
                    glass_details.append((filename, subfolder, pred_class, conf))

    return results, glass_details, y_true, y_pred


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate EcoSort AI on an external ZIP dataset."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to .keras model")
    parser.add_argument(
        "--class-names",
        default=None,
        help="Path to class_names.json (defaults alongside --model)",
    )
    parser.add_argument(
        "--zip-path",
        default=str(DEFAULT_ZIP),
        help="Path to external dataset ZIP archive",
    )
    parser.add_argument(
        "--processed-dir",
        default=str(DEFAULT_PROCESSED),
        help="Processed split root whose train/val MD5 hashes are excluded",
    )
    parser.add_argument(
        "--samples", type=int, default=50, help="Max sampled unseen images per class"
    )
    parser.add_argument("--seed", type=int, default=123, help="Sampling seed")
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable test-time augmentation even if enabled in model_meta.json",
    )
    args = parser.parse_args()

    model_path = resolve_path(args.model)
    class_names_path = (
        resolve_path(args.class_names)
        if args.class_names
        else model_path.parent / "class_names.json"
    )
    zip_path = resolve_path(args.zip_path)
    processed_dir = resolve_path(args.processed_dir)
    if not model_path.is_file():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1
    if not zip_path.is_file():
        print(f"Dataset archive not found: {zip_path}", file=sys.stderr)
        return 1

    excluded = collect_excluded_hashes(processed_dir) if processed_dir.is_dir() else set()
    results, glass_details, y_true, y_pred = evaluate_archive(
        model_path=model_path,
        class_names_path=class_names_path if class_names_path.is_file() else DEFAULT_CLASSES,
        zip_path=zip_path,
        samples=max(1, args.samples),
        seed=args.seed,
        excluded_hashes=excluded,
        use_tta=False if args.no_tta else None,
    )

    overall_acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0.0

    print(
        f"=== REAL-WORLD EXTERNAL DATASET TEST (unseen-only, excluded_train_val={len(excluded)}) ==="
    )
    print(f"Overall Accuracy: {overall_acc * 100:.2f}% ({sum(a == b for a, b in zip(y_true, y_pred))}/{len(y_true)}) | Macro F1: {macro_f1 * 100:.2f}%")
    for category in CLASS_NAMES:
        res = results[category]
        total = res["total"]
        corr = res["correct"]
        acc = corr / total if total > 0 else 0.0
        print(f"Class: {category:<10} | Acc: {acc * 100:5.1f}% ({corr}/{total})")
        preds_str = ", ".join(
            f"{k}: {v}"
            for k, v in sorted(res["predictions"].items(), key=lambda item: -item[1])
        )
        print(f"   Predicted as -> {preds_str}")

    if glass_details:
        print("\n=== GLASS BREAKDOWN BY SUBFOLDER (Brown / Green / White) ===")
        for f, subfolder, pred_class, conf in glass_details[:20]:
            print(
                f"  {subfolder:<13} {Path(f).name:<12} -> {pred_class:<10} ({conf * 100:5.1f}%)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
