"""Unit tests for dataset curation, perceptual deduplication, and split auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from database.db import CLASS_NAMES
from ml.prepare_data import _deduplicate_perceptual, _inspect_source_image
from scripts.audit_dataset import audit_dataset


def _save_array_image(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="PNG")
    return path


def _gradient_tile(offset: int, vertical: bool = False) -> np.ndarray:
    grid = np.zeros((64, 64, 3), dtype=np.uint8)
    ramp = np.linspace(20, 220, 64, dtype=np.uint8)
    if vertical:
        grid[:, :, :] = np.clip(ramp[:, None, None] + offset, 0, 255)
    else:
        grid[:, :, :] = np.clip(ramp[None, :, None] + offset, 0, 255)
    return grid


def test_perceptual_dedup_keeps_distinct_buckets_and_drops_cross_class(tmp_path):
    base_tile = _gradient_tile(0)
    near_copy = np.clip(base_tile.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    high_mad_same_dhash = _gradient_tile(40)  # identical gradient slope/dhash, MAD=40

    cross_tile = _gradient_tile(10, vertical=True)
    cross_copy = np.clip(cross_tile.astype(np.int16) + 1, 0, 255).astype(np.uint8)

    p1 = _save_array_image(tmp_path / "p1.png", base_tile)
    p2 = _save_array_image(tmp_path / "p2.png", near_copy)
    p3 = _save_array_image(tmp_path / "p3.png", high_mad_same_dhash)
    c1 = _save_array_image(tmp_path / "c1.png", cross_tile)
    c2 = _save_array_image(tmp_path / "c2.png", cross_copy)

    candidates = []
    for target, src_path in (
        ("plastic", p1),
        ("plastic", p2),
        ("plastic", p3),
        ("glass", c1),
        ("plastic", c2),
    ):
        inspected = _inspect_source_image(src_path)
        assert inspected is not None
        digest, dhash, thumb32 = inspected
        candidates.append(
            {
                "path": src_path,
                "target": target,
                "source_tag": "tn",
                "source_label": "TrashNet",
                "md5": digest,
                "dhash": dhash,
                "thumb32": thumb32,
            }
        )

    kept, near_dups, cross_class_dups = _deduplicate_perceptual(candidates)
    kept_paths = {item["path"] for item in kept}
    assert kept_paths == {p1, p3}
    assert near_dups == 1
    assert cross_class_dups == 2


def test_audit_dataset_detects_clean_and_leaked_splits(tmp_path):
    data_dir = tmp_path / "processed"
    seed_val = 0
    for split in ("train", "val", "test"):
        for category in CLASS_NAMES:
            arr = np.full((48, 48, 3), seed_val % 240, dtype=np.uint8)
            arr[:, 24:, 0] = (seed_val * 13) % 255
            seed_val += 11
            tag = "g12" if category == "organic" else "tn"
            _save_array_image(
                data_dir / split / category / f"{category}_{tag}_{split}.png", arr
            )

    clean_report = audit_dataset(data_dir)
    assert clean_report["passed"] is True
    assert clean_report["md5_cross_split_leaks"] == 0
    assert clean_report["near_duplicate_cross_split_leaks"] == 0

    # Inject an identical copy between train/plastic and test/plastic
    leaked_bytes = (data_dir / "train" / "plastic" / "plastic_tn_train.png").read_bytes()
    (data_dir / "test" / "plastic" / "plastic_tn_leaked.png").write_bytes(leaked_bytes)

    leak_report = audit_dataset(data_dir)
    assert leak_report["passed"] is False
    assert leak_report["md5_cross_split_leaks"] == 1
