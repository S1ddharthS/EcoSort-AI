"""Audit the processed EcoSort dataset for integrity, class balance, and split leakage."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import CLASS_NAMES
from ml.prepare_data import _image_files, _inspect_source_image

DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_AUDIT_OUT = ROOT / "data" / "dataset_audit.json"
SPLITS = ("train", "val", "test")


def audit_dataset(data_dir: Path, mad_threshold: float = 2.5) -> dict:
    """Inspect train/val/test folders and check for corrupt images or split leakage."""
    split_counts: dict[str, dict[str, int]] = {}
    source_counts: dict[str, dict[str, int]] = {}
    corrupt_files: list[str] = []
    md5_locations: dict[str, list[tuple[str, str, str]]] = {}
    dhash_buckets: dict[int, list[dict]] = {}

    for split in SPLITS:
        split_counts[split] = {}
        src_counter: Counter[str] = Counter()
        for category in CLASS_NAMES:
            folder = data_dir / split / category
            files = _image_files(folder) if folder.is_dir() else []
            split_counts[split][category] = len(files)
            for path in files:
                inspected = _inspect_source_image(path)
                if inspected is None:
                    corrupt_files.append(str(path))
                    continue
                digest, dhash, thumb32 = inspected
                if "_tn_" in path.name:
                    src_counter["trashnet"] += 1
                elif "_g12_" in path.name:
                    src_counter["garbage12"] += 1
                else:
                    src_counter["other"] += 1

                md5_locations.setdefault(digest, []).append((split, category, path.name))
                dhash_buckets.setdefault(dhash, []).append(
                    {
                        "split": split,
                        "category": category,
                        "name": path.name,
                        "thumb32": thumb32,
                    }
                )
        source_counts[split] = dict(sorted(src_counter.items()))

    md5_cross_split = [
        entries
        for entries in md5_locations.values()
        if len({e[0] for e in entries}) > 1
    ]

    near_cross_split = 0
    for entries in dhash_buckets.values():
        if len({e["split"] for e in entries}) <= 1:
            continue
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if entries[i]["split"] == entries[j]["split"]:
                    continue
                mad = float(
                    np.mean(np.abs(entries[i]["thumb32"] - entries[j]["thumb32"]))
                )
                if mad <= mad_threshold:
                    near_cross_split += 1

    totals = {split: sum(counts.values()) for split, counts in split_counts.items()}
    try:
        display_dir = data_dir.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        display_dir = str(data_dir)
    return {
        "data_dir": display_dir,
        "total_images": sum(totals.values()),
        "split_totals": totals,
        "splits": split_counts,
        "source_mix": source_counts,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files[:20],
        "md5_cross_split_leaks": len(md5_cross_split),
        "near_duplicate_cross_split_leaks": near_cross_split,
        "passed": (
            len(corrupt_files) == 0
            and len(md5_cross_split) == 0
            and near_cross_split == 0
            and all(totals[s] > 0 for s in SPLITS)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit EcoSort processed dataset.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out", default=str(DEFAULT_AUDIT_OUT))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    report = audit_dataset(data_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Dataset audit written to {out_path}")
    print(f"Total images : {report['total_images']}")
    print(f"Split totals : {report['split_totals']}")
    print(f"Source mix   : {report['source_mix']}")
    print(
        f"Integrity    : corrupt={report['corrupt_files_count']}, "
        f"md5_leaks={report['md5_cross_split_leaks']}, "
        f"near_leaks={report['near_duplicate_cross_split_leaks']}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
