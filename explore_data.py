#!/usr/bin/env python3
"""Quick data exploration for the motion-sensor training sets.

The script reports the shape of every CSV signal file and a label distribution
for each split. It uses only the standard library so it can run without extra
dependencies.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple


SPLITS = ("Train_1", "Train_2")
SENSORS = ("Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z")


def count_rows_cols(path: Path) -> Tuple[int, int]:
    rows = 0
    cols = 0
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            rows += 1
            if rows == 1:
                cols = len(row)
    return rows, cols


def read_labels(path: Path) -> Iterable[str]:
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                yield row[0]


def describe_split(split_dir: Path) -> None:
    print(f"=== {split_dir.name} ===")

    for sensor in SENSORS:
        csv_path = split_dir / f"{sensor}_{split_dir.name.lower()}.csv"
        if not csv_path.exists():
            print(f"{csv_path.name}: missing")
            continue
        rows, cols = count_rows_cols(csv_path)
        print(f"{csv_path.name}: rows={rows}, cols={cols}")

    labels_path = split_dir / f"labels_{split_dir.name.lower()}.csv"
    if labels_path.exists():
        labels = list(read_labels(labels_path))
        dist = Counter(labels)
        top = ", ".join(f"{k}={v}" for k, v in dist.most_common())
        print(f"{labels_path.name}: rows={len(labels)}, unique_labels={len(dist)} ({top})")
    else:
        print(f"{labels_path.name}: missing")

    print()


def main() -> None:
    base = Path("data")
    for split in SPLITS:
        split_dir = base / split
        if split_dir.exists():
            describe_split(split_dir)
        else:
            print(f"Skipping {split_dir} (not found)\\n")


if __name__ == "__main__":
    main()
