from __future__ import annotations

import csv
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

from config import (
    DATA_FRACTION,
    DATASET_ROOT,
    RANDOM_SEED,
    SOURCE_DATA,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def read_records() -> list[dict[str, str]]:
    with (SOURCE_DATA / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    valid = []
    for row in rows:
        image = SOURCE_DATA / "PNG" / "Original" / f"{int(row['frame_id'])}.png"
        mask = SOURCE_DATA / "PNG" / "Ground Truth" / f"{int(row['frame_id'])}.png"
        if image.exists() and mask.exists():
            row["image_source"] = str(image)
            row["mask_source"] = str(mask)
            valid.append(row)
    return valid


def choose_subset(records: list[dict[str, str]]) -> list[dict[str, str]]:
    count = round(len(records) * DATA_FRACTION)
    ranked = sorted(
        records,
        key=lambda r: hashlib.sha256(f"{RANDOM_SEED}:{r['frame_id']}".encode()).hexdigest(),
    )
    return sorted(ranked[:count], key=lambda r: int(r["frame_id"]))


def assign_group_splits(records: list[dict[str, str]]) -> dict[str, str]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        groups[row["sequence_id"]].append(row)
    shuffled = list(groups.items())
    random.Random(RANDOM_SEED).shuffle(shuffled)
    targets = {"train": round(len(records) * TRAIN_RATIO), "val": round(len(records) * VAL_RATIO), "test": 0}
    targets["test"] = len(records) - targets["train"] - targets["val"]
    used = {key: 0 for key in targets}
    assignment = {}
    # Each complete sequence goes to exactly one split, preventing adjacent-frame leakage.
    for sequence_id, items in sorted(shuffled, key=lambda x: -len(x[1])):
        split = max(targets, key=lambda key: targets[key] - used[key])
        assignment[sequence_id] = split
        used[split] += len(items)
    print(f"Selected {len(records)} pairs; split counts: {used}; sequences: {len(groups)}")
    return assignment


def main() -> None:
    records = choose_subset(read_records())
    assignments = assign_group_splits(records)
    for split in ("train", "val", "test"):
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "masks" / split).mkdir(parents=True, exist_ok=True)

    output_rows = []
    for row in records:
        split = assignments[row["sequence_id"]]
        name = f"frame_{int(row['frame_id']):04d}.png"
        image_dst = DATASET_ROOT / "images" / split / name
        mask_dst = DATASET_ROOT / "masks" / split / name
        shutil.copy2(row["image_source"], image_dst)
        shutil.copy2(row["mask_source"], mask_dst)
        output_rows.append({
            "frame_id": row["frame_id"],
            "sequence_id": row["sequence_id"],
            "split": split,
            "image": f"images/{split}/{name}",
            "mask": f"masks/{split}/{name}",
        })

    with (DATASET_ROOT / "splits.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)
    (DATASET_ROOT / "class_dict.csv").write_text(
        "class_names,r,g,b\nbackground,0,0,0\npolyp,255,255,255\n",
        encoding="utf-8",
    )
    print(f"Dataset written to: {DATASET_ROOT}")


if __name__ == "__main__":
    main()
