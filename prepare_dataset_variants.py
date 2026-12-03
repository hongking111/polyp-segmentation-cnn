from __future__ import annotations

import csv
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

from config import RANDOM_SEED, SOURCE_DATA


PROJECT_ROOT = Path(__file__).resolve().parent


def read_records():
    with (SOURCE_DATA / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = []
    for row in rows:
        image = SOURCE_DATA / "PNG" / "Original" / f"{int(row['frame_id'])}.png"
        mask = SOURCE_DATA / "PNG" / "Ground Truth" / f"{int(row['frame_id'])}.png"
        if image.exists() and mask.exists():
            row["image_source"] = str(image)
            row["mask_source"] = str(mask)
            records.append(row)
    return records


def select_records(records, count):
    ranked = sorted(
        records,
        key=lambda r: hashlib.sha256(f"{RANDOM_SEED}:{r['frame_id']}".encode()).hexdigest(),
    )
    return sorted(ranked[:count], key=lambda r: int(r["frame_id"]))


def assign_splits(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["sequence_id"]].append(row)
    group_items = list(groups.items())
    random.Random(RANDOM_SEED).shuffle(group_items)
    targets = {
        "train": round(len(records) * 0.80),
        "val": round(len(records) * 0.10),
    }
    targets["test"] = len(records) - targets["train"] - targets["val"]
    used = {name: 0 for name in targets}
    assignment = {}
    for sequence_id, items in sorted(group_items, key=lambda item: -len(item[1])):
        split = max(targets, key=lambda name: targets[name] - used[name])
        assignment[sequence_id] = split
        used[split] += len(items)
    return assignment, used


def write_dataset(records, output_name):
    output = PROJECT_ROOT / output_name
    assignment, counts = assign_splits(records)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "masks" / split).mkdir(parents=True, exist_ok=True)

    rows = []
    for row in records:
        split = assignment[row["sequence_id"]]
        name = f"frame_{int(row['frame_id']):04d}.png"
        shutil.copy2(row["image_source"], output / "images" / split / name)
        shutil.copy2(row["mask_source"], output / "masks" / split / name)
        rows.append({
            "frame_id": row["frame_id"],
            "sequence_id": row["sequence_id"],
            "split": split,
            "image": f"images/{split}/{name}",
            "mask": f"masks/{split}/{name}",
        })

    with (output / "splits.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "class_dict.csv").write_text(
        "class_names,r,g,b\nbackground,0,0,0\npolyp,255,255,255\n",
        encoding="utf-8",
    )
    print(f"{output_name}: total={len(records)}, splits={counts}, sequences={len(set(r['sequence_id'] for r in records))}")


def main():
    records = read_records()
    write_dataset(select_records(records, 408), "dataset_408")
    write_dataset(records, "dataset_612")


if __name__ == "__main__":
    main()
