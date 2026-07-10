#!/usr/bin/env python3
"""Create stratified JSONL samples from XLRS-Bench-lite.

The JSONL keeps row ids and metadata only. Images remain in the Arrow dataset so
we do not duplicate tens of gigabytes. Use --export-images to dump a small
number of sample images for visualization.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_from_disk


def normalize_filename(text: str) -> str:
    keep = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)[:180]


def stratified_indices(categories: list[str], n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    by_category: dict[str, list[int]] = defaultdict(list)
    for idx, category in enumerate(categories):
        by_category[category].append(idx)

    for bucket in by_category.values():
        rng.shuffle(bucket)

    total = len(categories)
    target = min(n, total)
    selected: list[int] = []
    remainders: list[tuple[float, str]] = []

    for category, bucket in sorted(by_category.items()):
        exact = target * len(bucket) / total
        take = min(len(bucket), int(exact))
        if target >= len(by_category) and take == 0:
            take = 1
        selected.extend(bucket[:take])
        remainders.append((exact - int(exact), category))

    selected_set = set(selected)
    remaining_slots = target - len(selected)
    for _, category in sorted(remainders, reverse=True):
        if remaining_slots <= 0:
            break
        for idx in by_category[category]:
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                remaining_slots -= 1
                break

    if remaining_slots > 0:
        leftovers = [idx for idx in range(total) if idx not in selected_set]
        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining_slots])

    rng.shuffle(selected)
    return selected[:target]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/sample_500_seed2026.jsonl"),
    )
    parser.add_argument("--export-images", type=Path)
    parser.add_argument("--export-limit", type=int, default=0)
    args = parser.parse_args()

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict[args.split] if hasattr(ds_dict, "keys") else ds_dict
    indices = stratified_indices(ds["category"], args.n, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.export_images:
        args.export_images.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as f:
        for sample_id, row_id in enumerate(indices):
            row = ds[row_id]
            images = row["image"]
            image_sizes = [list(img.size) for img in images]
            image_files = []

            if args.export_images and sample_id < args.export_limit:
                sample_dir = args.export_images / f"{sample_id:04d}_{row_id:06d}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                for image_idx, image in enumerate(images):
                    suffix = Path(row["path"]).suffix.lower() or ".jpg"
                    filename = f"image_{image_idx}{suffix}"
                    out_path = sample_dir / normalize_filename(filename)
                    image.save(out_path)
                    image_files.append(str(out_path))

            record = {
                "sample_id": sample_id,
                "row_id": row_id,
                "split": args.split,
                "path": row["path"],
                "index": row["index"],
                "question": row["question"],
                "options": row["multi-choice options"],
                "answer": row["answer"],
                "category": row["category"],
                "l2_category": row["l2-category"],
                "image_count": len(images),
                "image_sizes": image_sizes,
                "exported_images": image_files,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"wrote {len(indices)} samples to {args.output}")
    if args.export_images:
        print(f"exported up to {args.export_limit} image groups to {args.export_images}")


if __name__ == "__main__":
    main()
