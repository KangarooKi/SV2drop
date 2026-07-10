#!/usr/bin/env python3
"""Inspect the downloaded XLRS-Bench-lite Arrow dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_from_disk


def short(value, limit: int = 240) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict[args.split] if hasattr(ds_dict, "keys") else ds_dict

    categories = Counter(ds["category"])
    l2_categories = Counter(ds["l2-category"])
    image_counts = Counter(len(x) for x in ds["image"])

    report = {
        "dataset_dir": str(args.dataset_dir),
        "split": args.split,
        "num_rows": len(ds),
        "features": {k: str(v) for k, v in ds.features.items()},
        "category_counts": dict(categories.most_common()),
        "l2_category_counts": dict(l2_categories.most_common()),
        "image_count_distribution": dict(sorted(image_counts.items())),
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nExamples")
    for idx in range(min(args.examples, len(ds))):
        row = ds[idx]
        image_sizes = [list(img.size) for img in row["image"]]
        printable = {
            "row_id": idx,
            "path": row["path"],
            "index": row["index"],
            "question": row["question"],
            "multi-choice options": row["multi-choice options"],
            "answer": row["answer"],
            "category": row["category"],
            "l2-category": row["l2-category"],
            "image_sizes": image_sizes,
        }
        print(json.dumps(printable, indent=2, ensure_ascii=False))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
