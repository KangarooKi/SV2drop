#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from datasets import load_from_disk


def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_prompt(row: dict) -> str:
    opts = "\n".join(row["options"])
    return (
        f"Question: {row['question']}\n"
        f"Options:\n{opts}\n"
        "Answer with the correct option letter or letters only (for example, A or BCD)."
    )


def wrap(s: str, width: int = 108) -> str:
    return "\n".join(textwrap.wrap(" ".join(str(s).split()), width=width))


def trace_indices(record: dict, method: str, layer: int) -> set[int]:
    trace = record[f"trace_{method}"]
    for row in trace:
        if int(row["layer"]) == layer:
            return {int(x) for x in row["selected_original_indices"]}
    return set()


def red_component_bbox(image) -> tuple[int, int, int, int] | None:
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    red = (arr[..., 0] > 190) & (arr[..., 1] < 90) & (arr[..., 2] < 90) & (arr[..., 0] > arr[..., 1] * 1.8)
    seen = np.zeros_like(red, dtype=bool)
    comps = []
    ys, xs = np.where(red)
    for y, x in zip(ys, xs):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        pts = []
        while stack:
            cy, cx = stack.pop()
            pts.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and red[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(pts) > 20:
            yy = np.array([p[0] for p in pts])
            xx = np.array([p[1] for p in pts])
            comps.append((len(pts), int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)))
    if not comps:
        return None
    _, x1, y1, x2, y2 = max(comps)
    return x1, y1, x2, y2


def crop_from_red_component(image, scale: float = 3.4) -> tuple[int, int, int, int]:
    w, h = image.size
    bbox = red_component_bbox(image)
    if bbox is None:
        side = int(min(w, h) * 0.4)
        return max(0, w - side), max(0, h - side), w, h
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(260, int(max(x2 - x1, y2 - y1) * scale))
    return max(0, int(cx - side)), max(0, int(cy - side)), min(w, int(cx + side)), min(h, int(cy + side))


def roi_token_set(image, mh: int, mw: int, radius_scale: float = 2.0) -> set[int]:
    bbox = red_component_bbox(image)
    if bbox is None:
        return set()
    x1, y1, x2, y2 = bbox
    w, h = image.size
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    radius = max(x2 - x1, y2 - y1) * radius_scale
    tx1 = max(0, int((cx - radius) / w * mw))
    tx2 = min(mw, int(math.ceil((cx + radius) / w * mw)))
    ty1 = max(0, int((cy - radius) / h * mh))
    ty2 = min(mh, int(math.ceil((cy + radius) / h * mh)))
    return {yy * mw + xx for yy in range(ty1, ty2) for xx in range(tx1, tx2)}


def add_patch_boxes(ax, indices: set[int], image_size, mh: int, mw: int, color: str, crop=None, linewidth: float = 2.1):
    w, h = image_size
    cell_w, cell_h = w / mw, h / mh
    shown = 0
    for idx in sorted(indices):
        row, col = divmod(int(idx), mw)
        if row < 0 or row >= mh:
            continue
        x, y = col * cell_w, row * cell_h
        if crop is not None:
            x1, y1, x2, y2 = crop
            if x + cell_w < x1 or x > x2 or y + cell_h < y1 or y > y2:
                continue
            x, y = x - x1, y - y1
        rect = Rectangle((x, y), cell_w, cell_h, fill=False, edgecolor=color, linewidth=linewidth)
        ax.add_patch(rect)
        shown += 1
    return shown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/code/V2Drop-main-src"))
    parser.add_argument("--model-path", type=Path, default=Path("/root/models/Qwen2-VL-7B-Instruct"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"))
    parser.add_argument("--sample-jsonl", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/xlrs-subset.jsonl"))
    parser.add_argument("--ranking-json", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/query_retention_cases/query_retention_case_ranking.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/query_retention_cases/patch_marked"))
    parser.add_argument("--sample-id", type=int, default=237)
    parser.add_argument("--layer", type=int, default=16)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    local_transformers = args.repo_dir / "Qwen2-VL" / "transformers" / "src"
    if local_transformers.exists():
        sys.path.insert(0, str(local_transformers))
    from transformers import AutoProcessor

    records = {int(r["sample_id"]): r for r in json.loads(args.ranking_json.read_text(encoding="utf-8"))}
    record = records[args.sample_id]
    sample_rows = {int(r["sample_id"]): r for r in load_jsonl(args.sample_jsonl)}
    rec = sample_rows[args.sample_id]
    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict["train"] if hasattr(ds_dict, "keys") else ds_dict
    row = ds[rec["row_id"]]
    image = row["image"][0].convert("RGB")

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True, max_pixels=args.max_pixels)
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": ""}, {"type": "text", "text": build_prompt(rec)}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    _, grid_h, grid_w = [int(x) for x in inputs["image_grid_thw"][0].tolist()]
    merge_size = 2
    mh, mw = max(1, grid_h // merge_size), max(1, grid_w // merge_size)

    v2_indices = trace_indices(record, "v2drop", args.layer)
    sv_indices = trace_indices(record, "sv2drop", args.layer)
    roi_indices = roi_token_set(image, mh, mw)
    crop = crop_from_red_component(image)

    display = image.copy()
    display.thumbnail((1400, 1400))
    scale_x, scale_y = display.size[0] / image.size[0], display.size[1] / image.size[1]
    crop_d = tuple(int(v * (scale_x if i % 2 == 0 else scale_y)) for i, v in enumerate(crop))
    cell_mh, cell_mw = mh, mw

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 150, "savefig.dpi": 260})
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.84, bottom=0.14, wspace=0.12, hspace=0.28)

    axes[0, 0].imshow(display)
    axes[0, 0].set_title("Image with question ROI")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(display)
    v2_shown_full = add_patch_boxes(axes[0, 1], v2_indices, display.size, cell_mh, cell_mw, "#1F66D1", linewidth=2.0)
    axes[0, 1].set_title(f"V2Drop L{args.layer}: all retained patches ({v2_shown_full})")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(display)
    sv_shown_full = add_patch_boxes(axes[0, 2], sv_indices, display.size, cell_mh, cell_mw, "#E87514", linewidth=2.0)
    axes[0, 2].set_title(f"SV2Drop L{args.layer}: all retained patches ({sv_shown_full})")
    axes[0, 2].axis("off")

    crop_img = display.crop(crop_d)
    axes[1, 0].imshow(crop_img)
    axes[1, 0].set_title("Zoomed ROI")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(crop_img)
    v2_shown_roi = add_patch_boxes(axes[1, 1], v2_indices, display.size, cell_mh, cell_mw, "#1F66D1", crop=crop_d, linewidth=2.8)
    axes[1, 1].set_title(f"V2Drop retained patches in zoom: {v2_shown_roi}")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(crop_img)
    sv_shown_roi = add_patch_boxes(axes[1, 2], sv_indices, display.size, cell_mh, cell_mw, "#E87514", crop=crop_d, linewidth=2.8)
    axes[1, 2].set_title(f"SV2Drop retained patches in zoom: {sv_shown_roi}")
    axes[1, 2].axis("off")

    v2_roi_hit = len(v2_indices & roi_indices)
    sv_roi_hit = len(sv_indices & roi_indices)
    title = (
        f"Retained visual-token patches at Layer {args.layer} | sample {args.sample_id}, row {rec['row_id']}\n"
        f"Full={record['full_prediction']}  V2Drop={record['v2drop_prediction']}  SV2Drop={record['sv2drop_prediction']}  GT={rec['answer']}  |  "
        f"ROI-token hits: V2Drop {v2_roi_hit} vs SV2Drop {sv_roi_hit}"
    )
    fig.suptitle(title, fontsize=14)
    caption = f"Q: {wrap(rec['question'], 118)}\nOptions: {wrap('  '.join(rec['options']), 118)}"
    fig.text(0.5, 0.022, caption, ha="center", va="bottom", fontsize=9)

    stem = f"sample{args.sample_id}_row{rec['row_id']}_retained_patches_L{args.layer}"
    out = args.output_dir / f"{stem}.png"
    fig.savefig(out)
    plt.close(fig)
    meta = {
        "sample_id": args.sample_id,
        "row_id": rec["row_id"],
        "layer": args.layer,
        "grid": [mh, mw],
        "v2_indices": sorted(v2_indices),
        "sv_indices": sorted(sv_indices),
        "roi_token_count": len(roi_indices),
        "v2_roi_hit": v2_roi_hit,
        "sv_roi_hit": sv_roi_hit,
        "figure": str(out),
    }
    (args.output_dir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
