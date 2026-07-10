#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from PIL import Image


def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_prompt(row: dict) -> str:
    opts = "\n".join(row["options"])
    return (
        f"Question: {row['question']}\n"
        f"Options:\n{opts}\n"
        "Answer with the correct option letter or letters only (for example, A or BCD)."
    )


def find_image_span(input_ids: torch.Tensor, image_token_id: int) -> tuple[int, int]:
    positions = (input_ids == image_token_id).nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        return 0, 0
    return int(positions[0].item()), int(positions.numel())


def normalize_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    scores = scores.float()
    scores = scores - scores.min()
    return scores / scores.max().clamp_min(1e-6)


def scores_to_grid(scores: np.ndarray, image_grid_thw: torch.Tensor, merge_size: int, image_token_length: int) -> np.ndarray:
    grid = image_grid_thw.detach().cpu().tolist()[0]
    t, h, w = [int(v) for v in grid]
    mh, mw = max(1, h // merge_size), max(1, w // merge_size)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    expected = max(1, t * mh * mw)
    if scores_t.numel() != expected:
        scores_t = F.interpolate(scores_t.view(1, 1, 1, -1), size=(1, expected), mode="linear", align_corners=False).flatten()
    grid_scores = scores_t.view(max(1, t), mh, mw).mean(dim=0).numpy()
    return normalize_np(grid_scores)


def grid_to_image(grid: np.ndarray, image: Image.Image, resample=Image.BILINEAR) -> np.ndarray:
    arr = (normalize_np(grid) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(arr).resize(image.size, resample=resample)).astype(np.float32) / 255.0


def edge_texture_scores(images, image_grid_thw: torch.Tensor, image_token_length: int, merge_size: int = 2) -> torch.Tensor:
    chunks = []
    for img, grid in zip(images, image_grid_thw.detach().cpu().tolist()):
        t, h, w = [int(x) for x in grid]
        mh, mw = max(1, h // merge_size), max(1, w // merge_size)
        gray = img.convert("L").resize((mw, mh))
        pix = torch.tensor(list(gray.getdata()), dtype=torch.float32).view(1, 1, mh, mw) / 255.0
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        edge = torch.sqrt(F.conv2d(pix, sobel_x, padding=1).square() + F.conv2d(pix, sobel_y, padding=1).square() + 1e-6)
        mean = F.avg_pool2d(pix, kernel_size=3, stride=1, padding=1)
        texture = (pix - mean).abs()
        score = (edge + texture).flatten()
        if t > 1:
            score = score.repeat(t)
        chunks.append(score)
    scores = torch.cat(chunks) if chunks else torch.zeros(image_token_length, dtype=torch.float32)
    if scores.numel() != image_token_length:
        scores = F.interpolate(scores.view(1, 1, 1, -1), size=(1, image_token_length), mode="linear", align_corners=False).flatten()
    return normalize_scores(scores)


def mask_from_indices(indices: list[int], image_grid_thw: torch.Tensor, merge_size: int, image_token_length: int) -> np.ndarray:
    scores = np.zeros(image_token_length, dtype=np.float32)
    for idx in indices:
        idx = int(idx)
        if 0 <= idx < image_token_length:
            scores[idx] = 1.0
    return scores_to_grid(scores, image_grid_thw, merge_size, image_token_length)


def retained_set(trace: list[dict], layer: int) -> set[int]:
    row = next((t for t in trace if int(t["layer"]) == layer), None)
    return set() if row is None else {int(x) for x in row["selected_original_indices"]}


def red_component_bbox(image: Image.Image) -> tuple[int, int, int, int] | None:
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    red = (rgb[..., 0] > 190) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90) & (rgb[..., 0] > rgb[..., 1] * 1.8)
    seen = np.zeros_like(red, dtype=bool)
    components = []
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
            components.append((len(pts), int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)))
    if not components:
        return None
    _, x1, y1, x2, y2 = max(components)
    return x1, y1, x2, y2


def find_red_roi_crop(image: Image.Image, margin_ratio: float = 0.115) -> tuple[int, int, int, int]:
    component = red_component_bbox(image)
    w, h = image.size
    if component is None:
        side = int(min(w, h) * 0.42)
        return (max(0, w - side), max(0, h - side), w, h)
    x1, y1, x2, y2 = component
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(170, int(max(w, h) * margin_ratio))
    x1 = max(0, int(cx - side))
    y1 = max(0, int(cy - side))
    x2 = min(w, int(cx + side))
    y2 = min(h, int(cy + side))
    return x1, y1, x2, y2


def crop_arr(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return arr[y1:y2, x1:x2]


def overlay_heatmap_crop(ax, image: Image.Image, heat_img: np.ndarray, box, title: str, cmap: str = "turbo", alpha: float = 0.55):
    x1, y1, x2, y2 = box
    crop = image.crop(box)
    ax.imshow(crop)
    ax.imshow(crop_arr(heat_img, box), cmap=cmap, alpha=alpha, extent=(0, x2 - x1, y2 - y1, 0), interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")


def overlay_mask_crop(ax, image: Image.Image, mask_img: np.ndarray, box, title: str, color, alpha: float = 0.64):
    x1, y1, x2, y2 = box
    crop = image.crop(box)
    mask = crop_arr(mask_img, box)
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = (mask > 0.5).astype(np.float32) * alpha
    ax.imshow(crop)
    ax.imshow(rgba, extent=(0, x2 - x1, y2 - y1, 0), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def wrap(s: str, width: int = 105) -> str:
    return "\n".join(textwrap.wrap(" ".join(str(s).split()), width=width))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/code/V2Drop-main-src"))
    parser.add_argument("--model-path", type=Path, default=Path("/root/models/Qwen2-VL-7B-Instruct"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"))
    parser.add_argument("--sample-jsonl", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/xlrs-subset.jsonl"))
    parser.add_argument("--eval-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/query_retention_cases/zoom"))
    parser.add_argument("--sample-id", type=int, default=237)
    parser.add_argument("--layer", type=int, default=16)
    parser.add_argument("--top-frac", type=float, default=0.05)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--target-layers", default="3,16,22")
    parser.add_argument("--keep-ratios", default="0.25,0.05,0")
    parser.add_argument("--structure-budget-ratio", type=float, default=0.5)
    parser.add_argument("--attention-layers", default="-1,-2,-3,-4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qwen_code = args.repo_dir / "Qwen2-VL"
    local_transformers = qwen_code / "transformers" / "src"
    if local_transformers.exists():
        sys.path.insert(0, str(local_transformers))
    sys.path.insert(0, str(qwen_code))
    from transformers import AutoProcessor
    from Qwen2VL_V2Drop import Qwen2VLForConditionalGeneration

    sample_rows = {int(r["sample_id"]): r for r in load_jsonl(args.sample_jsonl)}
    rec = sample_rows[args.sample_id]
    evals = {}
    for method, name in [
        ("full", "eval_qwen2vl_full_xlrs-subset_px1m.jsonl"),
        ("v2drop", "eval_qwen2vl_v2drop_xlrs-subset_px1m.jsonl"),
        ("sv2drop", "eval_qwen2vl_sv2drop_xlrs-subset_px1m.jsonl"),
    ]:
        evals[method] = {int(r["sample_id"]): r for r in load_jsonl(args.eval_dir / name)}[args.sample_id]

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict["train"] if hasattr(ds_dict, "keys") else ds_dict
    row = ds[rec["row_id"]]
    images = [img.convert("RGB") for img in row["image"]]

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True, max_pixels=args.max_pixels)
    content = [{"type": "image", "image": ""} for _ in images]
    content.append({"type": "text", "text": build_prompt(rec)})
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    base_inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")

    target_layers = [int(x) for x in args.target_layers.split(",") if x.strip()]
    keep_ratios = [float(x) for x in args.keep_ratios.split(",") if x.strip()]
    keep_ratio_by_layer = dict(zip(target_layers, keep_ratios))

    attn_model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    image_token_id = getattr(attn_model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    merge_size = int(getattr(attn_model.config.vision_config, "spatial_merge_size", 2))
    inputs = {k: v.to(attn_model.device) if hasattr(v, "to") else v for k, v in base_inputs.items()}
    start, length = find_image_span(inputs["input_ids"][0], image_token_id)
    attn_model.config.DART_config = None
    with torch.inference_mode():
        outputs = attn_model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    attentions = outputs.attentions
    raw_layer_ids = [int(x) for x in args.attention_layers.split(",") if x.strip()]
    resolved_layers = [len(attentions) + lid if lid < 0 else lid for lid in raw_layer_ids]
    text_positions = torch.arange(start + length, inputs["input_ids"].shape[1], device=attn_model.device)
    scores = []
    for lid in resolved_layers:
        attn = attentions[lid][0].float()
        score = attn[:, text_positions, start : start + length].mean(dim=(0, 1))
        scores.append(score.detach().cpu())
    attn_vec = torch.stack(scores).mean(dim=0).numpy()
    attn_vec = attn_vec / max(float(attn_vec.sum()), 1e-12)
    image_grid_thw = inputs["image_grid_thw"].detach().cpu()
    del outputs, attentions, attn_model
    torch.cuda.empty_cache()

    structure_scores = edge_texture_scores(images, image_grid_thw, length, merge_size=merge_size)
    trace_model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    trace_inputs = {k: v.to(trace_model.device) if hasattr(v, "to") else v for k, v in base_inputs.items()}

    def run_trace(method: str):
        trace_model.config.DART_config = {
            "image_token_start_index": start,
            "image_token_length": length,
            "target_layer_indices": target_layers,
            "keep_ratio_by_layer": keep_ratio_by_layer,
            "record_token_selection": True,
        }
        if method == "sv2drop":
            trace_model.config.DART_config.update(
                {
                    "structure_scores": structure_scores.tolist(),
                    "structure_budget_ratio": args.structure_budget_ratio,
                }
            )
        with torch.inference_mode():
            trace_model(**trace_inputs, use_cache=False, return_dict=True)
        return list(getattr(trace_model.model, "token_selection_trace", []))

    v2_trace = run_trace("v2drop")
    sv_trace = run_trace("sv2drop")
    v2_ret = retained_set(v2_trace, args.layer)
    sv_ret = retained_set(sv_trace, args.layer)
    top_n = max(1, int(round(length * args.top_frac)))
    query_top = set(np.argsort(-attn_vec)[:top_n].tolist())
    v2_hit = len(v2_ret & query_top)
    sv_hit = len(sv_ret & query_top)
    v2_mass = float(attn_vec[list(v2_ret)].sum()) if v2_ret else 0.0
    sv_mass = float(attn_vec[list(sv_ret)].sum()) if sv_ret else 0.0
    roi_tokens = set()
    component = red_component_bbox(images[0])
    if component is not None:
        x1, y1, x2, y2 = component
        width, height = images[0].size
        _, grid_h, grid_w = [int(x) for x in image_grid_thw[0].tolist()]
        mh, mw = max(1, grid_h // merge_size), max(1, grid_w // merge_size)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        radius = max(x2 - x1, y2 - y1) * 2.0
        tx1 = max(0, int((cx - radius) / width * mw))
        tx2 = min(mw, int(np.ceil((cx + radius) / width * mw)))
        ty1 = max(0, int((cy - radius) / height * mh))
        ty2 = min(mh, int(np.ceil((cy + radius) / height * mh)))
        roi_tokens = {yy * mw + xx for yy in range(ty1, ty2) for xx in range(tx1, tx2)}
    v2_roi_hit = len(v2_ret & roi_tokens)
    sv_roi_hit = len(sv_ret & roi_tokens)

    display = images[0].copy()
    display.thumbnail((1500, 1500))
    crop_box = find_red_roi_crop(display)
    attn_img = grid_to_image(scores_to_grid(attn_vec, image_grid_thw, merge_size, length), display)
    structure_img = grid_to_image(scores_to_grid(structure_scores.numpy(), image_grid_thw, merge_size, length), display)
    v2_mask_img = grid_to_image(mask_from_indices(next(t["selected_original_indices"] for t in v2_trace if int(t["layer"]) == args.layer), image_grid_thw, merge_size, length), display, resample=Image.NEAREST)
    sv_mask_img = grid_to_image(mask_from_indices(next(t["selected_original_indices"] for t in sv_trace if int(t["layer"]) == args.layer), image_grid_thw, merge_size, length), display, resample=Image.NEAREST)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 150, "savefig.dpi": 280})
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.86, bottom=0.16, wspace=0.13, hspace=0.28)
    axes[0, 0].imshow(display.crop(crop_box))
    axes[0, 0].set_title("Zoomed ROI in the question")
    axes[0, 0].axis("off")
    overlay_heatmap_crop(axes[0, 1], display, attn_img, crop_box, "Query-related attention", cmap="turbo")
    overlay_heatmap_crop(axes[0, 2], display, structure_img, crop_box, "Remote-sensing structure score", cmap="inferno")
    overlay_mask_crop(
        axes[1, 0],
        display,
        v2_mask_img,
        crop_box,
        f"V2Drop L{args.layer}: ROI {v2_roi_hit}, query {v2_hit}/{top_n}",
        color=(0.10, 0.42, 0.95),
    )
    overlay_mask_crop(
        axes[1, 1],
        display,
        sv_mask_img,
        crop_box,
        f"SV2Drop L{args.layer}: ROI {sv_roi_hit}, query {sv_hit}/{top_n}",
        color=(1.0, 0.45, 0.0),
    )
    axes[1, 2].axis("off")
    summary = (
        f"Predictions\n"
        f"Full = {evals['full']['prediction']}   V2Drop = {evals['v2drop']['prediction']}\n"
        f"SV2Drop = {evals['sv2drop']['prediction']}   GT = {rec['answer']}\n\n"
        f"Layer {args.layer} token evidence\n"
        f"ROI tokens: V2Drop {v2_roi_hit} vs SV2Drop {sv_roi_hit}\n"
        f"Query-top:  V2Drop {v2_hit}/{top_n} vs SV2Drop {sv_hit}/{top_n}\n"
        f"Attention mass: {v2_mass:.3f} → {sv_mass:.3f}\n\n"
        "Takeaway\n"
        "The structure guard keeps ROI/query-related tokens after deep pruning."
    )
    axes[1, 2].text(
        0.04,
        0.96,
        summary,
        ha="left",
        va="top",
        fontsize=11,
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F5F7FA", "edgecolor": "#CDD3DE"},
    )
    fig.suptitle(
        f"SV2Drop preserves ROI/query-related structure | sample {args.sample_id}, row {rec['row_id']}",
        fontsize=15,
        y=0.985,
    )
    caption = f"Q: {wrap(rec['question'], 112)}\nOptions: {wrap('  '.join(rec['options']), 112)}"
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=9)

    stem = f"sample{args.sample_id}_row{rec['row_id']}_query_retention_zoom_L{args.layer}"
    fig_path = args.output_dir / f"{stem}.png"
    fig.savefig(fig_path)
    plt.close(fig)
    meta = {
        "sample_id": args.sample_id,
        "row_id": rec["row_id"],
        "question": rec["question"],
        "options": rec["options"],
        "answer": rec["answer"],
        "full_prediction": evals["full"]["prediction"],
        "v2drop_prediction": evals["v2drop"]["prediction"],
        "sv2drop_prediction": evals["sv2drop"]["prediction"],
        "layer": args.layer,
        "query_top_n": top_n,
        "v2_query_top_hit": v2_hit,
        "sv_query_top_hit": sv_hit,
        "roi_token_count": len(roi_tokens),
        "v2_roi_hit": v2_roi_hit,
        "sv_roi_hit": sv_roi_hit,
        "v2_attention_mass": v2_mass,
        "sv_attention_mass": sv_mass,
        "figure": str(fig_path),
    }
    meta_path = args.output_dir / f"{stem}.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
