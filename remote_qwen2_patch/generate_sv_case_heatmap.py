#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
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


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def scores_to_grid(scores: np.ndarray, image_grid_thw: torch.Tensor, merge_size: int, image_token_length: int) -> np.ndarray:
    grid = image_grid_thw.detach().cpu().tolist()[0]
    t, h, w = [int(v) for v in grid]
    mh, mw = max(1, h // merge_size), max(1, w // merge_size)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    expected = max(1, t * mh * mw)
    if scores_t.numel() != expected:
        scores_t = F.interpolate(scores_t.view(1, 1, 1, -1), size=(1, expected), mode="linear", align_corners=False).flatten()
    grid_scores = scores_t.view(max(1, t), mh, mw).mean(dim=0).numpy()
    return normalize(grid_scores)


def edge_texture_scores(images, image_grid_thw: torch.Tensor, image_token_length: int, merge_size: int = 2) -> np.ndarray:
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
    return normalize(scores.numpy())


def mask_from_indices(indices: list[int], image_grid_thw: torch.Tensor, merge_size: int, image_token_length: int) -> np.ndarray:
    scores = np.zeros(image_token_length, dtype=np.float32)
    for idx in indices:
        if 0 <= int(idx) < image_token_length:
            scores[int(idx)] = 1.0
    return scores_to_grid(scores, image_grid_thw, merge_size, image_token_length)


def overlay_heatmap(ax, image: Image.Image, grid: np.ndarray, title: str, cmap: str = "turbo", alpha: float = 0.48):
    ax.imshow(image)
    ax.imshow(grid, cmap=cmap, alpha=alpha, extent=(0, image.width, image.height, 0), interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")


def overlay_mask(ax, image: Image.Image, mask_grid: np.ndarray, title: str, color=(1.0, 0.45, 0.0), alpha: float = 0.55):
    ax.imshow(image)
    rgba = np.zeros((*mask_grid.shape, 4), dtype=np.float32)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = (mask_grid > 0.5).astype(np.float32) * alpha
    ax.imshow(rgba, extent=(0, image.width, image.height, 0), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def grid_to_image(grid: np.ndarray, image: Image.Image, resample=Image.BILINEAR) -> np.ndarray:
    arr = (normalize(grid) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(arr).resize(image.size, resample=resample)).astype(np.float32) / 255.0


def find_red_roi_crop(image: Image.Image, margin_ratio: float = 0.18) -> tuple[int, int, int, int]:
    rgb = np.asarray(image)
    red = (rgb[..., 0] > 170) & (rgb[..., 1] < 110) & (rgb[..., 2] < 110) & (rgb[..., 0] > rgb[..., 1] * 1.5)
    ys, xs = np.where(red)
    if len(xs) == 0:
        w, h = image.size
        side = int(min(w, h) * 0.45)
        return (w - side, h - side, w, h)
    cx, cy = float(xs.mean()), float(ys.mean())
    w, h = image.size
    side = int(max(w, h) * margin_ratio)
    side = max(side, 220)
    x1 = max(0, int(cx - side))
    y1 = max(0, int(cy - side))
    x2 = min(w, int(cx + side))
    y2 = min(h, int(cy + side))
    if x2 - x1 < side:
        x1 = max(0, x2 - 2 * side)
    if y2 - y1 < side:
        y1 = max(0, y2 - 2 * side)
    return x1, y1, x2, y2


def crop_arr(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return arr[y1:y2, x1:x2]


def overlay_heatmap_crop(ax, image: Image.Image, grid_img: np.ndarray, box: tuple[int, int, int, int], title: str, cmap: str = "turbo", alpha: float = 0.52):
    x1, y1, x2, y2 = box
    crop = image.crop(box)
    ax.imshow(crop)
    ax.imshow(crop_arr(grid_img, box), cmap=cmap, alpha=alpha, extent=(0, x2 - x1, y2 - y1, 0), interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")


def overlay_mask_crop(ax, image: Image.Image, mask_img: np.ndarray, box: tuple[int, int, int, int], title: str, color=(1.0, 0.45, 0.0), alpha: float = 0.62):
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


def wrap(s: str, width: int = 92) -> str:
    return "\n".join(textwrap.wrap(" ".join(str(s).split()), width=width))


def load_eval_record(path: Path, sample_id: int) -> dict:
    for row in load_jsonl(path):
        if int(row["sample_id"]) == sample_id:
            return row
    raise SystemExit(f"sample_id={sample_id} not found in {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/code/V2Drop-main-src"))
    parser.add_argument("--model-path", type=Path, default=Path("/root/models/Qwen2-VL-7B-Instruct"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"))
    parser.add_argument("--sample-jsonl", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/xlrs-subset.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/case_studies"))
    parser.add_argument("--sample-id", type=int, default=237)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--target-layers", default="3,16,22")
    parser.add_argument("--keep-ratios", default="0.25,0.05,0")
    parser.add_argument("--structure-budget-ratio", type=float, default=0.5)
    parser.add_argument("--attention-layers", default="-1,-2,-3,-4")
    args = parser.parse_args()

    qwen_code = args.repo_dir / "Qwen2-VL"
    local_transformers = qwen_code / "transformers" / "src"
    if local_transformers.exists():
        sys.path.insert(0, str(local_transformers))
    sys.path.insert(0, str(qwen_code))
    from transformers import AutoProcessor
    from Qwen2VL_V2Drop import Qwen2VLForConditionalGeneration

    target_layers = [int(x) for x in args.target_layers.split(",") if x.strip()]
    keep_ratios = [float(x) for x in args.keep_ratios.split(",") if x.strip()]
    keep_ratio_by_layer = dict(zip(target_layers, keep_ratios))

    sample_records = {int(r["sample_id"]): r for r in load_jsonl(args.sample_jsonl)}
    rec = sample_records[args.sample_id]
    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict["train"] if hasattr(ds_dict, "keys") else ds_dict
    row = ds[rec["row_id"]]
    images = [img.convert("RGB") for img in row["image"]]
    image = images[0]
    display_image = image.copy()
    display_image.thumbnail((1600, 1600))

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True, max_pixels=args.max_pixels)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    prompt = build_prompt(rec)
    content = [{"type": "image", "image": ""} for _ in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    start, length = find_image_span(inputs["input_ids"][0], image_token_id)
    merge_size = int(getattr(model.config.vision_config, "spatial_merge_size", 2))

    model.config.DART_config = None
    with torch.inference_mode():
        outputs = model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    attentions = outputs.attentions
    layer_ids = [int(x) for x in args.attention_layers.split(",") if x.strip()]
    resolved_layers = []
    for lid in layer_ids:
        resolved_layers.append(len(attentions) + lid if lid < 0 else lid)
    text_positions = torch.arange(start + length, inputs["input_ids"].shape[1], device=model.device)
    attn_scores = []
    for lid in resolved_layers:
        attn = attentions[lid][0].float()
        score = attn[:, text_positions, start : start + length].mean(dim=(0, 1))
        attn_scores.append(score.detach().cpu())
    attn_vec = torch.stack(attn_scores).mean(dim=0).numpy()
    attn_grid = scores_to_grid(attn_vec, inputs["image_grid_thw"], merge_size, length)
    del outputs, attentions
    torch.cuda.empty_cache()

    structure_scores = edge_texture_scores(images, inputs["image_grid_thw"], length, merge_size=merge_size)
    structure_grid = scores_to_grid(structure_scores, inputs["image_grid_thw"], merge_size, length)
    joint_grid = normalize(attn_grid * (0.4 + 0.6 * structure_grid))

    del model
    torch.cuda.empty_cache()
    trace_model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    trace_inputs = {k: v.to(trace_model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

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
            # A single prefill forward pass is enough to populate token_selection_trace.
            trace_model(**trace_inputs, use_cache=False, return_dict=True)
        trace = getattr(trace_model.model, "token_selection_trace", [])
        return trace

    v2_trace = run_trace("v2drop")
    sv_trace = run_trace("sv2drop")
    v2_layer3 = next((t for t in v2_trace if int(t["layer"]) == target_layers[0]), v2_trace[0])
    sv_layer3 = next((t for t in sv_trace if int(t["layer"]) == target_layers[0]), sv_trace[0])
    v2_mask = mask_from_indices(v2_layer3["selected_original_indices"], inputs["image_grid_thw"], merge_size, length)
    sv_mask = mask_from_indices(sv_layer3["selected_original_indices"], inputs["image_grid_thw"], merge_size, length)

    eval_dir = Path("/root/autodl-tmp/RS-V2Drop/outputs")
    full_eval = load_eval_record(eval_dir / "eval_qwen2vl_full_xlrs-subset_px1m.jsonl", args.sample_id)
    v2_eval = load_eval_record(eval_dir / "eval_qwen2vl_v2drop_xlrs-subset_px1m.jsonl", args.sample_id)
    sv_eval = load_eval_record(eval_dir / "eval_qwen2vl_sv2drop_xlrs-subset_px1m.jsonl", args.sample_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sv2drop_case_sample{args.sample_id}_row{rec['row_id']}"
    fig_path = args.output_dir / f"{stem}_query_attention.png"
    meta_path = args.output_dir / f"{stem}_meta.json"

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 150, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4))
    axes[0, 0].imshow(display_image)
    axes[0, 0].set_title("Original remote-sensing image")
    axes[0, 0].axis("off")
    overlay_heatmap(axes[0, 1], display_image, attn_grid, "Query-to-image attention")
    overlay_heatmap(axes[0, 2], display_image, structure_grid, "SV structure score (edge + texture)", cmap="inferno")
    overlay_mask(axes[1, 0], display_image, v2_mask, f"V2Drop retained tokens at Layer {target_layers[0]}", color=(0.1, 0.45, 0.95))
    overlay_mask(axes[1, 1], display_image, sv_mask, f"SV2Drop retained tokens at Layer {target_layers[0]}", color=(1.0, 0.45, 0.0))
    overlay_heatmap(axes[1, 2], display_image, joint_grid, "Attention x structure alignment", cmap="magma")
    options = "  ".join(rec["options"])
    caption = (
        f"XLRS-Subset sample {args.sample_id}, row {rec['row_id']} | {rec['category']}\n"
        f"Q: {wrap(rec['question'], 120)}\n"
        f"Options: {wrap(options, 120)}\n"
        f"Answer={rec['answer']} | Full={full_eval['prediction']} | V2Drop={v2_eval['prediction']} | SV2Drop={sv_eval['prediction']}"
    )
    fig.suptitle("SV2Drop absolute-advantage case: query-related structure is preserved", y=0.985, fontsize=14)
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.955])
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    zoom_path = args.output_dir / f"{stem}_query_attention_zoom.png"
    crop_box = find_red_roi_crop(display_image)
    attn_img = grid_to_image(attn_grid, display_image, resample=Image.BILINEAR)
    structure_img = grid_to_image(structure_grid, display_image, resample=Image.BILINEAR)
    joint_img = grid_to_image(joint_grid, display_image, resample=Image.BILINEAR)
    v2_mask_img = grid_to_image(v2_mask, display_image, resample=Image.NEAREST)
    sv_mask_img = grid_to_image(sv_mask, display_image, resample=Image.NEAREST)
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.0))
    axes[0, 0].imshow(display_image.crop(crop_box))
    axes[0, 0].set_title("Zoomed ROI: red circle")
    axes[0, 0].axis("off")
    overlay_heatmap_crop(axes[0, 1], display_image, attn_img, crop_box, "Query-to-image attention")
    overlay_heatmap_crop(axes[0, 2], display_image, structure_img, crop_box, "SV structure score", cmap="inferno")
    overlay_mask_crop(axes[1, 0], display_image, v2_mask_img, crop_box, f"V2Drop retained tokens L{target_layers[0]}", color=(0.1, 0.45, 0.95))
    overlay_mask_crop(axes[1, 1], display_image, sv_mask_img, crop_box, f"SV2Drop retained tokens L{target_layers[0]}", color=(1.0, 0.45, 0.0))
    overlay_heatmap_crop(axes[1, 2], display_image, joint_img, crop_box, "Attention x structure", cmap="magma")
    fig.suptitle("Zoomed explanation: SV2Drop preserves query-related local structure", y=0.985, fontsize=14)
    fig.text(
        0.5,
        0.025,
        f"Sample {args.sample_id}, row {rec['row_id']} | Answer={rec['answer']} | Full={full_eval['prediction']} | V2Drop={v2_eval['prediction']} | SV2Drop={sv_eval['prediction']}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.955])
    fig.savefig(zoom_path, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "sample_id": args.sample_id,
        "row_id": rec["row_id"],
        "path": rec["path"],
        "category": rec["category"],
        "question": rec["question"],
        "options": rec["options"],
        "answer": rec["answer"],
        "full_prediction": full_eval["prediction"],
        "v2drop_prediction": v2_eval["prediction"],
        "sv2drop_prediction": sv_eval["prediction"],
        "trace_v2drop": v2_trace,
        "trace_sv2drop": sv_trace,
        "image_token_length": length,
        "image_grid_thw": inputs["image_grid_thw"].detach().cpu().tolist(),
        "attention_layers": resolved_layers,
        "figure": str(fig_path),
        "zoom_figure": str(zoom_path),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", fig_path)
    print("wrote", zoom_path)
    print("wrote", meta_path)
    print(json.dumps({k: meta[k] for k in ["sample_id", "row_id", "answer", "full_prediction", "v2drop_prediction", "sv2drop_prediction", "image_token_length", "image_grid_thw"]}, ensure_ascii=False, indent=2))
    print("v2_trace_layer3", v2_layer3)
    print("sv_trace_layer3", sv_layer3)


if __name__ == "__main__":
    main()
