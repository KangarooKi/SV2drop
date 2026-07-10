#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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


def mask_from_indices(indices: list[int], image_grid_thw: torch.Tensor, merge_size: int, image_token_length: int) -> np.ndarray:
    scores = np.zeros(image_token_length, dtype=np.float32)
    for idx in indices:
        idx = int(idx)
        if 0 <= idx < image_token_length:
            scores[idx] = 1.0
    return scores_to_grid(scores, image_grid_thw, merge_size, image_token_length)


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


def retained_set(trace: list[dict], layer: int) -> set[int]:
    row = next((t for t in trace if int(t["layer"]) == layer), None)
    if row is None:
        return set()
    return {int(x) for x in row["selected_original_indices"]}


def retention_metrics(attn: np.ndarray, retained: set[int], query_top: set[int]) -> dict:
    if not retained:
        return {"top_recall": 0.0, "attn_mass": 0.0, "retained": 0}
    attn = np.asarray(attn, dtype=np.float64)
    retained_idx = np.array(sorted(i for i in retained if 0 <= i < attn.shape[0]), dtype=np.int64)
    top_recall = len(retained & query_top) / max(1, len(query_top))
    attn_mass = float(attn[retained_idx].sum() / max(float(attn.sum()), 1e-12))
    return {"top_recall": float(top_recall), "attn_mass": attn_mass, "retained": int(len(retained))}


def overlay_heatmap(ax, image: Image.Image, grid: np.ndarray, title: str, cmap: str = "turbo", alpha: float = 0.50):
    ax.imshow(image)
    ax.imshow(grid, cmap=cmap, alpha=alpha, extent=(0, image.width, image.height, 0), interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")


def overlay_mask(ax, image: Image.Image, grid: np.ndarray, title: str, color=(1.0, 0.45, 0.0), alpha: float = 0.58):
    ax.imshow(image)
    rgba = np.zeros((*grid.shape, 4), dtype=np.float32)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = (grid > 0.5).astype(np.float32) * alpha
    ax.imshow(rgba, extent=(0, image.width, image.height, 0), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def wrap(s: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(" ".join(str(s).split()), width=width))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/code/V2Drop-main-src"))
    parser.add_argument("--model-path", type=Path, default=Path("/root/models/Qwen2-VL-7B-Instruct"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"))
    parser.add_argument("--sample-jsonl", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/xlrs-subset.jsonl"))
    parser.add_argument("--eval-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/query_retention_cases"))
    parser.add_argument("--candidate-mode", choices=["absolute", "sv_gt_v2"], default="absolute")
    parser.add_argument("--sample-ids", default="")
    parser.add_argument("--top-frac", type=float, default=0.05)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--target-layers", default="3,16,22")
    parser.add_argument("--keep-ratios", default="0.25,0.05,0")
    parser.add_argument("--structure-budget-ratio", type=float, default=0.5)
    parser.add_argument("--attention-layers", default="-1,-2,-3,-4")
    parser.add_argument("--make-figures", type=int, default=6)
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

    target_layers = [int(x) for x in args.target_layers.split(",") if x.strip()]
    keep_ratios = [float(x) for x in args.keep_ratios.split(",") if x.strip()]
    keep_ratio_by_layer = dict(zip(target_layers, keep_ratios))

    sample_rows = {int(r["sample_id"]): r for r in load_jsonl(args.sample_jsonl)}
    full = {int(r["sample_id"]): r for r in load_jsonl(args.eval_dir / "eval_qwen2vl_full_xlrs-subset_px1m.jsonl")}
    v2 = {int(r["sample_id"]): r for r in load_jsonl(args.eval_dir / "eval_qwen2vl_v2drop_xlrs-subset_px1m.jsonl")}
    sv = {int(r["sample_id"]): r for r in load_jsonl(args.eval_dir / "eval_qwen2vl_sv2drop_xlrs-subset_px1m.jsonl")}
    if args.sample_ids.strip():
        candidate_ids = [int(x) for x in args.sample_ids.replace(",", " ").split()]
    else:
        candidate_ids = []
        for sid in sorted(set(full) & set(v2) & set(sv)):
            if args.candidate_mode == "absolute":
                if sv[sid]["correct"] and (not v2[sid]["correct"]) and (not full[sid]["correct"]):
                    candidate_ids.append(sid)
            else:
                if sv[sid]["correct"] and (not v2[sid]["correct"]):
                    candidate_ids.append(sid)
    print("candidate_ids", candidate_ids)

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict["train"] if hasattr(ds_dict, "keys") else ds_dict
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True, max_pixels=args.max_pixels)

    print("loading eager model for query-to-image attention")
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

    cached = {}
    layer_ids = [int(x) for x in args.attention_layers.split(",") if x.strip()]
    for sid in candidate_ids:
        rec = sample_rows[sid]
        row = ds[rec["row_id"]]
        images = [img.convert("RGB") for img in row["image"]]
        prompt = build_prompt(rec)
        content = [{"type": "image", "image": ""} for _ in images]
        content.append({"type": "text", "text": prompt})
        text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
        inputs = {k: v.to(attn_model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        start, length = find_image_span(inputs["input_ids"][0], image_token_id)
        attn_model.config.DART_config = None
        with torch.inference_mode():
            outputs = attn_model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
        attentions = outputs.attentions
        resolved_layers = [len(attentions) + lid if lid < 0 else lid for lid in layer_ids]
        text_positions = torch.arange(start + length, inputs["input_ids"].shape[1], device=attn_model.device)
        scores = []
        for lid in resolved_layers:
            attn = attentions[lid][0].float()
            score = attn[:, text_positions, start : start + length].mean(dim=(0, 1))
            scores.append(score.detach().cpu())
        attn_vec = torch.stack(scores).mean(dim=0).numpy()
        attn_vec = attn_vec / max(float(attn_vec.sum()), 1e-12)
        cached[sid] = {
            "rec": rec,
            "images": images,
            "inputs_cpu": {k: v.detach().cpu() if hasattr(v, "detach") else v for k, v in inputs.items()},
            "start": start,
            "length": length,
            "attn_vec": attn_vec,
            "image_grid_thw": inputs["image_grid_thw"].detach().cpu(),
            "resolved_attention_layers": resolved_layers,
        }
        print(f"attention sid={sid} row={rec['row_id']} length={length}")
        del outputs, attentions
        torch.cuda.empty_cache()

    del attn_model
    torch.cuda.empty_cache()

    print("loading flash model for V2Drop/SV2Drop retention traces")
    trace_model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    records = []
    for sid in candidate_ids:
        item = cached[sid]
        rec = item["rec"]
        images = item["images"]
        inputs = {k: v.to(trace_model.device) if hasattr(v, "to") else v for k, v in item["inputs_cpu"].items()}
        structure_scores = edge_texture_scores(images, inputs["image_grid_thw"], item["length"], merge_size=merge_size)
        top_n = max(1, int(round(item["length"] * args.top_frac)))
        query_top = set(np.argsort(-item["attn_vec"])[:top_n].tolist())

        def run_trace(method: str) -> list[dict]:
            trace_model.config.DART_config = {
                "image_token_start_index": item["start"],
                "image_token_length": item["length"],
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
                trace_model(**inputs, use_cache=False, return_dict=True)
            return list(getattr(trace_model.model, "token_selection_trace", []))

        v2_trace = run_trace("v2drop")
        sv_trace = run_trace("sv2drop")

        row_out = {
            "sample_id": sid,
            "row_id": rec["row_id"],
            "category": rec["category"],
            "question": rec["question"],
            "options": rec["options"],
            "answer": rec["answer"],
            "full_prediction": full[sid]["prediction"],
            "v2drop_prediction": v2[sid]["prediction"],
            "sv2drop_prediction": sv[sid]["prediction"],
            "image_token_length": item["length"],
            "query_top_n": top_n,
            "attention_layers": item["resolved_attention_layers"],
            "trace_v2drop": v2_trace,
            "trace_sv2drop": sv_trace,
        }
        for layer in target_layers[:2]:
            v2_ret = retained_set(v2_trace, layer)
            sv_ret = retained_set(sv_trace, layer)
            m_v2 = retention_metrics(item["attn_vec"], v2_ret, query_top)
            m_sv = retention_metrics(item["attn_vec"], sv_ret, query_top)
            row_out[f"layer{layer}_v2_top_recall"] = m_v2["top_recall"]
            row_out[f"layer{layer}_sv_top_recall"] = m_sv["top_recall"]
            row_out[f"layer{layer}_delta_top_recall"] = m_sv["top_recall"] - m_v2["top_recall"]
            row_out[f"layer{layer}_v2_attn_mass"] = m_v2["attn_mass"]
            row_out[f"layer{layer}_sv_attn_mass"] = m_sv["attn_mass"]
            row_out[f"layer{layer}_delta_attn_mass"] = m_sv["attn_mass"] - m_v2["attn_mass"]
            row_out[f"layer{layer}_v2_retained"] = m_v2["retained"]
            row_out[f"layer{layer}_sv_retained"] = m_sv["retained"]

        row_out["rank_score"] = (
            row_out.get("layer16_delta_top_recall", 0.0) * 2.0
            + row_out.get("layer16_delta_attn_mass", 0.0)
            + 0.5 * row_out.get("layer3_delta_top_recall", 0.0)
        )
        records.append(row_out)
        print(
            "trace",
            sid,
            "L3",
            f"{row_out['layer3_v2_top_recall']:.3f}->{row_out['layer3_sv_top_recall']:.3f}",
            "L16",
            f"{row_out['layer16_v2_top_recall']:.3f}->{row_out['layer16_sv_top_recall']:.3f}",
            "score",
            f"{row_out['rank_score']:.3f}",
        )

    records.sort(key=lambda x: x["rank_score"], reverse=True)
    json_path = args.output_dir / "query_retention_case_ranking.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = args.output_dir / "query_retention_case_ranking.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "sample_id",
            "row_id",
            "category",
            "answer",
            "full_prediction",
            "v2drop_prediction",
            "sv2drop_prediction",
            "image_token_length",
            "query_top_n",
            "layer3_v2_top_recall",
            "layer3_sv_top_recall",
            "layer3_delta_top_recall",
            "layer16_v2_top_recall",
            "layer16_sv_top_recall",
            "layer16_delta_top_recall",
            "layer16_v2_attn_mass",
            "layer16_sv_attn_mass",
            "layer16_delta_attn_mass",
            "rank_score",
            "question",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fields})

    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    for rec_rank in records[: args.make_figures]:
        sid = rec_rank["sample_id"]
        item = cached[sid]
        rec = item["rec"]
        display = item["images"][0].copy()
        display.thumbnail((1400, 1400))
        attn_grid = scores_to_grid(item["attn_vec"], item["image_grid_thw"], merge_size, item["length"])
        v2_l3 = mask_from_indices(next(t["selected_original_indices"] for t in rec_rank["trace_v2drop"] if int(t["layer"]) == 3), item["image_grid_thw"], merge_size, item["length"])
        sv_l3 = mask_from_indices(next(t["selected_original_indices"] for t in rec_rank["trace_sv2drop"] if int(t["layer"]) == 3), item["image_grid_thw"], merge_size, item["length"])
        v2_l16 = mask_from_indices(next(t["selected_original_indices"] for t in rec_rank["trace_v2drop"] if int(t["layer"]) == 16), item["image_grid_thw"], merge_size, item["length"])
        sv_l16 = mask_from_indices(next(t["selected_original_indices"] for t in rec_rank["trace_sv2drop"] if int(t["layer"]) == 16), item["image_grid_thw"], merge_size, item["length"])
        structure_grid = scores_to_grid(edge_texture_scores(item["images"], item["image_grid_thw"], item["length"], merge_size=merge_size).numpy(), item["image_grid_thw"], merge_size, item["length"])

        plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "figure.dpi": 150, "savefig.dpi": 260})
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8))
        axes[0, 0].imshow(display)
        axes[0, 0].set_title("Image")
        axes[0, 0].axis("off")
        overlay_heatmap(axes[0, 1], display, attn_grid, "Full query-to-image attention")
        overlay_heatmap(axes[0, 2], display, structure_grid, "SV structure score", cmap="inferno")
        overlay_mask(
            axes[1, 0],
            display,
            v2_l3,
            f"V2Drop L3 retained | top recall {rec_rank['layer3_v2_top_recall']:.2f}",
            color=(0.1, 0.42, 0.95),
        )
        overlay_mask(
            axes[1, 1],
            display,
            sv_l3,
            f"SV2Drop L3 retained | top recall {rec_rank['layer3_sv_top_recall']:.2f}",
            color=(1.0, 0.45, 0.0),
        )
        overlay_mask(
            axes[1, 2],
            display,
            sv_l16,
            f"SV2Drop L16 retained | V2 {rec_rank['layer16_v2_top_recall']:.2f} → SV {rec_rank['layer16_sv_top_recall']:.2f}",
            color=(1.0, 0.45, 0.0),
        )
        title = (
            f"Sample {sid}, row {rec['row_id']} | Ans={rec['answer']} | "
            f"Full={full[sid]['prediction']} V2={v2[sid]['prediction']} SV={sv[sid]['prediction']}"
        )
        fig.suptitle(title, fontsize=13, y=0.985)
        caption = f"Q: {wrap(rec['question'], 116)}\nOptions: {wrap('  '.join(rec['options']), 116)}"
        fig.text(0.5, 0.018, caption, ha="center", va="bottom", fontsize=8.5)
        fig.tight_layout(rect=[0, 0.07, 1, 0.955])
        out = fig_dir / f"sample{sid}_row{rec['row_id']}_query_retention.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        rec_rank["figure"] = str(out)

    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", json_path)
    print("wrote", csv_path)
    print("top cases:")
    for r in records[: min(8, len(records))]:
        print(
            r["sample_id"],
            "row",
            r["row_id"],
            "L3",
            f"{r['layer3_v2_top_recall']:.3f}->{r['layer3_sv_top_recall']:.3f}",
            "L16",
            f"{r['layer16_v2_top_recall']:.3f}->{r['layer16_sv_top_recall']:.3f}",
            "pred",
            f"F={r['full_prediction']} V={r['v2drop_prediction']} SV={r['sv2drop_prediction']}",
            r["question"][:88],
        )


if __name__ == "__main__":
    main()
