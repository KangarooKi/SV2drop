#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_from_disk
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def build_prompt(question: str, options: list[str]) -> str:
    opts = "\n".join(options)
    return (
        f"Question: {question}\n"
        f"Options:\n{opts}\n"
        "Answer with the correct option letter or letters only (for example, A or BCD)."
    )


def extract_letters(text: str) -> set[str]:
    text = str(text).upper().strip()
    letters = re.findall(r"\b[ABCD]\b", text)
    if letters:
        return set(letters)
    compact = re.search(r"\b([ABCD]{1,4})\b", text)
    return set(compact.group(1)) if compact else set()


def answer_letters(answer: str) -> set[str]:
    return set(re.findall(r"[ABCD]", str(answer).upper()))


def find_image_span(input_ids: torch.Tensor, image_token_id: int) -> tuple[int, int]:
    positions = (input_ids == image_token_id).nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        return 0, 0
    return int(positions[0].item()), int(positions.numel())


def model_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def tensor_to_device(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for row in rows if row.get("correct"))
    latencies = [float(row["latency_sec"]) for row in rows if row.get("latency_sec") is not None]
    by_category: dict[str, dict[str, Any]] = {}
    bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bucket[str(row.get("category", "unknown"))].append(row)
    for name, items in sorted(bucket.items()):
        item_latencies = [float(row["latency_sec"]) for row in items if row.get("latency_sec") is not None]
        by_category[name] = {
            "total": len(items),
            "correct": sum(1 for row in items if row.get("correct")),
            "accuracy": sum(1 for row in items if row.get("correct")) / len(items) if items else 0.0,
            "mean_latency_sec": statistics.mean(item_latencies) if item_latencies else None,
        }
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "mean_latency_sec": statistics.mean(latencies) if latencies else None,
        "median_latency_sec": statistics.median(latencies) if latencies else None,
        "sum_latency_sec": sum(latencies) if latencies else None,
        "by_category": by_category,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("/root/models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite"))
    parser.add_argument(
        "--sample-jsonl",
        type=Path,
        default=Path("/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/sample_500_seed2026.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=Path("/root/autodl-tmp/RS-V2Drop/outputs/eval_qwen3vl_full.jsonl"))
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=1_048_576)
    parser.add_argument("--min-pixels", type=int)
    parser.add_argument("--attn-implementation", default="flash_attention_2", choices=["auto", "eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--dry-run-config", action="store_true")
    args = parser.parse_args()

    cfg = AutoConfig.from_pretrained(str(args.model_path), trust_remote_code=True)
    vision_cfg = getattr(cfg, "vision_config", None)
    deepstack_indexes = list(getattr(vision_cfg, "deepstack_visual_indexes", []) or [])
    print("model_type", getattr(cfg, "model_type", None))
    print("deepstack_visual_indexes", deepstack_indexes)

    if args.dry_run_config:
        return
    if not args.allow_cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Start a GPU instance before running Qwen3-VL inference.")

    processor_kwargs: dict[str, Any] = {"trust_remote_code": True, "max_pixels": args.max_pixels}
    if args.min_pixels is not None:
        processor_kwargs["min_pixels"] = args.min_pixels
    processor = AutoProcessor.from_pretrained(str(args.model_path), **processor_kwargs)

    model_kwargs: dict[str, Any] = {
        "device_map": args.device_map,
        "trust_remote_code": True,
    }
    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attn_implementation
    if args.dtype == "auto":
        model_kwargs["dtype"] = "auto"
    else:
        model_kwargs["dtype"] = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[args.dtype]
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(args.model_path), **model_kwargs).eval()
    device = model_device(model)
    print("model_device", device)

    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    print("image_token_id", image_token_id)

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict["train"] if hasattr(ds_dict, "keys") else ds_dict
    records = load_jsonl(args.sample_jsonl, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_output = args.summary_output or args.output.with_suffix(".summary.json")

    written_rows: list[dict[str, Any]] = []
    correct = 0
    total = 0
    with args.output.open("w", encoding="utf-8") as f:
        for rec in records:
            row_id = int(rec["row_id"])
            row = ds[row_id]
            question = rec.get("question") or row["question"]
            options = rec.get("options") or row["multi-choice options"]
            answer = rec.get("answer") or row["answer"]
            images = [img.convert("RGB") for img in row["image"]]
            prompt = build_prompt(question, list(options))
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": img} for img in images] + [{"type": "text", "text": prompt}],
                }
            ]

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = tensor_to_device(inputs, device)
            start, length = find_image_span(inputs["input_ids"][0], int(image_token_id))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = time.time() - t0

            new_tokens = generated[:, inputs["input_ids"].shape[1] :]
            decoded = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            pred_letters = extract_letters(decoded)
            valid_answers = answer_letters(answer)
            ok = pred_letters == valid_answers
            correct += int(ok)
            total += 1

            out = dict(rec)
            out.update(
                {
                    "model": "Qwen3-VL-8B-Instruct",
                    "method": "full",
                    "row_id": row_id,
                    "question": question,
                    "options": list(options),
                    "answer": answer,
                    "category": row.get("category"),
                    "l2_category": row.get("l2-category"),
                    "prediction_raw": decoded,
                    "prediction": "".join(sorted(pred_letters)) if pred_letters else None,
                    "prediction_letters": sorted(pred_letters),
                    "answer_letters": sorted(valid_answers),
                    "correct": ok,
                    "latency_sec": latency,
                    "num_images": len(images),
                    "image_sizes": [list(img.size) for img in images],
                    "image_token_start_index": start,
                    "image_token_length": length,
                    "input_shape": list(inputs["input_ids"].shape),
                    "image_grid_thw": inputs.get("image_grid_thw").detach().cpu().tolist()
                    if torch.is_tensor(inputs.get("image_grid_thw"))
                    else None,
                    "deepstack_visual_indexes": deepstack_indexes,
                    "max_pixels": args.max_pixels,
                    "attn_implementation": args.attn_implementation,
                    "dtype": args.dtype,
                }
            )
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            written_rows.append(out)

            if args.print_every > 0 and (total == 1 or total % args.print_every == 0 or total == len(records)):
                print(
                    f"[{total}/{len(records)}] row={row_id} pred={out['prediction']} "
                    f"gt={answer} ok={ok} acc={correct/total:.3f} latency={latency:.2f}s"
                )

            del inputs, generated, new_tokens
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = summarize(written_rows)
    summary.update(
        {
            "model_path": str(args.model_path),
            "dataset_dir": str(args.dataset_dir),
            "sample_jsonl": str(args.sample_jsonl),
            "output": str(args.output),
            "max_pixels": args.max_pixels,
            "attn_implementation": args.attn_implementation,
            "dtype": args.dtype,
            "deepstack_visual_indexes": deepstack_indexes,
            "answer_format": "strict option-letter set equality",
        }
    )
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"final accuracy: {summary['correct']}/{summary['total']} = {summary['accuracy']:.4f}")
    print(f"wrote {args.output}")
    print(f"wrote {summary_output}")


if __name__ == "__main__":
    main()
