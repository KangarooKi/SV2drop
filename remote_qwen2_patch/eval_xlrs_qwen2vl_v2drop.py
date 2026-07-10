#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_from_disk


def load_jsonl(path: Path, limit: int | None = None):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def build_prompt(row: dict) -> str:
    opts = '\n'.join(row['options'])
    return (
        f"Question: {row['question']}\n"
        f"Options:\n{opts}\n"
        "Answer with the correct option letter or letters only (for example, A or BCD)."
    )


def extract_letters(text: str) -> set[str]:
    text = str(text).upper().strip()
    letters = re.findall(r'\b[ABCD]\b', text)
    if letters:
        return set(letters)
    m = re.search(r'\b([ABCD]{1,4})\b', text)
    return set(m.group(1)) if m else set()


def answer_letters(answer: str) -> set[str]:
    return set(re.findall(r'[ABCD]', str(answer).upper()))


def find_image_span(input_ids: torch.Tensor, image_token_id: int) -> tuple[int, int]:
    positions = (input_ids == image_token_id).nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        return 0, 0
    return int(positions[0].item()), int(positions.numel())


def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    scores = scores.float()
    scores = scores - scores.min()
    return scores / scores.max().clamp_min(1e-6)


def parse_image_resolution(question: str) -> tuple[int, int] | None:
    m = re.search(r'Image resolution:\s*(\d+)\s*x\s*(\d+)', question, flags=re.I)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def parse_bbox(question: str) -> tuple[float, float, float, float] | None:
    m = re.search(
        r'Bounding box:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]',
        question,
        flags=re.I,
    )
    if not m:
        return None
    x1, y1, x2, y2 = [float(m.group(i)) for i in range(1, 5)]
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def edge_texture_scores(images, image_grid_thw: torch.Tensor, image_token_length: int, merge_size: int = 2) -> torch.Tensor:
    score_chunks = []
    for img, grid in zip(images, image_grid_thw.detach().cpu().tolist()):
        t, h, w = [int(x) for x in grid]
        mh, mw = max(1, h // merge_size), max(1, w // merge_size)
        gray = img.convert('L').resize((mw, mh))
        pix = torch.tensor(list(gray.getdata()), dtype=torch.float32).view(1, 1, mh, mw) / 255.0
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        gx = F.conv2d(pix, sobel_x, padding=1)
        gy = F.conv2d(pix, sobel_y, padding=1)
        edge = torch.sqrt(gx.square() + gy.square() + 1e-6)
        mean = F.avg_pool2d(pix, kernel_size=3, stride=1, padding=1)
        texture = (pix - mean).abs()
        score = (edge + texture).flatten()
        if t > 1:
            score = score.repeat(t)
        score_chunks.append(score)
    if score_chunks:
        scores = torch.cat(score_chunks)
    else:
        scores = torch.zeros(image_token_length, dtype=torch.float32)
    if scores.numel() != image_token_length:
        scores = F.interpolate(
            scores.view(1, 1, 1, -1),
            size=(1, image_token_length),
            mode='linear',
            align_corners=False,
        ).flatten()
    return normalize_scores(scores)


def roi_scores(
    images,
    image_grid_thw: torch.Tensor,
    image_token_length: int,
    question: str,
    bbox_margin_ratio: float = 0.15,
    merge_size: int = 2,
) -> tuple[torch.Tensor, dict]:
    bbox = parse_bbox(question)
    resolution = parse_image_resolution(question)
    score_chunks = []
    roi_token_count = 0
    for idx, (img, grid) in enumerate(zip(images, image_grid_thw.detach().cpu().tolist())):
        t, h, w = [int(x) for x in grid]
        mh, mw = max(1, h // merge_size), max(1, w // merge_size)
        score = torch.zeros(mh, mw, dtype=torch.float32)
        if idx == 0 and bbox is not None:
            orig_w, orig_h = resolution if resolution is not None else img.size
            x1, y1, x2, y2 = bbox
            margin_x = max(1.0, (x2 - x1) * bbox_margin_ratio)
            margin_y = max(1.0, (y2 - y1) * bbox_margin_ratio)
            x1 = max(0.0, x1 - margin_x)
            y1 = max(0.0, y1 - margin_y)
            x2 = min(float(orig_w), x2 + margin_x)
            y2 = min(float(orig_h), y2 + margin_y)
            tx1 = max(0, min(mw - 1, int(torch.floor(torch.tensor(x1 / max(orig_w, 1) * mw)).item())))
            ty1 = max(0, min(mh - 1, int(torch.floor(torch.tensor(y1 / max(orig_h, 1) * mh)).item())))
            tx2 = max(tx1 + 1, min(mw, int(torch.ceil(torch.tensor(x2 / max(orig_w, 1) * mw)).item())))
            ty2 = max(ty1 + 1, min(mh, int(torch.ceil(torch.tensor(y2 / max(orig_h, 1) * mh)).item())))
            score[ty1:ty2, tx1:tx2] = 1.0
            roi_token_count += int(score.sum().item()) * max(1, t)
            # Add a soft local halo so tiny boxes do not become single brittle tokens.
            halo = F.avg_pool2d(score.view(1, 1, mh, mw), kernel_size=5, stride=1, padding=2).view(mh, mw)
            score = torch.maximum(score, 0.5 * halo)
        flat = score.flatten()
        if t > 1:
            flat = flat.repeat(t)
        score_chunks.append(flat)
    if score_chunks:
        scores = torch.cat(score_chunks)
    else:
        scores = torch.zeros(image_token_length, dtype=torch.float32)
    if scores.numel() != image_token_length:
        scores = F.interpolate(
            scores.view(1, 1, 1, -1),
            size=(1, image_token_length),
            mode='linear',
            align_corners=False,
        ).flatten()
    meta = {
        'has_roi_bbox': bbox is not None,
        'roi_token_count': roi_token_count,
    }
    return normalize_scores(scores), meta


def image_structure_scores(
    images,
    image_grid_thw: torch.Tensor,
    image_token_length: int,
    question: str,
    mode: str = 'edge',
    bbox_margin_ratio: float = 0.15,
    merge_size: int = 2,
) -> tuple[list[float], dict]:
    """Return one image-only structure score per merged visual token."""
    edge = edge_texture_scores(images, image_grid_thw, image_token_length, merge_size=merge_size)
    roi, meta = roi_scores(
        images,
        image_grid_thw,
        image_token_length,
        question=question,
        bbox_margin_ratio=bbox_margin_ratio,
        merge_size=merge_size,
    )
    if mode == 'edge' or not meta['has_roi_bbox']:
        scores = edge
    elif mode == 'roi':
        scores = normalize_scores(0.15 * edge + roi)
    elif mode == 'roi_edge':
        scores = normalize_scores(0.45 * edge + 0.55 * roi)
    else:
        raise ValueError(f'unknown structure mode: {mode}')
    meta['structure_mode'] = mode
    return scores.tolist(), meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-dir', type=Path, default=Path('/root/autodl-tmp/RS-V2Drop/code/V2Drop-main-src'))
    parser.add_argument('--model-path', type=Path, default=Path('/root/models/Qwen2-VL-7B-Instruct'))
    parser.add_argument('--dataset-dir', type=Path, default=Path('/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite'))
    parser.add_argument('--sample-jsonl', type=Path, default=Path('/root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/sample_500_seed2026.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('/root/autodl-tmp/RS-V2Drop/outputs/eval_qwen2vl_v2drop_sample500.jsonl'))
    parser.add_argument('--method', choices=['full', 'v2drop', 'sv2drop'], default='v2drop')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--max-pixels', type=int, default=4194304)
    parser.add_argument('--attn-implementation', default='flash_attention_2')
    parser.add_argument('--target-layers', default='3,16,22')
    parser.add_argument('--keep-ratios', default='0.25,0.05,0')
    parser.add_argument('--structure-budget-ratio', type=float, default=0.5)
    parser.add_argument('--structure-mode', choices=['edge', 'roi', 'roi_edge'], default='edge')
    parser.add_argument('--bbox-margin-ratio', type=float, default=0.15)
    parser.add_argument('--print-every', type=int, default=1)
    args = parser.parse_args()

    target_layers = [int(x) for x in args.target_layers.split(',') if x.strip()]
    keep_ratios = [float(x) for x in args.keep_ratios.split(',') if x.strip()]
    if len(target_layers) != len(keep_ratios):
        raise SystemExit('--target-layers and --keep-ratios must have the same length')
    keep_ratio_by_layer = dict(zip(target_layers, keep_ratios))

    qwen_code = args.repo_dir / 'Qwen2-VL'
    local_transformers = qwen_code / 'transformers' / 'src'
    if local_transformers.exists():
        sys.path.insert(0, str(local_transformers))
    sys.path.insert(0, str(qwen_code))
    from transformers import AutoProcessor
    from Qwen2VL_V2Drop import Qwen2VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available. Run this script on a GPU instance.')

    processor = AutoProcessor.from_pretrained(
        str(args.model_path),
        trust_remote_code=True,
        max_pixels=args.max_pixels,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map='auto',
        trust_remote_code=True,
    ).eval()

    image_token_id = getattr(model.config, 'image_token_id', None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    print('image_token_id', image_token_id)

    ds_dict = load_from_disk(str(args.dataset_dir))
    ds = ds_dict['train'] if hasattr(ds_dict, 'keys') else ds_dict
    records = load_jsonl(args.sample_jsonl, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    correct = 0
    total = 0
    with args.output.open('w', encoding='utf-8') as f:
        for rec in records:
            row = ds[rec['row_id']]
            images = [img.convert('RGB') for img in row['image']]
            prompt = build_prompt(rec)
            content = [{'type': 'image', 'image': ''} for _ in images]
            content.append({'type': 'text', 'text': prompt})
            messages = [{
                'role': 'user',
                'content': content,
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, padding=True, return_tensors='pt')
            inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

            if args.method in {'v2drop', 'sv2drop'}:
                start, length = find_image_span(inputs['input_ids'][0], image_token_id)
                structure_meta = {}
                model.config.DART_config = {
                    'image_token_start_index': start,
                    'image_token_length': length,
                    'target_layer_indices': target_layers,
                    'keep_ratio_by_layer': keep_ratio_by_layer,
                }
                if args.method == 'sv2drop':
                    structure_scores, structure_meta = image_structure_scores(
                        images,
                        inputs['image_grid_thw'],
                        length,
                        question=rec['question'],
                        mode=args.structure_mode,
                        bbox_margin_ratio=args.bbox_margin_ratio,
                    )
                    model.config.DART_config.update({
                        'structure_scores': structure_scores,
                        'structure_budget_ratio': args.structure_budget_ratio,
                    })
            else:
                start, length = 0, 0
                structure_meta = {}
                model.config.DART_config = None

            t0 = time.time()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            latency = time.time() - t0
            new_tokens = generated[:, inputs['input_ids'].shape[1]:]
            decoded = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            pred_letters = extract_letters(decoded)
            pred = ''.join(sorted(pred_letters)) if pred_letters else None
            valid_answers = answer_letters(rec['answer'])
            ok = pred_letters == valid_answers if valid_answers else pred == rec['answer']
            correct += int(ok)
            total += 1

            out = dict(rec)
            out.update({
                'method': args.method,
                'prediction_raw': decoded,
                'prediction': pred,
                'prediction_letters': sorted(pred_letters),
                'correct': ok,
                'answer_letters': sorted(valid_answers),
                'image_token_start_index': start,
                'image_token_length': length,
                'num_images': len(images),
                'target_layers': target_layers if args.method in {'v2drop', 'sv2drop'} else [],
                'keep_ratio_by_layer': keep_ratio_by_layer if args.method in {'v2drop', 'sv2drop'} else {},
                'structure_budget_ratio': args.structure_budget_ratio if args.method == 'sv2drop' else None,
                'structure_mode': args.structure_mode if args.method == 'sv2drop' else None,
                'structure_meta': structure_meta if args.method == 'sv2drop' else {},
                'latency_sec': latency,
            })
            f.write(json.dumps(out, ensure_ascii=False) + '\n')
            f.flush()
            if args.print_every > 0 and (total == 1 or total % args.print_every == 0 or total == len(records)):
                print(f"[{total}/{len(records)}] pred={pred} gt={rec['answer']} ok={ok} acc={correct/total:.3f} latency={latency:.2f}s")

    print(f'final accuracy: {correct}/{total} = {correct/total if total else 0:.4f}')
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
