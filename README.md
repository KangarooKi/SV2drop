# SV2Drop: Structure-Aware Visual Token Pruning for Remote-Sensing VQA

This repository contains an inference-time visual token pruning prototype for
remote-sensing visual question answering (VQA). The method combines cross-layer
L2 representation variation with image-structure priors to keep visual tokens
that are either semantically active or structurally informative.

## Motivation

Remote-sensing VQA often contains large homogeneous backgrounds and small
answer-critical targets. Pure variation-based pruning can accelerate inference,
but may under-preserve tiny objects, object boundaries, and local counting
regions. SV2Drop adds a lightweight structure guard so that high-edge and
high-texture visual tokens receive part of the retention budget.

## Method

For each visual token, SV2Drop uses two signals:

- **L2 variation score**: cross-layer hidden-state change,
  `||h_i^l - h_i^{l-1}||_2`.
- **Structure score**: Sobel edge response plus local texture response, computed
  from the image mapped to the merged visual-token grid.

Under the same visual-token budget `K`, SV2Drop keeps:

```text
alpha * K tokens from structure score
(1 - alpha) * K tokens from L2 variation score
```

The current experiments use `alpha = 0.5`, target layers `3,16,22`, and keep
ratios `0.25,0.05,0`.

## Repository Layout

```text
remote_qwen2_patch/
  eval_xlrs_qwen2vl_v2drop.py      # Qwen2-VL XLRS evaluation with full / L2 / SV2Drop modes
  modeling_qwen2_vl_self.py        # patched Qwen2-VL pruning logic
  generate_sv_case_heatmap.py      # case-study heatmap generation

remote_scripts/
  run_qwen2vl_sv2drop_*.sh         # remote evaluation launch scripts
  find_query_retention_cases.py    # retention case mining
  make_query_retention_zoom_case.py
  mark_retained_patches_case.py

scripts/
  inspect_xlrs_lite.py             # dataset inspection
  make_xlrs_sample.py              # subset construction
  structure_scores.py              # model-free structure score visualization

rs_v2drop_outputs/
  selected figures, speed curves, and case-study analysis artifacts
```

## Main Results

On the local `XLRS-Subset` benchmark built from XLRS-Bench-lite:

| Method | Overall Acc. | Counting Acc. | Regional Counting Acc. | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Full | 40.25% | 38.44% | 36.00% | 1.00x |
| L2 pruning | 39.00% | 37.19% | 35.00% | 1.50x |
| SV2Drop | **41.25%** | **39.69%** | **42.00%** | **1.47x** |

SV2Drop keeps near-pruning speed while improving accuracy on
structure-sensitive regional counting questions.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Example evaluation command:

```bash
python remote_qwen2_patch/eval_xlrs_qwen2vl_v2drop.py \
  --model-path /path/to/Qwen2-VL-7B-Instruct \
  --dataset-dir /path/to/XLRS-Bench-lite \
  --sample-jsonl /path/to/sample.jsonl \
  --output outputs/eval_sv2drop.jsonl \
  --method sv2drop \
  --target-layers 3,16,22 \
  --keep-ratios 0.25,0.05,0 \
  --structure-budget-ratio 0.5
```

The scripts assume a local Qwen2-VL-compatible environment and may require
adapting model, dataset, and output paths for your machine.

## Notes

- This is an inference-time pruning method; no model training is required.
- Model weights and datasets are not included.
- Large intermediate files and local presentation outputs are excluded from git.
