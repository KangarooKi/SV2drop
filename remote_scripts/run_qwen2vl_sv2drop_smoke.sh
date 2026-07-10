#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/RS-V2Drop

/root/miniconda3/bin/python scripts/eval_xlrs_qwen2vl_v2drop.py \
  --model-path /root/models/Qwen2-VL-7B-Instruct \
  --dataset-dir /root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite \
  --sample-jsonl /root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/sample_100_seed2026.jsonl \
  --output /root/autodl-tmp/RS-V2Drop/outputs/smoke_qwen2vl_sv2drop_limit3_px1m.jsonl \
  --method sv2drop \
  --limit 3 \
  --max-pixels 1048576 \
  --target-layers 3,16,22 \
  --keep-ratios 0.25,0.05,0 \
  --structure-budget-ratio 0.5 \
  --print-every 1
