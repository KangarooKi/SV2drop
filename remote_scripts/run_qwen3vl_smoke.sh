#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/RS-V2Drop
source /root/autodl-tmp/venvs/qwen3vl/bin/activate

python scripts/eval_xlrs_qwen3vl.py \
  --model-path /root/models/Qwen3-VL-8B-Instruct \
  --dataset-dir /root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite \
  --sample-jsonl /root/autodl-tmp/RS-V2Drop/datasets/XLRS-Bench-lite/samples/sample_500_seed2026.jsonl \
  --output /root/autodl-tmp/RS-V2Drop/outputs/smoke_qwen3vl_full_limit2_px262k.jsonl \
  --limit 2 \
  --max-pixels 262144 \
  --max-new-tokens 8 \
  --attn-implementation flash_attention_2 \
  --print-every 1
