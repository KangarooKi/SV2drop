#!/usr/bin/env python3
"""Check whether the GPU instance is ready for V2Drop inference."""

import importlib


MODULES = [
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "flash_attn",
    "qwen_vl_utils",
    "cv2",
    "numpy",
    "datasets",
    "safetensors",
]


for name in MODULES:
    try:
        mod = importlib.import_module(name)
        print(f"{name}: {getattr(mod, '__version__', 'ok')}")
    except Exception as exc:
        print(f"{name}: ERROR {type(exc).__name__}: {exc}")

import torch

print("cuda_available:", torch.cuda.is_available())
print("torch_cuda:", torch.version.cuda)
print("device_count:", torch.cuda.device_count())
for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    total_gb = props.total_memory / 1024**3
    print(f"gpu_{idx}: {props.name}, {total_gb:.1f} GB")
