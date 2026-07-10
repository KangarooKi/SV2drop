#!/usr/bin/env python3
"""Compute remote-sensing structure scores on image patches.

This is the model-free first step for RS-Guarded V2Drop. It produces patch-level
edge, texture, contrast, and combined A-score heatmaps plus a protected-token
mask for quick visual inspection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def minmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def patch_reduce(arr: np.ndarray, patch: int, reducer: str) -> np.ndarray:
    h, w = arr.shape[:2]
    gh, gw = h // patch, w // patch
    arr = arr[: gh * patch, : gw * patch]
    if arr.ndim == 2:
        blocks = arr.reshape(gh, patch, gw, patch)
        if reducer == "mean":
            return blocks.mean(axis=(1, 3))
        if reducer == "var":
            return blocks.var(axis=(1, 3))
    else:
        c = arr.shape[2]
        blocks = arr.reshape(gh, patch, gw, patch, c)
        if reducer == "mean":
            return blocks.mean(axis=(1, 3))
        if reducer == "var":
            return blocks.var(axis=(1, 3)).mean(axis=-1)
    raise ValueError(f"unsupported reducer: {reducer}")


def contrast_from_patch_means(means: np.ndarray) -> np.ndarray:
    gh, gw, _ = means.shape
    padded = np.pad(means, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = np.zeros((gh, gw), dtype=np.float32)
    for y in range(gh):
        for x in range(gw):
            neigh = padded[y : y + 3, x : x + 3].reshape(-1, 3)
            center = means[y, x]
            neigh_mean = (neigh.sum(axis=0) - center) / 8.0
            out[y, x] = np.linalg.norm(center - neigh_mean)
    return out


def resize_grid(grid: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)


def colorize(grid: np.ndarray) -> np.ndarray:
    heat = (minmax(grid) * 255).astype(np.uint8)
    return cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)


def overlay(rgb: np.ndarray, grid: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = colorize(grid)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(bgr, 1.0 - alpha, heat, alpha, 0.0)


def mask_overlay(rgb: np.ndarray, mask_grid: np.ndarray, patch: int) -> np.ndarray:
    out = rgb.copy()
    gh, gw = mask_grid.shape
    for y in range(gh):
        for x in range(gw):
            if mask_grid[y, x]:
                y0, y1 = y * patch, (y + 1) * patch
                x0, x1 = x * patch, (x + 1) * patch
                out[y0:y1, x0:x1, 1] = np.maximum(out[y0:y1, x0:x1, 1], 210)
                cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def process_image(path: Path, out_dir: Path, patch: int, protect_ratio: float, weights: tuple[float, float, float]) -> None:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    h2, w2 = (h // patch) * patch, (w // patch) * patch
    rgb = rgb[:h2, :w2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rgb_f = rgb.astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = patch_reduce(np.sqrt(gx * gx + gy * gy), patch, "mean")
    texture = patch_reduce(rgb_f, patch, "var")
    contrast = contrast_from_patch_means(patch_reduce(rgb_f, patch, "mean"))

    ew, tw, cw = weights
    combined = ew * minmax(edge) + tw * minmax(texture) + cw * minmax(contrast)
    keep_n = max(1, int(round(combined.size * protect_ratio)))
    thresh = np.partition(combined.reshape(-1), -keep_n)[-keep_n]
    protect = combined >= thresh

    stem = path.stem
    image_out = out_dir / stem
    image_out.mkdir(parents=True, exist_ok=True)

    grids = {
        "edge": edge,
        "texture": texture,
        "contrast": contrast,
        "combined": combined,
    }
    for name, grid in grids.items():
        full = resize_grid(grid, (rgb.shape[1], rgb.shape[0]))
        cv2.imwrite(str(image_out / f"{name}_heat.png"), colorize(full))
        cv2.imwrite(str(image_out / f"{name}_overlay.png"), overlay(rgb, full))
        np.save(image_out / f"{name}_grid.npy", grid)

    cv2.imwrite(str(image_out / "protect_mask.png"), mask_overlay(rgb, protect, patch))
    np.save(image_out / "protect_mask_grid.npy", protect.astype(np.uint8))


def iter_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--protect-ratio", type=float, default=0.15)
    parser.add_argument("--edge-weight", type=float, default=0.3)
    parser.add_argument("--texture-weight", type=float, default=0.2)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights = (args.edge_weight, args.texture_weight, args.contrast_weight)
    images = iter_images(args.image_dir)
    if not images:
        raise SystemExit(f"no images found under {args.image_dir}")

    for idx, path in enumerate(images, start=1):
        print(f"[{idx}/{len(images)}] {path}")
        process_image(path, args.output_dir, args.patch_size, args.protect_ratio, weights)


if __name__ == "__main__":
    main()
