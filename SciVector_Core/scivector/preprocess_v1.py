#!/usr/bin/env python3
"""Stage 2A-V1: Tiled Apple Silicon MPS Inference for SubpixelVectorNet.

Same exact contract as V0:
    predict_2x_v1(rgb_1x: uint8[H, W, 3]) -> (clean_rgb_2x, orig_rgb_2x, boundary_prob_2x, thin_stroke_2x)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from scivector.model_v1 import SubpixelVectorNet

DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "models" / "subpixel_vector_net_v1.pt"
DEFAULT_CKPT_V2 = Path(__file__).resolve().parent.parent / "models" / "subpixel_vector_net_v2.pt"
DEFAULT_CKPT_V3 = Path(__file__).resolve().parent.parent / "models" / "subpixel_vector_net_v3.pt"
_MODEL_CACHE: dict[str, tuple[SubpixelVectorNet, torch.device]] = {}


def _load_model(model_path: str | Path | None = None) -> tuple[SubpixelVectorNet, torch.device]:
    ckpt_path = str(Path(model_path) if model_path else DEFAULT_CKPT)
    if ckpt_path in _MODEL_CACHE:
        return _MODEL_CACHE[ckpt_path]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SubpixelVectorNet(base=int(ckpt.get("base_ch", 40)))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    _MODEL_CACHE[ckpt_path] = (model, device)
    return model, device


def predict_2x_v1(
    rgb_1x: np.ndarray,
    model_path: str | Path | None = None,
    tile: int = 256,
    overlap: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run overlapping tiled 2x neural inference on arbitrary-size scientific figure."""
    model, device = _load_model(model_path)
    h, w = rgb_1x.shape[:2]
    h2, w2 = h * 2, w * 2

    # Keep exact 2x bicubic reference for unbiased color & gradient fitting
    orig_rgb_2x = cv2.resize(rgb_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)

    # Pad to multiple of 4 (encoder has 2 downsamples -> stride 4); BORDER_REPLICATE is safe for any size >= 1x1
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    img_pad = cv2.copyMakeBorder(rgb_1x, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    hp, wp = img_pad.shape[:2]

    acc_rgb = np.zeros((hp * 2, wp * 2, 3), dtype=np.float32)
    acc_bnd = np.zeros((hp * 2, wp * 2), dtype=np.float32)
    acc_thn = np.zeros((hp * 2, wp * 2), dtype=np.float32)
    acc_w = np.zeros((hp * 2, wp * 2), dtype=np.float32)

    # Smooth feather window for seamless tiling
    def make_win(th: int, tw: int) -> np.ndarray:
        wy = np.ones(th, dtype=np.float32)
        wx = np.ones(tw, dtype=np.float32)
        ramp = min(overlap, th // 4, tw // 4)
        if ramp > 1:
            r = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
            wy[:ramp] = r
            wy[-ramp:] = r[::-1]
            wx[:ramp] = r
            wx[-ramp:] = r[::-1]
        return wy[:, None] * wx[None, :]

    step = max(32, tile - overlap * 2)
    ys = list(range(0, max(1, hp - tile + 1), step))
    if not ys or ys[-1] + tile < hp:
        ys.append(max(0, hp - tile))
    xs = list(range(0, max(1, wp - tile + 1), step))
    if not xs or xs[-1] + tile < wp:
        xs.append(max(0, wp - tile))

    with torch.no_grad():
        for y0 in ys:
            y1 = min(hp, y0 + tile)
            for x0 in xs:
                x1 = min(wp, x0 + tile)
                patch = img_pad[y0:y1, x0:x1]
                # Ensure tile dims divisible by 4
                ph, pw = patch.shape[:2]
                ep_h = (4 - ph % 4) % 4
                ep_w = (4 - pw % 4) % 4
                if ep_h or ep_w:
                    patch = cv2.copyMakeBorder(patch, 0, ep_h, 0, ep_w, cv2.BORDER_REPLICATE)

                xt = torch.from_numpy(patch.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
                pr, pb, pt = model(xt)
                pr_np = (pr[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0)[: ph * 2, : pw * 2]
                pb_np = torch.sigmoid(pb[0, 0]).cpu().numpy()[: ph * 2, : pw * 2]
                pt_np = torch.sigmoid(pt[0, 0]).cpu().numpy()[: ph * 2, : pw * 2]

                win = make_win(ph * 2, pw * 2)
                sy0, sy1 = y0 * 2, y1 * 2
                sx0, sx1 = x0 * 2, x1 * 2
                acc_rgb[sy0:sy1, sx0:sx1] += pr_np * win[:, :, None]
                acc_bnd[sy0:sy1, sx0:sx1] += pb_np * win
                acc_thn[sy0:sy1, sx0:sx1] += pt_np * win
                acc_w[sy0:sy1, sx0:sx1] += win

    inv_w = 1.0 / np.maximum(acc_w[:h2, :w2], 1e-6)
    clean_rgb_2x = np.clip(np.round(acc_rgb[:h2, :w2] * inv_w[:, :, None]), 0, 255).astype(np.uint8)
    boundary_prob_2x = np.clip(acc_bnd[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)
    thin_stroke_2x = np.clip(acc_thn[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)

    return (
        np.ascontiguousarray(clean_rgb_2x, dtype=np.uint8),
        np.ascontiguousarray(orig_rgb_2x, dtype=np.uint8),
        np.ascontiguousarray(boundary_prob_2x, dtype=np.float32),
        np.ascontiguousarray(thin_stroke_2x, dtype=np.float32),
    )


def predict_2x_v2(
    rgb_1x: np.ndarray,
    model_path: str | Path | None = None,
    tile: int = 256,
    overlap: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run tiled 2x neural inference using SubpixelVectorNet V2 checkpoint."""
    ckpt = Path(model_path) if model_path else DEFAULT_CKPT_V2
    if not ckpt.exists():
        ckpt = DEFAULT_CKPT
    return predict_2x_v1(rgb_1x, model_path=ckpt, tile=tile, overlap=overlap)


def predict_2x_v3(
    rgb_1x: np.ndarray,
    model_path: str | Path | None = None,
    tile: int = 256,
    overlap: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run tiled 2x neural inference using SubpixelVectorNet V3 checkpoint (typography + plots + gradients)."""
    ckpt = Path(model_path) if model_path else DEFAULT_CKPT_V3
    if not ckpt.exists():
        ckpt = DEFAULT_CKPT_V2 if DEFAULT_CKPT_V2.exists() else DEFAULT_CKPT
    return predict_2x_v1(rgb_1x, model_path=ckpt, tile=tile, overlap=overlap)
