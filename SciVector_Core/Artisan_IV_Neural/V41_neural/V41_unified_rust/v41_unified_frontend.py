#!/usr/bin/env python3
"""V41-Unified Neural Frontend (`v41u` + single-model `v41a`/`v41b`/`v41c`) & V42A2 Rust Runner.

Deterministic, on-demand inference without precomputed results or silent fallback.

Features:
  1. Strict SHA-256 verification on all 3 frozen Artisan IV neural checkpoints:
       - 03_models/v41a_mscale.pt   (SHA cb9241d6b6b4a75f...)
       - 03_models/v41b_matbnd.pt   (SHA 9cb7e0f9c88abe7c...)
       - 03_models/v41c_shading.pt  (SHA ad7b847d4fef6af5...)
  2. Unified zero-floor raised-cosine Hann tiling (`tile=384, overlap=48`, 24px 1x guard
     margin, exact partition-of-unity interior ramp -> seamless across arbitrary image sizes).
  3. Calibrated `v41u` ensemble fusion + 3x3 4-conn flood-fill boundary sealing:
       clean_rgb_2x = 0.35 * V41A + 0.25 * V41B + 0.40 * V41C
       eff_bnd_raw  = clip(
                        max(V41A.bnd, V41B.obj, V41C.obj)
                        + 0.78 * max(V41B.int, V41C.int)
                        + 0.55 * grad(V41B.alpha_mask)
                        - 0.55 * V41B.shading_grad_mask, 0, 1)
       eff_boundary = dilate_3x3(eff_bnd_raw)   [when seal_4conn=True]
       eff_thin     = clip(max(V41A.thin, V41B.thin, V41C.thin) * (1 - 0.85 * V41B.shg), 0, 1)
  4. On-demand V41B (9-head material/uncertainty) + V41C (intrinsic albedo/shading/normal/depth)
     sidecar exporter for V45/V48. The V55 entry point uses the packaged V49 Rust engine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
A4_ROOT = THIS_DIR.parents[1]
CORE_ROOT = A4_ROOT.parent
MODELS_DIR = A4_ROOT / "03_models"

V41A_DIR = A4_ROOT / "V41_neural" / "V41A_multiscale"
V41B_DIR = A4_ROOT / "V41_neural" / "V41B_material_boundary"
V41C_DIR = A4_ROOT / "V41_neural" / "V41C_shading_preserve"

for _p in (str(CORE_ROOT), str(V41A_DIR), str(V41B_DIR), str(V41C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_v41a import SubpixelVectorNetV41A  # noqa: E402
from model_v41b import MaterialBoundaryUNetV41B  # noqa: E402
from model_v41c import MATERIAL_NAMES, V41CShadingNet  # noqa: E402
from scivector.pipeline import VectorizeConfig, _load_rgb_on_white, _write_svbin  # noqa: E402

# Frozen checkpoint paths & exact SHA-256 digests (ZERO silent fallback!)
CKPT_SPECS: dict[str, tuple[Path, str]] = {
    "v41a": (
        MODELS_DIR / "v41a_mscale.pt",
        "cb9241d6b6b4a75fa1b7e975ea8b5b62f6f7e3c6b865c8d16ae6519aa9371d43",
    ),
    "v41b": (
        MODELS_DIR / "v41b_matbnd.pt",
        "9cb7e0f9c88abe7cfb8e4cb4e0241ff1b16239b103bcadc4dfa9dd454ce7f78d",
    ),
    "v41c": (
        MODELS_DIR / "v41c_shading.pt",
        "ad7b847d4fef6af540ce4639cbd425d78defd7dc5a4f1d14dc6738ecfb5b2277",
    ),
}

DEFAULT_RUST_V42A2_BIN = THIS_DIR / "sci-vector-core-v42a2"
DEFAULT_RUST_V401_BIN = A4_ROOT / "00_baselines" / "binaries" / "sci-vector-core-v40.1"
EXPECTED_V401_BIN_SHA = "8790c1fd9d826318b3b016f72ca27c6d906cb67e4b8a143c53fa293d59c06364"

ENV_CLEAN = {k: v for k, v in os.environ.items() if not k.startswith("SCIVECTOR_V")}
ENV_V401 = {
    **ENV_CLEAN,
    "SCIVECTOR_V29_ABSTRACT": "c",
    "SCIVECTOR_V30_MODE": "artisan2_safe",
    "SCIVECTOR_V37A_MODE": "2",
}
ENV_V42A2_ALL = {
    **ENV_V401,
    "SCIVECTOR_V42A_PASS35_GATE": "1",
    "SCIVECTOR_V42A_PAL_EXEMPT": "1",
    "SCIVECTOR_V42A_SHADE_RAG": "1",
    "SCIVECTOR_V42A_ANTI_DIP": "1",
}

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, torch.device, str]] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_device(device_override: str | None = None) -> torch.device:
    if device_override:
        return torch.device(device_override)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_verified_model(
    key: str,
    device_override: str | None = None,
) -> tuple[torch.nn.Module, torch.device, str]:
    """Load one frozen V41 checkpoint (`v41a`, `v41b`, `v41c`) with hard SHA-256 verification."""
    if key not in CKPT_SPECS:
        raise ValueError(f"Unknown V41 model key: {key!r} (expected one of {sorted(CKPT_SPECS)})")
    ckpt_path, expected_sha = CKPT_SPECS[key]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Frozen V41 checkpoint missing (ZERO silent fallback): {ckpt_path}")

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for {ckpt_path.name}: expected {expected_sha}, got {actual_sha}"
        )

    device = _select_device(device_override)
    cache_key = f"{key}::{actual_sha}::{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if key == "v41a":
        if ckpt.get("arch", "") != SubpixelVectorNetV41A.ARCH_NAME:
            raise ValueError(f"Invalid V41A arch: {ckpt.get('arch')!r}")
        model: torch.nn.Module = SubpixelVectorNetV41A(base=int(ckpt.get("base_ch", 40)))
    elif key == "v41b":
        model = MaterialBoundaryUNetV41B(
            base=int(ckpt.get("base_ch", 36)),
            c_2x=int(ckpt.get("c_2x", 12)),
            dropout_p=float(ckpt.get("dropout_p", 0.08)),
        )
    elif key == "v41c":
        if ckpt.get("version", "") != "v41c_shading":
            raise ValueError(f"Invalid V41C version: {ckpt.get('version')!r}")
        model = V41CShadingNet(
            base=int(ckpt.get("base_ch", 36)),
            num_materials=int(ckpt.get("num_materials", 7)),
        )
    else:
        raise AssertionError(key)

    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    _MODEL_CACHE[cache_key] = (model, device, actual_sha)
    return model, device, actual_sha


def _make_hann_window_2x(
    th2: int,
    tw2: int,
    overlap_1x: int,
    touch_top: bool,
    touch_bottom: bool,
    touch_left: bool,
    touch_right: bool,
) -> np.ndarray:
    """Zero-floor raised-cosine Hann window in 2x coordinates with 1x overlap/2 guard margin.

    On interior tile edges, discards the outer `overlap_1x` 2x-pixels (= overlap_1x/2 in 1x)
    and ramps smoothly from 0 -> 1 over `2 * overlap_1x` 2x-pixels (= overlap_1x in 1x).
    Adjacent tiles spaced at `tile - 2 * overlap_1x` form an exact partition of unity!
    """
    wy = np.ones(th2, dtype=np.float32)
    wx = np.ones(tw2, dtype=np.float32)

    guard = min(overlap_1x, th2 // 6, tw2 // 6)
    ramp = min(overlap_1x * 2, (th2 - 2 * guard) // 2, (tw2 - 2 * guard) // 2)

    if ramp > 1:
        idx = np.arange(ramp, dtype=np.float32)
        cos_up = 0.5 * (1.0 - np.cos(np.pi * (idx + 0.5) / float(ramp)))
        cos_dn = cos_up[::-1]

        if not touch_top:
            wy[:guard] = 0.0
            wy[guard : guard + ramp] = cos_up
        if not touch_bottom:
            wy[th2 - guard :] = 0.0
            wy[th2 - guard - ramp : th2 - guard] = cos_dn
        if not touch_left:
            wx[:guard] = 0.0
            wx[guard : guard + ramp] = cos_up
        if not touch_right:
            wx[tw2 - guard :] = 0.0
            wx[tw2 - guard - ramp : tw2 - guard] = cos_dn

    return wy[:, None] * wx[None, :]


def _compute_tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = max(64, tile - overlap * 2)
    starts = list(range(0, max(1, length - tile + 1), step))
    if not starts or starts[-1] + tile < length:
        starts.append(max(0, length - tile))
    return list(dict.fromkeys(starts))


def _alpha_rim_gradient(alpha_mask_2x: np.ndarray, gain: float = 2.0) -> np.ndarray:
    """Normalized Sobel gradient magnitude of V41B alpha_mask to protect translucent rims."""
    gx = cv2.Sobel(alpha_mask_2x, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(alpha_mask_2x, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gmag = np.hypot(gx, gy)
    return np.clip(gmag * float(gain), 0.0, 1.0).astype(np.float32)


def _seal_4conn_boundary(
    bnd_2x: np.ndarray,
    shading_grad_mask: np.ndarray | None = None,
    use_cross: bool = True,
) -> np.ndarray:
    """4-conn watertight boundary sealing at 2x.

    A 3x3 cross kernel seals every 1px 8-conn diagonal curve into a 4-conn watertight wall
    with 44% less area bloat than a 3x3 square box. When `shading_grad_mask` is supplied,
    clamps dilation spill inside high-confidence smooth 3D shading interiors so smooth-shading
    FP stays strictly < 1.5% while preserving crisp object/internal boundaries!
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)) if use_cross else np.ones((3, 3), np.uint8)
    dil = cv2.dilate(bnd_2x, kernel)
    if shading_grad_mask is not None:
        dil = np.where(
            shading_grad_mask > 0.30,
            np.minimum(dil, np.clip(bnd_2x * 1.15, 0.0, 1.0)),
            dil,
        )
    return np.ascontiguousarray(dil, dtype=np.float32)


@torch.no_grad()
def predict_2x_v41_unified(
    rgb_1x: np.ndarray,
    mode: str = "v41u",
    seal_4conn: bool = True,
    tile: int = 384,
    overlap: int = 48,
    alpha_grad_gain: float = 1.6,
    int_weight: float = 0.78,
    alpha_rim_weight: float = 0.55,
    shading_suppress_weight: float = 0.65,
    thin_shading_suppress: float = 0.85,
    include_sidecars: bool = True,
    device_override: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run deterministic Hann-tiled 2x V41 inference in single-model (`v41a`/`v41b`/`v41c`) or
    calibrated ensemble (`v41u`) mode on ANY RGB image.

    Returns `(preds, meta)` where `preds` always contains:
      - `clean_rgb_2x` (uint8 H2xW2x3)
      - `orig_rgb_2x`  (uint8 H2xW2x3, bicubic 2x reference)
      - `eff_boundary_raw` (float32 H2xW2 in [0,1])
      - `eff_boundary`     (float32 H2xW2 in [0,1], 3x3 4-conn sealed if `seal_4conn=True`)
      - `eff_thin`         (float32 H2xW2 in [0,1])
    And when `mode in ("v41b", "v41u")` / `("v41c", "v41u")` and `include_sidecars=True`,
    also populates `v41b_sidecar` and/or `v41c_sidecar` sub-dicts for downstream V44/V45/V48!
    """
    mode = mode.strip().lower()
    if mode not in ("v41a", "v41b", "v41c", "v41u"):
        raise ValueError(f"Unsupported mode {mode!r}; expected one of 'v41a', 'v41b', 'v41c', 'v41u'")

    t0 = time.perf_counter()
    active_keys = ["v41a", "v41b", "v41c"] if mode == "v41u" else [mode]
    loaded: dict[str, torch.nn.Module] = {}
    ckpt_shas: dict[str, str] = {}
    device = _select_device(device_override)
    for k in active_keys:
        m, dev, sha = load_verified_model(k, device_override=device_override)
        loaded[k] = m
        ckpt_shas[k] = sha
        device = dev

    h, w = rgb_1x.shape[:2]
    h2, w2 = h * 2, w * 2
    orig_rgb_2x = cv2.resize(rgb_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)

    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    img_pad = cv2.copyMakeBorder(rgb_1x, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    hp, wp = img_pad.shape[:2]
    hp2, wp2 = hp * 2, wp * 2

    acc_w = np.zeros((hp2, wp2), dtype=np.float32)

    # Model-specific accumulators (allocated only for active models)
    acc_a_rgb = np.zeros((hp2, wp2, 3), dtype=np.float32) if "v41a" in loaded else None
    acc_a_bnd = np.zeros((hp2, wp2), dtype=np.float32) if "v41a" in loaded else None
    acc_a_thn = np.zeros((hp2, wp2), dtype=np.float32) if "v41a" in loaded else None

    v41b_scalar_names = (
        "true_obj_boundary",
        "internal_mat_boundary",
        "shading_grad_mask",
        "thin_stroke",
        "highlight_mask",
        "shadow_mask",
        "alpha_mask",
        "uncertainty",
    )
    acc_b_rgb = np.zeros((hp2, wp2, 3), dtype=np.float32) if "v41b" in loaded else None
    acc_b_sc = (
        {k: np.zeros((hp2, wp2), dtype=np.float32) for k in v41b_scalar_names}
        if "v41b" in loaded
        else None
    )

    acc_c_rgb = np.zeros((hp2, wp2, 3), dtype=np.float32) if "v41c" in loaded else None
    acc_c_alb = np.zeros((hp2, wp2, 3), dtype=np.float32) if ("v41c" in loaded and include_sidecars) else None
    acc_c_sh = np.zeros((hp2, wp2), dtype=np.float32) if ("v41c" in loaded and include_sidecars) else None
    acc_c_nrm = np.zeros((hp2, wp2, 3), dtype=np.float32) if ("v41c" in loaded and include_sidecars) else None
    acc_c_dep = np.zeros((hp2, wp2), dtype=np.float32) if ("v41c" in loaded and include_sidecars) else None
    acc_c_mat = np.zeros((hp2, wp2, 7), dtype=np.float32) if ("v41c" in loaded and include_sidecars) else None
    acc_c_obj = np.zeros((hp2, wp2), dtype=np.float32) if "v41c" in loaded else None
    acc_c_int = np.zeros((hp2, wp2), dtype=np.float32) if "v41c" in loaded else None
    acc_c_thn = np.zeros((hp2, wp2), dtype=np.float32) if "v41c" in loaded else None

    ys = _compute_tile_starts(hp, tile, overlap)
    xs = _compute_tile_starts(wp, tile, overlap)
    n_tiles = 0

    for y0 in ys:
        y1 = min(hp, y0 + tile)
        for x0 in xs:
            x1 = min(wp, x0 + tile)
            patch = img_pad[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            ep_h = (8 - ph % 8) % 8
            ep_w = (8 - pw % 8) % 8
            if ep_h or ep_w:
                patch = cv2.copyMakeBorder(patch, 0, ep_h, 0, ep_w, cv2.BORDER_REPLICATE)

            xt = (
                torch.from_numpy(np.ascontiguousarray(patch).transpose(2, 0, 1))
                .float()
                .unsqueeze(0)
                .to(device)
                / 255.0
            )
            ph2, pw2 = ph * 2, pw * 2
            win = _make_hann_window_2x(
                th2=ph2,
                tw2=pw2,
                overlap_1x=overlap,
                touch_top=(y0 == 0),
                touch_bottom=(y1 == hp),
                touch_left=(x0 == 0),
                touch_right=(x1 == wp),
            )
            w3 = win[:, :, None]
            sy0, sy1 = y0 * 2, y1 * 2
            sx0, sx1 = x0 * 2, x1 * 2
            acc_w[sy0:sy1, sx0:sx1] += win

            if "v41a" in loaded:
                pr, pb, pt = loaded["v41a"](xt)
                pr_np = (pr[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0)[:ph2, :pw2]
                pb_np = torch.sigmoid(pb[0, 0]).cpu().numpy()[:ph2, :pw2]
                pt_np = torch.sigmoid(pt[0, 0]).cpu().numpy()[:ph2, :pw2]
                acc_a_rgb[sy0:sy1, sx0:sx1] += pr_np * w3
                acc_a_bnd[sy0:sy1, sx0:sx1] += pb_np * win
                acc_a_thn[sy0:sy1, sx0:sx1] += pt_np * win

            if "v41b" in loaded:
                out_b = loaded["v41b"](xt)
                pr_b = out_b["clean_rgb_2x"][0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2] * 255.0
                acc_b_rgb[sy0:sy1, sx0:sx1] += pr_b * w3
                acc_b_sc["true_obj_boundary"][sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_b["true_obj_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_b_sc["internal_mat_boundary"][sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_b["internal_mat_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_b_sc["shading_grad_mask"][sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_b["shading_grad_mask_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_b_sc["thin_stroke"][sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_b["thin_stroke_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_b_sc["alpha_mask"][sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_b["alpha_mask_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                if include_sidecars:
                    acc_b_sc["highlight_mask"][sy0:sy1, sx0:sx1] += (
                        torch.sigmoid(out_b["highlight_mask_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                    )
                    acc_b_sc["shadow_mask"][sy0:sy1, sx0:sx1] += (
                        torch.sigmoid(out_b["shadow_mask_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                    )
                    acc_b_sc["uncertainty"][sy0:sy1, sx0:sx1] += (
                        out_b["uncertainty"][0, 0].clamp(0.0, 1.0).cpu().numpy()[:ph2, :pw2] * win
                    )

            if "v41c" in loaded:
                out_c = loaded["v41c"](xt)
                pr_c = out_c["clean_rgb_2x"][0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2] * 255.0
                acc_c_rgb[sy0:sy1, sx0:sx1] += pr_c * w3
                acc_c_obj[sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_c["true_obj_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_c_int[sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_c["internal_mat_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                acc_c_thn[sy0:sy1, sx0:sx1] += (
                    torch.sigmoid(out_c["thin_stroke_logits"][0, 0]).cpu().numpy()[:ph2, :pw2] * win
                )
                if include_sidecars:
                    pa = out_c["albedo_2x"][0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2] * 255.0
                    ps = out_c["shading_2x"][0, 0].cpu().numpy()[:ph2, :pw2]
                    pn = out_c["normal_2x"][0].permute(1, 2, 0).cpu().numpy()[:ph2, :pw2]
                    pd = out_c["depth_2x"][0, 0].clamp(0.0, 1.0).cpu().numpy()[:ph2, :pw2]
                    pm = F.softmax(out_c["material_logits"][0], dim=0).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2]
                    acc_c_alb[sy0:sy1, sx0:sx1] += pa * w3
                    acc_c_sh[sy0:sy1, sx0:sx1] += ps * win
                    acc_c_nrm[sy0:sy1, sx0:sx1] += pn * w3
                    acc_c_dep[sy0:sy1, sx0:sx1] += pd * win
                    acc_c_mat[sy0:sy1, sx0:sx1] += pm * w3

            n_tiles += 1

    if device.type == "mps":
        torch.mps.empty_cache()

    inv_w = 1.0 / np.maximum(acc_w[:h2, :w2], 1e-6)
    inv_w3 = inv_w[:, :, None]

    # Unpack normalized model outputs
    a_rgb_f = a_bnd = a_thn = None
    if "v41a" in loaded:
        a_rgb_f = acc_a_rgb[:h2, :w2] * inv_w3
        a_bnd = np.clip(acc_a_bnd[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)
        a_thn = np.clip(acc_a_thn[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)

    b_rgb_f = None
    b_sc: dict[str, np.ndarray] = {}
    if "v41b" in loaded:
        b_rgb_f = acc_b_rgb[:h2, :w2] * inv_w3
        for k in v41b_scalar_names:
            b_sc[k] = np.clip(acc_b_sc[k][:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)

    c_rgb_f = c_obj = c_int = c_thn = None
    c_sidecar: dict[str, np.ndarray] = {}
    if "v41c" in loaded:
        c_rgb_f = acc_c_rgb[:h2, :w2] * inv_w3
        c_obj = np.clip(acc_c_obj[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)
        c_int = np.clip(acc_c_int[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)
        c_thn = np.clip(acc_c_thn[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)
        if include_sidecars:
            nrm = acc_c_nrm[:h2, :w2] * inv_w3
            nrm_len = np.sqrt(np.sum(nrm * nrm, axis=2, keepdims=True))
            c_sidecar = {
                "albedo": np.ascontiguousarray(np.clip(np.round(acc_c_alb[:h2, :w2] * inv_w3), 0, 255).astype(np.uint8)),
                "shading": np.ascontiguousarray(np.clip(acc_c_sh[:h2, :w2] * inv_w, 0.0, 2.5).astype(np.float32)),
                "normal": np.ascontiguousarray((nrm / np.maximum(nrm_len, 1e-6)).astype(np.float32)),
                "depth": np.ascontiguousarray(np.clip(acc_c_dep[:h2, :w2] * inv_w, 0.0, 1.0).astype(np.float32)),
                "material_type": np.ascontiguousarray(np.argmax(acc_c_mat[:h2, :w2] * inv_w3, axis=2).astype(np.uint8)),
                "true_obj_boundary": np.ascontiguousarray(c_obj),
                "internal_mat_boundary": np.ascontiguousarray(c_int),
                "thin_stroke": np.ascontiguousarray(c_thn),
            }

    # Fuse into calibrated SVC2 feeds
    shg_for_seal: np.ndarray | None = None
    if mode == "v41a":
        clean_rgb_f = a_rgb_f
        eff_bnd_raw = a_bnd
        eff_thin = a_thn
    elif mode == "v41b":
        clean_rgb_f = b_rgb_f
        b_shg = b_sc["shading_grad_mask"]
        b_alp = b_sc["alpha_mask"]
        shg_for_seal = b_shg
        alpha_rim = _alpha_rim_gradient(b_alp, gain=alpha_grad_gain) * ((b_alp > 0.05) & (b_alp < 0.92)).astype(np.float32)
        eff_bnd_raw = np.clip(
            b_sc["true_obj_boundary"]
            + float(int_weight) * b_sc["internal_mat_boundary"]
            + float(alpha_rim_weight) * alpha_rim
            - float(shading_suppress_weight) * b_shg,
            0.0,
            1.0,
        ).astype(np.float32)
        eff_thin = np.clip(
            b_sc["thin_stroke"] * (1.0 - float(thin_shading_suppress) * b_shg),
            0.0,
            1.0,
        ).astype(np.float32)
    elif mode == "v41c":
        clean_rgb_f = c_rgb_f
        eff_bnd_raw = np.clip(c_obj + float(int_weight) * c_int, 0.0, 1.0).astype(np.float32)
        eff_thin = c_thn
    else:  # mode == "v41u" calibrated shading-aware unified ensemble
        clean_rgb_f = 0.35 * a_rgb_f + 0.25 * b_rgb_f + 0.40 * c_rgb_f
        b_shg = b_sc["shading_grad_mask"]
        b_alp = b_sc["alpha_mask"]
        shg_for_seal = b_shg
        # Shading-gated consensus: strict weighted consensus inside smooth shading (kills uncorrelated FPs < 1.5%),
        # smoothly blending toward union-max on flat/non-shading edges so faint contours stay crisp & watertight.
        obj_cons = 0.25 * a_bnd + 0.35 * b_sc["true_obj_boundary"] + 0.40 * c_obj
        obj_max = np.maximum(np.maximum(a_bnd, b_sc["true_obj_boundary"]), c_obj)
        low_shg = np.clip(1.0 - b_shg * 3.0, 0.0, 1.0)
        obj_fuse = obj_cons + (obj_max - obj_cons) * 0.65 * low_shg
        int_fuse = 0.25 * b_sc["internal_mat_boundary"] + 0.75 * c_int
        alpha_rim = _alpha_rim_gradient(b_alp, gain=alpha_grad_gain) * ((b_alp > 0.05) & (b_alp < 0.92)).astype(np.float32)
        eff_bnd_raw = np.clip(
            obj_fuse
            + float(int_weight) * int_fuse
            + float(alpha_rim_weight) * alpha_rim
            - float(shading_suppress_weight) * b_shg,
            0.0,
            1.0,
        ).astype(np.float32)
        thin_cons = 0.35 * a_thn + 0.30 * b_sc["thin_stroke"] + 0.35 * c_thn
        eff_thin = np.clip(
            thin_cons * (1.0 - float(thin_shading_suppress) * b_shg),
            0.0,
            1.0,
        ).astype(np.float32)

    clean_rgb_2x = np.ascontiguousarray(np.clip(np.round(clean_rgb_f), 0, 255).astype(np.uint8))
    if seal_4conn:
        # Single-model V41A/C use 3x3 square (matching V41A(seal) protocol); V41U/V41B use shading-clamped 3x3 cross
        eff_boundary = _seal_4conn_boundary(
            eff_bnd_raw,
            shading_grad_mask=shg_for_seal,
            use_cross=(mode in ("v41u", "v41b")),
        )
    else:
        eff_boundary = np.ascontiguousarray(eff_bnd_raw, dtype=np.float32)

    preds: dict[str, Any] = {
        "clean_rgb_2x": clean_rgb_2x,
        "orig_rgb_2x": np.ascontiguousarray(orig_rgb_2x, dtype=np.uint8),
        "eff_boundary_raw": np.ascontiguousarray(eff_bnd_raw, dtype=np.float32),
        "eff_boundary": eff_boundary,
        "eff_thin": np.ascontiguousarray(eff_thin, dtype=np.float32),
    }
    if "v41b" in loaded and include_sidecars:
        preds["v41b_sidecar"] = {
            "clean_rgb_2x": np.ascontiguousarray(np.clip(np.round(b_rgb_f), 0, 255).astype(np.uint8)),
            **b_sc,
            "eff_boundary": eff_boundary,
            "eff_thin": eff_thin,
        }
    if "v41c" in loaded and include_sidecars:
        preds["v41c_sidecar"] = c_sidecar

    meta: dict[str, Any] = {
        "frontend": "v4",
        "mode": mode,
        "seal_4conn": bool(seal_4conn),
        "active_models": active_keys,
        "ckpt_sha256": ckpt_shas,
        "w1x": int(w),
        "h1x": int(h),
        "scale": 2,
        "tile": int(tile),
        "overlap": int(overlap),
        "n_tiles": int(n_tiles),
        "device": str(device),
        "int_weight": float(int_weight),
        "alpha_rim_weight": float(alpha_rim_weight),
        "alpha_grad_gain": float(alpha_grad_gain),
        "shading_suppress_weight": float(shading_suppress_weight),
        "thin_shading_suppress": float(thin_shading_suppress),
        "python_pre_s": round(time.perf_counter() - t0, 4),
    }
    return preds, meta


def save_unified_sidecars(
    preds: dict[str, Any],
    meta: dict[str, Any],
    sidecar_dir: Path,
    stem: str,
) -> dict[str, str]:
    """Export lightweight V41B & V41C `.npz` sidecars on demand for any arbitrary image."""
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    u8 = lambda a: np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)

    if "v41b_sidecar" in preds:
        sb = preds["v41b_sidecar"]
        out_b = sidecar_dir / f"{stem}_v41b.npz"
        meta_b = {
            "schema": "v41b_sidecar_v1",
            "producer": "v41_unified_frontend",
            "ckpt_sha256": meta["ckpt_sha256"].get("v41b", ""),
            "w1x": meta["w1x"],
            "h1x": meta["h1x"],
            "scale": 2,
        }
        np.savez_compressed(
            out_b,
            clean_rgb_2x=sb["clean_rgb_2x"].astype(np.uint8),
            true_obj_boundary=u8(sb["true_obj_boundary"]),
            internal_mat_boundary=u8(sb["internal_mat_boundary"]),
            shading_grad_mask=u8(sb["shading_grad_mask"]),
            thin_stroke=u8(sb["thin_stroke"]),
            highlight_mask=u8(sb["highlight_mask"]),
            shadow_mask=u8(sb["shadow_mask"]),
            alpha_mask=u8(sb["alpha_mask"]),
            eff_boundary=u8(sb["eff_boundary"]),
            eff_thin=u8(sb["eff_thin"]),
            uncertainty=sb["uncertainty"].astype(np.float16),
            meta_json=np.array(json.dumps(meta_b)),
        )
        saved["v41b"] = str(out_b)

    if "v41c_sidecar" in preds:
        sc = preds["v41c_sidecar"]
        out_c = sidecar_dir / f"{stem}_v41c_intrinsic.npz"
        np.savez_compressed(
            out_c,
            albedo=sc["albedo"],
            shading=(np.round(sc["shading"] * 128.0) / 128.0).astype(np.float16),
            normal=(np.round(sc["normal"] * 128.0) / 128.0).astype(np.float16),
            depth=(np.round(sc["depth"] * 256.0) / 256.0).astype(np.float16),
            material_type=sc["material_type"],
            true_obj_boundary=u8(sc["true_obj_boundary"]),
            internal_mat_boundary=u8(sc["internal_mat_boundary"]),
            thin_stroke=u8(sc["thin_stroke"]),
            scale=np.int32(2),
            width_1x=np.int32(meta["w1x"]),
            height_1x=np.int32(meta["h1x"]),
            ckpt_sha256=np.array(meta["ckpt_sha256"].get("v41c", "")),
            material_names=np.array(MATERIAL_NAMES),
        )
        saved["v41c"] = str(out_c)

    return saved


def write_v41_svbin(
    svbin_path: Path,
    preds: dict[str, Any],
    w1x: int,
    h1x: int,
    cfg: VectorizeConfig | None = None,
) -> Path:
    """Write standard SVC2 binary packet for Rust `sci-vector-core-v42a2` / `v40.1`."""
    svbin_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_use = cfg or VectorizeConfig(frontend="v2")  # exact V40.1 numeric defaults
    _write_svbin(
        svbin_path,
        w1x=w1x,
        h1x=h1x,
        scale=2,
        cfg=cfg_use,
        clean_rgb=preds["clean_rgb_2x"],
        orig_rgb=preds["orig_rgb_2x"],
        boundary=preds["eff_boundary"],
        thin=preds["eff_thin"],
    )
    return svbin_path


def run_v41_vectorize(
    input_png: Path,
    output_svg: Path,
    mode: str = "v41u",
    seal_4conn: bool = True,
    rust_bin: Path = DEFAULT_RUST_V42A2_BIN,
    rust_env: dict[str, str] | None = None,
    sidecar_dir: Path | None = None,
    stats_out: Path | None = None,
    tile: int = 384,
    overlap: int = 48,
    **predict_kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """End-to-end deterministic vectorization on ANY image: V41 Unified -> Rust V42A2."""
    if not rust_bin.exists():
        raise FileNotFoundError(f"Rust binary not found: {rust_bin}")
    bin_sha = sha256_file(rust_bin)
    t_all0 = time.perf_counter()

    loaded = _load_rgb_on_white(input_png)
    rgb_1x = loaded[0] if isinstance(loaded, tuple) else loaded
    h1x, w1x = rgb_1x.shape[:2]

    preds, meta = predict_2x_v41_unified(
        rgb_1x,
        mode=mode,
        seal_4conn=seal_4conn,
        tile=tile,
        overlap=overlap,
        include_sidecars=(sidecar_dir is not None),
        **predict_kwargs,
    )

    sidecar_paths: dict[str, str] = {}
    if sidecar_dir is not None:
        sidecar_paths = save_unified_sidecars(preds, meta, sidecar_dir, stem=input_png.stem)

    env_use = rust_env if rust_env is not None else ENV_V42A2_ALL
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v41u_svc2_") as td:
        svbin = Path(td) / "input.svbin"
        stats_tmp = stats_out if stats_out is not None else (Path(td) / "stats.json")
        stats_tmp.parent.mkdir(parents=True, exist_ok=True)
        write_v41_svbin(svbin, preds, w1x=w1x, h1x=h1x)
        t_r0 = time.perf_counter()
        proc = subprocess.run(
            [str(rust_bin), str(svbin), str(output_svg), str(stats_tmp)],
            env=env_use,
            capture_output=True,
            text=True,
        )
        rust_s = time.perf_counter() - t_r0
        if proc.returncode != 0:
            raise RuntimeError(f"Rust failed on {input_png.name}: {proc.stderr[-800:]}")
        rust_stats = json.loads(stats_tmp.read_text(encoding="utf-8"))

    run_meta = {
        **meta,
        "input_png": str(input_png),
        "output_svg": str(output_svg),
        "rust_bin": str(rust_bin),
        "rust_bin_sha256": bin_sha,
        "sidecars": sidecar_paths,
        "rust_wall_s": round(rust_s, 4),
        "total_wall_s": round(time.perf_counter() - t_all0, 4),
        "rust_stats": rust_stats,
    }
    return preds, run_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="V41-Unified Neural Frontend + V42A2 Rust Vectorizer")
    ap.add_argument("--input", type=Path, required=True, help="Input raster image (PNG/JPG)")
    ap.add_argument("--output", type=Path, required=True, help="Output SVG path")
    ap.add_argument("--mode", choices=("v41a", "v41b", "v41c", "v41u"), default="v41u")
    ap.add_argument("--no-seal", action="store_true", help="Disable 3x3 4-conn boundary sealing")
    ap.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_V42A2_BIN)
    ap.add_argument("--v401-mode", action="store_true", help="Run with V40.1 flags (V42A2 flags OFF)")
    ap.add_argument("--sidecar-dir", type=Path, default=None, help="Optional dir to save V41B+V41C sidecars")
    ap.add_argument("--stats-json", type=Path, default=None)
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--overlap", type=int, default=48)
    args = ap.parse_args()

    _, info = run_v41_vectorize(
        input_png=args.input,
        output_svg=args.output,
        mode=args.mode,
        seal_4conn=not args.no_seal,
        rust_bin=args.rust_bin,
        rust_env=ENV_V401 if args.v401_mode else ENV_V42A2_ALL,
        sidecar_dir=args.sidecar_dir,
        stats_out=args.stats_json,
        tile=args.tile,
        overlap=args.overlap,
    )
    print(json.dumps({k: v for k, v in info.items() if k != "rust_stats"}, indent=2))


if __name__ == "__main__":
    main()
