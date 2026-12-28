#!/usr/bin/env python3
"""V52 Generalization Unified Frontend Inference API (V53-Callable).

Exposes clean, zero-glue inference returning:
  1. `frontend_maps`: canonical 13-key `shared_interface.py` (`INTERFACE_SPEC.md`) dict:
       - `clean_rgb_2x`  : (2H, 2W, 3) uint8
       - `obj_bnd`       : (H, W) float32 [0, 1]
       - `int_bnd`       : (H, W) float32 [0, 1]
       - `shading_grad`  : (H, W) float32 [0, 1]
       - `thin_stroke`   : (H, W) float32 [0, 1]
       - `highlight`     : (H, W) float32 [0, 1]
       - `shadow`        : (H, W) float32 [0, 1]
       - `alpha`         : (H, W) float32 [0, 1]
       - `uncertainty`   : (H, W) float32 [0, 1]  (calibrated)
       - `albedo`        : (H, W, 3) float32 [0, 255] (exact V45/V50 convention!)
       - `shading`       : (H, W) float32 [0, 2.5]
       - `normal`        : (H, W, 3) float32 unit L2
       - `material_type` : (H, W) uint8 in 0..6
     Plus optional V52 extensions (`depth`, `spec_residual`, `faint_rim`, `micro_pore`,
     `contact_valley`, `eff_boundary_2x`).
  2. `preds_rust`: exact 2x SVC2 dict (`clean_rgb_2x`, `orig_rgb_2x`, `eff_boundary`, `eff_thin`)
     ready for `sci-vector-core-v42a2` OR `sci-vector-core-v49`.

Supports:
  - `mode="v52_net"`:    Standalone single-model `v52_general_frontend.pt` (~9 MB, ZERO V2 fallback!)
  - `mode="v52_hybrid"`: `v52_general_frontend.pt` + read-only `micro_net_v5_best.pt` shading-locked gate
                         (ZERO V2 fallback — only recommended for V53 if empirically better than `v52_net`!)
"""
from __future__ import annotations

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
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
LAB_ROOT = CORE_ROOT.parent / "SciVector_Labs" / "Neural_Redraw_Lab"

for _p in (
    str(THIS_DIR),
    str(A5_ROOT / "01_interface"),
    str(CORE_ROOT / "Artisan_IV_Neural" / "V41_neural" / "V41_unified_rust"),
    str(LAB_ROOT),
    str(LAB_ROOT / "03_shading"),
    str(LAB_ROOT / "04_microstructure"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_interface as si  # noqa: E402
import v41_unified_frontend as v41u  # noqa: E402
from model_v52_frontend import V52GeneralFrontendNet, build_v52_model  # noqa: E402

DEFAULT_V52_CKPT = A5_ROOT / "models" / "v52_general_frontend.pt"
SHADING_V5_CKPT = LAB_ROOT / "03_shading" / "checkpoints" / "shading_v5_best.pt"
MICRO_NET_V5_CKPT = LAB_ROOT / "04_microstructure" / "checkpoints" / "micro_net_v5_best.pt"
RUST_V42A2_BIN = CORE_ROOT / "Artisan_IV_Neural" / "V41_neural" / "V41_unified_rust" / "sci-vector-core-v42a2"
RUST_V49_BIN = Path(__file__).resolve().parents[3] / "rust/target/release/sci-vector-core"

ENV_V49_ALL: dict[str, str] = {
    **v41u.ENV_V42A2_ALL,
    "SCIVECTOR_V49_FOCAL_CLAMP": "on",
    "SCIVECTOR_V49_PASS35_CLEFT": "on",
    "SCIVECTOR_V49_CROSSING_STROKE": "on",
    "SCIVECTOR_V49_ALL": "on",
}

_V52_CACHE: dict[str, tuple[V52GeneralFrontendNet, torch.device, str, dict[str, Any]]] = {}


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


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _alpha_rim_gradient(alpha_2x: np.ndarray, gain: float = 2.0) -> np.ndarray:
    gx = cv2.Sobel(alpha_2x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(alpha_2x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gmag = np.hypot(gx, gy)
    trans = ((alpha_2x > 0.08) & (alpha_2x < 0.82)).astype(np.float32)
    trans_dil = cv2.dilate(trans, np.ones((3, 3), np.uint8))
    return np.clip(gmag * float(gain) * trans_dil, 0.0, 1.0).astype(np.float32)


def _down1x_scalar(arr_2x: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = np.asarray(arr_2x, dtype=np.float32)
    if a.shape == (h1 * 2, w1 * 2):
        return np.ascontiguousarray(a.reshape(h1, 2, w1, 2).mean(axis=(1, 3)), dtype=np.float32)
    return np.ascontiguousarray(cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA), dtype=np.float32)


def _down1x_rgb(arr_2x: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = np.asarray(arr_2x, dtype=np.float32)
    if a.shape == (h1 * 2, w1 * 2, 3):
        return np.ascontiguousarray(a.reshape(h1, 2, w1, 2, 3).mean(axis=(1, 3)), dtype=np.float32)
    return np.ascontiguousarray(cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA), dtype=np.float32)


def _down1x_normal(arr_2x: np.ndarray, h1: int, w1: int) -> np.ndarray:
    n = _down1x_rgb(arr_2x, h1, w1)
    nlen = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(nlen > 1e-4, n / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return np.ascontiguousarray(n, dtype=np.float32)


def _down1x_label(arr_2x: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = np.asarray(arr_2x, dtype=np.uint8)
    return np.ascontiguousarray(cv2.resize(a, (w1, h1), interpolation=cv2.INTER_NEAREST), dtype=np.uint8)


def _hann_tile_infer_v52(
    rgb_1x: np.ndarray,
    tile_fn: Any,
    tile: int = 384,
    overlap: int = 48,
    device: torch.device = torch.device("cpu"),
    pad_multiple: int = 8,
) -> dict[str, np.ndarray]:
    """Zero-floor partition-of-unity Hann-windowed 2x tiled inference (seamless across arbitrary HxW)."""
    h1, w1 = int(rgb_1x.shape[0]), int(rgb_1x.shape[1])
    h2, w2 = h1 * 2, w1 * 2
    ys = v41u._compute_tile_starts(h1, tile, overlap)
    xs = v41u._compute_tile_starts(w1, tile, overlap)

    acc: dict[str, np.ndarray] = {}
    w_acc = np.zeros((h2, w2), dtype=np.float32)
    rgb_f = rgb_1x.astype(np.float32) / 255.0

    for y0 in ys:
        y1 = min(h1, y0 + tile)
        th1 = y1 - y0
        for x0 in xs:
            x1 = min(w1, x0 + tile)
            tw1 = x1 - x0
            patch = rgb_f[y0:y1, x0:x1]
            pad_h = (pad_multiple - (th1 % pad_multiple)) % pad_multiple
            pad_w = (pad_multiple - (tw1 % pad_multiple)) % pad_multiple
            if pad_h > 0 or pad_w > 0:
                patch_p = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            else:
                patch_p = patch

            xt = torch.from_numpy(np.ascontiguousarray(patch_p.transpose(2, 0, 1)))[None].to(device)
            preds_t = tile_fn(xt, th1 * 2, tw1 * 2)

            win = v41u._make_hann_window_2x(
                th2=th1 * 2,
                tw2=tw1 * 2,
                overlap_1x=overlap,
                touch_top=(y0 == 0),
                touch_bottom=(y1 == h1),
                touch_left=(x0 == 0),
                touch_right=(x1 == w1),
            )
            yy0, yy1 = y0 * 2, y1 * 2
            xx0, xx1 = x0 * 2, x1 * 2
            w_acc[yy0:yy1, xx0:xx1] += win

            for k, arr in preds_t.items():
                if k not in acc:
                    shape = (h2, w2) + arr.shape[2:]
                    acc[k] = np.zeros(shape, dtype=np.float32)
                if arr.ndim == 2:
                    acc[k][yy0:yy1, xx0:xx1] += arr * win
                else:
                    acc[k][yy0:yy1, xx0:xx1] += arr * win[:, :, None]

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    out: dict[str, np.ndarray] = {}
    for k, arr in acc.items():
        if arr.ndim == 2:
            out[k] = (arr * inv_w).astype(np.float32)
        else:
            out[k] = (arr * inv_w[:, :, None]).astype(np.float32)
    return out


def load_v52_model(
    ckpt_path: Path | str | None = None,
    expected_sha256: str | None = None,
    device_override: str | None = None,
) -> tuple[V52GeneralFrontendNet, torch.device, str, dict[str, Any]]:
    """Load lean trained `v52_general_frontend.pt` checkpoint (strict=True, SHA-256 verified)."""
    cp = Path(ckpt_path) if ckpt_path is not None else DEFAULT_V52_CKPT
    if not cp.exists():
        raise FileNotFoundError(f"V52 checkpoint not found: {cp}")
    sha = sha256_file(cp)
    if expected_sha256 is not None and sha != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {cp}: got {sha}, expected {expected_sha256}")
    dev = _select_device(device_override)
    key = f"{cp.resolve()}::{dev}::{sha}"
    if key in _V52_CACHE:
        return _V52_CACHE[key]

    ckpt = torch.load(cp, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = build_v52_model(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(dev).eval()
    meta = {
        "ckpt_path": str(cp),
        "ckpt_sha256": sha,
        "arch": ckpt.get("arch", model.ARCH_NAME),
        "best_epoch": ckpt.get("best_epoch"),
        "config": cfg,
        "device": str(dev),
    }
    _V52_CACHE[key] = (model, dev, sha, meta)
    return model, dev, sha, meta


def compose_v52_rust_preds(
    rgb_1x: np.ndarray,
    maps_2x: dict[str, np.ndarray],
    seal_4conn: bool = True,
    int_weight: float = 0.80,
    shading_suppress: float = 0.50,
    thin_shading_suppress: float = 0.85,
) -> dict[str, np.ndarray]:
    """Compose standalone V52_net 2x predictions into SVC2 Rust tensors (ZERO V2 fallback!)."""
    h1, w1 = int(rgb_1x.shape[0]), int(rgb_1x.shape[1])
    orig_2x = cv2.resize(rgb_1x, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)

    p_obj = maps_2x["true_obj_boundary"]
    p_int = maps_2x["internal_mat_boundary"]
    p_shg = maps_2x["shading_grad_mask"]
    p_thin = maps_2x["thin_stroke"]
    p_alp = maps_2x["alpha_mask"]
    p_frim = maps_2x["faint_rim_prob"]
    p_pore = maps_2x["micro_pore_prob"]
    p_cval = maps_2x["contact_valley_prob"]

    # Specialist protection strictly gated outside smooth 3D shading (contact valleys allowed up to shg < 0.65!)
    a_rim = _alpha_rim_gradient(p_alp, gain=1.8)
    frim_safe = p_frim * _smoothstep(p_frim, 0.30, 0.60) * np.clip((0.32 - p_shg) / 0.16, 0.0, 1.0)
    pore_safe = p_pore * _smoothstep(p_pore, 0.34, 0.64) * np.clip((0.35 - p_shg) / 0.18, 0.0, 1.0)
    cval_safe = p_cval * _smoothstep(p_cval, 0.32, 0.62) * np.clip((0.65 - p_shg) / 0.25, 0.0, 1.0)

    # Max composition prevents double-thickening walls while uniting faint rims, pores & contact valleys!
    base_edge = np.clip(
        np.maximum.reduce([p_obj, float(int_weight) * p_int, frim_safe, pore_safe, cval_safe, 0.35 * a_rim]),
        0.0,
        1.0,
    )
    # Suppress smooth shading ramps smoothly while keeping strong verified rims intact
    strong_rim = np.maximum.reduce([p_obj, 0.85 * p_int, frim_safe, pore_safe, cval_safe])
    edge_guard = np.clip(1.0 - _smoothstep(strong_rim, 0.35, 0.72), 0.0, 1.0)
    eff_raw = np.clip(base_edge - float(shading_suppress) * p_shg * edge_guard, 0.0, 1.0).astype(np.float32)

    # Shading-clamped 3x3 cross 4-conn sealing (keeps smooth shading interiors crisp & zero-bloat!)
    hi_spec = _smoothstep(np.maximum(frim_safe, pore_safe), 0.45, 0.72)
    shg_for_seal = p_shg * (1.0 - 0.75 * hi_spec)
    eff_bnd = (
        v41u._seal_4conn_boundary(eff_raw, shading_grad_mask=shg_for_seal, use_cross=True)
        if seal_4conn
        else eff_raw
    )
    eff_thin = np.clip(p_thin * (1.0 - float(thin_shading_suppress) * p_shg), 0.0, 1.0).astype(np.float32)

    return {
        "clean_rgb_2x": np.ascontiguousarray(maps_2x["clean_rgb_2x"], dtype=np.uint8),
        "orig_rgb_2x": np.ascontiguousarray(orig_2x, dtype=np.uint8),
        "eff_boundary_raw": np.ascontiguousarray(eff_raw, dtype=np.float32),
        "eff_boundary": np.ascontiguousarray(eff_bnd, dtype=np.float32),
        "eff_thin": np.ascontiguousarray(eff_thin, dtype=np.float32),
        "shading_grad_mask": np.ascontiguousarray(p_shg, dtype=np.float32),
    }


def build_canonical_frontend_maps(
    maps_2x: dict[str, np.ndarray],
    preds_rust: dict[str, np.ndarray],
    h1: int,
    w1: int,
) -> dict[str, np.ndarray | None]:
    """Build canonical 13-key `shared_interface.py` (`INTERFACE_SPEC.md`) frontend_maps dict."""
    fmaps: dict[str, np.ndarray | None] = {
        "clean_rgb_2x": np.ascontiguousarray(preds_rust["clean_rgb_2x"], dtype=np.uint8),
        "obj_bnd": _down1x_scalar(maps_2x["true_obj_boundary"], h1, w1),
        "int_bnd": _down1x_scalar(maps_2x["internal_mat_boundary"], h1, w1),
        "shading_grad": _down1x_scalar(maps_2x["shading_grad_mask"], h1, w1),
        "thin_stroke": _down1x_scalar(preds_rust["eff_thin"], h1, w1),
        "highlight": _down1x_scalar(maps_2x["highlight_mask"], h1, w1),
        "shadow": _down1x_scalar(maps_2x["shadow_mask"], h1, w1),
        "alpha": _down1x_scalar(maps_2x["alpha_mask"], h1, w1),
        "uncertainty": _down1x_scalar(maps_2x["uncertainty"], h1, w1),
        "albedo": _down1x_rgb(maps_2x["albedo_2x"].astype(np.float32), h1, w1),  # [0, 255] float32!
        "shading": _down1x_scalar(maps_2x["shading_2x"], h1, w1),
        "normal": _down1x_normal(maps_2x["normal_2x"], h1, w1),
        "material_type": _down1x_label(maps_2x["material_type"], h1, w1),
        # Helpful V52 extension maps
        "depth": _down1x_scalar(maps_2x["depth_2x"], h1, w1),
        "spec_residual": _down1x_rgb(maps_2x["spec_residual_2x"], h1, w1),
        "faint_rim": _down1x_scalar(maps_2x["faint_rim_prob"], h1, w1),
        "micro_pore": _down1x_scalar(maps_2x["micro_pore_prob"], h1, w1),
        "contact_valley": _down1x_scalar(maps_2x["contact_valley_prob"], h1, w1),
        "eff_boundary_2x": np.ascontiguousarray(preds_rust["eff_boundary"], dtype=np.float32),
    }
    issues = si.validate_frontend_maps(fmaps, width=w1, height=h1, require_all=True)
    if issues:
        raise RuntimeError(f"V52 canonical frontend_maps validation failed: {issues}")
    return fmaps


def _hybrid_predictions(rgb_1x, maps_2x, preds_rust, micro_p, *, seal_4conn=True):
    """Fuse existing predictions without changing the unmodified V52 maps used for shading."""
    from micro_gate_fusion import MicroGateConfig, fuse_micro_gate

    maps_2x = dict(maps_2x)
    fused = fuse_micro_gate(
        rgb_1x,
        base_preds=preds_rust,
        micro_preds=micro_p,
        v2_preds=None,
        cfg=MicroGateConfig(use_v2_prior=False, seal_4conn=seal_4conn),
    )
    preds_rust = {
        "clean_rgb_2x": np.ascontiguousarray(fused["clean_rgb_2x"], dtype=np.uint8),
        "orig_rgb_2x": preds_rust["orig_rgb_2x"],
        "eff_boundary_raw": np.ascontiguousarray(fused["eff_boundary_raw"], dtype=np.float32),
        "eff_boundary": np.ascontiguousarray(fused["eff_boundary"], dtype=np.float32),
        "eff_thin": np.ascontiguousarray(fused["eff_thin"], dtype=np.float32),
    }
    # Enrich canonical maps with consensus uncertainty & microstructure probs
    maps_2x["uncertainty"] = np.maximum(maps_2x["uncertainty"], micro_p["uncertainty"])
    maps_2x["faint_rim_prob"] = np.maximum(maps_2x["faint_rim_prob"], micro_p["faint_rim_prob"])
    maps_2x["micro_pore_prob"] = np.maximum(maps_2x["micro_pore_prob"], micro_p["micro_pore_prob"])
    return maps_2x, preds_rust


def hybrid_from_predictions(rgb_1x, net, micro_p):
    """V53D uses the same source, checkpoint, tile geometry and device as the two networks."""
    h, w = rgb_1x.shape[:2]
    maps, preds = _hybrid_predictions(rgb_1x, net["maps_2x"], net["preds_rust"], micro_p)
    return {
        "preds_rust": preds,
        "frontend_maps": build_canonical_frontend_maps(maps, preds, h1=h, w1=w),
    }


@torch.no_grad()
def infer_v52_frontend(
    rgb_1x: np.ndarray,
    *,
    ckpt_path: Path | str | None = None,
    mode: str = "v52_net",
    tile: int = 384,
    overlap: int = 48,
    seal_4conn: bool = True,
    device_override: str | None = None,
) -> dict[str, Any]:
    """V53-callable unified V52 neural frontend inference.

    Args:
      rgb_1x: (H, W, 3) uint8 RGB image on white background.
      mode:   `"v52_net"` (standalone single-model, zero V2 fallback) OR
              `"v52_hybrid"` (`v52_net` + read-only `micro_net_v5` calibrated shading gate, zero V2 fallback).

    Returns dict with:
      - `frontend_maps`: canonical 13-key `shared_interface.py` dict (validated!)
      - `preds_rust`:    2x SVC2 tensors (`clean_rgb_2x`, `orig_rgb_2x`, `eff_boundary`, `eff_thin`)
      - `maps_2x`:       full 2x numpy predictions
      - `meta`:          checkpoint SHA-256, runtime, mode, device
    """
    t0 = time.perf_counter()
    h1, w1 = int(rgb_1x.shape[0]), int(rgb_1x.shape[1])
    model, dev, sha, mmeta = load_v52_model(ckpt_path=ckpt_path, device_override=device_override)

    def _tile_fn(xt: torch.Tensor, ph2: int, pw2: int) -> dict[str, np.ndarray]:
        out = model(xt)
        mat_p = F.softmax(out["material_logits"], dim=1)
        return {
            "clean_rgb_f": out["clean_rgb_2x"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2],
            "albedo_f": out["albedo_2x"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2],
            "shading_2x": out["shading_2x"][0, 0].cpu().numpy()[:ph2, :pw2],
            "normal_2x": out["normal_2x"][0].permute(1, 2, 0).cpu().numpy()[:ph2, :pw2],
            "depth_2x": out["depth_2x"][0, 0].cpu().numpy()[:ph2, :pw2],
            "highlight_mask": out["highlight_mask"][0, 0].cpu().numpy()[:ph2, :pw2],
            "spec_residual_2x": out["spec_residual_2x"][0].permute(1, 2, 0).cpu().numpy()[:ph2, :pw2],
            "shadow_mask": out["shadow_mask"][0, 0].cpu().numpy()[:ph2, :pw2],
            "shading_grad_mask": out["shading_grad_mask"][0, 0].cpu().numpy()[:ph2, :pw2],
            "alpha_mask": out["alpha_mask"][0, 0].cpu().numpy()[:ph2, :pw2],
            "material_probs": mat_p[0].permute(1, 2, 0).cpu().numpy()[:ph2, :pw2],
            "true_obj_boundary": torch.sigmoid(out["true_obj_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "internal_mat_boundary": torch.sigmoid(out["internal_mat_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "thin_stroke": torch.sigmoid(out["thin_stroke_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "faint_rim_prob": torch.sigmoid(out["faint_rim_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "micro_pore_prob": torch.sigmoid(out["micro_pore_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "contact_valley_prob": torch.sigmoid(out["contact_valley_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "uncertainty": out["uncertainty"][0, 0].clamp(0, 1).cpu().numpy()[:ph2, :pw2],
        }

    raw = _hann_tile_infer_v52(rgb_1x, _tile_fn, tile=tile, overlap=overlap, device=dev, pad_multiple=8)
    if dev.type == "mps":
        torch.mps.empty_cache()

    nrm = raw["normal_2x"]
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nlen > 1e-5, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    maps_2x: dict[str, np.ndarray] = {
        "clean_rgb_2x": np.ascontiguousarray(np.clip(np.round(raw["clean_rgb_f"] * 255.0), 0, 255).astype(np.uint8)),
        "albedo_2x": np.ascontiguousarray(np.clip(np.round(raw["albedo_f"] * 255.0), 0, 255).astype(np.uint8)),
        "shading_2x": np.ascontiguousarray(np.clip(raw["shading_2x"], 0.0, 2.5), dtype=np.float32),
        "normal_2x": np.ascontiguousarray(nrm, dtype=np.float32),
        "depth_2x": np.ascontiguousarray(np.clip(raw["depth_2x"], 0.0, 1.0), dtype=np.float32),
        "highlight_mask": np.ascontiguousarray(np.clip(raw["highlight_mask"], 0.0, 1.0), dtype=np.float32),
        "spec_residual_2x": np.ascontiguousarray(np.clip(raw["spec_residual_2x"], 0.0, 1.0), dtype=np.float32),
        "shadow_mask": np.ascontiguousarray(np.clip(raw["shadow_mask"], 0.0, 1.0), dtype=np.float32),
        "shading_grad_mask": np.ascontiguousarray(np.clip(raw["shading_grad_mask"], 0.0, 1.0), dtype=np.float32),
        "alpha_mask": np.ascontiguousarray(np.clip(raw["alpha_mask"], 0.0, 1.0), dtype=np.float32),
        "material_type": np.ascontiguousarray(np.argmax(raw["material_probs"], axis=-1).astype(np.uint8)),
        "true_obj_boundary": np.ascontiguousarray(np.clip(raw["true_obj_boundary"], 0.0, 1.0), dtype=np.float32),
        "internal_mat_boundary": np.ascontiguousarray(np.clip(raw["internal_mat_boundary"], 0.0, 1.0), dtype=np.float32),
        "thin_stroke": np.ascontiguousarray(np.clip(raw["thin_stroke"], 0.0, 1.0), dtype=np.float32),
        "faint_rim_prob": np.ascontiguousarray(np.clip(raw["faint_rim_prob"], 0.0, 1.0), dtype=np.float32),
        "micro_pore_prob": np.ascontiguousarray(np.clip(raw["micro_pore_prob"], 0.0, 1.0), dtype=np.float32),
        "contact_valley_prob": np.ascontiguousarray(np.clip(raw["contact_valley_prob"], 0.0, 1.0), dtype=np.float32),
        "uncertainty": np.ascontiguousarray(np.clip(raw["uncertainty"], 0.0, 1.0), dtype=np.float32),
    }

    preds_rust = compose_v52_rust_preds(rgb_1x, maps_2x, seal_4conn=seal_4conn)

    if mode == "v52_hybrid":
        from micro_gate_fusion import predict_micro_2x  # noqa: E402

        micro_p, _mmeta = predict_micro_2x(
            rgb_1x,
            ckpt_path=MICRO_NET_V5_CKPT,
            tile=tile,
            overlap=overlap,
            device_override=device_override,
        )
        if dev.type == "mps":
            torch.mps.empty_cache()
        maps_2x, preds_rust = _hybrid_predictions(
            rgb_1x, maps_2x, preds_rust, micro_p, seal_4conn=seal_4conn,
        )
    elif mode != "v52_net":
        raise ValueError(f"Unsupported V52 mode={mode!r} (expected 'v52_net' or 'v52_hybrid')")

    frontend_maps = build_canonical_frontend_maps(maps_2x, preds_rust, h1=h1, w1=w1)
    wall_s = time.perf_counter() - t0
    return {
        "frontend_maps": frontend_maps,
        "preds_rust": preds_rust,
        "maps_2x": maps_2x,
        "meta": {
            **mmeta,
            "mode": mode,
            "w1x": w1,
            "h1x": h1,
            "infer_wall_s": round(wall_s, 3),
        },
    }


def infer_lab_best_frontend(
    rgb_1x: np.ndarray,
    *,
    tile: int = 384,
    overlap: int = 48,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Read-only Neural_Redraw_Lab best standalone (`ShadingIntrinsicNetV2 + micro_net_v5` gate, zero V2)."""
    from infer_shading import infer_shading_2x  # noqa: E402
    from micro_gate_fusion import MicroGateConfig, fuse_micro_gate, predict_micro_2x  # noqa: E402

    t0 = time.perf_counter()
    h1, w1 = int(rgb_1x.shape[0]), int(rgb_1x.shape[1])
    orig_2x = cv2.resize(rgb_1x, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    sh_maps, sh_meta = infer_shading_2x(
        rgb_1x, ckpt_path=SHADING_V5_CKPT, tile=tile, overlap=overlap, seal_4conn=True, device_override=device_override
    )
    micro_p, _m_meta = predict_micro_2x(
        rgb_1x, ckpt_path=MICRO_NET_V5_CKPT, tile=tile, overlap=overlap, device_override=device_override
    )
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    fused = fuse_micro_gate(
        rgb_1x,
        base_preds=sh_maps,
        micro_preds=micro_p,
        v2_preds=None,
        cfg=MicroGateConfig(use_v2_prior=False, seal_4conn=True),
    )
    preds_rust = {
        "clean_rgb_2x": np.ascontiguousarray(fused["clean_rgb_2x"], dtype=np.uint8),
        "orig_rgb_2x": np.ascontiguousarray(orig_2x, dtype=np.uint8),
        "eff_boundary_raw": np.ascontiguousarray(fused["eff_boundary_raw"], dtype=np.float32),
        "eff_boundary": np.ascontiguousarray(fused["eff_boundary"], dtype=np.float32),
        "eff_thin": np.ascontiguousarray(fused["eff_thin"], dtype=np.float32),
    }
    return {
        "preds_rust": preds_rust,
        "sh_maps_2x": sh_maps,
        "micro_preds_2x": micro_p,
        "meta": {
            "mode": "lab_best_shading_v5_plus_micro_v5",
            "shading_ckpt_sha256": sh_meta.get("ckpt_sha256"),
            "infer_wall_s": round(time.perf_counter() - t0, 3),
        },
    }


def run_rust_vectorize(
    preds_rust: dict[str, np.ndarray],
    w1x: int,
    h1x: int,
    output_svg: Path | str,
    *,
    engine: str = "v42a2",
) -> dict[str, Any]:
    """Run exact fixed Rust backend (`v42a2` or `v49`) deterministically via temporary `.svbin` (0 cached disk)."""
    if engine == "v42a2":
        rust_bin = RUST_V42A2_BIN
        env_use = dict(os.environ)
        env_use.update(v41u.ENV_V42A2_ALL)
    elif engine == "v49":
        rust_bin = RUST_V49_BIN
        env_use = dict(os.environ)
        env_use.update(ENV_V49_ALL)
    else:
        raise ValueError(f"Unknown Rust engine={engine!r} (expected 'v42a2' or 'v49')")

    if not rust_bin.exists():
        raise FileNotFoundError(f"Missing Rust binary: {rust_bin}")

    out_p = Path(output_svg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="a5_v52_svc2_") as td:
        svbin = Path(td) / "input.svbin"
        stats_p = Path(td) / "stats.json"
        v41u.write_v41_svbin(svbin, preds_rust, w1x=int(w1x), h1x=int(h1x))
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(rust_bin), str(svbin), str(out_p), str(stats_p)],
            env=env_use,
            capture_output=True,
            text=True,
        )
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Rust {engine} failed (rc={proc.returncode}): {proc.stderr[-600:]}")
        stats = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else {}
    return {
        "engine": engine,
        "rust_bin": str(rust_bin),
        "rust_wall_s": round(wall_s, 3),
        "rust_stats": stats,
    }


if __name__ == "__main__":
    print(f"V52 Frontend API loaded OK | default_ckpt={DEFAULT_V52_CKPT} exists={DEFAULT_V52_CKPT.exists()}")
    if DEFAULT_V52_CKPT.exists():
        dummy = np.full((64, 80, 3), 240, dtype=np.uint8)
        cv2.circle(dummy, (40, 32), 18, (226, 232, 245), -1)
        res = infer_v52_frontend(dummy, mode="v52_net")
        print("Self-test canonical 13-key frontend_maps OK:", sorted(res["frontend_maps"].keys()))
        print("Meta:", res["meta"])
