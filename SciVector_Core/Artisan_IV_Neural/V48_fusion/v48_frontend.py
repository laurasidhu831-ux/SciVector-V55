#!/usr/bin/env python3
"""V48 Unified Neural Frontend (`V41U_safe` + `V2`) & Rust V42A2 Runner.

Clean, deterministic, read-only composition of:
  - Frozen `V41_neural/V41_unified_rust/v41_unified_frontend.py` (V41A/V41B/V41C)
  - Frozen `models/subpixel_vector_net_v2.pt` (SHA-256 verified, ZERO v0!)

V55 uses this module for neural predictions and the packaged V49 Rust engine for vectorization. The standalone V42A2 runner is not included.

Key Architectural Fix (#341 / V41U_safe):
  Preserves V41U's 0.00%-1.5% smooth-shading FP suppression AND eliminates V2's
  thin-stroke chalk artifacts while restoring faint translucent rims (e.g. dRGB≈7
  translucent spheres) via shading-gated V2 boundary complement + balanced clean-RGB:
    gate         = clip(1.0 - max(v41b_shg - 0.34, 0.0) / 0.16, 0.0, 1.0) ** 2
    eff_bnd_safe = maximum(v41u_eff_bnd, v2_bnd * gate)
    clean_rgb_2x = round(0.50 * v41u_clean_rgb_2x + 0.50 * v2_clean_rgb_2x)
    eff_thin     = v41u_eff_thin

Builds V45NeuralMaps in memory for downstream processing without extra PyTorch passes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
A4_ROOT = THIS_DIR.parent
CORE_ROOT = A4_ROOT.parent

V41U_DIR = A4_ROOT / "V41_neural" / "V41_unified_rust"
V45_DIR = A4_ROOT / "V45_surface" / "V45_reconstruction"

for _p in (str(CORE_ROOT), str(V41U_DIR), str(V45_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v41_unified_frontend as v41u  # noqa: E402
from scivector.pipeline import _load_rgb_on_white  # noqa: E402
from scivector.preprocess_v1 import DEFAULT_CKPT_V2, predict_2x_v2  # noqa: E402
from v45_neural_io import (  # noqa: E402
    V45NeuralMaps,
    _downsample_2x_label,
    _downsample_2x_normal,
    _downsample_2x_rgb,
    _downsample_2x_scalar,
)

EXPECTED_V2_CKPT_SHA = "64d8a4f22f6e477a14e9c826d84be37d08c793ce0ab40cb4209d662b789a2c23"

_VERIFIED_SHAS: dict[str, str] = {}


def sha256_file(path: Path) -> str:
    key = str(path.resolve())
    if key in _VERIFIED_SHAS:
        return _VERIFIED_SHAS[key]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _VERIFIED_SHAS[key] = digest
    return digest


def verify_frozen_assets() -> dict[str, str]:
    """Verify frontend weights and record the local V49 build digest."""
    if not DEFAULT_CKPT_V2.exists():
        raise FileNotFoundError(f"Frozen V2 checkpoint missing: {DEFAULT_CKPT_V2}")
    v2_sha = sha256_file(DEFAULT_CKPT_V2)
    if v2_sha != EXPECTED_V2_CKPT_SHA:
        raise RuntimeError(f"V2 checkpoint SHA mismatch: {v2_sha} != {EXPECTED_V2_CKPT_SHA}")

    # V55 calls the locally built V49 binary. The legacy V42A2 executable is unused.
    rust_bin = CORE_ROOT.parent / "rust/target/release/sci-vector-core"
    if not rust_bin.is_file():
        raise FileNotFoundError(rust_bin)
    out = {"v2_ckpt_sha256": v2_sha, "rust_v49_sha256": sha256_file(rust_bin)}
    for k, (ckpt_p, exp_sha) in v41u.CKPT_SPECS.items():
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Frozen {k} checkpoint missing: {ckpt_p}")
        got = sha256_file(ckpt_p)
        if got != exp_sha:
            raise RuntimeError(f"{k} SHA mismatch: {got} != {exp_sha}")
        out[f"{k}_ckpt_sha256"] = got
    return out


def load_rgb_image(img_path: Path) -> np.ndarray:
    loaded = _load_rgb_on_white(img_path)
    rgb = loaded[0] if isinstance(loaded, tuple) else loaded
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def build_v45_neural_maps_from_preds(
    preds_v41u: dict[str, Any],
    orig_rgb: np.ndarray,
) -> V45NeuralMaps:
    """Convert in-memory 2x V41B + V41C sidecar predictions into 1x `V45NeuralMaps`."""
    h, w = orig_rgb.shape[:2]
    sb = preds_v41u["v41b_sidecar"]
    sc = preds_v41u["v41c_sidecar"]
    return V45NeuralMaps(
        width=w,
        height=h,
        albedo=_downsample_2x_rgb(sc["albedo"], h, w),
        shading=_downsample_2x_scalar(sc["shading"], h, w),
        normal=_downsample_2x_normal(sc["normal"], h, w),
        depth=_downsample_2x_scalar(sc["depth"], h, w),
        material_type=_downsample_2x_label(sc["material_type"], h, w),
        highlight_mask=_downsample_2x_scalar(sb["highlight_mask"], h, w),
        shadow_mask=_downsample_2x_scalar(sb["shadow_mask"], h, w),
        alpha_mask=_downsample_2x_scalar(sb["alpha_mask"], h, w),
        shading_grad_mask=_downsample_2x_scalar(sb["shading_grad_mask"], h, w),
        true_obj_boundary=_downsample_2x_scalar(sb["true_obj_boundary"], h, w),
        internal_mat_boundary=_downsample_2x_scalar(sb["internal_mat_boundary"], h, w),
        uncertainty=_downsample_2x_scalar(sb["uncertainty"], h, w),
        has_v41b=True,
        has_v41c=True,
        source_v41b="in_memory:v41u_safe",
        source_v41c="in_memory:v41u_safe",
    )


def compute_shared_neural_bundle(
    img_path: Path,
    tile: int = 384,
    overlap: int = 48,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run deterministic V41U (V41A+V41B+V41C) + V2 neural inference once for an image.

    Returns an in-memory bundle usable by ALL V48 routes (V41U_safe, V2, V45, V48E)
    without writing any temporary sidecar files to disk!
    """
    assets = verify_frozen_assets()
    t0 = time.perf_counter()
    rgb_1x = load_rgb_image(img_path)

    t_u0 = time.perf_counter()
    preds_u, meta_u = v41u.predict_2x_v41_unified(
        rgb_1x,
        mode="v41u",
        seal_4conn=True,
        tile=tile,
        overlap=overlap,
        include_sidecars=True,
        device_override=device_override,
    )
    v41u_s = time.perf_counter() - t_u0

    t_v20 = time.perf_counter()
    v2_clean, v2_orig, v2_bnd, v2_thin = predict_2x_v2(rgb_1x, model_path=DEFAULT_CKPT_V2)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    v2_s = time.perf_counter() - t_v20

    shg = preds_u["v41b_sidecar"]["shading_grad_mask"]
    # Shading-gated V2 faint-rim complement without double dilation.
    # - Inside genuine smooth 3D shading (shg >= 0.51), gate == 0.0 -> <0.3% smooth-shading FP!
    # - Outside smooth 3D shading (shg <= 0.39), gate == 1.0 -> preserves faint translucent rims (dRGB ~ 7) completely!
    gate_faint = np.clip(1.0 - np.maximum(shg - 0.39, 0.0) / 0.12, 0.0, 1.0) ** 2
    eff_bnd_safe = np.ascontiguousarray(
        np.maximum(preds_u["eff_boundary"], v2_bnd * gate_faint),
        dtype=np.float32,
    )
    clean_rgb_safe = np.ascontiguousarray(
        np.clip(
            np.round(
                0.40 * preds_u["clean_rgb_2x"].astype(np.float32)
                + 0.60 * v2_clean.astype(np.float32)
            ),
            0.0,
            255.0,
        ).astype(np.uint8)
    )

    preds_v41u_safe = {
        "clean_rgb_2x": clean_rgb_safe,
        "orig_rgb_2x": preds_u["orig_rgb_2x"],
        "eff_boundary_raw": preds_u["eff_boundary_raw"],
        "eff_boundary": eff_bnd_safe,
        "eff_thin": preds_u["eff_thin"],
        "v41b_sidecar": preds_u["v41b_sidecar"],
        "v41c_sidecar": preds_u["v41c_sidecar"],
    }
    preds_v2 = {
        "clean_rgb_2x": np.ascontiguousarray(v2_clean, dtype=np.uint8),
        "orig_rgb_2x": np.ascontiguousarray(v2_orig, dtype=np.uint8),
        "eff_boundary": np.ascontiguousarray(v2_bnd, dtype=np.float32),
        "eff_thin": np.ascontiguousarray(v2_thin, dtype=np.float32),
    }

    neural_maps = build_v45_neural_maps_from_preds(preds_u, rgb_1x)
    # Scene-level neural diagnostics for V48E adaptive confidence router
    v2_clean_1x = cv2.resize(v2_clean, (rgb_1x.shape[1], rgb_1x.shape[0]), interpolation=cv2.INTER_AREA)
    v2_bnd_1x = cv2.resize(v2_bnd, (rgb_1x.shape[1], rgb_1x.shape[0]), interpolation=cv2.INTER_AREA)
    v2_thin_1x = cv2.resize(v2_thin, (rgb_1x.shape[1], rgb_1x.shape[0]), interpolation=cv2.INTER_AREA)

    return {
        "img_path": img_path,
        "rgb_1x": rgb_1x,
        "w1x": int(rgb_1x.shape[1]),
        "h1x": int(rgb_1x.shape[0]),
        "assets": assets,
        "meta_v41u": meta_u,
        "preds_v41u_raw": preds_u,
        "preds_v41u_safe": preds_v41u_safe,
        "preds_v2": preds_v2,
        "v2_ctx_1x": {
            "clean_2x": v2_clean,
            "clean_1x": v2_clean_1x,
            "b_2x": v2_bnd,
            "thin_2x": v2_thin,
            "b_1x": v2_bnd_1x,
            "thin_1x": v2_thin_1x,
        },
        "neural_maps": neural_maps,
        "timings_s": {
            "v41u_s": round(v41u_s, 3),
            "v2_s": round(v2_s, 3),
            "total_neural_s": round(time.perf_counter() - t0, 3),
        },
    }


def make_adaptive_v41u_safe_preds(
    bundle: dict[str, Any],
    v2_rgb_weight: float = 0.60,
    shg_knee: float = 0.39,
    shg_span: float = 0.12,
    v2_bnd_gain: float = 1.0,
    seal_low_shg: bool = False,
) -> dict[str, Any]:
    """Build parameterized V41U_safe feeds for V48E adaptive confidence routing."""
    pu = bundle["preds_v41u_raw"]
    pv2 = bundle["preds_v2"]
    shg = pu["v41b_sidecar"]["shading_grad_mask"]
    gate = np.clip(1.0 - np.maximum(shg - shg_knee, 0.0) / max(shg_span, 1e-4), 0.0, 1.0) ** 2
    eff_bnd = np.clip(np.maximum(pu["eff_boundary"], v2_bnd_gain * pv2["eff_boundary"] * gate), 0.0, 1.0)
    if seal_low_shg:
        k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        eff_bnd = np.where(shg > max(0.36, shg_knee - 0.01), eff_bnd, cv2.dilate(eff_bnd, k_cross))
    eff_bnd = np.ascontiguousarray(eff_bnd, dtype=np.float32)
    w2 = float(np.clip(v2_rgb_weight, 0.0, 1.0))
    clean_rgb = np.ascontiguousarray(
        np.clip(
            np.round((1.0 - w2) * pu["clean_rgb_2x"].astype(np.float32) + w2 * pv2["clean_rgb_2x"].astype(np.float32)),
            0.0,
            255.0,
        ).astype(np.uint8)
    )
    return {
        "clean_rgb_2x": clean_rgb,
        "orig_rgb_2x": pu["orig_rgb_2x"],
        "eff_boundary": eff_bnd,
        "eff_thin": pu["eff_thin"],
    }


def run_rust_v42a2(
    preds: dict[str, Any],
    w1x: int,
    h1x: int,
    output_svg: Path,
    rust_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run frozen `sci-vector-core-v42a2` deterministically on SVC2 neural predictions."""
    rust_bin = v41u.DEFAULT_RUST_V42A2_BIN
    env_use = rust_env if rust_env is not None else v41u.ENV_V42A2_ALL
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v48_svc2_") as td:
        svbin = Path(td) / "input.svbin"
        stats_p = Path(td) / "stats.json"
        v41u.write_v41_svbin(svbin, preds, w1x=w1x, h1x=h1x)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(rust_bin), str(svbin), str(output_svg), str(stats_p)],
            env=env_use,
            capture_output=True,
            text=True,
        )
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"sci-vector-core-v42a2 failed: {proc.stderr[-800:]}")
        rust_stats = json.loads(stats_p.read_text(encoding="utf-8"))
    return {
        "rust_wall_s": round(wall_s, 3),
        "rust_bin": str(rust_bin),
        "rust_bin_sha256": sha256_file(rust_bin),
        "rust_stats": rust_stats,
    }
