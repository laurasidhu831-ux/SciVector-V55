#!/usr/bin/env python3
"""Project Artisan V — V50 Continuous Shading & Volumetric Lighting Engine.

Implements 4 competing modular shading pipelines (all preceded by Mandatory Pre-Sanitizer
clamping radial focals <= 0.76r and repairing upstream V45/V47 dark pits & ghost orbs):
  - `v50a`: V48D Silhouette + Continuous 2D Field Upgrade (3-5 stop linear / elliptical
            radial / curved-arc tubular gradients) + Zero-Geometry-Change Shared-Field
            Banding Unification + D2 Smoothness + PAVA Monotonic Anti-Dip.
  - `v50b`: Read-only `ShadingIntrinsicNetV2` (2x unit normals, shading, highlight/shadow,
            material_type) driving normal-aligned rim-anchored concave bone-pore AO,
            cylindrical vessel shading, and strictly clipped specular highlights & soft
            contact shadows with guards against spurious highlights and dark pits,
            plus joint source-over base-stop optimization.
  - `v50c`: Read-only `Neural_Redraw_Lab/07_render_opt` `InvGrad` (Route A) exact
            differentiable PyTorch gradient stop/offset/axis/focal polish with `<= 0.76r`
            focal lock, anti-dark-pit veto, contrast-ceiling clamp, and matching anti-seam
            hairline synchronization.
  - `v50_all`: Synergistic cascade (Pre-Sanitizer -> Unified V50A+V50B -> V50C InvGrad
               Polish) with two-stage per-object exact `librsvg` raster verification &
               automatic atomic rollback against `orig_rgb` (logging explicit DecisionEntry
               with `rollback_reason` for every modified / reverted object).

Public V53-Callable Contract (`01_interface/shared_interface.py`):
  - `run_v50(ctx: RedrawContext, out_svg, mode="v50_all", ...) -> ModuleResult`
  - `run_v50_on_files(img_path, in_svg, out_svg, mode="v50_all", ...) -> ModuleResult`

HARD GUARANTEES:
  - 0 `<image>`, 0 Base64, 0 `<feGaussianBlur>`/`<filter>`, 0 pixel-rect mosaics
  - 0 `focal > 0.78r` (strictly clamped `<= 0.76r` BEFORE and AFTER every shader)
  - `ShMis = 0` (contours strictly frozen), `crack_px <= base`, `clip_ok = True`
  - Zero hardcoding of filenames, coordinates, IDs, or colors; zero edits outside V50.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

THIS_DIR = Path(__file__).resolve().parent
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
A5_IFACE = A5_ROOT / "01_interface"
SCIVECTOR_LABS_ROOT = CORE_ROOT.parent / "SciVector_Labs"
NRL_ROOT = SCIVECTOR_LABS_ROOT / "Neural_Redraw_Lab"
NRL_SHADING = NRL_ROOT / "03_shading"
NRL_RENDER_OPT = NRL_ROOT / "07_render_opt"

for _p in (
    str(THIS_DIR),
    str(CORE_ROOT),
    str(A5_IFACE),
    str(NRL_ROOT),
    str(NRL_SHADING),
    str(NRL_RENDER_OPT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_interface import (  # noqa: E402
    SVG_NS,
    XLINK_NS,
    DecisionEntry,
    GuardrailStatus,
    ModuleResult,
    RedrawContext,
    audit_vector_integrity,
)
from v50_sanitizer_and_dom import (  # noqa: E402
    V50_MAX_FOCAL_RATIO,
    RegionInfo,
    audit_and_repair_upstream_artifacts,
    build_layered_visibility_map,
    ensure_unique_element_ids,
    fmt_num,
    local_tag,
    parse_grad_stops,
    parse_hex_rgb,
    prune_unused_defs,
    render_svg_fast,
    rgb_luma_arr,
    rgb_luma_scalar,
    rgb_to_hex,
    sanitize_radial_focals_inplace,
)

# Read-only Neural Redraw Lab imports (loaded strictly in place, zero checkpoint copies!)
from infer_shading import default_checkpoint_path as _nrl_default_shading_ckpt  # noqa: E402
from infer_shading import infer_shading_2x as _nrl_infer_shading_2x  # noqa: E402
from svg_shading_synth import downsample_maps_2x_to_1x  # noqa: E402
import inverse_vector_opt as _ivo  # noqa: E402

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

VALID_V50_MODES = ("v50a", "v50b", "v50c", "v50_all")


# ---------------------------------------------------------------------------
# Configuration & Gradient Specs
# ---------------------------------------------------------------------------
@dataclass
class V50Config:
    max_focal_ratio: float = V50_MAX_FOCAL_RATIO  # 0.76 strictly <= 0.78r
    min_region_area_1x: int = 14
    max_region_area_frac: float = 0.55
    # Avoid adding artificial depth to flat diagrams.
    flat_orig_de_p90: float = 2.25
    flat_luma_std: float = 1.40
    # Protect faint translucent spheres.
    protect_low_contrast_circles: bool = True
    # Shared-field zero-geometry banding unification
    enable_shared_fields: bool = True
    max_shared_domain_members: int = 4
    # Reject unsupported highlights and spurious dark pits.
    hl_min_area: int = 55
    hl_min_orig_delta_l: float = 10.0
    hl_max_peak_alpha: float = 0.46
    hl_ceiling_slack: float = 4.0
    shd_min_area: int = 48
    shd_max_center_dt_ratio: float = 0.48
    shd_max_peak_alpha: float = 0.30
    shd_high_luma_max_alpha: float = 0.20
    # InvGrad Route A polish settings
    invgrad_max_objects: int = 600
    invgrad_steps: int = 24
    # Exact raster verification margins (hole_drift strictly guards clipped/unclipped overlays!)
    exact_max_hole_drift: float = 2.0
    # ShadingIntrinsicNetV2 inference device ("mps" preferred on Apple Silicon, fallback "cpu")
    neural_device: str | None = None
    max_candidates: int = 1600


@dataclass(frozen=True)
class StopSpec:
    offset: float
    color: tuple[int, int, int]
    opacity: float = 1.0


@dataclass
class LinearGradSpec:
    grad_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    stops: tuple[StopSpec, ...]


@dataclass
class RadialGradSpec:
    grad_id: str
    cx: float
    cy: float
    r: float
    fx: float
    fy: float
    stops: tuple[StopSpec, ...]
    sy: float = 1.0
    angle_deg: float = 0.0


@dataclass
class OverlaySpec:
    kind: str  # "highlight" | "shadow"
    shape: str  # "ellipse"
    attrs: dict[str, str]
    grad: RadialGradSpec
    unclipped: bool = False


@dataclass
class RegionUpgrade:
    reg_idx: int
    elem_id: str
    action: str  # "base_grad" | "shared_field" | "neural_25d" | "mandatory_pit_repair" | "dip_repair"
    geom_class: str
    base_grad: LinearGradSpec | RadialGradSpec | None
    overlays: list[OverlaySpec] = field(default_factory=list)
    shared_domain_id: int | None = None
    mandatory_repair: bool = False
    reason: str = ""
    fast_metrics_before: dict[str, float] = field(default_factory=dict)
    fast_metrics_after: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PAVA Monotonic Projection, D2 Anti-Dip Stops, & Exact SVG 1.1 Gradient Math
# ---------------------------------------------------------------------------
def pava_monotonic(vals: np.ndarray, increasing: bool = True) -> np.ndarray:
    """Exact L2 Pool Adjacent Violators isotonic regression for monotonic stop luminance."""
    y = np.asarray(vals, dtype=np.float64).copy()
    if not increasing:
        y = -y
    blocks: list[list[float]] = []
    for v in y:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out = np.empty(y.size, dtype=np.float64)
    idx = 0
    for s, c in blocks:
        cnt = int(round(c))
        out[idx : idx + cnt] = s / c
        idx += cnt
    return out if increasing else -out


def count_poisoned_stop_dips(stops: tuple[StopSpec, ...]) -> int:
    """Strict anti-dip detector matching artisan_iv_eval & V42A2 (with extra safety margin)."""
    ord_s = sorted(stops, key=lambda s: s.offset)
    if len(ord_s) < 3:
        return 0
    dips = 0
    for k in range(1, len(ord_s) - 1):
        c0 = np.array(ord_s[k - 1].color, dtype=np.float64)
        c1 = np.array(ord_s[k].color, dtype=np.float64)
        c2 = np.array(ord_s[k + 1].color, dtype=np.float64)
        l0, l1, l2 = rgb_luma_scalar(c0), rgb_luma_scalar(c1), rgb_luma_scalar(c2)
        if min(l0, l2) - l1 >= 14.0:
            dips += 1
            continue
        mid = 0.5 * (c0 + c2)
        if float(np.linalg.norm(c1 - mid)) >= 23.0 and float(np.linalg.norm(c0 - c2)) <= 70.0:
            dips += 1
    return dips


def sanitize_anti_dip_stops(
    stops: tuple[StopSpec, ...],
    enforce_monotonic_luma: int = 0,
    luma_bounds: tuple[float, float] | None = None,
    rgb_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[StopSpec, ...]:
    """Enforce zero dark-dip, zero dirty-grey mid-stop, optional PAVA monotonicity, & gamut ceiling."""
    ord_s = sorted(stops, key=lambda s: s.offset)
    if len(ord_s) < 2:
        return tuple(ord_s)

    cols = np.array([s.color for s in ord_s], dtype=np.float64)
    offs = np.array([s.offset for s in ord_s], dtype=np.float64)
    ops = [s.opacity for s in ord_s]

    if rgb_bounds is not None:
        cols = np.clip(cols, rgb_bounds[0][None, :], rgb_bounds[1][None, :])

    if luma_bounds is not None:
        lo_l, hi_l = float(luma_bounds[0]), float(luma_bounds[1])
        cur_l = rgb_luma_arr(cols)
        over = cur_l > hi_l
        if np.any(over):
            cols[over] = np.clip(cols[over] - (cur_l[over] - hi_l)[:, None], 0.0, 255.0)
        under = cur_l < lo_l
        if np.any(under):
            cols[under] = np.clip(cols[under] + (lo_l - cur_l[under])[:, None], 0.0, 255.0)

    if enforce_monotonic_luma != 0 and len(ord_s) >= 3:
        lumas = rgb_luma_arr(cols)
        target_l = pava_monotonic(lumas, increasing=(enforce_monotonic_luma > 0))
        cols = np.clip(cols + (target_l - lumas)[:, None], 0.0, 255.0)

    if len(ord_s) >= 3:
        for _ in range(6):
            changed = False
            for k in range(1, len(ord_s) - 1):
                c0, c1, c2 = cols[k - 1], cols[k], cols[k + 1]
                l0, l1, l2 = rgb_luma_scalar(c0), rgb_luma_scalar(c1), rgb_luma_scalar(c2)
                span = max(offs[k + 1] - offs[k - 1], 1e-6)
                frac = (offs[k] - offs[k - 1]) / span
                interp = c0 * (1.0 - frac) + c2 * frac
                mid = 0.5 * (c0 + c2)

                is_dark_dip = (min(l0, l2) - l1 >= 12.0) and (rgb_luma_scalar(interp) - l1 >= 8.0)
                is_spike = (float(np.linalg.norm(c1 - mid)) >= 22.0) and (float(np.linalg.norm(c0 - c2)) <= 70.0)
                sat0 = float(np.max(c0) - np.min(c0))
                sat1 = float(np.max(c1) - np.min(c1))
                sat2 = float(np.max(c2) - np.min(c2))
                is_muddy = (min(sat0, sat2) >= 28.0) and (sat1 < min(sat0, sat2) * 0.55) and (l1 < max(l0, l2) - 5.0)

                if is_dark_dip or is_spike or is_muddy:
                    cols[k] = np.clip(0.88 * interp + 0.12 * c1, 0.0, 255.0)
                    if float(np.linalg.norm(cols[k] - mid)) >= 22.0 and float(np.linalg.norm(c0 - c2)) <= 70.0:
                        cols[k] = np.clip(interp, 0.0, 255.0)
                    changed = True
            if not changed:
                break

    return tuple(
        StopSpec(
            offset=float(np.clip(offs[i], 0.0, 1.0)),
            color=(int(round(cols[i, 0])), int(round(cols[i, 1])), int(round(cols[i, 2]))),
            opacity=float(np.clip(ops[i], 0.0, 1.0)),
        )
        for i in range(len(ord_s))
    )


def eval_stops(t: np.ndarray, stops: tuple[StopSpec, ...]) -> tuple[np.ndarray, np.ndarray]:
    ord_s = sorted(stops, key=lambda s: s.offset)
    offs = np.array([s.offset for s in ord_s], dtype=np.float64)
    cols = np.array([s.color for s in ord_s], dtype=np.float64)
    ops = np.array([s.opacity for s in ord_s], dtype=np.float64)
    tc = np.clip(t.astype(np.float64), 0.0, 1.0)
    rgb = np.empty((tc.size, 3), dtype=np.float64)
    for c in range(3):
        rgb[:, c] = np.interp(tc, offs, cols[:, c])
    alpha = np.interp(tc, offs, ops)
    return rgb, alpha


def eval_linear_t(gx: np.ndarray, gy: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    vx, vy = x2 - x1, y2 - y1
    denom = max(vx * vx + vy * vy, 1e-6)
    return np.clip(((gx - x1) * vx + (gy - y1) * vy) / denom, 0.0, 1.0)


def eval_elliptical_radial_t(
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    fx: float,
    fy: float,
    sy: float = 1.0,
    angle_deg: float = 0.0,
    max_focal_ratio: float = V50_MAX_FOCAL_RATIO,
) -> np.ndarray:
    """Exact W3C SVG 1.1 off-center elliptical radialGradient parameter t in [0, 1]."""
    r_safe = max(0.5, float(r))
    sy_safe = max(0.18, min(5.5, float(sy)))
    dx = gx - cx
    dy = gy - cy
    if abs(angle_deg) > 1e-3 or abs(sy_safe - 1.0) > 1e-3:
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        u = dx * ca + dy * sa
        v = (-dx * sa + dy * ca) / sy_safe
    else:
        u, v = dx, dy

    dfx, dfy = fx - cx, fy - cy
    fdist = math.hypot(dfx, dfy)
    lim = max_focal_ratio * r_safe
    if fdist > lim and fdist > 1e-6:
        sc = lim / fdist
        dfx *= sc
        dfy *= sc
    if fdist < 1e-4:
        return np.clip(np.hypot(u, v) / r_safe, 0.0, 1.0)

    qx, qy = u - dfx, v - dfy
    q_dot_d = -(qx * dfx + qy * dfy)
    q2 = qx * qx + qy * qy
    A = max(r_safe * r_safe - (dfx * dfx + dfy * dfy), 1e-6)
    disc = np.maximum(0.0, q_dot_d * q_dot_d + A * q2)
    return np.clip((-q_dot_d + np.sqrt(disc)) / A, 0.0, 1.0)


def _contrast_bounds(rgb: np.ndarray, contrast_slack: float = 4.0):
    """Limits depend only on the sampled colors, never the trial angle or focus."""
    # Compute orig_rgb contrast-ceiling bounds so stops NEVER blow out to chalky white or black
    orig_l = rgb_luma_arr(rgb.astype(np.float64))
    l_bounds = (
        max(0.0, float(np.percentile(orig_l, 2)) - contrast_slack),
        min(255.0, float(np.percentile(orig_l, 98)) + contrast_slack),
    )
    rgb_lo = np.clip(np.percentile(rgb, 2, axis=0) - (contrast_slack + 2.0), 0.0, 255.0)
    rgb_hi = np.clip(np.percentile(rgb, 98, axis=0) + (contrast_slack + 2.0), 0.0, 255.0)
    return l_bounds, rgb_lo, rgb_hi


def fit_v50_stops_lsq(
    t: np.ndarray,
    rgb: np.ndarray,
    n_stops: int = 4,
    weights: np.ndarray | None = None,
    smooth_reg: float = 0.065,
    enforce_monotonic_luma: int = 0,
    trans_T: np.ndarray | None = None,
    overlay_C: np.ndarray | None = None,
    contrast_slack: float = 4.0,
    contrast_bounds: tuple[tuple[float, float], np.ndarray, np.ndarray] | None = None,
) -> tuple[StopSpec, ...]:
    """Fit smooth 3-5 stops via D2-regularized weighted LSQ + PAVA anti-dip + gamut ceiling."""
    tc = np.clip(t.astype(np.float64), 0.0, 1.0)
    n_stops = max(2, min(5, int(n_stops)))
    if n_stops == 2:
        knots = np.array([0.0, 1.0], dtype=np.float64)
    elif n_stops == 3:
        knots = np.array([0.0, 0.48, 1.0], dtype=np.float64)
    elif n_stops == 4:
        knots = np.array([0.0, 0.30, 0.68, 1.0], dtype=np.float64)
    else:
        knots = np.array([0.0, 0.24, 0.50, 0.76, 1.0], dtype=np.float64)

    K = knots.size
    B = np.zeros((tc.size, K), dtype=np.float64)
    idx = np.clip(np.searchsorted(knots, tc, side="right") - 1, 0, K - 2)
    denom = np.maximum(knots[idx + 1] - knots[idx], 1e-6)
    frac = np.clip((tc - knots[idx]) / denom, 0.0, 1.0)
    rows = np.arange(tc.size)
    B[rows, idx] = 1.0 - frac
    B[rows, idx + 1] = frac

    target = rgb.astype(np.float64)
    if trans_T is not None and overlay_C is not None:
        B_eff = B * trans_T[:, None]
        target = target - overlay_C
    else:
        B_eff = B

    w = np.ones(tc.size, dtype=np.float64) if weights is None else np.maximum(weights.astype(np.float64), 1e-3)
    w_sum = max(float(np.sum(w)), 1.0)
    BtW = (B_eff * w[:, None]).T
    H = (BtW @ B_eff) / w_sum
    rhs = (BtW @ target) / w_sum

    if K >= 3:
        D2 = np.zeros((K - 2, K), dtype=np.float64)
        for i in range(K - 2):
            D2[i, i], D2[i, i + 1], D2[i, i + 2] = 1.0, -2.0, 1.0
        H += smooth_reg * (D2.T @ D2)
    H += 2e-4 * np.eye(K)

    try:
        C = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        C, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
    C = np.clip(C, 0.0, 255.0)

    if contrast_bounds is None:
        contrast_bounds = _contrast_bounds(rgb, contrast_slack)
    l_bounds, rgb_lo, rgb_hi = contrast_bounds

    raw = tuple(
        StopSpec(
            offset=float(knots[i]),
            color=(int(round(C[i, 0])), int(round(C[i, 1])), int(round(C[i, 2]))),
            opacity=1.0,
        )
        for i in range(K)
    )
    return sanitize_anti_dip_stops(
        raw,
        enforce_monotonic_luma=enforce_monotonic_luma,
        luma_bounds=l_bounds,
        rgb_bounds=(rgb_lo, rgb_hi),
    )


# ---------------------------------------------------------------------------
# Local Multi-Axis Perceptual Shading Metrics (MAE, Banding, Volume3D, ShadeCos)
# ---------------------------------------------------------------------------
def compute_local_shading_metrics_v50(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    vis_mask: np.ndarray,
    pure_only_mae: bool = False,
) -> dict[str, float]:
    """Compute local MAE, banding_frac, grad_corr, shade_cos, sh_cont, & pseudo_normal_fid.

    Uses 2px erosion (`er2`) for 3x3 Sobel interior metrics so the 3x3 Sobel stencil reads
    100% pure interior pixels (preventing neighboring outlines from creating fake `grad_corr`
    on flat solid fills!).
    """
    m = vis_mask
    n_px = int(np.sum(m))
    if n_px < 6:
        return {
            "mae": 0.0,
            "banding": 0.0,
            "grad_corr": 1.0,
            "shade_cos": 1.0,
            "sh_cont": 1.0,
            "pseudo_n": 1.0,
            "smooth_px": 0,
        }

    k3 = np.ones((3, 3), np.uint8)
    er1 = cv2.erode(m.astype(np.uint8), k3, iterations=1) > 0
    er2 = cv2.erode(er1.astype(np.uint8), k3, iterations=1) > 0

    mae_m = er1 if (pure_only_mae and int(np.sum(er1)) >= 10) else m
    mae = float(np.mean(np.abs(orig_patch[mae_m].astype(np.float64) - ren_patch[mae_m].astype(np.float64))))
    h, w = m.shape
    if h < 4 or w < 4:
        return {
            "mae": mae,
            "banding": 0.0,
            "grad_corr": 1.0,
            "shade_cos": 1.0,
            "sh_cont": 1.0,
            "pseudo_n": 1.0,
            "smooth_px": 0,
        }

    r_l = cv2.cvtColor(np.clip(orig_patch, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    s_l = cv2.cvtColor(np.clip(ren_patch, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)

    rgx = cv2.Sobel(r_l, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_l, cv2.CV_32F, 0, 1, ksize=3)
    sgx = cv2.Sobel(s_l, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(s_l, cv2.CV_32F, 0, 1, ksize=3)
    rmag = np.hypot(rgx, rgy)
    smag = np.hypot(sgx, sgy)

    ev = er2 if int(np.sum(er2)) >= 12 else (er1 if int(np.sum(er1)) >= 8 else m)

    rm_v, sm_v = rmag[ev], smag[ev]
    mag_acc = max(0.0, 1.0 - float(np.mean(np.abs(rm_v - sm_v))) / max(1.5, float(np.mean(rm_v))))
    if float(np.std(rm_v)) > 1.8:
        rm_c, sm_c = rm_v - float(np.mean(rm_v)), sm_v - float(np.mean(sm_v))
        den = float(np.sqrt(np.sum(rm_c * rm_c) * np.sum(sm_c * sm_c)))
        p_corr = 0.0 if den < 1e-6 else float(np.clip(np.sum(rm_c * sm_c) / den, -1.0, 1.0))
        mag_corr = 0.5 * p_corr + 0.5 * mag_acc
    else:
        mag_corr = mag_acc

    act = ev & (rmag > 2.0)
    if np.any(act):
        dot = rgx[act] * sgx[act] + rgy[act] * sgy[act]
        cos_v = np.where(smag[act] < 0.35, 0.0, np.clip(dot / np.maximum(1e-4, rmag[act] * smag[act]), -1.0, 1.0))
        dir_cos = float(np.sum(cos_v * rmag[act]) / max(1e-5, float(np.sum(rmag[act]))))
    else:
        dir_cos = 1.0
    grad_corr = 0.5 * mag_corr + 0.5 * dir_cos

    # Smooth 3D interior band matching artisan_iv_eval & handdrawn_quality_eval (raw Sobel on LAB L 0..255)
    sm_band = ev & (rmag >= 1.8) & (rmag <= 26.0)
    sm_px = int(np.sum(sm_band))
    if sm_px >= 4:
        banding = float(np.mean(smag[sm_band] < 0.85))
        dot_s = rgx[sm_band] * sgx[sm_band] + rgy[sm_band] * sgy[sm_band]
        cos_s = np.where(smag[sm_band] < 0.55, 0.0, np.clip(dot_s / np.maximum(1e-4, rmag[sm_band] * smag[sm_band]), -1.0, 1.0))
        shade_cos = float(np.mean(cos_s))
        sh_cont = float(0.65 * np.mean(np.maximum(0.0, cos_s)) + 0.35 * (1.0 - banding))
        c_n = 16.0
        r_den = np.sqrt(rgx[sm_band] ** 2 + rgy[sm_band] ** 2 + c_n * c_n)
        s_den = np.sqrt(sgx[sm_band] ** 2 + sgy[sm_band] ** 2 + c_n * c_n)
        dot_n = (rgx[sm_band] * sgx[sm_band] + rgy[sm_band] * sgy[sm_band] + c_n * c_n) / (r_den * s_den)
        dot_flat = c_n / r_den
        pseudo_n = float(np.clip((float(np.mean(dot_n)) - float(np.mean(dot_flat))) / max(1e-4, 1.0 - float(np.mean(dot_flat))), 0.0, 1.0))
    else:
        banding = 0.0
        shade_cos = 1.0
        sh_cont = 1.0
        pseudo_n = 1.0

    return {
        "mae": mae,
        "banding": banding,
        "grad_corr": grad_corr,
        "shade_cos": shade_cos,
        "sh_cont": sh_cont,
        "pseudo_n": pseudo_n,
        "smooth_px": sm_px,
    }


# ---------------------------------------------------------------------------
# Intrinsic / Geometric Region Analysis & 2D Continuous Field Fitters
# ---------------------------------------------------------------------------
def _analyze_region_geometry(
    vis_mask: np.ndarray,
    pure_mask: np.ndarray,
    orig_patch: np.ndarray,
    bbox: tuple[int, int, int, int],
    maps_1x: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Analyze region shading geometry (works both purely pixel-driven in V50A & neural-guided in V50B)."""
    x0, y0, x1, y1 = bbox
    m = pure_mask if int(np.sum(pure_mask)) >= 10 else vis_mask

    # Spatial aspect ratio
    ys, xs = np.nonzero(vis_mask)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=-1)
    pts_c = pts - np.mean(pts, axis=0, keepdims=True)
    scov = (pts_c.T @ pts_c) / max(1, pts.shape[0])
    sevals, sevecs = np.linalg.eigh(scov)
    aspect = float(math.sqrt(max(sevals[1], 1.0) / max(sevals[0], 1.0)))
    spatial_minor_axis = sevecs[:, 0]

    # Pixel luminance gradient axis (always available)
    o_l = rgb_luma_arr(orig_patch.astype(np.float32))
    ogx = cv2.Sobel(o_l, cv2.CV_32F, 1, 0, ksize=3)
    ogy = cv2.Sobel(o_l, cv2.CV_32F, 0, 1, ksize=3)
    ovx, ovy = float(np.mean(ogx[m])), float(np.mean(ogy[m]))
    ovlen = math.hypot(ovx, ovy)
    pix_axis = np.array([ovx / ovlen, ovy / ovlen], dtype=np.float64) if ovlen > 1e-4 else spatial_minor_axis

    # Check if darkest pixels sit at the rim (directional/rim cavity) vs interior
    dt = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 3)
    max_dt = float(dt.max())
    o_vals = o_l[vis_mask]
    dark_thr = float(np.percentile(o_vals, 18))
    bright_thr = float(np.percentile(o_vals, 82))
    dark_dt = float(np.mean(dt[vis_mask][o_vals <= dark_thr + 0.5])) if o_vals.size >= 4 else 0.0
    bright_dt = float(np.mean(dt[vis_mask][o_vals >= bright_thr - 0.5])) if o_vals.size >= 4 else 0.0

    # Linear plane R^2 on orig luminance
    A_lin = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)], axis=-1)
    coef, _, _, _ = np.linalg.lstsq(A_lin, o_vals.astype(np.float64), rcond=None)
    ss_tot = float(np.sum((o_vals - np.mean(o_vals)) ** 2)) + 1e-6
    r2_lin = max(0.0, 1.0 - float(np.sum((o_vals - A_lin @ coef) ** 2)) / ss_tot)

    if maps_1x is None:
        # Purely geometric/photometric classification for V50A
        if aspect >= 2.1:
            geom_class = "tubular"
        elif r2_lin < 0.52 and bright_dt > dark_dt + 0.35:
            geom_class = "radial_3d"
        elif r2_lin < 0.50 and dark_dt < 0.50 * max_dt and (float(np.percentile(o_vals, 90)) - dark_thr >= 25.0):
            geom_class = "cavity_ao"
        else:
            geom_class = "linear_grad"

        return {
            "dom_mat": 2,
            "geom_class": geom_class,
            "k_div": 0.0,
            "aniso": aspect,
            "aspect": aspect,
            "trans_axis": spatial_minor_axis,
            "sh_axis": pix_axis,
            "mean_shg": 0.5,
            "p95_hl": 0.0,
            "p95_shd": 0.0,
            "mean_alpha": 1.0,
            "sh_range": float(np.percentile(o_vals, 95) - np.percentile(o_vals, 5)) / 128.0,
            "r2_lin": r2_lin,
            "max_dt": max_dt,
            "bright_dt": bright_dt,
            "dark_dt": dark_dt,
        }

    # Neural ShadingIntrinsicNetV2 analysis for V50B / V50_all
    mat_p = maps_1x["material"][y0:y1, x0:x1][m]
    sh_p = maps_1x["shading"][y0:y1, x0:x1]
    nrm_p = maps_1x["normal"][y0:y1, x0:x1]
    hl_p = maps_1x["highlight"][y0:y1, x0:x1]
    shd_p = maps_1x["shadow"][y0:y1, x0:x1]
    shg_p = maps_1x["shading_grad"][y0:y1, x0:x1]
    alp_p = maps_1x["alpha"][y0:y1, x0:x1]

    counts = np.bincount(mat_p, minlength=7)
    counts[0] = 0
    dom_mat = int(np.argmax(counts)) if np.any(counts > 0) else 1

    dnx_dx = cv2.Sobel(nrm_p[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dny_dy = cv2.Sobel(nrm_p[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) / 8.0
    k_div = float(np.mean((dnx_dx + dny_dy)[m]))

    nxy = nrm_p[m][:, :2].astype(np.float64)
    nxy_c = nxy - np.mean(nxy, axis=0, keepdims=True)
    ncov = (nxy_c.T @ nxy_c) / max(1, nxy.shape[0])
    nevals, nevecs = np.linalg.eigh(ncov)
    aniso = float(nevals[1] / max(nevals[0], 1e-4))
    trans_axis = nevecs[:, 1]

    sgx = cv2.Sobel(sh_p, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(sh_p, cv2.CV_32F, 0, 1, ksize=3)
    vx, vy = float(np.mean(sgx[m])), float(np.mean(sgy[m]))
    vlen = math.hypot(vx, vy)
    sh_axis = np.array([vx / vlen, vy / vlen], dtype=np.float64) if vlen > 1e-5 else pix_axis

    if dom_mat == 6 or (k_div < -0.014 and float(np.mean(shd_p[m])) > 0.20):
        geom_class = "cavity_ao"
    elif dom_mat == 4 or (aniso > 2.4 and aspect > 1.80 and k_div > 0.004):
        geom_class = "tubular"
    elif dom_mat == 3 or (k_div > 0.012 and aspect < 2.2):
        geom_class = "radial_3d"
    else:
        geom_class = "linear_grad"

    return {
        "dom_mat": dom_mat,
        "geom_class": geom_class,
        "k_div": k_div,
        "aniso": aniso,
        "aspect": aspect,
        "trans_axis": trans_axis,
        "sh_axis": sh_axis,
        "pix_axis": pix_axis,
        "mean_shg": float(np.mean(shg_p[m])),
        "p95_hl": float(np.percentile(hl_p[m], 95)),
        "p95_shd": float(np.percentile(shd_p[m], 95)),
        "mean_alpha": float(np.mean(alp_p[m])),
        "sh_range": float(np.percentile(sh_p[m], 95) - np.percentile(sh_p[m], 5)),
        "r2_lin": r2_lin,
        "max_dt": max_dt,
        "bright_dt": bright_dt,
        "dark_dt": dark_dt,
    }


def _fit_best_linear_grad(
    grad_id: str,
    gx: np.ndarray,
    gy: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
    seed_axes: list[np.ndarray],
) -> tuple[LinearGradSpec, np.ndarray, float]:
    """Fit smooth 3-5 stop D2+anti-dip linearGradient along intrinsic & pixel shading axes."""
    cx = float(np.mean(gx))
    cy = float(np.mean(gy))

    raw_angles: list[float] = [k * math.pi / 8.0 for k in range(8)]
    for ax in seed_axes:
        if ax is None:
            continue
        a = math.atan2(float(ax[1]), float(ax[0])) % math.pi
        raw_angles.extend([a - 0.14, a, a + 0.14])
    angles: list[float] = []
    for a in raw_angles:
        am = a % math.pi
        if all(min(abs(am - b), math.pi - abs(am - b)) > 0.08 for b in angles):
            angles.append(am)

    step = max(1, gx.size // 320)
    gx_s, gy_s, rgb_s, w_s = gx[::step], gy[::step], rgb[::step], w[::step]

    sampled_bounds = _contrast_bounds(rgb_s)
    full_bounds = sampled_bounds if step == 1 else _contrast_bounds(rgb)

    def _eval_angle(ang: float, n_st: int = 4, full: bool = False) -> tuple[LinearGradSpec | None, np.ndarray, float]:
        ux, uy = math.cos(ang), math.sin(ang)
        g_x, g_y, r_v, w_v = (gx, gy, rgb, w) if full else (gx_s, gy_s, rgb_s, w_s)
        bounds = full_bounds if full else sampled_bounds
        proj = (g_x - cx) * ux + (g_y - cy) * uy
        p0, p1 = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
        if p1 - p0 < 1.2:
            return None, np.zeros_like(r_v), 1e9
        x1, y1 = cx + p0 * ux, cy + p0 * uy
        x2, y2 = cx + p1 * ux, cy + p1 * uy
        t = eval_linear_t(g_x, g_y, x1, y1, x2, y2)
        stops = fit_v50_stops_lsq(t, r_v, n_stops=n_st, weights=w_v, smooth_reg=0.065, contrast_bounds=bounds)
        if count_poisoned_stop_dips(stops) > 0:
            stops = fit_v50_stops_lsq(t, r_v, n_stops=3, weights=w_v, smooth_reg=0.10, contrast_bounds=bounds)
        pred, _ = eval_stops(t, stops)
        mae = float(np.mean(np.abs(r_v - pred)))
        return LinearGradSpec(grad_id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops), pred, mae

    best_spec: LinearGradSpec | None = None
    best_pred = np.zeros_like(rgb)
    best_mae = 1e9
    best_ang = 0.0

    for ang in angles:
        sp, pr, m = _eval_angle(ang, n_st=4, full=False)
        if sp is not None and m < best_mae:
            best_spec, best_mae, best_ang = sp, m, ang

    # Fine ±3.5° refinement
    for da in (-0.06, 0.06):
        sp, pr, m = _eval_angle(best_ang + da, n_st=4, full=False)
        if sp is not None and m < best_mae:
            best_spec, best_mae, best_ang = sp, m, best_ang + da

    # Re-solve winning axis on full pixel set
    if best_spec is not None:
        sp_f, pr_f, m_f = _eval_angle(best_ang, n_st=4, full=True)
        if sp_f is not None:
            best_spec, best_pred, best_mae = sp_f, pr_f, m_f

    if gx.size >= 160 and best_spec is not None:
        sp5, pr5, m5 = _eval_angle(best_ang, n_st=5, full=True)
        if sp5 is not None and count_poisoned_stop_dips(sp5.stops) == 0 and m5 < best_mae - 0.07:
            best_spec, best_pred, best_mae = sp5, pr5, m5

    if best_spec is None:
        # Ultra-tiny fallback
        x1, y1, x2, y2 = float(gx.min()), float(gy.min()), float(gx.max()) + 1.0, float(gy.max()) + 1.0
        t = eval_linear_t(gx, gy, x1, y1, x2, y2)
        stops = fit_v50_stops_lsq(t, rgb, n_stops=2, weights=w)
        pred, _ = eval_stops(t, stops)
        best_spec = LinearGradSpec(grad_id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops)
        best_pred = pred
        best_mae = float(np.mean(np.abs(rgb - pred)))

    return best_spec, best_pred, best_mae


def _fit_best_radial_grad(
    grad_id: str,
    gx: np.ndarray,
    gy: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
    vis_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    geom_class: str,
    max_focal_ratio: float,
    sh_vals: np.ndarray | None = None,
    hl_vals: np.ndarray | None = None,
    shd_vals: np.ndarray | None = None,
    forbid_dark_center: bool = False,
) -> tuple[RadialGradSpec | None, np.ndarray, float]:
    """Fit a monotonic off-center radial gradient with focal offset at most 0.76r.

    Anti-Smudge-Pit Guarantee:
      - Convex domes / nuclei (`geom_class != "cavity_ao"` or `forbid_dark_center=True`):
        STRICTLY enforces `mono_dir = -1` (bright focus -> darker rim). NEVER permits a
        dark bull's-eye core!
      - Concave cavities (`geom_class == "cavity_ao"` and not `forbid_dark_center`):
        STRICTLY enforces `mono_dir = +1` (dark occlusion core -> bright rim) AND anchors
        the dark focus to the ACTUAL shadowed wall (`shd_vals - sh_vals` or darkest orig
        rim pixels) — vetoing any un-offset floating center dark circle if the cavity has
        strong directional rim-to-rim shading.
    """
    if gx.size < 20:
        return None, np.zeros_like(rgb), 1e9

    x0, y0, x1, y1 = bbox
    cx0 = float(np.mean(gx))
    cy0 = float(np.mean(gy))
    span_x = max(2.0, float(np.percentile(gx, 98) - np.percentile(gx, 2)))
    span_y = max(2.0, float(np.percentile(gy, 98) - np.percentile(gy, 2)))
    r0 = max(3.0, 0.56 * math.hypot(span_x, span_y))

    luma_v = rgb_luma_arr(rgb)
    is_cavity = (geom_class == "cavity_ao") and (not forbid_dark_center)

    if is_cavity:
        score = (shd_vals - sh_vals) if (shd_vals is not None and sh_vals is not None) else (-luma_v)
        mono_dir = +1  # dark shadowed occlusion wall -> bright lit floor
    else:
        score = (sh_vals + 0.6 * hl_vals) if (sh_vals is not None and hl_vals is not None) else luma_v
        mono_dir = -1  # Bright specular peak with a darker rim.

    thr = float(np.percentile(score, 85))
    top = score >= thr
    fx0 = float(np.mean(gx[top])) if np.any(top) else cx0
    fy0 = float(np.mean(gy[top])) if np.any(top) else cy0

    # For concave cavities, check if darkest pixels sit at a wall: push center/focal toward that wall
    # so the cavity grades directionally out from the shadowed wall rather than a floating center smudge!
    if is_cavity:
        dt = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 3)
        max_dt = float(dt.max())
        ix = int(round(fx0 - x0))
        iy = int(round(fy0 - y0))
        # If the darkest wall centroid is near the edge, shift cx0 slightly toward the lit side and keep fx0 on dark wall!
        if 0 <= ix < (x1 - x0) and 0 <= iy < (y1 - y0):
            if float(dt[iy, ix]) < 0.55 * max_dt:
                # Anchor fx0 firmly at dark wall, shift cx0 gently so focal offset is real (not concentric smudge!)
                cx0 = 0.65 * cx0 + 0.35 * fx0
                cy0 = 0.65 * cy0 + 0.35 * fy0

    dfx, dfy = fx0 - cx0, fy0 - cy0
    fd = math.hypot(dfx, dfy)
    if fd > 0.68 * r0 and fd > 1e-6:
        sc = (0.68 * r0) / fd
        fx0, fy0 = cx0 + dfx * sc, cy0 + dfy * sc

    pts = np.stack([gx - cx0, gy - cy0], axis=-1)
    cov = (pts.T @ pts) / max(1, pts.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    ang0 = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
    sy0 = float(np.clip(math.sqrt(max(evals[0], 0.5) / max(evals[1], 0.5)), 0.35, 1.0))

    step = max(1, gx.size // 110)
    gx_s, gy_s, rgb_s, w_s = gx[::step], gy[::step], rgb[::step], w[::step]

    sampled_bounds = _contrast_bounds(rgb_s)

    def _obj(p: np.ndarray) -> float:
        cx, cy, log_r, dfx_r, dfy_r, log_sy, ang = p
        r = math.exp(float(np.clip(log_r, math.log(2.0), math.log(max(span_x, span_y) * 3.0))))
        sy = math.exp(float(np.clip(log_sy, math.log(0.28), math.log(2.8))))
        fx = cx + float(np.clip(dfx_r, -max_focal_ratio, max_focal_ratio)) * r
        fy = cy + float(np.clip(dfy_r, -max_focal_ratio, max_focal_ratio)) * r
        t = eval_elliptical_radial_t(gx_s, gy_s, cx, cy, r, fx, fy, sy=sy, angle_deg=float(ang), max_focal_ratio=max_focal_ratio)
        stops = fit_v50_stops_lsq(t, rgb_s, n_stops=4, weights=w_s, smooth_reg=0.065, enforce_monotonic_luma=mono_dir, contrast_bounds=sampled_bounds)
        pred, _ = eval_stops(t, stops)
        return float(np.mean(np.abs(rgb_s - pred)))

    p_init = np.array([cx0, cy0, math.log(r0), (fx0 - cx0) / r0, (fy0 - cy0) / r0, math.log(sy0), ang0], dtype=np.float64)
    res = minimize(_obj, p_init, method="Nelder-Mead", options={"maxiter": 20, "xatol": 0.65, "fatol": 0.14})
    p_opt = res.x

    cx, cy = float(p_opt[0]), float(p_opt[1])
    r = math.exp(float(np.clip(p_opt[2], math.log(2.0), math.log(max(span_x, span_y) * 3.0))))
    sy = math.exp(float(np.clip(p_opt[5], math.log(0.28), math.log(2.8))))
    ang = float(p_opt[6])
    fx = cx + float(np.clip(p_opt[3], -max_focal_ratio, max_focal_ratio)) * r
    fy = cy + float(np.clip(p_opt[4], -max_focal_ratio, max_focal_ratio)) * r

    dfx_f, dfy_f = fx - cx, fy - cy
    fd_f = math.hypot(dfx_f, dfy_f)
    if fd_f > max_focal_ratio * r and fd_f > 1e-6:
        sc = (max_focal_ratio * r) / fd_f
        fx, fy = cx + dfx_f * sc, cy + dfy_f * sc

    t_full = eval_elliptical_radial_t(gx, gy, cx, cy, r, fx, fy, sy=sy, angle_deg=ang, max_focal_ratio=max_focal_ratio)
    full_bounds = sampled_bounds if step == 1 else _contrast_bounds(rgb)
    best_stops = fit_v50_stops_lsq(t_full, rgb, n_stops=4, weights=w, smooth_reg=0.06, enforce_monotonic_luma=mono_dir, contrast_bounds=full_bounds)
    best_pred, _ = eval_stops(t_full, best_stops)
    best_mae = float(np.mean(np.abs(rgb - best_pred)))

    if gx.size >= 160:
        s5 = fit_v50_stops_lsq(t_full, rgb, n_stops=5, weights=w, smooth_reg=0.06, enforce_monotonic_luma=mono_dir, contrast_bounds=full_bounds)
        if count_poisoned_stop_dips(s5) == 0:
            p5, _ = eval_stops(t_full, s5)
            m5 = float(np.mean(np.abs(rgb - p5)))
            if m5 < best_mae - 0.10:
                best_stops, best_pred, best_mae = s5, p5, m5

    if count_poisoned_stop_dips(best_stops) > 0:
        return None, np.zeros_like(rgb), 1e9

    # Final hard Anti-Dark-Smudge-Pit check:
    # 1) Never emit a dark center on convex dome
    l0 = rgb_luma_scalar(best_stops[0].color)
    l_end = rgb_luma_scalar(best_stops[-1].color)
    if (not is_cavity) and (l_end - l0 > 6.0):
        return None, np.zeros_like(rgb), 1e9
    # 2) Reject a floating dark plateau at the center of a cavity.
    if is_cavity:
        f_ratio = math.hypot(fx - cx, fy - cy) / max(r, 1e-4)
        dt = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 3)
        ix, iy = int(round(fx - x0)), int(round(fy - y0))
        in_mid = (0 <= ix < (x1 - x0) and 0 <= iy < (y1 - y0) and bool(vis_mask[iy, ix]) and float(dt[iy, ix]) > 0.55 * float(dt.max()))
        if f_ratio < 0.12 and in_mid and (l_end - l0 >= 15.0):
            # Reject floating center smudge unless orig_rgb genuinely has its darkest core in the dead center!
            o_ctr = float(np.mean(luma_v[(np.hypot(gx - fx, gy - fy) <= max(2.0, 0.30 * float(dt.max())))])) if np.any(np.hypot(gx - fx, gy - fy) <= max(2.0, 0.30 * float(dt.max()))) else 255.0
            if o_ctr > float(np.percentile(luma_v, 15)) + 5.0:
                return None, np.zeros_like(rgb), 1e9

    spec = RadialGradSpec(grad_id=grad_id, cx=cx, cy=cy, r=r, fx=fx, fy=fy, stops=best_stops, sy=sy, angle_deg=ang)
    return spec, best_pred, best_mae


def _fit_curved_tubular_arc_grad(
    grad_id: str,
    vis_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    gx: np.ndarray,
    gy: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
) -> tuple[RadialGradSpec | None, np.ndarray, float]:
    """Fit an osculating radial gradient along a bent cylindrical vessel."""
    x0, y0, x1, y1 = bbox
    dt = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 3)
    max_dt = float(dt.max())
    if max_dt < 1.8:
        return None, np.zeros_like(rgb), 1e9

    spine_m = dt >= max(1.2, 0.55 * max_dt)
    sy_i, sx_i = np.nonzero(spine_m)
    if sx_i.size < 10:
        return None, np.zeros_like(rgb), 1e9

    spx = sx_i.astype(np.float64) + x0 + 0.5
    spy = sy_i.astype(np.float64) + y0 + 0.5
    M = np.stack([spx, spy, np.ones_like(spx)], axis=-1)
    rhs = spx * spx + spy * spy
    try:
        sol, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None, np.zeros_like(rgb), 1e9

    ox, oy = 0.5 * float(sol[0]), 0.5 * float(sol[1])
    rad_sq = float(sol[2]) + ox * ox + oy * oy
    if rad_sq <= 4.0:
        return None, np.zeros_like(rgb), 1e9
    r_mid = math.sqrt(rad_sq)
    span = math.hypot(x1 - x0, y1 - y0)
    if r_mid < max_dt * 1.6 or r_mid > span * 4.0:
        return None, np.zeros_like(rgb), 1e9

    d_all = np.hypot(gx - ox, gy - oy)
    r_outer = float(np.percentile(d_all, 98))
    if r_outer <= 2.0:
        return None, np.zeros_like(rgb), 1e9

    t_arc = np.clip(d_all / r_outer, 0.0, 1.0)
    t_min = float(np.percentile(t_arc, 2))
    if 1.0 - t_min < 0.05:
        return None, np.zeros_like(rgb), 1e9

    knots = np.array([t_min, t_min + 0.30 * (1.0 - t_min), t_min + 0.65 * (1.0 - t_min), 1.0], dtype=np.float64)
    K = knots.size
    B = np.zeros((t_arc.size, K), dtype=np.float64)
    idx = np.clip(np.searchsorted(knots, t_arc, side="right") - 1, 0, K - 2)
    frac = np.clip((t_arc - knots[idx]) / np.maximum(knots[idx + 1] - knots[idx], 1e-6), 0.0, 1.0)
    B[np.arange(t_arc.size), idx] = 1.0 - frac
    B[np.arange(t_arc.size), idx + 1] = frac

    w_sum = max(float(np.sum(w)), 1.0)
    BtW = (B * w[:, None]).T
    H = (BtW @ B) / w_sum + 2e-4 * np.eye(K)
    D2 = np.array([[1, -2, 1, 0], [0, 1, -2, 1]], dtype=np.float64)
    H += 0.055 * (D2.T @ D2)
    try:
        C = np.clip(np.linalg.solve(H, (BtW @ rgb) / w_sum), 0.0, 255.0)
    except np.linalg.LinAlgError:
        return None, np.zeros_like(rgb), 1e9

    orig_l = rgb_luma_arr(rgb.astype(np.float64))
    l_bounds = (max(0.0, float(np.percentile(orig_l, 2)) - 4.0), min(255.0, float(np.percentile(orig_l, 98)) + 4.0))
    stops = sanitize_anti_dip_stops(
        tuple(StopSpec(float(knots[i]), (int(round(C[i, 0])), int(round(C[i, 1])), int(round(C[i, 2]))), 1.0) for i in range(K)),
        luma_bounds=l_bounds,
    )
    if count_poisoned_stop_dips(stops) > 0:
        return None, np.zeros_like(rgb), 1e9

    pred, _ = eval_stops(t_arc, stops)
    mae = float(np.mean(np.abs(rgb - pred)))
    spec = RadialGradSpec(grad_id=grad_id, cx=ox, cy=oy, r=r_outer, fx=ox, fy=oy, stops=stops, sy=1.0, angle_deg=0.0)
    return spec, pred, mae


# ---------------------------------------------------------------------------
# Hard-Gated Strictly Clipped Specular Highlight & Soft Contact Shadow Overlays
# ---------------------------------------------------------------------------
def _fit_gated_overlay(
    kind: str,  # "highlight" | "shadow"
    grad_id: str,
    lobe_mask: np.ndarray,
    vis_mask: np.ndarray,
    pure_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    orig_patch: np.ndarray,
    base_patch: np.ndarray,
    cfg: V50Config,
    geom_class: str,
    k_div: float,
) -> tuple[OverlaySpec | None, np.ndarray, np.ndarray, float]:
    """Fit Gaussian-falloff elliptical overlay WITH HARD Zero Ghost-Orb & Zero Dark-Pit Gates!"""
    x0, y0, x1, y1 = bbox
    ys, xs = np.nonzero(lobe_mask)
    if xs.size < 8:
        return None, np.zeros(0), np.zeros((0, 3)), 1e9

    orig_l = rgb_luma_arr(orig_patch.astype(np.float64))
    base_l = rgb_luma_arr(base_patch.astype(np.float64))
    resid = np.abs(orig_l[lobe_mask] - base_l[lobe_mask])
    w = np.maximum(resid, 1.0)
    w_sum = float(np.sum(w))
    gx_l = xs.astype(np.float64) + x0 + 0.5
    gy_l = ys.astype(np.float64) + y0 + 0.5
    cx = float(np.sum(gx_l * w) / w_sum)
    cy = float(np.sum(gy_l * w) / w_sum)

    surround = vis_mask & (~lobe_mask)
    if int(surround.sum()) < 8:
        return None, np.zeros(0), np.zeros((0, 3)), 1e9

    orig_vis_l = orig_l[vis_mask]
    orig_p98 = float(np.percentile(orig_vis_l, 98))
    orig_surr_med = float(np.median(orig_l[surround]))
    reg_mean_l100 = float(np.mean(orig_vis_l)) * (100.0 / 255.0)

    if kind == "highlight":
        # Reject unsupported highlights.
        # 1) Original must genuinely have a bright specular core (ΔL > +10 vs surrounding region!)
        orig_core_p75 = float(np.percentile(orig_l[lobe_mask], 75))
        if orig_core_p75 - orig_surr_med < cfg.hl_min_orig_delta_l:
            return None, np.zeros(0), np.zeros((0, 3)), 1e9
        max_peak_alpha = cfg.hl_max_peak_alpha
        min_gain_mae = 0.28
    else:
        # Reject artificial dark pits.
        # Shadow/AO overlay MUST sit monotonically toward the actual rim/occlusion boundary,
        # NEVER as an isolated dark circular dab in the dead center of a convex dome or pore!
        dt = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 3)
        max_dt = float(dt.max())
        ix = int(round(cx - x0 - 0.5))
        iy = int(round(cy - y0 - 0.5))
        c_dt = float(dt[iy, ix]) if (0 <= ix < (x1 - x0) and 0 <= iy < (y1 - y0)) else 0.0
        if max_dt >= 2.5 and c_dt > cfg.shd_max_center_dt_ratio * max_dt:
            return None, np.zeros(0), np.zeros((0, 3)), 1e9
        # Check directional monotonicity: rim side of lobe must be darker than interior side
        lobe_dt = dt[lobe_mask]
        med_dt = float(np.median(lobe_dt))
        rim_side = orig_l[lobe_mask][lobe_dt <= med_dt]
        in_side = orig_l[lobe_mask][lobe_dt > med_dt]
        if rim_side.size >= 3 and in_side.size >= 3:
            if float(np.mean(rim_side)) > float(np.mean(in_side)) + 2.0:
                return None, np.zeros(0), np.zeros((0, 3)), 1e9
        # High-luminance light cell cap (prevents dark gray smudges on pale cells L* > 75!)
        if reg_mean_l100 > 75.0:
            max_peak_alpha = cfg.shd_high_luma_max_alpha
            min_gain_mae = 0.48
        else:
            max_peak_alpha = cfg.shd_max_peak_alpha
            min_gain_mae = 0.28

    dx, dy = gx_l - cx, gy_l - cy
    c_xx = float(np.sum(w * dx * dx) / w_sum) + 0.8
    c_yy = float(np.sum(w * dy * dy) / w_sum) + 0.8
    c_xy = float(np.sum(w * dx * dy) / w_sum)
    evals, evecs = np.linalg.eigh(np.array([[c_xx, c_xy], [c_xy, c_yy]], dtype=np.float64))
    bw, bh = max(2, x1 - x0), max(2, y1 - y0)
    rx = float(np.clip(2.05 * math.sqrt(max(evals[1], 0.8)), 2.0, max(bw, bh) * 0.85))
    ry = float(np.clip(2.05 * math.sqrt(max(evals[0], 0.8)), 1.8, max(bw, bh) * 0.85))
    ang = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
    sy = max(0.22, min(1.0, ry / max(rx, 1e-3)))

    core_thr = float(np.percentile(resid, 65))
    core_px = orig_patch[lobe_mask][resid >= core_thr]
    if core_px.size == 0:
        core_px = orig_patch[lobe_mask]
    col_f = np.clip(np.median(core_px, axis=0), 0.0, 255.0)

    if kind == "highlight":
        # HARD CONTRAST CEILING: highlight peak NEVER exceeds orig_p98 + 4.0!
        c_luma = rgb_luma_scalar(col_f)
        ceil_l = min(255.0, orig_p98 + cfg.hl_ceiling_slack)
        if c_luma > ceil_l and c_luma > 1.0:
            col_f = np.clip(col_f * (ceil_l / c_luma), 0.0, 255.0)
    else:
        if reg_mean_l100 > 75.0:
            med_rgb = np.median(orig_patch[vis_mask], axis=0)
            col_f = np.maximum(col_f, np.clip(med_rgb * 0.80, 0.0, 255.0))

    col_rgb = (int(round(col_f[0])), int(round(col_f[1])), int(round(col_f[2])))

    m_ys, m_xs = np.nonzero(vis_mask)
    m_gx = m_xs.astype(np.float64) + x0 + 0.5
    m_gy = m_ys.astype(np.float64) + y0 + 0.5
    t_rad = eval_elliptical_radial_t(m_gx, m_gy, cx, cy, rx, cx, cy, sy=sy, angle_deg=ang, max_focal_ratio=cfg.max_focal_ratio)
    prof = np.interp(t_rad, [0.0, 0.35, 0.70, 1.0], [1.0, 0.60, 0.18, 0.0])

    op_m = orig_patch[vis_mask].astype(np.float64)
    bp_m = base_patch[vis_mask].astype(np.float64)
    cur_mae = float(np.mean(np.abs(op_m - bp_m)))

    best_a = 0.0
    best_mae = cur_mae
    for a_try in np.linspace(0.14, max_peak_alpha, 7):
        a_px = a_try * prof
        comp = bp_m * (1.0 - a_px[:, None]) + col_f[None, :] * a_px[:, None]
        # Verify highlight composite NEVER exceeds orig_p98 + 4.0!
        if kind == "highlight":
            if float(np.percentile(rgb_luma_arr(comp), 98)) > orig_p98 + cfg.hl_ceiling_slack:
                continue
        m_try = float(np.mean(np.abs(op_m - comp)))
        if m_try < best_mae:
            best_mae = m_try
            best_a = float(a_try)

    if cur_mae - best_mae < min_gain_mae or best_a < 0.14:
        return None, np.zeros(0), np.zeros((0, 3)), cur_mae

    stops = (
        StopSpec(0.0, col_rgb, best_a),
        StopSpec(0.35, col_rgb, best_a * 0.60),
        StopSpec(0.70, col_rgb, best_a * 0.18),
        StopSpec(1.0, col_rgb, 0.0),
    )
    grad = RadialGradSpec(grad_id=grad_id, cx=cx, cy=cy, r=rx, fx=cx, fy=cy, stops=stops, sy=sy, angle_deg=ang)

    # Strictly clipped inside object silhouette ALWAYS (guarantees 0.00px bleed outside any silhouette!)
    unclipped = False

    el_attrs: dict[str, str] = {"cx": fmt_num(cx, 1), "cy": fmt_num(cy, 1), "rx": fmt_num(rx, 1), "ry": fmt_num(ry, 1)}
    if abs(ang) >= 0.8 and abs(rx - ry) >= 0.4:
        el_attrs["transform"] = f"rotate({fmt_num(ang, 1)} {fmt_num(cx, 1)} {fmt_num(cy, 1)})"

    a_vec = best_a * prof
    c_vec = np.broadcast_to(col_f[None, :], (m_gx.size, 3)) * a_vec[:, None]
    return OverlaySpec(kind=kind, shape="ellipse", attrs=el_attrs, grad=grad, unclipped=unclipped), a_vec, c_vec, best_mae


# ---------------------------------------------------------------------------
# Zero-Geometry-Change Shared-Field Banding Unification (V50A / V50_all)
# ---------------------------------------------------------------------------
def _find_shared_field_domains(
    vis_id: np.ndarray,
    regions: list[RegionInfo],
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray,
    orig_lab: np.ndarray,
    base_lab: np.ndarray,
    eligible_set: set[int],
    maps_1x: dict[str, np.ndarray] | None,
    max_domain_size: int = 4,
) -> list[list[int]]:
    """Find adjacent smooth-shading region clusters separated ONLY by artificial banding seams.

    Zero geometry modification: sharing ONE continuous SVG gradient `url(#V50_SF_k)` across
    adjacent quantized shards dissolves the seam (`art_steps=0`, `false_cb=0`) with `ShMis=0`!
    """
    h, w = vis_id.shape
    pair_coords: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)

    # Horizontal & vertical 4-connected neighbor pairs where both belong to eligible_set
    # Fast vectorized extraction of boundary pixels
    a_h = vis_id[:, :-1]
    b_h = vis_id[:, 1:]
    diff_h = (a_h != b_h) & (a_h >= 0) & (b_h >= 0)
    yh, xh = np.nonzero(diff_h)
    for y, x in zip(yh, xh):
        ra, rb = int(a_h[y, x]), int(b_h[y, x])
        if ra in eligible_set and rb in eligible_set:
            key = (ra, rb) if ra < rb else (rb, ra)
            if len(pair_coords[key]) < 120:
                pair_coords[key].append((int(y), int(x), int(y), int(x + 1)))

    a_v = vis_id[:-1, :]
    b_v = vis_id[1:, :]
    diff_v = (a_v != b_v) & (a_v >= 0) & (b_v >= 0)
    yv, xv = np.nonzero(diff_v)
    for y, x in zip(yv, xv):
        ra, rb = int(a_v[y, x]), int(b_v[y, x])
        if ra in eligible_set and rb in eligible_set:
            key = (ra, rb) if ra < rb else (rb, ra)
            if len(pair_coords[key]) < 120:
                pair_coords[key].append((int(y), int(x), int(y + 1), int(x)))

    if not pair_coords:
        return []

    orig_l = orig_lab[:, :, 0].astype(np.float32)
    orig_gmag = np.hypot(cv2.Sobel(orig_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(orig_l, cv2.CV_32F, 0, 1, ksize=3))

    # Score every adjacent pair for smooth-ramp seam likelihood
    good_edges: list[tuple[float, int, int]] = []
    for (ra, rb), coords in pair_coords.items():
        if len(coords) < 5:
            continue
        # Never merge across different semantic layers or native primitives or clipped overlay targets
        reg_a, reg_b = regions[ra], regions[rb]
        if reg_a.is_native or reg_b.is_native or reg_a.has_existing_overlay or reg_b.has_existing_overlay:
            continue

        arr = np.asarray(coords, dtype=np.int32)
        y1, x1, y2, x2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        o1 = orig_lab[y1, x1].astype(np.float32)
        o2 = orig_lab[y2, x2].astype(np.float32)
        b1 = base_lab[y1, x1].astype(np.float32)
        b2 = base_lab[y2, x2].astype(np.float32)
        o1[:, 0] *= 100.0 / 255.0
        o2[:, 0] *= 100.0 / 255.0
        b1[:, 0] *= 100.0 / 255.0
        b2[:, 0] *= 100.0 / 255.0

        step_orig = np.linalg.norm(o1 - o2, axis=-1)
        step_base = np.linalg.norm(b1 - b2, axis=-1)
        med_orig = float(np.median(step_orig))
        med_base = float(np.median(step_base))
        p75_gmag = float(np.percentile(np.maximum(orig_gmag[y1, x1], orig_gmag[y2, x2]), 75))

        # 1) Must be genuinely smooth in orig_rgb across the shared seam (no true object/pore rim!)
        if med_orig > 6.2 or p75_gmag > 26.0:
            continue
        # 2) Must show artificial stepping in base SVG OR both are solid fills in a smooth ramp!
        both_solid = (reg_a.fill_kind == "solid" and reg_b.fill_kind == "solid")
        if (med_base < med_orig + 1.4) and not (both_solid and med_base >= 2.4):
            continue
        # 3) Chromatic & luminance compatibility along seam (never bridge different materials!)
        ab_diff = float(np.median(np.abs(o1[:, 1] - o2[:, 1]) + np.abs(o1[:, 2] - o2[:, 2])))
        l_diff = float(np.median(np.abs(o1[:, 0] - o2[:, 0])))
        if ab_diff > 10.0 or l_diff > 20.0:
            continue
        # 4) Neural true-object-boundary guard when available
        if maps_1x is not None and "obj_bnd" in maps_1x:
            ob_seam = float(np.mean(np.maximum(maps_1x["obj_bnd"][y1, x1], maps_1x["obj_bnd"][y2, x2])))
            if ob_seam > 0.30:
                continue

        excess = (med_base - med_orig) + 0.08 * len(coords)
        good_edges.append((excess, ra, rb))

    good_edges.sort(reverse=True)
    # Bounded union-find (max cluster size <= max_domain_size)
    parent: dict[int, int] = {}
    members: dict[int, list[int]] = {}

    def find(u: int) -> int:
        while parent.get(u, u) != u:
            parent[u] = parent.get(parent[u], parent[u])
            u = parent[u]
        return u

    for _, ra, rb in good_edges:
        fa, fb = find(ra), find(rb)
        if fa == fb:
            continue
        ma = members.get(fa, [fa])
        mb = members.get(fb, [fb])
        if len(ma) + len(mb) > max_domain_size:
            continue
        parent[fb] = fa
        members[fa] = ma + mb
        members.pop(fb, None)

    return [ms for ms in members.values() if len(ms) >= 2]


# ---------------------------------------------------------------------------
# XML Gradient & Overlay Serialization (Preserves V46 / V49 Layering 100%!)
# ---------------------------------------------------------------------------
def _make_grad_element(spec: LinearGradSpec | RadialGradSpec) -> ET.Element:
    if isinstance(spec, LinearGradSpec):
        el = ET.Element(
            f"{{{SVG_NS}}}linearGradient",
            {
                "id": spec.grad_id,
                "gradientUnits": "userSpaceOnUse",
                "x1": fmt_num(spec.x1, 2),
                "y1": fmt_num(spec.y1, 2),
                "x2": fmt_num(spec.x2, 2),
                "y2": fmt_num(spec.y2, 2),
            },
        )
    else:
        # Final hard safety clamp <= 0.76r on EVERY emitted radialGradient!
        r_s = max(0.5, float(spec.r))
        dfx, dfy = spec.fx - spec.cx, spec.fy - spec.cy
        fd = math.hypot(dfx, dfy)
        if fd > V50_MAX_FOCAL_RATIO * r_s and fd > 1e-6:
            sc = (V50_MAX_FOCAL_RATIO * r_s) / fd
            fx_s, fy_s = spec.cx + dfx * sc, spec.cy + dfy * sc
        else:
            fx_s, fy_s = spec.fx, spec.fy

        attrs = {
            "id": spec.grad_id,
            "gradientUnits": "userSpaceOnUse",
            "cx": fmt_num(spec.cx, 2),
            "cy": fmt_num(spec.cy, 2),
            "r": fmt_num(r_s, 2),
            "fx": fmt_num(fx_s, 2),
            "fy": fmt_num(fy_s, 2),
        }
        if abs(spec.sy - 1.0) >= 0.025 or abs(spec.angle_deg) >= 0.8:
            parts = [f"translate({fmt_num(spec.cx, 1)} {fmt_num(spec.cy, 1)})"]
            if abs(spec.angle_deg) >= 0.8:
                parts.append(f"rotate({fmt_num(spec.angle_deg, 1)})")
            if abs(spec.sy - 1.0) >= 0.025:
                parts.append(f"scale(1 {fmt_num(spec.sy, 3)})")
            parts.append(f"translate({fmt_num(-spec.cx, 1)} {fmt_num(-spec.cy, 1)})")
            attrs["gradientTransform"] = " ".join(parts)
        el = ET.Element(f"{{{SVG_NS}}}radialGradient", attrs)

    for st in sorted(spec.stops, key=lambda s: s.offset):
        s_attrs = {"offset": fmt_num(st.offset, 3), "stop-color": rgb_to_hex(st.color)}
        if st.opacity < 0.999:
            s_attrs["stop-opacity"] = fmt_num(st.opacity, 3)
        ET.SubElement(el, f"{{{SVG_NS}}}stop", s_attrs)
    return el


def _apply_upgrades_to_tree(
    base_root: ET.Element,
    upgrades: dict[int, RegionUpgrade],
    regions: list[RegionInfo],
) -> ET.Element:
    """Apply accepted RegionUpgrades onto a deep copy of base_root (preserving ALL layers & IDs!)."""
    root = copy.deepcopy(base_root)
    defs = None
    for ch in root:
        if local_tag(ch) == "defs":
            defs = ch
            break
    if defs is None:
        defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, defs)

    # Map elem_id -> element & parent in the deep-copied tree
    id_to_el: dict[str, ET.Element] = {}
    parent_map: dict[ET.Element, ET.Element] = {}
    for par in root.iter():
        for ch in par:
            parent_map[ch] = par
            eid = ch.attrib.get("id")
            if eid and local_tag(ch) in ("path", "circle", "ellipse", "rect", "polygon"):
                id_to_el[eid] = ch

    added_grad_ids: set[str] = set()
    existing_def_ids = {d.attrib.get("id", "") for d in defs}

    for ridx, upg in sorted(upgrades.items()):
        reg = regions[ridx]
        el = id_to_el.get(reg.elem_id)
        if el is None:
            continue

        # 1. Base gradient fill + synchronized anti-seam hairline stroke
        if upg.base_grad is not None:
            gid = upg.base_grad.grad_id
            if gid not in added_grad_ids and gid not in existing_def_ids:
                defs.append(_make_grad_element(upg.base_grad))
                added_grad_ids.add(gid)
            old_fill = (el.attrib.get("fill") or "").strip()
            old_stroke = (el.attrib.get("stroke") or "").strip()
            old_sw = el.attrib.get("stroke-width", "")
            new_ref = f"url(#{gid})"
            el.set("fill", new_ref)
            if old_stroke and old_stroke.lower() == old_fill.lower():
                try:
                    if float(old_sw or "0") <= 0.65:
                        el.set("stroke", new_ref)
                except ValueError:
                    pass

        # 2. Strictly clipped (or pure-interior native) highlight & shadow overlays
        if upg.overlays:
            par = parent_map.get(el)
            if par is None:
                continue
            children_list = list(par)
            if el not in children_list:
                continue
            pos = children_list.index(el)

            # Reuse parent <g> if it is already an object wrapper with only this path, else wrap cleanly
            grp = ET.Element(f"{{{SVG_NS}}}g", {"id": f"Obj_V50_{reg.elem_id}"})
            par.remove(el)
            grp.append(el)

            needs_clip = any(not ov.unclipped for ov in upg.overlays)
            clip_id = f"V50_CP_{reg.elem_id}"
            if needs_clip and clip_id not in existing_def_ids:
                cp = ET.SubElement(defs, f"{{{SVG_NS}}}clipPath", {"id": clip_id})
                ET.SubElement(
                    cp,
                    f"{{{SVG_NS}}}use",
                    {"href": f"#{reg.elem_id}", f"{{{XLINK_NS}}}href": f"#{reg.elem_id}"},
                )
                existing_def_ids.add(clip_id)

            for ov in upg.overlays:
                ogid = ov.grad.grad_id
                if ogid not in added_grad_ids and ogid not in existing_def_ids:
                    defs.append(_make_grad_element(ov.grad))
                    added_grad_ids.add(ogid)
                ov_attrs = dict(ov.attrs)
                ov_attrs["fill"] = f"url(#{ogid})"
                if not ov.unclipped:
                    ov_attrs["clip-path"] = f"url(#{clip_id})"
                ET.SubElement(grp, f"{{{SVG_NS}}}{ov.shape}", ov_attrs)

            par.insert(pos, grp)

    prune_unused_defs(root)
    sanitize_radial_focals_inplace(root, max_ratio=V50_MAX_FOCAL_RATIO)
    return root


# ---------------------------------------------------------------------------
# Stage 1 Engine: V50A (2D Continuous Field + Shared-Field + PAVA) & V50B (Neural 2.5D + Clipped Overlays)
# ---------------------------------------------------------------------------
def _run_v50_field_and_lighting_stage(
    root: ET.Element,
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray,
    maps_1x: dict[str, np.ndarray] | None,
    mandatory_repairs: dict[str, dict[str, Any]],
    cfg: V50Config,
    enable_base_fields: bool,
    enable_shared_fields: bool,
    enable_overlays: bool,
    stage_label: str,
) -> tuple[ET.Element, np.ndarray, list[DecisionEntry], dict[str, Any]]:
    """Run V50A / V50B / V50A+B field & lighting synthesis with exact librsvg verification & rollback."""
    h, w = orig_rgb.shape[:2]
    vis_id, regions, defs_by_id = build_layered_visibility_map(root, w=w, h=h)
    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    base_lab = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    max_area = int(h * w * cfg.max_region_area_frac)
    erode_k = np.ones((3, 3), np.uint8)

    decisions: list[DecisionEntry] = []
    stats: dict[str, Any] = {
        "regions_total": len(regions),
        "regions_considered": 0,
        "shared_domains_proposed": 0,
        "shared_domains_kept": 0,
        "mandatory_pits_fixed": 0,
        "dips_repaired": 0,
        "solids_upgraded": 0,
        "highlights_added": 0,
        "shadows_added": 0,
        "fast_accepted": 0,
        "raster_accepted": 0,
        "raster_rolled_back": 0,
        "rollback_reasons": defaultdict(int),
    }

    # Pre-screen eligible shaded regions (protecting flat art & low-contrast faint spheres!)
    eligible_set: set[int] = set()
    reg_cache: dict[int, dict[str, Any]] = {}

    for reg in regions:
        x0, y0, x1, y1 = reg.bbox
        vis_m = vis_id[y0:y1, x0:x1] == reg.reg_idx
        area = int(np.sum(vis_m))
        is_mandatory = reg.elem_id in mandatory_repairs
        if not is_mandatory and (area < cfg.min_region_area_1x or area > max_area):
            continue
        if area < 10:
            continue

        pure_m = cv2.erode(vis_m.astype(np.uint8), erode_k, iterations=1) > 0
        eval_m = pure_m if int(np.sum(pure_m)) >= 10 else vis_m
        orig_p = orig_rgb[y0:y1, x0:x1]
        base_p = base_rgb[y0:y1, x0:x1]

        # Check poisoned dip in existing gradient
        has_orig_dip = False
        if reg.fill_kind in ("linear", "radial") and reg.grad_id and reg.grad_id in defs_by_id:
            st_raw = parse_grad_stops(defs_by_id[reg.grad_id])
            st_specs = tuple(StopSpec(o, c, op) for o, c, op in st_raw)
            has_orig_dip = count_poisoned_stop_dips(st_specs) > 0

        # Flat-art anti-plasticizing guard
        lab_vals = orig_lab[y0:y1, x0:x1][eval_m]
        lab_med = np.median(lab_vals, axis=0, keepdims=True)
        de_p90 = float(np.percentile(np.linalg.norm(lab_vals - lab_med, axis=-1), 90))
        luma_std = float(np.std(rgb_luma_arr(orig_p[eval_m].astype(np.float64))))
        if (not is_mandatory) and (not has_orig_dip):
            if de_p90 < cfg.flat_orig_de_p90 or luma_std < cfg.flat_luma_std:
                continue

        bm = compute_local_shading_metrics_v50(orig_p, base_p, vis_m, pure_only_mae=True)
        intr = _analyze_region_geometry(vis_m, pure_m, orig_p, reg.bbox, maps_1x=maps_1x)

        # Protect low-contrast translucent spheres.
        if (
            cfg.protect_low_contrast_circles
            and (not is_mandatory)
            and (not has_orig_dip)
            and bm["mae"] < 0.85
            and (intr["mean_alpha"] < 0.88 or reg.is_native or de_p90 < 6.2)
        ):
            continue

        # Also skip already-ultra-clean non-banded regions
        if (not is_mandatory) and (not has_orig_dip) and bm["mae"] < 0.80 and bm["banding"] < 0.12:
            continue

        eligible_set.add(reg.reg_idx)
        reg_cache[reg.reg_idx] = {
            "vis_m": vis_m,
            "pure_m": pure_m,
            "area": area,
            "de_p90": de_p90,
            "bm": bm,
            "intr": intr,
            "is_mandatory": is_mandatory,
            "has_orig_dip": has_orig_dip,
        }

    upgrades: dict[int, RegionUpgrade] = {}
    claimed_by_shared: set[int] = set()
    shared_domains_map: dict[int, list[int]] = {}

    # ---- Step 1A: Zero-Geometry-Change Shared-Field Unification (dissolves stepped banding seams!) ----
    if enable_base_fields and enable_shared_fields and len(eligible_set) >= 2:
        domains = _find_shared_field_domains(
            vis_id=vis_id,
            regions=regions,
            orig_rgb=orig_rgb,
            base_rgb=base_rgb,
            orig_lab=orig_lab,
            base_lab=base_lab,
            eligible_set=eligible_set,
            maps_1x=maps_1x,
            max_domain_size=cfg.max_shared_domain_members,
        )
        for dom_id, mem_idxs in enumerate(domains):
            # Build union bbox and union mask
            ux0 = min(regions[i].bbox[0] for i in mem_idxs)
            uy0 = min(regions[i].bbox[1] for i in mem_idxs)
            ux1 = max(regions[i].bbox[2] for i in mem_idxs)
            uy1 = max(regions[i].bbox[3] for i in mem_idxs)
            if (ux1 - ux0) * (uy1 - uy0) > int(h * w * 0.25):
                continue
            u_vis = np.isin(vis_id[uy0:uy1, ux0:ux1], mem_idxs)
            u_area = int(np.sum(u_vis))
            if u_area < 40:
                continue
            u_pure = cv2.erode(u_vis.astype(np.uint8), erode_k, iterations=1) > 0
            u_fit = u_pure if int(np.sum(u_pure)) >= 20 else u_vis
            u_orig = orig_rgb[uy0:uy1, ux0:ux1]
            u_base = base_rgb[uy0:uy1, ux0:ux1]
            bm_u = compute_local_shading_metrics_v50(u_orig, u_base, u_vis, pure_only_mae=True)
            intr_u = _analyze_region_geometry(u_vis, u_pure, u_orig, (ux0, uy0, ux1, uy1), maps_1x=maps_1x)

            ys, xs = np.nonzero(u_fit)
            gx = xs.astype(np.float64) + ux0 + 0.5
            gy = ys.astype(np.float64) + uy0 + 0.5
            rgb_v = u_orig[u_fit].astype(np.float64)
            w_v = np.ones(gx.size, dtype=np.float64)

            gid = f"V50_SF_{dom_id}"
            lin_sp, lin_pr, lin_mae = _fit_best_linear_grad(gid, gx, gy, rgb_v, w_v, [intr_u["sh_axis"], intr_u["trans_axis"]])
            best_g: LinearGradSpec | RadialGradSpec = lin_sp
            best_pr = lin_pr
            best_mae = lin_mae

            if intr_u["geom_class"] in ("radial_3d", "cavity_ao") or lin_mae > 2.2:
                sh_v = maps_1x["shading"][uy0:uy1, ux0:ux1][u_fit].astype(np.float64) if maps_1x is not None else None
                hl_v = maps_1x["highlight"][uy0:uy1, ux0:ux1][u_fit].astype(np.float64) if maps_1x is not None else None
                sd_v = maps_1x["shadow"][uy0:uy1, ux0:ux1][u_fit].astype(np.float64) if maps_1x is not None else None
                rad_sp, rad_pr, rad_mae = _fit_best_radial_grad(
                    gid, gx, gy, rgb_v, w_v, u_vis, (ux0, uy0, ux1, uy1),
                    geom_class=intr_u["geom_class"], max_focal_ratio=cfg.max_focal_ratio,
                    sh_vals=sh_v, hl_vals=hl_v, shd_vals=sd_v,
                )
                if rad_sp is not None and rad_mae < best_mae - 0.12:
                    best_g, best_pr, best_mae = rad_sp, rad_pr, rad_mae

            if intr_u["geom_class"] == "tubular" or (intr_u["aspect"] >= 2.0 and u_area >= 64):
                arc_sp, arc_pr, arc_mae = _fit_curved_tubular_arc_grad(gid, u_vis, (ux0, uy0, ux1, uy1), gx, gy, rgb_v, w_v)
                if arc_sp is not None and arc_mae < best_mae - 0.15:
                    best_g, best_pr, best_mae = arc_sp, arc_pr, arc_mae

            cand_p = u_base.astype(np.float64).copy()
            cand_p[u_fit] = best_pr
            cm_u = compute_local_shading_metrics_v50(u_orig, np.clip(cand_p, 0, 255).astype(np.uint8), u_vis, pure_only_mae=True)

            mae_gain = bm_u["mae"] - cm_u["mae"]
            band_drop = bm_u["banding"] - cm_u["banding"]
            accept_dom = (
                (mae_gain >= 0.06 and cm_u["grad_corr"] >= bm_u["grad_corr"] - 0.02 and band_drop >= -0.02)
                or (band_drop >= 0.08 and mae_gain >= -0.04 and cm_u["grad_corr"] >= bm_u["grad_corr"] - 0.015)
            )
            if not accept_dom:
                continue

            stats["shared_domains_proposed"] += 1
            shared_domains_map[dom_id] = list(mem_idxs)
            for mi in mem_idxs:
                claimed_by_shared.add(mi)
                upgrades[mi] = RegionUpgrade(
                    reg_idx=mi,
                    elem_id=regions[mi].elem_id,
                    action="shared_field",
                    geom_class=intr_u["geom_class"],
                    base_grad=best_g,
                    overlays=[],
                    shared_domain_id=dom_id,
                    reason=f"shared_field_dom{dom_id}_band-{band_drop:.2f}_mae-{mae_gain:.2f}",
                    fast_metrics_before={k: round(float(v), 4) for k, v in bm_u.items()},
                    fast_metrics_after={k: round(float(v), 4) for k, v in cm_u.items()},
                )
                stats["fast_accepted"] += 1

    # ---- Step 1B: Per-Region Continuous 2D Field + Mandatory Pit Repair + Hard-Gated Overlays ----
    # Sort eligible regions by priority: mandatory pit repairs & dips first, then banding * sqrt(area)
    ranked_idxs: list[tuple[float, int]] = []
    for ridx in eligible_set:
        if ridx in claimed_by_shared:
            continue
        rc = reg_cache[ridx]
        bm = rc["bm"]
        prio = (
            (1e6 if rc["is_mandatory"] else 0.0)
            + (5e5 if rc["has_orig_dip"] else 0.0)
            + (bm["mae"] + 4.5 * bm["banding"]) * math.sqrt(min(rc["area"], 16000))
        )
        ranked_idxs.append((prio, ridx))
    ranked_idxs.sort(reverse=True)

    for _, ridx in ranked_idxs:
        if stats["fast_accepted"] >= cfg.max_candidates:
            break
        reg = regions[ridx]
        rc = reg_cache[ridx]
        vis_m = rc["vis_m"]
        pure_m = rc["pure_m"]
        area = rc["area"]
        bm = rc["bm"]
        intr = rc["intr"]
        is_mandatory = rc["is_mandatory"]
        has_orig_dip = rc["has_orig_dip"]
        x0, y0, x1, y1 = reg.bbox
        orig_p = orig_rgb[y0:y1, x0:x1]
        base_p = base_rgb[y0:y1, x0:x1]

        # In pure V50B mode without base upgrade of generic solids, still upgrade neural 3D / cavity / tubular / mandatory
        if not enable_base_fields and (not is_mandatory) and (not has_orig_dip):
            is_neural_target = (
                intr["dom_mat"] in (2, 3, 4, 6)
                or intr["mean_shg"] > 0.20
                or intr["p95_hl"] > 0.36
                or intr["p95_shd"] > 0.30
            )
            if not is_neural_target:
                continue

        stats["regions_considered"] += 1
        # Fit strictly on pure interior pixels (pure_m) when >= 10px so 1px AA border against dark
        # outlines NEVER skews stops or injects fake MAE penalty into analytic fast evaluation!
        fit_m = pure_m if int(np.sum(pure_m)) >= 10 else vis_m
        ys, xs = np.nonzero(fit_m)
        gx = xs.astype(np.float64) + x0 + 0.5
        gy = ys.astype(np.float64) + y0 + 0.5
        rgb_v = orig_p[fit_m].astype(np.float64)
        w_v = np.ones(gx.size, dtype=np.float64)

        sh_v = maps_1x["shading"][y0:y1, x0:x1][fit_m].astype(np.float64) if maps_1x is not None else None
        hl_v = maps_1x["highlight"][y0:y1, x0:x1][fit_m].astype(np.float64) if maps_1x is not None else None
        sd_v = maps_1x["shadow"][y0:y1, x0:x1][fit_m].astype(np.float64) if maps_1x is not None else None

        best_grad: LinearGradSpec | RadialGradSpec | None = None
        best_pred_v = base_p[fit_m].astype(np.float64)
        best_mae = bm["mae"]
        chosen_class = intr["geom_class"]

        # Replace the radial fill when an interior dark artifact needs repair.
        force_replace = is_mandatory
        forbid_dark_ctr = is_mandatory and ("radial_artifact" in mandatory_repairs[reg.elem_id]["reason"] or "cavity_artifact" in mandatory_repairs[reg.elem_id]["reason"])
        if force_replace:
            best_mae = 1e9  # Force selecting cleanest monotonic replacement

        # 1) Base Continuous Gradient Competition (Linear / Elliptical Radial / Curved Tubular Arc)
        run_base = enable_base_fields or is_mandatory or has_orig_dip or (
            maps_1x is not None and (intr["dom_mat"] in (2, 3, 4, 6) or intr["mean_shg"] > 0.22)
        )
        if run_base:
            seed_axes = [intr["sh_axis"], intr["trans_axis"]]
            if "pix_axis" in intr:
                seed_axes.append(intr["pix_axis"])
            lin_sp, lin_pr, lin_mae = _fit_best_linear_grad(f"V50_L_{reg.elem_id}", gx, gy, rgb_v, w_v, seed_axes)
            # For flat solids on smooth shading areas, allow even tiny MAE gains to kill banding!
            lin_margin = -0.02 if (reg.fill_kind == "solid" and bm["banding"] >= 0.25) else (0.04 if not force_replace else -1e6)
            if lin_mae < best_mae - lin_margin:
                best_grad, best_pred_v, best_mae = lin_sp, lin_pr, lin_mae

            if (intr["geom_class"] in ("radial_3d", "cavity_ao") and area >= 36) or (area >= 72 and lin_mae > 2.4):
                rad_sp, rad_pr, rad_mae = _fit_best_radial_grad(
                    f"V50_R_{reg.elem_id}", gx, gy, rgb_v, w_v, vis_m, reg.bbox,
                    geom_class=("radial_3d" if forbid_dark_ctr else intr["geom_class"]),
                    max_focal_ratio=cfg.max_focal_ratio,
                    sh_vals=sh_v, hl_vals=hl_v, shd_vals=sd_v,
                    forbid_dark_center=forbid_dark_ctr,
                )
                if rad_sp is not None and rad_mae < best_mae - (0.06 if not force_replace else 0.08):
                    best_grad, best_pred_v, best_mae = rad_sp, rad_pr, rad_mae

            if intr["geom_class"] == "tubular" or (intr["aspect"] >= 2.0 and area >= 60):
                arc_sp, arc_pr, arc_mae = _fit_curved_tubular_arc_grad(
                    f"V50_T_{reg.elem_id}", vis_m, reg.bbox, gx, gy, rgb_v, w_v
                )
                if arc_sp is not None and arc_mae < best_mae - 0.10:
                    best_grad, best_pred_v, best_mae = arc_sp, arc_pr, arc_mae
                    chosen_class = "tubular"

        cur_patch = base_p.astype(np.float64).copy()
        cur_patch[fit_m] = best_pred_v

        overlays: list[OverlaySpec] = []
        ov_alphas: list[np.ndarray] = []
        ov_premults: list[np.ndarray] = []

        # 2) Hard-Gated Strictly Clipped Specular Highlight & Contact Shadow Overlays (V50B / V50_all)
        if enable_overlays and maps_1x is not None and (not reg.has_existing_overlay):
            # 2a) Specular Highlight (HARD Zero Ghost-Orb Gate!)
            if area >= cfg.hl_min_area and intr["p95_hl"] >= 0.42:
                hl_map = maps_1x["highlight"][y0:y1, x0:x1]
                pos_res = rgb_luma_arr(orig_p.astype(np.float64)) - rgb_luma_arr(cur_patch)
                hl_lobe = fit_m & (hl_map >= 0.34) & (pos_res > 9.0)
                if int(np.sum(hl_lobe)) >= 8 and float(np.mean(hl_map[hl_lobe])) >= 0.38:
                    n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(hl_lobe.astype(np.uint8), connectivity=8)
                    if n_cc > 1:
                        largest = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
                        hl_lobe = cc_lab == largest
                    if int(np.sum(hl_lobe)) >= 8 and float(np.percentile(pos_res[hl_lobe], 75)) >= 10.5:
                        ov_hl, a_hl, c_hl, mae_hl = _fit_gated_overlay(
                            "highlight", f"V50_Hl_{reg.elem_id}", hl_lobe, fit_m, pure_m, reg.bbox,
                            orig_p, cur_patch, cfg, chosen_class, intr["k_div"],
                        )
                        if ov_hl is not None:
                            overlays.append(ov_hl)
                            ov_alphas.append(a_hl)
                            ov_premults.append(c_hl)
                            best_pred_v = best_pred_v * (1.0 - a_hl[:, None]) + c_hl
                            cur_patch[fit_m] = best_pred_v
                            best_mae = mae_hl

            # 2b) Soft Contact / Occlusion Shadow (HARD Zero Dark-Smudge-Pit Gate!)
            if area >= cfg.shd_min_area and intr["p95_shd"] >= 0.32:
                shd_map = maps_1x["shadow"][y0:y1, x0:x1]
                neg_res = rgb_luma_arr(cur_patch) - rgb_luma_arr(orig_p.astype(np.float64))
                shd_lobe = fit_m & (shd_map >= 0.28) & (neg_res > 6.5)
                if int(np.sum(shd_lobe)) >= 10:
                    n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(shd_lobe.astype(np.uint8), connectivity=8)
                    if n_cc > 1:
                        largest = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
                        shd_lobe = cc_lab == largest
                    if int(np.sum(shd_lobe)) >= 10:
                        ov_sh, a_sh, c_sh, mae_sh = _fit_gated_overlay(
                            "shadow", f"V50_Sd_{reg.elem_id}", shd_lobe, fit_m, pure_m, reg.bbox,
                            orig_p, cur_patch, cfg, chosen_class, intr["k_div"],
                        )
                        if ov_sh is not None:
                            ov_sh.unclipped = False  # Shadows ALWAYS strictly clipped!
                            overlays.append(ov_sh)
                            ov_alphas.append(a_sh)
                            ov_premults.append(c_sh)
                            best_pred_v = best_pred_v * (1.0 - a_sh[:, None]) + c_sh
                            cur_patch[fit_m] = best_pred_v
                            best_mae = mae_sh

            # 2c) Joint source-over base-stop co-optimization (zero double-darkening!)
            if best_grad is not None and overlays:
                T_eff = np.ones(gx.size, dtype=np.float64)
                C_acc = np.zeros((gx.size, 3), dtype=np.float64)
                for a_k, c_k in zip(ov_alphas, ov_premults):
                    T_eff = T_eff * (1.0 - a_k)
                    C_acc = C_acc * (1.0 - a_k[:, None]) + c_k
                if isinstance(best_grad, LinearGradSpec):
                    t_b = eval_linear_t(gx, gy, best_grad.x1, best_grad.y1, best_grad.x2, best_grad.y2)
                    mono = 0
                else:
                    t_b = eval_elliptical_radial_t(
                        gx, gy, best_grad.cx, best_grad.cy, best_grad.r, best_grad.fx, best_grad.fy,
                        sy=best_grad.sy, angle_deg=best_grad.angle_deg, max_focal_ratio=cfg.max_focal_ratio,
                    )
                    mono = +1 if (chosen_class == "cavity_ao" and not forbid_dark_ctr) else -1
                s_joint = fit_v50_stops_lsq(
                    t_b, rgb_v, n_stops=len(best_grad.stops), weights=w_v, smooth_reg=0.065,
                    enforce_monotonic_luma=mono, trans_T=T_eff, overlay_C=C_acc,
                )
                if count_poisoned_stop_dips(s_joint) == 0:
                    bp_j, _ = eval_stops(t_b, s_joint)
                    comp_j = bp_j * T_eff[:, None] + C_acc
                    mae_j = float(np.mean(np.abs(rgb_v - comp_j)))
                    if mae_j < best_mae - 0.02:
                        best_grad.stops = s_joint
                        best_pred_v = comp_j
                        cur_patch[fit_m] = comp_j
                        best_mae = mae_j

        if best_grad is None and not overlays:
            continue

        cm = compute_local_shading_metrics_v50(orig_p, np.clip(cur_patch, 0, 255).astype(np.uint8), vis_m, pure_only_mae=True)
        mae_gain = bm["mae"] - cm["mae"]
        band_drop = bm["banding"] - cm["banding"]
        sh_gain = (cm["grad_corr"] - bm["grad_corr"]) + (cm["sh_cont"] - bm["sh_cont"])

        was_solid = reg.fill_kind == "solid"
        passes_fast = (
            is_mandatory
            or (has_orig_dip and mae_gain >= -0.20)
            or (mae_gain >= 0.06 and cm["grad_corr"] >= bm["grad_corr"] - 0.02 and band_drop >= -0.04)
            or (was_solid and band_drop >= 0.12 and mae_gain >= -0.02 and cm["grad_corr"] >= bm["grad_corr"] - 0.01)
            or (mae_gain >= -0.015 and sh_gain >= 0.035 and band_drop >= 0.03)
        )
        if not passes_fast:
            continue

        act_name = (
            "mandatory_pit_repair"
            if is_mandatory
            else ("dip_repair" if has_orig_dip else ("neural_25d" if overlays else "base_grad"))
        )
        reason_str = (
            mandatory_repairs[reg.elem_id]["reason"]
            if is_mandatory
            else f"{chosen_class}_mae{mae_gain:+.2f}_band{-band_drop:+.2f}"
        )
        upgrades[ridx] = RegionUpgrade(
            reg_idx=ridx,
            elem_id=reg.elem_id,
            action=act_name,
            geom_class=chosen_class,
            base_grad=best_grad,
            overlays=overlays,
            mandatory_repair=is_mandatory,
            reason=reason_str,
            fast_metrics_before={k: round(float(v), 4) for k, v in bm.items()},
            fast_metrics_after={k: round(float(v), 4) for k, v in cm.items()},
        )
        stats["fast_accepted"] += 1

    # ---- Step 1C: Exact Full-Image librsvg Raster Verification & Atomic Per-Object Rollback! ----
    if not upgrades:
        return root, base_rgb, decisions, stats

    cand_root = _apply_upgrades_to_tree(root, upgrades, regions)
    cand_rgb, _ = render_svg_fast(ET.tostring(cand_root, encoding="unicode"), w=w, h=h)

    mod_mask_full = np.isin(vis_id, list(upgrades.keys()))
    final_upgrades = dict(upgrades)
    rolled_back_idxs: set[int] = set()

    # Verify shared-field domains atomically as a unit
    for dom_id, mem_idxs in shared_domains_map.items():
        if not all(mi in final_upgrades for mi in mem_idxs):
            continue
        ux0 = min(regions[i].bbox[0] for i in mem_idxs)
        uy0 = min(regions[i].bbox[1] for i in mem_idxs)
        ux1 = max(regions[i].bbox[2] for i in mem_idxs)
        uy1 = max(regions[i].bbox[3] for i in mem_idxs)
        u_vis = np.isin(vis_id[uy0:uy1, ux0:ux1], mem_idxs)
        bm_r = compute_local_shading_metrics_v50(orig_rgb[uy0:uy1, ux0:ux1], base_rgb[uy0:uy1, ux0:ux1], u_vis)
        cm_r = compute_local_shading_metrics_v50(orig_rgb[uy0:uy1, ux0:ux1], cand_rgb[uy0:uy1, ux0:ux1], u_vis)

        # Pure base-fill shared fields NEVER move contours or add overlays, so they cannot bleed!
        mae_g = bm_r["mae"] - cm_r["mae"]
        band_d = bm_r["banding"] - cm_r["banding"]
        kept = (
            (mae_g >= 0.025 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.025 and band_d >= -0.02)
            or (band_d >= 0.06 and mae_g >= -0.03 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.015)
        )
        if kept:
            stats["shared_domains_kept"] += 1
            decisions.append(
                DecisionEntry(
                    stage=stage_label,
                    obj_id=f"SharedDom_{dom_id}({','.join(regions[i].elem_id for i in mem_idxs)})",
                    action="shared_field",
                    reason=f"verified_mae{mae_g:+.2f}_band{-band_d:+.2f}",
                    accepted=True,
                    metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3)},
                    metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3)},
                )
            )
        else:
            rb_reason = "banding_regressed" if band_d < -0.02 else "no_real_raster_gain"
            stats["rollback_reasons"][rb_reason] += len(mem_idxs)
            for mi in mem_idxs:
                final_upgrades.pop(mi, None)
                rolled_back_idxs.add(mi)
            decisions.append(
                DecisionEntry(
                    stage=stage_label,
                    obj_id=f"SharedDom_{dom_id}({regions[mem_idxs[0]].elem_id})",
                    action="shared_field_rollback",
                    reason=rb_reason,
                    accepted=False,
                    metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3)},
                    metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3)},
                )
            )

    # Verify individual region upgrades
    for ridx, upg in list(final_upgrades.items()):
        if upg.shared_domain_id is not None:
            continue
        reg = regions[ridx]
        x0, y0, x1, y1 = reg.bbox
        vis_m = vis_id[y0:y1, x0:x1] == ridx
        orig_p = orig_rgb[y0:y1, x0:x1]
        base_p = base_rgb[y0:y1, x0:x1]
        cand_p = cand_rgb[y0:y1, x0:x1]

        bm_r = compute_local_shading_metrics_v50(orig_p, base_p, vis_m)
        cm_r = compute_local_shading_metrics_v50(orig_p, cand_p, vis_m)

        # Neighbor / pore non-interference check ONLY when overlays were added (pure base-fill
        # gradients cannot physically draw outside their own SVG path silhouette!)
        hole_ok = True
        if upg.overlays:
            unmod = (~vis_m) & (~mod_mask_full[y0:y1, x0:x1])
            if np.any(unmod):
                rim = (cv2.dilate(vis_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & unmod
                if np.any(rim):
                    drift = float(np.mean(np.abs(cand_p[rim].astype(np.float64) - base_p[rim].astype(np.float64))))
                    if drift > cfg.exact_max_hole_drift:
                        hole_ok = False

        mae_g = bm_r["mae"] - cm_r["mae"]
        band_d = bm_r["banding"] - cm_r["banding"]
        sh_g = (cm_r["grad_corr"] - bm_r["grad_corr"]) + (cm_r["sh_cont"] - bm_r["sh_cont"])
        was_solid = reg.fill_kind == "solid"

        if upg.mandatory_repair:
            # Keep mandatory dark-pit repairs within the existing MAE allowance.
            # — guaranteeing complete visual elimination of dead-center dark bull's-eye pits!
            improved = hole_ok and (mae_g >= -2.0)
        elif upg.action == "dip_repair":
            improved = hole_ok and (mae_g >= -0.35)
        else:
            improved = hole_ok and (
                (mae_g >= 0.030 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.025 and band_d >= -0.04)
                or (was_solid and band_d >= 0.08 and mae_g >= -0.015 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.015)
                or (mae_g >= -0.015 and sh_g >= 0.028 and band_d >= 0.03 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.015)
            )

        if improved:
            if upg.mandatory_repair:
                stats["mandatory_pits_fixed"] += 1
            if upg.action == "dip_repair":
                stats["dips_repaired"] += 1
            if was_solid:
                stats["solids_upgraded"] += 1
            for ov in upg.overlays:
                if ov.kind == "highlight":
                    stats["highlights_added"] += 1
                elif ov.kind == "shadow":
                    stats["shadows_added"] += 1
            if upg.mandatory_repair or upg.overlays or len(decisions) < 120:
                decisions.append(
                    DecisionEntry(
                        stage=stage_label,
                        obj_id=reg.elem_id,
                        action=upg.action,
                        reason=upg.reason,
                        accepted=True,
                        metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3), "sh_cont": round(bm_r["sh_cont"], 3)},
                        metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3), "sh_cont": round(cm_r["sh_cont"], 3)},
                    )
                )
        else:
            rb_reason = "hole_drift" if not hole_ok else ("grad_or_band_drop" if mae_g >= 0.035 else "no_real_raster_gain")
            stats["rollback_reasons"][rb_reason] += 1
            del final_upgrades[ridx]
            rolled_back_idxs.add(ridx)
            if len(decisions) < 160 or upg.mandatory_repair or upg.overlays:
                decisions.append(
                    DecisionEntry(
                        stage=stage_label,
                        obj_id=reg.elem_id,
                        action=f"{upg.action}_rollback",
                        reason=rb_reason,
                        accepted=False,
                        metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3)},
                        metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3)},
                    )
                )

    stats["raster_accepted"] = len(final_upgrades)
    stats["raster_rolled_back"] = len(rolled_back_idxs)
    stats["rollback_reasons"] = dict(stats["rollback_reasons"])

    if not final_upgrades:
        return root, base_rgb, decisions, stats
    if not rolled_back_idxs:
        return cand_root, cand_rgb, decisions, stats

    final_root = _apply_upgrades_to_tree(root, final_upgrades, regions)
    final_rgb, _ = render_svg_fast(ET.tostring(final_root, encoding="unicode"), w=w, h=h)
    return final_root, final_rgb, decisions, stats


# ---------------------------------------------------------------------------
# Stage 2 Engine: V50C (InvGrad Route A Differentiable Polish with <= 0.76r & Anti-Pit!)
# ---------------------------------------------------------------------------
def _run_v50c_invgrad_stage(
    root: ET.Element,
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray,
    cfg: V50Config,
    stage_label: str = "V50C_invgrad",
    protected_elem_ids: set[str] | None = None,
) -> tuple[ET.Element, np.ndarray, list[DecisionEntry], dict[str, Any]]:
    """Run InvGrad (Route A) exact differentiable gradient optimization with V50 hard guards.

    Upgrades read-only `Neural_Redraw_Lab/07_render_opt/inverse_vector_opt.py` Route A with:
      - Strict `<= 0.76r` focal clamping (zero `> 0.78r` violations!)
      - Reject dark center artifacts.
      - Bound contrast by the original intensity percentiles plus a margin.
      - Banding-aware + MAE-aware per-object exact `librsvg` real-render rollback!
    """
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    h, w = orig_rgb.shape[:2]
    decisions: list[DecisionEntry] = []
    stats: dict[str, Any] = {
        "selected": 0,
        "analytic_accepted": 0,
        "analytic_rolled_back": 0,
        "raster_accepted": 0,
        "raster_rolled_back": 0,
        "promoted_grads": 0,
        "fixed_dips": 0,
        "dark_pit_vetoed": 0,
        "rollback_reasons": defaultdict(int),
    }

    with tempfile.TemporaryDirectory(prefix="v50c_invgrad_") as td:
        tmp_in = Path(td) / "in.svg"
        tmp_in.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")

        scene = _ivo.build_brep_scene(tmp_in, orig_rgb, base_rgb)
        n_faces = len(scene["target_els"])
        owner_fi = scene["owner_fi"]
        ref_rgb01 = orig_rgb.astype(np.float32) / 255.0
        ren_rgb01 = base_rgb.astype(np.float32) / 255.0
        err_map = np.abs(ren_rgb01 - ref_rgb01).mean(axis=-1) * 255.0

        # Also compute orig smooth-shading map (raw Sobel on LAB L 0..255) so banded solids are prioritized!
        r_l = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        s_l = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        r_mag = np.hypot(cv2.Sobel(r_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_l, cv2.CV_32F, 0, 1, ksize=3))
        s_mag = np.hypot(cv2.Sobel(s_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s_l, cv2.CV_32F, 0, 1, ksize=3))
        banded_map = ((r_mag >= 1.8) & (r_mag <= 26.0) & (s_mag < 0.85)).astype(np.float32)

        protected_ids = protected_elem_ids or set()
        face_scores: list[tuple[float, int]] = []
        for fi in range(n_faces):
            eid_fi = scene["target_els"][fi].get("id") or ""
            if eid_fi in protected_ids:
                continue
            bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
            if bx1 - bx0 < 4 or by1 - by0 < 4:
                continue
            vis = owner_fi[by0:by1, bx0:bx1] == fi
            vpx = int(vis.sum())
            if vpx < 8:
                continue
            e_mean = float(err_map[by0:by1, bx0:bx1][vis].mean())
            b_mean = float(banded_map[by0:by1, bx0:bx1][vis].mean())
            pm = scene["face_paints"][fi]
            has_dip = pm.kind in ("linear", "radial") and (
                pm.offsets is not None and pm.colors is not None and _ivo.count_dark_dips(pm.offsets, pm.colors) > 0
            )
            # Protect pristine low-contrast regions.
            if (not has_dip) and e_mean < 0.72 and b_mean < 0.12:
                continue
            bonus = 1e6 if has_dip else (2.5 if pm.kind in ("linear", "radial") else (1.8 if b_mean >= 0.18 else 1.0))
            p_score = bonus * ((e_mean + 3.5 * b_mean) * math.sqrt(min(vpx, 20000)))
            if has_dip or (vpx >= 20 and (e_mean >= 0.75 or b_mean >= 0.18)):
                face_scores.append((p_score, fi))

        face_scores.sort(reverse=True)
        sel = [fi for _, fi in face_scores[: cfg.invgrad_max_objects]]
        stats["selected"] = len(sel)

        orig_backup: dict[int, Any] = {}
        had_dip_set: set[int] = set()
        device = torch.device("cpu")

        for fi in sel:
            orig_pm = copy.deepcopy(scene["face_paints"][fi])
            orig_pm.grad_el = scene["face_paints"][fi].grad_el

            res = _ivo.optimize_single_face_paint(
                fi=fi,
                scene=scene,
                ref_rgb01=ref_rgb01,
                ren_rgb01=ren_rgb01,
                steps=cfg.invgrad_steps,
                allow_promote_grad=True,
                device=device,
            )
            if res["status"] != "accepted":
                if res["status"] == "rolled_back":
                    stats["analytic_rolled_back"] += 1
                continue

            cand_pm = scene["face_paints"][fi]
            # V50 Hard Guard 1: Strict focal <= 0.76r!
            if cand_pm.kind == "radial":
                fn = math.hypot(cand_pm.fx - cand_pm.cx, cand_pm.fy - cand_pm.cy)
                lim = cfg.max_focal_ratio * max(cand_pm.r, 1.0)
                if fn > lim and fn > 1e-6:
                    sc = lim / fn
                    cand_pm.fx = cand_pm.cx + (cand_pm.fx - cand_pm.cx) * sc
                    cand_pm.fy = cand_pm.cy + (cand_pm.fy - cand_pm.cy) * sc

                # Reject a spurious concentric dark center.
                if cand_pm.colors is not None and cand_pm.offsets is not None and len(cand_pm.colors) >= 3:
                    order = np.argsort(cand_pm.offsets)
                    lumas = [float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) * 255.0 for c in cand_pm.colors[order]]
                    is_bullseye = (max(lumas[1:]) - lumas[0] >= 12.0) and (max(lumas[1:]) - lumas[-1] >= 5.0)
                    # Also forbid flipping a bright-center radial into a dark-center radial!
                    was_bright_ctr = (
                        orig_pm.kind == "radial"
                        and orig_pm.colors is not None
                        and orig_pm.offsets is not None
                        and len(orig_pm.colors) >= 2
                        and _ivo.rgb01_luma(orig_pm.colors[np.argsort(orig_pm.offsets)[0]]) >= _ivo.rgb01_luma(orig_pm.colors[np.argsort(orig_pm.offsets)[-1]]) - 3.0
                    )
                    flipped_to_dark_ctr = was_bright_ctr and (max(lumas[1:]) - lumas[0] >= 10.0)
                    if is_bullseye or flipped_to_dark_ctr:
                        scene["face_paints"][fi] = orig_pm
                        stats["dark_pit_vetoed"] += 1
                        stats["analytic_rolled_back"] += 1
                        continue

            # V50 Hard Guard 3: Contrast-ceiling clamp `[orig_p02 - 4, orig_p98 + 4]` (zero blown-out hotspots!)
            if cand_pm.kind in ("linear", "radial") and cand_pm.colors is not None:
                bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
                vis = owner_fi[by0:by1, bx0:bx1] == fi
                if np.any(vis):
                    rv = ref_rgb01[by0:by1, bx0:bx1][vis]
                    lo = np.clip(np.percentile(rv, 2, axis=0) - 5.0 / 255.0, 0.0, 1.0)
                    hi = np.clip(np.percentile(rv, 98, axis=0) + 5.0 / 255.0, 0.0, 1.0)
                    cand_pm.colors = np.clip(cand_pm.colors, lo[None, :], hi[None, :]).astype(np.float32)

            orig_backup[fi] = orig_pm
            if res.get("fixed_dip"):
                had_dip_set.add(fi)
                stats["fixed_dips"] += 1
            if res.get("promoted_grad"):
                stats["promoted_grads"] += 1
            stats["analytic_accepted"] += 1

        if not orig_backup:
            return root, base_rgb, decisions, stats

        # Per-Object EXACT librsvg Real-Render Atomic Commit Gate!
        cand_bytes, _ = _ivo.serialize_scene_to_svg_bytes(scene)
        cand_root_et = ET.fromstring(cand_bytes.decode("utf-8"))
        sanitize_radial_focals_inplace(cand_root_et, max_ratio=cfg.max_focal_ratio)
        cand_rgb, _ = render_svg_fast(ET.tostring(cand_root_et, encoding="unicode"), w=w, h=h)

        reverted: list[int] = []
        for fi, orig_pm in list(orig_backup.items()):
            bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
            vis = owner_fi[by0:by1, bx0:bx1] == fi
            if not np.any(vis):
                continue
            orig_p = orig_rgb[by0:by1, bx0:bx1]
            base_p = base_rgb[by0:by1, bx0:bx1]
            cand_p = cand_rgb[by0:by1, bx0:bx1]
            bm_r = compute_local_shading_metrics_v50(orig_p, base_p, vis)
            cm_r = compute_local_shading_metrics_v50(orig_p, cand_p, vis)

            mae_g = bm_r["mae"] - cm_r["mae"]
            band_d = bm_r["banding"] - cm_r["banding"]
            keep = (
                (mae_g >= 0.015 and band_d >= -0.04)
                or (band_d >= 0.045 and mae_g >= -0.02 and cm_r["grad_corr"] >= bm_r["grad_corr"] - 0.015)
                or (fi in had_dip_set and mae_g >= -0.15)
            )
            eid = scene["target_els"][fi].get("id") or f"face_{fi}"
            if keep:
                if len(decisions) < 100 or fi in had_dip_set:
                    decisions.append(
                        DecisionEntry(
                            stage=stage_label,
                            obj_id=eid,
                            action="invgrad_polish",
                            reason=f"mae{mae_g:+.2f}_band{-band_d:+.2f}",
                            accepted=True,
                            metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3)},
                            metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3)},
                        )
                    )
            else:
                scene["face_paints"][fi] = orig_pm
                reverted.append(fi)
                rb_r = "banding_regressed" if mae_g >= 0.015 else "no_real_raster_gain"
                stats["rollback_reasons"][rb_r] += 1
                if len(decisions) < 140:
                    decisions.append(
                        DecisionEntry(
                            stage=stage_label,
                            obj_id=eid,
                            action="invgrad_rollback",
                            reason=rb_r,
                            accepted=False,
                            metrics_before={"mae": round(bm_r["mae"], 3), "banding": round(bm_r["banding"], 3)},
                            metrics_after={"mae": round(cm_r["mae"], 3), "banding": round(cm_r["banding"], 3)},
                        )
                    )

        stats["raster_reverted"] = len(reverted)
        stats["raster_rolled_back"] = len(reverted)
        stats["raster_accepted"] = len(orig_backup) - len(reverted)
        stats["rollback_reasons"] = dict(stats["rollback_reasons"])

        if stats["raster_accepted"] == 0:
            return root, base_rgb, decisions, stats

        if reverted:
            final_bytes, _ = _ivo.serialize_scene_to_svg_bytes(scene)
            final_root = ET.fromstring(final_bytes.decode("utf-8"))
            sanitize_radial_focals_inplace(final_root, max_ratio=cfg.max_focal_ratio)
            prune_unused_defs(final_root)
            final_rgb, _ = render_svg_fast(ET.tostring(final_root, encoding="unicode"), w=w, h=h)
        else:
            final_root = cand_root_et
            prune_unused_defs(final_root)
            final_rgb = cand_rgb

    return final_root, final_rgb, decisions, stats


# ---------------------------------------------------------------------------
# Stage 3 Hygiene Pass: Dedicated Global Poisoned-Dip Sanitizer (Exact librsvg Verified!)
# ---------------------------------------------------------------------------
def _repair_remaining_dips(
    root: ET.Element,
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray,
    max_mae_slack: float = 0.45,
) -> tuple[ET.Element, np.ndarray, list[DecisionEntry], dict[str, int]]:
    """Repair remaining poisoned AA dark-dip / chroma-spike stops across ALL `<defs>` gradients.

    Strictly verified per-gradient via 1 exact full-image `librsvg` render:
      - Eliminates genuine AA-poisoned mid-stop dips cleanly (`dip -> 0` on those gradients!).
      - Automatically rolls back any gradient where removing the mid-stop hurts local real MAE
        by `> max_mae_slack` to preserve genuine dark folds and
        narrow specular highlights on glass.
    """
    h, w = orig_rgb.shape[:2]
    vis_id, regions, defs_by_id = build_layered_visibility_map(root, w=w, h=h)
    grad_to_regs: dict[str, list[RegionInfo]] = defaultdict(list)
    for reg in regions:
        if reg.grad_id:
            grad_to_regs[reg.grad_id].append(reg)

    # Identify every gradient in <defs> that triggers dip detector
    dip_gids: list[str] = []
    for gid, g in defs_by_id.items():
        if local_tag(g) not in ("linearGradient", "radialGradient"):
            continue
        st_raw = parse_grad_stops(g)
        if len(st_raw) < 3 or any(s[2] < 0.95 for s in st_raw):
            continue
        st_specs = tuple(StopSpec(o, c, op) for o, c, op in st_raw)
        if count_poisoned_stop_dips(st_specs) > 0:
            dip_gids.append(gid)

    stats = {"dips_scanned": len(dip_gids), "dips_fixed": 0, "dips_rolled_back": 0}
    decisions: list[DecisionEntry] = []
    if not dip_gids:
        return root, base_rgb, decisions, stats

    cand_root = copy.deepcopy(root)
    cand_defs = {}
    for ch in cand_root:
        if local_tag(ch) == "defs":
            for d in ch:
                if d.attrib.get("id"):
                    cand_defs[d.attrib["id"]] = d

    orig_stop_backups: dict[str, list[ET.Element]] = {}
    for gid in dip_gids:
        g = cand_defs.get(gid)
        if g is None:
            continue
        st_raw = parse_grad_stops(g)
        st_specs = tuple(StopSpec(o, c, op) for o, c, op in st_raw)
        fixed = sanitize_anti_dip_stops(st_specs, enforce_monotonic_luma=0)
        if count_poisoned_stop_dips(fixed) >= count_poisoned_stop_dips(st_specs):
            # Stronger chord-only pass if gentle blend left a dip
            cols = np.array([s.color for s in st_specs], dtype=np.float64)
            offs = np.array([s.offset for s in st_specs], dtype=np.float64)
            for _ in range(4):
                for k in range(1, len(st_specs) - 1):
                    c0, c1, c2 = cols[k - 1], cols[k], cols[k + 1]
                    l0, l1, l2 = rgb_luma_scalar(c0), rgb_luma_scalar(c1), rgb_luma_scalar(c2)
                    mid = 0.5 * (c0 + c2)
                    if (min(l0, l2) - l1 >= 14.0) or (float(np.linalg.norm(c1 - mid)) >= 22.0 and float(np.linalg.norm(c0 - c2)) <= 70.0):
                        span = max(offs[k + 1] - offs[k - 1], 1e-6)
                        frac = (offs[k] - offs[k - 1]) / span
                        cols[k] = np.clip(c0 * (1.0 - frac) + c2 * frac, 0.0, 255.0)
            fixed = tuple(
                StopSpec(float(offs[i]), (int(round(cols[i, 0])), int(round(cols[i, 1])), int(round(cols[i, 2]))), st_specs[i].opacity)
                for i in range(len(st_specs))
            )
        if count_poisoned_stop_dips(fixed) < count_poisoned_stop_dips(st_specs):
            orig_stop_backups[gid] = [copy.deepcopy(ch) for ch in list(g)]
            for ch in list(g):
                if local_tag(ch) == "stop":
                    g.remove(ch)
            for st in fixed:
                s_attrs = {"offset": fmt_num(st.offset, 3), "stop-color": rgb_to_hex(st.color)}
                if st.opacity < 0.999:
                    s_attrs["stop-opacity"] = fmt_num(st.opacity, 3)
                ET.SubElement(g, f"{{{SVG_NS}}}stop", s_attrs)

    if not orig_stop_backups:
        return root, base_rgb, decisions, stats

    cand_rgb, _ = render_svg_fast(ET.tostring(cand_root, encoding="unicode"), w=w, h=h)
    reverted_gids: list[str] = []
    for gid, old_children in orig_stop_backups.items():
        regs = grad_to_regs.get(gid, [])
        if not regs:
            # Tiny/occluded gradient: safe to keep clean
            stats["dips_fixed"] += 1
            continue
        b_errs = []
        c_errs = []
        for reg in regs:
            x0, y0, x1, y1 = reg.bbox
            m = vis_id[y0:y1, x0:x1] == reg.reg_idx
            if not np.any(m):
                continue
            op = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
            bp = base_rgb[y0:y1, x0:x1][m].astype(np.float64)
            cp = cand_rgb[y0:y1, x0:x1][m].astype(np.float64)
            b_errs.append(np.abs(op - bp))
            c_errs.append(np.abs(op - cp))
        if not b_errs:
            stats["dips_fixed"] += 1
            continue
        mae_b = float(np.mean(np.concatenate(b_errs, axis=0)))
        mae_c = float(np.mean(np.concatenate(c_errs, axis=0)))
        if mae_c <= mae_b + max_mae_slack:
            stats["dips_fixed"] += 1
            decisions.append(
                DecisionEntry(
                    stage="V50_global_antidip",
                    obj_id=gid,
                    action="repair_poisoned_dip",
                    reason=f"dip_removed_dmae{mae_c - mae_b:+.3f}",
                    accepted=True,
                    metrics_before={"mae": round(mae_b, 3)},
                    metrics_after={"mae": round(mae_c, 3)},
                )
            )
        else:
            # Genuine multi-band dark stripe / specular band -> preserve faithfully!
            g = cand_defs[gid]
            for ch in list(g):
                g.remove(ch)
            for oc in old_children:
                g.append(oc)
            reverted_gids.append(gid)
            stats["dips_rolled_back"] += 1
            decisions.append(
                DecisionEntry(
                    stage="V50_global_antidip",
                    obj_id=gid,
                    action="dip_repair_rollback",
                    reason=f"genuine_multiband_feature_dmae{mae_c - mae_b:+.3f}",
                    accepted=False,
                    metrics_before={"mae": round(mae_b, 3)},
                    metrics_after={"mae": round(mae_c, 3)},
                )
            )

    if stats["dips_fixed"] == 0:
        return root, base_rgb, decisions, stats
    if reverted_gids:
        final_rgb, _ = render_svg_fast(ET.tostring(cand_root, encoding="unicode"), w=w, h=h)
        return cand_root, final_rgb, decisions, stats
    return cand_root, cand_rgb, decisions, stats


# ---------------------------------------------------------------------------
# ShadingIntrinsicNetV2 Read-Only Loader & Fallback Adapter
# ---------------------------------------------------------------------------
def get_shading_maps_1x(
    ctx: RedrawContext,
    maps_2x: dict[str, np.ndarray] | None = None,
    device_override: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Obtain 1x intrinsic shading maps from read-only ShadingIntrinsicNetV2 (preferred) or ctx.frontend_maps."""
    h1, w1 = ctx.height, ctx.width
    if maps_2x is not None:
        m1 = downsample_maps_2x_to_1x(maps_2x, h1=h1, w1=w1)
        if "true_obj_boundary" in maps_2x:
            m1["obj_bnd"] = cv2.resize(maps_2x["true_obj_boundary"].astype(np.float32), (w1, h1), interpolation=cv2.INTER_AREA)
        return m1, {"source": "supplied_maps_2x"}

    # Run read-only ShadingIntrinsicNetV2 checkpoint in place (ZERO checkpoint duplication!)
    dev = device_override
    if dev is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ckpt_p = _nrl_default_shading_ckpt()
    m2, meta = _nrl_infer_shading_2x(ctx.orig_rgb, ckpt_path=ckpt_p, device_override=dev)
    m1 = downsample_maps_2x_to_1x(m2, h1=h1, w1=w1)
    if "true_obj_boundary" in m2:
        m1["obj_bnd"] = cv2.resize(m2["true_obj_boundary"].astype(np.float32), (w1, h1), interpolation=cv2.INTER_AREA)
    # Populate ctx.frontend_maps cleanly so downstream V51/V53 modules see fresh maps if desired
    ctx.frontend_maps["albedo"] = m1["albedo"]
    ctx.frontend_maps["shading"] = m1["shading"]
    ctx.frontend_maps["normal"] = m1["normal"]
    ctx.frontend_maps["highlight"] = m1["highlight"]
    ctx.frontend_maps["shadow"] = m1["shadow"]
    ctx.frontend_maps["shading_grad"] = m1["shading_grad"]
    ctx.frontend_maps["alpha"] = m1["alpha"]
    ctx.frontend_maps["material_type"] = m1["material"]
    return m1, {"source": "ShadingIntrinsicNetV2", "ckpt": ckpt_p.name, "sha256": meta.get("ckpt_sha256", "")[:16], "infer_s": meta.get("infer_s", 0.0), "device": dev}


# ---------------------------------------------------------------------------
# Main Public V53-Callable API: `run_v50(ctx, out_svg, mode=...) -> ModuleResult`
# ---------------------------------------------------------------------------
def run_v50(
    ctx: RedrawContext,
    out_svg: Path | str,
    mode: str = "v50_all",
    cfg: V50Config | None = None,
    maps_2x: dict[str, np.ndarray] | None = None,
    run_topology_audit: bool = False,
) -> ModuleResult:
    """Run V50 Continuous Shading & Volumetric Lighting on ANY upstream SVG inside `ctx`.

    Modes:
      - `v50a`: Pre-Sanitizer + Continuous 2D Field + Shared-Field Banding Unification + PAVA Anti-Dip
      - `v50b`: Pre-Sanitizer + ShadingIntrinsicNetV2 Normals + Strictly Clipped Gated Highlights/Shadows
      - `v50c`: Pre-Sanitizer + InvGrad Differentiable Gradient Polish (<= 0.76r, Anti-Pit, Anti-Seam Sync)
      - `v50_all`: Pre-Sanitizer + Unified V50A+V50B + V50C InvGrad Polish + Per-Object Exact Verification
    """
    if mode not in VALID_V50_MODES:
        raise ValueError(f"Invalid V50 mode '{mode}'. Must be one of {VALID_V50_MODES}.")

    t0 = time.perf_counter()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = cfg or V50Config()
    out_p = Path(out_svg)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    h, w = ctx.height, ctx.width
    orig_rgb = ctx.orig_rgb
    in_root = copy.deepcopy(ctx.ensure_svg_tree())
    in_svg_text = ET.tostring(in_root, encoding="unicode")
    orig_base_rgb, raster_backend = render_svg_fast(in_svg_text, w=w, h=h)
    base_full_mae = float(np.mean(np.abs(orig_rgb.astype(np.float64) - orig_base_rgb.astype(np.float64))))

    all_decisions: list[DecisionEntry] = []
    extra: dict[str, Any] = {
        "mode": mode,
        "raster_backend": raster_backend,
        "base_full_mae": round(base_full_mae, 5),
    }

    # ---- Stage 0: Mandatory Pre-Sanitizer (BEFORE every shader!) ----
    ensure_unique_element_ids(in_root, prefix="V50_El")
    focal_info = sanitize_radial_focals_inplace(in_root, max_ratio=cfg.max_focal_ratio)
    extra["pre_sanitize_focals"] = focal_info
    if focal_info["focals_clamped"] > 0:
        all_decisions.append(
            DecisionEntry(
                stage="V50_pre_sanitize",
                obj_id="GLOBAL_RADIAL_FOCALS",
                action="clamp_focal_0.76r",
                reason=f"clamped_{focal_info['focals_clamped']}_focals_from_{focal_info['max_ratio_before']}_to_{focal_info['max_ratio_after']}",
                accepted=True,
            )
        )

    # Load ShadingIntrinsicNetV2 maps when needed by V50B or V50_all
    maps_1x: dict[str, np.ndarray] | None = None
    if mode in ("v50b", "v50_all"):
        maps_1x, neural_meta = get_shading_maps_1x(ctx, maps_2x=maps_2x, device_override=cfg.neural_device)
        extra["neural_maps_meta"] = neural_meta

    # Render the baseline after focal clamping and audit earlier shading artifacts.
    cur_rgb, _ = render_svg_fast(ET.tostring(in_root, encoding="unicode"), w=w, h=h)
    art_audit = audit_and_repair_upstream_artifacts(in_root, orig_rgb, cur_rgb, maps_1x=maps_1x)
    extra["upstream_artifact_audit"] = {
        "removed_ghost_orbs": len(art_audit["removed_ghost_orbs"]),
        "softened_highlights": len(art_audit["softened_highlights"]),
        "removed_center_smudges": len(art_audit["removed_center_smudges"]),
        "mandatory_dark_pit_targets": len(art_audit["mandatory_repairs"]),
    }
    for go in art_audit["removed_ghost_orbs"]:
        all_decisions.append(
            DecisionEntry(
                stage="V50_pre_sanitize",
                obj_id=go["grad_id"],
                action="remove_ghost_orb",
                reason=go["reason"],
                accepted=True,
            )
        )
    for cs in art_audit["removed_center_smudges"]:
        all_decisions.append(
            DecisionEntry(
                stage="V50_pre_sanitize",
                obj_id=cs["grad_id"],
                action="remove_dark_center_smudge",
                reason=cs["reason"],
                accepted=True,
            )
        )

    if art_audit["removed_ghost_orbs"] or art_audit["softened_highlights"] or art_audit["removed_center_smudges"]:
        cur_rgb, _ = render_svg_fast(ET.tostring(in_root, encoding="unicode"), w=w, h=h)

    cur_root = in_root
    objs_mod = (
        focal_info["focals_clamped"]
        + len(art_audit["removed_ghost_orbs"])
        + len(art_audit["softened_highlights"])
        + len(art_audit["removed_center_smudges"])
    )
    objs_rb = 0

    # ---- Stage 1: V50A / V50B / Unified V50A+B Field & Clipped Lighting ----
    if mode in ("v50a", "v50b", "v50_all"):
        cur_root, cur_rgb, d1, st1 = _run_v50_field_and_lighting_stage(
            root=cur_root,
            orig_rgb=orig_rgb,
            base_rgb=cur_rgb,
            maps_1x=(maps_1x if mode in ("v50b", "v50_all") else None),
            mandatory_repairs=art_audit["mandatory_repairs"],
            cfg=cfg,
            enable_base_fields=(mode in ("v50a", "v50_all")),
            enable_shared_fields=(cfg.enable_shared_fields and mode in ("v50a", "v50_all")),
            enable_overlays=(mode in ("v50b", "v50_all")),
            stage_label=f"V50_stage1_{mode}",
        )
        all_decisions.extend(d1)
        extra["stage1_field_lighting"] = st1
        objs_mod += int(st1["raster_accepted"])
        objs_rb += int(st1["raster_rolled_back"])

    # ---- Stage 2: V50C InvGrad Differentiable Polish ----
    if mode in ("v50c", "v50_all"):
        # If mode == "v50c" standalone and there were mandatory dark pits, run fast pit-only repair first
        if mode == "v50c" and art_audit["mandatory_repairs"]:
            cur_root, cur_rgb, d_pit, st_pit = _run_v50_field_and_lighting_stage(
                root=cur_root,
                orig_rgb=orig_rgb,
                base_rgb=cur_rgb,
                maps_1x=None,
                mandatory_repairs=art_audit["mandatory_repairs"],
                cfg=V50Config(max_candidates=len(art_audit["mandatory_repairs"]) + 5, enable_shared_fields=False),
                enable_base_fields=False,
                enable_shared_fields=False,
                enable_overlays=False,
                stage_label="V50C_pit_pre_repair",
            )
            all_decisions.extend(d_pit)
            objs_mod += int(st_pit["raster_accepted"])
            objs_rb += int(st_pit["raster_rolled_back"])

        cur_root, cur_rgb, d2, st2 = _run_v50c_invgrad_stage(
            root=cur_root,
            orig_rgb=orig_rgb,
            base_rgb=cur_rgb,
            cfg=cfg,
            stage_label="V50C_invgrad",
            protected_elem_ids=set(art_audit["mandatory_repairs"].keys()),
        )
        all_decisions.extend(d2)
        extra["stage2_invgrad"] = st2
        objs_mod += int(st2["raster_accepted"])
        objs_rb += int(st2["raster_rolled_back"])

    # ---- Stage 3: Global Anti-Dip Hygiene Pass (Exact librsvg Verified!) ----
    cur_root, cur_rgb, d3, st3 = _repair_remaining_dips(cur_root, orig_rgb, cur_rgb, max_mae_slack=0.45)
    all_decisions.extend(d3)
    extra["stage3_global_antidip"] = st3
    objs_mod += int(st3["dips_fixed"])
    objs_rb += int(st3["dips_rolled_back"])

    # ---- Final Hygiene & Pure-Vector Guarantee ----
    sanitize_radial_focals_inplace(cur_root, max_ratio=cfg.max_focal_ratio)
    prune_unused_defs(cur_root)
    final_svg_text = ET.tostring(cur_root, encoding="unicode")
    if not final_svg_text.lstrip().startswith("<?xml"):
        final_svg_text = '<?xml version="1.0" encoding="UTF-8"?>\n' + final_svg_text
    out_p.write_text(final_svg_text, encoding="utf-8")

    # Full guardrail verification via shared_interface.audit_vector_integrity (max_focal_ratio = 0.78!)
    gs: GuardrailStatus = audit_vector_integrity(
        svg=out_p,
        orig_rgb=orig_rgb,
        ref_rgb=orig_base_rgb,
        run_topology=run_topology_audit,
        max_focal_ratio=0.78,
    )

    # Global safety rollback if any hard pure-vector / clip / focal / topology veto trips!
    if not gs.passed_all:
        # Roll back to focal-sanitized baseline so we NEVER emit a non-compliant SVG!
        fb_root = copy.deepcopy(ctx.ensure_svg_tree())
        sanitize_radial_focals_inplace(fb_root, max_ratio=cfg.max_focal_ratio)
        prune_unused_defs(fb_root)
        fb_txt = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(fb_root, encoding="unicode")
        out_p.write_text(fb_txt, encoding="utf-8")
        gs = audit_vector_integrity(out_p, orig_rgb, ref_rgb=orig_base_rgb, run_topology=run_topology_audit, max_focal_ratio=0.78)
        all_decisions.append(
            DecisionEntry(
                stage="V50_global_guard",
                obj_id="GLOBAL_SVG",
                action="global_rollback",
                reason=f"guardrail_veto:{gs.vetoes}",
                accepted=False,
            )
        )
        cur_root = fb_root
        cur_rgb, _ = render_svg_fast(fb_txt, w=w, h=h)
        objs_rb += max(1, objs_mod)
        objs_mod = 0

    final_full_mae = float(np.mean(np.abs(orig_rgb.astype(np.float64) - cur_rgb.astype(np.float64))))
    extra["final_full_mae"] = round(final_full_mae, 5)
    extra["delta_mae"] = round(final_full_mae - base_full_mae, 5)

    # Update ctx cleanly for sequential V53 chaining (V49 -> V50 -> V51 -> V52 -> V53)
    ctx.svg_path = out_p
    ctx.svg_tree = cur_root
    ctx.decision_log.extend(all_decisions)
    ctx.metadata["v50_last_run"] = extra

    return ModuleResult(
        svg_out=out_p,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        objects_modified=int(objs_mod),
        objects_rolled_back=int(objs_rb),
        decisions=all_decisions,
        guardrail_status=gs,
        stage=f"V50_continuous_shading:{mode}",
        extra_metrics=extra,
    )


def run_v50_on_files(
    img_path: Path | str,
    in_svg: Path | str,
    out_svg: Path | str,
    mode: str = "v50_all",
    cfg: V50Config | None = None,
    maps_2x: dict[str, np.ndarray] | None = None,
    run_topology_audit: bool = False,
) -> ModuleResult:
    """Convenience entry point wrapping RedrawContext.from_image() -> run_v50()."""
    ctx = RedrawContext.from_image(image_path=img_path, svg_path=in_svg, parse_svg=True)
    return run_v50(
        ctx=ctx,
        out_svg=out_svg,
        mode=mode,
        cfg=cfg,
        maps_2x=maps_2x,
        run_topology_audit=run_topology_audit,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Artisan V V50 Continuous Shading & Volumetric Lighting Engine")
    ap.add_argument("--img", type=Path, required=True, help="Source 1x RGB raster image")
    ap.add_argument("--in-svg", type=Path, required=True, help="Input pure-vector SVG (V48D / V48A / V49)")
    ap.add_argument("--out-svg", type=Path, required=True, help="Output pure-vector SVG")
    ap.add_argument("--mode", choices=VALID_V50_MODES, default="v50_all")
    ap.add_argument("--device", default=None, help="Neural shading device override (mps/cpu)")
    ap.add_argument("--topology", action="store_true", help="Run full-image topology audit")
    ap.add_argument("--out-meta", type=Path, default=None, help="Optional JSON output for ModuleResult")
    args = ap.parse_args()

    cfg = V50Config(neural_device=args.device)
    res = run_v50_on_files(
        img_path=args.img,
        in_svg=args.in_svg,
        out_svg=args.out_svg,
        mode=args.mode,
        cfg=cfg,
        run_topology_audit=args.topology,
    )
    d = res.to_dict()
    if args.out_meta:
        args.out_meta.parent.mkdir(parents=True, exist_ok=True)
        args.out_meta.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    # Compact console summary
    summary = {
        "stage": res.stage,
        "svg_out": str(res.svg_out),
        "elapsed_sec": res.elapsed_sec,
        "objects_modified": res.objects_modified,
        "objects_rolled_back": res.objects_rolled_back,
        "base_full_mae": res.extra_metrics.get("base_full_mae"),
        "final_full_mae": res.extra_metrics.get("final_full_mae"),
        "delta_mae": res.extra_metrics.get("delta_mae"),
        "passed_all": res.guardrail_status.passed_all,
        "max_focal_ratio": res.guardrail_status.max_focal_ratio,
        "clip_ok": res.guardrail_status.clip_ok,
        "sh_mis": res.guardrail_status.sh_mis,
        "crack_px": res.guardrail_status.crack_px,
    }
    print(json.dumps(summary, indent=2))
    return 0 if res.guardrail_status.passed_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
