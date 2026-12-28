#!/usr/bin/env python3
"""Pure-Vector Intrinsic-Guided SVG Gradient & Shading Reconstruction Engine (03_shading).

Consumes:
  - An upstream pure-vector SVG (e.g., from frozen `sci-vector-core-v42a2`)
  - Target 1x RGB image `(H, W, 3)` uint8
  - 2x intrinsic shading maps from `ShadingIntrinsicNetV2`:
      `albedo_2x`, `shading_2x`, `normal_2x`, `highlight_mask`, `shadow_mask`,
      `shading_grad_mask`, `alpha_mask`, `material_type`

Produces:
  - A 100% pure-vector Illustrator-native SVG 1.1 (0 <image>, 0 data:image/, 0 <foreignObject>,
    0 <feGaussianBlur>, 0 dangling/orphaned <clipPath>, focal <= 0.76r, ShMis == 0, 0 new cracks).
  - Upgraded 3-5 stop continuous <linearGradient> / elliptical off-center <radialGradient> /
    curved-arc tubular <radialGradient> / concave cavity AO <radialGradient> with strict anti-dip
    monotonic luminance verification.
  - High-confidence pure-vector specular highlight & soft chromatic shadow overlays cleanly
    constrained by zero-duplication `<clipPath><use href="#..."/></clipPath>` (or unclipped
    native `<ellipse>` when strictly inside eroded pure interior).
  - Exact per-region raster verification (`resvg_py` if binary available, else exact librsvg/sharp
    renderer matching `artisan_iv_eval.py`) with atomic per-object rollback to original V42A2 fill!

Public API (for 11_fusion & eval):
  - synthesize_svg_shading(input_svg, orig_rgb_or_path, maps_2x, output_svg, cfg=None) -> dict
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common.contract import (  # noqa: E402
    A4_ROOT,
    CORE_ROOT,
    SCIVECTOR_LABS_ROOT,
    assert_lab_write_path,
    check_pure_vector_svg,
    load_rgb_on_white,
)

if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))
ME_SRC = SCIVECTOR_LABS_ROOT / "MaterialEngine" / "src"
if str(ME_SRC) not in sys.path:
    sys.path.insert(0, str(ME_SRC))

from benchmarks.topology_audit import parse_svg_path_subpaths  # noqa: E402
from material_engine.raster import render_svg_to_rgb as _me_render_svg_to_rgb  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

MAX_FOCAL_RATIO = 0.76


# ---------------------------------------------------------------------------
# Configuration & Data Structures
# ---------------------------------------------------------------------------
@dataclass
class ShadingSynthConfig:
    min_region_area_1x: int = 24
    max_region_area_frac: float = 0.55
    flat_orig_de_p90: float = 2.8
    flat_luma_std: float = 1.6
    max_focal_ratio: float = MAX_FOCAL_RATIO
    enable_base_gradients: bool = True
    enable_highlights: bool = True
    enable_shadows: bool = True
    enable_joint_resolve: bool = True
    enable_raster_verify: bool = True
    # Analytical pre-gate margins
    fast_min_mae_gain: float = 0.08
    fast_alt_mae_tol: float = 0.02
    fast_alt_grad_gain: float = 0.03
    # Exact raster verification margins
    exact_min_mae_gain: float = 0.04
    exact_max_gcorr_drop: float = 0.015
    exact_max_shcont_drop: float = 0.025
    exact_max_hole_drift: float = 1.8
    # Translucent / protected-object guard
    protect_low_contrast_circles: bool = True
    max_candidates: int = 900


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
    shape: str  # "ellipse" | "rect"
    attrs: dict[str, str]
    grad: LinearGradSpec | RadialGradSpec
    unclipped: bool = False


@dataclass
class RegionCandidate:
    elem_idx: int
    elem_id: str
    geom_class: str  # "radial_3d" | "tubular" | "cavity_ao" | "linear_grad"
    base_grad: LinearGradSpec | RadialGradSpec | None
    overlays: list[OverlaySpec] = field(default_factory=list)
    fast_base_mae: float = 0.0
    fast_cand_mae: float = 0.0
    fast_grad_gain: float = 0.0


# ---------------------------------------------------------------------------
# Fast Exact SVG Rasterizer (resvg_py if native binary works, else librsvg/sharp)
# ---------------------------------------------------------------------------
def render_svg_exact(svg_text_or_path: str | Path, width: int, height: int) -> tuple[np.ndarray, str]:
    """Render SVG to 1x RGB uint8 using resvg_py (if available) or exact librsvg/sharp."""
    if isinstance(svg_text_or_path, Path):
        svg_text = svg_text_or_path.read_text(encoding="utf-8", errors="replace")
    else:
        svg_text = svg_text_or_path

    # Prefer resvg_py if its compiled extension is present
    try:
        import resvg_py  # type: ignore

        if hasattr(resvg_py, "svg_to_bytes"):
            from io import BytesIO
            from PIL import Image

            png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height)
            im = Image.open(BytesIO(png_bytes))
            if im.mode == "RGBA":
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert("RGB")
            else:
                im = im.convert("RGB")
            return np.asarray(im, dtype=np.uint8), "resvg_py"
    except Exception:
        pass

    rgb = _me_render_svg_to_rgb(svg_text, scale=1.0, background="#ffffff", target_size=(width, height))
    return rgb, "librsvg_sharp"


# ---------------------------------------------------------------------------
# Color, Formatting, Anti-Dip & Exact SVG 1.1 Gradient Math
# ---------------------------------------------------------------------------
def _fmt(v: float, dec: int = 2) -> str:
    s = f"{float(v):.{dec}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r = max(0, min(255, int(rgb[0])))
    g = max(0, min(255, int(rgb[1])))
    b = max(0, min(255, int(rgb[2])))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb_luma_arr(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _rgb_luma_scalar(c: tuple[int, int, int] | np.ndarray) -> float:
    return float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])


def _pava_monotonic(vals: np.ndarray, increasing: bool = True) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (exact L2 isotonic regression) for monotonic stop luminance."""
    y = np.asarray(vals, dtype=np.float64).copy()
    if not increasing:
        y = -y
    n = y.size
    blocks: list[list[float]] = []  # [sum, count]
    for v in y:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out = np.empty(n, dtype=np.float64)
    idx = 0
    for s, c in blocks:
        cnt = int(round(c))
        out[idx : idx + cnt] = s / c
        idx += cnt
    return out if increasing else -out


def count_poisoned_stop_dips(stops: tuple[StopSpec, ...]) -> int:
    """Strict anti-dip detector matching V42A2 & artisan_evaluator (with tighter safety margin)."""
    ord_s = sorted(stops, key=lambda s: s.offset)
    if len(ord_s) < 3:
        return 0
    dips = 0
    for k in range(1, len(ord_s) - 1):
        c0 = np.array(ord_s[k - 1].color, dtype=np.float64)
        c1 = np.array(ord_s[k].color, dtype=np.float64)
        c2 = np.array(ord_s[k + 1].color, dtype=np.float64)
        l0, l1, l2 = _rgb_luma_scalar(c0), _rgb_luma_scalar(c1), _rgb_luma_scalar(c2)
        if min(l0, l2) - l1 >= 14.0:
            dips += 1
            continue
        mid = 0.5 * (c0 + c2)
        dev = float(np.linalg.norm(c1 - mid))
        flank = float(np.linalg.norm(c0 - c2))
        if dev >= 23.0 and flank <= 70.0:
            dips += 1
    return dips


def sanitize_anti_dip_stops(
    stops: tuple[StopSpec, ...],
    enforce_monotonic_luma: int = 0,  # 0=auto, +1=increasing, -1=decreasing
) -> tuple[StopSpec, ...]:
    """Enforce zero dark-dip, zero dirty-grey mid-stop, and optional monotonic luminance."""
    ord_s = sorted(stops, key=lambda s: s.offset)
    if len(ord_s) < 3:
        return tuple(ord_s)

    cols = np.array([s.color for s in ord_s], dtype=np.float64)
    offs = np.array([s.offset for s in ord_s], dtype=np.float64)
    ops = [s.opacity for s in ord_s]

    # Optional monotonic luminance projection (prevents any luminance dip on domes/cavities!)
    if enforce_monotonic_luma != 0:
        lumas = _rgb_luma_arr(cols)
        target_l = _pava_monotonic(lumas, increasing=(enforce_monotonic_luma > 0))
        delta_l = target_l - lumas
        cols = np.clip(cols + delta_l[:, None], 0.0, 255.0)

    # Iterative anti-dip & dirty-grey saturation check
    for _ in range(6):
        changed = False
        for k in range(1, len(ord_s) - 1):
            c0, c1, c2 = cols[k - 1], cols[k], cols[k + 1]
            l0, l1, l2 = _rgb_luma_scalar(c0), _rgb_luma_scalar(c1), _rgb_luma_scalar(c2)
            span = max(offs[k + 1] - offs[k - 1], 1e-6)
            frac = (offs[k] - offs[k - 1]) / span
            interp = c0 * (1.0 - frac) + c2 * frac
            mid = 0.5 * (c0 + c2)

            is_dark_dip = (min(l0, l2) - l1 >= 12.0) and (_rgb_luma_scalar(interp) - l1 >= 8.0)
            is_spike = (float(np.linalg.norm(c1 - mid)) >= 22.0) and (float(np.linalg.norm(c0 - c2)) <= 70.0)

            # Guard against muddy desaturated grey mid-stops between two chromatic endpoints
            sat0 = float(np.max(c0) - np.min(c0))
            sat1 = float(np.max(c1) - np.min(c1))
            sat2 = float(np.max(c2) - np.min(c2))
            is_muddy_grey = (min(sat0, sat2) >= 28.0) and (sat1 < min(sat0, sat2) * 0.55) and (l1 < max(l0, l2) - 5.0)

            if is_dark_dip or is_spike or is_muddy_grey:
                cols[k] = np.clip(0.88 * interp + 0.12 * c1, 0.0, 255.0)
                if float(np.linalg.norm(cols[k] - mid)) >= 22.0 and float(np.linalg.norm(c0 - c2)) <= 70.0:
                    cols[k] = np.clip(interp, 0.0, 255.0)
                changed = True
        if not changed:
            break

    out = tuple(
        StopSpec(
            offset=float(np.clip(offs[i], 0.0, 1.0)),
            color=(int(round(cols[i, 0])), int(round(cols[i, 1])), int(round(cols[i, 2]))),
            opacity=float(np.clip(ops[i], 0.0, 1.0)),
        )
        for i in range(len(ord_s))
    )
    return out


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
    max_focal_ratio: float = MAX_FOCAL_RATIO,
) -> np.ndarray:
    """Exact W3C SVG 1.1 off-center elliptical radialGradient t in [0, 1]."""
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


def fit_anti_dip_stops_lsq(
    t: np.ndarray,
    rgb: np.ndarray,
    n_stops: int = 4,
    weights: np.ndarray | None = None,
    smooth_reg: float = 0.07,
    enforce_monotonic_luma: int = 0,
    trans_T: np.ndarray | None = None,
    overlay_C: np.ndarray | None = None,
) -> tuple[StopSpec, ...]:
    """Fit smooth 3-5 stops via D2-regularized weighted LSQ + strict anti-dip verification.

    When `trans_T` (N,) and `overlay_C` (N,3) are supplied, performs exact joint source-over
    co-optimization solving `T * B(t) * C_stops + overlay_C ≈ rgb`!
    """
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

    raw = tuple(
        StopSpec(
            offset=float(knots[i]),
            color=(int(round(C[i, 0])), int(round(C[i, 1])), int(round(C[i, 2]))),
            opacity=1.0,
        )
        for i in range(K)
    )
    return sanitize_anti_dip_stops(raw, enforce_monotonic_luma=enforce_monotonic_luma)


# ---------------------------------------------------------------------------
# Downsampling 2x Intrinsic Maps -> 1x with Exact Normal Renormalization
# ---------------------------------------------------------------------------
def downsample_maps_2x_to_1x(maps_2x: dict[str, np.ndarray], h1: int, w1: int) -> dict[str, np.ndarray]:
    def _ds_scalar(a: np.ndarray) -> np.ndarray:
        af = a.astype(np.float32)
        if af.shape == (h1 * 2, w1 * 2):
            return af.reshape(h1, 2, w1, 2).mean(axis=(1, 3)).astype(np.float32)
        return cv2.resize(af, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _ds_rgb(a: np.ndarray) -> np.ndarray:
        af = a.astype(np.float32)
        if af.shape == (h1 * 2, w1 * 2, 3):
            return af.reshape(h1, 2, w1, 2, 3).mean(axis=(1, 3)).astype(np.float32)
        return cv2.resize(af, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)

    nrm = _ds_rgb(maps_2x["normal_2x"])
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nlen > 1e-4, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # 2x2 mode for material_type
    mat2 = maps_2x["material_type"].astype(np.uint8)
    if mat2.shape == (h1 * 2, w1 * 2):
        stack = np.stack([mat2[0::2, 0::2], mat2[0::2, 1::2], mat2[1::2, 0::2], mat2[1::2, 1::2]], axis=-1)
        counts = np.zeros((h1, w1, 7), dtype=np.float32)
        for c in range(7):
            counts[:, :, c] = np.sum(stack == c, axis=-1)
        counts[:, :, 0] -= 0.1
        mat1 = np.argmax(counts, axis=-1).astype(np.uint8)
    else:
        mat1 = cv2.resize(mat2, (w1, h1), interpolation=cv2.INTER_NEAREST).astype(np.uint8)

    return {
        "albedo": _ds_rgb(maps_2x["albedo_2x"]),
        "shading": _ds_scalar(maps_2x["shading_2x"]),
        "normal": nrm.astype(np.float32),
        "highlight": _ds_scalar(maps_2x["highlight_mask"]),
        "shadow": _ds_scalar(maps_2x["shadow_mask"]),
        "shading_grad": _ds_scalar(maps_2x["shading_grad_mask"]),
        "alpha": _ds_scalar(maps_2x.get("alpha_mask", np.ones((h1 * 2, w1 * 2), dtype=np.float32))),
        "material": mat1,
    }


# ---------------------------------------------------------------------------
# SVG Painter's-Order Region Visibility & Hole Extraction
# ---------------------------------------------------------------------------
def _flatten_element_polys(el: ET.Element) -> list[np.ndarray]:
    tag = el.tag.split("}")[-1]
    if tag == "path":
        d = el.attrib.get("d", "")
        if not d:
            return []
        subpaths = parse_svg_path_subpaths(d)
        polys = []
        ts = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
        mt = 1.0 - ts
        for sp in subpaths:
            segs = sp.get("segments", [])
            if not segs:
                continue
            pts: list[tuple[float, float]] = [sp["start"]]
            for seg in segs:
                cmd = seg["cmd"]
                p0 = seg["p0"]
                p1 = seg["p1"]
                ctrl = seg.get("ctrl", [])
                if cmd == "C" and len(ctrl) == 2:
                    c1, c2 = ctrl[0], ctrl[1]
                    b0 = mt * mt * mt
                    b1 = 3.0 * mt * mt * ts
                    b2 = 3.0 * mt * ts * ts
                    b3 = ts * ts * ts
                    xs = b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p1[0]
                    ys = b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p1[1]
                    for x, y in zip(xs, ys):
                        pts.append((float(x), float(y)))
                elif cmd == "Q" and len(ctrl) == 1:
                    c1 = ctrl[0]
                    b0 = mt * mt
                    b1 = 2.0 * mt * ts
                    b2 = ts * ts
                    xs = b0 * p0[0] + b1 * c1[0] + b2 * p1[0]
                    ys = b0 * p0[1] + b1 * c1[1] + b2 * p1[1]
                    for x, y in zip(xs, ys):
                        pts.append((float(x), float(y)))
                else:
                    pts.append((float(p1[0]), float(p1[1])))
            if len(pts) >= 3:
                polys.append(np.asarray(pts, dtype=np.float64))
        return polys
    if tag == "circle":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        r = float(el.attrib.get("r", "0"))
        if r <= 0:
            return []
        th = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        return [np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=-1)]
    if tag == "ellipse":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        rx = float(el.attrib.get("rx", "0"))
        ry = float(el.attrib.get("ry", "0"))
        if rx <= 0 or ry <= 0:
            return []
        th = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        return [np.stack([cx + rx * np.cos(th), cy + ry * np.sin(th)], axis=-1)]
    if tag == "rect":
        x = float(el.attrib.get("x", "0"))
        y = float(el.attrib.get("y", "0"))
        w = float(el.attrib.get("width", "0"))
        h = float(el.attrib.get("height", "0"))
        if w <= 0 or h <= 0:
            return []
        return [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)]
    return []


def build_region_visibility_map(
    layer_el: ET.Element,
    w: int,
    h: int,
    strokes_layer: ET.Element | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Rasterize direct fillable elements of Layer_Illustration in painter's order (exact holes via XOR).

    Also marks nested `<g>` shapes and `Layer_Strokes` as occluded (-2) so overlaid strokes/groups
    never contaminate underlying region gradient fitting!
    """
    vis_id = np.full((h, w), -1, dtype=np.int32)
    regions: list[dict[str, Any]] = []

    def _paint_occluder(sub_el: ET.Element) -> None:
        for d_el in sub_el.iter():
            dtag = d_el.tag.split("}")[-1]
            if dtag not in ("path", "circle", "ellipse", "rect"):
                continue
            polys = _flatten_element_polys(d_el)
            for poly in polys:
                pts_i = np.round(poly).astype(np.int32)
                if d_el.attrib.get("fill", "").strip().lower() not in ("", "none", "transparent"):
                    cv2.fillPoly(vis_id, [pts_i], -2)
                if d_el.attrib.get("stroke", "").strip().lower() not in ("", "none", "transparent"):
                    try:
                        sw = max(1, int(round(float(d_el.attrib.get("stroke-width", "1.5")))))
                    except ValueError:
                        sw = 2
                    cv2.polylines(vis_id, [pts_i], isClosed=False, color=-2, thickness=sw + 1)

    for idx, ch in enumerate(list(layer_el)):
        tag = ch.tag.split("}")[-1]
        if tag == "g":
            _paint_occluder(ch)
            continue
        if tag not in ("path", "circle", "ellipse", "rect"):
            continue
        eid = ch.attrib.get("id", f"Elem_{idx}")
        if eid == "Canvas_Backdrop":
            continue
        fill = (ch.attrib.get("fill", "") or "").strip().lower()
        if fill in ("none", "transparent"):
            continue
        # Skip elements that already carry transform/opacity/clip-path to guarantee zero breakage
        if ch.attrib.get("transform") or ch.attrib.get("clip-path"):
            _paint_occluder(ch)
            continue

        polys = _flatten_element_polys(ch)
        if not polys:
            continue

        # Compute tight bounding box
        all_pts = np.concatenate(polys, axis=0)
        x0 = max(0, int(math.floor(float(all_pts[:, 0].min()))) - 1)
        y0 = max(0, int(math.floor(float(all_pts[:, 1].min()))) - 1)
        x1 = min(w, int(math.ceil(float(all_pts[:, 0].max()))) + 2)
        y1 = min(h, int(math.ceil(float(all_pts[:, 1].max()))) + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue

        # Even-odd fill handles multi-subpath holes accurately!
        bw, bh = x1 - x0, y1 - y0
        local_mask = np.zeros((bh, bw), dtype=np.uint8)
        for poly in polys:
            pts_i = np.round(poly - np.array([[x0, y0]])).astype(np.int32)
            sub_m = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(sub_m, [pts_i], 1)
            local_mask ^= sub_m

        m_bool = local_mask > 0
        if not np.any(m_bool):
            continue
        vis_id[y0:y1, x0:x1][m_bool] = idx
        regions.append(
            {
                "idx": idx,
                "id": eid,
                "tag": tag,
                "el": ch,
                "bbox": (x0, y0, x1, y1),
                "has_holes": len(polys) > 1,
                "is_native": tag in ("circle", "ellipse"),
                "orig_fill": ch.attrib.get("fill", ""),
                "orig_stroke": ch.attrib.get("stroke"),
                "orig_stroke_width": ch.attrib.get("stroke-width"),
            }
        )

    if strokes_layer is not None:
        _paint_occluder(strokes_layer)

    return vis_id, regions


# ---------------------------------------------------------------------------
# Local Perceptual Shading Metrics (MAE, grad_corr, shading_continuity)
# ---------------------------------------------------------------------------
def compute_local_shading_metrics(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    vis_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Return (MAE, grad_corr, shading_continuity) strictly inside region."""
    m = vis_mask
    if int(np.sum(m)) < 8:
        return 0.0, 1.0, 1.0

    mae = float(np.mean(np.abs(orig_patch[m].astype(np.float64) - ren_patch[m].astype(np.float64))))
    h, w = m.shape
    if h < 4 or w < 4:
        return mae, 1.0, 1.0

    r_l = cv2.cvtColor(np.clip(orig_patch, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    s_l = cv2.cvtColor(np.clip(ren_patch, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)

    rgx = cv2.Sobel(r_l, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_l, cv2.CV_32F, 0, 1, ksize=3)
    sgx = cv2.Sobel(s_l, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(s_l, cv2.CV_32F, 0, 1, ksize=3)
    rmag = np.hypot(rgx, rgy)
    smag = np.hypot(sgx, sgy)

    er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    ev = er if int(np.sum(er)) >= 10 else m

    rm_v, sm_v = rmag[ev], smag[ev]
    rm_c, sm_c = rm_v - float(np.mean(rm_v)), sm_v - float(np.mean(sm_v))
    den = float(np.sqrt(np.sum(rm_c * rm_c) * np.sum(sm_c * sm_c)))
    mag_corr = (1.0 if float(np.max(np.abs(rm_v - sm_v))) < 1.5 else 0.0) if den < 1e-6 else float(np.clip(np.sum(rm_c * sm_c) / den, -1.0, 1.0))

    act = ev & (rmag > 2.0)
    if np.any(act):
        dot = rgx[act] * sgx[act] + rgy[act] * sgy[act]
        cos_v = np.where(smag[act] < 1e-3, 0.0, np.clip(dot / np.maximum(1e-4, rmag[act] * smag[act]), -1.0, 1.0))
        dir_cos = float(np.sum(cos_v * rmag[act]) / max(1e-5, float(np.sum(rmag[act]))))
    else:
        dir_cos = 1.0
    grad_corr = 0.5 * mag_corr + 0.5 * dir_cos

    # Shading continuity: directional alignment inside smooth shading band (2 < |∇L| < 24)
    # penalized if predicted gradient collapses to flat zero (banding!)
    sm_band = ev & (rmag > 1.8) & (rmag < 24.0)
    if np.any(sm_band):
        dot_s = rgx[sm_band] * sgx[sm_band] + rgy[sm_band] * sgy[sm_band]
        cos_s = np.where(smag[sm_band] < 0.35, 0.0, np.clip(dot_s / np.maximum(1e-4, rmag[sm_band] * smag[sm_band]), -1.0, 1.0))
        non_flat = (smag[sm_band] >= 0.45).astype(np.float32)
        sh_cont = float(0.65 * np.mean(np.maximum(0.0, cos_s)) + 0.35 * np.mean(non_flat))
    else:
        sh_cont = 1.0

    return mae, grad_corr, sh_cont


# ---------------------------------------------------------------------------
# Intrinsic-Guided Base Gradient Competition (Linear / Radial Dome / Cavity AO / Curved Tube)
# ---------------------------------------------------------------------------
def _analyze_region_intrinsics(
    vis_mask: np.ndarray,
    pure_mask: np.ndarray,
    maps_1x: dict[str, np.ndarray],
    bbox: tuple[int, int, int, int],
) -> dict[str, Any]:
    x0, y0, x1, y1 = bbox
    m = pure_mask if int(np.sum(pure_mask)) >= 12 else vis_mask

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

    # Signed normal divergence: positive => convex dome/tube, negative => concave cavity
    dnx_dx = cv2.Sobel(nrm_p[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dny_dy = cv2.Sobel(nrm_p[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) / 8.0
    k_div = float(np.mean((dnx_dx + dny_dy)[m]))

    # Transverse normal anisotropy (tubes have 1 strong axis across cross-section)
    nxy = nrm_p[m][:, :2].astype(np.float64)
    nxy_c = nxy - np.mean(nxy, axis=0, keepdims=True)
    cov = (nxy_c.T @ nxy_c) / max(1, nxy.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    aniso = float(evals[1] / max(evals[0], 1e-4))
    trans_axis = evecs[:, 1]  # unit vector of dominant normal variation

    # Shading gradient principal axis
    sgx = cv2.Sobel(sh_p, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(sh_p, cv2.CV_32F, 0, 1, ksize=3)
    vx = float(np.mean(sgx[m]))
    vy = float(np.mean(sgy[m]))
    vlen = math.hypot(vx, vy)
    sh_axis = np.array([vx / vlen, vy / vlen], dtype=np.float64) if vlen > 1e-5 else trans_axis

    # Shape aspect ratio from spatial moments
    ys, xs = np.nonzero(vis_mask)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=-1)
    pts_c = pts - np.mean(pts, axis=0, keepdims=True)
    scov = (pts_c.T @ pts_c) / max(1, pts.shape[0])
    sevals, _ = np.linalg.eigh(scov)
    aspect = float(math.sqrt(max(sevals[1], 1.0) / max(sevals[0], 1.0)))

    # Classify geometry for tailored pure-SVG shader competition
    if dom_mat == 6 or (k_div < -0.015 and float(np.mean(shd_p[m])) > 0.22):
        geom_class = "cavity_ao"
    elif dom_mat == 4 or (aniso > 2.6 and aspect > 1.85 and k_div > 0.005):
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
        "mean_shg": float(np.mean(shg_p[m])),
        "p95_hl": float(np.percentile(hl_p[m], 95)),
        "p95_shd": float(np.percentile(shd_p[m], 95)),
        "mean_alpha": float(np.mean(alp_p[m])),
        "sh_range": float(np.percentile(sh_p[m], 95) - np.percentile(sh_p[m], 5)),
    }


def _fit_best_linear_grad(
    grad_id: str,
    gx: np.ndarray,
    gy: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
    seed_axes: list[np.ndarray],
) -> tuple[LinearGradSpec, np.ndarray, float]:
    """Fit clean anti-dip 3-5 stop linearGradient along intrinsic shading/normal axes + fine refinement."""
    cx = float(np.mean(gx))
    cy = float(np.mean(gy))

    # Build deduplicated coarse angles (0..pi) from intrinsic axes + uniform 22.5-deg sweep
    raw_angles: list[float] = [k * math.pi / 8.0 for k in range(8)]
    for ax in seed_axes:
        a = math.atan2(float(ax[1]), float(ax[0])) % math.pi
        raw_angles.extend([a - 0.18, a, a + 0.18])
    angles: list[float] = []
    for a in raw_angles:
        am = a % math.pi
        if all(min(abs(am - b), math.pi - abs(am - b)) > 0.07 for b in angles):
            angles.append(am)

    def _eval_angle(ang: float, n_st: int = 4) -> tuple[LinearGradSpec | None, np.ndarray, float]:
        ux, uy = math.cos(ang), math.sin(ang)
        proj = (gx - cx) * ux + (gy - cy) * uy
        p0, p1 = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
        if p1 - p0 < 1.5:
            return None, np.zeros_like(rgb), 1e9
        x1, y1 = cx + p0 * ux, cy + p0 * uy
        x2, y2 = cx + p1 * ux, cy + p1 * uy
        t = eval_linear_t(gx, gy, x1, y1, x2, y2)
        stops = fit_anti_dip_stops_lsq(t, rgb, n_stops=n_st, weights=w, smooth_reg=0.07)
        if count_poisoned_stop_dips(stops) > 0:
            stops = fit_anti_dip_stops_lsq(t, rgb, n_stops=3, weights=w, smooth_reg=0.10)
        pred, _ = eval_stops(t, stops)
        mae = float(np.mean(np.abs(rgb - pred)))
        return LinearGradSpec(grad_id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops), pred, mae

    best_spec: LinearGradSpec | None = None
    best_pred = np.zeros_like(rgb)
    best_mae = 1e9
    best_ang = 0.0

    for ang in angles:
        sp, pr, m = _eval_angle(ang, n_st=4)
        if sp is not None and m < best_mae:
            best_spec, best_pred, best_mae, best_ang = sp, pr, m, ang

    # Fine ±4° refinement around winning axis
    for da in (-0.07, 0.07):
        sp, pr, m = _eval_angle(best_ang + da, n_st=4)
        if sp is not None and m < best_mae:
            best_spec, best_pred, best_mae, best_ang = sp, pr, m, best_ang + da

    # Allow 5-stop smooth anti-dip linear gradient on larger shaded surfaces
    if gx.size >= 180 and best_spec is not None:
        sp5, pr5, m5 = _eval_angle(best_ang, n_st=5)
        if sp5 is not None and count_poisoned_stop_dips(sp5.stops) == 0 and m5 < best_mae - 0.08:
            best_spec, best_pred, best_mae = sp5, pr5, m5

    assert best_spec is not None
    return best_spec, best_pred, best_mae


def _fit_best_radial_grad(
    grad_id: str,
    gx: np.ndarray,
    gy: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
    sh_vals: np.ndarray,
    hl_vals: np.ndarray,
    shd_vals: np.ndarray,
    geom_class: str,
    max_focal_ratio: float,
) -> tuple[RadialGradSpec | None, np.ndarray, float]:
    """Fit intrinsic-initialized elliptical off-center radialGradient (3-5 stops, zero dip)."""
    if gx.size < 20:
        return None, np.zeros_like(rgb), 1e9

    cx0 = float(np.mean(gx))
    cy0 = float(np.mean(gy))
    span_x = max(2.0, float(np.percentile(gx, 98) - np.percentile(gx, 2)))
    span_y = max(2.0, float(np.percentile(gy, 98) - np.percentile(gy, 2)))
    r0 = max(3.0, 0.56 * math.hypot(span_x, span_y))

    # Intrinsic peak/trough focal initialization
    is_cavity = geom_class == "cavity_ao"
    if is_cavity:
        score = shd_vals - sh_vals
        mono_dir = +1  # dark core (t=0) -> bright rim (t=1)
    else:
        score = sh_vals + 0.6 * hl_vals
        mono_dir = -1  # bright peak (t=0) -> darker edge (t=1)

    thr = float(np.percentile(score, 85))
    top = score >= thr
    fx0 = float(np.mean(gx[top])) if np.any(top) else cx0
    fy0 = float(np.mean(gy[top])) if np.any(top) else cy0

    # Clamp initial focal inside 0.65 * r0
    dfx, dfy = fx0 - cx0, fy0 - cy0
    fd = math.hypot(dfx, dfy)
    if fd > 0.65 * r0 and fd > 1e-6:
        sc = (0.65 * r0) / fd
        fx0, fy0 = cx0 + dfx * sc, cy0 + dfy * sc

    # Estimate initial orientation & eccentricity from spatial moments
    pts = np.stack([gx - cx0, gy - cy0], axis=-1)
    cov = (pts.T @ pts) / max(1, pts.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    ang0 = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
    sy0 = float(np.clip(math.sqrt(max(evals[0], 0.5) / max(evals[1], 0.5)), 0.35, 1.0))

    # Subsample points for ultra-fast Nelder-Mead optimization
    step = max(1, gx.size // 140)
    gx_s, gy_s, rgb_s, w_s = gx[::step], gy[::step], rgb[::step], w[::step]

    def _obj(p: np.ndarray) -> float:
        cx, cy, log_r, dfx_r, dfy_r, log_sy, ang = p
        r = math.exp(float(np.clip(log_r, math.log(2.0), math.log(max(span_x, span_y) * 3.0))))
        sy = math.exp(float(np.clip(log_sy, math.log(0.28), math.log(2.8))))
        fx = cx + float(np.clip(dfx_r, -max_focal_ratio, max_focal_ratio)) * r
        fy = cy + float(np.clip(dfy_r, -max_focal_ratio, max_focal_ratio)) * r
        t = eval_elliptical_radial_t(gx_s, gy_s, cx, cy, r, fx, fy, sy=sy, angle_deg=float(ang), max_focal_ratio=max_focal_ratio)
        stops = fit_anti_dip_stops_lsq(t, rgb_s, n_stops=4, weights=w_s, smooth_reg=0.07, enforce_monotonic_luma=mono_dir)
        pred, _ = eval_stops(t, stops)
        return float(np.mean(np.abs(rgb_s - pred)))

    p_init = np.array([cx0, cy0, math.log(r0), (fx0 - cx0) / r0, (fy0 - cy0) / r0, math.log(sy0), ang0], dtype=np.float64)
    res = minimize(_obj, p_init, method="Nelder-Mead", options={"maxiter": 28, "xatol": 0.55, "fatol": 0.10})
    p_opt = res.x

    cx, cy = float(p_opt[0]), float(p_opt[1])
    r = math.exp(float(np.clip(p_opt[2], math.log(2.0), math.log(max(span_x, span_y) * 3.0))))
    sy = math.exp(float(np.clip(p_opt[5], math.log(0.28), math.log(2.8))))
    ang = float(p_opt[6])
    fx = cx + float(np.clip(p_opt[3], -max_focal_ratio, max_focal_ratio)) * r
    fy = cy + float(np.clip(p_opt[4], -max_focal_ratio, max_focal_ratio)) * r

    # Re-clamp focal strictly inside max_focal_ratio * r
    dfx_f, dfy_f = fx - cx, fy - cy
    fd_f = math.hypot(dfx_f, dfy_f)
    if fd_f > max_focal_ratio * r and fd_f > 1e-6:
        sc = (max_focal_ratio * r) / fd_f
        fx, fy = cx + dfx_f * sc, cy + dfy_f * sc

    t_full = eval_elliptical_radial_t(gx, gy, cx, cy, r, fx, fy, sy=sy, angle_deg=ang, max_focal_ratio=max_focal_ratio)
    best_stops = fit_anti_dip_stops_lsq(t_full, rgb, n_stops=4, weights=w, smooth_reg=0.06, enforce_monotonic_luma=mono_dir)
    best_pred, _ = eval_stops(t_full, best_stops)
    best_mae = float(np.mean(np.abs(rgb - best_pred)))

    # Try 5 stops if large region benefits noticeably without dips
    if gx.size >= 160:
        s5 = fit_anti_dip_stops_lsq(t_full, rgb, n_stops=5, weights=w, smooth_reg=0.06, enforce_monotonic_luma=mono_dir)
        if count_poisoned_stop_dips(s5) == 0:
            p5, _ = eval_stops(t_full, s5)
            m5 = float(np.mean(np.abs(rgb - p5)))
            if m5 < best_mae - 0.12:
                best_stops, best_pred, best_mae = s5, p5, m5

    if count_poisoned_stop_dips(best_stops) > 0:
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
    """Fit an osculating radial gradient along a bent tubular vessel."""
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

    # Algebraic circle fit (Kasa) to spine points: x^2 + y^2 = A*x + B*y + C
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
    # Only valid for gently/moderately curved arcs (not straight lines or tiny loops)
    if r_mid < max_dt * 1.6 or r_mid > span * 4.0:
        return None, np.zeros_like(rgb), 1e9

    d_all = np.hypot(gx - ox, gy - oy)
    r_outer = float(np.percentile(d_all, 98))
    if r_outer <= 2.0:
        return None, np.zeros_like(rgb), 1e9

    # Map t in [0, 1] across outer radius (stops concentrated in [r_inner/r_outer, 1.0])
    t_arc = np.clip(d_all / r_outer, 0.0, 1.0)
    t_min = float(np.percentile(t_arc, 2))
    if 1.0 - t_min < 0.05:
        return None, np.zeros_like(rgb), 1e9

    # Custom knots strictly spanning [t_min, 1.0] across the tube cross-section!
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
    H += 0.05 * (D2.T @ D2)
    rhs_c = (BtW @ rgb) / w_sum
    try:
        C = np.clip(np.linalg.solve(H, rhs_c), 0.0, 255.0)
    except np.linalg.LinAlgError:
        return None, np.zeros_like(rgb), 1e9

    stops = sanitize_anti_dip_stops(
        tuple(
            StopSpec(float(knots[i]), (int(round(C[i, 0])), int(round(C[i, 1])), int(round(C[i, 2]))), 1.0)
            for i in range(K)
        )
    )
    if count_poisoned_stop_dips(stops) > 0:
        return None, np.zeros_like(rgb), 1e9

    pred, _ = eval_stops(t_arc, stops)
    mae = float(np.mean(np.abs(rgb - pred)))
    spec = RadialGradSpec(grad_id=grad_id, cx=ox, cy=oy, r=r_outer, fx=ox, fy=oy, stops=stops, sy=1.0, angle_deg=0.0)
    return spec, pred, mae


# ---------------------------------------------------------------------------
# Pure-Vector Highlight & Soft Shadow Overlay Synthesis
# ---------------------------------------------------------------------------
def _fit_elliptical_overlay(
    kind: str,
    grad_id: str,
    lobe_mask: np.ndarray,
    vis_mask: np.ndarray,
    pure_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    orig_patch: np.ndarray,
    base_patch: np.ndarray,
    min_gain_mae: float = 0.22,
    max_peak_alpha: float = 0.68,
) -> tuple[OverlaySpec | None, np.ndarray, np.ndarray, float]:
    """Fit a smooth 4-stop Gaussian-falloff elliptical pure-SVG overlay (zero banding / zero dip)."""
    x0, y0, x1, y1 = bbox
    ys, xs = np.nonzero(lobe_mask)
    if xs.size < 7:
        return None, np.zeros(0), np.zeros((0, 3)), 1e9

    gx_l = xs.astype(np.float64) + x0 + 0.5
    gy_l = ys.astype(np.float64) + y0 + 0.5
    resid = np.abs(_rgb_luma_arr(orig_patch[lobe_mask]) - _rgb_luma_arr(base_patch[lobe_mask]))
    w = np.maximum(resid, 1.0)
    w_sum = float(np.sum(w))
    cx = float(np.sum(gx_l * w) / w_sum)
    cy = float(np.sum(gy_l * w) / w_sum)

    dx, dy = gx_l - cx, gy_l - cy
    c_xx = float(np.sum(w * dx * dx) / w_sum) + 0.8
    c_yy = float(np.sum(w * dy * dy) / w_sum) + 0.8
    c_xy = float(np.sum(w * dx * dy) / w_sum)
    evals, evecs = np.linalg.eigh(np.array([[c_xx, c_xy], [c_xy, c_yy]], dtype=np.float64))
    bw, bh = max(2, x1 - x0), max(2, y1 - y0)
    rx = float(np.clip(2.1 * math.sqrt(max(evals[1], 0.8)), 2.0, max(bw, bh) * 0.88))
    ry = float(np.clip(2.1 * math.sqrt(max(evals[0], 0.8)), 1.8, max(bw, bh) * 0.88))
    ang = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
    sy = max(0.22, min(1.0, ry / max(rx, 1e-3)))

    # Chromatic color sampled from strongest 35% core of residual lobe
    core_thr = float(np.percentile(resid, 65))
    core_px = orig_patch[lobe_mask][resid >= core_thr]
    if core_px.size == 0:
        core_px = orig_patch[lobe_mask]
    col_f = np.clip(np.median(core_px, axis=0), 0.0, 255.0)
    col_rgb = (int(round(col_f[0])), int(round(col_f[1])), int(round(col_f[2])))

    # Evaluate smooth Gaussian-like opacity curve over entire visible region
    m_ys, m_xs = np.nonzero(vis_mask)
    m_gx = m_xs.astype(np.float64) + x0 + 0.5
    m_gy = m_ys.astype(np.float64) + y0 + 0.5
    t_rad = eval_elliptical_radial_t(m_gx, m_gy, cx, cy, rx, cx, cy, sy=sy, angle_deg=ang)
    prof = np.interp(t_rad, [0.0, 0.35, 0.70, 1.0], [1.0, 0.62, 0.18, 0.0])

    op_m = orig_patch[vis_mask].astype(np.float64)
    bp_m = base_patch[vis_mask].astype(np.float64)
    cur_mae = float(np.mean(np.abs(op_m - bp_m)))

    best_a = 0.0
    best_mae = cur_mae
    for a_try in np.linspace(0.14, max_peak_alpha, 8):
        a_px = a_try * prof
        comp = bp_m * (1.0 - a_px[:, None]) + col_f[None, :] * a_px[:, None]
        m_try = float(np.mean(np.abs(op_m - comp)))
        if m_try < best_mae:
            best_mae = m_try
            best_a = float(a_try)

    if cur_mae - best_mae < min_gain_mae or best_a < 0.14:
        return None, np.zeros(0), np.zeros((0, 3)), cur_mae

    stops = (
        StopSpec(0.0, col_rgb, best_a),
        StopSpec(0.35, col_rgb, best_a * 0.62),
        StopSpec(0.70, col_rgb, best_a * 0.18),
        StopSpec(1.0, col_rgb, 0.0),
    )
    grad = RadialGradSpec(grad_id=grad_id, cx=cx, cy=cy, r=rx, fx=cx, fy=cy, stops=stops, sy=sy, angle_deg=ang)

    # Check if ellipse lies 100% strictly inside pure_mask -> emit clean unclipped native <ellipse>!
    unclipped = False
    if np.any(pure_mask):
        th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        ex = cx + rx * np.cos(th) * ca - ry * np.sin(th) * sa
        ey = cy + rx * np.cos(th) * sa + ry * np.sin(th) * ca
        ix = np.round(ex - x0 - 0.5).astype(np.int32)
        iy = np.round(ey - y0 - 0.5).astype(np.int32)
        ph, pw = pure_mask.shape
        if np.all((ix >= 0) & (ix < pw) & (iy >= 0) & (iy < ph)):
            unclipped = bool(np.all(pure_mask[iy, ix]))

    el_attrs: dict[str, str] = {"cx": _fmt(cx, 1), "cy": _fmt(cy, 1), "rx": _fmt(rx, 1), "ry": _fmt(ry, 1)}
    if abs(ang) >= 0.8 and abs(rx - ry) >= 0.4:
        el_attrs["transform"] = f"rotate({_fmt(ang, 1)} {_fmt(cx, 1)} {_fmt(cy, 1)})"

    a_vec = best_a * prof
    c_vec = np.broadcast_to(col_f[None, :], (m_gx.size, 3)) * a_vec[:, None]
    return OverlaySpec(kind=kind, shape="ellipse", attrs=el_attrs, grad=grad, unclipped=unclipped), a_vec, c_vec, best_mae


# ---------------------------------------------------------------------------
# XML Gradient / Overlay Serialization & Zero-Orphan <defs> Pruning
# ---------------------------------------------------------------------------
def _make_grad_element(spec: LinearGradSpec | RadialGradSpec) -> ET.Element:
    if isinstance(spec, LinearGradSpec):
        el = ET.Element(
            f"{{{SVG_NS}}}linearGradient",
            {
                "id": spec.grad_id,
                "gradientUnits": "userSpaceOnUse",
                "x1": _fmt(spec.x1, 2),
                "y1": _fmt(spec.y1, 2),
                "x2": _fmt(spec.x2, 2),
                "y2": _fmt(spec.y2, 2),
            },
        )
    else:
        attrs = {
            "id": spec.grad_id,
            "gradientUnits": "userSpaceOnUse",
            "cx": _fmt(spec.cx, 2),
            "cy": _fmt(spec.cy, 2),
            "r": _fmt(spec.r, 2),
            "fx": _fmt(spec.fx, 2),
            "fy": _fmt(spec.fy, 2),
        }
        if abs(spec.sy - 1.0) >= 0.025 or abs(spec.angle_deg) >= 0.8:
            parts = [f"translate({_fmt(spec.cx, 1)} {_fmt(spec.cy, 1)})"]
            if abs(spec.angle_deg) >= 0.8:
                parts.append(f"rotate({_fmt(spec.angle_deg, 1)})")
            if abs(spec.sy - 1.0) >= 0.025:
                parts.append(f"scale(1 {_fmt(spec.sy, 3)})")
            parts.append(f"translate({_fmt(-spec.cx, 1)} {_fmt(-spec.cy, 1)})")
            attrs["gradientTransform"] = " ".join(parts)
        el = ET.Element(f"{{{SVG_NS}}}radialGradient", attrs)

    for st in sorted(spec.stops, key=lambda s: s.offset):
        s_attrs = {"offset": _fmt(st.offset, 3), "stop-color": _rgb_to_hex(st.color)}
        if st.opacity < 0.999:
            s_attrs["stop-opacity"] = _fmt(st.opacity, 3)
        ET.SubElement(el, f"{{{SVG_NS}}}stop", s_attrs)
    return el


def _prune_unused_defs(root: ET.Element) -> dict[str, int]:
    """Transitively prune unreferenced gradients & clipPaths from <defs> (guarantees clip_ok=True)."""
    defs = None
    for ch in root:
        if ch.tag.split("}")[-1] == "defs":
            defs = ch
            break
    if defs is None:
        return {"pruned_defs": 0}

    # Collect all referenced IDs outside <defs>
    ref_re = re.compile(r"url\(#([^)\s]+)\)")
    used: set[str] = set()
    for el in root.iter():
        if el is defs:
            continue
        # Only skip children directly inside defs during initial pass
        for k, v in el.attrib.items():
            for m in ref_re.findall(v):
                used.add(m)
            if k.endswith("href") and v.startswith("#"):
                used.add(v[1:])

    # Subtract IDs referenced ONLY inside <defs> first, then compute transitive closure from body
    body_used: set[str] = set()
    defs_children = list(defs)
    defs_set = {el for d in defs_children for el in d.iter()}
    for el in root.iter():
        if el is defs or el in defs_set:
            continue
        for k, v in el.attrib.items():
            for m in ref_re.findall(v):
                body_used.add(m)
            if k.endswith("href") and v.startswith("#"):
                body_used.add(v[1:])

    id_to_def = {d.attrib.get("id", ""): d for d in defs_children if d.attrib.get("id")}
    frontier = list(body_used)
    keep_ids: set[str] = set(body_used)
    while frontier:
        cur = frontier.pop()
        d_el = id_to_def.get(cur)
        if d_el is None:
            continue
        for sub in d_el.iter():
            for k, v in sub.attrib.items():
                for m in ref_re.findall(v):
                    if m not in keep_ids:
                        keep_ids.add(m)
                        frontier.append(m)
                if k.endswith("href") and v.startswith("#"):
                    tid = v[1:]
                    if tid not in keep_ids:
                        keep_ids.add(tid)
                        frontier.append(tid)

    pruned = 0
    for d in defs_children:
        did = d.attrib.get("id")
        if did and did not in keep_ids:
            defs.remove(d)
            pruned += 1
    return {"pruned_defs": pruned}


def _patch_svg_with_candidates(
    base_tree: ET.ElementTree,
    layer_tag_id: str,
    candidates: dict[int, RegionCandidate],
) -> ET.ElementTree:
    """Apply accepted RegionCandidates in-place onto a deep copy of base_tree (0 contour drift!)."""
    tree = copy.deepcopy(base_tree)
    root = tree.getroot()

    defs = None
    layer = root if not layer_tag_id else None
    for ch in root:
        t = ch.tag.split("}")[-1]
        if t == "defs":
            defs = ch
        elif layer_tag_id and t == "g" and ch.attrib.get("id") == layer_tag_id:
            layer = ch
    if defs is None:
        defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, defs)
    if layer is None:
        raise RuntimeError(f"Missing layer {layer_tag_id} in SVG")

    # Map original child index -> element before modifying layer
    orig_children = list(layer)
    for idx, cand in sorted(candidates.items(), reverse=True):
        el = orig_children[idx]
        eid = el.attrib.get("id")
        if not eid:
            eid = cand.elem_id
            el.set("id", eid)

        # Update base fill & matching anti-seam hairline stroke
        if cand.base_grad is not None:
            old_fill = (el.attrib.get("fill", "") or "").strip()
            old_stroke = (el.attrib.get("stroke", "") or "").strip()
            old_sw = el.attrib.get("stroke-width", "")
            defs.append(_make_grad_element(cand.base_grad))
            new_ref = f"url(#{cand.base_grad.grad_id})"
            el.set("fill", new_ref)
            # Keep .3px anti-seam hairline synchronized with new gradient so 0 cracks appear!
            if old_stroke and old_stroke == old_fill:
                try:
                    if float(old_sw or "0") <= 0.65:
                        el.set("stroke", new_ref)
                except ValueError:
                    pass

        # Wrap with pure-vector overlays if present
        if cand.overlays:
            pos = list(layer).index(el)
            grp = ET.Element(f"{{{SVG_NS}}}g", {"id": f"Obj_Sh_{eid}"})
            layer.remove(el)
            grp.append(el)

            needs_clip = any(not ov.unclipped for ov in cand.overlays)
            clip_id = f"ShClip_{eid}"
            if needs_clip:
                cp = ET.SubElement(defs, f"{{{SVG_NS}}}clipPath", {"id": clip_id})
                ET.SubElement(
                    cp,
                    f"{{{SVG_NS}}}use",
                    {"href": f"#{eid}", f"{{{XLINK_NS}}}href": f"#{eid}"},
                )

            for ov in cand.overlays:
                defs.append(_make_grad_element(ov.grad))
                ov_attrs = dict(ov.attrs)
                ov_attrs["fill"] = f"url(#{ov.grad.grad_id})"
                if not ov.unclipped:
                    ov_attrs["clip-path"] = f"url(#{clip_id})"
                ET.SubElement(grp, f"{{{SVG_NS}}}{ov.shape}", ov_attrs)

            layer.insert(pos, grp)

    _prune_unused_defs(root)
    return tree


def _serialize_tree(tree: ET.ElementTree) -> str:
    return ET.tostring(tree.getroot(), encoding="unicode", xml_declaration=False)


# ---------------------------------------------------------------------------
# Main Pure-Vector SVG Shading Synthesis Entry Point
# ---------------------------------------------------------------------------
def synthesize_svg_shading(
    input_svg: Path | str,
    orig_rgb_or_path: np.ndarray | Path | str,
    maps_2x: dict[str, np.ndarray],
    output_svg: Path | str,
    cfg: ShadingSynthConfig | None = None,
) -> dict[str, Any]:
    """Upgrade V42A2 SVG with intrinsic-guided anti-dip gradients & highlight/shadow layers.

    Guarantees:
      - Zero modifications outside Neural_Redraw_Lab (`assert_lab_write_path`).
      - 100% pure-vector SVG 1.1 (`check_pure_vector_svg()` + zero orphaned/dangling clips).
      - Exact per-region raster verification & atomic rollback to original V42A2 fill.
    """
    t0 = time.perf_counter()
    cfg = cfg or ShadingSynthConfig()
    in_svg_p = Path(input_svg)
    out_svg_p = Path(output_svg)
    assert_lab_write_path(out_svg_p)

    orig_rgb = load_rgb_on_white(Path(orig_rgb_or_path)) if not isinstance(orig_rgb_or_path, np.ndarray) else orig_rgb_or_path
    h1, w1 = orig_rgb.shape[:2]

    # Parse base SVG DOM and rasterize exact baseline 1x RGB
    base_tree = ET.parse(in_svg_p)
    base_root = base_tree.getroot()
    base_svg_text = _serialize_tree(base_tree)
    base_rgb, raster_backend = render_svg_exact(base_svg_text, width=w1, height=h1)

    layer = None
    strokes_layer = None
    layer_id = "Layer_Illustration"
    for ch in base_root:
        if ch.tag.split("}")[-1] == "g":
            gid = ch.attrib.get("id", "")
            if gid == layer_id:
                layer = ch
            elif gid == "Layer_Strokes":
                strokes_layer = ch
    if layer is None:
        # Fallback to root if SVG doesn't have Layer_Illustration
        layer = base_root
        layer_id = ""

    # Downsample 2x neural maps -> 1x with exact unit-normal renormalization
    maps_1x = downsample_maps_2x_to_1x(maps_2x, h1=h1, w1=w1)
    vis_id, regions = build_region_visibility_map(layer, w=w1, h=h1, strokes_layer=strokes_layer)

    # Pre-compute OKLab/LAB luminance for fast flat guards
    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    candidates: dict[int, RegionCandidate] = {}
    stats = {
        "regions_total": len(regions),
        "regions_considered": 0,
        "fast_accepted": 0,
        "raster_accepted": 0,
        "raster_rolled_back": 0,
        "highlights_added": 0,
        "shadows_added": 0,
        "by_geom_class": {"radial_3d": 0, "tubular": 0, "cavity_ao": 0, "linear_grad": 0},
    }

    max_area = int(h1 * w1 * cfg.max_region_area_frac)
    erode_k = np.ones((3, 3), np.uint8)

    for reg in regions:
        if stats["fast_accepted"] >= cfg.max_candidates:
            break
        idx = reg["idx"]
        eid = reg["id"]
        x0, y0, x1, y1 = reg["bbox"]
        vis_m = vis_id[y0:y1, x0:x1] == idx
        area = int(np.sum(vis_m))
        if area < cfg.min_region_area_1x or area > max_area:
            continue

        pure_m = cv2.erode(vis_m.astype(np.uint8), erode_k, iterations=1).astype(bool)
        eval_m = pure_m if int(np.sum(pure_m)) >= 12 else vis_m

        orig_patch = orig_rgb[y0:y1, x0:x1]
        base_patch = base_rgb[y0:y1, x0:x1]

        # Flat-region anti-plasticization guard (ZERO fake 3D on flat art!)
        lab_vals = orig_lab[y0:y1, x0:x1][eval_m]
        lab_med = np.median(lab_vals, axis=0, keepdims=True)
        de_p90 = float(np.percentile(np.linalg.norm(lab_vals - lab_med, axis=-1), 90))
        luma_std = float(np.std(_rgb_luma_arr(orig_patch[eval_m].astype(np.float64))))
        if de_p90 < cfg.flat_orig_de_p90 or luma_std < cfg.flat_luma_std:
            continue

        # Protect accurate translucent or low-contrast spheres.
        base_mae_fast = float(np.mean(np.abs(orig_patch[vis_m].astype(np.float64) - base_patch[vis_m].astype(np.float64))))
        intr = _analyze_region_intrinsics(vis_m, pure_m, maps_1x, reg["bbox"])
        if cfg.protect_low_contrast_circles and base_mae_fast < 1.1 and (intr["mean_alpha"] < 0.85 or reg["is_native"] or de_p90 < 6.0):
            continue

        # Require either intrinsic 3D shading signal OR noticeable current base shading error
        is_3d_intr = intr["dom_mat"] in (2, 3, 4, 6) or intr["mean_shg"] > 0.22 or intr["p95_hl"] > 0.35 or intr["p95_shd"] > 0.32
        if not is_3d_intr and base_mae_fast < 2.2:
            continue

        stats["regions_considered"] += 1

        ys, xs = np.nonzero(vis_m)
        gx = xs.astype(np.float64) + x0 + 0.5
        gy = ys.astype(np.float64) + y0 + 0.5
        rgb_v = orig_patch[vis_m].astype(np.float64)
        # Weight eroded pure interior 4x higher than 1px AA border so boundary AA never poisons stops!
        w_v = np.where(pure_m[vis_m], 1.0, 0.25).astype(np.float64)
        sh_v = maps_1x["shading"][y0:y1, x0:x1][vis_m].astype(np.float64)
        hl_v = maps_1x["highlight"][y0:y1, x0:x1][vis_m].astype(np.float64)
        shd_v = maps_1x["shadow"][y0:y1, x0:x1][vis_m].astype(np.float64)

        best_grad: LinearGradSpec | RadialGradSpec | None = None
        best_pred_v = base_patch[vis_m].astype(np.float64)
        best_mae = base_mae_fast
        chosen_class = intr["geom_class"]

        if cfg.enable_base_gradients:
            # 1) Linear gradient along intrinsic shading & normal transverse axes
            lin_spec, lin_pred, lin_mae = _fit_best_linear_grad(
                f"NrlShL_{eid}", gx, gy, rgb_v, w_v, [intr["sh_axis"], intr["trans_axis"]]
            )
            if lin_mae < best_mae - 0.05:
                best_grad, best_pred_v, best_mae = lin_spec, lin_pred, lin_mae

            # 2) Radial dome / concave cavity AO gradient when geometry supports it
            if intr["geom_class"] in ("radial_3d", "cavity_ao") or (area >= 56 and (intr["sh_range"] > 0.16 or lin_mae > 2.2)):
                rad_spec, rad_pred, rad_mae = _fit_best_radial_grad(
                    f"NrlShR_{eid}",
                    gx,
                    gy,
                    rgb_v,
                    w_v,
                    sh_v,
                    hl_v,
                    shd_v,
                    geom_class=intr["geom_class"],
                    max_focal_ratio=cfg.max_focal_ratio,
                )
                if rad_spec is not None and rad_mae < best_mae - 0.08:
                    best_grad, best_pred_v, best_mae = rad_spec, rad_pred, rad_mae

            # 3) Curved tubular arc gradient for bent vessels/organelles
            if intr["geom_class"] == "tubular" or (intr["aspect"] >= 2.1 and area >= 64):
                arc_spec, arc_pred, arc_mae = _fit_curved_tubular_arc_grad(
                    f"NrlShT_{eid}", vis_m, reg["bbox"], gx, gy, rgb_v, w_v
                )
                if arc_spec is not None and arc_mae < best_mae - 0.12:
                    best_grad, best_pred_v, best_mae = arc_spec, arc_pred, arc_mae
                    chosen_class = "tubular"

        # Assemble current predicted patch for overlay residual fitting
        cur_patch = base_patch.astype(np.float64).copy()
        cur_patch[vis_m] = best_pred_v

        overlays: list[OverlaySpec] = []
        ov_alphas: list[np.ndarray] = []
        ov_premults: list[np.ndarray] = []

        # 4) Pure-vector Specular Highlight overlay (gated by neural highlight_mask!)
        # Guardrail from 400% visual QA: require >=55px region, strong highlight confidence & real specular jump,
        # and cap peak alpha <= 0.54 for silky Illustrator sheen (zero harsh white dot artifacts!)
        if cfg.enable_highlights and area >= 55 and intr["p95_hl"] >= 0.42:
            hl_map = maps_1x["highlight"][y0:y1, x0:x1]
            pos_res = _rgb_luma_arr(orig_patch.astype(np.float64)) - _rgb_luma_arr(cur_patch)
            hl_lobe = vis_m & (hl_map >= 0.34) & (pos_res > 8.5)
            if int(np.sum(hl_lobe)) >= 8 and float(np.mean(hl_map[hl_lobe])) >= 0.38:
                # Keep largest connected component to avoid scattered confetti highlights
                n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(hl_lobe.astype(np.uint8), connectivity=8)
                if n_cc > 1:
                    largest = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
                    hl_lobe = cc_lab == largest
                if int(np.sum(hl_lobe)) >= 8 and float(np.percentile(pos_res[hl_lobe], 75)) >= 11.0:
                    ov_hl, a_hl, c_hl, mae_hl = _fit_elliptical_overlay(
                        "highlight", f"NrlHl_{eid}", hl_lobe, vis_m, pure_m, reg["bbox"], orig_patch, cur_patch,
                        min_gain_mae=0.25, max_peak_alpha=0.54,
                    )
                    if ov_hl is not None:
                        overlays.append(ov_hl)
                        ov_alphas.append(a_hl)
                        ov_premults.append(c_hl)
                        best_pred_v = best_pred_v * (1.0 - a_hl[:, None]) + c_hl
                        cur_patch[vis_m] = best_pred_v
                        best_mae = mae_hl

        # 5) Pure-vector Soft Contact / Cast / AO Shadow overlay (gated by neural shadow_mask!)
        if cfg.enable_shadows and area >= 48 and intr["p95_shd"] >= 0.32:
            shd_map = maps_1x["shadow"][y0:y1, x0:x1]
            neg_res = _rgb_luma_arr(cur_patch) - _rgb_luma_arr(orig_patch.astype(np.float64))
            shd_lobe = vis_m & (shd_map >= 0.24) & (neg_res > 5.0)
            if int(np.sum(shd_lobe)) >= 10:
                n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(shd_lobe.astype(np.uint8), connectivity=8)
                if n_cc > 1:
                    largest = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
                    shd_lobe = cc_lab == largest
                ov_sh, a_sh, c_sh, mae_sh = _fit_elliptical_overlay(
                    "shadow", f"NrlSd_{eid}", shd_lobe, vis_m, pure_m, reg["bbox"], orig_patch, cur_patch, min_gain_mae=0.22, max_peak_alpha=0.58
                )
                if ov_sh is not None:
                    # Shadows stay strictly clipped inside region!
                    ov_sh.unclipped = False
                    overlays.append(ov_sh)
                    ov_alphas.append(a_sh)
                    ov_premults.append(c_sh)
                    best_pred_v = best_pred_v * (1.0 - a_sh[:, None]) + c_sh
                    cur_patch[vis_m] = best_pred_v
                    best_mae = mae_sh

        # 6) Joint source-over base-stop co-optimization (prevents double-darkening!)
        if cfg.enable_joint_resolve and best_grad is not None and overlays:
            # Compute effective composite transmission T and accumulated premultiplied overlay C_acc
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
                mono = +1 if chosen_class == "cavity_ao" else (-1 if chosen_class == "radial_3d" else 0)
            s_joint = fit_anti_dip_stops_lsq(
                t_b, rgb_v, n_stops=len(best_grad.stops), weights=w_v, smooth_reg=0.07,
                enforce_monotonic_luma=mono, trans_T=T_eff, overlay_C=C_acc,
            )
            if count_poisoned_stop_dips(s_joint) == 0:
                bp_j, _ = eval_stops(t_b, s_joint)
                comp_j = bp_j * T_eff[:, None] + C_acc
                mae_j = float(np.mean(np.abs(rgb_v - comp_j)))
                if mae_j < best_mae - 0.02:
                    best_grad.stops = s_joint
                    best_pred_v = comp_j
                    cur_patch[vis_m] = comp_j
                    best_mae = mae_j

        if best_grad is None and not overlays:
            continue

        # Fast analytical pre-gate (MAE + local grad_corr + shading_continuity)
        _, b_gc, b_sc = compute_local_shading_metrics(orig_patch, base_patch, vis_m)
        _, c_gc, c_sc = compute_local_shading_metrics(orig_patch, np.clip(cur_patch, 0, 255).astype(np.uint8), vis_m)
        mae_gain = base_mae_fast - best_mae
        grad_gain = (c_gc - b_gc) + (c_sc - b_sc)

        passes_fast = (
            (mae_gain >= cfg.fast_min_mae_gain and c_gc >= b_gc - 0.02 and c_sc >= b_sc - 0.03)
            or (mae_gain >= -cfg.fast_alt_mae_tol and grad_gain >= cfg.fast_alt_grad_gain)
        )
        if not passes_fast:
            continue

        candidates[idx] = RegionCandidate(
            elem_idx=idx,
            elem_id=eid,
            geom_class=chosen_class,
            base_grad=best_grad,
            overlays=overlays,
            fast_base_mae=base_mae_fast,
            fast_cand_mae=best_mae,
            fast_grad_gain=grad_gain,
        )
        stats["fast_accepted"] += 1

    # ---- Exact Full-SVG Raster Verification & Atomic Per-Object Rollback ----
    final_candidates = dict(candidates)
    if cfg.enable_raster_verify and candidates:
        cand_tree = _patch_svg_with_candidates(base_tree, layer_id, candidates)
        cand_rgb, _ = render_svg_exact(_serialize_tree(cand_tree), width=w1, height=h1)

        # Build mask of ALL candidate-modified pixels so adjacent upgraded regions never trigger false hole_drift!
        cand_idx_set = set(candidates.keys())
        mod_mask_full = np.isin(vis_id, list(cand_idx_set))

        reg_by_idx = {r["idx"]: r for r in regions}
        to_rollback: list[int] = []
        rb_reasons: dict[str, int] = {"hole_drift": 0, "no_gain": 0, "grad_drop": 0}
        for idx, cand in candidates.items():
            reg = reg_by_idx[idx]
            x0, y0, x1, y1 = reg["bbox"]
            vis_m = vis_id[y0:y1, x0:x1] == idx
            orig_p = orig_rgb[y0:y1, x0:x1]
            base_p = base_rgb[y0:y1, x0:x1]
            cand_p = cand_rgb[y0:y1, x0:x1]

            b_mae, b_gc, b_sc = compute_local_shading_metrics(orig_p, base_p, vis_m)
            c_mae, c_gc, c_sc = compute_local_shading_metrics(orig_p, cand_p, vis_m)

            # Check non-interference STRICTLY against UNMODIFIED neighbors & holes!
            hole_ok = True
            unmod_other = (~vis_m) & (~mod_mask_full[y0:y1, x0:x1])
            if np.any(unmod_other):
                # Dilate vis_m 2px to check immediate rim / internal pore edges
                rim_adj = (cv2.dilate(vis_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & unmod_other
                if np.any(rim_adj):
                    hole_drift = float(np.mean(np.abs(cand_p[rim_adj].astype(np.float64) - base_p[rim_adj].astype(np.float64))))
                    if hole_drift > cfg.exact_max_hole_drift:
                        hole_ok = False

            mae_gain = b_mae - c_mae
            sh_gain = (c_gc - b_gc) + (c_sc - b_sc)
            was_solid = str(reg.get("orig_fill", "")).strip().startswith("#")
            improved = (
                hole_ok
                and (
                    (mae_gain >= cfg.exact_min_mae_gain and c_gc >= b_gc - cfg.exact_max_gcorr_drop and c_sc >= b_sc - cfg.exact_max_shcont_drop)
                    or (was_solid and mae_gain >= 0.015 and c_gc >= b_gc + 0.006 and c_sc >= b_sc + 0.015)
                    or (mae_gain >= -0.015 and sh_gain >= 0.030 and c_gc >= b_gc - 0.005 and c_sc >= b_sc)
                )
            )
            if not improved:
                to_rollback.append(idx)
                if not hole_ok:
                    rb_reasons["hole_drift"] += 1
                elif mae_gain < cfg.exact_min_mae_gain and sh_gain < 0.030:
                    rb_reasons["no_gain"] += 1
                else:
                    rb_reasons["grad_drop"] += 1

        for idx in to_rollback:
            del final_candidates[idx]
        stats["raster_rolled_back"] = len(to_rollback)
        stats["rollback_reasons"] = rb_reasons

    stats["raster_accepted"] = len(final_candidates)
    for cand in final_candidates.values():
        stats["by_geom_class"][cand.geom_class] = stats["by_geom_class"].get(cand.geom_class, 0) + 1
        for ov in cand.overlays:
            if ov.kind == "highlight":
                stats["highlights_added"] += 1
            elif ov.kind == "shadow":
                stats["shadows_added"] += 1

    # Emit final verified pure-vector SVG
    if final_candidates:
        final_tree = _patch_svg_with_candidates(base_tree, layer_id, final_candidates)
        final_svg_text = _serialize_tree(final_tree)
    else:
        final_svg_text = base_svg_text

    out_svg_p.parent.mkdir(parents=True, exist_ok=True)
    out_svg_p.write_text(final_svg_text, encoding="utf-8")

    # Final hygiene & global delta verification
    hygiene = check_pure_vector_svg(out_svg_p)
    defined_clips = set(re.findall(r'<clipPath[^>]*\bid="([^"]+)"', final_svg_text))
    used_clips = set(re.findall(r'clip-path="url\(#([^")]+)\)"', final_svg_text))
    clip_ok = (len(defined_clips - used_clips) == 0) and (len(used_clips - defined_clips) == 0)

    final_rgb, _ = render_svg_exact(final_svg_text, width=w1, height=h1)
    base_full_mae = float(np.mean(np.abs(orig_rgb.astype(np.float64) - base_rgb.astype(np.float64))))
    final_full_mae = float(np.mean(np.abs(orig_rgb.astype(np.float64) - final_rgb.astype(np.float64))))

    if not hygiene["pure_vector_ok"] or not clip_ok:
        # Safety atomic fallback: never emit a non-compliant SVG
        out_svg_p.write_text(base_svg_text, encoding="utf-8")
        raise RuntimeError(f"SVG compliance guard triggered! hygiene={hygiene}, clip_ok={clip_ok}")

    return {
        "input_svg": str(in_svg_p),
        "output_svg": str(out_svg_p),
        "raster_backend": raster_backend,
        "wall_s": round(time.perf_counter() - t0, 3),
        "base_full_mae": round(base_full_mae, 5),
        "final_full_mae": round(final_full_mae, 5),
        "delta_mae": round(final_full_mae - base_full_mae, 5),
        "clip_ok": clip_ok,
        "svg_hygiene": hygiene,
        "stats": stats,
    }


if __name__ == "__main__":
    from infer_shading import infer_shading_2x, load_shading_sidecar_npz

    p = argparse.ArgumentParser(description="Run pure-vector intrinsic SVG shading synthesizer.")
    p.add_argument("--svg", required=True, help="Input V42A2 SVG")
    p.add_argument("--img", required=True, help="Target 1x RGB image")
    p.add_argument("--out", required=True, help="Output pure-vector SVG inside Neural_Redraw_Lab")
    p.add_argument("--ckpt", default=None, help="Trained ShadingIntrinsicNetV2 checkpoint")
    p.add_argument("--sidecar", default=None, help="Optional precomputed 2x sidecar .npz")
    p.add_argument("--device", default=None, help="Device override for inference (cpu/mps)")
    args = p.parse_args()

    rgb = load_rgb_on_white(Path(args.img))
    if args.sidecar:
        maps_2x, _ = load_shading_sidecar_npz(Path(args.sidecar))
    else:
        maps_2x, _ = infer_shading_2x(rgb, ckpt_path=args.ckpt, device_override=args.device)
    res = synthesize_svg_shading(args.svg, rgb, maps_2x, args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
