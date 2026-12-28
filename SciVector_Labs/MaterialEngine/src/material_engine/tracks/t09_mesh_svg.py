"""Track 09 (M4+): Pure SVG 1.1 Gradient Mesh Approximation.

Adobe Illustrator Gradient Meshes (bicubic Coons patches) have no native SVG 1.1
primitive (SVG 2 `<meshgradient>` is unsupported by Illustrator and librsvg).
This module approximates smooth, non-separable 2D 3D-shaded color fields using
100% pure, standard, Illustrator-compatible SVG 1.1 `<linearGradient>`,
`<radialGradient>`, and `<clipPath>` primitives — ZERO `<meshgradient>`,
ZERO `<image>`, ZERO `<filter>`/`<feGaussianBlur>`, ZERO per-image hacks.

Implemented Mathematical Routes:
  - Route A1 (`coons_strips`):
      PCA / gradient-tensor aligned (M x N) regularized bilinear/Catmull-Rom
      tensor-product color mesh rendered via shingled overlapping horizontal
      `<linearGradient>` strips (eliminates white subpixel cracks).
  - Route A2 (`coons_tensor`):
      Smooth multi-axis cross-faded `<linearGradient>` tensor field (0°, 90°,
      +45°, -45°, ...) with jointly optimized per-stop (color, stop-opacity)
      via exact analytical-gradient Porter-Duff L-BFGS-B. Achieves exact
      bilinear/saddle fidelity with ZERO strip boundaries and ZERO Mach bands
      even at 800% zoom using only 4-6 pure linear gradients.
  - Route B (`rbf_radial`):
      Smooth Multi-Radial Basis Function (anisotropic elliptical `<radialGradient>`)
      field with 6-stop C1 bell-shaped `stop-opacity` falloffs (`1.00 -> 0.86 ->
      0.58 -> 0.28 -> 0.08 -> 0.00`) over a jointly refined linear base. Uses
      coarse-to-fine connected-lobe covariance initialization + vectorized
      unit-normalized Charbonnier-Huber Porter-Duff L-BFGS-B optimization.
      Produces arbitrary curved 2D iso-contours, localized 3D peaks/valleys,
      and specular ridges with ZERO seam cracks at 800% zoom.
  - Route C (`delaunay_gouraud`):
      Adaptive curvature-weighted Delaunay triangulation + global regularized
      least-squares vertex color solver + optimal vertex-ordered barycentric
      2-gradient decomposition per triangle (median-perpendicular base gradient
      + altitude transparent vertex gradient, with outward anti-crack expansion).
  - Hybrid (`hybrid_tensor_rbf`):
      Compact 3-axis smooth Coons `<linearGradient>` global base + jointly
      optimized anisotropic RBF `<radialGradient>` detail lobes.
  - Auto (`auto`, default):
      Pareto-optimal selector between smooth zero-seam routes (`coons_tensor`
      and `rbf_radial`), returning compact 4-6 gradient Coons tensor fields
      when global non-separable shading suffices and adaptive multi-RBF fields
      when localized multi-peak 3D anatomical shading dominates.
"""
from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Delaunay

from ..color import adaptive_knot_offsets, fit_stops_lsq, oklab_delta_e, rgb_to_oklab
from ..raster import eval_paint_on_grid
from ..types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    RadialGradientSpec,
    SceneContext,
    SvgPrimitive,
    VERSION_ORDER,
)

TRACK_ID = "t09_mesh_svg"

MESH_ROUTES: tuple[str, ...] = (
    "auto",
    "coons_tensor",
    "coons_strips",
    "rbf_radial",
    "hybrid_tensor_rbf",
    "delaunay_gouraud",
)

# Smooth C1 bell-shaped stop-opacity profile for SVG 1.1 <radialGradient> RBF kernels:
# flat top at t=0 (no cone cusp) and zero slope at t=1 (no ring Mach band at 800% zoom).
_BELL_T = np.array([0.0, 0.20, 0.40, 0.60, 0.80, 1.0], dtype=np.float64)
_BELL_W = np.array([1.0, 0.86, 0.58, 0.28, 0.08, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Shared Color / Geometry Helpers
# ---------------------------------------------------------------------------


def _safe_pure_mask(region: MaterialRegion) -> np.ndarray:
    if region.pure_mask is not None and int(np.count_nonzero(region.pure_mask)) >= 32:
        return region.pure_mask
    return region.mask


def _stratified_samples(
    mask: np.ndarray,
    x0: int,
    y0: int,
    patch: np.ndarray,
    max_pts: int = 1200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified interior pixel coordinates (gx, gy) and RGB values."""
    ys, xs = np.nonzero(mask)
    n = ys.size
    if n == 0:
        return np.empty(0), np.empty(0), np.empty((0, 3))
    if n > max_pts:
        idx = np.linspace(0, n - 1, max_pts, dtype=np.int32)
        ys = ys[idx]
        xs = xs[idx]
    gx = xs.astype(np.float64) + float(x0) + 0.5
    gy = ys.astype(np.float64) + float(y0) + 0.5
    cols = patch[ys, xs].astype(np.float64)
    return gx, gy, cols


def _fit_linear_base(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    n_stops: int = 5,
    grad_id: str = "t09_base_lin",
) -> LinearGradientSpec:
    """Fit an optimal multi-stop 1D SVG 1.1 <linearGradient> along the principal RGB gradient axis."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = _safe_pure_mask(region)
    gx, gy, cols = _stratified_samples(pm, x0, y0, patch, max_pts=2400)
    if gx.size < 4:
        mc = (128, 128, 128)
        return LinearGradientSpec(
            id=grad_id,
            x1=float(x0),
            y1=float(y0),
            x2=float(max(x1, x0 + 1)),
            y2=float(y0),
            stops=(GradientStop(0.0, mc), GradientStop(1.0, mc)),
        )

    cx, cy = float(gx.mean()), float(gy.mean())
    A = np.stack([gx - cx, gy - cy, np.ones_like(gx)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, cols, rcond=None)
    G = coef[:2, :]
    U, _, _ = np.linalg.svd(G, full_matrices=False)
    dx, dy = float(U[0, 0]), float(U[1, 0])
    if math.hypot(dx, dy) < 1e-6:
        dx, dy = 1.0, 0.0

    ys_m, xs_m = np.nonzero(region.mask)
    mx = xs_m.astype(np.float64) + float(x0) + 0.5
    my = ys_m.astype(np.float64) + float(y0) + 0.5
    proj_m = (mx - cx) * dx + (my - cy) * dy
    pmin, pmax = float(proj_m.min()), float(proj_m.max())
    if pmax - pmin < 1.0:
        pmin, pmax = -1.0, 1.0

    p1x, p1y = cx + pmin * dx, cy + pmin * dy
    p2x, p2y = cx + pmax * dx, cy + pmax * dy
    proj_p = ((gx - cx) * dx + (gy - cy) * dy - pmin) / (pmax - pmin)
    offs = adaptive_knot_offsets(proj_p, cols, n_stops=n_stops)
    stops = fit_stops_lsq(proj_p, cols, offs, ridge=1e-2, smooth_reg=2e-2)
    return LinearGradientSpec(id=grad_id, x1=p1x, y1=p1y, x2=p2x, y2=p2y, stops=stops)


def _optimal_shading_frame(
    region: MaterialRegion, orig_rgb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute an orthonormal (eu, ev) frame where eu aligns with dominant shading gradient."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = _safe_pure_mask(region)
    gx, gy, cols = _stratified_samples(pm, x0, y0, patch, max_pts=3600)

    ys_m, xs_m = np.nonzero(region.mask)
    mx = xs_m.astype(np.float64) + float(x0) + 0.5
    my = ys_m.astype(np.float64) + float(y0) + 0.5
    origin = np.array([float(mx.mean()), float(my.mean())], dtype=np.float64)

    sm = cv2.GaussianBlur(patch.astype(np.float32), (5, 5), 1.0).astype(np.float64)
    gx_im = cv2.Sobel(sm, cv2.CV_64F, 1, 0, ksize=3)
    gy_im = cv2.Sobel(sm, cv2.CV_64F, 0, 1, ksize=3)
    gxx = float(np.sum(gx_im[pm] ** 2))
    gyy = float(np.sum(gy_im[pm] ** 2))
    gxy = float(np.sum(gx_im[pm] * gy_im[pm]))
    ang = 0.5 * math.atan2(2.0 * gxy, gxx - gyy)
    eu = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    ev = np.array([-math.sin(ang), math.cos(ang)], dtype=np.float64)

    pu = (mx - origin[0]) * eu[0] + (my - origin[1]) * eu[1]
    pv = (mx - origin[0]) * ev[0] + (my - origin[1]) * ev[1]
    pad = 2.0
    return (
        origin,
        eu,
        ev,
        float(pu.min() - pad),
        float(pu.max() + pad),
        float(pv.min() - pad),
        float(pv.max() + pad),
        gx,
        gy,
        cols,
    )


def _eval_bell(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact piecewise-linear bell curve matching SVG 1.1 radial stop-opacity + derivative dphi/dr."""
    rc = np.clip(r, 0.0, 1.0)
    idx = np.clip((rc * 5.0).astype(np.int32), 0, 4)
    t0 = _BELL_T[idx]
    w0 = _BELL_W[idx]
    w1 = _BELL_W[idx + 1]
    slope = (w1 - w0) * 5.0
    val = w0 + slope * (rc - t0)
    deriv = np.where((r > 1e-7) & (r < 1.0), slope, 0.0)
    return val, deriv


def _eval_candidate_on_samples(
    cand: MaterialCandidate,
    px: np.ndarray,
    py: np.ndarray,
) -> np.ndarray:
    """Fast exact analytical evaluation of full-region linear/radial MaterialCandidate at (px, py)."""
    buf = np.full((px.size, 3), 255.0, dtype=np.float64)
    if cand.base_fill is not None:
        rgb, op = eval_paint_on_grid(cand.base_fill, px, py)
        a = op[:, None]
        buf = rgb * a + buf * (1.0 - a)
    for ov in cand.overlays:
        paint = ov.fill if ov.fill is not None else ov.stroke
        if paint is None:
            continue
        if ov.tag == "rect":
            rx = float(ov.attrs.get("x", -1e9))
            ry = float(ov.attrs.get("y", -1e9))
            rw = float(ov.attrs.get("width", 2e9))
            rh = float(ov.attrs.get("height", 2e9))
            inside = (px >= rx) & (px <= rx + rw) & (py >= ry) & (py <= ry + rh)
            if not np.any(inside):
                continue
            rgb, op = eval_paint_on_grid(paint, px[inside], py[inside])
            a = (op * ov.opacity)[:, None]
            buf[inside] = rgb * a + buf[inside] * (1.0 - a)
        elif ov.tag == "polygon":
            raw = [float(v) for v in ov.attrs.get("points", "").replace(",", " ").split() if v]
            if len(raw) < 6:
                continue
            poly = np.array(raw, dtype=np.float32).reshape(-1, 2)
            # Vectorized even-odd point-in-polygon check
            inside = np.zeros(px.size, dtype=bool)
            n_v = poly.shape[0]
            j = n_v - 1
            for i in range(n_v):
                xi, yi = float(poly[i, 0]), float(poly[i, 1])
                xj, yj = float(poly[j, 0]), float(poly[j, 1])
                cond = ((yi > py) != (yj > py)) & (
                    px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
                )
                inside ^= cond
                j = i
            if not np.any(inside):
                continue
            rgb, op = eval_paint_on_grid(paint, px[inside], py[inside])
            a = (op * ov.opacity)[:, None]
            buf[inside] = rgb * a + buf[inside] * (1.0 - a)
    return np.clip(buf, 0.0, 255.0)


def _compute_metrics(pred_rgb: np.ndarray, true_rgb: np.ndarray) -> tuple[float, float, float]:
    """Return (MAE_rgb, OKLab_dE_mean, OKLab_dE_p95)."""
    mae = float(np.mean(np.abs(pred_rgb - true_rgb)))
    de = oklab_delta_e(pred_rgb, true_rgb)
    return mae, float(np.mean(de)), float(np.percentile(de, 95.0))


# ---------------------------------------------------------------------------
# Fast Non-Separable 2D Shading Detector: score_region(...)
# ---------------------------------------------------------------------------


def _fit_simple_radial_residual(
    gx: np.ndarray, gy: np.ndarray, cols: np.ndarray, x0: int, y0: int, bw: int, bh: int
) -> float:
    """Fast closed-form radial shading residual check (centered & brightness-peak radial models)."""
    if gx.size < 16:
        return 0.0
    luma = 0.2126 * cols[:, 0] + 0.7152 * cols[:, 1] + 0.0722 * cols[:, 2]
    # Test 2 candidate centers: geometric centroid and brightest/darkest extremum centroid
    centers = [(float(gx.mean()), float(gy.mean()))]
    p92 = float(np.percentile(luma, 92.0))
    p08 = float(np.percentile(luma, 8.0))
    hi = luma >= p92
    lo = luma <= p08
    if int(np.count_nonzero(hi)) >= 4:
        centers.append((float(gx[hi].mean()), float(gy[hi].mean())))
    if int(np.count_nonzero(lo)) >= 4:
        centers.append((float(gx[lo].mean()), float(gy[lo].mean())))

    # Also test elliptical scaling using region aspect ratio
    sx = max(float(bw) * 0.5, 1.0)
    sy = max(float(bh) * 0.5, 1.0)
    offs = np.linspace(0.0, 1.0, 5)
    best_mae = float("inf")
    for cx, cy in centers:
        for iso in (True, False):
            if iso:
                r = np.hypot(gx - cx, gy - cy)
            else:
                r = np.hypot((gx - cx) / sx, (gy - cy) / sy)
            rmax = float(np.percentile(r, 98.0))
            if rmax < 1e-4:
                continue
            t = np.clip(r / rmax, 0.0, 1.0)
            stops = fit_stops_lsq(t, cols, offs, ridge=1e-2, smooth_reg=2e-2, suppress_dips=False)
            stop_t = np.array([s.offset for s in stops], dtype=np.float64)
            stop_c = np.array([s.color for s in stops], dtype=np.float64)
            pred = np.empty_like(cols)
            for ch in range(3):
                pred[:, ch] = np.interp(t, stop_t, stop_c[:, ch])
            mae = float(np.mean(np.abs(pred - cols)))
            if mae < best_mae:
                best_mae = mae
    return best_mae


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score [0.0, 1.0] identifying smooth, high-complexity non-separable 2D shading fields.

    Returns high scores (>0.6) for Coons patches, curved 3D biological domes, multi-peak
    organic surfaces, and saddle-lit cutaway shells where M4 gradient mesh delivers
    decisive MAE/OKLab gains over single linear or single radial gradients.
    Returns low scores (<0.25) for flat solids, 1D linear ramps, simple spheres,
    crisp strokes/text, and high-frequency noisy textures.
    """
    if region.is_stroke_or_text or region.area < 256:
        return 0.0
    x0, y0, x1, y1 = region.bbox
    bw, bh = x1 - x0, y1 - y0
    if bw < 16 or bh < 16:
        return 0.0
    pm = _safe_pure_mask(region)
    if int(np.count_nonzero(pm)) < 100:
        return 0.0

    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    gx, gy, cols = _stratified_samples(pm, x0, y0, patch, max_pts=1400)
    if gx.size < 32:
        return 0.0

    # 1. Dynamic range check in perceptual OKLab (kills flat solids immediately)
    lab = rgb_to_oklab(cols) * 100.0
    lab_span = float(np.linalg.norm(np.percentile(lab, 95.0, axis=0) - np.percentile(lab, 5.0, axis=0)))
    rgb_std = float(np.mean(np.std(cols, axis=0)))
    if lab_span < 2.2 or rgb_std < 1.8:
        return 0.0

    # 2. Best simple 1D linear and single radial residual
    lin_base = _fit_linear_base(region, orig_rgb, n_stops=5)
    lin_pred, _ = eval_paint_on_grid(lin_base, gx, gy)
    lin_mae = float(np.mean(np.abs(lin_pred - cols)))
    rad_mae = _fit_simple_radial_residual(gx, gy, cols, x0, y0, bw, bh)
    simple_mae = min(lin_mae, rad_mae)
    if simple_mae < 1.35:
        return float(np.clip((simple_mae - 0.8) * 0.15, 0.0, 0.12))

    # 3. Smoothness coherence of the residual on a fast working grid (rejects high-freq noise/texture)
    scale = min(1.0, 96.0 / max(bw, bh, 1))
    ww = max(16, int(round(bw * scale)))
    wh = max(16, int(round(bh * scale)))
    patch_w = cv2.resize(patch.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float64)
    pm_w = cv2.resize(pm.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
    if int(np.count_nonzero(pm_w)) < 24:
        return 0.0

    xs_w = x0 + (np.arange(ww, dtype=np.float64) + 0.5) * (bw / ww)
    ys_w = y0 + (np.arange(wh, dtype=np.float64) + 0.5) * (bh / wh)
    xx_w, yy_w = np.meshgrid(xs_w, ys_w)
    lin_w, _ = eval_paint_on_grid(lin_base, xx_w, yy_w)
    res_w = patch_w - lin_w

    # Mask-normalized Gaussian smoothing so boundaries don't bleed into interior residual energy
    m_f = pm_w.astype(np.float32)
    m_blur = np.maximum(cv2.GaussianBlur(m_f, (7, 7), 1.6), 1e-4)
    res_sm = np.empty_like(res_w)
    for ch in range(3):
        num = cv2.GaussianBlur((res_w[:, :, ch] * m_f).astype(np.float32), (7, 7), 1.6)
        res_sm[:, :, ch] = (num / m_blur).astype(np.float64)

    raw_var = float(np.mean(np.sum(res_w[pm_w] ** 2, axis=-1))) + 1e-6
    sm_var = float(np.mean(np.sum(res_sm[pm_w] ** 2, axis=-1)))
    smooth_coherence = float(np.clip(sm_var / raw_var, 0.0, 1.0))

    # Also check raw patch local smoothness (distinguishes smooth 3D shading from pixel noise/checkerboards)
    patch_sm = np.empty_like(patch_w)
    for ch in range(3):
        num = cv2.GaussianBlur((patch_w[:, :, ch] * m_f).astype(np.float32), (5, 5), 1.1)
        den = np.maximum(cv2.GaussianBlur(m_f, (5, 5), 1.1), 1e-4)
        patch_sm[:, :, ch] = (num / den).astype(np.float64)
    hf_mae = float(np.mean(np.abs(patch_w[pm_w] - patch_sm[pm_w])))
    hf_ratio = hf_mae / max(simple_mae, 1.0)
    if smooth_coherence < 0.30 or hf_ratio > 0.72:
        return float(np.clip(0.20 * smooth_coherence, 0.0, 0.22))

    # 4. 2D Structure-Tensor Isotropy on smoothed OKLab field (true 2D rank-2 shading vs 1D ramp)
    lab_w = rgb_to_oklab(patch_sm) * 100.0
    gx_l = cv2.Sobel(lab_w, cv2.CV_64F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(lab_w, cv2.CV_64F, 0, 1, ksize=3)
    # Erode pm_w by 1px to avoid border gradient distortion
    pm_in = cv2.erode(pm_w.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if int(np.count_nonzero(pm_in)) < 16:
        pm_in = pm_w
    jxx = float(np.sum(gx_l[pm_in] ** 2))
    jyy = float(np.sum(gy_l[pm_in] ** 2))
    jxy = float(np.sum(gx_l[pm_in] * gy_l[pm_in]))
    tr = jxx + jyy
    det_term = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam1 = 0.5 * (tr + det_term)
    lam2 = max(0.0, 0.5 * (tr - det_term))
    isotropy_2d = float(np.clip((2.0 * lam2) / max(lam1 + lam2, 1e-6), 0.0, 1.0))

    # 5. Combine physical signals into calibrated score in [0, 1]
    # Absolute non-separable residual strength (saturates around 10 RGB MAE)
    f_abs = float(np.clip((simple_mae - 1.5) / 7.5, 0.0, 1.0))
    # Relative residual fraction vs total region color std
    f_rel = float(np.clip((simple_mae / max(rgb_std, 1.0) - 0.14) / 0.50, 0.0, 1.0))
    # Smoothness quality
    f_smooth = float(np.clip((smooth_coherence - 0.30) / 0.52, 0.0, 1.0))
    # 2D rank-2 directionality
    f_2d = float(np.clip(isotropy_2d / 0.45, 0.0, 1.0))
    # Area confidence (larger curved surfaces benefit more from mesh)
    f_area = float(np.clip((math.sqrt(float(region.area)) - 16.0) / 48.0, 0.25, 1.0))

    raw_score = (0.45 * f_abs + 0.28 * f_rel + 0.27 * f_2d) * (0.35 + 0.65 * f_smooth) * f_area
    return float(np.clip(raw_score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Route A1: PCA-Aligned Tensor-Product Coons / Bilinear Shingled Strips
# ---------------------------------------------------------------------------


def _fit_tensor_grid(
    gx: np.ndarray,
    gy: np.ndarray,
    cols: np.ndarray,
    origin: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    umin: float,
    umax: float,
    vmin: float,
    vmax: float,
    m_rows: int,
    n_cols: int,
    smooth_lam: float = 0.20,
) -> np.ndarray:
    """Solve thin-plate regularized global bilinear spline grid G of shape (m_rows+1, n_cols+1, 3)."""
    u = np.clip(
        ((gx - origin[0]) * eu[0] + (gy - origin[1]) * eu[1] - umin) / max(umax - umin, 1e-5),
        0.0,
        1.0,
    )
    v = np.clip(
        ((gx - origin[0]) * ev[0] + (gy - origin[1]) * ev[1] - vmin) / max(vmax - vmin, 1e-5),
        0.0,
        1.0,
    )

    nu = n_cols + 1
    nv = m_rows + 1
    K = nv * nu
    N = u.size

    iu = np.clip((u * n_cols).astype(np.int32), 0, n_cols - 1)
    iv = np.clip((v * m_rows).astype(np.int32), 0, m_rows - 1)
    fu = np.clip(u * n_cols - iu, 0.0, 1.0)
    fv = np.clip(v * m_rows - iv, 0.0, 1.0)

    B = np.zeros((N, K), dtype=np.float64)
    rows = np.arange(N)
    B[rows, iv * nu + iu] = (1.0 - fu) * (1.0 - fv)
    B[rows, iv * nu + (iu + 1)] = fu * (1.0 - fv)
    B[rows, (iv + 1) * nu + iu] = (1.0 - fu) * fv
    B[rows, (iv + 1) * nu + (iu + 1)] = fu * fv

    AtA = B.T @ B
    AtY = B.T @ cols
    scale = float(N) / max(K, 1)

    R = np.zeros((K, K), dtype=np.float64)
    w1 = 0.015 * smooth_lam * scale
    for r in range(nv):
        for c in range(nu - 1):
            a, b = r * nu + c, r * nu + c + 1
            R[a, a] += w1
            R[b, b] += w1
            R[a, b] -= w1
            R[b, a] -= w1
    for r in range(nv - 1):
        for c in range(nu):
            a, b = r * nu + c, (r + 1) * nu + c
            R[a, a] += w1
            R[b, b] += w1
            R[a, b] -= w1
            R[b, a] -= w1

    w2 = smooth_lam * scale
    for r in range(nv):
        for c in range(nu - 2):
            vec = np.zeros(K)
            vec[r * nu + c] = 1.0
            vec[r * nu + c + 1] = -2.0
            vec[r * nu + c + 2] = 1.0
            R += w2 * np.outer(vec, vec)
    for r in range(nv - 2):
        for c in range(nu):
            vec = np.zeros(K)
            vec[r * nu + c] = 1.0
            vec[(r + 1) * nu + c] = -2.0
            vec[(r + 2) * nu + c] = 1.0
            R += w2 * np.outer(vec, vec)

    wt = 0.30 * smooth_lam * scale
    for r in range(nv - 1):
        for c in range(nu - 1):
            vec = np.zeros(K)
            vec[r * nu + c] = 1.0
            vec[r * nu + c + 1] = -1.0
            vec[(r + 1) * nu + c] = -1.0
            vec[(r + 1) * nu + c + 1] = 1.0
            R += wt * np.outer(vec, vec)

    mean_c = cols.mean(axis=0)
    ridge = 1e-4 * scale
    sol = np.linalg.solve(AtA + R + ridge * np.eye(K), AtY + ridge * mean_c[None, :])
    lo = np.percentile(cols, 0.5, axis=0) - 8.0
    hi = np.percentile(cols, 99.5, axis=0) + 8.0
    sol = np.clip(sol, np.maximum(0.0, lo), np.minimum(255.0, hi))
    return sol.reshape(nv, nu, 3)


def _eval_catmull_rom_row(grid: np.ndarray, v_norm: float) -> np.ndarray:
    nv = grid.shape[0]
    m = nv - 1
    vf = float(np.clip(v_norm, 0.0, 1.0)) * m
    i = min(int(math.floor(vf)), max(0, m - 1))
    t = vf - i
    p0 = grid[max(i - 1, 0)]
    p1 = grid[i]
    p2 = grid[min(i + 1, m)]
    p3 = grid[min(i + 2, m)]
    t2 = t * t
    t3 = t2 * t
    row = 0.5 * (
        2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    return np.clip(row, 0.0, 255.0)


def reconstruct_coons_strips(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    grid_m: int = 6,
    grid_n: int = 6,
    n_strips: int = 16,
    smooth_lam: float = 0.20,
) -> MaterialCandidate:
    """Route A1: PCA-aligned (M x N) bicubic/bilinear Coons mesh -> shingled horizontal strips.

    Each strip covers [v_s, vmax] in painter's shingle order inside ONE region <clipPath>,
    guaranteeing mathematically ZERO white subpixel cracks at any zoom level.
    """
    n_strips = max(4, int(n_strips))
    origin, eu, ev, umin, umax, vmin, vmax, gx, gy, cols = _optimal_shading_frame(region, orig_rgb)
    grid = _fit_tensor_grid(
        gx, gy, cols, origin, eu, ev, umin, umax, vmin, vmax, grid_m, grid_n, smooth_lam=smooth_lam
    )
    u_offs = np.linspace(0.0, 1.0, grid_n + 1)

    def pt(u_val: float, v_val: float) -> tuple[float, float]:
        p = origin + u_val * eu + v_val * ev
        return (float(p[0]), float(p[1]))

    def make_row_grad(gid: str, row_rgb: np.ndarray, v_pos: float) -> LinearGradientSpec:
        p1 = pt(umin, v_pos)
        p2 = pt(umax, v_pos)
        stops = tuple(
            GradientStop(
                float(u_offs[j]),
                (
                    int(min(255, max(0, round(row_rgb[j, 0])))),
                    int(min(255, max(0, round(row_rgb[j, 1])))),
                    int(min(255, max(0, round(row_rgb[j, 2])))),
                ),
            )
            for j in range(grid_n + 1)
        )
        return LinearGradientSpec(id=gid, x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1], stops=stops)

    base_grad = make_row_grad("t09_cs_0", _eval_catmull_rom_row(grid, 0.5 / n_strips), vmin)
    overlays: list[SvgPrimitive] = []
    for s in range(1, n_strips):
        vs = vmin + (s / n_strips) * (vmax - vmin)
        row_rgb = _eval_catmull_rom_row(grid, (s + 0.5) / n_strips)
        grad = make_row_grad(f"t09_cs_{s}", row_rgb, vs)
        quad = [pt(umin, vs), pt(umax, vs), pt(umax, vmax), pt(umin, vmax)]
        pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in quad)
        overlays.append(SvgPrimitive(tag="polygon", attrs={"points": pts_str}, fill=grad, role="mesh_coons_strip"))

    return MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.GRADIENT_MESH_SVG,
        min_version=EngineVersion.M4,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_grad,
        overlays=overlays,
        complexity_cost=float(n_strips),
        diagnostics={"route": "coons_strips", "grid": (grid_m, grid_n), "n_strips": n_strips},
    )


# ---------------------------------------------------------------------------
# Route A2: Smooth Multi-Axis Cross-Faded Coons Tensor <linearGradient> Field
# ---------------------------------------------------------------------------


def reconstruct_coons_tensor(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    n_axes: int = 6,
    n_stops: int = 6,
    max_iter: int = 65,
) -> MaterialCandidate:
    """Route A2: Smooth multi-axis cross-faded `<linearGradient>` Coons tensor approximation.

    Uses full-region `<linearGradient>` layers along PCA-aligned principal + diagonal axes
    with jointly optimized per-stop (color, stop-opacity) under exact Porter-Duff compositing
    and Charbonnier-Huber perceptual loss. Zero internal polygon boundaries -> ZERO seam cracks
    and ZERO Mach bands at 800% zoom, with extreme compactness (4-6 gradients).
    """
    n_axes = max(2, min(8, int(n_axes)))
    n_stops = max(3, min(8, int(n_stops)))
    x0, y0, x1, y1 = region.bbox
    bw, bh = x1 - x0, y1 - y0
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = _safe_pure_mask(region)

    origin, eu, _, _, _, _, _, _, _, _ = _optimal_shading_frame(region, orig_rgb)
    ys_m, xs_m = np.nonzero(region.mask)
    mx = xs_m.astype(np.float64) + float(x0) + 0.5
    my = ys_m.astype(np.float64) + float(y0) + 0.5

    px, py, cols = _stratified_samples(pm, x0, y0, patch, max_pts=1400)
    target = cols / 255.0

    base_ang = math.atan2(float(eu[1]), float(eu[0]))
    if n_axes == 2:
        rel_angs = (0.0, 0.5 * math.pi)
    elif n_axes == 3:
        rel_angs = (0.0, 0.5 * math.pi, 0.25 * math.pi)
    elif n_axes == 4:
        rel_angs = (0.0, 0.5 * math.pi, 0.25 * math.pi, 0.75 * math.pi)
    elif n_axes == 5:
        rel_angs = (0.0, 0.5 * math.pi, 0.25 * math.pi, 0.75 * math.pi, math.pi / 6.0)
    else:
        rel_angs = tuple(k * math.pi / n_axes for k in range(n_axes))
        # Ensure principal (0) and orthogonal (pi/2) axes lead
        if n_axes == 6:
            rel_angs = (0.0, 0.5 * math.pi, math.pi / 4.0, 3.0 * math.pi / 4.0, math.pi / 6.0, 2.0 * math.pi / 3.0)
    angles = [base_ang + a for a in rel_angs]

    offs = np.linspace(0.0, 1.0, n_stops)
    axes_geom: list[tuple[float, float, float, float]] = []
    H_list: list[np.ndarray] = []
    rows_n = np.arange(px.size)

    for ang in angles:
        d = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        pm_proj = (mx - origin[0]) * d[0] + (my - origin[1]) * d[1]
        pmin, pmax = float(pm_proj.min()), float(pm_proj.max())
        if pmax - pmin < 1.0:
            pmin, pmax = -1.0, 1.0
        p1 = origin + pmin * d
        p2 = origin + pmax * d
        axes_geom.append((float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])))
        t = np.clip(((px - p1[0]) * d[0] + (py - p1[1]) * d[1]) / (pmax - pmin), 0.0, 1.0)
        H = np.zeros((px.size, n_stops), dtype=np.float64)
        idx = np.clip((t * (n_stops - 1)).astype(np.int32), 0, n_stops - 2)
        frac = np.clip(t * (n_stops - 1) - idx, 0.0, 1.0)
        H[rows_n, idx] = 1.0 - frac
        H[rows_n, idx + 1] = frac
        H_list.append(H)

    n0 = n_stops * 3
    n_ov = (n_axes - 1) * n_stops * 4
    x_init = np.zeros(n0 + n_ov, dtype=np.float64)
    mean_c = target.mean(axis=0)
    # Regularized LSQ init for layer 0
    HtH0 = H_list[0].T @ H_list[0] + 1e-2 * np.eye(n_stops)
    sol0 = np.clip(np.linalg.solve(HtH0, H_list[0].T @ target + 1e-2 * mean_c[None, :]), 0.0, 1.0)
    x_init[:n0] = sol0.ravel()
    bounds: list[tuple[float, float]] = [(0.0, 1.0)] * n0

    for k in range(1, n_axes):
        off = n0 + (k - 1) * n_stops * 4
        block = np.zeros((n_stops, 4), dtype=np.float64)
        block[:, :3] = mean_c[None, :]
        block[:, 3] = 0.35
        x_init[off : off + n_stops * 4] = block.ravel()
        for _ in range(n_stops):
            bounds.extend([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.96)])

    inv_N = 1.0 / (3.0 * max(px.size, 1))
    delta_c = 0.018  # ~4.6 RGB smooth Charbonnier-Huber transition
    delta2 = delta_c * delta_c
    sm_w = 8e-5

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        c0 = params[:n0].reshape(n_stops, 3)
        ov_p = params[n0:].reshape(n_axes - 1, n_stops, 4)

        B_states: list[np.ndarray] = [H_list[0] @ c0]
        cols_ev: list[np.ndarray] = []
        alps_ev: list[np.ndarray] = []
        cur = B_states[0]
        for k in range(1, n_axes):
            ck = H_list[k] @ ov_p[k - 1, :, :3]
            ak = H_list[k] @ ov_p[k - 1, :, 3]
            cur = (1.0 - ak[:, None]) * cur + ak[:, None] * ck
            B_states.append(cur)
            cols_ev.append(ck)
            alps_ev.append(ak)

        diff = cur - target
        root = np.sqrt(diff * diff + delta2)
        loss = float(np.sum(root - delta_c) * inv_N)

        g_ov = np.zeros_like(ov_p)
        dB = inv_N * (diff / root)
        for k in range(n_axes - 1, 0, -1):
            B_prev = B_states[k - 1]
            ck = cols_ev[k - 1]
            ak = alps_ev[k - 1]
            g_ov[k - 1, :, :3] = H_list[k].T @ (dB * ak[:, None])
            g_ov[k - 1, :, 3] = H_list[k].T @ np.sum(dB * (ck - B_prev), axis=1)
            dB = dB * (1.0 - ak[:, None])

        g0 = H_list[0].T @ dB
        if n_stops >= 3:
            d2_0 = c0[:-2] - 2.0 * c0[1:-1] + c0[2:]
            loss += sm_w * float(np.sum(d2_0 ** 2))
            g0[:-2] += 2.0 * sm_w * d2_0
            g0[1:-1] -= 4.0 * sm_w * d2_0
            g0[2:] += 2.0 * sm_w * d2_0
            for k in range(n_axes - 1):
                d2_k = ov_p[k, :-2] - 2.0 * ov_p[k, 1:-1] + ov_p[k, 2:]
                loss += sm_w * float(np.sum(d2_k ** 2))
                g_ov[k, :-2] += 2.0 * sm_w * d2_k
                g_ov[k, 1:-1] -= 4.0 * sm_w * d2_k
                g_ov[k, 2:] += 2.0 * sm_w * d2_k

        return loss, np.concatenate([g0.ravel(), g_ov.ravel()])

    res = minimize(
        loss_and_grad,
        x_init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1e-10},
    )
    c0_opt = np.clip(res.x[:n0].reshape(n_stops, 3) * 255.0, 0.0, 255.0)
    ov_opt = res.x[n0:].reshape(n_axes - 1, n_stops, 4)

    x1_0, y1_0, x2_0, y2_0 = axes_geom[0]
    base_grad = LinearGradientSpec(
        id="t09_ct_0",
        x1=x1_0,
        y1=y1_0,
        x2=x2_0,
        y2=y2_0,
        stops=tuple(
            GradientStop(
                float(offs[j]),
                (int(round(c0_opt[j, 0])), int(round(c0_opt[j, 1])), int(round(c0_opt[j, 2]))),
            )
            for j in range(n_stops)
        ),
    )

    overlays: list[SvgPrimitive] = []
    for k in range(1, n_axes):
        ak = np.clip(ov_opt[k - 1, :, 3], 0.0, 1.0)
        if float(ak.max()) < 0.015:
            continue
        gx1, gy1, gx2, gy2 = axes_geom[k]
        ck = np.clip(ov_opt[k - 1, :, :3] * 255.0, 0.0, 255.0)
        stops = tuple(
            GradientStop(
                float(offs[j]),
                (int(round(ck[j, 0])), int(round(ck[j, 1])), int(round(ck[j, 2]))),
                float(ak[j]),
            )
            for j in range(n_stops)
        )
        lg = LinearGradientSpec(id=f"t09_ct_{k}", x1=gx1, y1=gy1, x2=gx2, y2=gy2, stops=stops)
        overlays.append(
            SvgPrimitive(
                tag="rect",
                attrs={"x": f"{x0}", "y": f"{y0}", "width": f"{bw}", "height": f"{bh}"},
                fill=lg,
                role="mesh_coons_tensor",
            )
        )

    return MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.GRADIENT_MESH_SVG,
        min_version=EngineVersion.M4,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_grad,
        overlays=overlays,
        complexity_cost=float(1 + len(overlays)),
        diagnostics={"route": "coons_tensor", "n_axes": 1 + len(overlays), "n_stops": n_stops},
    )


# ---------------------------------------------------------------------------
# Route B: Smooth Multi-RBF Anisotropic <radialGradient> Field (+ Hybrid Mode)
# ---------------------------------------------------------------------------


def reconstruct_rbf_radial(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    n_blobs: int = 12,
    max_iter: int = 60,
    base_axes: int = 1,
) -> MaterialCandidate:
    """Route B (`base_axes=1`) or Hybrid A2+B (`base_axes>=2`):
    Smooth Multi-RBF anisotropic elliptical `<radialGradient>` field with 6-stop C1 bell
    falloffs, coarse-to-fine connected-lobe initialization, and vectorized exact-gradient
    Charbonnier-Huber Porter-Duff L-BFGS-B optimization.
    """
    n_blobs = max(1, int(n_blobs))
    x0, y0, x1, y1 = region.bbox
    bw, bh = x1 - x0, y1 - y0
    diag = max(10.0, math.hypot(bw, bh))
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = _safe_pure_mask(region)

    if base_axes > 1:
        base_cand: MaterialCandidate | None = reconstruct_coons_tensor(
            region, orig_rgb, n_axes=base_axes, n_stops=5, max_iter=40
        )
        base_lin: LinearGradientSpec | None = None
    else:
        base_cand = None
        base_lin = _fit_linear_base(region, orig_rgb, n_stops=5, grad_id="t09_rbf_base")

    # Fast downsampled working grid (max_dim <= 96) for Stage-1 connected-lobe placement
    work_scale = min(1.0, 96.0 / max(bw, bh, 1))
    ww = max(16, int(round(bw * work_scale)))
    wh = max(16, int(round(bh * work_scale)))
    patch_w = cv2.resize(patch.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float64)
    pm_w = cv2.resize(pm.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
    if int(np.count_nonzero(pm_w)) < 16:
        pm_w = cv2.resize(region.mask.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0

    xs_w = x0 + (np.arange(ww, dtype=np.float64) + 0.5) * (bw / ww)
    ys_w = y0 + (np.arange(wh, dtype=np.float64) + 0.5) * (bh / wh)
    xx_w, yy_w = np.meshgrid(xs_w, ys_w)

    if base_cand is not None:
        cur_w, _ = eval_paint_on_grid(base_cand.base_fill, xx_w, yy_w)
        for ov in base_cand.overlays:
            r_ov, o_ov = eval_paint_on_grid(ov.fill, xx_w, yy_w)
            cur_w = (1.0 - o_ov[..., None]) * cur_w + o_ov[..., None] * r_ov
    else:
        assert base_lin is not None
        cur_w, _ = eval_paint_on_grid(base_lin, xx_w, yy_w)

    r_min = max(4.5, 0.025 * diag)
    r_max = max(r_min + 12.0, 0.78 * diag)
    px_step = max(bw / ww, bh / wh)
    n_coarse = max(2, int(round(0.45 * n_blobs)))
    init_blobs: list[list[float]] = []

    for k in range(n_blobs):
        err_rgb = patch_w - cur_w
        err_mag = np.sqrt(np.sum(err_rgb ** 2, axis=-1)) * pm_w.astype(np.float64)
        vals = err_mag[pm_w]
        if vals.size == 0 or float(vals.max()) < 1.4:
            break
        # Clip extreme 1px outlier spikes so tiny dark pinholes don't hijack coarse domes
        cap = float(np.percentile(vals, 96.0)) + 4.0
        err_rob = np.minimum(err_mag, cap)
        is_coarse = k < n_coarse
        ks = 9 if is_coarse else 5
        sm = cv2.GaussianBlur(err_rob.astype(np.float32), (ks, ks), ks * 0.42) * pm_w.astype(np.float32)
        if float(sm.max()) < 1.25:
            break

        flat_idx = int(np.argmax(sm))
        py_i, px_i = divmod(flat_idx, ww)
        cx_p, cy_p = float(xx_w[py_i, px_i]), float(yy_w[py_i, px_i])

        y_lo, y_hi = max(0, py_i - 1), min(wh, py_i + 2)
        x_lo, x_hi = max(0, px_i - 1), min(ww, px_i + 2)
        e_peak = err_rgb[y_lo:y_hi, x_lo:x_hi].mean(axis=(0, 1))
        e_norm = float(np.linalg.norm(e_peak)) + 1e-6
        proj = np.sum(err_rgb * (e_peak / e_norm)[None, None, :], axis=-1)

        thresh = max(0.30 * float(proj[py_i, px_i]), 2.0)
        lobe_bin = ((proj >= thresh) & pm_w).astype(np.uint8)
        _, cc_lab = cv2.connectedComponents(lobe_bin)
        cid = int(cc_lab[py_i, px_i])
        if cid > 0:
            lobe_mask = cc_lab == cid
        else:
            lobe_mask = ((xx_w - cx_p) ** 2 + (yy_w - cy_p) ** 2) <= (max(r_min, 3.0 * px_step) ** 2)

        rad_cap = (0.32 if is_coarse else 0.16) * diag
        win = np.exp(-((xx_w - cx_p) ** 2 + (yy_w - cy_p) ** 2) / (2.0 * rad_cap * rad_cap))
        lw = np.maximum(0.0, proj) * lobe_mask.astype(np.float64) * win
        sw = float(lw.sum())
        if sw > 1e-3 and int(np.count_nonzero(lobe_mask)) >= 3:
            cx_k = float(np.sum(lw * xx_w) / sw)
            cy_k = float(np.sum(lw * yy_w) / sw)
            dx_g = xx_w - cx_k
            dy_g = yy_w - cy_k
            cxx = float(np.sum(lw * dx_g * dx_g) / sw) + (0.8 * px_step) ** 2
            cyy = float(np.sum(lw * dy_g * dy_g) / sw) + (0.8 * px_step) ** 2
            cxy = float(np.sum(lw * dx_g * dy_g) / sw)
            evals, evecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
            rx_k = float(np.clip(2.35 * math.sqrt(max(float(evals[1]), 1.0)), r_min, r_max))
            ry_k = float(np.clip(2.35 * math.sqrt(max(float(evals[0]), 1.0)), r_min, rx_k))
            ry_k = max(ry_k, 0.18 * rx_k)
            th_k = math.atan2(float(evecs[1, 1]), float(evecs[0, 1]))
        else:
            cx_k, cy_k = cx_p, cy_p
            rx_k = ry_k = float(np.clip((0.18 if is_coarse else 0.09) * diag, r_min, r_max))
            th_k = 0.0

        ct, st = math.cos(th_k), math.sin(th_k)
        u_f = ((xx_w - cx_k) * ct + (yy_w - cy_k) * st) / rx_k
        v_f = (-(xx_w - cx_k) * st + (yy_w - cy_k) * ct) / ry_k
        phi_f, _ = _eval_bell(np.hypot(u_f, v_f))
        phi_m = phi_f[pm_w]
        denom = float(np.sum(phi_m ** 2))
        if denom < 1e-4:
            continue

        cur_m = cur_w[pm_w]
        tgt_m = patch_w[pm_w]
        best_score = 1e18
        best_col = patch_w[py_i, px_i].copy()
        best_a = 0.60
        for a_try in (0.28, 0.48, 0.70, 0.88, 0.96):
            num = np.sum(phi_m[:, None] * (tgt_m - (1.0 - a_try * phi_m[:, None]) * cur_m), axis=0)
            c_try = np.clip(num / (a_try * denom), 0.0, 255.0)
            pred = (1.0 - a_try * phi_m[:, None]) * cur_m + (a_try * phi_m[:, None]) * c_try[None, :]
            sc = float(np.mean(np.abs(pred - tgt_m)))
            if sc < best_score:
                best_score = sc
                best_col = c_try
                best_a = a_try

        init_blobs.append([cx_k, cy_k, rx_k, ry_k, th_k, best_a, best_col[0], best_col[1], best_col[2]])
        a_map = (best_a * phi_f)[..., None]
        cur_w = (1.0 - a_map) * cur_w + a_map * best_col[None, None, :]

    K = len(init_blobs)
    if K == 0:
        if base_cand is not None:
            return base_cand
        return MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.GRADIENT_MESH_SVG,
            min_version=EngineVersion.M4,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=base_lin,
            complexity_cost=1.0,
            diagnostics={"route": "rbf_radial", "n_blobs": 0},
        )

    # Stage 2: Vectorized unit-normalized Charbonnier-Huber joint Porter-Duff L-BFGS-B
    px, py, cols = _stratified_samples(pm, x0, y0, patch, max_pts=1100)
    target = cols / 255.0

    if base_cand is not None:
        B_base = _eval_candidate_on_samples(base_cand, px, py) / 255.0
        n_bs = 0
        n_bp = 0
        H_base = None
        base_offs = np.empty(0)
    else:
        assert base_lin is not None
        dx_b = base_lin.x2 - base_lin.x1
        dy_b = base_lin.y2 - base_lin.y1
        len2_b = max(dx_b * dx_b + dy_b * dy_b, 1e-8)
        base_offs = np.array([s.offset for s in base_lin.stops], dtype=np.float64)
        n_bs = len(base_offs)
        n_bp = n_bs * 3
        t_b = np.clip(((px - base_lin.x1) * dx_b + (py - base_lin.y1) * dy_b) / len2_b, 0.0, 1.0)
        H_base = np.zeros((px.size, n_bs), dtype=np.float64)
        ib = np.clip(np.searchsorted(base_offs, t_b, side="right") - 1, 0, n_bs - 2)
        ab = np.clip((t_b - base_offs[ib]) / np.maximum(base_offs[ib + 1] - base_offs[ib], 1e-6), 0.0, 1.0)
        H_base[np.arange(px.size), ib] = 1.0 - ab
        H_base[np.arange(px.size), ib + 1] = ab
        B_base = None

    x_init = np.zeros(n_bp + K * 9, dtype=np.float64)
    bounds: list[tuple[float, float]] = []
    if n_bp > 0 and base_lin is not None:
        x_init[:n_bp] = (np.array([s.color for s in base_lin.stops], dtype=np.float64) / 255.0).ravel()
        bounds.extend([(0.0, 1.0)] * n_bp)

    log_rmin_n = math.log(r_min / diag)
    log_rmax_n = math.log(r_max / diag)
    for k, b in enumerate(init_blobs):
        off = n_bp + 9 * k
        x_init[off : off + 9] = [
            (b[0] - x0) / diag,
            (b[1] - y0) / diag,
            math.log(b[2] / diag),
            math.log(b[3] / diag),
            b[4],
            b[5],
            b[6] / 255.0,
            b[7] / 255.0,
            b[8] / 255.0,
        ]
        bounds.extend(
            [
                (-0.25, bw / diag + 0.25),
                (-0.25, bh / diag + 0.25),
                (log_rmin_n, log_rmax_n),
                (log_rmin_n, log_rmax_n),
                (-2.0 * math.pi, 2.0 * math.pi),
                (0.0, 0.98),
                (0.0, 1.0),
                (0.0, 1.0),
                (0.0, 1.0),
            ]
        )

    px_n = (px - x0) / diag
    py_n = (py - y0) / diag
    inv_N = 1.0 / (3.0 * max(px.size, 1))
    delta_c = 0.020  # ~5.1 RGB smooth Charbonnier-Huber transition
    delta2 = delta_c * delta_c
    aniso_lim = 1.75  # ~5.7:1 max soft aspect ratio before gentle regularization

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        if n_bp > 0 and H_base is not None:
            base_c = params[:n_bp].reshape(n_bs, 3)
            b0 = H_base @ base_c
        else:
            assert B_base is not None
            b0 = B_base
        P = params[n_bp:].reshape(K, 9)

        cts = np.cos(P[:, 4])[:, None]
        sts = np.sin(P[:, 4])[:, None]
        inv_rx = np.exp(-P[:, 2])[:, None]
        inv_ry = np.exp(-P[:, 3])[:, None]
        dx = px_n[None, :] - P[:, 0:1]
        dy = py_n[None, :] - P[:, 1:2]
        U = (dx * cts + dy * sts) * inv_rx
        V = (-dx * sts + dy * cts) * inv_ry
        R = np.hypot(U, V)
        Phi, DPhi = _eval_bell(R)
        Aeff = P[:, 5:6] * Phi
        OneMinusA = 1.0 - Aeff

        B_states = np.empty((K + 1, px.size, 3), dtype=np.float64)
        B_states[0] = b0
        cols_p = P[:, 6:9]
        for k in range(K):
            a_k = Aeff[k, :, None]
            B_states[k + 1] = OneMinusA[k, :, None] * B_states[k] + a_k * cols_p[k]

        diff = B_states[K] - target
        root = np.sqrt(diff * diff + delta2)
        loss = float(np.sum(root - delta_c) * inv_N)

        aniso = P[:, 2] - P[:, 3]
        over = np.maximum(0.0, np.abs(aniso) - aniso_lim)
        loss += 2e-4 * float(np.sum(over ** 2))

        dB = inv_N * (diff / root)
        g = np.zeros((K, 9), dtype=np.float64)
        d_aeff_all = np.empty((K, px.size), dtype=np.float64)
        for k in range(K - 1, -1, -1):
            a_k = Aeff[k, :, None]
            g[k, 6:9] = np.sum(dB * a_k, axis=0)
            d_aeff_all[k] = np.sum(dB * (cols_p[k][None, :] - B_states[k]), axis=1)
            dB = dB * OneMinusA[k, :, None]

        g[:, 5] = np.sum(d_aeff_all * Phi, axis=1)
        d_R = (d_aeff_all * P[:, 5:6]) * DPhi
        inv_R = np.where(R > 1e-7, 1.0 / np.maximum(R, 1e-7), 0.0)
        d_U = d_R * U * inv_R
        d_V = d_R * V * inv_R
        g[:, 0] = np.sum(d_U * (-cts * inv_rx) + d_V * (sts * inv_ry), axis=1)
        g[:, 1] = np.sum(d_U * (-sts * inv_rx) + d_V * (-cts * inv_ry), axis=1)
        g[:, 2] = np.sum(d_U * (-U), axis=1)
        g[:, 3] = np.sum(d_V * (-V), axis=1)
        g[:, 4] = np.sum(
            d_U * ((-dx * sts + dy * cts) * inv_rx) + d_V * ((-dx * cts - dy * sts) * inv_ry),
            axis=1,
        )

        mask_ov = np.abs(aniso) > aniso_lim
        if np.any(mask_ov):
            pg = 4e-4 * (np.abs(aniso[mask_ov]) - aniso_lim) * np.sign(aniso[mask_ov])
            g[mask_ov, 2] += pg
            g[mask_ov, 3] -= pg

        if n_bp > 0 and H_base is not None:
            return loss, np.concatenate([(H_base.T @ dB).ravel(), g.ravel()])
        return loss, g.ravel()

    res = minimize(
        loss_and_grad,
        x_init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1e-9},
    )
    P_opt = res.x[n_bp:].reshape(K, 9)

    if base_cand is not None:
        base_fill = base_cand.base_fill
        overlays = list(base_cand.overlays)
        route_tag = "hybrid_tensor_rbf"
    else:
        assert base_lin is not None
        base_opt = np.clip(res.x[:n_bp].reshape(n_bs, 3) * 255.0, 0.0, 255.0)
        base_stops_opt = tuple(
            GradientStop(
                float(base_offs[i]),
                (int(round(base_opt[i, 0])), int(round(base_opt[i, 1])), int(round(base_opt[i, 2]))),
            )
            for i in range(n_bs)
        )
        base_fill = LinearGradientSpec(
            id="t09_rbf_base",
            x1=base_lin.x1,
            y1=base_lin.y1,
            x2=base_lin.x2,
            y2=base_lin.y2,
            stops=base_stops_opt,
        )
        overlays = []
        route_tag = "rbf_radial"

    emitted_blobs = 0
    for k in range(K):
        cx_n, cy_n, lrx_n, lry_n, th_k, ak, r_n, g_n, b_n = P_opt[k]
        if ak < 0.025:
            continue
        cx_k = x0 + cx_n * diag
        cy_k = y0 + cy_n * diag
        rx_k = diag * math.exp(lrx_n)
        ry_k = diag * math.exp(lry_n)
        if ry_k > rx_k:
            rx_k, ry_k = ry_k, rx_k
            th_k += 0.5 * math.pi
        deg = math.degrees(th_k)
        ratio = max(0.05, ry_k / rx_k)
        gt = f"translate({cx_k:.2f},{cy_k:.2f}) rotate({deg:.2f}) scale(1,{ratio:.4f})"
        rgb_t = (
            int(min(255, max(0, round(r_n * 255.0)))),
            int(min(255, max(0, round(g_n * 255.0)))),
            int(min(255, max(0, round(b_n * 255.0)))),
        )
        stops = tuple(GradientStop(float(_BELL_T[i]), rgb_t, float(ak * _BELL_W[i])) for i in range(len(_BELL_T)))
        rg = RadialGradientSpec(
            id=f"t09_rbf_{k}",
            cx=0.0,
            cy=0.0,
            r=max(1.0, rx_k),
            fx=0.0,
            fy=0.0,
            stops=stops,
            gradient_transform=gt,
        )
        rx0 = max(x0 - 1, int(math.floor(cx_k - rx_k - 1.0)))
        ry0 = max(y0 - 1, int(math.floor(cy_k - rx_k - 1.0)))
        rx1 = min(x1 + 1, int(math.ceil(cx_k + rx_k + 1.0)))
        ry1 = min(y1 + 1, int(math.ceil(cy_k + rx_k + 1.0)))
        if rx1 <= rx0 or ry1 <= ry0:
            continue
        overlays.append(
            SvgPrimitive(
                tag="rect",
                attrs={"x": f"{rx0}", "y": f"{ry0}", "width": f"{rx1 - rx0}", "height": f"{ry1 - ry0}"},
                fill=rg,
                role="mesh_rbf",
            )
        )
        emitted_blobs += 1

    return MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.GRADIENT_MESH_SVG,
        min_version=EngineVersion.M4,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_fill,
        overlays=overlays,
        complexity_cost=float(1 + len(overlays)),
        diagnostics={
            "route": route_tag,
            "base_axes": base_axes,
            "n_blobs": emitted_blobs,
            "opt_iters": int(getattr(res, "nit", 0)),
        },
    )


# ---------------------------------------------------------------------------
# Route C: Adaptive Delaunay / Barycentric Smooth Gouraud Triangle Mesh
# ---------------------------------------------------------------------------


def reconstruct_delaunay_gouraud(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    n_interior: int = 12,
    seam_expand_px: float = 0.45,
) -> MaterialCandidate:
    """Route C: Adaptive curvature-weighted Delaunay triangulation with global LSQ vertex colors
    and exact optimal-ordered barycentric 2-gradient decomposition per triangle.
    """
    n_interior = max(2, int(n_interior))
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = _safe_pure_mask(region)
    base_lin = _fit_linear_base(region, orig_rgb, n_stops=4, grad_id="t09_tri_base")

    # Dilated boundary contour vertices so triangles cleanly cover the clipPath interior
    dil = cv2.dilate(region.mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.GRADIENT_MESH_SVG,
            min_version=EngineVersion.M4,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=base_lin,
        )
    cnt = max(cnts, key=cv2.contourArea)
    peri = float(cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, max(4.0, peri / 22.0), True).reshape(-1, 2).astype(np.float64)
    if len(approx) > 18:
        idx = np.linspace(0, len(approx) - 1, 16, endpoint=False).astype(np.int32)
        approx = approx[idx]
    b_pts = np.stack([approx[:, 0] + x0 + 0.5, approx[:, 1] + y0 + 0.5], axis=-1)

    # Curvature-weighted farthest-point interior vertices
    lap = cv2.Laplacian(cv2.GaussianBlur(patch.astype(np.float32), (5, 5), 1.2), cv2.CV_32F)
    curv = np.sqrt(np.sum(lap ** 2, axis=-1)) * pm.astype(np.float32) + 0.35 * pm.astype(np.float32)
    ys, xs = np.nonzero(pm)
    cand_xy = np.stack([xs.astype(np.float64) + x0 + 0.5, ys.astype(np.float64) + y0 + 0.5], axis=-1)
    cand_w = curv[ys, xs].astype(np.float64)
    if cand_xy.shape[0] > 1800:
        idx_c = np.linspace(0, cand_xy.shape[0] - 1, 1800, dtype=np.int32)
        cand_xy = cand_xy[idx_c]
        cand_w = cand_w[idx_c]

    verts = list(b_pts)
    mean_w = float(np.mean(cand_w)) + 1e-6
    for _ in range(n_interior):
        if cand_xy.shape[0] == 0:
            break
        V_cur = np.asarray(verts)
        d2 = np.min(np.sum((cand_xy[:, None, :] - V_cur[None, :, :]) ** 2, axis=-1), axis=1)
        sc = np.sqrt(d2) * (0.4 + cand_w / mean_w)
        best = int(np.argmax(sc))
        if d2[best] < 4.0:
            break
        verts.append(cand_xy[best])

    V = np.asarray(verts, dtype=np.float64)
    if V.shape[0] < 3:
        return MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.GRADIENT_MESH_SVG,
            min_version=EngineVersion.M4,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=base_lin,
        )

    tri = Delaunay(V)
    simplices = tri.simplices
    gx, gy, cols = _stratified_samples(pm, x0, y0, patch, max_pts=3000)
    pts_q = np.stack([gx, gy], axis=-1)
    simp_idx = tri.find_simplex(pts_q)
    valid = simp_idx >= 0
    pts_q, cols, simp_idx = pts_q[valid], cols[valid], simp_idx[valid]
    if pts_q.shape[0] < 3:
        return MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.GRADIENT_MESH_SVG,
            min_version=EngineVersion.M4,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=base_lin,
        )

    nV = V.shape[0]
    B = np.zeros((pts_q.shape[0], nV), dtype=np.float64)
    T_inv = tri.transform[simp_idx, :2, :]
    r_off = pts_q - tri.transform[simp_idx, 2, :]
    bary01 = np.einsum("ijk,ik->ij", T_inv, r_off)
    bary2 = 1.0 - bary01[:, 0] - bary01[:, 1]
    bary = np.clip(np.stack([bary01[:, 0], bary01[:, 1], bary2], axis=-1), 0.0, 1.0)
    rows = np.arange(pts_q.shape[0])
    sv = simplices[simp_idx]
    B[rows, sv[:, 0]] = bary[:, 0]
    B[rows, sv[:, 1]] = bary[:, 1]
    B[rows, sv[:, 2]] = bary[:, 2]

    L = np.zeros((nV, nV), dtype=np.float64)
    for a, b, c in simplices:
        for u_i, v_i in ((a, b), (b, c), (c, a)):
            L[u_i, u_i] += 1.0
            L[v_i, v_i] += 1.0
            L[u_i, v_i] -= 1.0
            L[v_i, u_i] -= 1.0
    scale = float(pts_q.shape[0]) / max(nV, 1)
    mean_c = cols.mean(axis=0)
    V_col = np.linalg.solve(
        B.T @ B + 0.02 * scale * L + 1e-3 * scale * np.eye(nV),
        B.T @ cols + 1e-3 * scale * mean_c[None, :],
    )
    V_col = np.clip(V_col, 0.0, 255.0)

    used_tris = sorted(set(int(s) for s in np.unique(simp_idx)))
    overlays: list[SvgPrimitive] = []
    for ti in used_tris:
        vi = simplices[ti]
        pts = V[vi]
        cs = V_col[vi]
        # Order (A, B, C) minimizing ||C_B - C_A|| so Porter-Duff bilinear error is minimized
        pairs = [
            (float(np.linalg.norm(cs[0] - cs[1])), (0, 1, 2)),
            (float(np.linalg.norm(cs[1] - cs[2])), (1, 2, 0)),
            (float(np.linalg.norm(cs[2] - cs[0])), (2, 0, 1)),
        ]
        _, (ia, ib, ic) = min(pairs, key=lambda p: p[0])
        A, B_p, C = pts[ia], pts[ib], pts[ic]
        cA, cB, cC = cs[ia], cs[ib], cs[ic]

        cent = (A + B_p + C) / 3.0
        exp_pts = []
        for P in (A, B_p, C):
            d = P - cent
            ln = float(np.linalg.norm(d))
            exp_pts.append(P + (d / max(ln, 1e-6)) * seam_expand_px)
        poly_str = " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in exp_pts)

        # Layer 0: base gradient with t(A)=0, t(B)=1, t(C)=0.5 (perpendicular to median C - M_AB)
        M_ab = 0.5 * (A + B_p)
        med = C - M_ab
        n_vec = np.array([-med[1], med[0]], dtype=np.float64)
        denom = float(np.dot(n_vec, B_p - A))
        if abs(denom) > 1e-5:
            n2 = float(np.dot(n_vec, n_vec))
            d_grad = n_vec * (denom / max(n2, 1e-8))
            p1 = M_ab - 0.5 * d_grad
            p2 = M_ab + 0.5 * d_grad
        else:
            p1, p2 = A, B_p

        rgbA = (int(round(cA[0])), int(round(cA[1])), int(round(cA[2])))
        rgbB = (int(round(cB[0])), int(round(cB[1])), int(round(cB[2])))
        rgbC = (int(round(cC[0])), int(round(cC[1])), int(round(cC[2])))
        g_base = LinearGradientSpec(
            id=f"t09_tb_{ti}",
            x1=float(p1[0]),
            y1=float(p1[1]),
            x2=float(p2[0]),
            y2=float(p2[1]),
            stops=(GradientStop(0.0, rgbA, 1.0), GradientStop(1.0, rgbB, 1.0)),
        )
        overlays.append(SvgPrimitive(tag="polygon", attrs={"points": poly_str}, fill=g_base, role="mesh_tri_base"))

        ab = B_p - A
        ab2 = float(np.dot(ab, ab))
        H_c = A + (float(np.dot(C - A, ab)) / ab2) * ab if ab2 > 1e-6 else M_ab
        g_top = LinearGradientSpec(
            id=f"t09_tc_{ti}",
            x1=float(C[0]),
            y1=float(C[1]),
            x2=float(H_c[0]),
            y2=float(H_c[1]),
            stops=(GradientStop(0.0, rgbC, 1.0), GradientStop(1.0, rgbC, 0.0)),
        )
        overlays.append(SvgPrimitive(tag="polygon", attrs={"points": poly_str}, fill=g_top, role="mesh_tri_top"))

    return MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.GRADIENT_MESH_SVG,
        min_version=EngineVersion.M4,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_lin,
        overlays=overlays,
        complexity_cost=float(1 + len(overlays)),
        diagnostics={
            "route": "delaunay_gouraud",
            "n_vertices": int(V.shape[0]),
            "n_triangles": len(used_tris),
            "seam_expand_px": seam_expand_px,
        },
    )


# ---------------------------------------------------------------------------
# Public Entrypoint: reconstruct(...)
# ---------------------------------------------------------------------------


def _adaptive_budget(m1_mae: float, area: int, max_gradients: int | None) -> tuple[int, int]:
    """Return (tensor_axes, rbf_blobs) adapted to residual complexity and region size."""
    if max_gradients is not None:
        cap = max(3, int(max_gradients))
        return min(6, cap), max(2, cap - 1)
    size_scale = float(np.clip(math.sqrt(max(area, 1)) / 140.0, 0.7, 1.35))
    if m1_mae >= 12.0:
        n_blobs = int(round(16 * size_scale))
        n_axes = 6
    elif m1_mae >= 6.0:
        n_blobs = int(round(12 * size_scale))
        n_axes = 6
    else:
        n_blobs = int(round(8 * size_scale))
        n_axes = 4
    n_blobs = max(5, min(20, n_blobs))
    return n_axes, n_blobs


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M4,
    context: SceneContext | None = None,
    *,
    route: str = "auto",
    max_gradients: int | None = None,
    target_mae: float = 1.25,
    seam_expand_px: float = 0.45,
) -> MaterialCandidate | None:
    """Reconstruct a complex non-separable 2D shaded region as a pure SVG 1.1 Gradient Mesh.

    Parameters
    ----------
    region : MaterialRegion
        Target vector region with binary interior/pure masks and SVG clip path.
    orig_rgb : np.ndarray
        Full original RGB uint8 image (H, W, 3).
    version : EngineVersion
        Engine version; Gradient Mesh activates at M4 and M5 (returns None for M1-M3).
    context : SceneContext | None
        Optional shared scene context.
    route : str
        One of {'auto', 'coons_tensor', 'coons_strips', 'rbf_radial',
        'hybrid_tensor_rbf', 'delaunay_gouraud'}.
    max_gradients : int | None
        Optional hard gradient budget cap (controls Illustrator editability vs fidelity).
    target_mae : float
        Early-accept MAE threshold for compact Coons tensor route in `auto` mode.
    seam_expand_px : float
        Outward vertex expansion (px) used only by Route C (`delaunay_gouraud`).
    """
    if VERSION_ORDER.get(version, 4) < VERSION_ORDER[EngineVersion.M4]:
        return None
    if route not in MESH_ROUTES:
        raise ValueError(f"Unknown gradient mesh route {route!r}; expected one of {MESH_ROUTES}")
    if region.is_stroke_or_text or region.area < 128:
        return None

    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    pm = _safe_pure_mask(region)
    if int(np.count_nonzero(pm)) < 48:
        return None

    t_start = time.perf_counter()
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    px, py, cols = _stratified_samples(pm, x0, y0, patch, max_pts=1600)
    if px.size < 32:
        return None

    # Compute M1 1D linear and single-radial baselines for adaptive budgeting & gating
    m1_grad = _fit_linear_base(region, orig_rgb, n_stops=5)
    m1_pred, _ = eval_paint_on_grid(m1_grad, px, py)
    m1_mae, m1_de, _ = _compute_metrics(m1_pred, cols)
    bw, bh = x1 - x0, y1 - y0
    rad_mae = _fit_simple_radial_residual(px, py, cols, x0, y0, bw, bh)
    simple_mae = min(m1_mae, rad_mae)
    n_axes, n_blobs = _adaptive_budget(m1_mae, region.area, max_gradients)

    if route == "coons_strips":
        n_st = min(20, max_gradients) if max_gradients is not None else max(12, min(18, n_blobs + 4))
        cand = reconstruct_coons_strips(region, orig_rgb, grid_m=6, grid_n=6, n_strips=n_st)
    elif route == "coons_tensor":
        cand = reconstruct_coons_tensor(region, orig_rgb, n_axes=n_axes, n_stops=6)
    elif route == "rbf_radial":
        cand = reconstruct_rbf_radial(region, orig_rgb, n_blobs=n_blobs, max_iter=60, base_axes=1)
    elif route == "hybrid_tensor_rbf":
        b_ax = min(3, max(2, n_axes // 2))
        b_bl = max(2, n_blobs - b_ax)
        cand = reconstruct_rbf_radial(region, orig_rgb, n_blobs=b_bl, max_iter=60, base_axes=b_ax)
    elif route == "delaunay_gouraud":
        n_int = max(4, (max_gradients - 1) // 4) if max_gradients is not None else min(16, max(8, n_blobs))
        cand = reconstruct_delaunay_gouraud(region, orig_rgb, n_interior=n_int, seam_expand_px=seam_expand_px)
    else:
        # route == "auto": Zero-seam Pareto selection between smooth Coons Tensor & Multi-RBF!
        # Do not override simple 1D linear ramps or 1-lobe radial spheres already solved by M1-M3.
        if simple_mae < 1.5:
            return None

        cand_ct = reconstruct_coons_tensor(region, orig_rgb, n_axes=n_axes, n_stops=6, max_iter=65)
        pred_ct = _eval_candidate_on_samples(cand_ct, px, py)
        mae_ct, de_ct, p95_ct = _compute_metrics(pred_ct, cols)

        # Fast-path: if compact 4-6 gradient Coons Tensor already crushes target accuracy, take it!
        if mae_ct <= max(target_mae, 0.22 * simple_mae) and de_ct <= 0.65:
            cand = cand_ct
        else:
            cand_rbf = reconstruct_rbf_radial(region, orig_rgb, n_blobs=n_blobs, max_iter=60, base_axes=1)
            pred_rbf = _eval_candidate_on_samples(cand_rbf, px, py)
            mae_rbf, de_rbf, p95_rbf = _compute_metrics(pred_rbf, cols)

            # Pareto objective: perceptual fidelity + mild gradient compactness cost
            obj_ct = mae_ct + 0.45 * de_ct + 0.06 * cand_ct.paint_count()
            obj_rbf = mae_rbf + 0.45 * de_rbf + 0.06 * cand_rbf.paint_count()
            cand = cand_rbf if obj_rbf < obj_ct else cand_ct

    # Evaluate final analytical metrics & gate against simple M1 linear/radial baseline in auto mode
    pred = _eval_candidate_on_samples(cand, px, py)
    mae, de_mean, de_p95 = _compute_metrics(pred, cols)
    mae_gain = (simple_mae - mae) / max(simple_mae, 1e-6)

    if route == "auto" and (mae_gain < 0.12 or (simple_mae - mae) < 0.45):
        return None

    dt_ms = (time.perf_counter() - t_start) * 1000.0
    cand.predicted_mae = mae
    cand.predicted_oklab_de = de_mean
    cand.complexity_cost = float(cand.paint_count())
    cand.confidence = float(np.clip(0.45 + 0.50 * mae_gain, 0.1, 0.99))
    cand.diagnostics.update(
        {
            "m1_baseline_mae": round(m1_mae, 3),
            "m1_radial_mae": round(rad_mae, 3),
            "simple_baseline_mae": round(simple_mae, 3),
            "m1_baseline_oklab_de": round(m1_de, 3),
            "predicted_mae": round(mae, 3),
            "predicted_oklab_de": round(de_mean, 3),
            "predicted_oklab_p95": round(de_p95, 3),
            "mae_gain_pct": round(100.0 * mae_gain, 2),
            "gradient_count": cand.paint_count(),
            "primitive_count": cand.primitive_count(),
            "runtime_ms": round(dt_ms, 1),
        }
    )
    return cand
