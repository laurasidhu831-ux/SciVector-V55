"""Direction 3: Translucent Cells & Vesicles (半透明细胞与囊泡).

Physics- and perception-grounded pure SVG 1.1 reconstruction and vanished-object
recovery for translucent biological cells, low-contrast vesicles/microspheres,
translucent liquid containers, dashed ghost tubes, and cellular envelopes.

Implements three distinct, benchmarkable optical routes (zero <image>, zero
<filter>/<feGaussianBlur>, zero <meshgradient>, zero per-image hacks):

- Route A (Beer-Lambert / Fresnel Shell-Thickness Model):
    I_obs = (1 - alpha(rho)) * B(x, y) + alpha(rho) * I_tint + spec(x, y)
    Unifies filled translucent droplets (L ~ sqrt(1 - rho^2)), hollow spherical/
    ellipsoidal shells (L ~ sqrt(1 - rho^2) - sqrt((1 - delta)^2 - rho^2)), and
    cylindrical liquid/ghost-tube walls (1D transverse shell thickness) via
    multi-stop stop-opacity radial/linear gradients.

- Route B (Background-Subtracted Alpha-Matte Recovery):
    Estimates smooth exterior-interpolated background field B(x, y) (robust plane
    + harmonic Laplace inpainting excluding strokes and submerged objects), then
    recovers smooth realizable (C_fg(t), alpha(t)) stop-opacity profiles so
    submerged objects remain crisply visible through translucent layers.

- Route C (Multi-Layer Cellular Anatomy Synthesizer):
    Decomposes organic cells and multi-compartment vesicles into:
      1. Smooth translucent cytoplasm volume (centered on distance-transform soma)
      2. Soft outer membrane Fresnel rim glow (concentric stop-opacity radial rim
         for convex envelopes, or clipped multi-width feathered inner strokes for
         irregular star/spindle cell contours — zero raster blur!)
      3. Smooth off-center nucleus / inner organelle radial halo + specular gleam
         without hard posterized rings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from scipy.optimize import minimize

from ..color import (
    adaptive_knot_offsets,
    eval_stops_srgb,
    fit_stops_lsq,
    oklab_delta_e,
    rgb_luma,
    rgb_to_oklab,
    simplify_stops,
)
from ..raster import render_candidate_fast
from ..types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    RGB,
    RadialGradientSpec,
    SceneContext,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
)

TRACK_ID = "t03_cells"
RouteName = Literal["auto", "beer_lambert", "alpha_matte", "cellular_anatomy"]

_BEZIER_CIRCLE_K = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0


# ---------------------------------------------------------------------------
# Geometry, Path, and Perceptual Utility Primitives
# ---------------------------------------------------------------------------


def _fmt(v: float, decimals: int = 2) -> str:
    if not math.isfinite(v):
        v = 0.0
    if abs(v) < 10 ** (-decimals):
        v = 0.0
    s = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _clamp_rgb(arr: np.ndarray | tuple[float, float, float]) -> RGB:
    return (
        int(min(255, max(0, round(float(arr[0]))))),
        int(min(255, max(0, round(float(arr[1]))))),
        int(min(255, max(0, round(float(arr[2]))))),
    )


def ellipse_bezier_path_d(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float = 0.0,
) -> str:
    """Exact 4-cubic-Bezier SVG path for a rotated ellipse (Illustrator & fast-raster safe)."""
    rx = max(0.5, float(rx))
    ry = max(0.5, float(ry))
    ang = math.radians(float(angle_deg))
    ca, sa = math.cos(ang), math.sin(ang)

    def xform(lx: float, ly: float) -> tuple[float, float]:
        return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)

    kx = _BEZIER_CIRCLE_K * rx
    ky = _BEZIER_CIRCLE_K * ry

    p0 = xform(rx, 0.0)
    c01 = xform(rx, ky)
    c02 = xform(kx, ry)
    p1 = xform(0.0, ry)
    c11 = xform(-kx, ry)
    c12 = xform(-rx, ky)
    p2 = xform(-rx, 0.0)
    c21 = xform(-rx, -ky)
    c22 = xform(-kx, -ry)
    p3 = xform(0.0, -ry)
    c31 = xform(kx, -ry)
    c32 = xform(rx, -ky)

    return (
        f"M {_fmt(p0[0])} {_fmt(p0[1])} "
        f"C {_fmt(c01[0])} {_fmt(c01[1])} {_fmt(c02[0])} {_fmt(c02[1])} {_fmt(p1[0])} {_fmt(p1[1])} "
        f"C {_fmt(c11[0])} {_fmt(c11[1])} {_fmt(c12[0])} {_fmt(c12[1])} {_fmt(p2[0])} {_fmt(p2[1])} "
        f"C {_fmt(c21[0])} {_fmt(c21[1])} {_fmt(c22[0])} {_fmt(c22[1])} {_fmt(p3[0])} {_fmt(p3[1])} "
        f"C {_fmt(c31[0])} {_fmt(c31[1])} {_fmt(c32[0])} {_fmt(c32[1])} {_fmt(p0[0])} {_fmt(p0[1])} Z"
    )


def make_ellipse_gradient_transform(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
) -> str | None:
    """Build exact SVG 1.1 gradientTransform mapping circle(cx,cy,rx) -> ellipse(rx,ry,angle)."""
    rx = max(1e-2, float(rx))
    ry = max(1e-2, float(ry))
    sy = float(np.clip(ry / rx, 0.12, 8.0))
    ang = float(angle_deg) % 180.0
    if ang > 90.0:
        ang -= 180.0
    if abs(sy - 1.0) < 0.03:
        return None
    rot_s = f" rotate({_fmt(ang, 2)})" if abs(ang) >= 0.5 else ""
    return (
        f"translate({_fmt(cx, 2)} {_fmt(cy, 2)}){rot_s} "
        f"scale(1 {_fmt(sy, 4)}) translate({_fmt(-cx, 2)} {_fmt(-cy, 2)})"
    )


@dataclass
class _RegionGeometry:
    cx: float
    cy: float
    soma_x: float
    soma_y: float
    max_dt: float
    rx: float
    ry: float
    angle_deg: float
    ux: float  # major axis unit vector
    uy: float
    vx: float  # minor axis unit vector
    vy: float
    circularity: float
    solidity: float
    aspect: float
    dist_map: np.ndarray  # float32 (bh, bw) Euclidean distance to outside


def _analyze_geometry(region: MaterialRegion) -> _RegionGeometry:
    x0, y0, x1, y1 = region.bbox
    mask_u8 = region.mask.astype(np.uint8)
    bh, bw = mask_u8.shape
    ys, xs = np.nonzero(mask_u8)
    if xs.size == 0:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        return _RegionGeometry(
            cx=cx, cy=cy, soma_x=cx, soma_y=cy, max_dt=1.0,
            rx=max(1.0, 0.5 * bw), ry=max(1.0, 0.5 * bh),
            angle_deg=0.0, ux=1.0, uy=0.0, vx=0.0, vy=1.0,
            circularity=0.0, solidity=0.0, aspect=1.0,
            dist_map=np.zeros((bh, bw), dtype=np.float32),
        )

    gx = xs.astype(np.float64) + x0 + 0.5
    gy = ys.astype(np.float64) + y0 + 0.5
    cx = float(gx.mean())
    cy = float(gy.mean())

    # Euclidean distance transform for anatomical soma center (pole of inaccessibility)
    padded = np.pad(mask_u8, 1, mode="constant", constant_values=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_dt = float(dt.max())
    if max_dt > 0.5:
        py_i, px_i = np.unravel_index(int(np.argmax(dt)), dt.shape)
        soma_x = float(px_i + x0 + 0.5)
        soma_y = float(py_i + y0 + 0.5)
    else:
        soma_x, soma_y, max_dt = cx, cy, 1.0

    # PCA for principal axes & elliptical semi-axes (exact for uniform disk: 2*sigma = R)
    dx = gx - cx
    dy = gy - cy
    cov = np.array(
        [
            [float(np.mean(dx * dx)), float(np.mean(dx * dy))],
            [float(np.mean(dx * dy)), float(np.mean(dy * dy))],
        ],
        dtype=np.float64,
    )
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.25)
    evecs = evecs[:, order]
    ux, uy = float(evecs[0, 0]), float(evecs[1, 0])
    if ux < 0.0:
        ux, uy = -ux, -uy
    vx, vy = -uy, ux
    angle_deg = math.degrees(math.atan2(uy, ux))

    # Project mask points to obtain both variance-based and quantile-based semi-axes
    proj_u = dx * ux + dy * uy
    proj_v = dx * vx + dy * vy
    rx_pca = 2.0 * math.sqrt(float(evals[0]))
    ry_pca = 2.0 * math.sqrt(float(evals[1]))
    rx_ext = 0.5 * (float(np.percentile(proj_u, 99.0)) - float(np.percentile(proj_u, 1.0)))
    ry_ext = 0.5 * (float(np.percentile(proj_v, 99.0)) - float(np.percentile(proj_v, 1.0)))
    rx = max(1.5, 0.55 * rx_ext + 0.45 * rx_pca)
    ry = max(1.5, 0.55 * ry_ext + 0.45 * ry_pca)

    area = float(xs.size)
    perim = max(float(region.perimeter), 1e-3)
    if perim < 1.0:
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = max(sum(float(cv2.arcLength(c, True)) for c in cnts), 1.0)
    circularity = float(min(1.2, 4.0 * math.pi * area / (perim * perim)))

    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        all_pts = np.vstack(cnts)
        hull = cv2.convexHull(all_pts)
        hull_area = max(float(cv2.contourArea(hull)), area)
        solidity = float(min(1.0, area / hull_area))
    else:
        solidity = 1.0

    aspect = float(rx / max(ry, 1e-3))
    return _RegionGeometry(
        cx=cx, cy=cy, soma_x=soma_x, soma_y=soma_y, max_dt=max_dt,
        rx=rx, ry=ry, angle_deg=angle_deg, ux=ux, uy=uy, vx=vx, vy=vy,
        circularity=circularity, solidity=solidity, aspect=aspect,
        dist_map=dt,
    )


def _compute_image_oklab_grad(rgb: np.ndarray) -> np.ndarray:
    """Perceptual OKLab gradient magnitude scaled by 100."""
    lab = rgb_to_oklab(rgb)
    gx = cv2.Sobel(lab, cv2.CV_64F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(lab, cv2.CV_64F, 0, 1, ksize=3) / 4.0
    return np.sqrt(np.sum(gx * gx + gy * gy, axis=-1)) * 100.0


def _estimate_exterior_background(
    orig_rgb: np.ndarray,
    region: MaterialRegion,
    context: SceneContext | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estimate smooth background field B(x,y) over region.bbox from clean exterior collar.

    Uses robust Huber-reweighted linear plane fit plus optional harmonic Laplace
    inpainting when the exterior background varies non-linearly across the region.

    Returns:
        bg_field: float64 (bh, bw, 3) estimated underlying background RGB
        bg_mean: float64 (3,) robust mean exterior RGB
        plane_coefs: float64 (3, 3) linear plane [c0, cx, cy] in bbox-local centered coords
        confidence: float in [0, 1] reliability of exterior background estimate
    """
    H, W = orig_rgb.shape[:2]
    x0, y0, x1, y1 = region.bbox
    bh, bw = region.mask.shape

    pad = int(max(6, min(18, round(0.25 * min(bw, bh)) + 4)))
    ex0 = max(0, x0 - pad)
    ey0 = max(0, y0 - pad)
    ex1 = min(W, x1 + pad)
    ey1 = min(H, y1 + pad)
    ew, eh = ex1 - ex0, ey1 - ey0

    crop = orig_rgb[ey0:ey1, ex0:ex1].astype(np.float64)
    ext_mask = np.zeros((eh, ew), dtype=np.uint8)
    oy, ox = y0 - ey0, x0 - ex0
    ext_mask[oy : oy + bh, ox : ox + bw] = region.mask.astype(np.uint8)

    # Outer collar ring excluding 2px AA halo immediately adjacent to boundary
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_out_r = max(5, min(13, pad - 1))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_out_r + 1, 2 * k_out_r + 1))
    inner_excl = cv2.dilate(ext_mask, k_in)
    outer_ring = cv2.dilate(ext_mask, k_out)
    collar = (outer_ring > 0) & (inner_excl == 0)

    # Exclude crisp strokes/text from exterior collar sampling
    if context is not None and context.stroke_mask is not None:
        sm_crop = context.stroke_mask[ey0:ey1, ex0:ex1]
        if sm_crop.shape == collar.shape:
            collar_clean = collar & (~sm_crop)
            if np.count_nonzero(collar_clean) >= 24:
                collar = collar_clean

    # Reject high-gradient edge pixels in collar
    grad = _compute_image_oklab_grad(crop)
    if np.count_nonzero(collar) >= 24:
        g_vals = grad[collar]
        g_thr = max(4.0, float(np.percentile(g_vals, 72.0)))
        collar_smooth = collar & (grad <= g_thr)
        if np.count_nonzero(collar_smooth) >= 20:
            collar = collar_smooth

    cy_c, cx_c = np.nonzero(collar)
    fallback_rgb = (
        np.array(context.canvas_bg_rgb, dtype=np.float64)
        if context is not None
        else np.array([255.0, 255.0, 255.0], dtype=np.float64)
    )
    if cx_c.size < 12:
        bg_field = np.broadcast_to(fallback_rgb[None, None, :], (bh, bw, 3)).copy()
        coefs = np.zeros((3, 3), dtype=np.float64)
        coefs[0] = fallback_rgb
        return bg_field, fallback_rgb.copy(), coefs, 0.15

    vals = crop[cy_c, cx_c]  # (N, 3)
    # Initial robust rejection of foreign neighboring structures via median + MAD in RGB
    med = np.median(vals, axis=0)
    dist_med = np.linalg.norm(vals - med[None, :], axis=1)
    mad = float(np.median(dist_med))
    inlier_thr = max(14.0, 3.2 * max(mad, 2.5))
    inliers = dist_med <= inlier_thr
    if np.count_nonzero(inliers) < 12:
        inliers = np.ones(vals.shape[0], dtype=bool)

    px = cx_c[inliers].astype(np.float64) - (ox + 0.5 * bw)
    py = cy_c[inliers].astype(np.float64) - (oy + 0.5 * bh)
    yv = vals[inliers]

    # Iteratively reweighted Huber plane fit B(x,y) = c0 + cx*x + cy*y
    scale_x = max(1.0, 0.5 * bw)
    scale_y = max(1.0, 0.5 * bh)
    X = np.stack([np.ones_like(px), px / scale_x, py / scale_y], axis=1)
    w = np.ones(px.size, dtype=np.float64)
    coefs = np.zeros((3, 3), dtype=np.float64)
    for _ in range(3):
        Xw = X * w[:, None]
        A = Xw.T @ X + np.diag([1e-4, 0.08, 0.08]) * float(np.sum(w)) / max(px.size, 1)
        b_rhs = Xw.T @ yv
        try:
            coefs = np.linalg.solve(A, b_rhs)
        except np.linalg.LinAlgError:
            coefs = np.linalg.lstsq(A, b_rhs, rcond=None)[0]
        pred = X @ coefs
        res = np.linalg.norm(yv - pred, axis=1)
        sigma = max(3.0, 1.4826 * float(np.median(res)))
        w = np.where(res <= 1.5 * sigma, 1.0, (1.5 * sigma) / np.maximum(res, 1e-6))

    # Clamp plane prediction over bbox to collar robust range (+ tiny margin)
    gx_b, gy_b = np.meshgrid(
        (np.arange(bw, dtype=np.float64) - 0.5 * bw) / scale_x,
        (np.arange(bh, dtype=np.float64) - 0.5 * bh) / scale_y,
    )
    bg_plane = (
        coefs[0][None, None, :]
        + coefs[1][None, None, :] * gx_b[..., None]
        + coefs[2][None, None, :] * gy_b[..., None]
    )
    lo = np.percentile(yv, 2.0, axis=0) - 4.0
    hi = np.percentile(yv, 98.0, axis=0) + 4.0
    bg_plane = np.clip(bg_plane, np.maximum(0.0, lo), np.minimum(255.0, hi))

    # Check if collar has significant non-linear curvature; if so, blend harmonic inpainting
    plane_res = float(np.median(np.linalg.norm(yv - (X @ coefs), axis=1)))
    bg_field = bg_plane
    if plane_res > 3.5 and min(bw, bh) >= 12 and max(bw, bh) <= 320:
        # Fast coarse harmonic Laplace inpainting inside ext_mask using cleaned collar values
        scale_ds = 1.0 if max(eh, ew) <= 120 else 120.0 / max(eh, ew)
        dw = max(8, int(round(ew * scale_ds)))
        dh = max(8, int(round(eh * scale_ds)))
        known_full = np.zeros((eh, ew), dtype=bool)
        known_full[cy_c[inliers], cx_c[inliers]] = True
        known_ds = cv2.resize(known_full.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        crop_ds = cv2.resize(crop.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float64)
        # Initialize unknown pixels with plane prediction
        gx_e, gy_e = np.meshgrid(
            (np.linspace(0, ew - 1, dw) - (ox + 0.5 * bw)) / scale_x,
            (np.linspace(0, eh - 1, dh) - (oy + 0.5 * bh)) / scale_y,
        )
        u = (
            coefs[0][None, None, :]
            + coefs[1][None, None, :] * gx_e[..., None]
            + coefs[2][None, None, :] * gy_e[..., None]
        )
        u = np.clip(u, np.maximum(0.0, lo), np.minimum(255.0, hi))
        u[known_ds] = crop_ds[known_ds]
        unk = ~known_ds
        for _ in range(32):
            avg = 0.25 * (
                np.roll(u, 1, axis=0)
                + np.roll(u, -1, axis=0)
                + np.roll(u, 1, axis=1)
                + np.roll(u, -1, axis=1)
            )
            # Keep borders anchored via reflection
            avg[0] = u[1]
            avg[-1] = u[-2]
            avg[:, 0] = u[:, 1]
            avg[:, -1] = u[:, -2]
            u[unk] = avg[unk]
        u_full = cv2.resize(u.astype(np.float32), (ew, eh), interpolation=cv2.INTER_LINEAR).astype(np.float64)
        bg_harm = np.clip(u_full[oy : oy + bh, ox : ox + bw], np.maximum(0.0, lo), np.minimum(255.0, hi))
        bg_field = 0.65 * bg_harm + 0.35 * bg_plane

    bg_mean = np.average(yv, axis=0, weights=w)
    inlier_frac = float(np.count_nonzero(inliers)) / max(1.0, float(vals.shape[0]))
    uniformity = math.exp(-max(0.0, plane_res - 2.0) / 18.0)
    confidence = float(np.clip(inlier_frac * uniformity, 0.1, 1.0))
    return bg_field, bg_mean, coefs, confidence


def _detect_submerged_outliers(
    patch_rgb: np.ndarray,
    bg_field: np.ndarray,
    pure_mask: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Identify clean translucent-medium pixels excluding submerged foreign objects/strokes.

    E.g. purple bacteria inside a cyan beaker, red tumor cells inside a pink envelope,
    or a bright filament crossing a translucent microsphere. Uses low-gradient smooth
    pixels to anchor the medium reference so dense submerged objects (up to ~45% area)
    cannot hijack the median!
    """
    n_pure = int(np.count_nonzero(pure_mask))
    if n_pure < 30:
        return pure_mask.copy(), False

    grad = _compute_image_oklab_grad(patch_rgb)
    lab_full = rgb_to_oklab(patch_rgb)
    diff_norm = np.linalg.norm(patch_rgb.astype(np.float64) - bg_field, axis=-1)

    g_pure = grad[pure_mask]
    # Anchor medium statistics on the smoothest 45% of pixels (free of submerged object contours)
    g_smooth_thr = max(2.2, float(np.percentile(g_pure, 45.0)))
    smooth_pix = pure_mask & (grad <= g_smooth_thr)
    if np.count_nonzero(smooth_pix) < max(16, int(0.18 * n_pure)):
        smooth_pix = pure_mask

    # Among smooth pixels, prefer those closer to exterior background (medium sits closer to bg than opaque submerged debris)
    de_bg_full = oklab_delta_e(patch_rgb, bg_field)
    sm_de_bg = de_bg_full[smooth_pix]
    bg_near_thr = float(np.percentile(sm_de_bg, 65.0))
    anchor_pix = smooth_pix & (de_bg_full <= max(bg_near_thr, 3.0))
    if np.count_nonzero(anchor_pix) < 12:
        anchor_pix = smooth_pix

    med_lab = np.median(lab_full[anchor_pix], axis=0)
    anchor_dist = np.linalg.norm(lab_full[anchor_pix] - med_lab[None, :], axis=1) * 100.0
    mad_lab = max(1.8, float(np.median(anchor_dist)))

    de_from_med = np.linalg.norm(lab_full - med_lab[None, None, :], axis=-1) * 100.0
    g_hi_thr = max(5.5, float(np.percentile(g_pure, 75.0)))

    # Foreign submerged objects have sharp contours OR large chromatic jump from smooth medium
    # Compute local gradient density (blurred gradient) to flag solid interiors of submerged rods/cells
    grad_density = cv2.GaussianBlur(grad, (0, 0), 3.0)
    outlier = pure_mask & (
        (de_from_med > max(16.0, 4.5 * mad_lab))
        | ((de_from_med > max(9.5, 2.8 * mad_lab)) & ((grad > g_hi_thr) | (grad_density > 4.2)))
    )

    if np.count_nonzero(outlier) > 0:
        out_u8 = cv2.dilate(outlier.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        clean = pure_mask & (~out_u8)
    else:
        clean = pure_mask.copy()

    out_frac = 1.0 - float(np.count_nonzero(clean)) / max(1, n_pure)
    if np.count_nonzero(clean) < max(20, int(0.28 * n_pure)):
        return pure_mask.copy(), False

    # Distinguish INTRINSIC biological cellular anatomy (same-hue darker nucleus / achromatic
    # specular highlight / smooth soft rim inside a cell, e.g. pink cell + rose nucleus or
    # purple sperm head + purple nucleus + white specular) from FOREIGN submerged objects or
    # boundary strokes (e.g. purple bacteria in cyan beaker, red cells in pink envelope,
    # crossing green filament, or red dashed borders)!
    n_out_cc, out_lbl, out_stats, _ = cv2.connectedComponentsWithStats(outlier.astype(np.uint8))
    sig_ccs = [i for i in range(1, n_out_cc) if int(out_stats[i, cv2.CC_STAT_AREA]) >= 12]

    # Measure chromatic hue divergence between smooth medium anchor and outlier pixels in OKLab (a, b)
    med_ab = med_lab[1:3]
    out_lab = lab_full[outlier]
    out_ab = np.median(out_lab[:, 1:3], axis=0) if out_lab.shape[0] > 0 else med_ab
    med_c = float(np.hypot(med_ab[0], med_ab[1]))
    out_c = float(np.hypot(out_ab[0], out_ab[1]))
    hue_shift_deg = 0.0
    if med_c > 0.015 and out_c > 0.015:
        cos_h = float(np.clip(np.dot(med_ab, out_ab) / (med_c * out_c), -1.0, 1.0))
        hue_shift_deg = math.degrees(math.acos(cos_h))

    # Check if outliers touch the region boundary (like crossing filaments or dashed border strokes)
    padded_m = np.pad(pure_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    dt_m = cv2.distanceTransform(padded_m, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_dt_m = max(1.0, float(dt_m.max()))
    boundary_touch_frac = (
        float(np.count_nonzero(outlier & (dt_m <= 2.5))) / max(1.0, float(np.count_nonzero(outlier)))
    )

    # Foreign submerged debris / crossing strokes satisfy AT LEAST ONE of:
    #   (a) Strong hue shift (> 36 deg) from the translucent medium (e.g., purple bacteria in cyan liquid,
    #       green filament crossing blue vesicle)
    #   (b) Heavy boundary-touching stroke contamination (e.g., dashed red tube borders)
    #   (c) Many scattered textured high-gradient islands (>= 4 components with strong edge density)
    is_foreign_hue = hue_shift_deg > 36.0
    is_boundary_stroke = boundary_touch_frac > 0.28 and float(np.mean(grad[outlier])) > 4.5
    is_cluttered_debris = len(sig_ccs) >= 4 and float(np.mean(grad[outlier])) > 6.5

    if not (is_foreign_hue or is_boundary_stroke or is_cluttered_debris):
        # Same-hue intrinsic multi-compartment cellular structure (e.g., cell cytoplasm + nucleus + highlight)!
        return pure_mask.copy(), False

    # Submerged foreign objects exist if outlier islands cover >= 4% and carry distinct edge energy
    has_submerged = (
        out_frac >= 0.04
        and float(np.percentile(diff_norm[pure_mask], 95.0)) > 20.0
        and float(np.mean(grad[outlier])) > 3.8
    )
    return clean, has_submerged


def _shading_coherence(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Cosine similarity between smoothed luminance gradients of orig and rendered patch."""
    if np.count_nonzero(mask) < 16:
        return 0.0
    lo = cv2.GaussianBlur(rgb_luma(orig_patch), (0, 0), 1.2)
    lr = cv2.GaussianBlur(rgb_luma(ren_patch), (0, 0), 1.2)
    gxo = cv2.Sobel(lo, cv2.CV_64F, 1, 0, ksize=3)
    gyo = cv2.Sobel(lo, cv2.CV_64F, 0, 1, ksize=3)
    gxr = cv2.Sobel(lr, cv2.CV_64F, 1, 0, ksize=3)
    gyr = cv2.Sobel(lr, cv2.CV_64F, 0, 1, ksize=3)
    m = mask
    dot = float(np.sum(gxo[m] * gxr[m] + gyo[m] * gyr[m]))
    no = math.sqrt(float(np.sum(gxo[m] ** 2 + gyo[m] ** 2)))
    nr = math.sqrt(float(np.sum(gxr[m] ** 2 + gyr[m] ** 2)))
    if no < 1e-4 or nr < 1e-4:
        return 1.0 if (no < 1.0 and nr < 1.0) else 0.0
    return float(np.clip(dot / (no * nr), -1.0, 1.0))


def _translucency_retention(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    bg_field: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Measure how well subtle object-vs-background contrast is retained (in [0, 1])."""
    if np.count_nonzero(mask) < 8:
        return 1.0
    de_orig = oklab_delta_e(orig_patch[mask], bg_field[mask])
    de_ren = oklab_delta_e(ren_patch[mask], bg_field[mask])
    m_orig = float(np.mean(de_orig))
    if m_orig < 0.8:
        return 1.0
    m_ren = float(np.mean(de_ren))
    # Penalize both vanishing (m_ren << m_orig) and over-amplification (m_ren >> m_orig)
    ratio = m_ren / max(m_orig, 1e-5)
    amp_score = math.exp(-abs(math.log(max(ratio, 1e-3))) * 1.15)
    # Also reward spatial correlation of contrast profiles
    if float(np.std(de_orig)) > 0.25 and float(np.std(de_ren)) > 0.15:
        corr = float(np.corrcoef(de_orig, de_ren)[0, 1])
        if not math.isfinite(corr):
            corr = 0.0
    else:
        corr = 1.0 if abs(m_ren - m_orig) < 1.5 else 0.5
    return float(np.clip(0.65 * amp_score + 0.35 * max(0.0, corr), 0.0, 1.0))


def _is_bg_matching_canvas(
    bg_mean: np.ndarray,
    bg_field: np.ndarray,
    context: SceneContext | None,
) -> bool:
    canvas = (
        np.array(context.canvas_bg_rgb, dtype=np.float64)
        if context is not None
        else np.array([255.0, 255.0, 255.0], dtype=np.float64)
    )
    de_mean = float(oklab_delta_e(bg_mean, canvas))
    de_max = float(np.percentile(oklab_delta_e(bg_field, canvas[None, None, :]), 90.0))
    return de_mean < 1.8 and de_max < 2.8


def _want_pure_translucent_overlay(
    region: MaterialRegion,
    bg_mean: np.ndarray,
    bg_field: np.ndarray,
    context: SceneContext | None,
) -> bool:
    """Decide whether candidate base_fill should be pure stop-opacity translucent (no opaque backing)."""
    if bool(region.meta.get("translucent_overlay_only", False)):
        return True
    if context is not None:
        if bool(context.extra.get("translucent_overlay_only", False)):
            return True
        if context.extra.get("underlying_bg_rgb") is not None:
            return True
    # If exterior background matches canvas_bg_rgb, pure stop-opacity over canvas is exact AND transparent!
    return _is_bg_matching_canvas(bg_mean, bg_field, context)


def _build_bg_continuation_paint(
    bg_field: np.ndarray,
    bg_mean: np.ndarray,
    plane_coefs: np.ndarray,
    bbox: tuple[int, int, int, int],
    region_id: str,
) -> SvgPaint:
    """Build ultra-clean 2-stop linear or solid paint continuing exterior B(x,y) behind region."""
    x0, y0, x1, y1 = bbox
    bh, bw = bg_field.shape[:2]
    # Check if background plane varies meaningfully across bbox
    c_tl = bg_field[0, 0]
    c_tr = bg_field[0, -1]
    c_bl = bg_field[-1, 0]
    c_br = bg_field[-1, -1]
    corners = np.stack([c_tl, c_tr, c_bl, c_br], axis=0)
    span_de = float(np.max(oklab_delta_e(corners, bg_mean[None, :])))
    if span_de < 1.2:
        return SolidPaint(color=_clamp_rgb(bg_mean), opacity=1.0)

    # Direction of strongest background luminance/color change
    gx_v = plane_coefs[1]
    gy_v = plane_coefs[2]
    dx = float(np.sum(gx_v * np.array([0.3, 0.59, 0.11])))
    dy = float(np.sum(gy_v * np.array([0.3, 0.59, 0.11])))
    if math.hypot(dx, dy) < 1e-3:
        dx = float(np.linalg.norm(gx_v))
        dy = float(np.linalg.norm(gy_v))
    norm = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / norm, dy / norm
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half_len = 0.5 * (abs(ux) * bw + abs(uy) * bh)
    px1, py1 = cx - ux * half_len, cy - uy * half_len
    px2, py2 = cx + ux * half_len, cy + uy * half_len

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    ddx, ddy = px2 - px1, py2 - py1
    l2 = max(ddx * ddx + ddy * ddy, 1e-6)
    t = np.clip(((xs - px1) * ddx + (ys - py1) * ddy) / l2, 0.0, 1.0)
    stops = fit_stops_lsq(t.ravel(), bg_field.reshape(-1, 3), [0.0, 0.5, 1.0], ridge=0.03, smooth_reg=0.05)
    stops = simplify_stops(stops, max_de_err=0.6, min_stops=2)
    return LinearGradientSpec(
        id=f"T03_BG_{region_id}",
        x1=px1, y1=py1, x2=px2, y2=py2,
        stops=stops,
    )


def _make_full_bbox_overlay(
    paint: SvgPaint,
    bbox: tuple[int, int, int, int],
    role: str = "translucent_layer",
    opacity: float = 1.0,
) -> SvgPrimitive:
    x0, y0, x1, y1 = bbox
    return SvgPrimitive(
        tag="rect",
        attrs={
            "x": _fmt(float(x0), 2),
            "y": _fmt(float(y0), 2),
            "width": _fmt(float(max(1, x1 - x0)), 2),
            "height": _fmt(float(max(1, y1 - y0)), 2),
        },
        fill=paint,
        opacity=float(np.clip(opacity, 0.0, 1.0)),
        role=role,
    )


def _eval_radial_param(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    fx: float,
    fy: float,
) -> np.ndarray:
    """Exact SVG 1.1 focal elliptical radial gradient parameter t in [0, 1]."""
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    # Inverse of translate(cx,cy) rotate(ang) scale(1, ry/rx) translate(-cx,-cy)
    sy = max(0.12, min(8.0, ry / max(rx, 1e-3)))
    dx0 = xs - cx
    dy0 = ys - cy
    rx_p = dx0 * ca + dy0 * sa
    ry_p = (-dx0 * sa + dy0 * ca) / sy
    xg = rx_p + cx
    yg = ry_p + cy

    # Clamp focal point in gradient space to 0.78 * rx
    r = max(1e-2, rx)
    vfx = fx - cx
    vfy = fy - cy
    fdist = math.hypot(vfx, vfy)
    if fdist > 0.78 * r and fdist > 1e-6:
        sc = (0.78 * r) / fdist
        fx_c, fy_c = cx + vfx * sc, cy + vfy * sc
    else:
        fx_c, fy_c = fx, fy

    vx = cx - fx_c
    vy = cy - fy_c
    ddx = xg - fx_c
    ddy = yg - fy_c
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        t = np.hypot(ddx, ddy) / r
    else:
        a_coef = max(r * r - (vx * vx + vy * vy), 1e-6)
        b_coef = ddx * vx + ddy * vy
        c_coef = ddx * ddx + ddy * ddy
        disc = np.maximum(0.0, b_coef * b_coef + a_coef * c_coef)
        t = (-b_coef + np.sqrt(disc)) / a_coef
    return np.clip(t, 0.0, 1.0)


def _optimize_focal_point(
    xs: np.ndarray,
    ys: np.ndarray,
    luma_or_res: np.ndarray,
    mask: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
) -> tuple[float, float]:
    """Find optimal focal offset (fx, fy) in gradient space aligned with brightest/strongest highlight."""
    if np.count_nonzero(mask) < 12:
        return cx, cy
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    sy = max(0.12, min(8.0, ry / max(rx, 1e-3)))

    mx = xs[mask] - cx
    my = ys[mask] - cy
    # Convert to unscaled gradient-space offsets
    gx = mx * ca + my * sa
    gy = (-mx * sa + my * ca) / sy
    vals = luma_or_res[mask]

    # Top 15% brightest pixels define highlight direction
    p85 = float(np.percentile(vals, 85.0))
    p15 = float(np.percentile(vals, 15.0))
    if p85 - p15 < 1.5:
        return cx, cy

    hi_w = np.maximum(0.0, vals - p85)
    if float(np.sum(hi_w)) > 1e-6:
        hx = float(np.sum(gx * hi_w) / np.sum(hi_w))
        hy = float(np.sum(gy * hi_w) / np.sum(hi_w))
    else:
        lo_w = np.maximum(0.0, p15 - vals)
        if float(np.sum(lo_w)) > 1e-6:
            hx = -float(np.sum(gx * lo_w) / np.sum(lo_w))
            hy = -float(np.sum(gy * lo_w) / np.sum(lo_w))
        else:
            return cx, cy

    # Damp focal shift conservatively to [0, 0.65 * rx] for smooth 3D shading & Illustrator safety
    dist = math.hypot(hx, hy)
    max_shift = 0.65 * max(rx, 1.0)
    if dist > max_shift and dist > 1e-6:
        hx *= max_shift / dist
        hy *= max_shift / dist
    return cx + hx, cy + hy


def _solve_alpha_color_stops(
    t_vals: np.ndarray,
    orig_vals: np.ndarray,
    bg_vals: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray | None = None,
    alpha_floor: float = 0.0,
    alpha_ceil: float = 0.88,
    rim_fade: bool = False,
) -> tuple[GradientStop, ...]:
    """Fit coupled (stop-color, stop-opacity) piecewise-linear profile reproducing orig over bg.

    For each stop k, ensures exact Porter-Duff compositing:
        (1 - alpha_k) * B_k + alpha_k * C_k  ~=  I_k
    while keeping alpha_k physically translucent (< 1.0) whenever color gamut allows!
    """
    offs = np.asarray(sorted(set(float(np.clip(o, 0.0, 1.0)) for o in offsets)), dtype=np.float64)
    if offs.size < 2 or offs[0] > 0.0 or offs[-1] < 1.0:
        offs = np.unique(np.concatenate([[0.0], offs, [1.0]]))
    k = offs.size

    # Fit smooth target I(t) and smooth local background B(t) at knots via ridge LSQ
    stops_i = fit_stops_lsq(t_vals, orig_vals, offs, weights=weights, ridge=0.015, smooth_reg=0.03, suppress_dips=True)
    stops_b = fit_stops_lsq(t_vals, bg_vals, offs, weights=weights, ridge=0.025, smooth_reg=0.06, suppress_dips=False)
    I_k = np.array([s.color for s in stops_i], dtype=np.float64)
    B_k = np.array([s.color for s in stops_b], dtype=np.float64)
    D_k = I_k - B_k  # signed color residual at each stop

    # Minimum physically realizable opacity at each knot so C_k = B_k + D_k / alpha_k in [0, 255]
    a_min = np.zeros(k, dtype=np.float64)
    for i in range(k):
        req = 0.0
        for ch in range(3):
            d = D_k[i, ch]
            if d > 1e-4:
                headroom = max(255.0 - B_k[i, ch], 1.0)
                req = max(req, d / headroom)
            elif d < -1e-4:
                headroom = max(B_k[i, ch], 1.0)
                req = max(req, (-d) / headroom)
        a_min[i] = float(np.clip(req, 0.0, 1.0))

    # Smooth optical density target: give modest saturation headroom (~1.45x min_alpha)
    # so stop colors stay natural (never harsh saturated neon) while preserving translucency!
    d_mag = np.linalg.norm(D_k, axis=1)
    a_pref = np.maximum(a_min * 1.38 + 0.04, np.minimum(0.72, d_mag / 55.0))
    # Smooth alpha slightly across knots to prevent step jumps
    if k >= 3:
        a_sm = a_pref.copy()
        a_sm[1:-1] = 0.25 * a_pref[:-2] + 0.5 * a_pref[1:-1] + 0.25 * a_pref[2:]
        a_pref = np.maximum(a_sm, a_min * 1.05)

    a_k = np.clip(np.maximum(a_pref, a_min), alpha_floor, max(alpha_ceil, float(np.max(a_min))))
    if rim_fade and k >= 3:
        # Feather outer stop smoothly toward low opacity when outer residual is small
        if d_mag[-1] < 10.0:
            a_k[-1] = min(a_k[-1], max(a_min[-1], float(d_mag[-1] / 38.0)))

    out_stops: list[GradientStop] = []
    for i in range(k):
        ai = float(np.clip(a_k[i], 0.0, 1.0))
        if ai < 0.025:
            # Nearly transparent stop: pick color from nearest non-zero residual to avoid gray fringe
            nz = np.where(d_mag > 2.0)[0]
            ref_i = int(nz[np.argmin(np.abs(nz - i))]) if nz.size > 0 else i
            ref_a = max(float(a_k[ref_i]), 0.15)
            col = np.clip(B_k[ref_i] + D_k[ref_i] / ref_a, 0.0, 255.0)
        else:
            col = np.clip(B_k[i] + D_k[i] / ai, 0.0, 255.0)
        out_stops.append(GradientStop(offset=round(float(offs[i]), 4), color=_clamp_rgb(col), opacity=round(ai, 4)))
    return tuple(out_stops)


def _fit_specular_overlay(
    orig_patch: np.ndarray,
    pred_patch: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    region_id: str,
    suffix: str = "SPEC",
    min_gain_de: float = 0.45,
) -> SvgPrimitive | None:
    """Fit a soft off-center specular/subsurface highlight RadialGradient overlay (stop-opacity -> 0)."""
    if np.count_nonzero(mask) < 25:
        return None
    x0, y0, x1, y1 = bbox
    bh, bw = mask.shape
    res_rgb = orig_patch.astype(np.float64) - pred_patch.astype(np.float64)
    res_lum = 0.2126 * res_rgb[..., 0] + 0.7152 * res_rgb[..., 1] + 0.0722 * res_rgb[..., 2]
    res_lum = cv2.GaussianBlur(res_lum, (0, 0), 1.0)
    vals = res_lum[mask]
    peak = float(np.percentile(vals, 98.0))
    if peak < 7.5:
        return None

    hi_mask = mask & (res_lum >= max(5.0, 0.45 * peak))
    n_hi = int(np.count_nonzero(hi_mask))
    if n_hi < 6 or n_hi > int(0.60 * np.count_nonzero(mask)):
        return None

    # Take largest coherent highlight component
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(hi_mask.astype(np.uint8))
    if n_lbl <= 1:
        return None
    best_i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = lbl == best_i
    if int(np.count_nonzero(blob)) < 6:
        return None

    ys, xs = np.nonzero(blob)
    w = np.maximum(0.1, res_lum[blob]) ** 2
    gx = xs.astype(np.float64) + x0 + 0.5
    gy = ys.astype(np.float64) + y0 + 0.5
    cx = float(np.sum(gx * w) / np.sum(w))
    cy = float(np.sum(gy * w) / np.sum(w))
    dx = gx - cx
    dy = gy - cy
    cov = np.array(
        [
            [float(np.sum(w * dx * dx) / np.sum(w)), float(np.sum(w * dx * dy) / np.sum(w))],
            [float(np.sum(w * dx * dy) / np.sum(w)), float(np.sum(w * dy * dy) / np.sum(w))],
        ],
        dtype=np.float64,
    )
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 1.0)
    evecs = evecs[:, order]
    ang = math.degrees(math.atan2(float(evecs[1, 0]), float(evecs[0, 0])))
    rx = float(np.clip(2.45 * math.sqrt(float(evals[0])), 2.5, 0.75 * max(bw, bh)))
    ry = float(np.clip(2.45 * math.sqrt(float(evals[1])), 2.0, 0.75 * max(bw, bh)))

    # Estimate highlight target color (tinted white/bright highlight) and peak opacity
    base_hi = pred_patch[blob].astype(np.float64)
    orig_hi = orig_patch[blob].astype(np.float64)
    hi_col = np.clip(np.percentile(orig_hi, 95.0, axis=0) + 18.0, 0.0, 255.0)
    # Solve peak opacity via projection onto (hi_col - base_hi)
    delta_target = orig_hi - base_hi
    delta_dir = hi_col[None, :] - base_hi
    denom = np.sum(delta_dir * delta_dir, axis=1) + 1e-4
    a_est = np.clip(np.sum(delta_target * delta_dir, axis=1) / denom, 0.0, 0.92)
    peak_a = float(np.clip(np.percentile(a_est, 88.0), 0.10, 0.85))
    if peak_a < 0.10:
        return None

    col_rgb = _clamp_rgb(hi_col)
    gt = make_ellipse_gradient_transform(cx, cy, rx, ry, ang)
    grad = RadialGradientSpec(
        id=f"T03_{suffix}_{region_id}",
        cx=cx, cy=cy, r=rx, fx=cx, fy=cy,
        stops=(
            GradientStop(0.0, col_rgb, round(peak_a, 4)),
            GradientStop(0.35, col_rgb, round(peak_a * 0.72, 4)),
            GradientStop(0.70, col_rgb, round(peak_a * 0.25, 4)),
            GradientStop(1.0, col_rgb, 0.0),
        ),
        gradient_transform=gt,
    ).clamped_focal(0.78)

    # Verify positive perceptual OKLab improvement before accepting
    xx, yy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    t_map = _eval_radial_param(xx, yy, cx, cy, rx, ry, ang, cx, cy)
    ov_rgb, ov_op = eval_stops_srgb(t_map, grad.stops)
    comp = ov_rgb * ov_op[..., None] + pred_patch.astype(np.float64) * (1.0 - ov_op[..., None])
    de_before = float(np.mean(oklab_delta_e(orig_patch[mask], pred_patch[mask])))
    de_after = float(np.mean(oklab_delta_e(orig_patch[mask], comp[mask])))
    if de_before - de_after < min_gain_de * (float(n_hi) / max(1.0, float(np.count_nonzero(mask)))):
        return None

    return _make_full_bbox_overlay(grad, bbox, role="specular_glow")


# ---------------------------------------------------------------------------
# Public API 1: Region Scorer (High Sensitivity to Faint Translucent Vesicles)
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score likelihood in [0, 1] that `region` is a translucent cell, vesicle, liquid, or envelope.

    Calibrated with high sensitivity to low-contrast translucent microspheres
    (OKLab ΔE in [1.5, 16], CIELAB ΔE in [3, 25]) so they are never dropped,
    flattened, or swallowed, while rejecting opaque high-contrast solids, crisp
    text/strokes, and huge flat canvas background panels.
    """
    if region.is_stroke_or_text or region.area < 40:
        return 0.0
    x0, y0, x1, y1 = region.bbox
    H, W = orig_rgb.shape[:2]
    if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return 0.0

    # Huge canvas-touching low-contrast background panels belong to t06_backgrounds
    area_frac = float(region.area) / max(1.0, float(H * W))
    if region.is_background_touching and area_frac > 0.10:
        return 0.05

    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    if np.count_nonzero(pure) < 16:
        return 0.0

    patch = orig_rgb[y0:y1, x0:x1]
    geom = _analyze_geometry(region)
    bg_field, bg_mean, _, bg_conf = _estimate_exterior_background(orig_rgb, region, context)
    clean_mask, has_submerged = _detect_submerged_outliers(patch, bg_field, pure)

    # 1. Exterior contrast (translucent objects sit softly over their surroundings)
    de_ext = oklab_delta_e(patch[clean_mask], bg_field[clean_mask])
    de_ext_mean = float(np.mean(de_ext))
    de_ext_p95 = float(np.percentile(de_ext, 95.0))

    # 2. Internal shading span & smoothness (distinguishes translucent volume from flat solid)
    lab_in = rgb_to_oklab(patch[clean_mask])
    med_lab = np.median(lab_in, axis=0)
    int_spread = np.linalg.norm(lab_in - med_lab[None, :], axis=1) * 100.0
    int_p90 = float(np.percentile(int_spread, 90.0))
    int_mean = float(np.mean(int_spread))

    # Check luminance/chromatic smoothness inside clean_mask
    grad = _compute_image_oklab_grad(patch)
    med_grad = float(np.median(grad[clean_mask]))
    smooth_score = float(np.clip(math.exp(-max(0.0, med_grad - 2.2) / 5.5), 0.15, 1.0))

    # Completely flat noise indistinguishable from background -> reject
    if de_ext_p95 < 1.35 and int_p90 < 1.1:
        return 0.0
    # Flat opaque solid with virtually zero internal shading AND high contrast -> low score
    if int_p90 < 0.75 and de_ext_mean > 14.0:
        return 0.08

    # Translucent contrast sensitivity curve (peaks right across CIELAB ΔE ~ 3..25 / OKLab ΔE ~ 1.1..18)
    if de_ext_mean < 1.1:
        contrast_score = float(np.clip((de_ext_p95 - 1.0) / 1.8, 0.0, 0.85))
    elif de_ext_mean <= 14.0:
        # Faint to moderate translucent regions.
        contrast_score = 1.0
    elif de_ext_mean <= 28.0:
        # More strongly colored translucent cells and membranes.
        contrast_score = float(1.0 - 0.55 * ((de_ext_mean - 14.0) / 14.0))
    else:
        contrast_score = float(max(0.15, 0.45 * math.exp(-(de_ext_mean - 28.0) / 18.0)))

    # 3. Radial/Fresnel/Cellular structural evidence
    dt_norm = geom.dist_map / max(geom.max_dt, 1.0)
    rim_band = clean_mask & (dt_norm <= 0.35)
    core_band = clean_mask & (dt_norm >= 0.55)
    rim_core_signal = 0.0
    if np.count_nonzero(rim_band) >= 8 and np.count_nonzero(core_band) >= 8:
        de_rim = float(np.mean(oklab_delta_e(patch[rim_band], bg_field[rim_band])))
        de_core = float(np.mean(oklab_delta_e(patch[core_band], bg_field[core_band])))
        # Fresnel hollow shell (rim more tinted than center) OR soft droplet/cell core (center differs from rim)
        rim_core_diff = abs(de_rim - de_core)
        rim_core_signal = float(np.clip(rim_core_diff / 3.2, 0.0, 1.0))

    # Detect subtle internal shading in translucent vesicles.
    shading_score = float(np.clip((int_p90 - 0.40) / 2.2, 0.0, 1.0))

    # Geometry affinity:
    # - Round/ellipsoidal vesicles & bubbles (high circularity/solidity)
    # - Organic cells (moderate solidity with distinct core/nucleus shading)
    # - Translucent liquid/ghost tubes (moderate aspect with smooth Fresnel wall gradient)
    round_prior = float(np.clip((geom.circularity - 0.35) / 0.45, 0.0, 1.0)) * float(
        np.clip((geom.solidity - 0.65) / 0.25, 0.0, 1.0)
    )
    organic_cell_prior = (
        float(np.clip(1.0 - abs(geom.solidity - 0.68) / 0.38, 0.0, 1.0))
        * float(np.clip(rim_core_signal * 1.1 + shading_score * 0.6, 0.0, 1.0))
    )
    vessel_prior = 0.75 if (has_submerged or (geom.aspect >= 1.35 and rim_core_signal > 0.35)) else 0.0
    geom_score = max(round_prior, 0.90 * organic_cell_prior, vessel_prior, 0.35)

    # Extra protection boost for ultra-faint round/ellipsoidal vesicles (CIELAB ΔE ~ 3..15 / okDE ~ 1.0..8.5)!
    faint_vesicle_boost = 0.0
    if 1.0 <= de_ext_mean <= 8.5 and de_ext_p95 >= 1.55 and geom.circularity >= 0.55 and geom.solidity >= 0.80 and int_p90 >= 0.55:
        faint_vesicle_boost = 0.24

    # Submerged-object transparency boost (e.g., beaker liquid enclosing bacteria, tumor envelope)
    submerged_boost = 0.14 if has_submerged and de_ext_mean <= 20.0 else 0.0

    # Penalize very dark opaque shadows/cores with hard contrast and little translucency
    luma_med = float(np.median(rgb_luma(patch[clean_mask])))
    bg_luma = float(rgb_luma(bg_mean))
    dark_opaque_penalty = 0.0
    if luma_med < 70.0 and bg_luma > 180.0 and de_ext_mean > 32.0:
        dark_opaque_penalty = 0.35

    raw = (
        0.34 * contrast_score
        + 0.24 * shading_score
        + 0.18 * smooth_score
        + 0.14 * geom_score
        + 0.10 * rim_core_signal
        + faint_vesicle_boost
        + submerged_boost
        - dark_opaque_penalty
    )
    # Slightly damp when exterior background itself is unreliable
    raw *= 0.82 + 0.18 * bg_conf
    if region.is_background_touching and area_frac > 0.04:
        raw *= 0.55
    return float(np.clip(raw, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Route A: Beer-Lambert / Fresnel Shell-Thickness Optical Model
# ---------------------------------------------------------------------------


def _beer_lambert_alpha_profile(
    rho: np.ndarray,
    tau_vol: float,
    tau_shell: float,
    delta: float,
    k_fresnel: float,
) -> np.ndarray:
    """Physical optical opacity profile for spherical/ellipsoidal or cylindrical translucent shells.

    rho in [0, 1]: normalized radius (sphere/ellipse) or |u| (cylinder cross-section).
    - Solid chord path length:  L_vol(rho)   = sqrt(1 - rho^2)
    - Hollow shell path length: L_shell(rho) = sqrt(1 - rho^2) - sqrt(max(0, (1 - delta)^2 - rho^2))
    - Grazing Schlick Fresnel:  F(rho)       = (1 - sqrt(1 - rho^2))^4
    """
    r_c = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0)
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - r_c * r_c))
    r_in = max(0.05, min(0.95, 1.0 - float(delta)))
    inner = np.sqrt(np.maximum(0.0, r_in * r_in - r_c * r_c))
    l_shell = np.maximum(0.0, cos_t - inner)
    # Normalize shell peak (at rho = r_in, peak = sqrt(1 - r_in^2)) so tau_shell is well-scaled
    shell_peak = max(math.sqrt(max(1e-4, 1.0 - r_in * r_in)), 0.15)
    l_shell_norm = l_shell / shell_peak
    trans = np.exp(-max(0.0, tau_vol) * cos_t - max(0.0, tau_shell) * l_shell_norm)
    fres = max(0.0, k_fresnel) * ((1.0 - cos_t) ** 4)
    return np.clip((1.0 - trans) + fres, 0.0, 0.94)


def _select_cylindrical_vs_radial(
    patch: np.ndarray,
    bg_field: np.ndarray,
    fit_mask: np.ndarray,
    geom: _RegionGeometry,
    bbox: tuple[int, int, int, int],
) -> bool:
    """Decide whether Beer-Lambert shell thickness acts in 1D transverse (cylinder/beaker) vs 2D radial."""
    x0, y0, x1, y1 = bbox
    bh, bw = patch.shape[:2]
    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    res = np.linalg.norm(patch.astype(np.float64) - bg_field, axis=-1)
    if np.count_nonzero(fit_mask) < 25:
        return False

    # Compare 1D transverse bin variance explained vs 2D radial bin variance explained
    dx = xs[fit_mask] - geom.cx
    dy = ys[fit_mask] - geom.cy
    u_axis = np.clip((dx * geom.ux + dy * geom.uy) / max(geom.rx, 1.0), -1.0, 1.0)
    v_axis = np.clip((dx * geom.vx + dy * geom.vy) / max(geom.ry, 1.0), -1.0, 1.0)
    rho = np.clip(np.hypot(u_axis, v_axis), 0.0, 1.0)
    rv = res[fit_mask]
    tot_var = float(np.var(rv)) + 1e-6

    def explained_var(coord: np.ndarray) -> float:
        bins = np.linspace(float(coord.min()), float(coord.max()) + 1e-5, 9)
        idx = np.clip(np.searchsorted(bins, coord, side="right") - 1, 0, 7)
        pred = np.zeros_like(rv)
        for b in range(8):
            m = idx == b
            if np.any(m):
                pred[m] = float(np.mean(rv[m]))
        return 1.0 - float(np.var(rv - pred)) / tot_var

    ev_rad = explained_var(rho)
    ev_v = explained_var(v_axis)
    ev_u = explained_var(u_axis)
    best_1d = max(ev_v, ev_u)

    # Beakers/cylinders have rectangular/parallel walls (lower circularity OR elongated aspect)
    # and stronger 1D transverse shading than 2D radial shading.
    is_boxy_or_elongated = (geom.aspect >= 1.45) or (geom.circularity < 0.80 and geom.solidity >= 0.82)
    return bool(is_boxy_or_elongated and best_1d > ev_rad + 0.06 and best_1d > 0.20)


def reconstruct_route_a_beer_lambert(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route A: Physics-driven Beer-Lambert / Fresnel shell-thickness optical reconstruction.

    Directly fits optical depth parameters (tau_vol, tau_shell, delta, k_fresnel) and
    tint color(s) against the observed residual I_obs - B(x, y), realizing the smooth
    optical profile as multi-stop stop-opacity SVG 1.1 radial or linear gradients.
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    bh, bw = patch.shape[:2]
    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    geom = _analyze_geometry(region)
    bg_field, bg_mean, plane_coefs, bg_conf = _estimate_exterior_background(orig_rgb, region, context)
    fit_mask, has_submerged = _detect_submerged_outliers(patch, bg_field, pure)
    pure_translucent = _want_pure_translucent_overlay(region, bg_mean, bg_field, context)

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    use_cylindrical = _select_cylindrical_vs_radial(patch, bg_field, fit_mask, geom, region.bbox)

    orig_f = patch.astype(np.float64)[fit_mask]
    bg_f = bg_field[fit_mask]
    res_f = orig_f - bg_f
    dx_f = xs[fit_mask] - geom.cx
    dy_f = ys[fit_mask] - geom.cy

    if use_cylindrical:
        # Choose transverse axis (the one with higher 1D shading variation)
        u_raw = (dx_f * geom.ux + dy_f * geom.uy) / max(geom.rx, 1.0)
        v_raw = (dx_f * geom.vx + dy_f * geom.vy) / max(geom.ry, 1.0)
        # Check which axis carries the Fresnel U-shaped wall profile
        def wall_contrast(coord: np.ndarray) -> float:
            edges = np.abs(coord) >= 0.55
            mid = np.abs(coord) <= 0.35
            if np.count_nonzero(edges) < 5 or np.count_nonzero(mid) < 5:
                return 0.0
            return float(np.mean(np.linalg.norm(res_f[edges], axis=1))) - float(
                np.mean(np.linalg.norm(res_f[mid], axis=1))
            )

        if abs(wall_contrast(u_raw)) > abs(wall_contrast(v_raw)) + 1.5 and geom.aspect < 1.8:
            ax_x, ax_y, half_span = geom.ux, geom.uy, geom.rx
            perp_x, perp_y, perp_span = geom.vx, geom.vy, geom.ry
        else:
            ax_x, ax_y, half_span = geom.vx, geom.vy, geom.ry
            perp_x, perp_y, perp_span = geom.ux, geom.uy, geom.rx

        # Project full bbox bounds along transverse axis for tight linearGradient endpoints
        mask_ys, mask_xs = np.nonzero(region.mask)
        proj_all = (mask_xs + x0 + 0.5 - geom.cx) * ax_x + (mask_ys + y0 + 0.5 - geom.cy) * ax_y
        p_min, p_max = float(proj_all.min()), float(proj_all.max())
        p_mid = 0.5 * (p_min + p_max)
        p_half = max(1.5, 0.5 * (p_max - p_min))

        coord_1d = np.clip(((dx_f * ax_x + dy_f * ax_y) - p_mid) / p_half, -1.0, 1.0)
        rho_f = np.abs(coord_1d)
    else:
        # Elliptical/spherical radial coordinate (with subtle focal shift for directional light)
        luma_res = rgb_luma(patch) - rgb_luma(bg_field)
        fx, fy = _optimize_focal_point(
            xs, ys, luma_res, fit_mask, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg
        )
        # Compare centered vs focal-shifted radial correlation
        rho_c = _eval_radial_param(xs, ys, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg, geom.cx, geom.cy)
        rho_f_map = _eval_radial_param(xs, ys, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg, fx, fy)
        # Pick focal shift only if directional illumination explains more variance than centered shell
        c_corr = abs(float(np.corrcoef(rho_c[fit_mask], luma_res[fit_mask])[0, 1])) if np.std(luma_res[fit_mask]) > 0.3 else 0.0
        f_corr = abs(float(np.corrcoef(rho_f_map[fit_mask], luma_res[fit_mask])[0, 1])) if np.std(luma_res[fit_mask]) > 0.3 else 0.0
        if not math.isfinite(c_corr):
            c_corr = 0.0
        if not math.isfinite(f_corr):
            f_corr = 0.0
        use_focal = f_corr > c_corr + 0.06
        if not use_focal:
            fx, fy = geom.cx, geom.cy
            rho_f = rho_c[fit_mask]
        else:
            rho_f = rho_f_map[fit_mask]

    # Fit physical Beer-Lambert / Fresnel optical parameters (tau_vol, tau_shell, delta, k_fresnel)
    # Deterministically subsample to <=1200 pixels during inner L-BFGS-B search for 10x+ speedup,
    # then solve final tint colors on all clean medium pixels.
    step_sub = max(1, int(rho_f.size // 1200))
    rho_sub = rho_f[::step_sub]
    orig_sub = orig_f[::step_sub]
    bg_sub = bg_f[::step_sub]

    def _solve_tint_and_loss(
        params: np.ndarray,
        r_vec: np.ndarray,
        o_vec: np.ndarray,
        b_vec: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        tau_v, tau_s, delta, k_f = params
        alpha = _beer_lambert_alpha_profile(r_vec, tau_v, tau_s, delta, k_f)
        target = o_vec - (1.0 - alpha[:, None]) * b_vec
        b0 = alpha * (1.0 - r_vec)
        b1 = alpha * r_vec
        Bmat = np.stack([b0, b1], axis=1)
        A = Bmat.T @ Bmat + np.array([[1e-2, 0.0], [0.0, 1e-2]]) * max(1.0, float(r_vec.size) * 0.02)
        reg_pair = 0.06 * max(1.0, float(np.sum(alpha * alpha)))
        A += reg_pair * np.array([[1.0, -1.0], [-1.0, 1.0]])
        rhs = Bmat.T @ target
        try:
            sol = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        sol = np.clip(sol, 0.0, 255.0)
        c_core, c_rim = sol[0], sol[1]
        tint = (1.0 - r_vec[:, None]) * c_core[None, :] + r_vec[:, None] * c_rim[None, :]
        pred = (1.0 - alpha[:, None]) * b_vec + alpha[:, None] * tint
        mse = float(np.mean((pred - o_vec) ** 2))
        pen = 8.0 * float(np.mean(np.maximum(0.0, alpha - 0.86) ** 2))
        return mse + pen, c_core, c_rim

    # Multi-start over 3 physical optical regimes: solid droplet, hollow shell, Fresnel hybrid
    starts = [
        np.array([0.45, 0.05, 0.22, 0.04]),  # filled translucent droplet
        np.array([0.08, 0.75, 0.18, 0.12]),  # hollow Beer-Lambert shell
        np.array([0.28, 0.45, 0.25, 0.08]),  # hybrid translucent cell/vessel
    ]
    bounds = [(0.0, 3.0), (0.0, 3.5), (0.06, 0.45), (0.0, 0.65)]
    best_loss = float("inf")
    best_params = starts[0]
    for x_init in starts:
        res_opt = minimize(
            lambda p: _solve_tint_and_loss(p, rho_sub, orig_sub, bg_sub)[0],
            x_init,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 24, "ftol": 1e-4},
        )
        if float(res_opt.fun) < best_loss:
            best_loss = float(res_opt.fun)
            best_params = np.asarray(res_opt.x, dtype=np.float64)

    _, c_core, c_rim = _solve_tint_and_loss(best_params, rho_f, orig_f, bg_f)
    tau_v, tau_s, delta, k_f = [float(v) for v in best_params]

    # Sample the smooth physical Beer-Lambert profile into SVG 1.1 gradient stops
    if use_cylindrical:
        # Symmetric 1D stops across u in [-1, 1] -> t = (u + 1) / 2 in [0, 1]
        # Place stops directly at key optical points: outer wall, shell inner peak (1-delta), mid, center
        r_pk = max(0.55, min(0.92, 1.0 - delta))
        u_knots = np.array([-1.0, -r_pk, -0.48, 0.0, 0.48, r_pk, 1.0], dtype=np.float64)
        t_knots = 0.5 * (u_knots + 1.0)
        # Allow mild left-right asymmetry (e.g. directional glass lighting) while anchored to Beer-Lambert alpha
        alpha_k = _beer_lambert_alpha_profile(np.abs(u_knots), tau_v, tau_s, delta, k_f)
        # Fit smooth color per knot while preserving the Beer-Lambert opacity shape
        t_obs = 0.5 * (coord_1d + 1.0)
        stops_obs = fit_stops_lsq(t_obs, orig_f, t_knots, ridge=0.02, smooth_reg=0.04)
        stops_bg = fit_stops_lsq(t_obs, bg_f, t_knots, ridge=0.03, smooth_reg=0.06)
        bl_stops: list[GradientStop] = []
        for idx_s, tk in enumerate(t_knots):
            ak = float(np.clip(alpha_k[idx_s], 0.03, 0.92))
            ik = np.array(stops_obs[idx_s].color, dtype=np.float64)
            bk = np.array(stops_bg[idx_s].color, dtype=np.float64)
            # Blend analytical Beer-Lambert tint with local asymmetry-preserving tint
            r_abs = abs(float(u_knots[idx_s]))
            tint_model = (1.0 - r_abs) * c_core + r_abs * c_rim
            tint_obs = np.clip(bk + (ik - bk) / max(ak, 0.12), 0.0, 255.0)
            col_k = 0.45 * tint_model + 0.55 * tint_obs
            bl_stops.append(GradientStop(round(float(tk), 4), _clamp_rgb(col_k), round(ak, 4)))

        lx1 = geom.cx + p_min * ax_x
        ly1 = geom.cy + p_min * ax_y
        lx2 = geom.cx + p_max * ax_x
        ly2 = geom.cy + p_max * ax_y
        translucent_paint: SvgPaint = LinearGradientSpec(
            id=f"T03_BL_{region.region_id}",
            x1=lx1, y1=ly1, x2=lx2, y2=ly2,
            stops=tuple(bl_stops),
        )
        # Optional perpendicular meniscus/depth overlay for liquid containers
        extra_overlays: list[SvgPrimitive] = []
    else:
        r_pk = max(0.55, min(0.92, 1.0 - delta))
        rho_knots = np.array([0.0, 0.25, 0.52, r_pk, min(0.96, r_pk + 0.08), 1.0], dtype=np.float64)
        rho_knots = np.unique(np.round(rho_knots, 4))
        alpha_k = _beer_lambert_alpha_profile(rho_knots, tau_v, tau_s, delta, k_f)
        # Slightly refine tint per radial stop so subtle chromatic shift (e.g. cyan->teal) is exact
        stops_obs = fit_stops_lsq(rho_f, orig_f, rho_knots, ridge=0.02, smooth_reg=0.04)
        stops_bg = fit_stops_lsq(rho_f, bg_f, rho_knots, ridge=0.03, smooth_reg=0.06)
        bl_stops = []
        for idx_s, rk in enumerate(rho_knots):
            ak = float(np.clip(alpha_k[idx_s], 0.02, 0.92))
            ik = np.array(stops_obs[idx_s].color, dtype=np.float64)
            bk = np.array(stops_bg[idx_s].color, dtype=np.float64)
            tint_model = (1.0 - float(rk)) * c_core + float(rk) * c_rim
            if ak >= 0.08:
                tint_obs = np.clip(bk + (ik - bk) / ak, 0.0, 255.0)
                col_k = 0.45 * tint_model + 0.55 * tint_obs
            else:
                col_k = tint_model
            # Ensure minimum physical alpha where residual demands it
            req_a = 0.0
            for ch in range(3):
                d = ik[ch] - bk[ch]
                if d > 1e-4:
                    req_a = max(req_a, d / max(255.0 - bk[ch], 1.0))
                elif d < -1e-4:
                    req_a = max(req_a, (-d) / max(bk[ch], 1.0))
            ak_final = float(np.clip(max(ak, req_a * 1.15), 0.0, 0.94))
            if ak_final > ak + 0.02:
                col_k = np.clip(bk + (ik - bk) / max(ak_final, 0.08), 0.0, 255.0)
            bl_stops.append(GradientStop(round(float(rk), 4), _clamp_rgb(col_k), round(ak_final, 4)))

        gt = make_ellipse_gradient_transform(geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg)
        translucent_paint = RadialGradientSpec(
            id=f"T03_BL_{region.region_id}",
            cx=geom.cx, cy=geom.cy, r=geom.rx, fx=fx, fy=fy,
            stops=tuple(bl_stops),
            gradient_transform=gt,
        ).clamped_focal(0.78)
        extra_overlays = []

    # Assemble candidate respecting planar-cutout vs pure-translucent-overlay mode
    if pure_translucent:
        base_fill: SvgPaint = translucent_paint
        overlays: list[SvgPrimitive] = list(extra_overlays)
    else:
        base_fill = _build_bg_continuation_paint(bg_field, bg_mean, plane_coefs, region.bbox, region.region_id)
        overlays = [_make_full_bbox_overlay(translucent_paint, region.bbox, role="beer_lambert_shell")] + extra_overlays

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.TRANSLUCENT_CELL_VESICLE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_fill,
        overlays=overlays,
        replaces_region_ids=list(region.source_region_ids or [region.region_id]),
    )

    # Check if an off-center specular highlight overlay measurably improves accuracy
    eval_bg = (
        context.extra["underlying_bg_rgb"][y0:y1, x0:x1]
        if (context is not None and context.extra.get("underlying_bg_rgb") is not None)
        else bg_field
    )
    pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
    spec_ov = _fit_specular_overlay(patch, pred, fit_mask, region.bbox, region.region_id, suffix="BLSPEC")
    if spec_ov is not None:
        cand.overlays.append(spec_ov)
        pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)

    mae = float(np.mean(np.abs(patch[fit_mask].astype(np.float64) - pred[fit_mask])))
    ok_de = float(np.mean(oklab_delta_e(patch[fit_mask], pred[fit_mask])))
    coh = _shading_coherence(patch, pred, fit_mask)
    ret = _translucency_retention(patch, pred, bg_field, fit_mask)
    mean_alpha = float(np.mean([s.opacity for s in translucent_paint.stops]))

    cand.predicted_mae = mae
    cand.predicted_oklab_de = ok_de
    cand.complexity_cost = float(cand.paint_count()) + 0.2 * len(cand.overlays)
    cand.confidence = float(np.clip(0.55 * ret + 0.25 * max(0.0, coh) + 0.20 * math.exp(-ok_de / 6.0), 0.1, 0.99))
    cand.diagnostics = {
        "route": "beer_lambert",
        "geometry_mode": "cylindrical" if use_cylindrical else "spherical_ellipsoidal",
        "tau_vol": round(tau_v, 4),
        "tau_shell": round(tau_s, 4),
        "shell_delta": round(delta, 4),
        "k_fresnel": round(k_f, 4),
        "mean_alpha": round(mean_alpha, 4),
        "pure_translucent": pure_translucent,
        "has_submerged_objects": has_submerged,
        "shading_coherence": round(coh, 4),
        "translucency_retention": round(ret, 4),
        "ext_bg_rgb": [round(float(v), 1) for v in bg_mean],
        "pure_translucent_fill": translucent_paint,
    }
    return cand


# ---------------------------------------------------------------------------
# Route B: Background-Subtracted Alpha-Matte Recovery
# ---------------------------------------------------------------------------


def reconstruct_route_b_alpha_matte(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
    allow_secondary_layer: bool = True,
) -> MaterialCandidate:
    """Route B: Background-subtracted inverse alpha-matte recovery.

    Estimates underlying smooth B(x,y) from exterior boundary interpolation, then
    solves smooth (C_fg(t), alpha(t)) fields directly from I(x,y) - B(x,y), testing
    focal radial, directional linear, and orthogonal dual-linear (e.g. liquid meniscus)
    parameterizations to emit pure SVG stop-opacity overlays that keep submerged
    objects crisply visible.
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    bh, bw = patch.shape[:2]
    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    geom = _analyze_geometry(region)
    bg_field, bg_mean, plane_coefs, _ = _estimate_exterior_background(orig_rgb, region, context)
    fit_mask, has_submerged = _detect_submerged_outliers(patch, bg_field, pure)
    pure_translucent = _want_pure_translucent_overlay(region, bg_mean, bg_field, context)

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    eval_bg = (
        context.extra["underlying_bg_rgb"][y0:y1, x0:x1]
        if (context is not None and context.extra.get("underlying_bg_rgb") is not None)
        else bg_field
    )

    orig_f = patch.astype(np.float64)[fit_mask]
    bg_f = bg_field[fit_mask]
    res_luma = rgb_luma(patch) - rgb_luma(bg_field)

    # Candidate B1: Focal elliptical radial alpha-matte
    fx, fy = _optimize_focal_point(
        xs, ys, res_luma, fit_mask, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg
    )
    t_rad_f = _eval_radial_param(xs, ys, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg, fx, fy)[fit_mask]
    knots_r = adaptive_knot_offsets(t_rad_f, orig_f, n_stops=6)
    stops_r = _solve_alpha_color_stops(t_rad_f, orig_f, bg_f, knots_r, alpha_ceil=0.88, rim_fade=True)
    gt = make_ellipse_gradient_transform(geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg)
    paint_rad = RadialGradientSpec(
        id=f"T03_AM_R_{region.region_id}",
        cx=geom.cx, cy=geom.cy, r=geom.rx, fx=fx, fy=fy,
        stops=stops_r,
        gradient_transform=gt,
    ).clamped_focal(0.78)

    # Candidate B2: Centered radial alpha-matte (ideal for symmetric hollow shells/envelopes)
    t_rad_c = _eval_radial_param(xs, ys, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg, geom.cx, geom.cy)[fit_mask]
    knots_rc = np.array([0.0, 0.25, 0.55, 0.78, 0.91, 1.0], dtype=np.float64)
    stops_rc = _solve_alpha_color_stops(t_rad_c, orig_f, bg_f, knots_rc, alpha_ceil=0.88, rim_fade=True)
    paint_rad_c = RadialGradientSpec(
        id=f"T03_AM_RC_{region.region_id}",
        cx=geom.cx, cy=geom.cy, r=geom.rx, fx=geom.cx, fy=geom.cy,
        stops=stops_rc,
        gradient_transform=gt,
    ).clamped_focal(0.78)

    # Candidate B3: Optimal linear axis alpha-matte (principal axes + residual gradient direction)
    # Compute dominant spatial gradient direction of (orig - bg)
    gx_r = cv2.Sobel(res_luma, cv2.CV_64F, 1, 0, ksize=5)
    gy_r = cv2.Sobel(res_luma, cv2.CV_64F, 0, 1, ksize=5)
    dom_x = float(np.mean(gx_r[fit_mask]))
    dom_y = float(np.mean(gy_r[fit_mask]))
    dn = math.hypot(dom_x, dom_y)
    cand_axes = [(geom.ux, geom.uy), (geom.vx, geom.vy)]
    if dn > 1e-3:
        cand_axes.append((dom_x / dn, dom_y / dn))

    mask_ys, mask_xs = np.nonzero(region.mask)
    mx_all = mask_xs.astype(np.float64) + x0 + 0.5 - geom.cx
    my_all = mask_ys.astype(np.float64) + y0 + 0.5 - geom.cy
    dx_f = xs[fit_mask] - geom.cx
    dy_f = ys[fit_mask] - geom.cy

    paint_cands: list[tuple[str, SvgPaint]] = [
        ("radial_focal", paint_rad),
        ("radial_centered", paint_rad_c),
    ]
    for ai, (ax, ay) in enumerate(cand_axes):
        proj_all = mx_all * ax + my_all * ay
        p0, p1 = float(proj_all.min()), float(proj_all.max())
        span = max(2.0, p1 - p0)
        t_lin = np.clip(((dx_f * ax + dy_f * ay) - p0) / span, 0.0, 1.0)
        knots_l = adaptive_knot_offsets(t_lin, orig_f, n_stops=6)
        stops_l = _solve_alpha_color_stops(t_lin, orig_f, bg_f, knots_l, alpha_ceil=0.88, rim_fade=False)
        pl = LinearGradientSpec(
            id=f"T03_AM_L{ai}_{region.region_id}",
            x1=geom.cx + p0 * ax, y1=geom.cy + p0 * ay,
            x2=geom.cx + p1 * ax, y2=geom.cy + p1 * ay,
            stops=stops_l,
        )
        paint_cands.append((f"linear_{ai}", pl))

    bg_cont = (
        None
        if pure_translucent
        else _build_bg_continuation_paint(bg_field, bg_mean, plane_coefs, region.bbox, region.region_id)
    )

    best_score = float("inf")
    best_cand: MaterialCandidate | None = None
    best_mode = "radial_focal"
    best_paint: SvgPaint = paint_rad
    best_pred: np.ndarray | None = None

    for mode_name, paint in paint_cands:
        if pure_translucent:
            cand_i = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.TRANSLUCENT_CELL_VESICLE,
                min_version=EngineVersion.M2,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=paint,
                overlays=[],
                replaces_region_ids=list(region.source_region_ids or [region.region_id]),
            )
        else:
            cand_i = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.TRANSLUCENT_CELL_VESICLE,
                min_version=EngineVersion.M2,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=bg_cont,
                overlays=[_make_full_bbox_overlay(paint, region.bbox, role="alpha_matte")],
                replaces_region_ids=list(region.source_region_ids or [region.region_id]),
            )
        pred_i = render_candidate_fast(cand_i, region.bbox, region.mask, bg_rgb=eval_bg)
        de_i = float(np.mean(oklab_delta_e(patch[fit_mask], pred_i[fit_mask])))
        coh_i = _shading_coherence(patch, pred_i, fit_mask)
        ret_i = _translucency_retention(patch, pred_i, bg_field, fit_mask)
        # Prefer radial on compact round vesicles (circularity >= 0.65) so spherical
        # vesicles preserve true 3D radial symmetry & soft rim feathering over flat linear ramps
        radial_bonus = -0.35 if (mode_name.startswith("radial") and geom.circularity >= 0.65) else 0.0
        obj = de_i - 0.55 * max(0.0, coh_i) - 0.60 * ret_i + radial_bonus
        if obj < best_score:
            best_score = obj
            best_cand = cand_i
            best_mode = mode_name
            best_paint = paint
            best_pred = pred_i

    assert best_cand is not None and best_pred is not None

    # Optional second orthogonal / specular alpha-matte layer for 2D translucent fields
    # (e.g., beaker liquid with horizontal Fresnel walls + vertical meniscus, or off-center highlight!)
    if allow_secondary_layer:
        if best_mode.startswith("linear_") and isinstance(best_paint, LinearGradientSpec):
            # Fit orthogonal linear residual matte (e.g. vertical meniscus/depth over horizontal beaker walls)
            dx_l = best_paint.x2 - best_paint.x1
            dy_l = best_paint.y2 - best_paint.y1
            ln = max(math.hypot(dx_l, dy_l), 1e-6)
            px_a, py_a = -dy_l / ln, dx_l / ln
            proj_p = mx_all * px_a + my_all * py_a
            q0, q1 = float(proj_p.min()), float(proj_p.max())
            qspan = max(2.0, q1 - q0)
            t_orth = np.clip(((dx_f * px_a + dy_f * py_a) - q0) / qspan, 0.0, 1.0)
            res_orth_de = float(np.mean(oklab_delta_e(patch[fit_mask], best_pred[fit_mask])))
            if res_orth_de > 1.4:
                stops_o = _solve_alpha_color_stops(
                    t_orth, orig_f, best_pred[fit_mask], np.array([0.0, 0.33, 0.67, 1.0]),
                    alpha_ceil=0.65, rim_fade=False,
                )
                orth_paint = LinearGradientSpec(
                    id=f"T03_AM_ORTH_{region.region_id}",
                    x1=geom.cx + q0 * px_a, y1=geom.cy + q0 * py_a,
                    x2=geom.cx + q1 * px_a, y2=geom.cy + q1 * py_a,
                    stops=stops_o,
                )
                ov_orth = _make_full_bbox_overlay(orth_paint, region.bbox, role="alpha_matte_ortho")
                best_cand.overlays.append(ov_orth)
                pred_2 = render_candidate_fast(best_cand, region.bbox, region.mask, bg_rgb=eval_bg)
                de_2 = float(np.mean(oklab_delta_e(patch[fit_mask], pred_2[fit_mask])))
                if de_2 < res_orth_de - 0.25:
                    best_pred = pred_2
                else:
                    best_cand.overlays.pop()

        spec_ov = _fit_specular_overlay(patch, best_pred, fit_mask, region.bbox, region.region_id, suffix="AMSPEC")
        if spec_ov is not None:
            best_cand.overlays.append(spec_ov)
            best_pred = render_candidate_fast(best_cand, region.bbox, region.mask, bg_rgb=eval_bg)

    mae = float(np.mean(np.abs(patch[fit_mask].astype(np.float64) - best_pred[fit_mask])))
    ok_de = float(np.mean(oklab_delta_e(patch[fit_mask], best_pred[fit_mask])))
    coh = _shading_coherence(patch, best_pred, fit_mask)
    ret = _translucency_retention(patch, best_pred, bg_field, fit_mask)
    mean_alpha = float(np.mean([s.opacity for s in best_paint.stops]))

    best_cand.predicted_mae = mae
    best_cand.predicted_oklab_de = ok_de
    best_cand.complexity_cost = float(best_cand.paint_count()) + 0.2 * len(best_cand.overlays)
    best_cand.confidence = float(np.clip(0.50 * ret + 0.25 * max(0.0, coh) + 0.25 * math.exp(-ok_de / 6.0), 0.1, 0.99))
    best_cand.diagnostics = {
        "route": "alpha_matte",
        "matte_mode": best_mode,
        "mean_alpha": round(mean_alpha, 4),
        "pure_translucent": pure_translucent,
        "has_submerged_objects": has_submerged,
        "shading_coherence": round(coh, 4),
        "translucency_retention": round(ret, 4),
        "ext_bg_rgb": [round(float(v), 1) for v in bg_mean],
        "pure_translucent_fill": best_paint,
    }
    return best_cand


# ---------------------------------------------------------------------------
# Route C: Multi-Layer Cellular Anatomy Synthesizer
# ---------------------------------------------------------------------------


def _detect_nucleus_core(
    patch: np.ndarray,
    cyto_pred: np.ndarray,
    mask: np.ndarray,
    dist_map: np.ndarray,
    max_dt: float,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray | None, dict[str, float] | None]:
    """Detect coherent internal nucleus / organelle core from residual inside cell interior."""
    x0, y0, _, _ = bbox
    interior = mask & (dist_map >= max(2.0, 0.24 * max_dt))
    if np.count_nonzero(interior) < 20:
        return None, None

    de_res = oklab_delta_e(patch, cyto_pred)
    de_sm = cv2.GaussianBlur(de_res, (0, 0), 1.5)
    vals = de_sm[interior]
    p95 = float(np.percentile(vals, 95.0))
    p50 = float(np.median(vals))
    if p95 < 4.0 or (p95 - p50) < 2.2:
        return None, None

    thr = max(3.2, p50 + 0.45 * (p95 - p50))
    cand_bin = interior & (de_sm >= thr)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(cand_bin.astype(np.uint8))
    if n_lbl <= 1:
        return None, None

    # Score components by area * mean residual * centrality (distance transform)
    best_lbl = -1
    best_val = 0.0
    tot_area = float(np.count_nonzero(mask))
    for i in range(1, n_lbl):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 14 or a > int(0.55 * tot_area):
            continue
        comp = lbl == i
        score = float(a) * float(np.mean(de_sm[comp])) * (0.4 + 0.6 * float(np.mean(dist_map[comp])) / max(max_dt, 1.0))
        if score > best_val:
            best_val = score
            best_lbl = i

    if best_lbl < 0:
        return None, None

    blob = lbl == best_lbl
    ys, xs = np.nonzero(blob)
    w = np.maximum(0.5, de_sm[blob] - p50)
    gx = xs.astype(np.float64) + x0 + 0.5
    gy = ys.astype(np.float64) + y0 + 0.5
    ncx = float(np.sum(gx * w) / np.sum(w))
    ncy = float(np.sum(gy * w) / np.sum(w))
    dx = gx - ncx
    dy = gy - ncy
    cov = np.array(
        [
            [float(np.sum(w * dx * dx) / np.sum(w)), float(np.sum(w * dx * dy) / np.sum(w))],
            [float(np.sum(w * dx * dy) / np.sum(w)), float(np.sum(w * dy * dy) / np.sum(w))],
        ],
        dtype=np.float64,
    )
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 2.0)
    evecs = evecs[:, order]
    nang = math.degrees(math.atan2(float(evecs[1, 0]), float(evecs[0, 0])))
    # Soft feathering radius slightly wider than raw thresholded core so halo blends seamlessly
    nrx = max(3.5, 2.35 * math.sqrt(float(evals[0])))
    nry = max(3.0, 2.35 * math.sqrt(float(evals[1])))
    return blob, {"cx": ncx, "cy": ncy, "rx": nrx, "ry": nry, "angle": nang, "peak_de": p95}


def reconstruct_route_c_cellular_anatomy(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route C: Multi-layer cellular anatomy synthesizer.

    Synthesizes:
      1. Smooth translucent cytoplasm volume anchored at anatomical soma center
      2. Soft outer membrane rim glow (concentric stop-opacity radial ring for convex
         vesicles/envelopes, OR clipped multi-width feathered inner strokes for
         irregular organic star/spindle cells — 100% pure SVG 1.1, zero blur!)
      3. Soft off-center nucleus / inner organelle radial halo + glossy specular gleam
         with smooth bell-curve stop-opacity falloff (zero hard posterized rings!).
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    bh, bw = patch.shape[:2]
    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    geom = _analyze_geometry(region)
    bg_field, bg_mean, plane_coefs, _ = _estimate_exterior_background(orig_rgb, region, context)
    pure_translucent = _want_pure_translucent_overlay(region, bg_mean, bg_field, context)

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    eval_bg = (
        context.extra["underlying_bg_rgb"][y0:y1, x0:x1]
        if (context is not None and context.extra.get("underlying_bg_rgb") is not None)
        else bg_field
    )

    # Layer 1: Smooth translucent cytoplasm centered on anatomical soma (distance-transform peak
    # for irregular star/spindle cells; geometric centroid for convex vesicles)
    use_soma = geom.solidity < 0.85
    cx0 = geom.soma_x if use_soma else geom.cx
    cy0 = geom.soma_y if use_soma else geom.cy

    # Fit cytoplasm radius from soma to outer perimeter
    mask_ys, mask_xs = np.nonzero(region.mask)
    mx = mask_xs.astype(np.float64) + x0 + 0.5 - cx0
    my = mask_ys.astype(np.float64) + y0 + 0.5 - cy0
    ang_rad = math.radians(geom.angle_deg)
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    pu = mx * ca + my * sa
    pv = -mx * sa + my * ca
    cyto_rx = max(2.5, float(np.percentile(np.abs(pu), 96.0)))
    cyto_ry = max(2.5, float(np.percentile(np.abs(pv), 96.0)))

    # Exclude deep core initially if it differs sharply from mid-cytoplasm so nucleus doesn't poison cytoplasm!
    dt_norm = geom.dist_map / max(geom.max_dt, 1.0)
    mid_ring = pure & (dt_norm >= 0.15) & (dt_norm <= 0.65)
    cyto_fit_mask = pure.copy()
    if np.count_nonzero(mid_ring) >= 24:
        mid_med_lab = np.median(rgb_to_oklab(patch[mid_ring]), axis=0)
        de_mid = np.linalg.norm(rgb_to_oklab(patch) - mid_med_lab[None, None, :], axis=-1) * 100.0
        deep_outlier = pure & (dt_norm > 0.50) & (de_mid > 7.5)
        if np.count_nonzero(pure & (~deep_outlier)) >= max(24, int(0.45 * np.count_nonzero(pure))):
            cyto_fit_mask = pure & (~deep_outlier)

    fx, fy = _optimize_focal_point(
        xs, ys, rgb_luma(patch), cyto_fit_mask, cx0, cy0, cyto_rx, cyto_ry, geom.angle_deg
    )
    t_cyto = _eval_radial_param(xs, ys, cx0, cy0, cyto_rx, cyto_ry, geom.angle_deg, fx, fy)
    cyto_knots = np.array([0.0, 0.28, 0.58, 0.84, 1.0], dtype=np.float64)

    if pure_translucent:
        cyto_stops = _solve_alpha_color_stops(
            t_cyto[cyto_fit_mask],
            patch.astype(np.float64)[cyto_fit_mask],
            bg_field[cyto_fit_mask],
            cyto_knots,
            alpha_ceil=0.90,
            rim_fade=(geom.solidity >= 0.82),
        )
    else:
        # When opaque backing is needed, keep cytoplasm smooth and translucent over bg_continuation
        cyto_stops = _solve_alpha_color_stops(
            t_cyto[cyto_fit_mask],
            patch.astype(np.float64)[cyto_fit_mask],
            bg_field[cyto_fit_mask],
            cyto_knots,
            alpha_ceil=0.94,
            rim_fade=False,
        )

    gt_cyto = make_ellipse_gradient_transform(cx0, cy0, cyto_rx, cyto_ry, geom.angle_deg)
    cyto_paint = RadialGradientSpec(
        id=f"T03_CYTO_{region.region_id}",
        cx=cx0, cy=cy0, r=cyto_rx, fx=fx, fy=fy,
        stops=cyto_stops,
        gradient_transform=gt_cyto,
    ).clamped_focal(0.78)

    overlays: list[SvgPrimitive] = []
    if pure_translucent:
        base_fill: SvgPaint = cyto_paint
    else:
        base_fill = _build_bg_continuation_paint(bg_field, bg_mean, plane_coefs, region.bbox, region.region_id)
        overlays.append(_make_full_bbox_overlay(cyto_paint, region.bbox, role="cytoplasm_volume"))

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.TRANSLUCENT_CELL_VESICLE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_fill,
        overlays=overlays,
        replaces_region_ids=list(region.source_region_ids or [region.region_id]),
    )
    pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)

    # Layer 2: Soft outer membrane Fresnel rim glow (pure SVG 1.1, zero blur!)
    rim_w = max(2.0, min(8.0, 0.20 * geom.max_dt))
    rim_mask = pure & (geom.dist_map <= rim_w)
    has_rim_layer = False
    if np.count_nonzero(rim_mask) >= 16:
        rim_res_de = float(np.mean(oklab_delta_e(patch[rim_mask], pred[rim_mask])))
        if rim_res_de >= 1.6:
            rim_orig = patch[rim_mask].astype(np.float64)
            rim_pred = pred[rim_mask].astype(np.float64)
            rim_delta = rim_orig - rim_pred
            # Check rim residual coherence (mostly same direction around perimeter)
            mean_delta = np.mean(rim_delta, axis=0)
            if float(np.linalg.norm(mean_delta)) >= 4.0:
                if geom.solidity >= 0.85:
                    # Convex vesicle/envelope: smooth concentric radial stop-opacity Fresnel rim
                    peak_a = float(np.clip(np.linalg.norm(mean_delta) / 48.0, 0.14, 0.72))
                    rim_col = _clamp_rgb(np.clip(np.mean(rim_pred, axis=0) + mean_delta / peak_a, 0.0, 255.0))
                    rim_grad = RadialGradientSpec(
                        id=f"T03_RIM_{region.region_id}",
                        cx=geom.cx, cy=geom.cy, r=geom.rx, fx=geom.cx, fy=geom.cy,
                        stops=(
                            GradientStop(0.0, rim_col, 0.0),
                            GradientStop(0.62, rim_col, 0.0),
                            GradientStop(0.86, rim_col, round(peak_a * 0.68, 4)),
                            GradientStop(0.96, rim_col, round(peak_a, 4)),
                            GradientStop(1.0, rim_col, round(peak_a * 0.45, 4)),
                        ),
                        gradient_transform=make_ellipse_gradient_transform(
                            geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg
                        ),
                    ).clamped_focal(0.78)
                    cand.overlays.append(_make_full_bbox_overlay(rim_grad, region.bbox, role="membrane_rim_glow"))
                else:
                    # Irregular organic cell (star macrophage / spindle fibroblast):
                    # Clipped multi-width feathered inner strokes hugging every pseudopod cleanly!
                    peak_a = float(np.clip(np.linalg.norm(mean_delta) / 55.0, 0.12, 0.55))
                    rim_col = _clamp_rgb(np.clip(np.mean(rim_pred, axis=0) + mean_delta / max(peak_a, 0.18), 0.0, 255.0))
                    # 2 nested feathered strokes (strictly clipped inside region.path_d!)
                    stroke_layers = [
                        (rim_w * 1.9, peak_a * 0.35),
                        (rim_w * 0.95, peak_a * 0.55),
                    ]
                    for sw, sop in stroke_layers:
                        cand.overlays.append(
                            SvgPrimitive(
                                tag="path",
                                attrs={"d": region.path_d},
                                fill=None,
                                stroke=SolidPaint(color=rim_col, opacity=round(sop, 4)),
                                stroke_width=round(sw, 2),
                                role="membrane_rim_glow",
                            )
                        )
                pred_rim = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
                de_before_rim = float(np.mean(oklab_delta_e(patch[pure], pred[pure])))
                de_after_rim = float(np.mean(oklab_delta_e(patch[pure], pred_rim[pure])))
                if de_after_rim < de_before_rim - 0.12:
                    pred = pred_rim
                    has_rim_layer = True
                else:
                    # Roll back rim primitives if they didn't improve perceptual accuracy
                    cand.overlays = [ov for ov in cand.overlays if ov.role != "membrane_rim_glow"]

    # Layer 3: Soft off-center nucleus / inner organelle radial halo (zero hard posterized rings!)
    nuc_blob, nuc_info = _detect_nucleus_core(patch, pred, pure, geom.dist_map, geom.max_dt, region.bbox)
    has_nucleus = False
    if nuc_blob is not None and nuc_info is not None:
        ncx, ncy = nuc_info["cx"], nuc_info["cy"]
        nrx, nry, nang = nuc_info["rx"], nuc_info["ry"], nuc_info["angle"]
        # Fit off-center focal point inside nucleus for natural 3D glow
        n_mask_eval = pure & (
            _eval_radial_param(xs, ys, ncx, ncy, nrx, nry, nang, ncx, ncy) <= 0.98
        )
        if np.count_nonzero(n_mask_eval) >= 16:
            nfx, nfy = _optimize_focal_point(
                xs, ys, rgb_luma(patch), n_mask_eval, ncx, ncy, nrx, nry, nang
            )
            t_nuc = _eval_radial_param(xs, ys, ncx, ncy, nrx, nry, nang, nfx, nfy)
            nuc_knots = np.array([0.0, 0.28, 0.55, 0.76, 0.90, 1.0], dtype=np.float64)
            nuc_stops_raw = _solve_alpha_color_stops(
                t_nuc[n_mask_eval],
                patch.astype(np.float64)[n_mask_eval],
                pred[n_mask_eval],
                nuc_knots,
                alpha_ceil=0.95,
                rim_fade=True,
            )
            # Enforce smooth outer feathering to stop-opacity=0 at offset=1.0 (zero hard ring!)
            # while allowing the inner core [0..0.76] full chromatic richness.
            nuc_stops_list = list(nuc_stops_raw)
            last_s = nuc_stops_list[-1]
            nuc_stops_list[-1] = GradientStop(1.0, last_s.color, 0.0)
            if len(nuc_stops_list) >= 3:
                pen = nuc_stops_list[-2]
                nuc_stops_list[-2] = GradientStop(pen.offset, pen.color, round(min(pen.opacity, 0.42), 4))

            nuc_grad = RadialGradientSpec(
                id=f"T03_NUC_{region.region_id}",
                cx=ncx, cy=ncy, r=nrx, fx=nfx, fy=nfy,
                stops=tuple(nuc_stops_list),
                gradient_transform=make_ellipse_gradient_transform(ncx, ncy, nrx, nry, nang),
            ).clamped_focal(0.78)
            nuc_ov = _make_full_bbox_overlay(nuc_grad, region.bbox, role="nucleus_halo")
            cand.overlays.append(nuc_ov)
            pred_nuc = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
            de_before_n = float(np.mean(oklab_delta_e(patch[pure], pred[pure])))
            de_after_n = float(np.mean(oklab_delta_e(patch[pure], pred_nuc[pure])))
            if de_after_n < de_before_n - 0.15:
                pred = pred_nuc
                has_nucleus = True
                # Add optional directional 3D shading overlay across cell cytoplasm if strong residual remains
                cyto_only = pure & (~n_mask_eval)
                if np.count_nonzero(cyto_only) >= 40:
                    cyto_res_de = float(np.mean(oklab_delta_e(patch[cyto_only], pred[cyto_only])))
                    if cyto_res_de > 2.2:
                        res_l = rgb_luma(patch) - rgb_luma(pred)
                        gx_c = float(np.mean(cv2.Sobel(res_l, cv2.CV_64F, 1, 0, ksize=5)[cyto_only]))
                        gy_c = float(np.mean(cv2.Sobel(res_l, cv2.CV_64F, 0, 1, ksize=5)[cyto_only]))
                        gn_c = math.hypot(gx_c, gy_c)
                        if gn_c > 1e-3:
                            ax_c, ay_c = gx_c / gn_c, gy_c / gn_c
                            p_all_c = (mask_xs + x0 + 0.5 - geom.cx) * ax_c + (mask_ys + y0 + 0.5 - geom.cy) * ay_c
                            c0_p, c1_p = float(p_all_c.min()), float(p_all_c.max())
                            t_dir = np.clip(
                                (((xs[cyto_only] - geom.cx) * ax_c + (ys[cyto_only] - geom.cy) * ay_c) - c0_p)
                                / max(2.0, c1_p - c0_p),
                                0.0,
                                1.0,
                            )
                            dir_stops = _solve_alpha_color_stops(
                                t_dir, patch.astype(np.float64)[cyto_only], pred[cyto_only],
                                np.array([0.0, 0.35, 0.70, 1.0]), alpha_ceil=0.55, rim_fade=False,
                            )
                            dir_grad = LinearGradientSpec(
                                id=f"T03_CDIR_{region.region_id}",
                                x1=geom.cx + c0_p * ax_c, y1=geom.cy + c0_p * ay_c,
                                x2=geom.cx + c1_p * ax_c, y2=geom.cy + c1_p * ay_c,
                                stops=dir_stops,
                            )
                            # Insert BEFORE nucleus overlay so nucleus stays crisp on top!
                            cand.overlays.insert(-1, _make_full_bbox_overlay(dir_grad, region.bbox, role="cytoplasm_3d_shade"))
                            pred_dir = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
                            if float(np.mean(oklab_delta_e(patch[pure], pred_dir[pure]))) < de_after_n - 0.18:
                                pred = pred_dir
                            else:
                                cand.overlays.pop(-2)
            else:
                cand.overlays.pop()

    # Layer 4: Subtle specular highlight gleam (prioritize nucleus gleam if nucleus present, then global)
    if has_nucleus and nuc_blob is not None:
        nuc_spec = _fit_specular_overlay(
            patch, pred, nuc_blob, region.bbox, region.region_id, suffix="NUCSPEC", min_gain_de=0.25
        )
        if nuc_spec is not None:
            cand.overlays.append(nuc_spec)
            pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
    spec_ov = _fit_specular_overlay(patch, pred, pure, region.bbox, region.region_id, suffix="CELLSPEC")
    if spec_ov is not None:
        cand.overlays.append(spec_ov)
        pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)

    mae = float(np.mean(np.abs(patch[pure].astype(np.float64) - pred[pure])))
    ok_de = float(np.mean(oklab_delta_e(patch[pure], pred[pure])))
    coh = _shading_coherence(patch, pred, pure)
    ret = _translucency_retention(patch, pred, bg_field, pure)
    mean_alpha = float(np.mean([s.opacity for s in cyto_paint.stops]))

    cand.predicted_mae = mae
    cand.predicted_oklab_de = ok_de
    # Count distinct gradients + lightweight stroke cost so anatomical rim/nucleus layers aren't over-penalized
    cand.complexity_cost = float(cand.paint_count()) + 0.12 * len(cand.overlays)
    cand.confidence = float(np.clip(0.45 * ret + 0.30 * max(0.0, coh) + 0.25 * math.exp(-ok_de / 6.0), 0.1, 0.99))
    cand.diagnostics = {
        "route": "cellular_anatomy",
        "used_soma_center": use_soma,
        "has_rim_glow": has_rim_layer,
        "has_nucleus_halo": has_nucleus,
        "nucleus_info": nuc_info if has_nucleus else None,
        "mean_alpha": round(mean_alpha, 4),
        "pure_translucent": pure_translucent,
        "shading_coherence": round(coh, 4),
        "translucency_retention": round(ret, 4),
        "ext_bg_rgb": [round(float(v), 1) for v in bg_mean],
        "pure_translucent_fill": cyto_paint,
    }
    return cand


# ---------------------------------------------------------------------------
# Public API 2: Versioned Reconstruction Entrypoint (M1 .. M5)
# ---------------------------------------------------------------------------


def _reconstruct_m1_protected(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """M1 (Standard): Fast, clean, Illustrator-safe protected OKLab radial/linear gradient."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    geom = _analyze_geometry(region)
    bg_field, bg_mean, _, _ = _estimate_exterior_background(orig_rgb, region, context)
    fit_mask, _ = _detect_submerged_outliers(patch, bg_field, pure)

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    orig_f = patch.astype(np.float64)[fit_mask]

    # Compare protected focal radial vs principal-axis linear gradient (1 single gradient, 0 overlays)
    fx, fy = _optimize_focal_point(
        xs, ys, rgb_luma(patch), fit_mask, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg
    )
    t_rad = _eval_radial_param(xs, ys, geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg, fx, fy)[fit_mask]
    knots_r = adaptive_knot_offsets(t_rad, orig_f, n_stops=5)
    stops_r = simplify_stops(fit_stops_lsq(t_rad, orig_f, knots_r, ridge=0.015, smooth_reg=0.03), max_de_err=0.65, min_stops=3)
    p_rad = RadialGradientSpec(
        id=f"T03_M1R_{region.region_id}",
        cx=geom.cx, cy=geom.cy, r=geom.rx, fx=fx, fy=fy,
        stops=stops_r,
        gradient_transform=make_ellipse_gradient_transform(geom.cx, geom.cy, geom.rx, geom.ry, geom.angle_deg),
    ).clamped_focal(0.78)

    # Linear along dominant luminance gradient direction
    lum_sm = cv2.GaussianBlur(rgb_luma(patch), (0, 0), 1.5)
    gx_l = float(np.mean(cv2.Sobel(lum_sm, cv2.CV_64F, 1, 0, ksize=3)[fit_mask]))
    gy_l = float(np.mean(cv2.Sobel(lum_sm, cv2.CV_64F, 0, 1, ksize=3)[fit_mask]))
    gn = math.hypot(gx_l, gy_l)
    ax, ay = (gx_l / gn, gy_l / gn) if gn > 1e-3 else (geom.vx, geom.vy)
    mask_ys, mask_xs = np.nonzero(region.mask)
    proj_all = (mask_xs + x0 + 0.5 - geom.cx) * ax + (mask_ys + y0 + 0.5 - geom.cy) * ay
    p0, p1 = float(proj_all.min()), float(proj_all.max())
    t_lin = np.clip((((xs[fit_mask] - geom.cx) * ax + (ys[fit_mask] - geom.cy) * ay) - p0) / max(2.0, p1 - p0), 0.0, 1.0)
    knots_l = adaptive_knot_offsets(t_lin, orig_f, n_stops=5)
    stops_l = simplify_stops(fit_stops_lsq(t_lin, orig_f, knots_l, ridge=0.015, smooth_reg=0.03), max_de_err=0.65, min_stops=3)
    p_lin = LinearGradientSpec(
        id=f"T03_M1L_{region.region_id}",
        x1=geom.cx + p0 * ax, y1=geom.cy + p0 * ay,
        x2=geom.cx + p1 * ax, y2=geom.cy + p1 * ay,
        stops=stops_l,
    )

    best_c: MaterialCandidate | None = None
    best_de = float("inf")
    for paint in (p_rad, p_lin):
        c = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.TRANSLUCENT_CELL_VESICLE,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=paint,
            overlays=[],
            replaces_region_ids=list(region.source_region_ids or [region.region_id]),
        )
        pred = render_candidate_fast(c, region.bbox, region.mask, bg_rgb=bg_field)
        de = float(np.mean(oklab_delta_e(patch[fit_mask], pred[fit_mask])))
        if de < best_de:
            best_de = de
            c.predicted_mae = float(np.mean(np.abs(patch[fit_mask].astype(np.float64) - pred[fit_mask])))
            c.predicted_oklab_de = de
            c.complexity_cost = 1.0
            c.confidence = float(np.clip(math.exp(-de / 8.0), 0.2, 0.95))
            c.diagnostics = {
                "route": "m1_protected_gradient",
                "shading_coherence": round(_shading_coherence(patch, pred, fit_mask), 4),
                "translucency_retention": round(_translucency_retention(patch, pred, bg_field, fit_mask), 4),
                "ext_bg_rgb": [round(float(v), 1) for v in bg_mean],
            }
            best_c = c
    assert best_c is not None
    return best_c


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    route: RouteName = "auto",
) -> MaterialCandidate | None:
    """Reconstruct a translucent cell, vesicle, liquid body, or cellular envelope in pure SVG 1.1.

    Progressive Engine Versions:
      - M1: Protected smooth OKLab radial/linear gradient (no collapse, zero overlays)
      - M2: Faint-rim-preserving OKLab alpha-matte gradient + opacity verification (Route B single-layer)
      - M3/M4/M5: Full multi-route optical synthesis comparing Beer-Lambert/Fresnel (Route A),
                  Background-Subtracted Alpha-Matte (Route B), and Cellular Anatomy (Route C),
                  selecting the Pareto-optimal pure SVG 1.1 reconstruction.
    """
    if region.is_stroke_or_text or region.area < 36:
        return None
    x0, y0, x1, y1 = region.bbox
    H, W = orig_rgb.shape[:2]
    if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None

    # Allow context override for systematic route benchmarking/ablation
    req_route: str = route
    if req_route == "auto" and context is not None and context.extra.get("t03_route"):
        req_route = str(context.extra["t03_route"])

    if req_route == "beer_lambert":
        return reconstruct_route_a_beer_lambert(region, orig_rgb, context)
    if req_route == "alpha_matte":
        return reconstruct_route_b_alpha_matte(region, orig_rgb, context, allow_secondary_layer=True)
    if req_route == "cellular_anatomy":
        return reconstruct_route_c_cellular_anatomy(region, orig_rgb, context)

    if version == EngineVersion.M1:
        return _reconstruct_m1_protected(region, orig_rgb, context)

    if version == EngineVersion.M2:
        cand = reconstruct_route_b_alpha_matte(region, orig_rgb, context, allow_secondary_layer=False)
        cand.min_version = EngineVersion.M2
        return cand

    # M3 / M4 / M5: Run all 3 physics routes and select the best via Pareto perceptual objective
    cand_a = reconstruct_route_a_beer_lambert(region, orig_rgb, context)
    cand_b = reconstruct_route_b_alpha_matte(region, orig_rgb, context, allow_secondary_layer=True)
    cand_c = reconstruct_route_c_cellular_anatomy(region, orig_rgb, context)

    patch = orig_rgb[y0:y1, x0:x1]
    pure = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    bg_field, _, _, _ = _estimate_exterior_background(orig_rgb, region, context)
    clean_mask, has_submerged = _detect_submerged_outliers(patch, bg_field, pure)
    # When foreign submerged objects sit inside a translucent container (e.g. bacteria in beaker,
    # dashed border touching ghost tube), evaluate medium fidelity on clean_mask; for multi-compartment
    # organic cells (no foreign debris, e.g. pink cell + nucleus), evaluate on full pure_mask!
    eval_mask = clean_mask if has_submerged else pure
    eval_bg = (
        context.extra["underlying_bg_rgb"][y0:y1, x0:x1]
        if (context is not None and context.extra.get("underlying_bg_rgb") is not None)
        else bg_field
    )

    route_summary: dict[str, dict[str, float]] = {}
    best_cand = cand_a
    best_obj = float("inf")

    for rname, cand in (("beer_lambert", cand_a), ("alpha_matte", cand_b), ("cellular_anatomy", cand_c)):
        pred = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=eval_bg)
        de_eval = float(np.mean(oklab_delta_e(patch[eval_mask], pred[eval_mask])))
        mae_eval = float(np.mean(np.abs(patch[eval_mask].astype(np.float64) - pred[eval_mask])))
        coh = _shading_coherence(patch, pred, eval_mask)
        ret = _translucency_retention(patch, pred, bg_field, eval_mask)
        # Pareto objective: minimize OKLab ΔE, reward shading coherence & translucency retention, light parsimony
        parsimony = 0.06 * max(0.0, cand.complexity_cost - 1.5)
        obj = de_eval - 0.70 * max(0.0, coh) - 0.65 * ret + parsimony
        route_summary[rname] = {
            "oklab_de": round(de_eval, 4),
            "mae": round(mae_eval, 4),
            "coherence": round(coh, 4),
            "retention": round(ret, 4),
            "complexity": round(cand.complexity_cost, 2),
            "objective": round(obj, 4),
        }
        if obj < best_obj:
            best_obj = obj
            best_cand = cand
            best_cand.predicted_mae = mae_eval
            best_cand.predicted_oklab_de = de_eval

    best_cand.min_version = EngineVersion.M3
    best_cand.diagnostics["selected_route"] = best_cand.diagnostics.get("route", "unknown")
    best_cand.diagnostics["route_comparison"] = route_summary
    return best_cand


# ---------------------------------------------------------------------------
# Public API 3: Vanished & Crescent-Broken Translucent Vesicle Recovery
# ---------------------------------------------------------------------------


def _fit_local_bg_plane(
    crop_rgb: np.ndarray,
    valid_bg_mask: np.ndarray,
) -> np.ndarray:
    """Fast robust linear plane fit over crop_rgb using valid exterior pixels."""
    ch, cw = crop_rgb.shape[:2]
    ys, xs = np.nonzero(valid_bg_mask)
    if xs.size < 16:
        med = np.median(crop_rgb.reshape(-1, 3), axis=0)
        return np.broadcast_to(med[None, None, :], (ch, cw, 3)).copy()

    vals = crop_rgb[ys, xs].astype(np.float64)
    med = np.median(vals, axis=0)
    dist = np.linalg.norm(vals - med[None, :], axis=1)
    mad = max(2.0, float(np.median(dist)))
    inl = dist <= max(10.0, 3.0 * mad)
    if np.count_nonzero(inl) < 16:
        inl = np.ones(vals.shape[0], dtype=bool)

    px = (xs[inl].astype(np.float64) - 0.5 * cw) / max(1.0, 0.5 * cw)
    py = (ys[inl].astype(np.float64) - 0.5 * ch) / max(1.0, 0.5 * ch)
    yv = vals[inl]
    X = np.stack([np.ones_like(px), px, py], axis=1)
    A = X.T @ X + np.diag([1e-4, 0.15, 0.15])
    try:
        coefs = np.linalg.solve(A, X.T @ yv)
    except np.linalg.LinAlgError:
        coefs = np.linalg.lstsq(A, X.T @ yv, rcond=None)[0]

    gx, gy = np.meshgrid(
        (np.arange(cw, dtype=np.float64) - 0.5 * cw) / max(1.0, 0.5 * cw),
        (np.arange(ch, dtype=np.float64) - 0.5 * ch) / max(1.0, 0.5 * ch),
    )
    plane = (
        coefs[0][None, None, :]
        + coefs[1][None, None, :] * gx[..., None]
        + coefs[2][None, None, :] * gy[..., None]
    )
    lo = np.percentile(yv, 2.0, axis=0) - 3.0
    hi = np.percentile(yv, 98.0, axis=0) + 3.0
    return np.clip(plane, np.maximum(0.0, lo), np.minimum(255.0, hi))


def _fit_vesicle_circle_on_orig(
    crop_orig: np.ndarray,
    crop_stroke_guard: np.ndarray,
    seed_x: float,
    seed_y: float,
    r_hint: float,
) -> tuple[float, float, float, float, float, np.ndarray] | None:
    """Lock onto the complete circular translucent vesicle directly on `orig_rgb`.

    Uses vectorized bincount angular-sector support and 2x coarse-to-fine search for
    ~10x faster runtime while working identically for both vanished (v26_raw) and
    crescent-collapsed (Vectorizer.AI) vesicles.

    Returns (cx_loc, cy_loc, r_best, arc_support, mean_in_de, bg_plane) or None.
    """
    ch, cw = crop_orig.shape[:2]
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float64)

    cx_cur, cy_cur = float(seed_x), float(seed_y)
    r_cur = float(np.clip(r_hint, 7.0, min(ch, cw) * 0.38))

    bg_plane = _fit_local_bg_plane(
        crop_orig,
        (~crop_stroke_guard) & (np.hypot(xx - cx_cur, yy - cy_cur) >= max(r_cur + 4.0, 12.0)),
    )
    r_mag = oklab_delta_e(crop_orig, bg_plane)
    clean = ~crop_stroke_guard
    ves_clean = clean & (r_mag < 32.0)

    # Fast early reject if seed vicinity has no genuine translucent contrast vs local bg
    near_m = ves_clean & (np.hypot(xx - cx_cur, yy - cy_cur) <= max(r_cur * 1.4, 18.0))
    if np.count_nonzero(near_m) < 20 or float(np.percentile(r_mag[near_m], 90.0)) < 1.85:
        return None

    r_mag_sm = cv2.GaussianBlur(r_mag, (0, 0), 0.9)
    gx_r = cv2.Sobel(r_mag_sm, cv2.CV_64F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(r_mag_sm, cv2.CV_64F, 0, 1, ksize=3)

    def _make_evaluator(
        xx_g: np.ndarray,
        yy_g: np.ndarray,
        rm_g: np.ndarray,
        gx_g: np.ndarray,
        gy_g: np.ndarray,
        vc_g: np.ndarray,
        w_g: int,
        h_g: int,
        scale_g: float,
    ):
        def eval_circle(cx: float, cy: float, r: float) -> tuple[float, float, float]:
            min_r = 6.0 * scale_g
            margin = 2.0 * scale_g
            if r < min_r or cx - r < margin or cy - r < margin or cx + r > w_g - margin or cy + r > h_g - margin:
                return -1e9, 0.0, 0.0
            dx = xx_g - cx
            dy = yy_g - cy
            dist = np.hypot(dx, dy)
            m_in = vc_g & (dist <= r - 0.5 * scale_g)
            m_ann = vc_g & (dist >= r + 2.0 * scale_g) & (dist <= r + max(5.0 * scale_g, 0.45 * r))
            n_in = int(np.count_nonzero(m_in))
            n_ann = int(np.count_nonzero(m_ann))
            if n_in < max(int(20 * scale_g * scale_g), int(0.45 * math.pi * r * r)) or n_ann < max(12, int(24 * scale_g * scale_g)):
                return -1e9, 0.0, 0.0

            mean_in = float(rm_g[m_in].mean())
            mean_ann = float(rm_g[m_ann].mean())
            contrast = mean_in - mean_ann
            if contrast < 0.7:
                return -1e9, 0.0, mean_in

            # Vectorized 16-sector arc support via np.bincount (~8x faster than Python loop)
            rim_in = vc_g & (dist >= 0.42 * r) & (dist <= r - 0.5 * scale_g)
            rim_out = vc_g & (dist >= r + 1.5 * scale_g) & (dist <= r + max(4.5 * scale_g, 0.4 * r))
            ang_in = np.floor((np.arctan2(dy[rim_in], dx[rim_in]) + math.pi) * (16.0 / (2.0 * math.pi))).astype(np.int32) & 15
            ang_out = np.floor((np.arctan2(dy[rim_out], dx[rim_out]) + math.pi) * (16.0 / (2.0 * math.pi))).astype(np.int32) & 15
            cnt_in = np.bincount(ang_in, minlength=16)
            cnt_out = np.bincount(ang_out, minlength=16)
            min_s = 1 if scale_g < 0.7 else 3
            valid_s = (cnt_in >= min_s) & (cnt_out >= min_s)
            tested = int(np.count_nonzero(valid_s))
            if tested < 9:
                return -1e9, 0.0, mean_in
            sum_in = np.bincount(ang_in, weights=rm_g[rim_in], minlength=16)
            sum_out = np.bincount(ang_out, weights=rm_g[rim_out], minlength=16)
            mi_s = np.divide(sum_in, np.maximum(cnt_in, 1))
            mo_s = np.divide(sum_out, np.maximum(cnt_out, 1))
            supported = int(np.count_nonzero(valid_s & (mi_s > mo_s + max(0.45, 0.25 * contrast))))
            arc_support = float(supported) / float(tested)

            rim_ring = vc_g & (np.abs(dist - r) <= 1.35 * scale_g)
            if np.count_nonzero(rim_ring) >= max(6, int(12 * scale_g)):
                d_rr = np.maximum(dist[rim_ring], 1e-4)
                nx = dx[rim_ring] / d_rr
                ny = dy[rim_ring] / d_rr
                rad_drop = float(np.mean(-(gx_g[rim_ring] * nx + gy_g[rim_ring] * ny)))
            else:
                rad_drop = 0.0

            bg_cleanliness = math.exp(-mean_ann / 3.0)
            score = (contrast * (0.45 + 0.55 * arc_support) + 0.38 * max(0.0, rad_drop)) * bg_cleanliness
            return score, arc_support, mean_in

        return eval_circle

    # Stage 1: 2x downsampled coarse grid search (fast & handles crescent-shifted seeds cleanly!)
    ds = 0.5 if max(ch, cw) >= 72 else 1.0
    if ds < 1.0:
        dw, dh = max(16, int(round(cw * ds))), max(16, int(round(ch * ds)))
        rm_ds = cv2.resize(r_mag.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float64)
        gx_ds = cv2.resize(gx_r.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float64) * 2.0
        gy_ds = cv2.resize(gy_r.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float64) * 2.0
        vc_ds = cv2.resize(ves_clean.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        yy_ds, xx_ds = np.mgrid[0:dh, 0:dw].astype(np.float64)
        eval_coarse = _make_evaluator(xx_ds, yy_ds, rm_ds, gx_ds, gy_ds, vc_ds, dw, dh, ds)
    else:
        eval_coarse = _make_evaluator(xx, yy, r_mag, gx_r, gy_r, ves_clean, cw, ch, 1.0)

    best_sc = -1e9
    best_state = (cx_cur, cy_cur, r_cur, 0.0, 0.0)
    r_lo = max(6.5, r_cur * 0.55)
    r_hi = min(min(ch, cw) * 0.40, max(r_cur * 1.85, 28.0))
    r_grid = np.linspace(r_lo, r_hi, 9)
    shift_lim = max(8.0, min(20.0, r_cur * 0.95))
    shifts = np.linspace(-shift_lim, shift_lim, 7)

    for dy_s in shifts:
        for dx_s in shifts:
            tx, ty = cx_cur + float(dx_s), cy_cur + float(dy_s)
            for tr in r_grid:
                sc, arc, mi = eval_coarse(tx * ds, ty * ds, float(tr) * ds)
                if sc > best_sc:
                    best_sc = sc
                    best_state = (tx, ty, float(tr), arc, mi)

    if best_sc < 0.75:
        return None

    # Re-estimate exterior background plane cleanly around the discovered circle
    cx1, cy1, r1, _, _ = best_state
    bg_plane = _fit_local_bg_plane(
        crop_orig,
        (~crop_stroke_guard) & (np.hypot(xx - cx1, yy - cy1) >= r1 + 3.0),
    )
    r_mag = oklab_delta_e(crop_orig, bg_plane)
    r_mag_sm = cv2.GaussianBlur(r_mag, (0, 0), 0.9)
    gx_r = cv2.Sobel(r_mag_sm, cv2.CV_64F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(r_mag_sm, cv2.CV_64F, 0, 1, ksize=3)
    ves_clean = clean & (r_mag < 32.0)

    # Stage 2: Full-resolution 1px refinement around coarse winner
    eval_fine = _make_evaluator(xx, yy, r_mag, gx_r, gy_r, ves_clean, cw, ch, 1.0)
    best_sc = -1e9
    for dy_s in (-2.5, -1.25, 0.0, 1.25, 2.5):
        for dx_s in (-2.5, -1.25, 0.0, 1.25, 2.5):
            for dr_s in (-2.5, -1.25, 0.0, 1.25, 2.5):
                tx, ty, tr = cx1 + dx_s, cy1 + dy_s, r1 + dr_s
                sc, arc, mi = eval_fine(tx, ty, tr)
                if sc > best_sc:
                    best_sc = sc
                    best_state = (tx, ty, tr, arc, mi)

    cx_f, cy_f, r_f, arc_f, mi_f = best_state
    if best_sc < 1.0 or arc_f < 0.56:
        return None
    return cx_f, cy_f, r_f, arc_f, mi_f, bg_plane


def detect_vanished_translucent_objects(
    orig_rgb: np.ndarray,
    base_rendered_rgb: np.ndarray,
    existing_regions: list[MaterialRegion],
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Detect & recover low-contrast translucent vesicles that vanished or broke into crescents.

    Directly solves both:
      - Complete disappearance of a pale vesicle
      - Crescent-moon / half-moon collapse (a round vesicle turning
        into a flat crescent)

    Returns clean, editable pure SVG 1.1 radial stop-opacity MaterialCandidates verified
    by strict anti-false-positive boundary-coherence and perceptual-improvement gates.
    """
    H, W = orig_rgb.shape[:2]
    if base_rendered_rgb.shape[:2] != (H, W):
        base_rendered_rgb = cv2.resize(base_rendered_rgb, (W, H), interpolation=cv2.INTER_AREA)

    # 1. Perceptual OKLab residual & crisp-stroke guard
    de_err = oklab_delta_e(orig_rgb, base_rendered_rgb)
    grad_orig = _compute_image_oklab_grad(orig_rgb)

    # Crisp strokes / sharp edges have high OKLab gradient (> 6.5); faint translucent rims are gentle (0.5..5.5)
    stroke_guard = grad_orig > 6.5
    if context is not None and context.stroke_mask is not None and context.stroke_mask.shape == (H, W):
        stroke_guard = stroke_guard | context.stroke_mask
    stroke_guard = cv2.dilate(stroke_guard.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    # Smooth low-frequency residual field free of thin-stroke alignment spikes
    err_clean = np.where(stroke_guard, 0.0, np.minimum(de_err, 30.0))
    err_sm = cv2.GaussianBlur(err_clean, (0, 0), 2.5)

    # 2. Extract candidate seeds (compact smooth error blobs + local peaks inside larger blobs)
    hot = (err_sm >= 1.15).astype(np.uint8)
    n_lbl, lbl, stats, cents = cv2.connectedComponentsWithStats(hot)
    seeds: list[tuple[float, float, float, float]] = []  # (x, y, r_hint, peak_err)

    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 32:
            continue
        if max(bw, bh) <= 115:
            sx, sy = float(cents[i][0]), float(cents[i][1])
            r_hint = float(np.clip(math.sqrt(area / math.pi) * 1.15, 8.0, 48.0))
            pk = float(err_sm[lbl == i].max())
            seeds.append((sx, sy, r_hint, pk))
        elif max(bw, bh) <= 450:
            # Find compact local peaks inside a wider smooth error region
            bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            sub = np.where(lbl[by : by + bh, bx : bx + bw] == i, err_sm[by : by + bh, bx : bx + bw], 0.0)
            dil = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            pks = (sub == dil) & (sub >= 1.45)
            pys, pxs = np.nonzero(pks)
            for py, px in zip(pys[:8], pxs[:8]):
                seeds.append((float(bx + px), float(by + py), 16.0, float(sub[py, px])))

    # Sort by peak residual descending and cap evaluations for speed
    seeds.sort(key=lambda s: s[3], reverse=True)
    seeds = seeds[:40]

    raw_detections: list[tuple[float, float, float, float, MaterialCandidate]] = []

    for idx_seed, (sx, sy, r_hint, _) in enumerate(seeds):
        pad = int(max(36, min(72, round(r_hint * 2.6) + 18)))
        x0 = max(0, int(round(sx)) - pad)
        y0 = max(0, int(round(sy)) - pad)
        x1 = min(W, int(round(sx)) + pad)
        y1 = min(H, int(round(sy)) + pad)
        if x1 - x0 < 24 or y1 - y0 < 24:
            continue

        crop_orig = orig_rgb[y0:y1, x0:x1]
        crop_base = base_rendered_rgb[y0:y1, x0:x1]
        crop_sg = stroke_guard[y0:y1, x0:x1]

        fit = _fit_vesicle_circle_on_orig(crop_orig, crop_sg, sx - x0, sy - y0, r_hint)
        if fit is None:
            continue
        cx_l, cy_l, r_f, arc_sup, mean_in_de, bg_plane = fit
        cx_g, cy_g = cx_l + x0, cy_l + y0

        # Reject if outside translucent contrast regime or heavily textured/occluded
        if mean_in_de < 1.35 or mean_in_de > 26.0:
            continue

        # Build exact region mask over tight bbox around fitted circle
        bx0 = max(0, int(math.floor(cx_g - r_f - 2.0)))
        by0 = max(0, int(math.floor(cy_g - r_f - 2.0)))
        bx1 = min(W, int(math.ceil(cx_g + r_f + 2.0)))
        by1 = min(H, int(math.ceil(cy_g + r_f + 2.0)))
        if bx1 - bx0 < 10 or by1 - by0 < 10:
            continue

        yy_b, xx_b = np.mgrid[by0:by1, bx0:bx1].astype(np.float64) + 0.5
        dist_b = np.hypot(xx_b - cx_g, yy_b - cy_g)
        disk_mask = dist_b <= r_f
        pure_mask = dist_b <= max(2.0, r_f - 1.5)
        if np.count_nonzero(pure_mask) < 24:
            continue

        # Reject heavily textured or stroke-dominated interiors
        sg_b = stroke_guard[by0:by1, bx0:bx1]
        clean_disk = pure_mask & (~sg_b)
        if float(np.count_nonzero(clean_disk)) / float(np.count_nonzero(pure_mask)) < 0.60:
            continue

        orig_b = orig_rgb[by0:by1, bx0:bx1]
        base_b = base_rendered_rgb[by0:by1, bx0:bx1]
        # Slice bg_plane corresponding to tight bbox
        bg_b = bg_plane[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0]
        if bg_b.shape != orig_b.shape:
            continue

        # Check peak interior ΔE vs bg & internal shading sanity
        de_in_orig = oklab_delta_e(orig_b[clean_disk], bg_b[clean_disk])
        if float(np.percentile(de_in_orig, 90.0)) < 2.0:
            continue

        # Check current base rendering quality inside the disk
        base_de = float(np.mean(oklab_delta_e(orig_b[clean_disk], base_b[clean_disk])))
        base_coh = _shading_coherence(orig_b, base_b, clean_disk)
        base_ret = _translucency_retention(orig_b, base_b, bg_b, clean_disk)

        # Skip if base SVG ALREADY reconstructed this translucent vesicle accurately!
        if base_ret >= 0.72 and base_coh >= 0.70 and base_de < 1.80:
            continue
        # Require genuine disappearance, crescent break, or substantial shading collapse in base
        if base_ret >= 0.68 and base_coh >= 0.62 and base_de < 1.50:
            continue

        # Determine failure mode: completely vanished vs crescent/posterized shard
        base_vs_bg_de = float(np.mean(oklab_delta_e(base_b[clean_disk], bg_b[clean_disk])))
        is_vanished = base_vs_bg_de < 1.15
        failure_mode = "vanished" if is_vanished else "crescent_or_fragmented"

        # Find any existing broken crescent / partial fragment regions inside this vesicle
        replaces_ids: list[str] = []
        for reg in existing_regions:
            rx0, ry0, rx1, ry1 = reg.bbox
            if rx1 <= bx0 or rx0 >= bx1 or ry1 <= by0 or ry0 >= by1:
                continue
            ix0, iy0 = max(bx0, rx0), max(by0, ry0)
            ix1, iy1 = min(bx1, rx1), min(by1, ry1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            ov_disk = disk_mask[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
            ov_reg = reg.mask[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0]
            inter = int(np.count_nonzero(ov_disk & ov_reg))
            if inter <= 0:
                continue
            # Fragment sits largely inside the recovered vesicle (crescent moon / posterized ring!)
            if float(inter) / max(1.0, float(reg.area)) >= 0.70 and reg.area <= int(1.45 * np.count_nonzero(disk_mask)):
                replaces_ids.append(reg.region_id)

        # Build MaterialRegion for the recovered vesicle
        path_d = ellipse_bezier_path_d(cx_g, cy_g, r_f, r_f, 0.0)
        ves_region = MaterialRegion(
            region_id=f"T03_RECOVERED_{idx_seed}",
            z_index=999,
            path_d=path_d,
            bbox=(bx0, by0, bx1, by1),
            mask=disk_mask,
            pure_mask=clean_disk,
            area=int(np.count_nonzero(disk_mask)),
            perimeter=float(2.0 * math.pi * r_f),
            source_region_ids=replaces_ids,
            meta={"translucent_overlay_only": is_vanished},
        )

        # If completely vanished (base is clean background), pure translucent overlay composites
        # directly on top of base_rendered_rgb! If crescent-broken, heal over bg_b + translucent shell!
        ctx_local = SceneContext(
            width=W,
            height=H,
            canvas_bg_rgb=context.canvas_bg_rgb if context is not None else (255, 255, 255),
            stroke_mask=stroke_guard,
            extra={
                "translucent_overlay_only": is_vanished,
            },
        )
        cand = reconstruct(ves_region, orig_rgb, version=EngineVersion.M3, context=ctx_local)
        if cand is None:
            continue

        # Ensure recovered vesicle genuinely has smooth stop-opacity translucency
        # (never an opaque hard-edged circle over vanished cytoplasm!)
        comp_bg = base_b if is_vanished else bg_b
        pred_comp = render_candidate_fast(cand, ves_region.bbox, disk_mask, bg_rgb=comp_bg)
        new_de = float(np.mean(oklab_delta_e(orig_b[clean_disk], pred_comp[clean_disk])))
        new_coh = _shading_coherence(orig_b, pred_comp, clean_disk)
        new_ret = _translucency_retention(orig_b, pred_comp, bg_b, clean_disk)

        # Strict perceptual improvement verification gate
        if new_de > 0.78 * base_de or (base_de - new_de) < 0.35:
            continue
        if new_ret < max(0.50, base_ret - 0.05):
            continue
        if new_coh < 0.30 and new_coh <= base_coh + 0.05:
            continue

        improvement = (base_de - new_de) / max(base_de, 1e-4)
        cand.replaces_region_ids = replaces_ids
        cand.predicted_mae = float(np.mean(np.abs(orig_b[clean_disk].astype(np.float64) - pred_comp[clean_disk])))
        cand.predicted_oklab_de = new_de
        cand.confidence = float(np.clip(0.45 * arc_sup + 0.35 * improvement + 0.20 * new_ret, 0.2, 0.99))
        cand.diagnostics.update(
            {
                "recovered_center": [round(cx_g, 2), round(cy_g, 2)],
                "recovered_radius": round(r_f, 2),
                "failure_mode": failure_mode,
                "arc_support": round(arc_sup, 4),
                "base_oklab_de": round(base_de, 4),
                "recovered_oklab_de": round(new_de, 4),
                "base_coherence": round(base_coh, 4),
                "recovered_coherence": round(new_coh, 4),
                "base_retention": round(base_ret, 4),
                "recovered_retention": round(new_ret, 4),
            }
        )
        raw_detections.append((cx_g, cy_g, r_f, cand.confidence * (base_de - new_de), cand))

    # 3. Non-Maximum Suppression to avoid duplicate overlapping vesicle recoveries
    raw_detections.sort(key=lambda item: item[3], reverse=True)
    kept: list[tuple[float, float, float, MaterialCandidate]] = []
    for cx, cy, r, _, cand in raw_detections:
        if any(math.hypot(cx - kx, cy - ky) < 0.65 * (r + kr) for kx, ky, kr, _ in kept):
            continue
        cand.region_id = f"T03_VES_{len(kept) + 1}"
        kept.append((cx, cy, r, cand))

    return [item[3] for item in kept]


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Optional cross-region hook (ARCHITECTURE.md §3): recover vanished translucent objects if base render exists."""
    if version == EngineVersion.M1:
        return []
    if context is None or context.base_rendered_rgb is None:
        return []
    return detect_vanished_translucent_objects(orig_rgb, context.base_rendered_rgb, regions, context=context)
