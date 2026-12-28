"""Track t05: Crystals, Glass & Metallic Materials (晶体、玻璃、金属材质).

Implements three specialized pure-SVG 1.1 optical/geometric reconstruction routes:
  - Route A (Crystal Planar-Facet Shader): polygonal straight-edge facet locking,
    robust planar OKLab/sRGB linear gradient fitting, weak internal facet ridge &
    piecewise-planar dihedral sub-facet recovery (ΔL ≈ 8-20), and optional
    subsurface transmission glow (stop-opacity).
  - Route B (Glass / Dielectric Fresnel Shader): Schlick grazing-angle Fresnel
    rim modeling F(θ) = F0 + (1 - F0)(1 - cosθ)^5, translucent interior
    transmission, crisp elongated specular reflection streaks, and secondary
    caustic/meniscus rim highlights via layered stop-opacity gradients inside
    <clipPath>.
  - Route C (Metallic Anisotropic Multi-Stop Environment Reflection): 1D
    conditional-variance reflection axis & elliptical radial optimization paired
    with an extrema-locked non-monotonic multi-stop OKLab gradient fitter (6-10
    adaptive stops preserving sharp specular peaks, deep dark horizon troughs,
    and rim bounce without dip-smoothing), plus clipped specular glint & rim
    bounce overlays.

Strict compliance: pure standard SVG 1.1 only — zero <image>, zero <filter> /
<feGaussianBlur>, focal radius ||f - c|| <= 0.85 * r, zero per-image/coord hacks.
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
    VERSION_ORDER,
)

TRACK_ID = "t05_crystals"
OpticalMaterialType = Literal["crystal_facet", "glass", "metal", "other"]


@dataclass(frozen=True)
class OpticalFeatures:
    """Physics-, geometry-, and color-science features extracted for optical classification."""

    area: int
    perimeter: float
    solidity: float
    circularity: float
    aspect_ratio: float
    poly_verts: int
    poly_iou: float
    corner_sharpness: float
    sharp_corner_count: int
    straight_edge_ratio: float

    luma_min: float
    luma_max: float
    luma_span: float
    luma_p02: float
    luma_p50: float
    luma_p98: float
    chroma_median: float
    chroma_p90: float
    chroma_at_brightest: float

    planar_r2: float
    planar_mae: float
    best_1d_mae: float
    radial_mae: float

    # Crystal features
    ridge_contrast: float
    subfacet_mae_gain: float

    # Glass features
    fresnel_u_score: float
    fresnel_radial_score: float
    interior_transmission: float
    specular_streak_score: float

    # Metal features
    non_monotonic_ratio: float
    rim_rebound: float
    extrema_count: int
    specular_sharpness: float
    achromatic_chrome_score: float


@dataclass(frozen=True)
class OpticalClassification:
    """Detailed result of optical material classification."""

    material: OpticalMaterialType
    score: float
    sub_scores: dict[str, float]
    features: OpticalFeatures


# ---------------------------------------------------------------------------
# Internal Utilities (Geometry, Robust Plane Fits, Projections, Fast Scoring)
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


def _get_patch_and_masks(
    region: MaterialRegion, orig_rgb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (patch_rgb float64 [bh, bw, 3], mask bool, pure_mask bool)."""
    x0, y0, x1, y1 = region.bbox
    patch = np.asarray(orig_rgb[y0:y1, x0:x1], dtype=np.float64)
    mask = np.asarray(region.mask, dtype=bool)
    pure = np.asarray(region.pure_mask, dtype=bool) & mask
    if int(np.count_nonzero(pure)) < max(16, int(0.12 * np.count_nonzero(mask))):
        # Gentle fallback erosion if pure_mask was empty/over-eroded
        er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        pure = er if int(np.count_nonzero(er)) >= 12 else mask
    return patch, mask, pure


def _canvas_bg_patch(
    region: MaterialRegion, context: SceneContext | None
) -> np.ndarray:
    bh, bw = region.mask.shape
    bg_rgb = context.canvas_bg_rgb if context is not None else (255, 255, 255)
    out = np.empty((bh, bw, 3), dtype=np.float64)
    out[..., 0] = float(bg_rgb[0])
    out[..., 1] = float(bg_rgb[1])
    out[..., 2] = float(bg_rgb[2])
    return out


def _eval_candidate_metrics(
    cand: MaterialCandidate,
    region: MaterialRegion,
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    context: SceneContext | None = None,
) -> tuple[float, float, np.ndarray]:
    """Fast analytical evaluation: returns (pure_mae, pure_oklab_de, rendered_patch)."""
    bg = _canvas_bg_patch(region, context)
    ren = render_candidate_fast(cand, region.bbox, mask, bg_rgb=bg)
    diff = np.abs(ren[pure] - patch[pure])
    mae = float(np.mean(diff)) if diff.size else 0.0
    de = float(np.mean(oklab_delta_e(ren[pure], patch[pure]))) if diff.size else 0.0
    return mae, de, ren


def _robust_rgb_plane_fit(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    iters: int = 3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Huber-IRLS affine plane fit C(x, y) = c0 + gx*x + gy*y.

    Returns (coef [3, 3] rows=[x, y, 1], pred [N, 3], r2, mae).
    """
    n = xs.size
    if n < 3:
        mean_c = np.mean(rgb, axis=0) if n > 0 else np.array([128.0, 128.0, 128.0])
        coef = np.zeros((3, 3), dtype=np.float64)
        coef[2, :] = mean_c
        pred = np.broadcast_to(mean_c, rgb.shape).copy()
        return coef, pred, 0.0, 0.0

    xm = float(np.mean(xs))
    ym = float(np.mean(ys))
    X = np.column_stack([xs - xm, ys - ym, np.ones(n, dtype=np.float64)])
    w = np.ones(n, dtype=np.float64)
    coef = np.zeros((3, 3), dtype=np.float64)
    for _ in range(max(1, iters)):
        sw = np.sqrt(w)[:, None]
        Xw = X * sw
        Yw = rgb * sw
        coef, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
        pred = X @ coef
        res_norm = np.linalg.norm(rgb - pred, axis=1)
        mad = float(np.median(res_norm)) + 1.5
        delta = max(4.0, 2.0 * mad)
        w = np.where(res_norm <= delta, 1.0, delta / np.maximum(res_norm, 1e-6))

    pred = np.clip(X @ coef, 0.0, 255.0)
    # Shift intercept back to uncentered coordinates
    coef_abs = coef.copy()
    coef_abs[2, :] = coef[2, :] - coef[0, :] * xm - coef[1, :] * ym
    ss_res = float(np.sum((rgb - pred) ** 2))
    ss_tot = float(np.sum((rgb - np.mean(rgb, axis=0)) ** 2)) + 1e-9
    r2 = float(max(0.0, 1.0 - ss_res / ss_tot))
    mae = float(np.mean(np.abs(rgb - pred)))
    return coef_abs, pred, r2, mae


def _principal_plane_axis(coef: np.ndarray) -> tuple[float, float]:
    """Extract unit 2D gradient direction maximizing RGB variance from 3x3 plane coef."""
    # J is 2 x 3: row 0 = dRGB/dx, row 1 = dRGB/dy
    J = coef[:2, :]
    if float(np.linalg.norm(J)) < 1e-7:
        return (1.0, 0.0)
    # Top left singular vector of J (2x3) gives direction u in R^2 maximizing ||J^T u||
    U, _, _ = np.linalg.svd(J, full_matrices=False)
    ux, uy = float(U[0, 0]), float(U[1, 0])
    nrm = math.hypot(ux, uy)
    if nrm < 1e-8:
        return (1.0, 0.0)
    return (ux / nrm, uy / nrm)


def _best_1d_linear_axis(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    n_bins: int = 24,
) -> tuple[tuple[float, float], float]:
    """Find unit direction u minimizing 1D conditional RGB variance (works for non-monotonic bands!).

    Returns ((ux, uy), conditional_mae_est).
    """
    n = xs.size
    if n < 12:
        return (1.0, 0.0), 0.0

    # Subsample for ultra-fast sweep if huge
    if n > 2400:
        idx = np.linspace(0, n - 1, 2400, dtype=np.int32)
        xs_s, ys_s, rgb_s = xs[idx], ys[idx], rgb[idx]
    else:
        xs_s, ys_s, rgb_s = xs, ys, rgb

    def eval_angle(theta: float) -> float:
        ux, uy = math.cos(theta), math.sin(theta)
        p = xs_s * ux + ys_s * uy
        p0, p1 = float(p.min()), float(p.max())
        span = p1 - p0
        if span < 1e-5:
            return 1e9
        t = (p - p0) / span
        b = np.clip((t * n_bins).astype(np.int32), 0, n_bins - 1)
        cnt = np.bincount(b, minlength=n_bins).astype(np.float64)
        valid = cnt > 0
        sse = 0.0
        for ch in range(3):
            s1 = np.bincount(b, weights=rgb_s[:, ch], minlength=n_bins)
            s2 = np.bincount(b, weights=rgb_s[:, ch] ** 2, minlength=n_bins)
            mean_b = np.zeros(n_bins, dtype=np.float64)
            mean_b[valid] = s1[valid] / cnt[valid]
            sse += float(np.sum(np.maximum(0.0, s2[valid] - cnt[valid] * (mean_b[valid] ** 2))))
        return sse / max(float(xs_s.size) * 3.0, 1.0)

    best_th = 0.0
    best_v = float("inf")
    # Coarse sweep every 5 degrees in [0, 180)
    for deg in range(0, 180, 5):
        th = math.radians(deg)
        v = eval_angle(th)
        if v < best_v:
            best_v = v
            best_th = th
    # Fine refinement ±5 degrees at 0.5 degree steps
    base_deg = math.degrees(best_th)
    for k in range(-10, 11):
        th = math.radians(base_deg + 0.5 * k)
        v = eval_angle(th)
        if v < best_v:
            best_v = v
            best_th = th

    # Orient axis from brighter end to darker end deterministically
    ux, uy = math.cos(best_th), math.sin(best_th)
    p = xs_s * ux + ys_s * uy
    lum = rgb_luma(rgb_s)
    med_p = float(np.median(p))
    hi_l = float(np.mean(lum[p >= med_p])) if np.any(p >= med_p) else 0.0
    lo_l = float(np.mean(lum[p < med_p])) if np.any(p < med_p) else 0.0
    if hi_l > lo_l:
        ux, uy = -ux, -uy
    return (ux, uy), math.sqrt(max(0.0, best_v)) * 0.80


def _mask_geometry_metrics(mask: np.ndarray, area: int, perimeter: float) -> dict[str, Any]:
    """Compute polygon straightness, solidity, circularity, corner sharpness, PCA frame."""
    h, w = mask.shape
    mask_u8 = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {
            "solidity": 1.0,
            "circularity": 0.0,
            "aspect_ratio": 1.0,
            "poly_verts": 0,
            "poly_iou": 0.0,
            "corner_sharpness": 0.0,
            "sharp_corner_count": 0,
            "straight_edge_ratio": 0.0,
            "contour": None,
            "approx": None,
        }
    cnt = max(cnts, key=cv2.contourArea)
    cnt_area = max(float(cv2.contourArea(cnt)), float(area), 1.0)
    peri = max(float(cv2.arcLength(cnt, True)), float(perimeter), 1.0)
    hull = cv2.convexHull(cnt)
    hull_area = max(float(cv2.contourArea(hull)), 1.0)
    solidity = float(min(1.0, cnt_area / hull_area))
    circularity = float(min(1.0, 4.0 * math.pi * cnt_area / max(peri * peri, 1.0)))

    # Oriented bounding box aspect ratio
    rect = cv2.minAreaRect(cnt)
    rw, rh = float(rect[1][0]), float(rect[1][1])
    aspect_ratio = max(rw, rh) / max(min(rw, rh), 1.0)

    # Polygonal approximation (eps = 2.0% of perimeter, capped at [1.2, 4.5] px)
    eps = min(4.5, max(1.2, 0.020 * peri))
    approx = cv2.approxPolyDP(cnt, eps, True)
    pts = approx.reshape(-1, 2).astype(np.float64)
    poly_verts = int(len(pts))

    # Polygon IoU against true mask
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    if poly_verts >= 3:
        cv2.fillPoly(poly_mask, [approx.astype(np.int32)], 255)
    inter = int(np.count_nonzero((poly_mask > 0) & mask))
    union = int(np.count_nonzero((poly_mask > 0) | mask))
    poly_iou = float(inter / max(union, 1))

    # Turning angles at polygon vertices -> corner sharpness
    sharp_angles: list[float] = []
    if poly_verts >= 3:
        for i in range(poly_verts):
            p_prev = pts[(i - 1) % poly_verts]
            p_curr = pts[i]
            p_next = pts[(i + 1) % poly_verts]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            n1 = float(np.hypot(v1[0], v1[1]))
            n2 = float(np.hypot(v2[0], v2[1]))
            if n1 < 1.5 or n2 < 1.5:
                continue
            cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(cos_a))  # 0 = collinear, 90 = right corner, 120 = triangle corner
            sharp_angles.append(turn_deg)

    # Sharp corners >= 48 deg (triangle=120, quad=90, hex=60, lightning>=60; circle ~30-42)
    sharp_cnt = int(sum(1 for a in sharp_angles if a >= 48.0))
    # Top-k corner sharpness normalized to [0, 1] (90 deg -> 1.0)
    if sharp_angles:
        top_angles = sorted(sharp_angles, reverse=True)[: min(4, len(sharp_angles))]
        corner_sharpness = float(min(1.0, float(np.mean(top_angles)) / 95.0))
    else:
        corner_sharpness = 0.0

    # Straight edge fraction: contour pixels lying within 1.35px of polygon segments
    cnt_pts = cnt.reshape(-1, 2).astype(np.float64)
    if poly_verts >= 3 and len(cnt_pts) > 0:
        min_d2 = np.full(len(cnt_pts), 1e9, dtype=np.float64)
        for i in range(poly_verts):
            a = pts[i]
            b = pts[(i + 1) % poly_verts]
            ab = b - a
            ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
            if ab2 < 1e-6:
                continue
            ap = cnt_pts - a[None, :]
            proj = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab2, 0.0, 1.0)
            closest = a[None, :] + proj[:, None] * ab[None, :]
            d2 = np.sum((cnt_pts - closest) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)
        straight_edge_ratio = float(np.mean(min_d2 <= (1.35 ** 2)))
    else:
        straight_edge_ratio = 0.0

    return {
        "solidity": solidity,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "poly_verts": poly_verts,
        "poly_iou": poly_iou,
        "corner_sharpness": corner_sharpness,
        "sharp_corner_count": sharp_cnt,
        "straight_edge_ratio": straight_edge_ratio,
        "contour": cnt,
        "approx": approx,
    }


def _pca_frame(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (centroid [2], e_major [2], e_minor [2], half_major, half_minor)."""
    ys, xs = np.where(mask)
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    c = np.mean(pts, axis=0)
    d = pts - c[None, :]
    cov = (d.T @ d) / max(len(pts), 1)
    vals, vecs = np.linalg.eigh(cov)
    # eigh sorts ascending -> index 1 is major axis, index 0 is minor axis
    e_maj = vecs[:, 1]
    e_min = vecs[:, 0]
    # Deterministic orientation
    if e_maj[1] < 0 or (abs(e_maj[1]) < 1e-6 and e_maj[0] < 0):
        e_maj = -e_maj
    if e_min[0] < 0 or (abs(e_min[0]) < 1e-6 and e_min[1] < 0):
        e_min = -e_min
    proj_maj = d @ e_maj
    proj_min = d @ e_min
    hmaj = max(1.0, 0.5 * float(proj_maj.max() - proj_maj.min()))
    hmin = max(1.0, 0.5 * float(proj_min.max() - proj_min.min()))
    return c, e_maj, e_min, hmaj, hmin


# ---------------------------------------------------------------------------
# Route A Internal Primitives: Weak Crystal Ridge & Sub-Facet Detection
# ---------------------------------------------------------------------------


@dataclass
class _RidgeCandidate:
    theta: float  # tangent angle (radians)
    nx: float  # unit normal x
    ny: float  # unit normal y
    s0: float  # line offset n · (x, y) = s0 in local bbox coordinates
    p1: tuple[float, float]  # start point in local bbox coords
    p2: tuple[float, float]  # end point in local bbox coords
    length: float
    chord_ratio: float
    ridge_delta_l: float  # signed peak contrast of narrow ridge over flanking surface
    ridge_rgb_delta: np.ndarray  # [3] mean RGB delta of ridge over flanking surface
    ridge_width: float  # estimated FWHM stroke width in px
    split_score: float  # variance reduction from 2-halfplane split
    split_mae_gain: float  # MAE drop from 2-halfplane planar split vs single plane
    side_delta_l: float  # |L(H+) - L(H-)| near the crease


def _detect_internal_crystal_ridge(
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    base_pred_rgb: np.ndarray,
) -> _RidgeCandidate | None:
    """Orientation-steered Radon search for weak straight crystal ridges (ΔL ≈ 6-25)
    and/or piecewise-planar dihedral 2-facet splits inside `pure`.

    100% geometric + photometric: zero hardcoded coordinates or colors.
    """
    bh, bw = mask.shape
    ys, xs = np.where(pure)
    n_pure = xs.size
    if n_pure < 50:
        return None

    orig_rgb = patch[ys, xs]
    pred_rgb = base_pred_rgb[ys, xs]
    res_rgb = orig_rgb - pred_rgb
    res_l = rgb_luma(orig_rgb) - rgb_luma(pred_rgb)

    # Fast check: thin 1.5px ridges may occupy only 2-4% of facet area, so check p98.5!
    if float(np.percentile(np.abs(res_l), 98.5)) < 4.5:
        return None

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    # Full mask coordinates for chord clipping
    mys, mxs = np.where(mask)
    mxs_f = mxs.astype(np.float64)
    mys_f = mys.astype(np.float64)

    best_ridge_score = 0.0
    best_ridge_params: tuple[float, float, float, float] | None = None
    best_split_score = 0.0
    best_split_params: tuple[float, float, float, float] | None = None

    def scan_angle(theta: float) -> tuple[tuple[float, float, float, float] | None, tuple[float, float, float, float] | None]:
        tx, ty = math.cos(theta), math.sin(theta)
        nx, ny = -ty, tx
        s = xs_f * nx + ys_f * ny
        t = xs_f * tx + ys_f * ty
        s_min, s_max = float(s.min()), float(s.max())
        span = s_max - s_min
        if span < 7.0:
            return None, None

        bin_w = 1.0
        nb = int(math.ceil(span / bin_w))
        if nb < 6:
            return None, None
        b = np.clip(((s - s_min) / bin_w).astype(np.int32), 0, nb - 1)
        cnt = np.bincount(b, minlength=nb).astype(np.float64)
        sum_r = np.bincount(b, weights=res_l, minlength=nb)
        mean_r = np.zeros(nb, dtype=np.float64)
        valid = cnt >= 3
        mean_r[valid] = sum_r[valid] / cnt[valid]

        loc_ridge_sc = 0.0
        loc_ridge: tuple[float, float, float, float] | None = None
        loc_split_sc = 0.0
        loc_split: tuple[float, float, float, float] | None = None

        # 1) Thin ridge/bevel strut score: peak vs flanking planar surface (±3..6 px, fallback ±2 px on tiny facets)
        flank_lo = 3 if nb >= 12 else 2
        flank_hi = 7 if nb >= 14 else 5
        for bi in range(flank_lo, nb - flank_lo):
            if not valid[bi]:
                continue
            left_idx = [k for k in range(max(0, bi - flank_hi), max(0, bi - flank_lo + 1)) if valid[k]]
            right_idx = [k for k in range(min(nb, bi + flank_lo), min(nb, bi + flank_hi + 1)) if valid[k]]
            if not left_idx or not right_idx:
                continue
            flank = 0.5 * (float(np.mean(mean_r[left_idx])) + float(np.mean(mean_r[right_idx])))
            delta = float(mean_r[bi]) - flank
            abs_delta = abs(delta)
            if abs_delta < 4.5:
                continue
            s_center = s_min + (bi + 0.5) * bin_w
            in_strip = np.abs(s - s_center) <= 0.95
            if int(np.count_nonzero(in_strip)) < 5:
                continue
            t_strip = t[in_strip]
            r_strip = res_l[in_strip]
            sign_d = 1.0 if delta > 0 else -1.0
            aligned = (r_strip - flank) * sign_d >= max(3.0, 0.38 * abs_delta)
            frac_aligned = float(np.mean(aligned))
            if frac_aligned < 0.42:
                continue
            t_al = t_strip[aligned]
            if t_al.size < 5:
                continue
            al_len = float(t_al.max() - t_al.min())
            full_strip = np.abs((mxs_f * nx + mys_f * ny) - s_center) <= 1.2
            if not np.any(full_strip):
                continue
            mt = mxs_f[full_strip] * tx + mys_f[full_strip] * ty
            chord_len = max(1.0, float(mt.max() - mt.min()))
            chord_ratio = min(1.0, al_len / chord_len)
            if al_len < 7.0 or chord_ratio < 0.35:
                continue
            sc = abs_delta * math.sqrt(al_len) * (0.45 + 0.55 * chord_ratio) * frac_aligned
            if delta > 0:
                sc *= 1.15
            if sc > loc_ridge_sc:
                loc_ridge_sc = sc
                loc_ridge = (sc, theta, s_center, delta)

        # 2) Piecewise-planar step crease score
        cum_cnt = np.cumsum(cnt)
        cum_r = np.cumsum(sum_r)
        tot_cnt = float(cum_cnt[-1])
        tot_r = float(cum_r[-1])
        for bi in range(2, nb - 3):
            c_left = float(cum_cnt[bi])
            c_right = tot_cnt - c_left
            if c_left < max(22.0, 0.16 * tot_cnt) or c_right < max(22.0, 0.16 * tot_cnt):
                continue
            m_left = float(cum_r[bi]) / c_left
            m_right = (tot_r - float(cum_r[bi])) / c_right
            step_jump = abs(m_right - m_left)
            if step_jump < 4.5:
                continue
            between_var = (c_left * c_right / (tot_cnt * tot_cnt)) * (step_jump ** 2)
            local_jump = abs(float(mean_r[bi + 1]) - float(mean_r[bi])) if (valid[bi] and valid[bi + 1]) else 0.0
            sc = math.sqrt(between_var) * 2.2 + local_jump * 0.7
            if sc > loc_split_sc and step_jump >= 5.0:
                s_center = s_min + (bi + 1.0) * bin_w
                loc_split_sc = sc
                loc_split = (sc, theta, s_center, step_jump)

        return loc_ridge, loc_split

    # Coarse sweep every 2.5 degrees (tight enough that 50px thin ridges never smear across bins!)
    for k_deg in range(72):
        th = math.radians(k_deg * 2.5)
        lr, ls = scan_angle(th)
        if lr is not None and lr[0] > best_ridge_score:
            best_ridge_score = lr[0]
            best_ridge_params = lr
        if ls is not None and ls[0] > best_split_score:
            best_split_score = ls[0]
            best_split_params = ls

    # Prefer sharp thin crystal ridge when strongly detected; otherwise step crease
    chosen = best_ridge_params if best_ridge_params is not None and best_ridge_score >= 0.55 * best_split_score else best_split_params
    if chosen is None:
        return None

    is_ridge_primary = chosen is best_ridge_params
    # Fine angular refinement (±2.5 deg at 0.5 deg steps)
    center_deg = math.degrees(chosen[1])
    best_sc = chosen[0]
    for off in range(-5, 6):
        th = math.radians(center_deg + 0.5 * off)
        lr, ls = scan_angle(th)
        cand_c = lr if is_ridge_primary else ls
        if cand_c is not None and cand_c[0] > best_sc:
            best_sc = cand_c[0]
            chosen = cand_c

    _, theta, s0, _ = chosen
    tx, ty = math.cos(theta), math.sin(theta)
    nx, ny = -ty, tx
    s = xs_f * nx + ys_f * ny
    t = xs_f * tx + ys_f * ty

    # Measure exact ridge strip properties at tight |s - s0| <= 0.95 px (avoids diluting 1.5px ridge!)
    strip = np.abs(s - s0) <= 0.95
    flank_m = (np.abs(s - s0) >= 2.8) & (np.abs(s - s0) <= 6.5)
    if int(np.count_nonzero(flank_m)) < 8:
        flank_m = (np.abs(s - s0) >= 2.0) & (np.abs(s - s0) <= 5.5)
    if int(np.count_nonzero(strip)) < 4 or int(np.count_nonzero(flank_m)) < 8:
        ridge_delta_l = 0.0
        ridge_rgb_delta = np.zeros(3, dtype=np.float64)
        ridge_width = 1.5
        p1 = (0.0, 0.0)
        p2 = (0.0, 0.0)
        length = 0.0
        chord_ratio = 0.0
    else:
        flank_l = float(np.median(res_l[flank_m]))
        flank_rgb = np.median(res_rgb[flank_m], axis=0)
        # Use mean inside tight 1.9px strip so narrow crystal ridges aren't crushed to 0 by median!
        ridge_delta_l = float(np.mean(res_l[strip]) - flank_l)
        ridge_rgb_delta = np.mean(res_rgb[strip], axis=0) - flank_rgb

        # Estimate FWHM stroke width from cross-sectional residual profile
        if abs(ridge_delta_l) >= 4.5:
            sign_r = 1.0 if ridge_delta_l > 0 else -1.0
            half_band = (np.abs(s - s0) <= 3.2) & ((res_l - flank_l) * sign_r >= 0.42 * abs(ridge_delta_l))
            if int(np.count_nonzero(half_band)) >= 4:
                s_spread = float(np.percentile(s[half_band], 85) - np.percentile(s[half_band], 15))
                ridge_width = float(np.clip(s_spread * 1.15, 1.0, 2.8))
            else:
                ridge_width = 1.4
        else:
            ridge_width = 1.4

        # Compute clipped endpoints along full mask chord
        full_strip = np.abs((mxs_f * nx + mys_f * ny) - s0) <= 1.5
        if np.any(full_strip):
            mt = mxs_f[full_strip] * tx + mys_f[full_strip] * ty
            t0, t1 = float(mt.min()) - 1.5, float(mt.max()) + 1.5
            if abs(ridge_delta_l) >= 4.5:
                sign_r = 1.0 if ridge_delta_l > 0 else -1.0
                al = strip & ((res_l - flank_l) * sign_r >= max(2.8, 0.35 * abs(ridge_delta_l)))
                if int(np.count_nonzero(al)) >= 4:
                    al_len = float(t[al].max() - t[al].min())
                    chord_len = max(1.0, float(mt.max() - mt.min()))
                    chord_ratio = min(1.0, al_len / chord_len)
                    if chord_ratio < 0.78:
                        t0 = float(t[al].min()) - 2.0
                        t1 = float(t[al].max()) + 2.0
                else:
                    chord_ratio = 0.0
            else:
                chord_ratio = 1.0
            p1 = (s0 * nx + t0 * tx, s0 * ny + t0 * ty)
            p2 = (s0 * nx + t1 * tx, s0 * ny + t1 * ty)
            length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        else:
            p1, p2, length, chord_ratio = (0.0, 0.0), (0.0, 0.0), 0.0, 0.0

    # Evaluate exact 2-halfplane planar split gain
    h_neg = s < (s0 - 0.8)
    h_pos = s > (s0 + 0.8)
    split_mae_gain = 0.0
    split_score = 0.0
    side_delta_l = 0.0
    if int(np.count_nonzero(h_neg)) >= 20 and int(np.count_nonzero(h_pos)) >= 20:
        base_mae_pure = float(np.mean(np.abs(orig_rgb - pred_rgb)))
        _, pred_n, _, _ = _robust_rgb_plane_fit(xs_f[h_neg], ys_f[h_neg], orig_rgb[h_neg], iters=2)
        _, pred_p, _, _ = _robust_rgb_plane_fit(xs_f[h_pos], ys_f[h_pos], orig_rgb[h_pos], iters=2)
        # Compute combined MAE on non-ridge interior pixels
        comb_err = np.concatenate([np.abs(orig_rgb[h_neg] - pred_n), np.abs(orig_rgb[h_pos] - pred_p)], axis=0)
        split_mae = float(np.mean(comb_err))
        base_subset_err = np.concatenate([np.abs(orig_rgb[h_neg] - pred_rgb[h_neg]), np.abs(orig_rgb[h_pos] - pred_rgb[h_pos])], axis=0)
        base_sub_mae = float(np.mean(base_subset_err))
        split_mae_gain = max(0.0, base_sub_mae - split_mae)
        split_score = split_mae_gain / max(base_mae_pure, 1.0)
        # Measure luminance step right across the crease (±1..6 px)
        near_neg = (s >= s0 - 6.0) & (s < s0 - 1.2)
        near_pos = (s > s0 + 1.2) & (s <= s0 + 6.0)
        if int(np.count_nonzero(near_neg)) >= 6 and int(np.count_nonzero(near_pos)) >= 6:
            side_delta_l = abs(
                float(np.median(rgb_luma(orig_rgb[near_pos])))
                - float(np.median(rgb_luma(orig_rgb[near_neg])))
            )

    if abs(ridge_delta_l) < 4.5 and split_mae_gain < 0.70:
        return None

    return _RidgeCandidate(
        theta=theta,
        nx=nx,
        ny=ny,
        s0=s0,
        p1=p1,
        p2=p2,
        length=length,
        chord_ratio=chord_ratio,
        ridge_delta_l=ridge_delta_l,
        ridge_rgb_delta=ridge_rgb_delta,
        ridge_width=ridge_width,
        split_score=split_score,
        split_mae_gain=split_mae_gain,
        side_delta_l=side_delta_l,
    )


def _halfplane_polygon_points(
    bbox: tuple[int, int, int, int],
    nx: float,
    ny: float,
    s0_local: float,
    keep_positive: bool = True,
) -> list[tuple[float, float]]:
    """Clip an expanded bbox rectangle against half-plane n · (x_loc, y_loc) >= s0_local
    using exact Sutherland-Hodgman polygon clipping; return world coordinates.
    """
    x0, y0, x1, y1 = bbox
    bw, bh = float(x1 - x0), float(y1 - y0)
    pad = 4.0
    poly = [
        (-pad, -pad),
        (bw + pad, -pad),
        (bw + pad, bh + pad),
        (-pad, bh + pad),
    ]
    sign = 1.0 if keep_positive else -1.0

    def inside(pt: tuple[float, float]) -> float:
        return sign * ((pt[0] * nx + pt[1] * ny) - s0_local)

    out: list[tuple[float, float]] = []
    m = len(poly)
    for i in range(m):
        a = poly[i]
        b = poly[(i + 1) % m]
        fa = inside(a)
        fb = inside(b)
        if fa >= 0.0:
            out.append(a)
            if fb < 0.0:
                t = fa / max(fa - fb, 1e-9)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        elif fb >= 0.0:
            t = fa / min(fa - fb, -1e-9)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))

    return [(x0 + p[0], y0 + p[1]) for p in out]


# ---------------------------------------------------------------------------
# Route C Internal Primitives: Extrema-Locked Metallic Non-Monotonic Fitter
# ---------------------------------------------------------------------------


def _metallic_profile_stats(
    t_vals: np.ndarray, rgb_vals: np.ndarray, n_bins: int = 32
) -> dict[str, Any]:
    """Extract binned 1D luminance profile along t in [0, 1] and measure metallic non-monotonicity."""
    if t_vals.size < 16:
        return {
            "bin_t": np.array([0.0, 1.0]),
            "bin_lum": np.array([128.0, 128.0]),
            "bin_rgb": np.array([[128.0, 128.0, 128.0], [128.0, 128.0, 128.0]]),
            "bin_cnt": np.array([1.0, 1.0]),
            "non_monotonic_ratio": 1.0,
            "rim_rebound": 0.0,
            "extrema_count": 0,
            "peaks": [],
            "troughs": [],
            "specular_sharpness": 0.0,
        }
    t_clip = np.clip(t_vals, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bidx = np.clip(np.searchsorted(edges, t_clip, side="right") - 1, 0, n_bins - 1)
    bin_rgb = np.zeros((n_bins, 3), dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    for ch in range(3):
        np.add.at(bin_rgb[:, ch], bidx, rgb_vals[:, ch])
    np.add.at(bin_cnt, bidx, 1.0)
    valid = bin_cnt >= 2
    if int(np.count_nonzero(valid)) < 4:
        valid = bin_cnt > 0
    for ch in range(3):
        bin_rgb[valid, ch] /= bin_cnt[valid]
        bin_rgb[:, ch] = np.interp(centers, centers[valid], bin_rgb[valid, ch])

    lum = rgb_luma(bin_rgb)
    # Very gentle 3-tap smoothing only for extrema detection (preserves sharp peaks!)
    lum_s = lum.copy()
    if n_bins >= 5:
        lum_s[1:-1] = 0.2 * lum[:-2] + 0.6 * lum[1:-1] + 0.2 * lum[2:]

    # Total variation vs end-to-end span
    tv = float(np.sum(np.abs(np.diff(lum_s))))
    end_diff = abs(float(lum_s[-1] - lum_s[0]))
    non_monotonic_ratio = tv / max(end_diff, 12.0)

    # Detect interior local peaks & dark troughs with prominence >= 7.5 luma units
    peaks: list[tuple[float, float]] = []
    troughs: list[tuple[float, float]] = []
    min_prom = 7.5
    for i in range(1, n_bins - 1):
        if lum_s[i] >= lum_s[i - 1] and lum_s[i] >= lum_s[i + 1]:
            left_min = float(np.min(lum_s[max(0, i - 6) : i + 1]))
            right_min = float(np.min(lum_s[i : min(n_bins, i + 7)]))
            prom = float(lum_s[i]) - max(left_min, right_min)
            if prom >= min_prom:
                peaks.append((float(centers[i]), prom))
        if lum_s[i] <= lum_s[i - 1] and lum_s[i] <= lum_s[i + 1]:
            left_max = float(np.max(lum_s[max(0, i - 6) : i + 1]))
            right_max = float(np.max(lum_s[i : min(n_bins, i + 7)]))
            prom = min(left_max, right_max) - float(lum_s[i])
            if prom >= min_prom:
                troughs.append((float(centers[i]), prom))

    # Rim / horizon bounce rebound: dark trough followed by brightness rebound toward end
    min_i = int(np.argmin(lum_s))
    rebound_right = float(np.max(lum_s[min_i:]) - lum_s[min_i]) if min_i < n_bins - 1 else 0.0
    rebound_left = float(np.max(lum_s[: min_i + 1]) - lum_s[min_i]) if min_i > 0 else 0.0
    # True rim bounce occurs when BOTH sides of the dark trough are brighter (non-monotonic dip!)
    rim_rebound = min(rebound_left, rebound_right)

    # Specular peak sharpness: max second-difference drop near brightest peak
    d2 = np.diff(lum_s, n=2) if n_bins >= 4 else np.array([0.0])
    peak_i = int(np.argmax(lum_s))
    win = slice(max(0, peak_i - 2), min(d2.size, peak_i + 3))
    spec_curv = float(np.max(-d2[win])) if d2[win].size else 0.0
    specular_sharpness = float(min(1.0, spec_curv / 35.0))

    return {
        "bin_t": centers,
        "bin_lum": lum,
        "bin_rgb": bin_rgb,
        "bin_cnt": bin_cnt,
        "non_monotonic_ratio": float(non_monotonic_ratio),
        "rim_rebound": float(rim_rebound),
        "extrema_count": len(peaks) + len(troughs),
        "peaks": peaks,
        "troughs": troughs,
        "specular_sharpness": specular_sharpness,
    }


def fit_metallic_stops_oklab(
    t_vals: np.ndarray,
    rgb_vals: np.ndarray,
    n_stops: int = 8,
    weights: np.ndarray | None = None,
    refine_knots: bool = True,
) -> tuple[GradientStop, ...]:
    """Extrema-locked non-monotonic multi-stop OKLab gradient fitter for metals.

    Unlike generic diffuse fitters (`suppress_dips=True`), this explicitly LOCKS
    knots at specular peaks, deep dark horizon troughs, and steep shoulder
    inflections, preserves full dynamic range (p0.2..p99.8), and refines knot
    positions to minimize perceptual OKLab ΔE.
    """
    n_stops = max(3, min(12, int(n_stops)))
    t = np.clip(np.asarray(t_vals, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(rgb_vals, dtype=np.float64).reshape(-1, 3)
    if t.size < 8:
        return fit_stops_lsq(t, y, np.linspace(0.0, 1.0, max(2, min(n_stops, 4))), suppress_dips=False)

    w = np.ones(t.size, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    if float(np.sum(w)) <= 1e-9:
        w = np.ones(t.size, dtype=np.float64)

    # 1. Detect metallic peaks & dark horizon troughs
    prof = _metallic_profile_stats(t, y, n_bins=48)
    locked: list[float] = [0.0, 1.0]
    extrema = sorted(prof["peaks"] + prof["troughs"], key=lambda kv: kv[1], reverse=True)
    for pos, _prom in extrema:
        if len(locked) >= n_stops - 1:
            break
        if all(abs(pos - k) >= 0.045 for k in locked):
            locked.append(float(np.clip(pos, 0.03, 0.97)))

    # Robust wide data bounds (p0.2..p99.8) so razor-sharp specular white & deep troughs are NEVER clipped!
    lo = np.percentile(y, 0.2, axis=0) - 3.0
    hi = np.percentile(y, 99.8, axis=0) + 3.0
    lo = np.maximum(0.0, lo)
    hi = np.minimum(255.0, hi)

    def solve_colors(offs: np.ndarray) -> np.ndarray:
        k = offs.size
        idx = np.clip(np.searchsorted(offs, t, side="right") - 1, 0, k - 2)
        denom = np.maximum(offs[idx + 1] - offs[idx], 1e-6)
        alpha = np.clip((t - offs[idx]) / denom, 0.0, 1.0)

        A = np.zeros((k, k), dtype=np.float64)
        b = np.zeros((k, 3), dtype=np.float64)
        w0 = w * (1.0 - alpha)
        w1 = w * alpha
        np.add.at(A, (idx, idx), w0 * (1.0 - alpha))
        np.add.at(A, (idx + 1, idx + 1), w1 * alpha)
        cross = w0 * alpha
        np.add.at(A, (idx, idx + 1), cross)
        np.add.at(A, (idx + 1, idx), cross)
        for ch in range(3):
            np.add.at(b[:, ch], idx, w0 * y[:, ch])
            np.add.at(b[:, ch], idx + 1, w1 * y[:, ch])

        # Ultra-light ridge ONLY for numerical stability on empty/sparse bins (ZERO dip smoothing!)
        scale = float(np.sum(w)) / max(k, 1)
        mean_rgb = np.average(y, axis=0, weights=w)
        A += (1.5e-3 * scale) * np.eye(k)
        b += (1.5e-3 * scale) * mean_rgb[None, :]
        # Tiny 2nd-diff reg only where local bin support is very weak
        if k >= 3:
            diag = np.diag(A)
            D2 = np.zeros((k - 2, k), dtype=np.float64)
            for i in range(k - 2):
                # Exempt well-supported extrema knots from smoothing!
                reg_w = 1.5e-3 if diag[i + 1] < 0.08 * scale else 2e-4
                sw_r = math.sqrt(reg_w * scale)
                D2[i, i] = sw_r
                D2[i, i + 1] = -2.0 * sw_r
                D2[i, i + 2] = sw_r
            A += D2.T @ D2

        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        return np.clip(sol, lo[None, :], hi[None, :])

    # 2. Greedy max-OKLab-error knot insertion (locks onto sharp metallic elbows & steep shoulders!)
    bin_t = prof["bin_t"]
    bin_rgb = prof["bin_rgb"]
    bin_cnt = prof["bin_cnt"]
    bin_lab = rgb_to_oklab(bin_rgb)
    valid_bins = bin_cnt >= 1.0

    knots = np.array(sorted(locked), dtype=np.float64)
    knots[0] = 0.0
    knots[-1] = 1.0
    sol = solve_colors(knots)

    while knots.size < n_stops:
        pred_b = np.empty_like(bin_rgb)
        for ch in range(3):
            pred_b[:, ch] = np.interp(bin_t, knots, sol[:, ch])
        err_b = np.linalg.norm(rgb_to_oklab(pred_b) - bin_lab, axis=1)
        # Mask out bins too close to existing knots or empty
        ok = valid_bins.copy()
        for kv in knots:
            ok &= np.abs(bin_t - kv) >= 0.038
        if not np.any(ok):
            break
        err_masked = np.where(ok, err_b, -1.0)
        best_bi = int(np.argmax(err_masked))
        if err_masked[best_bi] < 0.004:
            break
        new_k = float(np.clip(bin_t[best_bi], 0.025, 0.975))
        knots = np.sort(np.append(knots, new_k))
        sol = solve_colors(knots)

    # 3. Fast coordinate-descent OKLab knot refinement
    if refine_knots and knots.size >= 4:
        # Subsample pixels for fast OKLab loss during knot refinement
        if t.size > 1500:
            sub = np.linspace(0, t.size - 1, 1500, dtype=np.int32)
            t_ev, y_ev, w_ev = t[sub], y[sub], w[sub]
        else:
            t_ev, y_ev, w_ev = t, y, w
        lab_ev = rgb_to_oklab(y_ev)

        def eval_oklab_loss(offs: np.ndarray, cols: np.ndarray) -> float:
            pred = np.empty_like(y_ev)
            for ch in range(3):
                pred[:, ch] = np.interp(t_ev, offs, cols[:, ch])
            d = rgb_to_oklab(pred) - lab_ev
            de = np.sqrt(np.sum(d * d, axis=1))
            return float(np.average(de, weights=w_ev))

        cur_loss = eval_oklab_loss(knots, sol)
        for step in (0.030, 0.014):
            improved = False
            for i in range(1, knots.size - 1):
                lo_k = knots[i - 1] + 0.025
                hi_k = knots[i + 1] - 0.025
                if hi_k <= lo_k:
                    continue
                for delta in (-step, step):
                    cand_k = float(np.clip(knots[i] + delta, lo_k, hi_k))
                    if abs(cand_k - knots[i]) < 1e-4:
                        continue
                    trial = knots.copy()
                    trial[i] = cand_k
                    trial_sol = solve_colors(trial)
                    loss = eval_oklab_loss(trial, trial_sol)
                    if loss < cur_loss - 1e-4:
                        knots = trial
                        sol = trial_sol
                        cur_loss = loss
                        improved = True
                        break
            if not improved:
                break

    stops = tuple(
        GradientStop(offset=round(float(knots[i]), 4), color=_clamp_rgb(sol[i]), opacity=1.0)
        for i in range(knots.size)
    )
    # Gentle deduplication only for virtually identical stops (tight 0.45 ΔE threshold!)
    return simplify_stops(stops, max_de_err=0.45, min_stops=min(4, len(stops)))


# ---------------------------------------------------------------------------
# Feature Extraction & Optical Classifier
# ---------------------------------------------------------------------------


def _eval_radial_fit_quick(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Fast non-centered radial shading probe from brightest interior peak."""
    lum = rgb_luma(rgb)
    # Specular pole: weighted centroid of top 3% brightest pure pixels
    thr = float(np.percentile(lum, 96.5))
    top = lum >= thr
    fx = float(np.mean(xs[top])) if np.any(top) else float(np.mean(xs))
    fy = float(np.mean(ys[top])) if np.any(top) else float(np.mean(ys))
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    r = max(2.0, float(np.percentile(np.hypot(xs - cx, ys - cy), 98.5)))
    # Clamp focal inside 0.80 * r
    dx, dy = fx - cx, fy - cy
    dist = math.hypot(dx, dy)
    if dist > 0.80 * r and dist > 1e-6:
        s = (0.80 * r) / dist
        fx, fy = cx + dx * s, cy + dy * s

    vx, vy = cx - fx, cy - fy
    px, py = xs - fx, ys - fy
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        t = np.clip(np.hypot(px, py) / r, 0.0, 1.0)
    else:
        a = max(r * r - (vx * vx + vy * vy), 1e-6)
        b = px * vx + py * vy
        c = px * px + py * py
        t = np.clip((-b + np.sqrt(np.maximum(0.0, b * b + a * c))) / a, 0.0, 1.0)

    stops = fit_metallic_stops_oklab(t, rgb, n_stops=7, refine_knots=False)
    pred, _ = eval_stops_srgb(t, stops)
    mae = float(np.mean(np.abs(rgb - pred)))
    return mae, t, {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "r": r}


def _glass_fresnel_probes(
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute (fresnel_u_score, fresnel_radial_score, interior_transmission, specular_streak_score)."""
    ys, xs = np.where(pure)
    if xs.size < 40:
        return 0.0, 0.0, 0.0, 0.0

    rgb = patch[ys, xs]
    lum = rgb_luma(rgb)
    lab = rgb_to_oklab(rgb)
    chroma = np.hypot(lab[:, 1], lab[:, 2])

    c, e_maj, e_min, hmaj, hmin = _pca_frame(mask)
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]) - c[None, :]
    # Transverse coordinate u in [-1, 1] along minor axis, and also check major axis
    # (wide short glass cylinder sections like dry beaker wall have walls at major-axis ends!)
    best_u_score = 0.0
    best_u_vals = np.zeros(xs.size, dtype=np.float64)
    for axis, half_len in ((e_min, hmin), (e_maj, hmaj)):
        if half_len < 6.0:
            continue
        u = np.clip((pts @ axis) / max(half_len, 1.0), -1.0, 1.0)
        # True Schlick grazing Fresnel zone is |u| >= 0.80 (where (1 - cosθ)^5 actually ramps up!);
        # specular white reflection streaks often sit just inside around |u| ≈ 0.65..0.80, so
        # evaluate grazing rims on [0.80, 0.99] using robust quantiles (immune to adjacent white streaks!).
        left_m = (u <= -0.80) & (u >= -0.995)
        right_m = (u >= 0.80) & (u <= 0.995)
        if int(np.count_nonzero(left_m)) < 5 or int(np.count_nonzero(right_m)) < 5:
            left_m = (u <= -0.70) & (u >= -0.995)
            right_m = (u >= 0.70) & (u <= 0.995)
        mid_m = np.abs(u) <= 0.45
        if int(np.count_nonzero(left_m)) < 5 or int(np.count_nonzero(right_m)) < 5 or int(np.count_nonzero(mid_m)) < 10:
            continue
        l_mid = float(np.median(lum[mid_m]))
        # Use p30 luma / p70 chroma on rims so a narrow bright specular streak inside the wall doesn't mask Fresnel rim tint
        l_left = float(np.percentile(lum[left_m], 35.0))
        l_right = float(np.percentile(lum[right_m], 35.0))
        l_left_hi = float(np.percentile(lum[left_m], 75.0))
        l_right_hi = float(np.percentile(lum[right_m], 75.0))
        c_mid = float(np.median(chroma[mid_m]))
        c_left = float(np.percentile(chroma[left_m], 70.0))
        c_right = float(np.percentile(chroma[right_m], 70.0))

        # Symmetric Fresnel U-shape: BOTH rims differ from center in the SAME direction!
        dl_l = l_mid - l_left
        dl_r = l_mid - l_right
        dc_l = c_left - c_mid
        dc_r = c_right - c_mid
        # Case 1: Light-canvas translucent glass (clear bright center, darker/tinted grazing rims)
        sym_dark_rim = min(dl_l, dl_r)
        sym_chroma_rim = min(dc_l, dc_r)
        # Case 2: Dark-canvas glass (dark interior, bright grazing Fresnel rims on both sides)
        sym_bright_rim = min(l_left_hi - l_mid, l_right_hi - l_mid)

        # Also check that center interior is relatively flat / clear compared to edge steepness
        mid_iqr = float(np.percentile(lum[mid_m], 75) - np.percentile(lum[mid_m], 25))
        rim_drop = max(sym_dark_rim, sym_bright_rim)
        flatness_bonus = 1.0 if mid_iqr < max(18.0, 0.75 * rim_drop) else 0.60

        # Penalize strongly asymmetric side-lit cylinders (where one rim is bright and other is dark)
        u_sc = 0.0
        if sym_dark_rim > 4.0 or (sym_dark_rim > 1.5 and sym_chroma_rim > 0.012):
            u_sc = min(1.0, (max(0.0, sym_dark_rim) / 26.0 + max(0.0, sym_chroma_rim) / 0.050) * 0.72) * flatness_bonus
        elif sym_bright_rim > 7.0:
            u_sc = min(1.0, (sym_bright_rim / 32.0)) * flatness_bonus
        if u_sc > best_u_score:
            best_u_score = u_sc
            best_u_vals = u

    # Radial Fresnel bowl score using distance transform (works for arbitrary curved glass!)
    dist_map = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_d = float(dist_map.max())
    fresnel_radial_score = 0.0
    if max_d >= 4.0:
        d_pure = dist_map[ys, xs] / max_d  # 1 at center, 0 at edge
        inner_m = d_pure >= 0.52
        outer_m = (d_pure >= 0.08) & (d_pure <= 0.32)
        if int(np.count_nonzero(inner_m)) >= 12 and int(np.count_nonzero(outer_m)) >= 12:
            # Verify symmetry across at least 3 of 4 angular quadrants on the outer ring!
            ang = np.arctan2(pts[:, 1], pts[:, 0])
            l_in = float(np.median(lum[inner_m]))
            c_in = float(np.median(chroma[inner_m]))
            q_dl: list[float] = []
            q_dc: list[float] = []
            for q in range(4):
                lo_a = -math.pi + q * 0.5 * math.pi
                hi_a = lo_a + 0.5 * math.pi
                qm = outer_m & (ang >= lo_a) & (ang < hi_a)
                if int(np.count_nonzero(qm)) >= 4:
                    q_dl.append(l_in - float(np.median(lum[qm])))
                    q_dc.append(float(np.median(chroma[qm])) - c_in)
            if len(q_dl) >= 3:
                pos_dark = sum(1 for v in q_dl if v > 5.0)
                pos_bright = sum(1 for v in q_dl if v < -7.0)
                if pos_dark >= 3:
                    med_dl = float(np.median(q_dl))
                    med_dc = float(np.median(q_dc))
                    fresnel_radial_score = min(1.0, (med_dl / 34.0 + max(0.0, med_dc) / 0.065) * 0.65)
                elif pos_bright >= 3:
                    fresnel_radial_score = min(1.0, (-float(np.median(q_dl))) / 36.0)

    # Interior transmission score: bright clear or pale-tinted low-chroma core
    center_m = (dist_map[ys, xs] / max(max_d, 1.0)) >= 0.45 if max_d >= 2.0 else np.ones(xs.size, dtype=bool)
    l_core = float(np.median(lum[center_m])) if np.any(center_m) else float(np.median(lum))
    c_core = float(np.median(chroma[center_m])) if np.any(center_m) else float(np.median(chroma))
    # High transmission on light canvas: bright core + low chroma
    trans_light = max(0.0, (l_core - 165.0) / 85.0) * max(0.0, 1.0 - c_core / 0.14)
    # Dark-canvas glass transmission: very dark low-chroma core with bright Fresnel rim
    trans_dark = max(0.0, (80.0 - l_core) / 70.0) * max(0.0, 1.0 - c_core / 0.10) if max(best_u_score, fresnel_radial_score) > 0.3 else 0.0
    interior_transmission = float(np.clip(max(trans_light, trans_dark), 0.0, 1.0))

    # Crisp specular reflection streak score: narrow elongated bright low-chroma peaks inside pure
    bh, bw = mask.shape
    lum_img = rgb_luma(patch)
    chroma_img = np.hypot(rgb_to_oklab(patch)[..., 1], rgb_to_oklab(patch)[..., 2])
    med_l = float(np.median(lum))
    bright_thr = max(218.0, min(249.0, med_l + 9.0))
    streak_cand = pure & (lum_img >= bright_thr) & (chroma_img <= 0.045)
    # Exclude huge uniform white centers (>38% of pure area is background/clear interior, not a streak!)
    streak_frac = float(np.count_nonzero(streak_cand)) / max(float(xs.size), 1.0)
    specular_streak_score = 0.0
    if 0.006 <= streak_frac <= 0.36:
        n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(streak_cand.astype(np.uint8))
        best_s = 0.0
        for ci in range(1, n_cc):
            a_cc = int(stats[ci, cv2.CC_STAT_AREA])
            if a_cc < 6:
                continue
            cc_m = cc_lab == ci
            cy_cc, cx_cc = np.where(cc_m)
            if cx_cc.size < 6:
                continue
            pts_cc = np.column_stack([cx_cc.astype(np.float64), cy_cc.astype(np.float64)])
            _, _, _, maj_cc, min_cc = _pca_frame(cc_m)
            elong = maj_cc / max(min_cc, 0.8)
            contrast_cc = float(np.mean(lum_img[cc_m])) - med_l
            if elong >= 2.1 and contrast_cc >= 5.0:
                sc = min(1.0, (elong - 1.5) / 5.0) * min(1.0, contrast_cc / 20.0)
                best_s = max(best_s, sc)
        specular_streak_score = float(best_s)

    return float(best_u_score), float(fresnel_radial_score), interior_transmission, specular_streak_score


def extract_optical_features(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> OpticalFeatures:
    """Compute comprehensive geometric, photometric, and physical optical features."""
    patch, mask, pure = _get_patch_and_masks(region, orig_rgb)
    geo = _mask_geometry_metrics(mask, region.area, region.perimeter)

    ys, xs = np.where(pure)
    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    rgb = patch[ys, xs]

    if rgb.size == 0:
        return OpticalFeatures(
            area=region.area,
            perimeter=region.perimeter,
            solidity=geo["solidity"],
            circularity=geo["circularity"],
            aspect_ratio=geo["aspect_ratio"],
            poly_verts=geo["poly_verts"],
            poly_iou=geo["poly_iou"],
            corner_sharpness=geo["corner_sharpness"],
            sharp_corner_count=geo["sharp_corner_count"],
            straight_edge_ratio=geo["straight_edge_ratio"],
            luma_min=0.0,
            luma_max=0.0,
            luma_span=0.0,
            luma_p02=0.0,
            luma_p50=0.0,
            luma_p98=0.0,
            chroma_median=0.0,
            chroma_p90=0.0,
            chroma_at_brightest=0.0,
            planar_r2=0.0,
            planar_mae=0.0,
            best_1d_mae=0.0,
            radial_mae=0.0,
            ridge_contrast=0.0,
            subfacet_mae_gain=0.0,
            fresnel_u_score=0.0,
            fresnel_radial_score=0.0,
            interior_transmission=0.0,
            specular_streak_score=0.0,
            non_monotonic_ratio=1.0,
            rim_rebound=0.0,
            extrema_count=0,
            specular_sharpness=0.0,
            achromatic_chrome_score=0.0,
        )

    lum = rgb_luma(rgb)
    lab = rgb_to_oklab(rgb)
    chroma = np.hypot(lab[:, 1], lab[:, 2])

    l_p02, l_p50, l_p98 = (float(v) for v in np.percentile(lum, [2.0, 50.0, 98.0]))
    l_span = l_p98 - l_p02
    c_med = float(np.median(chroma))
    c_p90 = float(np.percentile(chroma, 90.0))
    bright_m = lum >= max(l_p98 - 5.0, float(np.percentile(lum, 92.0)))
    c_bright = float(np.median(chroma[bright_m])) if np.any(bright_m) else c_med

    # Planar RGB fit
    coef, pred_pure, planar_r2, planar_mae = _robust_rgb_plane_fit(xs_f, ys_f, rgb, iters=3)
    bh, bw = mask.shape
    gx, gy = np.meshgrid(np.arange(bw, dtype=np.float64), np.arange(bh, dtype=np.float64))
    pred_full = np.clip(
        gx[..., None] * coef[0, :] + gy[..., None] * coef[1, :] + coef[2, :],
        0.0,
        255.0,
    )

    # Crystal ridge probe (check p98.5 so thin 1.5px crystal ridges aren't missed!)
    ridge_contrast = 0.0
    subfacet_mae_gain = 0.0
    if xs.size >= 50 and (geo["sharp_corner_count"] >= 2 or geo["poly_verts"] <= 14) and float(np.percentile(np.abs(lum - rgb_luma(pred_pure)), 98.5)) >= 4.5:
        rc = _detect_internal_crystal_ridge(patch, mask, pure, pred_full)
        if rc is not None:
            ridge_contrast = abs(rc.ridge_delta_l)
            subfacet_mae_gain = rc.split_mae_gain

    # Optimal 1D linear axis & radial probe
    (ux, uy), lin_1d_mae = _best_1d_linear_axis(xs_f, ys_f, rgb)
    proj = xs_f * ux + ys_f * uy
    t_lin = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
    prof_lin = _metallic_profile_stats(t_lin, rgb, n_bins=28)

    rad_mae, t_rad, _ = _eval_radial_fit_quick(xs_f, ys_f, rgb)
    prof_rad = _metallic_profile_stats(t_rad, rgb, n_bins=28)

    # Pick whichever profile matches the region's geometry better for metallic stats
    if rad_mae < lin_1d_mae * 0.96 or (geo["circularity"] >= 0.72 and rad_mae <= lin_1d_mae * 1.15):
        best_prof = prof_rad
        best_1d_mae = min(lin_1d_mae, rad_mae)
    else:
        best_prof = prof_lin
        best_1d_mae = min(lin_1d_mae, rad_mae)

    # Glass Fresnel probes
    f_u, f_rad, trans, streak_sc = _glass_fresnel_probes(patch, mask, pure)

    # Achromatic chrome/silver/carbon metallic indicator
    achromatic_chrome = 0.0
    if c_med < 0.032 and l_span >= 65.0 and l_p98 >= 190.0:
        achromatic_chrome = float(
            min(1.0, (1.0 - c_med / 0.035) * min(1.0, (l_span - 50.0) / 85.0) * min(1.0, (l_p98 - 170.0) / 65.0))
        )

    return OpticalFeatures(
        area=int(region.area),
        perimeter=float(region.perimeter),
        solidity=float(geo["solidity"]),
        circularity=float(geo["circularity"]),
        aspect_ratio=float(geo["aspect_ratio"]),
        poly_verts=int(geo["poly_verts"]),
        poly_iou=float(geo["poly_iou"]),
        corner_sharpness=float(geo["corner_sharpness"]),
        sharp_corner_count=int(geo["sharp_corner_count"]),
        straight_edge_ratio=float(geo["straight_edge_ratio"]),
        luma_min=float(lum.min()),
        luma_max=float(lum.max()),
        luma_span=float(l_span),
        luma_p02=l_p02,
        luma_p50=l_p50,
        luma_p98=l_p98,
        chroma_median=c_med,
        chroma_p90=c_p90,
        chroma_at_brightest=c_bright,
        planar_r2=float(planar_r2),
        planar_mae=float(planar_mae),
        best_1d_mae=float(best_1d_mae),
        radial_mae=float(rad_mae),
        ridge_contrast=float(ridge_contrast),
        subfacet_mae_gain=float(subfacet_mae_gain),
        fresnel_u_score=float(f_u),
        fresnel_radial_score=float(f_rad),
        interior_transmission=float(trans),
        specular_streak_score=float(streak_sc),
        non_monotonic_ratio=float(best_prof["non_monotonic_ratio"]),
        rim_rebound=float(best_prof["rim_rebound"]),
        extrema_count=int(best_prof["extrema_count"]),
        specular_sharpness=float(best_prof["specular_sharpness"]),
        achromatic_chrome_score=float(achromatic_chrome),
    )


def analyze_optical_material(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> OpticalClassification:
    """Classify region into crystal_facet / glass / metal / other with physics-based scores."""
    f = extract_optical_features(region, orig_rgb, context=context)

    # Guard: tiny fragments, strokes/text, or huge pastel canvas backgrounds -> other
    if region.is_stroke_or_text or f.area < 45:
        return OpticalClassification(
            material="other",
            score=0.0,
            sub_scores={"crystal_facet": 0.0, "glass": 0.0, "metal": 0.0},
            features=f,
        )

    canvas_area = (
        float(context.width * context.height)
        if context is not None
        else float(orig_rgb.shape[0] * orig_rgb.shape[1])
    )
    area_frac = float(f.area) / max(canvas_area, 1.0)
    if region.is_background_touching and area_frac > 0.06 and f.luma_span < 45.0:
        return OpticalClassification(
            material="other",
            score=0.0,
            sub_scores={"crystal_facet": 0.0, "glass": 0.0, "metal": 0.0},
            features=f,
        )

    # --- 1. Crystal Planar-Facet Score ---
    # Polygonal crispness: few straight edges + sharp corners + NOT a smooth circle/sphere
    is_circle_like = (
        (f.circularity >= 0.86 and f.corner_sharpness < 0.68)
        or (f.circularity >= 0.90 and f.poly_verts >= 7)
        or (f.circularity >= 0.84 and f.poly_verts >= 7 and f.sharp_corner_count < 3)
    )
    poly_geom = 0.0
    if not is_circle_like and 3 <= f.poly_verts <= 14:
        vert_score = 1.0 if f.poly_verts <= 6 else max(0.45, 1.0 - (f.poly_verts - 6) * 0.07)
        sharp_bonus = min(1.0, f.sharp_corner_count / 3.0) * f.corner_sharpness
        iou_score = max(0.0, (f.poly_iou - 0.80) / 0.18)
        straight_score = max(0.0, (f.straight_edge_ratio - 0.72) / 0.25)
        sol_bonus = 0.85 + 0.15 * min(1.0, f.solidity / 0.90)
        poly_geom = min(1.0, (0.35 * vert_score + 0.30 * sharp_bonus + 0.20 * iou_score + 0.15 * straight_score) * sol_bonus)

    # Smooth continuous photometric planarity (handles high-R2 gradients, low-contrast flat-ish facets, & weak-ridge splits!)
    mae_planarity = float(np.clip(1.0 - (f.planar_mae - 1.5) / 6.0, 0.0, 1.0)) if f.luma_span >= 3.5 else 0.35
    r2_planarity = float(np.clip((f.planar_r2 - 0.55) / 0.38, 0.0, 1.0)) if f.planar_mae <= 8.5 else 0.0
    ridge_planarity = 0.0
    if f.ridge_contrast >= 4.8 or f.subfacet_mae_gain >= 0.75:
        ridge_planarity = min(1.0, 0.52 + 0.48 * max(min(1.0, f.ridge_contrast / 14.0), min(1.0, f.subfacet_mae_gain / 3.0)))
    planarity_photo = max(mae_planarity, r2_planarity, ridge_planarity)

    # Suppress crystal score on flat/matte neutral-grey UI rectangles or huge boxes
    ui_box_penalty = 1.0
    if f.poly_verts == 4 and f.solidity > 0.96 and f.luma_span < 3.0 and f.ridge_contrast < 4.5:
        ui_box_penalty = 0.35

    # Symmetric U-shaped translucent Fresnel vessels (glass beakers/cuvettes) are glass, NOT planar crystal facets!
    fresnel_glass_damping = 1.0
    if f.fresnel_u_score >= 0.30 and f.interior_transmission >= 0.45:
        fresnel_glass_damping = max(0.25, 1.0 - 0.75 * f.fresnel_u_score * f.interior_transmission)

    crystal_score = float(np.clip(poly_geom * (0.28 + 0.72 * planarity_photo) * ui_box_penalty * fresnel_glass_damping, 0.0, 1.0))

    # --- 2. Glass / Dielectric Fresnel Score ---
    fresnel_core = max(f.fresnel_u_score, 0.92 * f.fresnel_radial_score)
    # Glass needs symmetric Fresnel rim behavior AND either interior transmission or crisp specular streak
    glass_score = 0.0
    if fresnel_core >= 0.18:
        glass_score = (
            0.52 * fresnel_core
            + 0.28 * f.interior_transmission
            + 0.20 * f.specular_streak_score
        )
        # Boost when symmetric Fresnel walls pair with translucent interior OR crisp specular streaks!
        if fresnel_core >= 0.35 and (f.specular_streak_score >= 0.20 or f.interior_transmission >= 0.60):
            glass_score = min(1.0, glass_score + 0.18)
        # Slight penalty if region is strongly metallic-dark or strongly opaque matte
        if f.luma_p50 < 120.0 and f.interior_transmission < 0.25:
            glass_score *= 0.45
    elif f.interior_transmission >= 0.65 and f.specular_streak_score >= 0.45 and f.luma_span >= 18.0:
        glass_score = 0.55 * f.interior_transmission + 0.45 * f.specular_streak_score
    glass_score = float(np.clip(glass_score, 0.0, 1.0))

    # --- 3. Metallic / Glossy Multi-Band Reflection Score ---
    # High dynamic range + bright specular peak + non-monotonic reflection / rebound / chrome signature
    dyn_score = float(np.clip((f.luma_span - 52.0) / 95.0, 0.0, 1.0))
    peak_score = float(np.clip((f.luma_p98 - 195.0) / 52.0, 0.0, 1.0))
    nonmono_score = float(
        np.clip(
            max(
                (f.non_monotonic_ratio - 1.08) / 0.85,
                f.rim_rebound / 24.0,
                min(1.0, f.extrema_count / 3.0) * 0.85,
            ),
            0.0,
            1.0,
        )
    )
    # Desaturated specular tip relative to rich body (classic glossy/metallic sheen!)
    spec_desat = float(np.clip((f.chroma_p90 - f.chroma_at_brightest) / 0.065, 0.0, 1.0))
    # Deep dark reflection trough (L_p02 low while L_p98 very high)
    deep_trough = float(np.clip((135.0 - f.luma_p02) / 85.0, 0.0, 1.0))

    metal_score = 0.0
    if f.luma_span >= 55.0 and f.luma_p98 >= 195.0:
        colored_metal = (
            0.30 * dyn_score
            + 0.22 * peak_score
            + 0.24 * nonmono_score
            + 0.14 * max(spec_desat, f.specular_sharpness)
            + 0.10 * deep_trough
        )
        chrome_metal = 0.45 * f.achromatic_chrome_score + 0.30 * dyn_score + 0.25 * max(nonmono_score, peak_score)
        metal_score = max(colored_metal, chrome_metal)
        # Boost unmistakable multi-band anisotropic metallic reflection (chrome/gold rods & horizon bounce spheres)
        if nonmono_score >= 0.45 and dyn_score >= 0.35 and peak_score >= 0.35:
            metal_score = min(1.0, metal_score + 0.16)
    elif f.luma_span >= 42.0 and f.luma_p98 >= 225.0 and spec_desat >= 0.50 and f.planar_r2 >= 0.55:
        # Glossy metallic ribbon or peptide lobe.
        metal_score = 0.42 + 0.28 * spec_desat + 0.20 * peak_score

    # If the shape has strong symmetric glass Fresnel walls, don't misclassify clear glass as metal
    if glass_score >= 0.55 and f.interior_transmission >= 0.55 and f.luma_p02 > 130.0:
        metal_score *= 0.60

    metal_score = float(np.clip(metal_score, 0.0, 1.0))

    sub_scores = {
        "crystal_facet": round(crystal_score, 4),
        "glass": round(glass_score, 4),
        "metal": round(metal_score, 4),
    }

    best_mat: OpticalMaterialType = "other"
    best_val = 0.0
    # Tie-break order respects specific physical signatures:
    # - Sharp crystal facets with high poly_geom & ridge/planar fit take crystal_facet
    #   (unless unmistakable multi-band metallic sheen dominates).
    # - Symmetric translucent Fresnel vessels take glass.
    # - High-contrast non-monotonic glossy/chrome surfaces take metal.
    for mat_name, val in (("glass", glass_score), ("crystal_facet", crystal_score), ("metal", metal_score)):
        if val > best_val:
            best_val = val
            best_mat = mat_name  # type: ignore[assignment]

    if best_val < 0.40:
        best_mat = "other"

    return OpticalClassification(
        material=best_mat,
        score=float(best_val),
        sub_scores=sub_scores,
        features=f,
    )


def classify_optical_material(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
) -> Literal["crystal_facet", "glass", "metal", "other"]:
    """Public optical sub-classifier: returns 'crystal_facet', 'glass', 'metal', or 'other'."""
    return analyze_optical_material(region, orig_rgb).material


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """MaterialEngine track contract: score suitability of region for t05_crystals in [0.0, 1.0]."""
    cls = analyze_optical_material(region, orig_rgb, context=context)
    return float(np.clip(cls.score, 0.0, 1.0))


def should_preserve_facet_boundary(
    region_a: MaterialRegion,
    region_b: MaterialRegion,
    orig_rgb: np.ndarray,
) -> bool:
    """Guard against merging or blurring across crisp crystal facet ridges (even weak ΔL ≈ 8-15).

    Returns True when the two adjacent regions form distinct planar crystal faces
    whose shared ridge must stay locked.
    """
    cls_a = analyze_optical_material(region_a, orig_rgb)
    cls_b = analyze_optical_material(region_b, orig_rgb)
    if cls_a.sub_scores["crystal_facet"] < 0.38 and cls_b.sub_scores["crystal_facet"] < 0.38:
        return False

    pa, _, pure_a = _get_patch_and_masks(region_a, orig_rgb)
    pb, _, pure_b = _get_patch_and_masks(region_b, orig_rgb)
    rgb_a = pa[pure_a]
    rgb_b = pb[pure_b]
    if rgb_a.size == 0 or rgb_b.size == 0:
        return False

    mean_a = np.mean(rgb_a, axis=0)
    mean_b = np.mean(rgb_b, axis=0)
    dl = abs(float(rgb_luma(mean_a)) - float(rgb_luma(mean_b)))
    de = float(oklab_delta_e(mean_a, mean_b))
    if dl >= 6.5 or de >= 5.0:
        return True

    # Even if mean luma is close, check if planar shading gradient directions diverge across the ridge!
    ya, xa = np.where(pure_a)
    yb, xb = np.where(pure_b)
    ca, _, _, _ = _robust_rgb_plane_fit(xa.astype(np.float64), ya.astype(np.float64), rgb_a, iters=2)
    cb, _, _, _ = _robust_rgb_plane_fit(xb.astype(np.float64), yb.astype(np.float64), rgb_b, iters=2)
    ga = ca[:2, :].ravel()
    gb = cb[:2, :].ravel()
    na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    if na > 0.08 and nb > 0.08:
        cos_g = float(np.clip(np.dot(ga, gb) / (na * nb), -1.0, 1.0))
        if math.degrees(math.acos(cos_g)) >= 25.0:
            return True
    return False


# ---------------------------------------------------------------------------
# Route A: Crystal Planar-Facet Shader
# ---------------------------------------------------------------------------


def _fit_planar_linear_gradient(
    xs_local: np.ndarray,
    ys_local: np.ndarray,
    rgb_vals: np.ndarray,
    mask_xs_local: np.ndarray,
    mask_ys_local: np.ndarray,
    bbox: tuple[int, int, int, int],
    grad_id: str,
    n_stops: int = 3,
    weights: np.ndarray | None = None,
) -> tuple[SvgPaint, np.ndarray]:
    """Fit an exact planar linear gradient on interior pixels; return (paint, plane_coef)."""
    x0, y0, _, _ = bbox
    coef, pred, _, _ = _robust_rgb_plane_fit(xs_local, ys_local, rgb_vals, iters=3)
    lum = rgb_luma(rgb_vals)
    # If truly near-constant flat facet (ΔL < 2.2 and ΔRGB < 3.0), emit crisp SolidPaint
    if float(np.percentile(lum, 98) - np.percentile(lum, 2)) < 2.2 and float(np.max(np.ptp(rgb_vals, axis=0))) < 5.0:
        med_rgb = np.median(rgb_vals, axis=0)
        return SolidPaint(color=_clamp_rgb(med_rgb), opacity=1.0), coef

    ux, uy = _principal_plane_axis(coef)
    # Compute projection range across the FULL mask so edges never saturate early
    p_mask = mask_xs_local * ux + mask_ys_local * uy
    p_min, p_max = float(p_mask.min()), float(p_mask.max())
    span = max(p_max - p_min, 1.0)
    cx_m = float(np.mean(mask_xs_local))
    cy_m = float(np.mean(mask_ys_local))
    p_mid = cx_m * ux + cy_m * uy

    # Exact world endpoints along u spanning [p_min, p_max]
    gx1 = x0 + cx_m + (p_min - p_mid) * ux
    gy1 = y0 + cy_m + (p_min - p_mid) * uy
    gx2 = x0 + cx_m + (p_max - p_mid) * ux
    gy2 = y0 + cy_m + (p_max - p_mid) * uy

    t_vals = np.clip(((xs_local * ux + ys_local * uy) - p_min) / span, 0.0, 1.0)
    # Exact unregularized 2-stop linear plane endpoints first (exact for true affine planes!)
    stops_2 = fit_stops_lsq(
        t_vals,
        rgb_vals,
        np.array([0.0, 1.0], dtype=np.float64),
        weights=weights,
        ridge=1e-4,
        smooth_reg=0.0,
        suppress_dips=False,
    )
    if n_stops <= 2:
        stops = stops_2
    else:
        offs = adaptive_knot_offsets(t_vals, rgb_vals, n_stops=n_stops)
        stops_m = fit_stops_lsq(
            t_vals,
            rgb_vals,
            offs,
            weights=weights,
            ridge=5e-4,
            smooth_reg=2e-3,
            suppress_dips=False,
        )
        stops_m = simplify_stops(stops_m, max_de_err=0.55, min_stops=2)
        p2, _ = eval_stops_srgb(t_vals, stops_2)
        pm, _ = eval_stops_srgb(t_vals, stops_m)
        mae2 = float(np.mean(np.abs(rgb_vals - p2)))
        maem = float(np.mean(np.abs(rgb_vals - pm)))
        stops = stops_m if maem < mae2 - 0.12 else stops_2
    return (
        LinearGradientSpec(
            id=grad_id,
            x1=gx1,
            y1=gy1,
            x2=gx2,
            y2=gy2,
            stops=stops,
        ),
        coef,
    )


def _detect_subsurface_glow_overlay(
    region: MaterialRegion,
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    cur_ren: np.ndarray,
    grad_id: str,
) -> SvgPrimitive | None:
    """Detect localized smooth internal subsurface transmission glow (e.g. embedded atom core)."""
    bh, bw = mask.shape
    if int(np.count_nonzero(pure)) < 64:
        return None
    res_rgb = patch - cur_ren
    res_mag = np.linalg.norm(res_rgb, axis=2)
    # Smooth residual energy map strictly masked to pure interior
    res_smooth = cv2.GaussianBlur((res_mag * pure.astype(np.float64)).astype(np.float32), (0, 0), 2.0)
    res_smooth[~pure] = 0.0
    peak_val = float(res_smooth.max())
    if peak_val < 9.5:
        return None

    py, px = np.unravel_index(int(np.argmax(res_smooth)), (bh, bw))
    # Estimate glow radius from pixels where residual exceeds 35% of peak near (px, py)
    ys, xs = np.where(pure)
    dists = np.hypot(xs - float(px), ys - float(py))
    high = res_smooth[ys, xs] >= 0.35 * peak_val
    # Keep pixels near peak (within 0.45 * max dim)
    max_r = 0.45 * max(bh, bw)
    local_high = high & (dists <= max_r)
    if int(np.count_nonzero(local_high)) < 12:
        return None

    # Check compactness (not an elongated straight ridge!)
    lh_pts = np.column_stack([xs[local_high].astype(np.float64), ys[local_high].astype(np.float64)])
    c_g = np.mean(lh_pts, axis=0)
    d_g = lh_pts - c_g[None, :]
    cov = (d_g.T @ d_g) / max(len(lh_pts), 1)
    eigv = np.linalg.eigvalsh(cov)
    if eigv[1] / max(eigv[0], 1e-3) > 3.2:
        return None  # elongated -> ridge, not radial subsurface glow!

    r_glow = float(np.clip(np.percentile(np.hypot(d_g[:, 0], d_g[:, 1]), 92) * 1.45, 4.5, max_r))
    # Fit peak glow color & optimal alpha via 1D radial profile
    d_all = np.hypot(xs - c_g[0], ys - c_g[1])
    core = d_all <= 0.45 * r_glow
    if int(np.count_nonzero(core)) < 6:
        return None
    base_core = np.median(cur_ren[ys[core], xs[core]], axis=0)
    orig_core = np.median(patch[ys[core], xs[core]], axis=0)
    # Solve C_orig = alpha * C_glow + (1 - alpha) * C_base for a well-behaved alpha in [0.18, 0.78]
    delta = orig_core - base_core
    max_step = float(np.max(np.abs(delta)))
    if max_step < 8.0:
        return None
    # Pick smallest alpha keeping C_glow within [0, 255]
    alpha_min = 0.20
    for ch in range(3):
        if delta[ch] > 1.0:
            alpha_min = max(alpha_min, delta[ch] / max(255.0 - base_core[ch], 1.0))
        elif delta[ch] < -1.0:
            alpha_min = max(alpha_min, (-delta[ch]) / max(base_core[ch], 1.0))
    peak_alpha = float(np.clip(max(alpha_min * 1.15, 0.35), 0.22, 0.85))
    glow_rgb = np.clip(base_core + delta / peak_alpha, 0.0, 255.0)
    glow_col = _clamp_rgb(glow_rgb)

    x0, y0, _, _ = region.bbox
    wcx = x0 + float(c_g[0]) + 0.5
    wcy = y0 + float(c_g[1]) + 0.5
    stops = (
        GradientStop(0.0, glow_col, round(peak_alpha, 3)),
        GradientStop(0.45, glow_col, round(peak_alpha * 0.62, 3)),
        GradientStop(0.78, glow_col, round(peak_alpha * 0.18, 3)),
        GradientStop(1.0, glow_col, 0.0),
    )
    rg = RadialGradientSpec(
        id=grad_id,
        cx=wcx,
        cy=wcy,
        r=r_glow,
        fx=wcx,
        fy=wcy,
        stops=stops,
    )
    return SvgPrimitive(
        tag="circle",
        attrs={"cx": _fmt(wcx), "cy": _fmt(wcy), "r": _fmt(r_glow)},
        fill=rg,
        role="subsurface_glow",
    )


def reconstruct_crystal_facet(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route A: Crystal Planar-Facet Shader with weak facet ridge & subsurface glow recovery."""
    patch, mask, pure = _get_patch_and_masks(region, orig_rgb)
    x0, y0, x1, y1 = region.bbox
    bh, bw = mask.shape
    v_ord = VERSION_ORDER[version]

    ys, xs = np.where(pure)
    mys, mxs = np.where(mask)
    xs_f, ys_f = xs.astype(np.float64), ys.astype(np.float64)
    mxs_f, mys_f = mxs.astype(np.float64), mys.astype(np.float64)
    rgb = patch[ys, xs]

    n_stops = 2 if v_ord == 1 else (3 if v_ord == 2 else 4)
    base_paint, base_coef = _fit_planar_linear_gradient(
        xs_f, ys_f, rgb, mxs_f, mys_f, region.bbox, f"{region.region_id}_crys_base", n_stops=n_stops
    )

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.CRYSTAL_GLASS_METAL,
        min_version=EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        overlays=[],
        confidence=0.85,
        complexity_cost=1.0,
        diagnostics={"route": "A_crystal_planar_facet", "sub_material": "crystal_facet", "ridges_recovered": 0},
    )
    cur_mae, cur_de, cur_ren = _eval_candidate_metrics(cand, region, patch, mask, pure, context)

    # M2+: Detect & recover weak internal crystal ridge(s) (ΔL ≈ 6-25) & dihedral 2-facet splits
    max_ridges = 0 if v_ord == 1 else (1 if v_ord == 2 else 2)
    ridges_recovered = 0
    subfacet_splits = 0

    for r_idx in range(max_ridges):
        rc = _detect_internal_crystal_ridge(patch, mask, pure, cur_ren)
        if rc is None:
            break

        applied_this_step = False
        # 1) Try piecewise-planar 2-facet dihedral split (only on first pass so base remains crisp)
        if r_idx == 0 and rc.split_mae_gain >= 0.70 and (rc.side_delta_l >= 3.5 or rc.split_score >= 0.16):
            s = xs_f * rc.nx + ys_f * rc.ny
            h_neg = s < (rc.s0 - 0.6)
            h_pos = s > (rc.s0 + 0.6)
            if int(np.count_nonzero(h_neg)) >= 18 and int(np.count_nonzero(h_pos)) >= 18:
                ms = mxs_f * rc.nx + mys_f * rc.ny
                m_neg = ms <= rc.s0
                m_pos = ms >= rc.s0
                if np.any(m_neg) and np.any(m_pos):
                    p_neg, _ = _fit_planar_linear_gradient(
                        xs_f[h_neg], ys_f[h_neg], rgb[h_neg], mxs_f[m_neg], mys_f[m_neg],
                        region.bbox, f"{region.region_id}_crys_f0", n_stops=3,
                    )
                    p_pos, _ = _fit_planar_linear_gradient(
                        xs_f[h_pos], ys_f[h_pos], rgb[h_pos], mxs_f[m_pos], mys_f[m_pos],
                        region.bbox, f"{region.region_id}_crys_f1", n_stops=3,
                    )
                    poly_pts = _halfplane_polygon_points(region.bbox, rc.nx, rc.ny, rc.s0, keep_positive=True)
                    if len(poly_pts) >= 3:
                        pts_str = " ".join(f"{_fmt(px)},{_fmt(py)}" for px, py in poly_pts)
                        ov_poly = SvgPrimitive(
                            tag="polygon",
                            attrs={"points": pts_str},
                            fill=p_pos,
                            role="crystal_subfacet",
                        )
                        trial = MaterialCandidate(
                            track_id=cand.track_id,
                            material_class=cand.material_class,
                            min_version=EngineVersion.M2,
                            region_id=cand.region_id,
                            clip_path_d=cand.clip_path_d,
                            fill_rule=cand.fill_rule,
                            base_fill=p_neg,
                            overlays=list(cand.overlays) + [ov_poly],
                            confidence=cand.confidence,
                            complexity_cost=cand.complexity_cost + 0.8,
                            diagnostics=dict(cand.diagnostics),
                        )
                        t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
                        if t_mae < cur_mae - 0.35 or t_de < cur_de - 0.30:
                            cand = trial
                            cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                            subfacet_splits += 1
                            applied_this_step = True

        # 2) Recover crisp weak internal crystal ridge / bevel strut (ΔL ≈ 6-25)
        # Use tight ±0.95px strip with mean so thin 1.5px crystal ridges aren't washed out by median!
        s = xs_f * rc.nx + ys_f * rc.ny
        strip = np.abs(s - rc.s0) <= 0.95
        if int(np.count_nonzero(strip)) >= 4 and rc.length >= 7.0:
            res_strip = patch[ys[strip], xs[strip]] - cur_ren[ys[strip], xs[strip]]
            mean_res_rgb = np.mean(res_strip, axis=0)
            mean_res_l = float(rgb_luma(patch[ys[strip], xs[strip]]).mean() - rgb_luma(cur_ren[ys[strip], xs[strip]]).mean())
            if abs(mean_res_l) >= 4.8:
                base_strip = np.mean(cur_ren[ys[strip], xs[strip]], axis=0)
                if mean_res_l > 0:
                    target = np.clip(base_strip + mean_res_rgb, 0.0, 255.0)
                    ridge_col_f = np.clip(base_strip + mean_res_rgb * 2.1, 0.0, 255.0)
                    denom = np.maximum(np.abs(ridge_col_f - base_strip), 1.0)
                    op = float(np.clip(np.median(np.abs(target - base_strip) / denom), 0.28, 0.90))
                    ridge_col_f = np.clip(base_strip + mean_res_rgb / op, 0.0, 255.0)
                else:
                    op = 0.55
                    ridge_col_f = np.clip(base_strip + mean_res_rgb / op, 0.0, 255.0)

                wx1, wy1 = x0 + rc.p1[0] + 0.5, y0 + rc.p1[1] + 0.5
                wx2, wy2 = x0 + rc.p2[0] + 0.5, y0 + rc.p2[1] + 0.5
                d_ridge = f"M {_fmt(wx1)} {_fmt(wy1)} L {_fmt(wx2)} {_fmt(wy2)}"
                if v_ord >= 3:
                    col_t = _clamp_rgb(ridge_col_f)
                    stroke_paint: SvgPaint = LinearGradientSpec(
                        id=f"{region.region_id}_crys_ridge_{r_idx}",
                        x1=wx1,
                        y1=wy1,
                        x2=wx2,
                        y2=wy2,
                        stops=(
                            GradientStop(0.0, col_t, round(op * 0.72, 3)),
                            GradientStop(0.15, col_t, round(op, 3)),
                            GradientStop(0.85, col_t, round(op, 3)),
                            GradientStop(1.0, col_t, round(op * 0.72, 3)),
                        ),
                    )
                    prim_op = 1.0
                else:
                    stroke_paint = SolidPaint(color=_clamp_rgb(ridge_col_f), opacity=1.0)
                    prim_op = op

                ov_ridge = SvgPrimitive(
                    tag="path",
                    attrs={"d": d_ridge},
                    fill=None,
                    stroke=stroke_paint,
                    stroke_width=round(rc.ridge_width, 2),
                    stroke_linecap="round",
                    opacity=round(prim_op, 3),
                    role="crystal_weak_ridge",
                )
                trial = MaterialCandidate(
                    track_id=cand.track_id,
                    material_class=cand.material_class,
                    min_version=EngineVersion.M2,
                    region_id=cand.region_id,
                    clip_path_d=cand.clip_path_d,
                    fill_rule=cand.fill_rule,
                    base_fill=cand.base_fill,
                    overlays=list(cand.overlays) + [ov_ridge],
                    confidence=cand.confidence,
                    complexity_cost=cand.complexity_cost + 0.45,
                    diagnostics=dict(cand.diagnostics),
                )
                t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
                strip_mae_before = float(np.mean(np.abs(patch[ys[strip], xs[strip]] - cur_ren[ys[strip], xs[strip]])))
                strip_mae_after = float(np.mean(np.abs(patch[ys[strip], xs[strip]] - t_ren[ys[strip], xs[strip]])))
                if t_mae < cur_mae - 0.01 and strip_mae_after < strip_mae_before - 1.0:
                    cand = trial
                    cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                    ridges_recovered += 1
                    applied_this_step = True

        if not applied_this_step:
            break

    # M3+: Internal subsurface transmission glow (e.g., translucent crystal core / embedded atom)
    glow_added = False
    if v_ord >= 3:
        ov_glow = _detect_subsurface_glow_overlay(
            region, patch, mask, pure, cur_ren, f"{region.region_id}_crys_glow"
        )
        if ov_glow is not None:
            trial = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov_glow],
                confidence=cand.confidence,
                complexity_cost=cand.complexity_cost + 0.6,
                diagnostics=dict(cand.diagnostics),
            )
            t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
            if t_mae < cur_mae - 0.08 or t_de < cur_de - 0.08:
                cand = trial
                cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                glow_added = True

    cand.predicted_mae = round(cur_mae, 4)
    cand.predicted_oklab_de = round(cur_de, 4)
    cand.diagnostics.update(
        {
            "ridges_recovered": ridges_recovered,
            "subfacet_splits": subfacet_splits,
            "subsurface_glow": glow_added,
        }
    )
    return cand


# ---------------------------------------------------------------------------
# Route B: Glass / Dielectric Fresnel Shader
# ---------------------------------------------------------------------------


def _schlick_fresnel(cos_theta: np.ndarray, f0: float = 0.04) -> np.ndarray:
    c = np.clip(cos_theta, 0.0, 1.0)
    return f0 + (1.0 - f0) * ((1.0 - c) ** 5)


def _detect_glass_specular_streaks(
    region: MaterialRegion,
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    cur_ren: np.ndarray,
    max_streaks: int = 2,
) -> list[SvgPrimitive]:
    """Detect crisp elongated white specular reflection streaks on glass surfaces."""
    x0, y0, _, _ = region.bbox
    lum_orig = rgb_luma(patch)
    lum_cur = rgb_luma(cur_ren)
    res_l = lum_orig - lum_cur
    lab_orig = rgb_to_oklab(patch)
    chroma_orig = np.hypot(lab_orig[..., 1], lab_orig[..., 2])

    res_pure = res_l[pure]
    if res_pure.size < 25:
        return []
    peak_r = float(np.percentile(res_pure, 99.0))
    if peak_r < 6.0:
        return []

    thr = max(4.5, 0.35 * peak_r)
    cand_m = pure & (res_l >= thr) & (lum_orig >= 195.0) & (chroma_orig <= 0.060)
    n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(cand_m.astype(np.uint8))
    scored: list[tuple[float, int]] = []
    for ci in range(1, n_cc):
        area_cc = int(stats[ci, cv2.CC_STAT_AREA])
        if area_cc < 6 or area_cc > int(0.32 * np.count_nonzero(pure)):
            continue
        cc_m = cc_lab == ci
        score = float(np.sum(res_l[cc_m]))
        scored.append((score, ci))
    scored.sort(reverse=True)

    prims: list[SvgPrimitive] = []
    for s_idx, (_, ci) in enumerate(scored[:max_streaks]):
        cc_m = cc_lab == ci
        c_loc, e_maj, e_min, hmaj, hmin = _pca_frame(cc_m)
        if hmaj < 3.0:
            continue
        # Ensure sleek highlight proportions matched to streak cross-section
        cy_cc, cx_cc = np.where(cc_m)
        pts_cc = np.column_stack([cx_cc.astype(np.float64), cy_cc.astype(np.float64)]) - c_loc[None, :]
        sigma_min = float(np.std(pts_cc @ e_min)) if pts_cc.shape[0] > 4 else hmin * 0.5
        rx = float(np.clip(max(1.0, min(hmin * 0.90, sigma_min * 1.65)), 1.0, max(2.0, hmin)))
        ry = max(2.5, hmaj * 1.08)
        angle_deg = math.degrees(math.atan2(e_maj[1], e_maj[0])) - 90.0

        # Solve optimal specular streak color + opacity
        orig_cc = np.median(patch[cc_m], axis=0)
        base_cc = np.median(cur_ren[cc_m], axis=0)
        delta = orig_cc - base_cc
        if float(rgb_luma(delta)) < 4.5:
            continue
        spec_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float64)
        denom = np.maximum(spec_rgb - base_cc, 8.0)
        op = float(np.clip(np.median(delta / denom), 0.18, 0.92))
        # Tint highlight slightly if orig_cc isn't pure white
        tint_rgb = np.clip(base_cc + delta / op, 0.0, 255.0)
        col = _clamp_rgb(tint_rgb)

        wcx = x0 + float(c_loc[0]) + 0.5
        wcy = y0 + float(c_loc[1]) + 0.5
        # Axial linearGradient fading smoothly at both ends so zero harsh cutoffs!
        gx1 = wcx - e_maj[0] * ry
        gy1 = wcy - e_maj[1] * ry
        gx2 = wcx + e_maj[0] * ry
        gy2 = wcy + e_maj[1] * ry
        lg = LinearGradientSpec(
            id=f"{region.region_id}_glass_streak_{s_idx}",
            x1=gx1,
            y1=gy1,
            x2=gx2,
            y2=gy2,
            stops=(
                GradientStop(0.0, col, 0.0),
                GradientStop(0.18, col, round(op, 3)),
                GradientStop(0.82, col, round(op, 3)),
                GradientStop(1.0, col, 0.0),
            ),
        )
        attrs = {
            "cx": _fmt(wcx),
            "cy": _fmt(wcy),
            "rx": _fmt(rx),
            "ry": _fmt(ry),
        }
        if abs(angle_deg) > 0.5:
            attrs["transform"] = f"rotate({_fmt(angle_deg, 1)} {_fmt(wcx)} {_fmt(wcy)})"
        prims.append(
            SvgPrimitive(
                tag="ellipse",
                attrs=attrs,
                fill=lg,
                role="glass_specular_streak",
            )
        )
    return prims


def _fit_fresnel_rim_overlay_cylindrical(
    region: MaterialRegion,
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    base_ren: np.ndarray,
    c_loc: np.ndarray,
    e_trans: np.ndarray,
    half_trans: float,
    grad_id: str,
) -> SvgPrimitive | None:
    """Fit Schlick-spaced transverse Fresnel rim <linearGradient> with stop-opacity -> 0 in center."""
    x0, y0, x1, y1 = region.bbox
    ys, xs = np.where(pure)
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]) - c_loc[None, :]
    mys, mxs = np.where(mask)
    mpts = np.column_stack([mxs.astype(np.float64), mys.astype(np.float64)]) - c_loc[None, :]

    mp = mpts @ e_trans
    p_min, p_max = float(mp.min()), float(mp.max())
    span = max(p_max - p_min, 2.0)

    t_pure = np.clip(((pts @ e_trans) - p_min) / span, 0.0, 1.0)
    # Schlick-concentrated knot offsets: dense near grazing rims (0.0 & 1.0), sparse across clear core
    offs = np.array([0.0, 0.05, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88, 0.95, 1.0], dtype=np.float64)
    # Physical Schlick Fresnel grazing envelope: 0 in center, steep (1 - cosθ)^5 rise near walls
    u_offs = 2.0 * offs - 1.0
    cos_th = np.sqrt(np.maximum(0.0, 1.0 - u_offs * u_offs))
    fresnel_env = _schlick_fresnel(cos_th, f0=0.04)

    orig_p = patch[ys, xs]
    base_p = base_ren[ys, xs]
    delta_p = orig_p - base_p

    # Fit exact residual ΔRGB at each Schlick knot, then decompose into (stop_color, stop_opacity)
    stops: list[GradientStop] = []
    # Reference base color per knot
    for i, o in enumerate(offs):
        # Local window around knot o (tighter near grazing rims!)
        bw_o = 0.055 if (o <= 0.15 or o >= 0.85) else 0.10
        m_k = np.abs(t_pure - o) <= bw_o
        if int(np.count_nonzero(m_k)) < 3:
            # Nearest fallback
            ord_idx = np.argsort(np.abs(t_pure - o))[: max(4, min(12, t_pure.size))]
            m_k = ord_idx
        d_rgb = np.median(delta_p[m_k], axis=0)
        b_rgb = np.median(base_p[m_k], axis=0)

        # In the central clear zone (0.30 <= o <= 0.70), keep opacity minimal unless real tint exists
        mag = float(np.linalg.norm(d_rgb))
        if 0.32 <= o <= 0.68 and mag < 9.0:
            stops.append(GradientStop(float(o), _clamp_rgb(b_rgb), 0.0))
            continue

        # Minimum opacity required to represent b_rgb + d_rgb within [0, 255]
        op_req = 0.0
        for ch in range(3):
            if d_rgb[ch] > 0.5:
                op_req = max(op_req, d_rgb[ch] / max(255.0 - b_rgb[ch], 1.0))
            elif d_rgb[ch] < -0.5:
                op_req = max(op_req, (-d_rgb[ch]) / max(b_rgb[ch], 1.0))
        # Blend physically with Schlick Fresnel envelope so grazing edges have natural glass opacity!
        op = float(np.clip(max(op_req * 1.12, 0.72 * fresnel_env[i] if mag >= 4.0 else 0.0), 0.0, 0.94))
        if op < 0.03:
            stops.append(GradientStop(float(o), _clamp_rgb(b_rgb), 0.0))
        else:
            c_stop = np.clip(b_rgb + d_rgb / op, 0.0, 255.0)
            stops.append(GradientStop(float(o), _clamp_rgb(c_stop), round(op, 3)))

    if all(s.opacity < 0.04 for s in stops):
        return None

    wcx = x0 + float(c_loc[0]) + 0.5
    wcy = y0 + float(c_loc[1]) + 0.5
    p_mid = 0.5 * (p_min + p_max)
    gx1 = wcx + (p_min - p_mid) * float(e_trans[0])
    gy1 = wcy + (p_min - p_mid) * float(e_trans[1])
    gx2 = wcx + (p_max - p_mid) * float(e_trans[0])
    gy2 = wcy + (p_max - p_mid) * float(e_trans[1])

    lg = LinearGradientSpec(
        id=grad_id,
        x1=gx1,
        y1=gy1,
        x2=gx2,
        y2=gy2,
        stops=simplify_stops(tuple(stops), max_de_err=0.65, min_stops=5),
    )
    return SvgPrimitive(
        tag="rect",
        attrs={
            "x": _fmt(float(x0) - 1.0),
            "y": _fmt(float(y0) - 1.0),
            "width": _fmt(float(x1 - x0) + 2.0),
            "height": _fmt(float(y1 - y0) + 2.0),
        },
        fill=lg,
        role="glass_fresnel_rim",
    )


def _fit_fresnel_rim_overlay_radial(
    region: MaterialRegion,
    patch: np.ndarray,
    mask: np.ndarray,
    pure: np.ndarray,
    base_ren: np.ndarray,
    grad_id: str,
) -> SvgPrimitive | None:
    """Fit radial Schlick Fresnel rim <radialGradient> with stop-opacity rising as (1 - cosθ)^5."""
    x0, y0, x1, y1 = region.bbox
    c_loc, e_maj, e_min, hmaj, hmin = _pca_frame(mask)
    ys, xs = np.where(pure)
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]) - c_loc[None, :]
    u = (pts @ e_maj) / max(hmaj, 1.0)
    v = (pts @ e_min) / max(hmin, 1.0)
    r_norm = np.clip(np.hypot(u, v), 0.0, 1.0)

    offs = np.array([0.0, 0.42, 0.62, 0.76, 0.86, 0.94, 1.0], dtype=np.float64)
    cos_th = np.sqrt(np.maximum(0.0, 1.0 - offs * offs))
    fresnel_env = _schlick_fresnel(cos_th, f0=0.04)

    orig_p = patch[ys, xs]
    base_p = base_ren[ys, xs]
    delta_p = orig_p - base_p

    stops: list[GradientStop] = []
    for i, o in enumerate(offs):
        bw_o = 0.07 if o >= 0.70 else 0.14
        m_k = np.abs(r_norm - o) <= bw_o
        if int(np.count_nonzero(m_k)) < 4:
            ord_idx = np.argsort(np.abs(r_norm - o))[: max(4, min(12, r_norm.size))]
            m_k = ord_idx
        d_rgb = np.median(delta_p[m_k], axis=0)
        b_rgb = np.median(base_p[m_k], axis=0)
        mag = float(np.linalg.norm(d_rgb))
        if o <= 0.45 and mag < 8.0:
            stops.append(GradientStop(float(o), _clamp_rgb(b_rgb), 0.0))
            continue
        op_req = 0.0
        for ch in range(3):
            if d_rgb[ch] > 0.5:
                op_req = max(op_req, d_rgb[ch] / max(255.0 - b_rgb[ch], 1.0))
            elif d_rgb[ch] < -0.5:
                op_req = max(op_req, (-d_rgb[ch]) / max(b_rgb[ch], 1.0))
        op = float(np.clip(max(op_req * 1.12, 0.72 * fresnel_env[i] if mag >= 4.0 else 0.0), 0.0, 0.94))
        if op < 0.03:
            stops.append(GradientStop(float(o), _clamp_rgb(b_rgb), 0.0))
        else:
            c_stop = np.clip(b_rgb + d_rgb / op, 0.0, 255.0)
            stops.append(GradientStop(float(o), _clamp_rgb(c_stop), round(op, 3)))

    if all(s.opacity < 0.04 for s in stops):
        return None

    wcx = x0 + float(c_loc[0]) + 0.5
    wcy = y0 + float(c_loc[1]) + 0.5
    angle_deg = math.degrees(math.atan2(e_maj[1], e_maj[0]))
    sy = float(np.clip(hmin / max(hmaj, 1.0), 0.25, 1.0))
    gt: str | None = None
    if sy < 0.95:
        gt = (
            f"translate({_fmt(wcx)},{_fmt(wcy)}) rotate({_fmt(angle_deg, 1)}) "
            f"scale(1,{_fmt(sy, 3)}) translate({_fmt(-wcx)},{_fmt(-wcy)})"
        )
    rg = RadialGradientSpec(
        id=grad_id,
        cx=wcx,
        cy=wcy,
        r=max(2.0, hmaj * 1.04),
        fx=wcx,
        fy=wcy,
        stops=simplify_stops(tuple(stops), max_de_err=0.65, min_stops=4),
        gradient_transform=gt,
    )
    return SvgPrimitive(
        tag="rect",
        attrs={
            "x": _fmt(float(x0) - 1.0),
            "y": _fmt(float(y0) - 1.0),
            "width": _fmt(float(x1 - x0) + 2.0),
            "height": _fmt(float(y1 - y0) + 2.0),
        },
        fill=rg,
        role="glass_fresnel_rim_radial",
    )


def _calibrate_translucent_base(
    paint: SvgPaint,
    canvas_bg: RGB,
    interior_transmission: float,
) -> SvgPaint:
    """Optionally encode physical interior transmission via stop-opacity calibrated over canvas_bg
    so compositing on canvas_bg produces exact RGB while preserving real translucency!
    """
    if interior_transmission < 0.45:
        return paint
    bg = np.array(canvas_bg, dtype=np.float64)

    def tint_stop(st: GradientStop) -> GradientStop:
        c = np.array(st.color, dtype=np.float64)
        # Minimum alpha that keeps recovered pigment color inside [0, 255]
        alpha_min = 0.14
        for ch in range(3):
            if c[ch] < bg[ch] - 1.0:
                alpha_min = max(alpha_min, (bg[ch] - c[ch]) / max(bg[ch], 1.0))
            elif c[ch] > bg[ch] + 1.0:
                alpha_min = max(alpha_min, (c[ch] - bg[ch]) / max(255.0 - bg[ch], 1.0))
        alpha = float(np.clip(alpha_min * 1.18, 0.16, 0.92))
        if alpha >= 0.90:
            return st
        pigment = np.clip(bg + (c - bg) / alpha, 0.0, 255.0)
        return GradientStop(st.offset, _clamp_rgb(pigment), round(alpha, 3))

    if isinstance(paint, LinearGradientSpec):
        return LinearGradientSpec(
            id=paint.id,
            x1=paint.x1,
            y1=paint.y1,
            x2=paint.x2,
            y2=paint.y2,
            stops=tuple(tint_stop(s) for s in paint.stops),
            gradient_transform=paint.gradient_transform,
            spread_method=paint.spread_method,
        )
    if isinstance(paint, RadialGradientSpec):
        return RadialGradientSpec(
            id=paint.id,
            cx=paint.cx,
            cy=paint.cy,
            r=paint.r,
            fx=paint.fx,
            fy=paint.fy,
            stops=tuple(tint_stop(s) for s in paint.stops),
            gradient_transform=paint.gradient_transform,
            spread_method=paint.spread_method,
        )
    return paint


def reconstruct_glass(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route B: Dielectric Glass Fresnel Shader (Schlick rim + translucent interior + specular streaks)."""
    patch, mask, pure = _get_patch_and_masks(region, orig_rgb)
    x0, y0, x1, y1 = region.bbox
    v_ord = VERSION_ORDER[version]
    canvas_bg = context.canvas_bg_rgb if context is not None else (255, 255, 255)

    ys, xs = np.where(pure)
    mys, mxs = np.where(mask)
    xs_f, ys_f = xs.astype(np.float64), ys.astype(np.float64)
    mxs_f, mys_f = mxs.astype(np.float64), mys.astype(np.float64)
    rgb = patch[ys, xs]

    c_loc, e_maj, e_min, hmaj, hmin = _pca_frame(mask)
    f_u, f_rad, trans, _ = _glass_fresnel_probes(patch, mask, pure)

    # Determine which axis carries the stronger symmetric Fresnel U-profile
    pts = np.column_stack([xs_f, ys_f]) - c_loc[None, :]
    mpts = np.column_stack([mxs_f, mys_f]) - c_loc[None, :]

    def u_symmetry_strength(axis: np.ndarray, hlen: float) -> float:
        u = np.clip((pts @ axis) / max(hlen, 1.0), -1.0, 1.0)
        lm = u <= -0.68
        rm = u >= 0.68
        mm = np.abs(u) <= 0.42
        if not (np.any(lm) and np.any(rm) and np.any(mm)):
            return -1.0
        lum = rgb_luma(rgb)
        l_m = float(np.median(lum[mm]))
        dl_l, dl_r = l_m - float(np.median(lum[lm])), l_m - float(np.median(lum[rm]))
        return max(min(dl_l, dl_r), min(-dl_l, -dl_r))

    s_min = u_symmetry_strength(e_min, hmin)
    s_maj = u_symmetry_strength(e_maj, hmaj)
    if s_maj > s_min + 2.0:
        e_trans, h_trans = e_maj, hmaj
        e_axial, h_axial = e_min, hmin
    else:
        e_trans, h_trans = e_min, hmin
        e_axial, h_axial = e_maj, hmaj

    use_cylindrical = (f_u >= f_rad * 0.85) or (max(s_min, s_maj) >= 6.0)

    # --- M1: Single multi-stop Fresnel gradient ---
    if use_cylindrical:
        mp_t = mpts @ e_trans
        p0, p1 = float(mp_t.min()), float(mp_t.max())
        span = max(p1 - p0, 1.0)
        t_u = np.clip(((pts @ e_trans) - p0) / span, 0.0, 1.0)
        wcx, wcy = x0 + float(c_loc[0]) + 0.5, y0 + float(c_loc[1]) + 0.5
        p_mid = 0.5 * (p0 + p1)
        m1_paint: SvgPaint = LinearGradientSpec(
            id=f"{region.region_id}_glass_m1",
            x1=wcx + (p0 - p_mid) * float(e_trans[0]),
            y1=wcy + (p0 - p_mid) * float(e_trans[1]),
            x2=wcx + (p1 - p_mid) * float(e_trans[0]),
            y2=wcy + (p1 - p_mid) * float(e_trans[1]),
            stops=fit_metallic_stops_oklab(t_u, rgb, n_stops=7, refine_knots=False),
        )
    else:
        u_r = (pts @ e_maj) / max(hmaj, 1.0)
        v_r = (pts @ e_min) / max(hmin, 1.0)
        rn = np.clip(np.hypot(u_r, v_r), 0.0, 1.0)
        wcx, wcy = x0 + float(c_loc[0]) + 0.5, y0 + float(c_loc[1]) + 0.5
        angle_deg = math.degrees(math.atan2(e_maj[1], e_maj[0]))
        sy = float(np.clip(hmin / max(hmaj, 1.0), 0.25, 1.0))
        gt = (
            f"translate({_fmt(wcx)},{_fmt(wcy)}) rotate({_fmt(angle_deg, 1)}) "
            f"scale(1,{_fmt(sy, 3)}) translate({_fmt(-wcx)},{_fmt(-wcy)})"
            if sy < 0.95
            else None
        )
        m1_paint = RadialGradientSpec(
            id=f"{region.region_id}_glass_m1",
            cx=wcx,
            cy=wcy,
            r=max(2.0, hmaj * 1.03),
            fx=wcx,
            fy=wcy,
            stops=fit_metallic_stops_oklab(rn, rgb, n_stops=6, refine_knots=False),
            gradient_transform=gt,
        )

    m1_cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.CRYSTAL_GLASS_METAL,
        min_version=EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=_calibrate_translucent_base(m1_paint, canvas_bg, trans) if v_ord >= 2 else m1_paint,
        overlays=[],
        confidence=0.82,
        complexity_cost=1.0,
        diagnostics={"route": "B_glass_fresnel", "sub_material": "glass", "mode": "cylindrical" if use_cylindrical else "radial"},
    )
    m1_mae, m1_de, m1_ren = _eval_candidate_metrics(m1_cand, region, patch, mask, pure, context)
    if v_ord == 1:
        m1_cand.predicted_mae = round(m1_mae, 4)
        m1_cand.predicted_oklab_de = round(m1_de, 4)
        return m1_cand

    # --- M2+: Layered Interior Transmission + Schlick Fresnel Rim ---
    cand = m1_cand
    cur_mae, cur_de, cur_ren = m1_mae, m1_de, m1_ren

    if use_cylindrical:
        # Fit axial transmission base strictly on clear interior (|u| <= 0.45)
        u_core = np.abs((pts @ e_trans) / max(h_trans, 1.0)) <= 0.48
        if int(np.count_nonzero(u_core)) >= 16:
            mp_a = mpts @ e_axial
            a0, a1 = float(mp_a.min()), float(mp_a.max())
            aspan = max(a1 - a0, 1.0)
            t_ax = np.clip(((pts[u_core] @ e_axial) - a0) / aspan, 0.0, 1.0)
            wcx, wcy = x0 + float(c_loc[0]) + 0.5, y0 + float(c_loc[1]) + 0.5
            a_mid = 0.5 * (a0 + a1)
            ax_stops = fit_stops_lsq(
                t_ax,
                rgb[u_core],
                adaptive_knot_offsets(t_ax, rgb[u_core], n_stops=6 if v_ord >= 3 else 4),
                ridge=2e-3,
                smooth_reg=2e-3,
                suppress_dips=False,
            )
            ax_stops = simplify_stops(ax_stops, max_de_err=0.45, min_stops=2)
            base_trans: SvgPaint = LinearGradientSpec(
                id=f"{region.region_id}_glass_trans",
                x1=wcx + (a0 - a_mid) * float(e_axial[0]),
                y1=wcy + (a0 - a_mid) * float(e_axial[1]),
                x2=wcx + (a1 - a_mid) * float(e_axial[0]),
                y2=wcy + (a1 - a_mid) * float(e_axial[1]),
                stops=ax_stops,
            )
            base_trans = _calibrate_translucent_base(base_trans, canvas_bg, trans)
            base_only = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.CRYSTAL_GLASS_METAL,
                min_version=EngineVersion.M2,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=base_trans,
                overlays=[],
                confidence=0.86,
                complexity_cost=1.2,
                diagnostics=dict(m1_cand.diagnostics),
            )
            _, _, base_ren = _eval_candidate_metrics(base_only, region, patch, mask, pure, context)
            ov_rim = _fit_fresnel_rim_overlay_cylindrical(
                region, patch, mask, pure, base_ren, c_loc, e_trans, h_trans, f"{region.region_id}_glass_fresnel"
            )
            if ov_rim is not None:
                trial = MaterialCandidate(
                    track_id=TRACK_ID,
                    material_class=MaterialClass.CRYSTAL_GLASS_METAL,
                    min_version=EngineVersion.M2,
                    region_id=region.region_id,
                    clip_path_d=region.path_d,
                    fill_rule=region.fill_rule,
                    base_fill=base_trans,
                    overlays=[ov_rim],
                    confidence=0.88,
                    complexity_cost=1.8,
                    diagnostics=dict(m1_cand.diagnostics, fresnel_rim_layer=True),
                )
                t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
                if t_mae < cur_mae + 0.25:  # prefer physically factored 2D glass when equal or better!
                    cand = trial
                    cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
    else:
        # Curved dome glass: base interior transmission + radial Schlick Fresnel rim
        u_r = (pts @ e_maj) / max(hmaj, 1.0)
        v_r = (pts @ e_min) / max(hmin, 1.0)
        rn = np.hypot(u_r, v_r)
        core_m = rn <= 0.55
        if int(np.count_nonzero(core_m)) >= 14:
            base_c, _ = _fit_planar_linear_gradient(
                xs_f[core_m], ys_f[core_m], rgb[core_m], mxs_f, mys_f,
                region.bbox, f"{region.region_id}_glass_core", n_stops=3,
            )
            base_c = _calibrate_translucent_base(base_c, canvas_bg, trans)
            base_only = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.CRYSTAL_GLASS_METAL,
                min_version=EngineVersion.M2,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=base_c,
                overlays=[],
                confidence=0.85,
                complexity_cost=1.2,
                diagnostics=dict(m1_cand.diagnostics),
            )
            _, _, base_ren = _eval_candidate_metrics(base_only, region, patch, mask, pure, context)
            ov_rad = _fit_fresnel_rim_overlay_radial(
                region, patch, mask, pure, base_ren, f"{region.region_id}_glass_fresnel_rad"
            )
            if ov_rad is not None:
                trial = MaterialCandidate(
                    track_id=TRACK_ID,
                    material_class=MaterialClass.CRYSTAL_GLASS_METAL,
                    min_version=EngineVersion.M2,
                    region_id=region.region_id,
                    clip_path_d=region.path_d,
                    fill_rule=region.fill_rule,
                    base_fill=base_c,
                    overlays=[ov_rad],
                    confidence=0.88,
                    complexity_cost=1.8,
                    diagnostics=dict(m1_cand.diagnostics, fresnel_rim_layer=True),
                )
                t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
                if t_mae < cur_mae + 0.25:
                    cand = trial
                    cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren

    # --- M3+: Crisp Specular Reflection Streaks ---
    streaks_added = 0
    if v_ord >= 3:
        streaks = _detect_glass_specular_streaks(
            region, patch, mask, pure, cur_ren, max_streaks=2 if v_ord == 3 else 3
        )
        for ov_st in streaks:
            trial = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov_st],
                confidence=min(0.96, cand.confidence + 0.04),
                complexity_cost=cand.complexity_cost + 0.55,
                diagnostics=dict(cand.diagnostics),
            )
            t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
            if t_mae < cur_mae - 0.12 or t_de < cur_de - 0.12:
                cand = trial
                cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                streaks_added += 1

    # --- M4: Secondary Orthogonal Caustic / Meniscus Rim Overlay ---
    caustic_added = False
    if v_ord >= 4 and use_cylindrical:
        ov_ax = _fit_fresnel_rim_overlay_cylindrical(
            region, patch, mask, pure, cur_ren, c_loc, e_axial, h_axial, f"{region.region_id}_glass_caustic"
        )
        if ov_ax is not None:
            trial = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M4,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov_ax],
                confidence=min(0.97, cand.confidence + 0.02),
                complexity_cost=cand.complexity_cost + 0.7,
                diagnostics=dict(cand.diagnostics),
            )
            t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
            if t_mae < cur_mae - 0.30 or t_de < cur_de - 0.25:
                cand = trial
                cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                caustic_added = True

    cand.predicted_mae = round(cur_mae, 4)
    cand.predicted_oklab_de = round(cur_de, 4)
    cand.diagnostics.update({"specular_streaks": streaks_added, "caustic_rim": caustic_added})
    return cand


# ---------------------------------------------------------------------------
# Route C: Metallic Anisotropic Multi-Stop Environment Reflection
# ---------------------------------------------------------------------------


def _eval_elliptical_radial_t(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    fx: float,
    fy: float,
    r: float,
    sy: float,
    angle_rad: float,
) -> np.ndarray:
    """Exact SVG 1.1 radialGradient t parameter under rotated elliptical gradientTransform."""
    ca, sa = math.cos(-angle_rad), math.sin(-angle_rad)
    inv_sy = 1.0 / max(sy, 0.25)

    # Transform (xs, ys) into gradient space: translate(-cx,-cy) -> rotate(-ang) -> scale(1, 1/sy) -> translate(cx,cy)
    dxp = xs - cx
    dyp = ys - cy
    xg = cx + (ca * dxp - sa * dyp)
    yg = cy + (sa * dxp + ca * dyp) * inv_sy

    # Focal point in gradient space (already stored in gradient space!)
    vx = cx - fx
    vy = cy - fy
    r_safe = max(1.0, r)
    # Enforce ||f - c|| <= 0.82 * r
    vnorm = math.hypot(vx, vy)
    if vnorm > 0.82 * r_safe and vnorm > 1e-6:
        sc = (0.82 * r_safe) / vnorm
        vx *= sc
        vy *= sc
        fx = cx - vx
        fy = cy - vy

    dx = xg - fx
    dy = yg - fy
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        return np.clip(np.hypot(dx, dy) / r_safe, 0.0, 1.0)
    a = max(r_safe * r_safe - (vx * vx + vy * vy), 1e-6)
    b = dx * vx + dy * vy
    c = dx * dx + dy * dy
    return np.clip((-b + np.sqrt(np.maximum(0.0, b * b + a * c))) / a, 0.0, 1.0)


def _fit_metallic_radial_gradient(
    region: MaterialRegion,
    xs_local: np.ndarray,
    ys_local: np.ndarray,
    rgb_vals: np.ndarray,
    mask: np.ndarray,
    grad_id: str,
    n_stops: int = 8,
    optimize_geom: bool = True,
) -> tuple[RadialGradientSpec, float]:
    """Optimize non-centered elliptical radialGradient + extrema-locked metallic stops."""
    x0, y0, _, _ = region.bbox
    c_loc, e_maj, _, hmaj, hmin = _pca_frame(mask)
    cx0, cy0 = float(c_loc[0]), float(c_loc[1])
    r0 = max(2.5, float(hmaj) * 1.04)
    sy0 = float(np.clip(hmin / max(hmaj, 1.0), 0.35, 1.0))
    # For nearly circular shapes, lock ang0 = 0.0 so gradient space aligns directly with world space!
    ang0 = 0.0 if abs(sy0 - 1.0) < 0.08 else math.atan2(float(e_maj[1]), float(e_maj[0]))

    # Initial specular focal point at top 2.5% brightest interior pixels
    lum = rgb_luma(rgb_vals)
    top = lum >= float(np.percentile(lum, 97.5))
    fx0 = float(np.mean(xs_local[top])) if np.any(top) else cx0 - 0.3 * r0
    fy0 = float(np.mean(ys_local[top])) if np.any(top) else cy0 - 0.3 * r0

    # Project initial focal point into gradient space
    ca, sa = math.cos(-ang0), math.sin(-ang0)
    dfx, dfy = fx0 - cx0, fy0 - cy0
    fx_g0 = cx0 + (ca * dfx - sa * dfy)
    fy_g0 = cy0 + (sa * dfx + ca * dfy) / max(sy0, 0.25)

    # Subsample pixels during geometry Nelder-Mead for blazing speed
    n = xs_local.size
    if n > 1200:
        sub = np.linspace(0, n - 1, 1200, dtype=np.int32)
        xs_s, ys_s, rgb_s = xs_local[sub], ys_local[sub], rgb_vals[sub]
    else:
        xs_s, ys_s, rgb_s = xs_local, ys_local, rgb_vals

    def eval_geom_loss(params: np.ndarray) -> float:
        cx, cy, fx, fy, r, sy = [float(v) for v in params]
        if r < 2.0 or r > max(hmaj, hmin) * 3.0 or sy < 0.30 or sy > 1.35:
            return 1e6
        # Penalize excessive focal ratio
        if math.hypot(fx - cx, fy - cy) > 0.82 * r:
            return 1e5 + math.hypot(fx - cx, fy - cy)
        t = _eval_elliptical_radial_t(xs_s, ys_s, cx, cy, fx, fy, r, sy, ang0)
        # Fast binned conditional variance proxy (non-monotonicity safe!)
        nb = 20
        b = np.clip((t * nb).astype(np.int32), 0, nb - 1)
        cnt = np.bincount(b, minlength=nb).astype(np.float64)
        valid = cnt > 0
        sse = 0.0
        for ch in range(3):
            s1 = np.bincount(b, weights=rgb_s[:, ch], minlength=nb)
            s2 = np.bincount(b, weights=rgb_s[:, ch] ** 2, minlength=nb)
            m = np.zeros(nb, dtype=np.float64)
            m[valid] = s1[valid] / cnt[valid]
            sse += float(np.sum(np.maximum(0.0, s2[valid] - cnt[valid] * m[valid] * m[valid])))
        return sse / max(float(xs_s.size) * 3.0, 1.0)

    # Clamp initial focal safely inside 0.78 * r0
    dvx, dvy = fx_g0 - cx0, fy_g0 - cy0
    dn = math.hypot(dvx, dvy)
    if dn > 0.78 * r0 and dn > 1e-6:
        sc = (0.78 * r0) / dn
        fx_g0, fy_g0 = cx0 + dvx * sc, cy0 + dvy * sc

    p_init = np.array([cx0, cy0, fx_g0, fy_g0, r0, sy0], dtype=np.float64)
    # Also test a slightly wider radius seed (off-center glossy spheres often need r ~ 1.35 * hmaj)
    p_alt = np.array([cx0, cy0, fx_g0, fy_g0, r0 * 1.32, sy0], dtype=np.float64)
    best_p = p_alt if eval_geom_loss(p_alt) < eval_geom_loss(p_init) else p_init
    if n >= 30:
        max_it = 70 if optimize_geom else 28
        res = minimize(
            eval_geom_loss,
            best_p,
            method="Nelder-Mead",
            options={"maxiter": max_it, "xatol": 0.4, "fatol": 0.5},
        )
        if res.success or res.fun < eval_geom_loss(best_p):
            best_p = res.x

    cx, cy, fx, fy, r, sy = [float(v) for v in best_p]
    r = max(2.0, r)
    sy = float(np.clip(sy, 0.30, 1.35))
    # Final hard SVG 1.1 safety clamp ||f - c|| <= 0.82 * r
    dvx, dvy = fx - cx, fy - cy
    dn = math.hypot(dvx, dvy)
    if dn > 0.82 * r and dn > 1e-6:
        sc = (0.82 * r) / dn
        fx, fy = cx + dvx * sc, cy + dvy * sc

    t_all = _eval_elliptical_radial_t(xs_local, ys_local, cx, cy, fx, fy, r, sy, ang0)
    stops = fit_metallic_stops_oklab(t_all, rgb_vals, n_stops=n_stops, refine_knots=optimize_geom)
    pred, _ = eval_stops_srgb(t_all, stops)
    de = float(np.mean(oklab_delta_e(pred, rgb_vals)))

    wcx, wcy = x0 + cx + 0.5, y0 + cy + 0.5
    gt: str | None = None
    if abs(sy - 1.0) > 0.04:
        wfx, wfy = x0 + fx + 0.5, y0 + fy + 0.5
        ang_deg = math.degrees(ang0)
        gt = (
            f"translate({_fmt(wcx)},{_fmt(wcy)}) rotate({_fmt(ang_deg, 1)}) "
            f"scale(1,{_fmt(sy, 3)}) translate({_fmt(-wcx)},{_fmt(-wcy)})"
        )
    else:
        # Transform focal point from gradient space back into world space before omitting gradientTransform!
        cf, sf = math.cos(ang0), math.sin(ang0)
        dfx_g = fx - cx
        dfy_g = (fy - cy) * sy
        wfx = wcx + (cf * dfx_g - sf * dfy_g)
        wfy = wcy + (sf * dfx_g + cf * dfy_g)
    spec = RadialGradientSpec(
        id=grad_id,
        cx=wcx,
        cy=wcy,
        r=r,
        fx=wfx,
        fy=wfy,
        stops=stops,
        gradient_transform=gt,
    ).clamped_focal(0.85)
    return spec, de


def _fit_metallic_linear_gradient(
    region: MaterialRegion,
    xs_local: np.ndarray,
    ys_local: np.ndarray,
    rgb_vals: np.ndarray,
    mask: np.ndarray,
    grad_id: str,
    n_stops: int = 8,
    refine_knots: bool = True,
) -> tuple[LinearGradientSpec, float, tuple[float, float]]:
    """Fit anisotropic non-monotonic multi-stop metallic linearGradient along optimal 1D axis."""
    x0, y0, _, _ = region.bbox
    (ux, uy), _ = _best_1d_linear_axis(xs_local, ys_local, rgb_vals)
    mys, mxs = np.where(mask)
    mxs_f, mys_f = mxs.astype(np.float64), mys.astype(np.float64)
    p_mask = mxs_f * ux + mys_f * uy
    p_min, p_max = float(p_mask.min()), float(p_mask.max())
    span = max(p_max - p_min, 1.0)

    t_all = np.clip(((xs_local * ux + ys_local * uy) - p_min) / span, 0.0, 1.0)
    stops = fit_metallic_stops_oklab(t_all, rgb_vals, n_stops=n_stops, refine_knots=refine_knots)
    pred, _ = eval_stops_srgb(t_all, stops)
    de = float(np.mean(oklab_delta_e(pred, rgb_vals)))

    cx_m, cy_m = float(np.mean(mxs_f)), float(np.mean(mys_f))
    p_mid = cx_m * ux + cy_m * uy
    gx1 = x0 + cx_m + (p_min - p_mid) * ux + 0.5
    gy1 = y0 + cy_m + (p_min - p_mid) * uy + 0.5
    gx2 = x0 + cx_m + (p_max - p_mid) * ux + 0.5
    gy2 = y0 + cy_m + (p_max - p_mid) * uy + 0.5

    spec = LinearGradientSpec(
        id=grad_id,
        x1=gx1,
        y1=gy1,
        x2=gx2,
        y2=gy2,
        stops=stops,
    )
    return spec, de, (ux, uy)


def _fit_metallic_residual_lobe(
    region: MaterialRegion,
    patch: np.ndarray,
    pure: np.ndarray,
    cur_ren: np.ndarray,
    grad_id: str,
    positive_only: bool = True,
) -> SvgPrimitive | None:
    """Fit a smooth translucent specular glint or rim-bounce overlay from metallic residual."""
    x0, y0, _, _ = region.bbox
    lum_orig = rgb_luma(patch)
    lum_cur = rgb_luma(cur_ren)
    res_l = lum_orig - lum_cur
    if not positive_only:
        res_score = np.abs(res_l)
    else:
        res_score = np.maximum(0.0, res_l)

    vals = res_score[pure]
    if vals.size < 25:
        return None
    p99 = float(np.percentile(vals, 99.0))
    if p99 < 8.5:
        return None

    thr = max(6.5, 0.48 * p99)
    lobe_m = pure & (res_score >= thr)
    n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(lobe_m.astype(np.uint8))
    if n_cc <= 1:
        return None
    best_ci = max(range(1, n_cc), key=lambda ci: float(np.sum(res_score[cc_lab == ci])))
    cc_m = cc_lab == best_ci
    if int(np.count_nonzero(cc_m)) < 6:
        return None

    c_loc, e_maj, _, hmaj, hmin = _pca_frame(cc_m)
    r_maj = max(2.2, hmaj * 1.45)
    r_min = max(1.8, hmin * 1.45)

    orig_cc = np.median(patch[cc_m], axis=0)
    base_cc = np.median(cur_ren[cc_m], axis=0)
    delta = orig_cc - base_cc
    if float(np.linalg.norm(delta)) < 9.0:
        return None

    alpha_min = 0.22
    for ch in range(3):
        if delta[ch] > 1.0:
            alpha_min = max(alpha_min, delta[ch] / max(255.0 - base_cc[ch], 1.0))
        elif delta[ch] < -1.0:
            alpha_min = max(alpha_min, (-delta[ch]) / max(base_cc[ch], 1.0))
    peak_op = float(np.clip(alpha_min * 1.15, 0.24, 0.90))
    lobe_col = _clamp_rgb(np.clip(base_cc + delta / peak_op, 0.0, 255.0))

    wcx = x0 + float(c_loc[0]) + 0.5
    wcy = y0 + float(c_loc[1]) + 0.5
    angle_deg = math.degrees(math.atan2(float(e_maj[1]), float(e_maj[0])))
    sy = float(np.clip(r_min / max(r_maj, 1.0), 0.25, 1.0))
    gt: str | None = None
    if sy < 0.94:
        gt = (
            f"translate({_fmt(wcx)},{_fmt(wcy)}) rotate({_fmt(angle_deg, 1)}) "
            f"scale(1,{_fmt(sy, 3)}) translate({_fmt(-wcx)},{_fmt(-wcy)})"
        )
    rg = RadialGradientSpec(
        id=grad_id,
        cx=wcx,
        cy=wcy,
        r=r_maj,
        fx=wcx,
        fy=wcy,
        stops=(
            GradientStop(0.0, lobe_col, round(peak_op, 3)),
            GradientStop(0.45, lobe_col, round(peak_op * 0.58, 3)),
            GradientStop(0.80, lobe_col, round(peak_op * 0.14, 3)),
            GradientStop(1.0, lobe_col, 0.0),
        ),
        gradient_transform=gt,
    )
    attrs = {"cx": _fmt(wcx), "cy": _fmt(wcy), "rx": _fmt(r_maj), "ry": _fmt(r_min)}
    if abs(angle_deg) > 0.5:
        attrs["transform"] = f"rotate({_fmt(angle_deg, 1)} {_fmt(wcx)} {_fmt(wcy)})"
    return SvgPrimitive(tag="ellipse", attrs=attrs, fill=rg, role="metal_specular_lobe")


def reconstruct_metal(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route C: Metallic Anisotropic Multi-Stop Environment Reflection Shader."""
    patch, mask, pure = _get_patch_and_masks(region, orig_rgb)
    v_ord = VERSION_ORDER[version]
    ys, xs = np.where(pure)
    xs_f, ys_f = xs.astype(np.float64), ys.astype(np.float64)
    rgb = patch[ys, xs]

    n_stops = 6 if v_ord == 1 else (8 if v_ord == 2 else 10)
    optimize = v_ord >= 2

    lin_spec, lin_de, (ux, uy) = _fit_metallic_linear_gradient(
        region, xs_f, ys_f, rgb, mask, f"{region.region_id}_metal_lin", n_stops=n_stops, refine_knots=optimize
    )
    rad_spec, rad_de = _fit_metallic_radial_gradient(
        region, xs_f, ys_f, rgb, mask, f"{region.region_id}_metal_rad", n_stops=n_stops, optimize_geom=optimize
    )

    geo = _mask_geometry_metrics(mask, region.area, region.perimeter)
    # Choose radial vs anisotropic linear by perceptual OKLab ΔE (slight tie-break by circularity)
    if rad_de < lin_de * 0.98 or (geo["circularity"] >= 0.78 and rad_de <= lin_de * 1.06):
        base_paint: SvgPaint = rad_spec
        geom_mode = "radial_metallic"
    else:
        base_paint = lin_spec
        geom_mode = "anisotropic_linear_metallic"

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.CRYSTAL_GLASS_METAL,
        min_version=EngineVersion.M1 if v_ord == 1 else EngineVersion.M2,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        overlays=[],
        confidence=0.88,
        complexity_cost=1.0 + 0.08 * len(base_paint.stops),
        diagnostics={
            "route": "C_metallic_multistop",
            "sub_material": "metal",
            "geometry_mode": geom_mode,
            "stop_count": len(base_paint.stops),
            "lin_oklab_de": round(lin_de, 3),
            "rad_oklab_de": round(rad_de, 3),
        },
    )
    cur_mae, cur_de, cur_ren = _eval_candidate_metrics(cand, region, patch, mask, pure, context)

    # M3+: Add sharp anisotropic specular glint lobe + environment rim bounce overlay (validated!)
    overlays_added = 0
    if v_ord >= 3:
        # 1) Specular glint / bright metallic highlight lobe
        ov_spec = _fit_metallic_residual_lobe(
            region, patch, pure, cur_ren, f"{region.region_id}_metal_spec", positive_only=True
        )
        if ov_spec is not None:
            trial = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov_spec],
                confidence=min(0.96, cand.confidence + 0.04),
                complexity_cost=cand.complexity_cost + 0.55,
                diagnostics=dict(cand.diagnostics),
            )
            t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
            if t_mae < cur_mae - 0.20 or t_de < cur_de - 0.18:
                cand = trial
                cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                overlays_added += 1

        # 2) Secondary rim-bounce / dark horizon trough reinforcement (strict gate to prevent blotches)
        ov_sec = _fit_metallic_residual_lobe(
            region, patch, pure, cur_ren, f"{region.region_id}_metal_rim", positive_only=False
        )
        if ov_sec is not None:
            trial = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov_sec],
                confidence=min(0.97, cand.confidence + 0.02),
                complexity_cost=cand.complexity_cost + 0.55,
                diagnostics=dict(cand.diagnostics),
            )
            t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
            if t_mae < cur_mae - 0.55 and t_de < cur_de - 0.30:
                cand = trial
                cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                overlays_added += 1

    # M4: Orthogonal cross-axis anisotropic sheen overlay (captures 2D curved metallic variation)
    cross_added = False
    if v_ord >= 4:
        x0, y0, x1, y1 = region.bbox
        # Orthogonal unit axis to linear reflection axis
        ox, oy = -uy, ux
        mys, mxs = np.where(mask)
        mp = mxs.astype(np.float64) * ox + mys.astype(np.float64) * oy
        p0, p1 = float(mp.min()), float(mp.max())
        span = max(p1 - p0, 2.0)
        t_ox = np.clip(((xs_f * ox + ys_f * oy) - p0) / span, 0.0, 1.0)
        delta = patch[ys, xs] - cur_ren[ys, xs]
        if float(np.percentile(np.abs(rgb_luma(patch[ys, xs]) - rgb_luma(cur_ren[ys, xs])), 95)) >= 7.0:
            offs = np.array([0.0, 0.20, 0.50, 0.80, 1.0], dtype=np.float64)
            stops_ox: list[GradientStop] = []
            for o in offs:
                mk = np.abs(t_ox - o) <= 0.14
                if int(np.count_nonzero(mk)) < 4:
                    stops_ox.append(GradientStop(float(o), (128, 128, 128), 0.0))
                    continue
                d_m = np.median(delta[mk], axis=0)
                b_m = np.median(cur_ren[ys[mk], xs[mk]], axis=0)
                if float(np.linalg.norm(d_m)) < 4.0:
                    stops_ox.append(GradientStop(float(o), _clamp_rgb(b_m), 0.0))
                    continue
                op_req = 0.0
                for ch in range(3):
                    if d_m[ch] > 0.5:
                        op_req = max(op_req, d_m[ch] / max(255.0 - b_m[ch], 1.0))
                    elif d_m[ch] < -0.5:
                        op_req = max(op_req, (-d_m[ch]) / max(b_m[ch], 1.0))
                op = float(np.clip(op_req * 1.15, 0.0, 0.80))
                c_s = np.clip(b_m + d_m / max(op, 1e-3), 0.0, 255.0)
                stops_ox.append(GradientStop(float(o), _clamp_rgb(c_s), round(op, 3)))
            if any(s.opacity >= 0.06 for s in stops_ox):
                cx_m, cy_m = float(np.mean(mxs)), float(np.mean(mys))
                p_mid = cx_m * ox + cy_m * oy
                lg_ox = LinearGradientSpec(
                    id=f"{region.region_id}_metal_cross",
                    x1=x0 + cx_m + (p0 - p_mid) * ox + 0.5,
                    y1=y0 + cy_m + (p0 - p_mid) * oy + 0.5,
                    x2=x0 + cx_m + (p1 - p_mid) * ox + 0.5,
                    y2=y0 + cy_m + (p1 - p_mid) * oy + 0.5,
                    stops=tuple(stops_ox),
                )
                ov_ox = SvgPrimitive(
                    tag="rect",
                    attrs={
                        "x": _fmt(float(x0) - 1.0),
                        "y": _fmt(float(y0) - 1.0),
                        "width": _fmt(float(x1 - x0) + 2.0),
                        "height": _fmt(float(y1 - y0) + 2.0),
                    },
                    fill=lg_ox,
                    role="metal_cross_sheen",
                )
                trial = MaterialCandidate(
                    track_id=cand.track_id,
                    material_class=cand.material_class,
                    min_version=EngineVersion.M4,
                    region_id=cand.region_id,
                    clip_path_d=cand.clip_path_d,
                    fill_rule=cand.fill_rule,
                    base_fill=cand.base_fill,
                    overlays=list(cand.overlays) + [ov_ox],
                    confidence=min(0.98, cand.confidence + 0.01),
                    complexity_cost=cand.complexity_cost + 0.7,
                    diagnostics=dict(cand.diagnostics),
                )
                t_mae, t_de, t_ren = _eval_candidate_metrics(trial, region, patch, mask, pure, context)
                if t_mae < cur_mae - 0.30 or t_de < cur_de - 0.25:
                    cand = trial
                    cur_mae, cur_de, cur_ren = t_mae, t_de, t_ren
                    cross_added = True

    cand.predicted_mae = round(cur_mae, 4)
    cand.predicted_oklab_de = round(cur_de, 4)
    cand.diagnostics.update({"specular_rim_overlays": overlays_added, "cross_sheen": cross_added})
    return cand


# ---------------------------------------------------------------------------
# Unified MaterialEngine Track Contract
# ---------------------------------------------------------------------------


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate | None:
    """Reconstruct crystal, glass, or metallic region into pure Illustrator-safe SVG 1.1.

    Supports progressive fidelity across EngineVersion M1 -> M4 (and M5 smart Pareto selection).
    Returns None when the region is classified as 'other' (low optical suitability).
    """
    cls = analyze_optical_material(region, orig_rgb, context=context)
    if cls.material == "other" or cls.score < 0.38:
        return None

    def dispatch(mat: OpticalMaterialType, ver: EngineVersion) -> MaterialCandidate:
        if mat == "crystal_facet":
            return reconstruct_crystal_facet(region, orig_rgb, version=ver, context=context)
        if mat == "glass":
            return reconstruct_glass(region, orig_rgb, version=ver, context=context)
        return reconstruct_metal(region, orig_rgb, version=ver, context=context)

    if version == EngineVersion.M5:
        # Smart Pareto selection across M1..M4 + secondary route check if sub_scores are close
        cands: list[MaterialCandidate] = [
            dispatch(cls.material, EngineVersion.M1),
            dispatch(cls.material, EngineVersion.M2),
            dispatch(cls.material, EngineVersion.M3),
            dispatch(cls.material, EngineVersion.M4),
        ]
        # If runner-up optical class is competitive, include its M3 candidate too
        ordered_sub = sorted(cls.sub_scores.items(), key=lambda kv: kv[1], reverse=True)
        if len(ordered_sub) >= 2 and ordered_sub[1][1] >= 0.45 and ordered_sub[1][1] >= ordered_sub[0][1] - 0.14:
            cands.append(dispatch(ordered_sub[1][0], EngineVersion.M3))  # type: ignore[arg-type]

        def pareto_obj(c: MaterialCandidate) -> float:
            de = c.predicted_oklab_de if c.predicted_oklab_de is not None else 99.0
            mae = c.predicted_mae if c.predicted_mae is not None else 99.0
            return 0.65 * de + 0.35 * mae + 0.22 * c.complexity_cost

        best = min(cands, key=pareto_obj)
        best.confidence = float(np.clip(max(best.confidence, cls.score), 0.0, 1.0))
        best.diagnostics["classifier"] = cls.material
        best.diagnostics["sub_scores"] = cls.sub_scores
        best.diagnostics["selected_by_m5"] = True
        return best

    cand = dispatch(cls.material, version)
    # Cross-check runner-up route if close in classification score (M3/M4)
    if VERSION_ORDER[version] >= 3:
        ordered_sub = sorted(cls.sub_scores.items(), key=lambda kv: kv[1], reverse=True)
        if len(ordered_sub) >= 2 and ordered_sub[1][1] >= 0.46 and ordered_sub[1][1] >= ordered_sub[0][1] - 0.12:
            alt = dispatch(ordered_sub[1][0], version)  # type: ignore[arg-type]
            c_de = cand.predicted_oklab_de if cand.predicted_oklab_de is not None else 99.0
            a_de = alt.predicted_oklab_de if alt.predicted_oklab_de is not None else 99.0
            if a_de + 0.35 < c_de:
                cand = alt

    cand.confidence = float(np.clip(max(cand.confidence, cls.score), 0.0, 1.0))
    cand.diagnostics["classifier"] = cls.material
    cand.diagnostics["sub_scores"] = cls.sub_scores
    return cand
