"""Track 01: Spheres & Nanoparticle 3D Lighting Reconstruction (Pure SVG 1.1).

Implements three distinct mathematical routes for 3D spherical, ellipsoidal,
metallic/glossy, dual-lit, and dark-ringed nanoparticle shading:

- Route A: Single non-centered elliptical ``<radialGradient>`` with continuous
  Variable-Projection optimization of ``(cx, cy, fx, fy, r, sy, angle)`` and
  OKLab-adaptive multi-stop ridge+smoothness LSQ (used in M1 and M2).
- Route B: Physics-guided 3D hemisphere normal-field inversion
  ``N = (u, v, sqrt(1 - u^2 - v^2))`` fitting ambient + wrap Lambertian diffuse
  + Blinn-Phong specular + Fresnel rim-bounce / off-axis secondary illumination
  in linear RGB, decomposed into 2-3 layered pure-SVG ``<radialGradient>``
  primitives with ``stop-opacity`` bell falloffs inside ``<clipPath>`` plus
  closed-form Porter-Duff joint polish (used in M3/M4).
- Route C: General geometry + color-physics swallowed-core & ring-bounded
  nanoparticle recovery (handles solid-collapsed outer rings such as the
  solid lipid nanoparticle class, hollow rings with missing cores, and overlaid
  text/stroke outlier exclusion without any hardcoded coordinates or colors).

Strict guarantees:
- Pure standard SVG 1.1 only (zero ``<image>``, zero ``<filter>``/blur, zero
  ``<meshgradient>``).
- Illustrator-safe focal clamp ``||f - c|| <= 0.85 * r`` everywhere.
- Deterministic output, zero NaN/Inf, zero per-image/coord/RGB hacks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize, nnls

from ..color import (
    adaptive_knot_offsets,
    eval_stops_srgb,
    fit_stops_lsq,
    hex_to_rgb,
    linear_to_srgb,
    oklab_delta_e,
    rgb_luma,
    rgb_to_oklab,
    simplify_stops,
    srgb_to_linear,
)
from ..raster import eval_paint_on_grid, render_candidate_fast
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

TRACK_ID = "t01_spheres"
_MAX_FOCAL_RATIO = 0.84  # strictly inside 0.85 Illustrator/SVG safety bound
_BEZIER_KAPPA = 0.5522847498


# ---------------------------------------------------------------------------
# Geometric & Photometric Analysis Helpers
# ---------------------------------------------------------------------------


@dataclass
class _EllipseFit:
    cx: float  # global SVG coords
    cy: float
    rx: float  # major semi-axis (>= ry)
    ry: float  # minor semi-axis
    angle_deg: float  # rotation of major axis in degrees
    ellipse_iou: float
    circularity: float
    solidity: float
    rect_ratio: float
    aspect: float
    max_dt: float


def _fmt_num(v: float, decimals: int = 2) -> str:
    if not math.isfinite(v):
        v = 0.0
    if abs(v) < 10 ** (-decimals):
        v = 0.0
    s = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _build_gradient_transform(cx: float, cy: float, angle_deg: float, sy: float) -> str | None:
    """Build Illustrator-safe SVG 1.1 gradientTransform for an elliptical radialGradient."""
    if abs(sy - 1.0) < 0.025:
        return None
    parts = [f"translate({_fmt_num(cx, 2)} {_fmt_num(cy, 2)})"]
    if abs(angle_deg % 180.0) > 0.4 and abs((angle_deg % 180.0) - 180.0) > 0.4:
        parts.append(f"rotate({_fmt_num(angle_deg, 2)})")
    parts.append(f"scale(1 {_fmt_num(sy, 4)})")
    parts.append(f"translate({_fmt_num(-cx, 2)} {_fmt_num(-cy, 2)})")
    return " ".join(parts)


def ellipse_to_bezier_path(cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> str:
    """Emit a pure 4-segment cubic Bezier SVG path for an ellipse (exact in all renderers)."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def pt(lx: float, ly: float) -> tuple[float, float]:
        return (cx + ca * lx - sa * ly, cy + sa * lx + ca * ly)

    kx = _BEZIER_KAPPA * rx
    ky = _BEZIER_KAPPA * ry
    p0 = pt(rx, 0.0)
    c01, c02, p1 = pt(rx, ky), pt(kx, ry), pt(0.0, ry)
    c11, c12, p2 = pt(-kx, ry), pt(-rx, ky), pt(-rx, 0.0)
    c21, c22, p3 = pt(-rx, -ky), pt(-kx, -ry), pt(0.0, -ry)
    c31, c32 = pt(kx, -ry), pt(rx, -ky)

    def f2(p: tuple[float, float]) -> str:
        return f"{_fmt_num(p[0], 2)} {_fmt_num(p[1], 2)}"

    return (
        f"M {f2(p0)} "
        f"C {f2(c01)} {f2(c02)} {f2(p1)} "
        f"C {f2(c11)} {f2(c12)} {f2(p2)} "
        f"C {f2(c21)} {f2(c22)} {f2(p3)} "
        f"C {f2(c31)} {f2(c32)} {f2(p0)} Z"
    )


def _contour_to_smooth_path(contour: np.ndarray, x0: int, y0: int, eps_frac: float = 0.008) -> str:
    """Convert a closed OpenCV contour to a clean smooth SVG cubic-Bezier path."""
    peri = float(cv2.arcLength(contour, True))
    eps = max(0.75, eps_frac * peri)
    approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2).astype(np.float64)
    if approx.shape[0] < 3:
        approx = contour.reshape(-1, 2).astype(np.float64)
    pts = approx + np.array([x0 + 0.5, y0 + 0.5], dtype=np.float64)
    n = len(pts)
    if n < 3:
        return ""
    # Catmull-Rom to cubic Bezier closed spline for C1 smoothness
    segs: list[str] = [f"M {_fmt_num(pts[0, 0], 2)} {_fmt_num(pts[0, 1], 2)}"]
    tension = 1.0 / 6.0
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        c1 = p1 + (p2 - p0) * tension
        c2 = p2 - (p3 - p1) * tension
        segs.append(
            f"C {_fmt_num(c1[0], 2)} {_fmt_num(c1[1], 2)} "
            f"{_fmt_num(c2[0], 2)} {_fmt_num(c2[1], 2)} "
            f"{_fmt_num(p2[0], 2)} {_fmt_num(p2[1], 2)}"
        )
    segs.append("Z")
    return " ".join(segs)


def _ellipse_mask_iou(
    mask: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    rx: float,
    ry: float,
    angle_deg: float,
) -> float:
    bh, bw = mask.shape
    if rx <= 0.5 or ry <= 0.5:
        return 0.0
    ys, xs = np.mgrid[:bh, :bw]
    dx = (xs + 0.5) - cx_loc
    dy = (ys + 0.5) - cy_loc
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    u = (ca * dx + sa * dy) / rx
    v = (-sa * dx + ca * dy) / ry
    em = (u * u + v * v) <= 1.0
    inter = int(np.count_nonzero(mask & em))
    union = int(np.count_nonzero(mask | em))
    return float(inter) / max(union, 1)


def _fit_region_ellipse(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> _EllipseFit:
    """Fit best geometric ellipse to a region binary mask using both moments and contour fit."""
    x0, y0, x1, y1 = bbox
    bh, bw = mask.shape
    m_u8 = mask.astype(np.uint8)
    area = int(np.count_nonzero(m_u8))
    if area < 4:
        return _EllipseFit(
            cx=x0 + 0.5 * bw,
            cy=y0 + 0.5 * bh,
            rx=max(1.0, 0.5 * bw),
            ry=max(1.0, 0.5 * bh),
            angle_deg=0.0,
            ellipse_iou=0.0,
            circularity=0.0,
            solidity=0.0,
            rect_ratio=0.0,
            aspect=1.0,
            max_dt=0.0,
        )

    dt = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
    max_dt = float(dt.max())

    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        peri = float(cv2.arcLength(main_cnt, True))
        hull = cv2.convexHull(main_cnt)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = min(1.0, float(area) / hull_area)
        circularity = min(1.0, 4.0 * math.pi * float(area) / max(peri * peri, 1e-6))
        (_, _), (mr_w, mr_h), _ = cv2.minAreaRect(main_cnt)
        min_rect_area = max(float(mr_w * mr_h), 1.0)
        rect_ratio = min(1.0, float(area) / min_rect_area)
    else:
        main_cnt = None
        solidity = 1.0
        circularity = 0.0
        rect_ratio = float(area) / max(float(bw * bh), 1.0)

    # Candidate 1: second-moment inertia ellipse
    ys, xs = np.nonzero(mask)
    xf = xs.astype(np.float64) + 0.5
    yf = ys.astype(np.float64) + 0.5
    mx, my = float(xf.mean()), float(yf.mean())
    dx, dy = xf - mx, yf - my
    cxx = float(np.mean(dx * dx))
    cyy = float(np.mean(dy * dy))
    cxy = float(np.mean(dx * dy))
    tr = cxx + cyy
    det_term = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lam1 = max(0.25, 0.5 * (tr + det_term))
    lam2 = max(0.25, 0.5 * (tr - det_term))
    rx_m = 2.0 * math.sqrt(lam1)
    ry_m = 2.0 * math.sqrt(lam2)
    ang_m = 0.5 * math.degrees(math.atan2(2.0 * cxy, cxx - cyy))
    candidates: list[tuple[float, float, float, float, float]] = [(mx, my, rx_m, ry_m, ang_m)]

    # Candidate 2: OpenCV contour fitEllipse
    if main_cnt is not None and len(main_cnt) >= 5:
        try:
            (ecx, ecy), (w_e, h_e), ang_e = cv2.fitEllipse(main_cnt)
            if math.isfinite(ecx) and math.isfinite(ecy) and w_e > 1.0 and h_e > 1.0:
                if h_e > w_e:
                    rx_c, ry_c = 0.5 * h_e, 0.5 * w_e
                    ang_c = ang_e + 90.0
                else:
                    rx_c, ry_c = 0.5 * w_e, 0.5 * h_e
                    ang_c = ang_e
                if rx_c < 2.5 * max(bw, bh) and ry_c < 2.5 * max(bw, bh):
                    candidates.append((ecx + 0.5, ecy + 0.5, rx_c, ry_c, ang_c))
        except cv2.error:
            pass

    # Candidate 3: inscribed circle at max distance transform
    max_y, max_x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    if max_dt >= 2.0:
        candidates.append((float(max_x) + 0.5, float(max_y) + 0.5, max_dt, max_dt, 0.0))

    best = candidates[0]
    best_iou = -1.0
    for cand in candidates:
        iou = _ellipse_mask_iou(mask, *cand)
        if iou > best_iou:
            best_iou = iou
            best = cand

    cx_loc, cy_loc, rx, ry, ang = best
    if ry > rx:
        rx, ry = ry, rx
        ang += 90.0
    ang = ((ang + 90.0) % 180.0) - 90.0
    aspect = float(rx) / max(float(ry), 1e-3)
    return _EllipseFit(
        cx=x0 + cx_loc,
        cy=y0 + cy_loc,
        rx=float(rx),
        ry=float(ry),
        angle_deg=float(ang),
        ellipse_iou=float(best_iou),
        circularity=float(circularity),
        solidity=float(solidity),
        rect_ratio=float(rect_ratio),
        aspect=float(aspect),
        max_dt=max_dt,
    )


def _get_clean_interior_mask(
    region: MaterialRegion,
    ell: _EllipseFit,
    context: SceneContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean_mask, distance_transform) with AA-rim and stroke protection."""
    mask = region.mask.astype(bool)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    area = int(np.count_nonzero(mask))

    if region.pure_mask is not None and region.pure_mask.shape == mask.shape:
        pm = region.pure_mask.astype(bool) & mask
    else:
        pm = np.zeros_like(mask)

    min_keep = max(16, int(0.22 * area))
    if int(np.count_nonzero(pm)) >= min_keep:
        clean = pm.copy()
    else:
        r_erode = max(1.0, min(2.0, 0.09 * min(ell.rx, ell.ry)))
        clean = mask & (dt >= r_erode)
        if int(np.count_nonzero(clean)) < max(12, int(0.18 * area)):
            clean = mask & (dt >= 1.0)
        if int(np.count_nonzero(clean)) < 8:
            clean = mask.copy()

    if context is not None and context.stroke_mask is not None:
        x0, y0, x1, y1 = region.bbox
        sm = context.stroke_mask[y0:y1, x0:x1]
        if sm.shape == clean.shape:
            trimmed = clean & (~sm.astype(bool))
            if int(np.count_nonzero(trimmed)) >= max(12, int(0.35 * np.count_nonzero(clean))):
                clean = trimmed

    return clean, dt


def _normalized_sphere_coords(
    xs: np.ndarray,
    ys: np.ndarray,
    ell: _EllipseFit,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map global (xs, ys) to ellipse-normalized (u, v) and hemisphere normal z-component Nz."""
    rad = math.radians(ell.angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = xs - ell.cx
    dy = ys - ell.cy
    u = (ca * dx + sa * dy) / max(ell.rx, 1.0)
    v = (-sa * dx + ca * dy) / max(ell.ry, 1.0)
    r2 = u * u + v * v
    # Soft-clamp points slightly outside fitted ellipse onto limb
    over = r2 > 0.996
    if np.any(over):
        sc = np.sqrt(0.996 / np.maximum(r2[over], 1e-6))
        u = u.copy()
        v = v.copy()
        u[over] *= sc
        v[over] *= sc
        r2 = u * u + v * v
    nz = np.sqrt(np.maximum(1e-4, 1.0 - r2))
    return u, v, nz


def _radial_t_elliptical(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    fx: float,
    fy: float,
    r: float,
    sy: float,
    angle_deg: float,
) -> np.ndarray:
    """Exact SVG 1.1 radial gradient parameter t in [0, 1] matching eval_paint_on_grid."""
    r_safe = max(1e-2, float(r))
    # Enforce focal safety ||f - c|| <= _MAX_FOCAL_RATIO * r
    fdx = float(fx) - float(cx)
    fdy = float(fy) - float(cy)
    fdist = math.hypot(fdx, fdy)
    flim = _MAX_FOCAL_RATIO * r_safe
    if fdist > flim and fdist > 1e-6:
        sc = flim / fdist
        fx = float(cx) + fdx * sc
        fy = float(cy) + fdy * sc

    if abs(sy - 1.0) >= 0.025:
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx0 = xs - cx
        dy0 = ys - cy
        u = ca * dx0 + sa * dy0
        v = (-sa * dx0 + ca * dy0) / max(sy, 1e-3)
        xg = cx + u
        yg = cy + v
    else:
        xg = xs
        yg = ys

    vx = cx - fx
    vy = cy - fy
    dx = xg - fx
    dy = yg - fy
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        t = np.hypot(dx, dy) / r_safe
    else:
        a_coef = max(r_safe * r_safe - (vx * vx + vy * vy), 1e-6)
        b_coef = dx * vx + dy * vy
        c_coef = dx * dx + dy * dy
        disc = np.maximum(0.0, b_coef * b_coef + a_coef * c_coef)
        t = (-b_coef + np.sqrt(disc)) / a_coef
    return np.clip(t, 0.0, 1.0)


def _fast_solve_stops_array(
    t: np.ndarray,
    y_rgb: np.ndarray,
    offs: np.ndarray,
    w: np.ndarray,
    ridge: float = 1e-2,
    smooth_reg: float = 2e-2,
) -> np.ndarray:
    """Fast vectorized closed-form piecewise-linear stop RGB solver (no Stop object alloc)."""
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
        np.add.at(b[:, ch], idx, w0 * y_rgb[:, ch])
        np.add.at(b[:, ch], idx + 1, w1 * y_rgb[:, ch])

    wsum = float(np.sum(w))
    scale = wsum / max(k, 1)
    mean_rgb = np.sum(y_rgb * w[:, None], axis=0) / max(wsum, 1e-9)
    A += (ridge * scale) * np.eye(k)
    b += (ridge * scale) * mean_rgb[None, :]
    if k >= 3 and smooth_reg > 0.0:
        D2 = np.zeros((k - 2, k), dtype=np.float64)
        for i in range(k - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        A += (smooth_reg * scale) * (D2.T @ D2)

    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.clip(sol, 0.0, 255.0)


def _eval_stops_fast(t: np.ndarray, offs: np.ndarray, cols: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(offs, t, side="right") - 1, 0, offs.size - 2)
    denom = np.maximum(offs[idx + 1] - offs[idx], 1e-6)
    alpha = np.clip((t - offs[idx]) / denom, 0.0, 1.0)
    return cols[idx] * (1.0 - alpha[:, None]) + cols[idx + 1] * alpha[:, None]


def _stratified_subsample(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    max_n: int = 1600,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified subsample preserving specular tail and uniform spatial coverage."""
    n = xs.size
    if n <= max_n:
        return xs, ys, rgb, weights
    lum = rgb_luma(rgb)
    # Keep top 5% brightest pixels (specular peak) + deterministic uniform stride over the rest
    p95 = float(np.percentile(lum, 95.0))
    hi_idx = np.nonzero(lum >= p95)[0]
    hi_cap = min(hi_idx.size, max_n // 5)
    if hi_idx.size > hi_cap:
        hi_sel = hi_idx[np.linspace(0, hi_idx.size - 1, hi_cap, dtype=int)]
    else:
        hi_sel = hi_idx
    rem_budget = max_n - hi_sel.size
    all_sel = np.linspace(0, n - 1, rem_budget, dtype=int)
    sel = np.unique(np.concatenate([hi_sel, all_sel]))
    return xs[sel], ys[sel], rgb[sel], weights[sel]


# ---------------------------------------------------------------------------
# Route C Core Detector: Swallowed-Core & Ring-Bounded Nanoparticle Analysis
# ---------------------------------------------------------------------------


@dataclass
class _SwallowedCoreProbe:
    detected: bool
    confidence: float
    kind: str  # "solid_collapsed_ring" | "hollow_ring" | "none"
    ring_color: RGB
    ring_width: float
    core_mask: np.ndarray | None
    clean_core_mask: np.ndarray | None
    text_outlier_mask: np.ndarray | None
    collapsed_de: float
    ring_azimuth_cov: float


def _probe_swallowed_core(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> _SwallowedCoreProbe:
    """Physics + geometry detector for dark/colored rings that swallowed a smooth bright core.

    Zero hardcoded coordinates, colors, or sizes: detects two-zone azimuthal ring
    consistency vs smooth high-contrast interior (robustly ignoring thin overlaid
    text or vector strokes).
    """
    none_probe = _SwallowedCoreProbe(False, 0.0, "none", (0, 0, 0), 0.0, None, None, None, 0.0, 0.0)
    if region.is_stroke_or_text or region.area < 400 or min(region.width, region.height) < 24:
        return none_probe
    h_img, w_img = orig_rgb.shape[:2]
    if region.is_background_touching and region.area > 0.25 * h_img * w_img:
        return none_probe

    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    mask = region.mask.astype(bool)
    if patch.shape[:2] != mask.shape:
        return none_probe

    # Fill internal occlusion cutouts (e.g. text glyphs sitting on top of the circle in label_map)
    # for outer-boundary ellipse & distance-transform geometry, while keeping `mask` for valid sampling.
    _pad_g = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    _ff_g = np.zeros((mask.shape[0] + 4, mask.shape[1] + 4), np.uint8)
    cv2.floodFill(_pad_g, _ff_g, (0, 0), 2)
    geom_mask = _pad_g[1:-1, 1:-1] != 2

    ell = _fit_region_ellipse(geom_mask, region.bbox)
    if ell.max_dt < 18.0 or ell.aspect > 2.2 or ell.solidity < 0.72 or ell.ellipse_iou < 0.68:
        return none_probe

    dt = cv2.distanceTransform(geom_mask.astype(np.uint8), cv2.DIST_L2, 5)
    r_max = float(dt.max())

    # Step 1: Probe outer boundary annulus
    probe_w = max(2.0, min(6.0, 0.10 * r_max))
    outer_band = mask & (dt >= 1.0) & (dt <= probe_w)
    deep_inner = mask & (dt >= max(8.0, 0.22 * r_max))
    if int(np.count_nonzero(outer_band)) < 40 or int(np.count_nonzero(deep_inner)) < 120:
        return none_probe

    # Candidate ring color: robust median of outer boundary annulus
    outer_pix = patch[outer_band]
    ring_med = np.median(outer_pix, axis=0)
    ring_rgb: RGB = (int(round(ring_med[0])), int(round(ring_med[1])), int(round(ring_med[2])))

    # Check if region's base/collapsed paint matches the outer ring rather than interior
    paint_rgb: np.ndarray | None = None
    if region.orig_paint_hex and region.orig_paint_hex.strip().startswith("#"):
        try:
            paint_rgb = np.array(hex_to_rgb(region.orig_paint_hex), dtype=np.float64)
        except ValueError:
            paint_rgb = None
    if paint_rgb is None and context is not None and context.base_rendered_rgb is not None:
        ren_patch = context.base_rendered_rgb[y0:y1, x0:x1]
        if ren_patch.shape[:2] == mask.shape:
            paint_rgb = np.median(ren_patch[deep_inner], axis=0).astype(np.float64)

    # Check azimuthal coverage of outer ring matching ring_rgb (distinguishes closed rings from lit spheres!)
    oy, ox = np.nonzero(outer_band)
    ang = np.arctan2((oy + 0.5) - (ell.cy - y0), (ox + 0.5) - (ell.cx - x0))
    n_sec = 16
    sec_idx = np.clip(((ang + math.pi) / (2.0 * math.pi) * n_sec).astype(int), 0, n_sec - 1)
    ring_de_outer = oklab_delta_e(outer_pix, np.broadcast_to(ring_med, outer_pix.shape))
    sec_match = 0
    sec_valid = 0
    for s in range(n_sec):
        sm = sec_idx == s
        if int(np.count_nonzero(sm)) >= 3:
            sec_valid += 1
            if float(np.median(ring_de_outer[sm])) < 20.0:
                sec_match += 1
    az_cov = float(sec_match) / max(sec_valid, 1)
    ring_iqr = float(np.percentile(ring_de_outer, 75.0))
    if az_cov < 0.72 or ring_iqr > 16.0:
        return none_probe

    # When no collapsed fill metadata exists, enforce stricter ring uniformity
    has_collapse_meta = (paint_rgb is not None) or region.has_outer_ring_stroke
    if not has_collapse_meta and (az_cov < 0.85 or ring_iqr > 12.0):
        return none_probe

    # If region has explicit orig_paint_hex or rendered base, verify outer ring consistency
    if paint_rgb is not None:
        # Compare ring_med vs paint_rgb
        ring_vs_paint = float(oklab_delta_e(ring_med, paint_rgb))
        # Also allow a dark/colored ring even if orig_paint_hex is slightly averaged with AA
        if ring_vs_paint > 26.0 and not region.has_outer_ring_stroke:
            # Still check if base_rendered_rgb collapsed the interior to a solid wrong color
            if context is None or context.base_rendered_rgb is None:
                return none_probe

    # Step 2: Analyze deep interior & reject thin high-contrast text/stroke outliers
    patch_f = patch.astype(np.float64)
    de_all_to_ring = oklab_delta_e(patch_f, np.broadcast_to(ring_med, patch_f.shape))
    deep_de_ring = de_all_to_ring[deep_inner]
    non_ring_frac = float(np.mean(deep_de_ring > 18.0))
    if non_ring_frac < 0.55:
        return none_probe

    # Unsupervised local median filter to estimate smooth interior field & isolate thin dark text glyphs
    ksize = int(max(9, min(25, round(0.14 * r_max))))
    if ksize % 2 == 0:
        ksize += 1
    # Replace non-interior pixels with interior bright-mode median before medianBlur to prevent ring bleed
    non_ring_deep = deep_inner & (de_all_to_ring > 18.0)
    fill_med = np.median(patch[non_ring_deep], axis=0).astype(np.uint8)
    tmp_patch = np.where(mask[..., None] & (de_all_to_ring[..., None] > 16.0), patch, fill_med[None, None, :])
    smooth_patch = cv2.medianBlur(tmp_patch.astype(np.uint8), ksize)
    de_to_smooth = oklab_delta_e(patch_f, smooth_patch.astype(np.float64))

    text_outlier = (de_to_smooth > 13.0) & deep_inner
    if context is not None and context.stroke_mask is not None:
        csm = context.stroke_mask[y0:y1, x0:x1]
        if csm.shape == mask.shape:
            text_outlier = text_outlier | (csm.astype(bool) & deep_inner)
    # Dilate text outliers by 1 px to clean text AA fringes
    if np.any(text_outlier):
        text_outlier = cv2.dilate(text_outlier.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)

    clean_deep = deep_inner & (~text_outlier) & (de_all_to_ring > 16.0)
    if int(np.count_nonzero(clean_deep)) < max(80, int(0.35 * np.count_nonzero(deep_inner))):
        return none_probe

    # Verify interior is smooth (low residual to spatial median) and strongly differs from ring
    smooth_resid = float(np.median(de_to_smooth[clean_deep]))
    if smooth_resid > 5.5:
        return none_probe

    interior_vs_ring_de = float(np.median(de_all_to_ring[clean_deep]))
    if interior_vs_ring_de < 20.0:
        return none_probe

    # Verify collapsed state if base_rendered_rgb or orig_paint_hex is known
    collapsed_de = interior_vs_ring_de
    if context is not None and context.base_rendered_rgb is not None:
        ren_patch = context.base_rendered_rgb[y0:y1, x0:x1]
        if ren_patch.shape[:2] == mask.shape:
            collapsed_de = float(np.median(oklab_delta_e(patch_f[clean_deep], ren_patch[clean_deep].astype(np.float64))))
            if collapsed_de < 15.0:
                return none_probe
    elif paint_rgb is not None:
        collapsed_de = float(np.median(oklab_delta_e(patch_f[clean_deep], np.broadcast_to(paint_rgb, patch_f[clean_deep].shape))))
        if collapsed_de < 18.0:
            return none_probe

    # Step 3: Measure exact ring thickness from radial transition of d_ring(dt)
    max_probe_r = int(min(0.40 * r_max, max(12.0, 0.25 * r_max)))
    ring_thresh = max(14.0, 0.50 * interior_vs_ring_de)
    w_ring = 0.0
    for d_bin in range(1, max_probe_r + 1):
        bm = mask & (dt >= d_bin - 0.5) & (dt < d_bin + 0.5) & (~text_outlier)
        if int(np.count_nonzero(bm)) < 10:
            continue
        if float(np.median(de_all_to_ring[bm])) > ring_thresh:
            w_ring = max(1.0, float(d_bin) - 0.5)
            break

    min_ring_w = 3.0 if has_collapse_meta else 4.0
    if w_ring < min_ring_w:
        return none_probe
    if not has_collapse_meta and interior_vs_ring_de < 26.0:
        return none_probe

    # Verify sharp step discontinuity across inner ring boundary (rejects smooth gradient rims)
    in_ring_m = mask & (dt >= 1.0) & (dt <= max(1.5, 0.75 * w_ring)) & (~text_outlier)
    near_core_m = mask & (dt >= w_ring + 2.0) & (dt <= w_ring + 9.0) & (~text_outlier)
    if int(np.count_nonzero(in_ring_m)) >= 12 and int(np.count_nonzero(near_core_m)) >= 20:
        step_jump = float(np.median(de_all_to_ring[near_core_m])) - float(np.median(de_all_to_ring[in_ring_m]))
        if step_jump < 16.0:
            return none_probe

    # Step 4: Extract exact inner core mask (filling internal text glyph holes!)
    raw_core = mask & (dt >= max(1.5, 0.60 * w_ring)) & ((de_all_to_ring > ring_thresh) | text_outlier)
    # Keep largest connected component
    num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(raw_core.astype(np.uint8))
    if num_cc <= 1:
        return none_probe
    best_cc = 1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))
    core_mask = labels_cc == best_cc
    # Fill any interior holes (e.g. from thick black text letters inside the core)
    bh, bw = core_mask.shape
    flood = core_mask.astype(np.uint8).copy()
    ff_mask = np.zeros((bh + 2, bw + 2), np.uint8)
    # Flood-fill background from border pixels (padded by 1 to guarantee outside connectivity)
    padded = np.pad(flood, 1, mode="constant", constant_values=0)
    ff_pad = np.zeros((bh + 4, bw + 4), np.uint8)
    cv2.floodFill(padded, ff_pad, (0, 0), 2)
    core_filled = (padded[1:-1, 1:-1] != 2) & geom_mask
    if int(np.count_nonzero(core_filled)) < 120:
        return none_probe

    # Clean interior mask for gradient fitting (eroded 2 px from ring boundary, excluding text/cutouts)
    core_dt = cv2.distanceTransform(core_filled.astype(np.uint8), cv2.DIST_L2, 5)
    core_erode = max(1.5, min(3.0, 0.04 * float(core_dt.max())))
    clean_core = core_filled & mask & (core_dt >= core_erode) & (~text_outlier)
    if int(np.count_nonzero(clean_core)) < 40:
        clean_core = core_filled & mask & (~text_outlier)

    # Re-estimate ring_color cleanly from the actual outer ring annulus (mask & ~core_filled)
    actual_ring = mask & (~core_filled) & (dt >= 1.0)
    if int(np.count_nonzero(actual_ring)) >= 20:
        # Take pixels in the interior of the ring (exclude 1px transition fringes)
        ring_dt = cv2.distanceTransform((mask & (~core_filled)).astype(np.uint8), cv2.DIST_L2, 5)
        ring_core_px = actual_ring & (ring_dt >= max(1.0, 0.4 * float(ring_dt.max())))
        if int(np.count_nonzero(ring_core_px)) >= 15:
            rm = np.median(patch[ring_core_px], axis=0)
            ring_rgb = (int(round(rm[0])), int(round(rm[1])), int(round(rm[2])))

    conf = min(
        1.0,
        0.45 * min(1.0, (collapsed_de - 14.0) / 30.0)
        + 0.35 * min(1.0, (az_cov - 0.65) / 0.30)
        + 0.20 * max(0.0, 1.0 - smooth_resid / 6.0),
    )
    return _SwallowedCoreProbe(
        detected=True,
        confidence=float(max(0.65, conf)),
        kind="solid_collapsed_ring",
        ring_color=ring_rgb,
        ring_width=float(w_ring),
        core_mask=core_filled,
        clean_core_mask=clean_core,
        text_outlier_mask=text_outlier,
        collapsed_de=float(collapsed_de),
        ring_azimuth_cov=float(az_cov),
    )


# ---------------------------------------------------------------------------
# Public Track API 1: score_region
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Return suitability score in [0.0, 1.0] for 3D sphere/nanoparticle reconstruction."""
    if region.is_stroke_or_text or region.area < 36 or min(region.width, region.height) < 6:
        return 0.0
    h_img, w_img = orig_rgb.shape[:2]
    if region.is_background_touching and region.area > 0.18 * h_img * w_img:
        return 0.0

    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1]
    if patch.shape[:2] != region.mask.shape:
        return 0.0

    # Fast check for swallowed-core ringed nanoparticle
    probe = _probe_swallowed_core(region, orig_rgb, context)
    if probe.detected:
        return float(np.clip(0.80 + 0.18 * probe.confidence, 0.0, 0.98))

    ell = _fit_region_ellipse(region.mask, region.bbox)
    if ell.aspect > 2.4 or ell.ellipse_iou < 0.58:
        return 0.0

    # 1. Geometric ellipticity / compactness score
    iou_score = float(np.clip((ell.ellipse_iou - 0.62) / 0.32, 0.0, 1.0))
    circ_score = float(np.clip((ell.circularity - 0.52) / 0.40, 0.0, 1.0))
    sol_score = float(np.clip((ell.solidity - 0.72) / 0.25, 0.0, 1.0))
    asp_score = 1.0 if ell.aspect <= 1.45 else float(np.clip(1.0 - (ell.aspect - 1.45) / 0.95, 0.0, 1.0))
    geo_score = (0.55 * iou_score + 0.25 * circ_score + 0.20 * sol_score) * asp_score

    # Penalize rectangles / rounded boxes (minAreaRect ratio ~ 0.92..1.0 vs ellipse pi/4 ~ 0.785)
    if ell.rect_ratio > 0.88 and ell.ellipse_iou < 0.90:
        geo_score *= max(0.05, 1.0 - (ell.rect_ratio - 0.86) * 7.5)
    if geo_score < 0.10:
        return 0.0

    # 2. Photometric 3D radial/spherical dome shading score
    clean, _ = _get_clean_interior_mask(region, ell, context)
    ys_loc, xs_loc = np.nonzero(clean)
    if xs_loc.size < 12:
        return 0.0
    rgb_pix = patch[ys_loc, xs_loc].astype(np.float64)
    lab_pix = rgb_to_oklab(rgb_pix)

    # OKLab perceptual shading span (p95 - p5 distance from median)
    med_lab = np.median(lab_pix, axis=0)
    de_from_med = np.linalg.norm(lab_pix - med_lab[None, :], axis=1) * 100.0
    de_span = float(np.percentile(de_from_med, 95.0)) * 2.0
    if de_span < 2.5:
        # Essentially a flat solid circle -> low sphere shading score
        return float(min(0.12, 0.04 * de_span * geo_score))

    span_factor = float(np.clip((de_span - 2.5) / 14.0, 0.15, 1.0))

    # Fit linear plane vs 2D quadratic dome on luminance in normalized (u, v)
    xs_g = x0 + xs_loc.astype(np.float64) + 0.5
    ys_g = y0 + ys_loc.astype(np.float64) + 0.5
    u, v, _ = _normalized_sphere_coords(xs_g, ys_g, ell)
    lum = rgb_luma(rgb_pix)
    lum_var = float(np.var(lum))
    if lum_var < 2.0:
        # Pure chromatic shading with flat luminance: check OKLab a/b smoothness
        ch_var = float(np.sum(np.var(lab_pix[:, 1:], axis=0)))
        if ch_var < 1e-4:
            return float(0.1 * geo_score)
        lum = lab_pix[:, 1] * 100.0 + lab_pix[:, 2] * 100.0
        lum_var = max(float(np.var(lum)), 1e-4)

    # Peak interiority & radial correlation from top-5% highlight centroid
    p95_l = float(np.percentile(lum, 95.0))
    hi_m = lum >= p95_l
    pu = float(np.mean(u[hi_m]))
    pv = float(np.mean(v[hi_m]))
    peak_r = math.hypot(pu, pv)
    d_peak = np.hypot(u - pu, v - pv)
    if float(np.std(d_peak)) > 1e-4:
        rad_corr = float(-np.corrcoef(d_peak, lum)[0, 1])
    else:
        rad_corr = 0.0

    # Fit linear plane, quadratic dome (Winsorized against sharp specular spikes), and radial-dome basis
    lum_win = np.clip(lum, float(np.percentile(lum, 4.0)), float(np.percentile(lum, 92.0)))
    lum_win_var = max(float(np.var(lum_win)), 1e-4)

    X_lin = np.column_stack([np.ones_like(u), u, v])
    X_quad = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    X_rad = np.column_stack([np.ones_like(u), u, v, d_peak, d_peak * d_peak])

    c_lin, *_ = np.linalg.lstsq(X_lin, lum, rcond=None)
    c_quad, *_ = np.linalg.lstsq(X_quad, lum_win, rcond=None)
    c_rad, *_ = np.linalg.lstsq(X_rad, lum, rcond=None)

    r2_lin = max(0.0, 1.0 - float(np.mean((lum - X_lin @ c_lin) ** 2)) / max(lum_var, 1e-6))
    r2_quad = max(0.0, 1.0 - float(np.mean((lum_win - X_quad @ c_quad) ** 2)) / lum_win_var)
    r2_rad = max(0.0, 1.0 - float(np.mean((lum - X_rad @ c_rad) ** 2)) / max(lum_var, 1e-6))
    r2_smooth = max(r2_quad, r2_rad)

    # High-frequency clutter / porous gravel texture penalty
    if r2_smooth < 0.42:
        return float(0.15 * geo_score * max(0.0, r2_smooth / 0.42))
    smooth_factor = float(np.clip((r2_smooth - 0.38) / 0.45, 0.15, 1.0))

    # Concavity & off-center highlight peak check
    dome_gain = max(0.0, r2_smooth - r2_lin)
    c3, c4, c5 = float(c_quad[3]), float(c_quad[4]), float(c_quad[5])
    tr_h = 2.0 * (c3 + c5)
    disc_h = math.sqrt(max(0.0, (2.0 * (c3 - c5)) ** 2 + 4.0 * c4 * c4))
    eig_max = 0.5 * (tr_h + disc_h)
    eig_min = 0.5 * (tr_h - disc_h)
    is_concave = eig_max < -0.5 and eig_min < -1.5

    dome_bonus = 0.0
    if is_concave:
        dome_bonus += 0.45
    elif eig_min < -1.5:
        dome_bonus += 0.25
    dome_bonus += 0.40 * float(np.clip(dome_gain / 0.08, 0.0, 1.0))
    # Only credit radial correlation when peak is inside the shape or genuine dome curvature exists
    if peak_r < 0.86 or is_concave or dome_gain > 0.025:
        dome_bonus += 0.55 * float(np.clip((rad_corr - 0.35) / 0.48, 0.0, 1.0))
    if peak_r < 0.84:
        dome_bonus += 0.22
    dome_factor = float(np.clip(0.25 + 0.75 * min(1.0, dome_bonus), 0.25, 1.0))

    score = geo_score * span_factor * smooth_factor * dome_factor
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Route A: Single Non-Centered Elliptical <radialGradient> (VarPro Continuous Opt)
# ---------------------------------------------------------------------------


def _eval_candidate_metrics(
    cand: MaterialCandidate,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    eval_mask: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Fast analytical forward render and return (mae, oklab_de, rendered_patch)."""
    x0, y0, x1, y1 = region.bbox
    orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    ren = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=orig_patch)
    m = eval_mask.astype(bool)
    if not np.any(m):
        m = region.mask.astype(bool)
    diff = np.abs(orig_patch[m] - ren[m])
    mae = float(np.mean(diff))
    de = float(np.mean(oklab_delta_e(orig_patch[m], ren[m])))
    return mae, de, ren


def fit_route_a_elliptical_radial(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    ell: _EllipseFit | None = None,
    clean_mask: np.ndarray | None = None,
    pixel_weights: np.ndarray | None = None,
    specular_safe: bool = True,
    rim_protected: bool = True,
    n_stops: int = 7,
    simplify_de: float = 0.55,
    max_iter: int = 180,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Route A: Continuous VarPro optimization of a single non-centered elliptical radialGradient.

    Jointly optimizes ``(cx, cy, fx, fy, r, sy, angle)`` using Powell + Nelder-Mead
    while solving multi-stop colors in closed form via regularized weighted LSQ.
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    if ell is None:
        ell = _fit_region_ellipse(region.mask, region.bbox)

    if clean_mask is None:
        clean_mask, dt = _get_clean_interior_mask(region, ell, context)
    else:
        dt = cv2.distanceTransform(region.mask.astype(np.uint8), cv2.DIST_L2, 5)

    ys_loc, xs_loc = np.nonzero(clean_mask)
    if xs_loc.size < 6:
        ys_loc, xs_loc = np.nonzero(region.mask)
    xs_all = x0 + xs_loc.astype(np.float64) + 0.5
    ys_all = y0 + ys_loc.astype(np.float64) + 0.5
    rgb_all = patch[ys_loc, xs_loc]

    # Rim-protected & specular-safe sample weights
    if pixel_weights is not None:
        w_all = np.asarray(pixel_weights, dtype=np.float64).ravel()
    else:
        w_all = np.ones(xs_all.size, dtype=np.float64)
        if rim_protected:
            dt_vals = dt[ys_loc, xs_loc]
            rim_ramp = np.clip((dt_vals - 0.5) / max(1.5, 0.12 * min(ell.rx, ell.ry)), 0.18, 1.0)
            w_all *= rim_ramp
        if specular_safe:
            lum_all = rgb_luma(rgb_all)
            p93 = float(np.percentile(lum_all, 93.0))
            w_all = np.where(lum_all >= p93, w_all * 1.75, w_all)

    xs_sub, ys_sub, rgb_sub, w_sub = _stratified_subsample(xs_all, ys_all, rgb_all, w_all, max_n=1400)
    # Fast weighted perceptual RGB proxy for inner-loop speed (exact OKLab used for knots/eval)
    y_luma_sub = rgb_luma(rgb_sub)
    w_sub_norm = w_sub / max(float(np.sum(w_sub)), 1e-9)

    # Initial geometry estimates from silhouette ellipse + bright highlight peak
    lum_sub = rgb_luma(rgb_sub)
    p92 = float(np.percentile(lum_sub, 92.0))
    hi = lum_sub >= p92
    px0 = float(np.mean(xs_sub[hi])) if np.any(hi) else ell.cx
    py0 = float(np.mean(ys_sub[hi])) if np.any(hi) else ell.cy

    r0 = max(2.0, ell.rx * 1.06)
    sy0 = float(np.clip(ell.ry / max(ell.rx, 1.0), 0.45, 1.0))
    ang0 = ell.angle_deg

    # Convert initial focal offset into gradient space (inverse ellipse transform)
    def world_to_grad(wx: float, wy: float, cx: float, cy: float, sy: float, ang_deg: float) -> tuple[float, float]:
        if abs(sy - 1.0) < 0.025:
            return wx, wy
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx0, dy0 = wx - cx, wy - cy
        u = ca * dx0 + sa * dy0
        v = (-sa * dx0 + ca * dy0) / max(sy, 1e-3)
        return cx + u, cy + v

    fx0_g, fy0_g = world_to_grad(px0, py0, ell.cx, ell.cy, sy0, ang0)
    dfx0 = (fx0_g - ell.cx) / max(r0, 1.0)
    dfy0 = (fy0_g - ell.cy) / max(r0, 1.0)
    dmag = math.hypot(dfx0, dfy0)
    if dmag > 0.72:
        dfx0 *= 0.72 / dmag
        dfy0 *= 0.72 / dmag
    # Inverse tanh squash mapping R^2 -> disk of radius _MAX_FOCAL_RATIO
    u_scale = math.atanh(min(0.95, dmag / _MAX_FOCAL_RATIO)) / max(dmag, 1e-6) if dmag > 1e-5 else 0.0
    ufx0, ufy0 = dfx0 * u_scale, dfy0 * u_scale

    opt_knots = np.array([0.0, 0.14, 0.34, 0.58, 0.80, 1.0], dtype=np.float64) if specular_safe else np.linspace(0.0, 1.0, 5)
    use_elliptical = specular_safe or ell.aspect > 1.08

    def unpack(params: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
        if use_elliptical:
            dcx, dcy, ufx, ufy, log_rs, log_sy, dang = params
            sy = float(np.clip(sy0 * math.exp(np.clip(log_sy, -0.7, 0.7)), 0.42, 2.2))
            ang = ang0 + float(np.clip(dang, -60.0, 60.0))
        else:
            dcx, dcy, ufx, ufy, log_rs = params
            sy = sy0
            ang = ang0
        cx = ell.cx + float(np.clip(dcx, -0.45, 0.45)) * ell.rx
        cy = ell.cy + float(np.clip(dcy, -0.45, 0.45)) * ell.ry
        r = r0 * math.exp(float(np.clip(log_rs, -0.45, 0.85)))
        umag = math.hypot(float(ufx), float(ufy))
        if umag > 1e-6:
            frac = _MAX_FOCAL_RATIO * math.tanh(umag)
            fx = cx + (float(ufx) / umag) * frac * r
            fy = cy + (float(ufy) / umag) * frac * r
        else:
            fx, fy = cx, cy
        return cx, cy, fx, fy, r, sy, ang

    def objective(params: np.ndarray) -> float:
        cx, cy, fx, fy, r, sy, ang = unpack(params)
        t = _radial_t_elliptical(xs_sub, ys_sub, cx, cy, fx, fy, r, sy, ang)
        cols = _fast_solve_stops_array(t, rgb_sub, opt_knots, w_sub, ridge=0.008, smooth_reg=0.014)
        pred = _eval_stops_fast(t, opt_knots, cols)
        # Perceptually weighted luma + sRGB squared error (10x faster than cbrt OKLab in inner loop)
        diff = pred - rgb_sub
        dlum = 0.2126 * diff[:, 0] + 0.7152 * diff[:, 1] + 0.0722 * diff[:, 2]
        err = float(np.sum(w_sub_norm * (1.8 * dlum * dlum + 0.35 * np.sum(diff * diff, axis=1))))
        umag2 = float(params[2] ** 2 + params[3] ** 2)
        return err + 0.25 * max(0.0, umag2 - 2.5)

    # Two deterministic starting guesses: silhouette-centered vs slight counter-shifted center
    if use_elliptical:
        starts = [
            np.array([0.0, 0.0, ufx0, ufy0, 0.0, 0.0, 0.0], dtype=np.float64),
            np.array([-0.10 * dfx0, -0.10 * dfy0, ufx0 * 1.15, ufy0 * 1.15, 0.12, 0.0, 0.0], dtype=np.float64),
        ]
    else:
        starts = [
            np.array([0.0, 0.0, ufx0, ufy0, 0.0], dtype=np.float64),
            np.array([-0.08 * dfx0, -0.08 * dfy0, ufx0 * 1.1, ufy0 * 1.1, 0.10], dtype=np.float64),
        ]

    best_x = starts[0]
    best_val = objective(best_x)
    for st in starts[1:]:
        v = objective(st)
        if v < best_val:
            best_val = v
            best_x = st

    res1 = minimize(
        objective,
        best_x,
        method="Powell",
        options={"maxiter": max(14, max_iter // 4), "maxfev": max_iter * 2, "ftol": 5e-3, "xtol": 4e-3},
    )
    if res1.fun < best_val:
        best_val = float(res1.fun)
        best_x = res1.x

    if specular_safe:
        # Nelder-Mead local refinement for joint (cx, cy, fx, fy, r, sy, angle)
        res2 = minimize(
            objective,
            best_x,
            method="Nelder-Mead",
            options={"maxiter": max(60, max_iter), "xatol": 3e-3, "fatol": 5e-3},
        )
        if res2.fun < best_val:
            best_val = float(res2.fun)
            best_x = res2.x

    cx, cy, fx, fy, r, sy, ang = unpack(best_x)

    # Final high-precision OKLab-adaptive stop fit on ALL clean interior pixels
    t_all = _radial_t_elliptical(xs_all, ys_all, cx, cy, fx, fy, r, sy, ang)
    knots = adaptive_knot_offsets(t_all, rgb_all, n_stops=n_stops)
    if specular_safe and knots.size >= 5:
        # Ensure dense sampling near the specular core t in [0, 0.25]
        if knots[1] > 0.16:
            knots = np.sort(np.unique(np.concatenate([[0.0, 0.10], knots[1:]])))

    stops = fit_stops_lsq(
        t_all,
        rgb_all,
        knots,
        weights=w_all,
        ridge=0.006 if specular_safe else 0.012,
        smooth_reg=0.014 if specular_safe else 0.022,
        suppress_dips=True,
    )

    # Rim anti-whitewash protection: prevent outer stop (t=1) from drifting brighter than outer clean ring
    if rim_protected and len(stops) >= 3:
        outer_m = t_all >= 0.82
        if int(np.count_nonzero(outer_m)) >= 8:
            outer_med = np.median(rgb_all[outer_m], axis=0)
            outer_p90_lum = float(np.percentile(rgb_luma(rgb_all[outer_m]), 90.0))
            last_col = np.array(stops[-1].color, dtype=np.float64)
            if float(rgb_luma(last_col)) > outer_p90_lum + 8.0:
                clamped = 0.65 * outer_med + 0.35 * last_col
                stops = stops[:-1] + (
                    GradientStop(
                        offset=1.0,
                        color=(int(round(clamped[0])), int(round(clamped[1])), int(round(clamped[2]))),
                        opacity=1.0,
                    ),
                )

    stops = simplify_stops(stops, max_de_err=simplify_de, min_stops=3)
    gt = _build_gradient_transform(cx, cy, ang, sy)
    grad = RadialGradientSpec(
        id=f"rg_{region.region_id}",
        cx=cx,
        cy=cy,
        r=r,
        fx=fx,
        fy=fy,
        stops=stops,
        gradient_transform=gt,
    ).clamped_focal(_MAX_FOCAL_RATIO)

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.SPHERE_NANOPARTICLE,
        min_version=EngineVersion.M2 if specular_safe else EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=grad,
        overlays=[],
        replaces_region_ids=[region.region_id],
        complexity_cost=1.0 + 0.05 * len(grad.stops),
        diagnostics={
            "route": "route_a_elliptical_radial",
            "cx": round(grad.cx, 2),
            "cy": round(grad.cy, 2),
            "r": round(grad.r, 2),
            "fx": round(grad.fx, 2),
            "fy": round(grad.fy, 2),
            "sy": round(sy, 4),
            "angle_deg": round(ang, 2),
            "n_stops": len(grad.stops),
        },
    )
    mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb, clean_mask)
    cand.predicted_mae = mae
    cand.predicted_oklab_de = de
    cand.confidence = float(np.clip(1.0 - de / 25.0, 0.1, 0.99))
    return cand


# ---------------------------------------------------------------------------
# Route B: Physics-Guided 3D Hemisphere Normal-Field Inversion + Layered SVG
# ---------------------------------------------------------------------------


@dataclass
class _HemispherePhysicsFit:
    light_dir: np.ndarray  # (3,) unit key light L
    half_vec: np.ndarray  # (3,) unit specular half-vector H_s
    rim_dir: np.ndarray  # (3,) unit rim/secondary light L_2
    wrap_d: float
    gamma_d: float
    shininess: float
    w_graz: float
    gamma_r: float
    beta_2: float
    c_amb: np.ndarray  # (3,) linear RGB
    c_diff: np.ndarray  # (3,) linear RGB
    c_spec: np.ndarray  # (3,) linear RGB
    c_rim: np.ndarray  # (3,) linear RGB
    b_diff: np.ndarray  # (N,) evaluated on all clean pixels
    b_spec: np.ndarray  # (N,)
    b_rim: np.ndarray  # (N,)
    r2_lin: float


def _spherical_to_vec(theta: float, phi: float) -> np.ndarray:
    st = math.sin(theta)
    return np.array([st * math.cos(phi), st * math.sin(phi), math.cos(theta)], dtype=np.float64)


def _solve_nnls_4(B: np.ndarray, Y_lin: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Solve non-negative linear RGB coefficients (4, 3) for basis matrix B (N, 4)."""
    k = B.shape[1]
    # Augment with tiny Tikhonov diagonal for numerical stability
    s = math.sqrt(reg * max(B.shape[0], 1))
    B_aug = np.vstack([B, s * np.eye(k, dtype=np.float64)])
    C = np.zeros((k, 3), dtype=np.float64)
    z_pad = np.zeros(k, dtype=np.float64)
    for ch in range(3):
        y_aug = np.concatenate([Y_lin[:, ch], z_pad])
        C[:, ch], _ = nnls(B_aug, y_aug)
    return C


def _invert_hemisphere_physics(
    u_all: np.ndarray,
    v_all: np.ndarray,
    nz_all: np.ndarray,
    rgb_all: np.ndarray,
    w_all: np.ndarray,
    context: SceneContext | None = None,
) -> _HemispherePhysicsFit:
    """Invert 3D hemisphere Lambertian + Blinn-Phong + Fresnel rim/dual-light model in linear RGB."""
    N_all = np.column_stack([u_all, v_all, nz_all])
    Y_lin_all = srgb_to_linear(rgb_all)

    # Subsample for fast nonlinear parameter search
    n = u_all.size
    if n > 560:
        lum = rgb_luma(rgb_all)
        p95 = float(np.percentile(lum, 95.0))
        hi = np.nonzero(lum >= p95)[0]
        hi_sel = hi[np.linspace(0, hi.size - 1, min(hi.size, 120), dtype=int)] if hi.size > 0 else np.array([], int)
        uni_sel = np.linspace(0, n - 1, 560 - hi_sel.size, dtype=int)
        sel = np.unique(np.concatenate([hi_sel, uni_sel]))
    else:
        sel = np.arange(n)

    N_sub = N_all[sel]
    Y_sub = Y_lin_all[sel]
    sw = np.sqrt(np.maximum(w_all[sel], 1e-4))
    Y_w = Y_sub * sw[:, None]

    # Initialize key light direction from bright centroid (blended with global light prior if faint)
    lum_sub = rgb_luma(rgb_all[sel])
    p92 = float(np.percentile(lum_sub, 92.0))
    hi_m = lum_sub >= p92
    hu = float(np.mean(N_sub[hi_m, 0])) if np.any(hi_m) else -0.35
    hv = float(np.mean(N_sub[hi_m, 1])) if np.any(hi_m) else -0.35
    h_r = math.hypot(hu, hv)
    if h_r < 0.08 and context is not None and context.global_light_dir is not None:
        hu, hv = context.global_light_dir[0] * 0.5, context.global_light_dir[1] * 0.5
        h_r = math.hypot(hu, hv)
    ph_L0 = math.atan2(hv, hu) if h_r > 1e-4 else -2.35
    th_L0 = float(np.clip(math.asin(min(0.95, max(0.15, h_r * 1.45))), 0.20, 1.38))

    # Stage 1a: Fit 1-light ambient + diffuse + Blinn-Phong specular
    def build_b1(params: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        th_L = float(np.clip(params[0], 0.05, 1.48))
        ph_L = float(params[1])
        wrap_d = float(np.clip(params[2], -0.10, 0.45))
        gam_d = float(np.clip(params[3], 0.65, 1.75))
        d_hu = float(np.clip(params[4], -0.35, 0.35))
        d_hv = float(np.clip(params[5], -0.35, 0.35))
        shin = float(np.exp(np.clip(params[6], math.log(6.0), math.log(120.0))))
        L = _spherical_to_vec(th_L, ph_L)
        H0 = L + np.array([0.0, 0.0, 1.0])
        H0 /= max(float(np.linalg.norm(H0)), 1e-6)
        Hs = np.array([H0[0] + d_hu, H0[1] + d_hv, max(0.15, H0[2])], dtype=np.float64)
        Hs /= max(float(np.linalg.norm(Hs)), 1e-6)
        ndotl = np.clip((N @ L + wrap_d) / (1.0 + wrap_d), 0.0, 1.0)
        b_diff = np.power(ndotl, gam_d)
        ndoth = np.clip(N @ Hs, 0.0, 1.0)
        b_spec = np.power(ndoth, shin)
        return L, Hs, np.column_stack([np.ones(N.shape[0]), b_diff, b_spec]), wrap_d, gam_d, shin

    def loss_1(params: np.ndarray) -> float:
        _, _, B, _, _, _ = build_b1(params, N_sub)
        C = _solve_nnls_4(B * sw[:, None], Y_w, reg=1e-4)
        pred = B @ C
        return float(np.mean(((pred - Y_sub) * sw[:, None]) ** 2))

    x1_init = np.array([th_L0, ph_L0, 0.12, 1.0, 0.0, 0.0, math.log(28.0)], dtype=np.float64)
    res1 = minimize(loss_1, x1_init, method="Powell", options={"maxiter": 22, "maxfev": 200, "ftol": 3e-5})
    x1 = res1.x
    L1, Hs1, B1_sub, wrap_d1, gam_d1, shin1 = build_b1(x1, N_sub)
    C1 = _solve_nnls_4(B1_sub * sw[:, None], Y_w, reg=1e-4)
    resid1 = np.maximum(0.0, Y_sub - B1_sub @ C1)
    resid1_mag = np.linalg.norm(resid1, axis=1)

    # Initialize secondary / rim-bounce light from peak positive residual after 1-light fit
    p90_r = float(np.percentile(resid1_mag, 90.0))
    rm_sel = resid1_mag >= max(p90_r, 1e-4)
    if np.any(rm_sel) and float(np.max(resid1_mag)) > 0.03:
        ru = float(np.mean(N_sub[rm_sel, 0]))
        rv = float(np.mean(N_sub[rm_sel, 1]))
        rz = float(np.mean(N_sub[rm_sel, 2]))
        ph_20 = math.atan2(rv, ru)
        th_20 = float(np.clip(math.acos(np.clip(rz, 0.05, 0.98)), 0.25, 1.48))
        # Guess grazing weight: high if residual peaks near outer limb (rz < 0.55)
        w_graz0 = 0.85 if rz < 0.55 else 0.15
    else:
        ph_20 = ph_L0 + math.pi
        th_20 = 1.25
        w_graz0 = 0.85

    # Stage 1b: Refine secondary/rim-bounce basis jointly with key light & specular
    def build_b2(p2: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        th_2 = float(np.clip(p2[0], 0.10, 1.52))
        ph_2 = float(p2[1])
        w_graz = float(np.clip(p2[2], 0.0, 1.0))
        gam_r = float(np.clip(p2[3], 1.1, 3.8))
        beta_2 = float(np.clip(p2[4], 0.7, 3.8))
        L2 = _spherical_to_vec(th_2, ph_2)
        graz = (1.0 - w_graz) + w_graz * np.power(np.clip(1.0 - N[:, 2], 0.0, 1.0), gam_r)
        b_rim = graz * np.power(np.clip(N @ L2, 0.0, 1.0), beta_2)
        return L2, b_rim, w_graz, gam_r, beta_2

    def loss_2(p2: np.ndarray) -> float:
        _, b_rim, _, _, _ = build_b2(p2, N_sub)
        B = np.column_stack([B1_sub, b_rim])
        C = _solve_nnls_4(B * sw[:, None], Y_w, reg=1.5e-4)
        pred = B @ C
        return float(np.mean(((pred - Y_sub) * sw[:, None]) ** 2))

    x2_init = np.array([th_20, ph_20, w_graz0, 2.0, 1.5], dtype=np.float64)
    res2 = minimize(loss_2, x2_init, method="Powell", options={"maxiter": 16, "maxfev": 140, "ftol": 3e-5})
    L2, b_rim_all, w_graz, gam_r, beta_2 = build_b2(res2.x, N_all)

    # Final solve on all clean pixels
    _, _, B1_all, _, _, _ = build_b1(x1, N_all)
    B_all = np.column_stack([B1_all, b_rim_all])
    sw_all = np.sqrt(np.maximum(w_all, 1e-4))
    C_all = _solve_nnls_4(B_all * sw_all[:, None], Y_lin_all * sw_all[:, None], reg=1e-4)
    pred_all = B_all @ C_all
    y_var = max(float(np.var(Y_lin_all)), 1e-6)
    r2_lin = max(0.0, 1.0 - float(np.mean((Y_lin_all - pred_all) ** 2)) / y_var)

    return _HemispherePhysicsFit(
        light_dir=L1,
        half_vec=Hs1,
        rim_dir=L2,
        wrap_d=wrap_d1,
        gamma_d=gam_d1,
        shininess=shin1,
        w_graz=w_graz,
        gamma_r=gam_r,
        beta_2=beta_2,
        c_amb=C_all[0],
        c_diff=C_all[1],
        c_spec=C_all[2],
        c_rim=C_all[3],
        b_diff=B1_all[:, 1],
        b_spec=B1_all[:, 2],
        b_rim=b_rim_all,
        r2_lin=r2_lin,
    )


def _solve_overlay_profile(
    t: np.ndarray,
    tgt: np.ndarray,
    base: np.ndarray,
    w: np.ndarray,
    knots: np.ndarray,
    ov_col_init: np.ndarray,
    *,
    is_specular: bool = False,
    iters: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve monotonic bell-shaped opacity profile a(t) (with a(1)=0) + overlay color.

    Regularization is strictly scaled to pixels INSIDE the active radial disk (t < 0.999)
    with radial-annulus area equalization for crisp specular peaks.
    """
    k_act = knots.size - 1
    ov_col = ov_col_init.copy()
    ops_full = np.zeros(knots.size, dtype=np.float64)
    active_t = t < 0.999
    if int(np.count_nonzero(active_t)) < 3:
        return ops_full, ov_col

    rad_eq = np.clip(1.0 / np.maximum(0.14, t), 1.0, 6.5) if is_specular else np.ones_like(t)
    idx = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, k_act - 1)
    span = np.maximum(knots[idx + 1] - knots[idx], 1e-6)
    frac = np.clip((t - knots[idx]) / span, 0.0, 1.0)
    b0 = np.where(active_t, 1.0 - frac, 0.0)
    b1 = np.where(active_t & (idx + 1 < k_act), frac, 0.0)
    delta_tb = tgt - base

    D2 = np.zeros((k_act - 1, k_act), dtype=np.float64)
    for i in range(k_act - 1):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0 if i + 1 < k_act else 0.0
        if i + 2 < k_act:
            D2[i, i + 2] = 1.0
    D2_gram = D2.T @ D2

    for _ in range(iters):
        delta_cb = ov_col[None, :] - base
        denom = np.sum(delta_cb * delta_cb, axis=1)
        valid = active_t & (denom > 25.0)
        eff_w = np.where(valid, w * rad_eq * denom, 0.0)
        eff_y = np.where(valid, np.sum(delta_tb * delta_cb, axis=1) / np.maximum(denom, 1.0), 0.0)

        w_in_sum = float(np.sum(eff_w))
        if w_in_sum <= 1e-6:
            break

        H = np.zeros((k_act, k_act), dtype=np.float64)
        g = np.zeros(k_act, dtype=np.float64)
        np.add.at(H, (idx, idx), eff_w * b0 * b0)
        np.add.at(g, idx, eff_w * b0 * eff_y)
        in_rng = valid & (idx + 1 < k_act)
        if np.any(in_rng):
            i1 = idx[in_rng]
            j1 = i1 + 1
            ew1 = eff_w[in_rng]
            b0_1 = b0[in_rng]
            b1_1 = b1[in_rng]
            np.add.at(H, (j1, j1), ew1 * b1_1 * b1_1)
            cross = ew1 * b0_1 * b1_1
            np.add.at(H, (i1, j1), cross)
            np.add.at(H, (j1, i1), cross)
            np.add.at(g, j1, ew1 * b1_1 * eff_y[in_rng])

        # Scale strictly to active interior energy (never outside pixels!)
        scale = w_in_sum / max(k_act, 1)
        ridge_c = 1.2e-3 if is_specular else 4.0e-3
        smooth_c = 4.0e-3 if is_specular else 1.2e-2
        H += (ridge_c * scale) * np.eye(k_act)
        H += (smooth_c * scale) * D2_gram

        try:
            ops = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            ops = np.linalg.lstsq(H, g, rcond=None)[0]
        ops = np.clip(ops, 0.0, 0.995)
        # Non-increasing bell taper toward 0 at edge
        for i in range(k_act - 2, -1, -1):
            ops[i] = max(ops[i], ops[i + 1])
        ops_full = np.append(ops, 0.0)

        a_pix = np.interp(t, knots, ops_full)
        wa2 = w * rad_eq * a_pix * a_pix
        wa2_sum = float(np.sum(wa2))
        if wa2_sum > 1e-4:
            num = np.sum((w * rad_eq * a_pix)[:, None] * (tgt - (1.0 - a_pix)[:, None] * base), axis=0)
            ov_col = np.clip(num / wa2_sum, 0.0, 255.0)
    return ops_full, ov_col


def _fit_transparent_radial_overlay(
    xs: np.ndarray,
    ys: np.ndarray,
    target_rgb: np.ndarray,
    base_rgb: np.ndarray,
    weights: np.ndarray,
    init_cx: float,
    init_cy: float,
    init_r: float,
    init_sy: float,
    init_ang: float,
    ell: _EllipseFit,
    *,
    mode: str = "rim",  # "specular" | "rim" | "secondary"
    grad_id: str = "rg_ov",
) -> tuple[RadialGradientSpec, np.ndarray, np.ndarray, tuple[float, float, float, float, float]] | None:
    """Fit a smooth transparent elliptical <radialGradient> overlay under exact Porter-Duff sRGB compositing.

    Returns ``(grad_spec, pred_rgb, alpha, (cx, cy, r, sy, ang))`` with ``stop-opacity`` -> 0 at offset=1.
    """
    n = xs.size
    if n < 12:
        return None
    is_spec = mode == "specular"

    # Stratified subsample preserving top error/brightness pixels around init_cx, init_cy
    if n > 850:
        d_init = np.hypot(xs - init_cx, ys - init_cy)
        near_idx = np.nonzero(d_init <= max(6.0, 1.35 * init_r))[0]
        near_cap = min(near_idx.size, 340)
        near_sel = near_idx[np.linspace(0, near_idx.size - 1, near_cap, dtype=int)] if near_idx.size > near_cap else near_idx
        uni_sel = np.linspace(0, n - 1, 850 - near_sel.size, dtype=int)
        sel = np.unique(np.concatenate([near_sel, uni_sel]))
        xs_s, ys_s, tgt_s, base_s, w_s = xs[sel], ys[sel], target_rgb[sel], base_rgb[sel], weights[sel]
    else:
        xs_s, ys_s, tgt_s, base_s, w_s = xs, ys, target_rgb, base_rgb, weights

    w_norm = w_s / max(float(np.sum(w_s)), 1e-9)
    knots = (
        np.array([0.0, 0.14, 0.30, 0.52, 0.76, 1.0], dtype=np.float64)
        if is_spec
        else np.array([0.0, 0.22, 0.48, 0.75, 1.0], dtype=np.float64)
    )

    # Estimate initial overlay color near init center (for specular, grab peak brightness color!)
    d0 = np.hypot(xs_s - init_cx, ys_s - init_cy)
    near0 = d0 <= max(3.0, (0.35 if is_spec else 0.55) * init_r)
    if int(np.count_nonzero(near0)) < 4:
        near0 = np.argsort(d0)[: max(4, min(18, xs_s.size // 10))]
    res0 = tgt_s[near0] - base_s[near0]
    mag0 = np.linalg.norm(res0, axis=1)
    top_k = max(2, int((0.25 if is_spec else 0.35) * mag0.size))
    top_idx = np.argsort(mag0)[-top_k:]
    ov_col_init = np.clip(np.median(tgt_s[near0][top_idx] + 0.12 * res0[top_idx], axis=0), 0.0, 255.0)

    r_ref = max(2.0, min(ell.rx, ell.ry))
    r_max_e = max(ell.rx, ell.ry)
    r_min = max(2.0, 0.10 * r_ref)
    r_max = (0.76 * r_max_e) if is_spec else (2.10 * r_max_e)
    max_shift = (0.42 * r_max_e) if is_spec else (1.55 * r_max_e)
    c_lim = 0.96 if is_spec else 1.65

    def unpack(p: np.ndarray) -> tuple[float, float, float, float, float]:
        dx_s, dy_s, log_r, log_sy, ang = p
        if is_spec:
            # Anchor specular center tightly around physical peak init_cx, init_cy
            cx = init_cx + float(np.clip(dx_s, -0.45, 0.45)) * max_shift
            cy = init_cy + float(np.clip(dy_s, -0.45, 0.45)) * max_shift
            cx = float(np.clip(cx, ell.cx - c_lim * ell.rx, ell.cx + c_lim * ell.rx))
            cy = float(np.clip(cy, ell.cy - c_lim * ell.ry, ell.cy + c_lim * ell.ry))
        else:
            cx = ell.cx + float(np.clip(dx_s, -c_lim, c_lim)) * ell.rx
            cy = ell.cy + float(np.clip(dy_s, -c_lim, c_lim)) * ell.ry
        r = float(np.clip(init_r * math.exp(np.clip(log_r, -1.0, 1.0)), r_min, r_max))
        sy = float(np.clip(init_sy * math.exp(np.clip(log_sy, -0.75, 0.75)), 0.35, 2.0))
        return cx, cy, r, sy, float(ang)

    def objective(p: np.ndarray) -> float:
        cx, cy, r, sy, ang = unpack(p)
        t = _radial_t_elliptical(xs_s, ys_s, cx, cy, cx, cy, r, sy, ang)
        ops, col = _solve_overlay_profile(t, tgt_s, base_s, w_s, knots, ov_col_init, is_specular=is_spec, iters=2)
        a = np.interp(t, knots, ops)
        pred = a[:, None] * col[None, :] + (1.0 - a)[:, None] * base_s
        diff = pred - tgt_s
        dlum = 0.2126 * diff[:, 0] + 0.7152 * diff[:, 1] + 0.0722 * diff[:, 2]
        return float(np.sum(w_norm * (1.8 * dlum * dlum + 0.35 * np.sum(diff * diff, axis=1))))

    if is_spec:
        p0 = np.array([0.0, 0.0, 0.0, 0.0, init_ang], dtype=np.float64)
    else:
        p0 = np.array(
            [
                (init_cx - ell.cx) / max(ell.rx, 1.0),
                (init_cy - ell.cy) / max(ell.ry, 1.0),
                0.0,
                0.0,
                init_ang,
            ],
            dtype=np.float64,
        )
    res = minimize(
        objective,
        p0,
        method="Powell",
        options={"maxiter": 26, "maxfev": 210, "ftol": 5e-3, "xtol": 4e-3},
    )
    cx, cy, r, sy, ang = unpack(res.x)

    # Final high-precision solve on ALL clean pixels
    t_all = _radial_t_elliptical(xs, ys, cx, cy, cx, cy, r, sy, ang)
    ops, col = _solve_overlay_profile(t_all, target_rgb, base_rgb, weights, knots, ov_col_init, is_specular=is_spec, iters=3)

    if float(ops[0]) < 0.06:
        return None

    col_rgb: RGB = (int(round(col[0])), int(round(col[1])), int(round(col[2])))
    stops = tuple(
        GradientStop(offset=round(float(knots[i]), 4), color=col_rgb, opacity=round(float(ops[i]), 4))
        for i in range(knots.size)
    )
    stops = simplify_stops(stops, max_de_err=0.35 if is_spec else 0.45, min_stops=3)
    if stops[-1].opacity > 0.001:
        stops = stops[:-1] + (GradientStop(offset=1.0, color=col_rgb, opacity=0.0),)

    gt = _build_gradient_transform(cx, cy, ang, sy)
    grad = RadialGradientSpec(
        id=grad_id,
        cx=cx,
        cy=cy,
        r=r,
        fx=cx,
        fy=cy,
        stops=stops,
        gradient_transform=gt,
    ).clamped_focal(_MAX_FOCAL_RATIO)

    a_all = np.interp(t_all, [s.offset for s in grad.stops], [s.opacity for s in grad.stops])
    pred_all = a_all[:, None] * np.array(col_rgb, dtype=np.float64)[None, :] + (1.0 - a_all)[:, None] * base_rgb
    return grad, pred_all, a_all, (cx, cy, r, sy, ang)


def fit_route_b_blinn_phong_layered(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    *,
    ell: _EllipseFit | None = None,
    clean_mask: np.ndarray | None = None,
    context: SceneContext | None = None,
    force_layered: bool = False,
) -> MaterialCandidate:
    """Route B: Physics-guided 3D hemisphere inversion -> 2-3 layered pure-SVG radialGradients.

    Physical compositing order (zero hard cuts, exact Porter-Duff joint polish):
    - Layer 0: Smooth base diffuse elliptical ``<radialGradient>``
    - Layer 1 (optional): Clipped opposing Fresnel rim-bounce crescent or off-axis secondary light
    - Layer 2 (optional, ON TOP): Clipped foreshortened Blinn-Phong glossy specular lobe
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    if ell is None:
        ell = _fit_region_ellipse(region.mask, region.bbox)
    if clean_mask is None:
        clean_mask, dt = _get_clean_interior_mask(region, ell, context)
    else:
        dt = cv2.distanceTransform(region.mask.astype(np.uint8), cv2.DIST_L2, 5)

    ys_loc, xs_loc = np.nonzero(clean_mask)
    if xs_loc.size < 12:
        return fit_route_a_elliptical_radial(region, orig_rgb, ell=ell, clean_mask=clean_mask, context=context)

    xs_all = x0 + xs_loc.astype(np.float64) + 0.5
    ys_all = y0 + ys_loc.astype(np.float64) + 0.5
    rgb_all = patch[ys_loc, xs_loc]
    dt_vals = dt[ys_loc, xs_loc]
    w_base = np.clip((dt_vals - 0.5) / max(1.5, 0.12 * min(ell.rx, ell.ry)), 0.20, 1.0)

    # Step 1: Invert 3D hemisphere physics in linear RGB
    u_all, v_all, nz_all = _normalized_sphere_coords(xs_all, ys_all, ell)
    phys = _invert_hemisphere_physics(u_all, v_all, nz_all, rgb_all, w_base, context=context)

    spec_lin = phys.b_spec[:, None] * phys.c_spec[None, :]
    rim_lin = phys.b_rim[:, None] * phys.c_rim[None, :]
    diff_lin = phys.c_amb[None, :] + phys.b_diff[:, None] * phys.c_diff[None, :]
    base_phys_srgb = linear_to_srgb(diff_lin)
    with_spec_srgb = linear_to_srgb(diff_lin + spec_lin)
    with_rim_srgb = linear_to_srgb(diff_lin + spec_lin + rim_lin)

    spec_delta_p98 = float(np.percentile(oklab_delta_e(base_phys_srgb, with_spec_srgb), 98.0))
    rim_delta_p98 = float(np.percentile(oklab_delta_e(with_spec_srgb, with_rim_srgb), 98.0))

    # Baseline Route A for parsimony gating (matte/simple spheres stay 1 clean gradient!)
    cand_a = fit_route_a_elliptical_radial(
        region,
        orig_rgb,
        ell=ell,
        clean_mask=clean_mask,
        specular_safe=True,
        rim_protected=True,
        n_stops=8,
        simplify_de=0.50,
        max_iter=120,
        context=context,
    )
    a_mae = cand_a.predicted_mae if cand_a.predicted_mae is not None else 999.0
    a_de = cand_a.predicted_oklab_de if cand_a.predicted_oklab_de is not None else 999.0

    if not force_layered and spec_delta_p98 < 3.5 and rim_delta_p98 < 3.5 and a_de < 1.8:
        cand_a.diagnostics["physics_r2"] = round(phys.r2_lin, 4)
        cand_a.diagnostics["light_dir"] = [round(float(v), 3) for v in phys.light_dir]
        cand_a.diagnostics["layers_used"] = 1
        return cand_a

    # Step 2: Fit Layer 0 (Base Diffuse Sphere) with specular & rim/secondary zones downweighted
    spec_energy = np.linalg.norm(spec_lin, axis=1)
    rim_energy = np.linalg.norm(rim_lin, axis=1)
    w_diff = w_base / (1.0 + 18.0 * spec_energy + 12.0 * rim_energy)
    blend_phys = np.clip(3.0 * (spec_energy + rim_energy), 0.0, 0.88)
    orig_patch_clean = orig_rgb.copy()
    blended_rgb = blend_phys[:, None] * base_phys_srgb + (1.0 - blend_phys)[:, None] * rgb_all
    orig_patch_clean[y0 + ys_loc, x0 + xs_loc] = np.clip(np.round(blended_rgb), 0, 255).astype(np.uint8)

    layer0_cand = fit_route_a_elliptical_radial(
        region,
        orig_patch_clean,
        ell=ell,
        clean_mask=clean_mask,
        pixel_weights=w_diff,
        specular_safe=False,
        rim_protected=True,
        n_stops=7,
        simplify_de=0.50,
        max_iter=90,
        context=context,
    )
    assert isinstance(layer0_cand.base_fill, RadialGradientSpec)
    base_grad = layer0_cand.base_fill
    c0_rgb, _ = eval_paint_on_grid(base_grad, xs_all, ys_all)
    cur_rgb = c0_rgb.copy()

    overlays: list[SvgPrimitive] = []
    ov_alphas: list[np.ndarray] = []
    ov_colors: list[np.ndarray] = []
    ov_geoms: list[tuple[float, float, float, float, float]] = []
    ov_is_spec: list[bool] = []
    rect_attrs = {
        "x": str(x0),
        "y": str(y0),
        "width": str(region.width),
        "height": str(region.height),
    }

    rad_e = math.radians(ell.angle_deg)
    ca_e, sa_e = math.cos(rad_e), math.sin(rad_e)

    def uv_to_world(u_pt: float, v_pt: float) -> tuple[float, float]:
        lx = u_pt * ell.rx
        ly = v_pt * ell.ry
        return (ell.cx + ca_e * lx - sa_e * ly, ell.cy + sa_e * lx + ca_e * ly)

    # Step 3: Layer 1 (under specular) — Opposing Rim-Bounce Crescent or Off-Axis Secondary Light
    # Downweight the specular peak so Layer 1 never hijacks the glossy highlight!
    w_no_spec = w_base / (1.0 + 24.0 * spec_energy)
    non_spec_m = spec_energy < max(0.06, float(np.percentile(spec_energy, 85.0)))
    if not np.any(non_spec_m):
        non_spec_m = np.ones(xs_all.size, dtype=bool)
    cur_ns_de = float(np.mean(oklab_delta_e(rgb_all[non_spec_m], cur_rgb[non_spec_m])))
    cur_ns_mae = float(np.mean(np.abs(rgb_all[non_spec_m] - cur_rgb[non_spec_m])))

    res_ns_de = oklab_delta_e(rgb_all, cur_rgb) * np.where(non_spec_m, 1.0, 0.0)
    if force_layered or rim_delta_p98 >= 2.0 or float(np.percentile(res_ns_de[non_spec_m], 95.0)) >= 3.8:
        top_ns = res_ns_de >= float(np.percentile(res_ns_de[non_spec_m], 92.0))
        pk2_x = float(np.mean(xs_all[top_ns])) if np.any(top_ns) else ell.cx
        pk2_y = float(np.mean(ys_all[top_ns])) if np.any(top_ns) else ell.cy

        ru, rv = float(phys.rim_dir[0]), float(phys.rim_dir[1])
        rn = max(math.hypot(ru, rv), 1e-4)
        rim_x, rim_y = uv_to_world(1.06 * ru / rn, 1.06 * rv / rn)
        rim_ang_tan = math.degrees(math.atan2(rim_y - ell.cy, rim_x - ell.cx)) + 90.0

        rim_cands: list[tuple[float, RadialGradientSpec, np.ndarray, np.ndarray, tuple[float, float, float, float, float], str]] = []
        # Hypothesis A: grazing Fresnel rim-bounce crescent centered just outside shadow limb
        fit_rim = _fit_transparent_radial_overlay(
            xs_all,
            ys_all,
            rgb_all,
            cur_rgb,
            w_no_spec,
            rim_x,
            rim_y,
            0.82 * max(ell.rx, ell.ry),
            0.50,
            rim_ang_tan,
            ell,
            mode="rim",
            grad_id=f"rg_rim_{region.region_id}",
        )
        if fit_rim is not None:
            g_r, p_r, a_r, geom_r = fit_rim
            rim_cands.append((float(np.mean(oklab_delta_e(rgb_all[non_spec_m], p_r[non_spec_m]))), g_r, p_r, a_r, geom_r, "rim_bounce"))

        # Hypothesis B: off-axis secondary diffuse light (dual-lit spheres!)
        fit_sec = _fit_transparent_radial_overlay(
            xs_all,
            ys_all,
            rgb_all,
            cur_rgb,
            w_no_spec,
            pk2_x,
            pk2_y,
            0.88 * max(ell.rx, ell.ry),
            0.85,
            math.degrees(math.atan2(pk2_y - ell.cy, pk2_x - ell.cx)) + 90.0,
            ell,
            mode="secondary",
            grad_id=f"rg_rim_{region.region_id}",
        )
        if fit_sec is not None:
            g_s, p_s, a_s, geom_s = fit_sec
            rim_cands.append((float(np.mean(oklab_delta_e(rgb_all[non_spec_m], p_s[non_spec_m]))), g_s, p_s, a_s, geom_s, "secondary_light"))

        if rim_cands:
            rim_cands.sort(key=lambda item: item[0])
            de_r, grad_r, pred_r, a_r, geom_r, role_r = rim_cands[0]
            mae_r = float(np.mean(np.abs(rgb_all[non_spec_m] - pred_r[non_spec_m])))
            # Also check localized rim-band p95 improvement (Fresnel rim crescents occupy ~8-15% of pixels)
            rim_band = non_spec_m & (dt_vals <= max(3.5, 0.25 * float(dt_vals.max())))
            rim_p95_gain = 0.0
            if int(np.count_nonzero(rim_band)) >= 12:
                p95_before = float(np.percentile(oklab_delta_e(rgb_all[rim_band], cur_rgb[rim_band]), 95.0))
                p95_after = float(np.percentile(oklab_delta_e(rgb_all[rim_band], pred_r[rim_band]), 95.0))
                rim_p95_gain = p95_before - p95_after
            accept_rim = (
                (cur_ns_de - de_r >= 0.16 and cur_ns_mae - mae_r >= 0.18)
                or (rim_p95_gain >= 0.75 and de_r < cur_ns_de - 0.05)
                or (force_layered and rim_delta_p98 >= 2.0)
            )
            if accept_rim:
                overlays.append(SvgPrimitive(tag="rect", attrs=dict(rect_attrs), fill=grad_r, role=role_r))
                ov_alphas.append(a_r)
                ov_colors.append(np.array(grad_r.stops[0].color, dtype=np.float64))
                ov_geoms.append(geom_r)
                ov_is_spec.append(False)
                cur_rgb = pred_r

    # Step 4: Layer 2 (ON TOP!) — Crisp Foreshortened Blinn-Phong Glossy Specular Lobe
    cur_de = float(np.mean(oklab_delta_e(rgb_all, cur_rgb)))
    cur_mae = float(np.mean(np.abs(rgb_all - cur_rgb)))
    res_lum = rgb_luma(rgb_all) - rgb_luma(cur_rgb)
    max_pos_res = float(np.percentile(res_lum, 99.0))

    if force_layered or spec_delta_p98 >= 2.2 or max_pos_res >= 10.0:
        hu, hv, hz = float(phys.half_vec[0]), float(phys.half_vec[1]), float(phys.half_vec[2])
        sx_i, sy_i = uv_to_world(hu, hv)
        if max_pos_res >= 8.0:
            p97_l = float(np.percentile(res_lum, 97.5))
            pk = res_lum >= p97_l
            if np.any(pk):
                sx_r, sy_r = float(np.mean(xs_all[pk])), float(np.mean(ys_all[pk]))
                # Snap directly to positive luminance residual peak!
                sx_i, sy_i = 0.25 * sx_i + 0.75 * sx_r, 0.25 * sy_i + 0.75 * sy_r

        half_ang = math.sqrt(min(1.2, 2.2 * math.log(22.0) / max(phys.shininess, 6.0)))
        r_tan = float(np.clip(max(ell.rx, ell.ry) * half_ang, 0.16 * min(ell.rx, ell.ry), 0.68 * max(ell.rx, ell.ry)))
        sy_foreshort = float(np.clip(max(0.48, hz), 0.48, 1.0))
        ang_tan = math.degrees(math.atan2(sy_i - ell.cy, sx_i - ell.cx)) + 90.0

        # Focus weights around the positive specular peak so the tight highlight gets razor-sharp fidelity
        spec_norm = np.clip(res_lum / max(max_pos_res, 10.0), 0.0, 1.0)
        w_spec = w_base * (1.0 + 5.0 * spec_norm * spec_norm)

        ov_spec = _fit_transparent_radial_overlay(
            xs_all,
            ys_all,
            rgb_all,
            cur_rgb,
            w_spec,
            sx_i,
            sy_i,
            r_tan,
            sy_foreshort,
            ang_tan,
            ell,
            mode="specular",
            grad_id=f"rg_spec_{region.region_id}",
        )
        if ov_spec is not None:
            grad_s, pred_s, a_s, geom_s = ov_spec
            de_s = float(np.mean(oklab_delta_e(rgb_all, pred_s)))
            mae_s = float(np.mean(np.abs(rgb_all - pred_s)))
            if force_layered or (cur_de - de_s >= 0.18 and cur_mae - mae_s >= 0.20):
                overlays.append(SvgPrimitive(tag="rect", attrs=dict(rect_attrs), fill=grad_s, role="specular_lobe"))
                ov_alphas.append(a_s)
                ov_colors.append(np.array(grad_s.stops[0].color, dtype=np.float64))
                ov_geoms.append(geom_s)
                ov_is_spec.append(True)
                cur_rgb = pred_s
                cur_de = de_s
                cur_mae = mae_s

    # Step 5: Closed-Form Joint Alternating Polish (Layer 0 stops + top Specular opacity/color refresh)
    if overlays:
        if len(ov_alphas) == 1:
            a_eff = ov_alphas[0]
            c_ov_eff = np.broadcast_to(ov_colors[0], rgb_all.shape)
        else:
            a1, a2 = ov_alphas[0], ov_alphas[1]
            c1, c2 = ov_colors[0][None, :], ov_colors[1][None, :]
            a_eff = np.clip(a2 + a1 * (1.0 - a2), 0.0, 0.995)
            num = a2[:, None] * c2 + (a1 * (1.0 - a2))[:, None] * c1
            c_ov_eff = num / np.maximum(a_eff[:, None], 1e-6)

        one_minus_a = np.maximum(1.0 - a_eff, 0.08)
        target_c0 = np.clip((rgb_all - a_eff[:, None] * c_ov_eff) / one_minus_a[:, None], 0.0, 255.0)
        w_polish = w_base * (1.0 - a_eff) ** 2

        sy_b = float(layer0_cand.diagnostics.get("sy", 1.0))
        ang_b = float(layer0_cand.diagnostics.get("angle_deg", 0.0))
        t_b = _radial_t_elliptical(
            xs_all, ys_all, base_grad.cx, base_grad.cy, base_grad.fx, base_grad.fy, base_grad.r, sy_b, ang_b
        )
        knots_b = adaptive_knot_offsets(t_b, target_c0, n_stops=8)
        stops_p = fit_stops_lsq(
            t_b, target_c0, knots_b, weights=w_polish, ridge=0.008, smooth_reg=0.014, suppress_dips=True
        )
        stops_p = simplify_stops(stops_p, max_de_err=0.45, min_stops=3)
        polished_base = RadialGradientSpec(
            id=base_grad.id,
            cx=base_grad.cx,
            cy=base_grad.cy,
            r=base_grad.r,
            fx=base_grad.fx,
            fy=base_grad.fy,
            stops=stops_p,
            gradient_transform=base_grad.gradient_transform,
        ).clamped_focal(_MAX_FOCAL_RATIO)
        c0_pol, _ = eval_paint_on_grid(polished_base, xs_all, ys_all)
        pred_pol = a_eff[:, None] * c_ov_eff + (1.0 - a_eff)[:, None] * c0_pol
        de_pol = float(np.mean(oklab_delta_e(rgb_all, pred_pol)))
        if de_pol < cur_de:
            base_grad = polished_base
            cur_de = de_pol
            cur_mae = float(np.mean(np.abs(rgb_all - pred_pol)))
            # Refresh top specular overlay opacity+color closed-form against polished underlayer!
            if ov_is_spec[-1]:
                under_rgb = (
                    ov_alphas[0][:, None] * ov_colors[0][None, :] + (1.0 - ov_alphas[0])[:, None] * c0_pol
                    if len(overlays) == 2
                    else c0_pol
                )
                cx_s, cy_s, r_s, sy_s, ang_s = ov_geoms[-1]
                t_s = _radial_t_elliptical(xs_all, ys_all, cx_s, cy_s, cx_s, cy_s, r_s, sy_s, ang_s)
                knots_s = np.array([0.0, 0.14, 0.30, 0.52, 0.76, 1.0], dtype=np.float64)
                ops_new, col_new = _solve_overlay_profile(
                    t_s, rgb_all, under_rgb, w_base, knots_s, ov_colors[-1], is_specular=True, iters=3
                )
                col_rgb_n: RGB = (int(round(col_new[0])), int(round(col_new[1])), int(round(col_new[2])))
                stops_s = tuple(
                    GradientStop(offset=round(float(knots_s[i]), 4), color=col_rgb_n, opacity=round(float(ops_new[i]), 4))
                    for i in range(knots_s.size)
                )
                stops_s = simplify_stops(stops_s, max_de_err=0.35, min_stops=3)
                if stops_s[-1].opacity > 0.001:
                    stops_s = stops_s[:-1] + (GradientStop(offset=1.0, color=col_rgb_n, opacity=0.0),)
                old_g = overlays[-1].fill
                assert isinstance(old_g, RadialGradientSpec)
                new_spec_g = RadialGradientSpec(
                    id=old_g.id,
                    cx=old_g.cx,
                    cy=old_g.cy,
                    r=old_g.r,
                    fx=old_g.fx,
                    fy=old_g.fy,
                    stops=stops_s,
                    gradient_transform=old_g.gradient_transform,
                ).clamped_focal(_MAX_FOCAL_RATIO)
                a_n = np.interp(t_s, [s.offset for s in new_spec_g.stops], [s.opacity for s in new_spec_g.stops])
                pred_n = a_n[:, None] * np.array(col_rgb_n, dtype=np.float64)[None, :] + (1.0 - a_n)[:, None] * under_rgb
                if float(np.mean(oklab_delta_e(rgb_all, pred_n))) < cur_de:
                    overlays[-1] = SvgPrimitive(tag="rect", attrs=dict(rect_attrs), fill=new_spec_g, role="specular_lobe")

    cand_b = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.SPHERE_NANOPARTICLE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_grad,
        overlays=overlays,
        replaces_region_ids=[region.region_id],
        complexity_cost=1.0 + 0.75 * len(overlays) + 0.04 * len(base_grad.stops),
        diagnostics={
            "route": "route_b_blinn_phong_layered",
            "layers_used": 1 + len(overlays),
            "overlay_roles": [ov.role for ov in overlays],
            "physics_r2": round(phys.r2_lin, 4),
            "light_dir": [round(float(v), 3) for v in phys.light_dir],
            "half_vec": [round(float(v), 3) for v in phys.half_vec],
            "shininess": round(phys.shininess, 1),
            "rim_dir": [round(float(v), 3) for v in phys.rim_dir],
            "spec_delta_p98": round(spec_delta_p98, 2),
            "rim_delta_p98": round(rim_delta_p98, 2),
        },
    )
    b_mae, b_de, _ = _eval_candidate_metrics(cand_b, region, orig_rgb, clean_mask)
    cand_b.predicted_mae = b_mae
    cand_b.predicted_oklab_de = b_de
    cand_b.confidence = float(np.clip(1.0 - b_de / 25.0, 0.1, 0.99))

    if not force_layered and (not overlays or (a_de <= b_de + 0.15 and a_mae <= b_mae + 0.15)):
        cand_a.diagnostics["physics_r2"] = round(phys.r2_lin, 4)
        cand_a.diagnostics["light_dir"] = [round(float(v), 3) for v in phys.light_dir]
        cand_a.diagnostics["layers_used"] = 1
        return cand_a

    return cand_b


# ---------------------------------------------------------------------------
# Route C: Swallowed-Core & Ring-Bounded Nanoparticle Recovery
# ---------------------------------------------------------------------------


def _fit_linear_gradient_clean(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    grad_id: str,
    n_stops: int = 7,
) -> tuple[LinearGradientSpec, float, float]:
    """Fit an optimal OKLab multi-stop linearGradient (angle + projection span + adaptive stops)."""
    mx, my = float(np.mean(xs)), float(np.mean(ys))
    dx, dy = xs - mx, ys - my
    # Estimate dominant color gradient direction via PCA of per-channel linear slopes
    X = np.column_stack([np.ones_like(dx), dx, dy])
    lab = rgb_to_oklab(rgb)
    # Luminance slope + chroma slopes
    grads = []
    for k in range(3):
        coef, *_ = np.linalg.lstsq(X, lab[:, k], rcond=None)
        grads.append(coef[1:3])
    G = np.array(grads, dtype=np.float64)  # (3, 2)
    _, _, vt = np.linalg.svd(G, full_matrices=False)
    ux0, uy0 = float(vt[0, 0]), float(vt[0, 1])
    ang0 = math.atan2(uy0, ux0)

    # Subsample for fast 1D angle polish
    if xs.size > 1500:
        idx = np.linspace(0, xs.size - 1, 1500, dtype=int)
        xs_s, ys_s, rgb_s, lab_s = xs[idx], ys[idx], rgb[idx], lab[idx]
    else:
        xs_s, ys_s, rgb_s, lab_s = xs, ys, rgb, lab

    opt_knots = np.linspace(0.0, 1.0, 6)
    w_s = np.ones(xs_s.size, dtype=np.float64)

    def obj(a_arr: np.ndarray) -> float:
        ang = float(a_arr[0])
        ca, sa = math.cos(ang), math.sin(ang)
        proj = (xs_s - mx) * ca + (ys_s - my) * sa
        p0, p1 = float(np.min(proj)), float(np.max(proj))
        if p1 - p0 < 1e-4:
            return 1e9
        t = np.clip((proj - p0) / (p1 - p0), 0.0, 1.0)
        cols = _fast_solve_stops_array(t, rgb_s, opt_knots, w_s, ridge=0.006, smooth_reg=0.012)
        pred = _eval_stops_fast(t, opt_knots, cols)
        dlab = rgb_to_oklab(pred) - lab_s
        return float(np.mean(np.sum(dlab * dlab, axis=1))) * 10000.0

    res = minimize(obj, np.array([ang0]), method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3})
    ang = float(res.x[0])
    ca, sa = math.cos(ang), math.sin(ang)
    proj_all = (xs - mx) * ca + (ys - my) * sa
    p0, p1 = float(np.min(proj_all)), float(np.max(proj_all))
    span = max(p1 - p0, 1.0)
    t_all = np.clip((proj_all - p0) / span, 0.0, 1.0)

    knots = adaptive_knot_offsets(t_all, rgb, n_stops=n_stops)
    stops = fit_stops_lsq(t_all, rgb, knots, ridge=0.005, smooth_reg=0.010, suppress_dips=True)
    stops = simplify_stops(stops, max_de_err=0.45, min_stops=2)

    x1 = mx + p0 * ca
    y1 = my + p0 * sa
    x2 = mx + p1 * ca
    y2 = my + p1 * sa
    grad = LinearGradientSpec(id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops)
    pred_rgb, _ = eval_paint_on_grid(grad, xs, ys)
    mae = float(np.mean(np.abs(rgb - pred_rgb)))
    de = float(np.mean(oklab_delta_e(rgb, pred_rgb)))
    return grad, mae, de


def _reconstruct_ringed_core(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    probe: _SwallowedCoreProbe,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate:
    """Reconstruct a ring-bounded swallowed-core nanoparticle (outer ring + smooth inner core)."""
    assert probe.core_mask is not None and probe.clean_core_mask is not None
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    core_mask = probe.core_mask
    clean_core = probe.clean_core_mask

    # Build vector boundary for the inner core (exact <ellipse>/<circle> if circular, else smooth <path>)
    core_ell = _fit_region_ellipse(core_mask, region.bbox)
    core_contours, _ = cv2.findContours(core_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if core_ell.ellipse_iou >= 0.955:
        if abs(core_ell.rx - core_ell.ry) / max(core_ell.rx, 1.0) < 0.025:
            r_avg = 0.5 * (core_ell.rx + core_ell.ry)
            core_tag = "circle"
            core_attrs = {
                "cx": _fmt_num(core_ell.cx, 2),
                "cy": _fmt_num(core_ell.cy, 2),
                "r": _fmt_num(r_avg, 2),
            }
            core_path_d = ellipse_to_bezier_path(core_ell.cx, core_ell.cy, r_avg, r_avg, 0.0)
        else:
            core_tag = "ellipse"
            core_attrs = {
                "cx": _fmt_num(core_ell.cx, 2),
                "cy": _fmt_num(core_ell.cy, 2),
                "rx": _fmt_num(core_ell.rx, 2),
                "ry": _fmt_num(core_ell.ry, 2),
            }
            if abs(core_ell.angle_deg) > 0.5:
                core_attrs["transform"] = (
                    f"rotate({_fmt_num(core_ell.angle_deg, 2)} "
                    f"{_fmt_num(core_ell.cx, 2)} {_fmt_num(core_ell.cy, 2)})"
                )
            core_path_d = ellipse_to_bezier_path(
                core_ell.cx, core_ell.cy, core_ell.rx, core_ell.ry, core_ell.angle_deg
            )
    else:
        main_c = max(core_contours, key=cv2.contourArea)
        core_path_d = _contour_to_smooth_path(main_c, x0, y0)
        core_tag = "path"
        core_attrs = {"d": core_path_d}

    # Prepare clean interior pixel samples (text/strokes already excluded!)
    ys_c, xs_c = np.nonzero(clean_core)
    xs_g = x0 + xs_c.astype(np.float64) + 0.5
    ys_g = y0 + ys_c.astype(np.float64) + 0.5
    rgb_c = patch[ys_c, xs_c]

    # Interior model 1: smooth multistop OKLab linear gradient.
    lin_grad, lin_mae, lin_de = _fit_linear_gradient_clean(
        xs_g, ys_g, rgb_c, grad_id=f"lg_core_{region.region_id}", n_stops=7
    )

    # Build temporary MaterialRegion for radial / Blinn-Phong core models
    core_region = MaterialRegion(
        region_id=f"{region.region_id}_core",
        z_index=region.z_index,
        path_d=core_path_d,
        bbox=region.bbox,
        mask=core_mask,
        pure_mask=clean_core,
        area=int(np.count_nonzero(core_mask)),
        perimeter=float(cv2.arcLength(max(core_contours, key=cv2.contourArea), True)) if core_contours else 0.0,
    )

    # Candidate interior Model 2: Route A elliptical radial gradient (skip if linear already near-exact!)
    if lin_de > 0.75:
        rad_cand = fit_route_a_elliptical_radial(
            core_region,
            orig_rgb,
            ell=core_ell,
            clean_mask=clean_core,
            specular_safe=True,
            rim_protected=True,
            n_stops=7,
            simplify_de=0.50,
            max_iter=100,
            context=context,
        )
        rad_de = rad_cand.predicted_oklab_de if rad_cand.predicted_oklab_de is not None else 999.0
        rad_mae = rad_cand.predicted_mae if rad_cand.predicted_mae is not None else 999.0
    else:
        rad_cand = None
        rad_de = 999.0
        rad_mae = 999.0

    # Candidate interior Model 3 (M3/M4): Route B layered 3D sphere if radial beats linear and needs extra layers
    best_model = "linear"
    best_score = lin_de
    core_paint: SvgPaint = lin_grad
    extra_core_overlays: list[SvgPrimitive] = []

    if rad_cand is not None and rad_de + 0.25 < best_score:
        best_model = "radial"
        best_score = rad_de
        assert rad_cand.base_fill is not None
        core_paint = rad_cand.base_fill

    if version in (EngineVersion.M3, EngineVersion.M4, EngineVersion.M5) and rad_cand is not None and rad_de < lin_de + 1.5 and best_score > 1.2:
        bp_cand = fit_route_b_blinn_phong_layered(
            core_region,
            orig_rgb,
            ell=core_ell,
            clean_mask=clean_core,
            context=context,
        )
        bp_de = bp_cand.predicted_oklab_de if bp_cand.predicted_oklab_de is not None else 999.0
        if bp_de + 0.45 < best_score and bp_cand.base_fill is not None:
            best_model = "blinn_phong"
            best_score = bp_de
            core_paint = bp_cand.base_fill
            # Clip specular/rim overlays strictly inside inner core by using inner-core shape (not full ring bbox!)
            for ov in bp_cand.overlays:
                if isinstance(ov.fill, RadialGradientSpec):
                    extra_core_overlays.append(
                        SvgPrimitive(
                            tag=core_tag,  # type: ignore[arg-type]
                            attrs=dict(core_attrs),
                            fill=ov.fill,
                            role=ov.role,
                        )
                    )

    overlays: list[SvgPrimitive] = [
        SvgPrimitive(
            tag=core_tag,  # type: ignore[arg-type]
            attrs=core_attrs,
            fill=core_paint,
            role="recovered_core",
        )
    ] + extra_core_overlays

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.SPHERE_NANOPARTICLE,
        min_version=EngineVersion.M2,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=SolidPaint(color=probe.ring_color, opacity=1.0),
        overlays=overlays,
        replaces_region_ids=[region.region_id],
        confidence=probe.confidence,
        complexity_cost=1.2 + 0.6 * len(extra_core_overlays),
        diagnostics={
            "route": "route_c_swallowed_core",
            "core_model": best_model,
            "ring_color": probe.ring_color,
            "ring_width_px": round(probe.ring_width, 2),
            "ring_azimuth_cov": round(probe.ring_azimuth_cov, 3),
            "collapsed_de_before": round(probe.collapsed_de, 2),
            "core_lin_de": round(lin_de, 3),
            "core_rad_de": round(rad_de, 3),
            "core_lin_mae": round(lin_mae, 3),
            "core_rad_mae": round(rad_mae, 3),
            "core_primitive": core_tag,
        },
    )

    # Evaluate across full region excluding overlaid text outliers
    eval_mask = region.mask.astype(bool)
    if probe.text_outlier_mask is not None:
        eval_mask = eval_mask & (~probe.text_outlier_mask)
    mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb, eval_mask)
    cand.predicted_mae = mae
    cand.predicted_oklab_de = de
    cand.diagnostics["recovered_mae"] = round(mae, 3)
    cand.diagnostics["recovered_oklab_de"] = round(de, 3)
    return cand


def _recover_hollow_ring_cores(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Detect hollow ring regions (evenodd/annular masks) whose enclosed hole is missing a core region."""
    recovered: list[MaterialCandidate] = []
    bg_rgb = np.array(context.canvas_bg_rgb if context is not None else (255, 255, 255), dtype=np.float64)

    for reg in regions:
        if reg.is_stroke_or_text or reg.area < 200 or min(reg.width, reg.height) < 24:
            continue
        m_u8 = reg.mask.astype(np.uint8)
        bh, bw = m_u8.shape
        # Find enclosed holes via flood-fill from outside
        padded = np.pad(m_u8, 1, mode="constant", constant_values=0)
        ff = np.zeros((bh + 4, bw + 4), np.uint8)
        cv2.floodFill(padded, ff, (0, 0), 2)
        holes = (padded[1:-1, 1:-1] == 0) & (~reg.mask.astype(bool))
        if int(np.count_nonzero(holes)) < 300:
            continue

        num_h, lab_h, stats_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
        x0, y0, x1, y1 = reg.bbox
        patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)

        for hid in range(1, num_h):
            h_area = int(stats_h[hid, cv2.CC_STAT_AREA])
            if h_area < 300:
                continue
            h_mask = lab_h == hid
            h_ell = _fit_region_ellipse(h_mask, reg.bbox)
            if h_ell.ellipse_iou < 0.72 or h_ell.aspect > 2.2:
                continue

            # Check if another region already covers this hole
            covered = False
            if context is not None and context.label_map is not None:
                lm_patch = context.label_map[y0:y1, x0:x1]
                own_idx = context.region_index.get(reg.region_id, -999)
                other_cov = np.mean((lm_patch[h_mask] >= 0) & (lm_patch[h_mask] != own_idx))
                if float(other_cov) > 0.45:
                    covered = True
            else:
                for other in regions:
                    if other.region_id == reg.region_id:
                        continue
                    ox0, oy0, ox1, oy1 = other.bbox
                    ix0, iy0 = max(x0, ox0), max(y0, oy0)
                    ix1, iy1 = min(x1, ox1), min(y1, oy1)
                    if ix1 > ix0 and iy1 > iy0:
                        ov_h = h_mask[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
                        ov_o = other.mask[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0]
                        if int(np.count_nonzero(ov_h & ov_o)) > 0.45 * h_area:
                            covered = True
                            break
            if covered:
                continue

            # Verify hole pixels in orig_rgb differ from canvas background and are smooth
            h_pix = patch[h_mask]
            de_bg = float(np.median(oklab_delta_e(h_pix, np.broadcast_to(bg_rgb, h_pix.shape))))
            if de_bg < 10.0:
                continue

            h_dt = cv2.distanceTransform(h_mask.astype(np.uint8), cv2.DIST_L2, 5)
            h_clean = h_mask & (h_dt >= max(1.0, min(2.5, 0.05 * float(h_dt.max()))))
            if int(np.count_nonzero(h_clean)) < 40:
                h_clean = h_mask

            # Fit smooth interior gradient
            h_cnts, _ = cv2.findContours(h_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if h_ell.ellipse_iou >= 0.95:
                h_path_d = ellipse_to_bezier_path(h_ell.cx, h_ell.cy, h_ell.rx, h_ell.ry, h_ell.angle_deg)
            else:
                h_path_d = _contour_to_smooth_path(max(h_cnts, key=cv2.contourArea), x0, y0)
            hole_region = MaterialRegion(
                region_id=f"{reg.region_id}_core",
                z_index=max(0, reg.z_index - 1),
                path_d=h_path_d,
                bbox=reg.bbox,
                mask=h_mask,
                pure_mask=h_clean,
                area=h_area,
                perimeter=float(cv2.arcLength(max(h_cnts, key=cv2.contourArea), True)) if h_cnts else 0.0,
            )
            cand = reconstruct(hole_region, orig_rgb, version=version, context=context)
            if cand is not None:
                cand.diagnostics["recovered_from_hollow_ring"] = reg.region_id
                cand.replaces_region_ids = []
                recovered.append(cand)
    return recovered


def recover_swallowed_cores(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
    version: EngineVersion = EngineVersion.M3,
) -> list[MaterialCandidate]:
    """General geometry+color physics detector & reconstructor for swallowed-core nanoparticles.

    Handles both:
    1. Solid-collapsed outer rings (as in a solid lipid nanoparticle, where a
       thick dark outer ring path swallowed a bright smooth radial/linear gradient core).
    2. Hollow rings (``evenodd`` or annular stroke structures) whose enclosed core region is
       missing from the vectorization.
    """
    recovered: list[MaterialCandidate] = []
    seen_ids: set[str] = set()

    for reg in regions:
        probe = _probe_swallowed_core(reg, orig_rgb, context)
        if probe.detected:
            cand = _reconstruct_ringed_core(reg, orig_rgb, probe, version=version, context=context)
            recovered.append(cand)
            seen_ids.add(reg.region_id)

    hollow_cands = _recover_hollow_ring_cores(
        [r for r in regions if r.region_id not in seen_ids],
        orig_rgb,
        version=version,
        context=context,
    )
    recovered.extend(hollow_cands)
    return recovered


# ---------------------------------------------------------------------------
# Public Track API 2 & 3: reconstruct & reconstruct_scene_objects
# ---------------------------------------------------------------------------


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> MaterialCandidate | None:
    """Reconstruct a spherical/ellipsoidal/nanoparticle region with progressive M1-M4 fidelity.

    - ``M1``: Fast single non-centered radial gradient (Route A, compact stops).
    - ``M2``: Specular-safe + rim-protected elliptical radial gradient (Route A refined)
      + automatic swallowed-core ring recovery (Route C).
    - ``M3``/``M4``/``M5``: Full multi-layer 3D Blinn-Phong hemisphere inversion
      (base diffuse + clipped specular lobe + clipped opposing rim-bounce / secondary light
      with ``stop-opacity`` bell falloffs + joint Porter-Duff polish, Route B) + Route C.
    """
    if region.is_stroke_or_text or region.area < 36 or min(region.width, region.height) < 6:
        return None
    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 or y1 <= y0 or y1 > orig_rgb.shape[0] or x1 > orig_rgb.shape[1]:
        return None

    # Check Route C swallowed-core ring first for M2+
    if version != EngineVersion.M1:
        probe = _probe_swallowed_core(region, orig_rgb, context)
        if probe.detected:
            return _reconstruct_ringed_core(region, orig_rgb, probe, version=version, context=context)

    ell = _fit_region_ellipse(region.mask, region.bbox)
    if ell.aspect > 2.6 or ell.ellipse_iou < 0.50:
        return None

    clean_mask, _ = _get_clean_interior_mask(region, ell, context)

    if version == EngineVersion.M1:
        return fit_route_a_elliptical_radial(
            region,
            orig_rgb,
            ell=ell,
            clean_mask=clean_mask,
            specular_safe=False,
            rim_protected=False,
            n_stops=5,
            simplify_de=0.80,
            max_iter=70,
            context=context,
        )

    if version == EngineVersion.M2:
        return fit_route_a_elliptical_radial(
            region,
            orig_rgb,
            ell=ell,
            clean_mask=clean_mask,
            specular_safe=True,
            rim_protected=True,
            n_stops=8,
            simplify_de=0.50,
            max_iter=150,
            context=context,
        )

    # M3 / M4 / M5: Physics-guided 3D hemisphere normal-field inversion + layered SVG
    return fit_route_b_blinn_phong_layered(
        region,
        orig_rgb,
        ell=ell,
        clean_mask=clean_mask,
        context=context,
    )


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Cross-region scene-level sphere recovery (swallowed-core nanoparticles in M2+)."""
    if version == EngineVersion.M1:
        return []
    return recover_swallowed_cores(regions, orig_rgb, context=context, version=version)


__all__ = [
    "TRACK_ID",
    "ellipse_to_bezier_path",
    "fit_route_a_elliptical_radial",
    "fit_route_b_blinn_phong_layered",
    "reconstruct",
    "reconstruct_scene_objects",
    "recover_swallowed_cores",
    "score_region",
]
