"""Direction 7: Illumination, Specular & Albedo Separation (光照、高光与反射率分离).

Physics- and color-science-driven intrinsic decomposition engine:
    I(x, y) = A(x, y) * L(x, y) + S(x, y)

Solves three pervasive scientific-illustration vectorization defects using pure
Adobe Illustrator-compatible SVG 1.1 (zero <image>, zero <filter>/<feGaussianBlur>):
  1. Highlight fragmentation (高光碎片): consolidates shattered specular micro-islands
     (both interior holes and multi-ring concentric / rim-notching highlight shards)
     into ONE smooth clipped rotated-elliptical <radialGradient> / <linearGradient>
     overlay with monotonic stop-opacity falloff.
  2. Shadow contamination (阴影污染): separates localized cast shadows and dark edge
     bleed from smooth surface illumination via chromaticity-guided Screened-Poisson
     Retinex so base gradients remain uncontaminated, optionally emitting genuine
     soft cast shadows as clean low-opacity overlays.
  3. Dark-dip / AA-flare stop poisoning: estimates consistent scene-wide key light
     direction (lx, ly) and scrubs boundary AA bleed and non-physical stop dips/flares
     directly in OKLab color space.

Three distinct mathematical routes are exposed and benchmarked:
  - Route A ("route_a"): Shafer Dichromatic Chromaticity Projection (linear RGB + OKLab)
  - Route B ("route_b"): Retinex / Chromaticity-Guided Screened-Poisson Illumination vs Albedo
  - Route C ("route_c"): Global Scene Light-Direction Consensus + OKLab Stop/AA Sanitizer
  - Default ("hybrid"): Joint synthesis combining Routes A + B + C with analytical
    Porter-Duff forward verification and atomic layer acceptance gating.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy import ndimage, optimize, sparse
from scipy.sparse.linalg import factorized, spsolve

from ..color import (
    adaptive_knot_offsets,
    eval_stops_srgb,
    fit_stops_lsq,
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_rgb,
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
    VERSION_ORDER,
)

TRACK_ID = "t07_lighting"
DEFAULT_LIGHT_DIR: tuple[float, float] = (-0.70710678, -0.70710678)  # top-left (+x right, +y down)
_UNIT_WHITE_LIN = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)


@dataclass
class IntrinsicDecomposition:
    """Physics-based intrinsic reflection decomposition: I(x,y) = A(x,y) * L(x,y) + S(x,y)."""

    albedo_rgb: np.ndarray  # float64 (bh, bw, 3) in [0, 255], smooth decontaminated albedo
    illumination_map: np.ndarray  # float64 (bh, bw) >= 0, smooth diffuse shading L(x,y)
    specular_map: np.ndarray  # float64 (bh, bw) in [0, 1], normalized specular intensity S(x,y)
    shadow_mask: np.ndarray  # bool (bh, bw), cast-shadow / dark-contamination mask
    specular_ellipse_params: dict[str, Any] | None  # fitted specular lobe parameters or None
    diffuse_rgb: np.ndarray | None = None  # float64 (bh, bw, 3) in [0, 255], clean A*L diffuse field
    shadow_strength: np.ndarray | None = None  # float64 (bh, bw) in [0, 1], cast-shadow attenuation
    aa_bleed_mask: np.ndarray | None = None  # bool (bh, bw), boundary AA-bleed / dark-dip rim pixels
    body_chromaticity: np.ndarray | None = None  # float64 (3,) unit linear-RGB body direction
    illuminant_rgb: RGB = (255, 255, 255)
    route_used: str = "hybrid"
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal Geometry, Mask & Color Helpers
# ---------------------------------------------------------------------------


def _ensure_pure_mask(mask: np.ndarray, pure_mask: np.ndarray | None) -> np.ndarray:
    """Guarantee a usable interior boolean mask, falling back safely on thin regions."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not np.any(m):
        return m
    if pure_mask is not None:
        pm = np.asarray(pure_mask, dtype=bool) & m
        if int(np.count_nonzero(pm)) >= max(8, int(0.12 * np.count_nonzero(m))):
            return pm
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    er = cv2.erode(m.astype(np.uint8), kernel, iterations=1) > 0
    if int(np.count_nonzero(er)) >= 8:
        return er
    return m


def _fmt_num(v: float, dec: int = 3) -> str:
    if not math.isfinite(v):
        v = 0.0
    if abs(v) < 10.0 ** (-dec):
        v = 0.0
    s = f"{v:.{dec}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _build_ellipse_transform(cx: float, cy: float, angle_deg: float, sy: float) -> str | None:
    """Build standard SVG 1.1 gradientTransform for a rotated elliptical radial gradient."""
    sy_c = float(np.clip(sy, 0.12, 8.0))
    if abs(sy_c - 1.0) < 0.03:
        return f"translate({_fmt_num(cx, 2)} {_fmt_num(cy, 2)})"
    return (
        f"translate({_fmt_num(cx, 2)} {_fmt_num(cy, 2)}) "
        f"rotate({_fmt_num(angle_deg, 2)}) "
        f"scale(1 {_fmt_num(sy_c, 4)})"
    )


def _detect_aa_bleed(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    lab_pre: np.ndarray | None = None,
) -> np.ndarray:
    """Detect boundary AA-bleed pixels (dark stroke bleed, white canvas halo, foreign hue).

    Compares each rim pixel (mask & ~pure_mask) against its exact Euclidean nearest
    pure-interior pixel in OKLab space, flagging jumps that exceed local interior variation.
    """
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    rim = m & (~pm)
    if not np.any(rim) or not np.any(pm):
        return np.zeros_like(m, dtype=bool)

    lab = rgb_to_oklab(orig_patch) if lab_pre is None else lab_pre
    _, (idx_y, idx_x) = ndimage.distance_transform_edt(~pm, return_indices=True)
    nearest_lab = lab[idx_y, idx_x]

    gx = np.abs(np.diff(lab, axis=1))
    gy = np.abs(np.diff(lab, axis=0))
    mx = pm[:, :-1] & pm[:, 1:]
    my = pm[:-1, :] & pm[1:, :]
    steps = []
    if np.any(mx):
        steps.append(np.linalg.norm(gx[mx], axis=-1) * 100.0)
    if np.any(my):
        steps.append(np.linalg.norm(gy[my], axis=-1) * 100.0)
    step_p90 = float(np.percentile(np.concatenate(steps), 90.0)) if steps else 2.0

    diff_lab = lab - nearest_lab
    de_rim = np.linalg.norm(diff_lab, axis=-1) * 100.0
    dL_rim = diff_lab[..., 0]
    dC_rim = np.hypot(diff_lab[..., 1], diff_lab[..., 2])

    L_pure = lab[pm, 0]
    C_pure = np.hypot(lab[pm, 1], lab[pm, 2])
    L_lo = float(np.percentile(L_pure, 3.0))
    L_hi = float(np.percentile(L_pure, 97.0))
    C_med = float(np.median(C_pure))

    de_thresh = max(5.5, 2.4 * step_p90)
    dark_dip = (dL_rim < -max(0.05, 0.022 * step_p90)) & (lab[..., 0] < L_lo - 0.025)
    white_flare = (
        (dL_rim > max(0.05, 0.022 * step_p90))
        & (lab[..., 0] > L_hi + 0.02)
        & (np.hypot(lab[..., 1], lab[..., 2]) < max(0.02, 0.72 * C_med))
    )
    chroma_jump = (dC_rim > max(0.04, 0.015 * step_p90)) & (de_rim > 4.5)
    return rim & ((de_rim > de_thresh) | dark_dip | white_flare | chroma_jump)


def _fit_irls_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,
    weights: np.ndarray | None = None,
    asymmetric_upper: bool = False,
    n_iter: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2D plane z = a*x + b*y + c using Huber or asymmetric upper-envelope IRLS."""
    n = xs.size
    if n < 3:
        m = float(np.mean(vals)) if n > 0 else 0.0
        return np.array([0.0, 0.0, m], dtype=np.float64), np.full(n, m, dtype=np.float64)
    A = np.column_stack([xs, ys, np.ones(n, dtype=np.float64)])
    w_base = np.ones(n, dtype=np.float64) if weights is None else np.maximum(weights, 0.0)
    if float(np.sum(w_base)) <= 1e-9:
        w_base = np.ones(n, dtype=np.float64)
    w = w_base.copy()
    coef = np.array([0.0, 0.0, float(np.average(vals, weights=w))], dtype=np.float64)
    for _ in range(n_iter):
        AtW = A.T * w[None, :]
        M = AtW @ A + 1e-9 * np.eye(3)
        rhs = AtW @ vals
        try:
            coef = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        pred = A @ coef
        res = vals - pred
        mad = float(np.median(np.abs(res))) + 1e-4
        scale = max(1.4826 * mad, 0.015)
        u = res / scale
        if asymmetric_upper:
            huber = np.where(
                u < -0.7,
                0.08 / (1.0 + u * u),
                np.where(u > 1.8, 1.8 / np.maximum(u, 1e-6), 1.0),
            )
        else:
            huber = np.where(np.abs(u) <= 1.5, 1.0, 1.5 / np.maximum(np.abs(u), 1e-6))
        w = w_base * huber
    return coef, A @ coef


def _fit_irls_quad(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,
    weights: np.ndarray | None = None,
    asymmetric_lower_envelope: bool = False,
    asymmetric_upper_envelope: bool = False,
    n_iter: int = 5,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit normalized 2D quadratic surface with IRLS (for smooth diffuse envelope)."""
    n = xs.size
    if n < 8:
        c, p = _fit_irls_plane(xs, ys, vals, weights=weights)
        return np.array([0.0, 0.0, 0.0, c[0], c[1], c[2]], dtype=np.float64), p
    A = np.column_stack([xs * xs, xs * ys, ys * ys, xs, ys, np.ones(n, dtype=np.float64)])
    w_base = np.ones(n, dtype=np.float64) if weights is None else np.maximum(weights, 0.0)
    if float(np.sum(w_base)) <= 1e-9:
        w_base = np.ones(n, dtype=np.float64)
    w = w_base.copy()
    R = np.diag([ridge, ridge, ridge, ridge * 0.1, ridge * 0.1, 0.0])
    coef = np.zeros(6, dtype=np.float64)
    coef[5] = float(np.average(vals, weights=w))
    for _ in range(n_iter):
        AtW = A.T * w[None, :]
        M = AtW @ A + R * max(float(np.sum(w)), 1.0)
        rhs = AtW @ vals
        try:
            coef = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        pred = A @ coef
        res = vals - pred
        mad = float(np.median(np.abs(res))) + 1e-4
        scale = max(1.4826 * mad, 0.018)
        u = res / scale
        if asymmetric_lower_envelope:
            huber = np.where(
                u > 0.75,
                0.06 / (1.0 + u * u),
                np.where(u < -1.8, 1.8 / np.maximum(-u, 1e-6), 1.0),
            )
        elif asymmetric_upper_envelope:
            huber = np.where(
                u < -0.75,
                0.06 / (1.0 + u * u),
                np.where(u > 1.8, 1.8 / np.maximum(u, 1e-6), 1.0),
            )
        else:
            huber = np.where(np.abs(u) <= 1.5, 1.0, 1.5 / np.maximum(np.abs(u), 1e-6))
        w = w_base * huber
    return coef, A @ coef


def _solve_screened_poisson_multi(
    targets: list[np.ndarray],
    mask: np.ndarray,
    data_weights: np.ndarray,
    edge_guidance_chrom: np.ndarray | None = None,
    lam: float = 18.0,
    sigma_c: float = 0.045,
    max_solve_dim: int = 64,
) -> list[np.ndarray]:
    """Fast exact multi-RHS Screened-Poisson solver on an arbitrary 2D region mask.

    Factorizes the sparse Laplacian matrix ONCE and solves all right-hand sides together.
    Smoothly downsamples large grids (> max_solve_dim) for sub-5ms speed on low-frequency
    illumination and albedo fields.
    """
    h, w = mask.shape
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return [np.asarray(t, dtype=np.float64).copy() for t in targets]

    if max(h, w) > max_solve_dim:
        scale = float(max_solve_dim) / float(max(h, w))
        sh = max(8, int(round(h * scale)))
        sw = max(8, int(round(w * scale)))
        m_s = cv2.resize(m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(m_s):
            m_s = cv2.resize(m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0.1
        w_eff = (np.maximum(data_weights, 1e-4) * m).astype(np.float32)
        wt_den = cv2.resize(w_eff, (sw, sh), interpolation=cv2.INTER_AREA)
        w_s = cv2.resize((data_weights * m).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float64)
        t_s_list = []
        for t in targets:
            wt_num = cv2.resize((t * w_eff).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
            t_s_list.append(np.where(wt_den > 1e-6, wt_num / np.maximum(wt_den, 1e-6), 0.0).astype(np.float64))
        ch_s = (
            cv2.resize(edge_guidance_chrom.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float64)
            if edge_guidance_chrom is not None
            else None
        )
        lam_s = max(lam * (scale * scale), 1.5)
        sols_s = _solve_screened_poisson_multi(
            t_s_list, m_s, w_s, ch_s, lam=lam_s, sigma_c=sigma_c, max_solve_dim=max_solve_dim + 1
        )
        _, (ny, nx) = ndimage.distance_transform_edt(~m_s, return_indices=True)
        out_list = []
        for t_orig, sol_s in zip(targets, sols_s):
            sol_up = cv2.resize(sol_s[ny, nx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
            out_list.append(np.where(m, sol_up, t_orig))
        return out_list

    idx_map = np.full((h, w), -1, dtype=np.int32)
    ys, xs = np.nonzero(m)
    n = ys.size
    if n == 0:
        return [np.asarray(t, dtype=np.float64).copy() for t in targets]
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)
    w_vec = np.maximum(np.asarray(data_weights, dtype=np.float64)[ys, xs], 1e-5)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    diag = w_vec.copy()

    for dy, dx in ((0, 1), (1, 0)):
        if dy == 0:
            valid = (idx_map[:, :-1] >= 0) & (idx_map[:, 1:] >= 0)
            py, px = np.nonzero(valid)
            qy, qx = py, px + 1
        else:
            valid = (idx_map[:-1, :] >= 0) & (idx_map[1:, :] >= 0)
            py, px = np.nonzero(valid)
            qy, qx = py + 1, px
        if py.size == 0:
            continue
        pi = idx_map[py, px]
        qi = idx_map[qy, qx]
        if edge_guidance_chrom is not None:
            dc = edge_guidance_chrom[py, px] - edge_guidance_chrom[qy, qx]
            d2 = np.sum(dc * dc, axis=-1)
            g = np.clip(np.exp(-d2 / max(2.0 * sigma_c * sigma_c, 1e-6)), 0.05, 1.0)
        else:
            g = np.ones(pi.size, dtype=np.float64)
        ew = lam * g
        rows_list.extend([pi, qi])
        cols_list.extend([qi, pi])
        vals_list.extend([-ew, -ew])
        np.add.at(diag, pi, ew)
        np.add.at(diag, qi, ew)

    rows_list.append(np.arange(n, dtype=np.int32))
    cols_list.append(np.arange(n, dtype=np.int32))
    vals_list.append(diag)

    A = sparse.coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n, n),
    ).tocsc()

    out_list: list[np.ndarray] = []
    try:
        solve_fn = factorized(A) if len(targets) > 1 else None
        for t in targets:
            t_vec = np.asarray(t, dtype=np.float64)[ys, xs]
            rhs = w_vec * t_vec
            sol_vec = solve_fn(rhs) if solve_fn is not None else spsolve(A, rhs)
            if not np.all(np.isfinite(sol_vec)):
                sol_vec = t_vec
            out = np.asarray(t, dtype=np.float64).copy()
            out[ys, xs] = sol_vec
            out_list.append(out)
    except Exception:
        out_list = [np.asarray(t, dtype=np.float64).copy() for t in targets]
    return out_list


def _solve_screened_poisson_2d(
    target: np.ndarray,
    mask: np.ndarray,
    data_weights: np.ndarray,
    edge_guidance_chrom: np.ndarray | None = None,
    lam: float = 18.0,
    sigma_c: float = 0.045,
    max_solve_dim: int = 64,
) -> np.ndarray:
    """Single-channel wrapper around fast multi-RHS Screened-Poisson solver."""
    return _solve_screened_poisson_multi(
        [target],
        mask,
        data_weights,
        edge_guidance_chrom=edge_guidance_chrom,
        lam=lam,
        sigma_c=sigma_c,
        max_solve_dim=max_solve_dim,
    )[0]


# ---------------------------------------------------------------------------
# Route C1: Global Scene Light-Direction Estimator
# ---------------------------------------------------------------------------


def _estimate_region_light_cue(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    area: int,
    perimeter: float,
) -> tuple[np.ndarray, float] | None:
    """Estimate single-region 2D unit light vector (lx, ly) and confidence weight."""
    pm = _ensure_pure_mask(mask, pure_mask)
    if int(np.count_nonzero(pm)) < 16:
        return None
    lab = rgb_to_oklab(orig_patch)
    L = lab[..., 0]
    L_pure = L[pm]
    L_p05, L_p50, L_p95 = np.percentile(L_pure, [5.0, 50.0, 95.0])
    L_span = float(L_p95 - L_p05)
    if L_span < 0.038:
        return None

    bh, bw = mask.shape
    ys_p, xs_p = np.nonzero(pm)
    cx_m = float(np.mean(xs_p))
    cy_m = float(np.mean(ys_p))
    scale = max(float(max(bw, bh)) * 0.5, 1.0)
    xn = (xs_p.astype(np.float64) - cx_m) / scale
    yn = (ys_p.astype(np.float64) - cy_m) / scale

    mid_sel = (L_pure >= np.percentile(L_pure, 10.0)) & (L_pure <= np.percentile(L_pure, 92.0))
    if int(np.count_nonzero(mid_sel)) < 12:
        mid_sel = np.ones_like(L_pure, dtype=bool)
    coef, pred = _fit_irls_plane(xn[mid_sel], yn[mid_sel], L_pure[mid_sel])
    gx, gy = float(coef[0]), float(coef[1])
    gnorm = math.hypot(gx, gy)
    v_diff: np.ndarray | None = None
    r2_diff = 0.0
    if gnorm > 1e-4:
        v_diff = np.array([gx / gnorm, gy / gnorm], dtype=np.float64)
        var_tot = float(np.var(L_pure[mid_sel])) + 1e-8
        var_res = float(np.mean((L_pure[mid_sel] - pred) ** 2))
        r2_diff = float(np.clip(1.0 - var_res / var_tot, 0.0, 1.0))

    dist_map = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_d = float(np.max(dist_map))
    v_spec: np.ndarray | None = None
    spec_conf = 0.0
    if max_d >= 3.0:
        peak_y, peak_x = np.unravel_index(int(np.argmax(dist_map)), dist_map.shape)
        core = dist_map >= 0.85 * max_d
        cy_c, cx_c = np.nonzero(core)
        icx = float(np.mean(cx_c)) if cx_c.size else float(peak_x)
        icy = float(np.mean(cy_c)) if cy_c.size else float(peak_y)

        L_hi_thresh = max(float(np.percentile(L_pure, 90.0)), float(L_p50) + 0.08)
        bright = pm & (L >= L_hi_thresh)
        b_cnt = int(np.count_nonzero(bright))
        if 3 <= b_cnt <= int(0.35 * np.count_nonzero(pm)):
            by, bx = np.nonzero(bright)
            bw_wt = np.maximum(L[by, bx] - float(L_p50), 1e-4) ** 2
            sx = float(np.average(bx, weights=bw_wt))
            sy = float(np.average(by, weights=bw_wt))
            dx_s, dy_s = sx - icx, sy - icy
            d_s = math.hypot(dx_s, dy_s)
            if d_s >= 0.12 * max_d:
                v_spec = np.array([dx_s / d_s, dy_s / d_s], dtype=np.float64)
                spec_conf = float(np.clip((float(L_p95 - L_p50) - 0.06) / 0.25, 0.2, 1.0))

    if v_diff is None and v_spec is None:
        return None
    if v_diff is not None and v_spec is not None:
        agree = float(np.dot(v_diff, v_spec))
        if agree > 0.25:
            v = 0.45 * v_diff + 0.55 * v_spec
            v /= max(float(np.linalg.norm(v)), 1e-6)
            cue_conf = (0.45 * max(r2_diff, 0.2) + 0.55 * spec_conf) * (1.0 + 0.35 * agree)
        elif spec_conf >= 0.55 and r2_diff < 0.35:
            v = v_spec
            cue_conf = spec_conf * 0.75
        else:
            v = v_diff
            cue_conf = max(r2_diff, 0.15) * 0.75
    elif v_spec is not None:
        v = v_spec
        cue_conf = spec_conf * 0.8
    else:
        v = v_diff  # type: ignore[assignment]
        cue_conf = max(r2_diff, 0.12) * 0.8

    circ = float(np.clip(4.0 * math.pi * max(area, 1) / max(perimeter * perimeter, 1.0), 0.0, 1.0))
    shape_wt = 0.30 + 0.70 * (circ ** 0.75)
    contrast_wt = float(np.clip(L_span / 0.28, 0.15, 1.0))
    area_wt = float(np.clip(math.sqrt(max(area, 1) / 350.0), 0.25, 1.4))
    return v, float(cue_conf * shape_wt * contrast_wt * area_wt)


def estimate_scene_light_direction(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
) -> tuple[float, float]:
    """Estimate consistent scene-wide 2D key light unit vector (lx, ly).

    Convention: image coordinates (+x right, +y down), pointing FROM shaded objects
    TOWARD the key light source (e.g. top-left lighting -> lx < 0, ly < 0).
    """
    if not regions or orig_rgb.size == 0:
        return DEFAULT_LIGHT_DIR

    H, W = orig_rgb.shape[:2]
    img_area = float(max(H * W, 1))
    vecs: list[np.ndarray] = []
    wts: list[float] = []

    for r in regions:
        if r.is_stroke_or_text or r.area < 40:
            continue
        if r.is_background_touching and r.area > 0.12 * img_area:
            continue
        x0, y0, x1, y1 = r.bbox
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W, x1), min(H, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        patch = orig_rgb[y0c:y1c, x0c:x1c]
        if patch.shape[:2] != r.mask.shape:
            continue
        cue = _estimate_region_light_cue(patch, r.mask, r.pure_mask, r.area, r.perimeter)
        if cue is not None:
            v, w = cue
            if w > 1e-4 and np.all(np.isfinite(v)):
                vecs.append(v)
                wts.append(w)

    if not vecs:
        return DEFAULT_LIGHT_DIR

    V = np.vstack(vecs)
    W_arr = np.asarray(wts, dtype=np.float64)
    if V.shape[0] == 1:
        vn = float(np.linalg.norm(V[0]))
        return (float(V[0, 0] / max(vn, 1e-6)), float(V[0, 1] / max(vn, 1e-6)))

    cos_mat = np.clip(V @ V.T, -1.0, 1.0)
    agree_scores = (np.maximum(cos_mat, 0.0) ** 2) @ W_arr
    cur = V[int(np.argmax(agree_scores))].copy()

    for _ in range(6):
        dots = np.clip(V @ cur, -1.0, 1.0)
        ang_w = np.where(dots > 0.0, (0.5 + 0.5 * dots) ** 3, 0.02 * np.maximum(0.0, 1.0 + dots))
        comb_w = W_arr * ang_w
        if float(np.sum(comb_w)) <= 1e-9:
            break
        s = np.sum(V * comb_w[:, None], axis=0)
        sn = float(np.linalg.norm(s))
        if sn < 1e-6:
            break
        cur = s / sn

    lx, ly = float(cur[0]), float(cur[1])
    if not (math.isfinite(lx) and math.isfinite(ly)):
        return DEFAULT_LIGHT_DIR
    nrm = math.hypot(lx, ly)
    return (lx / nrm, ly / nrm) if nrm >= 1e-6 else DEFAULT_LIGHT_DIR


# ---------------------------------------------------------------------------
# Route C2: Poisoned-Stop / AA-Flare Sanitizer in OKLab
# ---------------------------------------------------------------------------


def sanitize_gradient_stops_oklab(
    stops: tuple[GradientStop, ...] | list[GradientStop],
    t_pure: np.ndarray,
    rgb_pure: np.ndarray,
    weights_pure: np.ndarray | None = None,
    suppress_endpoints: bool = True,
    suppress_interior: bool = True,
) -> tuple[GradientStop, ...]:
    """Scrub dark-dip, whitewash AA-flare, and gamut-overshoot stop poisoning in OKLab."""
    ordered = sorted((s.clamped() for s in stops), key=lambda s: s.offset)
    k = len(ordered)
    if k < 2 or t_pure.size < 8:
        return tuple(ordered)

    offs = np.array([s.offset for s in ordered], dtype=np.float64)
    cols = np.array([s.color for s in ordered], dtype=np.float64)
    ops = np.array([s.opacity for s in ordered], dtype=np.float64)
    stop_lab = rgb_to_oklab(cols)

    # Subsample pure pixels if huge (O(1) bounded speed, identical quantiles)
    t_p = np.clip(np.asarray(t_pure, dtype=np.float64).ravel(), 0.0, 1.0)
    rgb_p = np.asarray(rgb_pure, dtype=np.float64).reshape(-1, 3)
    if t_p.size > 4000:
        step = t_p.size // 4000
        t_p = t_p[::step]
        rgb_p = rgb_p[::step]
    lab_p = rgb_to_oklab(rgb_p)

    L_lo, L_hi = np.percentile(lab_p[:, 0], [1.5, 98.5])
    a_lo, a_hi = np.percentile(lab_p[:, 1], [1.5, 98.5])
    b_lo, b_hi = np.percentile(lab_p[:, 2], [1.5, 98.5])
    C_hi = float(np.percentile(np.hypot(lab_p[:, 1], lab_p[:, 2]), 98.5))

    def _local_pure_lab(t0: float, half_w: float = 0.09) -> tuple[np.ndarray | None, int]:
        sel = np.abs(t_p - t0) <= half_w
        cnt = int(np.count_nonzero(sel))
        if cnt < 5:
            return None, cnt
        return np.median(lab_p[sel], axis=0), cnt

    # 1. Clamp wild extrapolation overshoot outside pure-interior OKLab gamut
    stop_lab[:, 0] = np.clip(stop_lab[:, 0], max(0.0, float(L_lo) - 0.03), min(1.0, float(L_hi) + 0.03))
    stop_lab[:, 1] = np.clip(stop_lab[:, 1], float(a_lo) - 0.025, float(a_hi) + 0.025)
    stop_lab[:, 2] = np.clip(stop_lab[:, 2], float(b_lo) - 0.025, float(b_hi) + 0.025)

    # 2. Endpoint AA dark-dip and whitewash flare suppression
    if suppress_endpoints and k >= 3:
        for end_i, n1, n2 in ((0, 1, 2), (k - 1, k - 2, k - 3)):
            loc_lab, cnt = _local_pure_lab(float(offs[end_i]), half_w=0.085)
            dt1 = offs[n1] - offs[n2]
            dt0 = offs[end_i] - offs[n1]
            slope = (stop_lab[n1] - stop_lab[n2]) / dt1 if abs(dt1) > 1e-4 else np.zeros(3)
            extrap = stop_lab[n1] + 0.70 * slope * dt0
            extrap[0] = float(np.clip(extrap[0], float(L_lo) - 0.015, float(L_hi) + 0.015))
            extrap[1] = float(np.clip(extrap[1], float(a_lo) - 0.01, float(a_hi) + 0.01))
            extrap[2] = float(np.clip(extrap[2], float(b_lo) - 0.01, float(b_hi) + 0.01))

            cur = stop_lab[end_i]
            C_cur = math.hypot(cur[1], cur[2])
            C_n1 = math.hypot(stop_lab[n1, 1], stop_lab[n1, 2])
            ref = loc_lab if (loc_lab is not None and cnt >= max(10, int(0.02 * t_p.size))) else extrap
            dL_ref = float(cur[0] - ref[0])
            dL_nb = float(cur[0] - stop_lab[n1, 0])
            de_ref = float(np.linalg.norm(cur - ref)) * 100.0

            is_dark_dip = (dL_ref < -0.042) or (dL_nb < -0.075 and (loc_lab is None or float(loc_lab[0] - cur[0]) > 0.035))
            is_white_flare = (
                (dL_ref > 0.042 and C_cur < max(0.02, 0.72 * C_n1))
                or (dL_nb > 0.075 and C_cur < 0.65 * C_n1 and (loc_lab is None or float(cur[0] - loc_lab[0]) > 0.035))
            )
            is_sparse_wild = (cnt < max(8, int(0.015 * t_p.size))) and (de_ref > 4.5)

            if is_dark_dip or is_white_flare or is_sparse_wild:
                target_lab = ref if loc_lab is not None else extrap
                stop_lab[end_i] = 0.85 * target_lab + 0.15 * cur

    # 3. Interior dark-dip / AA-spike scrub in OKLab
    if suppress_interior and k >= 3:
        for i in range(1, k - 1):
            span = max(offs[i + 1] - offs[i - 1], 1e-6)
            frac = (offs[i] - offs[i - 1]) / span
            chord = stop_lab[i - 1] * (1.0 - frac) + stop_lab[i + 1] * frac
            cur = stop_lab[i]
            loc_lab, cnt = _local_pure_lab(float(offs[i]), half_w=0.07)

            min_nb_L = min(float(stop_lab[i - 1, 0]), float(stop_lab[i + 1, 0]))
            max_nb_L = max(float(stop_lab[i - 1, 0]), float(stop_lab[i + 1, 0]))
            is_dip = (cur[0] < min_nb_L - 0.032) and ((chord[0] - cur[0]) > 0.042)
            is_spike = (cur[0] > max_nb_L + 0.045) and ((cur[0] - chord[0]) > 0.055)

            if is_dip or is_spike:
                if loc_lab is None or abs(float(loc_lab[0] - cur[0])) > 0.025 or cnt < max(10, int(0.02 * t_p.size)):
                    anchor = 0.65 * chord + 0.35 * (loc_lab if loc_lab is not None else chord)
                    stop_lab[i] = 0.82 * anchor + 0.18 * cur

    # 4. Prevent chroma spikes beyond pure-interior physical chroma
    C_stops = np.hypot(stop_lab[:, 1], stop_lab[:, 2])
    over_c = C_stops > (C_hi + 0.025)
    if np.any(over_c):
        scale_c = (C_hi + 0.025) / np.maximum(C_stops[over_c], 1e-6)
        stop_lab[over_c, 1] *= scale_c
        stop_lab[over_c, 2] *= scale_c

    rgb_clean = oklab_to_rgb(stop_lab)
    return tuple(
        GradientStop(
            offset=round(float(offs[i]), 4),
            color=(
                int(min(255, max(0, round(float(rgb_clean[i, 0]))))),
                int(min(255, max(0, round(float(rgb_clean[i, 1]))))),
                int(min(255, max(0, round(float(rgb_clean[i, 2]))))),
            ),
            opacity=float(ops[i]),
        )
        for i in range(k)
    )


# ---------------------------------------------------------------------------
# Specular Lobe Ellipse Fitting (Shared by Routes A, B, and Hybrid)
# ---------------------------------------------------------------------------


def _fit_specular_ellipse_params(
    specular_map: np.ndarray,
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    illuminant_rgb: RGB = (255, 255, 255),
) -> dict[str, Any] | None:
    """Fit ONE consolidated rotated elliptical specular lobe from a specular intensity map."""
    bh, bw = mask.shape
    pm = _ensure_pure_mask(mask, pure_mask)
    spec = np.where(mask, np.clip(specular_map, 0.0, 1.0), 0.0)

    spec_pure = spec[pm]
    if spec_pure.size < 6:
        return None
    peak_val = float(np.max(spec_pure))
    med_val = float(np.median(spec_pure))
    if peak_val < 0.16 or (peak_val - med_val) < 0.10:
        return None

    core_thresh = max(0.13, 0.26 * peak_val)
    core = pm & (spec >= core_thresh)
    core_cnt = int(np.count_nonzero(core))
    pm_cnt = int(np.count_nonzero(pm))
    if core_cnt < 3:
        return None

    # If a broad glossy skirt exceeds 40% of interior, tighten core_thresh around the true bright peak
    # (critical for small glossy pills/vials where specular + halo cover a large fraction of the half!).
    if core_cnt > int(0.40 * pm_cnt):
        tight_thresh = max(0.30, 0.55 * peak_val, float(np.percentile(spec_pure, 72.0)))
        core_tight = pm & (spec >= tight_thresh)
        tc = int(np.count_nonzero(core_tight))
        if 3 <= tc <= int(0.38 * pm_cnt) and (peak_val - float(np.percentile(spec_pure, 40.0))) >= 0.14:
            core = core_tight
            core_cnt = tc
            core_thresh = tight_thresh
        else:
            return None

    num_cc, cc_labels, _, cc_cent = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    if num_cc <= 1:
        return None
    best_lbl = 1
    best_energy = -1.0
    for lbl in range(1, num_cc):
        comp = cc_labels == lbl
        en = float(np.sum(spec[comp] ** 2))
        if en > best_energy:
            best_energy = en
            best_lbl = lbl
    bx_best, by_best = float(cc_cent[best_lbl, 0]), float(cc_cent[best_lbl, 1])
    diag = math.hypot(bw, bh)
    keep = np.zeros_like(core, dtype=bool)
    n_merged_islands = 0
    for lbl in range(1, num_cc):
        cx_l, cy_l = float(cc_cent[lbl, 0]), float(cc_cent[lbl, 1])
        if lbl == best_lbl or math.hypot(cx_l - bx_best, cy_l - by_best) <= max(14.0, 0.45 * diag):
            keep |= cc_labels == lbl
            n_merged_islands += 1

    skirt = mask & (spec >= max(0.07, 0.14 * peak_val))
    dil_keep = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    support = keep | (skirt & dil_keep)
    sy_idx, sx_idx = np.nonzero(support)
    if sx_idx.size < 3:
        return None

    wt = np.maximum(spec[sy_idx, sx_idx], 1e-4) ** 1.6
    wt_sum = float(np.sum(wt))
    cx = float(np.sum(sx_idx * wt) / wt_sum) + 0.5
    cy = float(np.sum(sy_idx * wt) / wt_sum) + 0.5

    dx = (sx_idx.astype(np.float64) + 0.5) - cx
    dy = (sy_idx.astype(np.float64) + 0.5) - cy
    cov = np.array(
        [
            [float(np.sum(wt * dx * dx) / wt_sum) + 0.35, float(np.sum(wt * dx * dy) / wt_sum)],
            [float(np.sum(wt * dx * dy) / wt_sum), float(np.sum(wt * dy * dy) / wt_sum) + 0.35],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    lam1 = max(float(eigvals[order[0]]), 0.35)
    lam2 = max(float(eigvals[order[1]]), 0.25)
    v1 = eigvecs[:, order[0]]
    angle_deg = float(math.degrees(math.atan2(v1[1], v1[0])))

    rx = float(np.clip(2.35 * math.sqrt(lam1), 2.2, max(4.0, 0.92 * diag)))
    ry = float(np.clip(2.35 * math.sqrt(lam2), 1.8, rx))
    aspect = rx / max(ry, 1e-3)
    if aspect > 7.5:
        ry = rx / 7.5
        aspect = 7.5

    # Use pure illuminant (or 95th-percentile peak brightness) so specular highlights reach true peak white!
    top_core = keep & (spec >= float(np.percentile(spec[keep], 88.0)))
    if np.any(top_core):
        p_rgb_hi = np.percentile(orig_patch[top_core].astype(np.float64), 90.0, axis=0)
        if float(np.max(p_rgb_hi)) >= 242.0:
            peak_rgb: RGB = illuminant_rgb
        else:
            pf = 0.75 * np.array(illuminant_rgb, dtype=np.float64) + 0.25 * np.maximum(p_rgb_hi, 230.0)
            peak_rgb = (
                int(min(255, max(235, round(float(pf[0]))))),
                int(min(255, max(235, round(float(pf[1]))))),
                int(min(255, max(235, round(float(pf[2]))))),
            )
    else:
        peak_rgb = illuminant_rgb

    ys_g, xs_g = np.mgrid[0:bh, 0:bw].astype(np.float64) + 0.5
    ang_r = math.radians(angle_deg)
    ca, sa = math.cos(ang_r), math.sin(ang_r)
    u = ((xs_g - cx) * ca + (ys_g - cy) * sa) / max(rx, 1e-3)
    v = (-(xs_g - cx) * sa + (ys_g - cy) * ca) / max(ry, 1e-3)
    r_norm = np.hypot(u, v)

    stop_offs = (0.0, 0.25, 0.52, 0.78, 1.0)
    raw_ops = []
    # Anchor peak opacity from the actual highlight core (handles curved C-shaped pill highlights
    # whose geometric centroid lies slightly off the brightest ridge!).
    core_peak = float(np.percentile(spec[keep], 90.0)) if np.any(keep) else peak_val
    for k_i, off in enumerate(stop_offs[:-1]):
        lo = max(0.0, off - 0.18)
        hi = off + 0.18
        ring = mask & (r_norm >= lo) & (r_norm <= hi)
        if np.any(ring):
            val = float(np.percentile(spec[ring], 85.0 if k_i == 0 else 65.0))
        else:
            val = core_peak * math.exp(-2.8 * off * off)
        if k_i == 0:
            val = max(val, 0.85 * core_peak)
        raw_ops.append(float(np.clip(val, 0.0, 0.98)))
    raw_ops.append(0.0)
    for k_i in range(1, len(raw_ops)):
        raw_ops[k_i] = min(raw_ops[k_i], raw_ops[k_i - 1])
    raw_ops[-1] = 0.0

    peak_op = float(raw_ops[0])
    if peak_op < 0.14:
        return None

    return {
        "cx_local": cx,
        "cy_local": cy,
        "rx": rx,
        "ry": ry,
        "angle_deg": angle_deg,
        "aspect": aspect,
        "peak_opacity": peak_op,
        "peak_rgb": peak_rgb,
        "area": int(np.count_nonzero(support)),
        "core_area": core_cnt,
        "n_merged_islands": n_merged_islands,
        "strength": float(np.mean(spec[keep])),
        "shape_kind": "ribbon" if aspect >= 2.6 else "ellipse",
        "stop_offsets": stop_offs,
        "stop_opacities": tuple(round(float(a), 4) for a in raw_ops),
    }


# ---------------------------------------------------------------------------
# Route A: Shafer Dichromatic Chromaticity Projection
# ---------------------------------------------------------------------------


def _decompose_route_a_dichromatic(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    aa_bleed: np.ndarray | None = None,
    lab_pre: np.ndarray | None = None,
) -> IntrinsicDecomposition:
    """Route A: Shafer Dichromatic Reflection Model in Linear RGB + OKLab."""
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    lab = rgb_to_oklab(orig_patch) if lab_pre is None else lab_pre
    bleed = _detect_aa_bleed(orig_patch, m, pm, lab_pre=lab) if aa_bleed is None else aa_bleed
    bh, bw = m.shape

    lin = srgb_to_linear(orig_patch)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])

    e_hat = _UNIT_WHITE_LIN.copy()
    illuminant_rgb: RGB = (255, 255, 255)
    L_pure = L[pm]
    C_pure = C[pm]

    chroma_p75 = float(np.percentile(C_pure, 75.0)) if C_pure.size else 0.0
    L_p50 = float(np.median(L_pure)) if L_pure.size else 0.5
    L_p98 = float(np.percentile(L_pure, 98.0)) if L_pure.size else 0.5
    L_p05 = float(np.percentile(L_pure, 5.0)) if L_pure.size else 0.5
    is_chromatic = chroma_p75 >= 0.032

    c_b = _UNIT_WHITE_LIN.copy()
    sin_theta = 0.0
    if is_chromatic:
        L_lo_b, L_hi_b = np.percentile(L_pure, [15.0, 82.0])
        C_hi_b = float(np.percentile(C_pure, 55.0))
        body_sel = pm & (C >= C_hi_b) & (L >= L_lo_b) & (L <= L_hi_b)
        if int(np.count_nonzero(body_sel)) < 8:
            body_sel = pm & (C >= float(np.percentile(C_pure, 45.0)))
        if int(np.count_nonzero(body_sel)) < 4:
            body_sel = pm
        b_lin = lin[body_sel]
        b_norms = np.linalg.norm(b_lin, axis=-1, keepdims=True)
        valid_n = b_norms[:, 0] > 1e-3
        if np.any(valid_n):
            u_vecs = b_lin[valid_n] / b_norms[valid_n]
            w_b = (C[body_sel][valid_n] ** 2) * np.maximum(L[body_sel][valid_n], 0.08)
            c_init = np.average(u_vecs, axis=0, weights=w_b)
            c_init /= max(float(np.linalg.norm(c_init)), 1e-6)
            dots = u_vecs @ c_init
            inliers = dots >= float(np.percentile(dots, 25.0))
            c_b = np.average(u_vecs[inliers], axis=0, weights=w_b[inliers])
            c_b /= max(float(np.linalg.norm(c_b)), 1e-6)
            gamma = float(np.clip(np.dot(c_b, e_hat), -0.9999, 0.9999))
            sin_theta = math.sqrt(max(0.0, 1.0 - gamma * gamma))
            if sin_theta < 0.08:
                is_chromatic = False

    ys_g, xs_g = np.mgrid[0:bh, 0:bw].astype(np.float64)
    ys_p, xs_p = np.nonzero(pm)
    cx_m = float(np.mean(xs_p)) if xs_p.size else bw * 0.5
    cy_m = float(np.mean(ys_p)) if ys_p.size else bh * 0.5
    sc = max(float(max(bw, bh)) * 0.5, 1.0)
    xn_g = (xs_g - cx_m) / sc
    yn_g = (ys_g - cy_m) / sc

    # Quick matte-linear guard: a smooth linear pastel panel with small brightness bump above
    # median (L_p98 - L_p50 < 0.11) and high linear-plane fit has NO specular highlight!
    if is_chromatic:
        gamma = float(np.dot(c_b, e_hat))
        denom = max(1.0 - gamma * gamma, 1e-5)
        p_b = np.sum(lin * c_b[None, None, :], axis=-1)
        p_e = np.sum(lin * e_hat[None, None, :], axis=-1)
        m_s_raw = (p_e - gamma * p_b) / denom
        m_b_raw = np.maximum(0.0, (p_b - gamma * p_e) / denom)

        # True Shafer dichromatic floor: pure diffuse body pixels have m_s_raw == 0 by definition!
        # Use conservative constant floor from chroma-rich diffuse body pixels so broad glossy
        # halos (e.g., glossy red/blue pills & vials) are NEVER subtracted away by a tilted plane.
        ms_body = m_s_raw[body_sel] if np.any(body_sel) else m_s_raw[pm]
        ms_floor_const = max(0.0, float(np.percentile(ms_body, 65.0)))
        m_s_excess = np.maximum(0.0, m_s_raw - ms_floor_const)

        # Reject purely linear matte pastel gradients (where m_s increases uniformly across the whole
        # surface with no localized specular peak AND doesn't reach bright glossy white).
        is_matte_linear = False
        if (L_p98 - L_p50) < 0.095:
            is_matte_linear = True
        elif L_p98 < 0.92 and int(np.count_nonzero(pm)) >= 20:
            _, pred_ms = _fit_irls_plane(xn_g[pm], yn_g[pm], m_s_raw[pm])
            var_ms = float(np.var(m_s_raw[pm])) + 1e-8
            r2_ms_lin = 1.0 - float(np.mean((m_s_raw[pm] - pred_ms) ** 2)) / var_ms
            if r2_ms_lin > 0.93:
                is_matte_linear = True

        # Convert linear specular intensity to perceptual specular map in [0, 1]
        # Require highlight to be genuinely brighter than diffuse median so dark grey shadows
        # are NEVER mistaken for specular highlights!
        bright_gate = np.clip((L - (L_p50 + 0.025)) / 0.14, 0.0, 1.0)
        spec_srgb_est = np.clip((m_s_excess * 1.45) ** 0.72, 0.0, 1.0) * bright_gate
        if is_matte_linear:
            specular_map = np.zeros((bh, bw), dtype=np.float64)
        else:
            specular_map = np.where(m & (~bleed) & (spec_srgb_est > 0.06), spec_srgb_est, 0.0)

        # Smooth diffuse shading m_b across specular & AA-bleed pixels via fast Screened-Poisson
        spec_core = m & (specular_map > 0.15)
        w_mb = np.where(pm & (~spec_core) & (~bleed), 1.0, np.where(spec_core, 0.02, 0.05))
        m_b_clean = _solve_screened_poisson_2d(m_b_raw, m, w_mb, lam=8.0, max_solve_dim=64)
        m_b_clean = np.maximum(m_b_clean, 0.0)

        diff_lin_raw = np.clip(lin - np.maximum(0.0, m_s_excess)[..., None] * e_hat[None, None, :], 0.0, 1.0)
        body_lin_model = np.clip(m_b_clean[..., None] * c_b[None, None, :], 0.0, 1.0)
        blend_clip = np.clip(specular_map * 1.45, 0.0, 1.0)[..., None]
        diffuse_lin = (1.0 - blend_clip) * diff_lin_raw + blend_clip * body_lin_model
        diffuse_lin = np.where(bleed[..., None], body_lin_model, diffuse_lin)
        diffuse_rgb = linear_to_srgb(diffuse_lin)

        clean_sel = pm & (~spec_core) & (~bleed)
        mb_med = max(float(np.median(m_b_clean[clean_sel])) if np.any(clean_sel) else float(np.median(m_b_clean[pm])), 0.05)
        illum = np.where(m, m_b_clean / mb_med, 1.0)
        albedo_lin = np.clip(diffuse_lin / np.maximum(illum[..., None], 0.08), 0.0, 1.0)
        albedo_rgb = linear_to_srgb(albedo_lin)
    else:
        coef_q, _ = _fit_irls_quad(
            xn_g[pm],
            yn_g[pm],
            L[pm],
            asymmetric_lower_envelope=True,
        )
        L_diff_env = np.clip(
            coef_q[0] * xn_g * xn_g
            + coef_q[1] * xn_g * yn_g
            + coef_q[2] * yn_g * yn_g
            + coef_q[3] * xn_g
            + coef_q[4] * yn_g
            + coef_q[5],
            0.0,
            0.96,
        )
        L_excess = np.maximum(0.0, L - np.maximum(L_diff_env, L_p50 + 0.05))
        spec_norm = np.clip(L_excess / np.maximum(1.0 - L_diff_env, 0.12), 0.0, 1.0)
        if (L_p98 - L_p50) < 0.10:
            specular_map = np.zeros((bh, bw), dtype=np.float64)
        else:
            specular_map = np.where(m & (~bleed) & (L_excess > 0.04), spec_norm, 0.0)

        lab_diff = lab.copy()
        lab_diff[..., 0] = np.where(specular_map > 0.05, np.minimum(L, L_diff_env), L)
        diffuse_rgb = oklab_to_rgb(lab_diff)
        Y_diff = np.maximum(rgb_luma(diffuse_rgb) / 255.0, 0.02)
        Y_med = max(float(np.median(Y_diff[pm])), 0.05)
        illum = np.where(m, Y_diff / Y_med, 1.0)
        albedo_lin = np.clip(srgb_to_linear(diffuse_rgb) / np.maximum(illum[..., None], 0.08), 0.0, 1.0)
        albedo_rgb = linear_to_srgb(albedo_lin)

    spec_params = _fit_specular_ellipse_params(specular_map, orig_patch, m, pm, illuminant_rgb=illuminant_rgb)
    if spec_params is None:
        specular_map = np.zeros((bh, bw), dtype=np.float64)

    return IntrinsicDecomposition(
        albedo_rgb=albedo_rgb,
        illumination_map=illum,
        specular_map=specular_map,
        shadow_mask=np.zeros((bh, bw), dtype=bool),
        specular_ellipse_params=spec_params,
        diffuse_rgb=diffuse_rgb,
        shadow_strength=np.zeros((bh, bw), dtype=np.float64),
        aa_bleed_mask=bleed,
        body_chromaticity=c_b,
        illuminant_rgb=illuminant_rgb,
        route_used="route_a",
        diagnostics={
            "is_chromatic": is_chromatic,
            "chroma_p75": chroma_p75,
            "sin_theta": sin_theta,
            "has_specular": spec_params is not None,
        },
    )


# ---------------------------------------------------------------------------
# Route B: Retinex / Screened-Poisson Illumination vs Albedo + Shadow Stripping
# ---------------------------------------------------------------------------


def _detect_shadow_contamination(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    specular_mask: np.ndarray,
    aa_bleed: np.ndarray,
    lab_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect localized cast-shadow contamination while NEVER mistaking smooth 3D sphere shading for a cast shadow."""
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    bh, bw = m.shape
    if int(np.count_nonzero(pm)) < 24:
        return np.zeros((bh, bw), dtype=bool), np.zeros((bh, bw), dtype=np.float64), {"shadow_ratio": 0.0}

    lab = rgb_to_oklab(orig_patch) if lab_pre is None else lab_pre
    L = lab[..., 0]
    ab = lab[..., 1:3]
    C = np.hypot(ab[..., 0], ab[..., 1])

    base_sel = pm & (~specular_mask) & (~aa_bleed)
    if int(np.count_nonzero(base_sel)) < 16:
        base_sel = pm

    ys_g, xs_g = np.mgrid[0:bh, 0:bw].astype(np.float64)
    ys_p, xs_p = np.nonzero(base_sel)
    cx_m = float(np.mean(xs_p))
    cy_m = float(np.mean(ys_p))
    sc = max(float(max(bw, bh)) * 0.5, 1.0)
    xn_g = (xs_g - cx_m) / sc
    yn_g = (ys_g - cy_m) / sc

    # Fit asymmetric upper-envelope plane (ignores localized shadow blotches)
    coef_u, _ = _fit_irls_plane(xn_g[base_sel], yn_g[base_sel], L[base_sel], asymmetric_upper=True, n_iter=6)
    L_trend = np.clip(coef_u[0] * xn_g + coef_u[1] * yn_g + coef_u[2], 0.0, 1.0)
    deficit = np.maximum(0.0, L_trend - L)

    # Fit symmetric 2D quadratic + smooth radial dome test to reject smooth 3D spherical self-shading!
    _, pred_q = _fit_irls_quad(xn_g[base_sel], yn_g[base_sel], L[base_sel], n_iter=4)
    var_L = float(np.var(L[base_sel])) + 1e-6
    quad_r2 = 1.0 - float(np.mean((L[base_sel] - pred_q) ** 2)) / var_L

    # Check if region is a smooth convex 3D spherical/ellipsoidal dome (distance from brightest diffuse peak
    # explains L smoothly monotonically!). Evaluate below p92 so any unmasked specular core doesn't skew R^2.
    r2_radial = 0.0
    rad_sel = base_sel & (L <= float(np.percentile(L[base_sel], 92.0)))
    if int(np.count_nonzero(rad_sel)) < 20:
        rad_sel = base_sel
    if int(np.count_nonzero(rad_sel)) >= 20:
        top_b = rad_sel & (L >= float(np.percentile(L[rad_sel], 88.0)))
        if np.any(top_b):
            by_b, bx_b = np.nonzero(top_b)
            fx_b, fy_b = float(np.mean(bx_b)), float(np.mean(by_b))
            d_b = np.hypot(xs_g[rad_sel] - fx_b, ys_g[rad_sel] - fy_b)
            d_n = d_b / max(float(np.max(d_b)), 1.0)
            A_r = np.column_stack([d_n * d_n, d_n, np.ones_like(d_n)])
            c_r, _, _, _ = np.linalg.lstsq(A_r, L[rad_sel], rcond=None)
            pred_r = A_r @ c_r
            var_r = float(np.var(L[rad_sel])) + 1e-6
            r2_radial = 1.0 - float(np.mean((L[rad_sel] - pred_r) ** 2)) / var_r
            if c_r[0] * 2.0 + c_r[1] > 0.05:
                r2_radial *= 0.5

    # If a smooth radial dome ALREADY explains >= 86% of diffuse shading (or >= 80% on compact
    # circular/elliptical 3D objects like spheres), the dark limb is natural 3D self-shading,
    # NOT cast-shadow contamination!
    cnts_m, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim_m = float(sum(cv2.arcLength(c, True) for c in cnts_m)) if cnts_m else 1.0
    circ_m = float(4.0 * math.pi * float(np.count_nonzero(m)) / max(perim_m * perim_m, 1.0))
    rad_thresh = 0.80 if circ_m >= 0.78 else 0.86
    if r2_radial >= rad_thresh or (circ_m >= 0.80 and quad_r2 >= 0.85):
        return (
            np.zeros((bh, bw), dtype=bool),
            np.zeros((bh, bw), dtype=np.float64),
            {"shadow_ratio": 0.0, "quad_r2": quad_r2, "r2_radial": r2_radial, "circ": circ_m, "rejected_3d_self_shading": True},
        )

    unshad = base_sel & (deficit < 0.035)
    if int(np.count_nonzero(unshad)) < 8:
        unshad = base_sel
    ab_med = np.median(ab[unshad], axis=0)
    C_med = float(np.hypot(ab_med[0], ab_med[1]))

    ab_dist = np.linalg.norm(ab - ab_med[None, None, :], axis=-1)
    if C_med > 0.035:
        dot_ab = ab[..., 0] * ab_med[0] + ab[..., 1] * ab_med[1]
        cos_h = dot_ab / np.maximum(C * C_med, 1e-6)
        hue_ok = (C < 0.038) | (cos_h > 0.55) | (ab_dist < 0.055)
    else:
        hue_ok = ab_dist < 0.055

    cand_sh = m & (~specular_mask) & (~aa_bleed) & (deficit > 0.055) & hue_ok
    cand_cnt = int(np.count_nonzero(cand_sh))
    tot_cnt = max(int(np.count_nonzero(m)), 1)
    ratio = cand_cnt / float(tot_cnt)

    is_valid_shadow = False
    if cand_cnt >= 14 and 0.015 <= ratio <= 0.42:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(cand_sh.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        n_cc, cc_l, cc_st, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)
        kept = np.zeros_like(cleaned, dtype=bool)
        for lbl in range(1, n_cc):
            if int(cc_st[lbl, cv2.CC_STAT_AREA]) >= 14:
                kept |= cc_l == lbl
        if int(np.count_nonzero(kept)) >= 14:
            quad_deficit = np.zeros((bh, bw), dtype=np.float64)
            quad_deficit[base_sel] = np.maximum(0.0, pred_q - L[base_sel])
            mean_quad_def = float(np.mean(quad_deficit[kept & base_sel])) if np.any(kept & base_sel) else 0.0
            mean_lin_def = float(np.mean(deficit[kept]))
            if mean_quad_def >= 0.030 or (quad_r2 < 0.88 and mean_lin_def >= 0.072):
                cand_sh = kept
                is_valid_shadow = True

    if not is_valid_shadow:
        return (
            np.zeros((bh, bw), dtype=bool),
            np.zeros((bh, bw), dtype=np.float64),
            {"shadow_ratio": 0.0, "quad_r2": quad_r2, "r2_radial": r2_radial},
        )

    Y_obs = np.maximum(rgb_luma(orig_patch) / 255.0, 1e-4)
    Y_trend = np.maximum(L_trend ** 3, 1e-4)
    strength = np.where(cand_sh, np.clip(1.0 - Y_obs / Y_trend, 0.0, 0.85), 0.0)
    return cand_sh, strength, {
        "shadow_ratio": float(np.count_nonzero(cand_sh)) / float(tot_cnt),
        "mean_deficit_L": float(np.mean(deficit[cand_sh])),
        "quad_r2": quad_r2,
        "r2_radial": r2_radial,
    }


def _decompose_route_b_retinex(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    external_specular_map: np.ndarray | None = None,
    aa_bleed: np.ndarray | None = None,
    lab_pre: np.ndarray | None = None,
) -> IntrinsicDecomposition:
    """Route B: Retinex / Chromaticity-Guided Screened-Poisson Illumination vs Albedo."""
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    lab = rgb_to_oklab(orig_patch) if lab_pre is None else lab_pre
    bleed = _detect_aa_bleed(orig_patch, m, pm, lab_pre=lab) if aa_bleed is None else aa_bleed
    bh, bw = m.shape

    lin = srgb_to_linear(orig_patch)
    L = lab[..., 0]
    L_pure = L[pm]
    L_p50 = float(np.median(L_pure)) if L_pure.size else 0.5
    L_p98 = float(np.percentile(L_pure, 98.0)) if L_pure.size else 0.5

    if external_specular_map is not None:
        spec_map = np.where(m & (~bleed), np.clip(external_specular_map, 0.0, 1.0), 0.0)
    else:
        if (L_p98 - L_p50) < 0.10:
            spec_map = np.zeros((bh, bw), dtype=np.float64)
        else:
            ys_g, xs_g = np.mgrid[0:bh, 0:bw].astype(np.float64)
            ys_p, xs_p = np.nonzero(pm)
            cx_m = float(np.mean(xs_p)) if xs_p.size else bw * 0.5
            cy_m = float(np.mean(ys_p)) if ys_p.size else bh * 0.5
            sc = max(float(max(bw, bh)) * 0.5, 1.0)
            xn_g = (xs_g - cx_m) / sc
            yn_g = (ys_g - cy_m) / sc
            coef_q, _ = _fit_irls_quad(xn_g[pm], yn_g[pm], L[pm], asymmetric_lower_envelope=True)
            L_env = np.clip(
                coef_q[0] * xn_g * xn_g
                + coef_q[1] * xn_g * yn_g
                + coef_q[2] * yn_g * yn_g
                + coef_q[3] * xn_g
                + coef_q[4] * yn_g
                + coef_q[5],
                0.0,
                0.96,
            )
            L_exc = np.maximum(0.0, L - np.maximum(L_env, L_p50 + 0.05))
            spec_map = np.where(
                m & (~bleed) & (L_exc > 0.045),
                np.clip(L_exc / np.maximum(1.0 - L_env, 0.12), 0.0, 1.0),
                0.0,
            )

    spec_mask = m & (spec_map > 0.15)
    shadow_mask, shadow_strength, sh_diag = _detect_shadow_contamination(
        orig_patch, m, pm, spec_mask, bleed, lab_pre=lab
    )

    lin_nospec = lin.copy()
    if np.any(spec_mask):
        s_w = np.clip(spec_map, 0.0, 0.85)[..., None]
        lin_inv = np.clip((lin - 0.85 * s_w) / np.maximum(1.0 - 0.85 * s_w, 0.15), 0.0, 1.0)
        lin_nospec = np.where(spec_mask[..., None], lin_inv, lin)

    Y_lin = np.maximum(0.2126 * lin_nospec[..., 0] + 0.7152 * lin_nospec[..., 1] + 0.0722 * lin_nospec[..., 2], 1e-4)
    log_Y = np.log(Y_lin)
    chrom_ab = lab[..., 1:3]

    w_data = np.where(pm, 1.0, 0.35)
    w_data = np.where(bleed, 0.02, w_data)
    w_data = np.where(spec_mask, 0.02, w_data)
    w_data = np.where(shadow_mask, 0.02, w_data)

    # Adaptive smoothness lambda: modest on small objects so 3D sphere shading isn't flattened,
    # stronger on larger shadow-contaminated surfaces to bridge across shadow holes cleanly!
    diag = math.hypot(bw, bh)
    lam_illum = 18.0 if np.any(shadow_mask) else float(np.clip(diag * 0.14, 4.0, 14.0))
    ell_clean = _solve_screened_poisson_2d(
        log_Y, m, w_data, edge_guidance_chrom=chrom_ab, lam=lam_illum, sigma_c=0.045, max_solve_dim=64
    )

    clean_ref = pm & (~spec_mask) & (~shadow_mask) & (~bleed)
    if int(np.count_nonzero(clean_ref)) < 6:
        clean_ref = pm
    ell_med = float(np.median(ell_clean[clean_ref])) if np.any(clean_ref) else 0.0
    illum_clean = np.where(m, np.exp(np.clip(ell_clean - ell_med, -3.0, 2.5)), 1.0)

    # Multi-RHS Screened-Poisson for all 3 albedo channels with ONE sparse LU factorization!
    albedo_lin_raw = np.clip(lin_nospec / np.maximum(illum_clean[..., None], 0.06), 0.0, 1.0)
    alb_chans = _solve_screened_poisson_multi(
        [albedo_lin_raw[..., 0], albedo_lin_raw[..., 1], albedo_lin_raw[..., 2]],
        m,
        w_data,
        edge_guidance_chrom=chrom_ab,
        lam=12.0,
        sigma_c=0.032,
        max_solve_dim=64,
    )
    albedo_lin = np.clip(np.stack(alb_chans, axis=-1), 0.0, 1.0)

    clean_diffuse_lin = np.clip(albedo_lin * illum_clean[..., None], 0.0, 1.0)
    replace_w = np.clip(
        np.maximum.reduce([
            bleed.astype(np.float64),
            shadow_mask.astype(np.float64) * 0.96,
            np.clip(spec_map * 1.5, 0.0, 1.0),
        ]),
        0.0,
        1.0,
    )
    diffuse_lin = (1.0 - replace_w[..., None]) * lin + replace_w[..., None] * clean_diffuse_lin
    diffuse_rgb = linear_to_srgb(diffuse_lin)
    albedo_rgb = linear_to_srgb(albedo_lin)

    if np.any(shadow_mask):
        Y_clean = np.maximum(rgb_luma(diffuse_rgb) / 255.0, 1e-4)
        Y_obs = np.maximum(rgb_luma(orig_patch) / 255.0, 1e-4)
        shadow_strength = np.where(shadow_mask, np.clip(1.0 - Y_obs / Y_clean, 0.0, 0.85), 0.0)

    spec_params = _fit_specular_ellipse_params(spec_map, orig_patch, m, pm)
    if spec_params is None:
        spec_map = np.zeros((bh, bw), dtype=np.float64)

    alb_med = np.median(albedo_lin[clean_ref], axis=0) if np.any(clean_ref) else _UNIT_WHITE_LIN
    alb_n = float(np.linalg.norm(alb_med))
    body_chrom = alb_med / alb_n if alb_n > 1e-5 else _UNIT_WHITE_LIN.copy()

    return IntrinsicDecomposition(
        albedo_rgb=albedo_rgb,
        illumination_map=illum_clean,
        specular_map=spec_map,
        shadow_mask=shadow_mask,
        specular_ellipse_params=spec_params,
        diffuse_rgb=diffuse_rgb,
        shadow_strength=shadow_strength,
        aa_bleed_mask=bleed,
        body_chromaticity=body_chrom,
        illuminant_rgb=(255, 255, 255),
        route_used="route_b",
        diagnostics={
            **sh_diag,
            "aa_bleed_px": int(np.count_nonzero(bleed)),
            "has_shadow": bool(np.any(shadow_mask)),
            "has_specular": spec_params is not None,
        },
    )


# ---------------------------------------------------------------------------
# Public Unified Intrinsic Decomposition API
# ---------------------------------------------------------------------------


def decompose_intrinsic(
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    *,
    route: str = "hybrid",
    light_dir: tuple[float, float] | None = None,
) -> IntrinsicDecomposition:
    """Decompose a shaded surface patch into I(x,y) = A(x,y) * L(x,y) + S(x,y)."""
    patch_f = np.asarray(orig_patch, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    bh, bw = m.shape

    if not np.any(m):
        zeros3 = np.zeros((bh, bw, 3), dtype=np.float64)
        zeros1 = np.zeros((bh, bw), dtype=np.float64)
        return IntrinsicDecomposition(
            albedo_rgb=zeros3,
            illumination_map=np.ones((bh, bw), dtype=np.float64),
            specular_map=zeros1,
            shadow_mask=np.zeros((bh, bw), dtype=bool),
            specular_ellipse_params=None,
            diffuse_rgb=zeros3,
            shadow_strength=zeros1,
            aa_bleed_mask=np.zeros((bh, bw), dtype=bool),
            body_chromaticity=_UNIT_WHITE_LIN.copy(),
            route_used=route,
        )

    lab = rgb_to_oklab(patch_f)
    bleed = _detect_aa_bleed(patch_f, m, pm, lab_pre=lab)

    if route == "route_a":
        return _decompose_route_a_dichromatic(patch_f, m, pm, aa_bleed=bleed, lab_pre=lab)
    if route == "route_b":
        return _decompose_route_b_retinex(patch_f, m, pm, external_specular_map=None, aa_bleed=bleed, lab_pre=lab)
    if route == "route_c":
        L = lab[..., 0]
        clean = pm & (~bleed)
        if int(np.count_nonzero(clean)) < 8:
            clean = pm
        ys_g, xs_g = np.mgrid[0:bh, 0:bw].astype(np.float64)
        ys_p, xs_p = np.nonzero(clean)
        cx_m, cy_m = float(np.mean(xs_p)), float(np.mean(ys_p))
        sc = max(float(max(bw, bh)) * 0.5, 1.0)
        xn_g, yn_g = (xs_g - cx_m) / sc, (ys_g - cy_m) / sc
        coef, _ = _fit_irls_plane(xn_g[clean], yn_g[clean], L[clean])
        L_smooth = np.clip(coef[0] * xn_g + coef[1] * yn_g + coef[2], 0.02, 0.99)
        L_med = max(float(np.median(L_smooth[clean])), 0.05)
        illum = np.where(m, (L_smooth / L_med) ** 2.2, 1.0)
        _, (ny, nx) = ndimage.distance_transform_edt(~clean, return_indices=True)
        diffuse_rgb = np.where(bleed[..., None], patch_f[ny, nx], patch_f)
        albedo_lin = np.clip(srgb_to_linear(diffuse_rgb) / np.maximum(illum[..., None], 0.08), 0.0, 1.0)
        return IntrinsicDecomposition(
            albedo_rgb=linear_to_srgb(albedo_lin),
            illumination_map=illum,
            specular_map=np.zeros((bh, bw), dtype=np.float64),
            shadow_mask=np.zeros((bh, bw), dtype=bool),
            specular_ellipse_params=None,
            diffuse_rgb=diffuse_rgb,
            shadow_strength=np.zeros((bh, bw), dtype=np.float64),
            aa_bleed_mask=bleed,
            body_chromaticity=_UNIT_WHITE_LIN.copy(),
            route_used="route_c",
            diagnostics={"aa_bleed_px": int(np.count_nonzero(bleed)), "light_dir": light_dir},
        )

    # Default "hybrid": Route A dichromatic specular + Route B Retinex illumination/shadow + Route C AA-bleed guard
    dec_a = _decompose_route_a_dichromatic(patch_f, m, pm, aa_bleed=bleed, lab_pre=lab)
    dec_b = _decompose_route_b_retinex(
        patch_f, m, pm, external_specular_map=dec_a.specular_map, aa_bleed=bleed, lab_pre=lab
    )

    spec_w = np.clip(dec_a.specular_map * 1.4, 0.0, 1.0)
    sh_w = np.where(dec_b.shadow_mask, 1.0, 0.0)
    diff_a = dec_a.diffuse_rgb if dec_a.diffuse_rgb is not None else patch_f
    diff_b = dec_b.diffuse_rgb if dec_b.diffuse_rgb is not None else patch_f
    diffuse_rgb = np.where(
        sh_w[..., None] > 0.5,
        diff_b,
        (1.0 - spec_w[..., None]) * diff_b + spec_w[..., None] * diff_a,
    )
    diffuse_rgb = np.where(bleed[..., None], diff_b, diffuse_rgb)

    spec_params = dec_a.specular_ellipse_params
    light_align = None
    if spec_params is not None and light_dir is not None:
        ys_p, xs_p = np.nonzero(pm)
        cx_o = float(np.mean(xs_p)) + 0.5
        cy_o = float(np.mean(ys_p)) + 0.5
        vx = float(spec_params["cx_local"]) - cx_o
        vy = float(spec_params["cy_local"]) - cy_o
        vn = math.hypot(vx, vy)
        if vn > 1.0:
            light_align = float((vx * light_dir[0] + vy * light_dir[1]) / vn)

    return IntrinsicDecomposition(
        albedo_rgb=dec_b.albedo_rgb,
        illumination_map=dec_b.illumination_map,
        specular_map=dec_a.specular_map,
        shadow_mask=dec_b.shadow_mask,
        specular_ellipse_params=spec_params,
        diffuse_rgb=diffuse_rgb,
        shadow_strength=dec_b.shadow_strength,
        aa_bleed_mask=bleed,
        body_chromaticity=dec_a.body_chromaticity,
        illuminant_rgb=dec_a.illuminant_rgb,
        route_used="hybrid",
        diagnostics={
            **dec_a.diagnostics,
            **dec_b.diagnostics,
            "light_dir_alignment": light_align,
        },
    )


# ---------------------------------------------------------------------------
# Fast Base Gradient & Multi-Layer Overlay Fitters (Pure SVG 1.1)
# ---------------------------------------------------------------------------


def _eval_linear_fast(
    theta: float,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    t_pure_mask: np.ndarray,
    n_stops: int,
) -> float:
    """Ultra-fast linear gradient geometry error evaluator (uniform knots, no OKLab overhead)."""
    ux, uy = math.cos(theta), math.sin(theta)
    proj = xs * ux + ys * uy
    pc = proj[t_pure_mask] if np.any(t_pure_mask) else proj
    p0, p1 = float(np.percentile(pc, 1.0)), float(np.percentile(pc, 99.0))
    t_all = np.clip((proj - p0) / max(p1 - p0, 1.0), 0.0, 1.0)
    offs = np.linspace(0.0, 1.0, n_stops)
    stops = fit_stops_lsq(t_all, rgb, offs, weights=weights, ridge=8e-3, smooth_reg=2e-2, suppress_dips=False)
    pred, _ = eval_stops_srgb(t_all, stops)
    return float(np.average(np.abs(pred - rgb).mean(axis=-1), weights=weights))


def _build_linear_final(
    theta: float,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    n_stops: int,
    sanitize: bool,
    t_pure_mask: np.ndarray,
    rgb_pure_raw: np.ndarray,
) -> tuple[LinearGradientSpec, float]:
    """Final full-quality OKLab-adaptive + sanitized linearGradient fit at winning angle."""
    ux, uy = math.cos(theta), math.sin(theta)
    proj = xs * ux + ys * uy
    pc = proj[t_pure_mask] if np.any(t_pure_mask) else proj
    p0, p1 = float(np.percentile(pc, 1.0)), float(np.percentile(pc, 99.0))
    t_all = np.clip((proj - p0) / max(p1 - p0, 1.0), 0.0, 1.0)

    # Subsample for adaptive_knot_offsets when large
    t_k = t_all[t_pure_mask] if np.any(t_pure_mask) else t_all
    r_k = rgb[t_pure_mask] if np.any(t_pure_mask) else rgb
    if t_k.size > 3000:
        st = t_k.size // 3000
        t_k, r_k = t_k[::st], r_k[::st]
    offsets = adaptive_knot_offsets(t_k, r_k, n_stops=n_stops)
    stops = fit_stops_lsq(t_all, rgb, offsets, weights=weights, ridge=8e-3, smooth_reg=2.2e-2, suppress_dips=True)
    if sanitize and np.any(t_pure_mask):
        stops = sanitize_gradient_stops_oklab(stops, t_all[t_pure_mask], rgb_pure_raw, weights_pure=weights[t_pure_mask])
    stops = simplify_stops(stops, max_de_err=0.55, min_stops=2)

    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    p_mid = cx * ux + cy * uy
    x1, y1 = cx + (p0 - p_mid) * ux, cy + (p0 - p_mid) * uy
    x2, y2 = cx + (p1 - p_mid) * ux, cy + (p1 - p_mid) * uy
    pred, _ = eval_stops_srgb(t_all, stops)
    err = float(np.average(np.abs(pred - rgb).mean(axis=-1), weights=weights))
    return LinearGradientSpec(id="t07_lg", x1=x1, y1=y1, x2=x2, y2=y2, stops=stops), err


def _radial_t_param(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    fx_rel: float,
    fy_rel: float,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    """Compute exact SVG 1.1 non-centered elliptical radial gradient parameter t in [0, 1]."""
    rx_s = max(float(rx), 2.0)
    ry_s = max(float(ry), 2.0)
    sy = float(np.clip(ry_s / rx_s, 0.18, 5.5))
    f_dist = math.hypot(fx_rel, fy_rel)
    if f_dist > 0.78:
        fx_rel *= 0.78 / f_dist
        fy_rel *= 0.78 / f_dist
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    dx = xs - cx
    dy = ys - cy
    xg = dx * ca + dy * sa
    yg = (-dx * sa + dy * ca) / sy
    fx = fx_rel * rx_s
    fy = fy_rel * rx_s
    vx, vy = -fx, -fy
    dx_f = xg - fx
    dy_f = yg - fy
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        t = np.hypot(dx_f, dy_f) / rx_s
    else:
        a_coef = max(rx_s * rx_s - (vx * vx + vy * vy), 1e-6)
        b_coef = dx_f * vx + dy_f * vy
        c_coef = dx_f * dx_f + dy_f * dy_f
        t = (-b_coef + np.sqrt(np.maximum(0.0, b_coef * b_coef + a_coef * c_coef))) / a_coef
    return np.clip(t, 0.0, 1.0), rx_s, sy, fx, fy


def _eval_radial_fast(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    fx_rel: float,
    fy_rel: float,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    n_stops: int,
) -> float:
    t_all, _, _, _, _ = _radial_t_param(cx, cy, rx, ry, angle_deg, fx_rel, fy_rel, xs, ys)
    offs = np.linspace(0.0, 1.0, n_stops)
    stops = fit_stops_lsq(t_all, rgb, offs, weights=weights, ridge=1e-2, smooth_reg=2e-2, suppress_dips=False)
    pred, _ = eval_stops_srgb(t_all, stops)
    return float(np.average(np.abs(pred - rgb).mean(axis=-1), weights=weights))


def _build_radial_final(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    fx_rel: float,
    fy_rel: float,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    n_stops: int,
    sanitize: bool,
    t_pure_mask: np.ndarray,
    rgb_pure_raw: np.ndarray,
) -> tuple[RadialGradientSpec, float]:
    t_all, rx_s, sy, fx, fy = _radial_t_param(cx, cy, rx, ry, angle_deg, fx_rel, fy_rel, xs, ys)
    t_k = t_all[t_pure_mask] if np.any(t_pure_mask) else t_all
    r_k = rgb[t_pure_mask] if np.any(t_pure_mask) else rgb
    if t_k.size > 3000:
        st = t_k.size // 3000
        t_k, r_k = t_k[::st], r_k[::st]
    offsets = adaptive_knot_offsets(t_k, r_k, n_stops=n_stops)
    stops = fit_stops_lsq(t_all, rgb, offsets, weights=weights, ridge=1e-2, smooth_reg=2.5e-2, suppress_dips=True)
    if sanitize and np.any(t_pure_mask):
        stops = sanitize_gradient_stops_oklab(stops, t_all[t_pure_mask], rgb_pure_raw, weights_pure=weights[t_pure_mask])
    stops = simplify_stops(stops, max_de_err=0.55, min_stops=2)
    pred, _ = eval_stops_srgb(t_all, stops)
    err = float(np.average(np.abs(pred - rgb).mean(axis=-1), weights=weights))

    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    if abs(sy - 1.0) < 0.03:
        fx_w = cx + fx * ca - fy * sa
        fy_w = cy + fx * sa + fy * ca
        spec = RadialGradientSpec(id="t07_rg", cx=cx, cy=cy, r=rx_s, fx=fx_w, fy=fy_w, stops=stops).clamped_focal(0.80)
    else:
        gt = _build_ellipse_transform(cx, cy, angle_deg, sy)
        spec = RadialGradientSpec(
            id="t07_rg", cx=0.0, cy=0.0, r=rx_s, fx=fx, fy=fy, stops=stops, gradient_transform=gt
        ).clamped_focal(0.80)
    return spec, err


def _fit_clean_base_gradient(
    diffuse_rgb: np.ndarray,
    orig_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    decomp: IntrinsicDecomposition,
    bbox: tuple[int, int, int, int],
    n_stops: int = 6,
    sanitize: bool = True,
    light_dir: tuple[float, float] | None = None,
) -> tuple[SvgPaint, float]:
    """Fast, accurate base paint fitter (Solid vs Linear vs Non-Centered Elliptical Radial)."""
    x0, y0, x1, y1 = bbox
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    bleed = decomp.aa_bleed_mask if decomp.aa_bleed_mask is not None else np.zeros_like(m, dtype=bool)
    spec_m = decomp.specular_map > 0.15
    shad_m = decomp.shadow_mask

    clean_pure = pm & (~bleed) & (~spec_m) & (~shad_m)
    if int(np.count_nonzero(clean_pure)) < 8:
        clean_pure = pm & (~bleed)
    if int(np.count_nonzero(clean_pure)) < 6:
        clean_pure = pm

    ys_m, xs_m = np.nonzero(m)
    xs_w = xs_m.astype(np.float64) + x0 + 0.5
    ys_w = ys_m.astype(np.float64) + y0 + 0.5
    rgb_target = diffuse_rgb[ys_m, xs_m].astype(np.float64)
    w_grid = np.where(clean_pure, 1.0, np.where(pm, 0.35, np.where(bleed, 0.02, 0.25)))
    weights = w_grid[ys_m, xs_m]
    t_pure_flag = clean_pure[ys_m, xs_m]
    rgb_pure_raw = rgb_target[t_pure_flag] if np.any(t_pure_flag) else rgb_target

    # Solid paint baseline & flat-region fast exit
    med_rgb = np.median(rgb_pure_raw, axis=0)
    solid = SolidPaint(
        color=(
            int(min(255, max(0, round(float(med_rgb[0]))))),
            int(min(255, max(0, round(float(med_rgb[1]))))),
            int(min(255, max(0, round(float(med_rgb[2]))))),
        )
    )
    solid_err = float(np.average(np.abs(rgb_target - np.array(solid.color, dtype=np.float64)).mean(axis=-1), weights=weights))
    if solid_err < 1.35:
        return solid, solid_err

    # Subsample strictly for fast geometry search (max 1400 pts -> ~10-20ms total!)
    step = max(1, xs_w.size // 1400)
    xs_s, ys_s = xs_w[::step], ys_w[::step]
    rgb_s, w_s, tp_s = rgb_target[::step], weights[::step], t_pure_flag[::step]

    # --- Candidate 1: Fast Linear Angle Search ---
    cx_w, cy_w = float(np.mean(xs_w)), float(np.mean(ys_w))
    sc = max(float(max(x1 - x0, y1 - y0)) * 0.5, 1.0)
    L_s = rgb_luma(rgb_s) / 255.0
    sel_s = tp_s if int(np.count_nonzero(tp_s)) >= 8 else np.ones_like(tp_s, dtype=bool)
    coef_l, _ = _fit_irls_plane((xs_s[sel_s] - cx_w) / sc, (ys_s[sel_s] - cy_w) / sc, L_s[sel_s])
    if math.hypot(coef_l[0], coef_l[1]) > 1e-4:
        theta0 = math.atan2(coef_l[1], coef_l[0])
    elif light_dir is not None:
        theta0 = math.atan2(light_dir[1], light_dir[0])
    else:
        theta0 = math.atan2(DEFAULT_LIGHT_DIR[1], DEFAULT_LIGHT_DIR[0])

    best_th = theta0
    best_th_err = _eval_linear_fast(theta0, xs_s, ys_s, rgb_s, w_s, tp_s, min(n_stops, 5))
    for d_deg in (-40, -24, -12, 12, 24, 40, 90):
        th_c = theta0 + math.radians(d_deg)
        e_c = _eval_linear_fast(th_c, xs_s, ys_s, rgb_s, w_s, tp_s, min(n_stops, 5))
        if e_c < best_th_err:
            best_th, best_th_err = th_c, e_c
    for d_deg in (-6, -3, 3, 6):
        th_c = best_th + math.radians(d_deg)
        e_c = _eval_linear_fast(th_c, xs_s, ys_s, rgb_s, w_s, tp_s, min(n_stops, 5))
        if e_c < best_th_err:
            best_th, best_th_err = th_c, e_c

    best_lg, best_lg_err = _build_linear_final(
        best_th, xs_w, ys_w, rgb_target, weights, n_stops, sanitize, t_pure_flag, rgb_pure_raw
    )

    # --- Candidate 2: Fast Non-Centered Elliptical Radial Search ---
    dx0, dy0 = xs_w - cx_w, ys_w - cy_w
    cov = np.array(
        [[float(np.mean(dx0 * dx0)) + 0.5, float(np.mean(dx0 * dy0))], [float(np.mean(dx0 * dy0)), float(np.mean(dy0 * dy0)) + 0.5]]
    )
    ev, evec = np.linalg.eigh(cov)
    ord_i = np.argsort(ev)[::-1]
    rx0 = max(2.1 * math.sqrt(max(float(ev[ord_i[0]]), 0.5)), 2.5)
    ry0 = max(2.1 * math.sqrt(max(float(ev[ord_i[1]]), 0.5)), 2.5)
    ang0 = math.degrees(math.atan2(float(evec[1, ord_i[0]]), float(evec[0, ord_i[0]])))

    # Initial focal point toward brightest clean diffuse pixels
    bright_s = sel_s & (L_s >= float(np.percentile(L_s[sel_s], 85.0)))
    bx_d = float(np.mean(xs_s[bright_s])) if np.any(bright_s) else cx_w
    by_d = float(np.mean(ys_s[bright_s])) if np.any(bright_s) else cy_w
    ar = math.radians(ang0)
    ca, sa = math.cos(ar), math.sin(ar)
    fx0 = ((bx_d - cx_w) * ca + (by_d - cy_w) * sa) / max(rx0, 1.0)
    fy0 = (-(bx_d - cx_w) * sa + (by_d - cy_w) * ca) / max(ry0, 1.0)
    fn = math.hypot(fx0, fy0)
    if fn > 0.65:
        fx0 *= 0.65 / fn
        fy0 *= 0.65 / fn

    best_rp = (cx_w, cy_w, rx0, ry0, fx0, fy0)
    best_r_err_s = _eval_radial_fast(cx_w, cy_w, rx0, ry0, ang0, fx0, fy0, xs_s, ys_s, rgb_s, w_s, min(n_stops, 5))
    for r_mul in (0.95, 1.12, 1.35):
        for f_mul in (0.0, 0.55, 1.0, 1.35):
            e_r = _eval_radial_fast(
                cx_w, cy_w, rx0 * r_mul, ry0 * r_mul, ang0, fx0 * f_mul, fy0 * f_mul, xs_s, ys_s, rgb_s, w_s, min(n_stops, 5)
            )
            if e_r < best_r_err_s:
                best_r_err_s = e_r
                best_rp = (cx_w, cy_w, rx0 * r_mul, ry0 * r_mul, fx0 * f_mul, fy0 * f_mul)

    # Joint fast Nelder-Mead polish over (cx_shift, cy_shift, r_scale, fx, fy) on subsampled points!
    if best_r_err_s < best_th_err + 2.5:
        c0x, c0y, r0x, r0y, f0x, f0y = best_rp

        def _obj_r(z: np.ndarray) -> float:
            cx_t = c0x + float(np.clip(z[0], -0.28, 0.28)) * r0x
            cy_t = c0y + float(np.clip(z[1], -0.28, 0.28)) * r0y
            rm = float(np.clip(z[2], 0.65, 1.85))
            fx_t = float(np.clip(z[3], -0.76, 0.76))
            fy_t = float(np.clip(z[4], -0.76, 0.76))
            return _eval_radial_fast(cx_t, cy_t, r0x * rm, r0y * rm, ang0, fx_t, fy_t, xs_s, ys_s, rgb_s, w_s, min(n_stops, 5))

        res = optimize.minimize(
            _obj_r,
            np.array([0.0, 0.0, 1.0, f0x, f0y], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 45, "xatol": 0.025, "fatol": 0.05},
        )
        cx_f = c0x + float(np.clip(res.x[0], -0.28, 0.28)) * r0x
        cy_f = c0y + float(np.clip(res.x[1], -0.28, 0.28)) * r0y
        rm_f = float(np.clip(res.x[2], 0.65, 1.85))
        fx_f = float(np.clip(res.x[3], -0.76, 0.76))
        fy_f = float(np.clip(res.x[4], -0.76, 0.76))
        best_rp = (cx_f, cy_f, r0x * rm_f, r0y * rm_f, fx_f, fy_f)

    best_rg, best_rg_err = _build_radial_final(
        best_rp[0], best_rp[1], best_rp[2], best_rp[3], ang0, best_rp[4], best_rp[5],
        xs_w, ys_w, rgb_target, weights, n_stops, sanitize, t_pure_flag, rgb_pure_raw,
    )

    if solid_err <= min(best_lg_err, best_rg_err) + 0.35:
        return solid, solid_err
    if best_rg_err + 0.20 < best_lg_err:
        return best_rg, best_rg_err
    return best_lg, best_lg_err


def _fit_specular_overlay(
    orig_patch: np.ndarray,
    base_rgb: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    decomp: IntrinsicDecomposition,
    bbox: tuple[int, int, int, int],
    region_id: str,
) -> tuple[SvgPrimitive | None, dict[str, Any]]:
    """Optimize ONE smooth clipped specular overlay via exact Porter-Duff alpha inversion."""
    params = decomp.specular_ellipse_params
    if params is None:
        return None, {"accepted": False, "reason": "no_specular_lobe"}

    x0, y0, x1, y1 = bbox
    bh, bw = mask.shape
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    bleed = decomp.aa_bleed_mask if decomp.aa_bleed_mask is not None else np.zeros_like(m, dtype=bool)
    eval_mask = pm & (~bleed)
    if int(np.count_nonzero(eval_mask)) < 8:
        eval_mask = pm

    spec_rgb = np.array(params["peak_rgb"], dtype=np.float64)
    orig_f = np.asarray(orig_patch, dtype=np.float64)
    base_f = np.asarray(base_rgb, dtype=np.float64)

    denom = np.sum((spec_rgb[None, None, :] - base_f) ** 2, axis=-1) + 12.0
    num = np.sum((orig_f - base_f) * (spec_rgb[None, None, :] - base_f), axis=-1)
    alpha_target = np.where(m & (~bleed), np.clip(num / denom, 0.0, 0.98), 0.0)

    spec_zone = eval_mask & ((decomp.specular_map > 0.12) | (alpha_target > 0.16))
    if int(np.count_nonzero(spec_zone)) < 3:
        return None, {"accepted": False, "reason": "tiny_spec_zone"}

    base_mae_all = float(np.abs(base_f[eval_mask] - orig_f[eval_mask]).mean())
    base_mae_spec = float(np.abs(base_f[spec_zone] - orig_f[spec_zone]).mean())
    if base_mae_spec < 2.2:
        return None, {"accepted": False, "reason": "base_already_accurate", "base_mae_spec": base_mae_spec}

    cx0 = x0 + float(params["cx_local"])
    cy0 = y0 + float(params["cy_local"])
    rx0 = float(params["rx"])
    ry0 = float(params["ry"])
    ang0 = float(params["angle_deg"])
    stop_offs = (0.0, 0.25, 0.52, 0.78, 1.0)
    peak_rgb_t: RGB = tuple(int(c) for c in params["peak_rgb"])  # type: ignore[assignment]

    xs_g, ys_g = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    xs_e = xs_g[eval_mask]
    ys_e = ys_g[eval_mask]
    orig_e = orig_f[eval_mask]
    base_e = base_f[eval_mask]
    px_w = np.where(spec_zone[eval_mask], 3.0, 1.0)

    # Subsample during Nelder-Mead if eval_mask is very large (> 2500 px)
    step = max(1, xs_e.size // 2500)
    xs_s, ys_s = xs_e[::step], ys_e[::step]
    orig_s, base_s, pw_s = orig_e[::step], base_e[::step], px_w[::step]
    diff_sb_s = spec_rgb[None, :] - base_s
    diff_ob_s = orig_s - base_s
    sb_sq_s = np.sum(diff_sb_s * diff_sb_s, axis=-1)
    ob_dot_s = np.sum(diff_ob_s * diff_sb_s, axis=-1)

    offs_arr = np.array(stop_offs, dtype=np.float64)
    k = len(stop_offs) - 1

    def _fit_radial_stops(
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        ang_deg: float,
        use_full: bool = False,
    ) -> tuple[RadialGradientSpec, float]:
        rx_s = max(float(rx), 1.8)
        ry_s = max(float(ry), 1.5)
        sy = float(np.clip(ry_s / rx_s, 0.14, 7.0))
        ar = math.radians(ang_deg)
        ca, sa = math.cos(ar), math.sin(ar)

        x_cur = xs_e if use_full else xs_s
        y_cur = ys_e if use_full else ys_s
        o_cur = orig_e if use_full else orig_s
        b_cur = base_e if use_full else base_s
        w_cur = px_w if use_full else pw_s

        dx = x_cur - cx
        dy = y_cur - cy
        u = (dx * ca + dy * sa) / rx_s
        v = (-dx * sa + dy * ca) / (rx_s * sy)
        t = np.clip(np.hypot(u, v), 0.0, 1.0)

        idx = np.clip(np.searchsorted(offs_arr, t, side="right") - 1, 0, k - 1)
        span = np.maximum(offs_arr[idx + 1] - offs_arr[idx], 1e-6)
        frac = np.clip((t - offs_arr[idx]) / span, 0.0, 1.0)
        B = np.zeros((t.size, k), dtype=np.float64)
        rows = np.arange(t.size)
        B[rows, idx] += 1.0 - frac
        nxt = idx + 1
        in_k = nxt < k
        B[rows[in_k], nxt[in_k]] += frac[in_k]

        if use_full:
            diff_sb = spec_rgb[None, :] - b_cur
            diff_ob = o_cur - b_cur
            sb_sq = np.sum(diff_sb * diff_sb, axis=-1)
            ob_dot = np.sum(diff_ob * diff_sb, axis=-1)
        else:
            sb_sq, ob_dot = sb_sq_s, ob_dot_s

        A_m = (B.T * (w_cur * sb_sq)[None, :]) @ B + 120.0 * np.eye(k)
        rhs = B.T @ (w_cur * ob_dot)
        try:
            a_sol = np.linalg.solve(A_m, rhs)
        except np.linalg.LinAlgError:
            a_sol = np.array([0.75, 0.45, 0.18, 0.05], dtype=np.float64)
        a_sol = np.clip(a_sol, 0.0, 0.98)
        for i_k in range(1, k):
            a_sol[i_k] = min(a_sol[i_k], a_sol[i_k - 1])
        a_full = np.append(a_sol, 0.0)

        a_pred = B @ a_sol
        comp_rgb = b_cur * (1.0 - a_pred[:, None]) + spec_rgb[None, :] * a_pred[:, None]
        loss = float(np.average(np.abs(comp_rgb - o_cur).mean(axis=-1), weights=w_cur))

        if not use_full:
            return RadialGradientSpec(id="", cx=0, cy=0, r=1, fx=0, fy=0, stops=()), loss

        stops = tuple(
            GradientStop(offset=stop_offs[i_k], color=peak_rgb_t, opacity=round(float(a_full[i_k]), 4))
            for i_k in range(len(stop_offs))
        )
        gt = _build_ellipse_transform(cx, cy, ang_deg, sy)
        if abs(sy - 1.0) < 0.03:
            grad = RadialGradientSpec(id=f"t07_spec_{region_id}", cx=cx, cy=cy, r=rx_s, fx=cx, fy=cy, stops=stops)
        else:
            grad = RadialGradientSpec(
                id=f"t07_spec_{region_id}", cx=0.0, cy=0.0, r=rx_s, fx=0.0, fy=0.0, stops=stops, gradient_transform=gt
            )
        return grad, loss

    diag = math.hypot(bw, bh)
    res = optimize.minimize(
        lambda z: _fit_radial_stops(
            float(np.clip(z[0], x0 - 0.1 * bw, x1 + 0.1 * bw)),
            float(np.clip(z[1], y0 - 0.1 * bh, y1 + 0.1 * bh)),
            float(np.clip(z[2], 1.8, 0.95 * diag)),
            float(np.clip(z[3], 1.5, 0.95 * diag)),
            float(z[4]),
            use_full=False,
        )[1],
        np.array([cx0, cy0, rx0, ry0, ang0], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 60, "xatol": 0.25, "fatol": 0.04},
    )
    cx_f = float(np.clip(res.x[0], x0 - 0.1 * bw, x1 + 0.1 * bw))
    cy_f = float(np.clip(res.x[1], y0 - 0.1 * bh, y1 + 0.1 * bh))
    rx_f = float(np.clip(res.x[2], 1.8, 0.95 * diag))
    ry_f = float(np.clip(res.x[3], 1.5, 0.95 * diag))
    ang_f = float(res.x[4])
    best_grad, _ = _fit_radial_stops(cx_f, cy_f, rx_f, ry_f, ang_f, use_full=True)

    ov_rgb, ov_op = eval_paint_on_grid(best_grad, xs_g, ys_g)
    comp = base_f * (1.0 - ov_op[..., None]) + ov_rgb * ov_op[..., None]
    new_mae_all = float(np.abs(comp[eval_mask] - orig_f[eval_mask]).mean())
    new_mae_spec = float(np.abs(comp[spec_zone] - orig_f[spec_zone]).mean())
    best_paint: SvgPaint = best_grad
    peak_op_fit = float(best_grad.stops[0].opacity)
    spec_shape_used = "radial_ellipse"

    # For elongated glossy streaks/ribbons (capsules, pills, cylindrical vials), also compete a
    # symmetric transverse <linearGradient> ribbon (0 -> a1 -> a_peak -> a1 -> 0 across ribbon width)!
    if max(rx_f, ry_f) / max(min(rx_f, ry_f), 1e-3) >= 2.1:
        # Transverse normal vector perpendicular to streak major axis
        ang_major = ang_f if rx_f >= ry_f else (ang_f + 90.0)
        half_w0 = min(rx_f, ry_f)
        norm_ang = math.radians(ang_major + 90.0)
        nx0, ny0 = math.cos(norm_ang), math.sin(norm_ang)

        def _fit_ribbon_linear(cx_r: float, cy_r: float, hw: float, na: float, use_full: bool = False) -> tuple[LinearGradientSpec, float]:
            hw_c = max(float(hw), 1.8)
            nx, ny = math.cos(na), math.sin(na)
            x_cur = xs_e if use_full else xs_s
            y_cur = ys_e if use_full else ys_s
            o_cur = orig_e if use_full else orig_s
            b_cur = base_e if use_full else base_s
            w_cur = px_w if use_full else pw_s
            # Signed normalized distance across ribbon in [-1, 1] -> linear t in [0, 1], center at t=0.5
            s_dist = ((x_cur - cx_r) * nx + (y_cur - cy_r) * ny) / hw_c
            t_sym = np.clip(np.abs(s_dist), 0.0, 1.0)
            # Symmetric 3-knot half-profile (0=center, 0.48=shoulder, 1.0=edge=0) -> 5 symmetric stops!
            r_offs = np.array([0.0, 0.48, 1.0], dtype=np.float64)
            idx_r = np.clip(np.searchsorted(r_offs, t_sym, side="right") - 1, 0, 1)
            span_r = np.maximum(r_offs[idx_r + 1] - r_offs[idx_r], 1e-6)
            frac_r = np.clip((t_sym - r_offs[idx_r]) / span_r, 0.0, 1.0)
            B_r = np.zeros((t_sym.size, 2), dtype=np.float64)
            rr = np.arange(t_sym.size)
            B_r[rr, idx_r] += 1.0 - frac_r
            in2 = (idx_r + 1) < 2
            B_r[rr[in2], idx_r[in2] + 1] += frac_r[in2]

            if use_full:
                diff_sb = spec_rgb[None, :] - b_cur
                diff_ob = o_cur - b_cur
                sb_sq = np.sum(diff_sb * diff_sb, axis=-1)
                ob_dot = np.sum(diff_ob * diff_sb, axis=-1)
            else:
                sb_sq, ob_dot = sb_sq_s, ob_dot_s
            A_r = (B_r.T * (w_cur * sb_sq)[None, :]) @ B_r + 120.0 * np.eye(2)
            rhs_r = B_r.T @ (w_cur * ob_dot)
            try:
                a_r = np.linalg.solve(A_r, rhs_r)
            except np.linalg.LinAlgError:
                a_r = np.array([0.7, 0.25], dtype=np.float64)
            a_r = np.clip(a_r, 0.0, 0.98)
            a_r[1] = min(a_r[1], a_r[0])
            a_p = B_r @ a_r
            comp_r = b_cur * (1.0 - a_p[:, None]) + spec_rgb[None, :] * a_p[:, None]
            loss_r = float(np.average(np.abs(comp_r - o_cur).mean(axis=-1), weights=w_cur))
            if not use_full:
                return LinearGradientSpec(id="", x1=0, y1=0, x2=1, y2=0, stops=()), loss_r

            a0, a1 = round(float(a_r[0]), 4), round(float(a_r[1]), 4)
            lg_stops = (
                GradientStop(0.0, peak_rgb_t, 0.0),
                GradientStop(0.26, peak_rgb_t, a1),
                GradientStop(0.5, peak_rgb_t, a0),
                GradientStop(0.74, peak_rgb_t, a1),
                GradientStop(1.0, peak_rgb_t, 0.0),
            )
            lg = LinearGradientSpec(
                id=f"t07_spec_rib_{region_id}",
                x1=cx_r - hw_c * nx,
                y1=cy_r - hw_c * ny,
                x2=cx_r + hw_c * nx,
                y2=cy_r + hw_c * ny,
                stops=lg_stops,
            )
            return lg, loss_r

        res_rib = optimize.minimize(
            lambda z: _fit_ribbon_linear(
                float(np.clip(z[0], x0, x1)),
                float(np.clip(z[1], y0, y1)),
                float(np.clip(z[2], 1.8, 0.6 * diag)),
                float(z[3]),
                use_full=False,
            )[1],
            np.array([cx_f, cy_f, half_w0, norm_ang], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 40, "xatol": 0.25, "fatol": 0.04},
        )
        rib_grad, _ = _fit_ribbon_linear(
            float(np.clip(res_rib.x[0], x0, x1)),
            float(np.clip(res_rib.x[1], y0, y1)),
            float(np.clip(res_rib.x[2], 1.8, 0.6 * diag)),
            float(res_rib.x[3]),
            use_full=True,
        )
        rib_rgb, rib_op = eval_paint_on_grid(rib_grad, xs_g, ys_g)
        comp_rib = base_f * (1.0 - rib_op[..., None]) + rib_rgb * rib_op[..., None]
        rib_mae_all = float(np.abs(comp_rib[eval_mask] - orig_f[eval_mask]).mean())
        rib_mae_spec = float(np.abs(comp_rib[spec_zone] - orig_f[spec_zone]).mean())
        if rib_mae_all + 0.25 < new_mae_all and rib_mae_spec <= new_mae_spec + 1.0:
            best_paint = rib_grad
            new_mae_all = rib_mae_all
            new_mae_spec = rib_mae_spec
            peak_op_fit = float(rib_grad.stops[2].opacity)
            spec_shape_used = "linear_ribbon"

    accepted = (
        peak_op_fit >= 0.10
        and new_mae_all < base_mae_all - 0.12
        and new_mae_spec < base_mae_spec - 1.2
    )
    if not accepted:
        return None, {
            "accepted": False,
            "reason": "acceptance_gate",
            "base_mae_all": base_mae_all,
            "new_mae_all": new_mae_all,
            "base_mae_spec": base_mae_spec,
            "new_mae_spec": new_mae_spec,
        }

    prim = SvgPrimitive(
        tag="rect",
        attrs={"x": _fmt_num(x0, 2), "y": _fmt_num(y0, 2), "width": _fmt_num(bw, 2), "height": _fmt_num(bh, 2)},
        fill=best_paint,
        role="specular_overlay",
    )
    return prim, {
        "accepted": True,
        "shape": spec_shape_used,
        "base_mae_all": base_mae_all,
        "new_mae_all": new_mae_all,
        "base_mae_spec": base_mae_spec,
        "new_mae_spec": new_mae_spec,
        "cx": cx_f,
        "cy": cy_f,
        "rx": rx_f,
        "ry": ry_f,
        "angle_deg": ang_f,
        "peak_opacity": peak_op_fit,
    }


def _fit_shadow_overlay(
    orig_patch: np.ndarray,
    cur_rgb: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    decomp: IntrinsicDecomposition,
    bbox: tuple[int, int, int, int],
    region_id: str,
) -> tuple[SvgPrimitive | None, dict[str, Any]]:
    """Emit genuine localized cast shadow as a clean low-opacity neutral/tinted SVG gradient."""
    sh_mask = decomp.shadow_mask
    if sh_mask is None or int(np.count_nonzero(sh_mask)) < 16:
        return None, {"accepted": False, "reason": "no_shadow"}

    x0, y0, x1, y1 = bbox
    bh, bw = mask.shape
    m = np.asarray(mask, dtype=bool)
    pm = _ensure_pure_mask(m, pure_mask)
    bleed = decomp.aa_bleed_mask if decomp.aa_bleed_mask is not None else np.zeros_like(m, dtype=bool)
    eval_mask = pm & (~bleed)
    if int(np.count_nonzero(eval_mask)) < 16:
        eval_mask = pm
    sh_eval = eval_mask & sh_mask
    if int(np.count_nonzero(sh_eval)) < 12:
        return None, {"accepted": False, "reason": "shadow_too_small_in_interior"}

    orig_f = np.asarray(orig_patch, dtype=np.float64)
    cur_f = np.asarray(cur_rgb, dtype=np.float64)
    cur_mae_all = float(np.abs(cur_f[eval_mask] - orig_f[eval_mask]).mean())
    cur_mae_sh = float(np.abs(cur_f[sh_eval] - orig_f[sh_eval]).mean())
    if cur_mae_sh < 2.5:
        return None, {"accepted": False, "reason": "base_already_fits_shadow"}

    sh_str = decomp.shadow_strength if decomp.shadow_strength is not None else np.where(sh_mask, 0.3, 0.0)
    dark_core = sh_eval & (sh_str >= float(np.percentile(sh_str[sh_eval], 65.0)))
    obs_dark = np.median(orig_f[dark_core], axis=0) if np.any(dark_core) else np.median(orig_f[sh_eval], axis=0)
    sh_tint_f = np.clip(obs_dark * 0.45, 0.0, 120.0)
    sh_rgb_t: RGB = (
        int(round(float(sh_tint_f[0]))),
        int(round(float(sh_tint_f[1]))),
        int(round(float(sh_tint_f[2]))),
    )

    sy_i, sx_i = np.nonzero(sh_mask)
    wt = np.maximum(sh_str[sy_i, sx_i], 0.05) ** 1.4
    wsum = float(np.sum(wt))
    cx_s = x0 + float(np.sum(sx_i * wt) / wsum) + 0.5
    cy_s = y0 + float(np.sum(sy_i * wt) / wsum) + 0.5
    dx = (sx_i.astype(np.float64) + x0 + 0.5) - cx_s
    dy = (sy_i.astype(np.float64) + y0 + 0.5) - cy_s
    cov = np.array(
        [[float(np.sum(wt * dx * dx) / wsum) + 1.0, float(np.sum(wt * dx * dy) / wsum)], [float(np.sum(wt * dx * dy) / wsum), float(np.sum(wt * dy * dy) / wsum) + 1.0]]
    )
    ev, evec = np.linalg.eigh(cov)
    ord_i = np.argsort(ev)[::-1]
    rx_s = max(2.2 * math.sqrt(max(float(ev[ord_i[0]]), 1.0)), 3.0)
    ry_s = max(2.2 * math.sqrt(max(float(ev[ord_i[1]]), 1.0)), 2.5)
    ang_s = math.degrees(math.atan2(float(evec[1, ord_i[0]]), float(evec[0, ord_i[0]])))

    xs_g, ys_g = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    xs_e, ys_e = xs_g[eval_mask], ys_g[eval_mask]
    orig_e, cur_e = orig_f[eval_mask], cur_f[eval_mask]
    px_w = np.where(sh_mask[eval_mask], 2.5, 1.0)
    step = max(1, xs_e.size // 2500)
    xs_s, ys_s = xs_e[::step], ys_e[::step]
    orig_s, cur_s, pw_s = orig_e[::step], cur_e[::step], px_w[::step]
    diff_sc_s = sh_tint_f[None, :] - cur_s
    diff_oc_s = orig_s - cur_s
    sc_sq_s = np.sum(diff_sc_s * diff_sc_s, axis=-1)
    oc_dot_s = np.sum(diff_oc_s * diff_sc_s, axis=-1)

    stop_offs = (0.0, 0.32, 0.65, 1.0)
    offs_arr = np.array(stop_offs, dtype=np.float64)
    k = len(stop_offs) - 1

    def _fit_sh_radial(cx: float, cy: float, rx: float, ry: float, ang_deg: float, use_full: bool = False) -> tuple[RadialGradientSpec, float]:
        rx_c = max(float(rx), 2.5)
        ry_c = max(float(ry), 2.0)
        sy = float(np.clip(ry_c / rx_c, 0.14, 7.0))
        ar = math.radians(ang_deg)
        ca, sa = math.cos(ar), math.sin(ar)

        x_cur = xs_e if use_full else xs_s
        y_cur = ys_e if use_full else ys_s
        o_cur = orig_e if use_full else orig_s
        c_cur = cur_e if use_full else cur_s
        w_cur = px_w if use_full else pw_s

        u = ((x_cur - cx) * ca + (y_cur - cy) * sa) / rx_c
        v = (-(x_cur - cx) * sa + (y_cur - cy) * ca) / (rx_c * sy)
        t = np.clip(np.hypot(u, v), 0.0, 1.0)

        idx = np.clip(np.searchsorted(offs_arr, t, side="right") - 1, 0, k - 1)
        span = np.maximum(offs_arr[idx + 1] - offs_arr[idx], 1e-6)
        frac = np.clip((t - offs_arr[idx]) / span, 0.0, 1.0)
        B = np.zeros((t.size, k), dtype=np.float64)
        rows = np.arange(t.size)
        B[rows, idx] += 1.0 - frac
        nxt = idx + 1
        in_k = nxt < k
        B[rows[in_k], nxt[in_k]] += frac[in_k]

        if use_full:
            diff_sc = sh_tint_f[None, :] - c_cur
            diff_oc = o_cur - c_cur
            sc_sq = np.sum(diff_sc * diff_sc, axis=-1)
            oc_dot = np.sum(diff_oc * diff_sc, axis=-1)
        else:
            sc_sq, oc_dot = sc_sq_s, oc_dot_s

        A_m = (B.T * (w_cur * sc_sq)[None, :]) @ B + 200.0 * np.eye(k)
        rhs = B.T @ (w_cur * oc_dot)
        try:
            a_sol = np.linalg.solve(A_m, rhs)
        except np.linalg.LinAlgError:
            a_sol = np.array([0.25, 0.14, 0.05], dtype=np.float64)
        a_sol = np.clip(a_sol, 0.0, 0.65)
        for i_k in range(1, k):
            a_sol[i_k] = min(a_sol[i_k], a_sol[i_k - 1])
        a_full = np.append(a_sol, 0.0)

        a_pred = B @ a_sol
        comp = c_cur * (1.0 - a_pred[:, None]) + sh_tint_f[None, :] * a_pred[:, None]
        loss = float(np.average(np.abs(comp - o_cur).mean(axis=-1), weights=w_cur))
        if not use_full:
            return RadialGradientSpec(id="", cx=0, cy=0, r=1, fx=0, fy=0, stops=()), loss

        stops = tuple(
            GradientStop(offset=stop_offs[i_k], color=sh_rgb_t, opacity=round(float(a_full[i_k]), 4))
            for i_k in range(len(stop_offs))
        )
        gt = _build_ellipse_transform(cx, cy, ang_deg, sy)
        if abs(sy - 1.0) < 0.03:
            grad = RadialGradientSpec(id=f"t07_shad_{region_id}", cx=cx, cy=cy, r=rx_c, fx=cx, fy=cy, stops=stops)
        else:
            grad = RadialGradientSpec(
                id=f"t07_shad_{region_id}", cx=0.0, cy=0.0, r=rx_c, fx=0.0, fy=0.0, stops=stops, gradient_transform=gt
            )
        return grad, loss

    diag = math.hypot(bw, bh)
    res = optimize.minimize(
        lambda z: _fit_sh_radial(
            float(np.clip(z[0], x0 - 0.25 * bw, x1 + 0.25 * bw)),
            float(np.clip(z[1], y0 - 0.25 * bh, y1 + 0.25 * bh)),
            float(np.clip(z[2], 2.5, 1.15 * diag)),
            float(np.clip(z[3], 2.0, 1.15 * diag)),
            float(z[4]),
            use_full=False,
        )[1],
        np.array([cx_s, cy_s, rx_s, ry_s, ang_s], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 40, "xatol": 0.4, "fatol": 0.05},
    )
    sh_grad, _ = _fit_sh_radial(
        float(np.clip(res.x[0], x0 - 0.25 * bw, x1 + 0.25 * bw)),
        float(np.clip(res.x[1], y0 - 0.25 * bh, y1 + 0.25 * bh)),
        float(np.clip(res.x[2], 2.5, 1.15 * diag)),
        float(np.clip(res.x[3], 2.0, 1.15 * diag)),
        float(res.x[4]),
        use_full=True,
    )
    ov_rgb, ov_op = eval_paint_on_grid(sh_grad, xs_g, ys_g)
    comp = cur_f * (1.0 - ov_op[..., None]) + ov_rgb * ov_op[..., None]
    new_mae_all = float(np.abs(comp[eval_mask] - orig_f[eval_mask]).mean())
    new_mae_sh = float(np.abs(comp[sh_eval] - orig_f[sh_eval]).mean())

    accepted = (
        float(sh_grad.stops[0].opacity) >= 0.06
        and new_mae_all < cur_mae_all - 0.15
        and new_mae_sh < cur_mae_sh - 1.2
    )
    if not accepted:
        return None, {
            "accepted": False,
            "reason": "shadow_acceptance_gate",
            "cur_mae_all": cur_mae_all,
            "new_mae_all": new_mae_all,
            "cur_mae_sh": cur_mae_sh,
            "new_mae_sh": new_mae_sh,
        }

    prim = SvgPrimitive(
        tag="rect",
        attrs={"x": _fmt_num(x0, 2), "y": _fmt_num(y0, 2), "width": _fmt_num(bw, 2), "height": _fmt_num(bh, 2)},
        fill=sh_grad,
        role="shadow_overlay",
    )
    return prim, {
        "accepted": True,
        "cur_mae_all": cur_mae_all,
        "new_mae_all": new_mae_all,
        "cur_mae_sh": cur_mae_sh,
        "new_mae_sh": new_mae_sh,
        "peak_opacity": float(sh_grad.stops[0].opacity),
    }


# ---------------------------------------------------------------------------
# Public Track Contract: score_region & reconstruct
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score [0.0, 1.0] how strongly a region benefits from Track 7 lighting/specular/shadow separation."""
    if region.is_stroke_or_text or region.area < 24:
        return 0.0
    x0, y0, x1, y1 = region.bbox
    H, W = orig_rgb.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 <= x0 or y1 <= y0:
        return 0.0
    patch = orig_rgb[y0:y1, x0:x1]
    if patch.shape[:2] != region.mask.shape:
        return 0.0

    m = region.mask
    pm = _ensure_pure_mask(m, region.pure_mask)
    if int(np.count_nonzero(pm)) < 12:
        return 0.0

    lab = rgb_to_oklab(patch)
    L_p = lab[pm, 0]
    L_span = float(np.percentile(L_p, 96.0) - np.percentile(L_p, 4.0))
    bleed = _detect_aa_bleed(patch, m, pm, lab_pre=lab)
    rim_cnt = max(int(np.count_nonzero(m & (~pm))), 1)
    bleed_ratio = float(np.count_nonzero(bleed)) / float(rim_cnt)

    if L_span < 0.025 and bleed_ratio < 0.25:
        return 0.05

    light_dir = context.global_light_dir if context is not None else None
    decomp = decompose_intrinsic(patch, m, pm, route="hybrid", light_dir=light_dir)

    spec_score = 0.0
    if decomp.specular_ellipse_params is not None:
        spec_score = float(np.clip(decomp.specular_ellipse_params["peak_opacity"] * 1.15, 0.0, 1.0))

    sh_score = 0.0
    if np.any(decomp.shadow_mask):
        sh_ratio = float(np.count_nonzero(decomp.shadow_mask)) / max(float(np.count_nonzero(m)), 1.0)
        sh_mean = float(np.mean(decomp.shadow_strength[decomp.shadow_mask])) if decomp.shadow_strength is not None else 0.0
        sh_score = float(np.clip(sh_mean * 2.2 + min(sh_ratio * 1.5, 0.35), 0.0, 1.0))

    aa_score = float(np.clip(bleed_ratio * 0.9, 0.0, 0.65))
    shade_score = float(np.clip((L_span - 0.03) / 0.35, 0.0, 0.45))

    combined = max(
        0.55 * spec_score + 0.25 * shade_score + 0.20 * max(sh_score, aa_score),
        0.65 * sh_score + 0.20 * shade_score + 0.15 * max(spec_score, aa_score),
        0.48 * aa_score + 0.32 * shade_score,
        shade_score,
    )
    if spec_score > 0.35 and (sh_score > 0.25 or aa_score > 0.25):
        combined = min(1.0, combined + 0.15)
    return float(np.clip(combined, 0.0, 1.0))


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    *,
    route: str = "hybrid",
) -> MaterialCandidate | None:
    """Reconstruct a region via intrinsic illumination/specular/albedo separation."""
    if region.is_stroke_or_text or region.area < 16:
        return None
    x0, y0, x1, y1 = region.bbox
    H, W = orig_rgb.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 <= x0 or y1 <= y0:
        return None
    patch = orig_rgb[y0:y1, x0:x1]
    if patch.shape[:2] != region.mask.shape:
        return None

    m = region.mask
    pm = _ensure_pure_mask(m, region.pure_mask)
    light_dir = context.global_light_dir if context is not None else None
    decomp = decompose_intrinsic(patch, m, pm, route=route, light_dir=light_dir)

    v_ord = VERSION_ORDER.get(version, 3)
    n_stops = 5 if v_ord <= 1 else 6
    diffuse_target = decomp.diffuse_rgb if decomp.diffuse_rgb is not None else patch.astype(np.float64)
    use_sanitizer = route in ("hybrid", "route_c") or v_ord >= 1

    base_paint, base_diffuse_err = _fit_clean_base_gradient(
        diffuse_target,
        patch,
        m,
        pm,
        decomp,
        region.bbox,
        n_stops=n_stops,
        sanitize=use_sanitizer,
        light_dir=light_dir,
    )

    overlays: list[SvgPrimitive] = []
    spec_diag: dict[str, Any] = {"accepted": False}
    shad_diag: dict[str, Any] = {"accepted": False}

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIT_SURFACE_SEPARATED,
        min_version=EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        replaces_region_ids=list(region.source_region_ids) if region.source_region_ids else [region.region_id],
    )
    cur_rgb = render_candidate_fast(cand, region.bbox, m)

    # M2+: Add consolidated smooth specular highlight overlay
    if v_ord >= 2 and route in ("hybrid", "route_a", "route_b") and decomp.specular_ellipse_params is not None:
        spec_prim, spec_diag = _fit_specular_overlay(
            patch, cur_rgb, m, pm, decomp, region.bbox, region.region_id
        )
        if spec_prim is not None:
            overlays.append(spec_prim)
            cand.overlays = list(overlays)
            cand.min_version = EngineVersion.M2
            cur_rgb = render_candidate_fast(cand, region.bbox, m)

    # M3+: Add soft cast-shadow overlay when genuine interior cast shadow exists
    if v_ord >= 3 and route in ("hybrid", "route_b") and np.any(decomp.shadow_mask):
        sh_prim, shad_diag = _fit_shadow_overlay(
            patch, cur_rgb, m, pm, decomp, region.bbox, region.region_id
        )
        if sh_prim is not None:
            overlays.append(sh_prim)
            cand.overlays = list(overlays)
            cand.min_version = EngineVersion.M3
            cur_rgb = render_candidate_fast(cand, region.bbox, m)

    bleed = decomp.aa_bleed_mask if decomp.aa_bleed_mask is not None else np.zeros_like(m, dtype=bool)
    eval_m = pm & (~bleed)
    if int(np.count_nonzero(eval_m)) < 6:
        eval_m = pm
    orig_f = patch.astype(np.float64)
    mae_pure = float(np.abs(cur_rgb[eval_m] - orig_f[eval_m]).mean())

    # Atomic quality guard: on tiny or highly curved surfaces where Screened-Poisson stripping
    # over-flattened the base diffuse field (mae_pure > 8.5), test an AA-scrubbed direct base fit
    # (+ optional specular overlay on top) and keep whichever strictly wins on eval_m!
    if mae_pure > 8.5 and route == "hybrid":
        clean_only_decomp = IntrinsicDecomposition(
            albedo_rgb=decomp.albedo_rgb,
            illumination_map=decomp.illumination_map,
            specular_map=np.zeros_like(decomp.specular_map),
            shadow_mask=np.zeros_like(decomp.shadow_mask),
            specular_ellipse_params=decomp.specular_ellipse_params,
            diffuse_rgb=orig_f,
            shadow_strength=np.zeros_like(decomp.specular_map),
            aa_bleed_mask=bleed,
            body_chromaticity=decomp.body_chromaticity,
            illuminant_rgb=decomp.illuminant_rgb,
            route_used="hybrid_direct_fallback",
        )
        alt_base, alt_berr = _fit_clean_base_gradient(
            orig_f, patch, m, pm, clean_only_decomp, region.bbox, n_stops=n_stops, sanitize=use_sanitizer, light_dir=light_dir
        )
        alt_cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.LIT_SURFACE_SEPARATED,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=alt_base,
            replaces_region_ids=cand.replaces_region_ids,
        )
        alt_rgb = render_candidate_fast(alt_cand, region.bbox, m)
        alt_ovs: list[SvgPrimitive] = []
        alt_sp_diag: dict[str, Any] = {"accepted": False}
        if v_ord >= 2 and decomp.specular_ellipse_params is not None:
            sp2, alt_sp_diag = _fit_specular_overlay(patch, alt_rgb, m, pm, decomp, region.bbox, region.region_id)
            if sp2 is not None:
                alt_ovs.append(sp2)
                alt_cand.overlays = list(alt_ovs)
                alt_cand.min_version = EngineVersion.M2
                alt_rgb = render_candidate_fast(alt_cand, region.bbox, m)
        alt_mae = float(np.abs(alt_rgb[eval_m] - orig_f[eval_m]).mean())
        if alt_mae + 0.5 < mae_pure:
            cand = alt_cand
            overlays = alt_ovs
            cur_rgb = alt_rgb
            mae_pure = alt_mae
            base_diffuse_err = alt_berr
            spec_diag = alt_sp_diag
            shad_diag = {"accepted": False, "reason": "direct_fallback_won"}

    de_pure = float(oklab_delta_e(cur_rgb[eval_m], orig_f[eval_m]).mean())
    mae_full = float(np.abs(cur_rgb[m] - orig_f[m]).mean())

    cand.overlays = overlays
    cand.predicted_mae = mae_pure
    cand.predicted_oklab_de = de_pure
    cand.complexity_cost = 1.0 + 0.65 * len(overlays)
    cand.confidence = float(np.clip(1.0 - mae_pure / 22.0, 0.15, 0.98))
    cand.diagnostics = {
        "route": route,
        "version": version.value,
        "base_diffuse_err": base_diffuse_err,
        "mae_pure": mae_pure,
        "mae_full": mae_full,
        "oklab_de_pure": de_pure,
        "aa_bleed_px": int(np.count_nonzero(bleed)),
        "specular": spec_diag,
        "shadow": shad_diag,
        "decomp": decomp.diagnostics,
    }
    return cand


# ---------------------------------------------------------------------------
# Cross-Region Highlight Fragment Consolidation (高光碎片合并)
# ---------------------------------------------------------------------------


def _mask_to_smooth_svg_path(mask: np.ndarray, x0: int, y0: int) -> str:
    """Convert a binary region mask into a clean Illustrator-friendly smooth SVG path."""
    m_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ""
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)
    if pts.shape[0] < 3:
        return ""
    perim = float(cv2.arcLength(cnt, True))
    eps = float(np.clip(0.008 * perim, 0.45, 2.2))
    approx = cv2.approxPolyDP(cnt, eps, True)[:, 0, :].astype(np.float64)
    if approx.shape[0] < 3:
        approx = pts[:: max(1, pts.shape[0] // 12)]
    P = approx + np.array([x0 + 0.5, y0 + 0.5], dtype=np.float64)
    n = P.shape[0]
    if n < 4:
        segs = [f"M {_fmt_num(P[0,0],2)} {_fmt_num(P[0,1],2)}"]
        for i in range(1, n):
            segs.append(f"L {_fmt_num(P[i,0],2)} {_fmt_num(P[i,1],2)}")
        segs.append("Z")
        return " ".join(segs)

    segs = [f"M {_fmt_num(P[0,0],2)} {_fmt_num(P[0,1],2)}"]
    tension = 0.20
    for i in range(n):
        p_prev = P[(i - 1) % n]
        p0 = P[i]
        p1 = P[(i + 1) % n]
        p2 = P[(i + 2) % n]
        v_in, v_mid, v_out = p0 - p_prev, p1 - p0, p2 - p1
        len_in = float(np.linalg.norm(v_in))
        len_mid = float(np.linalg.norm(v_mid))
        len_out = float(np.linalg.norm(v_out))
        cos0 = float(np.dot(v_in, v_mid) / max(len_in * len_mid, 1e-6))
        cos1 = float(np.dot(v_mid, v_out) / max(len_mid * len_out, 1e-6))

        # Preserve crisp corners (turning angle > ~55 deg) and clamp cubic Bezier handles
        # strictly to <= 0.32 * segment length so straight-to-curve transitions NEVER form ears/loops!
        if cos0 < 0.55 or len_mid < 1e-3:
            c1 = p0 + 0.33 * v_mid
        else:
            d1 = p1 - p_prev
            d1_len = float(np.linalg.norm(d1))
            h1 = min(tension * d1_len, 0.32 * len_mid)
            c1 = p0 + (d1 / max(d1_len, 1e-6)) * h1

        if cos1 < 0.55 or len_mid < 1e-3:
            c2 = p1 - 0.33 * v_mid
        else:
            d2 = p2 - p0
            d2_len = float(np.linalg.norm(d2))
            h2 = min(tension * d2_len, 0.32 * len_mid)
            c2 = p1 - (d2 / max(d2_len, 1e-6)) * h2

        segs.append(
            f"C {_fmt_num(c1[0],2)} {_fmt_num(c1[1],2)} "
            f"{_fmt_num(c2[0],2)} {_fmt_num(c2[1],2)} "
            f"{_fmt_num(p1[0],2)} {_fmt_num(p1[1],2)}"
        )
    segs.append("Z")
    return " ".join(segs)


def _bbox_overlap_padded(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or b1[3] + pad < b2[1] or b2[3] + pad < b1[1])


def consolidate_highlight_fragments(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Detect and merge shattered specular micro-regions sitting inside/notching a shaded parent.

    Supports both isolated highlight holes AND multi-ring concentric specular shard chains
    (e.g., white core -> salmon halo -> red capsule base in 2.1, or notched glossy spheres
    in 3.1/1.1) using dichromatic collinearity + smooth-seam continuity in orig_rgb.
    """
    if len(regions) < 2 or orig_rgb.size == 0:
        return []

    H, W = orig_rgb.shape[:2]
    light_dir = (
        context.global_light_dir
        if (context is not None and context.global_light_dir is not None)
        else estimate_scene_light_direction(regions, orig_rgb)
    )

    stats: dict[str, dict[str, Any]] = {}
    valid_regions: list[MaterialRegion] = []
    for r in regions:
        if r.is_stroke_or_text or r.area < 3:
            continue
        x0, y0, x1, y1 = r.bbox
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 <= x0 or y1 <= y0:
            continue
        patch = orig_rgb[y0:y1, x0:x1]
        if patch.shape[:2] != r.mask.shape or not np.any(r.mask):
            continue
        pm = _ensure_pure_mask(r.mask, r.pure_mask)
        lab = rgb_to_oklab(patch)
        lab_p = lab[pm]
        L_med = float(np.median(lab_p[:, 0]))
        L_p90 = float(np.percentile(lab_p[:, 0], 90.0))
        L_p10 = float(np.percentile(lab_p[:, 0], 10.0))
        ab_med = np.median(lab_p[:, 1:3], axis=0)
        C_med = float(math.hypot(float(ab_med[0]), float(ab_med[1])))
        ys_m, xs_m = np.nonzero(r.mask)
        # Filled & convex-hull silhouette areas (handles carved hollow shells & C-shaped crescents!)
        cnts, _ = cv2.findContours(r.mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled_area = int(sum(cv2.contourArea(c) for c in cnts)) if cnts else r.area
        if cnts:
            all_pts = np.vstack(cnts)
            hull_area = int(cv2.contourArea(cv2.convexHull(all_pts)))
        else:
            hull_area = r.area
        stats[r.region_id] = {
            "region": r,
            "L_med": L_med,
            "L_span": L_p90 - L_p10,
            "ab_med": ab_med,
            "C_med": C_med,
            "cx": x0 + float(np.mean(xs_m)) + 0.5,
            "cy": y0 + float(np.mean(ys_m)) + 0.5,
            "filled_area": max(filled_area, r.area),
            "hull_area": max(hull_area, filled_area, r.area),
        }
        valid_regions.append(r)

    if len(valid_regions) < 2:
        return []

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _pair_geometry_and_seam(child: MaterialRegion, parent: MaterialRegion) -> tuple[float, bool, float, float]:
        """Return (touch_frac, enclosed_or_overlapping, seam_dark_dip, seam_smooth_ratio)."""
        bx0 = max(0, min(child.bbox[0], parent.bbox[0]) - 2)
        by0 = max(0, min(child.bbox[1], parent.bbox[1]) - 2)
        bx1 = min(W, max(child.bbox[2], parent.bbox[2]) + 2)
        by1 = min(H, max(child.bbox[3], parent.bbox[3]) + 2)
        ch, cw = by1 - by0, bx1 - bx0
        if ch <= 0 or cw <= 0:
            return 0.0, False, 0.0, 99.0

        mc = np.zeros((ch, cw), dtype=np.uint8)
        mp = np.zeros((ch, cw), dtype=np.uint8)
        cx0, cy0, cx1, cy1 = child.bbox
        px0, py0, px1, py1 = parent.bbox
        mc[cy0 - by0 : cy1 - by0, cx0 - bx0 : cx1 - bx0] = child.mask.astype(np.uint8)
        mp[py0 - by0 : py1 - by0, px0 - bx0 : px1 - bx0] = parent.mask.astype(np.uint8)

        # Direct mask overlap, hole-filled containment, OR C-crescent convex-hull containment!
        p_filled = mp.copy()
        p_hull = mp.copy()
        cnts, _ = cv2.findContours(mp * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            cv2.drawContours(p_filled, cnts, -1, 1, thickness=-1)
            all_pts = np.vstack(cnts)
            cv2.drawContours(p_hull, [cv2.convexHull(all_pts)], -1, 1, thickness=-1)
        inside_frac = float(np.count_nonzero((mc > 0) & (p_filled > 0))) / max(float(child.area), 1.0)
        hull_inside_frac = float(np.count_nonzero((mc > 0) & (p_hull > 0))) / max(float(child.area), 1.0)
        enclosed = (inside_frac >= 0.62) or (hull_inside_frac >= 0.72)

        c_dil = cv2.dilate(mc, k5, iterations=1) > 0
        c_rim = c_dil & (mc == 0)
        rim_n = int(np.count_nonzero(c_rim))
        if rim_n == 0:
            return 0.0, enclosed, 0.0, 99.0

        p_dil = cv2.dilate(mp, k3, iterations=1) > 0
        touch_mask = c_rim & p_dil
        touch_frac = float(np.count_nonzero(touch_mask)) / float(rim_n)

        # Check orig_rgb along seam for dark-outline barrier and step smoothness
        seam_dip = 0.0
        seam_step_L = 0.0
        if np.any(touch_mask):
            seam_patch = orig_rgb[by0:by1, bx0:bx1]
            seam_L = rgb_to_oklab(seam_patch)[..., 0]
            L_seam_lo = float(np.percentile(seam_L[touch_mask], 15.0))
            L_p_med = stats[parent.region_id]["L_med"]
            L_c_med = stats[child.region_id]["L_med"]
            seam_dip = max(0.0, min(L_p_med, L_c_med) - L_seam_lo)
            # Local gradient magnitude right along the seam
            gx = np.abs(np.diff(seam_L, axis=1, append=seam_L[:, -1:]))
            gy = np.abs(np.diff(seam_L, axis=0, append=seam_L[-1:, :]))
            gmag = np.hypot(gx, gy)
            seam_step_L = float(np.median(gmag[touch_mask]))

        return touch_frac, enclosed, seam_dip, seam_step_L

    def _is_dichromatic_highlight(child_id: str, parent_id: str) -> bool:
        sc = stats[child_id]
        sp = stats[parent_id]
        # Strictly brighter & luminous highlight (or mid-highlight halo)
        if sc["L_med"] <= sp["L_med"] + 0.055 or sc["L_med"] < 0.56:
            return False
        if sp["C_med"] >= 0.035:
            # Specular highlight must not jump to a radically different hue;
            # on clipped glossy red/orange, mid-halo may keep similar chroma while bright core desaturates!
            if sc["C_med"] > sp["C_med"] * 1.18 + 0.025:
                return False
            if sc["C_med"] >= 0.030:
                dot = float(np.dot(sc["ab_med"], sp["ab_med"]))
                cos_h = dot / max(sc["C_med"] * sp["C_med"], 1e-6)
                if cos_h < 0.72:
                    return False
        else:
            if sc["C_med"] > 0.045:
                return False
        return True

    # Sort brightest first so concentric highlight chains link bottom-up (core -> halo -> base)
    by_bright = sorted(valid_regions, key=lambda r: stats[r.region_id]["L_med"], reverse=True)
    frag_to_parent: dict[str, str] = {}

    for child in by_bright:
        if child.is_background_touching:
            continue
        sc = stats[child.region_id]
        best_pid: str | None = None
        best_score = -1.0

        for parent in valid_regions:
            if parent.region_id == child.region_id:
                continue
            if parent.is_background_touching and parent.area > 0.12 * H * W:
                continue
            sp = stats[parent.region_id]
            if not _bbox_overlap_padded(child.bbox, parent.bbox, pad=3):
                continue
            if not _is_dichromatic_highlight(child.region_id, parent.region_id):
                continue

            touch_frac, enclosed, seam_dip, seam_step_L = _pair_geometry_and_seam(child, parent)
            # Never merge across a crisp dark outline stroke
            if seam_dip > 0.14:
                continue

            # Compare child size against parent's convex-hull silhouette area (handles carved hollow shells & C-crescents!)
            ref_parent_area = float(sp["hull_area"])
            filled_ratio = float(child.area) / max(ref_parent_area, 1.0)
            if enclosed:
                # Inside parent's outer silhouette / convex pocket (carved hole, C-crescent, or layered shard)
                if touch_frac < 0.25 and filled_ratio > 0.88:
                    continue
                if sp["hull_area"] < max(24, int(child.area * 0.95)):
                    continue
                # Prefer tightest enclosing parent (halo before outer base) so concentric chains form cleanly
                score = 2.5 + touch_frac - 0.15 * math.log1p(max(ref_parent_area / max(child.area, 1), 1.0))
            else:
                # Rim-notching specular sliver touching parent on the lit side
                if filled_ratio > 0.65 or touch_frac < 0.34 or sp["filled_area"] < 40:
                    continue
                # Guard against merging two unrelated touching bright/dark objects with a crisp edge
                if seam_step_L > 0.24 and touch_frac < 0.50:
                    continue
                vx = sc["cx"] - sp["cx"]
                vy = sc["cy"] - sp["cy"]
                vn = math.hypot(vx, vy)
                align = float((vx * light_dir[0] + vy * light_dir[1]) / max(vn, 1e-6)) if vn > 1.0 else 0.5
                if align < -0.20 and touch_frac < 0.55:
                    continue
                score = touch_frac + 0.5 * max(0.0, align) + 0.4 * (sc["L_med"] - sp["L_med"])

            if score > best_score:
                best_score = score
                best_pid = parent.region_id

        if best_pid is not None:
            frag_to_parent[child.region_id] = best_pid

    if not frag_to_parent:
        return []

    def _find_root(rid: str) -> str:
        seen: set[str] = set()
        cur = rid
        while cur in frag_to_parent and cur not in seen:
            seen.add(cur)
            cur = frag_to_parent[cur]
        return cur

    groups: dict[str, list[MaterialRegion]] = {}
    for cid in frag_to_parent:
        root_id = _find_root(cid)
        if root_id != cid:
            groups.setdefault(root_id, []).append(stats[cid]["region"])

    results: list[MaterialCandidate] = []
    for root_id, frags in groups.items():
        parent = stats[root_id]["region"]
        all_members = [parent] + frags
        ux0 = min(r.bbox[0] for r in all_members)
        uy0 = min(r.bbox[1] for r in all_members)
        ux1 = max(r.bbox[2] for r in all_members)
        uy1 = max(r.bbox[3] for r in all_members)
        uh, uw = uy1 - uy0, ux1 - ux0
        if uh <= 0 or uw <= 0:
            continue

        union_mask = np.zeros((uh, uw), dtype=bool)
        for mem in all_members:
            mx0, my0, mx1, my1 = mem.bbox
            union_mask[my0 - uy0 : my1 - uy0, mx0 - ux0 : mx1 - ux0] |= mem.mask

        # Seal 1-2px seam slits between parent & fragments strictly inside outer convex hull
        closed = cv2.morphologyEx(union_mask.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        cnts, _ = cv2.findContours(union_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            hull_mask = np.zeros((uh, uw), dtype=np.uint8)
            for c in cnts:
                cv2.drawContours(hull_mask, [cv2.convexHull(c)], -1, 1, thickness=-1)
            union_mask = union_mask | (closed & (hull_mask > 0))

        union_pure = _ensure_pure_mask(union_mask, None)
        union_area = int(np.count_nonzero(union_mask))
        union_path_d = _mask_to_smooth_svg_path(union_mask, ux0, uy0) or parent.path_d
        cnts_u, _ = cv2.findContours(union_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        union_perim = float(sum(cv2.arcLength(c, True) for c in cnts_u)) if cnts_u else parent.perimeter

        merged_region = MaterialRegion(
            region_id=parent.region_id,
            z_index=parent.z_index,
            path_d=union_path_d,
            bbox=(ux0, uy0, ux1, uy1),
            mask=union_mask,
            pure_mask=union_pure,
            area=union_area,
            perimeter=union_perim,
            fill_rule="nonzero",
            orig_paint_hex=parent.orig_paint_hex,
            source_region_ids=[r.region_id for r in all_members],
            is_background_touching=parent.is_background_touching,
        )

        ctx = context if context is not None else SceneContext(width=W, height=H, global_light_dir=light_dir)
        if ctx.global_light_dir is None:
            ctx.global_light_dir = light_dir

        cand = reconstruct(merged_region, orig_rgb, version=EngineVersion.M3, context=ctx, route="hybrid")
        if cand is None:
            continue

        cand.replaces_region_ids = [r.region_id for r in all_members]
        cand.diagnostics["consolidated_fragments"] = [r.region_id for r in frags]
        cand.diagnostics["fragment_count_removed"] = len(frags)
        cand.diagnostics["union_area"] = union_area
        results.append(cand)

    return results


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Scene-level Track 7 pass: estimate global light direction & consolidate highlight fragments."""
    if not regions or orig_rgb.size == 0:
        return []
    H, W = orig_rgb.shape[:2]
    if context is None:
        context = SceneContext(width=W, height=H)
    if context.global_light_dir is None:
        context.global_light_dir = estimate_scene_light_direction(regions, orig_rgb)
    if VERSION_ORDER.get(version, 3) < 2:
        return []
    return consolidate_highlight_fragments(regions, orig_rgb, context=context)
