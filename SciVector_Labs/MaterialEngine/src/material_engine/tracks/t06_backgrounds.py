"""Track 06: Large Low-Contrast Backgrounds (大面积低对比背景) Reconstruction.

Solves V34.5 P1 corner whitewash (背景泛白), Vectorizer.AI / V18 false banding rings,
foreground drop-shadow pollution, and shattered pastel panel seams using pure SVG 1.1:

- Route A (M1 / M2): Foreground-Exclusion & Corner-Protected Robust Huber/Tukey IRLS
  Linear/Radial Gradient Regression with distance-from-foreground weighting,
  explicit interior corner anchoring, and 2nd-difference smoothness regularization
  (zero endpoint shrinkage toward white!).
- Route B (M3 / M4): 2D Low-Order Smooth Background Field Reconstruction ->
  Dual-Axis Pure-SVG 1.1 Orthogonal Gradients (`G_u ⊕ G_v(stop-opacity)` along XY,
  YX, conjugate diagonal `(1/W, ±1/H)`, or `G_lin ⊕ G_rad_vignette`), matching ALL 4
  corners within `< 0.8 ΔE` with at most 2 native Illustrator-editable gradients.
- Route C (`reconstruct_scene_objects`): Multi-Fragment Background Panel Unification —
  detects shattered pastel stripes/terraces with continuous `orig_rgb` across internal
  seams and unifies them into ONE seamless gradient field with zero hairline cracks.

Pure SVG 1.1 ONLY: zero `<image>`, zero `<filter>`/`<feGaussianBlur>`, zero `<meshgradient>`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from ..color import (
    adaptive_knot_offsets,
    eval_stops_srgb,
    oklab_delta_e,
    rgb_luma,
    rgb_to_oklab,
    simplify_stops,
)
from ..raster import eval_paint_on_grid, render_candidate_fast
from ..types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    RadialGradientSpec,
    SceneContext,
    SolidPaint,
    SvgPrimitive,
)

TRACK_ID = "t06_backgrounds"

RouteChoice = Literal[
    "auto",
    "route_a_m1",
    "route_a_m2",
    "route_b_xy",
    "route_b_yx",
    "route_b_diag",
    "route_b_radial",
]


@dataclass
class _BackgroundSamples:
    """Cleaned, foreground-excluded, corner-anchored interior samples for a region."""

    bbox: tuple[int, int, int, int]
    # Subsampled fitting points (deterministic stratified + dense corners)
    xs: np.ndarray  # float64 (N,) user-space X (pixel center x + 0.5)
    ys: np.ndarray  # float64 (N,) user-space Y (pixel center y + 0.5)
    nx: np.ndarray  # float64 (N,) normalized [0, 1] across bbox width
    ny: np.ndarray  # float64 (N,) normalized [0, 1] across bbox height
    rgb: np.ndarray  # float64 (N, 3) target RGB
    w_irls: np.ndarray  # float64 (N,) robust IRLS inlier weight in [0, 1]
    w_dist: np.ndarray  # float64 (N,) distance-from-foreground/border weight
    w_fit: np.ndarray  # float64 (N,) final corner-balanced fitting weight
    inlier_mask: np.ndarray  # bool (N,) high-confidence clean background pixels
    # Evaluation subset (clean inliers across whole region)
    eval_px_y: np.ndarray  # int (M,) local bbox y coords
    eval_px_x: np.ndarray  # int (M,) local bbox x coords
    eval_rgb: np.ndarray  # float64 (M, 3)
    eval_w: np.ndarray  # float64 (M,)
    # Explicit 4 interior corner swatches: name -> (local_ys, local_xs, rgb_arr, median_rgb)
    corners: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    # Mask bounding geometry in user-space for exact projection spans
    mask_xs_span: np.ndarray  # float64 sample of all mask boundary/grid points X
    mask_ys_span: np.ndarray  # float64 sample of all mask boundary/grid points Y
    # Diagnostics
    inlier_fraction: float
    shadow_rejected_fraction: float
    inlier_spread_rgb: np.ndarray  # (3,) p98 - p02 on clean inliers
    median_rgb: np.ndarray  # (3,)
    median_oklab: np.ndarray  # (3,)
    median_grad_mag: float


# ---------------------------------------------------------------------------
# Fast Piecewise-Linear Basis & 2nd-Difference Smoothness Solver (Zero Shrinkage)
# ---------------------------------------------------------------------------


def _hat_basis(t: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Evaluate piecewise-linear hat basis B (N x K) for SVG stop interpolation."""
    k = offsets.size
    tc = np.clip(t, 0.0, 1.0)
    B = np.zeros((tc.size, k), dtype=np.float64)
    idx = np.clip(np.searchsorted(offsets, tc, side="right") - 1, 0, k - 2)
    denom = np.maximum(offsets[idx + 1] - offsets[idx], 1e-6)
    alpha = np.clip((tc - offsets[idx]) / denom, 0.0, 1.0)
    rows = np.arange(tc.size)
    B[rows, idx] = 1.0 - alpha
    B[rows, idx + 1] = alpha
    return B


def _d2_matrix(k: int, offsets: np.ndarray | None = None) -> np.ndarray:
    """2nd-difference operator (linear ramps lie strictly in its nullspace -> zero corner bias)."""
    if k < 3:
        return np.zeros((0, k), dtype=np.float64)
    D2 = np.zeros((k - 2, k), dtype=np.float64)
    if offsets is None:
        for i in range(k - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
    else:
        # Non-uniform divided-difference 2nd derivative so any linear f(t)=a+bt gives D2@f == 0!
        for i in range(k - 2):
            h0 = max(float(offsets[i + 1] - offsets[i]), 1e-3)
            h1 = max(float(offsets[i + 2] - offsets[i + 1]), 1e-3)
            hm = 0.5 * (h0 + h1)
            D2[i, i] = 1.0 / (h0 * hm)
            D2[i, i + 1] = -(1.0 / h0 + 1.0 / h1) / hm
            D2[i, i + 2] = 1.0 / (h1 * hm)
            # Normalize row scale to O(1)
            scale = max(abs(D2[i, i + 1]) * 0.5, 1e-6)
            D2[i, :] /= scale
    return D2


def _fit_stops_zero_shrinkage(
    t_vals: np.ndarray,
    rgb_vals: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    smooth_reg: float = 1.5e-2,
    pin_endpoints: bool = True,
    suppress_dips: bool = True,
) -> tuple[GradientStop, ...]:
    """Fit SVG 1.1 gradient stops using D2 smoothness (zero mean-pulling corner shrinkage!)."""
    offs = np.asarray(sorted(set(float(np.clip(o, 0.0, 1.0)) for o in offsets)), dtype=np.float64)
    if offs.size < 2 or offs[0] > 0.0 or offs[-1] < 1.0:
        offs = np.unique(np.concatenate([[0.0], offs, [1.0]]))
    k = offs.size
    t = np.clip(np.asarray(t_vals, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(rgb_vals, dtype=np.float64).reshape(-1, 3)
    w = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    w_sum = float(np.sum(w))
    if t.size == 0 or w_sum <= 1e-9:
        return tuple(GradientStop(float(o), (240, 240, 240)) for o in offs)

    B = _hat_basis(t, offs)
    Bw = B * w[:, None]
    A = Bw.T @ B
    rhs = Bw.T @ y

    scale = w_sum / max(k, 1)
    # 2nd-difference smoothness (zero bias on linear ramps & endpoints!)
    if k >= 3 and smooth_reg > 0.0:
        D2 = _d2_matrix(k, offs)
        A += (smooth_reg * scale) * (D2.T @ D2)

    # Check sparse knots (e.g. an endpoint occluded by a foreground object) and gently stabilize
    knot_support = np.sum(Bw, axis=0)
    mean_rgb = np.average(y, axis=0, weights=w)
    eps_ridge = 1e-5 * scale
    A += eps_ridge * np.eye(k)
    rhs += eps_ridge * mean_rgb[None, :]

    # If an end knot has very low support, add gentle 1st-diff anchor only to that end
    for end_i, nb_i in ((0, 1), (k - 1, k - 2)):
        if knot_support[end_i] < 0.015 * scale:
            reg_end = 0.08 * scale
            A[end_i, end_i] += reg_end
            A[nb_i, nb_i] += reg_end
            A[end_i, nb_i] -= reg_end
            A[nb_i, end_i] -= reg_end

    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # Strict anti-extrapolation / anti-whitewash clamp using weighted percentiles of clean inliers
    lo = np.percentile(y, 0.5, axis=0) - 2.0
    hi = np.percentile(y, 99.5, axis=0) + 2.0
    sol = np.clip(sol, np.maximum(0.0, lo), np.minimum(255.0, hi))

    if pin_endpoints and t.size >= 24:
        # Pin endpoints to robust weighted local median when well-supported (kills corner drift!)
        for end_i, mask_end in ((0, t <= 0.055), (k - 1, t >= 0.945)):
            if np.count_nonzero(mask_end) >= 12:
                w_e = w[mask_end]
                if float(np.sum(w_e)) > 1e-6:
                    # Linear local correction to exact t=0 / t=1 using local slope
                    med_end = _weighted_median_rgb(y[mask_end], w_e)
                    # Blend only if LSQ diverged > 1.5 RGB from local clean corner median
                    diff = np.linalg.norm(sol[end_i] - med_end)
                    if diff > 1.5:
                        sol[end_i] = 0.65 * med_end + 0.35 * sol[end_i]

    if suppress_dips and k >= 3:
        lum = rgb_luma(sol)
        for i in range(1, k - 1):
            frac = (offs[i] - offs[i - 1]) / max(offs[i + 1] - offs[i - 1], 1e-6)
            interp_rgb = sol[i - 1] * (1.0 - frac) + sol[i + 1] * frac
            interp_lum = float(rgb_luma(interp_rgb))
            near = np.abs(t - offs[i]) < 0.055
            # Suppress narrow isolated shadow dip on interior stop
            if lum[i] < min(lum[i - 1], lum[i + 1]) - 6.0 and (interp_lum - lum[i]) > 8.0:
                if np.count_nonzero(near) < max(10, int(0.025 * t.size)):
                    sol[i] = 0.80 * interp_rgb + 0.20 * sol[i]

    stops = [
        GradientStop(
            offset=round(float(offs[i]), 4),
            color=(
                int(min(255, max(0, round(sol[i, 0])))),
                int(min(255, max(0, round(sol[i, 1])))),
                int(min(255, max(0, round(sol[i, 2])))),
            ),
            opacity=1.0,
        )
        for i in range(k)
    ]
    return tuple(stops)


def _weighted_median_rgb(rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Fast per-channel weighted median for RGB (N, 3)."""
    if rgb.shape[0] == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float64)
    w = np.maximum(weights, 0.0)
    total = float(np.sum(w))
    if total <= 1e-9:
        return np.median(rgb, axis=0)
    out = np.empty(3, dtype=np.float64)
    half = 0.5 * total
    for c in range(3):
        order = np.argsort(rgb[:, c])
        csum = np.cumsum(w[order])
        pos = int(np.searchsorted(csum, half))
        pos = min(max(pos, 0), rgb.shape[0] - 1)
        out[c] = rgb[order[pos], c]
    return out


# ---------------------------------------------------------------------------
# Step 1: Clean Background Sample Extraction + Asymmetric Shadow/Bleed IRLS
# ---------------------------------------------------------------------------


def _build_spline_2d_design(nx: np.ndarray, ny: np.ndarray, n_knots: int = 5) -> np.ndarray:
    """Separable 2D smooth spline + bilinear twist basis (only 2*K + 1 columns).

    Expressive enough to track non-linear vertical fades and four-corner bilinear
    panels AND vignettes, yet too low-DOF to overfit foreground objects or drop shadows!
    """
    offs = np.linspace(0.0, 1.0, n_knots)
    Bx = _hat_basis(nx, offs)
    By = _hat_basis(ny, offs)[:, 1:]  # drop col 0 to avoid collinearity with sum(Bx)=1
    xy = ((nx - 0.5) * (ny - 0.5))[:, None]
    return np.hstack([Bx, By, xy])


def _extract_clean_background_samples(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> _BackgroundSamples | None:
    """Extract foreground-excluded, shadow-rejected, corner-anchored interior samples."""
    x0, y0, x1, y1 = region.bbox
    bh = y1 - y0
    bw = x1 - x0
    if bh < 4 or bw < 4:
        return None

    orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    mask = np.asarray(region.mask, dtype=bool)
    pure = np.asarray(region.pure_mask, dtype=bool)
    if mask.shape != (bh, bw):
        return None

    # Exclude foreground occluders when SceneContext provides exact visibility / stroke maps
    vis_mask = mask.copy()
    if context is not None and context.label_map is not None:
        rid_idx = context.region_index.get(region.region_id)
        if rid_idx is not None:
            sub_lbl = context.label_map[y0:y1, x0:x1]
            exact_vis = sub_lbl == rid_idx
            if np.count_nonzero(exact_vis) >= max(48, int(0.05 * np.count_nonzero(mask))):
                vis_mask = mask & exact_vis

    if context is not None and context.stroke_mask is not None:
        sub_st = context.stroke_mask[y0:y1, x0:x1]
        if np.any(sub_st):
            st_dil = cv2.dilate(sub_st.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            cand_vis = vis_mask & (~st_dil)
            if np.count_nonzero(cand_vis) >= 48:
                vis_mask = cand_vis

    # Distance transform strictly inside visible mask (suppresses AA fringes & drop-shadow halos)
    dist_map = cv2.distanceTransform(vis_mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)

    # Interior clean mask: strictly away from white-canvas outer edge & foreground boundaries
    base_clean = vis_mask & pure if np.count_nonzero(vis_mask & pure) >= 48 else vis_mask
    eroded_clean = base_clean & (dist_map >= 2.0)
    if np.count_nonzero(eroded_clean) >= 64:
        clean_mask = eroded_clean
    else:
        clean_mask = base_clean

    n_clean = int(np.count_nonzero(clean_mask))
    if n_clean < 24:
        return None

    # Compute local gradient magnitude on clean interior (for score_region smoothness)
    luma_patch = rgb_luma(orig_patch).astype(np.float32)
    gx = cv2.Sobel(luma_patch, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(luma_patch, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    grad_mag = np.hypot(gx, gy)
    inner_for_grad = clean_mask & (dist_map >= 3.0)
    if np.count_nonzero(inner_for_grad) < 24:
        inner_for_grad = clean_mask
    median_grad_mag = float(np.median(grad_mag[inner_for_grad]))

    # Deterministic stratified grid sampling + dense interior corner sampling
    target_n = 4200
    stride = max(1, int(math.sqrt(n_clean / target_n)))
    grid_sel = np.zeros((bh, bw), dtype=bool)
    grid_sel[::stride, ::stride] = True
    sample_mask = clean_mask & grid_sel

    # Always include denser deterministic samples in the 4 interior corner zones
    c_stride = max(1, stride // 2)
    ch = max(4, int(round(0.18 * bh)))
    cw = max(4, int(round(0.18 * bw)))
    corner_grid = np.zeros((bh, bw), dtype=bool)
    corner_grid[:ch:c_stride, :cw:c_stride] = True
    corner_grid[:ch:c_stride, max(0, bw - cw) :: c_stride] = True
    corner_grid[max(0, bh - ch) :: c_stride, :cw:c_stride] = True
    corner_grid[max(0, bh - ch) :: c_stride, max(0, bw - cw) :: c_stride] = True
    sample_mask |= clean_mask & corner_grid

    sy, sx = np.where(sample_mask)
    if sy.size < 24:
        sy, sx = np.where(clean_mask)

    xs = x0 + sx.astype(np.float64) + 0.5
    ys = y0 + sy.astype(np.float64) + 0.5
    nx = sx.astype(np.float64) / max(1.0, float(bw - 1))
    ny = sy.astype(np.float64) / max(1.0, float(bh - 1))
    rgb = orig_patch[sy, sx]
    d_vals = dist_map[sy, sx]

    # Distance-from-foreground/border weight (ramps smoothly from 0.20 at edge to 1.0 at >= 6px)
    w_dist = np.clip((d_vals - 1.0) / 5.0, 0.20, 1.0)

    # Canvas background color for anti-whitewash border bleed detection
    canvas_rgb = np.array(
        context.canvas_bg_rgb if context is not None else (255, 255, 255),
        dtype=np.float64,
    )
    canvas_luma = float(rgb_luma(canvas_rgb))

    # --- Spatial Coarse-Grid Local Median Pre-Filter + Multi-Pass Asymmetric Robust IRLS ---
    # Do not initialize IRLS from a single global median. In a large fade
    # where more than half the area is white, the global median can have zero MAD and
    # falsely treats the entire pink background as an outlier! Instead, estimate an initial
    # spatially varying smooth field via a coarse 10x10 local-median grid + 10-knot spline.
    n_knots = 9 if min(bw, bh) >= 60 else (5 if min(bw, bh) >= 28 else 3)
    X_des = _build_spline_2d_design(nx, ny, n_knots=n_knots)
    p_cols = X_des.shape[1]
    reg_mat = np.eye(p_cols, dtype=np.float64)
    D_pen = np.zeros((p_cols, p_cols), dtype=np.float64)
    if n_knots >= 3:
        D2k = _d2_matrix(n_knots)
        D_pen[:n_knots, :n_knots] += D2k.T @ D2k
        D2y = _d2_matrix(n_knots)[:, 1:]
        D_pen[n_knots : 2 * n_knots - 1, n_knots : 2 * n_knots - 1] += D2y.T @ D2y
    D_pen += 1e-4 * reg_mat

    # Step 3a: Local 8x8 spatial-cell median initialization (100% immune to >50% plateau fades!)
    g_n = 8
    gx_init = np.clip((nx * g_n).astype(np.int32), 0, g_n - 1)
    gy_init = np.clip((ny * g_n).astype(np.int32), 0, g_n - 1)
    g_cid = gy_init * g_n + gx_init
    cell_med = np.zeros((g_n * g_n, 3), dtype=np.float64)
    cell_valid = np.zeros(g_n * g_n, dtype=bool)
    for cid in range(g_n * g_n):
        cm = g_cid == cid
        if np.count_nonzero(cm) >= 5:
            cell_med[cid] = np.median(rgb[cm], axis=0)
            cell_valid[cid] = True
    # Fill any sparse cells from nearest valid cell
    if np.any(cell_valid) and not np.all(cell_valid):
        v_ids = np.where(cell_valid)[0]
        v_gy, v_gx = v_ids // g_n, v_ids % g_n
        for cid in range(g_n * g_n):
            if not cell_valid[cid]:
                cy_c, cx_c = cid // g_n, cid % g_n
                best_j = int(np.argmin((v_gy - cy_c) ** 2 + (v_gx - cx_c) ** 2))
                cell_med[cid] = cell_med[v_ids[best_j]]
    elif not np.any(cell_valid):
        cell_med[:] = np.median(rgb, axis=0)

    local_med_rgb = cell_med[g_cid]
    local_grad = grad_mag[sy, sx].astype(np.float64)
    local_dist = np.linalg.norm(rgb - local_med_rgb, axis=1)
    # Smooth pixels close to their spatial cell median start with weight 1.0; localized dark/vivid
    # blobs (drop shadows, foreground cells/text inside a cell) get downweighted immediately!
    loc_mad = max(3.5, 1.4826 * float(np.median(local_dist)))
    w_irls = np.where(
        local_dist <= 2.5 * loc_mad,
        1.0,
        (2.5 * loc_mad / np.maximum(local_dist, 1e-6)) ** 2,
    )
    # Extra mild downweight for sharp high-gradient pixels (foreground edges/text)
    w_irls *= np.where(local_grad <= 4.0, 1.0, np.exp(-(((local_grad - 4.0) / 8.0) ** 2)))

    init_lab = rgb_to_oklab(rgb)
    init_chroma = np.hypot(init_lab[:, 1], init_lab[:, 2])
    med_chroma = float(np.median(init_chroma))

    # 6 IRLS iterations against smooth low-DOF 2D separable spline field
    luma_rgb = rgb_luma(rgb)
    dist_to_canvas = np.linalg.norm(rgb - canvas_rgb[None, :], axis=1)
    near_outer = (
        (nx <= 0.04) | (nx >= 0.96) | (ny <= 0.04) | (ny >= 0.96)
    ) & (d_vals < 4.5)

    pred = local_med_rgb.copy()
    shadow_flags = np.zeros(rgb.shape[0], dtype=bool)
    for it in range(6):
        w_cur = np.maximum(w_irls * w_dist, 1e-6)
        Xw = X_des * w_cur[:, None]
        pen_scale = 0.008 * float(np.sum(w_cur)) / max(p_cols, 1)
        H_mat = Xw.T @ X_des + pen_scale * D_pen
        rhs = Xw.T @ rgb
        try:
            coef = np.linalg.solve(H_mat, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H_mat, rhs, rcond=None)[0]
        pred = np.clip(X_des @ coef, 0.0, 255.0)
        res_vec = rgb - pred
        res_norm = np.linalg.norm(res_vec, axis=1)
        dluma = luma_rgb - rgb_luma(pred)
        pred_to_canvas = np.linalg.norm(pred - canvas_rgb[None, :], axis=1)

        # Robust residual scale computed over current weighted inliers
        core = w_irls >= 0.25
        if np.count_nonzero(core) < 16:
            core = np.ones(rgb.shape[0], dtype=bool)
        sigma = max(1.8, 1.4826 * float(np.median(res_norm[core])))

        # Asymmetric Tukey biweight:
        # 1) Dark drop shadows / dark foreground strokes (dluma < -1.5*sigma): tight cutoff 2.6*sigma
        # 2) Outer white-canvas AA bleed (near_outer & pulled toward canvas_rgb): tight cutoff 2.0*sigma
        # 3) General foreground/color outliers: Tukey cutoff 4.0*sigma
        is_dark_shadow = dluma < (-1.5 * sigma)
        is_canvas_bleed = (
            near_outer
            & (dist_to_canvas < pred_to_canvas - 1.5)
            & (abs(luma_rgb - canvas_luma) < abs(rgb_luma(pred) - canvas_luma) - 1.0)
        )
        cutoff = np.full(rgb.shape[0], 4.0 * sigma, dtype=np.float64)
        cutoff = np.where(is_dark_shadow, 2.6 * sigma, cutoff)
        cutoff = np.where(is_canvas_bleed, 2.0 * sigma, cutoff)

        u_tukey = res_norm / np.maximum(cutoff, 1e-6)
        w_new = np.where(u_tukey < 1.0, (1.0 - u_tukey * u_tukey) ** 2, 0.0)

        # Protect large smooth background plateaus (for example, tissue shading
        # whose local spatial median agrees with the pixel and local gradient is ultra-low!)
        is_smooth_coherent = (local_grad <= 2.2) & (local_dist <= 3.5) & (~is_canvas_bleed)
        # Never let global spline stiffness completely wipe out a smooth spatially-coherent region
        # unless it is strongly saturated compared to the background!
        pred_lab = rgb_to_oklab(pred)
        pred_chroma = np.hypot(pred_lab[:, 1], pred_lab[:, 2])
        if med_chroma < 0.095:
            c_jump = np.maximum(0.0, init_chroma - np.maximum(pred_chroma, med_chroma) - 0.065)
            chroma_w = np.exp(-((c_jump / 0.035) ** 2))
            w_new *= chroma_w
            is_smooth_coherent &= chroma_w > 0.6

        # If a smooth coherent pixel has moderate spline residual (e.g. sharp knee transition),
        # keep a floor weight so the spline bends to fit the true background!
        if it < 4:
            w_new = np.where(is_smooth_coherent, np.maximum(w_new, 0.45), w_new)

        shadow_flags = is_dark_shadow & (w_new < 0.25)
        w_irls = w_new
        if float(np.sum(w_irls > 0.2)) < 20:
            u_fb = res_norm / max(6.0 * sigma, 12.0)
            w_irls = np.where(u_fb < 1.0, (1.0 - u_fb * u_fb) ** 2, 0.05)
            break

    inlier_mask = w_irls >= 0.35
    if np.count_nonzero(inlier_mask) < 20:
        # Take best 60% by residual
        thresh = float(np.percentile(np.linalg.norm(rgb - pred, axis=1), 60.0))
        inlier_mask = np.linalg.norm(rgb - pred, axis=1) <= max(thresh, 2.0)
        w_irls = np.where(inlier_mask, np.maximum(w_irls, 0.5), w_irls)

    # --- Spatial & Corner-Protected Rebalancing Weights ---
    w_raw = w_irls * w_dist
    gx_bin = np.clip((nx * 4.0).astype(np.int32), 0, 3)
    gy_bin = np.clip((ny * 4.0).astype(np.int32), 0, 3)
    cell_id = gy_bin * 4 + gx_bin
    cell_sums = np.bincount(cell_id, weights=w_raw, minlength=16)
    non_empty = cell_sums > 1e-6
    median_cell = float(np.median(cell_sums[non_empty])) if np.any(non_empty) else 1.0
    cell_scale = np.ones(16, dtype=np.float64)
    for cid in range(16):
        if cell_sums[cid] > 1e-6:
            cell_scale[cid] = float(np.clip(median_cell / cell_sums[cid], 0.45, 3.5))
    # Explicit corner protection boost on clean interior corner cells (TL=0, TR=3, BL=12, BR=15)
    corner_cells = {0, 3, 12, 15}
    for cid in corner_cells:
        cell_scale[cid] *= 2.0

    # Only apply corner boost to clean high-confidence interior pixels (never boost edge bleed!)
    boost = cell_scale[cell_id]
    boost = np.where((w_irls >= 0.5) & (d_vals >= 2.0), boost, np.minimum(boost, 1.0))
    w_fit = w_raw * boost
    if float(np.sum(w_fit)) <= 1e-9:
        w_fit = np.ones_like(w_raw)

    # --- Build Explicit 4 Interior Corner Swatches ---
    corners: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    corner_defs = [
        ("TL", (nx <= 0.18) & (ny <= 0.18), (nx <= 0.28) & (ny <= 0.28)),
        ("TR", (nx >= 0.82) & (ny <= 0.18), (nx >= 0.72) & (ny <= 0.28)),
        ("BL", (nx <= 0.18) & (ny >= 0.82), (nx <= 0.28) & (ny >= 0.72)),
        ("BR", (nx >= 0.82) & (ny >= 0.82), (nx >= 0.72) & (ny >= 0.72)),
    ]
    for cname, tight_m, wide_m in corner_defs:
        cm = tight_m & inlier_mask
        if np.count_nonzero(cm) < 8:
            cm = wide_m & inlier_mask
        if np.count_nonzero(cm) >= 6:
            c_rgb = rgb[cm]
            c_w = w_raw[cm]
            c_med = _weighted_median_rgb(c_rgb, c_w)
            corners[cname] = (sy[cm], sx[cm], c_rgb, c_med)

    # Evaluation pixels = all clean inliers from our stratified sample
    eval_px_y = sy[inlier_mask]
    eval_px_x = sx[inlier_mask]
    eval_rgb = rgb[inlier_mask]
    eval_w = w_raw[inlier_mask]

    # Mask span points (for exact projection range [s_min, s_max] over ENTIRE mask!)
    m_stride = max(1, int(math.sqrt(max(1, int(np.count_nonzero(mask))) / 2500)))
    m_grid = np.zeros((bh, bw), dtype=bool)
    m_grid[::m_stride, ::m_stride] = True
    # Always include outer contour pixels of mask (borderValue=0 so bbox edges are included!)
    eroded_m = cv2.erode(
        mask.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    edge_m = mask & (~eroded_m)
    span_m = (mask & m_grid) | edge_m
    my_s, mx_s = np.where(span_m)
    mask_xs_span = x0 + mx_s.astype(np.float64) + 0.5
    mask_ys_span = y0 + my_s.astype(np.float64) + 0.5

    inlier_rgb = rgb[inlier_mask]
    spread_rgb = np.percentile(inlier_rgb, 98.0, axis=0) - np.percentile(inlier_rgb, 2.0, axis=0)
    med_rgb = np.median(inlier_rgb, axis=0)
    med_oklab = rgb_to_oklab(med_rgb)

    return _BackgroundSamples(
        bbox=(x0, y0, x1, y1),
        xs=xs,
        ys=ys,
        nx=nx,
        ny=ny,
        rgb=rgb,
        w_irls=w_irls,
        w_dist=w_dist,
        w_fit=w_fit,
        inlier_mask=inlier_mask,
        eval_px_y=eval_px_y,
        eval_px_x=eval_px_x,
        eval_rgb=eval_rgb,
        eval_w=eval_w,
        corners=corners,
        mask_xs_span=mask_xs_span,
        mask_ys_span=mask_ys_span,
        inlier_fraction=float(np.mean(inlier_mask)),
        shadow_rejected_fraction=float(np.mean(shadow_flags)),
        inlier_spread_rgb=spread_rgb,
        median_rgb=med_rgb,
        median_oklab=med_oklab,
        median_grad_mag=median_grad_mag,
    )


# ---------------------------------------------------------------------------
# Candidate Evaluation Helper (Corner MAE, OKLab ΔE, Whitewash Drift)
# ---------------------------------------------------------------------------


@dataclass
class _EvalMetrics:
    inlier_mae: float
    inlier_oklab_de: float
    max_corner_mae: float
    mean_corner_mae: float
    max_corner_de: float
    corner_whitewash_drift: float  # max positive luma drift toward white in corners
    corner_details: dict[str, dict[str, float]]
    objective: float


def _eval_candidate_at_points(
    cand: MaterialCandidate,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Exact SVG 1.1 Porter-Duff compositing evaluated strictly at 1D query points (xs, ys)."""
    buf = np.full((xs.size, 3), 255.0, dtype=np.float64)
    if cand.base_fill is not None:
        rgb, op = eval_paint_on_grid(cand.base_fill, xs, ys)
        a = op[:, None]
        buf = rgb * a + buf * (1.0 - a)
    for ov in cand.overlays:
        paint = ov.fill if ov.fill is not None else ov.stroke
        if paint is None:
            continue
        rgb, op = eval_paint_on_grid(paint, xs, ys)
        a = (op * ov.opacity)[:, None]
        buf = rgb * a + buf * (1.0 - a)
    return np.clip(buf, 0.0, 255.0)


def _evaluate_candidate_on_samples(
    cand: MaterialCandidate,
    region: MaterialRegion,
    samples: _BackgroundSamples,
    complexity_penalty: float = 0.0,
) -> _EvalMetrics:
    """Sub-millisecond exact analytical SVG 1.1 evaluation on clean inliers + all 4 interior corners."""
    x0, y0, _, _ = region.bbox
    eval_xs = x0 + samples.eval_px_x.astype(np.float64) + 0.5
    eval_ys = y0 + samples.eval_px_y.astype(np.float64) + 0.5
    pred_in = _eval_candidate_at_points(cand, eval_xs, eval_ys)
    abs_err = np.abs(pred_in - samples.eval_rgb)
    w = samples.eval_w
    w_sum = max(float(np.sum(w)), 1e-9)
    inlier_mae = float(np.sum(np.mean(abs_err, axis=1) * w) / w_sum)
    de_all = oklab_delta_e(pred_in, samples.eval_rgb)
    inlier_de = float(np.sum(de_all * w) / w_sum)

    corner_maes: list[float] = []
    corner_des: list[float] = []
    whitewash_drifts: list[float] = []
    corner_details: dict[str, dict[str, float]] = {}

    for cname, (cy, cx, crgb, cmed) in samples.corners.items():
        c_xs = x0 + cx.astype(np.float64) + 0.5
        c_ys = y0 + cy.astype(np.float64) + 0.5
        cpred = _eval_candidate_at_points(cand, c_xs, c_ys)
        c_mae = float(np.mean(np.abs(cpred - crgb)))
        c_de = float(np.mean(oklab_delta_e(cpred, crgb)))
        pred_med_luma = float(np.median(rgb_luma(cpred)))
        orig_med_luma = float(rgb_luma(cmed))
        drift = max(0.0, pred_med_luma - orig_med_luma)
        corner_maes.append(c_mae)
        corner_des.append(c_de)
        whitewash_drifts.append(drift)
        corner_details[cname] = {
            "mae": round(c_mae, 4),
            "oklab_de": round(c_de, 4),
            "whitewash_drift": round(drift, 4),
        }

    max_c_mae = max(corner_maes) if corner_maes else inlier_mae
    mean_c_mae = float(np.mean(corner_maes)) if corner_maes else inlier_mae
    max_c_de = max(corner_des) if corner_des else inlier_de
    max_ww = max(whitewash_drifts) if whitewash_drifts else 0.0

    obj = (
        0.52 * inlier_mae
        + 0.36 * max_c_mae
        + 0.12 * max_c_de
        + 0.45 * max(0.0, max_ww - 0.5)
        + complexity_penalty
    )
    return _EvalMetrics(
        inlier_mae=inlier_mae,
        inlier_oklab_de=inlier_de,
        max_corner_mae=max_c_mae,
        mean_corner_mae=mean_c_mae,
        max_corner_de=max_c_de,
        corner_whitewash_drift=max_ww,
        corner_details=corner_details,
        objective=obj,
    )


# ---------------------------------------------------------------------------
# Route A (M1 & M2): Corner-Protected IRLS Linear & Radial Gradients
# ---------------------------------------------------------------------------


def _linear_axis_endpoints(
    ux: float,
    uy: float,
    mask_xs: np.ndarray,
    mask_ys: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Compute exact (x1, y1, x2, y2, s_min, s_max) spanning all mask pixels along unit (ux, uy)."""
    proj = mask_xs * ux + mask_ys * uy
    s_min = float(np.min(proj))
    s_max = float(np.max(proj))
    if s_max - s_min < 1e-3:
        s_max = s_min + 1.0
    cx = 0.5 * (float(np.min(mask_xs)) + float(np.max(mask_xs)))
    cy = 0.5 * (float(np.min(mask_ys)) + float(np.max(mask_ys)))
    c_proj = cx * ux + cy * uy
    # Perpendicular base point through region center
    px0 = cx - c_proj * ux
    py0 = cy - c_proj * uy
    x1 = px0 + s_min * ux
    y1 = py0 + s_min * uy
    x2 = px0 + s_max * ux
    y2 = py0 + s_max * uy
    return x1, y1, x2, y2, s_min, s_max


def _estimate_primary_gradient_angle(samples: _BackgroundSamples) -> float:
    """Estimate dominant 1D gradient angle via IRLS-weighted 2D plane fit in OKLab."""
    w = samples.w_fit
    lab = rgb_to_oklab(samples.rgb)
    X = np.column_stack([np.ones_like(samples.xs), samples.xs, samples.ys])
    Xw = X * w[:, None]
    try:
        coef = np.linalg.solve(Xw.T @ X + 1e-6 * np.eye(3), Xw.T @ lab)
    except np.linalg.LinAlgError:
        return 0.0
    # Jacobian J (2 x 3) = [dLab/dx; dLab/dy]; scale by bbox span for perceptual balance
    J = coef[1:3, :]  # (2, 3)
    # Dominant spatial direction is first left singular vector of J
    try:
        U, S, _ = np.linalg.svd(J, full_matrices=False)
        if S[0] > 1e-7:
            return float(math.atan2(U[1, 0], U[0, 0]))
    except np.linalg.LinAlgError:
        pass
    return 0.0


def _fit_route_a_linear(
    region: MaterialRegion,
    samples: _BackgroundSamples,
    n_stops: int,
    simplify_de: float,
    min_version: EngineVersion,
    fine_search: bool = True,
) -> tuple[MaterialCandidate, _EvalMetrics]:
    """Fit a corner-protected IRLS multi-stop OKLab linear gradient."""
    theta_est = _estimate_primary_gradient_angle(samples)
    candidate_angles = [
        theta_est,
        0.0,
        math.pi * 0.5,
        math.pi * 0.25,
        -math.pi * 0.25,
    ]
    # Add +/- 15 deg perturbations around estimated angle
    if fine_search:
        for deg in (-18.0, -9.0, 9.0, 18.0):
            candidate_angles.append(theta_est + math.radians(deg))

    best_ang = theta_est
    best_score = float("inf")
    best_stops: tuple[GradientStop, ...] = ()
    best_geom = (0.0, 0.0, 1.0, 0.0)

    inlier = samples.inlier_mask
    xs_in = samples.xs[inlier]
    ys_in = samples.ys[inlier]
    rgb_in = samples.rgb[inlier]
    w_in = samples.w_fit[inlier]

    def _eval_angle(ang: float, use_adaptive: bool) -> tuple[float, tuple[GradientStop, ...], tuple[float, float, float, float]]:
        ux, uy = math.cos(ang), math.sin(ang)
        x1, y1, x2, y2, s_min, s_max = _linear_axis_endpoints(
            ux, uy, samples.mask_xs_span, samples.mask_ys_span
        )
        t_in = np.clip((xs_in * ux + ys_in * uy - s_min) / max(s_max - s_min, 1e-6), 0.0, 1.0)
        if use_adaptive and n_stops >= 4:
            offs = adaptive_knot_offsets(t_in, rgb_in, n_stops=n_stops)
        else:
            offs = np.linspace(0.0, 1.0, max(2, n_stops))
        stops = _fit_stops_zero_shrinkage(
            t_in,
            rgb_in,
            offs,
            w_in,
            smooth_reg=1.2e-2 if n_stops >= 5 else 6e-3,
            pin_endpoints=True,
            suppress_dips=True,
        )
        pred_rgb, _ = eval_stops_srgb(t_in, stops)
        err = np.mean(np.abs(pred_rgb - rgb_in), axis=1)
        w_mae = float(np.sum(err * w_in) / max(float(np.sum(w_in)), 1e-9))
        return w_mae, stops, (x1, y1, x2, y2)

    for ang in candidate_angles:
        sc, st, gm = _eval_angle(ang, use_adaptive=False)
        if sc < best_score:
            best_score = sc
            best_ang = ang
            best_stops = st
            best_geom = gm

    # Fine coordinate angle refinement around best angle
    if fine_search:
        for step_deg in (4.5, 1.5):
            improved = False
            for d in (-step_deg, step_deg):
                ang = best_ang + math.radians(d)
                sc, st, gm = _eval_angle(ang, use_adaptive=True)
                if sc < best_score - 1e-4:
                    best_score = sc
                    best_ang = ang
                    best_stops = st
                    best_geom = gm
                    improved = True
            if not improved and step_deg > 2.0:
                # Still re-evaluate best_ang with adaptive knots
                sc, st, gm = _eval_angle(best_ang, use_adaptive=True)
                if sc <= best_score + 0.05:
                    best_score = sc
                    best_stops = st
                    best_geom = gm
    else:
        sc, st, gm = _eval_angle(best_ang, use_adaptive=True)
        if sc <= best_score + 0.05:
            best_stops = st
            best_geom = gm

    # Prune truly redundant stops while guarding against corner degradation
    pruned = simplify_stops(best_stops, max_de_err=simplify_de, min_stops=2)
    x1, y1, x2, y2 = best_geom

    def _make_cand(stops_use: tuple[GradientStop, ...]) -> MaterialCandidate:
        lg = LinearGradientSpec(
            id=f"{region.region_id}_bg_lin",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stops=stops_use,
        )
        return MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.LOW_CONTRAST_BACKGROUND,
            min_version=min_version,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=lg,
            overlays=[],
            replaces_region_ids=[region.region_id],
            complexity_cost=1.0 + 0.05 * len(stops_use),
            diagnostics={
                "route": "route_a_m1" if min_version == EngineVersion.M1 else "route_a_m2",
                "paint_type": "linear",
                "angle_deg": round(math.degrees(best_ang), 2),
                "n_stops": len(stops_use),
            },
        )

    cand_full = _make_cand(best_stops)
    m_full = _evaluate_candidate_on_samples(cand_full, region, samples)
    if len(pruned) < len(best_stops):
        cand_pruned = _make_cand(pruned)
        m_pruned = _evaluate_candidate_on_samples(cand_pruned, region, samples)
        if m_pruned.objective <= m_full.objective + 0.08:
            return cand_pruned, m_pruned
    return cand_full, m_full


def _fit_route_a_radial(
    region: MaterialRegion,
    samples: _BackgroundSamples,
    n_stops: int,
    simplify_de: float,
    min_version: EngineVersion,
) -> tuple[MaterialCandidate, _EvalMetrics]:
    """Fit a corner-safe elliptical radial gradient (ideal for center-bright corner vignettes)."""
    x0, y0, x1, y1 = region.bbox
    bw = max(1.0, float(x1 - x0))
    bh = max(1.0, float(y1 - y0))
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    inlier = samples.inlier_mask
    xs_in = samples.xs[inlier]
    ys_in = samples.ys[inlier]
    rgb_in = samples.rgb[inlier]
    w_in = samples.w_fit[inlier]

    # Elliptical normalization: scale Y by rx/ry so r=1 hits all 4 bbox corners symmetrically
    rx = math.hypot(0.5 * bw, 0.5 * bw)
    ry = math.hypot(0.5 * bh, 0.5 * bh)
    sy_ratio = max(0.2, min(5.0, bh / bw))

    # Optionally test slightly off-center radial peak (brightest/darkest 10% inlier centroid)
    lum = rgb_luma(rgb_in)
    p92 = np.percentile(lum, 92.0)
    p08 = np.percentile(lum, 8.0)
    center_cands = [(cx, cy)]
    for extreme_m in (lum >= p92, lum <= p08):
        if np.count_nonzero(extreme_m) >= 16:
            ex = float(np.median(xs_in[extreme_m]))
            ey = float(np.median(ys_in[extreme_m]))
            # Keep focal center inside inner 60% of panel for stability
            ex = float(np.clip(ex, x0 + 0.20 * bw, x1 - 0.20 * bw))
            ey = float(np.clip(ey, y0 + 0.20 * bh, y1 - 0.20 * bh))
            center_cands.append((ex, ey))

    best_cand: MaterialCandidate | None = None
    best_met: _EvalMetrics | None = None

    for ccx, ccy in center_cands:
        # Elliptical distance in scaled space where y' = ccy + (y - ccy) / sy_ratio
        dx = samples.mask_xs_span - ccx
        dy = (samples.mask_ys_span - ccy) / sy_ratio
        r_max = max(1.0, float(np.max(np.hypot(dx, dy))))

        t_in = np.clip(np.hypot(xs_in - ccx, (ys_in - ccy) / sy_ratio) / r_max, 0.0, 1.0)
        offs = np.linspace(0.0, 1.0, max(3, n_stops))
        stops = _fit_stops_zero_shrinkage(
            t_in,
            rgb_in,
            offs,
            w_in,
            smooth_reg=1.5e-2,
            pin_endpoints=True,
            suppress_dips=True,
        )
        pruned = simplify_stops(stops, max_de_err=simplify_de, min_stops=3)

        if abs(sy_ratio - 1.0) > 0.03:
            gt = f"translate({ccx:.2f},{ccy:.2f}) scale(1,{sy_ratio:.4f}) translate({-ccx:.2f},{-ccy:.2f})"
        else:
            gt = None

        rg = RadialGradientSpec(
            id=f"{region.region_id}_bg_rad",
            cx=ccx,
            cy=ccy,
            r=r_max,
            fx=ccx,
            fy=ccy,
            stops=pruned,
            gradient_transform=gt,
        ).clamped_focal(0.85)

        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.LOW_CONTRAST_BACKGROUND,
            min_version=min_version,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=rg,
            overlays=[],
            replaces_region_ids=[region.region_id],
            complexity_cost=1.05 + 0.05 * len(pruned),
            diagnostics={
                "route": "route_a_m1" if min_version == EngineVersion.M1 else "route_a_m2",
                "paint_type": "radial",
                "n_stops": len(pruned),
            },
        )
        met = _evaluate_candidate_on_samples(cand, region, samples)
        if best_met is None or met.objective < best_met.objective:
            best_cand = cand
            best_met = met

    assert best_cand is not None and best_met is not None
    return best_cand, best_met


# ---------------------------------------------------------------------------
# Route B (M3 / M4): Dual-Axis Orthogonal SVG 1.1 2D Field Reconstruction
# ---------------------------------------------------------------------------


def _solve_dual_axis_als(
    u: np.ndarray,
    v: np.ndarray,
    rgb: np.ndarray,
    w: np.ndarray,
    ku: int = 5,
    kv: int = 5,
    vary_alpha: bool = True,
    n_iter: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bounded Weighted ALS for SVG 1.1 Porter-Duff compositing:
        C(u, v) = (1 - alpha(v)) * A(u) + alpha(v) * B(v)

    Uses 2nd-difference smoothness regularization (D2^T D2) so linear ramps & all 4 corners
    have ZERO shrinkage bias toward the mean or white!
    """
    ou = np.linspace(0.0, 1.0, ku)
    ov = np.linspace(0.0, 1.0, kv)
    Bu = _hat_basis(u, ou)
    Bv = _hat_basis(v, ov)

    w_safe = np.maximum(w, 1e-6)
    w_sum = float(np.sum(w_safe))
    mean_rgb = np.average(rgb, axis=0, weights=w_safe)

    D2u = _d2_matrix(ku)
    D2v = _d2_matrix(kv)
    Pu = (D2u.T @ D2u) if D2u.size else np.zeros((ku, ku))
    Pv = (D2v.T @ D2v) if D2v.size else np.zeros((kv, kv))

    reg_u = 2.5e-3 * (w_sum / max(ku, 1))
    reg_v = 2.5e-3 * (w_sum / max(kv, 1))
    eps_u = 1e-4 * (w_sum / max(ku, 1))
    eps_v = 1e-4 * (w_sum / max(kv, 1))

    # Smart separable initialization
    A = np.tile(mean_rgb, (ku, 1))
    B = np.tile(mean_rgb, (kv, 1))
    alpha = np.full(kv, 0.45, dtype=np.float64)

    # Also enforce soft gamut clamping near data range with margin so overlay stays clean
    lo_c = np.maximum(0.0, np.percentile(rgb, 0.5, axis=0) - 45.0)
    hi_c = np.minimum(255.0, np.percentile(rgb, 99.5, axis=0) + 45.0)

    for it in range(n_iter):
        a_px = np.clip(Bv @ alpha, 0.02, 0.98)
        b_px = Bv @ B

        # 1) Solve for base stops A(u): (1 - a_px) * (Bu @ A) = rgb - a_px * b_px
        m1 = Bu * (1.0 - a_px)[:, None]
        m1w = m1 * w_safe[:, None]
        H_a = m1w.T @ m1 + reg_u * Pu + eps_u * np.eye(ku)
        rhs_a = m1w.T @ (rgb - a_px[:, None] * b_px) + eps_u * mean_rgb[None, :]
        try:
            A = np.linalg.solve(H_a, rhs_a)
        except np.linalg.LinAlgError:
            A = np.linalg.lstsq(H_a, rhs_a, rcond=None)[0]
        A = np.clip(A, lo_c[None, :], hi_c[None, :])
        a_val = Bu @ A

        # 2) Solve for overlay stops B(v): a_px * (Bv @ B) = rgb - (1 - a_px) * a_val
        m2 = Bv * a_px[:, None]
        m2w = m2 * w_safe[:, None]
        H_b = m2w.T @ m2 + reg_v * Pv + eps_v * np.eye(kv)
        rhs_b = m2w.T @ (rgb - (1.0 - a_px)[:, None] * a_val) + eps_v * mean_rgb[None, :]
        try:
            B = np.linalg.solve(H_b, rhs_b)
        except np.linalg.LinAlgError:
            B = np.linalg.lstsq(H_b, rhs_b, rcond=None)[0]
        B = np.clip(B, 0.0, 255.0)
        b_px = Bv @ B

        # 3) Solve for overlay stop-opacity alpha(v) (linear in alpha!)
        if vary_alpha and it >= 2:
            diff = b_px - a_val  # (N, 3)
            res = rgb - a_val  # (N, 3)
            # Scale alpha smoothness relative to RGB variance so opacity stays smooth
            diff_scale = max(float(np.mean(np.sum(diff * diff, axis=1))), 16.0)
            H_al = np.zeros((kv, kv), dtype=np.float64)
            g_al = np.zeros(kv, dtype=np.float64)
            for ch in range(3):
                mc = Bv * diff[:, ch : ch + 1]
                mcw = mc * w_safe[:, None]
                H_al += mcw.T @ mc
                g_al += mcw.T @ res[:, ch]
            reg_al = 0.04 * diff_scale * (w_sum / max(kv, 1))
            eps_al = 5e-3 * diff_scale * (w_sum / max(kv, 1))
            H_al += reg_al * Pv + eps_al * np.eye(kv)
            g_al += eps_al * 0.45
            try:
                alpha = np.linalg.solve(H_al, g_al)
            except np.linalg.LinAlgError:
                alpha = np.linalg.lstsq(H_al, g_al, rcond=None)[0]
            alpha = np.clip(alpha, 0.04, 0.96)

    return ou, ov, np.clip(A, 0.0, 255.0), np.clip(B, 0.0, 255.0), np.clip(alpha, 0.0, 1.0)


def _fit_dual_axis_linear_candidate(
    region: MaterialRegion,
    samples: _BackgroundSamples,
    mode: Literal["xy", "yx", "diag"],
    ku: int = 6,
    kv: int = 6,
) -> tuple[MaterialCandidate, _EvalMetrics]:
    """Fit 2-layer orthogonal (or conjugate-diagonal) pure-SVG 1.1 linear gradients."""
    x0, y0, x1, y1 = region.bbox
    bw = max(1.0, float(x1 - x0))
    bh = max(1.0, float(y1 - y0))

    if mode == "xy":
        u_dir = (1.0, 0.0)
        v_dir = (0.0, 1.0)
        route_tag = "route_b_xy"
    elif mode == "yx":
        u_dir = (0.0, 1.0)
        v_dir = (1.0, 0.0)
        route_tag = "route_b_yx"
    else:
        # Conjugate diagonal axes: exact orthogonal diagonalizer of bilinear twist x*y for ANY W x H!
        nu = math.hypot(1.0 / bw, 1.0 / bh)
        u_dir = ((1.0 / bw) / nu, (1.0 / bh) / nu)
        v_dir = ((1.0 / bw) / nu, (-1.0 / bh) / nu)
        route_tag = "route_b_diag"

    ux1, uy1, ux2, uy2, us_min, us_max = _linear_axis_endpoints(
        u_dir[0], u_dir[1], samples.mask_xs_span, samples.mask_ys_span
    )
    vx1, vy1, vx2, vy2, vs_min, vs_max = _linear_axis_endpoints(
        v_dir[0], v_dir[1], samples.mask_xs_span, samples.mask_ys_span
    )

    inlier = samples.inlier_mask
    xs_in = samples.xs[inlier]
    ys_in = samples.ys[inlier]
    rgb_in = samples.rgb[inlier]
    w_in = samples.w_fit[inlier]

    u_in = np.clip((xs_in * u_dir[0] + ys_in * u_dir[1] - us_min) / max(us_max - us_min, 1e-6), 0.0, 1.0)
    v_in = np.clip((xs_in * v_dir[0] + ys_in * v_dir[1] - vs_min) / max(vs_max - vs_min, 1e-6), 0.0, 1.0)

    best_cand: MaterialCandidate | None = None
    best_met: _EvalMetrics | None = None

    # Test both constant-opacity (100% identical across all SVG engines) & varying-opacity (exact bilinear twist!)
    for vary_alpha in (False, True):
        ou, ov, A, B, alpha = _solve_dual_axis_als(
            u_in, v_in, rgb_in, w_in, ku=ku, kv=kv, vary_alpha=vary_alpha, n_iter=28
        )
        stops_u = tuple(
            GradientStop(
                offset=round(float(ou[i]), 4),
                color=(int(round(A[i, 0])), int(round(A[i, 1])), int(round(A[i, 2]))),
                opacity=1.0,
            ).clamped()
            for i in range(ku)
        )
        stops_v = tuple(
            GradientStop(
                offset=round(float(ov[i]), 4),
                color=(int(round(B[i, 0])), int(round(B[i, 1])), int(round(B[i, 2]))),
                opacity=round(float(alpha[i]), 4),
            ).clamped()
            for i in range(kv)
        )
        # Gently prune completely redundant interior stops
        stops_u_p = simplify_stops(stops_u, max_de_err=0.30, min_stops=2)
        stops_v_p = simplify_stops(stops_v, max_de_err=0.30, min_stops=2)

        def _build(su: tuple[GradientStop, ...], sv: tuple[GradientStop, ...]) -> MaterialCandidate:
            lg_base = LinearGradientSpec(
                id=f"{region.region_id}_bg_u",
                x1=ux1,
                y1=uy1,
                x2=ux2,
                y2=uy2,
                stops=su,
            )
            lg_wash = LinearGradientSpec(
                id=f"{region.region_id}_bg_v",
                x1=vx1,
                y1=vy1,
                x2=vx2,
                y2=vy2,
                stops=sv,
            )
            # Extend clipped overlay rect by 1px outside bbox to avoid clip-edge subpixel seams
            ov_rect = SvgPrimitive(
                tag="rect",
                attrs={
                    "x": f"{x0 - 1}",
                    "y": f"{y0 - 1}",
                    "width": f"{int(bw) + 2}",
                    "height": f"{int(bh) + 2}",
                },
                fill=lg_wash,
                role="dual_axis_wash",
            )
            return MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.LOW_CONTRAST_BACKGROUND,
                min_version=EngineVersion.M3,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=lg_base,
                overlays=[ov_rect],
                replaces_region_ids=[region.region_id],
                complexity_cost=2.0 + 0.04 * (len(su) + len(sv)),
                diagnostics={
                    "route": route_tag,
                    "mode": mode,
                    "vary_alpha": vary_alpha,
                    "n_stops_u": len(su),
                    "n_stops_v": len(sv),
                },
            )

        c_raw = _build(stops_u, stops_v)
        m_raw = _evaluate_candidate_on_samples(c_raw, region, samples, complexity_penalty=0.14)
        c_use, m_use = c_raw, m_raw
        if len(stops_u_p) < len(stops_u) or len(stops_v_p) < len(stops_v):
            c_pr = _build(stops_u_p, stops_v_p)
            m_pr = _evaluate_candidate_on_samples(c_pr, region, samples, complexity_penalty=0.14)
            if m_pr.objective <= m_raw.objective + 0.05:
                c_use, m_use = c_pr, m_pr

        # Small preference for constant alpha if error is virtually tied (cross-renderer perfection)
        tie_bonus = -0.02 if not vary_alpha else 0.0
        if best_met is None or (m_use.objective + tie_bonus) < best_met.objective:
            best_cand = c_use
            best_met = m_use

    assert best_cand is not None and best_met is not None
    return best_cand, best_met


def _fit_linear_plus_radial_vignette(
    region: MaterialRegion,
    samples: _BackgroundSamples,
    base_linear_cand: MaterialCandidate,
) -> tuple[MaterialCandidate, _EvalMetrics]:
    """Fit Base Linear Gradient + Clipped Elliptical Radial Vignette Overlay (2 gradients total)."""
    assert isinstance(base_linear_cand.base_fill, LinearGradientSpec)
    base_lg = base_linear_cand.base_fill
    x0, y0, x1, y1 = region.bbox
    bw = max(1.0, float(x1 - x0))
    bh = max(1.0, float(y1 - y0))
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    sy_ratio = max(0.2, min(5.0, bh / bw))

    inlier = samples.inlier_mask
    xs_in = samples.xs[inlier]
    ys_in = samples.ys[inlier]
    rgb_in = samples.rgb[inlier]
    w_in = samples.w_fit[inlier]

    # Projection coordinate u for base linear gradient
    dx_l = base_lg.x2 - base_lg.x1
    dy_l = base_lg.y2 - base_lg.y1
    len2 = max(dx_l * dx_l + dy_l * dy_l, 1e-6)
    u_in = np.clip(((xs_in - base_lg.x1) * dx_l + (ys_in - base_lg.y1) * dy_l) / len2, 0.0, 1.0)

    # Elliptical radial coordinate r in [0, 1]
    r_max = max(1.0, float(np.max(np.hypot(samples.mask_xs_span - cx, (samples.mask_ys_span - cy) / sy_ratio))))
    r_in = np.clip(np.hypot(xs_in - cx, (ys_in - cy) / sy_ratio) / r_max, 0.0, 1.0)

    gt = (
        f"translate({cx:.2f},{cy:.2f}) scale(1,{sy_ratio:.4f}) translate({-cx:.2f},{-cy:.2f})"
        if abs(sy_ratio - 1.0) > 0.03
        else None
    )

    best_cand: MaterialCandidate | None = None
    best_met: _EvalMetrics | None = None

    for vary_alpha in (False, True):
        ou, ov, A, B, alpha = _solve_dual_axis_als(
            u_in, r_in, rgb_in, w_in, ku=5, kv=6, vary_alpha=vary_alpha, n_iter=28
        )
        stops_u = simplify_stops(
            tuple(
                GradientStop(
                    offset=round(float(ou[i]), 4),
                    color=(int(round(A[i, 0])), int(round(A[i, 1])), int(round(A[i, 2]))),
                    opacity=1.0,
                ).clamped()
                for i in range(len(ou))
            ),
            max_de_err=0.25,
            min_stops=2,
        )
        stops_r = simplify_stops(
            tuple(
                GradientStop(
                    offset=round(float(ov[i]), 4),
                    color=(int(round(B[i, 0])), int(round(B[i, 1])), int(round(B[i, 2]))),
                    opacity=round(float(alpha[i]), 4),
                ).clamped()
                for i in range(len(ov))
            ),
            max_de_err=0.25,
            min_stops=3,
        )
        lg_base = LinearGradientSpec(
            id=f"{region.region_id}_bg_base_lin",
            x1=base_lg.x1,
            y1=base_lg.y1,
            x2=base_lg.x2,
            y2=base_lg.y2,
            stops=stops_u,
        )
        rg_vig = RadialGradientSpec(
            id=f"{region.region_id}_bg_vig_rad",
            cx=cx,
            cy=cy,
            r=r_max,
            fx=cx,
            fy=cy,
            stops=stops_r,
            gradient_transform=gt,
        ).clamped_focal(0.85)

        ov_rect = SvgPrimitive(
            tag="rect",
            attrs={
                "x": f"{x0 - 1}",
                "y": f"{y0 - 1}",
                "width": f"{int(bw) + 2}",
                "height": f"{int(bh) + 2}",
            },
            fill=rg_vig,
            role="radial_vignette_wash",
        )
        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.LOW_CONTRAST_BACKGROUND,
            min_version=EngineVersion.M3,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=lg_base,
            overlays=[ov_rect],
            replaces_region_ids=[region.region_id],
            complexity_cost=2.1 + 0.04 * (len(stops_u) + len(stops_r)),
            diagnostics={
                "route": "route_b_radial",
                "mode": "linear_plus_radial_vignette",
                "vary_alpha": vary_alpha,
                "n_stops_lin": len(stops_u),
                "n_stops_rad": len(stops_r),
            },
        )
        met = _evaluate_candidate_on_samples(cand, region, samples, complexity_penalty=0.16)
        if best_met is None or met.objective < best_met.objective:
            best_cand = cand
            best_met = met

    assert best_cand is not None and best_met is not None
    return best_cand, best_met


def _fit_solid_baseline(
    region: MaterialRegion,
    samples: _BackgroundSamples,
) -> tuple[MaterialCandidate, _EvalMetrics]:
    """Corner-protected robust IRLS median solid fill baseline (for zero-bloat atomic guard)."""
    inlier = samples.inlier_mask
    med = _weighted_median_rgb(samples.rgb[inlier], samples.w_fit[inlier])
    col = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LOW_CONTRAST_BACKGROUND,
        min_version=EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=SolidPaint(color=col, opacity=1.0).clamped(),
        overlays=[],
        replaces_region_ids=[region.region_id],
        complexity_cost=0.5,
        diagnostics={"route": "solid_clean_bg"},
    )
    met = _evaluate_candidate_on_samples(cand, region, samples, complexity_penalty=-0.05)
    return cand, met


# ---------------------------------------------------------------------------
# Public Track Contract: score_region & reconstruct
# ---------------------------------------------------------------------------


def _score_from_samples(
    region: MaterialRegion,
    samples: _BackgroundSamples,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    H, W = orig_rgb.shape[:2]
    scene_area = float(max(1, (context.width * context.height) if context is not None else (W * H)))
    area_frac = float(region.area) / scene_area
    min_dim = min(region.width, region.height)
    max_dim = max(region.width, region.height)

    # 1) Size score: ramps smoothly for large panels & cards
    size_from_frac = float(np.clip((area_frac - 0.004) / 0.045, 0.0, 1.0))
    size_from_px = float(np.clip((region.area - 1500.0) / 14000.0, 0.0, 1.0))
    dim_factor = float(np.clip((min_dim - 18.0) / 55.0, 0.0, 1.0))
    size_score = max(size_from_frac, 0.75 * size_from_px) * (0.45 + 0.55 * dim_factor)

    # 2) Pastel / Low-Contrast score in OKLab
    L_med = float(samples.median_oklab[0])
    C_med = float(math.hypot(samples.median_oklab[1], samples.median_oklab[2]))
    max_spread = float(np.max(samples.inlier_spread_rgb))
    diag = max(1.0, math.hypot(region.width, region.height))
    slope_per_px = max_spread / diag

    light_score = float(np.clip((L_med - 0.62) / 0.24, 0.0, 1.0))
    chroma_score = float(np.clip((0.145 - C_med) / 0.085, 0.0, 1.0))
    pastel_score = 0.55 * light_score + 0.45 * chroma_score
    if L_med < 0.50 and area_frac >= 0.08 and C_med < 0.06:
        pastel_score = max(pastel_score, 0.65)

    contrast_score = float(np.clip((0.30 - slope_per_px) / 0.22, 0.0, 1.0))
    if max_spread > 110.0:
        contrast_score *= float(np.clip((175.0 - max_spread) / 65.0, 0.0, 1.0))

    # 3) Spatial smoothness score on clean interior
    smooth_score = float(np.clip((5.5 - samples.median_grad_mag) / 4.5, 0.0, 1.0))

    # 4) Subtle structural boost for panel-like / background-touching / wide regions
    geo_boost = 0.0
    if region.is_background_touching:
        geo_boost += 0.06
    if max_dim >= 0.18 * max(W, H):
        geo_boost += 0.05

    raw = (0.34 * size_score + 0.28 * pastel_score + 0.20 * smooth_score + 0.18 * contrast_score) + geo_boost
    gate = (
        min(1.0, size_score * 1.45)
        * min(1.0, smooth_score * 1.35)
        * min(1.0, pastel_score * 1.30)
        * min(1.0, contrast_score * 1.40)
    )
    score = float(np.clip(raw * (0.35 + 0.65 * gate), 0.0, 1.0))
    return round(score, 4)


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Return confidence in [0.0, 1.0] that `region` is a Large Low-Contrast Background."""
    if region.is_stroke_or_text:
        return 0.0

    H, W = orig_rgb.shape[:2]
    scene_area = float(max(1, (context.width * context.height) if context is not None else (W * H)))
    area_frac = float(region.area) / scene_area
    min_dim = min(region.width, region.height)

    if region.area < 400 or min_dim < 18 or (area_frac < 0.0025 and region.area < 2500):
        return 0.0

    samples = _extract_clean_background_samples(region, orig_rgb, context)
    if samples is None:
        return 0.0
    return _score_from_samples(region, samples, orig_rgb, context)


def _attach_metrics(cand: MaterialCandidate, met: _EvalMetrics, samples: _BackgroundSamples, confidence: float) -> MaterialCandidate:
    cand.confidence = confidence
    cand.predicted_mae = round(met.inlier_mae, 4)
    cand.predicted_oklab_de = round(met.inlier_oklab_de, 4)
    cand.banding_score = 0.0
    cand.diagnostics.update(
        {
            "inlier_mae": round(met.inlier_mae, 4),
            "inlier_oklab_de": round(met.inlier_oklab_de, 4),
            "max_corner_mae": round(met.max_corner_mae, 4),
            "mean_corner_mae": round(met.mean_corner_mae, 4),
            "max_corner_de": round(met.max_corner_de, 4),
            "corner_whitewash_drift": round(met.corner_whitewash_drift, 4),
            "corners": met.corner_details,
            "inlier_fraction": round(samples.inlier_fraction, 4),
            "shadow_rejected_fraction": round(samples.shadow_rejected_fraction, 4),
            "inlier_spread_rgb": [round(float(v), 2) for v in samples.inlier_spread_rgb],
        }
    )
    return cand


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    *,
    route: RouteChoice = "auto",
) -> MaterialCandidate | None:
    """Reconstruct a large low-contrast background panel with zero corner whitewash.

    Version tiers:
      - M1: Route A fast corner-safe IRLS linear/radial gradient (2-4 stops).
      - M2: Route A+ multi-stop OKLab corner-safe gradient + strong anti-shadow-pollution (2-7 stops).
      - M3 / M4 / M5: Route B dual-axis orthogonal 2-layer gradient (`XY`, `YX`, `Diag`, or `Lin+Rad`)
        competing head-to-head against M2 & Solid with strict Pareto selection!
    """
    if region.is_stroke_or_text or region.area < 200:
        return None

    samples = _extract_clean_background_samples(region, orig_rgb, context)
    if samples is None:
        return None

    conf = max(0.35, _score_from_samples(region, samples, orig_rgb, context))

    # Explicit route override for benchmarking & ablation testing
    if route == "route_a_m1":
        cand, met = _fit_route_a_linear(
            region, samples, n_stops=4, simplify_de=0.45, min_version=EngineVersion.M1, fine_search=False
        )
        return _attach_metrics(cand, met, samples, conf)
    if route == "route_a_m2":
        c_lin, m_lin = _fit_route_a_linear(
            region, samples, n_stops=7, simplify_de=0.32, min_version=EngineVersion.M2, fine_search=True
        )
        c_rad, m_rad = _fit_route_a_radial(
            region, samples, n_stops=6, simplify_de=0.35, min_version=EngineVersion.M2
        )
        cand, met = (c_rad, m_rad) if m_rad.objective < m_lin.objective - 0.08 else (c_lin, m_lin)
        return _attach_metrics(cand, met, samples, conf)
    if route == "route_b_xy":
        cand, met = _fit_dual_axis_linear_candidate(region, samples, mode="xy")
        return _attach_metrics(cand, met, samples, conf)
    if route == "route_b_yx":
        cand, met = _fit_dual_axis_linear_candidate(region, samples, mode="yx")
        return _attach_metrics(cand, met, samples, conf)
    if route == "route_b_diag":
        cand, met = _fit_dual_axis_linear_candidate(region, samples, mode="diag")
        return _attach_metrics(cand, met, samples, conf)
    if route == "route_b_radial":
        c_lin, _ = _fit_route_a_linear(
            region, samples, n_stops=5, simplify_de=0.40, min_version=EngineVersion.M2, fine_search=False
        )
        cand, met = _fit_linear_plus_radial_vignette(region, samples, c_lin)
        return _attach_metrics(cand, met, samples, conf)

    # --- Standard Progressive Version Flow (M1 -> M2 -> M3/M4/M5) ---
    cand_solid, met_solid = _fit_solid_baseline(region, samples)
    # If the panel is genuinely dead-flat (< 0.40 MAE everywhere including all 4 corners), keep clean Solid
    if met_solid.inlier_mae <= 0.40 and met_solid.max_corner_mae <= 0.58 and float(np.max(samples.inlier_spread_rgb)) <= 2.0:
        return _attach_metrics(cand_solid, met_solid, samples, conf)

    # M1: Corner-safe IRLS linear (or radial) gradient
    if version == EngineVersion.M1:
        c_lin, m_lin = _fit_route_a_linear(
            region, samples, n_stops=4, simplify_de=0.45, min_version=EngineVersion.M1, fine_search=False
        )
        c_rad, m_rad = _fit_route_a_radial(
            region, samples, n_stops=4, simplify_de=0.45, min_version=EngineVersion.M1
        )
        best_c, best_m = (c_rad, m_rad) if m_rad.objective < m_lin.objective - 0.10 else (c_lin, m_lin)
        if met_solid.objective < best_m.objective:
            return _attach_metrics(cand_solid, met_solid, samples, conf)
        return _attach_metrics(best_c, best_m, samples, conf)

    # M2: Corner-safe multi-stop OKLab gradient + anti-shadow-pollution + fine angle refinement
    # Use nine adaptive knots when the spread exceeds 25 RGB levels.
    n_stops_m2 = 9 if float(np.max(samples.inlier_spread_rgb)) > 25.0 else 7
    c_m2_lin, m_m2_lin = _fit_route_a_linear(
        region, samples, n_stops=n_stops_m2, simplify_de=0.30, min_version=EngineVersion.M2, fine_search=True
    )
    c_m2_rad, m_m2_rad = _fit_route_a_radial(
        region, samples, n_stops=6, simplify_de=0.35, min_version=EngineVersion.M2
    )
    best_c, best_m = (c_m2_rad, m_m2_rad) if m_m2_rad.objective < m_m2_lin.objective - 0.08 else (c_m2_lin, m_m2_lin)
    if met_solid.objective < best_m.objective:
        best_c, best_m = cand_solid, met_solid

    if version == EngineVersion.M2:
        return _attach_metrics(best_c, best_m, samples, conf)

    # M3 / M4 / M5: Compete Dual-Axis 2-Layer Orthogonal Gradients (Route B) against M2
    # Skip Route B only if M2 single gradient is ALREADY essentially exact everywhere!
    if best_m.inlier_mae <= 0.35 and best_m.max_corner_mae <= 0.50 and best_m.max_corner_de <= 0.45:
        return _attach_metrics(best_c, best_m, samples, conf)

    candidates_b: list[tuple[MaterialCandidate, _EvalMetrics]] = [
        _fit_dual_axis_linear_candidate(region, samples, mode="xy"),
        _fit_dual_axis_linear_candidate(region, samples, mode="yx"),
        _fit_dual_axis_linear_candidate(region, samples, mode="diag"),
        _fit_linear_plus_radial_vignette(region, samples, c_m2_lin),
    ]

    for cb, mb in candidates_b:
        if mb.objective < best_m.objective:
            best_c, best_m = cb, mb

    return _attach_metrics(best_c, best_m, samples, conf)


# ---------------------------------------------------------------------------
# Route C: Multi-Fragment Background Panel Unification (Zero-Seam Merging)
# ---------------------------------------------------------------------------


def _mask_to_svg_path(mask: np.ndarray, x0: int, y0: int, eps_px: float = 0.85) -> str:
    """Convert a unified binary mask (including optional holes) into a clean pure-SVG 1.1 path."""
    m_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    parts: list[str] = []
    for cnt in contours:
        if cnt.shape[0] < 3:
            continue
        area = cv2.contourArea(cnt)
        if area < 4.0:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=eps_px, closed=True)
        if approx.shape[0] < 3:
            approx = cnt
        pts = approx[:, 0, :]
        segs = [f"M {x0 + float(pts[0, 0]):.1f} {y0 + float(pts[0, 1]):.1f}"]
        for p in pts[1:]:
            segs.append(f"L {x0 + float(p[0]):.1f} {y0 + float(p[1]):.1f}")
        segs.append("Z")
        parts.append(" ".join(segs))
    return " ".join(parts)


def _fragment_eligible(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    scene_area: float,
) -> tuple[bool, np.ndarray, float]:
    """Quick eligibility check for a potential shattered background stripe/fragment."""
    if region.is_stroke_or_text or region.area < max(250, int(0.0015 * scene_area)):
        return False, np.zeros(3), 99.0
    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 or y1 <= y0:
        return False, np.zeros(3), 99.0
    m = region.pure_mask if np.count_nonzero(region.pure_mask) >= 20 else region.mask
    if np.count_nonzero(m) < 20:
        return False, np.zeros(3), 99.0
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    vals = patch[m]
    med_rgb = np.median(vals, axis=0)
    med_lab = rgb_to_oklab(med_rgb)
    L_val = float(med_lab[0])
    C_val = float(math.hypot(med_lab[1], med_lab[2]))
    # Must be pastel / low-contrast
    if not (L_val >= 0.68 or (L_val >= 0.45 and C_val <= 0.08)):
        return False, med_rgb, 99.0
    if C_val > 0.135:
        return False, med_rgb, 99.0
    luma_p = rgb_luma(patch).astype(np.float32)
    gx = cv2.Sobel(luma_p, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(luma_p, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gmag = float(np.median(np.hypot(gx, gy)[m]))
    if gmag > 6.5:
        return False, med_rgb, gmag
    return True, med_rgb, gmag


def _hue_compatible_pastel(c1: np.ndarray, c2: np.ndarray) -> bool:
    """Reject opposite-hue pastel merges (e.g. pale blue #eef8fe vs pale pink #fef4f5!)."""
    lab1 = rgb_to_oklab(c1)
    lab2 = rgb_to_oklab(c2)
    ch1 = math.hypot(float(lab1[1]), float(lab1[2]))
    ch2 = math.hypot(float(lab2[1]), float(lab2[2]))
    # If both have noticeable chroma (e.g. pale blue vs pale pink/mint/cream), require aligned hue!
    if ch1 > 0.012 and ch2 > 0.012:
        cos_h = (float(lab1[1]) * float(lab2[1]) + float(lab1[2]) * float(lab2[2])) / (ch1 * ch2)
        if cos_h < 0.55:
            return False
    return True


def _check_seam_continuity(
    r1: MaterialRegion,
    r2: MaterialRegion,
    orig_rgb: np.ndarray,
    full_grad: np.ndarray,
    stroke_mask: np.ndarray | None,
    canvas_rgb: np.ndarray,
) -> tuple[str | None, float]:
    """Check if two regions share a false-banding seam ('touching') or narrow split gap ('twin').

    Returns (edge_type in {'touching', 'twin', None}, seam_oklab_de).
    """
    ax0, ay0, ax1, ay1 = r1.bbox
    bx0, by0, bx1, by1 = r2.bbox
    gap_limit = 14
    if ax1 + gap_limit < bx0 or bx1 + gap_limit < ax0 or ay1 + gap_limit < by0 or by1 + gap_limit < ay0:
        return None, 999.0

    H, W = orig_rgb.shape[:2]
    ox0 = max(0, max(ax0, bx0) - 4)
    oy0 = max(0, max(ay0, by0) - 4)
    ox1 = min(W, min(ax1, bx1) + 4)
    oy1 = min(H, min(ay1, by1) + 4)

    def _paste_window(reg: MaterialRegion, wx0: int, wy0: int, wx1: int, wy1: int) -> np.ndarray:
        rx0, ry0, rx1, ry1 = reg.bbox
        out = np.zeros((wy1 - wy0, wx1 - wx0), dtype=np.uint8)
        ix0, iy0 = max(rx0, wx0), max(ry0, wy0)
        ix1, iy1 = min(rx1, wx1), min(ry1, wy1)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = reg.mask[
                iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0
            ].astype(np.uint8)
        return out

    # --- Case 1: Touching / Adjacent False-Banding Seam ---
    if ox1 > ox0 and oy1 > oy0:
        m1 = _paste_window(r1, ox0, oy0, ox1, oy1)
        m2 = _paste_window(r2, ox0, oy0, ox1, oy1)
        ker3 = np.ones((5, 5), np.uint8)
        d1 = cv2.dilate(m1, ker3)
        d2 = cv2.dilate(m2, ker3)
        seam = (d1 > 0) & (d2 > 0)
        n_seam = int(np.count_nonzero(seam))
        if n_seam >= 16:
            # Reject if seam is actually a drawn stroke border!
            if stroke_mask is not None:
                st_win = stroke_mask[oy0:oy1, ox0:ox1]
                st_dil = cv2.dilate(st_win.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if float(np.mean(st_dil[seam])) > 0.50:
                    return None, 999.0

            seam_band = cv2.dilate(seam.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            side1 = (m1 > 0) & seam_band & (~seam)
            side2 = (m2 > 0) & seam_band & (~seam)
            if np.count_nonzero(side1) < 10:
                side1 = (m1 > 0) & seam_band
            if np.count_nonzero(side2) < 10:
                side2 = (m2 > 0) & seam_band

            if np.count_nonzero(side1) >= 8 and np.count_nonzero(side2) >= 8:
                orig_win = orig_rgb[oy0:oy1, ox0:ox1].astype(np.float64)
                c1 = np.median(orig_win[side1], axis=0)
                c2 = np.median(orig_win[side2], axis=0)
                if not _hue_compatible_pastel(c1, c2):
                    return None, 999.0
                seam_de = float(oklab_delta_e(c1, c2))
                seam_rgb_linf = float(np.max(np.abs(c1 - c2)))
                grad_win = full_grad[oy0:oy1, ox0:ox1]
                seam_grad = float(np.median(grad_win[seam]))
                # Check for a thin border directly on the seam.
                seam_med_rgb = np.median(orig_win[seam], axis=0)
                sides_mid_rgb = 0.5 * (c1 + c2)
                border_dip = float(np.linalg.norm(seam_med_rgb - sides_mid_rgb))
                seam_p85_grad = float(np.percentile(grad_win[seam], 85.0))
                # True false-banding seam in smooth gradient: orig_rgb is continuous with ZERO border!
                if seam_de <= 2.2 and seam_rgb_linf <= 6.5 and seam_grad <= 4.5 and border_dip <= 6.0 and seam_p85_grad <= 12.0:
                    return "touching", seam_de
            return None, 999.0

    # --- Case 2: Narrow-Gap Disconnected Panel Twin (e.g. split by foreground arrow/text) ---
    x_ov = max(0, min(ax1, bx1) - max(ax0, bx0))
    y_ov = max(0, min(ay1, by1) - max(ay0, by0))
    min_w = max(1, min(ax1 - ax0, bx1 - bx0))
    min_h = max(1, min(ay1 - ay0, by1 - by0))
    horiz_split = (x_ov / min_w >= 0.50) and (abs(max(ay0, by0) - min(ay1, by1)) <= gap_limit)
    vert_split = (y_ov / min_h >= 0.50) and (abs(max(ax0, bx0) - min(ax1, bx1)) <= gap_limit)
    if horiz_split or vert_split:
        m1p = r1.pure_mask if np.count_nonzero(r1.pure_mask) >= 16 else r1.mask
        m2p = r2.pure_mask if np.count_nonzero(r2.pure_mask) >= 16 else r2.mask
        c1 = np.median(orig_rgb[ay0:ay1, ax0:ax1][m1p].astype(np.float64), axis=0)
        c2 = np.median(orig_rgb[by0:by1, bx0:bx1][m2p].astype(np.float64), axis=0)
        if not _hue_compatible_pastel(c1, c2):
            return None, 999.0
        twin_de = float(oklab_delta_e(c1, c2))
        twin_linf = float(np.max(np.abs(c1 - c2)))
        if twin_de > 1.8 or twin_linf > 6.0:
            return None, 999.0
        # Reject gaps filled with the canvas background between separate panels.
        if horiz_split:
            gx0, gx1 = max(ax0, bx0), min(ax1, bx1)
            gy0, gy1 = min(ay1, by1), max(ay0, by0)
        else:
            gx0, gx1 = min(ax1, bx1), max(ax0, bx0)
            gy0, gy1 = max(ay0, by0), min(ay1, by1)
        if gx1 > gx0 and gy1 > gy0:
            gap_patch = orig_rgb[gy0:gy1, gx0:gx1].astype(np.float64)
            dist_canvas = np.linalg.norm(gap_patch - canvas_rgb[None, None, :], axis=-1)
            # If >50% of the dividing gap is pure canvas white, these are distinct separate panels!
            if float(np.mean(dist_canvas < 3.5)) > 0.50 and float(np.linalg.norm(0.5 * (c1 + c2) - canvas_rgb)) > 4.0:
                return None, 999.0
        return "twin", twin_de

    return None, 999.0


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Route C: Detect & unify shattered pastel background stripes/fragments into seamless panels."""
    if len(regions) < 2:
        return []

    H, W = orig_rgb.shape[:2]
    scene_area = float(max(1, (context.width * context.height) if context is not None else (W * H)))

    # Precompute full-image luminance Sobel gradient once for fast seam step checks
    luma_full = rgb_luma(orig_rgb.astype(np.float64)).astype(np.float32)
    gx_f = cv2.Sobel(luma_full, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_f = cv2.Sobel(luma_full, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    full_grad = np.hypot(gx_f, gy_f)
    stroke_mask = context.stroke_mask if context is not None else None

    eligible_idx: list[int] = []
    med_rgbs: dict[int, np.ndarray] = {}
    for i, reg in enumerate(regions):
        ok, med, _ = _fragment_eligible(reg, orig_rgb, scene_area)
        if ok:
            eligible_idx.append(i)
            med_rgbs[i] = med

    if len(eligible_idx) < 2:
        return []

    canvas_rgb = np.array(
        context.canvas_bg_rgb if context is not None else (255, 255, 255),
        dtype=np.float64,
    )

    # Build seam-continuity adjacency graph
    adj: dict[int, list[tuple[int, str, float]]] = {i: [] for i in eligible_idx}
    for a_pos in range(len(eligible_idx)):
        i = eligible_idx[a_pos]
        for b_pos in range(a_pos + 1, len(eligible_idx)):
            j = eligible_idx[b_pos]
            if float(oklab_delta_e(med_rgbs[i], med_rgbs[j])) > 12.0:
                continue
            edge_type, seam_de = _check_seam_continuity(
                regions[i], regions[j], orig_rgb, full_grad, stroke_mask, canvas_rgb
            )
            if edge_type is not None:
                adj[i].append((j, edge_type, seam_de))
                adj[j].append((i, edge_type, seam_de))

    # Extract connected components of size >= 2
    visited: set[int] = set()
    unified_candidates: list[MaterialCandidate] = []

    for start in eligible_idx:
        if start in visited or not adj[start]:
            continue
        comp: list[int] = []
        comp_touch_edges: list[tuple[int, int]] = []
        queue = [start]
        visited.add(start)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nb, etype, _ in adj[cur]:
                if etype == "touching" and cur < nb:
                    comp_touch_edges.append((cur, nb))
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        if len(comp) < 2:
            continue

        cluster = [regions[idx] for idx in sorted(comp, key=lambda idx: regions[idx].z_index)]
        total_area = sum(r.area for r in cluster)
        if total_area < max(2000, int(0.010 * scene_area)):
            continue

        # Construct union mask and close 1-2px internal touching stripe seams ONLY!
        ux0 = min(r.bbox[0] for r in cluster)
        uy0 = min(r.bbox[1] for r in cluster)
        ux1 = max(r.bbox[2] for r in cluster)
        uy1 = max(r.bbox[3] for r in cluster)
        uh, uw = uy1 - uy0, ux1 - ux0
        u_mask = np.zeros((uh, uw), dtype=bool)
        u_pure = np.zeros((uh, uw), dtype=bool)

        local_masks: dict[int, np.ndarray] = {}
        for idx in comp:
            r = regions[idx]
            rx0, ry0, rx1, ry1 = r.bbox
            m_loc = np.zeros((uh, uw), dtype=np.uint8)
            m_loc[ry0 - uy0 : ry1 - uy0, rx0 - ux0 : rx1 - ux0] = r.mask.astype(np.uint8)
            local_masks[idx] = m_loc
            u_mask |= m_loc > 0
            u_pure[ry0 - uy0 : ry1 - uy0, rx0 - ux0 : rx1 - ux0] |= r.pure_mask

        # Close ONLY internal seam gaps strictly between touching merged stripes (zero outer expansion!)
        ker_seam = np.ones((5, 5), np.uint8)
        for i_e, j_e in comp_touch_edges:
            seam_gap = (cv2.dilate(local_masks[i_e], ker_seam) > 0) & (
                cv2.dilate(local_masks[j_e], ker_seam) > 0
            )
            if stroke_mask is not None:
                seam_gap &= ~(stroke_mask[uy0:uy1, ux0:ux1])
            u_mask |= seam_gap

        # Recompute clean eroded interior of unified mask
        u_pure_eroded = cv2.erode(u_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if np.count_nonzero(u_pure_eroded) >= 64:
            u_pure = u_pure_eroded

        # Build zero-seam SVG path:
        # Touching merged components are vectorized as ONE seamless contour (zero 0.5px AA cracks!);
        # Purely disconnected twin regions preserve exact original path_d!
        if comp_touch_edges:
            unified_path_d = _mask_to_svg_path(u_mask, ux0, uy0, eps_px=0.85)
            unified_fill_rule = "evenodd"
        else:
            unified_path_d = " ".join(r.path_d for r in cluster if r.path_d)
            unified_fill_rule = "nonzero"

        if not unified_path_d:
            continue

        primary = max(cluster, key=lambda r: r.area)
        unified_region = MaterialRegion(
            region_id=f"{primary.region_id}_unified_bg",
            z_index=min(r.z_index for r in cluster),
            path_d=unified_path_d,
            bbox=(ux0, uy0, ux1, uy1),
            mask=u_mask,
            pure_mask=u_pure,
            area=int(np.count_nonzero(u_mask)),
            perimeter=float(sum(r.perimeter for r in cluster)),
            fill_rule=unified_fill_rule,
            source_region_ids=[r.region_id for r in cluster],
            is_background_touching=any(r.is_background_touching for r in cluster),
        )

        # Build adjusted SceneContext so label_map treats all merged region IDs as ONE visible region!
        u_ctx = context
        if context is not None and context.label_map is not None:
            merged_lbls = {
                context.region_index[r.region_id]
                for r in cluster
                if r.region_id in context.region_index
            }
            if merged_lbls:
                new_lbl = context.label_map.copy()
                target_lbl = min(merged_lbls)
                for ml in merged_lbls:
                    if ml != target_lbl:
                        new_lbl[new_lbl == ml] = target_lbl
                new_idx = dict(context.region_index)
                new_idx[unified_region.region_id] = target_lbl
                u_ctx = SceneContext(
                    width=context.width,
                    height=context.height,
                    canvas_bg_rgb=context.canvas_bg_rgb,
                    global_light_dir=context.global_light_dir,
                    label_map=new_lbl,
                    region_index=new_idx,
                    stroke_mask=context.stroke_mask,
                    base_rendered_rgb=context.base_rendered_rgb,
                    extra=context.extra,
                )

        cand = reconstruct(unified_region, orig_rgb, version=version, context=u_ctx)
        if cand is None:
            continue

        # Strict atomic verification: ensure unified smooth field fits the merged panel cleanly
        # AND does NOT degrade accuracy vs individual fragment flat fills!
        pred_mae = cand.predicted_mae if cand.predicted_mae is not None else 99.0
        if pred_mae > 2.4:
            continue

        flat_errs: list[float] = []
        flat_weights: list[float] = []
        for r in cluster:
            rx0, ry0, rx1, ry1 = r.bbox
            pm = r.pure_mask if np.count_nonzero(r.pure_mask) >= 16 else r.mask
            vals = orig_rgb[ry0:ry1, rx0:rx1][pm].astype(np.float64)
            if vals.size > 0:
                med = np.median(vals, axis=0)
                flat_errs.append(float(np.mean(np.abs(vals - med[None, :]))))
                flat_weights.append(float(r.area))
        mean_flat_mae = (
            float(np.average(flat_errs, weights=flat_weights)) if flat_errs else 0.0
        )
        # Never merge distinct-color regions if the unified gradient is worse than individual solids!
        if pred_mae > mean_flat_mae + 0.25 and pred_mae > 0.85:
            continue

        cand.replaces_region_ids = [r.region_id for r in cluster]
        cand.min_version = max(cand.min_version, EngineVersion.M2, key=lambda v: ["M1", "M2", "M3", "M4", "M5"].index(v.value))
        cand.diagnostics["route_parent"] = cand.diagnostics.get("route", "unknown")
        cand.diagnostics["route"] = "route_c_unified_panel"
        cand.diagnostics["merged_region_ids"] = [r.region_id for r in cluster]
        cand.diagnostics["merged_count"] = len(cluster)
        cand.diagnostics["touching_seam_count"] = len(comp_touch_edges)
        cand.diagnostics["fragment_flat_mae"] = round(mean_flat_mae, 4)
        unified_candidates.append(cand)

    return unified_candidates


__all__ = [
    "TRACK_ID",
    "score_region",
    "reconstruct",
    "reconstruct_scene_objects",
]
