#!/usr/bin/env python3
"""V42B Shared Region-Pair Feature Extractor & EdgeAffinityNet Architecture.

Guarantees 100% exact train/inference feature parity between:
  - train_v42b_affinity.py (trained strictly on procedural dataset_v4)
  - apply_v42b_objects.py  (inference on real Neural V2 V40.1 SVGs)

All inputs are computed strictly from RGB image + two binary region masks (M_i, M_j).
Zero coordinate/filename/color hardcoding. Strictly symmetric under (M_i, M_j) swap
via canonical ordering (smaller area -> R_small, larger area -> R_large).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_SIZE = 32
PATCH_CHANNELS = 9

FEATURE_NAMES: tuple[str, ...] = (
    # Color diffs: interior vs seam (10)
    "dE_interior",
    "dL_interior",
    "dab_interior",
    "dE_seam",
    "dL_seam",
    "dab_seam",
    "seam_to_interior_ratio",
    "hue_cos_ab",
    "min_chroma",
    "chroma_ratio",
    # Gradient continuity & ramp extrapolation (6)
    "grad_L_cos",
    "grad_Lab_cos",
    "grad_mag_ratio",
    "seam_linear_extrap_err",
    "grad_align_seam_normal",
    "grad_sign_consistency",
    # Boundary sharpness, dark outline/valley & bright Fresnel rim (7)
    "sobel_seam_mean",
    "sobel_seam_p80",
    "sobel_contrast_ratio",
    "dark_valley_on_seam",
    "bright_ridge_on_seam",
    "interior_std_ratio",
    "mean_interior_std_L",
    # Geometric & topological shape (9)
    "log_area_min",
    "log_area_max",
    "area_ratio",
    "enclosing_ratio_max",
    "enclosing_ratio_min",
    "shared_edge_straightness",
    "outer_contour_collinearity",
    "small_region_circularity",
    "dark_deficit_of_smaller",
)
NUM_TAB_FEATURES = len(FEATURE_NAMES)
assert NUM_TAB_FEATURES == 32


class ImageFeatureCache:
    """Precomputed CIE Lab + Sobel gradients for fast repeated region-pair extraction."""

    def __init__(self, rgb: np.ndarray) -> None:
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        self.rgb = rgb
        self.h, self.w = rgb.shape[:2]

        # OpenCV 8-bit Lab -> exact float32 CIE Lab ranges: L in [0,100], a,b in [-128,127]
        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.lab = np.empty_like(lab_u8)
        self.lab[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
        self.lab[:, :, 1] = lab_u8[:, :, 1] - 128.0
        self.lab[:, :, 2] = lab_u8[:, :, 2] - 128.0

        # Mildly smoothed Lab for stable interior gradient estimation
        lab_s = cv2.GaussianBlur(self.lab, (3, 3), 0.85)
        self.gx_L = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_L = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        self.gx_a = cv2.Sobel(lab_s[:, :, 1], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_a = cv2.Sobel(lab_s[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        self.gx_b = cv2.Sobel(lab_s[:, :, 2], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_b = cv2.Sobel(lab_s[:, :, 2], cv2.CV_32F, 0, 1, ksize=3) * 0.125

        # Crisp unsmoothed Sobel magnitude for sharp boundary / outline detection
        gx_L0 = cv2.Sobel(self.lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_L0 = cv2.Sobel(self.lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gx_a0 = cv2.Sobel(self.lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_a0 = cv2.Sobel(self.lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gx_b0 = cv2.Sobel(self.lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_b0 = cv2.Sobel(self.lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3) * 0.125

        self.sobel_L = np.hypot(gx_L0, gy_L0)
        self.sobel_ab = np.sqrt(gx_a0 * gx_a0 + gy_a0 * gy_a0 + gx_b0 * gx_b0 + gy_b0 * gy_b0)
        self.sobel_lab = np.sqrt(self.sobel_L * self.sobel_L + self.sobel_ab * self.sobel_ab)


_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _fit_linear_plane_predict(
    ys: np.ndarray,
    xs: np.ndarray,
    vals: np.ndarray,
    q_ys: np.ndarray,
    q_xs: np.ndarray,
) -> np.ndarray:
    """Fit regularized linear Lab(x, y) plane on region pixels and predict at query seam points."""
    n = ys.size
    if n < 6:
        return np.repeat(vals.mean(axis=0, keepdims=True), q_ys.size, axis=0)
    mx, my = float(xs.mean()), float(ys.mean())
    dx = (xs - mx).astype(np.float64)
    dy = (ys - my).astype(np.float64)
    A = np.stack([np.ones(n, dtype=np.float64), dx, dy], axis=1)
    # Ridge regularization avoids ill-conditioning on thin 1D-like strips
    ATA = A.T @ A
    ATA[1, 1] += 2.0
    ATA[2, 2] += 2.0
    ATb = A.T @ vals.astype(np.float64)
    try:
        coef = np.linalg.solve(ATA, ATb)
    except np.linalg.LinAlgError:
        return np.repeat(vals.mean(axis=0, keepdims=True), q_ys.size, axis=0)
    qA = np.stack(
        [np.ones(q_ys.size, dtype=np.float64), (q_xs - mx).astype(np.float64), (q_ys - my).astype(np.float64)],
        axis=1,
    )
    return (qA @ coef).astype(np.float32)


def _compute_outer_collinearity(
    m_small: np.ndarray,
    m_large: np.ndarray,
    seam_mask: np.ndarray,
) -> float:
    """Measure smoothness/collinearity of the outer boundary of (M_small U M_large) across seam endpoints.

    High (~ +0.6..+1.0) when an object's smooth outer contour continues straight across a shading cut;
    low/negative (~ -0.5..+0.2) when two distinct curved objects meet at an inward cusp.
    """
    sy, sx = np.where(seam_mask)
    if sy.size < 4:
        return 0.0

    # Find outer contour pixels of union U that touch exterior (not in U)
    union_u8 = ((m_small | m_large) > 0).astype(np.uint8)
    eroded = cv2.erode(union_u8, _K3, iterations=1)
    outer_bnd = (union_u8 > 0) & (eroded == 0)

    # Seam endpoints: seam pixels touching outer_bnd (or extremal points along principal axis)
    touch = seam_mask & (cv2.dilate(outer_bnd.astype(np.uint8), _K3, iterations=1) > 0)
    ty, tx = np.where(touch)
    if ty.size < 2:
        # Enclosed island (no outer T-junctions): return neutral 0.0
        return 0.0

    # Pick the two farthest touching endpoints
    pts = np.stack([tx, ty], axis=1).astype(np.float32)
    c = pts.mean(axis=0)
    d2 = ((pts - c) ** 2).sum(axis=1)
    p0 = pts[int(np.argmax(d2))]
    d2_from_p0 = ((pts - p0) ** 2).sum(axis=1)
    p1 = pts[int(np.argmax(d2_from_p0))]
    if float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) < 3.0:
        return 0.0

    outer_s = outer_bnd & (m_small > 0)
    outer_l = outer_bnd & (m_large > 0)
    osy, osx = np.where(outer_s)
    oly, olx = np.where(outer_l)
    if osy.size < 2 or oly.size < 2:
        return 0.0

    cos_vals: list[float] = []
    for ep in (p0, p1):
        ex, ey = float(ep[0]), float(ep[1])
        ds = np.hypot(osx - ex, osy - ey)
        dl = np.hypot(olx - ex, oly - ey)
        ws = (ds >= 2.0) & (ds <= 10.0)
        wl = (dl >= 2.0) & (dl <= 10.0)
        if not np.any(ws) or not np.any(wl):
            continue
        vs = np.array([float(osx[ws].mean()) - ex, float(osy[ws].mean()) - ey], dtype=np.float64)
        vl = np.array([float(olx[wl].mean()) - ex, float(oly[wl].mean()) - ey], dtype=np.float64)
        ns, nl = float(np.hypot(vs[0], vs[1])), float(np.hypot(vl[0], vl[1]))
        if ns > 1e-3 and nl > 1e-3:
            # Collinear opposite outgoing rays along outer contour => dot/(ns*nl) == -1 => -cos == +1!
            cos_vals.append(float(-(vs[0] * vl[0] + vs[1] * vl[1]) / (ns * nl)))
    return float(np.mean(cos_vals)) if cos_vals else 0.0


def extract_pair_features_and_patches(
    cache: ImageFeatureCache,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    bbox_offset: tuple[int, int] = (0, 0),
    num_patches: int = 1,
    random_patch_jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Extract 32-d tabular vector + (K, 9, 32, 32) boundary patches for adjacent regions (A, B).

    mask_a, mask_b: boolean or uint8 arrays over the same local crop starting at bbox_offset=(ox, oy).
    Returns (tab_vec[32], patches[K, 9, 32, 32], meta) or None if not adjacent / degenerate.
    """
    ox, oy = bbox_offset
    ma = (mask_a > 0)
    mb = (mask_b > 0)
    area_a = int(ma.sum())
    area_b = int(mb.sum())
    if area_a < 4 or area_b < 4:
        return None

    # Canonical symmetry ordering: small -> R0, large -> R1 (tie-break by top-left coordinate)
    if area_a < area_b:
        ms, ml = ma, mb
        area_s, area_l = area_a, area_b
    elif area_b < area_a:
        ms, ml = mb, ma
        area_s, area_l = area_b, area_a
    else:
        ya, xa = np.where(ma)
        yb, xb = np.where(mb)
        if (int(ya[0]), int(xa[0])) <= (int(yb[0]), int(xb[0])):
            ms, ml = ma, mb
        else:
            ms, ml = mb, ma
        area_s, area_l = area_a, area_b

    ms_u8 = ms.astype(np.uint8)
    ml_u8 = ml.astype(np.uint8)

    # Shared boundary strips on each side (1px adjacent to the opposite region)
    dil_l = cv2.dilate(ml_u8, _K3, iterations=1) > 0
    dil_s = cv2.dilate(ms_u8, _K3, iterations=1) > 0
    seam_s = ms & dil_l
    seam_l = ml & dil_s
    seam_all = seam_s | seam_l
    seam_px = int(seam_all.sum())
    if seam_px < 3:
        return None

    # Local Lab & gradient slices matching mask crop
    ch, cw = ms.shape
    lab_c = cache.lab[oy : oy + ch, ox : ox + cw]
    sobel_lab_c = cache.sobel_lab[oy : oy + ch, ox : ox + cw]
    gxL_c = cache.gx_L[oy : oy + ch, ox : ox + cw]
    gyL_c = cache.gy_L[oy : oy + ch, ox : ox + cw]
    gxa_c = cache.gx_a[oy : oy + ch, ox : ox + cw]
    gya_c = cache.gy_a[oy : oy + ch, ox : ox + cw]
    gxb_c = cache.gx_b[oy : oy + ch, ox : ox + cw]
    gyb_c = cache.gy_b[oy : oy + ch, ox : ox + cw]

    # Perimeters via 1px erosion
    perim_s = float((ms & (cv2.erode(ms_u8, _K3, iterations=1) == 0)).sum())
    perim_l = float((ml & (cv2.erode(ml_u8, _K3, iterations=1) == 0)).sum())
    perim_s = max(perim_s, 1.0)
    perim_l = max(perim_l, 1.0)
    shared_len_s = float(seam_s.sum())
    shared_len_l = float(seam_l.sum())
    shared_len = 0.5 * (shared_len_s + shared_len_l)

    # Near-boundary bands (1..3px inside each region, skipping exact 1px AA mix if possible)
    near_s = ms & (cv2.dilate(ml_u8, _K5, iterations=1) > 0)
    near_l = ml & (cv2.dilate(ms_u8, _K5, iterations=1) > 0)
    near_s_clean = near_s & (~seam_s)
    near_l_clean = near_l & (~seam_l)
    if int(near_s_clean.sum()) >= 4:
        near_s = near_s_clean
    if int(near_l_clean.sum()) >= 4:
        near_l = near_l_clean

    # Deeper gradient measurement bands (2..6px inside each region, strictly away from 1px seam edge)
    grad_s = ms & (cv2.dilate(ml_u8, _K9, iterations=1) > 0) & (~seam_s)
    grad_l = ml & (cv2.dilate(ms_u8, _K9, iterations=1) > 0) & (~seam_l)
    if int(grad_s.sum()) < 4:
        grad_s = ms
    if int(grad_l.sum()) < 4:
        grad_l = ml

    # Interior masks (eroded 1px if big enough so AA edge pixels don't pollute region means)
    int_s = cv2.erode(ms_u8, _K3, iterations=1) > 0
    int_l = cv2.erode(ml_u8, _K3, iterations=1) > 0
    if int(int_s.sum()) < 5:
        int_s = ms
    if int(int_l.sum()) < 5:
        int_l = ml

    # 1. Color statistics (interior vs near-seam)
    lab_s_int = lab_c[int_s]
    lab_l_int = lab_c[int_l]
    mu_s = np.median(lab_s_int, axis=0)
    mu_l = np.median(lab_l_int, axis=0)
    std_L_s = float(np.std(lab_s_int[:, 0]))
    std_L_l = float(np.std(lab_l_int[:, 0]))

    dL_int = abs(float(mu_s[0] - mu_l[0]))
    dab_int = float(math.hypot(float(mu_s[1] - mu_l[1]), float(mu_s[2] - mu_l[2])))
    dE_int = float(math.hypot(dL_int, dab_int))

    mu_seam_s = np.median(lab_c[near_s], axis=0)
    mu_seam_l = np.median(lab_c[near_l], axis=0)
    dL_seam = abs(float(mu_seam_s[0] - mu_seam_l[0]))
    dab_seam = float(math.hypot(float(mu_seam_s[1] - mu_seam_l[1]), float(mu_seam_s[2] - mu_seam_l[2])))
    dE_seam = float(math.hypot(dL_seam, dab_seam))
    seam_to_int = dE_seam / (dE_int + 2.0)

    c_s = float(math.hypot(float(mu_s[1]), float(mu_s[2])))
    c_l = float(math.hypot(float(mu_l[1]), float(mu_l[2])))
    if c_s > 2.5 and c_l > 2.5:
        hue_cos = float((mu_s[1] * mu_l[1] + mu_s[2] * mu_l[2]) / (c_s * c_l))
    else:
        hue_cos = 1.0 - min(1.0, dab_int / 25.0)
    min_chroma = min(c_s, c_l) / 60.0
    chroma_ratio = min(c_s, c_l) / (max(c_s, c_l) + 2.0)

    # 2. Gradient continuity across shared boundary
    gL_s = np.array([float(gxL_c[grad_s].mean()), float(gyL_c[grad_s].mean())], dtype=np.float64)
    gL_l = np.array([float(gxL_c[grad_l].mean()), float(gyL_c[grad_l].mean())], dtype=np.float64)
    n_gLs = float(np.linalg.norm(gL_s))
    n_gLl = float(np.linalg.norm(gL_l))
    if n_gLs > 0.15 and n_gLl > 0.15:
        grad_L_cos = float(np.dot(gL_s, gL_l) / (n_gLs * n_gLl))
    elif n_gLs <= 0.15 and n_gLl <= 0.15:
        grad_L_cos = 1.0  # both flat
    else:
        grad_L_cos = 0.0

    g6_s = np.array([
        gL_s[0], gL_s[1],
        float(gxa_c[grad_s].mean()), float(gya_c[grad_s].mean()),
        float(gxb_c[grad_s].mean()), float(gyb_c[grad_s].mean()),
    ], dtype=np.float64)
    g6_l = np.array([
        gL_l[0], gL_l[1],
        float(gxa_c[grad_l].mean()), float(gya_c[grad_l].mean()),
        float(gxb_c[grad_l].mean()), float(gyb_c[grad_l].mean()),
    ], dtype=np.float64)
    n6_s, n6_l = float(np.linalg.norm(g6_s)), float(np.linalg.norm(g6_l))
    if n6_s > 0.2 and n6_l > 0.2:
        grad_Lab_cos = float(np.dot(g6_s, g6_l) / (n6_s * n6_l))
    elif n6_s <= 0.2 and n6_l <= 0.2:
        grad_Lab_cos = 1.0
    else:
        grad_Lab_cos = 0.0
    grad_mag_ratio = min(n6_s, n6_l) / (max(n6_s, n6_l) + 0.25)

    # Linear plane extrapolation across shared seam
    sy, sx = np.where(seam_all)
    if sy.size > 48:
        stride = max(1, sy.size // 48)
        q_ys, q_xs = sy[::stride], sx[::stride]
    else:
        q_ys, q_xs = sy, sx
    ys_gs, xs_gs = np.where(grad_s)
    ys_gl, xs_gl = np.where(grad_l)
    if ys_gs.size > 200:
        st = max(1, ys_gs.size // 200)
        ys_gs, xs_gs = ys_gs[::st], xs_gs[::st]
    if ys_gl.size > 200:
        st = max(1, ys_gl.size // 200)
        ys_gl, xs_gl = ys_gl[::st], xs_gl[::st]
    pred_s = _fit_linear_plane_predict(ys_gs, xs_gs, lab_c[ys_gs, xs_gs], q_ys, q_xs)
    pred_l = _fit_linear_plane_predict(ys_gl, xs_gl, lab_c[ys_gl, xs_gl], q_ys, q_xs)
    extrap_dE = float(np.mean(np.linalg.norm(pred_s - pred_l, axis=1)))
    seam_linear_extrap_err = min(3.0, extrap_dE / (dE_int + 3.0))

    # Seam normal direction (pointing from R_small near-seam centroid -> R_large near-seam centroid)
    nys_s, nxs_s = np.where(near_s)
    nys_l, nxs_l = np.where(near_l)
    n_vec = np.array([
        float(nxs_l.mean()) - float(nxs_s.mean()),
        float(nys_l.mean()) - float(nys_s.mean()),
    ], dtype=np.float64)
    n_norm = float(np.linalg.norm(n_vec))
    gL_mean = 0.5 * (gL_s + gL_l)
    n_gLm = float(np.linalg.norm(gL_mean))
    if n_norm > 1e-3 and n_gLm > 0.1:
        n_unit = n_vec / n_norm
        dot_gn = float(np.dot(gL_mean, n_unit) / n_gLm)
        grad_align_seam_normal = abs(dot_gn)
        dL_signed = float(mu_l[0] - mu_s[0])
        grad_sign_consistency = float(
            (dL_signed * float(np.dot(gL_mean, n_unit))) / (abs(dL_signed) * n_gLm + 1.0)
        )
    else:
        grad_align_seam_normal = 0.0
        grad_sign_consistency = 0.0

    # 3. Boundary Sobel sharpness + dark outline valley / bright Fresnel rim
    sobel_seam_vals = sobel_lab_c[seam_all]
    sobel_seam_mean = float(np.mean(sobel_seam_vals))
    sobel_seam_p80 = float(np.percentile(sobel_seam_vals, 80))
    sobel_int_mean = 0.5 * (float(sobel_lab_c[grad_s].mean()) + float(sobel_lab_c[grad_l].mean()))
    sobel_contrast_ratio = min(10.0, sobel_seam_mean / (sobel_int_mean + 1.5))

    L_exact_seam = float(np.median(lab_c[seam_all, 0]))
    L_ns = float(mu_seam_s[0])
    L_nl = float(mu_seam_l[0])
    dark_valley = max(0.0, min(L_ns, L_nl) - L_exact_seam) / 30.0
    bright_ridge = max(0.0, L_exact_seam - max(L_ns, L_nl)) / 30.0

    int_std_ratio = min(std_L_s, std_L_l) / (max(std_L_s, std_L_l) + 1.0)
    mean_int_std = 0.5 * (std_L_s + std_L_l) / 20.0

    # 4. Geometric & topological shape features
    log_area_min = math.log1p(area_s) / 10.0
    log_area_max = math.log1p(area_l) / 10.0
    area_ratio = float(area_s) / float(max(1, area_l))
    enc_s = min(1.0, shared_len_s / perim_s)
    enc_l = min(1.0, shared_len_l / perim_l)
    enclosing_max = max(enc_s, enc_l)
    enclosing_min = min(enc_s, enc_l)

    # Shared edge straightness = chord / arc-length (compact curvature proxy)
    pts_seam = np.stack([sx, sy], axis=1).astype(np.float32)
    c_seam = pts_seam.mean(axis=0)
    idx_a = int(np.argmax(((pts_seam - c_seam) ** 2).sum(axis=1)))
    pa = pts_seam[idx_a]
    d_from_a = np.hypot(pts_seam[:, 0] - pa[0], pts_seam[:, 1] - pa[1])
    chord = float(d_from_a.max())
    straightness = min(1.0, chord / max(1.0, shared_len))

    outer_collin = _compute_outer_collinearity(ms_u8, ml_u8, seam_all)
    small_circ = min(1.0, (4.0 * math.pi * float(area_s)) / (perim_s * perim_s + 1e-3))
    dark_deficit_smaller = float(mu_l[0] - mu_s[0]) / 40.0  # >0 if smaller region is darker (e.g. pore!)

    tab = np.array([
        dE_int / 50.0,
        dL_int / 50.0,
        dab_int / 50.0,
        dE_seam / 50.0,
        dL_seam / 50.0,
        dab_seam / 50.0,
        min(3.0, seam_to_int),
        hue_cos,
        min(2.0, min_chroma),
        chroma_ratio,
        grad_L_cos,
        grad_Lab_cos,
        grad_mag_ratio,
        seam_linear_extrap_err,
        grad_align_seam_normal,
        grad_sign_consistency,
        min(3.0, sobel_seam_mean / 40.0),
        min(3.0, sobel_seam_p80 / 40.0),
        sobel_contrast_ratio / 5.0,
        min(2.0, dark_valley),
        min(2.0, bright_ridge),
        int_std_ratio,
        min(2.0, mean_int_std),
        log_area_min,
        log_area_max,
        area_ratio,
        enclosing_max,
        enclosing_min,
        straightness,
        outer_collin,
        small_circ,
        np.clip(dark_deficit_smaller, -2.5, 2.5),
    ], dtype=np.float32)

    # 5. Extract K local boundary patches (32x32x9) centered along the shared seam
    # Sort seam pixels along principal axis so 25%, 50%, 75% span the boundary cleanly
    centered = pts_seam - c_seam
    if pts_seam.shape[0] >= 3:
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        proj = centered @ eigvecs[:, 1]
        order = np.argsort(proj)
    else:
        order = np.arange(pts_seam.shape[0])

    if num_patches <= 1:
        if random_patch_jitter and rng is not None and order.size >= 4:
            q = float(rng.uniform(0.2, 0.8))
        else:
            q = 0.5
        sample_idxs = [order[min(order.size - 1, int(q * order.size))]]
    else:
        qs = np.linspace(0.2, 0.8, num_patches)
        sample_idxs = [order[min(order.size - 1, int(q * order.size))] for q in qs]

    # Adaptive physical crop size capturing both sides + local boundary context
    span = max(chord, math.sqrt(float(area_s)))
    win_half = int(np.clip(round(0.75 * span), 12, 32))
    win = 2 * win_half

    patches = np.zeros((len(sample_idxs), PATCH_CHANNELS, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    seam_dil = cv2.dilate(seam_all.astype(np.uint8), _K3, iterations=1)

    for pi, si in enumerate(sample_idxs):
        # Center in full image coordinates
        lcx, lcy = int(pts_seam[si, 0]), int(pts_seam[si, 1])
        gcx, gcy = ox + lcx, oy + lcy
        if random_patch_jitter and rng is not None:
            gcx += int(rng.integers(-2, 3))
            gcy += int(rng.integers(-2, 3))

        # Full-image slice with zero/border padding if near image edge
        gx0, gy0 = gcx - win_half, gcy - win_half
        gx1, gy1 = gx0 + win, gy0 + win

        src_x0, src_y0 = max(0, gx0), max(0, gy0)
        src_x1, src_y1 = min(cache.w, gx1), min(cache.h, gy1)
        dst_x0, dst_y0 = src_x0 - gx0, src_y0 - gy0
        dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)

        p_lab = np.zeros((win, win, 3), dtype=np.float32)
        p_sobL = np.zeros((win, win), dtype=np.float32)
        p_sobab = np.zeros((win, win), dtype=np.float32)
        if src_x1 > src_x0 and src_y1 > src_y0:
            p_lab[dst_y0:dst_y1, dst_x0:dst_x1] = cache.lab[src_y0:src_y1, src_x0:src_x1]
            p_sobL[dst_y0:dst_y1, dst_x0:dst_x1] = cache.sobel_L[src_y0:src_y1, src_x0:src_x1]
            p_sobab[dst_y0:dst_y1, dst_x0:dst_x1] = cache.sobel_ab[src_y0:src_y1, src_x0:src_x1]

        # Local mask slice mapped into the same window
        lx0, ly0 = gx0 - ox, gy0 - oy
        lx1, ly1 = gx1 - ox, gy1 - oy
        ms_x0, ms_y0 = max(0, lx0), max(0, ly0)
        ms_x1, ms_y1 = min(cw, lx1), min(ch, ly1)
        md_x0, md_y0 = ms_x0 - lx0, ms_y0 - ly0
        md_x1, md_y1 = md_x0 + (ms_x1 - ms_x0), md_y0 + (ms_y1 - ms_y0)

        p_ms = np.zeros((win, win), dtype=np.float32)
        p_ml = np.zeros((win, win), dtype=np.float32)
        p_seam = np.zeros((win, win), dtype=np.float32)
        if ms_x1 > ms_x0 and ms_y1 > ms_y0:
            p_ms[md_y0:md_y1, md_x0:md_x1] = ms_u8[ms_y0:ms_y1, ms_x0:ms_x1]
            p_ml[md_y0:md_y1, md_x0:md_x1] = ml_u8[ms_y0:ms_y1, ms_x0:ms_x1]
            p_seam[md_y0:md_y1, md_x0:md_x1] = seam_dil[ms_y0:ms_y1, ms_x0:ms_x1]

        # Resize all channels cleanly to 32x32
        if win != PATCH_SIZE:
            interp = cv2.INTER_AREA if win > PATCH_SIZE else cv2.INTER_LINEAR
            p_lab = cv2.resize(p_lab, (PATCH_SIZE, PATCH_SIZE), interpolation=interp)
            p_sobL = cv2.resize(p_sobL, (PATCH_SIZE, PATCH_SIZE), interpolation=interp)
            p_sobab = cv2.resize(p_sobab, (PATCH_SIZE, PATCH_SIZE), interpolation=interp)
            p_ms = cv2.resize(p_ms, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_NEAREST)
            p_ml = cv2.resize(p_ml, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_NEAREST)
            p_seam = cv2.resize(p_seam, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_NEAREST)

        patches[pi, 0] = p_lab[:, :, 0] / 100.0
        patches[pi, 1] = p_lab[:, :, 1] / 128.0
        patches[pi, 2] = p_lab[:, :, 2] / 128.0
        patches[pi, 3] = np.clip(p_sobL / 40.0, 0.0, 3.0)
        patches[pi, 4] = np.clip(p_sobab / 40.0, 0.0, 3.0)
        patches[pi, 5] = p_ms
        patches[pi, 6] = p_ml
        patches[pi, 7] = p_seam
        patches[pi, 8] = np.clip((p_lab[:, :, 0] - L_exact_seam) / 30.0, -3.0, 3.0)

    meta = {
        "seam_px": seam_px,
        "shared_len": shared_len,
        "dE_seam": dE_seam,
        "dE_int": dE_int,
        "dab_seam": dab_seam,
        "dark_valley": dark_valley * 30.0,
        "bright_ridge": bright_ridge * 30.0,
        "dark_deficit_smaller": float(mu_l[0] - mu_s[0]),
        "enclosing_max": enclosing_max,
        "sobel_seam_mean": sobel_seam_mean,
        "grad_L_cos": grad_L_cos,
        "seam_mid_xy": (float(ox + c_seam[0]), float(oy + c_seam[1])),
    }
    return tab, patches, meta


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class EdgeAffinityNet(nn.Module):
    """Compact boundary-patch ConvNet + engineered pair-feature MLP for object affinity."""

    def __init__(
        self,
        in_channels: int = PATCH_CHANNELS,
        tab_dim: int = NUM_TAB_FEATURES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.tab_dim = tab_dim

        # Lightweight boundary-patch CNN (~95k params)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.b1 = ConvBlock(24, 32, stride=2)  # 16x16
        self.b2 = ConvBlock(32, 48, stride=2)  # 8x8
        self.b3 = ConvBlock(48, 64, stride=2)  # 4x4

        # Tabular feature encoder
        self.tab_enc = nn.Sequential(
            nn.LayerNorm(tab_dim),
            nn.Linear(tab_dim, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
        )

        # Fusion classifier: global avg (64) + seam-weighted pool (64) + tab (64) = 192
        self.head = nn.Sequential(
            nn.Linear(192, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        # Seam mask is channel 7
        seam_m = patch[:, 7:8, :, :]
        h = self.stem(patch)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)  # (B, 64, 4, 4)

        g_avg = h.mean(dim=(2, 3))
        seam_ds = F.adaptive_avg_pool2d(seam_m, h.shape[-2:])
        w_sum = seam_ds.sum(dim=(2, 3)).clamp_min(1e-4)
        g_seam = (h * seam_ds).sum(dim=(2, 3)) / w_sum

        t_emb = self.tab_enc(tab)
        fused = torch.cat([g_avg, g_seam, t_emb], dim=1)
        return self.head(fused).squeeze(1)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Pure-NumPy AUC-ROC, PR-AUC (Average Precision), F1, Precision, Recall, Accuracy."""
    y = y_true.astype(np.int64)
    p = y_prob.astype(np.float64)
    n = y.size
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    if n == 0 or n_pos == 0 or n_neg == 0:
        return {
            "n": int(n),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc_roc": float("nan"),
            "pr_auc": float("nan"),
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "accuracy": float("nan"),
        }

    # Sort descending by probability
    order = np.argsort(-p, kind="mergesort")
    y_s = y[order]
    tp_cum = np.cumsum(y_s == 1).astype(np.float64)
    fp_cum = np.cumsum(y_s == 0).astype(np.float64)
    tpr = tp_cum / float(n_pos)
    fpr = fp_cum / float(n_neg)

    # Exact trapezoidal ROC-AUC
    tpr_e = np.concatenate([[0.0], tpr, [1.0]])
    fpr_e = np.concatenate([[0.0], fpr, [1.0]])
    auc_roc = float(np.trapezoid(tpr_e, fpr_e))

    # Exact Average Precision (stepwise PR-AUC)
    prec_curve = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
    rec_prev = np.concatenate([[0.0], tpr[:-1]])
    pr_auc = float(np.sum((tpr - rec_prev) * prec_curve))

    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    prec = tp / float(max(1, tp + fp))
    rec = tp / float(max(1, tp + fn))
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    acc = (tp + tn) / float(n)
    return {
        "n": int(n),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc_roc": round(auc_roc, 5),
        "pr_auc": round(pr_auc, 5),
        "f1": round(f1, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "accuracy": round(acc, 5),
    }


def find_calibrated_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Find best-F1 threshold and high-precision (>= 0.92 and >= 0.95) operating thresholds on val."""
    best_f1 = -1.0
    tau_f1 = 0.5
    tau_p92 = 0.85
    tau_p95 = 0.90
    best_rec_p92 = -1.0
    best_rec_p95 = -1.0

    for t in np.linspace(0.20, 0.96, 77):
        m = compute_binary_metrics(y_true, y_prob, threshold=float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            tau_f1 = float(t)
        if m["precision"] >= 0.92 and m["recall"] > best_rec_p92:
            best_rec_p92 = m["recall"]
            tau_p92 = float(t)
        if m["precision"] >= 0.95 and m["recall"] > best_rec_p95:
            best_rec_p95 = m["recall"]
            tau_p95 = float(t)

    return {
        "tau_best_f1": round(tau_f1, 3),
        "val_best_f1": round(best_f1, 5),
        "tau_prec92": round(tau_p92, 3),
        "val_rec_at_prec92": round(max(0.0, best_rec_p92), 5),
        "tau_prec95": round(tau_p95, 3),
        "val_rec_at_prec95": round(max(0.0, best_rec_p95), 5),
    }
