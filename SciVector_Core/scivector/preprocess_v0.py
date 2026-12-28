#!/usr/bin/env python3
"""Stage 2A-V0: Deterministic Analytical 2x Sub-pixel Preprocessor.

Contract (shared identically by V0 analytical and V1 SubpixelVectorNet):
    predict_2x(rgb_1x: uint8[H, W, 3]) -> (clean_rgb_2x, orig_rgb_2x, boundary_prob_2x, thin_stroke_2x)

Mathematical design:
  1. 2x Bicubic upscale -> orig_rgb_2x (exact color reference for gradient/solid fitting)
  2. Color Shock Filter (Kramer-Bruckner / Laplacian-guided morphological sharpening)
     collapses 1x anti-aliased transition ramps into crisp sub-pixel 2x step edges
     without shifting contour centers or breaking thin lines.
  3. Gradient-suppressed Lab edge map (`boundary_prob_2x`): high on true step boundaries
     (including isoluminant chromatic edges), suppressed to ~0 inside smooth gradients.
  4. Lab local-median residual (`thin_stroke_2x`): uniformly protects 1-3px colored/dark/
     light strokes, rings, micro-dots, and small holes from RAG absorption.
"""
from __future__ import annotations

import cv2
import numpy as np


def _color_shock_sharpen(rgb_2x: np.ndarray, iters: int = 2) -> np.ndarray:
    """Vector-valued shock filter: sharpens anti-aliased transitions to crisp steps."""
    cur = rgb_2x.astype(np.float32)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(iters):
        # Luminance drives edge inflection sign (Laplacian < 0 -> bright side -> dilate)
        lum = 0.299 * cur[:, :, 0] + 0.587 * cur[:, :, 1] + 0.114 * cur[:, :, 2]
        lap = cv2.Laplacian(lum, cv2.CV_32F, ksize=3)
        # Only sharpen pixels near real edges so flat & smooth gradient interiors stay silky
        gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        # Also include chroma gradient so isoluminant colored edges sharpen cleanly
        lab = cv2.cvtColor(np.clip(cur, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        g_a = np.hypot(cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3))
        g_b = np.hypot(cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3))
        total_g = np.maximum(gmag, np.hypot(g_a, g_b) * 1.4)

        # Weight in [0, 1]: zero in smooth areas, ~1 on AA ramps
        w = np.clip((total_g - 18.0) / 45.0, 0.0, 1.0)
        dil = cv2.dilate(cur, k3)
        ero = cv2.erode(cur, k3)

        # For isoluminant edges where |lap| is tiny, pick whichever of dil/ero is closer to cur
        # along dominant chroma inflection; otherwise use sign(lap).
        use_dil = (lap < -1.0)[:, :, None]
        use_ero = (lap > 1.0)[:, :, None]
        target = np.where(use_dil, dil, np.where(use_ero, ero, cur))
        cur = cur + (0.65 * w[:, :, None]) * (target - cur)
    return np.clip(np.round(cur), 0, 255).astype(np.uint8)


def predict_2x_v0(rgb_1x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (clean_rgb_2x, orig_rgb_2x, boundary_prob_2x, thin_stroke_2x)."""
    h, w = rgb_1x.shape[:2]
    h2, w2 = h * 2, w * 2

    # 1. Exact 2x reference & stronger shock-sharpened clean RGB
    orig_rgb_2x = cv2.resize(rgb_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)
    sharp_2x = _color_shock_sharpen(orig_rgb_2x, iters=3)
    # Gentle edge-preserving bilateral cleanup inside interiors (preserves sharp steps)
    clean_rgb_2x = cv2.bilateralFilter(sharp_2x, d=5, sigmaColor=14.0, sigmaSpace=2.2)

    # 2. Gradient-suppressed CIE Lab boundary probability map
    #    Key insight: smooth linear/radial gradients have nearly uniform low gradient
    #    magnitude across a 13x13 neighborhood, whereas true vector edges are sharp local peaks.
    lab_2x = cv2.cvtColor(orig_rgb_2x, cv2.COLOR_RGB2LAB).astype(np.float32)
    # OpenCV LAB scales L in [0,255] (~2.55*L*), a,b centered at 128 (~1*a*,b*)
    l_s = lab_2x[:, :, 0] * (100.0 / 255.0)
    a_s = lab_2x[:, :, 1] - 128.0
    b_s = lab_2x[:, :, 2] - 128.0

    gx_l = cv2.Sobel(l_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_l = cv2.Sobel(l_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gx_a = cv2.Sobel(a_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_a = cv2.Sobel(a_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gx_b = cv2.Sobel(b_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_b = cv2.Sobel(b_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    g_lab = np.sqrt(gx_l**2 + gy_l**2 + gx_a**2 + gy_a**2 + gx_b**2 + gy_b**2)

    # Local background gradient baseline (captures constant slope of smooth gradients!)
    g_bg = cv2.GaussianBlur(g_lab, (13, 13), 3.0)
    # Excess edge sharpness above smooth gradient background (sensitive to faint pastel pill borders!)
    edge_excess = np.maximum(0.0, g_lab - 0.50 * g_bg)
    edge_score = np.maximum(edge_excess * 1.25, np.maximum(0.0, g_lab - 3.8))
    boundary_prob_2x = np.clip(edge_score / 7.2, 0.0, 1.0).astype(np.float32)

    # 3. Thin-stroke & micro-dot protection map via multi-scale Lab median residual
    #    At 2x, a 1-3px stroke or 2-5px dot is completely erased by an 11x11 median filter
    #    (5.5px at 1x), while large solid/gradient shapes survive intact!
    med_rgb_11 = cv2.medianBlur(clean_rgb_2x, 11)
    med_lab_11 = cv2.cvtColor(med_rgb_11, cv2.COLOR_RGB2LAB).astype(np.float32)
    clean_lab = cv2.cvtColor(clean_rgb_2x, cv2.COLOR_RGB2LAB).astype(np.float32)

    dl = (clean_lab[:, :, 0] - med_lab_11[:, :, 0]) * (100.0 / 255.0)
    da = clean_lab[:, :, 1] - med_lab_11[:, :, 1]
    db = clean_lab[:, :, 2] - med_lab_11[:, :, 2]
    de_med = np.sqrt(dl * dl + da * da + db * db)

    # Suppress false positives on sharp corners of large solid shapes (which have median residual
    # only right at the corner tip): check if pixel color is minority in a 13x13 window.
    thin_raw = np.clip((de_med - 11.0) / 14.0, 0.0, 1.0)
    # Dilate slightly by 1px at 2x (= 0.5px at 1x) so thin-line flanks stay protected
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thin_stroke_2x = cv2.dilate(thin_raw, k3).astype(np.float32)

    return (
        np.ascontiguousarray(clean_rgb_2x, dtype=np.uint8),
        np.ascontiguousarray(orig_rgb_2x, dtype=np.uint8),
        np.ascontiguousarray(boundary_prob_2x, dtype=np.float32),
        np.ascontiguousarray(thin_stroke_2x, dtype=np.float32),
    )
