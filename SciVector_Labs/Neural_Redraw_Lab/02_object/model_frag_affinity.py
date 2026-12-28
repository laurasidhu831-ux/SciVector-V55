#!/usr/bin/env python3
"""Stage B: Local Fragment Ownership & Affinity Graph Neural Network (`FragmentAffinityGNN`).

Fuses Stage A neural outputs (`object_embed` 8D unit vectors, `true_obj_boundary`,
`internal_mat_boundary`, `shading_grad_mask`, `thin_stroke`, `embed_cue`) with CIE Lab
color/gradient continuity and region geometry/containment/shared-edge features over the
Region Adjacency Graph (RAG).

Predicts TWO strictly symmetric (order-invariant) probabilities per adjacent fragment pair `(u, v)`:
  1. `p_same_region`: same parent object AND same continuous shading body -> safe for exact
                      geometric union & smooth gradient consolidation.
  2. `p_same_object`: same parent semantic object (including nuclei/organs/multi-band lobes) ->
                      guides semantic `<g class="nrl-obj">` SVG object grouping.

Guarantees 100% exact train/inference feature parity between `train_frag_affinity.py` and
`apply_object_grouping.py`.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "log_area",
    "circularity",
    "aspect_ratio",
    "L_mean",
    "a_mean",
    "b_mean",
    "L_std",
    "chroma_mean",
    "shg_mean",
    "tb_perim_mean",
    "ib_perim_mean",
    "thin_mean",
    "emb_coherence",
    "sobel_int_mean",
)

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    # Stage A Object Embedding & Neural Boundary Signals (16)
    "emb_cos_mean",
    "emb_cos_dist",
    "emb_seam_cos_mean",
    "emb_seam_cos_p15",
    "emb_var_min",
    "emb_var_max",
    "emb_cue_seam_mean",
    "emb_cue_seam_p80",
    "tb_seam_mean",
    "tb_seam_p80",
    "tb_seam_max",
    "ib_seam_mean",
    "ib_seam_p80",
    "shg_seam_mean",
    "shg_interior_min",
    "thin_seam_mean",
    # CIE Lab Color, Shading Ramp & Sharpness Continuity (17)
    "dE_interior",
    "dL_interior",
    "dab_interior",
    "dE_seam",
    "dL_seam",
    "dab_seam",
    "seam_to_interior_ratio",
    "hue_cos_ab",
    "chroma_ratio",
    "grad_L_cos",
    "grad_Lab_cos",
    "seam_linear_extrap_err",
    "sobel_seam_mean",
    "sobel_seam_p80",
    "dark_valley_on_seam",
    "bright_ridge_on_seam",
    "dark_deficit_of_smaller",
    # Geometry, Containment & Shared-Edge Proportions (9)
    "log_area_min",
    "log_area_max",
    "area_ratio",
    "shared_edge_ratio_small",
    "shared_edge_ratio_large",
    "is_nested_flag",
    "shared_edge_straightness",
    "outer_contour_collinearity",
    "small_circularity",
)

NODE_DIM = len(NODE_FEATURE_NAMES)  # 14
EDGE_DIM = len(EDGE_FEATURE_NAMES)  # 42

_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _downsample_2x_to_1x_max(arr_2x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Preserve thin 1-2px boundary peaks when aligning 2x neural maps to 1x SVG coordinates."""
    h2, w2 = arr_2x.shape[:2]
    if h2 == target_h and w2 == target_w:
        return np.ascontiguousarray(arr_2x, dtype=np.float32)
    if h2 == target_h * 2 and w2 == target_w * 2:
        a = arr_2x.astype(np.float32).reshape(target_h, 2, target_w, 2)
        return np.ascontiguousarray(a.max(axis=(1, 3)), dtype=np.float32)
    return cv2.resize(arr_2x.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA)


def _downsample_2x_to_1x_mean(arr_2x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h2, w2 = arr_2x.shape[:2]
    if h2 == target_h and w2 == target_w:
        return np.ascontiguousarray(arr_2x, dtype=np.float32)
    if h2 == target_h * 2 and w2 == target_w * 2:
        if arr_2x.ndim == 2:
            return np.ascontiguousarray(
                arr_2x.astype(np.float32).reshape(target_h, 2, target_w, 2).mean(axis=(1, 3)),
                dtype=np.float32,
            )
        c = arr_2x.shape[2]
        return np.ascontiguousarray(
            arr_2x.astype(np.float32).reshape(target_h, 2, target_w, 2, c).mean(axis=(1, 3)),
            dtype=np.float32,
        )
    return cv2.resize(arr_2x.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA)


class NeuralSceneCache:
    """Precomputed CIE Lab + Sobel + Stage A neural maps aligned to target `(H, W)` RAG coordinates."""

    def __init__(self, rgb: np.ndarray, stage_a_preds: dict[str, np.ndarray]) -> None:
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        self.rgb = rgb
        self.h, self.w = rgb.shape[:2]

        # CIE Lab float32: L in [0,100], a,b in [-128,127]
        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.lab = np.empty_like(lab_u8)
        self.lab[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
        self.lab[:, :, 1] = lab_u8[:, :, 1] - 128.0
        self.lab[:, :, 2] = lab_u8[:, :, 2] - 128.0

        # Mildly smoothed Lab gradients for stable ramp direction estimation
        lab_s = cv2.GaussianBlur(self.lab, (3, 3), 0.85)
        self.gx_L = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_L = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        self.gx_a = cv2.Sobel(lab_s[:, :, 1], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_a = cv2.Sobel(lab_s[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        self.gx_b = cv2.Sobel(lab_s[:, :, 2], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        self.gy_b = cv2.Sobel(lab_s[:, :, 2], cv2.CV_32F, 0, 1, ksize=3) * 0.125

        # Unsmoothed Sobel sharpness
        gx_L0 = cv2.Sobel(self.lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_L0 = cv2.Sobel(self.lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gx_a0 = cv2.Sobel(self.lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_a0 = cv2.Sobel(self.lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gx_b0 = cv2.Sobel(self.lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_b0 = cv2.Sobel(self.lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        self.sobel_lab = np.sqrt(
            gx_L0 * gx_L0 + gy_L0 * gy_L0 + gx_a0 * gx_a0 + gy_a0 * gy_a0 + gx_b0 * gx_b0 + gy_b0 * gy_b0
        )

        # Stage A neural maps aligned to (H, W)
        self.tb = _downsample_2x_to_1x_max(stage_a_preds["true_obj_boundary"], self.h, self.w)
        self.ib = _downsample_2x_to_1x_max(stage_a_preds["internal_mat_boundary"], self.h, self.w)
        self.shg = _downsample_2x_to_1x_mean(stage_a_preds["shading_grad_mask"], self.h, self.w)
        self.thin = _downsample_2x_to_1x_max(stage_a_preds["thin_stroke"], self.h, self.w)
        emb_raw = _downsample_2x_to_1x_mean(stage_a_preds["object_embed"], self.h, self.w)
        norms = np.linalg.norm(emb_raw, axis=2, keepdims=True)
        self.embed = np.ascontiguousarray(emb_raw / np.maximum(norms, 1e-6), dtype=np.float32)

        if "embed_cue" in stage_a_preds and stage_a_preds["embed_cue"] is not None:
            self.embed_cue = _downsample_2x_to_1x_max(stage_a_preds["embed_cue"], self.h, self.w)
        else:
            # Compute local cosine discontinuity directly from aligned unit embed
            er = np.pad(self.embed, ((0, 0), (0, 1), (0, 0)), mode="edge")[:, 1:, :]
            ed = np.pad(self.embed, ((0, 1), (0, 0), (0, 0)), mode="edge")[1:, :, :]
            cr = np.clip((self.embed * er).sum(axis=2), -1.0, 1.0)
            cd = np.clip((self.embed * ed).sum(axis=2), -1.0, 1.0)
            self.embed_cue = np.ascontiguousarray(0.5 * (1.0 - np.minimum(cr, cd)), dtype=np.float32)


def _fit_linear_plane_predict(
    ys: np.ndarray, xs: np.ndarray, vals: np.ndarray, q_ys: np.ndarray, q_xs: np.ndarray
) -> np.ndarray:
    n = ys.size
    if n < 6:
        return np.repeat(vals.mean(axis=0, keepdims=True), q_ys.size, axis=0)
    mx, my = float(xs.mean()), float(ys.mean())
    dx = (xs - mx).astype(np.float64)
    dy = (ys - my).astype(np.float64)
    A = np.stack([np.ones(n, dtype=np.float64), dx, dy], axis=1)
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


def _compute_outer_collinearity(m_small: np.ndarray, m_large: np.ndarray, seam_mask: np.ndarray) -> float:
    sy, sx = np.where(seam_mask)
    if sy.size < 4:
        return 0.0
    union_u8 = ((m_small | m_large) > 0).astype(np.uint8)
    eroded = cv2.erode(union_u8, _K3, iterations=1)
    outer_bnd = (union_u8 > 0) & (eroded == 0)
    touch = seam_mask & (cv2.dilate(outer_bnd.astype(np.uint8), _K3, iterations=1) > 0)
    ty, tx = np.where(touch)
    if ty.size < 2:
        return 0.0
    pts = np.stack([tx, ty], axis=1).astype(np.float32)
    c = pts.mean(axis=0)
    p0 = pts[int(np.argmax(((pts - c) ** 2).sum(axis=1)))]
    p1 = pts[int(np.argmax(((pts - p0) ** 2).sum(axis=1)))]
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
            cos_vals.append(float(-(vs[0] * vl[0] + vs[1] * vl[1]) / (ns * nl)))
    return float(np.mean(cos_vals)) if cos_vals else 0.0


def extract_node_features(
    cache: NeuralSceneCache,
    mask: np.ndarray,
    bbox_offset: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute 14-d invariant node vector + cached embedding centroid for a single region mask."""
    ox, oy = bbox_offset
    m = mask > 0
    area = int(m.sum())
    if area < 1:
        return np.zeros((NODE_DIM,), dtype=np.float32), {"mu_emb": np.zeros((8,), dtype=np.float32), "coherence": 0.0, "perim": 1.0, "circ": 0.0}

    mh, mw = m.shape
    lab_sub = cache.lab[oy : oy + mh, ox : ox + mw]
    emb_sub = cache.embed[oy : oy + mh, ox : ox + mw]
    shg_sub = cache.shg[oy : oy + mh, ox : ox + mw]
    tb_sub = cache.tb[oy : oy + mh, ox : ox + mw]
    ib_sub = cache.ib[oy : oy + mh, ox : ox + mw]
    thin_sub = cache.thin[oy : oy + mh, ox : ox + mw]
    sob_sub = cache.sobel_lab[oy : oy + mh, ox : ox + mw]

    m_u8 = m.astype(np.uint8)
    er = cv2.erode(m_u8, _K3, iterations=1) > 0
    perim_m = m & (~er)
    perim_px = max(1.0, float(perim_m.sum()))
    circ = min(1.0, float(4.0 * math.pi * area / (perim_px * perim_px)))
    ys, xs = np.where(m)
    bw = float(int(xs.max()) - int(xs.min()) + 1)
    bh = float(int(ys.max()) - int(ys.min()) + 1)
    aspect = min(bw, bh) / max(bw, bh, 1.0)

    lab_vals = lab_sub[m]
    L_mean, a_mean, b_mean = float(lab_vals[:, 0].mean()), float(lab_vals[:, 1].mean()), float(lab_vals[:, 2].mean())
    L_std = float(lab_vals[:, 0].std())
    chroma = float(math.hypot(a_mean, b_mean))

    emb_vals = emb_sub[m]
    mu_raw = emb_vals.mean(axis=0)
    mu_emb = (mu_raw / max(float(np.linalg.norm(mu_raw)), 1e-6)).astype(np.float32)
    coh = float(np.clip((emb_vals @ mu_emb).mean(), -1.0, 1.0))

    vec = np.array(
        [
            math.log1p(area) / 10.0,
            circ,
            aspect,
            L_mean / 100.0,
            a_mean / 128.0,
            b_mean / 128.0,
            min(L_std / 30.0, 2.0),
            chroma / 100.0,
            float(shg_sub[m].mean()),
            float(tb_sub[perim_m].mean()) if np.any(perim_m) else 0.0,
            float(ib_sub[perim_m].mean()) if np.any(perim_m) else 0.0,
            float(thin_sub[m].mean()),
            coh,
            min(float(sob_sub[m].mean()) / 20.0, 3.0),
        ],
        dtype=np.float32,
    )
    info = {"mu_emb": mu_emb, "coherence": coh, "perim": perim_px, "circ": circ, "area": area}
    return vec, info


def extract_edge_features(
    cache: NeuralSceneCache,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    bbox_offset: tuple[int, int] = (0, 0),
    is_nested_hint: bool = False,
) -> tuple[np.ndarray, dict[str, float]] | None:
    """Extract order-invariant 42-d edge feature vector for adjacent regions `(mask_a, mask_b)`.

    Returns `(feat_vec[EDGE_DIM], meta_dict)` or `None` if regions are degenerate / non-adjacent.
    """
    ox, oy = bbox_offset
    ma = mask_a > 0
    mb = mask_b > 0
    area_a, area_b = int(ma.sum()), int(mb.sum())
    if area_a < 4 or area_b < 4:
        return None

    # Canonical symmetry ordering: small -> ms, large -> ml
    if area_a < area_b:
        ms, ml, area_s, area_l = ma, mb, area_a, area_b
    elif area_b < area_a:
        ms, ml, area_s, area_l = mb, ma, area_b, area_a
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
    dil_l = cv2.dilate(ml_u8, _K3, iterations=1) > 0
    dil_s = cv2.dilate(ms_u8, _K3, iterations=1) > 0
    seam_s = ms & dil_l
    seam_l = ml & dil_s
    seam_all = seam_s | seam_l
    if int(seam_s.sum()) < 2 or int(seam_l.sum()) < 2:
        # Try 5x5 dilation in case of slight 1px gap on nested/painter-order paths
        dil_l = cv2.dilate(ml_u8, _K5, iterations=1) > 0
        dil_s = cv2.dilate(ms_u8, _K5, iterations=1) > 0
        seam_s = ms & dil_l
        seam_l = ml & dil_s
        seam_all = seam_s | seam_l
        if int(seam_s.sum()) < 2 or int(seam_l.sum()) < 2:
            return None

    mh, mw = ms.shape
    lab_c = cache.lab[oy : oy + mh, ox : ox + mw]
    emb_c = cache.embed[oy : oy + mh, ox : ox + mw]
    cue_c = cache.embed_cue[oy : oy + mh, ox : ox + mw]
    tb_c = cache.tb[oy : oy + mh, ox : ox + mw]
    ib_c = cache.ib[oy : oy + mh, ox : ox + mw]
    shg_c = cache.shg[oy : oy + mh, ox : ox + mw]
    thin_c = cache.thin[oy : oy + mh, ox : ox + mw]
    sob_c = cache.sobel_lab[oy : oy + mh, ox : ox + mw]

    # --- 1) Stage A Object Embedding & Neural Boundary Features (16) ---
    es = emb_c[ms]
    el = emb_c[ml]
    mu_s = es.mean(axis=0)
    mu_s = mu_s / max(float(np.linalg.norm(mu_s)), 1e-6)
    mu_l = el.mean(axis=0)
    mu_l = mu_l / max(float(np.linalg.norm(mu_l)), 1e-6)
    emb_cos_mean = float(np.clip(np.dot(mu_s, mu_l), -1.0, 1.0))
    emb_cos_dist = 1.0 - emb_cos_mean

    # Near-seam embedding comparison (matches local pixels across seam cleanly!)
    es_seam = emb_c[seam_s]
    el_seam = emb_c[seam_l]
    mu_ss = es_seam.mean(axis=0)
    mu_ss /= max(float(np.linalg.norm(mu_ss)), 1e-6)
    mu_sl = el_seam.mean(axis=0)
    mu_sl /= max(float(np.linalg.norm(mu_sl)), 1e-6)
    # Pair each seam_s pixel with its nearest seam_l pixel (subsampled up to 64 pts for O(1) speed)
    sys_, sxs_ = np.where(seam_s)
    syl_, sxl_ = np.where(seam_l)
    if sys_.size > 64:
        idx_s = np.linspace(0, sys_.size - 1, 64, dtype=np.int32)
        sys_, sxs_, es_sub = sys_[idx_s], sxs_[idx_s], es_seam[idx_s]
    else:
        es_sub = es_seam
    if syl_.size > 64:
        idx_l = np.linspace(0, syl_.size - 1, 64, dtype=np.int32)
        syl_, sxl_, el_sub = syl_[idx_l], sxl_[idx_l], el_seam[idx_l]
    else:
        el_sub = el_seam
    d2 = (sys_[:, None] - syl_[None, :]) ** 2 + (sxs_[:, None] - sxl_[None, :]) ** 2
    nn_idx = np.argmin(d2, axis=1)
    pair_cos = np.clip((es_sub * el_sub[nn_idx]).sum(axis=1), -1.0, 1.0)
    emb_seam_cos_mean = float(0.5 * np.dot(mu_ss, mu_sl) + 0.5 * float(pair_cos.mean()))
    emb_seam_cos_p15 = float(np.percentile(pair_cos, 15))

    var_s = max(0.0, 1.0 - float(np.clip((es @ mu_s).mean(), -1.0, 1.0)))
    var_l = max(0.0, 1.0 - float(np.clip((el @ mu_l).mean(), -1.0, 1.0)))
    emb_var_min, emb_var_max = min(var_s, var_l), max(var_s, var_l)

    # Dilate seam 1px to ensure we catch 1px neural boundary peak sitting right between masks
    seam_band = cv2.dilate(seam_all.astype(np.uint8), _K3, iterations=1) > 0
    cue_s = cue_c[seam_band]
    tb_s = tb_c[seam_band]
    ib_s = ib_c[seam_band]
    shg_s = shg_c[seam_band]
    thin_s = thin_c[seam_band]

    emb_cue_seam_mean = float(cue_s.mean())
    emb_cue_seam_p80 = float(np.percentile(cue_s, 80))
    tb_seam_mean = float(tb_s.mean())
    tb_seam_p80 = float(np.percentile(tb_s, 80))
    tb_seam_max = float(tb_s.max())
    ib_seam_mean = float(ib_s.mean())
    ib_seam_p80 = float(np.percentile(ib_s, 80))
    shg_seam_mean = float(shg_s.mean())
    shg_interior_min = float(min(shg_c[ms].mean(), shg_c[ml].mean()))
    thin_seam_mean = float(thin_s.mean())

    # --- 2) CIE Lab Color, Shading Ramp & Sharpness Continuity (17) ---
    # Interior (eroded when possible so AA edges don't pollute color means)
    ms_in = cv2.erode(ms_u8, _K3, iterations=1) > 0
    ml_in = cv2.erode(ml_u8, _K3, iterations=1) > 0
    ms_use = ms_in if int(ms_in.sum()) >= 4 else ms
    ml_use = ml_in if int(ml_in.sum()) >= 4 else ml

    lab_s_int = lab_c[ms_use].mean(axis=0)
    lab_l_int = lab_c[ml_use].mean(axis=0)
    dL_int = abs(float(lab_s_int[0] - lab_l_int[0]))
    dab_int = float(math.hypot(float(lab_s_int[1] - lab_l_int[1]), float(lab_s_int[2] - lab_l_int[2])))
    dE_int = float(math.sqrt(dL_int * dL_int + dab_int * dab_int))

    # Near-seam (1-2px inside each side)
    band_s = ms & (cv2.dilate(ml_u8, _K5, iterations=1) > 0)
    band_l = ml & (cv2.dilate(ms_u8, _K5, iterations=1) > 0)
    lab_s_sm = lab_c[band_s].mean(axis=0) if np.any(band_s) else lab_s_int
    lab_l_sm = lab_c[band_l].mean(axis=0) if np.any(band_l) else lab_l_int
    dL_seam = abs(float(lab_s_sm[0] - lab_l_sm[0]))
    dab_seam = float(math.hypot(float(lab_s_sm[1] - lab_l_sm[1]), float(lab_s_sm[2] - lab_l_sm[2])))
    dE_seam = float(math.sqrt(dL_seam * dL_seam + dab_seam * dab_seam))
    seam_to_int = dE_seam / (dE_int + 2.0)

    cs = math.hypot(float(lab_s_int[1]), float(lab_s_int[2]))
    cl = math.hypot(float(lab_l_int[1]), float(lab_l_int[2]))
    if cs > 3.0 and cl > 3.0:
        hue_cos = float((lab_s_int[1] * lab_l_int[1] + lab_s_int[2] * lab_l_int[2]) / (cs * cl))
    else:
        hue_cos = 1.0
    chroma_ratio = min(cs, cl) / max(cs, cl, 1.0)

    # Gradient continuity across seam
    gxs_L = float(cache.gx_L[oy : oy + mh, ox : ox + mw][ms_use].mean())
    gys_L = float(cache.gy_L[oy : oy + mh, ox : ox + mw][ms_use].mean())
    gxl_L = float(cache.gx_L[oy : oy + mh, ox : ox + mw][ml_use].mean())
    gyl_L = float(cache.gy_L[oy : oy + mh, ox : ox + mw][ml_use].mean())
    ns_L = math.hypot(gxs_L, gys_L)
    nl_L = math.hypot(gxl_L, gyl_L)
    grad_L_cos = float((gxs_L * gxl_L + gys_L * gyl_L) / (ns_L * nl_L)) if (ns_L > 0.15 and nl_L > 0.15) else 0.0

    vs_6 = np.array(
        [
            gxs_L,
            gys_L,
            float(cache.gx_a[oy : oy + mh, ox : ox + mw][ms_use].mean()),
            float(cache.gy_a[oy : oy + mh, ox : ox + mw][ms_use].mean()),
            float(cache.gx_b[oy : oy + mh, ox : ox + mw][ms_use].mean()),
            float(cache.gy_b[oy : oy + mh, ox : ox + mw][ms_use].mean()),
        ],
        dtype=np.float64,
    )
    vl_6 = np.array(
        [
            gxl_L,
            gyl_L,
            float(cache.gx_a[oy : oy + mh, ox : ox + mw][ml_use].mean()),
            float(cache.gy_a[oy : oy + mh, ox : ox + mw][ml_use].mean()),
            float(cache.gx_b[oy : oy + mh, ox : ox + mw][ml_use].mean()),
            float(cache.gy_b[oy : oy + mh, ox : ox + mw][ml_use].mean()),
        ],
        dtype=np.float64,
    )
    n6s, n6l = float(np.linalg.norm(vs_6)), float(np.linalg.norm(vl_6))
    grad_Lab_cos = float(np.dot(vs_6, vl_6) / (n6s * n6l)) if (n6s > 0.2 and n6l > 0.2) else 0.0

    # Linear-plane extrapolation error across the shared seam
    q_ys, q_xs = np.where(seam_all)
    if q_ys.size > 48:
        q_idx = np.linspace(0, q_ys.size - 1, 48, dtype=np.int32)
        q_ys, q_xs = q_ys[q_idx], q_xs[q_idx]
    ys_s, xs_s = np.where(ms_use)
    ys_l, xs_l = np.where(ml_use)
    if ys_s.size > 160:
        s_idx = np.linspace(0, ys_s.size - 1, 160, dtype=np.int32)
        ys_s, xs_s = ys_s[s_idx], xs_s[s_idx]
    if ys_l.size > 160:
        l_idx = np.linspace(0, ys_l.size - 1, 160, dtype=np.int32)
        ys_l, xs_l = ys_l[l_idx], xs_l[l_idx]
    pred_s = _fit_linear_plane_predict(ys_s, xs_s, lab_c[ys_s, xs_s], q_ys, q_xs)
    pred_l = _fit_linear_plane_predict(ys_l, xs_l, lab_c[ys_l, xs_l], q_ys, q_xs)
    seam_extrap_err = float(np.linalg.norm(pred_s - pred_l, axis=1).mean())

    sob_seam_vals = sob_c[seam_all]
    sobel_seam_mean = float(sob_seam_vals.mean())
    sobel_seam_p80 = float(np.percentile(sob_seam_vals, 80))

    L_seam = lab_c[:, :, 0][seam_all]
    min_side_L = min(float(lab_s_sm[0]), float(lab_l_sm[0]))
    max_side_L = max(float(lab_s_sm[0]), float(lab_l_sm[0]))
    dark_valley = max(0.0, min_side_L - float(np.percentile(L_seam, 20)))
    bright_ridge = max(0.0, float(np.percentile(L_seam, 80)) - max_side_L)
    dark_deficit_smaller = float(lab_l_sm[0] - lab_s_int[0])

    # --- 3) Geometry, Containment & Shared-Edge Ratios (9) ---
    perim_s = max(1.0, float((ms & (~ms_in)).sum()))
    perim_l = max(1.0, float((ml & (~ml_in)).sum()))
    shared_ratio_s = min(1.0, float(seam_s.sum()) / perim_s)
    shared_ratio_l = min(1.0, float(seam_l.sum()) / perim_l)
    is_nested = 1.0 if (is_nested_hint or shared_ratio_s >= 0.72) else 0.0

    # Shared edge straightness (chord / arc length)
    ay, ax = np.where(seam_s)
    if ay.size >= 3:
        pts_a = np.stack([ax, ay], axis=1).astype(np.float32)
        c_a = pts_a.mean(axis=0)
        ep0 = pts_a[int(np.argmax(((pts_a - c_a) ** 2).sum(axis=1)))]
        ep1 = pts_a[int(np.argmax(((pts_a - ep0) ** 2).sum(axis=1)))]
        chord = float(np.hypot(ep1[0] - ep0[0], ep1[1] - ep0[1]))
        straightness = min(1.0, chord / max(1.0, float(ay.size)))
    else:
        straightness = 1.0

    collinearity = _compute_outer_collinearity(ms, ml, seam_all)
    small_circ = min(1.0, float(4.0 * math.pi * area_s / (perim_s * perim_s)))

    feat = np.array(
        [
            emb_cos_mean,
            emb_cos_dist,
            emb_seam_cos_mean,
            emb_seam_cos_p15,
            emb_var_min,
            emb_var_max,
            emb_cue_seam_mean,
            emb_cue_seam_p80,
            tb_seam_mean,
            tb_seam_p80,
            tb_seam_max,
            ib_seam_mean,
            ib_seam_p80,
            shg_seam_mean,
            shg_interior_min,
            thin_seam_mean,
            dE_int,
            dL_int,
            dab_int,
            dE_seam,
            dL_seam,
            dab_seam,
            seam_to_int,
            hue_cos,
            chroma_ratio,
            grad_L_cos,
            grad_Lab_cos,
            seam_extrap_err,
            sobel_seam_mean,
            sobel_seam_p80,
            dark_valley,
            bright_ridge,
            dark_deficit_smaller,
            math.log1p(area_s),
            math.log1p(area_l),
            float(area_s) / max(1.0, float(area_l)),
            shared_ratio_s,
            shared_ratio_l,
            is_nested,
            straightness,
            collinearity,
            small_circ,
        ],
        dtype=np.float32,
    )
    meta = {
        "emb_cos_mean": emb_cos_mean,
        "emb_seam_cos_mean": emb_seam_cos_mean,
        "tb_seam_mean": tb_seam_mean,
        "tb_seam_p80": tb_seam_p80,
        "ib_seam_mean": ib_seam_mean,
        "ib_seam_p80": ib_seam_p80,
        "shg_seam_mean": shg_seam_mean,
        "thin_seam_mean": thin_seam_mean,
        "dE_seam": dE_seam,
        "dab_seam": dab_seam,
        "sobel_seam_mean": sobel_seam_mean,
        "dark_valley": dark_valley,
        "bright_ridge": bright_ridge,
        "dark_deficit_smaller": dark_deficit_smaller,
        "shared_ratio_small": shared_ratio_s,
    }
    return feat, meta


# ---------------------------------------------------------------------------
# Lightweight 2-Layer Edge-Conditioned Message-Passing GNN
# ---------------------------------------------------------------------------
class EdgeNodeMPLayer(nn.Module):
    """Symmetric edge-node message passing layer over arbitrary Region Adjacency Graphs."""

    def __init__(self, node_h: int = 64, edge_h: int = 96, dropout: float = 0.10) -> None:
        super().__init__()
        self.edge_upd = nn.Sequential(
            nn.Linear(edge_h + node_h * 2, edge_h),
            nn.LayerNorm(edge_h),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(edge_h, edge_h),
        )
        self.msg_proj = nn.Sequential(
            nn.Linear(edge_h + node_h, node_h),
            nn.SiLU(inplace=True),
        )
        self.msg_gate = nn.Linear(edge_h, 1)
        self.node_upd = nn.Sequential(
            nn.Linear(node_h * 2, node_h),
            nn.LayerNorm(node_h),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(node_h, node_h),
        )

    def forward(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return h_node, h_edge
        u, v = edge_index[0], edge_index[1]
        hu, hv = h_node[u], h_node[v]

        # Symmetric edge update (invariant to u <-> v swap!)
        e_in = torch.cat([h_edge, hu + hv, torch.abs(hu - hv)], dim=-1)
        h_edge_new = h_edge + 0.5 * self.edge_upd(e_in)

        # Gated bidirectional message aggregation to nodes
        gate = torch.sigmoid(self.msg_gate(h_edge_new))  # [E, 1]
        msg_v_to_u = self.msg_proj(torch.cat([h_edge_new, hv], dim=-1)) * gate
        msg_u_to_v = self.msg_proj(torch.cat([h_edge_new, hu], dim=-1)) * gate

        n_nodes = h_node.shape[0]
        agg = torch.zeros_like(h_node)
        deg = torch.zeros((n_nodes, 1), device=h_node.device, dtype=h_node.dtype)
        agg.index_add_(0, u, msg_v_to_u)
        agg.index_add_(0, v, msg_u_to_v)
        deg.index_add_(0, u, gate)
        deg.index_add_(0, v, gate)
        agg = agg / (deg + 1e-4)

        h_node_new = h_node + 0.5 * self.node_upd(torch.cat([h_node, agg], dim=-1))
        return h_node_new, h_edge_new


class FragmentAffinityGNN(nn.Module):
    """2-Layer Edge-Conditioned GNN predicting `(logit_same_region, logit_same_object)` per RAG edge."""

    ARCH_NAME = "FragmentAffinityGNN"

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        node_h: int = 64,
        edge_h: int = 96,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.node_h = int(node_h)
        self.edge_h = int(edge_h)

        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, node_h),
            nn.LayerNorm(node_h),
            nn.SiLU(inplace=True),
            nn.Linear(node_h, node_h),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, edge_h),
            nn.LayerNorm(edge_h),
            nn.SiLU(inplace=True),
            nn.Linear(edge_h, edge_h),
        )
        self.layer1 = EdgeNodeMPLayer(node_h=node_h, edge_h=edge_h, dropout=dropout)
        self.layer2 = EdgeNodeMPLayer(node_h=node_h, edge_h=edge_h, dropout=dropout)

        # Dual-head classifier with direct skip from initial edge encoding
        self.head = nn.Sequential(
            nn.Linear(edge_h * 2 + node_h * 2, edge_h),
            nn.LayerNorm(edge_h),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(edge_h, 2),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits `[E, 2]`: col 0 = `same_region` (merge-safe), col 1 = `same_object` (group)."""
        if edge_index.numel() == 0:
            return torch.zeros((0, 2), device=node_x.device, dtype=node_x.dtype)
        h_n = self.node_enc(node_x)
        h_e0 = self.edge_enc(edge_x)
        h_n, h_e = self.layer1(h_n, h_e0, edge_index)
        h_n, h_e = self.layer2(h_n, h_e, edge_index)

        u, v = edge_index[0], edge_index[1]
        hu, hv = h_n[u], h_n[v]
        out_in = torch.cat([h_e, h_e0, hu + hv, torch.abs(hu - hv)], dim=-1)
        return self.head(out_in)


if __name__ == "__main__":
    m = FragmentAffinityGNN().eval()
    n_p = sum(p.numel() for p in m.parameters())
    nx = torch.randn(20, NODE_DIM)
    ex = torch.randn(45, EDGE_DIM)
    ei = torch.randint(0, 20, (2, 45))
    with torch.no_grad():
        out = m(nx, ex, ei)
        out_swap = m(nx, ex, ei.flip(0))
    diff = float((out - out_swap).abs().max().item())
    print(f"FragmentAffinityGNN: {n_p/1e3:.1f}K params | out={tuple(out.shape)} | swap_max_diff={diff:.2e}")
