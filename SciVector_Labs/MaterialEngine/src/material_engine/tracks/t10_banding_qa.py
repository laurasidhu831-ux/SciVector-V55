"""Track 10: Banding Detection, 6-Defect QA Auditing & Independent Aesthetic Evaluator.

Physics- and perception-grounded quality engine designed to defeat raw-MAE traps
(posterized rings, zebra banding, stained-glass hard cuts, fragmented specular
highlights, whitewashed pastel backgrounds, dark-dip / swallowed-core shadow
contamination, and vanished low-contrast translucent objects) while enforcing
pure SVG 1.1 Adobe Illustrator editability.

Public API:
- evaluate_reconstruction(orig_rgb, rendered_rgb, svg_text, regions=None, roi=None) -> QualityReport
- detect_region_defects(orig_patch, ren_patch, mask, pure_mask) -> RegionDefectReport
- score_candidate_pareto(orig_patch, ren_patch, mask, pure_mask, cand) -> float
- evaluate_candidate_pareto(orig_patch, ren_patch, mask, pure_mask, cand) -> tuple[float, RegionDefectReport]
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np

from ..color import hex_to_rgb, rgb_to_oklab
from ..svg_io import audit_svg_illustrator_compliance
from ..types import (
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialRegion,
    QualityReport,
    RadialGradientSpec,
    RegionDefectReport,
    SvgPaint,
)

# ---------------------------------------------------------------------------
# Color-Space & Derivative Primitives
# ---------------------------------------------------------------------------


def _ensure_rgb_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {a.shape}")
    if a.shape[2] > 3:
        a = a[:, :, :3]
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(np.clip(np.round(a), 0, 255).astype(np.uint8))


# Precomputed float32 sRGB [0..255] -> linear [0..1] LUT for fast OKLab conversion
_SRGB_TO_LIN_LUT = np.array(
    [
        (c / 255.0) / 12.92 if (c / 255.0) <= 0.04045 else (((c / 255.0) + 0.055) / 1.055) ** 2.4
        for c in range(256)
    ],
    dtype=np.float32,
)


def _rgb_to_oklab100(rgb: np.ndarray) -> np.ndarray:
    """Fast LUT-accelerated OKLab scaled by 100 (L in [0, 100], perceptual units)."""
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        lin = _SRGB_TO_LIN_LUT[arr]
        r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
        l_ = np.cbrt(np.maximum(np.float32(0.0), np.float32(0.41222147) * r + np.float32(0.53633254) * g + np.float32(0.05144599) * b))
        m_ = np.cbrt(np.maximum(np.float32(0.0), np.float32(0.21190350) * r + np.float32(0.68069955) * g + np.float32(0.10739696) * b))
        s_ = np.cbrt(np.maximum(np.float32(0.0), np.float32(0.08830246) * r + np.float32(0.28171884) * g + np.float32(0.62997870) * b))
        L = (np.float32(0.21045426) * l_ + np.float32(0.79361779) * m_ - np.float32(0.00407205) * s_) * np.float32(100.0)
        a = (np.float32(1.97799850) * l_ - np.float32(2.42859221) * m_ + np.float32(0.45059371) * s_) * np.float32(100.0)
        b_ = (np.float32(0.02590404) * l_ + np.float32(0.78277177) * m_ - np.float32(0.80867577) * s_) * np.float32(100.0)
        return np.stack([L, a, b_], axis=-1)
    return (rgb_to_oklab(arr) * 100.0).astype(np.float32)


def _rgb_to_cielab_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Standard CIELAB float32 with L* in [0, 100], a*, b* in [-128, 127]."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def _vector_grad_mag(field: np.ndarray, sigma: float = 0.0) -> np.ndarray:
    """Normalized Sobel vector gradient magnitude (unit ramp => magnitude 1.0)."""
    arr = cv2.GaussianBlur(field, (0, 0), sigma) if sigma > 0.0 else field
    g2 = np.zeros(arr.shape[:2], dtype=np.float32)
    for c in range(arr.shape[2]):
        gx = cv2.Sobel(arr[:, :, c], cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(arr[:, :, c], cv2.CV_32F, 0, 1, ksize=3) * 0.125
        g2 += gx * gx + gy * gy
    return np.sqrt(np.maximum(0.0, g2))


def _max_1px_step(field: np.ndarray) -> np.ndarray:
    """Maximum 4-neighbor 1-pixel Euclidean jump at every pixel (fast float32)."""
    h, w = field.shape[:2]
    out2 = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        d = field[:, 1:] - field[:, :-1]
        dx2 = d[:, :, 0] * d[:, :, 0] + d[:, :, 1] * d[:, :, 1] + d[:, :, 2] * d[:, :, 2]
        np.maximum(out2[:, :-1], dx2, out=out2[:, :-1])
        np.maximum(out2[:, 1:], dx2, out=out2[:, 1:])
    if h > 1:
        d = field[1:, :] - field[:-1, :]
        dy2 = d[:, :, 0] * d[:, :, 0] + d[:, :, 1] * d[:, :, 1] + d[:, :, 2] * d[:, :, 2]
        np.maximum(out2[:-1, :], dy2, out=out2[:-1, :])
        np.maximum(out2[1:, :], dy2, out=out2[1:, :])
    return np.sqrt(out2)


def _ssim_rgb(ref_u8: np.ndarray, ren_u8: np.ndarray) -> float:
    """Gaussian-window RGB SSIM matching Artisan II methodology (fast float32)."""
    h, w = ref_u8.shape[:2]
    if min(h, w) < 7:
        diff = np.mean(np.abs(ref_u8.astype(np.float32) - ren_u8.astype(np.float32)))
        return float(max(0.0, 1.0 - diff / 255.0))
    c1 = np.float32((0.01 * 255.0) ** 2)
    c2 = np.float32((0.03 * 255.0) ** 2)
    k = 11 if min(h, w) >= 11 else (min(h, w) | 1)
    scores: list[float] = []
    for ch in range(3):
        x = ref_u8[:, :, ch].astype(np.float32)
        y = ren_u8[:, :, ch].astype(np.float32)
        mx = cv2.GaussianBlur(x, (k, k), 1.5)
        my = cv2.GaussianBlur(y, (k, k), 1.5)
        sx2 = np.maximum(np.float32(0.0), cv2.GaussianBlur(x * x, (k, k), 1.5) - mx * mx)
        sy2 = np.maximum(np.float32(0.0), cv2.GaussianBlur(y * y, (k, k), 1.5) - my * my)
        sxy = cv2.GaussianBlur(x * y, (k, k), 1.5) - mx * my
        num = (np.float32(2.0) * mx * my + c1) * (np.float32(2.0) * sxy + c2)
        den = (mx * mx + my * my + c1) * (sx2 + sy2 + c2)
        scores.append(float(np.mean(num / np.maximum(den, np.float32(1e-12)))))
    return float(np.clip(np.mean(scores), -1.0, 1.0))


def _edge24_edge96_mae(ref_u8: np.ndarray, ren_u8: np.ndarray) -> tuple[float, float]:
    """Artisan II strictly separated edge24_mae (raw Sobel>24) and edge96_mae (Sobel/4>24)."""
    diff = np.abs(ren_u8.astype(np.float32) - ref_u8.astype(np.float32))
    full_mae = float(np.mean(diff))
    r_gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(r_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r_gray, cv2.CV_32F, 0, 1, ksize=3)
    rmag_raw = np.hypot(gx, gy)
    e24 = rmag_raw > 24.0
    e96 = (rmag_raw * 0.25) > 24.0
    e24_mae = float(np.mean(diff[e24])) if np.any(e24) else full_mae
    e96_mae = float(np.mean(diff[e96])) if np.any(e96) else full_mae
    return e24_mae, e96_mae


def _shading_coherence(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    smooth_mask: np.ndarray,
) -> float:
    """Weighted cosine similarity cos(∇L_orig, ∇L_ren) inside smooth shaded zones.

    Penalizes flat/collapsed gradients (magnitude ~0 => contribution 0.0) and
    inverted shading directions (negative cosine).
    """
    if not np.any(smooth_mask):
        return 1.0
    lo = cv2.GaussianBlur(ok_orig[:, :, 0], (0, 0), 1.0)
    lr = cv2.GaussianBlur(ok_ren[:, :, 0], (0, 0), 1.0)
    gxo = cv2.Sobel(lo, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gyo = cv2.Sobel(lo, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gxr = cv2.Sobel(lr, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gyr = cv2.Sobel(lr, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    mo = np.hypot(gxo, gyo)
    mr = np.hypot(gxr, gyr)
    active = smooth_mask & (mo > 0.08)
    if not np.any(active):
        # Chromatic-only smooth gradient fallback (use full 3D OKLab gradient dot product)
        dot_c = np.zeros(ok_orig.shape[:2], dtype=np.float32)
        n_o2 = np.zeros(ok_orig.shape[:2], dtype=np.float32)
        n_r2 = np.zeros(ok_orig.shape[:2], dtype=np.float32)
        for c in range(3):
            ao = cv2.GaussianBlur(ok_orig[:, :, c], (0, 0), 1.0)
            ar = cv2.GaussianBlur(ok_ren[:, :, c], (0, 0), 1.0)
            xo, yo = cv2.Sobel(ao, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(ao, cv2.CV_32F, 0, 1, ksize=3) * 0.125
            xr, yr = cv2.Sobel(ar, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(ar, cv2.CV_32F, 0, 1, ksize=3) * 0.125
            dot_c += xo * xr + yo * yr
            n_o2 += xo * xo + yo * yo
            n_r2 += xr * xr + yr * yr
        mo3 = np.sqrt(n_o2)
        mr3 = np.sqrt(n_r2)
        act3 = smooth_mask & (mo3 > 0.08)
        if not np.any(act3):
            return 1.0
        cos3 = np.where(mr3[act3] > 0.03, dot_c[act3] / np.maximum(1e-5, mo3[act3] * mr3[act3]), 0.0)
        return float(np.clip(np.average(np.clip(cos3, -1.0, 1.0), weights=mo3[act3]), -1.0, 1.0))

    dot = gxo[active] * gxr[active] + gyo[active] * gyr[active]
    mr_a = mr[active]
    mo_a = mo[active]
    # Collapsed rendered gradient (<0.03 OKLab/px) yields 0.0 rather than random noise direction
    cos_v = np.where(mr_a > 0.03, dot / np.maximum(1e-5, mo_a * mr_a), 0.0)
    cos_v = np.clip(cos_v, -1.0, 1.0)
    return float(np.clip(np.average(cos_v, weights=mo_a), -1.0, 1.0))


# ---------------------------------------------------------------------------
# SVG Paint & Stop Auditing (Defect 5 Channel A + Editability)
# ---------------------------------------------------------------------------


def _parse_svg_color(val: str | None) -> tuple[int, int, int] | None:
    s = (val or "").strip().lower()
    if not s or s == "none":
        return None
    if s.startswith("#"):
        try:
            return hex_to_rgb(s)
        except ValueError:
            return None
    m = re.match(r"rgb\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", s)
    if m:
        return (
            int(min(255, max(0, round(float(m.group(1)))))),
            int(min(255, max(0, round(float(m.group(2)))))),
            int(min(255, max(0, round(float(m.group(3)))))),
        )
    named = {"white": (255, 255, 255), "black": (0, 0, 0)}
    return named.get(s)


def _audit_stop_sequence(stops: list[tuple[float, tuple[int, int, int]]]) -> tuple[int, float]:
    """Audit one sorted gradient stop list for non-physical dark dips & AA-bleed plunges."""
    if len(stops) < 3:
        return 0, 0.0
    ordered = sorted(stops, key=lambda t: t[0])
    offs = np.array([s[0] for s in ordered], dtype=np.float64)
    labs = rgb_to_oklab(np.array([s[1] for s in ordered], dtype=np.float64)) * 100.0

    dips = 0
    sev_sum = 0.0
    for k in range(1, len(ordered) - 1):
        span = max(offs[k + 1] - offs[k - 1], 1e-6)
        f = (offs[k] - offs[k - 1]) / span
        interp = labs[k - 1] * (1.0 - f) + labs[k + 1] * f
        dip_min = min(labs[k - 1, 0], labs[k + 1, 0]) - labs[k, 0]
        dip_interp = interp[0] - labs[k, 0]
        chroma_spike = float(np.linalg.norm(labs[k] - interp))
        nbr_dist = float(np.linalg.norm(labs[k - 1] - labs[k + 1]))
        if (dip_min >= 5.5 and dip_interp >= 7.0) or (
            chroma_spike >= 9.0 and nbr_dist <= 16.0 and dip_interp >= 3.0
        ):
            dips += 1
            sev_sum += max(dip_interp, chroma_spike) / 15.0

    # End-stop narrow dark AA bleed plunge
    if (offs[1] - offs[0]) <= 0.08 and (labs[1, 0] - labs[0, 0]) >= 12.0 and (labs[2, 0] - labs[1, 0]) <= 4.0:
        dips += 1
        sev_sum += (labs[1, 0] - labs[0, 0]) / 20.0
    if (offs[-1] - offs[-2]) <= 0.08 and (labs[-2, 0] - labs[-1, 0]) >= 12.0 and (labs[-3, 0] - labs[-2, 0]) <= 4.0:
        dips += 1
        sev_sum += (labs[-2, 0] - labs[-1, 0]) / 20.0
    return dips, float(sev_sum)


def audit_svg_gradient_stops(svg_text: str) -> dict[str, Any]:
    """Audit SVG <linearGradient>/<radialGradient> stops for dark dips, stop bloat, and focal safety."""
    if not svg_text or not svg_text.strip():
        return {
            "gradient_count": 0,
            "used_gradient_count": 0,
            "unused_gradient_count": 0,
            "dark_dip_stop_count": 0,
            "dark_dip_severity": 0.0,
            "mean_stops_per_grad": 0.0,
            "max_stops_per_grad": 0,
            "unsafe_focal_85_count": 0,
        }
    try:
        root = ET.fromstring(svg_text)
    except Exception:
        return {
            "gradient_count": 0,
            "used_gradient_count": 0,
            "unused_gradient_count": 0,
            "dark_dip_stop_count": 0,
            "dark_dip_severity": 0.0,
            "mean_stops_per_grad": 0.0,
            "max_stops_per_grad": 0,
            "unsafe_focal_85_count": 0,
        }

    used_ids = set(re.findall(r"url\(#([^)]+)\)", svg_text))
    total_grads = 0
    used_grads = 0
    dark_dips = 0
    sev_sum = 0.0
    stop_counts: list[int] = []
    unsafe_focal_85 = 0

    from ..svg_io import _extract_svg_viewport, resolve_radial_gradient_geometry

    viewport = _extract_svg_viewport(root)
    id_map = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("linearGradient", "radialGradient"):
            continue
        total_grads += 1
        gid = el.attrib.get("id", "")
        is_used = (not used_ids) or (not gid) or (gid in used_ids)
        if is_used:
            used_grads += 1

        if tag == "radialGradient":
            try:
                cx, cy, r, fx, fy = resolve_radial_gradient_geometry(el, id_map, viewport=viewport)
                if not all(math.isfinite(v) for v in (cx, cy, r, fx, fy)) or r <= 0.0 or math.hypot(fx - cx, fy - cy) > 0.85 * r + 1e-6:
                    unsafe_focal_85 += 1
            except ValueError:
                unsafe_focal_85 += 1

        stops: list[tuple[float, tuple[int, int, int]]] = []
        for ch in el:
            if ch.tag.split("}")[-1] != "stop":
                continue
            off_s = ch.attrib.get("offset", "0").strip()
            try:
                off = float(off_s[:-1]) / 100.0 if off_s.endswith("%") else float(off_s or 0.0)
            except ValueError:
                off = 0.0
            sc = ch.attrib.get("stop-color", "")
            if not sc:
                m = re.search(r"stop-color\s*:\s*([^;]+)", ch.attrib.get("style", ""))
                if m:
                    sc = m.group(1)
            rgb = _parse_svg_color(sc)
            if rgb is not None:
                stops.append((off, rgb))
        stop_counts.append(len(stops))
        if is_used and len(stops) >= 3:
            d, sv = _audit_stop_sequence(stops)
            dark_dips += d
            sev_sum += sv

    return {
        "gradient_count": total_grads,
        "used_gradient_count": used_grads,
        "unused_gradient_count": max(0, total_grads - used_grads),
        "dark_dip_stop_count": dark_dips,
        "dark_dip_severity": round(sev_sum, 4),
        "mean_stops_per_grad": round(float(np.mean(stop_counts)), 2) if stop_counts else 0.0,
        "max_stops_per_grad": max(stop_counts) if stop_counts else 0,
        "unsafe_focal_85_count": unsafe_focal_85,
    }


def audit_candidate_paints(cand: MaterialCandidate) -> dict[str, Any]:
    """Fast zero-XML paint audit directly on a MaterialCandidate for M5 inner loops."""
    paints: list[SvgPaint] = []
    if cand.base_fill is not None:
        paints.append(cand.base_fill)
    for prim in cand.overlays + cand.extra_unclipped:
        if prim.fill is not None:
            paints.append(prim.fill)
        if prim.stroke is not None:
            paints.append(prim.stroke)

    dark_dips = 0
    sev_sum = 0.0
    unsafe_focal = 0
    non_finite = 0
    total_stops = 0
    grad_count = 0

    for p in paints:
        if isinstance(p, (LinearGradientSpec, RadialGradientSpec)):
            grad_count += 1
            total_stops += len(p.stops)
            if isinstance(p, LinearGradientSpec):
                nums = (p.x1, p.y1, p.x2, p.y2)
            else:
                nums = (p.cx, p.cy, p.r, p.fx, p.fy)
                if p.r <= 0.0 or math.hypot(p.fx - p.cx, p.fy - p.cy) > 0.85 * p.r + 1e-3:
                    unsafe_focal += 1
            if any(not math.isfinite(v) for v in nums):
                non_finite += 1
            seq = [(float(s.offset), tuple(int(c) for c in s.color)) for s in p.stops]
            d, sv = _audit_stop_sequence(seq)
            dark_dips += d
            sev_sum += sv

    return {
        "gradient_count": grad_count,
        "total_stops": total_stops,
        "dark_dip_stop_count": dark_dips,
        "dark_dip_severity": round(sev_sum, 4),
        "unsafe_focal_count": unsafe_focal,
        "unsafe_focal_85_count": unsafe_focal,
        "non_finite_count": non_finite,
    }


# ---------------------------------------------------------------------------
# Defect 1: Hard Cuts (硬切)
# ---------------------------------------------------------------------------


def _detect_hard_cuts(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    go0: np.ndarray,
    gr0: np.ndarray,
    valid_mask: np.ndarray | None = None,
    region_mode: bool = False,
) -> tuple[float, int, dict[str, Any]]:
    """Detect false step discontinuities in rendered OKLab where original is smooth/flat."""
    h, w = go0.shape
    edge_k = 5 if (region_mode or min(h, w) < 80) else 7
    real_edge = cv2.dilate((go0 > 4.8).astype(np.uint8), np.ones((edge_k, edge_k), np.uint8)) > 0
    soft_orig = (~real_edge) & (go0 < 3.0)
    if valid_mask is not None:
        soft_orig = soft_orig & valid_mask

    soft_px = int(np.sum(soft_orig))
    if soft_px < 9:
        return 0.0, 0, {"hard_cut_px": 0, "soft_px": soft_px, "mean_jump": 0.0}

    step_o = _max_1px_step(ok_orig)
    step_r = _max_1px_step(ok_ren)

    # True false cliff: both Sobel gradient (0.5x of a 1px step) AND 1-pixel jump spike far above smooth orig
    cut_mask = (
        soft_orig
        & (gr0 > np.maximum(2.2 * go0, go0 + 1.35))
        & (step_r > np.maximum(2.2 * step_o, 2.2))
    )
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(cut_mask.astype(np.uint8), connectivity=8)
    min_ridge_px = 3 if region_mode else 5
    ridge_count = 0
    ridge_px = 0
    jump_sum = 0.0
    max_ridge_jump = 0.0
    excess_map = np.maximum(0.0, step_r - np.maximum(1.8 * step_o, 1.5))

    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < min_ridge_px:
            continue
        x, y, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        m = lbl[y : y + ch, x : x + cw] == cid
        mj = float(np.mean(excess_map[y : y + ch, x : x + cw][m]))
        ridge_count += 1
        ridge_px += area
        jump_sum += mj * area
        max_ridge_jump = max(max_ridge_jump, mj)

    if ridge_px == 0:
        return 0.0, 0, {"hard_cut_px": 0, "soft_px": soft_px, "mean_jump": 0.0}

    mean_jump = jump_sum / max(1, ridge_px)
    density = ridge_px / float(soft_px)
    # In region mode, a single interior seam bisecting a 100x100 patch has density ~0.01-0.02
    # In full-image mode, 0.2% severe hard-cut pixels across smooth regions is already glaring
    scale = 26.0 if region_mode else 120.0
    severity = density * scale * (0.4 + 0.16 * mean_jump)
    score = float(np.clip(1.0 - math.exp(-severity), 0.0, 1.0))
    return score, ridge_count, {
        "hard_cut_px": ridge_px,
        "soft_px": soft_px,
        "hard_cut_density": round(density, 6),
        "mean_jump": round(mean_jump, 3),
        "max_ridge_jump": round(max_ridge_jump, 3),
    }


# ---------------------------------------------------------------------------
# Defect 2: Color Banding / Zebra Banding (色带)
# ---------------------------------------------------------------------------


def _terrace_regime_energy(
    smooth: np.ndarray,
    go0: np.ndarray,
    go_ref: np.ndarray,
    gr0: np.ndarray,
    plat_thr: float,
    step_cond: np.ndarray,
    min_step_area: int,
) -> tuple[float, float, float, int, int, float]:
    """Topological Per-Terrace Mach-Band Energy (scale-invariant & Simpson-paradox-free).

    Identifies connected flat plateau components touching valid step ridges inside `smooth`,
    and sums `area_c * (0.40 + 0.50 * min(h_c, 5.0)) / N_smooth` per terrace component `c`
    where `h_c` is the mean Mach-band step jump along terrace `c`'s own boundary!
    """
    n_smooth = int(np.sum(smooth))
    if n_smooth < 16:
        return 0.0, 0.0, 0.0, 0, 0, 0.0

    plat = smooth & (gr0 < plat_thr)
    flatten_frac = float(np.sum(plat)) / float(n_smooth)
    step = smooth & step_cond

    ncc_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(step.astype(np.uint8), connectivity=8)
    clean_step = np.zeros_like(step, dtype=np.uint8)
    ridges = 0
    for cid in range(1, ncc_s):
        if int(st_s[cid, cv2.CC_STAT_AREA]) >= min_step_area:
            ridges += 1
            x, y, cw, ch = int(st_s[cid, 0]), int(st_s[cid, 1]), int(st_s[cid, 2]), int(st_s[cid, 3])
            clean_step[y : y + ch, x : x + cw] |= (lbl_s[y : y + ch, x : x + cw] == cid).astype(np.uint8)

    step_px = int(np.sum(clean_step > 0))
    if step_px == 0:
        return 0.0, 0.0, 0.0, 0, 0, flatten_frac

    exc_map = np.minimum(np.maximum(0.0, gr0 - 1.5 * np.maximum(go0, go_ref)), 5.0)
    # Propagate local step jump magnitude onto 5x5 contact halo around step ridges
    step_exc = np.where(clean_step > 0, exc_map, np.float32(0.0))
    step_touch_exc = cv2.dilate(step_exc, np.ones((5, 5), np.uint8))

    ncc_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plat.astype(np.uint8), connectivity=8)
    contact = (step_touch_exc > 0.0) & (lbl_p > 0)
    if not np.any(contact):
        step_energy = float(np.sum(step_exc[clean_step > 0])) / float(n_smooth)
        return 2.5 * step_energy, 0.0, step_energy, step_px, ridges, flatten_frac

    c_ids = lbl_p[contact]
    c_exc = step_touch_exc[contact]
    # Fast O(N) per-terrace mean boundary jump h_c via bincount
    sum_exc = np.bincount(c_ids, weights=c_exc, minlength=ncc_p)
    cnt_exc = np.bincount(c_ids, minlength=ncc_p)
    touching = np.where(cnt_exc > 0)[0]
    areas = st_p[touching, cv2.CC_STAT_AREA].astype(np.float64)
    h_c = sum_exc[touching] / np.maximum(cnt_exc[touching], 1.0)

    terr_frac = float(np.sum(areas)) / float(n_smooth)
    terr_energy = float(np.sum(areas * (0.40 + 0.55 * h_c))) / float(n_smooth)
    step_energy = float(np.sum(step_exc[clean_step > 0] * (0.5 + 0.5 * step_exc[clean_step > 0]))) / float(n_smooth)
    raw = terr_energy + 1.8 * step_energy
    return raw, terr_frac, step_energy, step_px, ridges, flatten_frac


def _detect_banding(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    go0: np.ndarray,
    gr0: np.ndarray,
    go4: np.ndarray,
    valid_mask: np.ndarray | None = None,
    region_mode: bool = False,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Multi-scale topological Mach-band / terrace quantization & zebra banding detector.

    Detects BOTH:
      (a) Standard smooth-shading posterization rings (VAI on 1.1/3.1/4.1/5.1), and
      (b) Wide-span gentle-gradient zebra banding on fading arrows.
    Returns (banding_index in [0, 1], combined_smooth_mask, diagnostics).
    """
    real_edge = cv2.dilate((go0 > 4.8).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    base_valid = (~real_edge) if valid_mask is None else (valid_mask & (~real_edge))

    # Regime A: Standard smooth shading (spheres, cells, mitochondria, vessels)
    smooth_std = base_valid & (go0 >= 0.25) & (go0 <= 3.5)
    n_std = int(np.sum(smooth_std))
    raw_std, terr_std, se_std, step_px_std, ridges_std, flatten_std = _terrace_regime_energy(
        smooth=smooth_std,
        go0=go0,
        go_ref=go0,
        gr0=gr0,
        plat_thr=0.08,
        step_cond=gr0 > np.maximum(2.1 * go0, go0 + 1.15),
        min_step_area=3 if region_mode else 4,
    )
    if n_std >= 16:
        raw_std += 0.14 * max(0.0, flatten_std - 0.15)

    # Regime B: gentle gradients on arrows and soft pastel panels.
    smooth_gentle = base_valid & (go4 >= 0.04) & (go0 <= 2.5)
    n_gen = int(np.sum(smooth_gentle))
    raw_gen, terr_gen, se_gen, step_px_gen, zebra_ridges, _ = _terrace_regime_energy(
        smooth=smooth_gentle,
        go0=go0,
        go_ref=go4,
        gr0=gr0,
        plat_thr=0.045,
        step_cond=gr0 > np.maximum(np.maximum(2.4 * go0, 3.2 * go4), 0.50),
        min_step_area=5 if region_mode else 8,
    )

    combined_smooth = smooth_std | smooth_gentle

    if n_std < 16 and n_gen < 40:
        return 0.0, combined_smooth, {
            "smooth_std_px": n_std,
            "smooth_gentle_px": n_gen,
            "stair_std": 0.0,
            "stair_gentle": 0.0,
            "zebra_ridges": 0,
        }

    # Combine dominant + secondary regime with gentle log-saturation (never clips 6-band vs 4-band at 1.0)
    dominant = max(raw_std, 1.35 * raw_gen)
    secondary = min(raw_std, 1.35 * raw_gen)
    banding_raw = dominant + 0.35 * secondary
    banding_index = float(np.clip(1.0 - math.exp(-0.92 * banding_raw), 0.0, 1.0))

    return banding_index, combined_smooth, {
        "smooth_std_px": n_std,
        "smooth_gentle_px": n_gen,
        "stair_std": round(terr_std, 4),
        "step_energy_std": round(se_std, 4),
        "step_px_std": step_px_std,
        "step_ridges_std": ridges_std,
        "flatten_std": round(flatten_std, 4),
        "stair_gentle": round(terr_gen, 4),
        "step_energy_gentle": round(se_gen, 4),
        "step_px_gentle": step_px_gen,
        "zebra_ridges": zebra_ridges,
    }


# ---------------------------------------------------------------------------
# Defect 3: Highlight Fragmentation (高光碎片)
# ---------------------------------------------------------------------------


def _ribbon_width_cv(binary_mask: np.ndarray) -> float | None:
    """Measure cross-sectional width CV for an elongated specular ribbon (aspect >= 2.2)."""
    ys, xs = np.where(binary_mask > 0)
    if xs.size < 16:
        return None
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    if max(bw, bh) / max(1.0, float(min(bw, bh))) < 2.2:
        return None
    axis = 0 if bw >= bh else 1
    widths = binary_mask.sum(axis=axis)
    widths = widths[widths > 0]
    if widths.size < 7:
        return None
    mean_w = float(np.mean(widths))
    if mean_w <= 0.8:
        return None
    return float(np.std(widths) / mean_w)


def _detect_highlight_fragmentation(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    go0: np.ndarray,
    gr0: np.ndarray,
    region_mask: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Detect shattered specular micro-islands, faceted cutouts, and kinked highlight ribbons."""
    lo = ok_orig[:, :, 0]
    lr = ok_ren[:, :, 0]
    co = np.hypot(ok_orig[:, :, 1], ok_orig[:, :, 2])
    h, w = lo.shape

    if region_mask is not None:
        m_bool = region_mask.astype(bool)
        if int(np.sum(m_bool)) < 25:
            return 0.0, {"highlight_zones": 0, "shattered_zones": 0}
        l_vals = lo[m_bool]
        l_med = float(np.median(l_vals))
        l_p98 = float(np.percentile(l_vals, 98))
        if l_p98 < 70.0 or (l_p98 - l_med) < 6.0:
            return 0.0, {"highlight_zones": 0, "shattered_zones": 0}
        l_thr = max(70.0, l_med + 0.55 * (l_p98 - l_med))
        hl_cand = m_bool & (lo >= l_thr) & (go0 < 10.0)
        min_area = 10
        max_area = int(0.65 * np.sum(m_bool))
    else:
        non_white_body = (co > 3.5) | (lo < 82.0)
        near_body = cv2.dilate(non_white_body.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        bg_l = cv2.GaussianBlur(lo, (0, 0), 12.0)
        white_bg = (lo > 98.5) & (co < 1.0)
        hl_cand = (lo > 74.0) & ((lo - bg_l) > 3.5) & near_body & (~white_bg) & (go0 < 9.0)
        hl_cand = cv2.morphologyEx(hl_cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        min_area = 25
        max_area = int(0.03 * h * w)

    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(hl_cand.astype(np.uint8), connectivity=8)
    scores: list[float] = []
    weights: list[float] = []
    shattered_zones = 0

    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < min_area or area > max(min_area, max_area):
            continue
        x, y, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        pad = 5
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)
        m = lbl[y0:y1, x0:x1] == cid
        dm = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if region_mask is not None:
            dm = dm & region_mask[y0:y1, x0:x1].astype(bool)
        ring = dm & (~m)
        if int(np.sum(ring)) < 8:
            continue

        lo_p = lo[y0:y1, x0:x1]
        lr_p = lr[y0:y1, x0:x1]
        go_p = go0[y0:y1, x0:x1]
        gr_p = gr0[y0:y1, x0:x1]

        l_bg = float(np.median(lo_p[ring]))
        l_pk = float(np.percentile(lo_p[m], 95))
        if l_pk - l_bg < 4.5:
            continue
        tau = l_bg + 0.50 * (l_pk - l_bg)
        o_bin = ((lo_p >= tau) & dm).astype(np.uint8)
        r_bin = ((lr_p >= tau) & dm).astype(np.uint8)

        no_cc, _, st_o, _ = cv2.connectedComponentsWithStats(o_bin, connectivity=8)
        nr_cc, _, st_r, _ = cv2.connectedComponentsWithStats(r_bin, connectivity=8)
        o_cnt = sum(1 for c in range(1, no_cc) if int(st_o[c, cv2.CC_STAT_AREA]) >= 3)
        r_cnt = sum(1 for c in range(1, nr_cc) if int(st_r[c, cv2.CC_STAT_AREA]) >= 3)

        # (a) Shattered islands or vanished highlight (smooth non-saturating curve)
        if r_cnt == 0 and o_cnt >= 1:
            shatter = 1.0
            shattered_zones += 1
        elif r_cnt > o_cnt:
            shatter = float(1.0 - math.exp(-0.55 * (r_cnt - o_cnt) / max(1.0, float(o_cnt))))
            shattered_zones += 1
        else:
            shatter = 0.0

        # (b) Core Dice shape mismatch
        inter = int(np.sum((o_bin > 0) & (r_bin > 0)))
        denom = int(np.sum(o_bin > 0) + np.sum(r_bin > 0))
        dice_loss = 1.0 - (2.0 * inter / max(1, denom))

        # (c) Faceted / hard-cut specular edge in smooth specular skirt
        smooth_hl = dm & (go_p < 4.5)
        if int(np.sum(smooth_hl)) >= 6:
            facet = float(np.mean(np.maximum(0.0, gr_p[smooth_hl] - 1.7 * go_p[smooth_hl] - 0.75)))
            facet_s = min(1.0, facet / 2.0)
        else:
            facet_s = 0.0

        # (d) Elongated specular ribbon width irregularity (catches bulges/pinches)
        cv_o = _ribbon_width_cv(o_bin)
        cv_r = _ribbon_width_cv(r_bin)
        ribbon_pen = 0.0
        if cv_o is not None and cv_r is not None:
            ribbon_pen = min(1.0, max(0.0, cv_r - cv_o - 0.06) / 0.35)

        zone_score = min(1.0, 0.44 * shatter + 0.22 * dice_loss + 0.24 * facet_s + 0.15 * ribbon_pen)
        scores.append(zone_score)
        weights.append(float(area))

    if not scores:
        return 0.0, {"highlight_zones": 0, "shattered_zones": 0, "max_zone_score": 0.0}

    s_arr = np.array(scores, dtype=np.float64)
    w_arr = np.array(weights, dtype=np.float64)
    agg = float(np.clip(0.65 * np.average(s_arr, weights=w_arr) + 0.35 * np.percentile(s_arr, 90), 0.0, 1.0))
    return agg, {
        "highlight_zones": len(scores),
        "shattered_zones": shattered_zones,
        "mean_zone_score": round(float(np.average(s_arr, weights=w_arr)), 4),
        "max_zone_score": round(float(np.max(s_arr)), 4),
    }


# ---------------------------------------------------------------------------
# Defect 4: Background Whitewash (背景泛白)
# ---------------------------------------------------------------------------


def _eval_panel_whitewash(
    ok_o_sub: np.ndarray,
    ok_r_sub: np.ndarray,
    panel_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Evaluate whiteward drift in a single smooth non-white panel's edge/corner zones."""
    white = np.array([100.0, 0.0, 0.0], dtype=np.float32)
    d_o_w = np.linalg.norm(ok_o_sub - white, axis=2)
    d_r_w = np.linalg.norm(ok_r_sub - white, axis=2)

    ph, pw = panel_mask.shape
    dt = cv2.distanceTransform(panel_mask.astype(np.uint8), cv2.DIST_L2, 3)
    band_w = max(8.0, 0.16 * min(pw, ph))
    edge_band = (dt >= 2.0) & (dt <= band_w)
    if int(np.sum(edge_band)) < 16:
        edge_band = panel_mask & (dt >= 1.0)
    if int(np.sum(edge_band)) < 10:
        return 0.0, 0.0, 0.0

    # Emphasize outer corner quadrants of the panel bbox
    cy_lo, cy_hi = max(1, int(round(0.22 * ph))), min(ph - 1, int(round(0.78 * ph)))
    cx_lo, cx_hi = max(1, int(round(0.22 * pw))), min(pw - 1, int(round(0.78 * pw)))
    corner_grid = np.zeros((ph, pw), dtype=bool)
    corner_grid[:cy_lo, :cx_lo] = True
    corner_grid[:cy_lo, cx_hi:] = True
    corner_grid[cy_hi:, :cx_lo] = True
    corner_grid[cy_hi:, cx_hi:] = True
    corner_band = edge_band & corner_grid

    def _band_metrics(bm: np.ndarray) -> tuple[float, float, float]:
        if int(np.sum(bm)) < 8:
            return 0.0, 0.0, 0.0
        dwo = d_o_w[bm]
        dwr = d_r_w[bm]
        dl_lift = np.maximum(0.0, ok_r_sub[:, :, 0][bm] - ok_o_sub[:, :, 0][bm])
        w_app = np.maximum(0.0, dwo - dwr)
        # Only count genuine whiteward drift (brightening or chroma washout toward white)
        valid = (dl_lift > 0.25) | (w_app > 0.6)
        rel = np.where(valid, w_app / np.maximum(dwo, 3.5), 0.0)
        absw = np.where(valid, w_app, 0.0)
        p90_rel = float(np.percentile(rel, 90))
        p90_abs = float(np.percentile(absw, 90))
        mean_abs = float(np.mean(absw))
        sc = min(1.0, 0.50 * p90_rel + 0.35 * min(1.0, p90_abs / 4.5) + 0.15 * min(1.0, mean_abs / 2.2))
        return sc, p90_abs, p90_rel

    edge_sc, edge_abs, edge_rel = _band_metrics(edge_band)
    if int(np.sum(corner_band)) >= 12:
        corn_sc, corn_abs, corn_rel = _band_metrics(corner_band)
        sc = max(edge_sc, 0.45 * edge_sc + 0.55 * corn_sc)
        return float(np.clip(sc, 0.0, 1.0)), max(edge_abs, corn_abs), max(edge_rel, corn_rel)
    return float(np.clip(edge_sc, 0.0, 1.0)), edge_abs, edge_rel


def _detect_whitewash(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    go0: np.ndarray,
    region_mask: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Detect corner & outer-edge luminance/chroma washout toward white in large low-contrast panels."""
    h, w = go0.shape
    white = np.array([100.0, 0.0, 0.0], dtype=np.float32)
    d_o_w = np.linalg.norm(ok_orig - white, axis=2)

    if region_mask is not None:
        m = region_mask.astype(bool)
        if int(np.sum(m)) < 36:
            return 0.0, {"panel_count": 0, "max_drift_de": 0.0}
        # Only evaluate whitewash if the region is non-white and reasonably smooth
        if float(np.median(d_o_w[m])) < 1.8 or float(np.percentile(go0[m], 75)) > 1.8:
            return 0.0, {"panel_count": 0, "max_drift_de": 0.0}
        sc, max_abs, max_rel = _eval_panel_whitewash(ok_orig, ok_ren, m)
        return sc, {"panel_count": 1, "max_drift_de": round(max_abs, 3), "max_rel_washout": round(max_rel, 3)}

    go2 = _vector_grad_mag(ok_orig, sigma=2.0)
    smooth_tinted = (go0 < 1.0) & (go2 < 0.7) & (d_o_w >= 1.8)
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(smooth_tinted.astype(np.uint8), connectivity=8)

    min_large = max(3000, int(0.022 * h * w))
    min_border = max(1200, int(0.008 * h * w))
    panel_scores: list[float] = []
    panel_areas: list[float] = []
    max_drift = 0.0
    max_rel = 0.0

    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        x, y, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        touches_border = (x <= 4) or (y <= 4) or (x + cw >= w - 4) or (y + ch >= h - 4)
        if area < min_large and not (touches_border and area >= min_border):
            continue
        pm = lbl[y : y + ch, x : x + cw] == cid
        sc, p_abs, p_rel = _eval_panel_whitewash(ok_orig[y : y + ch, x : x + cw], ok_ren[y : y + ch, x : x + cw], pm)
        panel_scores.append(sc)
        panel_areas.append(float(area))
        max_drift = max(max_drift, p_abs)
        max_rel = max(max_rel, p_rel)

    if not panel_scores:
        return 0.0, {"panel_count": 0, "max_drift_de": 0.0, "max_rel_washout": 0.0}

    s_arr = np.array(panel_scores, dtype=np.float64)
    w_arr = np.array(panel_areas, dtype=np.float64)
    agg = float(np.clip(0.55 * np.average(s_arr, weights=w_arr) + 0.45 * float(np.max(s_arr)), 0.0, 1.0))
    return agg, {
        "panel_count": len(panel_scores),
        "max_drift_de": round(max_drift, 3),
        "max_rel_washout": round(max_rel, 3),
    }


# ---------------------------------------------------------------------------
# Defect 5: Shadow Contamination (阴影污染)
# ---------------------------------------------------------------------------


def _detect_shadow_contamination(
    ok_orig: np.ndarray,
    ok_ren: np.ndarray,
    go0: np.ndarray,
    svg_stop_audit: dict[str, Any] | None = None,
    pure_mask: np.ndarray | None = None,
    region_mode: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Detect non-physical dark dips/slits/halos & swallowed bright cores (SVG + pixel)."""
    lo = ok_orig[:, :, 0]
    lr = ok_ren[:, :, 0]
    h, w = lo.shape

    # Channel A: SVG gradient stop dark-dip score
    dips = 0
    dip_sev = 0.0
    used_grads = 0
    svg_dip_score = 0.0
    if svg_stop_audit is not None:
        dips = int(svg_stop_audit.get("dark_dip_stop_count", 0))
        dip_sev = float(svg_stop_audit.get("dark_dip_severity", 0.0))
        used_grads = int(svg_stop_audit.get("used_gradient_count", svg_stop_audit.get("gradient_count", 0)))
        if dips > 0:
            # Combines absolute dip count severity AND per-gradient contamination rate
            rate_term = dips / max(10.0, float(used_grads))
            svg_dip_score = float(np.clip(1.0 - math.exp(-(dip_sev / 26.0 + 1.2 * rate_term)), 0.0, 1.0))

    # Channel B: Pixel-level dark bleed / dark slits / swallowed bright interiors
    edge_k = 5 if (region_mode or min(h, w) < 80) else 7
    real_edge = cv2.dilate((go0 > 5.5).astype(np.uint8), np.ones((edge_k, edge_k), np.uint8)) > 0
    bright_int = (~real_edge) & (lo > (45.0 if region_mode else 52.0))
    if pure_mask is not None:
        bright_int = bright_int & pure_mask.astype(bool)

    bright_px = int(np.sum(bright_int))
    dark_drop = np.maximum(0.0, lo - lr)
    # Require genuine darkening into noticeably darker tones (avoids counting mild pastel margin tint as shadow)
    severe_dark = bright_int & (dark_drop > 6.5) & ((lr < 87.0) | (dark_drop > 12.0))

    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(severe_dark.astype(np.uint8), connectivity=8)
    min_blob = 4 if region_mode else 8
    dark_px = 0
    weighted_energy = 0.0
    max_blob_frac = 0.0
    max_blob_drop = 0.0

    for cid in range(1, ncc):
        a = int(st[cid, cv2.CC_STAT_AREA])
        if a < min_blob:
            continue
        x, y, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        m = lbl[y : y + ch, x : x + cw] == cid
        drops = dark_drop[y : y + ch, x : x + cw][m]
        mean_d = float(np.mean(drops))
        dark_px += a
        # Super-linear weighting so deep swallowed bright cores (dL=25..45) dominate over minor drift
        weighted_energy += a * ((mean_d / 12.0) ** 1.45)
        frac = a / max(1.0, float(bright_px))
        if frac > max_blob_frac:
            max_blob_frac = frac
            max_blob_drop = mean_d

    if bright_px > 0 and dark_px > 0:
        dark_frac = dark_px / float(bright_px)
        mean_drop = float(np.mean(dark_drop[severe_dark]))
        energy_density = weighted_energy / float(bright_px)
        scale = 14.0 if region_mode else 24.0
        pix_score = float(
            np.clip(
                1.0 - math.exp(-scale * energy_density) + 0.45 * min(1.0, max_blob_frac * 12.0 * (max_blob_drop / 20.0)),
                0.0,
                1.0,
            )
        )
    else:
        dark_frac = 0.0
        mean_drop = 0.0
        pix_score = 0.0

    swallowed_core = (max_blob_frac >= 0.03 and max_blob_drop >= 18.0) or (
        region_mode and dark_frac >= 0.18 and mean_drop >= 15.0
    )
    combined = float(np.clip(max(pix_score, 0.55 * svg_dip_score + 0.65 * pix_score), 0.0, 1.0))
    return combined, {
        "dark_dip_stops": dips,
        "svg_dip_score": round(svg_dip_score, 4),
        "pixel_dark_score": round(pix_score, 4),
        "dark_bleed_px": dark_px,
        "dark_bleed_frac": round(dark_frac, 6),
        "max_dark_blob_frac": round(max_blob_frac, 5),
        "max_dark_blob_drop_L": round(max_blob_drop, 2),
        "swallowed_core": swallowed_core,
    }


# ---------------------------------------------------------------------------
# Defect 6: Vanished Translucent Objects (透明对象消失)
# ---------------------------------------------------------------------------


def _fast_median_bg(rgb_u8: np.ndarray, ksize: int) -> np.ndarray:
    """Fast edge-preserving local background estimation via downsampled median filter."""
    h, w = rgb_u8.shape[:2]
    if min(h, w) < 40:
        k = max(3, min(ksize, (min(h, w) - 1) | 1))
        return cv2.medianBlur(rgb_u8, k)
    ds_factor = 4 if (ksize >= 55 and min(h, w) >= 256) else 2
    ds = cv2.resize(rgb_u8, (max(16, w // ds_factor), max(16, h // ds_factor)), interpolation=cv2.INTER_AREA)
    k = max(5, (ksize // ds_factor) | 1)
    k = min(k, (min(ds.shape[0], ds.shape[1]) - 1) | 1)
    med = cv2.medianBlur(ds, max(3, k))
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


def _contrast_retention_pair(vo: np.ndarray, vr: np.ndarray) -> tuple[float, float, float, float]:
    """Compare object-vs-surround CIELAB residual vectors (N, 3) for retention [0, 1]."""
    no = np.linalg.norm(vo, axis=1)
    nr = np.linalg.norm(vr, axis=1)
    amp_o = float(np.sqrt(np.mean(no * no)))
    if amp_o < 1e-4:
        return 1.0, 1.0, 1.0, 0.0
    amp_r = float(np.sqrt(np.mean(nr * nr)))
    amp_ret = min(1.0, amp_r / amp_o)
    dot = float(np.sum(vo * vr))
    denom = float(np.linalg.norm(vo) * np.linalg.norm(vr)) + 1e-6
    cos_ret = max(0.0, min(1.0, dot / denom))
    rel_err = float(np.sqrt(np.mean(np.sum((vr - vo) ** 2, axis=1)))) / amp_o
    e_match = max(0.0, 1.0 - 0.85 * rel_err)
    ret = float(np.clip(0.35 * amp_ret + 0.35 * cos_ret + 0.30 * e_match, 0.0, 1.0))
    return ret, amp_ret, cos_ret, rel_err


def _detect_translucency_retention_full(
    orig_u8: np.ndarray,
    ren_u8: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Detect low-contrast (CIELAB ΔE in [3, 22]) smooth organic/circular objects and verify retention."""
    ol = _rgb_to_cielab_f32(orig_u8)
    rl = _rgb_to_cielab_f32(ren_u8)
    h, w = ol.shape[:2]
    go0 = _vector_grad_mag(ol, sigma=0.0)
    strong_edge = cv2.dilate((go0 > 18.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    fg = cv2.GaussianBlur(ol, (0, 0), 1.2)
    bg1 = _rgb_to_cielab_f32(_fast_median_bg(orig_u8, 45))
    bg2 = _rgb_to_cielab_f32(_fast_median_bg(orig_u8, 85))
    de_loc = np.maximum(np.linalg.norm(fg - bg1, axis=2), np.linalg.norm(fg - bg2, axis=2))

    cand_mask = (de_loc >= 2.8) & (de_loc <= 22.0) & (~strong_edge) & (go0 < 10.0)
    cand_mask = cv2.morphologyEx(cand_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)

    min_area = 120 if min(h, w) >= 256 else 48
    objs: list[dict[str, Any]] = []

    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < min_area or area > 0.045 * h * w:
            continue
        x, y, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        if min(cw, ch) < 10 or (max(cw, ch) / max(1.0, float(min(cw, ch)))) > 5.0:
            continue
        sub = lbl[y : y + ch, x : x + cw] == cid
        cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnts[0]))
        solidity = area / max(hull_area, 1.0)
        if solidity < 0.52:
            continue

        pad = max(12, min(24, max(cw, ch) // 2))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)
        obj_m = lbl[y0:y1, x0:x1] == cid
        d_in = cv2.dilate(obj_m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        d_out = cv2.dilate(obj_m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        ring = d_out & (~d_in) & (~strong_edge[y0:y1, x0:x1])
        if int(np.sum(ring)) < 40:
            continue

        ol_p = ol[y0:y1, x0:x1]
        rl_p = rl[y0:y1, x0:x1]
        ring_std = float(np.sqrt(np.mean(np.var(ol_p[ring], axis=0))))
        if ring_std > 7.5:
            continue

        bg_o = np.median(ol_p[ring], axis=0)
        bg_r = np.median(rl_p[ring], axis=0)
        vo = ol_p[obj_m] - bg_o
        vr = rl_p[obj_m] - bg_r
        p90_c = float(np.percentile(np.linalg.norm(vo, axis=1), 90))
        if p90_c < 3.0 or p90_c > 22.0:
            continue

        ret, amp_ret, cos_ret, rel_err = _contrast_retention_pair(vo, vr)
        objs.append(
            {
                "retention": round(ret, 4),
                "area": area,
                "orig_de_p90": round(p90_c, 2),
                "bbox": [x, y, x + cw, y + ch],
                "amp_ret": round(amp_ret, 3),
                "cos_ret": round(cos_ret, 3),
                "rel_err": round(rel_err, 3),
            }
        )

    if not objs:
        return 1.0, {
            "translucent_object_count": 0,
            "vanished_count": 0,
            "degraded_count": 0,
            "min_retention": 1.0,
            "worst_objects": [],
        }

    objs.sort(key=lambda d: d["retention"])
    rets = [o["retention"] for o in objs]
    mean_ret = float(np.mean(rets))
    min_ret = float(rets[0])
    vanished = sum(1 for r in rets if r < 0.45)
    degraded = sum(1 for r in rets if r < 0.65)
    # Preserve the worst-case penalty for losing a faint translucent sphere.
    score = float(np.clip(0.55 * mean_ret + 0.45 * min_ret, 0.0, 1.0))
    return score, {
        "translucent_object_count": len(objs),
        "vanished_count": vanished,
        "degraded_count": degraded,
        "mean_retention": round(mean_ret, 4),
        "min_retention": round(min_ret, 4),
        "worst_objects": objs[:5],
    }


def _detect_translucency_retention_region(
    orig_u8: np.ndarray,
    ren_u8: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
) -> float:
    """Fast local translucency / low-contrast object retention check for one region patch."""
    m = mask.astype(bool)
    pm = pure_mask.astype(bool) if np.any(pure_mask) else m
    if int(np.sum(pm)) < 12:
        return 1.0

    ol = _rgb_to_cielab_f32(orig_u8)
    rl = _rgb_to_cielab_f32(ren_u8)
    outside = ~m
    # Prefer true local surround ring outside mask if present; otherwise compare core vs rim
    if int(np.sum(outside)) >= 16:
        d_out = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        ring = d_out & outside
        if int(np.sum(ring)) < 12:
            ring = outside
        bg_o = np.median(ol[ring], axis=0)
        bg_r = np.median(rl[ring], axis=0)
        vo = ol[pm] - bg_o
        vr = rl[pm] - bg_r
        p90_c = float(np.percentile(np.linalg.norm(vo, axis=1), 90))
        if 2.5 <= p90_c <= 22.0:
            ret, _, _, _ = _contrast_retention_pair(vo, vr)
            return ret

    # Also check internal low-contrast translucent variation (e.g., vesicle rendered inside a cropped patch)
    vo_int = ol[pm] - np.median(ol[pm], axis=0)
    vr_int = rl[pm] - np.median(rl[pm], axis=0)
    p90_int = float(np.percentile(np.linalg.norm(vo_int, axis=1), 90))
    if 2.2 <= p90_int <= 22.0:
        ret, _, _, _ = _contrast_retention_pair(vo_int, vr_int)
        return ret
    return 1.0


# ---------------------------------------------------------------------------
# Independent Aesthetic & 3D Volume Score + Illustrator Editability Score
# ---------------------------------------------------------------------------


def compute_editability_score(
    svg_text: str,
    image_shape: tuple[int, int] | None = None,
    has_smooth_shading: bool = True,
) -> tuple[float, bool, dict[str, Any]]:
    """Independent Adobe Illustrator SVG 1.1 editability & XML hygiene score (0..100)."""
    if not svg_text or not svg_text.strip():
        return 0.0, False, {"issues": ["EMPTY_SVG"], "svg_bytes": 0, "gradient_count": 0, "shape_count": 0}

    comp = audit_svg_illustrator_compliance(svg_text)
    stop_aud = audit_svg_gradient_stops(svg_text)
    issues = list(comp["issues"])
    if stop_aud["unsafe_focal_85_count"] > 0 and not any("RADIAL_FOCAL" in s for s in issues):
        issues.append(f"RADIAL_FOCAL_GT_85PCT:{stop_aud['unsafe_focal_85_count']}")

    compliant = bool(comp["compliant"]) and (stop_aud["unsafe_focal_85_count"] == 0)
    svg_bytes = int(comp["svg_bytes"])
    grad_count = int(comp["gradient_count"])
    shape_count = int(comp["shape_count"])

    # Parse lightweight XML structural hygiene metrics
    group_count = 0
    native_prims = 0
    clip_count = 0
    line_only_paths = 0
    curve_paths = 0
    total_paths = 0
    try:
        root = ET.fromstring(svg_text)
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag == "g":
                group_count += 1
            elif tag == "clipPath":
                clip_count += 1
            elif tag in ("circle", "ellipse", "rect", "line", "polygon"):
                native_prims += 1
            elif tag == "path":
                total_paths += 1
                d = el.attrib.get("d", "")
                if re.search(r"[CcSsQqTtAa]", d):
                    curve_paths += 1
                elif d:
                    line_only_paths += 1
    except Exception:
        compliant = False

    # Pillar 1: Hard SVG 1.1 Compliance (35 pts)
    p_comp = 35.0
    for iss in issues:
        if "BITMAP" in iss or "FILTER" in iss or "MESHGRADIENT" in iss or "XML_PARSE" in iss:
            p_comp -= 35.0
        elif "NON_FINITE" in iss or "FILE_URI" in iss:
            p_comp -= 20.0
        elif "RADIAL_FOCAL" in iss:
            p_comp -= 8.0
        elif "UNSORTED_OR_OOB_STOPS" in iss:
            p_comp -= 10.0
    p_comp = max(0.0, p_comp)

    # Pillar 2: Gradient Cleanliness & Stop Discipline (25 pts)
    p_grad = 25.0
    dips = int(stop_aud["dark_dip_stop_count"])
    mean_stops = float(stop_aud["mean_stops_per_grad"])
    unused_grads = int(stop_aud["unused_gradient_count"])
    if has_smooth_shading and grad_count == 0:
        # Pure flat solid vectorization of shaded illustration sacrifices Illustrator gradient editability
        p_grad -= 10.0
    if dips > 0:
        dip_rate = dips / max(10.0, float(max(1, grad_count)))
        p_grad -= min(14.0, 14.0 * (1.0 - math.exp(-(dips / 30.0 + 1.5 * dip_rate))))
    if mean_stops > 10.0:
        p_grad -= min(6.0, (mean_stops - 10.0) * 0.6)
    if unused_grads > 0:
        p_grad -= min(5.0, unused_grads * 0.4)
    p_grad = max(0.0, p_grad)

    # Pillar 3: Compactness & Path Economy (25 pts)
    area_mp = 1.0
    if image_shape is not None and image_shape[0] > 0 and image_shape[1] > 0:
        area_mp = max(0.15, (image_shape[0] * image_shape[1]) / 1_000_000.0)
    shapes_per_mp = shape_count / area_mp
    kb_per_mp = (svg_bytes / 1024.0) / area_mp
    # Clean scientific illustrations typically sit at 300..2500 shapes/MP and 150..900 KB/MP
    p_compact = 25.0
    if shapes_per_mp > 2000.0:
        p_compact -= min(12.0, 12.0 * (1.0 - math.exp(-(shapes_per_mp - 2000.0) / 3500.0)))
    if kb_per_mp > 650.0:
        p_compact -= min(10.0, 10.0 * (1.0 - math.exp(-(kb_per_mp - 650.0) / 900.0)))
    # Excessive decimal bloat check (e.g., 7+ decimal digits)
    bloat_floats = len(re.findall(r"\.\d{6,}", svg_text))
    if bloat_floats > 20:
        p_compact -= min(3.0, math.log10(bloat_floats) * 1.0)
    p_compact = max(0.0, p_compact)

    # Pillar 4: Vector Craft — Grouping, Native Primitives & Smooth Béziers (15 pts)
    p_craft = 8.0
    if group_count >= 3:
        p_craft += min(3.5, math.log2(group_count) * 0.7)
    elif shape_count > 100 and group_count == 0:
        p_craft -= 3.0
    if total_paths > 0:
        curve_frac = curve_paths / float(total_paths)
        p_craft += 2.5 * curve_frac
    if native_prims > 0:
        p_craft += min(1.5, math.log2(native_prims + 1) * 0.35)
    p_craft = float(np.clip(p_craft, 0.0, 15.0))

    total = float(np.clip(p_comp + p_grad + p_compact + p_craft, 0.0, 100.0))
    if not compliant:
        total = min(total, 55.0)

    details = {
        "issues": issues,
        "svg_bytes": svg_bytes,
        "gradient_count": grad_count,
        "shape_count": shape_count,
        "group_count": group_count,
        "clip_count": clip_count,
        "native_primitives": native_prims,
        "curve_path_ratio": round(curve_paths / max(1, total_paths), 4),
        "shapes_per_mp": round(shapes_per_mp, 1),
        "kb_per_mp": round(kb_per_mp, 1),
        "stop_audit": stop_aud,
        "pillars": {
            "compliance": round(p_comp, 2),
            "gradient_hygiene": round(p_grad, 2),
            "compactness": round(p_compact, 2),
            "vector_craft": round(p_craft, 2),
        },
    }
    return round(total, 2), compliant, details


def _compute_aesthetic_score(
    oklab_de_mean: float,
    oklab_de_p95: float,
    edge24_mae: float,
    edge96_mae: float,
    ssim: float,
    shading_coherence: float,
    banding_index: float,
    hard_cut_score: float,
    highlight_frag: float,
    whitewash: float,
    shadow_contam: float,
    translucency_ret: float,
    vetoes: list[str],
) -> tuple[float, dict[str, float]]:
    """Independent Aesthetic & 3D Volume Score (0..100) resistant to raw-MAE traps."""
    # 1. Shading Coherence & 3D Tonal Smoothness (30 pts)
    coh_norm = float(np.clip((shading_coherence + 0.15) / 1.15, 0.0, 1.0))
    p_3d = 18.0 * coh_norm + 12.0 * (1.0 - banding_index)

    # 2. Perceptual Color & Structural Fidelity (25 pts)
    p_fid = (
        10.0 * math.exp(-oklab_de_mean / 7.5)
        + 5.0 * math.exp(-oklab_de_p95 / 22.0)
        + 10.0 * float(np.clip((ssim - 0.72) / 0.28, 0.0, 1.0))
    )

    # 3. Edge Crispness (15 pts)
    p_edge = 7.5 * math.exp(-edge24_mae / 22.0) + 7.5 * math.exp(-edge96_mae / 26.0)

    # 4. Defect-Free Material Purity Bonus (30 pts)
    defect_load = (
        0.26 * banding_index
        + 0.20 * hard_cut_score
        + 0.14 * highlight_frag
        + 0.10 * whitewash
        + 0.18 * shadow_contam
        + 0.20 * (1.0 - translucency_ret)
    )
    p_purity = 30.0 * max(0.0, 1.0 - defect_load)

    # Non-linear catastrophic defect multiplier so one severe defect cannot hide behind global averages
    # while retaining enough score resolution for partial fixes.
    raw_base = p_3d + p_fid + p_edge + p_purity
    catastrophic_pen = 0.0
    for d_val, wt in (
        (banding_index, 14.0),
        (hard_cut_score, 12.0),
        (highlight_frag, 10.0),
        (whitewash, 10.0),
        (shadow_contam, 16.0),
        (1.0 - translucency_ret, 16.0),
    ):
        if d_val > 0.30:
            catastrophic_pen += wt * ((d_val - 0.30) / 0.70) ** 1.2

    # Severe visual veto multipliers
    veto_mult = 1.0
    for v in vetoes:
        if v.startswith("SWALLOWED_BRIGHT_CORE"):
            veto_mult *= 0.65
        elif v.startswith("VANISHED_TRANSLUCENT_OBJECT"):
            veto_mult *= 0.88
        elif v.startswith("SEVERE_BANDING") or v.startswith("HARD_CUTS"):
            veto_mult *= 0.94

    after_cat = max(4.0, raw_base - catastrophic_pen) if raw_base > 0.0 else 0.0
    score = float(np.clip(after_cat * veto_mult, 0.0, 100.0))
    return round(score, 2), {
        "shading_3d": round(p_3d, 2),
        "perceptual_fidelity": round(p_fid, 2),
        "edge_crispness": round(p_edge, 2),
        "defect_purity": round(p_purity, 2),
        "catastrophic_penalty": round(raw_base - score, 2),
    }


# ---------------------------------------------------------------------------
# Public API 1: Full-Image / ROI Evaluation
# ---------------------------------------------------------------------------


def evaluate_reconstruction(
    orig_rgb: np.ndarray,
    rendered_rgb: np.ndarray,
    svg_text: str,
    regions: list[MaterialRegion] | None = None,
    roi: tuple[int, int, int, int] | None = None,
) -> QualityReport:
    """Comprehensive independent QA, 6-defect audit, aesthetic & editability evaluation."""
    orig_u8 = _ensure_rgb_u8(orig_rgb)
    ren_u8 = _ensure_rgb_u8(rendered_rgb)
    h, w = orig_u8.shape[:2]
    if ren_u8.shape[:2] != (h, w):
        ren_u8 = cv2.resize(ren_u8, (w, h), interpolation=cv2.INTER_AREA)

    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid empty ROI {roi} for image {(w, h)}")
        orig_u8 = orig_u8[y0:y1, x0:x1]
        ren_u8 = ren_u8[y0:y1, x0:x1]

    rh, rw = orig_u8.shape[:2]
    diff_f = ren_u8.astype(np.float32) - orig_u8.astype(np.float32)
    mae = float(np.mean(np.abs(diff_f)))
    rmse = float(np.sqrt(np.mean(diff_f * diff_f)))

    ok_orig = _rgb_to_oklab100(orig_u8)
    ok_ren = _rgb_to_oklab100(ren_u8)
    de_map = np.linalg.norm(ok_ren - ok_orig, axis=2)
    oklab_de_mean = float(np.mean(de_map))
    oklab_de_p95 = float(np.percentile(de_map, 95))

    edge24_mae, edge96_mae = _edge24_edge96_mae(orig_u8, ren_u8)
    ssim = _ssim_rgb(orig_u8, ren_u8)

    go0 = _vector_grad_mag(ok_orig, sigma=0.0)
    gr0 = _vector_grad_mag(ok_ren, sigma=0.0)
    go4 = _vector_grad_mag(ok_orig, sigma=4.0)

    # Defect 1: Hard Cuts
    hard_cut_score, hard_cut_count, hc_det = _detect_hard_cuts(ok_orig, ok_ren, go0, gr0, region_mode=(roi is not None))

    # Defect 2: Color Banding / Zebra Banding
    banding_index, smooth_mask, band_det = _detect_banding(ok_orig, ok_ren, go0, gr0, go4, region_mode=(roi is not None))

    # Shading Coherence inside smooth zones
    shading_cos = _shading_coherence(ok_orig, ok_ren, smooth_mask)

    # Defect 3: Highlight Fragmentation
    hl_frag, hl_det = _detect_highlight_fragmentation(ok_orig, ok_ren, go0, gr0)

    # Defect 4: Background Whitewash
    ww_score, ww_det = _detect_whitewash(ok_orig, ok_ren, go0)

    # SVG Editability + Stop Audit
    has_smooth = int(np.sum(smooth_mask)) >= max(64, int(0.005 * rh * rw))
    edit_score, compliant, edit_det = compute_editability_score(
        svg_text, image_shape=(rh, rw), has_smooth_shading=has_smooth
    )
    stop_aud = edit_det.get("stop_audit", {})

    # Defect 5: Shadow Contamination (SVG stops + pixel dark bleed / swallowed cores)
    shadow_score, sh_det = _detect_shadow_contamination(
        ok_orig, ok_ren, go0, svg_stop_audit=stop_aud, region_mode=False
    )

    # Defect 6: Vanished Translucent Objects
    trans_ret, tr_det = _detect_translucency_retention_full(orig_u8, ren_u8)

    # Optional per-region worst-case diagnostics if regions are provided
    region_summary: dict[str, Any] | None = None
    if regions:
        reg_vetoes = 0
        worst_band = 0.0
        for reg in regions:
            bx0, by0, bx1, by1 = reg.bbox
            if roi is not None:
                rx0, ry0, rx1, ry1 = roi
                if bx1 <= rx0 or bx0 >= rx1 or by1 <= ry0 or by0 >= ry1:
                    continue
                bx0, by0 = max(bx0, rx0) - rx0, max(by0, ry0) - ry0
                bx1, by1 = min(bx1, rx1) - rx0, min(by1, ry1) - ry0
                if bx1 <= bx0 or by1 <= by0:
                    continue
                rm = reg.mask[: by1 - by0, : bx1 - bx0]
                rpm = reg.pure_mask[: by1 - by0, : bx1 - bx0]
            else:
                bx0, by0 = max(0, bx0), max(0, by0)
                bx1, by1 = min(rw, bx1), min(rh, by1)
                if bx1 <= bx0 or by1 <= by0:
                    continue
                rm = reg.mask[: by1 - by0, : bx1 - bx0]
                rpm = reg.pure_mask[: by1 - by0, : bx1 - bx0]
            if rm.shape != (by1 - by0, bx1 - bx0):
                continue
            r_rep = detect_region_defects(orig_u8[by0:by1, bx0:bx1], ren_u8[by0:by1, bx0:bx1], rm, rpm)
            if r_rep.vetoes:
                reg_vetoes += 1
            worst_band = max(worst_band, r_rep.banding_index)
        region_summary = {"evaluated_regions": len(regions), "vetoed_regions": reg_vetoes, "worst_region_banding": round(worst_band, 4)}

    # Assemble actionable vetoes
    vetoes: list[str] = []
    if not compliant:
        for iss in edit_det.get("issues", []):
            vetoes.append(f"NON_COMPLIANT_SVG:{iss}")
    if banding_index >= 0.35:
        vetoes.append("SEVERE_BANDING")
    if hard_cut_score >= 0.30 or (roi is None and hard_cut_count >= 40) or (roi is not None and hard_cut_count >= 6):
        vetoes.append("HARD_CUTS_DETECTED")
    if hl_frag >= 0.32:
        vetoes.append("HIGHLIGHT_FRAGMENTATION")
    if ww_score >= 0.30:
        vetoes.append("BACKGROUND_WHITEWASH")
    if sh_det.get("swallowed_core", False):
        vetoes.append("SWALLOWED_BRIGHT_CORE")
    elif shadow_score >= 0.45:
        vetoes.append("SHADOW_CONTAMINATION")
    if tr_det.get("vanished_count", 0) > 0:
        vetoes.append(f"VANISHED_TRANSLUCENT_OBJECT:{tr_det['vanished_count']}")

    aesthetic_score, aes_pillars = _compute_aesthetic_score(
        oklab_de_mean=oklab_de_mean,
        oklab_de_p95=oklab_de_p95,
        edge24_mae=edge24_mae,
        edge96_mae=edge96_mae,
        ssim=ssim,
        shading_coherence=shading_cos,
        banding_index=banding_index,
        hard_cut_score=hard_cut_score,
        highlight_frag=hl_frag,
        whitewash=ww_score,
        shadow_contam=shadow_score,
        translucency_ret=trans_ret,
        vetoes=vetoes,
    )

    return QualityReport(
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        oklab_de_mean=round(oklab_de_mean, 4),
        oklab_de_p95=round(oklab_de_p95, 4),
        edge24_mae=round(edge24_mae, 4),
        edge96_mae=round(edge96_mae, 4),
        ssim=round(ssim, 6),
        shading_coherence_cos=round(shading_cos, 4),
        banding_index=round(banding_index, 4),
        hard_cut_count=int(hard_cut_count),
        highlight_fragment_score=round(hl_frag, 4),
        background_whitewash_score=round(ww_score, 4),
        shadow_contamination_score=round(shadow_score, 4),
        translucency_retention_score=round(trans_ret, 4),
        aesthetic_score=aesthetic_score,
        editability_score=edit_score,
        illustrator_compliant=compliant,
        svg_bytes=int(edit_det.get("svg_bytes", 0)),
        gradient_count=int(edit_det.get("gradient_count", 0)),
        path_count=int(edit_det.get("shape_count", 0)),
        vetoes=vetoes,
        details={
            "hard_cut_score": round(hard_cut_score, 4),
            "hard_cuts": hc_det,
            "banding": band_det,
            "highlights": hl_det,
            "whitewash": ww_det,
            "shadow": sh_det,
            "translucency": tr_det,
            "aesthetic_pillars": aes_pillars,
            "editability": edit_det,
            "regions": region_summary,
        },
    )


# ---------------------------------------------------------------------------
# Public API 2: Per-Region Defect Detection (Fast, for M5 & Track Diagnostics)
# ---------------------------------------------------------------------------


def detect_region_defects(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
) -> RegionDefectReport:
    """Fast per-region 6-defect & shading coherence audit inside a region bbox patch."""
    orig_u8 = _ensure_rgb_u8(orig_patch)
    ren_u8 = _ensure_rgb_u8(ren_patch)
    m = np.asarray(mask, dtype=bool)
    pm = np.asarray(pure_mask, dtype=bool)
    if ren_u8.shape[:2] != orig_u8.shape[:2]:
        ren_u8 = cv2.resize(ren_u8, (orig_u8.shape[1], orig_u8.shape[0]), interpolation=cv2.INTER_AREA)

    active = pm if np.any(pm) else m
    if not np.any(active):
        return RegionDefectReport(
            mae=0.0,
            oklab_de_mean=0.0,
            oklab_de_p95=0.0,
            shading_coherence=1.0,
            banding_index=0.0,
            hard_cut_score=0.0,
            highlight_fragment_score=0.0,
            whitewash_score=0.0,
            shadow_contamination_score=0.0,
            translucency_retention=1.0,
            vetoes=[],
        )

    diff = np.abs(ren_u8.astype(np.float32) - orig_u8.astype(np.float32))
    mae = float(np.mean(diff[active]))

    ok_orig = _rgb_to_oklab100(orig_u8)
    ok_ren = _rgb_to_oklab100(ren_u8)
    de_vals = np.linalg.norm(ok_ren[active] - ok_orig[active], axis=1)
    oklab_de_mean = float(np.mean(de_vals))
    oklab_de_p95 = float(np.percentile(de_vals, 95))

    go0 = _vector_grad_mag(ok_orig, sigma=0.0)
    gr0 = _vector_grad_mag(ok_ren, sigma=0.0)
    go4 = _vector_grad_mag(ok_orig, sigma=3.0)

    hard_cut_score, _, _ = _detect_hard_cuts(ok_orig, ok_ren, go0, gr0, valid_mask=active, region_mode=True)
    banding_index, smooth_mask, _ = _detect_banding(ok_orig, ok_ren, go0, gr0, go4, valid_mask=active, region_mode=True)
    shading_cos = _shading_coherence(ok_orig, ok_ren, smooth_mask)
    hl_frag, _ = _detect_highlight_fragmentation(ok_orig, ok_ren, go0, gr0, region_mask=m)
    ww_score, _ = _detect_whitewash(ok_orig, ok_ren, go0, region_mask=m)
    shadow_score, sh_det = _detect_shadow_contamination(ok_orig, ok_ren, go0, pure_mask=active, region_mode=True)
    trans_ret = _detect_translucency_retention_region(orig_u8, ren_u8, m, active)

    vetoes: list[str] = []
    if hard_cut_score >= 0.35:
        vetoes.append("REGION_HARD_CUT")
    if banding_index >= 0.35:
        vetoes.append("REGION_BANDING")
    if hl_frag >= 0.40:
        vetoes.append("REGION_HIGHLIGHT_SHATTER")
    if ww_score >= 0.35:
        vetoes.append("REGION_WHITEWASH")
    if sh_det.get("swallowed_core", False) or shadow_score >= 0.40:
        vetoes.append("REGION_SHADOW_CONTAMINATION")
    if trans_ret < 0.45:
        vetoes.append("REGION_TRANSLUCENCY_VANISHED")
    if int(np.sum(smooth_mask)) >= 24 and shading_cos < 0.15:
        vetoes.append("REGION_SHADING_INVERTED")

    return RegionDefectReport(
        mae=round(mae, 4),
        oklab_de_mean=round(oklab_de_mean, 4),
        oklab_de_p95=round(oklab_de_p95, 4),
        shading_coherence=round(shading_cos, 4),
        banding_index=round(banding_index, 4),
        hard_cut_score=round(hard_cut_score, 4),
        highlight_fragment_score=round(hl_frag, 4),
        whitewash_score=round(ww_score, 4),
        shadow_contamination_score=round(shadow_score, 4),
        translucency_retention=round(trans_ret, 4),
        vetoes=vetoes,
    )


# ---------------------------------------------------------------------------
# Public API 3: Fast Pareto Scalar Objective for M5 Smart Selector
# ---------------------------------------------------------------------------


def evaluate_candidate_pareto(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    cand: MaterialCandidate,
) -> tuple[float, RegionDefectReport]:
    """Evaluate a MaterialCandidate for M5 Smart Selection (higher score = better).

    Returns (pareto_score, region_defect_report).
    Clean accurate compact candidates score near 80..100; defect-heavy or non-compliant
    candidates are penalized sharply (vetoed candidates incur strong negative penalties).
    """
    rep = detect_region_defects(orig_patch, ren_patch, mask, pure_mask)
    paint_aud = audit_candidate_paints(cand)

    vetoes = list(rep.vetoes)
    if paint_aud["non_finite_count"] > 0:
        vetoes.append("CAND_NON_FINITE_GEOM")
    if paint_aud["unsafe_focal_count"] > 0:
        vetoes.append("CAND_UNSAFE_FOCAL_RADIUS")
    if paint_aud["dark_dip_stop_count"] > 0:
        vetoes.append(f"CAND_DARK_DIP_STOP:{paint_aud['dark_dip_stop_count']}")

    # Incorporate candidate SVG stop dark dips into effective shadow contamination
    eff_shadow = rep.shadow_contamination_score
    if paint_aud["dark_dip_stop_count"] > 0:
        cand_dip_s = 1.0 - math.exp(-paint_aud["dark_dip_severity"] / 2.5)
        eff_shadow = float(np.clip(max(eff_shadow, 0.65 * cand_dip_s + 0.50 * eff_shadow), 0.0, 1.0))

    rep = RegionDefectReport(
        mae=rep.mae,
        oklab_de_mean=rep.oklab_de_mean,
        oklab_de_p95=rep.oklab_de_p95,
        shading_coherence=rep.shading_coherence,
        banding_index=rep.banding_index,
        hard_cut_score=rep.hard_cut_score,
        highlight_fragment_score=rep.highlight_fragment_score,
        whitewash_score=rep.whitewash_score,
        shadow_contamination_score=round(eff_shadow, 4),
        translucency_retention=rep.translucency_retention,
        vetoes=vetoes,
    )

    # 1. Perceptual accuracy (42 pts): OKLab mean + p95 + RGB MAE
    acc_pts = (
        20.0 * math.exp(-rep.oklab_de_mean / 5.5)
        + 10.0 * math.exp(-rep.oklab_de_p95 / 14.0)
        + 12.0 * math.exp(-rep.mae / 12.0)
    )

    # 2. 3D Shading smoothness & coherence (23 pts)
    coh_norm = float(np.clip((rep.shading_coherence + 0.15) / 1.15, 0.0, 1.0))
    shade_pts = 13.0 * coh_norm + 10.0 * (1.0 - rep.banding_index)

    # 3. 6-Defect Purity (35 pts)
    defect_pen = (
        10.0 * rep.banding_index
        + 10.0 * rep.hard_cut_score
        + 7.0 * rep.highlight_fragment_score
        + 6.0 * rep.whitewash_score
        + 10.0 * rep.shadow_contamination_score
        + 11.0 * (1.0 - rep.translucency_retention)
    )
    purity_pts = max(-20.0, 35.0 - defect_pen)

    # 4. Illustrator Compactness / Pareto Complexity Budget Penalty
    # Gently prefers simpler/cleaner SVG representations when visual quality is tied!
    paints = cand.paint_count()
    prims = cand.primitive_count()
    stops = int(paint_aud["total_stops"])
    c_cost = max(0.0, float(cand.complexity_cost))
    complexity_pen = (
        0.55 * max(0.0, c_cost - 1.0)
        + 0.45 * max(0, paints - 1)
        + 0.25 * max(0, prims - 1)
        + 0.08 * max(0, stops - 6)
    )
    complexity_pen = min(14.0, complexity_pen)

    # 5. Hard Veto Gate Penalties
    veto_pen = 0.0
    for v in vetoes:
        if v.startswith("CAND_NON_FINITE") or v.startswith("CAND_UNSAFE_FOCAL"):
            veto_pen += 80.0
        elif v.startswith("REGION_TRANSLUCENCY_VANISHED") or v.startswith("REGION_SHADOW_CONTAMINATION"):
            veto_pen += 30.0
        elif v.startswith("CAND_DARK_DIP_STOP"):
            veto_pen += 18.0
        else:
            veto_pen += 22.0

    score = float(acc_pts + shade_pts + purity_pts - complexity_pen - veto_pen)
    return round(score, 4), rep


def score_candidate_pareto(
    orig_patch: np.ndarray,
    ren_patch: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
    cand: MaterialCandidate,
) -> float:
    """Fast scalar Pareto utility objective for M5 smart per-object selection (higher = better)."""
    score, _ = evaluate_candidate_pareto(orig_patch, ren_patch, mask, pure_mask, cand)
    return score
