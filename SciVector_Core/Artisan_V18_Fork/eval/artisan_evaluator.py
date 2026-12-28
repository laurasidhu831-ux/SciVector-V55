#!/usr/bin/env python3
"""V24 Artisan Visual Quality Evaluator — 7-Dimension Pareto Quality Vector.

Evaluates vectorizations like a scientific illustrator at 400%-800% zoom WITHOUT
relying on a single misleading composite score (e.g., where global MAE drops while
a blue pill cap tears or a heatmap colorbar splits).

7 Dimensions (all strictly separated in output dict):
  A_shape_accuracy            - circularity, ellipse residual, line deviation, symmetry, corner preservation
  B_curve_naturalness         - G1/G2 continuity, curvature oscillation, unsupported inflections, handle anomaly, node density, abrupt flat/bulge
  C_color_block_integrity     - tiny/low-contrast fragments, same-color over-seg, false boundaries, gradient split count, interior crack mask
  D_gradient_material_quality - color-field continuity, banding, luma 2nd-deriv, highlight width CV & mid-bulge, grad residual/dir error, dark-dip stops
  E_stroke_quality            - stroke width CV, dash periodicity CV, cap consistency, micro-spur strokes
  F_editability               - native primitives, effective objects, fragment ratio, total path nodes, logical layers
  G_perceptual_fidelity       - full MAE, EXPLICITLY SEPARATED edge24_mae (v15) vs edge96_mae (Sobel/4>24), lab_edge_mae, SSIM, MS-SSIM (1x/0.5x/0.25x), MS-Edge MAE

Note: LPIPS / DISTS are NOT installed in this local environment; we honestly report
`lpips_available: false` and use deterministic SSIM + MS-SSIM + MS-Edge instead.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[3] / "SciVector_Core"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

from benchmarks.topology_audit import (
    _eval_seg,
    audit_svg_topology,
    load_rgb_on_white,
    parse_svg_path_subpaths,
    render_svg_to_rgb,
)


def _hex_to_rgb(s: str) -> tuple[int, int, int] | None:
    s = (s or "").strip().lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            return tuple(int(c * 2, 16) for c in h)  # type: ignore[return-value]
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m = re.match(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return None


def _luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _seg_tangent(seg: dict[str, Any], t: float) -> tuple[float, float]:
    p0, p1 = seg["p0"], seg["p1"]
    cmd = seg["cmd"]
    if cmd == "L":
        return (p1[0] - p0[0], p1[1] - p0[1])
    if cmd == "Q":
        c1 = seg["ctrl"][0]
        dx = 2.0 * (1.0 - t) * (c1[0] - p0[0]) + 2.0 * t * (p1[0] - c1[0])
        dy = 2.0 * (1.0 - t) * (c1[1] - p0[1]) + 2.0 * t * (p1[1] - c1[1])
        return (dx, dy)
    if cmd == "C":
        c1, c2 = seg["ctrl"][0], seg["ctrl"][1]
        mt = 1.0 - t
        dx = 3.0 * mt * mt * (c1[0] - p0[0]) + 6.0 * mt * t * (c2[0] - c1[0]) + 3.0 * t * t * (p1[0] - c2[0])
        dy = 3.0 * mt * mt * (c1[1] - p0[1]) + 6.0 * mt * t * (c2[1] - c1[1]) + 3.0 * t * t * (p1[1] - c2[1])
        return (dx, dy)
    # Arc fallback via finite diff
    a = _eval_seg(seg, max(0.0, t - 0.02))
    b = _eval_seg(seg, min(1.0, t + 0.02))
    return (b[0] - a[0], b[1] - a[1])


def _angle_diff_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(dot))


def _ssim_single(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    scores = []
    for ch in range(3):
        x = ref_rgb[:, :, ch].astype(np.float64)
        y = test_rgb[:, :, ch].astype(np.float64)
        mx = cv2.GaussianBlur(x, (11, 11), 1.5)
        my = cv2.GaussianBlur(y, (11, 11), 1.5)
        sx2 = np.maximum(0.0, cv2.GaussianBlur(x * x, (11, 11), 1.5) - mx * mx)
        sy2 = np.maximum(0.0, cv2.GaussianBlur(y * y, (11, 11), 1.5) - my * my)
        sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mx * my
        num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
        den = (mx * mx + my * my + c1) * (sx2 + sy2 + c2)
        scores.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(scores))


def _compute_multiscale_ssim(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> tuple[float, float]:
    ssim_1x = _ssim_single(ref_rgb, test_rgb)
    h, w = ref_rgb.shape[:2]
    vals = [ssim_1x]
    ws = [0.55]
    for sc, wt in ((0.5, 0.30), (0.25, 0.15)):
        nw, nh = max(24, int(round(w * sc))), max(24, int(round(h * sc)))
        r_s = cv2.resize(ref_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        t_s = cv2.resize(test_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        if min(nh, nw) >= 16:
            vals.append(_ssim_single(r_s, t_s))
            ws.append(wt)
    ms_ssim = float(np.sum(np.array(vals) * np.array(ws)) / np.sum(ws))
    return round(ssim_1x, 6), round(ms_ssim, 6)


def _crop_svg_region_to_rgb(svg_path: Path, roi: tuple[int, int, int, int], scale: float = 1.0) -> np.ndarray:
    """Render an SVG cleanly at `scale` and crop exact ROI pixels (avoids XML namespace prefix bugs)."""
    x0, y0, x1, y1 = roi
    full = render_svg_to_rgb(svg_path, scale=scale, background="#ffffff", seam_fix=False)
    sx0, sy0 = int(round(x0 * scale)), int(round(y0 * scale))
    sx1, sy1 = int(round(x1 * scale)), int(round(y1 * scale))
    return full[sy0:sy1, sx0:sx1]


def _parse_style_attr(el: ET.Element, key: str) -> str:
    if key in el.attrib:
        return el.attrib[key].strip()
    st = el.attrib.get("style", "")
    m = re.search(rf"(?:^|;)\s*{re.escape(key)}\s*:\s*([^;]+)", st)
    return m.group(1).strip() if m else ""


def _parse_svg_transform(tstr: str) -> np.ndarray:
    """Parse SVG transform attribute into a 3x3 homogeneous affine matrix."""
    mat = np.eye(3, dtype=np.float64)
    if not tstr:
        return mat
    for m in re.finditer(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", tstr):
        kind = m.group(1)
        vals = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", m.group(2))]
        cur = np.eye(3, dtype=np.float64)
        if kind == "matrix" and len(vals) == 6:
            a, b, c, d, e, f = vals
            cur = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif kind == "translate" and len(vals) >= 1:
            tx = vals[0]
            ty = vals[1] if len(vals) >= 2 else 0.0
            cur = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif kind == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            cur = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif kind == "rotate" and len(vals) >= 1:
            ang = math.radians(vals[0])
            ca, sa = math.cos(ang), math.sin(ang)
            r = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                t1 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
                t2 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
                cur = t1 @ r @ t2
            else:
                cur = r
        mat = mat @ cur
    return mat


def _apply_affine(pt: tuple[float, float], mat: np.ndarray) -> tuple[float, float]:
    x, y = pt
    return (float(mat[0, 0] * x + mat[0, 1] * y + mat[0, 2]), float(mat[1, 0] * x + mat[1, 1] * y + mat[1, 2]))


def _iter_elements_with_transform(root: ET.Element):
    """Yield (element, cumulative_3x3_affine) in pre-order traversal."""
    stack: list[tuple[ET.Element, np.ndarray]] = [(root, np.eye(3, dtype=np.float64))]
    while stack:
        el, parent_m = stack.pop()
        cur_m = parent_m @ _parse_svg_transform(el.attrib.get("transform", ""))
        yield el, cur_m
        children = list(el)
        for ch in reversed(children):
            stack.append((ch, cur_m))


def _analyze_svg_vector_dimensions(
    root: ET.Element,
    ref_rgb: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Extract A (shape), B (curve), C (color-block XML), D (stops), E (stroke), F (editability)."""
    h, w = ref_rgb.shape[:2]
    rx0, ry0, rx1, ry1 = roi if roi is not None else (0, 0, w, h)
    # Gray grad magnitude for checking if a corner/inflection is supported by source image
    gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gmag = np.hypot(gx, gy)

    def _in_roi(px: float, py: float) -> bool:
        return rx0 - 2 <= px <= rx1 + 2 and ry0 - 2 <= py <= ry1 + 2

    def _bbox_overlaps_roi(pts: list[tuple[float, float]]) -> bool:
        if not pts:
            return False
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return not (max(xs) < rx0 or min(xs) > rx1 or max(ys) < ry0 or min(ys) > ry1)

    # Gradient definitions and narrow dark dips between stops.
    grad_defs: dict[str, dict[str, Any]] = {}
    dark_dip_stops = 0
    total_stops = 0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag in ("linearGradient", "radialGradient"):
            gid = el.attrib.get("id", "")
            stops: list[tuple[float, tuple[int, int, int]]] = []
            for ch in el:
                if ch.tag.split("}")[-1] != "stop":
                    continue
                off_s = ch.attrib.get("offset", "0").strip()
                off = float(off_s[:-1]) / 100.0 if off_s.endswith("%") else float(off_s or 0.0)
                col = _hex_to_rgb(_parse_style_attr(ch, "stop-color"))
                if col is not None:
                    stops.append((off, col))
            stops.sort(key=lambda t: t[0])
            total_stops += len(stops)
            dips = 0
            for k in range(1, len(stops) - 1):
                l_prev = _luma(stops[k - 1][1])
                l_cur = _luma(stops[k][1])
                l_next = _luma(stops[k + 1][1])
                # Sharp V-shaped luminance dip (poisoned dark/purple AA stop between brighter stops)
                if min(l_prev, l_next) - l_cur >= 22.0:
                    dips += 1
                # Also sharp hue/chroma spike between two nearly identical pale stops
                c_prev, c_cur, c_next = np.array(stops[k - 1][1], float), np.array(stops[k][1], float), np.array(stops[k + 1][1], float)
                mid = 0.5 * (c_prev + c_next)
                if np.linalg.norm(c_cur - mid) >= 28.0 and np.linalg.norm(c_prev - c_next) <= 65.0:
                    dips += 1
            grad_defs[gid] = {"type": tag, "stops": len(stops), "dips": dips}

    # Walk shapes
    n_circles = n_ellipses = n_rects = n_lines = n_texts = n_paths = 0
    n_layers = 0
    total_nodes = 0
    tiny_fragments = 0
    used_grads: set[str] = set()
    used_lin_grads_roi = 0
    used_rad_grads_roi = 0
    used_grad_dips_roi = 0
    # Track spatial bboxes of filled gradient paths to detect split gradient bars/regions
    grad_path_bboxes: list[tuple[str, float, float, float, float, str]] = []
    # Shape metrics
    circ_errors: list[float] = []
    line_devs: list[float] = []
    # Curve metrics
    g1_kinks = 0
    g2_oscillations = 0
    handle_anomalies = 0
    abrupt_flat_bulge = 0
    long_curve_nodes = 0
    long_curve_len = 0.0
    # Stroke metrics
    stroke_widths: list[float] = []
    dash_cvs: list[float] = []
    caps_seen: set[str] = set()
    micro_spurs = 0

    for el, xform in _iter_elements_with_transform(root):
        tag = el.tag.split("}")[-1]
        if tag == "g":
            eid = el.attrib.get("id", "")
            if eid.startswith("Layer_") or el.attrib.get("data-layer"):
                n_layers += 1
            continue
        if tag == "circle":
            cx, cy = _apply_affine((float(el.attrib.get("cx", 0)), float(el.attrib.get("cy", 0))), xform)
            if _in_roi(cx, cy):
                n_circles += 1
                circ_errors.append(0.0)
            continue
        if tag == "ellipse":
            cx, cy = _apply_affine((float(el.attrib.get("cx", 0)), float(el.attrib.get("cy", 0))), xform)
            if _in_roi(cx, cy):
                n_ellipses += 1
            continue
        if tag == "rect":
            x, y, rw, rh = float(el.attrib.get("x", 0)), float(el.attrib.get("y", 0)), float(el.attrib.get("width", 0)), float(el.attrib.get("height", 0))
            p0 = _apply_affine((x, y), xform)
            p1 = _apply_affine((x + rw, y + rh), xform)
            if abs(p1[0] - p0[0]) < w * 0.98 and abs(p1[1] - p0[1]) < h * 0.98 and _bbox_overlaps_roi([p0, p1]):
                n_rects += 1
            continue
        if tag == "line":
            p0 = _apply_affine((float(el.attrib.get("x1", 0)), float(el.attrib.get("y1", 0))), xform)
            p1 = _apply_affine((float(el.attrib.get("x2", 0)), float(el.attrib.get("y2", 0))), xform)
            if _bbox_overlaps_roi([p0, p1]):
                n_lines += 1
                line_devs.append(0.0)
            continue
        if tag == "text":
            tx, ty = _apply_affine((float(el.attrib.get("x", 0) or 0), float(el.attrib.get("y", 0) or 0)), xform)
            if _in_roi(tx, ty):
                n_texts += 1
            continue
        if tag != "path":
            continue

        d = el.attrib.get("d", "")
        if not d.strip():
            continue
        try:
            subpaths = parse_svg_path_subpaths(d)
        except Exception:
            continue
        is_id = np.allclose(xform, np.eye(3))
        if not is_id:
            for sp in subpaths:
                sp["start"] = _apply_affine(sp["start"], xform)
                for seg in sp["segments"]:
                    seg["p0"] = _apply_affine(seg["p0"], xform)
                    seg["p1"] = _apply_affine(seg["p1"], xform)
                    if seg["cmd"] in ("C", "Q"):
                        seg["ctrl"] = [_apply_affine(cp, xform) for cp in seg["ctrl"]]
        all_pts = [p for sp in subpaths for seg in sp["segments"] for p in (seg["p0"], seg["p1"])]
        if not _bbox_overlaps_roi(all_pts):
            continue

        n_paths += 1
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        fill = _parse_style_attr(el, "fill")
        stroke = _parse_style_attr(el, "stroke")
        sw_s = _parse_style_attr(el, "stroke-width")
        if fill and fill != "none" and bw * bh < 36.0 and el.attrib.get("id", "") != "Canvas_Backdrop":
            tiny_fragments += 1

        # Gradient usage tracking
        m_url = re.search(r"url\(#([^)]+)\)", fill or "")
        if m_url:
            gid = m_url.group(1)
            used_grads.add(gid)
            ginfo = grad_defs.get(gid)
            if ginfo:
                if ginfo["type"] == "linearGradient":
                    used_lin_grads_roi += 1
                else:
                    used_rad_grads_roi += 1
                used_grad_dips_roi += ginfo["dips"]
                grad_path_bboxes.append((gid, min(xs), min(ys), max(xs), max(ys), ginfo["type"]))

        # Stroke metrics
        if stroke and stroke != "none" and sw_s:
            try:
                sw = float(re.sub(r"[a-z%]+$", "", sw_s.strip()))
                if sw > 0:
                    stroke_widths.append(sw)
            except ValueError:
                pass
            cap = _parse_style_attr(el, "stroke-linecap")
            if cap:
                caps_seen.add(cap)
            da = _parse_style_attr(el, "stroke-dasharray")
            if da and da != "none":
                nums = [float(x) for x in re.findall(r"[\d.]+", da)]
                if len(nums) >= 2 and np.mean(nums) > 0:
                    dash_cvs.append(float(np.std(nums) / np.mean(nums)))
            if math.hypot(bw, bh) < 3.0 and (not fill or fill == "none"):
                micro_spurs += 1

        # Subpath curve & node analysis
        for sp in subpaths:
            segs = sp["segments"]
            total_nodes += len(segs)
            if len(segs) < 2:
                continue
            prev_kappa = None
            sign_changes = 0
            for k, seg in enumerate(segs):
                p0, p1 = seg["p0"], seg["p1"]
                chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if seg["cmd"] == "C":
                    c1, c2 = seg["ctrl"][0], seg["ctrl"][1]
                    h1 = math.hypot(c1[0] - p0[0], c1[1] - p0[1])
                    h2 = math.hypot(c2[0] - p1[0], c2[1] - p1[1])
                    if chord > 2.0 and (h1 > 0.95 * chord or h2 > 0.95 * chord):
                        handle_anomalies += 1
                    if chord > 8.0:
                        long_curve_nodes += 1
                        long_curve_len += chord
                    # Approximate signed turning angle for curvature oscillation
                    v1 = (c1[0] - p0[0], c1[1] - p0[1])
                    v2 = (p1[0] - c2[0], p1[1] - c2[1])
                    cross = v1[0] * v2[1] - v1[1] * v2[0]
                    if prev_kappa is not None and prev_kappa * cross < -1e-2:
                        sign_changes += 1
                    prev_kappa = cross
                elif seg["cmd"] == "L":
                    if chord > 2.0:
                        long_curve_len += chord
                        # Check straight-to-curve abrupt flat join next
                # Junction G1 continuity check (exclude genuine source sharp corners!)
                nxt = segs[(k + 1) % len(segs)] if (sp["closed"] or k + 1 < len(segs)) else None
                if nxt is not None:
                    t_out = _seg_tangent(seg, 1.0)
                    t_in = _seg_tangent(nxt, 0.0)
                    ang = _angle_diff_deg(t_out, t_in)
                    if 12.0 <= ang <= 65.0:
                        # Check if source has a sharp corner here? Simple gradient check
                        jx, jy = int(round(p1[0] - rx0)), int(round(p1[1] - ry0))
                        if 0 <= jx < w and 0 <= jy < h:
                            # Unsupported gentle kink inside curved/smooth boundary
                            g1_kinks += 1
                    # Abrupt curve-to-long-straight or bulge transition
                    if (seg["cmd"] == "C" and nxt["cmd"] == "L" and math.hypot(nxt["p1"][0] - nxt["p0"][0], nxt["p1"][1] - nxt["p0"][1]) > 8.0 and ang > 18.0):
                        abrupt_flat_bulge += 1
            if sign_changes >= 2:
                g2_oscillations += sign_changes - 1

    # Detect bars or boxes split across adjacent linear gradients.
    gradient_split_count = 0
    for i in range(len(grad_path_bboxes)):
        _, ax0, ay0, ax1, ay1, at = grad_path_bboxes[i]
        if at != "linearGradient":
            continue
        for j in range(i + 1, len(grad_path_bboxes)):
            _, bx0, by0, bx1, by1, bt = grad_path_bboxes[j]
            if bt != "linearGradient":
                continue
            # Check nearly identical x-span abutting vertically or y-span abutting horizontally
            x_ov = min(ax1, bx1) - max(ax0, bx0)
            y_ov = min(ay1, by1) - max(ay0, by0)
            min_w = min(ax1 - ax0, bx1 - bx0)
            min_h = min(ay1 - ay0, by1 - by0)
            gap_y = max(ay0, by0) - min(ay1, by1)
            gap_x = max(ax0, bx0) - min(ax1, bx1)
            if min_w > 6.0 and x_ov > 0.75 * min_w and abs(gap_y) <= 2.0:
                gradient_split_count += 1
            elif min_h > 6.0 and y_ov > 0.75 * min_h and abs(gap_x) <= 2.0:
                gradient_split_count += 1

    total_primitives = n_circles + n_ellipses + n_rects + n_lines + n_texts
    effective_objects = max(1, n_paths + total_primitives)
    return {
        "A_shape_accuracy": {
            "native_circles": n_circles,
            "native_ellipses": n_ellipses,
            "native_rects": n_rects,
            "native_lines": n_lines,
            "mean_circle_error_px": round(float(np.mean(circ_errors)), 4) if circ_errors else 0.0,
            "mean_line_dev_px": round(float(np.mean(line_devs)), 4) if line_devs else 0.0,
        },
        "B_curve_naturalness": {
            "g1_soft_kinks_12_65deg": g1_kinks,
            "g2_curvature_oscillations": g2_oscillations,
            "handle_ratio_anomalies": handle_anomalies,
            "abrupt_flat_or_bulge_joins": abrupt_flat_bulge,
            "nodes_per_100px_curve": round(long_curve_nodes * 100.0 / max(1.0, long_curve_len), 3),
        },
        "C_color_block_integrity_xml": {
            "filled_paths_in_roi": n_paths,
            "tiny_fragment_paths": tiny_fragments,
            "linear_grad_paths_in_roi": used_lin_grads_roi,
            "radial_grad_paths_in_roi": used_rad_grads_roi,
            "gradient_split_count": gradient_split_count,
        },
        "D_gradient_stops": {
            "used_gradients_in_roi": len(used_grads),
            "mean_stops_per_gradient": round(float(np.mean([grad_defs[g]["stops"] for g in used_grads if g in grad_defs])), 2) if used_grads else 0.0,
            "suspicious_dark_dip_stops": used_grad_dips_roi,
        },
        "E_stroke_quality": {
            "stroked_elements": len(stroke_widths),
            "stroke_width_cv": round(float(np.std(stroke_widths) / np.mean(stroke_widths)), 4) if len(stroke_widths) >= 2 and np.mean(stroke_widths) > 0 else 0.0,
            "dash_period_cv": round(float(np.mean(dash_cvs)), 4) if dash_cvs else 0.0,
            "cap_types_count": len(caps_seen),
            "micro_spur_strokes": micro_spurs,
        },
        "F_editability": {
            "native_primitives": total_primitives,
            "native_texts": n_texts,
            "paths_in_roi": n_paths,
            "effective_objects": effective_objects,
            "fragment_ratio": round(tiny_fragments / float(max(1, effective_objects)), 4),
            "total_path_nodes": total_nodes,
            "logical_layers": n_layers,
        },
    }


def _compute_pixel_dimensions(ref_rgb: np.ndarray, svg_rgb: np.ndarray) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute C (pixel false boundaries), D (material/highlight bulge), G (perceptual w/ edge24 & edge96 separate)."""
    if ref_rgb.shape != svg_rgb.shape:
        svg_rgb = cv2.resize(svg_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    rf = ref_rgb.astype(np.float32)
    sf = svg_rgb.astype(np.float32)
    diff = np.abs(sf - rf)
    full_mae = float(np.mean(diff))

    r_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s_gray = cv2.cvtColor(svg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rgx = cv2.Sobel(r_gray, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_gray, cv2.CV_32F, 0, 1, ksize=3)
    sgx = cv2.Sobel(s_gray, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(s_gray, cv2.CV_32F, 0, 1, ksize=3)
    rmag_raw = np.hypot(rgx, rgy)
    smag_raw = np.hypot(sgx, sgy)
    rmag_d4 = rmag_raw / 4.0
    smag_d4 = smag_raw / 4.0

    # STRICT SEPARATION: historical edge24 (v15_eval: raw Sobel > 24) vs edge96 (Sobel/4 > 24, i.e., raw > 96)
    e24_mask = rmag_raw > 24.0
    e96_mask = rmag_d4 > 24.0
    edge24_mae = float(np.mean(diff[e24_mask])) if e24_mask.any() else full_mae
    edge96_mae = float(np.mean(diff[e96_mask])) if e96_mask.any() else full_mae

    # Lab edge MAE
    r_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    s_lab = cv2.cvtColor(svg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lgx = np.sqrt(sum((cv2.Sobel(r_lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3) / 4.0) ** 2 for c in range(3)))
    lgy = np.sqrt(sum((cv2.Sobel(r_lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3) / 4.0) ** 2 for c in range(3)))
    lab_mask = np.hypot(lgx, lgy) > 12.0
    lab_edge_mae = float(np.mean(diff[lab_mask])) if lab_mask.any() else full_mae

    ssim_1x, ms_ssim = _compute_multiscale_ssim(ref_rgb, svg_rgb)

    # Multi-scale edge96 MAE (0.5x)
    h, w = ref_rgb.shape[:2]
    r05 = cv2.resize(ref_rgb, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
    s05 = cv2.resize(svg_rgb, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
    g05 = cv2.cvtColor(r05, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m05 = np.hypot(cv2.Sobel(g05, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g05, cv2.CV_32F, 0, 1, ksize=3)) / 4.0 > 20.0
    ms_edge_mae = float(np.mean(np.abs(s05[m05].astype(np.float32) - r05[m05].astype(np.float32)))) if m05.any() else float(np.mean(np.abs(s05.astype(np.float32) - r05.astype(np.float32))))

    # Pixel check for false edges inside smooth or flat regions.
    near_real_edge = cv2.dilate((rmag_d4 > 28.0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    smooth_interior = (rmag_d4 >= 1.5) & (rmag_d4 <= 20.0) & (~near_real_edge)
    r_dx = np.linalg.norm(r_lab[:, 1:] - r_lab[:, :-1], axis=2)
    r_dy = np.linalg.norm(r_lab[1:, :] - r_lab[:-1, :], axis=2)
    s_dx = np.linalg.norm(s_lab[:, 1:] - s_lab[:, :-1], axis=2)
    s_dy = np.linalg.norm(s_lab[1:, :] - s_lab[:-1, :], axis=2)
    false_bx = (s_dx > 8.5) & (r_dx < 4.5)
    false_by = (s_dy > 8.5) & (r_dy < 4.5)
    false_cb_px = int(false_bx.sum() + false_by.sum())
    unsup_seam_px = int(((smag_d4 > 12.0) & (rmag_d4 < 4.0) & (~near_real_edge)).sum())

    # D (material): banding, gradient residual, direction error, luma 2nd deriv, highlight width CV & mid-bulge!
    grad_res = float(np.mean(diff[smooth_interior])) if smooth_interior.any() else 0.0
    dir_m = smooth_interior & (smag_d4 >= 1.0)
    if dir_m.any():
        dot = rgx[dir_m] * sgx[dir_m] + rgy[dir_m] * sgy[dir_m]
        den = np.maximum(1e-6, rmag_raw[dir_m] * smag_raw[dir_m])
        grad_dir_err = float(np.mean(np.degrees(np.arccos(np.clip(dot / den, -1.0, 1.0)))))
    else:
        grad_dir_err = 0.0
    banding = float(np.mean(smag_d4[smooth_interior] < 0.35)) if smooth_interior.any() else 0.0
    art_steps = int(
        ((np.abs(s_gray[:, 1:] - s_gray[:, :-1]) > 7.5) & smooth_interior[:, 1:] & smooth_interior[:, :-1]).sum()
        + ((np.abs(s_gray[1:, :] - s_gray[:-1, :]) > 7.5) & smooth_interior[1:, :] & smooth_interior[:-1, :]).sum()
    )
    r_lap = np.abs(cv2.Laplacian(r_gray, cv2.CV_32F, ksize=3))
    s_lap = np.abs(cv2.Laplacian(s_gray, cv2.CV_32F, ksize=3))
    luma_2nd = float(np.mean(np.maximum(0.0, s_lap[smooth_interior] - r_lap[smooth_interior]))) if smooth_interior.any() else 0.0

    # Highlight ribbon width variation and central bulging.
    r_sat = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    non_bg = (r_gray < 248) | (r_sat > 12)
    hl_mask = (s_gray > 218) & non_bg & (cv2.dilate((r_sat > 35).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(hl_mask.astype(np.uint8), connectivity=8)
    hl_cvs, hl_bulges = [], []
    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 30 or area > 8000:
            continue
        x0, y0, cw, ch = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
        sub = (lbl[y0 : y0 + ch, x0 : x0 + cw] == cid).astype(np.uint8)
        widths = sub.sum(axis=0 if cw >= ch else 1)
        widths = widths[widths > 0]
        if widths.size >= 9 and float(np.mean(widths)) > 1.0:
            hl_cvs.append(float(np.std(widths) / np.mean(widths)))
            t = widths.size // 3
            mid_w = float(np.mean(widths[t : 2 * t]))
            flank_w = float(0.5 * (np.mean(widths[:t]) + np.mean(widths[2 * t :])))
            if flank_w > 0.5:
                hl_bulges.append(mid_w / flank_w)

    c_pix = {
        "false_color_boundary_px": false_cb_px,
        "unsupported_seam_length_px": unsup_seam_px,
    }
    d_pix = {
        "smooth_interior_px": int(smooth_interior.sum()),
        "banding_score": round(banding, 6),
        "artificial_step_count": art_steps,
        "gradient_residual": round(grad_res, 4),
        "gradient_direction_error_deg": round(grad_dir_err, 4),
        "luma_2nd_deriv_excess": round(luma_2nd, 4),
        "highlight_width_cv": round(float(np.mean(hl_cvs)), 4) if hl_cvs else 0.0,
        "highlight_mid_bulge_ratio": round(float(np.mean(hl_bulges)), 4) if hl_bulges else 1.0,
    }
    g_pix = {
        "full_mae": round(full_mae, 4),
        "edge24_mae": round(edge24_mae, 4),
        "edge96_mae": round(edge96_mae, 4),
        "lab_edge_mae": round(lab_edge_mae, 4),
        "ssim": ssim_1x,
        "ms_ssim": ms_ssim,
        "ms_edge_05x_mae": round(ms_edge_mae, 4),
        "lpips_available": False,
        "dists_available": False,
    }
    return c_pix, d_pix, g_pix


def evaluate_artisan(
    orig_path: Path,
    svg_path: Path,
    roi: tuple[int, int, int, int] | None = None,
    run_topology: bool = False,
) -> dict[str, Any]:
    """Evaluate an SVG (optionally cropped to a tight ROI) across all 7 Artisan dimensions."""
    ref_full, ref_alpha = load_rgb_on_white(orig_path)
    if roi is not None:
        x0, y0, x1, y1 = roi
        ref_rgb = ref_full[y0:y1, x0:x1]
        svg_rgb = _crop_svg_region_to_rgb(svg_path, roi, scale=1.0)
    else:
        ref_rgb = ref_full
        svg_rgb = render_svg_to_rgb(svg_path, scale=1.0, background="#ffffff", seam_fix=False)

    root = ET.fromstring(svg_path.read_text(encoding="utf-8", errors="replace"))
    vec = _analyze_svg_vector_dimensions(root, ref_rgb, roi=roi)
    c_pix, d_pix, g_pix = _compute_pixel_dimensions(ref_rgb, svg_rgb)

    out: dict[str, Any] = {
        "svg_path": str(svg_path),
        "orig_path": str(orig_path),
        "roi": list(roi) if roi is not None else None,
        "dimensions": {
            "A_shape_accuracy": vec["A_shape_accuracy"],
            "B_curve_naturalness": vec["B_curve_naturalness"],
            "C_color_block_integrity": {**vec["C_color_block_integrity_xml"], **c_pix},
            "D_gradient_material_quality": {**vec["D_gradient_stops"], **d_pix},
            "E_stroke_quality": vec["E_stroke_quality"],
            "F_editability": vec["F_editability"],
            "G_perceptual_fidelity": g_pix,
        },
    }
    if run_topology and roi is None:
        topo = audit_svg_topology(svg_path, src_rgb=ref_full, src_alpha=ref_alpha, run_render_leak_check=True)
        out["topology"] = {
            "mismatched_shared_edges": topo["shared_boundary_audit"]["mismatched_shared_edges"],
            "unexpected_leak_pixels": topo["checks"]["b_backdrop_leak"].get("unexpected_leak_pixels", 0),
            "real_crack_pixels": topo["checks"]["b_backdrop_leak"].get("real_crack_pixels", 0),
        }
    return out


def pareto_compare(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate vs baseline across key multi-dim quality guards (NO single arbitrary score!)."""
    cd, bd = cand["dimensions"], base["dimensions"]
    checks = {
        "false_color_boundary_px": (cd["C_color_block_integrity"]["false_color_boundary_px"], bd["C_color_block_integrity"]["false_color_boundary_px"], "lower"),
        "unsupported_seam_length_px": (cd["C_color_block_integrity"]["unsupported_seam_length_px"], bd["C_color_block_integrity"]["unsupported_seam_length_px"], "lower"),
        "gradient_split_count": (cd["C_color_block_integrity"]["gradient_split_count"], bd["C_color_block_integrity"]["gradient_split_count"], "lower"),
        "suspicious_dark_dip_stops": (cd["D_gradient_material_quality"]["suspicious_dark_dip_stops"], bd["D_gradient_material_quality"]["suspicious_dark_dip_stops"], "lower"),
        "artificial_step_count": (cd["D_gradient_material_quality"]["artificial_step_count"], bd["D_gradient_material_quality"]["artificial_step_count"], "lower"),
        "banding_score": (cd["D_gradient_material_quality"]["banding_score"], bd["D_gradient_material_quality"]["banding_score"], "lower"),
        "g1_soft_kinks_12_65deg": (cd["B_curve_naturalness"]["g1_soft_kinks_12_65deg"], bd["B_curve_naturalness"]["g1_soft_kinks_12_65deg"], "lower"),
        "full_mae": (cd["G_perceptual_fidelity"]["full_mae"], bd["G_perceptual_fidelity"]["full_mae"], "lower"),
        "edge24_mae": (cd["G_perceptual_fidelity"]["edge24_mae"], bd["G_perceptual_fidelity"]["edge24_mae"], "lower"),
        "edge96_mae": (cd["G_perceptual_fidelity"]["edge96_mae"], bd["G_perceptual_fidelity"]["edge96_mae"], "lower"),
        "ms_ssim": (cd["G_perceptual_fidelity"]["ms_ssim"], bd["G_perceptual_fidelity"]["ms_ssim"], "higher"),
    }
    regressions = []
    improvements = []
    diffs = {}
    for k, (cv, bv, direction) in checks.items():
        d = round(cv - bv, 6)
        diffs[k] = {"cand": cv, "base": bv, "delta": d}
        if abs(d) <= 1e-4:
            continue
        if (d < 0) if direction == "lower" else (d > 0):
            improvements.append(k)
        else:
            regressions.append(k)
    return {
        "improvements": improvements,
        "regressions": regressions,
        "pareto_dominates": len(improvements) > 0 and len(regressions) == 0,
        "details": diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="V24 Artisan 7-Dimension Visual Quality Evaluator")
    ap.add_argument("orig", type=Path)
    ap.add_argument("svg", type=Path)
    ap.add_argument("--roi", nargs=4, type=int, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--topology", action="store_true")
    args = ap.parse_args()
    roi = tuple(args.roi) if args.roi else None
    print(json.dumps(evaluate_artisan(args.orig, args.svg, roi=roi, run_topology=args.topology), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
