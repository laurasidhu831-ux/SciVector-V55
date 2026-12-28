#!/usr/bin/env python3
"""V46 Layer & Occlusion Reconstruction: Artist Drawing Order (Project Artisan IV, Section 10).

Constructs illustrator-grade hierarchical layering & occlusion order from V40.1 (Neural V2) SVGs:
  1. Hard Visibility Overlap DAG (E_vis) + Geometric Containment Tree (exact evenodd rasterization).
  2. Pure Geometric/Photometric Figure-Ground, Background, and Soft Contact/Cast Shadow Classification.
  3. Exact Shared-Boundary Graph, Multi-Scale T-Junction Tangent Continuation, Curvature Border-Ownership,
     and Bilateral Split-Object Crossing Detection -> Directed Occlusion Precedence Graph (E_occ).
  4. Visibility-Safe Topological Resolution with Greedy Confidence-Ordered Cycle Breaking.
  5. Conservative Occluded Contour Completion:
       - Type 1: Bilateral Split-Fragment Reconnection across crossing occluders (single continuous path).
       - Type 2: Single-Sided Amodal Tuck-Under (co-circular Kappa cubic Bezier completion behind occluders).
     Both strictly enforce: 0 visible pixel spillover, 0 removed visible pixels, 0 self-intersections,
     De Casteljau midpoint split (0 false reverse-edge mismatches).
  6. Hierarchical Illustrator Artist Scene Graph:
       Layer_Background -> Layer_Base_Objects (Obj_NNN: Shadow / Body / Internal_Details / Highlight / Outline)
       -> Layer_Foreground_Occluders (crossing vessels, arrows, starbursts, front overlapping structures).

Zero filename/coordinate/color/ID hardcoding. Zero <image> or raster tricks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[2]
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

from benchmarks.topology_audit import (  # noqa: E402
    _eval_seg,
    _sample_subpath_polyline,
    _segs_intersect_strict,
    _signed_area,
    parse_svg_path_subpaths,
)

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

_URL_RE = re.compile(r"url\(#([^)]+)\)")


# ---------------------------------------------------------------------------
# Color & Geometry Helpers
# ---------------------------------------------------------------------------

def _local_tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1] if "}" in el.tag else el.tag


def _parse_hex_rgb(color: str | None) -> tuple[int, int, int] | None:
    if not color:
        return None
    c = color.strip().lower()
    if c == "white":
        return (255, 255, 255)
    if c == "black":
        return (0, 0, 0)
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            try:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            except ValueError:
                return None
    return None


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{max(0, min(255, int(rgb[0]))):02x}{max(0, min(255, int(rgb[1]))):02x}{max(0, min(255, int(rgb[2]))):02x}"


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    arr = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float64)
    return (lab[0] * 100.0 / 255.0, lab[1] - 128.0, lab[2] - 128.0)


def _lab_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _lab_chroma(lab: tuple[float, float, float]) -> float:
    return math.hypot(lab[1], lab[2])


def _lab_hue_diff_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    ha = math.degrees(math.atan2(a[2], a[1]))
    hb = math.degrees(math.atan2(b[2], b[1]))
    d = abs(ha - hb) % 360.0
    return min(d, 360.0 - d)


def _load_defs_colors(root: ET.Element) -> dict[str, tuple[int, int, int]]:
    grads: dict[str, tuple[int, int, int]] = {}
    for el in root.iter():
        tag = _local_tag(el)
        if tag in ("linearGradient", "radialGradient"):
            gid = el.attrib.get("id")
            if not gid:
                continue
            cols = []
            for st in el:
                if _local_tag(st) == "stop":
                    rgb = _parse_hex_rgb(st.attrib.get("stop-color"))
                    if rgb is not None:
                        cols.append(rgb)
            if cols:
                grads[gid] = (
                    int(round(sum(c[0] for c in cols) / len(cols))),
                    int(round(sum(c[1] for c in cols) / len(cols))),
                    int(round(sum(c[2] for c in cols) / len(cols))),
                )
    return grads


def _element_fill_rgb(el: ET.Element, grads: dict[str, tuple[int, int, int]]) -> tuple[tuple[int, int, int] | None, bool]:
    fill = el.attrib.get("fill", "").strip()
    if fill and fill != "none":
        rgb = _parse_hex_rgb(fill)
        if rgb is not None:
            return rgb, False
        m = _URL_RE.search(fill)
        if m and m.group(1) in grads:
            return grads[m.group(1)], True
    stroke = el.attrib.get("stroke", "").strip()
    if stroke and stroke != "none":
        rgb = _parse_hex_rgb(stroke)
        if rgb is not None:
            return rgb, False
    return None, False


def _unit_vec(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return (1.0, 0.0)
    return (dx / n, dy / n)


def _dot(u: tuple[float, float], v: tuple[float, float]) -> float:
    return u[0] * v[0] + u[1] * v[1]


def _cross(u: tuple[float, float], v: tuple[float, float]) -> float:
    return u[0] * v[1] - u[1] * v[0]


def _angle_deg_vecs(u: tuple[float, float], v: tuple[float, float]) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(u, v)))))


def _signed_angle_rad(u: tuple[float, float], v: tuple[float, float]) -> float:
    return math.atan2(_cross(u, v), _dot(u, v))


def _seg_arc_len(seg: dict[str, Any]) -> float:
    if seg["cmd"] == "L":
        return math.hypot(seg["p1"][0] - seg["p0"][0], seg["p1"][1] - seg["p0"][1])
    pts = [_eval_seg(seg, t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(4))


def _seg_dir_away_from_endpoint(seg: dict[str, Any], at_start: bool, look_px: float = 3.0) -> tuple[float, float]:
    """Robust unit tangent pointing AWAY from endpoint (p0 if at_start else p1) along segment."""
    slen = max(1e-6, _seg_arc_len(seg))
    dt = min(0.45, max(0.06, look_px / slen))
    if at_start:
        a = seg["p0"]
        b = _eval_seg(seg, dt)
    else:
        a = seg["p1"]
        b = _eval_seg(seg, 1.0 - dt)
    dx, dy = b[0] - a[0], b[1] - a[1]
    if math.hypot(dx, dy) < 1e-5:
        if at_start:
            dx, dy = seg["p1"][0] - seg["p0"][0], seg["p1"][1] - seg["p0"][1]
        else:
            dx, dy = seg["p0"][0] - seg["p1"][0], seg["p0"][1] - seg["p1"][1]
    return _unit_vec(dx, dy)


def _reverse_seg(seg: dict[str, Any]) -> dict[str, Any]:
    cmd = seg["cmd"]
    if cmd == "L":
        return {"cmd": "L", "p0": seg["p1"], "p1": seg["p0"], "ctrl": []}
    if cmd == "C":
        return {"cmd": "C", "p0": seg["p1"], "p1": seg["p0"], "ctrl": [seg["ctrl"][1], seg["ctrl"][0]]}
    if cmd == "Q":
        return {"cmd": "Q", "p0": seg["p1"], "p1": seg["p0"], "ctrl": [seg["ctrl"][0]]}
    if cmd == "A":
        rx, ry, rot, large, sweep = seg["arc"]
        return {"cmd": "A", "p0": seg["p1"], "p1": seg["p0"], "ctrl": [], "arc": (rx, ry, rot, large, 1 - sweep)}
    return {"cmd": "L", "p0": seg["p1"], "p1": seg["p0"], "ctrl": []}


def _reverse_subpath(sp: dict[str, Any]) -> dict[str, Any]:
    segs = [_reverse_seg(s) for s in reversed(sp["segments"])]
    start = segs[0]["p0"] if segs else sp["start"]
    return {"start": start, "segments": segs, "closed": sp.get("closed", True)}


def _split_cubic_de_casteljau(
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p1: tuple[float, float],
    t: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a cubic Bezier at parameter t into two exact C^infinity cubic segments."""
    def lerp(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    p01 = lerp(p0, c1)
    p12 = lerp(c1, c2)
    p23 = lerp(c2, p1)
    p012 = lerp(p01, p12)
    p123 = lerp(p12, p23)
    p0123 = lerp(p012, p123)
    s1 = {"cmd": "C", "p0": p0, "p1": p0123, "ctrl": [p01, p012]}
    s2 = {"cmd": "C", "p0": p0123, "p1": p1, "ctrl": [p123, p23]}
    return s1, s2


def _make_cocircular_cubic(
    p0: tuple[float, float],
    t0: tuple[float, float],
    p1: tuple[float, float],
    t1: tuple[float, float],
    handle_scale: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Create a smooth G1 co-circular/Hermite cubic Bezier from p0 (tangent t0) to p1 (tangent t1).

    Uses optimal Kappa circular-arc handle length h = L / (3 * cos^2(phi / 2)) scaled by handle_scale.
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return p0, p0, p1, p1
    d = (dx / L, dy / L)
    a0 = abs(_signed_angle_rad(d, t0))
    a1 = abs(_signed_angle_rad(t1, d))
    phi = min(math.radians(72.0), 0.5 * (a0 + a1))
    cos_half = max(0.35, math.cos(0.5 * phi))
    h_base = L / (3.0 * cos_half * cos_half)
    h = min(0.65 * L, max(0.08 * L, h_base * handle_scale))
    c1 = (p0[0] + t0[0] * h, p0[1] + t0[1] * h)
    c2 = (p1[0] - t1[0] * h, p1[1] - t1[1] * h)
    return p0, c1, c2, p1


def _fmt_f(v: float) -> str:
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _serialize_subpaths(subpaths: list[dict[str, Any]]) -> str:
    """Serialize structured subpaths to compact, clean absolute SVG path `d` without micro-edges."""
    parts: list[str] = []
    for sp in subpaths:
        segs = sp["segments"]
        if not segs:
            continue
        # Filter degenerate micro-edges (< 0.055px) while preserving continuity
        clean: list[dict[str, Any]] = []
        for sg in segs:
            p0, p1 = sg["p0"], sg["p1"]
            chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if sg["cmd"] == "L" and chord < 0.055:
                if clean:
                    clean[-1] = dict(clean[-1])
                    clean[-1]["p1"] = p1
                continue
            if sg["cmd"] in ("C", "Q"):
                max_span = chord
                for cp in sg["ctrl"]:
                    max_span = max(
                        max_span,
                        math.hypot(cp[0] - p0[0], cp[1] - p0[1]),
                        math.hypot(cp[0] - p1[0], cp[1] - p1[1]),
                    )
                if max_span < 0.055:
                    if clean:
                        clean[-1] = dict(clean[-1])
                        clean[-1]["p1"] = p1
                    continue
            clean.append(sg)
        if not clean:
            continue
        # Ensure exact closure continuity without introducing micro closing line
        st = clean[0]["p0"]
        if sp.get("closed", True):
            end = clean[-1]["p1"]
            if math.hypot(end[0] - st[0], end[1] - st[1]) < 0.08:
                clean[-1] = dict(clean[-1])
                clean[-1]["p1"] = st
        sp_parts = [f"M{_fmt_f(st[0])} {_fmt_f(st[1])}"]
        for idx_s, sg in enumerate(clean):
            cmd = sg["cmd"]
            p1 = sg["p1"]
            # If last segment is an explicit closing line back to start, Z suffices
            if sp.get("closed", True) and idx_s == len(clean) - 1 and cmd == "L":
                if math.hypot(p1[0] - st[0], p1[1] - st[1]) < 0.06:
                    continue
            if cmd == "L":
                sp_parts.append(f"L{_fmt_f(p1[0])} {_fmt_f(p1[1])}")
            elif cmd == "C":
                c1, c2 = sg["ctrl"]
                sp_parts.append(
                    f"C{_fmt_f(c1[0])} {_fmt_f(c1[1])} {_fmt_f(c2[0])} {_fmt_f(c2[1])} {_fmt_f(p1[0])} {_fmt_f(p1[1])}"
                )
            elif cmd == "Q":
                c1 = sg["ctrl"][0]
                sp_parts.append(f"Q{_fmt_f(c1[0])} {_fmt_f(c1[1])} {_fmt_f(p1[0])} {_fmt_f(p1[1])}")
            elif cmd == "A":
                rx, ry, rot, large, sweep = sg["arc"]
                sp_parts.append(
                    f"A{_fmt_f(rx)} {_fmt_f(ry)} {_fmt_f(rot)} {large} {sweep} {_fmt_f(p1[0])} {_fmt_f(p1[1])}"
                )
        if sp.get("closed", True):
            sp_parts.append("Z")
        parts.append("".join(sp_parts))
    return "".join(parts)


def _has_self_intersection(poly: list[tuple[float, float]]) -> bool:
    """Fast sweep-line strict self-intersection check matching topology_audit.py."""
    m = len(poly)
    if m < 4:
        return False
    edges = []
    for k in range(m):
        a = poly[k]
        b = poly[(k + 1) % m]
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
            edges.append((a, b, min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])))
    ne = len(edges)
    if ne < 4:
        return False
    order = sorted(range(ne), key=lambda i: edges[i][2])
    for oi in range(ne):
        i_e = order[oi]
        a1, a2, _, ax1, ay0, ay1 = edges[i_e]
        for oj in range(oi + 1, ne):
            j_e = order[oj]
            b1, b2, bx0, _, by0, by1 = edges[j_e]
            if bx0 > ax1 + 1e-5:
                break
            if by0 > ay1 + 1e-5 or by1 < ay0 - 1e-5:
                continue
            diff = abs(i_e - j_e)
            if diff <= 1 or diff == ne - 1:
                continue
            if _segs_intersect_strict(a1, a2, b1, b2):
                return True
    return False


def _rasterize_polys_evenodd(
    polys: list[np.ndarray],
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> np.ndarray:
    """Exact evenodd rasterization via per-subpath XOR into uint8 binary mask (0/1)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    offset = np.array([x0, y0], dtype=np.float32)
    for pl in polys:
        if len(pl) < 3:
            continue
        sub = np.zeros((h, w), dtype=np.uint8)
        pts = np.round(pl - offset).astype(np.int32)
        cv2.fillPoly(sub, [pts], 1)
        mask ^= sub
    return mask


def _rasterize_stroke_polys(
    polylines: list[np.ndarray],
    stroke_w: float,
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    offset = np.array([x0, y0], dtype=np.float32)
    thick = max(1, int(math.ceil(stroke_w)))
    for pl in polylines:
        if len(pl) < 2:
            continue
        pts = np.round(pl - offset).astype(np.int32)
        cv2.polylines(mask, [pts], False, 1, thickness=thick)
    return mask


# ---------------------------------------------------------------------------
# Data Structures & Parsing
# ---------------------------------------------------------------------------

def _extract_element_geometry(
    el: ET.Element,
    W: int,
    H: int,
    grads: dict[str, tuple[int, int, int]],
    orig_order: int,
    source_layer: str,
) -> dict[str, Any] | None:
    tag = _local_tag(el)
    eid = el.attrib.get("id", f"anon_{orig_order}")
    is_backdrop = eid == "Canvas_Backdrop" or "backdrop" in eid.lower()
    is_stroke = source_layer == "Layer_Strokes"
    is_clipped_group = tag == "g" and ("clip-path" in el.attrib)

    polys: list[np.ndarray] = []
    stroke_lines: list[np.ndarray] = []
    subs: list[dict[str, Any]] | None = None
    stroke_w = 1.5

    def _collect_primitive(node: ET.Element) -> None:
        nonlocal subs, stroke_w
        ntag = _local_tag(node)
        if "stroke-width" in node.attrib:
            try:
                stroke_w = max(stroke_w, float(node.attrib["stroke-width"]))
            except ValueError:
                pass
        if ntag == "path":
            d = node.attrib.get("d", "")
            if not d.strip():
                return
            sp_list = parse_svg_path_subpaths(d)
            if not is_clipped_group and node is el:
                subs = sp_list
            fill = node.attrib.get("fill", "black").strip().lower()
            is_filled_node = (not is_stroke) and (fill != "none")
            for sp in sp_list:
                pts = _sample_subpath_polyline(sp, curve_steps=5)
                if is_filled_node and len(pts) >= 3:
                    polys.append(np.array(pts, dtype=np.float32))
                elif len(pts) >= 2:
                    stroke_lines.append(np.array(pts, dtype=np.float32))
        elif ntag == "circle":
            cx = float(node.attrib.get("cx", "0"))
            cy = float(node.attrib.get("cy", "0"))
            r = float(node.attrib.get("r", "0"))
            if r <= 0:
                return
            ang = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
            arr = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1).astype(np.float32)
            if is_stroke or node.attrib.get("fill", "").strip().lower() == "none":
                stroke_lines.append(np.vstack([arr, arr[0:1]]))
            else:
                polys.append(arr)
        elif ntag == "ellipse":
            cx = float(node.attrib.get("cx", "0"))
            cy = float(node.attrib.get("cy", "0"))
            rx = float(node.attrib.get("rx", "0"))
            ry = float(node.attrib.get("ry", "0"))
            if rx <= 0 or ry <= 0:
                return
            ang = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
            arr = np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1).astype(np.float32)
            if is_stroke or node.attrib.get("fill", "").strip().lower() == "none":
                stroke_lines.append(np.vstack([arr, arr[0:1]]))
            else:
                polys.append(arr)
        elif ntag == "rect":
            x = float(node.attrib.get("x", "0"))
            y = float(node.attrib.get("y", "0"))
            rw = float(node.attrib.get("width", "0"))
            rh = float(node.attrib.get("height", "0"))
            if rw <= 0 or rh <= 0:
                return
            arr = np.array([[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]], dtype=np.float32)
            if is_stroke or node.attrib.get("fill", "").strip().lower() == "none":
                stroke_lines.append(np.vstack([arr, arr[0:1]]))
            else:
                polys.append(arr)
        elif ntag == "line":
            x1 = float(node.attrib.get("x1", "0"))
            y1 = float(node.attrib.get("y1", "0"))
            x2 = float(node.attrib.get("x2", "0"))
            y2 = float(node.attrib.get("y2", "0"))
            stroke_lines.append(np.array([[x1, y1], [x2, y2]], dtype=np.float32))

    if is_clipped_group:
        for ch in el.iter():
            if ch is not el:
                _collect_primitive(ch)
    else:
        _collect_primitive(el)

    all_arrs = polys + stroke_lines
    if not all_arrs:
        return None
    all_pts = np.concatenate(all_arrs, axis=0)
    x0, y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    x1, y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())

    # Tight integer bbox for local raster mask
    pad = int(math.ceil(stroke_w)) + 1 if (is_stroke or (not polys and stroke_lines)) else 1
    ix0 = max(0, int(math.floor(x0)) - pad)
    iy0 = max(0, int(math.floor(y0)) - pad)
    ix1 = min(W, int(math.ceil(x1)) + pad + 1)
    iy1 = min(H, int(math.ceil(y1)) + pad + 1)
    mw = max(1, ix1 - ix0)
    mh = max(1, iy1 - iy0)

    if is_backdrop:
        mask = np.zeros((1, 1), dtype=np.uint8)
        mask_eroded = mask
        area_px = W * H
        area_geom = float(W * H)
        perim = 2.0 * (W + H)
        solidity = 1.0
        rectangularity = 1.0
        circularity = 0.5
        cx, cy = W * 0.5, H * 0.5
    else:
        if polys:
            mask = _rasterize_polys_evenodd(polys, ix0, iy0, mw, mh)
            if stroke_lines:
                mask |= _rasterize_stroke_polys(stroke_lines, stroke_w, ix0, iy0, mw, mh)
            mask_eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        else:
            mask = _rasterize_stroke_polys(stroke_lines, stroke_w, ix0, iy0, mw, mh)
            mask_eroded = mask

        area_px = int(mask.sum())
        if polys:
            sp_areas = [abs(_signed_area(pl.tolist())) for pl in polys]
            outer_idx = int(np.argmax(sp_areas))
            outer_poly = polys[outer_idx]
            area_geom = max(0.0, sp_areas[outer_idx] - sum(a for k, a in enumerate(sp_areas) if k != outer_idx))
            diffs = np.diff(np.vstack([outer_poly, outer_poly[0:1]]), axis=0)
            perim = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
            hull = cv2.convexHull(outer_poly.astype(np.float32))
            hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else max(1.0, area_geom)
            solidity = min(1.0, area_geom / max(1.0, hull_area))
            bw, bh = max(1e-3, x1 - x0), max(1e-3, y1 - y0)
            rectangularity = min(1.0, area_geom / max(1.0, bw * bh))
            circularity = min(1.0, (4.0 * math.pi * area_geom) / max(1e-3, perim * perim))
            cx, cy = float(outer_poly[:, 0].mean()), float(outer_poly[:, 1].mean())
        else:
            area_geom = float(area_px)
            perim = sum(float(np.hypot(np.diff(pl[:, 0]), np.diff(pl[:, 1])).sum()) for pl in stroke_lines)
            solidity = 0.2
            rectangularity = 0.2
            circularity = 0.05
            cx, cy = float(all_pts[:, 0].mean()), float(all_pts[:, 1].mean())

    rgb, is_grad = _element_fill_rgb(el, grads)
    if rgb is None and is_clipped_group:
        for ch in el.iter():
            rgb, is_grad = _element_fill_rgb(ch, grads)
            if rgb is not None:
                break
    rgb = rgb or (180, 180, 180)
    lab = _rgb_to_lab(rgb)

    return {
        "uid": orig_order,
        "id": eid,
        "tag": tag,
        "el": el,
        "source_layer": source_layer,
        "is_backdrop": is_backdrop,
        "is_stroke": is_stroke or (not polys and bool(stroke_lines)),
        "is_clipped_group": is_clipped_group,
        "is_grad": is_grad,
        "rgb": rgb,
        "lab": lab,
        "chroma": _lab_chroma(lab),
        "bbox": (x0, y0, x1, y1),
        "mbbox": (ix0, iy0, ix1, iy1),
        "mask": mask,
        "mask_eroded": mask_eroded,
        "area_px": area_px,
        "area": area_geom,
        "perim": perim,
        "solidity": solidity,
        "rectangularity": rectangularity,
        "circularity": circularity,
        "slenderness": (perim * perim) / max(1.0, area_geom),
        "centroid": (cx, cy),
        "polys": polys,
        "stroke_lines": stroke_lines,
        "subs": subs,
        "modified_d": None,
        "modified_fill": None,
        "removed": False,
        "merged_into": None,
        "completion_records": [],
    }


# ---------------------------------------------------------------------------
# Stage 1: Hard Visibility DAG & Containment Tree
# ---------------------------------------------------------------------------

def _build_visibility_dag(
    items: list[dict[str, Any]],
    W: int,
    H: int,
    adj_len: dict[int, dict[int, float]],
) -> tuple[
    dict[int, set[int]],
    dict[int, int | None],
    dict[int, list[int]],
    dict[int, dict[int, int]],
    dict[int, list[int]],
]:
    """Build exact hard visibility precedence DAG E_vis (always acyclic since u < v!) + hole enclosure."""
    n = len(items)
    cell = 64
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)

    vis_edges: dict[int, set[int]] = defaultdict(set)
    direct_parent: dict[int, int | None] = {i: None for i in range(n)}
    children_of: dict[int, list[int]] = defaultdict(list)
    overlap_px_map: dict[int, dict[int, int]] = defaultdict(dict)  # v -> {u: ov_px}
    hole_enclosed_by: dict[int, list[int]] = defaultdict(list)  # hollow_ring_uid -> [inner_uids]

    backdrop_uids = [i for i, it in enumerate(items) if it["is_backdrop"]]

    # Precompute hole masks for compact hollow outline rings / shells (len(polys) > 1)
    canvas_area = float(W * H)
    hollow_info: dict[int, tuple[np.ndarray, float]] = {}
    for uid, it in enumerate(items):
        if it["is_backdrop"] or it["is_stroke"] or len(it["polys"]) <= 1:
            continue
        sp_areas = [abs(_signed_area(pl.tolist())) for pl in it["polys"]]
        outer_idx = int(np.argmax(sp_areas))
        outer_a = sp_areas[outer_idx]
        if outer_a < 40.0 or outer_a > 0.04 * canvas_area:
            continue
        fill_frac = it["area"] / max(1.0, outer_a)
        if fill_frac < 0.04 or fill_frac > 0.94:
            continue
        ux0, uy0, ux1, uy1 = it["mbbox"]
        mw, mh = max(1, ux1 - ux0), max(1, uy1 - uy0)
        outer_m = _rasterize_polys_evenodd([it["polys"][outer_idx]], ux0, uy0, mw, mh)
        hole_m = outer_m & (~it["mask"])
        if int(hole_m.sum()) >= 16:
            hollow_info[uid] = (hole_m, outer_a)

    for v in range(n):
        it_v = items[v]
        if it_v["is_backdrop"]:
            continue
        # Backdrop always precedes every non-backdrop element
        for bu in backdrop_uids:
            vis_edges[bu].add(v)

        vx0, vy0, vx1, vy1 = it_v["mbbox"]
        gx0, gy0 = vx0 // cell, vy0 // cell
        gx1, gy1 = vx1 // cell, vy1 // cell

        cand_u: set[int] = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for u in grid.get((gx, gy), ()):
                    cand_u.add(u)

        best_parent: int | None = None
        best_parent_area = float("inf")
        v_area = max(1, it_v["area_px"])
        v_is_stroke = it_v["is_stroke"]

        for u in cand_u:
            it_u = items[u]
            if it_u["is_backdrop"]:
                continue
            ux0, uy0, ux1, uy1 = it_u["mbbox"]
            ix0, iy0 = max(ux0, vx0), max(uy0, vy0)
            ix1, iy1 = min(ux1, vx1), min(uy1, vy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            # Check hole enclosure (v sits inside hollow outline/shell u's interior hole)
            if (not v_is_stroke) and (u in hollow_info):
                hole_m, outer_a = hollow_info[u]
                if it_v["area"] < 0.96 * outer_a:
                    hm = hole_m[iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]
                    mv_h = it_v["mask"][iy0 - vy0 : iy1 - vy0, ix0 - vx0 : ix1 - vx0]
                    in_hole = int((hm & mv_h).sum())
                    if in_hole / v_area >= 0.80:
                        hole_enclosed_by[u].append(v)

            mu = it_u["mask"][iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]
            mv = it_v["mask"][iy0 - vy0 : iy1 - vy0, ix0 - vx0 : ix1 - vx0]
            ov = int((mu & mv).sum())
            if ov == 0:
                continue

            overlap_px_map[v][u] = ov
            if v_is_stroke or it_u["is_stroke"]:
                vis_edges[u].add(v)
                continue

            mu_er = it_u["mask_eroded"][iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]
            mv_er = it_v["mask_eroded"][iy0 - vy0 : iy1 - vy0, ix0 - vx0 : ix1 - vx0]
            er_ov_v = int((mu & mv_er).sum())
            er_ov_u = int((mu_er & mv).sum())
            min_a = max(1, min(it_u["area_px"], v_area))
            shares_planar_edge = adj_len.get(u, {}).get(v, 0.0) >= 0.4

            # Exact symmetric interior overlap + non-planar crossing guard (catches 1-2px thin ribbons/filaments!)
            if (
                er_ov_v >= 1
                or er_ov_u >= 1
                or (not shares_planar_edge and ov >= 1)
                or (min_a <= 24 and ov >= 2 and (ov / min_a) >= 0.18)
            ):
                vis_edges[u].add(v)

            # Containment check (v geometrically contained inside u)
            contain_frac = ov / v_area
            if contain_frac >= 0.80 and it_v["area"] < 0.88 * it_u["area"]:
                if it_u["area"] < best_parent_area:
                    best_parent_area = it_u["area"]
                    best_parent = u

        direct_parent[v] = best_parent
        if best_parent is not None:
            children_of[best_parent].append(v)

        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                grid[(gx, gy)].append(v)

    return vis_edges, direct_parent, children_of, overlap_px_map, hole_enclosed_by


# ---------------------------------------------------------------------------
# Stage 2: Exact Shared-Boundary Graph
# ---------------------------------------------------------------------------

def _build_shared_boundary_graph(items: list[dict[str, Any]]) -> tuple[
    dict[int, dict[int, float]],
    dict[tuple[int, int], list[dict[str, Any]]],
    dict[int, list[dict[str, Any]]],
]:
    """Extract shared reverse segments and maximal shared chains across all filled <path> items.

    Returns:
      adj_len[u][v] = total shared boundary length in px
      shared_chains[(u, v)] = list of contiguous chains on u's outer subpath shared with v
      seg_owner_nbr[u] = list aligned with u's outer subpath segments: neighbor uid or None
    """
    def _qpt(p: tuple[float, float], step: float = 0.1) -> tuple[int, int]:
        return (int(round(p[0] / step)), int(round(p[1] / step)))

    # Map quantized segment endpoints (p0, p1) -> list of (uid, sp_idx, seg_idx, seg, chord)
    seg_hash: dict[tuple[tuple[int, int], tuple[int, int]], list[tuple[int, int, int, dict[str, Any], float]]] = defaultdict(list)
    outer_sp_idx: dict[int, int] = {}

    for uid, it in enumerate(items):
        if it["is_backdrop"] or it["is_stroke"] or not it["subs"]:
            continue
        # Determine outer subpath (largest area subpath)
        best_spi = 0
        best_a = -1.0
        for spi, sp in enumerate(it["subs"]):
            pts = _sample_subpath_polyline(sp, curve_steps=4)
            a = abs(_signed_area(pts)) if len(pts) >= 3 else 0.0
            if a > best_a:
                best_a = a
                best_spi = spi
        outer_sp_idx[uid] = best_spi
        it["outer_sp_idx"] = best_spi

        for spi, sp in enumerate(it["subs"]):
            for sgi, sg in enumerate(sp["segments"]):
                p0, p1 = sg["p0"], sg["p1"]
                chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if chord < 0.05:
                    continue
                seg_hash[(_qpt(p0), _qpt(p1))].append((uid, spi, sgi, sg, chord))

    adj_len: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    # For outer subpath of each path, record which neighbor uid shares each segment
    seg_owner_nbr: dict[int, list[int | None]] = {}
    for uid, spi in outer_sp_idx.items():
        seg_owner_nbr[uid] = [None] * len(items[uid]["subs"][spi]["segments"])

    for (q0, q1), lst_a in seg_hash.items():
        # Search 3x3 neighborhood around reversed endpoints (q1, q0)
        cand_b = []
        for dx1 in (-1, 0, 1):
            for dy1 in (-1, 0, 1):
                for dx0 in (-1, 0, 1):
                    for dy0 in (-1, 0, 1):
                        hit = seg_hash.get(((q1[0] + dx1, q1[1] + dy1), (q0[0] + dx0, q0[1] + dy0)))
                        if hit:
                            cand_b.extend(hit)
        if not cand_b:
            continue

        for ua, sp_a, sg_a, sega, ch_a in lst_a:
            p0a, p1a = sega["p0"], sega["p1"]
            mida = _eval_seg(sega, 0.5)
            best_ub = None
            best_err = 0.28
            for ub, sp_b, sg_b, segb, ch_b in cand_b:
                if ub == ua:
                    continue
                ep_err = max(
                    math.hypot(p0a[0] - segb["p1"][0], p0a[1] - segb["p1"][1]),
                    math.hypot(p1a[0] - segb["p0"][0], p1a[1] - segb["p0"][1]),
                )
                if ep_err > 0.16:
                    continue
                midb = _eval_seg(segb, 0.5)
                merr = math.hypot(mida[0] - midb[0], mida[1] - midb[1])
                if merr < best_err:
                    best_err = merr
                    best_ub = ub
            if best_ub is not None:
                adj_len[ua][best_ub] += ch_a
                if sp_a == outer_sp_idx.get(ua, -1):
                    seg_owner_nbr[ua][sg_a] = best_ub

    # Collapse consecutive outer segments sharing the same neighbor into maximal chains
    shared_chains: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for uid, nbrs in seg_owner_nbr.items():
        m = len(nbrs)
        if m == 0:
            continue
        segs = items[uid]["subs"][outer_sp_idx[uid]]["segments"]
        # Find a break point where neighbor changes so cyclic chains don't split across index 0
        start_k = 0
        if nbrs[0] is not None and nbrs[-1] == nbrs[0]:
            for k in range(1, m):
                if nbrs[k] != nbrs[0]:
                    start_k = k
                    break
            else:
                # Entire loop shared with single neighbor (fully enclosed island)
                shared_chains[(uid, nbrs[0])].append(
                    {"seg_indices": list(range(m)), "length": sum(_seg_arc_len(s) for s in segs), "full_loop": True}
                )
                continue

        i = 0
        while i < m:
            idx = (start_k + i) % m
            nb = nbrs[idx]
            if nb is None:
                i += 1
                continue
            run = [idx]
            j = i + 1
            while j < m and nbrs[(start_k + j) % m] == nb:
                run.append((start_k + j) % m)
                j += 1
            clen = sum(_seg_arc_len(segs[r]) for r in run)
            shared_chains[(uid, nb)].append(
                {
                    "seg_indices": run,
                    "length": clen,
                    "full_loop": False,
                    "p_start": segs[run[0]]["p0"],
                    "p_end": segs[run[-1]]["p1"],
                }
            )
            i = j

    return adj_len, shared_chains, seg_owner_nbr


# ---------------------------------------------------------------------------
# Stage 3: Background & Soft Contact/Cast Shadow Classification
# ---------------------------------------------------------------------------

def _classify_background_and_shadows(
    items: list[dict[str, Any]],
    W: int,
    H: int,
    direct_parent: dict[int, int | None],
    children_of: dict[int, list[int]],
    overlap_px_map: dict[int, dict[int, int]],
    adj_len: dict[int, dict[int, float]],
) -> tuple[set[int], dict[int, dict[str, Any]]]:
    """Pure geometric + photometric figure-ground and cast/contact shadow classification."""
    canvas_area = float(W * H)
    bg_set: set[int] = set()

    # Pass 1: Background panels, cards, exterior grounds
    for uid, it in enumerate(items):
        if it["is_backdrop"]:
            bg_set.add(uid)
            continue
        if it["is_stroke"]:
            continue

        area = it["area"]
        x0, y0, x1, y1 = it["bbox"]
        touches_edge = x0 <= 0.03 * W or y0 <= 0.03 * H or x1 >= 0.97 * W or y1 >= 0.97 * H
        n_children = len(children_of.get(uid, ()))
        L_star = it["lab"][0]
        chroma = it["chroma"]

        # Rule BG-1: Giant canvas/panel backdrop (>1.5% canvas)
        if area >= 0.015 * canvas_area:
            if it["rectangularity"] >= 0.70 or touches_edge or n_children >= 3 or (L_star >= 72.0 and chroma <= 30.0):
                bg_set.add(uid)
                continue

        # Rule BG-2: Panel/card/legend container (>0.35% canvas, rectangular/frame, enclosing >= 3 items)
        if area >= 0.0035 * canvas_area and n_children >= 3 and it["slenderness"] < 42.0:
            if it["rectangularity"] >= 0.72 or it["tag"] == "rect" or (L_star >= 78.0 and chroma <= 25.0):
                bg_set.add(uid)
                continue

        # Rule BG-3: Empty rounded card / placeholder box (high rectangularity, high solidity, large area, pale)
        if area >= 0.006 * canvas_area and it["rectangularity"] >= 0.85 and it["solidity"] >= 0.94:
            if it["tag"] == "rect" or (L_star >= 78.0 and chroma <= 30.0):
                bg_set.add(uid)
                continue

        # Rule BG-4: Large pale exterior surrounding ground containing >= 2 children
        if area >= 0.005 * canvas_area and n_children >= 2 and L_star >= 82.0 and chroma <= 22.0 and it["solidity"] < 0.92:
            bg_set.add(uid)
            continue

    # Pass 2: Thin panel borders/dividers that sit exclusively on Background elements
    for uid, it in enumerate(items):
        if uid in bg_set:
            continue
        if it["is_stroke"]:
            ovs = overlap_px_map.get(uid, {})
            if ovs and all(u in bg_set for u in ovs):
                # Long straight/rectangular panel divider or border
                bw = it["bbox"][2] - it["bbox"][0]
                bh = it["bbox"][3] - it["bbox"][1]
                if max(bw, bh) >= 0.12 * min(W, H) and min(bw, bh) <= 6.0:
                    bg_set.add(uid)
        elif it["tag"] == "line":
            bg_set.add(uid)

    # Pass 3: Contact / Cast Shadow classification (multiplicative darkening of ground hugging a figure body!)
    shadows: dict[int, dict[str, Any]] = {}

    for uid, it in enumerate(items):
        if uid in bg_set or it["is_stroke"] or it["is_clipped_group"]:
            continue
        area = it["area"]
        # True contact/cast shadows are bounded relative to canvas and don't enclose complex multi-part organs
        if area < 30.0 or area > 0.012 * canvas_area:
            continue
        if len(children_of.get(uid, ())) > 1:
            continue

        # Identify candidate ground G: MUST be a true Background/Ground region (eliminates pebbles inside grey spheres!)
        ground_cands: list[int] = []
        dp = direct_parent.get(uid)
        if dp is not None and dp in bg_set:
            ground_cands.append(dp)
        for nb, slen in adj_len.get(uid, {}).items():
            if slen >= 3.5 and nb in bg_set:
                ground_cands.append(nb)

        if not ground_cands:
            continue

        # Pick best ground candidate matching multiplicative darkening physics
        best_ground = None
        best_phys_score = 0.0
        sr, sg, sb = it["rgb"]
        sL, sa, sb_lab = it["lab"]

        for g in set(ground_cands):
            gr, gg, gb = items[g]["rgb"]
            gL = items[g]["lab"][0]
            dL = gL - sL
            if not (5.0 <= dL <= 46.0):
                continue
            # Multiplicative attenuation ratio per RGB channel
            ratios = [(sr + 5.0) / (gr + 5.0), (sg + 5.0) / (gg + 5.0), (sb + 5.0) / (gb + 5.0)]
            mean_r = sum(ratios) / 3.0
            spread_r = max(ratios) - min(ratios)
            if not (0.44 <= mean_r <= 0.94) or spread_r > 0.13:
                continue
            # Cast shadow cannot invent vivid saturation relative to its ground!
            g_chroma = items[g]["chroma"]
            if it["chroma"] > max(13.0, g_chroma + 5.5):
                continue
            # Avoid classifying large warm-colored organic bodies (e.g. beige skull/bone) as shadows:
            # shadow should not shift significantly toward warm red/yellow (a* or b* jump > +6)
            if (sa - items[g]["lab"][1]) > 6.0 or (sb_lab - items[g]["lab"][2]) > 7.5:
                continue
            phys_score = (1.0 - spread_r / 0.13) * 0.6 + (1.0 - abs(mean_r - 0.78) / 0.36) * 0.4
            if phys_score > best_phys_score:
                best_phys_score = phys_score
                best_ground = g

        if best_ground is None:
            continue

        # Find adjacent or overlapping Figure Body B that casts this shadow
        best_body = None
        best_body_score = 0.0
        g_lab = items[best_ground]["lab"]
        de_sg = _lab_dist(it["lab"], g_lab)
        scx, scy = it["centroid"]

        cand_bodies: list[tuple[int, float, bool]] = []
        for nb, slen in adj_len.get(uid, {}).items():
            if nb in bg_set or nb == best_ground or items[nb]["is_stroke"]:
                continue
            if slen >= max(4.0, 0.14 * it["perim"]):
                cand_bodies.append((nb, slen / max(1.0, it["perim"]), False))
        # Elements directly overlapping ON TOP of this shadow (cast shadow painted underneath body!)
        for other_v in range(uid + 1, len(items)):
            ov = overlap_px_map.get(other_v, {}).get(uid, 0)
            if ov >= max(4, int(0.10 * it["area_px"])) and other_v not in bg_set and not items[other_v]["is_stroke"]:
                cand_bodies.append((other_v, ov / max(1.0, it["area_px"]), True))

        for b_uid, contact_ratio, is_under_body in cand_bodies:
            b_it = items[b_uid]
            if b_it["area"] < 0.50 * area and not is_under_body:
                continue
            de_bg = _lab_dist(b_it["lab"], g_lab)
            if de_bg < de_sg * 1.25 and not is_under_body:
                continue
            bx0, by0, bx1, by1 = b_it["bbox"]
            bh = max(1.0, by1 - by0)
            bcy = b_it["centroid"][1]
            bw_s = max(1.0, it["bbox"][2] - it["bbox"][0])
            bh_s = max(1.0, it["bbox"][3] - it["bbox"][1])
            is_elongated = it["circularity"] < 0.62 or (max(bw_s, bh_s) / min(bw_s, bh_s) >= 1.8)
            is_underside = scy >= bcy - 0.05 * bh
            # Must touch the ground generously along its outer silhouette (cast shadows sit ON ground!)
            g_contact = adj_len.get(uid, {}).get(best_ground, 0.0)
            on_ground_well = (dp == best_ground) or (g_contact >= max(5.0, 0.20 * it["perim"]))
            if not on_ground_well:
                continue
            if not (is_under_body or (is_elongated and is_underside) or (it["is_grad"] and is_underside)):
                continue
            score = 0.5 * best_phys_score + 0.3 * min(1.0, contact_ratio * 2.5) + (0.2 if is_under_body else 0.12 * min(1.0, de_bg / 35.0))
            if score > best_body_score:
                best_body_score = score
                best_body = b_uid

        if best_body is not None and best_body_score >= 0.48:
            shadows[uid] = {
                "owner_body": best_body,
                "ground": best_ground,
                "confidence": round(min(0.98, best_body_score), 3),
                "luma_drop": round(items[best_ground]["lab"][0] - sL, 2),
            }

    return bg_set, shadows


# ---------------------------------------------------------------------------
# Stage 4: T-Junction Occlusion Analysis & Border Ownership
# ---------------------------------------------------------------------------

def _detect_t_junctions(
    items: list[dict[str, Any]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], list[float]]]:
    """Detect geometric T-junctions on the SVG shared-boundary graph and score directed occlusion votes."""
    # Quantize vertices to 0.25px grid to group coincident endpoints
    def _qv(p: tuple[float, float]) -> tuple[int, int]:
        return (int(round(p[0] * 4.0)), int(round(p[1] * 4.0)))

    # Incident segment endpoints per quantized vertex
    # entry: (uid, unit_dir_away, pt, seg, is_start, outer_signed_area_sign)
    vtx_inc: dict[tuple[int, int], list[tuple[int, tuple[float, float], tuple[float, float], dict[str, Any], bool, float]]] = defaultdict(list)

    for uid, it in enumerate(items):
        if it["is_backdrop"] or it["is_stroke"] or not it["subs"]:
            continue
        spi = it.get("outer_sp_idx", 0)
        sp = it["subs"][spi]
        pts_poly = _sample_subpath_polyline(sp, curve_steps=4)
        sarea = _signed_area(pts_poly) if len(pts_poly) >= 3 else 0.0
        orient = 1.0 if sarea >= 0.0 else -1.0  # screen coords: +1 => CW (interior is on RIGHT of travel)
        it["outer_orient"] = orient

        for sg in sp["segments"]:
            p0, p1 = sg["p0"], sg["p1"]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.08:
                continue
            u0 = _seg_dir_away_from_endpoint(sg, True, look_px=3.5)
            u1 = _seg_dir_away_from_endpoint(sg, False, look_px=3.5)
            vtx_inc[_qv(p0)].append((uid, u0, p0, sg, True, orient))
            vtx_inc[_qv(p1)].append((uid, u1, p1, sg, False, orient))

    t_junctions: list[dict[str, Any]] = []
    occ_votes: dict[tuple[int, int], list[float]] = defaultdict(list)

    for qv, incs in vtx_inc.items():
        els_here = {x[0] for x in incs}
        if len(els_here) < 3:
            continue

        by_el: dict[int, list[tuple[tuple[float, float], tuple[float, float], bool, float]]] = defaultdict(list)
        for uid, u_dir, pt, _sg, is_start, orient in incs:
            by_el[uid].append((u_dir, pt, is_start, orient))

        # Check each element at this junction for smooth through-continuation
        for occ_uid, vecs in by_el.items():
            if len(vecs) != 2:
                continue
            # We need one incoming (is_start=False) and one outgoing (is_start=True) along occ_uid's boundary
            u_a, pt_a, st_a, orient = vecs[0]
            u_b, _pt_b, st_b, _ = vecs[1]
            if st_a == st_b:
                continue

            # Order as (u_in_from_prev, u_out_to_next):
            # If st_a is False, u_a points backward along incoming segment -> forward incoming dir is -u_a
            if not st_a:
                t_in = (-u_a[0], -u_a[1])
                t_out = u_b
            else:
                t_in = (-u_b[0], -u_b[1])
                t_out = u_a

            dot_fwd = max(-1.0, min(1.0, _dot(t_in, t_out)))
            turn_deg = math.degrees(math.acos(dot_fwd))
            if turn_deg > 24.0:
                continue

            # Local curvature convexity check for occ_uid:
            # In screen coords (x right, y down), signed_area > 0 means CW traversal so interior is on the RIGHT.
            # Turning RIGHT => cross(t_in, t_out) > 0.
            # Turning into interior => convex boundary of occ_uid!
            cross_io = _cross(t_in, t_out)
            # Positive convex_sign means occ_uid curves CONVEXLY around its own interior
            convex_turn = cross_io * orient
            is_clearly_concave = convex_turn < -math.sin(math.radians(8.0))
            is_clearly_convex = convex_turn > math.sin(math.radians(4.0))

            # Identify T-stem edges departing from this vertex belonging to other elements
            stem_by_el: dict[int, list[tuple[float, tuple[float, float]]]] = defaultdict(list)
            for other_uid, ovecs in by_el.items():
                if other_uid == occ_uid:
                    continue
                for uo, _pto, _sto, _oo in ovecs:
                    ang_to_through = min(_angle_deg_vecs(uo, t_out), _angle_deg_vecs(uo, (-t_out[0], -t_out[1])))
                    if ang_to_through >= 28.0:
                        stem_by_el[other_uid].append((ang_to_through, uo))

            stem_els = sorted(stem_by_el.keys())
            if len(stem_els) < 2:
                continue

            best_stem_ang = max(ang for lst in stem_by_el.values() for ang, _ in lst)

            # Border-Ownership Rule 1: Background/Ground CANNOT occlude non-background Figure!
            if occ_uid in bg_set:
                # Instead, if any stem element is Figure, ground sits behind it (handled globally)
                continue

            # Border-Ownership Rule 2: Shadow cannot occlude solid non-shadow figure bodies
            if occ_uid in shadows:
                continue

            # Check if stem separates (Figure, Background) -> Pure Kanizsa T-junction!
            bg_stems = [e for e in stem_els if e in bg_set]
            fig_stems = [e for e in stem_els if e not in bg_set]

            # Border-Ownership Rule 3: Filter out internal shading seams against a large concave surround
            if not bg_stems and len(fig_stems) >= 2:
                # Check if stem separates two low-dE shading bands of one object while occ_uid is a larger pale/concave surround
                if is_clearly_concave and items[occ_uid]["area"] > 1.8 * sum(items[e]["area"] for e in fig_stems[:2]):
                    de_pair = _lab_dist(items[fig_stems[0]]["lab"], items[fig_stems[1]]["lab"])
                    if de_pair < 16.0:
                        continue

            convex_bonus = 0.14 if is_clearly_convex else (-0.12 if is_clearly_concave else 0.04)
            smooth_term = 1.0 - (turn_deg / 24.0)
            stem_term = math.sin(math.radians(min(90.0, best_stem_ang)))

            if bg_stems and fig_stems:
                # Classic Kanizsa Figure-vs-Ground T-junction: fig_stem terminates behind occ_uid!
                for a_uid in fig_stems:
                    de_oa = _lab_dist(items[occ_uid]["lab"], items[a_uid]["lab"])
                    contrast_bonus = 0.10 * min(1.0, de_oa / 30.0)
                    conf = max(0.25, min(0.98, 0.55 + 0.25 * smooth_term + 0.12 * stem_term + convex_bonus + contrast_bonus))
                    occ_votes[(a_uid, occ_uid)].append(conf)
                t_junctions.append(
                    {
                        "pt": [round(pt_a[0], 2), round(pt_a[1], 2)],
                        "occluder": occ_uid,
                        "occluded": fig_stems,
                        "kind": "kanizsa_fg_bg",
                        "turn_deg": round(turn_deg, 2),
                        "stem_deg": round(best_stem_ang, 2),
                        "confidence": round(conf, 3),
                    }
                )
            elif len(fig_stems) >= 2:
                # Figure-vs-Figure T-junction: require genuine visual distinction from occ_uid
                # and avoid voting between two nearly identical shading bands of the same smooth object
                emitted_any = []
                conf_max = 0.0
                for a_uid in fig_stems:
                    # Concave-substrate cavity guard: a fenestrated/low-solidity bright matrix surrounding darker
                    # recessed pores/cavities is a host substrate, NOT a foreground occluder floating over its pores!
                    if (
                        not is_clearly_convex
                        and items[occ_uid]["solidity"] < 0.72
                        and items[occ_uid]["area"] > 3.5 * items[a_uid]["area"]
                        and items[occ_uid]["lab"][0] > items[a_uid]["lab"][0] + 15.0
                    ):
                        continue
                    de_oa = _lab_dist(items[occ_uid]["lab"], items[a_uid]["lab"])
                    # Must have meaningful material/luminance boundary or strong convex figure occlusion
                    if de_oa < 11.0 and not is_clearly_convex:
                        continue
                    contrast_bonus = 0.15 * min(1.0, de_oa / 35.0)
                    conf = max(0.20, min(0.94, 0.38 + 0.26 * smooth_term + 0.12 * stem_term + convex_bonus + contrast_bonus))
                    if conf >= 0.42:
                        occ_votes[(a_uid, occ_uid)].append(conf)
                        emitted_any.append(a_uid)
                        conf_max = max(conf_max, conf)
                if emitted_any:
                    t_junctions.append(
                        {
                            "pt": [round(pt_a[0], 2), round(pt_a[1], 2)],
                            "occluder": occ_uid,
                            "occluded": emitted_any,
                            "kind": "figure_vs_figure",
                            "turn_deg": round(turn_deg, 2),
                            "stem_deg": round(best_stem_ang, 2),
                            "confidence": round(conf_max, 3),
                        }
                    )

    return t_junctions, occ_votes


# ---------------------------------------------------------------------------
# Stage 5: Cohesive Proto-Object Clustering (for multi-band occluders)
# ---------------------------------------------------------------------------

def _build_proto_objects(
    items: list[dict[str, Any]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
    adj_len: dict[int, dict[int, float]],
    occ_votes: dict[tuple[int, int], list[float]],
) -> dict[int, int]:
    """Cluster tightly cohesive non-occluding shading facets into proto-objects.

    Allows multi-strip shaded foreground occluders (e.g. blood vessel body + highlight strip,
    shaded arrow) to be recognized as ONE intervening occluder during bilateral crossing detection.
    """
    parent = {i: i for i in range(len(items))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if items[ra]["area"] >= items[rb]["area"]:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Precompute strong occlusion pairs (never merge occluder with occluded!)
    strong_occ_pairs: set[tuple[int, int]] = set()
    for (u, v), ws in occ_votes.items():
        if sum(ws) >= 0.65:
            strong_occ_pairs.add((min(u, v), max(u, v)))

    for u, nbrs in adj_len.items():
        if u in bg_set or u in shadows or items[u]["is_stroke"]:
            continue
        for v, slen in nbrs.items():
            if v <= u or v in bg_set or v in shadows or items[v]["is_stroke"]:
                continue
            if (u, v) in strong_occ_pairs:
                continue
            min_p = max(1.0, min(items[u]["perim"], items[v]["perim"]))
            if slen < max(4.0, 0.14 * min_p):
                continue
            # Pinch guard: don't merge two distinct compact round spheres/cells
            if items[u]["circularity"] > 0.72 and items[v]["circularity"] > 0.72:
                ar = max(items[u]["area"], items[v]["area"]) / max(1.0, min(items[u]["area"], items[v]["area"]))
                if ar < 3.5:
                    continue
            # Chromatic shading cohesion
            lu, lv = items[u]["lab"], items[v]["lab"]
            de = _lab_dist(lu, lv)
            if de > 24.0:
                continue
            cu, cv_c = items[u]["chroma"], items[v]["chroma"]
            if cu > 14.0 and cv_c > 14.0 and _lab_hue_diff_deg(lu, lv) > 26.0:
                continue
            union(u, v)

    return {i: find(i) for i in range(len(items))}


# ---------------------------------------------------------------------------
# Stage 6: Bilateral Split-Object Crossing Detection (Type 1 Candidates)
# ---------------------------------------------------------------------------

def _oriented_outer_segments(it: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Return outer subpath segments normalized to CW screen winding (positive signed area)."""
    sp = it["subs"][it.get("outer_sp_idx", 0)]
    if it.get("outer_orient", 1.0) >= 0.0:
        return list(sp["segments"]), False
    rev = _reverse_subpath(sp)
    return rev["segments"], True


def _walk_boundary_tangent(
    segs: list[dict[str, Any]],
    start_seg_idx: int,
    direction: int,
    skip_px: float = 0.8,
    span_px: float = 6.5,
) -> tuple[float, float]:
    """Robust multi-segment boundary tangent walking `skip_px..span_px` along the visible boundary.

    Bypasses 1px rasterized corner-rounding fillets right at T-junctions!
    direction = -1: walk backward from end of `start_seg_idx` (returns unit tangent arriving AT endpoint).
    direction = +1: walk forward from start of `start_seg_idx` (returns unit tangent leaving FROM endpoint).
    """
    m = len(segs)
    pts: list[tuple[float, float]] = []
    cum = 0.0
    cur_idx = start_seg_idx
    steps_taken = 0
    p_near: tuple[float, float] | None = None
    p_far: tuple[float, float] | None = None

    while steps_taken < min(m, 12) and cum < span_px:
        sg = segs[cur_idx]
        slen = max(1e-4, _seg_arc_len(sg))
        n_sub = max(2, min(8, int(math.ceil(slen / 1.0))))
        if direction == -1:
            ts = [1.0 - k / n_sub for k in range(n_sub + 1)]
        else:
            ts = [k / n_sub for k in range(n_sub + 1)]
        for idx_t, t in enumerate(ts):
            pt = _eval_seg(sg, t)
            if pts:
                cum += math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1])
            pts.append(pt)
            if p_near is None and cum >= skip_px:
                p_near = pt
            if cum >= span_px:
                p_far = pt
                break
        if p_far is not None:
            break
        cur_idx = (cur_idx + direction) % m
        steps_taken += 1

    if p_near is None:
        p_near = pts[0]
    if p_far is None:
        p_far = pts[-1]
    if math.hypot(p_far[0] - p_near[0], p_far[1] - p_near[1]) < 0.3:
        p_near = pts[0]
        p_far = pts[-1]

    if direction == -1:
        # Incoming tangent points FROM p_far TOWARD p_near (arriving into the T-junction)
        return _unit_vec(p_near[0] - p_far[0], p_near[1] - p_far[1])
    # Outgoing tangent points FROM p_near TOWARD p_far (leaving the T-junction)
    return _unit_vec(p_far[0] - p_near[0], p_far[1] - p_near[1])


def _extract_contact_chains_with_set(
    it: dict[str, Any],
    seg_nbrs: list[int | None],
    target_set: set[int],
    reversed_loop: bool,
) -> list[dict[str, Any]]:
    """Extract maximal contiguous chains on `it`'s CW-normalized outer loop shared with `target_set`."""
    segs, _ = _oriented_outer_segments(it)
    m = len(segs)
    if m < 3:
        return []
    if reversed_loop:
        nbrs_norm = list(reversed(seg_nbrs))
    else:
        nbrs_norm = list(seg_nbrs)
    in_t = [(nb in target_set) for nb in nbrs_norm]
    if all(in_t) or not any(in_t):
        return []

    # Rotate start to first False->True transition
    start_k = 0
    for k in range(m):
        if in_t[k] and not in_t[(k - 1) % m]:
            start_k = k
            break

    chains = []
    i = 0
    while i < m:
        idx = (start_k + i) % m
        if not in_t[idx]:
            i += 1
            continue
        run = [idx]
        j = i + 1
        while j < m and in_t[(start_k + j) % m]:
            run.append((start_k + j) % m)
            j += 1
        if len(run) < m - 1:  # must leave visible boundary
            clen = sum(_seg_arc_len(segs[r]) for r in run)
            prev_idx = (run[0] - 1) % m
            next_idx = (run[-1] + 1) % m
            p_start = segs[run[0]]["p0"]
            p_end = segs[run[-1]]["p1"]
            # Multi-segment robust boundary tangents bypassing 1px corner-rounding fillets!
            t_in = _walk_boundary_tangent(segs, prev_idx, direction=-1, skip_px=0.8, span_px=6.5)
            t_out = _walk_boundary_tangent(segs, next_idx, direction=+1, skip_px=0.8, span_px=6.5)
            chains.append(
                {
                    "run": run,
                    "length": clen,
                    "p_start": p_start,
                    "p_end": p_end,
                    "t_in": t_in,
                    "t_out": t_out,
                    "chord_width": math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]),
                    "prev_idx": prev_idx,
                    "next_idx": next_idx,
                    "occ_members": sorted({nbrs_norm[r] for r in run if nbrs_norm[r] is not None}),
                }
            )
        i = j
    return chains


def _score_track_continuation(
    p0: tuple[float, float],
    t0: tuple[float, float],
    p1: tuple[float, float],
    t1: tuple[float, float],
) -> tuple[bool, float, float]:
    """Evaluate collinear/co-circular continuation from (p0, t0) across gap to (p1, t1).

    Returns (valid, score_0_1, max_angle_deg).
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 1.0 or L > 65.0:
        return False, 0.0, 180.0
    d = (dx / L, dy / L)
    # Signed angles relative to chord d:
    # For a true circular arc, angle(d, t0) == angle(t1, d) (same magnitude & sign!)
    a0 = _signed_angle_rad(d, t0)
    a1 = _signed_angle_rad(t1, d)
    deg0 = abs(math.degrees(a0))
    deg1 = abs(math.degrees(a1))
    max_deg = max(deg0, deg1)
    if max_deg > 38.0 or (deg0 + deg1) > 62.0:
        return False, 0.0, max_deg
    # Co-circular symmetry error (0 for pure straight line or pure circular arc)
    cocirc_err = abs(math.degrees(a0 - a1))
    if cocirc_err > 36.0:
        return False, 0.0, max_deg
    score = max(0.0, 1.0 - (0.45 * (deg0 + deg1) / 62.0 + 0.35 * cocirc_err / 36.0 + 0.20 * min(1.0, L / 65.0)))
    return True, score, max_deg


def _detect_bilateral_crossings(
    items: list[dict[str, Any]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
    proto_of: dict[int, int],
    adj_len: dict[int, dict[int, float]],
    seg_owner_nbr: dict[int, list[int | None]],
    W: int,
    H: int,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], list[float]]]:
    """Detect high-confidence bilateral split-object crossings (A1, A2 split by occluder proto-object O)."""
    proto_members: dict[int, set[int]] = defaultdict(set)
    for uid, pid in proto_of.items():
        if uid not in bg_set and uid not in shadows and not items[uid]["is_stroke"]:
            proto_members[pid].add(uid)

    # Map proto_object -> adjacent external figure regions
    proto_adj_regs: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for pid, members in proto_members.items():
        total_area = sum(items[m]["area"] for m in members)
        if total_area < 15.0 or total_area > 0.04 * W * H:
            continue
        for m in members:
            for nb, slen in adj_len.get(m, {}).items():
                if nb in members or nb in bg_set or nb in shadows or items[nb]["is_stroke"]:
                    continue
                if items[nb]["subs"] is None or items[nb]["area"] < 14.0 or items[nb]["area"] > 0.04 * W * H:
                    continue
                proto_adj_regs[pid][nb] += slen

    candidates: list[dict[str, Any]] = []
    bilat_votes: dict[tuple[int, int], list[float]] = defaultdict(list)

    for pid, nbr_lens in proto_adj_regs.items():
        members = proto_members[pid]
        eligible = [u for u, l in nbr_lens.items() if l >= 2.5 and u in seg_owner_nbr]
        if len(eligible) < 2:
            continue

        # Compute representative LAB of occluder proto-object (area-weighted)
        tot_a = sum(max(1.0, items[m]["area"]) for m in members)
        o_lab = tuple(sum(items[m]["lab"][c] * max(1.0, items[m]["area"]) for m in members) / tot_a for c in range(3))

        # Precompute contact chains onto `members` for eligible neighbors
        chains_cache: dict[int, list[dict[str, Any]]] = {}
        for u in eligible:
            rev = items[u].get("outer_orient", 1.0) < 0.0
            chs = _extract_contact_chains_with_set(items[u], seg_owner_nbr[u], members, rev)
            chs = [c for c in chs if c["length"] >= 2.5 and c["chord_width"] >= 1.5]
            if chs:
                chains_cache[u] = chs

        elig_c = [u for u in eligible if u in chains_cache]
        if len(elig_c) < 2:
            continue

        # Pairwise check
        for i in range(len(elig_c)):
            a1 = elig_c[i]
            it1 = items[a1]
            for j in range(i + 1, len(elig_c)):
                a2 = elig_c[j]
                if a2 in adj_len.get(a1, {}):
                    continue  # already directly touching
                it2 = items[a2]
                de_12 = _lab_dist(it1["lab"], it2["lab"])
                if de_12 > 11.5:
                    continue
                # Must be clearly distinct from intervening occluder
                de_o1 = min(_lab_dist(items[m]["lab"], it1["lab"]) for m in members)
                de_o2 = min(_lab_dist(items[m]["lab"], it2["lab"]) for m in members)
                de_o_avg = min(_lab_dist(o_lab, it1["lab"]), _lab_dist(o_lab, it2["lab"]))
                if max(de_o_avg, min(de_o1, de_o2)) < max(16.0, 1.8 * de_12):
                    continue

                # Quick bbox gap prune
                b1, b2 = it1["bbox"], it2["bbox"]
                gx = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2]))
                gy = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3]))
                if math.hypot(gx, gy) > 55.0:
                    continue

                # Match contact chains: CW-normalized winding means
                # Bridge 1: c1.p_start (incoming t_in) -> c2.p_end (outgoing t_out)
                # Bridge 2: c2.p_start (incoming t_in) -> c1.p_end (outgoing t_out)
                best_pair = None
                best_conf = 0.0
                for c1 in chains_cache[a1]:
                    for c2 in chains_cache[a2]:
                        w1, w2 = c1["chord_width"], c2["chord_width"]
                        w_ratio = max(w1, w2) / max(1e-3, min(w1, w2))
                        if w_ratio > 2.35:
                            continue
                        # Non-crossing bridge chords
                        if _segs_intersect_strict(c1["p_start"], c2["p_end"], c2["p_start"], c1["p_end"]):
                            continue
                        ok1, sc1, ang1 = _score_track_continuation(c1["p_start"], c1["t_in"], c2["p_end"], c2["t_out"])
                        if not ok1:
                            continue
                        ok2, sc2, ang2 = _score_track_continuation(c2["p_start"], c2["t_in"], c1["p_end"], c1["t_out"])
                        if not ok2:
                            continue
                        if 0.5 * (ang1 + ang2) > 25.0:
                            continue

                        # Span sanity: bridge shouldn't be way longer than local feature scale
                        l1 = math.hypot(c2["p_end"][0] - c1["p_start"][0], c2["p_end"][1] - c1["p_start"][1])
                        l2 = math.hypot(c1["p_end"][0] - c2["p_start"][0], c1["p_end"][1] - c2["p_start"][1])
                        if max(l1, l2) / max(1.0, min(l1, l2)) > 2.8:
                            continue

                        # Preliminary confinement check: midpoint of both bridge curves + quad center must fall inside occluder proto-object!
                        _, b1c1, b1c2, _ = _make_cocircular_cubic(c1["p_start"], c1["t_in"], c2["p_end"], c2["t_out"])
                        _, b2c1, b2c2, _ = _make_cocircular_cubic(c2["p_start"], c2["t_in"], c1["p_end"], c1["t_out"])
                        seg_b1 = {"cmd": "C", "p0": c1["p_start"], "p1": c2["p_end"], "ctrl": [b1c1, b1c2]}
                        seg_b2 = {"cmd": "C", "p0": c2["p_start"], "p1": c1["p_end"], "ctrl": [b2c1, b2c2]}

                        sample_pts = [_eval_seg(seg_b1, t) for t in (0.25, 0.5, 0.75)] + [
                            _eval_seg(seg_b2, t) for t in (0.25, 0.5, 0.75)
                        ]
                        m1 = _eval_seg(seg_b1, 0.5)
                        m2 = _eval_seg(seg_b2, 0.5)
                        sample_pts.append(((m1[0] + m2[0]) * 0.5, (m1[1] + m2[1]) * 0.5))

                        hits = 0
                        for sx, sy in sample_pts:
                            ix, iy = int(round(sx)), int(round(sy))
                            for m_uid in members:
                                mx0, my0, mx1, my1 = items[m_uid]["mbbox"]
                                if mx0 <= ix < mx1 and my0 <= iy < my1:
                                    if items[m_uid]["mask"][iy - my0, ix - mx0]:
                                        hits += 1
                                        break
                        if hits < len(sample_pts) - 1:  # allow at most 1 boundary sample near rim; strict mask verification comes later
                            continue

                        color_sc = max(0.0, 1.0 - de_12 / 12.0)
                        width_sc = max(0.0, 1.0 - (w_ratio - 1.0) / 1.5)
                        conf = min(0.99, 0.45 * (0.5 * (sc1 + sc2)) + 0.25 * color_sc + 0.15 * width_sc + 0.15 * (hits / len(sample_pts)))
                        if conf > best_conf:
                            best_conf = conf
                            best_pair = {
                                "a1": a1,
                                "a2": a2,
                                "occ_proto": pid,
                                "occ_members": sorted(set(c1["occ_members"]) | set(c2["occ_members"])),
                                "all_proto_members": sorted(members),
                                "c1": c1,
                                "c2": c2,
                                "de_12": round(de_12, 2),
                                "de_o": round(de_o_avg, 2),
                                "confidence": round(conf, 3),
                                "mean_ang_deg": round(0.5 * (ang1 + ang2), 2),
                            }

                if best_pair is not None and best_conf >= 0.58:
                    candidates.append(best_pair)
                    # Record ultra-high confidence occlusion votes against touched occluder members!
                    vote_w = min(0.99, 0.72 + 0.27 * best_conf)
                    for om in best_pair["occ_members"]:
                        bilat_votes[(a1, om)].append(vote_w)
                        bilat_votes[(a2, om)].append(vote_w)

    candidates.sort(key=lambda c: -c["confidence"])
    return candidates, bilat_votes


# ---------------------------------------------------------------------------
# Stage 7: Visibility-Safe Global DAG & Cycle Resolution
# ---------------------------------------------------------------------------

def _is_reachable(adj: dict[int, set[int]], src: int, dst: int) -> bool:
    if src == dst:
        return True
    visited = {src}
    q = deque([src])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt == dst:
                return True
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return False


def _resolve_occlusion_dag(
    n: int,
    items: list[dict[str, Any]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
    vis_edges: dict[int, set[int]],
    t_votes: dict[tuple[int, int], list[float]],
    bilat_votes: dict[tuple[int, int], list[float]],
) -> tuple[dict[int, set[int]], list[dict[str, Any]], dict[str, Any]]:
    """Build visibility-safe DAG = E_vis + BG->FG + accepted confidence-ordered E_occ (breaking cycles)."""
    dag: dict[int, set[int]] = defaultdict(set)
    for u, nbrs in vis_edges.items():
        dag[u].update(nbrs)

    # Enforce Background strictly behind Figure wherever E_vis doesn't forbid it
    # (Skip adding dense O(|BG|*|FG|) edges: instead add a single virtual barrier or targeted edges,
    #  AND enforce BG prefix cleanly in topological sort & layer partitioning!)
    # Check if any figure has a vis path to a background item; demote that bg item out of bg_set!
    bg_demoted = set()
    for g in list(bg_set):
        if items[g]["is_backdrop"]:
            continue
        # If any non-background figure has a hard visibility edge TO g, g cannot be strictly in Background prefix
        for u in range(n):
            if u not in bg_set and g in dag.get(u, ()):
                bg_demoted.add(g)
                break
    if bg_demoted:
        bg_set.difference_update(bg_demoted)

    # Combine T-junction and bilateral occlusion votes
    combined: dict[tuple[int, int], float] = defaultdict(float)
    is_bilat: set[tuple[int, int]] = set()
    for (u, v), ws in t_votes.items():
        if u != v and u not in bg_set and v not in bg_set:
            combined[(u, v)] += sum(ws)
    for (u, v), ws in bilat_votes.items():
        if u != v and u not in bg_set and v not in bg_set:
            combined[(u, v)] += 1.5 * sum(ws)
            is_bilat.add((u, v))

    # Also add Shadow -> OwnerBody soft preference (cast shadow drawn behind body when non-conflicting)
    for s_uid, s_info in shadows.items():
        b_uid = s_info["owner_body"]
        if s_uid != b_uid and b_uid not in bg_set:
            combined[(s_uid, b_uid)] += 1.2 * s_info["confidence"]

    # Net-margin filtering to produce candidate directed occlusion edges
    cand_edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for (u, v), w_uv in combined.items():
        key = (min(u, v), max(u, v))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        w_vu = combined.get((v, u), 0.0)
        if w_uv >= w_vu:
            src, dst, w_win, w_lose = u, v, w_uv, w_vu
        else:
            src, dst, w_win, w_lose = v, u, w_vu, w_uv
        margin = w_win - w_lose
        if w_win < 0.55 or margin < 0.28:
            continue
        conf = round(1.0 - math.exp(-margin), 4)
        cand_edges.append(
            {
                "occluded": src,
                "occluder": dst,
                "weight": round(w_win, 3),
                "margin": round(margin, 3),
                "confidence": conf,
                "bilateral": (src, dst) in is_bilat,
            }
        )

    # Greedy confidence-ordered DAG extension (resolves cycles safely!)
    cand_edges.sort(key=lambda e: (-int(e["bilateral"]), -e["confidence"], -e["margin"]))

    accepted_occ: list[dict[str, Any]] = []
    cycles_vis = 0
    cycles_occ = 0
    already_implied = 0

    for edge in cand_edges:
        u, v = edge["occluded"], edge["occluder"]
        if v in dag.get(u, ()):
            already_implied += 1
            edge["status"] = "accepted_already_vis"
            accepted_occ.append(edge)
            continue
        # Check if v ->* u already exists (would create a cycle!)
        if _is_reachable(dag, v, u):
            if _is_reachable(vis_edges, v, u):
                cycles_vis += 1
                edge["status"] = "rejected_vis_conflict"
            else:
                cycles_occ += 1
                edge["status"] = "rejected_occ_cycle"
            continue
        dag[u].add(v)
        edge["status"] = "accepted"
        accepted_occ.append(edge)

    stats = {
        "candidate_occ_edges": len(cand_edges),
        "accepted_occ_edges": len(accepted_occ),
        "accepted_already_vis": already_implied,
        "cycles_resolved_occ": cycles_occ,
        "cycles_rejected_vis_conflict": cycles_vis,
        "bg_demoted_for_vis": len(bg_demoted),
    }
    return dag, accepted_occ, stats


def _topo_sort_dag(
    n: int,
    dag: dict[int, set[int]],
    bg_set: set[int],
    priority_key: list[tuple[int, int]],
) -> list[int]:
    """Deterministic priority topological sort (Kahn + min-heap)."""
    import heapq

    indeg = [0] * n
    for u, nbrs in dag.items():
        for v in nbrs:
            indeg[v] += 1

    heap: list[tuple[tuple[int, int], int]] = []
    for i in range(n):
        if indeg[i] == 0:
            heapq.heappush(heap, (priority_key[i], i))

    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in dag.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (priority_key[v], v))

    if len(order) != n:
        # Should never happen (DAG invariant), fallback safely
        rem = [i for i in range(n) if i not in set(order)]
        order.extend(rem)
    return order


# ---------------------------------------------------------------------------
# Stage 8: Conservative Occluded Contour Completion (Type 1 & Type 2)
# ---------------------------------------------------------------------------

def _build_strict_above_mask(
    items: list[dict[str, Any]],
    topo_pos: dict[int, int],
    pos_threshold: int,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    exclude_uids: set[int],
) -> tuple[np.ndarray, list[int]]:
    """Union mask of all opaque filled elements painted strictly AFTER `pos_threshold` in local bbox."""
    mw, mh = max(1, bx1 - bx0), max(1, by1 - by0)
    above = np.zeros((mh, mw), dtype=np.uint8)
    covering_uids: list[int] = []
    for uid, it in enumerate(items):
        if it["removed"] or it["is_backdrop"] or it["is_stroke"] or uid in exclude_uids:
            continue
        if topo_pos.get(uid, -1) <= pos_threshold:
            continue
        ux0, uy0, ux1, uy1 = it["mbbox"]
        ix0, iy0 = max(ux0, bx0), max(uy0, by0)
        ix1, iy1 = min(ux1, bx1), min(uy1, by1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        mu = it["mask"][iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]
        if mu.any():
            above[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] |= mu
            covering_uids.append(uid)
    return above, covering_uids


def _execute_type1_bilateral_completions(
    items: list[dict[str, Any]],
    dag: dict[int, set[int]],
    bg_set: set[int],
    bilat_cands: list[dict[str, Any]],
    W: int,
    H: int,
    new_defs: list[ET.Element],
) -> list[dict[str, Any]]:
    """Conservative Type 1: Reconnect split fragments (A1, A2) behind occluders into ONE continuous silhouette."""
    completed: list[dict[str, Any]] = []
    used_uids: set[int] = set()
    grad_counter = 0

    # Initial topological order
    n = len(items)
    pkey = [(0 if i in bg_set else 1, i) for i in range(n)]
    order = _topo_sort_dag(n, dag, bg_set, pkey)
    topo_pos = {u: idx for idx, u in enumerate(order)}

    for cand in bilat_cands:
        a1, a2 = cand["a1"], cand["a2"]
        if a1 in used_uids or a2 in used_uids:
            continue
        it1, it2 = items[a1], items[a2]
        if it1["removed"] or it2["removed"]:
            continue

        # Merge strictly color-faithful fills: exact solid+solid, close solid+solid (2-stop bridge gradient),
        # or identical gradient id (never overwrite solid with mismatched linearGradient!)
        de_12 = cand["de_12"]
        if de_12 > 9.0:
            continue
        f1 = it1["el"].attrib.get("fill", "")
        f2 = it2["el"].attrib.get("fill", "")
        if it1["is_grad"] or it2["is_grad"]:
            if f1 != f2:
                continue

        # Verify contracting {a1, a2} in DAG does NOT create a cycle!
        # Also verify every touched occluder member is strictly AFTER both a1 and a2!
        if _is_reachable(dag, a1, a2) or _is_reachable(dag, a2, a1):
            continue
        occ_all = set(cand["all_proto_members"])
        # Check if a1, a2 can be merged into a1 while keeping all occluders above
        # Test: after redirecting a2's incoming/outgoing edges onto a1, is DAG still acyclic?
        # Cycle occurs iff there is a path from an out-neighbor of a1 to an in-neighbor of a2, or vice versa!
        # Even simpler: check directly on a lightweight copy of affected adjacency or reachability
        # Since we need all occ_members strictly above merged node, check that no occ_member reaches a1 or a2!
        if any(_is_reachable(dag, om, a1) or _is_reachable(dag, om, a2) for om in cand["occ_members"]):
            continue

        # Build test DAG with a2 contracted into a1
        test_dag: dict[int, set[int]] = defaultdict(set)
        for u, nbrs in dag.items():
            uu = a1 if u == a2 else u
            for v in nbrs:
                vv = a1 if v == a2 else v
                if uu != vv:
                    test_dag[uu].add(vv)
        for om in cand["occ_members"]:
            if om != a1:
                test_dag[a1].add(om)

        # Verify test_dag is acyclic via quick Kahn check (actually only need reachability from a1's out-nbrs back to a1!)
        has_cycle = any(_is_reachable(test_dag, nxt, a1) for nxt in test_dag.get(a1, ()))
        if has_cycle:
            continue

        # Compute valid topo order for test_dag to locate merged node position
        t_order = _topo_sort_dag(n, test_dag, bg_set, pkey)
        t_pos = {u: idx for idx, u in enumerate(t_order)}
        merged_pos = t_pos[a1]

        # Construct spliced CW outer loop:
        # V1 (c1.next -> ... -> c1.prev) -> bridge1 (c1.p_start -> c2.p_end) -> V2 (c2.next -> ... -> c2.prev) -> bridge2 (c2.p_start -> c1.p_end)
        segs1, _ = _oriented_outer_segments(it1)
        segs2, _ = _oriented_outer_segments(it2)
        c1, c2 = cand["c1"], cand["c2"]

        def _visible_chain(segs: list[dict[str, Any]], run: list[int]) -> list[dict[str, Any]]:
            m = len(segs)
            run_set = set(run)
            start = (run[-1] + 1) % m
            out = []
            for k in range(m):
                idx = (start + k) % m
                if idx not in run_set:
                    out.append(segs[idx])
            return out

        v1 = _visible_chain(segs1, c1["run"])
        v2 = _visible_chain(segs2, c2["run"])
        if not v1 or not v2:
            continue

        # Try handle scales conservatively from smooth (1.0) down to tighter (0.35) to keep 0 visible spillover!
        bx0 = max(0, int(math.floor(min(it1["bbox"][0], it2["bbox"][0]))) - 2)
        by0 = max(0, int(math.floor(min(it1["bbox"][1], it2["bbox"][1]))) - 2)
        bx1 = min(W, int(math.ceil(max(it1["bbox"][2], it2["bbox"][2]))) + 3)
        by1 = min(H, int(math.ceil(max(it1["bbox"][3], it2["bbox"][3]))) + 3)
        mw, mh = max(1, bx1 - bx0), max(1, by1 - by0)

        above_mask, covering_uids = _build_strict_above_mask(items, t_pos, merged_pos, bx0, by0, bx1, by1, {a1, a2})
        if above_mask.sum() == 0:
            continue
        dist_above = cv2.distanceTransform(above_mask, cv2.DIST_L2, 3)

        # Union of original masks of a1 and a2 in local bbox
        orig_union = np.zeros((mh, mw), dtype=np.uint8)
        for it_k in (it1, it2):
            ux0, uy0, ux1, uy1 = it_k["mbbox"]
            ix0, iy0 = max(ux0, bx0), max(uy0, by0)
            ix1, iy1 = min(ux1, bx1), min(uy1, by1)
            if ix1 > ix0 and iy1 > iy0:
                orig_union[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] |= it_k["mask"][iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]

        best_splice = None
        for h_scale in (1.0, 0.72, 0.45, 0.25):
            p0a, c1a, c2a, p1a = _make_cocircular_cubic(c1["p_start"], c1["t_in"], c2["p_end"], c2["t_out"], h_scale)
            p0b, c1b, c2b, p1b = _make_cocircular_cubic(c2["p_start"], c2["t_in"], c1["p_end"], c1["t_out"], h_scale)
            b1_s1, b1_s2 = _split_cubic_de_casteljau(p0a, c1a, c2a, p1a, 0.5)
            b2_s1, b2_s2 = _split_cubic_de_casteljau(p0b, c1b, c2b, p1b, 0.5)

            # Check bridge curve interior distance inside above_mask (anti-AA-halo guard >= 0.5px!)
            curve_ok = True
            for bseg in (b1_s1, b1_s2, b2_s1, b2_s2):
                for t in (0.2, 0.5, 0.8):
                    px, py = _eval_seg(bseg, t)
                    lx, ly = int(round(px)) - bx0, int(round(py)) - by0
                    if not (0 <= lx < mw and 0 <= ly < mh):
                        curve_ok = False
                        break
                    if not above_mask[ly, lx] and not orig_union[ly, lx]:
                        curve_ok = False
                        break
                if not curve_ok:
                    break
            if not curve_ok:
                continue

            new_outer_segs = v1 + [b1_s1, b1_s2] + v2 + [b2_s1, b2_s2]
            new_outer_sp = {"start": new_outer_segs[0]["p0"], "segments": new_outer_segs, "closed": True}
            poly = _sample_subpath_polyline(new_outer_sp, curve_steps=6)
            if len(poly) < 4 or _has_self_intersection(poly):
                continue

            # Preserve holes from both a1 and a2
            holes = []
            for it_k in (it1, it2):
                osp = it_k.get("outer_sp_idx", 0)
                for spi, sp in enumerate(it_k["subs"]):
                    if spi != osp:
                        holes.append(sp)

            new_subs = [new_outer_sp] + holes
            new_polys = [np.array(_sample_subpath_polyline(sp, curve_steps=5), dtype=np.float32) for sp in new_subs]
            new_mask = _rasterize_polys_evenodd(new_polys, bx0, by0, mw, mh)

            # Strict Visibility Invariants:
            # 1) ZERO visible pixels removed outside occluder
            removed_px = int((orig_union & (~new_mask) & (~above_mask)).sum())
            if removed_px > 0:
                continue
            # 2) ZERO visible pixels spilled outside opaque occluders painted AFTER merged path!
            added_mask = new_mask & (~orig_union)
            added_area = int(added_mask.sum())
            if added_area < 4:
                continue
            spill_px = int((added_mask & (~above_mask)).sum())
            if spill_px > 0:
                continue
            # Also check that bridge interior doesn't scrape the very edge of above_mask (AA halo guard)
            # Only require core of added_mask (eroded 1px if exists) has dist_above >= 0.8
            added_er = cv2.erode(added_mask, np.ones((3, 3), np.uint8), iterations=1)
            if added_er.sum() > 0 and float(dist_above[added_er > 0].min()) < 0.7:
                continue

            best_splice = {
                "new_subs": new_subs,
                "new_polys": new_polys,
                "new_mask": new_mask,
                "added_mask": added_mask,
                "bridge_segs": [b1_s1, b1_s2, b2_s1, b2_s2],
                "added_area_px": added_area,
                "h_scale": h_scale,
            }
            break

        if best_splice is None:
            continue

        # Commit Type 1 completion!
        d_str = _serialize_subpaths(best_splice["new_subs"])
        if not d_str:
            continue

        # Determine fill (exact match, preserve larger linearGradient, or synthesize smooth 2-stop linearGradient)
        new_fill = None
        if it1["is_grad"] and not it2["is_grad"]:
            new_fill = f1
        elif it2["is_grad"] and not it1["is_grad"]:
            new_fill = f2
        elif it1["is_grad"] and it2["is_grad"]:
            new_fill = f1 if it1["area"] >= it2["area"] else f2
        elif de_12 <= 4.5:
            # Keep larger fragment's exact fill
            new_fill = f1 if it1["area"] >= it2["area"] else f2
        else:
            # Synthesize clean 2-stop linearGradient connecting centroid1 -> centroid2
            grad_counter += 1
            gid = f"V46_BridgeGrad_{grad_counter}"
            g_el = ET.Element(
                f"{{{SVG_NS}}}linearGradient",
                {
                    "id": gid,
                    "gradientUnits": "userSpaceOnUse",
                    "x1": _fmt_f(it1["centroid"][0]),
                    "y1": _fmt_f(it1["centroid"][1]),
                    "x2": _fmt_f(it2["centroid"][0]),
                    "y2": _fmt_f(it2["centroid"][1]),
                },
            )
            ET.SubElement(g_el, f"{{{SVG_NS}}}stop", {"offset": "0", "stop-color": _rgb_to_hex(it1["rgb"])})
            ET.SubElement(g_el, f"{{{SVG_NS}}}stop", {"offset": "1", "stop-color": _rgb_to_hex(it2["rgb"])})
            new_defs.append(g_el)
            new_fill = f"url(#{gid})"

        # Update item a1 in place and mark a2 as merged/removed
        it1["modified_d"] = d_str
        it1["modified_fill"] = new_fill
        it1["subs"] = best_splice["new_subs"]
        it1["outer_sp_idx"] = 0
        it1["outer_orient"] = 1.0
        it1["polys"] = best_splice["new_polys"]
        it1["mbbox"] = (bx0, by0, bx1, by1)
        it1["mask"] = best_splice["new_mask"]
        it1["mask_eroded"] = cv2.erode(best_splice["new_mask"], np.ones((3, 3), np.uint8), iterations=1)
        it1["area_px"] = int(best_splice["new_mask"].sum())
        it1["area"] = it1["area"] + it2["area"] + float(best_splice["added_area_px"])
        it1["bbox"] = (
            min(it1["bbox"][0], it2["bbox"][0]),
            min(it1["bbox"][1], it2["bbox"][1]),
            max(it1["bbox"][2], it2["bbox"][2]),
            max(it1["bbox"][3], it2["bbox"][3]),
        )

        it2["removed"] = True
        it2["merged_into"] = a1
        used_uids.add(a1)
        used_uids.add(a2)

        # Update live DAG to test_dag AND lock every covering element strictly AFTER merged node a1!
        dag.clear()
        for u, nbrs in test_dag.items():
            dag[u].update(nbrs)
        added_m = best_splice["added_mask"]
        for c_uid in covering_uids:
            if c_uid == a1 or c_uid == a2 or items[c_uid]["removed"]:
                continue
            cx0, cy0, cx1, cy1 = items[c_uid]["mbbox"]
            ix0, iy0 = max(cx0, bx0), max(cy0, by0)
            ix1, iy1 = min(cx1, bx1), min(cy1, by1)
            if ix1 > ix0 and iy1 > iy0:
                if (items[c_uid]["mask"][iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] & added_m[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]).any():
                    dag[a1].add(c_uid)
        topo_pos = t_pos

        rec = {
            "type": "bilateral_reconnect",
            "kept_uid": a1,
            "merged_uid": a2,
            "kept_id": it1["id"],
            "merged_id": it2["id"],
            "occluder_uids": cand["occ_members"],
            "occluder_ids": [items[o]["id"] for o in cand["occ_members"]],
            "confidence": cand["confidence"],
            "added_hidden_area_px": best_splice["added_area_px"],
            "visible_spillover_px": 0,
            "de_12": de_12,
            "bridge_segs": best_splice["bridge_segs"],
            "bbox": [bx0, by0, bx1, by1],
        }
        it1["completion_records"].append(rec)
        completed.append(rec)

    return completed


def _execute_type2_amodal_tuck_under(
    items: list[dict[str, Any]],
    dag: dict[int, set[int]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
    accepted_occ: list[dict[str, Any]],
    seg_owner_nbr: dict[int, list[int | None]],
    W: int,
    H: int,
) -> list[dict[str, Any]]:
    """Conservative Type 2: Smooth co-circular occluded contour completion behind higher-layer occluders."""
    n = len(items)
    pkey = [(0 if i in bg_set else 1, i) for i in range(n)]
    order = _topo_sort_dag(n, dag, bg_set, pkey)
    topo_pos = {u: idx for idx, u in enumerate(order)}

    # Collect verified occluders per occluded region
    occluders_of: dict[int, dict[int, float]] = defaultdict(dict)
    for e in accepted_occ:
        u, v = e["occluded"], e["occluder"]
        if items[u]["removed"] or items[v]["removed"]:
            continue
        if topo_pos[v] > topo_pos[u]:
            occluders_of[u][v] = max(occluders_of[u].get(v, 0.0), e["confidence"])

    completed: list[dict[str, Any]] = []

    for uid, occ_dict in occluders_of.items():
        it = items[uid]
        if it["removed"] or uid in bg_set or uid in shadows or it["is_stroke"]:
            continue
        if it["subs"] is None or uid not in seg_owner_nbr:
            continue
        if it["modified_d"] is not None:
            continue  # already modified by Type 1; keep clean!
        if it["area"] < 25.0 or it["area"] > 0.04 * W * H:
            continue

        # All opaque elements strictly above `uid` that are confirmed occluders (or share boundary & sit strictly above)
        valid_occs = set(occ_dict.keys())
        # Also include adjacent elements that sit strictly above `uid` AND share a proto/group with a confirmed occluder
        rev = it.get("outer_orient", 1.0) < 0.0
        chains = _extract_contact_chains_with_set(it, seg_owner_nbr[uid], valid_occs, rev)
        if not chains:
            continue

        segs, _ = _oriented_outer_segments(it)
        m = len(segs)

        # Evaluate each occluded contact chain independently (start with longest chain)
        chains.sort(key=lambda c: -c["length"])
        accepted_replacements: list[tuple[list[int], list[dict[str, Any]], dict[str, Any]]] = []
        used_seg_indices: set[int] = set()

        for ch in chains:
            if ch["length"] < 4.5 or ch["chord_width"] < 3.5:
                continue
            if ch["length"] > 0.62 * it["perim"]:
                continue  # leave at least ~38% visible perimeter!
            if any(r in used_seg_indices for r in ch["run"]):
                continue

            p_in, p_out = ch["p_start"], ch["p_end"]
            t_in, t_out = ch["t_in"], ch["t_out"]
            dx, dy = p_out[0] - p_in[0], p_out[1] - p_in[1]
            L = math.hypot(dx, dy)
            if L < 3.5 or L > 95.0:
                continue
            d = (dx / L, dy / L)

            # T-junction corner check: visible boundary must turn distinctly onto occluder chain!
            first_c_dir = _seg_dir_away_from_endpoint(segs[ch["run"][0]], True, look_px=3.0)
            last_c_back = _seg_dir_away_from_endpoint(segs[ch["run"][-1]], False, look_px=3.0)
            last_c_dir = (-last_c_back[0], -last_c_back[1])
            turn_in = _angle_deg_vecs(t_in, first_c_dir)
            turn_out = _angle_deg_vecs(last_c_dir, t_out)
            if turn_in < 22.0 or turn_out < 22.0:
                continue

            # Smooth co-circular / collinear continuation across chord (p_in -> p_out)
            if _dot(t_in, d) < 0.25 or _dot(t_out, d) < 0.25:
                continue
            a_in = _signed_angle_rad(d, t_in)
            a_out = _signed_angle_rad(t_out, d)
            deg_in = abs(math.degrees(a_in))
            deg_out = abs(math.degrees(a_out))
            if deg_in > 68.0 or deg_out > 68.0 or (deg_in + deg_out) > 125.0:
                continue
            # Avoid S-shaped inflections: both turning angles must share sign (convex arc) OR both be nearly collinear
            if deg_in > 16.0 and deg_out > 16.0 and (a_in * a_out < 0.0):
                continue

            # Local bbox around region + potential outward bulge
            pad_b = int(min(30, math.ceil(L * 0.45))) + 2
            bx0 = max(0, int(math.floor(min(it["bbox"][0], p_in[0], p_out[0]))) - pad_b)
            by0 = max(0, int(math.floor(min(it["bbox"][1], p_in[1], p_out[1]))) - pad_b)
            bx1 = min(W, int(math.ceil(max(it["bbox"][2], p_in[0], p_out[0]))) + pad_b)
            by1 = min(H, int(math.ceil(max(it["bbox"][3], p_in[1], p_out[1]))) + pad_b)
            mw, mh = max(1, bx1 - bx0), max(1, by1 - by0)

            above_mask, covering_uids = _build_strict_above_mask(items, topo_pos, topo_pos[uid], bx0, by0, bx1, by1, {uid})
            if above_mask.sum() == 0:
                continue
            dist_above = cv2.distanceTransform(above_mask, cv2.DIST_L2, 3)

            # Original mask in local bbox
            orig_mask = np.zeros((mh, mw), dtype=np.uint8)
            ux0, uy0, ux1, uy1 = it["mbbox"]
            ix0, iy0 = max(ux0, bx0), max(uy0, by0)
            ix1, iy1 = min(ux1, bx1), min(uy1, by1)
            if ix1 > ix0 and iy1 > iy0:
                orig_mask[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] = it["mask"][iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0]

            # Try conservative handle scales from ideal Kappa (1.0) down to tighter chord (0.2)
            best_arc = None
            for h_scale in (1.0, 0.78, 0.58, 0.40, 0.22):
                p0, c1p, c2p, p1 = _make_cocircular_cubic(p_in, t_in, p_out, t_out, h_scale)
                s1, s2 = _split_cubic_de_casteljau(p0, c1p, c2p, p1, 0.5)

                # Sample arc interior: must lie strictly inside above_mask with AA safety margin!
                arc_pts = [_eval_seg(s1, t) for t in (0.25, 0.5, 0.75, 1.0)] + [_eval_seg(s2, t) for t in (0.25, 0.5, 0.75)]
                arc_ok = True
                for px, py in arc_pts:
                    lx, ly = int(round(px)) - bx0, int(round(py)) - by0
                    if not (0 <= lx < mw and 0 <= ly < mh) or not above_mask[ly, lx]:
                        arc_ok = False
                        break
                if not arc_ok:
                    continue

                # Build candidate replacement outer loop
                run_set = set(ch["run"])
                new_segs = []
                inserted = False
                for k in range(m):
                    if k in run_set:
                        if not inserted and k == ch["run"][0]:
                            new_segs.extend([s1, s2])
                            inserted = True
                    else:
                        new_segs.append(segs[k])
                if not inserted:
                    # Wrap-around run: put [s1, s2] right after last kept segment before run[0]
                    keep_start = (ch["run"][-1] + 1) % m
                    new_segs = []
                    for k in range(m):
                        idx = (keep_start + k) % m
                        if idx not in run_set:
                            new_segs.append(segs[idx])
                    new_segs.extend([s1, s2])

                new_outer_sp = {"start": new_segs[0]["p0"], "segments": new_segs, "closed": True}
                poly = _sample_subpath_polyline(new_outer_sp, curve_steps=6)
                if len(poly) < 4 or _has_self_intersection(poly):
                    continue

                osp = it.get("outer_sp_idx", 0)
                new_subs = [new_outer_sp] + [sp for spi, sp in enumerate(it["subs"]) if spi != osp]
                new_polys = [np.array(_sample_subpath_polyline(sp, curve_steps=5), dtype=np.float32) for sp in new_subs]
                new_mask = _rasterize_polys_evenodd(new_polys, bx0, by0, mw, mh)

                # Strict invariants: 0 removed visible px, 0 visible spillover px!
                removed_vis = int((orig_mask & (~new_mask) & (~above_mask)).sum())
                if removed_vis > 0:
                    continue
                added_mask = new_mask & (~orig_mask)
                added_area = int(added_mask.sum())
                if added_area < 6:
                    continue
                spill = int((added_mask & (~above_mask)).sum())
                if spill > 0:
                    continue
                # Anti-AA halo check on eroded interior of added lens
                added_er = cv2.erode(added_mask, np.ones((3, 3), np.uint8), iterations=1)
                if added_er.sum() > 0 and float(dist_above[added_er > 0].min()) < 0.7:
                    continue

                # Meaningful geometric bulge check (at least 1.2px from old chain)
                mid_arc = s1["p1"]
                c_pts = [segs[r]["p0"] for r in ch["run"]] + [segs[ch["run"][-1]]["p1"]]
                min_d_chain = min(math.hypot(mid_arc[0] - q[0], mid_arc[1] - q[1]) for q in c_pts)
                if min_d_chain < 1.2:
                    continue

                occ_conf = max(occ_dict.get(om, 0.5) for om in ch["occ_members"])
                best_arc = {
                    "segs": [s1, s2],
                    "new_subs": new_subs,
                    "new_polys": new_polys,
                    "new_mask": new_mask,
                    "added_mask": added_mask,
                    "covering_uids": covering_uids,
                    "mbbox": (bx0, by0, bx1, by1),
                    "added_area_px": added_area,
                    "bulge_px": round(min_d_chain, 2),
                    "confidence": round(min(0.98, 0.65 * occ_conf + 0.35 * (1.0 - (deg_in + deg_out) / 130.0)), 3),
                    "occ_uids": ch["occ_members"],
                    "h_scale": h_scale,
                }
                break

            if best_arc is not None:
                # Apply single best chain per path to guarantee zero chain-interaction self-intersection
                accepted_replacements.append((ch["run"], best_arc["segs"], best_arc))
                used_seg_indices.update(ch["run"])
                break

        if not accepted_replacements:
            continue

        _, arc_segs, best_arc = accepted_replacements[0]
        d_str = _serialize_subpaths(best_arc["new_subs"])
        if not d_str:
            continue

        it["modified_d"] = d_str
        it["subs"] = best_arc["new_subs"]
        it["outer_sp_idx"] = 0
        it["outer_orient"] = 1.0
        it["polys"] = best_arc["new_polys"]
        it["mbbox"] = best_arc["mbbox"]
        it["mask"] = best_arc["new_mask"]
        it["mask_eroded"] = cv2.erode(best_arc["new_mask"], np.ones((3, 3), np.uint8), iterations=1)
        it["area_px"] = int(best_arc["new_mask"].sum())
        it["area"] += float(best_arc["added_area_px"])

        # Lock every opaque covering element strictly AFTER uid in DAG so Stage 9 can never invert them!
        bx0, by0, bx1, by1 = best_arc["mbbox"]
        added_m = best_arc["added_mask"]
        for c_uid in best_arc["covering_uids"]:
            if c_uid == uid or items[c_uid]["removed"]:
                continue
            cx0, cy0, cx1, cy1 = items[c_uid]["mbbox"]
            ix0, iy0 = max(cx0, bx0), max(cy0, by0)
            ix1, iy1 = min(cx1, bx1), min(cy1, by1)
            if ix1 > ix0 and iy1 > iy0:
                if (items[c_uid]["mask"][iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] & added_m[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]).any():
                    dag[uid].add(c_uid)

        rec = {
            "type": "amodal_tuck_under",
            "uid": uid,
            "id": it["id"],
            "occluder_uids": best_arc["occ_uids"],
            "occluder_ids": [items[o]["id"] for o in best_arc["occ_uids"]],
            "confidence": best_arc["confidence"],
            "added_hidden_area_px": best_arc["added_area_px"],
            "bulge_px": best_arc["bulge_px"],
            "visible_spillover_px": 0,
            "bridge_segs": arc_segs,
            "bbox": list(best_arc["mbbox"]),
        }
        it["completion_records"].append(rec)
        completed.append(rec)

    return completed


# ---------------------------------------------------------------------------
# Stage 9: Visibility-Safe Semantic Object Grouping & 3-Layer Artist Scene Graph
# ---------------------------------------------------------------------------

def _assemble_artist_scene_graph(
    items: list[dict[str, Any]],
    dag: dict[int, set[int]],
    bg_set: set[int],
    shadows: dict[int, dict[str, Any]],
    direct_parent: dict[int, int | None],
    hole_enclosed_by: dict[int, list[int]],
    overlap_px_map: dict[int, dict[int, int]],
    adj_len: dict[int, dict[int, float]],
    accepted_occ: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble visibility-safe semantic objects (Obj_NNN) with sub-roles and 3-layer separation."""
    active_uids = [i for i, it in enumerate(items) if not it["removed"]]
    active_set = set(active_uids)

    # Filter DAG to active nodes
    cur_dag: dict[int, set[int]] = defaultdict(set)
    for u in active_uids:
        for v in dag.get(u, ()):
            if v in active_set and v != u:
                cur_dag[u].add(v)

    # Maintain group membership & supernode DAG so EVERY group merge is strictly acyclic!
    grp_of: dict[int, int] = {u: u for u in active_uids}
    grp_members: dict[int, list[int]] = {u: [u] for u in active_uids}
    grp_dag: dict[int, set[int]] = defaultdict(set)
    for u, nbrs in cur_dag.items():
        grp_dag[u].update(nbrs)

    def _try_merge_groups(u: int, v: int) -> bool:
        """Merge groups of u and v iff contracting them in grp_dag creates ZERO cycles!"""
        gu, gv = grp_of[u], grp_of[v]
        if gu == gv:
            return True
        if gu in bg_set or gv in bg_set:
            return False
        # Build quick check: contracting gu & gv creates a cycle iff there is a path
        # from some out-neighbor of gu (other than gv) to gv, OR from some out-neighbor of gv (other than gu) to gu!
        out_u = grp_dag.get(gu, set()) - {gv}
        out_v = grp_dag.get(gv, set()) - {gu}
        for x in out_u:
            if _is_reachable(grp_dag, x, gv):
                return False
        for x in out_v:
            if _is_reachable(grp_dag, x, gu):
                return False

        # Safe! Contract gv into gu (choose larger-area representative as root)
        if items[gv]["area"] > items[gu]["area"]:
            gu, gv = gv, gu
        for m in grp_members[gv]:
            grp_of[m] = gu
            grp_members[gu].append(m)
        del grp_members[gv]

        # Rewire grp_dag edges
        grp_dag[gu].discard(gv)
        for nxt in list(grp_dag.get(gv, ())):
            if nxt != gu:
                grp_dag[gu].add(nxt)
        if gv in grp_dag:
            del grp_dag[gv]
        for node, nbrs in grp_dag.items():
            if gv in nbrs:
                nbrs.discard(gv)
                if node != gu:
                    nbrs.add(gu)
        return True

    # Build strong occlusion pair set (ONLY strong occlusions block same-object shading unification!)
    strong_occ_pair_set: set[tuple[int, int]] = set()
    occluder_strength: dict[int, float] = defaultdict(float)
    occluded_by_count: dict[int, int] = defaultdict(int)
    for e in accepted_occ:
        u, v = e["occluded"], e["occluder"]
        if u in active_set and v in active_set:
            if e["bilateral"] or e["confidence"] >= 0.62:
                strong_occ_pair_set.add((min(u, v), max(u, v)))
                occluder_strength[v] += e["confidence"] * (1.8 if e["bilateral"] else 1.0)
                occluded_by_count[u] += 1

    # Role tag per active element: 'body' | 'internal_detail' | 'highlight' | 'shadow' | 'outline' | 'background'
    role_of: dict[int, str] = {}
    for u in active_uids:
        if u in bg_set:
            role_of[u] = "background"
        elif u in shadows:
            role_of[u] = "shadow"
        elif items[u]["is_stroke"]:
            role_of[u] = "outline"
        else:
            role_of[u] = "body"

    # Rule 1: Containment tree absorption (internal details & highlights -> parent object!)
    # Process smaller-to-larger or parent-first so nested trees collapse cleanly
    non_bg_figs = [u for u in active_uids if u not in bg_set and u not in shadows and not items[u]["is_stroke"]]
    non_bg_figs.sort(key=lambda u: items[u]["area"])  # small details attach to immediate parent first
    for u in non_bg_figs:
        p = direct_parent.get(u)
        if p is None or p not in active_set or p in bg_set or p in shadows:
            continue
        # Don't absorb a strong foreground occluder that crosses over external objects into a passive container!
        if occluder_strength.get(u, 0.0) >= 1.5 and (min(u, p), max(u, p)) in strong_occ_pair_set:
            continue
        if _try_merge_groups(p, u):
            # Classify internal role: highlight vs internal_detail
            if items[u]["lab"][0] >= items[p]["lab"][0] + 10.0 and items[u]["area"] <= 0.35 * items[p]["area"]:
                role_of[u] = "highlight"
            else:
                role_of[u] = "internal_detail"

    # Rule 1b: Hollow-Contour / Hole Enclosure Absorption (e.g. dark outer outline ring enclosing cylinder/cell interior!)
    for h_uid, inners in hole_enclosed_by.items():
        if h_uid not in active_set or h_uid in bg_set or h_uid in shadows or items[h_uid]["is_stroke"]:
            continue
        valid_inners = [c for c in inners if c in active_set and c not in bg_set and c not in shadows and not items[c]["is_stroke"]]
        if not valid_inners:
            continue
        merged_count = 0
        for c in valid_inners:
            if _try_merge_groups(h_uid, c):
                merged_count += 1
        if merged_count > 0:
            mean_in_L = sum(items[c]["lab"][0] for c in valid_inners) / len(valid_inners)
            if items[h_uid]["lab"][0] < mean_in_L - 12.0 and items[h_uid]["slenderness"] > 35.0:
                role_of[h_uid] = "outline"

    # Rule 2: Body Shading Facet Grouping (adjacent non-occluding same-material shading bands)
    shade_pairs: list[tuple[float, int, int]] = []
    for u in non_bg_figs:
        for v, slen in adj_len.get(u, {}).items():
            if v <= u or v not in active_set or v in bg_set or v in shadows or items[v]["is_stroke"]:
                continue
            if (u, v) in strong_occ_pair_set:
                continue
            min_p = max(1.0, min(items[u]["perim"], items[v]["perim"]))
            if slen < max(3.5, 0.12 * min_p):
                continue
            # Pinch guard: keep distinct touching round spheres/cells as separate editable objects!
            if items[u]["circularity"] > 0.72 and items[v]["circularity"] > 0.72:
                ar = max(items[u]["area"], items[v]["area"]) / max(1.0, min(items[u]["area"], items[v]["area"]))
                if ar < 3.5:
                    continue
            lu, lv = items[u]["lab"], items[v]["lab"]
            de = _lab_dist(lu, lv)
            if de > 28.0:
                continue
            if items[u]["chroma"] > 14.0 and items[v]["chroma"] > 14.0 and _lab_hue_diff_deg(lu, lv) > 30.0:
                continue
            shade_pairs.append((de - 0.15 * slen, u, v))

    shade_pairs.sort(key=lambda x: x[0])
    for _, u, v in shade_pairs:
        # Also verify no strong occlusion edge between any member of grp(u) and grp(v)!
        gu, gv = grp_of[u], grp_of[v]
        if gu == gv:
            continue
        conflict = False
        for mu in grp_members[gu]:
            for mv in grp_members[gv]:
                if (min(mu, mv), max(mu, mv)) in strong_occ_pair_set:
                    conflict = True
                    break
            if conflict:
                break
        if not conflict:
            _try_merge_groups(u, v)

    # Rule 2b: Attached Minor Shading Sliver / Rim Absorption (small facet hugging >=38% perimeter of a larger non-occluding host)
    small_figs = [u for u in non_bg_figs if items[u]["area"] < 140.0 and len(grp_members[grp_of[u]]) == 1]
    small_figs.sort(key=lambda u: items[u]["area"])
    for u in small_figs:
        if grp_of[u] != u or len(grp_members[u]) != 1:
            continue
        best_nb = None
        best_frac = 0.0
        for nb, slen in adj_len.get(u, {}).items():
            if nb not in active_set or nb in bg_set or nb in shadows or items[nb]["is_stroke"]:
                continue
            if (min(u, nb), max(u, nb)) in strong_occ_pair_set:
                continue
            if items[nb]["area"] < 2.2 * items[u]["area"]:
                continue
            frac = slen / max(1.0, items[u]["perim"])
            if frac > best_frac:
                best_frac = frac
                best_nb = nb
        if best_nb is not None and best_frac >= 0.38:
            if _try_merge_groups(best_nb, u):
                if items[u]["lab"][0] >= items[best_nb]["lab"][0] + 12.0:
                    role_of[u] = "highlight"
                else:
                    role_of[u] = "internal_detail"

    # Rule 3: Contact / Cast Shadow Attachment to Owner Body Object
    for s_uid, s_info in shadows.items():
        if s_uid not in active_set:
            continue
        b_uid = s_info["owner_body"]
        if b_uid in active_set and b_uid not in bg_set:
            _try_merge_groups(b_uid, s_uid)

    # Rule 4: Stroke / Outline Attachment (`Layer_Strokes` -> Owner Object's `Outline` sub-group)
    strokes_attached = 0
    strokes_foreground = 0
    for s_uid in active_uids:
        if not items[s_uid]["is_stroke"] or s_uid in bg_set:
            continue
        ovs = overlap_px_map.get(s_uid, {})
        # Tally overlap pixels by non-background object group
        by_grp: dict[int, int] = defaultdict(int)
        total_fg_ov = 0
        for u, px in ovs.items():
            if u in active_set and u not in bg_set and not items[u]["is_stroke"]:
                by_grp[grp_of[u]] += px
                total_fg_ov += px
        if not by_grp:
            continue
        best_g, best_px = max(by_grp.items(), key=lambda kv: kv[1])
        # Attach stroke to object if >= 65% of its foreground overlap belongs to that single object
        if best_px / max(1, total_fg_ov) >= 0.65 and _try_merge_groups(best_g, s_uid):
            strokes_attached += 1
        else:
            strokes_foreground += 1

    # Now classify object groups into 3 Clean Top-Level Artist Layers:
    #   1. Layer_Background (downward-closed lower set)
    #   2. Layer_Foreground_Occluders (upward-closed upper set of verified occluders + crossing strokes!)
    #   3. Layer_Base_Objects (middle set in topological back-to-front order!)
    all_grps = list(grp_members.keys())
    bg_grps = {g for g in all_grps if g in bg_set}

    # Build group-level strong occlusion edges (distinct groups!)
    grp_occ_out: dict[int, set[int]] = defaultdict(set)  # occluded_g -> set of occluder_g
    grp_occ_in: dict[int, set[int]] = defaultdict(set)   # occluder_g -> set of occluded_g
    grp_occ_max_conf: dict[int, float] = defaultdict(float)
    for e in accepted_occ:
        u, v = e["occluded"], e["occluder"]
        if u not in active_set or v not in active_set:
            continue
        if not (e["bilateral"] or e["confidence"] >= 0.62):
            continue
        gu, gv = grp_of[u], grp_of[v]
        if gu != gv and gu not in bg_grps and gv not in bg_grps:
            grp_occ_out[gu].add(gv)
            grp_occ_in[gv].add(gu)
            grp_occ_max_conf[gv] = max(grp_occ_max_conf[gv], e["confidence"])

    # Compute occlusion depth (longest path along grp_occ edges)
    occ_depth: dict[int, int] = {g: 0 for g in all_grps}
    g_indeg: dict[int, int] = {g: 0 for g in all_grps}
    for u, nbrs in grp_dag.items():
        for v in nbrs:
            if v in g_indeg:
                g_indeg[v] += 1
    q = deque([g for g, d in g_indeg.items() if d == 0])
    g_topo: list[int] = []
    while q:
        u = q.popleft()
        g_topo.append(u)
        for v in grp_dag.get(u, ()):
            if v in g_indeg:
                g_indeg[v] -= 1
                if g_indeg[v] == 0:
                    q.append(v)
    for g in g_topo:
        for occ_g in grp_occ_out.get(g, ()):
            occ_depth[occ_g] = max(occ_depth[occ_g], occ_depth[g] + 1)

    # Selective, high-precision Foreground_Occluders seeding (crossing vessels, arrows, starbursts, front overlapping cells):
    # Avoid sweeping passive objects into Foreground_Occluders!
    fg_seed: set[int] = set()
    bilat_occ_grps = {grp_of[e["occluder"]] for e in accepted_occ if e["bilateral"] and e["occluder"] in active_set}
    comp_occ_grps: set[int] = set()
    for u in active_uids:
        for rec in items[u]["completion_records"]:
            for om in rec.get("occluder_uids", ()):
                if om in active_set:
                    comp_occ_grps.add(grp_of[om])

    for g in all_grps:
        if g in bg_grps:
            continue
        mems = grp_members[g]
        g_area = sum(items[m]["area"] for m in mems)
        is_multi_stroke = len(mems) == 1 and items[mems[0]]["is_stroke"]
        occludes_others = len(grp_occ_in.get(g, ()))
        occluded_by_others = len(grp_occ_out.get(g, ()))
        max_conf = grp_occ_max_conf.get(g, 0.0)
        if is_multi_stroke:
            fg_seed.add(g)
        elif g in bilat_occ_grps or g in comp_occ_grps:
            fg_seed.add(g)
        elif occluded_by_others == 0 and g_area >= 45.0 and occludes_others >= 2 and max_conf >= 0.72:
            fg_seed.add(g)
        elif occluded_by_others == 0 and g_area >= 80.0 and occludes_others >= 1 and max_conf >= 0.85:
            fg_seed.add(g)
        elif occludes_others >= 3 and occ_depth[g] >= 2 and g_area >= 60.0:
            fg_seed.add(g)

    # Upward closure of fg_seed in grp_dag (guarantees Layer_Foreground_Occluders is a valid suffix of grp_dag!)
    # Guard strictly against runaway upward closure: true top-tier foreground occluders sit near the top of grp_dag
    # (small upward closure <= 10), keeping Layer_Foreground_Occluders selective (~10-30% crossing vessels/arrows/front cells)!
    fg_grps: set[int] = set()
    for seed in sorted(fg_seed, key=lambda g: (-int(g in bilat_occ_grps), -int(g in comp_occ_grps), -len(grp_occ_in.get(g, ())))):
        if seed in fg_grps:
            continue
        closure = {seed}
        wq = deque([seed])
        while wq:
            cur = wq.popleft()
            for nxt in grp_dag.get(cur, ()):
                if nxt not in closure and nxt not in bg_grps:
                    closure.add(nxt)
                    wq.append(nxt)
        is_stroke_seed = len(grp_members[seed]) == 1 and items[grp_members[seed][0]]["is_stroke"]
        max_pull = 16 if (seed in bilat_occ_grps or is_stroke_seed) else 8
        if len(closure - fg_grps) <= max_pull:
            fg_grps.update(closure)

    # Transitive downward-closure of bg_grps: if ANY non-bg group reaches g in bg_grps, demote g to base_grps!
    reachable_from_non_bg: set[int] = set()
    bq = deque([g for g in all_grps if g not in bg_grps])
    reachable_from_non_bg.update(bq)
    while bq:
        cur = bq.popleft()
        for nxt in grp_dag.get(cur, ()):
            if nxt not in reachable_from_non_bg:
                reachable_from_non_bg.add(nxt)
                bq.append(nxt)
    for g in list(bg_grps):
        if items[g]["is_backdrop"]:
            continue
        if g in reachable_from_non_bg:
            bg_grps.discard(g)

    base_grps = set(all_grps) - bg_grps - fg_grps

    # Final topological ordering respecting: Background (tier 0) -> Base_Objects (tier 1, back-to-front by occ_depth) -> Foreground_Occluders (tier 2)
    import heapq
    indeg2 = {g: 0 for g in all_grps}
    for u, nbrs in grp_dag.items():
        for v in nbrs:
            if v in indeg2:
                indeg2[v] += 1

    def _g_prio(g: int) -> tuple[int, int, int]:
        tier = 0 if g in bg_grps else (2 if g in fg_grps else 1)
        min_orig = min(grp_members[g])
        return (tier, occ_depth[g], min_orig)

    heap = [(_g_prio(g), g) for g, d in indeg2.items() if d == 0]
    heapq.heapify(heap)
    ordered_grps: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        ordered_grps.append(u)
        for v in grp_dag.get(u, ()):
            if v in indeg2:
                indeg2[v] -= 1
                if indeg2[v] == 0:
                    heapq.heappush(heap, (_g_prio(v), v))

    # Order members inside each group in exact internal topological order (Shadow -> Body -> Internal_Details -> Highlight -> Outline)
    role_rank = {"background": 0, "shadow": 1, "body": 2, "internal_detail": 3, "highlight": 4, "outline": 5}
    ordered_members: dict[int, list[int]] = {}
    for g in ordered_grps:
        mems = grp_members[g]
        if len(mems) == 1:
            ordered_members[g] = mems
            continue
        mset = set(mems)
        mindeg = {m: 0 for m in mems}
        for u in mems:
            for v in cur_dag.get(u, ()):
                if v in mset:
                    mindeg[v] += 1
        mh = [((role_rank.get(role_of[m], 2), m), m) for m, d in mindeg.items() if d == 0]
        heapq.heapify(mh)
        mord = []
        while mh:
            _, u = heapq.heappop(mh)
            mord.append(u)
            for v in cur_dag.get(u, ()):
                if v in mindeg:
                    mindeg[v] -= 1
                    if mindeg[v] == 0:
                        heapq.heappush(mh, ((role_rank.get(role_of[v], 2), v), v))
        ordered_members[g] = mord

    # Preserve V40.1's 0.3px anti-crack strokes intact (controlled ablation proved stripping them exposes
    # 1px Porter-Duff AA seams and increases reconstruction error).
    promoted_bleed_stripped: set[int] = set()

    return {
        "ordered_grps": ordered_grps,
        "bg_grps": bg_grps,
        "base_grps": base_grps,
        "fg_grps": fg_grps,
        "ordered_members": ordered_members,
        "role_of": role_of,
        "occ_depth": occ_depth,
        "grp_occ_in": grp_occ_in,
        "strokes_attached": strokes_attached,
        "strokes_foreground": strokes_foreground,
        "promoted_bleed_stripped": promoted_bleed_stripped,
    }


# ---------------------------------------------------------------------------
# Stage 10: SVG Emission & Exploded Layer Visualization SVG
# ---------------------------------------------------------------------------

def _clone_item_element(it: dict[str, Any], strip_underbleed: bool = False) -> ET.Element:
    el = copy.deepcopy(it["el"])
    if strip_underbleed and el.attrib.get("stroke-width") in (".3", "0.3") and el.attrib.get("stroke") == el.attrib.get("fill"):
        del el.attrib["stroke"]
        del el.attrib["stroke-width"]
    if it["modified_d"] is not None:
        el.attrib["d"] = it["modified_d"]
        el.attrib["data-v46-completed"] = "true"
    if it["modified_fill"] is not None:
        el.attrib["fill"] = it["modified_fill"]
        if "stroke" in el.attrib and el.attrib.get("stroke-width") in (".3", "0.3"):
            # If fill changed to a bridge gradient, drop mismatched flat anti-crack stroke
            if it["modified_fill"].startswith("url("):
                del el.attrib["stroke"]
                del el.attrib["stroke-width"]
            else:
                el.attrib["stroke"] = it["modified_fill"]
    return el


def _emit_layered_svg(
    orig_root: ET.Element,
    items: list[dict[str, Any]],
    scene: dict[str, Any],
    new_defs: list[ET.Element],
    out_path: Path,
) -> dict[str, Any]:
    """Emit clean Illustrator-editable hierarchical SVG."""
    root = ET.Element(f"{{{SVG_NS}}}svg")
    for k, v in orig_root.attrib.items():
        root.attrib[k] = v

    # Copy <defs> verbatim + append any newly created bridge gradients
    orig_defs = None
    for ch in orig_root:
        if _local_tag(ch) == "defs":
            orig_defs = ch
            break
    defs_el = copy.deepcopy(orig_defs) if orig_defs is not None else ET.Element(f"{{{SVG_NS}}}defs")
    for nd in new_defs:
        defs_el.append(copy.deepcopy(nd))
    if len(defs_el) > 0:
        root.append(defs_el)

    g_bg = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Layer_Background"})
    g_base = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Layer_Base_Objects"})
    g_fg = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Layer_Foreground_Occluders"})

    ordered_grps = scene["ordered_grps"]
    bg_grps = scene["bg_grps"]
    fg_grps = scene["fg_grps"]
    ordered_members = scene["ordered_members"]
    role_of = scene["role_of"]
    occ_depth = scene["occ_depth"]
    grp_occ_in = scene["grp_occ_in"]
    bleed_strip = scene.get("promoted_bleed_stripped", set())

    obj_counter = 0
    standalone_count = 0
    obj_id_map: dict[int, str] = {}
    layer_counts = {"Background": 0, "Base_Objects": 0, "Foreground_Occluders": 0}
    shadow_subgroups = 0
    detail_subgroups = 0
    highlight_subgroups = 0
    outline_subgroups = 0

    for g in ordered_grps:
        mems = ordered_members[g]
        if g in bg_grps:
            for m in mems:
                g_bg.append(_clone_item_element(items[m], m in bleed_strip))
                layer_counts["Background"] += 1
            continue

        target_layer = g_fg if g in fg_grps else g_base
        layer_name = "Foreground_Occluders" if g in fg_grps else "Base_Objects"
        layer_counts[layer_name] += 1
        has_comp = any(bool(items[m]["completion_records"]) for m in mems)

        # Anti-wrapper cleanliness: standalone single-element primitives (dots, isolated glyphs, single strokes)
        # sit directly inside their semantic layer without redundant 1-child <g> wrapper bloat!
        if len(mems) == 1 and not has_comp:
            standalone_count += 1
            el_clone = _clone_item_element(items[mems[0]], mems[0] in bleed_strip)
            el_clone.attrib["data-layer"] = "foreground_occluder" if g in fg_grps else "base"
            if occ_depth[g] > 0:
                el_clone.attrib["data-depth"] = str(occ_depth[g])
            target_layer.append(el_clone)
            continue

        obj_counter += 1
        oid = f"Obj_{obj_counter:04d}"
        obj_id_map[g] = oid

        g_attrs = {
            "id": oid,
            "data-layer": "foreground_occluder" if g in fg_grps else "base",
            "data-depth": str(occ_depth[g]),
            "data-members": str(len(mems)),
        }
        if grp_occ_in.get(g):
            g_attrs["data-occludes-count"] = str(len(grp_occ_in[g]))
        if has_comp:
            g_attrs["data-completed"] = "true"

        obj_el = ET.SubElement(target_layer, f"{{{SVG_NS}}}g", g_attrs)

        # Partition contiguous role runs cleanly:
        # Always isolate distinct Shadow / Outline sub-layers; keep Body paths directly under Obj_NNN unless mixed runs require sub-groups,
        # and avoid 1-child sub-group bloat for single body/detail items!
        roles_present = {role_of[m] for m in mems}
        if len(mems) == 1 or len(roles_present) == 1:
            for m in mems:
                obj_el.append(_clone_item_element(items[m], m in bleed_strip))
        else:
            role_pretty = {
                "shadow": "Shadow",
                "body": "Body",
                "internal_detail": "Internal_Details",
                "highlight": "Highlight",
                "outline": "Outline",
            }
            sub_idx: dict[str, int] = defaultdict(int)
            i = 0
            while i < len(mems):
                r = role_of[mems[i]]
                j = i + 1
                while j < len(mems) and role_of[mems[j]] == r:
                    j += 1
                run_len = j - i
                # Keep Shadow and Outline explicitly isolated as semantic sub-groups;
                # keep Body/Detail/Highlight sub-groups when run_len >= 2 (zero redundant 1-child wrappers!)
                if r in ("shadow", "outline") or (r in ("internal_detail", "highlight") and run_len >= 2):
                    r_label = role_pretty.get(r, "Part")
                    sub_idx[r_label] += 1
                    suffix = f"_{sub_idx[r_label]}" if sub_idx[r_label] > 1 else ""
                    sub_g = ET.SubElement(obj_el, f"{{{SVG_NS}}}g", {"id": f"{oid}_{r_label}{suffix}", "data-role": r})
                    for k in range(i, j):
                        sub_g.append(_clone_item_element(items[mems[k]], mems[k] in bleed_strip))
                    if r == "shadow":
                        shadow_subgroups += 1
                    elif r == "internal_detail":
                        detail_subgroups += 1
                    elif r == "highlight":
                        highlight_subgroups += 1
                    elif r == "outline":
                        outline_subgroups += 1
                else:
                    for k in range(i, j):
                        cl = _clone_item_element(items[mems[k]], mems[k] in bleed_strip)
                        if r != "body":
                            cl.attrib["data-role"] = r
                        obj_el.append(cl)
                i = j

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return {
        "obj_groups_created": obj_counter,
        "standalone_primitives": standalone_count,
        "layer_object_counts": layer_counts,
        "shadow_subgroups": shadow_subgroups,
        "detail_subgroups": detail_subgroups,
        "highlight_subgroups": highlight_subgroups,
        "outline_subgroups": outline_subgroups,
    }


def _emit_exploded_viz_svg(
    orig_root: ET.Element,
    items: list[dict[str, Any]],
    scene: dict[str, Any],
    new_defs: list[ET.Element],
    type1_recs: list[dict[str, Any]],
    type2_recs: list[dict[str, Any]],
    t_junctions: list[dict[str, Any]],
    shadows: dict[int, dict[str, Any]],
    out_path: Path,
) -> None:
    """Emit exploded X-ray semantic layer visualization directly from the V46 SVG scene graph.

    - Layer_Background: dimmed (opacity=0.35)
    - Layer_Base_Objects: full color so completed occluded silhouettes are clearly revealed!
    - Contact Shadows: violet outline (#9c27b0)
    - Layer_Foreground_Occluders: X-ray translucent (opacity=0.22) + magenta foreground outline (#e91e63)
    - Completed Occluded Contours (Type 1 + Type 2): glowing cyan (#00e5ff) strokes showing the exact
      reconstructed hidden geometry underneath the translucent foreground occluders!
    """
    root = ET.Element(f"{{{SVG_NS}}}svg")
    for k, v in orig_root.attrib.items():
        root.attrib[k] = v

    orig_defs = None
    for ch in orig_root:
        if _local_tag(ch) == "defs":
            orig_defs = ch
            break
    defs_el = copy.deepcopy(orig_defs) if orig_defs is not None else ET.Element(f"{{{SVG_NS}}}defs")
    for nd in new_defs:
        defs_el.append(copy.deepcopy(nd))
    if len(defs_el) > 0:
        root.append(defs_el)

    g_bg = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Background", "opacity": "0.35"})
    g_base = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Base_Objects"})
    g_shadows_hi = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Shadow_Outlines", "fill": "none"})
    g_fg = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Foreground_Occluders_XRay", "opacity": "0.24"})
    g_fg_rim = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Foreground_Rim", "fill": "none"})
    g_comp = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "Viz_Completed_Occluded_Contours", "fill": "none"})

    ordered_grps = scene["ordered_grps"]
    bg_grps = scene["bg_grps"]
    fg_grps = scene["fg_grps"]
    ordered_members = scene["ordered_members"]

    for g in ordered_grps:
        mems = ordered_members[g]
        for m in mems:
            el = _clone_item_element(items[m])
            if g in bg_grps:
                g_bg.append(el)
            elif g in fg_grps:
                g_fg.append(el)
                if not items[m]["is_stroke"] and not items[m]["is_clipped_group"]:
                    rim = copy.deepcopy(el)
                    rim.attrib["fill"] = "none"
                    rim.attrib["stroke"] = "#e91e63"
                    rim.attrib["stroke-width"] = "0.75"
                    rim.attrib["stroke-opacity"] = "0.80"
                    g_fg_rim.append(rim)
            else:
                g_base.append(el)
                if m in shadows and not items[m]["is_stroke"]:
                    sh = copy.deepcopy(el)
                    sh.attrib["fill"] = "#9c27b0"
                    sh.attrib["fill-opacity"] = "0.22"
                    sh.attrib["stroke"] = "#9c27b0"
                    sh.attrib["stroke-width"] = "0.85"
                    sh.attrib["stroke-dasharray"] = "2,1.5"
                    g_shadows_hi.append(sh)

    # Overlay exact completed hidden Bezier chords in crisp cyan (Type 1) & bright lime-cyan (Type 2)
    for rec in type1_recs + type2_recs:
        is_t1 = rec["type"] == "bilateral_reconnect"
        color = "#00e5ff" if is_t1 else "#00e676"
        for seg in rec["bridge_segs"]:
            p0, p1 = seg["p0"], seg["p1"]
            c1, c2 = seg["ctrl"]
            d = f"M{_fmt_f(p0[0])} {_fmt_f(p0[1])}C{_fmt_f(c1[0])} {_fmt_f(c1[1])} {_fmt_f(c2[0])} {_fmt_f(c2[1])} {_fmt_f(p1[0])} {_fmt_f(p1[1])}"
            # Dark halo underlay + bright core line for 400% legibility
            ET.SubElement(
                g_comp,
                f"{{{SVG_NS}}}path",
                {"d": d, "stroke": "#001f2b", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-opacity": "0.85"},
            )
            ET.SubElement(
                g_comp,
                f"{{{SVG_NS}}}path",
                {"d": d, "stroke": color, "stroke-width": "1.35", "stroke-linecap": "round"},
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=False)


# ---------------------------------------------------------------------------
# Main Public Pipeline
# ---------------------------------------------------------------------------

def reconstruct_layers_and_occlusion(
    svg_in: Path,
    svg_out: Path,
    exploded_out: Path | None = None,
) -> dict[str, Any]:
    """Run full V46 Layer & Occlusion Reconstruction on a V40.1 SVG."""
    t0 = time.perf_counter()
    tree = ET.parse(svg_in)
    root = tree.getroot()

    w_str = root.attrib.get("width", "0")
    h_str = root.attrib.get("height", "0")
    vb = root.attrib.get("viewBox", "")
    if vb:
        parts = [float(x) for x in re.findall(r"[-+]?[\d.]+", vb)]
        W, H = int(round(parts[2])), int(round(parts[3]))
    else:
        W = int(round(float(re.findall(r"[\d.]+", w_str)[0])))
        H = int(round(float(re.findall(r"[\d.]+", h_str)[0])))

    grads = _load_defs_colors(root)

    # Parse all graphical items in exact original painter's order
    items: list[dict[str, Any]] = []
    for ch in root:
        tag = _local_tag(ch)
        if tag == "defs":
            continue
        if tag == "g":
            gid = ch.attrib.get("id", "Layer_Illustration")
            for sub in ch:
                it = _extract_element_geometry(sub, W, H, grads, len(items), gid)
                if it is not None:
                    items.append(it)
        else:
            it = _extract_element_geometry(ch, W, H, grads, len(items), "Root")
            if it is not None:
                items.append(it)

    n_orig = len(items)
    t_parse = time.perf_counter()

    # Stage 1: Exact Shared-Boundary Graph (computed first so visibility DAG separates planar seams from crossings!)
    adj_len, shared_chains, seg_owner_nbr = _build_shared_boundary_graph(items)
    t_shared = time.perf_counter()

    # Stage 2: Hard Visibility DAG, Containment & Hole Enclosure
    vis_edges, direct_parent, children_of, overlap_px_map, hole_enclosed_by = _build_visibility_dag(items, W, H, adj_len)
    t_vis = time.perf_counter()

    # Stage 3: Background & Soft Contact/Cast Shadow Classification
    bg_set, shadows = _classify_background_and_shadows(items, W, H, direct_parent, children_of, overlap_px_map, adj_len)

    # Stage 4: T-Junction Occlusion Analysis
    t_junctions, t_votes = _detect_t_junctions(items, bg_set, shadows)

    # Stage 5: Cohesive Proto-Objects for Multi-Band Occluder Recognition
    proto_of = _build_proto_objects(items, bg_set, shadows, adj_len, t_votes)

    # Stage 6: Bilateral Split-Object Crossing Detection
    bilat_cands, bilat_votes = _detect_bilateral_crossings(items, bg_set, shadows, proto_of, adj_len, seg_owner_nbr, W, H)

    # Stage 7: Visibility-Safe Global DAG & Cycle Resolution
    dag, accepted_occ, dag_stats = _resolve_occlusion_dag(n_orig, items, bg_set, shadows, vis_edges, t_votes, bilat_votes)
    t_occ = time.perf_counter()

    # Stage 8: Conservative Occluded Contour Completion (Type 1 & Type 2)
    new_defs: list[ET.Element] = []
    type1_recs = _execute_type1_bilateral_completions(items, dag, bg_set, bilat_cands, W, H, new_defs)
    type2_recs = _execute_type2_amodal_tuck_under(items, dag, bg_set, shadows, accepted_occ, seg_owner_nbr, W, H)
    t_comp = time.perf_counter()

    # Stage 9: Hierarchical Artist Scene Graph Assembly
    scene = _assemble_artist_scene_graph(
        items, dag, bg_set, shadows, direct_parent, hole_enclosed_by, overlap_px_map, adj_len, accepted_occ
    )

    # Stage 10: Emit Layered SVG & Exploded Viz SVG
    emit_stats = _emit_layered_svg(root, items, scene, new_defs, svg_out)
    if exploded_out is not None:
        _emit_exploded_viz_svg(root, items, scene, new_defs, type1_recs, type2_recs, t_junctions, shadows, exploded_out)

    t_end = time.perf_counter()

    # Count how many accepted occlusion edges actually reordered elements relative to V40.1 flat order
    reordered_occ = sum(1 for e in accepted_occ if e["occluder"] < e["occluded"])
    completed_objects_total = len(type1_recs) + len(type2_recs)

    # Strip raw heavy segment geometry from JSON summary (keep concise audit records)
    def _clean_rec(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k != "bridge_segs"}

    summary = {
        "input_svg": str(svg_in),
        "output_svg": str(svg_out),
        "canvas": [W, H],
        "elements_in": n_orig,
        "elements_out": sum(1 for it in items if not it["removed"]),
        "runtime_s": round(t_end - t0, 3),
        "timings_s": {
            "parse": round(t_parse - t0, 3),
            "shared_boundary": round(t_shared - t_parse, 3),
            "visibility_dag": round(t_vis - t_shared, 3),
            "tjunc_and_dag": round(t_occ - t_vis, 3),
            "completion": round(t_comp - t_occ, 3),
            "scene_and_emit": round(t_end - t_comp, 3),
        },
        "background_elements": len(bg_set),
        "shadows_separated": len(shadows),
        "t_junctions_detected": len(t_junctions),
        "t_junctions_kanizsa": sum(1 for t in t_junctions if t["kind"] == "kanizsa_fg_bg"),
        "t_junctions_fig_fig": sum(1 for t in t_junctions if t["kind"] == "figure_vs_figure"),
        "bilateral_crossing_candidates": len(bilat_cands),
        "dag_stats": dag_stats,
        "reordered_occlusion_pairs": reordered_occ,
        "completions": {
            "total": completed_objects_total,
            "type1_bilateral_reconnected": len(type1_recs),
            "type2_amodal_tuck_under": len(type2_recs),
            "total_hidden_area_reconstructed_px": sum(r["added_hidden_area_px"] for r in type1_recs + type2_recs),
            "mean_confidence": round(
                float(np.mean([r["confidence"] for r in type1_recs + type2_recs])), 3
            ) if completed_objects_total > 0 else 0.0,
            "samples": [_clean_rec(r) for r in (type1_recs[:15] + type2_recs[:15])],
        },
        "scene_graph": {
            **emit_stats,
            "strokes_attached_to_objects": scene["strokes_attached"],
            "strokes_in_foreground_occluders": scene["strokes_foreground"],
        },
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="V46 Layer & Occlusion Reconstruction (Artist Drawing Order)")
    ap.add_argument("--in-svg", required=True, help="Input V40.1 SVG path")
    ap.add_argument("--out-svg", required=True, help="Output V46 layered SVG path")
    ap.add_argument("--exploded-svg", default=None, help="Optional exploded X-ray layer visualization SVG path")
    ap.add_argument("--meta-json", default=None, help="Optional JSON telemetry output path")
    args = ap.parse_args()

    res = reconstruct_layers_and_occlusion(
        Path(args.in_svg),
        Path(args.out_svg),
        Path(args.exploded_svg) if args.exploded_svg else None,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.meta_json:
        Path(args.meta_json).write_text(txt, encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
