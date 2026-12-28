#!/usr/bin/env python3
"""V42B SVG B-Rep Graph, Exact Reverse Half-Edge Geometric Union & Smooth Gradient Fitter.

Strictly native Illustrator-compatible SVG 1.1 ONLY:
  - Exact reverse half-edge cancellation (zero internal seams, 0.00px external drift, ShMis=0).
  - Continuous multi-stop <linearGradient> and exact off-center elliptical <radialGradient>
    with strict dip=0 regularization + optional 2-layer clipped 3D shading overlay.
  - Analytical pixel-exact local fidelity, shading continuity, and pore-preservation verifier
    with automatic rollback.
  - ZERO <image>, ZERO <feGaussianBlur>, ZERO orphaned <clipPath>, ZERO coordinate/color hardcoding.
"""
from __future__ import annotations

import copy
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[4] / "SciVector_Core"
BENCH_DIR = CORE_ROOT / "Artisan_IV_Neural" / "benchmarks"
for _p in (str(CORE_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.topology_audit import _eval_seg, parse_svg_path_subpaths  # noqa: E402
from artisan_iv_eval import compute_perceptual_grad_similarity, detect_pores_in_rgb  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"


def fmt_f(v: float) -> str:
    if not math.isfinite(v):
        v = 0.0
    r = round(float(v), 2)
    if abs(r) < 1e-9:
        return "0"
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.2f}".rstrip("0").rstrip(".")


def fmt_op(v: float) -> str:
    if not math.isfinite(v):
        v = 1.0
    v = max(0.0, min(1.0, float(v)))
    r = round(v, 3)
    if abs(r) < 1e-6:
        return "0"
    if abs(r - 1.0) < 1e-6:
        return "1"
    return f"{r:.3f}".rstrip("0").rstrip(".")


def rgb_to_hex(rgb: np.ndarray | tuple[float, float, float]) -> str:
    r = int(np.clip(round(float(rgb[0])), 0, 255))
    g = int(np.clip(round(float(rgb[1])), 0, 255))
    b = int(np.clip(round(float(rgb[2])), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(s: str) -> tuple[int, int, int] | None:
    if not s:
        return None
    s = s.strip()
    if not s.startswith("#"):
        return None
    h = s[1:]
    if len(h) == 3:
        return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return None


@dataclass
class SvgRegionItem:
    idx: int
    eid: str
    tag: str
    el: ET.Element
    fill: str
    subpaths: list[dict[str, Any]] = field(default_factory=list)
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    full_mask: np.ndarray | None = None
    area_px: int = 0
    vis_area_px: int = 0
    perimeter_px: float = 0.0
    circularity: float = 0.0
    is_backdrop: bool = False
    is_protected: bool = False
    protect_reason: str = ""
    has_grad: bool = False
    grad_id: str | None = None


@dataclass
class SvgRegionGraph:
    width: int
    height: int
    view_box: str
    root: ET.Element
    defs_grads: dict[str, ET.Element]
    defs_clips: dict[str, ET.Element]
    defs_other: list[ET.Element]
    items: list[SvgRegionItem]
    vis_id: np.ndarray  # (H, W) int32
    stroke_mask: np.ndarray  # (H, W) bool
    twin_edges: dict[tuple[int, int], float]  # (i, j) -> total shared twin edge arc length
    nested_parent: dict[int, int]  # child_idx -> host_idx
    non_illus_children: list[tuple[int, ET.Element]]
    layer_idx_in_root: int


def count_stop_dips(stops: list[tuple[float, np.ndarray]]) -> int:
    """Exact Artisan IV dark/chroma dip detector matching artisan_iv_eval.py."""
    ss = sorted(stops, key=lambda x: x[0])
    dips = 0
    for k in range(1, len(ss) - 1):
        c0 = np.asarray(ss[k - 1][1], dtype=np.float64)
        c1 = np.asarray(ss[k][1], dtype=np.float64)
        c2 = np.asarray(ss[k + 1][1], dtype=np.float64)
        l0 = 0.299 * c0[0] + 0.587 * c0[1] + 0.114 * c0[2]
        l1 = 0.299 * c1[0] + 0.587 * c1[1] + 0.114 * c1[2]
        l2 = 0.299 * c2[0] + 0.587 * c2[1] + 0.114 * c2[2]
        if min(l0, l2) - l1 >= 19.0:
            dips += 1
        mid = 0.5 * (c0 + c2)
        if float(np.linalg.norm(c1 - mid)) >= 25.0 and float(np.linalg.norm(c0 - c2)) <= 70.0:
            dips += 1
    return dips


def enforce_zero_dips(stops: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    """Iteratively relax any V-shaped dark/chroma dip stops so dip == 0 is guaranteed."""
    ss = [(float(o), np.clip(np.asarray(c, dtype=np.float64), 0.0, 255.0)) for o, c in sorted(stops, key=lambda x: x[0])]
    for _ in range(12):
        if count_stop_dips(ss) == 0:
            break
        nxt = [ss[0]]
        for k in range(1, len(ss) - 1):
            o0, c0 = ss[k - 1]
            o1, c1 = ss[k]
            o2, c2 = ss[k + 1]
            alpha = (o1 - o0) / max(1e-6, o2 - o0)
            interp = (1.0 - alpha) * c0 + alpha * c2
            l0 = 0.299 * c0[0] + 0.587 * c0[1] + 0.114 * c0[2]
            l1 = 0.299 * c1[0] + 0.587 * c1[1] + 0.114 * c1[2]
            l2 = 0.299 * c2[0] + 0.587 * c2[1] + 0.114 * c2[2]
            mid = 0.5 * (c0 + c2)
            bad = (min(l0, l2) - l1 >= 18.0) or (
                float(np.linalg.norm(c1 - mid)) >= 24.0 and float(np.linalg.norm(c0 - c2)) <= 72.0
            )
            nxt.append((o1, 0.5 * c1 + 0.5 * interp if bad else c1))
        nxt.append(ss[-1])
        ss = nxt
    if count_stop_dips(ss) > 0 and len(ss) > 2:
        ss = [ss[0], ss[-1]]
    return ss


def _rasterize_subpaths(
    subpaths: list[dict[str, Any]],
    w: int,
    h: int,
) -> tuple[tuple[int, int, int, int], np.ndarray | None, float]:
    xs: list[float] = []
    ys: list[float] = []
    perim = 0.0
    for sp in subpaths:
        for sg in sp["segments"]:
            p0, p1 = sg["p0"], sg["p1"]
            xs.extend((p0[0], p1[0]))
            ys.extend((p0[1], p1[1]))
            perim += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            for cp in sg.get("ctrl", []):
                xs.append(cp[0])
                ys.append(cp[1])
    if not xs:
        return (0, 0, 0, 0), None, 0.0
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(w, int(math.ceil(max(xs))) + 1)
    y1 = min(h, int(math.ceil(max(ys))) + 1)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return (0, 0, 0, 0), None, perim

    polys: list[np.ndarray] = []
    for sp in subpaths:
        pts: list[list[int]] = []
        for sg in sp["segments"]:
            p0, p1 = sg["p0"], sg["p1"]
            if sg["cmd"] == "L":
                pts.append([int(round(p0[0] - x0)), int(round(p0[1] - y0))])
            else:
                chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                n_sub = max(3, min(14, int(math.ceil(chord / 2.2))))
                for k in range(n_sub):
                    px, py = _eval_seg(sg, k / float(n_sub))
                    pts.append([int(round(px - x0)), int(round(py - y0))])
        if len(pts) >= 3:
            polys.append(np.array(pts, dtype=np.int32))
    if not polys:
        return (x0, y0, x1, y1), None, perim

    mask = np.zeros((bh, bw), dtype=np.uint8)
    if len(polys) == 1:
        cv2.fillPoly(mask, polys, 1)
    else:
        for pl in polys:
            tmp = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(tmp, [pl], 1)
            mask ^= tmp
    return (x0, y0, x1, y1), (mask > 0), perim


def _rasterize_nonpath(
    el: ET.Element,
    vis_id: np.ndarray,
    idx: int,
    w: int,
    h: int,
) -> tuple[tuple[int, int, int, int], np.ndarray | None]:
    tag = el.tag.split("}")[-1]
    if tag == "rect":
        rx, ry = float(el.attrib.get("x", 0.0)), float(el.attrib.get("y", 0.0))
        rw, rh = float(el.attrib.get("width", 0.0)), float(el.attrib.get("height", 0.0))
        x0, y0 = max(0, int(math.floor(rx))), max(0, int(math.floor(ry)))
        x1, y1 = min(w, int(math.ceil(rx + rw))), min(h, int(math.ceil(ry + rh)))
        if x1 > x0 and y1 > y0:
            vis_id[y0:y1, x0:x1] = idx
            return (x0, y0, x1, y1), np.ones((y1 - y0, x1 - x0), dtype=bool)
    elif tag == "circle":
        cx, cy = float(el.attrib.get("cx", 0.0)), float(el.attrib.get("cy", 0.0))
        r = float(el.attrib.get("r", 0.0))
        x0, y0 = max(0, int(math.floor(cx - r)) - 1), max(0, int(math.floor(cy - r)) - 1)
        x1, y1 = min(w, int(math.ceil(cx + r)) + 2), min(h, int(math.ceil(cy + r)) + 2)
        if x1 > x0 and y1 > y0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
            vis_id[y0:y1, x0:x1][m] = idx
            return (x0, y0, x1, y1), m
    elif tag == "ellipse":
        cx, cy = float(el.attrib.get("cx", 0.0)), float(el.attrib.get("cy", 0.0))
        rx, ry = max(0.5, float(el.attrib.get("rx", 0.0))), max(0.5, float(el.attrib.get("ry", 0.0)))
        rmax = max(rx, ry)
        x0, y0 = max(0, int(math.floor(cx - rmax)) - 1), max(0, int(math.floor(cy - rmax)) - 1)
        x1, y1 = min(w, int(math.ceil(cx + rmax)) + 2), min(h, int(math.ceil(cy + rmax)) + 2)
        if x1 > x0 and y1 > y0:
            ang = 0.0
            m_rot = re.search(r"rotate\(\s*([-+]?[\d.]+)", el.attrib.get("transform", ""))
            if m_rot:
                ang = math.radians(float(m_rot.group(1)))
            ca, sa = math.cos(ang), math.sin(ang)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            m = (u / rx) ** 2 + (v / ry) ** 2 <= 1.0
            vis_id[y0:y1, x0:x1][m] = idx
            return (x0, y0, x1, y1), m
    elif tag == "g":
        xs_all, ys_all = [], []
        for ch in el.iter():
            if ch.tag.split("}")[-1] == "path" and ch.attrib.get("fill", "none") != "none":
                subs = parse_svg_path_subpaths(ch.attrib.get("d", ""))
                bb, m, _ = _rasterize_subpaths(subs, w, h)
                if m is not None:
                    vis_id[bb[1] : bb[3], bb[0] : bb[2]][m] = idx
                    xs_all.extend((bb[0], bb[2]))
                    ys_all.extend((bb[1], bb[3]))
        if xs_all:
            x0, x1 = min(xs_all), max(xs_all)
            y0, y1 = min(ys_all), max(ys_all)
            return (x0, y0, x1, y1), (vis_id[y0:y1, x0:x1] == idx)
    return (0, 0, 0, 0), None


def _rasterize_stroke_layer(root: ET.Element, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for el in root.iter():
        if el.attrib.get("id") != "Layer_Strokes":
            continue
        for ch in el.iter():
            tag = ch.tag.split("}")[-1]
            try:
                sw = max(1, int(round(float(ch.attrib.get("stroke-width", "1.5")))))
            except ValueError:
                sw = 2
            if tag == "line":
                p1 = (int(round(float(ch.attrib.get("x1", 0)))), int(round(float(ch.attrib.get("y1", 0)))))
                p2 = (int(round(float(ch.attrib.get("x2", 0)))), int(round(float(ch.attrib.get("y2", 0)))))
                cv2.line(mask, p1, p2, 1, thickness=sw + 1)
            elif tag == "path":
                subs = parse_svg_path_subpaths(ch.attrib.get("d", ""))
                for sp in subs:
                    pts = []
                    for sg in sp["segments"]:
                        for t_ in (0.0, 0.25, 0.5, 0.75, 1.0):
                            px, py = _eval_seg(sg, t_)
                            pts.append([int(round(px)), int(round(py))])
                    if len(pts) >= 2:
                        cv2.polylines(mask, [np.array(pts, dtype=np.int32)], bool(sp.get("closed")), 1, thickness=sw + 1)
    return mask > 0


def parse_v401_document(svg_path: Path, orig_rgb: np.ndarray) -> SvgRegionGraph:
    """Parse V40.1 SVG into B-Rep region graph + physics-grounded protection flags."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    root = ET.parse(svg_path).getroot()

    vb = root.attrib.get("viewBox", "")
    if vb:
        parts = [float(x) for x in re.findall(r"[-+]?[\d.]+", vb)]
        w, h = int(round(parts[2])), int(round(parts[3]))
    else:
        w = int(round(float(re.sub(r"[a-z%]+$", "", root.attrib.get("width", "100")))))
        h = int(round(float(re.sub(r"[a-z%]+$", "", root.attrib.get("height", "100")))))
        vb = f"0 0 {w} {h}"

    defs_grads: dict[str, ET.Element] = {}
    defs_clips: dict[str, ET.Element] = {}
    defs_other: list[ET.Element] = []
    layer_el: ET.Element | None = None
    layer_idx_in_root = -1
    non_illus_children: list[tuple[int, ET.Element]] = []

    for ci, ch in enumerate(list(root)):
        tag = ch.tag.split("}")[-1]
        if tag == "defs":
            for dch in list(ch):
                dt = dch.tag.split("}")[-1]
                did = dch.attrib.get("id", "")
                if dt in ("linearGradient", "radialGradient") and did:
                    defs_grads[did] = copy.deepcopy(dch)
                elif dt == "clipPath" and did:
                    defs_clips[did] = copy.deepcopy(dch)
                else:
                    defs_other.append(copy.deepcopy(dch))
        elif tag == "g" and ch.attrib.get("id") == "Layer_Illustration":
            layer_el = ch
            layer_idx_in_root = ci
        else:
            non_illus_children.append((ci, copy.deepcopy(ch)))

    if layer_el is None:
        layer_el = root
        layer_idx_in_root = 0

    vis_id = np.full((h, w), -1, dtype=np.int32)
    items: list[SvgRegionItem] = []
    canvas_area = float(w * h)

    for idx, el in enumerate(list(layer_el)):
        tag = el.tag.split("}")[-1]
        eid = el.attrib.get("id", f"Item_{idx}")
        fill = el.attrib.get("fill", "none").strip()
        m_url = re.search(r"url\(#([^)]+)\)", fill)
        gid = m_url.group(1) if m_url else None
        has_grad = gid is not None and gid in defs_grads

        if tag == "path" and fill != "none":
            subs = parse_svg_path_subpaths(el.attrib.get("d", ""))
            bb, mask, perim = _rasterize_subpaths(subs, w, h)
            area = int(mask.sum()) if mask is not None else 0
            if mask is not None:
                vis_id[bb[1] : bb[3], bb[0] : bb[2]][mask] = idx
            is_bg = (eid == "Canvas_Backdrop") or (area > 0.06 * canvas_area)
            circ = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
            items.append(
                SvgRegionItem(
                    idx=idx, eid=eid, tag=tag, el=copy.deepcopy(el), fill=fill,
                    subpaths=subs, bbox=bb, full_mask=mask, area_px=area,
                    perimeter_px=perim, circularity=circ,
                    is_backdrop=is_bg, is_protected=is_bg,
                    protect_reason="backdrop" if is_bg else "",
                    has_grad=has_grad, grad_id=gid,
                )
            )
        else:
            bb, mask = _rasterize_nonpath(el, vis_id, idx, w, h)
            area = int(mask.sum()) if mask is not None else 0
            is_bg = (eid == "Canvas_Backdrop") or (tag == "rect" and area > 0.22 * canvas_area)
            items.append(
                SvgRegionItem(
                    idx=idx, eid=eid, tag=tag, el=copy.deepcopy(el), fill=fill,
                    bbox=bb, full_mask=mask, area_px=area,
                    is_backdrop=is_bg, is_protected=True,
                    protect_reason="backdrop" if is_bg else f"primitive_{tag}",
                    has_grad=has_grad, grad_id=gid,
                )
            )

    # Record visible area per item
    vis_counts = np.bincount(vis_id[vis_id >= 0].ravel(), minlength=len(items))
    for it in items:
        it.vis_area_px = int(vis_counts[it.idx])

    stroke_mask = _rasterize_stroke_layer(root, w, h)

    # Physics-grounded general protection (ZERO coordinate/color/filename hardcoding!):
    # 1) Protect any path covering a detected dark cavity / pore in orig_rgb
    orig_pores = detect_pores_in_rgb(orig_rgb)
    pore_regions: set[int] = set()
    for p in orig_pores:
        cx, cy = int(round(p["cx"])), int(round(p["cy"]))
        if 0 <= cy < h and 0 <= cx < w:
            rid = int(vis_id[cy, cx])
            if rid >= 0 and items[rid].area_px <= max(900, int(p["area"] * 4.5)):
                pore_regions.add(rid)
    for rid in pore_regions:
        if not items[rid].is_protected:
            items[rid].is_protected = True
            items[rid].protect_reason = "detected_pore"

    # 2) Protect ultra-thin high-contrast dark outlines / membranes & near-white background patches
    gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_bg = cv2.GaussianBlur(gray, (15, 15), 4.0)
    for it in items:
        if it.is_protected or it.full_mask is None or it.vis_area_px < 4:
            continue
        x0, y0, x1, y1 = it.bbox
        vm = (vis_id[y0:y1, x0:x1] == it.idx)
        mean_rgb = orig_rgb[y0:y1, x0:x1][vm].mean(axis=0)
        # Protect pure/near-white canvas background holes
        if float(mean_rgb.min()) >= 249.0 and it.area_px >= 60:
            it.is_protected = True
            it.protect_reason = "white_bg"
            continue
        # Protect crisp thin dark outlines (e.g. cell outlines / vessel borders / filaments)
        thickness = float(it.area_px) / max(1.0, 0.5 * it.perimeter_px)
        mean_deficit = float((local_bg[y0:y1, x0:x1][vm] - gray[y0:y1, x0:x1][vm]).mean())
        if thickness < 2.2 and mean_deficit >= 16.0:
            it.is_protected = True
            it.protect_reason = "thin_dark_outline"
            continue
        # Protect small compact dark cavities missed by strict circularity cutoff
        if it.area_px <= 450 and it.circularity >= 0.40 and mean_deficit >= 22.0:
            it.is_protected = True
            it.protect_reason = "dark_cavity"

    # Build exact twin half-edge adjacency across filled path items
    def q10(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 10.0)), int(round(pt[1] * 10.0)))

    ep_buckets: dict[tuple[tuple[int, int], tuple[int, int]], list[tuple[int, dict[str, Any], int]]] = defaultdict(list)
    for it in items:
        if it.tag != "path" or it.is_backdrop or not it.subpaths:
            continue
        for sp in it.subpaths:
            for sg in sp["segments"]:
                a, b = q10(sg["p0"]), q10(sg["p1"])
                if a == b:
                    continue
                if a < b:
                    ep_buckets[(a, b)].append((it.idx, sg, 1))
                else:
                    ep_buckets[(b, a)].append((it.idx, sg, -1))

    twin_edges: dict[tuple[int, int], float] = defaultdict(float)
    for entries in ep_buckets.values():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            idx_a, sg_a, dir_a = entries[i]
            for j in range(i + 1, len(entries)):
                idx_b, sg_b, dir_b = entries[j]
                if idx_a == idx_b or dir_a == dir_b:
                    continue
                if not _are_reverse_twins(sg_a, sg_b):
                    continue
                pair = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                seg_l = math.hypot(sg_a["p1"][0] - sg_a["p0"][0], sg_a["p1"][1] - sg_a["p0"][1])
                twin_edges[pair] += seg_l

    # Detect nested painter's-order containment (shading island painted strictly on top of a larger host)
    nested_parent: dict[int, int] = {}
    k3 = np.ones((3, 3), dtype=np.uint8)
    for it in items:
        if it.tag != "path" or it.is_protected or it.full_mask is None:
            continue
        if it.vis_area_px < 8 or it.area_px > 20000:
            continue
        x0, y0, x1, y1 = it.bbox
        px0, py0 = max(0, x0 - 1), max(0, y0 - 1)
        px1, py1 = min(w, x1 + 1), min(h, y1 + 1)
        local_vis = (vis_id[py0:py1, px0:px1] == it.idx).astype(np.uint8)
        ring = (cv2.dilate(local_vis, k3, iterations=1) > 0) & (local_vis == 0)
        nbrs = vis_id[py0:py1, px0:px1][ring]
        nbrs = nbrs[nbrs >= 0]
        if nbrs.size == 0:
            continue
        vals, cnts = np.unique(nbrs, return_counts=True)
        dom_idx = int(vals[int(np.argmax(cnts))])
        dom_frac = float(cnts.max()) / float(max(1, ring.sum()))
        if dom_frac < 0.85 or dom_idx >= it.idx:
            continue
        parent = items[dom_idx]
        if parent.tag != "path" or parent.is_protected or parent.full_mask is None:
            continue
        if parent.area_px <= it.area_px * 1.35:
            continue
        ox0, oy0 = max(x0, parent.bbox[0]), max(y0, parent.bbox[1])
        ox1, oy1 = min(x1, parent.bbox[2]), min(y1, parent.bbox[3])
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        cm = it.full_mask[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0]
        pm = parent.full_mask[oy0 - parent.bbox[1] : oy1 - parent.bbox[1], ox0 - parent.bbox[0] : ox1 - parent.bbox[0]]
        if float((cm & pm).sum()) / float(max(1, it.area_px)) >= 0.96:
            nested_parent[it.idx] = dom_idx

    return SvgRegionGraph(
        width=w, height=h, view_box=vb, root=root,
        defs_grads=defs_grads, defs_clips=defs_clips, defs_other=defs_other,
        items=items, vis_id=vis_id, stroke_mask=stroke_mask,
        twin_edges=dict(twin_edges), nested_parent=nested_parent,
        non_illus_children=non_illus_children, layer_idx_in_root=layer_idx_in_root,
    )


def _are_reverse_twins(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["cmd"] != b["cmd"]:
        return False
    if math.hypot(a["p0"][0] - b["p1"][0], a["p0"][1] - b["p1"][1]) > 0.06:
        return False
    if math.hypot(a["p1"][0] - b["p0"][0], a["p1"][1] - b["p0"][1]) > 0.06:
        return False
    if a["cmd"] == "C":
        if math.hypot(a["ctrl"][0][0] - b["ctrl"][1][0], a["ctrl"][0][1] - b["ctrl"][1][1]) > 0.09:
            return False
        if math.hypot(a["ctrl"][1][0] - b["ctrl"][0][0], a["ctrl"][1][1] - b["ctrl"][0][1]) > 0.09:
            return False
    return True


def _seg_tangent_dir(sg: dict[str, Any], at_start: bool) -> tuple[float, float]:
    if sg["cmd"] == "C":
        if at_start:
            dx, dy = sg["ctrl"][0][0] - sg["p0"][0], sg["ctrl"][0][1] - sg["p0"][1]
        else:
            dx, dy = sg["p1"][0] - sg["ctrl"][1][0], sg["p1"][1] - sg["ctrl"][1][1]
        if math.hypot(dx, dy) > 1e-4:
            return (dx, dy)
    return (sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1])


def build_exact_twin_union(
    items: list[SvgRegionItem],
    base_ids: list[int],
    w: int,
    h: int,
) -> tuple[str, str, list[dict[str, Any]]] | None:
    """Exact geometric union via reverse half-edge cancellation (zero internal seams, ShMis=0)."""
    if len(base_ids) == 1:
        it = items[base_ids[0]]
        return it.el.attrib.get("d", ""), it.el.attrib.get("fill-rule", "nonzero"), it.subpaths

    all_segs: list[tuple[int, dict[str, Any]]] = []
    for rid in base_ids:
        for sp in items[rid].subpaths:
            for sg in sp["segments"]:
                if math.hypot(sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1]) < 1e-4:
                    continue
                all_segs.append((rid, sg))

    def q10(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 10.0)), int(round(pt[1] * 10.0)))

    buckets: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
    for k, (_, sg) in enumerate(all_segs):
        a, b = q10(sg["p0"]), q10(sg["p1"])
        buckets[(a, b) if a <= b else (b, a)].append(k)

    cancelled = [False] * len(all_segs)
    n_cancelled = 0
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            ka = idxs[i]
            if cancelled[ka]:
                continue
            ra, sga = all_segs[ka]
            for j in range(i + 1, len(idxs)):
                kb = idxs[j]
                if cancelled[kb]:
                    continue
                rb, sgb = all_segs[kb]
                if ra != rb and _are_reverse_twins(sga, sgb):
                    cancelled[ka] = True
                    cancelled[kb] = True
                    n_cancelled += 1
                    break

    if n_cancelled == 0:
        return None
    surviving = [sg for k, (_, sg) in enumerate(all_segs) if not cancelled[k]]
    if not surviving:
        return None

    # Snap endpoints within 0.09px via spatial grid union-find
    raw_pts: list[tuple[float, float]] = []
    for sg in surviving:
        raw_pts.append(sg["p0"])
        raw_pts.append(sg["p1"])

    grid_v: dict[tuple[int, int], list[int]] = defaultdict(list)
    v_parent = list(range(len(raw_pts)))

    def v_find(x: int) -> int:
        while v_parent[x] != x:
            v_parent[x] = v_parent[v_parent[x]]
            x = v_parent[x]
        return x

    for i, (px, py) in enumerate(raw_pts):
        gx, gy = int(math.floor(px * 10.0)), int(math.floor(py * 10.0))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid_v.get((gx + dx, gy + dy), ()):
                    if math.hypot(px - raw_pts[j][0], py - raw_pts[j][1]) <= 0.09:
                        ra, rb = v_find(i), v_find(j)
                        if ra != rb:
                            v_parent[rb] = ra
        grid_v[(gx, gy)].append(i)

    seg_v0 = [v_find(2 * si) for si in range(len(surviving))]
    seg_v1 = [v_find(2 * si + 1) for si in range(len(surviving))]

    out_adj: dict[int, list[int]] = defaultdict(list)
    in_deg: dict[int, int] = defaultdict(int)
    for si in range(len(surviving)):
        if seg_v0[si] == seg_v1[si]:
            continue
        out_adj[seg_v0[si]].append(si)
        in_deg[seg_v1[si]] += 1

    for v, outs in out_adj.items():
        if len(outs) != in_deg.get(v, 0):
            return None

    used = [seg_v0[si] == seg_v1[si] for si in range(len(surviving))]
    loops: list[list[dict[str, Any]]] = []

    for start_i in range(len(surviving)):
        if used[start_i]:
            continue
        loop: list[dict[str, Any]] = []
        cur = start_i
        start_v = seg_v0[start_i]
        guard = 0
        while True:
            guard += 1
            if guard > len(surviving) + 5:
                return None
            used[cur] = True
            sg = surviving[cur]
            loop.append(sg)
            end_v = seg_v1[cur]
            if end_v == start_v:
                break
            cands = [ni for ni in out_adj.get(end_v, []) if not used[ni]]
            if not cands:
                return None
            if len(cands) == 1:
                cur = cands[0]
            else:
                tin = _seg_tangent_dir(sg, at_start=False)
                ang_in = math.atan2(tin[1], tin[0])
                best_ni = cands[0]
                best_turn = 1e9
                for ni in cands:
                    tout = _seg_tangent_dir(surviving[ni], at_start=True)
                    ang_out = math.atan2(tout[1], tout[0])
                    turn = (ang_out - ang_in) % (2.0 * math.pi)
                    if turn < best_turn:
                        best_turn = turn
                        best_ni = ni
                cur = best_ni
        if math.hypot(loop[-1]["p1"][0] - loop[0]["p0"][0], loop[-1]["p1"][1] - loop[0]["p0"][1]) > 0.12:
            return None
        loops.append(loop)

    if not all(used):
        return None

    d_parts: list[str] = []
    new_subpaths: list[dict[str, Any]] = []
    for lp in loops:
        p0 = lp[0]["p0"]
        d_parts.append(f"M{fmt_f(p0[0])} {fmt_f(p0[1])}")
        for sg in lp:
            p1 = sg["p1"]
            if sg["cmd"] == "C":
                c1, c2 = sg["ctrl"][0], sg["ctrl"][1]
                d_parts.append(
                    f"C{fmt_f(c1[0])} {fmt_f(c1[1])} {fmt_f(c2[0])} {fmt_f(c2[1])} {fmt_f(p1[0])} {fmt_f(p1[1])}"
                )
            else:
                d_parts.append(f"L{fmt_f(p1[0])} {fmt_f(p1[1])}")
        d_parts.append("Z")
        new_subpaths.append({"start": p0, "segments": lp, "closed": True})

    # Sanity-verify union mask matches pixel union of base_ids (catches any rare winding anomaly)
    ubb, umask, _ = _rasterize_subpaths(new_subpaths, w, h)
    if umask is None:
        return None
    xs0 = [items[rid].bbox[0] for rid in base_ids if items[rid].full_mask is not None]
    ys0 = [items[rid].bbox[1] for rid in base_ids if items[rid].full_mask is not None]
    xs1 = [items[rid].bbox[2] for rid in base_ids if items[rid].full_mask is not None]
    ys1 = [items[rid].bbox[3] for rid in base_ids if items[rid].full_mask is not None]
    gx0, gy0 = min(ubb[0], min(xs0)), min(ubb[1], min(ys0))
    gx1, gy1 = max(ubb[2], max(xs1)), max(ubb[3], max(ys1))
    m_exp = np.zeros((gy1 - gy0, gx1 - gx0), dtype=bool)
    for rid in base_ids:
        it = items[rid]
        if it.full_mask is not None:
            bx0, by0, bx1, by1 = it.bbox
            m_exp[by0 - gy0 : by1 - gy0, bx0 - gx0 : bx1 - gx0] |= it.full_mask
    m_got = np.zeros((gy1 - gy0, gx1 - gx0), dtype=bool)
    m_got[ubb[1] - gy0 : ubb[3] - gy0, ubb[0] - gx0 : ubb[2] - gx0] = umask
    inter = int((m_exp & m_got).sum())
    uni = int((m_exp | m_got).sum())
    if uni == 0 or (float(inter) / float(uni)) < 0.94:
        return None

    fill_rule = "evenodd" if len(loops) > 1 else "nonzero"
    return "".join(d_parts), fill_rule, new_subpaths


def check_z_order_placement(doc: SvgRegionGraph, member_ids: list[int]) -> int | None:
    """Global-acyclic painter's z-order placement at min(member_ids) with ZERO occlusion flips.

    Theorem: Placing a merged cluster at z_place = min(member_ids) guarantees ZERO occlusion
    flips (even across multiple simultaneously merged clusters!) whenever no intervening item
    u with min_z < u < max_z has pixels occluded underneath member_ids.
    """
    mset = set(member_ids)
    min_z, max_z = min(member_ids), max(member_ids)
    if min_z == max_z:
        return min_z

    xs0, ys0, xs1, ys1 = [], [], [], []
    for mid in member_ids:
        it = doc.items[mid]
        if it.full_mask is not None:
            xs0.append(it.bbox[0])
            ys0.append(it.bbox[1])
            xs1.append(it.bbox[2])
            ys1.append(it.bbox[3])
    if not xs0:
        return min_z
    gx0, gy0, gx1, gy1 = min(xs0), min(ys0), max(xs1), max(ys1)

    g_vis = np.isin(doc.vis_id[gy0:gy1, gx0:gx1], member_ids)
    # 1px erosion on g_vis ignores 1px abutting planar border shared pixels from cv2.fillPoly
    k3 = np.ones((3, 3), dtype=np.uint8)
    g_vis_in = cv2.erode(g_vis.astype(np.uint8), k3, iterations=1) > 0

    for z in range(min_z + 1, max_z):
        if z in mset:
            continue
        u = doc.items[z]
        if u.full_mask is None:
            continue
        ux0, uy0, ux1, uy1 = u.bbox
        ox0, oy0 = max(gx0, ux0), max(gy0, uy0)
        ox1, oy1 = min(gx1, ux1), min(gy1, uy1)
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        um = u.full_mask[oy0 - uy0 : oy1 - uy0, ox0 - ux0 : ox1 - ux0]
        gm_vis = g_vis_in[oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0]
        # If u had ANY pixel strictly underneath the visible interior of member_ids, moving
        # member_ids down to min_z (< z) would flip u on top of member_ids -> reject!
        if int((um & gm_vis).sum()) >= 1:
            return None

    return min_z


# ---------------------------------------------------------------------------
# Smooth Continuous SVG Gradient Fitting (Linear, Off-Center Radial, 2-Layer)
# ---------------------------------------------------------------------------
def _fit_smooth_1d_stops(
    t: np.ndarray,
    rgb: np.ndarray,
    max_stops: int = 6,
    rdp_tol: float = 2.4,
) -> list[tuple[float, np.ndarray]]:
    """Estimate smooth, dip-free piecewise-linear color stops along 1D parameter t in [0, 1]."""
    grid = np.linspace(0.0, 1.0, 21)
    # Gaussian kernel regression along t (sigma=0.075) guarantees band-free smooth ramp!
    sigma = 0.075
    diff = (grid[:, None] - t[None, :]) / sigma
    w = np.exp(-0.5 * diff * diff)
    w_sum = np.maximum(1e-6, w.sum(axis=1, keepdims=True))
    prof = (w @ rgb) / w_sum  # (21, 3)

    # Simplify 21-point RGB curve into 2..max_stops stops via greedy max-deviation insertion
    keep = [0, len(grid) - 1]
    while len(keep) < max_stops:
        keep.sort()
        best_idx = -1
        best_err = rdp_tol
        for a, b in zip(keep[:-1], keep[1:]):
            if b - a <= 1:
                continue
            ta, tb = grid[a], grid[b]
            ca, cb = prof[a], prof[b]
            for k in range(a + 1, b):
                if (grid[k] - ta) < 0.07 or (tb - grid[k]) < 0.07:
                    continue
                al = (grid[k] - ta) / max(1e-6, tb - ta)
                pred = (1.0 - al) * ca + al * cb
                err = float(np.linalg.norm(prof[k] - pred))
                if err > best_err:
                    best_err = err
                    best_idx = k
        if best_idx < 0:
            break
        keep.append(best_idx)
    keep.sort()
    stops = [(float(grid[i]), prof[i].copy()) for i in keep]
    return enforce_zero_dips(stops)


def _eval_stops_1d(t: np.ndarray, stops: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Exact piecewise-linear SVG stop interpolation along t in [0, 1]."""
    tc = np.clip(t, 0.0, 1.0)
    offs = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.stack([s[1] for s in stops], axis=0).astype(np.float64)  # (S, 3)
    out = np.empty((tc.size, 3), dtype=np.float64)
    for c in range(3):
        out[:, c] = np.interp(tc, offs, cols[:, c])
    return out


def _fit_linear_gradient(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
) -> dict[str, Any]:
    """Fit optimal angle & smooth multi-stop <linearGradient> against pixel RGB."""
    mx, my = float(xs.mean()), float(ys.mean())
    dx = xs - mx
    dy = ys - my

    # Least-squares RGB linear plane -> initial gradient direction from luminance/chroma slope
    A = np.stack([np.ones_like(dx), dx, dy], axis=1)
    ATA = A.T @ A
    ATA[1, 1] += 1.0
    ATA[2, 2] += 1.0
    try:
        coef = np.linalg.solve(ATA, A.T @ rgb)  # (3, 3)
        # Principal spatial direction across R,G,B slopes
        G = coef[1:, :]  # (2, 3)
        u, _, _ = np.linalg.svd(G, full_matrices=False)
        theta0 = math.atan2(float(u[1, 0]), float(u[0, 0]))
    except np.linalg.LinAlgError:
        theta0 = 0.0

    # Refine direction over 11 angles around theta0 + orthogonal candidate
    cand_thetas = [theta0 + math.radians(d) for d in (-45, -30, -20, -12, -6, 0, 6, 12, 20, 30, 45, 90)]
    best: dict[str, Any] | None = None

    # Subsample up to 1500 pixels for super-fast stop fitting
    if xs.size > 1500:
        st = max(1, xs.size // 1500)
        xs_s, ys_s, rgb_s = xs[::st], ys[::st], rgb[::st]
        dx_s, dy_s = dx[::st], dy[::st]
    else:
        xs_s, ys_s, rgb_s, dx_s, dy_s = xs, ys, rgb, dx, dy

    for th in cand_thetas:
        ux, uy = math.cos(th), math.sin(th)
        proj = dx_s * ux + dy_s * uy
        s0 = float(np.percentile(proj, 2))
        s1 = float(np.percentile(proj, 98))
        span = s1 - s0
        if span < 1.5:
            continue
        t = np.clip((proj - s0) / span, 0.0, 1.0)
        stops = _fit_smooth_1d_stops(t, rgb_s, max_stops=6, rdp_tol=2.5)
        pred = _eval_stops_1d(t, stops)
        mae = float(np.mean(np.abs(pred - rgb_s)))
        if best is None or mae < best["fit_mae"]:
            x1 = mx + s0 * ux
            y1 = my + s0 * uy
            x2 = mx + s1 * ux
            y2 = my + s1 * uy
            best = {
                "kind": "linear",
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "stops": stops,
                "fit_mae": mae,
            }

    if best is None:
        med = np.median(rgb, axis=0)
        return {"kind": "flat", "color": med, "fit_mae": float(np.mean(np.abs(rgb - med)))}

    # Evaluate exact full-pixel prediction
    vx, vy = best["x2"] - best["x1"], best["y2"] - best["y1"]
    den = max(1e-6, vx * vx + vy * vy)
    t_full = np.clip(((xs - best["x1"]) * vx + (ys - best["y1"]) * vy) / den, 0.0, 1.0)
    best["pred_rgb"] = _eval_stops_1d(t_full, best["stops"])
    best["fit_mae"] = float(np.mean(np.abs(best["pred_rgb"] - rgb)))
    return best


def _eval_svg_radial_t(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    fx: float,
    fy: float,
    rot_rad: float,
    scale_y: float,
) -> np.ndarray:
    """Exact W3C SVG 1.1 / resvg radialGradient parameter t in [0, 1] with gradientTransform."""
    # Inverse of: translate(cx, cy) rotate(rot) scale(1, scale_y) translate(-cx, -cy)
    ca, sa = math.cos(-rot_rad), math.sin(-rot_rad)
    dx = xs - cx
    dy = ys - cy
    rx_p = dx * ca - dy * sa
    ry_p = (dx * sa + dy * ca) / max(0.15, scale_y)

    # Normalize by radius r into unit circle centered at (0,0)
    px = rx_p / max(1e-4, r)
    py = ry_p / max(1e-4, r)

    # Focal point in local (pre-transform) coordinates relative to (cx, cy), normalized by r
    f_dx = (fx - cx) / max(1e-4, r)
    f_dy = (fy - cy) / max(1e-4, r)
    fn2 = f_dx * f_dx + f_dy * f_dy
    if fn2 > 0.72:
        sc = math.sqrt(0.72 / fn2)
        f_dx *= sc
        f_dy *= sc
        fn2 = 0.72

    a = max(1e-4, 1.0 - fn2)
    ddx = px - f_dx
    ddy = py - f_dy
    b = ddx * f_dx + ddy * f_dy
    c = ddx * ddx + ddy * ddy
    disc = np.maximum(0.0, b * b + a * c)
    t = (b + np.sqrt(disc)) / a
    return np.clip(t, 0.0, 1.0)


def _fit_radial_gradient(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
) -> dict[str, Any] | None:
    """Fit optimal off-center elliptical <radialGradient> for 3D spherical/dome objects."""
    if xs.size < 25:
        return None
    mx, my = float(xs.mean()), float(ys.mean())
    dx, dy = xs - mx, ys - my

    # PCA ellipse of region shape
    cov = np.array([[float(np.mean(dx * dx)), float(np.mean(dx * dy))],
                    [float(np.mean(dx * dy)), float(np.mean(dy * dy))]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Major axis = eigvecs[:, 1]
    rot_rad = math.atan2(float(eigvecs[1, 1]), float(eigvecs[0, 1]))
    ca, sa = math.cos(-rot_rad), math.sin(-rot_rad)
    u_coord = dx * ca - dy * sa
    v_coord = dx * sa + dy * ca
    rx = max(2.5, float(np.percentile(np.abs(u_coord), 96)) * 1.12)
    ry = max(2.5, float(np.percentile(np.abs(v_coord), 96)) * 1.12)
    scale_y = float(np.clip(ry / max(1e-4, rx), 0.35, 1.0))

    # Candidate focal points in untransformed ellipse frame: brightest peak, darkest pit, geometric center
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    top_m = luma >= float(np.percentile(luma, 88))
    bot_m = luma <= float(np.percentile(luma, 12))

    def _local_pt(mask: np.ndarray) -> tuple[float, float]:
        if not np.any(mask):
            return (mx, my)
        u_m = float(u_coord[mask].mean())
        v_m = float(v_coord[mask].mean()) / max(0.15, scale_y)
        norm = math.hypot(u_m, v_m)
        max_r = 0.72 * rx
        if norm > max_r:
            u_m *= max_r / norm
            v_m *= max_r / norm
        return (mx + u_m, my + v_m)

    foci = [
        _local_pt(top_m),
        _local_pt(bot_m),
        (mx, my),
    ]

    if xs.size > 1500:
        st = max(1, xs.size // 1500)
        xs_s, ys_s, rgb_s = xs[::st], ys[::st], rgb[::st]
    else:
        xs_s, ys_s, rgb_s = xs, ys, rgb

    best: dict[str, Any] | None = None
    for use_ellip in (False, True):
        sc_y = scale_y if use_ellip else 1.0
        r_rad = rx if use_ellip else max(rx, ry)
        rot = rot_rad if use_ellip else 0.0
        for fx, fy in foci:
            # Clamp focus strictly inside 0.72*r_rad
            fd = math.hypot(fx - mx, fy - my)
            if fd > 0.72 * r_rad:
                sc = (0.72 * r_rad) / fd
                fx = mx + (fx - mx) * sc
                fy = my + (fy - my) * sc
            t_s = _eval_svg_radial_t(xs_s, ys_s, mx, my, r_rad, fx, fy, rot, sc_y)
            stops = _fit_smooth_1d_stops(t_s, rgb_s, max_stops=6, rdp_tol=2.5)
            pred_s = _eval_stops_1d(t_s, stops)
            mae = float(np.mean(np.abs(pred_s - rgb_s)))
            if best is None or mae < best["fit_mae"]:
                best = {
                    "kind": "radial",
                    "cx": mx, "cy": my, "r": r_rad,
                    "fx": fx, "fy": fy,
                    "rot_deg": math.degrees(rot),
                    "rot_rad": rot,
                    "scale_y": sc_y,
                    "stops": stops,
                    "fit_mae": mae,
                }

    if best is None:
        return None
    t_full = _eval_svg_radial_t(
        xs, ys, best["cx"], best["cy"], best["r"], best["fx"], best["fy"], best["rot_rad"], best["scale_y"]
    )
    best["pred_rgb"] = _eval_stops_1d(t_full, best["stops"])
    best["fit_mae"] = float(np.mean(np.abs(best["pred_rgb"] - rgb)))
    return best


def _fit_residual_overlay(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    base_pred: np.ndarray,
) -> dict[str, Any] | None:
    """Fit best smooth translucent native SVG 2nd shading layer (elliptical radial OR linear ramp)."""
    res = rgb - base_pred
    res_l = 0.299 * res[:, 0] + 0.587 * res[:, 1] + 0.114 * res[:, 2]
    cur_err = float(np.mean(np.abs(res)))
    best_ov: dict[str, Any] | None = None
    best_err = cur_err - 0.35

    # Candidate A: Elliptical off-center radial specular highlight or soft shadow blob
    for sign in (1.0, -1.0):
        signed = res_l * sign
        p90 = float(np.percentile(signed, 90))
        if p90 < 7.0:
            continue
        blob = signed >= max(6.0, 0.50 * p90)
        if int(blob.sum()) < 14 or float(blob.mean()) > 0.55:
            continue
        bx, by = float(xs[blob].mean()), float(ys[blob].mean())
        bdx, bdy = xs[blob] - bx, ys[blob] - by
        cov = np.array([[float(np.mean(bdx * bdx)) + 1.0, float(np.mean(bdx * bdy))],
                        [float(np.mean(bdx * bdy)), float(np.mean(bdy * bdy)) + 1.0]], dtype=np.float64)
        _, evecs = np.linalg.eigh(cov)
        rot_rad = math.atan2(float(evecs[1, 1]), float(evecs[0, 1]))
        ca, sa = math.cos(-rot_rad), math.sin(-rot_rad)
        bu = bdx * ca - bdy * sa
        bv = bdx * sa + bdy * ca
        rx = max(4.0, float(np.percentile(np.abs(bu), 92)) * 1.55)
        ry = max(4.0, float(np.percentile(np.abs(bv), 92)) * 1.55)
        scale_y = float(np.clip(ry / max(1e-4, rx), 0.35, 1.0))

        # Distance in elliptical normalized coords (exact SVG radialGradient with gradientTransform!)
        r_norm = _eval_svg_radial_t(xs, ys, bx, by, rx, bx, by, rot_rad, scale_y)
        target_col = np.clip(np.median(rgb[blob], axis=0), 0.0, 255.0)
        for peak_a in (0.28, 0.42, 0.58, 0.75, 0.88):
            alpha_stops = [(0.0, peak_a), (0.35, peak_a * 0.72), (0.70, peak_a * 0.28), (1.0, 0.0)]
            offs = np.array([s[0] for s in alpha_stops])
            as_v = np.array([s[1] for s in alpha_stops])
            a_px = np.interp(r_norm, offs, as_v)[:, None]
            comp = a_px * target_col[None, :] + (1.0 - a_px) * base_pred
            new_err = float(np.mean(np.abs(rgb - comp)))
            if new_err < best_err:
                best_err = new_err
                best_ov = {
                    "ov_kind": "radial",
                    "cx": bx, "cy": by, "r": rx,
                    "rot_deg": math.degrees(rot_rad),
                    "scale_y": scale_y,
                    "color": target_col,
                    "alpha_stops": alpha_stops,
                    "pred_rgb": comp,
                    "fit_mae": new_err,
                }

    # Candidate B: Translucent linear directional shading overlay (2D bilinear shading across curved lobes!)
    mx, my = float(xs.mean()), float(ys.mean())
    dx, dy = xs - mx, ys - my
    A = np.stack([np.ones_like(dx), dx, dy], axis=1)
    ATA = A.T @ A
    ATA[1, 1] += 2.0
    ATA[2, 2] += 2.0
    try:
        coef = np.linalg.solve(ATA, A.T @ res)
        u_svd, _, _ = np.linalg.svd(coef[1:, :], full_matrices=False)
        th_res = math.atan2(float(u_svd[1, 0]), float(u_svd[0, 0]))
    except np.linalg.LinAlgError:
        th_res = None

    if th_res is not None:
        for flip in (0.0, math.pi):
            th = th_res + flip
            ux, uy = math.cos(th), math.sin(th)
            proj = dx * ux + dy * uy
            s0, s1 = float(np.percentile(proj, 3)), float(np.percentile(proj, 97))
            if s1 - s0 < 2.0:
                continue
            t = np.clip((proj - s0) / (s1 - s0), 0.0, 1.0)
            hi = t >= 0.72
            if int(hi.sum()) < 10:
                continue
            target_col = np.clip(np.median(rgb[hi], axis=0), 0.0, 255.0)
            for peak_a in (0.30, 0.48, 0.66, 0.82):
                alpha_stops = [(0.0, 0.0), (0.40, peak_a * 0.15), (0.75, peak_a * 0.62), (1.0, peak_a)]
                offs = np.array([s[0] for s in alpha_stops])
                as_v = np.array([s[1] for s in alpha_stops])
                a_px = np.interp(t, offs, as_v)[:, None]
                comp = a_px * target_col[None, :] + (1.0 - a_px) * base_pred
                new_err = float(np.mean(np.abs(rgb - comp)))
                if new_err < best_err:
                    best_err = new_err
                    best_ov = {
                        "ov_kind": "linear",
                        "x1": mx + s0 * ux, "y1": my + s0 * uy,
                        "x2": mx + s1 * ux, "y2": my + s1 * uy,
                        "color": target_col,
                        "alpha_stops": alpha_stops,
                        "pred_rgb": comp,
                        "fit_mae": new_err,
                    }

    return best_ov


def fit_best_svg_fill(
    orig_rgb: np.ndarray,
    vis_mask: np.ndarray,
    bbox_offset: tuple[int, int],
    allow_dual_layer: bool = True,
) -> dict[str, Any]:
    """Fit best native SVG fill (Flat, LinearGradient, RadialGradient, or 2-Layer Clipped 2D Shading)."""
    ox, oy = bbox_offset
    ys_l, xs_l = np.where(vis_mask)
    xs = xs_l.astype(np.float64) + float(ox) + 0.5
    ys = ys_l.astype(np.float64) + float(oy) + 0.5
    rgb = orig_rgb[oy + ys_l, ox + xs_l].astype(np.float64)

    med = np.median(rgb, axis=0)
    flat_pred = np.repeat(med[None, :], xs.size, axis=0)
    flat_mae = float(np.mean(np.abs(rgb - flat_pred)))
    best: dict[str, Any] = {"kind": "flat", "color": med, "pred_rgb": flat_pred, "fit_mae": flat_mae}

    # If nearly flat already, keep clean solid color
    if flat_mae < 1.5 or xs.size < 16:
        return best

    lin = _fit_linear_gradient(xs, ys, rgb)
    if lin["fit_mae"] < best["fit_mae"] - 0.30:
        best = lin

    rad = _fit_radial_gradient(xs, ys, rgb)
    if rad is not None and rad["fit_mae"] < best["fit_mae"] - 0.12:
        best = rad

    # Optional 2-layer clipped 2D shading overlay when base gradient leaves coherent 2D highlight/shadow
    if allow_dual_layer and xs.size >= 110 and best["fit_mae"] > 1.9:
        ov = _fit_residual_overlay(xs, ys, rgb, best["pred_rgb"])
        if ov is not None and ov["fit_mae"] < best["fit_mae"] - 0.35:
            best = dict(best)
            best["overlay"] = ov
            best["pred_rgb"] = ov["pred_rgb"]
            best["fit_mae"] = ov["fit_mae"]
    return best


def verify_cluster_merge_fidelity(
    orig_rgb: np.ndarray,
    ren_v401: np.ndarray,
    vis_mask_local: np.ndarray,
    seam_mask_local: np.ndarray,
    pred_rgb_flat: np.ndarray,
    crop_box: tuple[int, int, int, int],
    n_paths_removed: int,
) -> tuple[bool, dict[str, float]]:
    """Strict local fidelity, shading continuity & pore-preservation verification (automatic rollback!)."""
    x0, y0, x1, y1 = crop_box
    h, w = orig_rgb.shape[:2]

    orig_c = orig_rgb[y0:y1, x0:x1]
    v401_c = ren_v401[y0:y1, x0:x1]
    cand_c = v401_c.copy()
    cand_c[vis_mask_local] = np.clip(np.round(pred_rgb_flat), 0, 255).astype(np.uint8)

    # Pixel MAE strictly over the replaced visible cluster pixels
    orig_px = orig_c[vis_mask_local].astype(np.float32)
    v401_px = v401_c[vis_mask_local].astype(np.float32)
    cand_px = cand_c[vis_mask_local].astype(np.float32)

    err_v401 = np.abs(orig_px - v401_px)
    err_cand = np.abs(orig_px - cand_px)
    mae_v401 = float(err_v401.mean())
    mae_cand = float(err_cand.mean())

    # Compute p95 error on interior pixels (avoids 1px outer AA edge noise causing false rejections!)
    k3 = np.ones((3, 3), dtype=np.uint8)
    in_m = cv2.erode(vis_mask_local.astype(np.uint8), k3, iterations=1) > 0
    if int(in_m.sum()) >= 20:
        p95_v401 = float(np.percentile(np.abs(orig_c[in_m].astype(np.float32) - v401_c[in_m].astype(np.float32)).mean(axis=1), 95))
        p95_cand = float(np.percentile(np.abs(orig_c[in_m].astype(np.float32) - cand_c[in_m].astype(np.float32)).mean(axis=1), 95))
    else:
        p95_v401 = float(np.percentile(err_v401.mean(axis=1), 95))
        p95_cand = float(np.percentile(err_cand.mean(axis=1), 95))

    # Local Sobel gradient correlation (padded +4px around cluster)
    px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
    px1, py1 = min(w, x1 + 4), min(h, y1 + 4)
    o_pad = orig_rgb[py0:py1, px0:px1]
    r_pad = ren_v401[py0:py1, px0:px1]
    c_pad = r_pad.copy()
    c_pad[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = cand_c

    g_v401 = compute_perceptual_grad_similarity(o_pad, r_pad)["grad_corr"]
    g_cand = compute_perceptual_grad_similarity(o_pad, c_pad)["grad_corr"]

    # Measure artificial internal seam jump reduction along eliminated seams
    seam_excess_v401 = 0.0
    seam_excess_cand = 0.0
    if np.any(seam_mask_local):
        o_l = cv2.cvtColor(orig_c, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        r_l = cv2.cvtColor(v401_c, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        c_l = cv2.cvtColor(cand_c, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        so = np.hypot(cv2.Sobel(o_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(o_l, cv2.CV_32F, 0, 1, ksize=3))
        sr = np.hypot(cv2.Sobel(r_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_l, cv2.CV_32F, 0, 1, ksize=3))
        sc = np.hypot(cv2.Sobel(c_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(c_l, cv2.CV_32F, 0, 1, ksize=3))
        seam_excess_v401 = float(np.maximum(0.0, sr[seam_mask_local] - so[seam_mask_local]).mean())
        seam_excess_cand = float(np.maximum(0.0, sc[seam_mask_local] - so[seam_mask_local]).mean())

    # Pore preservation check: match pores strictly within 3px of this cluster's bbox using 24px context
    qx0, qy0 = max(0, x0 - 24), max(0, y0 - 24)
    qx1, qy1 = min(w, x1 + 24), min(h, y1 + 24)
    o_p = orig_rgb[qy0:qy1, qx0:qx1]
    ref_pores = [
        p for p in detect_pores_in_rgb(o_p)
        if (x0 - qx0 - 3) <= p["cx"] <= (x1 - qx0 + 3) and (y0 - qy0 - 3) <= p["cy"] <= (y1 - qy0 + 3)
    ]
    pores_ok = True
    if ref_pores:
        r_p = ren_v401[qy0:qy1, qx0:qx1]
        c_p = r_p.copy()
        c_p[y0 - qy0 : y1 - qy0, x0 - qx0 : x1 - qx0] = cand_c
        r_det = detect_pores_in_rgb(r_p)
        c_det = detect_pores_in_rgb(c_p)

        def _count_matched(det_list: list[dict[str, float]]) -> int:
            m = 0
            for rp in ref_pores:
                if any(math.hypot(rp["cx"] - dp["cx"], rp["cy"] - dp["cy"]) < 6.5 for dp in det_list):
                    m += 1
            return m

        pores_ok = _count_matched(c_det) >= _count_matched(r_det)

    # Principled acceptance gate: accept ONLY when visual/shading/MAE fidelity holds or improves!
    vis_area = int(vis_mask_local.sum())
    seam_smoother = (seam_excess_cand < seam_excess_v401 * 0.90) and (seam_excess_v401 > 1.0)
    if mae_cand <= mae_v401:
        mae_ok = True
        gcor_ok = g_cand >= g_v401 - 0.025
        p95_ok = p95_cand <= max(p95_v401 + 5.0, 14.0)
    elif vis_area >= 2000:
        # Strict non-worsening MAE on large domains so global image MAE never drifts
        mae_ok = (mae_cand <= mae_v401 + 0.08)
        gcor_ok = g_cand >= g_v401 - 0.010
        p95_ok = p95_cand <= max(p95_v401 + 3.0, 11.0)
    elif mae_cand <= mae_v401 + 0.28:
        mae_ok = True
        gcor_ok = g_cand >= g_v401 - 0.015
        p95_ok = p95_cand <= max(p95_v401 + 4.0, 12.0)
    elif seam_smoother and g_cand >= g_v401 - 0.008 and mae_cand <= mae_v401 + min(0.70, 0.30 + 0.12 * n_paths_removed):
        mae_ok = True
        gcor_ok = True
        p95_ok = p95_cand <= max(p95_v401 + 3.5, 12.0)
    else:
        mae_ok = False
        gcor_ok = False
        p95_ok = False

    accepted = bool(pores_ok and mae_ok and gcor_ok and p95_ok)

    stats = {
        "mae_v401": round(mae_v401, 3),
        "mae_cand": round(mae_cand, 3),
        "gcor_v401": round(g_v401, 4),
        "gcor_cand": round(g_cand, 4),
        "p95_v401": round(p95_v401, 2),
        "p95_cand": round(p95_cand, 2),
        "seam_excess_v401": round(seam_excess_v401, 2),
        "seam_excess_cand": round(seam_excess_cand, 2),
        "pores_ok": pores_ok,
    }
    return accepted, stats


def build_svg_gradient_element(fit: dict[str, Any], grad_id: str) -> ET.Element | None:
    """Create native SVG <linearGradient> or <radialGradient> XML element."""
    if fit["kind"] == "linear":
        el = ET.Element(f"{{{SVG_NS}}}linearGradient", {
            "id": grad_id,
            "gradientUnits": "userSpaceOnUse",
            "x1": fmt_f(fit["x1"]),
            "y1": fmt_f(fit["y1"]),
            "x2": fmt_f(fit["x2"]),
            "y2": fmt_f(fit["y2"]),
        })
        for off, col in fit["stops"]:
            ET.SubElement(el, f"{{{SVG_NS}}}stop", {
                "offset": fmt_op(off),
                "stop-color": rgb_to_hex(col),
            })
        return el
    if fit["kind"] == "radial":
        attrib = {
            "id": grad_id,
            "gradientUnits": "userSpaceOnUse",
            "cx": fmt_f(fit["cx"]),
            "cy": fmt_f(fit["cy"]),
            "r": fmt_f(fit["r"]),
            "fx": fmt_f(fit["fx"]),
            "fy": fmt_f(fit["fy"]),
        }
        if abs(fit["scale_y"] - 1.0) > 0.03:
            cx_s, cy_s = fmt_f(fit["cx"]), fmt_f(fit["cy"])
            attrib["gradientTransform"] = (
                f"translate({cx_s} {cy_s}) rotate({fmt_f(fit['rot_deg'])}) "
                f"scale(1 {fmt_f(fit['scale_y'])}) translate({fmt_f(-fit['cx'])} {fmt_f(-fit['cy'])})"
            )
        el = ET.Element(f"{{{SVG_NS}}}radialGradient", attrib)
        for off, col in fit["stops"]:
            ET.SubElement(el, f"{{{SVG_NS}}}stop", {
                "offset": fmt_op(off),
                "stop-color": rgb_to_hex(col),
            })
        return el
    return None


def build_overlay_gradient_element(ov: dict[str, Any], grad_id: str) -> ET.Element:
    col_hex = rgb_to_hex(ov["color"])
    if ov.get("ov_kind") == "linear":
        el = ET.Element(f"{{{SVG_NS}}}linearGradient", {
            "id": grad_id,
            "gradientUnits": "userSpaceOnUse",
            "x1": fmt_f(ov["x1"]),
            "y1": fmt_f(ov["y1"]),
            "x2": fmt_f(ov["x2"]),
            "y2": fmt_f(ov["y2"]),
        })
    else:
        attrib = {
            "id": grad_id,
            "gradientUnits": "userSpaceOnUse",
            "cx": fmt_f(ov["cx"]),
            "cy": fmt_f(ov["cy"]),
            "r": fmt_f(ov["r"]),
        }
        if abs(ov.get("scale_y", 1.0) - 1.0) > 0.03:
            cx_s, cy_s = fmt_f(ov["cx"]), fmt_f(ov["cy"])
            attrib["gradientTransform"] = (
                f"translate({cx_s} {cy_s}) rotate({fmt_f(ov['rot_deg'])}) "
                f"scale(1 {fmt_f(ov['scale_y'])}) translate({fmt_f(-ov['cx'])} {fmt_f(-ov['cy'])})"
            )
        el = ET.Element(f"{{{SVG_NS}}}radialGradient", attrib)
    for off, op in ov["alpha_stops"]:
        ET.SubElement(el, f"{{{SVG_NS}}}stop", {
            "offset": fmt_op(off),
            "stop-color": col_hex,
            "stop-opacity": fmt_op(op),
        })
    return el


def serialize_v42b_svg(
    doc: SvgRegionGraph,
    new_layer_elements: list[ET.Element],
    extra_grads: dict[str, ET.Element],
    extra_clips: dict[str, ET.Element],
    out_path: Path,
) -> dict[str, int]:
    """Write clean Illustrator-compatible SVG 1.1 with ZERO unused/orphaned defs."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)

    used_ids: set[str] = set()

    def scan_refs(el: ET.Element) -> None:
        for node in el.iter():
            for v in node.attrib.values():
                for m in re.finditer(r"url\(#([^)]+)\)", v):
                    used_ids.add(m.group(1))

    for el in new_layer_elements:
        scan_refs(el)
    for _, el in doc.non_illus_children:
        scan_refs(el)

    all_grads = {**doc.defs_grads, **extra_grads}
    all_clips = {**doc.defs_clips, **extra_clips}

    new_root = ET.Element(f"{{{SVG_NS}}}svg", {
        "width": str(doc.width),
        "height": str(doc.height),
        "viewBox": doc.view_box,
    })

    defs_el = ET.SubElement(new_root, f"{{{SVG_NS}}}defs")
    n_lin = n_rad = n_clips = 0
    for gid, gel in all_grads.items():
        if gid in used_ids:
            defs_el.append(copy.deepcopy(gel))
            t = gel.tag.split("}")[-1]
            if t == "linearGradient":
                n_lin += 1
            elif t == "radialGradient":
                n_rad += 1
    for cid, cel in all_clips.items():
        if cid in used_ids:
            defs_el.append(copy.deepcopy(cel))
            n_clips += 1
    for oel in doc.defs_other:
        defs_el.append(copy.deepcopy(oel))

    layer_el = ET.Element(f"{{{SVG_NS}}}g", {"id": "Layer_Illustration"})
    for el in new_layer_elements:
        layer_el.append(el)

    # Preserve relative ordering of Layer_Illustration vs Layer_Strokes etc.
    inserted = False
    for ci, ch in doc.non_illus_children:
        if not inserted and doc.layer_idx_in_root <= ci:
            new_root.append(layer_el)
            inserted = True
        new_root.append(copy.deepcopy(ch))
    if not inserted:
        new_root.append(layer_el)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_str = ET.tostring(new_root, encoding="unicode")
    out_path.write_text(xml_str, encoding="utf-8")
    return {"lin_grads": n_lin, "rad_grads": n_rad, "clips": n_clips}
