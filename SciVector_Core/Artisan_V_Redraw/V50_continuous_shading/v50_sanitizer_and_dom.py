#!/usr/bin/env python3
"""V50 Pre-Sanitizer, Layered SVG DOM Visibility Parser, & Upstream Artifact Auditor.

Provides:
  1. `sanitize_radial_focals_inplace(root, max_ratio=0.76)`:
     Mandatory pre-sanitizer clamping EVERY <radialGradient> focal into <= 0.76r
     (strictly below the safety thresholds of 0.78r and 0.80r).
  2. `build_layered_visibility_map(root, w, h)`:
     Full recursive painter's-order parser supporting arbitrary nested Illustrator
     <g> hierarchies (V46 Layer_Background/Layer_Base_Objects/Layer_Foreground_Occluders,
     Obj_* groups, Layer_Illustration, V49 semantic data-role groups, etc.) while
     preserving EVERY layer, group, and attribute intact.
  3. `audit_and_repair_upstream_artifacts(root, orig_rgb, base_rgb, maps_1x=None)`:
     Physics-grounded upstream shading defect detector & surgical repairer:
       - Highlight guard: detect and remove or soften unsupported
         high-opacity translucent radial highlight overlays where orig_rgb has no
         true bright specular core (ΔL < +10) or exceeds orig_p98 + 4.
       - Dark-center guard:
         (a) Flags dead-center dark-bull's-eye radial gradients on convex domes/nuclei
             for mandatory monotonic replacement.
         (b) Flags floating un-anchored dark-center radial gradients inside directional
             concave pores for mandatory rim-anchored AO
             replacement.
         (c) Removes floating dead-center dark shadow <ellipse> overlays sitting far
             from the occlusion boundary on convex domes or high-luminance cells.
  4. `prune_unused_defs(root)`:
     Transitive <defs> pruner guaranteeing clip_ok == True (0 orphaned/dangling clips).
  5. `render_svg_fast(svg_text, w, h)`:
     Persistent sharp/librsvg exact 1x renderer (bit-exact with shared_interface).
"""
from __future__ import annotations

import copy
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
A5_IFACE = A5_ROOT / "01_interface"
SCIVECTOR_LABS_ROOT = CORE_ROOT.parent / "SciVector_Labs"
ME_SRC = SCIVECTOR_LABS_ROOT / "MaterialEngine" / "src"

for _p in (str(CORE_ROOT), str(A5_IFACE), str(ME_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.topology_audit import parse_svg_path_subpaths  # noqa: E402
from shared_interface import (  # noqa: E402
    SVG_NS,
    XLINK_NS,
    render_svg_same_scale,
)

try:
    from material_engine.raster import render_svg_to_rgb as _me_render_svg_to_rgb
except Exception:
    _me_render_svg_to_rgb = None

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

V50_MAX_FOCAL_RATIO: float = 0.76  # Strictly <= 0.78r and <= 0.80r!
_URL_RE = re.compile(r"^url\(#([^)\s]+)\)$", re.IGNORECASE)
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def local_tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1] if "}" in el.tag else el.tag


def fmt_num(v: float, dec: int = 2) -> str:
    s = f"{float(v):.{dec}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def parse_hex_rgb(col: str | None) -> tuple[int, int, int] | None:
    if not col:
        return None
    m = _HEX_RE.match(col.strip())
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    r = max(0, min(255, int(round(float(rgb[0])))))
    g = max(0, min(255, int(round(float(rgb[1])))))
    b = max(0, min(255, int(round(float(rgb[2])))))
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_luma_arr(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def rgb_luma_scalar(c: tuple[int, int, int] | np.ndarray) -> float:
    return float(0.299 * float(c[0]) + 0.587 * float(c[1]) + 0.114 * float(c[2]))


def _parse_svg_coord(val: str | None, default: float) -> tuple[float, bool]:
    if val is None or not str(val).strip():
        return default, True
    s = str(val).strip()
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0, True
        except ValueError:
            return default, True
    s_num = re.sub(r"[a-zA-Z]+$", "", s)
    try:
        return float(s_num), False
    except ValueError:
        return default, False


def parse_grad_stops(grad_el: ET.Element) -> list[tuple[float, tuple[int, int, int], float]]:
    """Parse <stop> children of a gradient into sorted [(offset, (r,g,b), opacity)]."""
    out: list[tuple[float, tuple[int, int, int], float]] = []
    for ch in grad_el:
        if local_tag(ch) != "stop":
            continue
        off_s = (ch.attrib.get("offset") or "0").strip()
        if off_s.endswith("%"):
            try:
                off = float(off_s[:-1]) / 100.0
            except ValueError:
                off = 0.0
        else:
            try:
                off = float(off_s)
            except ValueError:
                off = 0.0
        off = max(0.0, min(1.0, off))
        col = parse_hex_rgb(ch.attrib.get("stop-color"))
        if col is None:
            # Handle style="stop-color:#...;stop-opacity:..."
            st = ch.attrib.get("style") or ""
            mc = re.search(r"stop-color\s*:\s*(#[0-9a-fA-F]{3,6})", st)
            col = parse_hex_rgb(mc.group(1)) if mc else (128, 128, 128)
        op_s = ch.attrib.get("stop-opacity")
        if op_s is None:
            st = ch.attrib.get("style") or ""
            mo = re.search(r"stop-opacity\s*:\s*([0-9.eE+-]+)", st)
            op = float(mo.group(1)) if mo else 1.0
        else:
            try:
                op = float(op_s)
            except ValueError:
                op = 1.0
        op = max(0.0, min(1.0, op))
        out.append((off, col, op))
    out.sort(key=lambda x: x[0])
    return out


# ---------------------------------------------------------------------------
# Exact Fast 1x SVG Renderer (Bit-exact with shared_interface)
# ---------------------------------------------------------------------------
def render_svg_fast(svg_text: str, w: int, h: int, background: str = "#ffffff") -> tuple[np.ndarray, str]:
    """Render SVG text at exact 1x resolution via persistent sharp/librsvg daemon."""
    if _me_render_svg_to_rgb is not None:
        try:
            rgb = _me_render_svg_to_rgb(svg_text, scale=1.0, background=background, target_size=(w, h))
            if rgb.shape[:2] == (h, w):
                return np.ascontiguousarray(rgb, dtype=np.uint8), "librsvg_sharp_daemon"
            return (
                np.ascontiguousarray(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8),
                "librsvg_sharp_daemon",
            )
        except Exception:
            pass
    rgb = render_svg_same_scale(svg_text, w=w, h=h, scale=1.0, background=background)
    return np.ascontiguousarray(rgb, dtype=np.uint8), "shared_interface_resvg"


# ---------------------------------------------------------------------------
# 1. Mandatory Pre-Sanitizer: Clamp ALL Radial Focals <= 0.76r + Safe Radii
# ---------------------------------------------------------------------------
def sanitize_radial_focals_inplace(
    root: ET.Element,
    max_ratio: float = V50_MAX_FOCAL_RATIO,
) -> dict[str, Any]:
    """Clamp every <radialGradient> focal strictly inside `max_ratio * r` (<= 0.76r).

    Also fixes non-positive radii and preserves objectBoundingBox percentage units cleanly.
    """
    clamped_ids: list[str] = []
    max_before = 0.0
    max_after = 0.0
    rad_count = 0

    for el in root.iter():
        if local_tag(el) != "radialGradient":
            continue
        rad_count += 1
        gid = el.attrib.get("id", f"rad_{rad_count}")
        units = (el.attrib.get("gradientUnits") or "objectBoundingBox").strip()
        is_obb = units != "userSpaceOnUse"

        default_c = 0.5 if is_obb else 0.0
        default_r = 0.5 if is_obb else 1.0
        cx, cx_pct = _parse_svg_coord(el.attrib.get("cx"), default_c)
        cy, cy_pct = _parse_svg_coord(el.attrib.get("cy"), default_c)
        r, r_pct = _parse_svg_coord(el.attrib.get("r"), default_r)

        if r <= 1e-4:
            r = 0.5 if is_obb else 2.0
            el.set("r", f"{fmt_num(r * 100.0, 2)}%" if r_pct and is_obb else fmt_num(r, 3))
            clamped_ids.append(gid)

        fx_raw = el.attrib.get("fx")
        fy_raw = el.attrib.get("fy")
        if fx_raw is None and fy_raw is None:
            continue
        fx, fx_pct = _parse_svg_coord(fx_raw, cx)
        fy, fy_pct = _parse_svg_coord(fy_raw, cy)

        dx, dy = fx - cx, fy - cy
        dist = math.hypot(dx, dy)
        ratio = dist / max(r, 1e-9)
        max_before = max(max_before, ratio)

        if ratio > max_ratio:
            scale = (max_ratio * r) / max(dist, 1e-9)
            nfx = cx + dx * scale
            nfy = cy + dy * scale
            if is_obb and (fx_pct or cx_pct):
                el.set("fx", f"{fmt_num(nfx * 100.0, 2)}%")
            else:
                el.set("fx", fmt_num(nfx, 3))
            if is_obb and (fy_pct or cy_pct):
                el.set("fy", f"{fmt_num(nfy * 100.0, 2)}%")
            else:
                el.set("fy", fmt_num(nfy, 3))
            clamped_ids.append(gid)
            max_after = max(max_after, max_ratio)
        else:
            max_after = max(max_after, ratio)

    # Also ensure every <clipPath> child has fill="none" so topology/Illustrator never misparses clips
    for cp in root.iter():
        if local_tag(cp) == "clipPath":
            for ch in cp:
                if local_tag(ch) in ("path", "circle", "ellipse", "rect", "polygon"):
                    ch.set("fill", "none")

    return {
        "radial_grad_count": rad_count,
        "focals_clamped": len(clamped_ids),
        "clamped_ids": clamped_ids[:30],
        "max_ratio_before": round(max_before, 4),
        "max_ratio_after": round(max_after, 4),
    }


def ensure_unique_element_ids(root: ET.Element, prefix: str = "V50_El") -> int:
    """Guarantee every shape outside <defs> has a unique non-empty `id`."""
    seen: set[str] = set()
    for el in root.iter():
        eid = (el.attrib.get("id") or "").strip()
        if eid and local_tag(el) in ("defs", "linearGradient", "radialGradient", "clipPath", "stop", "g"):
            seen.add(eid)

    assigned = 0
    seq = 0

    def _walk(node: ET.Element) -> None:
        nonlocal assigned, seq
        tag = local_tag(node)
        if tag in ("defs", "clipPath"):
            return
        if tag in ("path", "circle", "ellipse", "rect", "polygon", "polyline", "line"):
            eid = (node.attrib.get("id") or "").strip()
            if not eid or eid in seen:
                while True:
                    seq += 1
                    cand = f"{prefix}_{seq}"
                    if cand not in seen:
                        break
                node.set("id", cand)
                seen.add(cand)
                assigned += 1
            else:
                seen.add(eid)
        for ch in node:
            _walk(ch)

    _walk(root)
    return assigned


def prune_unused_defs(root: ET.Element) -> dict[str, int]:
    """Transitively prune unreferenced <defs> gradients & clipPaths (guarantees clip_ok=True)."""
    defs = None
    for ch in root:
        if local_tag(ch) == "defs":
            defs = ch
            break
    if defs is None:
        return {"pruned_defs": 0}

    ref_re = re.compile(r"url\(#([^)\s]+)\)")
    defs_children = list(defs)
    defs_set = {el for d in defs_children for el in d.iter()}
    body_used: set[str] = set()

    for el in root.iter():
        if el is defs or el in defs_set:
            continue
        for k, v in el.attrib.items():
            for m in ref_re.findall(v):
                body_used.add(m)
            if k.endswith("href") and v.startswith("#"):
                body_used.add(v[1:])

    id_to_def = {d.attrib.get("id", ""): d for d in defs_children if d.attrib.get("id")}
    keep_ids: set[str] = set(body_used)
    frontier = list(body_used)
    while frontier:
        cur = frontier.pop()
        d_el = id_to_def.get(cur)
        if d_el is None:
            continue
        for sub in d_el.iter():
            for k, v in sub.attrib.items():
                for m in ref_re.findall(v):
                    if m not in keep_ids:
                        keep_ids.add(m)
                        frontier.append(m)
                if k.endswith("href") and v.startswith("#"):
                    tid = v[1:]
                    if tid not in keep_ids:
                        keep_ids.add(tid)
                        frontier.append(tid)

    pruned = 0
    for d in defs_children:
        did = d.attrib.get("id")
        if did and did not in keep_ids:
            defs.remove(d)
            pruned += 1
    return {"pruned_defs": pruned}


# ---------------------------------------------------------------------------
# 2. Recursive Layered SVG DOM Painter's-Order Visibility Parser
# ---------------------------------------------------------------------------
def _parse_simple_transform(tstr: str | None) -> tuple[float, float, float] | None:
    """Parse `rotate(deg cx cy)` into (deg, cx, cy) if present."""
    if not tstr:
        return None
    m = re.search(r"rotate\s*\(\s*([^)]+)\)", tstr)
    if not m:
        return None
    nums = [float(x) for x in _NUM_RE.findall(m.group(1))]
    if len(nums) == 1:
        return (nums[0], 0.0, 0.0)
    if len(nums) >= 3:
        return (nums[0], nums[1], nums[2])
    return None


def flatten_element_polys(el: ET.Element) -> list[np.ndarray]:
    """Flatten `<path>`, `<circle>`, `<ellipse>`, `<rect>`, `<polygon>` to 2D polylines."""
    tag = local_tag(el)
    if tag == "path":
        d = el.attrib.get("d", "")
        if not d:
            return []
        subpaths = parse_svg_path_subpaths(d)
        polys: list[np.ndarray] = []
        ts = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
        mt = 1.0 - ts
        for sp in subpaths:
            segs = sp.get("segments", [])
            if not segs:
                continue
            pts: list[tuple[float, float]] = [sp["start"]]
            for seg in segs:
                cmd = seg["cmd"]
                p0 = seg["p0"]
                p1 = seg["p1"]
                ctrl = seg.get("ctrl", [])
                if cmd == "C" and len(ctrl) == 2:
                    c1, c2 = ctrl[0], ctrl[1]
                    b0 = mt * mt * mt
                    b1 = 3.0 * mt * mt * ts
                    b2 = 3.0 * mt * ts * ts
                    b3 = ts * ts * ts
                    xs = b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p1[0]
                    ys = b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p1[1]
                    for x, y in zip(xs, ys):
                        pts.append((float(x), float(y)))
                elif cmd == "Q" and len(ctrl) == 1:
                    c1 = ctrl[0]
                    b0 = mt * mt
                    b1 = 2.0 * mt * ts
                    b2 = ts * ts
                    xs = b0 * p0[0] + b1 * c1[0] + b2 * p1[0]
                    ys = b0 * p0[1] + b1 * c1[1] + b2 * p1[1]
                    for x, y in zip(xs, ys):
                        pts.append((float(x), float(y)))
                else:
                    pts.append((float(p1[0]), float(p1[1])))
            if len(pts) >= 3:
                polys.append(np.asarray(pts, dtype=np.float64))
        return polys

    if tag == "circle":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        r = float(el.attrib.get("r", "0"))
        if r <= 0:
            return []
        th = np.linspace(0, 2.0 * math.pi, 36, endpoint=False)
        return [np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=-1)]

    if tag == "ellipse":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        rx = float(el.attrib.get("rx", "0"))
        ry = float(el.attrib.get("ry", "0"))
        if rx <= 0 or ry <= 0:
            return []
        th = np.linspace(0, 2.0 * math.pi, 36, endpoint=False)
        px = rx * np.cos(th)
        py = ry * np.sin(th)
        rot = _parse_simple_transform(el.attrib.get("transform"))
        if rot is not None:
            deg, rcx, rcy = rot
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            gx = cx + px - rcx
            gy = cy + py - rcy
            return [np.stack([rcx + gx * ca - gy * sa, rcy + gx * sa + gy * ca], axis=-1)]
        return [np.stack([cx + px, cy + py], axis=-1)]

    if tag == "rect":
        x = float(el.attrib.get("x", "0"))
        y = float(el.attrib.get("y", "0"))
        rw = float(el.attrib.get("width", "0"))
        rh = float(el.attrib.get("height", "0"))
        if rw <= 0 or rh <= 0:
            return []
        return [np.array([[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]], dtype=np.float64)]

    if tag == "polygon":
        nums = [float(x) for x in _NUM_RE.findall(el.attrib.get("points", ""))]
        if len(nums) >= 6:
            pts = np.asarray(nums[: (len(nums) // 2) * 2], dtype=np.float64).reshape(-1, 2)
            return [pts]
    return []


def rasterize_polys_mask(
    polys: list[np.ndarray],
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    fill_rule: str = "evenodd",
) -> np.ndarray:
    """Rasterize multi-subpath element mask (handling holes cleanly via XOR or nonzero)."""
    if len(polys) == 1:
        m = np.zeros((bh, bw), dtype=np.uint8)
        pts_i = np.round(polys[0] - np.array([[x0, y0]])).astype(np.int32)
        cv2.fillPoly(m, [pts_i], 1)
        return m > 0

    if fill_rule == "evenodd" or len(polys) > 1:
        local_mask = np.zeros((bh, bw), dtype=np.uint8)
        for poly in polys:
            pts_i = np.round(poly - np.array([[x0, y0]])).astype(np.int32)
            sub_m = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(sub_m, [pts_i], 1)
            local_mask ^= sub_m
        return local_mask > 0

    m = np.zeros((bh, bw), dtype=np.uint8)
    pts_list = [np.round(p - np.array([[x0, y0]])).astype(np.int32) for p in polys]
    cv2.fillPoly(m, pts_list, 1)
    return m > 0


@dataclass
class RegionInfo:
    """One fillable region in exact painter's order across ANY layered SVG."""

    reg_idx: int
    elem_id: str
    tag: str
    el: ET.Element
    parent_el: ET.Element
    bbox: tuple[int, int, int, int]
    has_holes: bool
    is_native: bool
    orig_fill: str
    fill_kind: str  # "solid" | "linear" | "radial"
    grad_id: str | None
    orig_stroke: str | None
    orig_stroke_width: str | None
    has_matching_antiseam: bool
    layer_id: str = ""
    group_id: str = ""
    role_hint: str = "other"
    mandatory_repair_reason: str | None = None
    has_existing_overlay: bool = False


def build_layered_visibility_map(
    root: ET.Element,
    w: int,
    h: int,
) -> tuple[np.ndarray, list[RegionInfo], dict[str, ET.Element]]:
    """Walk ANY layered SVG in exact painter's order to compute vis_id & RegionInfo list.

    Handles:
      - Flat `Layer_Illustration` + `Layer_Strokes`
      - V46 layered `Layer_Background`, `Layer_Base_Objects`, `Layer_Foreground_Occluders`
      - Nested `Obj_*` and `Obj_V45_*` groups
      - Clipped overlays (`<g clip-path="...">` or `clip-path="..."` on shape) marked as occluders (-2)
        while preserving parent-path ownership cleanly!
    """
    defs_by_id: dict[str, ET.Element] = {}
    for ch in root:
        if local_tag(ch) == "defs":
            for d in ch:
                did = d.attrib.get("id")
                if did:
                    defs_by_id[did] = d

    vis_id = np.full((h, w), -1, dtype=np.int32)
    regions: list[RegionInfo] = []
    # Track elements that have clipped overlays attached to them via <clipPath><use href="#eid"/>
    clipped_target_ids: set[str] = set()
    for d in defs_by_id.values():
        if local_tag(d) == "clipPath":
            for sub in d:
                if local_tag(sub) == "use":
                    href = sub.attrib.get("href") or sub.attrib.get(f"{{{XLINK_NS}}}href") or ""
                    if href.startswith("#"):
                        clipped_target_ids.add(href[1:])

    def _is_translucent_fill(fill_str: str, node: ET.Element) -> bool:
        try:
            if float(node.attrib.get("opacity", "1")) < 0.98:
                return True
            if float(node.attrib.get("fill-opacity", "1")) < 0.95:
                return True
        except ValueError:
            pass
        m = _URL_RE.match(fill_str)
        if m:
            g = defs_by_id.get(m.group(1))
            if g is not None:
                stops = parse_grad_stops(g)
                if stops and any(s[2] < 0.96 for s in stops):
                    return True
        return False

    def _paint_occluder_shape(node: ET.Element) -> None:
        tag = local_tag(node)
        if tag == "line":
            try:
                p1 = (int(round(float(node.attrib.get("x1", "0")))), int(round(float(node.attrib.get("y1", "0")))))
                p2 = (int(round(float(node.attrib.get("x2", "0")))), int(round(float(node.attrib.get("y2", "0")))))
                sw = max(1, int(math.ceil(float(node.attrib.get("stroke-width", "1.5")))))
                cv2.line(vis_id, p1, p2, -2, sw + 1)
            except ValueError:
                pass
            return
        polys = flatten_element_polys(node)
        if not polys:
            return
        fill = (node.attrib.get("fill") or "").strip().lower()
        stroke = (node.attrib.get("stroke") or "").strip().lower()
        if fill not in ("", "none", "transparent"):
            all_pts = np.concatenate(polys, axis=0)
            x0 = max(0, int(math.floor(float(all_pts[:, 0].min()))))
            y0 = max(0, int(math.floor(float(all_pts[:, 1].min()))))
            x1 = min(w, int(math.ceil(float(all_pts[:, 0].max()))) + 1)
            y1 = min(h, int(math.ceil(float(all_pts[:, 1].max()))) + 1)
            if x1 > x0 and y1 > y0:
                m = rasterize_polys_mask(polys, x0, y0, x1 - x0, y1 - y0)
                vis_id[y0:y1, x0:x1][m] = -2
        elif stroke not in ("", "none", "transparent"):
            try:
                sw = max(1, int(math.ceil(float(node.attrib.get("stroke-width", "1.5")))))
            except ValueError:
                sw = 2
            for poly in polys:
                cv2.polylines(vis_id, [np.round(poly).astype(np.int32)], isClosed=False, color=-2, thickness=sw + 1)

    def _walk(
        node: ET.Element,
        parent: ET.Element,
        in_strokes: bool,
        in_clipped: bool,
        in_transform: bool,
        layer_id: str,
        group_id: str,
        role_hint: str,
    ) -> None:
        tag = local_tag(node)
        if tag in ("defs", "clipPath", "metadata", "title", "desc"):
            return

        nid = (node.attrib.get("id") or "").strip()
        nid_lo = nid.lower()
        cur_layer = nid if (tag == "g" and nid.startswith("Layer_")) else layer_id
        cur_group = nid if (tag == "g" and nid.startswith("Obj_")) else group_id
        cur_role = node.attrib.get("data-role") or role_hint

        now_strokes = in_strokes or ("stroke" in nid_lo) or ("outline" in nid_lo)
        now_clipped = in_clipped or bool(node.attrib.get("clip-path"))
        now_transform = in_transform or bool(node.attrib.get("transform"))

        if tag == "g":
            for ch in list(node):
                _walk(ch, node, now_strokes, now_clipped, now_transform, cur_layer, cur_group, cur_role)
            return

        if tag == "line":
            _paint_occluder_shape(node)
            return

        if tag not in ("path", "circle", "ellipse", "rect", "polygon"):
            return

        # Skip full-canvas white backdrop rectangle
        if nid == "Canvas_Backdrop":
            return
        if tag == "rect":
            try:
                rw = float(node.attrib.get("width", "0"))
                rh = float(node.attrib.get("height", "0"))
                if rw >= w * 0.94 and rh >= h * 0.94:
                    return
            except ValueError:
                pass

        fill_str = (node.attrib.get("fill") or "").strip()
        if not fill_str or fill_str.lower() in ("none", "transparent"):
            _paint_occluder_shape(node)
            return

        is_trans = _is_translucent_fill(fill_str, node)

        # Clipped, transformed, stroke-layer, or translucent overlay shapes act as occluders (-2)
        # so they never contaminate underlying base-region gradient fitting!
        if now_strokes or now_clipped or now_transform or is_trans:
            _paint_occluder_shape(node)
            return

        polys = flatten_element_polys(node)
        if not polys:
            return

        all_pts = np.concatenate(polys, axis=0)
        x0 = max(0, int(math.floor(float(all_pts[:, 0].min()))) - 1)
        y0 = max(0, int(math.floor(float(all_pts[:, 1].min()))) - 1)
        x1 = min(w, int(math.ceil(float(all_pts[:, 0].max()))) + 2)
        y1 = min(h, int(math.ceil(float(all_pts[:, 1].max()))) + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return

        frule = (node.attrib.get("fill-rule") or "evenodd").strip().lower()
        m_bool = rasterize_polys_mask(polys, x0, y0, x1 - x0, y1 - y0, fill_rule=frule)
        if not np.any(m_bool):
            return

        fill_kind = "solid"
        grad_id = None
        m_url = _URL_RE.match(fill_str)
        if m_url:
            gid = m_url.group(1)
            g = defs_by_id.get(gid)
            if g is not None:
                gt = local_tag(g)
                if gt == "linearGradient":
                    fill_kind = "linear"
                    grad_id = gid
                elif gt == "radialGradient":
                    fill_kind = "radial"
                    grad_id = gid
                else:
                    _paint_occluder_shape(node)
                    return
            else:
                _paint_occluder_shape(node)
                return
        elif parse_hex_rgb(fill_str) is None:
            _paint_occluder_shape(node)
            return

        stroke_str = (node.attrib.get("stroke") or "").strip()
        sw_str = node.attrib.get("stroke-width")
        has_antiseam = False
        if stroke_str and stroke_str.lower() == fill_str.lower():
            try:
                if float(sw_str or "0.3") <= 0.65:
                    has_antiseam = True
            except ValueError:
                pass

        ridx = len(regions)
        vis_id[y0:y1, x0:x1][m_bool] = ridx
        # If shape carries a distinct visible stroke (not matching anti-seam hairline), mask its border as occluder
        if stroke_str and stroke_str.lower() not in ("none", "transparent") and (not has_antiseam):
            try:
                sw_vis = float(sw_str or "1.0")
            except ValueError:
                sw_vis = 1.0
            if sw_vis >= 0.65:
                thick = max(1, int(math.ceil(sw_vis)))
                for poly in polys:
                    cv2.polylines(vis_id, [np.round(poly).astype(np.int32)], isClosed=True, color=-2, thickness=thick)
        regions.append(
            RegionInfo(
                reg_idx=ridx,
                elem_id=nid or f"V50_R_{ridx}",
                tag=tag,
                el=node,
                parent_el=parent,
                bbox=(x0, y0, x1, y1),
                has_holes=len(polys) > 1,
                is_native=tag in ("circle", "ellipse"),
                orig_fill=fill_str,
                fill_kind=fill_kind,
                grad_id=grad_id,
                orig_stroke=stroke_str or None,
                orig_stroke_width=sw_str,
                has_matching_antiseam=has_antiseam,
                layer_id=cur_layer,
                group_id=cur_group,
                role_hint=cur_role,
                has_existing_overlay=(nid in clipped_target_ids),
            )
        )

    for ch in list(root):
        _walk(ch, root, False, False, False, "", "", "other")

    return vis_id, regions, defs_by_id


# ---------------------------------------------------------------------------
# 3. Upstream highlight and shadow audit
# ---------------------------------------------------------------------------
def audit_and_repair_upstream_artifacts(
    root: ET.Element,
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray,
    maps_1x: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit & surgically repair upstream V45/V47 shading defects before V50 synthesis.

    1. **Unsupported highlights**
       Inspects translucent radial highlight overlays (`<ellipse>`/`<circle>`/`<rect>`
       with `stop-opacity < 0.99`, e.g. `V45_RG_*` peak_opacity >= 0.45). If `orig_rgb`
       at the overlay footprint lacks a real bright core (`ΔL_orig < +10` vs surround) OR
       the overlay pushes rendered peak luminance above `orig_p98 + 4.0`, removes or
       softens the ghost orb cleanly!
    2. **Spurious dark centers**
       (a) Removes floating dead-center dark shadow `<ellipse>` overlays (`stop-opacity < 0.99`,
           dark tint) that sit away from boundaries on bright/convex objects.
       (b) Flags existing opaque `<radialGradient>` fills that form a dead-center dark pit
           on a convex dome (dark center, bright ring, dark rim)
           OR a floating un-anchored dark bull's-eye inside a directional concave bone pore
           and returns the affected regions for replacement
           with monotonic directional / rim-anchored gradients!
    """
    h, w = orig_rgb.shape[:2]
    defs_by_id: dict[str, ET.Element] = {}
    for ch in root:
        if local_tag(ch) == "defs":
            for d in ch:
                did = d.attrib.get("id")
                if did:
                    defs_by_id[did] = d

    parent_map = {c: par for par in root.iter() for c in par}
    orig_luma = rgb_luma_arr(orig_rgb.astype(np.float32))
    base_luma = rgb_luma_arr(base_rgb.astype(np.float32))

    removed_ghost_orbs: list[dict[str, Any]] = []
    softened_highlights: list[dict[str, Any]] = []
    removed_center_smudges: list[dict[str, Any]] = []

    # ---- Pass A: Audit translucent radial overlays (<ellipse> with stop-opacity < 0.99) ----
    # Snapshot list because we may remove nodes from their parents
    overlay_els: list[ET.Element] = []
    for el in root.iter():
        if local_tag(el) == "ellipse":
            f = (el.attrib.get("fill") or "").strip()
            m = _URL_RE.match(f)
            if m and m.group(1) in defs_by_id:
                g = defs_by_id[m.group(1)]
                if local_tag(g) == "radialGradient":
                    stops = parse_grad_stops(g)
                    if stops and any(s[2] < 0.98 for s in stops) and stops[-1][2] <= 0.05:
                        overlay_els.append(el)

    for el in overlay_els:
        gid = _URL_RE.match((el.attrib.get("fill") or "").strip()).group(1)  # type: ignore[union-attr]
        g = defs_by_id[gid]
        stops = parse_grad_stops(g)
        if not stops:
            continue
        peak_col = stops[0][1]
        peak_op = stops[0][2]
        peak_luma = rgb_luma_scalar(peak_col)

        polys = flatten_element_polys(el)
        if not polys:
            continue
        all_pts = np.concatenate(polys, axis=0)
        x0 = max(0, int(math.floor(float(all_pts[:, 0].min()))) - 4)
        y0 = max(0, int(math.floor(float(all_pts[:, 1].min()))) - 4)
        x1 = min(w, int(math.ceil(float(all_pts[:, 0].max()))) + 5)
        y1 = min(h, int(math.ceil(float(all_pts[:, 1].max()))) + 5)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        ov_mask = rasterize_polys_mask(polys, x0, y0, x1 - x0, y1 - y0)
        if int(ov_mask.sum()) < 4:
            continue

        # Surround ring (3px outside overlay within patch)
        dil = cv2.dilate(ov_mask.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        ring = dil & (~ov_mask)
        if int(ring.sum()) < 4:
            continue

        o_in = orig_luma[y0:y1, x0:x1][ov_mask]
        o_ring = orig_luma[y0:y1, x0:x1][ring]
        b_in = base_luma[y0:y1, x0:x1][ov_mask]

        orig_core_p85 = float(np.percentile(o_in, 85))
        orig_p98 = float(np.percentile(orig_luma[y0:y1, x0:x1][dil], 98))
        orig_ring_med = float(np.median(o_ring))
        orig_delta_l = orig_core_p85 - orig_ring_med
        ren_p95 = float(np.percentile(b_in, 95))

        is_highlight_ov = (peak_luma > orig_ring_med + 4.0) or (peak_op >= 0.45)

        if is_highlight_ov:
            # Check highlight support.
            # 1) Blown-out hotspot exceeding orig_p98 + 4.0 OR isolated bright orb where orig has no bright core (ΔL < +10)
            overbright = (ren_p95 > orig_p98 + 4.0) or (peak_luma > orig_p98 + 10.0 and peak_op >= 0.55)
            no_orig_specular = orig_delta_l < 10.0 and (ren_p95 - orig_core_p85 > 4.5)
            if overbright or no_orig_specular:
                par = parent_map.get(el)
                if par is not None:
                    # Remove ghost orb completely if unsupported in orig_rgb, else cap gently
                    if no_orig_specular or (ren_p95 > orig_p98 + 8.0):
                        par.remove(el)
                        # If parent is an empty <g clip-path="..."> wrapper, remove it too!
                        if local_tag(par) == "g" and len(par) == 0 and par.attrib.get("clip-path"):
                            gp = parent_map.get(par)
                            if gp is not None:
                                gp.remove(par)
                        removed_ghost_orbs.append(
                            {
                                "grad_id": gid,
                                "bbox": [x0, y0, x1, y1],
                                "orig_delta_l": round(orig_delta_l, 2),
                                "ren_p95": round(ren_p95, 2),
                                "orig_p98": round(orig_p98, 2),
                                "reason": "unsupported_ghost_orb" if no_orig_specular else "overbright_ceiling",
                            }
                        )
                    else:
                        # Cap opacity <= 0.48 and clamp stop color <= orig_p98 + 3
                        scale_a = min(1.0, 0.46 / max(peak_op, 1e-4))
                        for st_el in g:
                            if local_tag(st_el) != "stop":
                                continue
                            op_v = float(st_el.attrib.get("stop-opacity", "1"))
                            st_el.set("stop-opacity", fmt_num(op_v * scale_a, 3))
                            c = parse_hex_rgb(st_el.attrib.get("stop-color"))
                            if c is not None and rgb_luma_scalar(c) > orig_p98 + 3.0:
                                sc = (orig_p98 + 3.0) / max(rgb_luma_scalar(c), 1.0)
                                c_cl = tuple(int(round(max(0.0, min(255.0, ch * sc)))) for ch in c)
                                st_el.set("stop-color", rgb_to_hex(c_cl))
                        softened_highlights.append({"grad_id": gid, "scale_a": round(scale_a, 3)})
            elif peak_op > 0.54:
                # Even valid V45 highlights at 0.75 opacity are softened to silky <= 0.52 sheen if they overshoot orig!
                if ren_p95 > orig_core_p85 + 3.5:
                    scale_a = 0.50 / max(peak_op, 1e-4)
                    for st_el in g:
                        if local_tag(st_el) == "stop":
                            op_v = float(st_el.attrib.get("stop-opacity", "1"))
                            st_el.set("stop-opacity", fmt_num(op_v * scale_a, 3))
                    softened_highlights.append({"grad_id": gid, "scale_a": round(scale_a, 3)})
        else:
            # Check floating dark shadow overlays.
            orig_min_p15 = float(np.percentile(o_in, 15))
            ren_min_p15 = float(np.percentile(b_in, 15))
            # If shadow overlay makes center noticeably darker than orig_rgb OR sits on a bright smooth surface
            too_dark = (orig_min_p15 - ren_min_p15 > 4.5) or (orig_ring_med - orig_min_p15 < 6.0)
            if too_dark:
                par = parent_map.get(el)
                if par is not None:
                    par.remove(el)
                    if local_tag(par) == "g" and len(par) == 0 and par.attrib.get("clip-path"):
                        gp = parent_map.get(par)
                        if gp is not None:
                            gp.remove(par)
                    removed_center_smudges.append(
                        {
                            "grad_id": gid,
                            "bbox": [x0, y0, x1, y1],
                            "orig_min_p15": round(orig_min_p15, 2),
                            "ren_min_p15": round(ren_min_p15, 2),
                            "reason": "overdark_floating_shadow_overlay",
                        }
                    )

    if removed_ghost_orbs or removed_center_smudges:
        prune_unused_defs(root)

    # ---- Pass B: Flag opaque <radialGradient> dark-center pits & floating pore smudges ----
    vis_id, regions, defs_ref = build_layered_visibility_map(root, w=w, h=h)
    mandatory_repairs: dict[str, dict[str, Any]] = {}

    for reg in regions:
        if reg.fill_kind != "radial" or not reg.grad_id:
            continue
        g = defs_ref.get(reg.grad_id)
        if g is None:
            continue
        stops = parse_grad_stops(g)
        if len(stops) < 2:
            continue
        lumas = [rgb_luma_scalar(s[1]) for s in stops]
        l0 = lumas[0]
        l_max_out = max(lumas[1:])
        l_end = lumas[-1]

        # Check if radial gradient has a noticeably dark center (t=0 darker than outer stops by >= 10)
        if l_max_out - l0 < 10.0:
            continue

        x0, y0, x1, y1 = reg.bbox
        vis_m = vis_id[y0:y1, x0:x1] == reg.reg_idx
        area = int(vis_m.sum())
        if area < 20:
            continue

        units = (g.attrib.get("gradientUnits") or "objectBoundingBox").strip()
        if units == "userSpaceOnUse":
            cx, _ = _parse_svg_coord(g.attrib.get("cx"), 0.5 * (x0 + x1))
            cy, _ = _parse_svg_coord(g.attrib.get("cy"), 0.5 * (y0 + y1))
            r, _ = _parse_svg_coord(g.attrib.get("r"), 0.5 * max(x1 - x0, y1 - y0))
            fx, _ = _parse_svg_coord(g.attrib.get("fx"), cx)
            fy, _ = _parse_svg_coord(g.attrib.get("fy"), cy)
        else:
            cx_u, _ = _parse_svg_coord(g.attrib.get("cx"), 0.5)
            cy_u, _ = _parse_svg_coord(g.attrib.get("cy"), 0.5)
            r_u, _ = _parse_svg_coord(g.attrib.get("r"), 0.5)
            fx_u, _ = _parse_svg_coord(g.attrib.get("fx"), cx_u)
            fy_u, _ = _parse_svg_coord(g.attrib.get("fy"), cy_u)
            cx = x0 + cx_u * (x1 - x0)
            cy = y0 + cy_u * (y1 - y0)
            r = r_u * max(x1 - x0, y1 - y0)
            fx = x0 + fx_u * (x1 - x0)
            fy = y0 + fy_u * (y1 - y0)

        # Compute distance transform of visible region to check if dark center sits in the interior!
        dt = cv2.distanceTransform(vis_m.astype(np.uint8), cv2.DIST_L2, 3)
        max_dt = float(dt.max())
        if max_dt < 2.0:
            continue

        ix = int(round(fx - x0))
        iy = int(round(fy - y0))
        center_inside = (0 <= ix < (x1 - x0)) and (0 <= iy < (y1 - y0)) and bool(vis_m[iy, ix])
        center_dt = float(dt[iy, ix]) if center_inside else 0.0
        focal_offset_ratio = math.hypot(fx - cx, fy - cy) / max(r, 1e-4)

        # Check for a dark center, bright middle ring and dark rim.
        is_bullseye_non_mono = (l_max_out - l0 >= 12.0) and (l_max_out - l_end >= 5.0)

        # Check neural divergence if available (convex dome vs concave cavity)
        k_div = 0.0
        is_neural_cavity = False
        if maps_1x is not None and "normal" in maps_1x:
            nrm_p = maps_1x["normal"][y0:y1, x0:x1]
            dnx = cv2.Sobel(nrm_p[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
            dny = cv2.Sobel(nrm_p[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) / 8.0
            k_div = float(np.mean((dnx + dny)[vis_m]))
            mat_p = maps_1x["material"][y0:y1, x0:x1][vis_m]
            is_neural_cavity = (int(np.sum(mat_p == 6)) > 0.35 * area) or (k_div < -0.015)

        # Check orig_rgb spatial luminance distribution inside this region:
        # Where are the darkest 20% pixels of orig_rgb located? Near the rim or dead center?
        o_vals = orig_luma[y0:y1, x0:x1][vis_m]
        ys_m, xs_m = np.nonzero(vis_m)
        dark_thr = float(np.percentile(o_vals, 20))
        dark_mask = o_vals <= dark_thr + 0.5
        dark_dt_mean = float(np.mean(dt[ys_m[dark_mask], xs_m[dark_mask]])) if np.any(dark_mask) else max_dt
        # Linear plane R^2 of orig_luma -> high R^2 means directional lighting (rim-to-rim), NOT centered bull's-eye!
        A_lin = np.stack([xs_m.astype(np.float64), ys_m.astype(np.float64), np.ones(xs_m.size)], axis=-1)
        coef, _, _, _ = np.linalg.lstsq(A_lin, o_vals.astype(np.float64), rcond=None)
        pred_lin = A_lin @ coef
        ss_tot = float(np.sum((o_vals - np.mean(o_vals)) ** 2)) + 1e-6
        r2_lin = 1.0 - float(np.sum((o_vals - pred_lin) ** 2)) / ss_tot

        # Check for an unshifted concentric dark plateau:
        # focal_offset_ratio == 0, flat dark disc at t=0..0.2 radiating into a blurry round smudge!)
        has_dark_core_plateau = (
            len(stops) >= 3
            and stops[1][0] >= 0.14
            and abs(lumas[1] - lumas[0]) <= 2.5
            and (l_end - l0 >= 18.0)
        )

        # A non-monotonic dark center surrounded by a bright ring.
        # ALWAYS an artifact (even inside cavities, true AO is monotonic dark -> bright, never bull's-eye!)
        if center_inside and center_dt >= 0.35 * max_dt:
            if is_bullseye_non_mono:
                mandatory_repairs[reg.elem_id] = {
                    "reason": "radial_artifact_dead_center_dark_pit",
                    "grad_id": reg.grad_id,
                    "l0": round(l0, 1),
                    "l_max_out": round(l_max_out, 1),
                    "l_end": round(l_end, 1),
                    "center_dt_ratio": round(center_dt / max_dt, 3),
                    "r2_lin": round(r2_lin, 3),
                }
            # A dark circle floating inside a directionally shaded pore.
            elif focal_offset_ratio < 0.16 and (r2_lin >= 0.45 or dark_dt_mean < 0.58 * max_dt):
                gx_d = float(np.mean(xs_m[dark_mask])) + x0 + 0.5
                gy_d = float(np.mean(ys_m[dark_mask])) + y0 + 0.5
                shift = math.hypot(gx_d - fx, gy_d - fy)
                if shift >= max(1.8, 0.22 * max_dt) or r2_lin >= 0.52:
                    mandatory_repairs[reg.elem_id] = {
                        "reason": "cavity_artifact_floating_pore_dark_smudge",
                        "grad_id": reg.grad_id,
                        "l0": round(l0, 1),
                        "l_max_out": round(l_max_out, 1),
                        "focal_offset_ratio": round(focal_offset_ratio, 3),
                        "dark_shift_px": round(shift, 2),
                        "r2_lin": round(r2_lin, 3),
                    }
        # A flat central dark plateau within a directionally shaded pore.
        if (
            reg.elem_id not in mandatory_repairs
            and center_inside
            and focal_offset_ratio < 0.12
            and has_dark_core_plateau
            and r2_lin >= 0.48
        ):
            mandatory_repairs[reg.elem_id] = {
                "reason": "cavity_artifact_concentric_dark_plateau_smudge",
                "grad_id": reg.grad_id,
                "l0": round(l0, 1),
                "l_end": round(l_end, 1),
                "focal_offset_ratio": round(focal_offset_ratio, 3),
                "r2_lin": round(r2_lin, 3),
            }

    return {
        "removed_ghost_orbs": removed_ghost_orbs,
        "softened_highlights": softened_highlights,
        "removed_center_smudges": removed_center_smudges,
        "mandatory_repairs": mandatory_repairs,
    }
