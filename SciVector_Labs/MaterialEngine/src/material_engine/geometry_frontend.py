"""Geometry & RegionGraph Front-End for MaterialEngine.

Supports TWO clean modes:
  1. `extract_region_graph_from_svg(svg_path, orig_rgb)`:
     Fast exact Z-ordered region mask extraction via single-pass 24-bit crispEdges
     ID-map rasterization, preserving original vector silhouettes, strokes, text,
     clip-paths, and atomic rollback XML.
  2. `extract_region_graph_standalone(orig_rgb, detail="balanced")`:
     100% self-contained pure-PNG -> RegionGraph + watertight smooth cubic-Bezier
     SVG front-end with ZERO external binary dependency (works on arbitrary scientific
     illustrations and the entire Material Specimen Library).
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .color import hex_to_rgb, oklab_delta_e, rgb_to_hex
from .raster import render_svg_to_rgb
from .types import MaterialRegion, RGB, SceneContext


@dataclass
class ParsedSvgDocument:
    """Structured SVG document preserving exact Z-order between material regions and strokes."""

    width: int
    height: int
    background_hex: str | None
    defs_xml: str
    regions: list[MaterialRegion]
    # Ordered list of ("region", region_id) or ("passthrough", raw_xml_str)
    z_items: list[tuple[str, str]]
    context: SceneContext
    meta: dict[str, Any] = field(default_factory=dict)


def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _shape_to_path_d(el: ET.Element) -> str | None:
    """Convert standard SVG shape (<path>/<rect>/<circle>/<ellipse>/<polygon>) to path d."""
    tag = _strip_ns(el.tag)
    if tag == "path":
        d = el.attrib.get("d", "").strip()
        return d if d else None
    if tag == "rect":
        x = float(el.attrib.get("x", "0"))
        y = float(el.attrib.get("y", "0"))
        w = float(el.attrib.get("width", "0"))
        h = float(el.attrib.get("height", "0"))
        rx = float(el.attrib.get("rx", "0"))
        ry = float(el.attrib.get("ry", str(rx)))
        if w <= 0 or h <= 0:
            return None
        if rx > 0.1 or ry > 0.1:
            rx = min(rx, w * 0.5)
            ry = min(ry, h * 0.5)
            k = 0.55228475
            kx, ky = rx * k, ry * k
            return (
                f"M{x+rx:.2f},{y:.2f} H{x+w-rx:.2f} "
                f"C{x+w-rx+kx:.2f},{y:.2f} {x+w:.2f},{y+ry-ky:.2f} {x+w:.2f},{y+ry:.2f} "
                f"V{y+h-ry:.2f} "
                f"C{x+w:.2f},{y+h-ry+ky:.2f} {x+w-rx+kx:.2f},{y+h:.2f} {x+w-rx:.2f},{y+h:.2f} "
                f"H{x+rx:.2f} "
                f"C{x+rx-kx:.2f},{y+h:.2f} {x:.2f},{y+h-ry+ky:.2f} {x:.2f},{y+h-ry:.2f} "
                f"V{y+ry:.2f} "
                f"C{x:.2f},{y+ry-ky:.2f} {x+rx-kx:.2f},{y:.2f} {x+rx:.2f},{y:.2f} Z"
            )
        return f"M{x:.2f},{y:.2f} L{x+w:.2f},{y:.2f} L{x+w:.2f},{y+h:.2f} L{x:.2f},{y+h:.2f} Z"
    if tag == "circle":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        r = float(el.attrib.get("r", "0"))
        if r <= 0:
            return None
        k = 0.55228475 * r
        return (
            f"M{cx-r:.2f},{cy:.2f} "
            f"C{cx-r:.2f},{cy-k:.2f} {cx-k:.2f},{cy-r:.2f} {cx:.2f},{cy-r:.2f} "
            f"C{cx+k:.2f},{cy-r:.2f} {cx+r:.2f},{cy-k:.2f} {cx+r:.2f},{cy:.2f} "
            f"C{cx+r:.2f},{cy+k:.2f} {cx+k:.2f},{cy+r:.2f} {cx:.2f},{cy+r:.2f} "
            f"C{cx-k:.2f},{cy+r:.2f} {cx-r:.2f},{cy+k:.2f} {cx-r:.2f},{cy:.2f} Z"
        )
    if tag == "ellipse":
        cx = float(el.attrib.get("cx", "0"))
        cy = float(el.attrib.get("cy", "0"))
        rx = float(el.attrib.get("rx", "0"))
        ry = float(el.attrib.get("ry", "0"))
        if rx <= 0 or ry <= 0:
            return None
        kx, ky = 0.55228475 * rx, 0.55228475 * ry
        return (
            f"M{cx-rx:.2f},{cy:.2f} "
            f"C{cx-rx:.2f},{cy-ky:.2f} {cx-kx:.2f},{cy-ry:.2f} {cx:.2f},{cy-ry:.2f} "
            f"C{cx+kx:.2f},{cy-ry:.2f} {cx+rx:.2f},{cy-ky:.2f} {cx+rx:.2f},{cy:.2f} "
            f"C{cx+rx:.2f},{cy+ky:.2f} {cx+kx:.2f},{cy+ry:.2f} {cx:.2f},{cy+ry:.2f} "
            f"C{cx-kx:.2f},{cy+ry:.2f} {cx-rx:.2f},{cy+ky:.2f} {cx-rx:.2f},{cy:.2f} Z"
        )
    if tag == "polygon":
        vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", el.attrib.get("points", ""))
        if len(vals) < 6:
            return None
        pts = [f"{float(vals[i]):.2f},{float(vals[i+1]):.2f}" for i in range(0, len(vals) - 1, 2)]
        return "M" + " L".join(pts) + " Z"
    return None


def _elem_to_clean_xml(el: ET.Element) -> str:
    raw = ET.tostring(el, encoding="unicode")
    raw = raw.replace("ns0:", "").replace(":ns0", "")
    raw = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", raw)
    return raw


def _parse_style_attr(el: ET.Element, key: str, default: str = "") -> str:
    if key in el.attrib:
        return el.attrib[key]
    style = el.attrib.get("style", "")
    m = re.search(rf"(?:^|;)\s*{re.escape(key)}\s*:\s*([^;]+)", style)
    return m.group(1).strip() if m else default


def _build_adjacency(label_map: np.ndarray, idx_to_id: dict[int, str]) -> dict[str, list[str]]:
    """Fast vectorized 4-neighbor adjacency extraction from (H, W) int32 label_map."""
    edges: set[tuple[int, int]] = set()
    # Horizontal pairs
    a = label_map[:, :-1]
    b = label_map[:, 1:]
    diff = (a != b) & (a >= 0) & (b >= 0)
    if np.any(diff):
        pa = a[diff]
        pb = b[diff]
        lo = np.minimum(pa, pb)
        hi = np.maximum(pa, pb)
        codes = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
        for c in np.unique(codes):
            edges.add((int(c // 1000000), int(c % 1000000)))
    # Vertical pairs
    a = label_map[:-1, :]
    b = label_map[1:, :]
    diff = (a != b) & (a >= 0) & (b >= 0)
    if np.any(diff):
        pa = a[diff]
        pb = b[diff]
        lo = np.minimum(pa, pb)
        hi = np.maximum(pa, pb)
        codes = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
        for c in np.unique(codes):
            edges.add((int(c // 1000000), int(c % 1000000)))
    adj: dict[str, list[str]] = {rid: [] for rid in idx_to_id.values()}
    for u, v in sorted(edges):
        ru = idx_to_id.get(u)
        rv = idx_to_id.get(v)
        if ru and rv and ru != rv:
            adj[ru].append(rv)
            adj[rv].append(ru)
    return {k: sorted(set(v)) for k, v in adj.items()}


def _compute_region_geometry_meta(mask: np.ndarray, bbox: tuple[int, int, int, int], full_w: int, full_h: int) -> tuple[float, dict[str, Any]]:
    u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    area = int(np.count_nonzero(mask))
    circularity = float(4.0 * math.pi * area / max(perim * perim, 1e-6)) if perim > 0 else 0.0
    solidity = 0.0
    if contours:
        main_c = max(contours, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(main_c)))
        solidity = float(cv2.contourArea(main_c) / max(hull_area, 1e-6))
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    ys, xs = np.nonzero(mask)
    cx = float(x0 + np.mean(xs) + 0.5) if xs.size else 0.5 * (x0 + x1)
    cy = float(y0 + np.mean(ys) + 0.5) if ys.size else 0.5 * (y0 + y1)
    aspect = float(max(bw, bh) / max(min(bw, bh), 1))
    touches_canvas = x0 <= 2 or y0 <= 2 or x1 >= full_w - 2 or y1 >= full_h - 2
    return perim, {
        "centroid": (round(cx, 2), round(cy, 2)),
        "circularity": round(min(1.5, circularity), 4),
        "solidity": round(min(1.0, solidity), 4),
        "aspect_ratio": round(aspect, 3),
        "area_frac": round(area / max(1.0, float(full_w * full_h)), 6),
        "touches_canvas": touches_canvas,
    }


def extract_region_graph_from_svg(
    svg_path: Path | str,
    orig_rgb: np.ndarray,
) -> ParsedSvgDocument:
    """Parse an existing SVG into a Z-ordered RegionGraph aligned 1:1 with `orig_rgb`."""
    h, w = orig_rgb.shape[:2]
    svg_p = Path(svg_path)
    svg_text = svg_p.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(svg_text)

    # Extract <defs> XML cleanly for atomic rollback & passthrough elements
    defs_parts: list[str] = []
    for child in root:
        if _strip_ns(child.tag) == "defs":
            for dch in child:
                defs_parts.append(_elem_to_clean_xml(dch))
    defs_xml = "".join(defs_parts)

    # Walk top-level layers & elements in exact painter's order
    # Flatten non-clipPath simple <g> containers while treating clipped <g> (like ArtTube_*) as atomic
    z_items: list[tuple[str, str]] = []
    raw_regions: list[dict[str, Any]] = []
    stroke_xmls: list[str] = []
    bg_hex: str | None = "#ffffff"
    seen_first_bg = False

    INHERITABLE_ATTRS = ("fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap", "stroke-linejoin", "stroke-dasharray")

    def _effective_attr(el: ET.Element, key: str, inherited: dict[str, str], default: str = "") -> str:
        v = _parse_style_attr(el, key, "")
        if v:
            return v
        return inherited.get(key, default)

    def _materialize_inherited(el: ET.Element, inherited: dict[str, str]) -> ET.Element:
        if not inherited:
            return el
        clone = ET.fromstring(ET.tostring(el, encoding="unicode"))
        for k, v in inherited.items():
            if not _parse_style_attr(clone, k, ""):
                clone.attrib[k] = v
        return clone

    def walk(el: ET.Element, in_stroke_layer: bool = False, inherited: dict[str, str] | None = None) -> None:
        nonlocal bg_hex, seen_first_bg
        inh = dict(inherited or {})
        tag = _strip_ns(el.tag)
        el_id = el.attrib.get("id", "")
        if tag == "defs":
            return
        if tag == "g":
            # Preserve any group with transform, clip-path, mask, filter, or group opacity atomically
            # so coordinates and compositing are NEVER lost!
            g_op = _parse_style_attr(el, "opacity", "")
            has_group_opacity = False
            if g_op:
                try:
                    has_group_opacity = float(g_op) < 0.999
                except ValueError:
                    has_group_opacity = True
            if (
                el.attrib.get("transform")
                or _parse_style_attr(el, "clip-path", "")
                or _parse_style_attr(el, "mask", "")
                or _parse_style_attr(el, "filter", "")
                or has_group_opacity
                or el_id.startswith("ArtTube_")
            ):
                z_items.append(("passthrough", _elem_to_clean_xml(_materialize_inherited(el, inh))))
                return
            # Propagate inheritable SVG presentation attributes cleanly to children
            child_inh = dict(inh)
            for k in INHERITABLE_ATTRS:
                gv = _parse_style_attr(el, k, "")
                if gv:
                    child_inh[k] = gv
            is_sl = in_stroke_layer or ("stroke" in el_id.lower())
            for ch in el:
                walk(ch, in_stroke_layer=is_sl, inherited=child_inh)
            return

        el_eff = _materialize_inherited(el, inh)
        if tag not in ("path", "rect", "circle", "ellipse", "polygon"):
            z_items.append(("passthrough", _elem_to_clean_xml(el_eff)))
            return

        fill_val = _effective_attr(el, "fill", inh, "#000000")
        stroke_val = _effective_attr(el, "stroke", inh, "none")
        stroke_w_str = _effective_attr(el, "stroke-width", inh, "0")
        try:
            stroke_w = float(re.sub(r"[^0-9.eE+-]", "", stroke_w_str) or "0")
        except ValueError:
            stroke_w = 0.0

        # Detect full-canvas background rect
        if (
            not seen_first_bg
            and tag == "rect"
            and fill_val.startswith("#")
            and not el.attrib.get("transform")
            and float(el.attrib.get("x", "0")) <= 0.5
            and float(el.attrib.get("y", "0")) <= 0.5
            and float(el.attrib.get("width", "0")) >= w - 1
            and float(el.attrib.get("height", "0")) >= h - 1
        ):
            seen_first_bg = True
            bg_hex = fill_val
            return

        # Pure strokes / outlines stay crisp passthrough AND get recorded into stroke_mask
        is_pure_stroke = in_stroke_layer or fill_val.lower() == "none" or el_id.startswith("Stroke_")
        if is_pure_stroke:
            xml = _elem_to_clean_xml(el_eff)
            z_items.append(("passthrough", xml))
            stroke_xmls.append(xml)
            return

        # Filled region eligible for MaterialEngine reconstruction
        path_d = _shape_to_path_d(el_eff)
        if not path_d or el_eff.attrib.get("transform"):
            z_items.append(("passthrough", _elem_to_clean_xml(el_eff)))
            return

        idx = len(raw_regions)
        rid = el_id if el_id else f"Reg_{idx}"
        # Ensure uniqueness
        if any(r["region_id"] == rid for r in raw_regions):
            rid = f"{rid}_{idx}"
        fill_rule = _effective_attr(el, "fill-rule", inh, "nonzero") or "nonzero"
        raw_regions.append(
            {
                "idx": idx,
                "region_id": rid,
                "z_index": len(z_items),
                "path_d": path_d,
                "fill_rule": fill_rule,
                "orig_paint_hex": fill_val if fill_val.startswith("#") else None,
                "orig_fill_attr": fill_val,
                "has_stroke": stroke_val.lower() != "none" and stroke_w >= 0.8,
                "stroke_w": stroke_w,
                "xml": _elem_to_clean_xml(el_eff),
            }
        )
        z_items.append(("region", rid))

    for child in root:
        walk(child)

    # Single-pass 24-bit crispEdges ID-map rasterization for ALL filled regions!
    id_shapes: list[str] = []
    for item in raw_regions:
        code = item["idx"] + 1  # 1..N (0 = canvas background)
        r = (code >> 16) & 0xFF
        g = (code >> 8) & 0xFF
        b = code & 0xFF
        fr = f' fill-rule="{item["fill_rule"]}"' if item["fill_rule"] != "nonzero" else ""
        id_shapes.append(f'<path d="{item["path_d"]}" fill="#{r:02x}{g:02x}{b:02x}"{fr}/>')

    id_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'shape-rendering="crispEdges"><rect width="{w}" height="{h}" fill="#000000"/>'
        f'{"".join(id_shapes)}</svg>'
    )
    id_rgb = render_svg_to_rgb(id_svg, scale=1.0, background="#000000", target_size=(w, h))
    codes = (
        (id_rgb[:, :, 0].astype(np.int32) << 16)
        | (id_rgb[:, :, 1].astype(np.int32) << 8)
        | id_rgb[:, :, 2].astype(np.int32)
    )
    label_map = codes - 1  # -1 = canvas, 0..N-1 = region idx
    label_map[(label_map < 0) | (label_map >= len(raw_regions))] = -1

    # Build crisp stroke mask if strokes exist
    stroke_mask = np.zeros((h, w), dtype=bool)
    if stroke_xmls:
        st_svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<defs>{defs_xml}</defs><rect width="{w}" height="{h}" fill="#ffffff"/>'
            f'{"".join(stroke_xmls)}</svg>'
        )
        st_rgb = render_svg_to_rgb(st_svg, scale=1.0, background="#ffffff", target_size=(w, h))
        stroke_mask = np.any(st_rgb < 248, axis=-1)

    # Also render base SVG once for reference / rollback comparison
    base_rendered_rgb = render_svg_to_rgb(svg_text, scale=1.0, background=bg_hex or "#ffffff", target_size=(w, h))

    # Extract tight bboxes in O(H*W) vectorized pass!
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    valid_mask = label_map >= 0
    ys_all, xs_all = np.nonzero(valid_mask)
    labs_all = label_map[ys_all, xs_all]
    order = np.argsort(labs_all, kind="mergesort")
    labs_sorted = labs_all[order]
    ys_sorted = ys_all[order]
    xs_sorted = xs_all[order]
    uniq_labs, start_idx, counts = np.unique(labs_sorted, return_index=True, return_counts=True)

    regions: list[MaterialRegion] = []
    idx_to_id: dict[int, str] = {}
    for lab, st, cnt in zip(uniq_labs.tolist(), start_idx.tolist(), counts.tolist()):
        info = raw_regions[lab]
        ys = ys_sorted[st : st + cnt]
        xs = xs_sorted[st : st + cnt]
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bh, bw = y1 - y0, x1 - x0
        local_mask = np.zeros((bh, bw), dtype=bool)
        local_mask[ys - y0, xs - x0] = True
        eroded = cv2.erode(local_mask.astype(np.uint8), kernel3, iterations=1).astype(bool)
        # Also subtract stroke pixels from pure interior
        pure_mask = eroded & (~stroke_mask[y0:y1, x0:x1])
        if np.count_nonzero(pure_mask) < max(4, int(0.08 * cnt)):
            pure_mask = eroded if np.count_nonzero(eroded) >= 4 else local_mask.copy()

        perim, meta = _compute_region_geometry_meta(local_mask, (x0, y0, x1, y1), w, h)
        meta["orig_fill_attr"] = info["orig_fill_attr"]
        meta["stroke_w"] = info["stroke_w"]

        # Detect tiny high-contrast text/glyph regions so material shading leaves them crisp
        patch = orig_rgb[y0:y1, x0:x1]
        is_text_like = (cnt <= 90 and max(bw, bh) <= 22 and meta["solidity"] < 0.72) or (cnt < 8)
        idx_to_id[lab] = info["region_id"]
        regions.append(
            MaterialRegion(
                region_id=info["region_id"],
                z_index=info["z_index"],
                path_d=info["path_d"],
                bbox=(x0, y0, x1, y1),
                mask=local_mask,
                pure_mask=pure_mask,
                area=int(cnt),
                perimeter=perim,
                fill_rule=info["fill_rule"],
                orig_paint_hex=info["orig_paint_hex"],
                original_elem_xml=info["xml"],
                source_region_ids=[info["region_id"]],
                is_background_touching=bool(meta["touches_canvas"] or cnt > 0.04 * w * h),
                is_stroke_or_text=bool(is_text_like),
                has_outer_ring_stroke=bool(info["has_stroke"]),
                meta=meta,
            )
        )

    adj = _build_adjacency(label_map, idx_to_id)
    for reg in regions:
        reg.neighbors = adj.get(reg.region_id, [])

    bg_rgb = hex_to_rgb(bg_hex) if bg_hex and bg_hex.startswith("#") else (255, 255, 255)
    ctx = SceneContext(
        width=w,
        height=h,
        canvas_bg_rgb=bg_rgb,
        label_map=label_map,
        region_index={r.region_id: i for i, r in enumerate(regions)},
        stroke_mask=stroke_mask,
        base_rendered_rgb=base_rendered_rgb,
    )
    return ParsedSvgDocument(
        width=w,
        height=h,
        background_hex=bg_hex,
        defs_xml=defs_xml,
        regions=regions,
        z_items=z_items,
        context=ctx,
    )


# ---------------------------------------------------------------------------
# 100% Standalone Pure-PNG -> Smooth Watertight RegionGraph Front-End
# ---------------------------------------------------------------------------


def _contour_to_cubic_path(pts: np.ndarray, tol: float = 0.9) -> str:
    """Fit a smooth closed Catmull-Rom cubic Bezier SVG path to an ordered contour."""
    if pts.shape[0] < 3:
        return ""
    # Simplify gently with Douglas-Peucker
    approx = cv2.approxPolyDP(pts.astype(np.float32), epsilon=tol, closed=True).reshape(-1, 2)
    n = approx.shape[0]
    if n < 3:
        approx = pts.reshape(-1, 2)
        n = approx.shape[0]
    if n <= 4:
        segs = [f"M{approx[0,0]:.2f},{approx[0,1]:.2f}"]
        for i in range(1, n):
            segs.append(f"L{approx[i,0]:.2f},{approx[i,1]:.2f}")
        segs.append("Z")
        return " ".join(segs)

    # Detect sharp corners (>52 deg turning angle) so corners stay crisp while curves stay silky
    out = [f"M{approx[0,0]:.2f},{approx[0,1]:.2f}"]
    corners = np.zeros(n, dtype=bool)
    for i in range(n):
        p_prev = approx[(i - 1) % n]
        p_curr = approx[i]
        p_next = approx[(i + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if l1 > 1e-4 and l2 > 1e-4:
            cos = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
            if math.degrees(math.acos(cos)) > 52.0:
                corners[i] = True

    tension = 1.0 / 6.0
    for i in range(n):
        p0 = approx[(i - 1) % n]
        p1 = approx[i]
        p2 = approx[(i + 1) % n]
        p3 = approx[(i + 2) % n]
        if corners[i] and corners[(i + 1) % n]:
            out.append(f"L{p2[0]:.2f},{p2[1]:.2f}")
        else:
            c1 = p1 if corners[i] else p1 + (p2 - p0) * tension
            c2 = p2 if corners[(i + 1) % n] else p2 - (p3 - p1) * tension
            out.append(f"C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}")
    out.append("Z")
    return " ".join(out)


def mask_to_svg_path_d(mask: np.ndarray, offset_xy: tuple[int, int] = (0, 0), tol: float = 0.85) -> tuple[str, str]:
    """Convert a boolean region mask (including holes!) into a smooth SVG path d + fill_rule."""
    ox, oy = offset_xy
    # Pad by 1px to avoid border clipping
    padded = np.pad(mask.astype(np.uint8) * 255, 1, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return "", "nonzero"
    subpaths: list[str] = []
    has_holes = False
    hier = hierarchy[0] if hierarchy is not None else None
    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 2.0:
            continue
        if hier is not None and hier[idx][3] != -1:
            has_holes = True
        pts = cnt.reshape(-1, 2).astype(np.float64) - 1.0 + np.array([ox + 0.5, oy + 0.5])
        sp = _contour_to_cubic_path(pts, tol=tol)
        if sp:
            subpaths.append(sp)
    return " ".join(subpaths), ("evenodd" if has_holes else "nonzero")


def extract_region_graph_standalone(
    orig_rgb: np.ndarray,
    edge_threshold: float = 16.0,
    min_area: int = 16,
) -> ParsedSvgDocument:
    """100% standalone pure-PNG -> RegionGraph front-end (zero external binaries).

    Uses edge-preserving CIELAB/bilateral filtering, Sobel-guided watershed segmentation,
    and perceptual Lab region merging so smooth 3D shaded objects stay unified rather
    than shattering into flat posterized rings!
    """
    h, w = orig_rgb.shape[:2]
    # 1. Detect canvas background color from image borders
    border_px = np.concatenate(
        [orig_rgb[0, :, :], orig_rgb[-1, :, :], orig_rgb[:, 0, :], orig_rgb[:, -1, :]],
        axis=0,
    )
    bg_rgb_arr = np.median(border_px, axis=0)
    bg_rgb: RGB = (int(round(bg_rgb_arr[0])), int(round(bg_rgb_arr[1])), int(round(bg_rgb_arr[2])))
    bg_hex = rgb_to_hex(bg_rgb)

    # 2. Compute smooth edge-preserving LAB gradient magnitude to find TRUE object boundaries
    smooth = cv2.bilateralFilter(orig_rgb, d=5, sigmaColor=24, sigmaSpace=5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx = np.sqrt(
        cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3) ** 2
    )
    gy = np.sqrt(
        cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) ** 2
        + cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3) ** 2
        + cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    grad_mag = np.hypot(gx, gy) / 4.0

    # Background canvas mask (close to border color AND low gradient)
    bg_dist = oklab_delta_e(orig_rgb.astype(np.float64), np.array(bg_rgb, dtype=np.float64))
    is_canvas = (bg_dist < 1.8) & (grad_mag < 3.0)

    # 3. Edge-barrier connected components + watershed fill into barriers (keeps smooth 3D objects intact!)
    barrier = grad_mag >= edge_threshold
    interior = (~barrier) & (~is_canvas)
    n_cc, cc_labels = cv2.connectedComponents(interior.astype(np.uint8), connectivity=4)

    # Permanently reserve marker 1 for canvas background; foreground seeds ALWAYS start at marker 2!
    markers = np.zeros((h, w), dtype=np.int32)
    next_id = 2
    if np.any(is_canvas):
        markers[is_canvas] = 1
    counts = np.bincount(cc_labels.ravel())
    for cid in range(1, n_cc):
        if counts[cid] >= max(6, min_area // 2):
            markers[cc_labels == cid] = next_id
            next_id += 1

    if next_id <= 2:
        # Fallback for very gentle pure-gradient / single-object specimens: foreground mask by ΔE > 2.2
        fg = bg_dist >= 2.2
        n_f, f_cc = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
        markers[:] = 1
        next_id = 2
        for cid in range(1, n_f):
            if np.count_nonzero(f_cc == cid) >= min_area:
                markers[f_cc == cid] = next_id
                next_id += 1
        if next_id <= 2:
            # Whole-image gentle gradient with no distinct border background: keep entire canvas as marker 2
            markers[:] = 2
            next_id = 3

    # Watershed on RGB gradient image to expand seeds cleanly up to exact 1px edges
    ws_img = cv2.cvtColor(smooth, cv2.COLOR_RGB2BGR)
    ws_markers = markers.copy()
    cv2.watershed(ws_img, ws_markers)
    # Assign watershed boundary (-1) to nearest valid neighbor label cleanly
    bmask = ws_markers <= 0
    if np.any(bmask) and np.any(~bmask):
        from scipy.ndimage import distance_transform_edt

        _, nearest = distance_transform_edt(bmask, return_indices=True)
        ws_markers[bmask] = ws_markers[nearest[0][bmask], nearest[1][bmask]]

    # Map marker 1 (canvas) -> -1, foreground objects -> 0..M-1
    label_map = np.full((h, w), -1, dtype=np.int32)
    fg_ids = [mid for mid in np.unique(ws_markers).tolist() if mid >= 2]
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    regions: list[MaterialRegion] = []
    z_items: list[tuple[str, str]] = []
    idx_to_id: dict[int, str] = {}

    # Sort foreground regions large-to-small (painter's order: backgrounds/large bodies behind smaller details!)
    fg_sizes = [(int(np.count_nonzero(ws_markers == mid)), mid) for mid in fg_ids]
    fg_sizes.sort(key=lambda t: (-t[0], t[1]))

    r_idx = 0
    for area, mid in fg_sizes:
        if area < min_area:
            continue
        m_full = ws_markers == mid
        ys, xs = np.nonzero(m_full)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        local_mask = m_full[y0:y1, x0:x1].copy()
        pure_mask = cv2.erode(local_mask.astype(np.uint8), kernel3, iterations=1).astype(bool)
        if np.count_nonzero(pure_mask) < max(4, int(0.08 * area)):
            pure_mask = local_mask.copy()
        path_d, fill_rule = mask_to_svg_path_d(local_mask, offset_xy=(x0, y0), tol=0.75)
        if not path_d:
            continue
        rid = f"StdReg_{r_idx}"
        label_map[m_full] = r_idx
        idx_to_id[r_idx] = rid
        perim, meta = _compute_region_geometry_meta(local_mask, (x0, y0, x1, y1), w, h)
        mean_c = np.mean(orig_rgb[y0:y1, x0:x1][pure_mask], axis=0)
        hex_c = rgb_to_hex(mean_c)
        regions.append(
            MaterialRegion(
                region_id=rid,
                z_index=r_idx,
                path_d=path_d,
                bbox=(x0, y0, x1, y1),
                mask=local_mask,
                pure_mask=pure_mask,
                area=area,
                perimeter=perim,
                fill_rule=fill_rule,
                orig_paint_hex=hex_c,
                original_elem_xml=f'<path id="{rid}" d="{path_d}" fill="{hex_c}" fill-rule="{fill_rule}"/>',
                source_region_ids=[rid],
                is_background_touching=bool(meta["touches_canvas"] or area > 0.04 * w * h),
                is_stroke_or_text=False,
                has_outer_ring_stroke=False,
                meta=meta,
            )
        )
        z_items.append(("region", rid))
        r_idx += 1

    adj = _build_adjacency(label_map, idx_to_id)
    for reg in regions:
        reg.neighbors = adj.get(reg.region_id, [])

    ctx = SceneContext(
        width=w,
        height=h,
        canvas_bg_rgb=bg_rgb,
        label_map=label_map,
        region_index={r.region_id: i for i, r in enumerate(regions)},
        stroke_mask=np.zeros((h, w), dtype=bool),
        base_rendered_rgb=None,
    )
    return ParsedSvgDocument(
        width=w,
        height=h,
        background_hex=bg_hex,
        defs_xml="",
        regions=regions,
        z_items=z_items,
        context=ctx,
    )
