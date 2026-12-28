"""Pure SVG 1.1 deterministic writer, parser utilities, and Adobe Illustrator compliance auditor."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any

from .color import rgb_to_hex
from .types import (
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    RadialGradientSpec,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
)

SVG_NS = "http://www.w3.org/2000/svg"


def _fmt(v: float, decimals: int = 3) -> str:
    if not math.isfinite(v):
        v = 0.0
    if abs(v) < 10 ** (-decimals):
        v = 0.0
    s = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _stops_xml(stops: tuple[GradientStop, ...]) -> str:
    ordered = sorted((s.clamped() for s in stops), key=lambda s: s.offset)
    parts: list[str] = []
    for st in ordered:
        attrs = [f'offset="{_fmt(st.offset, 4)}"', f'stop-color="{rgb_to_hex(st.color)}"']
        if st.opacity < 0.9995:
            attrs.append(f'stop-opacity="{_fmt(st.opacity, 4)}"')
        parts.append(f"<stop {' '.join(attrs)}/>")
    return "".join(parts)


class SvgDefsBuilder:
    """Deduplicating deterministic SVG <defs> registry (Illustrator-safe SVG 1.1)."""

    def __init__(self) -> None:
        self._defs: list[str] = []
        self._grad_key_to_id: dict[str, str] = {}
        self._clip_key_to_id: dict[str, str] = {}
        self._counter = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def register_paint(self, paint: SvgPaint | None) -> tuple[str, float | None]:
        """Register gradient if needed; return (svg_paint_attr_value, optional_opacity)."""
        if paint is None:
            return ("none", None)
        if isinstance(paint, SolidPaint):
            p = paint.clamped()
            return (rgb_to_hex(p.color), p.opacity if p.opacity < 0.9995 else None)
        if isinstance(paint, LinearGradientSpec):
            stops_s = _stops_xml(paint.stops)
            gt = f' gradientTransform="{paint.gradient_transform}"' if paint.gradient_transform else ""
            sm = f' spreadMethod="{paint.spread_method}"' if paint.spread_method != "pad" else ""
            key = (
                f"L|{_fmt(paint.x1,2)},{_fmt(paint.y1,2)},{_fmt(paint.x2,2)},{_fmt(paint.y2,2)}"
                f"|{gt}|{sm}|{stops_s}"
            )
            if key in self._grad_key_to_id:
                return (f"url(#{self._grad_key_to_id[key]})", None)
            gid = self._next_id("ME_LG")
            self._grad_key_to_id[key] = gid
            xml = (
                f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                f'x1="{_fmt(paint.x1,2)}" y1="{_fmt(paint.y1,2)}" '
                f'x2="{_fmt(paint.x2,2)}" y2="{_fmt(paint.y2,2)}"{gt}{sm}>'
                f"{stops_s}</linearGradient>"
            )
            self._defs.append(xml)
            return (f"url(#{gid})", None)
        if isinstance(paint, RadialGradientSpec):
            p = paint.clamped_focal(0.85)
            stops_s = _stops_xml(p.stops)
            gt = f' gradientTransform="{p.gradient_transform}"' if p.gradient_transform else ""
            sm = f' spreadMethod="{p.spread_method}"' if p.spread_method != "pad" else ""
            key = (
                f"R|{_fmt(p.cx,2)},{_fmt(p.cy,2)},{_fmt(p.r,2)},{_fmt(p.fx,2)},{_fmt(p.fy,2)}"
                f"|{gt}|{sm}|{stops_s}"
            )
            if key in self._grad_key_to_id:
                return (f"url(#{self._grad_key_to_id[key]})", None)
            gid = self._next_id("ME_RG")
            self._grad_key_to_id[key] = gid
            xml = (
                f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                f'cx="{_fmt(p.cx,2)}" cy="{_fmt(p.cy,2)}" r="{_fmt(p.r,2)}" '
                f'fx="{_fmt(p.fx,2)}" fy="{_fmt(p.fy,2)}"{gt}{sm}>'
                f"{stops_s}</radialGradient>"
            )
            self._defs.append(xml)
            return (f"url(#{gid})", None)
        raise TypeError(f"Unsupported paint type: {type(paint)}")

    def register_clip_path(self, path_d: str, fill_rule: str = "nonzero") -> str:
        key = f"{fill_rule}|{path_d}"
        if key in self._clip_key_to_id:
            return self._clip_key_to_id[key]
        cid = self._next_id("ME_CP")
        self._clip_key_to_id[key] = cid
        fr = f' clip-rule="{fill_rule}"' if fill_rule != "nonzero" else ""
        self._defs.append(f'<clipPath id="{cid}"><path d="{path_d}"{fr}/></clipPath>')
        return cid

    def render_defs(self) -> str:
        return "".join(self._defs)


def render_primitive_xml(prim: SvgPrimitive, defs: SvgDefsBuilder) -> str:
    attrs: list[str] = []
    for k in sorted(prim.attrs.keys()):
        attrs.append(f'{k}="{prim.attrs[k]}"')
    fill_val, fill_op = defs.register_paint(prim.fill)
    attrs.append(f'fill="{fill_val}"')
    if fill_op is not None and fill_val != "none":
        attrs.append(f'fill-opacity="{_fmt(fill_op, 4)}"')
    if prim.fill_rule != "nonzero" and fill_val != "none":
        attrs.append(f'fill-rule="{prim.fill_rule}"')
    if prim.stroke is not None and prim.stroke_width > 0.0:
        stroke_val, stroke_op = defs.register_paint(prim.stroke)
        attrs.append(f'stroke="{stroke_val}"')
        attrs.append(f'stroke-width="{_fmt(prim.stroke_width, 3)}"')
        if stroke_op is not None:
            attrs.append(f'stroke-opacity="{_fmt(stroke_op, 4)}"')
        if prim.stroke_linecap:
            attrs.append(f'stroke-linecap="{prim.stroke_linecap}"')
        if prim.stroke_linejoin:
            attrs.append(f'stroke-linejoin="{prim.stroke_linejoin}"')
        if prim.stroke_dasharray:
            attrs.append(f'stroke-dasharray="{prim.stroke_dasharray}"')
    if prim.opacity < 0.9995:
        attrs.append(f'opacity="{_fmt(prim.opacity, 4)}"')
    return f"<{prim.tag} {' '.join(attrs)}/>"


def render_candidate_xml(cand: MaterialCandidate, defs: SvgDefsBuilder) -> str:
    """Emit standard editable SVG 1.1 markup for one MaterialCandidate."""
    parts: list[str] = []
    has_overlays = len(cand.overlays) > 0
    has_extra = len(cand.extra_unclipped) > 0

    if not has_overlays and not has_extra and cand.base_fill is not None:
        base_prim = SvgPrimitive(
            tag="path",
            attrs={"id": f"ME_{cand.region_id}", "d": cand.clip_path_d},
            fill=cand.base_fill,
            fill_rule=cand.fill_rule,
            role="base",
        )
        return render_primitive_xml(base_prim, defs)

    parts.append(f'<g id="ME_{cand.region_id}" data-material="{cand.material_class.value}" data-track="{cand.track_id}">')
    if cand.base_fill is not None:
        base_prim = SvgPrimitive(
            tag="path",
            attrs={"d": cand.clip_path_d},
            fill=cand.base_fill,
            fill_rule=cand.fill_rule,
            role="base",
        )
        parts.append(render_primitive_xml(base_prim, defs))
    if has_overlays:
        cid = defs.register_clip_path(cand.clip_path_d, fill_rule=cand.fill_rule)
        parts.append(f'<g clip-path="url(#{cid})">')
        for ov in cand.overlays:
            parts.append(render_primitive_xml(ov, defs))
        parts.append("</g>")
    for ex in cand.extra_unclipped:
        parts.append(render_primitive_xml(ex, defs))
    parts.append("</g>")
    return "".join(parts)


def _extract_svg_viewport(root: ET.Element) -> tuple[float, float]:
    """Extract SVG viewport (width, height) from viewBox or width/height attributes."""
    vb = root.attrib.get("viewBox", "").strip()
    if vb:
        vals = [v for v in re.split(r"[\s,]+", vb) if v]
        if len(vals) == 4:
            try:
                vw, vh = float(vals[2]), float(vals[3])
                if vw > 0 and vh > 0:
                    return vw, vh
            except ValueError:
                pass
    w_s = re.sub(r"[^0-9.eE+-]", "", root.attrib.get("width", "") or "")
    h_s = re.sub(r"[^0-9.eE+-]", "", root.attrib.get("height", "") or "")
    try:
        vw = float(w_s) if w_s else 1.0
        vh = float(h_s) if h_s else 1.0
        if vw > 0 and vh > 0:
            return vw, vh
    except ValueError:
        pass
    return 1.0, 1.0


def _parse_svg_coord(val: str, axis_ref: float = 1.0) -> float:
    s = val.strip()
    if s.endswith("%"):
        return (float(s[:-1].strip()) / 100.0) * axis_ref
    return float(s)


def resolve_radial_gradient_geometry(
    el: ET.Element,
    id_map: dict[str, ET.Element] | None = None,
    viewport: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float]:
    """Resolve SVG 1.1 radialGradient (cx, cy, r, fx, fy) honoring units, viewport %, defaults (50%), and href inheritance."""
    chain: list[ET.Element] = []
    cur: ET.Element | None = el
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        href = ""
        for k, v in cur.attrib.items():
            if k.split("}")[-1] == "href":
                href = v.strip()
                break
        if href.startswith("#") and id_map and href[1:] in id_map:
            cur = id_map[href[1:]]
        else:
            break

    merged: dict[str, str] = {}
    for node in reversed(chain):
        for k in ("gradientUnits", "cx", "cy", "r", "fx", "fy"):
            if k in node.attrib and node.attrib[k].strip():
                merged[k] = node.attrib[k].strip()

    units = merged.get("gradientUnits", "objectBoundingBox")
    if units == "userSpaceOnUse" and viewport is not None:
        vw, vh = viewport
        ref_x = vw
        ref_y = vh
        # W3C SVG 1.1 §7.10 normalized viewport diagonal for radius percentages
        ref_r = math.hypot(vw, vh) / math.sqrt(2.0)
    else:
        ref_x = 1.0
        ref_y = 1.0
        ref_r = 1.0

    # Exact SVG 1.1 specification defaults: cx="50%", cy="50%", r="50%", fx=cx, fy=cy
    cx = _parse_svg_coord(merged.get("cx", "50%"), ref_x)
    cy = _parse_svg_coord(merged.get("cy", "50%"), ref_y)
    r = _parse_svg_coord(merged.get("r", "50%"), ref_r)
    fx = _parse_svg_coord(merged["fx"], ref_x) if "fx" in merged else cx
    fy = _parse_svg_coord(merged["fy"], ref_y) if "fy" in merged else cy
    return cx, cy, r, fx, fy


def _sanitize_and_prune_extra_defs(
    extra_defs_xml: str,
    body_text: str,
    viewport: tuple[float, float] | None = None,
) -> str:
    """Keep only referenced inherited <defs> entries and clamp any radialGradient focal <= 0.84*r."""
    if not extra_defs_xml.strip():
        return ""
    used_ids = set(re.findall(r"""url\(\s*['"]?#([^)'"\s]+)['"]?\s*\)""", body_text))
    # Also retain any IDs referenced transitively by kept defs (e.g. xlink:href)
    try:
        wrap = ET.fromstring(f"<defs>{extra_defs_xml}</defs>")
    except Exception:
        return extra_defs_xml
    id_map = {e.attrib["id"]: e for e in wrap.iter() if "id" in e.attrib}
    kept: list[str] = []
    # Transitive closure (for href/url references inside defs)
    changed = True
    while changed:
        changed = False
        for el in list(wrap):
            eid = el.attrib.get("id", "")
            if eid and eid in used_ids:
                txt = ET.tostring(el, encoding="unicode")
                for ref in re.findall(r"""(?:url\(\s*['"]?#|href\s*=\s*['"]#)([^)'"\s]+)""", txt):
                    if ref not in used_ids:
                        used_ids.add(ref)
                        changed = True
    for el in list(wrap):
        eid = el.attrib.get("id", "")
        if eid and eid not in used_ids:
            continue
        tag = el.tag.split("}")[-1]
        if tag == "radialGradient":
            try:
                cx, cy, r, fx, fy = resolve_radial_gradient_geometry(el, id_map, viewport=viewport)
                if all(math.isfinite(v) for v in (cx, cy, r, fx, fy)) and r > 0:
                    dist = math.hypot(fx - cx, fy - cy)
                    if dist > 0.84 * r and dist > 1e-6:
                        sc = (0.84 * r) / dist
                        el.attrib["cx"] = _fmt(cx, 4)
                        el.attrib["cy"] = _fmt(cy, 4)
                        el.attrib["r"] = _fmt(r, 4)
                        el.attrib["fx"] = _fmt(cx + (fx - cx) * sc, 4)
                        el.attrib["fy"] = _fmt(cy + (fy - cy) * sc, 4)
            except Exception:
                pass
        raw = ET.tostring(el, encoding="unicode")
        raw = raw.replace("ns0:", "").replace(":ns0", "")
        raw = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", raw)
        kept.append(raw)
    return "".join(kept)


def build_svg_document(
    width: int,
    height: int,
    body_fragments: list[str],
    defs: SvgDefsBuilder,
    background_hex: str | None = "#ffffff",
    extra_defs_xml: str = "",
) -> str:
    body_str = "".join(body_fragments)
    clean_extra = _sanitize_and_prune_extra_defs(extra_defs_xml, body_str, viewport=(float(width), float(height)))
    defs_body = clean_extra + defs.render_defs()
    bg_rect = f'<rect width="{width}" height="{height}" fill="{background_hex}"/>' if background_hex else ""
    return (
        f'<svg xmlns="{SVG_NS}" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f"<defs>{defs_body}</defs>"
        f"{bg_rect}"
        f"{body_str}"
        f"</svg>"
    )


def build_candidate_svg(
    cand: MaterialCandidate,
    width: int,
    height: int,
    background_hex: str | None = "#ffffff",
) -> str:
    """Convenience helper to wrap a single MaterialCandidate into a standalone SVG."""
    defs = SvgDefsBuilder()
    frag = render_candidate_xml(cand, defs)
    return build_svg_document(width, height, [frag], defs, background_hex=background_hex)


_FORBIDDEN_SVG_TAGS = {
    "image",
    "filter",
    "fegaussianblur",
    "fecolormatrix",
    "feblend",
    "fecomposite",
    "meshgradient",
}
_NONFINITE_RE = re.compile(r"(?:nan|inf(?:inity)?)", re.IGNORECASE)


def audit_svg_illustrator_compliance(svg_text: str) -> dict[str, Any]:
    """Strict namespace-aware audit for pure editable SVG 1.1 & Adobe Illustrator compatibility."""
    issues: list[str] = []
    if "data:image/" in svg_text.lower():
        issues.append("FORBIDDEN_EMBEDDED_BITMAP")
    if "file://" in svg_text:
        issues.append("ABSOLUTE_FILE_URI")

    grad_count = 0
    path_count = 0
    bad_focal = 0
    bad_stops = 0
    has_bitmap_tag = False
    has_filter_tag = False
    has_mesh_tag = False
    has_nonfinite = False
    seen_ids: set[str] = set()
    dup_ids: set[str] = set()
    referenced_ids: set[str] = set()

    try:
        root = ET.fromstring(svg_text)
        viewport = _extract_svg_viewport(root)
        id_map = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            tag_l = tag.lower()
            if tag_l == "image":
                has_bitmap_tag = True
            elif tag_l in ("filter", "fegaussianblur", "fecolormatrix", "feblend", "fecomposite"):
                has_filter_tag = True
            elif tag_l == "meshgradient":
                has_mesh_tag = True

            eid = el.attrib.get("id")
            if eid:
                if eid in seen_ids:
                    dup_ids.add(eid)
                seen_ids.add(eid)

            for k, v in el.attrib.items():
                kl = k.split("}")[-1].lower()
                if "data:image/" in v.lower():
                    has_bitmap_tag = True
                if kl in ("d", "points", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "fx", "fy", "r", "rx", "ry", "width", "height", "offset", "opacity", "fill-opacity", "stroke-opacity", "stop-opacity", "stroke-width", "viewbox", "transform", "gradienttransform"):
                    if _NONFINITE_RE.search(v):
                        has_nonfinite = True
                for ref in re.findall(r"""url\(\s*['"]?#([^)'"\s]+)['"]?\s*\)""", v):
                    referenced_ids.add(ref)
                if kl == "href" and v.startswith("#"):
                    referenced_ids.add(v[1:])

            if tag in ("linearGradient", "radialGradient"):
                grad_count += 1
                prev_off = -1.0
                for child in el:
                    ctag = child.tag.split("}")[-1]
                    if ctag == "stop":
                        off_s = child.attrib.get("offset", "0").strip()
                        off = float(off_s[:-1]) / 100.0 if off_s.endswith("%") else float(off_s)
                        if not math.isfinite(off) or off < -1e-4 or off > 1.0001 or off < prev_off - 1e-4:
                            bad_stops += 1
                        prev_off = off
                if tag == "radialGradient":
                    try:
                        cx, cy, r, fx, fy = resolve_radial_gradient_geometry(el, id_map, viewport=viewport)
                        if not all(math.isfinite(v) for v in (cx, cy, r, fx, fy)):
                            has_nonfinite = True
                            bad_focal += 1
                        elif r <= 0 or math.hypot(fx - cx, fy - cy) > 0.85 * r + 1e-6:
                            bad_focal += 1
                    except ValueError:
                        bad_focal += 1
            elif tag in ("path", "circle", "ellipse", "rect", "polygon"):
                path_count += 1
    except Exception as exc:
        issues.append(f"XML_PARSE_ERROR:{exc}")

    if has_bitmap_tag and "FORBIDDEN_EMBEDDED_BITMAP" not in issues:
        issues.append("FORBIDDEN_EMBEDDED_BITMAP")
    if has_filter_tag:
        issues.append("FORBIDDEN_RASTER_FILTER_OR_BLUR")
    if has_mesh_tag:
        issues.append("UNSUPPORTED_SVG2_MESHGRADIENT")
    if has_nonfinite:
        issues.append("NON_FINITE_NUMBER")
    if bad_focal > 0:
        issues.append(f"RADIAL_FOCAL_OUT_OF_SAFE_RADIUS:{bad_focal}")
    if bad_stops > 0:
        issues.append(f"UNSORTED_OR_OOB_STOPS:{bad_stops}")
    if dup_ids:
        issues.append(f"DUPLICATE_IDS:{len(dup_ids)}")
    unresolved = referenced_ids - seen_ids
    if unresolved:
        issues.append(f"UNRESOLVED_REFS:{len(unresolved)}")

    return {
        "compliant": len(issues) == 0,
        "issues": issues,
        "svg_bytes": len(svg_text.encode("utf-8")),
        "gradient_count": grad_count,
        "shape_count": path_count,
    }
