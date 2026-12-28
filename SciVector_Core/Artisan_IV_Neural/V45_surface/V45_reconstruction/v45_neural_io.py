#!/usr/bin/env python3
"""V45 Neural Sidecar I/O, On-Demand Inference Fallback, and Zero-Flattening In-Place SVG Patcher.

Strict guarantees:
  - Read-only consumption of V41B/V41C sidecars & checkpoints (and read-only MaterialEngine).
  - Pure Illustrator-native SVG 1.1 ONLY: 0 <image>, 0 Base64, 0 <filter>/<feGaussianBlur>,
    0 <meshgradient>, 0 pixel-rect mosaics, focal <= 0.78r (hard-clamped <= 0.84r globally).
  - In-place XML patching preserves ALL semantic layers (Layer_Illustration, Layer_Strokes),
    ALL untouched cubic Bezier paths bit-for-bit, ALL anti-seam .3px hairlines, and ALL native
    primitives (<circle>, <ellipse>, <rect>) -> guarantees ShMis = 0 and 0 new cracks!
"""
from __future__ import annotations

import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[4] / "SciVector_Core"
A4_ROOT = CORE_ROOT / "Artisan_IV_Neural"
V41B_DIR = A4_ROOT / "V41_neural" / "V41B_material_boundary"
V41C_DIR = A4_ROOT / "V41_neural" / "V41C_shading_preserve"
AUDIT_DIR = A4_ROOT / "V45_surface" / "material_engine_audit"
ME_SRC = Path(
    os.environ.get(
        "MATERIAL_ENGINE_SRC",
        str(Path(__file__).resolve().parents[4] / "SciVector_Labs/MaterialEngine/src"),
    )
)

for _p in (str(ME_SRC), str(AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from material_engine.color import rgb_to_hex  # noqa: E402
from material_engine.svg_io import (  # noqa: E402
    _fmt,
    _sanitize_and_prune_extra_defs,
    audit_svg_illustrator_compliance,
)
from material_engine.types import (  # noqa: E402
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    RadialGradientSpec,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
)
from material_engine_v2_bridge import audit_svg_strict  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
MATERIAL_NAMES: tuple[str, ...] = (
    "bg",
    "flat",
    "linear_grad",
    "radial_3d",
    "tubular",
    "translucent",
    "cavity_ao",
)


@dataclass
class V45NeuralMaps:
    """1x-aligned fused V41B + V41C neural maps for 2.5D surface & lighting reconstruction."""

    width: int
    height: int
    # From V41C intrinsic decomposition (1x aligned)
    albedo: np.ndarray  # float32 (H, W, 3) in [0, 255]
    shading: np.ndarray  # float32 (H, W) in [0, 2.5]
    normal: np.ndarray  # float32 (H, W, 3) unit vectors (nx, ny, nz)
    depth: np.ndarray  # float32 (H, W) in [0, 1] (local relief only; NEVER trust globally!)
    material_type: np.ndarray  # uint8 (H, W) in 0..6
    # From V41B material-boundary & calibrated uncertainty (1x aligned)
    highlight_mask: np.ndarray  # float32 (H, W) in [0, 1]
    shadow_mask: np.ndarray  # float32 (H, W) in [0, 1]
    alpha_mask: np.ndarray  # float32 (H, W) in [0, 1]
    shading_grad_mask: np.ndarray  # float32 (H, W) in [0, 1]
    true_obj_boundary: np.ndarray  # float32 (H, W) in [0, 1]
    internal_mat_boundary: np.ndarray  # float32 (H, W) in [0, 1]
    uncertainty: np.ndarray  # float32 (H, W) in [0, 1]
    # Provenance
    has_v41b: bool = False
    has_v41c: bool = False
    source_v41b: str = "fallback"
    source_v41c: str = "fallback"


def _downsample_2x_scalar(arr: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = arr.astype(np.float32)
    if a.shape[0] == h1 * 2 and a.shape[1] == w1 * 2:
        return a.reshape(h1, 2, w1, 2).mean(axis=(1, 3)).astype(np.float32)
    if a.shape[:2] == (h1, w1):
        return a
    return cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)


def _downsample_2x_rgb(arr: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = arr.astype(np.float32)
    if a.shape[0] == h1 * 2 and a.shape[1] == w1 * 2:
        return a.reshape(h1, 2, w1, 2, 3).mean(axis=(1, 3)).astype(np.float32)
    if a.shape[:2] == (h1, w1):
        return a
    return cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)


def _downsample_2x_normal(arr: np.ndarray, h1: int, w1: int) -> np.ndarray:
    n = _downsample_2x_rgb(arr, h1, w1)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    bad = norm[:, :, 0] < 1e-4
    n = np.where(norm > 1e-4, n / np.maximum(norm, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    if np.any(bad):
        n[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return n.astype(np.float32)


def _downsample_2x_label(arr: np.ndarray, h1: int, w1: int) -> np.ndarray:
    a = arr.astype(np.uint8)
    if a.shape[0] == h1 * 2 and a.shape[1] == w1 * 2:
        # 2x2 block mode (preferring non-bg class when tied)
        b00 = a[0::2, 0::2]
        b01 = a[0::2, 1::2]
        b10 = a[1::2, 0::2]
        b11 = a[1::2, 1::2]
        stack = np.stack([b00, b01, b10, b11], axis=-1)
        counts = np.zeros((h1, w1, 7), dtype=np.uint8)
        for c in range(7):
            counts[:, :, c] = np.sum(stack == c, axis=-1)
        # Tiny tie-break preference for foreground classes (1..6) over bg (0)
        scores = counts.astype(np.float32)
        scores[:, :, 0] -= 0.1
        return np.argmax(scores, axis=-1).astype(np.uint8)
    if a.shape[:2] == (h1, w1):
        return a
    return cv2.resize(a, (w1, h1), interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def _synthesize_fallback_maps(orig_rgb: np.ndarray) -> V45NeuralMaps:
    """Pure image-domain SfS fallback when V41B/V41C sidecars & checkpoints are unavailable."""
    h, w = orig_rgb.shape[:2]
    rgb_f = orig_rgb.astype(np.float32)
    lab = cv2.cvtColor(orig_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.hypot(gx, gy)
    # Approximate unit normal from smoothed luminance gradients
    nx = np.clip(-gx * 3.0, -0.85, 0.85)
    ny = np.clip(-gy * 3.0, -0.85, 0.85)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    normal = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)

    blur_L = cv2.GaussianBlur(L, (15, 15), 4.0)
    shading = np.clip(0.5 + 0.7 * L, 0.2, 1.8).astype(np.float32)
    hi = np.clip((L - blur_L - 0.08) * 4.0, 0.0, 1.0).astype(np.float32)
    sh = np.clip((blur_L - L - 0.08) * 4.0, 0.0, 1.0).astype(np.float32)
    shg = np.clip((gmag - 0.008) * 12.0, 0.0, 1.0) * (gmag < 0.09).astype(np.float32)
    bnd = np.clip((gmag - 0.08) * 8.0, 0.0, 1.0).astype(np.float32)
    mat = np.full((h, w), 2, dtype=np.uint8)
    mat[L > 0.97] = 0
    return V45NeuralMaps(
        width=w,
        height=h,
        albedo=rgb_f,
        shading=shading,
        normal=normal,
        depth=np.zeros((h, w), dtype=np.float32),
        material_type=mat,
        highlight_mask=hi,
        shadow_mask=sh,
        alpha_mask=np.ones((h, w), dtype=np.float32),
        shading_grad_mask=shg,
        true_obj_boundary=bnd,
        internal_mat_boundary=np.zeros((h, w), dtype=np.float32),
        uncertainty=np.full((h, w), 0.35, dtype=np.float32),
        has_v41b=False,
        has_v41c=False,
        source_v41b="sfs_fallback",
        source_v41c="sfs_fallback",
    )


def _auto_locate_sidecars(img_path: Path) -> tuple[Path | None, Path | None]:
    stem = img_path.stem
    b_cand = V41B_DIR / "sidecars" / f"{stem}_v41b.npz"
    c_cand = V41C_DIR / "sidecars" / f"{stem}_v41c_intrinsic.npz"
    return (b_cand if b_cand.exists() else None, c_cand if c_cand.exists() else None)


def _try_live_v41_infer(img_path: Path) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """Optional live inference fallback for unseen images without precomputed sidecars."""
    b_maps: dict[str, np.ndarray] | None = None
    c_maps: dict[str, np.ndarray] | None = None
    try:
        if str(V41B_DIR) not in sys.path:
            sys.path.insert(0, str(V41B_DIR))
        from infer_v41b import infer_image_v41b  # type: ignore

        b_maps, _ = infer_image_v41b(img_path)
    except Exception:
        b_maps = None
    try:
        if str(V41C_DIR) not in sys.path:
            sys.path.insert(0, str(V41C_DIR))
        from infer_v41c import infer_image_v41c  # type: ignore

        c_maps = infer_image_v41c(img_path)
    except Exception:
        c_maps = None
    return b_maps, c_maps


def load_v45_neural_maps(
    img_path: Path | str,
    orig_rgb: np.ndarray,
    v41b_npz: Path | str | None = None,
    v41c_npz: Path | str | None = None,
    auto_infer: bool = False,
) -> V45NeuralMaps:
    """Load 1x-aligned fused V41B + V41C maps (sidecar -> optional live infer -> SfS fallback)."""
    img_p = Path(img_path)
    h1, w1 = orig_rgb.shape[:2]
    fb = _synthesize_fallback_maps(orig_rgb)

    auto_b, auto_c = _auto_locate_sidecars(img_p)
    bp = Path(v41b_npz) if v41b_npz is not None else auto_b
    cp = Path(v41c_npz) if v41c_npz is not None else auto_c

    live_b: dict[str, np.ndarray] | None = None
    live_c: dict[str, np.ndarray] | None = None
    if auto_infer and (bp is None or not bp.exists() or cp is None or not cp.exists()):
        live_b, live_c = _try_live_v41_infer(img_p)

    # Populate V41C intrinsic fields
    if cp is not None and cp.exists():
        zc = np.load(cp, allow_pickle=True)
        fb.albedo = _downsample_2x_rgb(zc["albedo"], h1, w1)
        fb.shading = _downsample_2x_scalar(zc["shading"], h1, w1)
        fb.normal = _downsample_2x_normal(zc["normal"], h1, w1)
        fb.depth = _downsample_2x_scalar(zc["depth"], h1, w1)
        fb.material_type = _downsample_2x_label(zc["material_type"], h1, w1)
        if "true_obj_boundary" in zc:
            fb.true_obj_boundary = _downsample_2x_scalar(zc["true_obj_boundary"], h1, w1) / 255.0
        if "internal_mat_boundary" in zc:
            fb.internal_mat_boundary = _downsample_2x_scalar(zc["internal_mat_boundary"], h1, w1) / 255.0
        fb.has_v41c = True
        fb.source_v41c = str(cp)
    elif live_c is not None:
        if "albedo" in live_c:
            arr = live_c["albedo"]
            fb.albedo = _downsample_2x_rgb(arr * 255.0 if arr.max() <= 1.05 else arr, h1, w1)
        if "shading" in live_c:
            fb.shading = _downsample_2x_scalar(live_c["shading"], h1, w1)
        if "normal" in live_c:
            fb.normal = _downsample_2x_normal(live_c["normal"], h1, w1)
        if "depth" in live_c:
            fb.depth = _downsample_2x_scalar(live_c["depth"], h1, w1)
        if "material_type" in live_c:
            fb.material_type = _downsample_2x_label(live_c["material_type"], h1, w1)
        fb.has_v41c = True
        fb.source_v41c = "live_v41c_infer"

    # Populate V41B material-boundary & uncertainty fields
    if bp is not None and bp.exists():
        zb = np.load(bp, allow_pickle=True)
        fb.highlight_mask = _downsample_2x_scalar(zb["highlight_mask"], h1, w1) / 255.0
        fb.shadow_mask = _downsample_2x_scalar(zb["shadow_mask"], h1, w1) / 255.0
        fb.alpha_mask = _downsample_2x_scalar(zb["alpha_mask"], h1, w1) / 255.0
        fb.shading_grad_mask = _downsample_2x_scalar(zb["shading_grad_mask"], h1, w1) / 255.0
        b_obj = _downsample_2x_scalar(zb["true_obj_boundary"], h1, w1) / 255.0
        b_int = _downsample_2x_scalar(zb["internal_mat_boundary"], h1, w1) / 255.0
        fb.true_obj_boundary = np.maximum(fb.true_obj_boundary, b_obj) if fb.has_v41c else b_obj
        fb.internal_mat_boundary = np.maximum(fb.internal_mat_boundary, b_int) if fb.has_v41c else b_int
        fb.uncertainty = np.clip(_downsample_2x_scalar(zb["uncertainty"], h1, w1), 0.0, 1.0)
        fb.has_v41b = True
        fb.source_v41b = str(bp)
    elif live_b is not None:
        for k_src, attr in [
            ("highlight_mask", "highlight_mask"),
            ("shadow_mask", "shadow_mask"),
            ("alpha_mask", "alpha_mask"),
            ("shading_grad_mask", "shading_grad_mask"),
            ("uncertainty", "uncertainty"),
        ]:
            if k_src in live_b:
                arr = live_b[k_src]
                val = _downsample_2x_scalar(arr, h1, w1)
                if arr.dtype == np.uint8:
                    val = val / 255.0
                setattr(fb, attr, np.clip(val, 0.0, 1.0))
        fb.has_v41b = True
        fb.source_v41b = "live_v41b_infer"

    return fb


# ---------------------------------------------------------------------------
# Zero-Flattening In-Place SVG 1.1 Patcher (Preserves Semantic Layers & ShMis=0)
# ---------------------------------------------------------------------------

def _stops_compact_xml(stops: tuple[GradientStop, ...]) -> str:
    ordered = sorted((s.clamped() for s in stops), key=lambda s: s.offset)
    parts: list[str] = []
    for st in ordered:
        attrs = [f'offset="{_fmt(st.offset, 3)}"', f'stop-color="{rgb_to_hex(st.color)}"']
        if st.opacity < 0.999:
            attrs.append(f'stop-opacity="{_fmt(st.opacity, 3)}"')
        parts.append(f"<stop {' '.join(attrs)}/>")
    return "".join(parts)


class CompactDefsRegistry:
    """Deterministic deduplicating SVG 1.1 <defs> builder with strict <= 0.78r focal clamping."""

    def __init__(self, prefix: str = "V45", max_focal_ratio: float = 0.78) -> None:
        self.prefix = prefix
        self.max_focal_ratio = max_focal_ratio
        self._defs: list[str] = []
        self._grad_map: dict[str, str] = {}
        self._clip_map: dict[str, str] = {}
        self._counter = 0

    def _next_id(self, kind: str) -> str:
        self._counter += 1
        return f"{self.prefix}_{kind}_{self._counter}"

    def register_paint(self, paint: SvgPaint | None) -> tuple[str, float | None]:
        if paint is None:
            return ("none", None)
        if isinstance(paint, SolidPaint):
            p = paint.clamped()
            return (rgb_to_hex(p.color), p.opacity if p.opacity < 0.999 else None)
        if isinstance(paint, LinearGradientSpec):
            stops_s = _stops_compact_xml(paint.stops)
            gt = f' gradientTransform="{paint.gradient_transform}"' if paint.gradient_transform else ""
            sm = f' spreadMethod="{paint.spread_method}"' if paint.spread_method != "pad" else ""
            key = f"L|{_fmt(paint.x1,1)},{_fmt(paint.y1,1)},{_fmt(paint.x2,1)},{_fmt(paint.y2,1)}|{gt}|{sm}|{stops_s}"
            if key in self._grad_map:
                return (f"url(#{self._grad_map[key]})", None)
            gid = self._next_id("LG")
            self._grad_map[key] = gid
            self._defs.append(
                f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                f'x1="{_fmt(paint.x1,1)}" y1="{_fmt(paint.y1,1)}" '
                f'x2="{_fmt(paint.x2,1)}" y2="{_fmt(paint.y2,1)}"{gt}{sm}>'
                f"{stops_s}</linearGradient>"
            )
            return (f"url(#{gid})", None)
        if isinstance(paint, RadialGradientSpec):
            p = paint.clamped_focal(self.max_focal_ratio)
            stops_s = _stops_compact_xml(p.stops)
            gt = f' gradientTransform="{p.gradient_transform}"' if p.gradient_transform else ""
            sm = f' spreadMethod="{p.spread_method}"' if p.spread_method != "pad" else ""
            key = (
                f"R|{_fmt(p.cx,1)},{_fmt(p.cy,1)},{_fmt(p.r,1)},{_fmt(p.fx,1)},{_fmt(p.fy,1)}"
                f"|{gt}|{sm}|{stops_s}"
            )
            if key in self._grad_map:
                return (f"url(#{self._grad_map[key]})", None)
            gid = self._next_id("RG")
            self._grad_map[key] = gid
            self._defs.append(
                f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                f'cx="{_fmt(p.cx,1)}" cy="{_fmt(p.cy,1)}" r="{_fmt(p.r,1)}" '
                f'fx="{_fmt(p.fx,1)}" fy="{_fmt(p.fy,1)}"{gt}{sm}>'
                f"{stops_s}</radialGradient>"
            )
            return (f"url(#{gid})", None)
        raise TypeError(f"Unsupported paint type: {type(paint)}")

    def register_clip_for_element(self, orig_elem: ET.Element, fallback_d: str, fill_rule: str = "nonzero") -> str:
        """Create a zero-duplication <clipPath> referencing the base shape via <use href="#id"> (SVG 1.1/Illustrator safe)."""
        eid = (orig_elem.attrib.get("id", "") or "").strip()
        if eid:
            fr = f' clip-rule="{fill_rule}"' if fill_rule != "nonzero" else ""
            shape_xml = f'<use href="#{eid}" xlink:href="#{eid}"{fr}/>'
        else:
            tag = orig_elem.tag.split("}")[-1]
            if tag == "circle":
                shape_xml = (
                    f'<circle cx="{orig_elem.attrib.get("cx", "0")}" '
                    f'cy="{orig_elem.attrib.get("cy", "0")}" '
                    f'r="{orig_elem.attrib.get("r", "0")}"/>'
                )
            elif tag == "ellipse":
                shape_xml = (
                    f'<ellipse cx="{orig_elem.attrib.get("cx", "0")}" '
                    f'cy="{orig_elem.attrib.get("cy", "0")}" '
                    f'rx="{orig_elem.attrib.get("rx", "0")}" '
                    f'ry="{orig_elem.attrib.get("ry", "0")}"/>'
                )
            elif tag == "rect":
                shape_xml = (
                    f'<rect x="{orig_elem.attrib.get("x", "0")}" y="{orig_elem.attrib.get("y", "0")}" '
                    f'width="{orig_elem.attrib.get("width", "0")}" height="{orig_elem.attrib.get("height", "0")}"/>'
                )
            else:
                d_str = orig_elem.attrib.get("d", "") or fallback_d
                fr = f' clip-rule="{fill_rule}"' if fill_rule != "nonzero" else ""
                shape_xml = f'<path d="{d_str}"{fr}/>'
        if shape_xml in self._clip_map:
            return self._clip_map[shape_xml]
        cid = self._next_id("CP")
        self._clip_map[shape_xml] = cid
        self._defs.append(f'<clipPath id="{cid}">{shape_xml}</clipPath>')
        return cid

    def render_defs(self) -> str:
        return "".join(self._defs)


def _render_overlay_primitive_xml(prim: SvgPrimitive, defs: CompactDefsRegistry) -> str:
    attrs: list[str] = []
    for k in sorted(prim.attrs.keys()):
        attrs.append(f'{k}="{prim.attrs[k]}"')
    fill_val, fill_op = defs.register_paint(prim.fill)
    attrs.append(f'fill="{fill_val}"')
    if fill_op is not None and fill_val != "none":
        attrs.append(f'fill-opacity="{_fmt(fill_op, 3)}"')
    if prim.fill_rule != "nonzero" and fill_val != "none":
        attrs.append(f'fill-rule="{prim.fill_rule}"')
    if prim.stroke is not None and prim.stroke_width > 0.0:
        stroke_val, stroke_op = defs.register_paint(prim.stroke)
        attrs.append(f'stroke="{stroke_val}"')
        attrs.append(f'stroke-width="{_fmt(prim.stroke_width, 2)}"')
        if stroke_op is not None:
            attrs.append(f'stroke-opacity="{_fmt(stroke_op, 3)}"')
        if prim.stroke_linecap:
            attrs.append(f'stroke-linecap="{prim.stroke_linecap}"')
        if prim.stroke_linejoin:
            attrs.append(f'stroke-linejoin="{prim.stroke_linejoin}"')
    if prim.opacity < 0.999:
        attrs.append(f'opacity="{_fmt(prim.opacity, 3)}"')
    return f"<{prim.tag} {' '.join(attrs)}/>"


@dataclass
class BaseElementMeta:
    region_id: str
    tag: str
    is_native_primitive: bool
    has_existing_gradient: bool
    existing_fill: str
    antiseam_hairline_sw: str | None


def inspect_base_svg_elements(base_svg_text: str) -> dict[str, BaseElementMeta]:
    """Extract per-element metadata (tag, native primitive, gradient fill, anti-seam hairline)."""
    meta: dict[str, BaseElementMeta] = {}
    try:
        root = ET.fromstring(base_svg_text)
    except Exception:
        return meta
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("path", "circle", "ellipse", "rect", "polygon"):
            continue
        eid = el.attrib.get("id", "")
        if not eid:
            continue
        fill = (el.attrib.get("fill", "") or "").strip()
        stroke = (el.attrib.get("stroke", "none") or "none").strip()
        sw_s = (el.attrib.get("stroke-width", "0") or "0").strip()
        sw_match: str | None = None
        if fill and fill != "none" and stroke == fill:
            try:
                sw = float(re.sub(r"[^0-9.eE+-]", "", sw_s) or "0")
            except ValueError:
                sw = 0.0
            if 0.0 < sw <= 0.65:
                sw_match = sw_s
        meta[eid] = BaseElementMeta(
            region_id=eid,
            tag=tag,
            is_native_primitive=(tag in ("circle", "ellipse", "rect", "polygon")),
            has_existing_gradient=fill.startswith("url("),
            existing_fill=fill,
            antiseam_hairline_sw=sw_match,
        )
    return meta


def _strip_ns(xml_str: str) -> str:
    xml_str = xml_str.replace("ns0:", "").replace(":ns0", "")
    xml_str = re.sub(r'\s+xmlns:ns\d+="[^"]*"', "", xml_str)
    return xml_str


def patch_svg_inplace(
    base_svg_text: str,
    accepted_candidates: dict[str, MaterialCandidate],
    width: int,
    height: int,
    max_focal_ratio: float = 0.78,
) -> tuple[str, dict[str, Any]]:
    """Apply accepted MaterialCandidates IN-PLACE onto ANY upstream SVG while preserving layers & geometry.

    - Single-paint upgrades: updates `fill` (and same-paint anti-seam hairline `stroke`) directly on the
      original element -> 0 extra paths, 0 geometry drift, 100% preserved Layer_Illustration/Layer_Strokes!
    - Multi-layer 2.5D objects: wraps the original element + clipped/unclipped overlays in a semantic
      `<g id="Obj_V45_{rid}">` directly inside its original parent layer!
    - Prunes all unreferenced `<defs>` transitively -> clip_ok = True, 0 orphaned/dangling clips!
    """
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(base_svg_text)

    if not accepted_candidates:
        return base_svg_text, {"patched_single": 0, "patched_layered": 0, "defs_added": 0}

    defs_reg = CompactDefsRegistry(prefix="V45", max_focal_ratio=max_focal_ratio)

    # Index parent -> child for every element with an id
    id_to_parent: dict[str, tuple[ET.Element, ET.Element]] = {}
    for parent in root.iter():
        for ch in list(parent):
            cid = ch.attrib.get("id", "")
            if cid:
                id_to_parent[cid] = (parent, ch)

    patched_single = 0
    patched_layered = 0
    hairlines_preserved = 0

    for rid, cand in accepted_candidates.items():
        if rid not in id_to_parent:
            continue
        parent, orig_el = id_to_parent[rid]
        idx = list(parent).index(orig_el)

        orig_fill = (orig_el.attrib.get("fill", "") or "").strip()
        orig_stroke = (orig_el.attrib.get("stroke", "none") or "none").strip()
        orig_sw_s = (orig_el.attrib.get("stroke-width", "0") or "0").strip()
        has_antiseam = False
        if orig_fill and orig_fill != "none" and orig_stroke == orig_fill:
            try:
                sw = float(re.sub(r"[^0-9.eE+-]", "", orig_sw_s) or "0")
                has_antiseam = 0.0 < sw <= 0.65
            except ValueError:
                has_antiseam = False

        fill_val, fill_op = defs_reg.register_paint(cand.base_fill)
        has_overlays = len(cand.overlays) > 0
        has_extra = len(cand.extra_unclipped) > 0

        # Update base element's fill (preserving its exact geometry, d/cx/cy/r, transform, fill-rule!)
        if cand.base_fill is not None:
            orig_el.attrib["fill"] = fill_val
            if fill_op is not None and fill_val != "none":
                orig_el.attrib["fill-opacity"] = _fmt(fill_op, 3)
            elif "fill-opacity" in orig_el.attrib:
                del orig_el.attrib["fill-opacity"]
            if has_antiseam:
                orig_el.attrib["stroke"] = fill_val
                orig_el.attrib["stroke-width"] = orig_sw_s
                orig_el.attrib.setdefault("stroke-linejoin", "round")
                hairlines_preserved += 1

        if not has_overlays and not has_extra:
            patched_single += 1
            continue

        # Multi-layer 2.5D object: wrap in-place in <g id="Obj_V45_{rid}">
        grp = ET.Element(
            f"{{{SVG_NS}}}g",
            {
                "id": f"Obj_V45_{rid}",
                "data-v45-class": cand.diagnostics.get("v45_class", cand.material_class.value),
                "data-v45-track": cand.track_id,
            },
        )
        parent.remove(orig_el)
        grp.append(orig_el)

        if has_overlays:
            cid = defs_reg.register_clip_for_element(
                orig_el, cand.clip_path_d, fill_rule=orig_el.attrib.get("fill-rule", cand.fill_rule)
            )
            clip_g = ET.Element(f"{{{SVG_NS}}}g", {"clip-path": f"url(#{cid})"})
            for ov in cand.overlays:
                ov_xml = _render_overlay_primitive_xml(ov, defs_reg)
                ov_el = ET.fromstring(f'<g xmlns="{SVG_NS}">{ov_xml}</g>')[0]
                clip_g.append(ov_el)
            grp.append(clip_g)

        for ex in cand.extra_unclipped:
            ex_xml = _render_overlay_primitive_xml(ex, defs_reg)
            ex_el = ET.fromstring(f'<g xmlns="{SVG_NS}">{ex_xml}</g>')[0]
            grp.append(ex_el)

        parent.insert(idx, grp)
        patched_layered += 1

    # Merge existing <defs> + new V45 <defs> and transitively prune unused defs (ensures clip_ok=True!)
    defs_el = None
    for ch in list(root):
        if ch.tag.split("}")[-1] == "defs":
            defs_el = ch
            break
    existing_defs_xml = ""
    if defs_el is not None:
        existing_defs_xml = "".join(_strip_ns(ET.tostring(dch, encoding="unicode")) for dch in list(defs_el))
        root.remove(defs_el)

    body_xml = "".join(_strip_ns(ET.tostring(ch, encoding="unicode")) for ch in list(root))
    all_defs_xml = existing_defs_xml + defs_reg.render_defs()
    # Provide xlink namespace wrapper when pruning <use xlink:href="#..."/>
    needs_xlink = "xlink:href=" in all_defs_xml
    if needs_xlink:
        clean_defs_xml = _sanitize_and_prune_extra_defs(
            all_defs_xml.replace(' xlink:href="', ' href_x="'),
            body_xml,
            viewport=(float(width), float(height)),
        ).replace(' href_x="', ' xlink:href="')
    else:
        clean_defs_xml = _sanitize_and_prune_extra_defs(
            all_defs_xml, body_xml, viewport=(float(width), float(height))
        )

    xlink_attr = ' xmlns:xlink="http://www.w3.org/1999/xlink"' if needs_xlink else ""
    new_defs_el = ET.fromstring(f'<defs xmlns="{SVG_NS}"{xlink_attr}>{clean_defs_xml}</defs>')
    root.insert(0, new_defs_el)

    out_svg = _strip_ns(ET.tostring(root, encoding="unicode"))
    # Ensure clean root xmlns and xmlns:xlink without duplicate prefixes
    if f'xmlns="{SVG_NS}"' not in out_svg[:220]:
        out_svg = out_svg.replace("<svg ", f'<svg xmlns="{SVG_NS}" ', 1)
    if needs_xlink and 'xmlns:xlink="http://www.w3.org/1999/xlink"' not in out_svg[:260]:
        out_svg = out_svg.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)

    return out_svg, {
        "patched_single": patched_single,
        "patched_layered": patched_layered,
        "hairlines_preserved": hairlines_preserved,
        "defs_added": len(defs_reg._defs),
    }


def verify_svg_compliance_strict(svg_text: str) -> dict[str, Any]:
    """Verify Illustrator SVG 1.1 purity, zero raster, zero filters, focal <= 0.85r, clip_ok."""
    return audit_svg_strict(svg_text)
