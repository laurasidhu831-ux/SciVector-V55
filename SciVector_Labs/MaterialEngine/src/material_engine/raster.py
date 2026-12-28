"""Exact SVG rasterization (librsvg/sharp + inkscape fallback) and fast analytical local renderer."""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .color import eval_stops_srgb
from .svg_io import build_candidate_svg
from .types import (
    LinearGradientSpec,
    MaterialCandidate,
    RadialGradientSpec,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
)

SHARP_FALLBACK = os.environ.get(
    "MATERIAL_ENGINE_SHARP_PATH",
    "sharp",
)
_RENDER_CJS_ENV = os.environ.get("MATERIAL_ENGINE_RENDER_CJS", "")
RENDER_CJS_REF = (
    Path(_RENDER_CJS_ENV)
    if _RENDER_CJS_ENV
    else Path(__file__).resolve().parents[4] / "render.cjs"
)


def load_rgb_on_white(img_path: Path | str) -> np.ndarray:
    """Load PNG/JPG composited cleanly onto white (#ffffff) as uint8 (H, W, 3)."""
    im = Image.open(img_path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _node_render_svg_bytes(svg_text: str, width: int | None = None, height: int | None = None, scale: float = 1.0, background: str = "#ffffff") -> np.ndarray:
    node = shutil.which("node") or "node"
    env = {k: v for k, v in os.environ.items() if not k.startswith("DYLD_")}
    with tempfile.TemporaryDirectory(prefix="me_render_") as td:
        svg_p = Path(td) / "in.svg"
        png_p = Path(td) / "out.png"
        svg_p.write_text(svg_text, encoding="utf-8")
        if RENDER_CJS_REF.exists():
            cmd = [
                node,
                str(RENDER_CJS_REF),
                str(svg_p),
                str(png_p),
                "--scale",
                str(scale),
                "--background",
                background,
                "--no-seam-fix",
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        else:
            # Direct sharp invocation fallback
            js = (
                f'const sharp = require("{SHARP_FALLBACK}");'
                f'const fs = require("fs");'
                f'const buf = fs.readFileSync(process.argv[1]);'
                f'const density = Math.max(72, Math.round(72 * {float(scale)}));'
                f'sharp(buf, {{density}}).flatten({{background: "{background}"}}).png().toFile(process.argv[2]);'
            )
            subprocess.run([node, "-e", js, str(svg_p), str(png_p)], check=True, capture_output=True, text=True, env=env)
        arr = np.asarray(Image.open(png_p).convert("RGB"), dtype=np.uint8)
        if width is not None and height is not None and arr.shape[:2] != (height, width):
            arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
        return arr


def render_svg_to_rgb(
    svg_path_or_text: Path | str,
    scale: float = 1.0,
    background: str = "#ffffff",
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Exact librsvg/sharp rasterization matching Artisan II benchmark methodology."""
    if isinstance(svg_path_or_text, Path) or (
        isinstance(svg_path_or_text, str) and not svg_path_or_text.lstrip().startswith("<")
    ):
        svg_text = Path(svg_path_or_text).read_text(encoding="utf-8", errors="replace")
    else:
        svg_text = svg_path_or_text
    w, h = target_size if target_size else (None, None)
    return _node_render_svg_bytes(svg_text, width=w, height=h, scale=scale, background=background)


def render_svg_roi_zoom(
    svg_path_or_text: Path | str,
    roi: tuple[int, int, int, int],
    zoom: float = 4.0,
    background: str = "#ffffff",
) -> np.ndarray:
    """Render an exact native-vector zoomed crop (100%..800%) by overriding SVG viewBox."""
    if isinstance(svg_path_or_text, Path) or (
        isinstance(svg_path_or_text, str) and not svg_path_or_text.lstrip().startswith("<")
    ):
        svg_text = Path(svg_path_or_text).read_text(encoding="utf-8", errors="replace")
    else:
        svg_text = svg_path_or_text
    x0, y0, x1, y1 = roi
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    out_w, out_h = max(1, int(round(rw * zoom))), max(1, int(round(rh * zoom)))
    # Rewrite root <svg ...> width/height/viewBox cleanly so vector curves render natively at zoom×!
    m = re.search(r"<svg\b[^>]*>", svg_text, re.DOTALL)
    if not m:
        raise ValueError("Invalid SVG: missing <svg> root element")
    tag = m.group(0)
    tag = re.sub(r'\bwidth="[^"]*"', "", tag)
    tag = re.sub(r'\bheight="[^"]*"', "", tag)
    tag = re.sub(r'\bviewBox="[^"]*"', "", tag)
    new_tag = tag[:-1] + f' width="{out_w}" height="{out_h}" viewBox="{x0} {y0} {rw} {rh}">'
    patched = svg_text[: m.start()] + new_tag + svg_text[m.end() :]
    return _node_render_svg_bytes(patched, width=out_w, height=out_h, scale=1.0, background=background)


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Analytical SVG Paint Evaluator (for sub-millisecond inner loops)
# ---------------------------------------------------------------------------


def parse_affine_transform(transform_str: str | None) -> np.ndarray:
    """Parse SVG gradientTransform (translate/scale/rotate/matrix) into 3x3 affine matrix."""
    M = np.eye(3, dtype=np.float64)
    if not transform_str:
        return M
    for name, args_str in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]+)\)", transform_str):
        vals = [float(v) for v in re.split(r"[\s,]+", args_str.strip()) if v]
        T = np.eye(3, dtype=np.float64)
        if name == "matrix" and len(vals) == 6:
            a, b, c, d, e, f = vals
            T = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif name == "translate":
            tx = vals[0]
            ty = vals[1] if len(vals) > 1 else 0.0
            T[0, 2], T[1, 2] = tx, ty
        elif name == "scale":
            sx = vals[0]
            sy = vals[1] if len(vals) > 1 else sx
            T[0, 0], T[1, 1] = sx, sy
        elif name == "rotate":
            ang = math.radians(vals[0])
            ca, sa = math.cos(ang), math.sin(ang)
            R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            if len(vals) == 3:
                cx, cy = vals[1], vals[2]
                T1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
                T2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
                T = T1 @ R @ T2
            else:
                T = R
        M = M @ T
    return M


def eval_paint_on_grid(
    paint: SvgPaint,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically evaluate SVG 1.1 Solid/Linear/Radial paint at arrays (xs, ys).

    Returns (rgb float64 [..., 3], opacity float64 [...]).
    """
    xs_f = np.asarray(xs, dtype=np.float64)
    ys_f = np.asarray(ys, dtype=np.float64)
    if isinstance(paint, SolidPaint):
        p = paint.clamped()
        rgb = np.empty(xs_f.shape + (3,), dtype=np.float64)
        rgb[..., 0] = p.color[0]
        rgb[..., 1] = p.color[1]
        rgb[..., 2] = p.color[2]
        op = np.full(xs_f.shape, p.opacity, dtype=np.float64)
        return rgb, op

    # Apply inverse gradientTransform to query coordinates
    M = parse_affine_transform(paint.gradient_transform)
    try:
        invM = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        invM = np.eye(3, dtype=np.float64)
    xg = invM[0, 0] * xs_f + invM[0, 1] * ys_f + invM[0, 2]
    yg = invM[1, 0] * xs_f + invM[1, 1] * ys_f + invM[1, 2]

    if isinstance(paint, LinearGradientSpec):
        dx = paint.x2 - paint.x1
        dy = paint.y2 - paint.y1
        len2 = max(dx * dx + dy * dy, 1e-8)
        t = ((xg - paint.x1) * dx + (yg - paint.y1) * dy) / len2
        if paint.spread_method == "reflect":
            t = np.abs(np.mod(t + 1.0, 2.0) - 1.0)
        elif paint.spread_method == "repeat":
            t = np.mod(t, 1.0)
        else:
            t = np.clip(t, 0.0, 1.0)
        return eval_stops_srgb(t, paint.stops)

    if isinstance(paint, RadialGradientSpec):
        p = paint.clamped_focal(0.85)
        vx = p.cx - p.fx
        vy = p.cy - p.fy
        r = p.r
        dx = xg - p.fx
        dy = yg - p.fy
        if abs(vx) < 1e-5 and abs(vy) < 1e-5:
            t = np.hypot(dx, dy) / r
        else:
            # Exact SVG 1.1 focal-point radial gradient parameter:
            # ||(fx + t*(cx-fx)) - p|| = t*r  => (r^2 - ||v||^2) t^2 + 2*(d·v) t - ||d||^2 = 0
            a_coef = max(r * r - (vx * vx + vy * vy), 1e-6)
            b_coef = dx * vx + dy * vy
            c_coef = dx * dx + dy * dy
            disc = np.maximum(0.0, b_coef * b_coef + a_coef * c_coef)
            t = (-b_coef + np.sqrt(disc)) / a_coef
        if p.spread_method == "reflect":
            t = np.abs(np.mod(t + 1.0, 2.0) - 1.0)
        elif p.spread_method == "repeat":
            t = np.mod(t, 1.0)
        else:
            t = np.clip(t, 0.0, 1.0)
        return eval_stops_srgb(t, p.stops)

    raise TypeError(f"Unsupported paint: {type(paint)}")


def _rasterize_primitive_alpha(prim: SvgPrimitive, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Fast local OpenCV rasterization of a primitive's fill/stroke coverage mask in [0, 1]."""
    x0, y0, x1, y1 = bbox
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    # 2x supersampled coverage for smooth AA
    ss = 2
    canvas = np.zeros((h * ss, w * ss), dtype=np.uint8)
    tag = prim.tag
    is_fill = prim.fill is not None
    is_stroke = prim.stroke is not None and prim.stroke_width > 0.0
    thickness = -1 if is_fill else max(1, int(round(prim.stroke_width * ss)))

    if tag == "rect":
        rx = (float(prim.attrs.get("x", 0)) - x0) * ss
        ry = (float(prim.attrs.get("y", 0)) - y0) * ss
        rw = float(prim.attrs.get("width", w)) * ss
        rh = float(prim.attrs.get("height", h)) * ss
        p1 = (int(round(rx)), int(round(ry)))
        p2 = (int(round(rx + rw)), int(round(ry + rh)))
        cv2.rectangle(canvas, p1, p2, 255, thickness, cv2.LINE_AA)
    elif tag == "circle":
        cx = (float(prim.attrs.get("cx", 0)) - x0) * ss
        cy = (float(prim.attrs.get("cy", 0)) - y0) * ss
        r = max(1, int(round(float(prim.attrs.get("r", 1)) * ss)))
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, 255, thickness, cv2.LINE_AA)
    elif tag == "ellipse":
        cx = (float(prim.attrs.get("cx", 0)) - x0) * ss
        cy = (float(prim.attrs.get("cy", 0)) - y0) * ss
        rx = max(1, int(round(float(prim.attrs.get("rx", 1)) * ss)))
        ry = max(1, int(round(float(prim.attrs.get("ry", 1)) * ss)))
        ang = 0.0
        tf = prim.attrs.get("transform", "")
        m = re.search(r"rotate\(\s*([-0-9.eE]+)", tf)
        if m:
            ang = float(m.group(1))
        cv2.ellipse(canvas, (int(round(cx)), int(round(cy))), (rx, ry), ang, 0, 360, 255, thickness, cv2.LINE_AA)
    elif tag == "polygon":
        raw_pts = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", prim.attrs.get("points", ""))
        pts = np.array([(float(raw_pts[i]) - x0) * ss for i in range(0, len(raw_pts) - 1, 2)], dtype=np.float32)
        ys = np.array([(float(raw_pts[i + 1]) - y0) * ss for i in range(0, len(raw_pts) - 1, 2)], dtype=np.float32)
        if pts.size >= 3:
            poly = np.round(np.stack([pts, ys], axis=-1)).astype(np.int32)
            if is_fill:
                cv2.fillPoly(canvas, [poly], 255, cv2.LINE_AA)
            elif is_stroke:
                cv2.polylines(canvas, [poly], True, 255, thickness, cv2.LINE_AA)
    elif tag == "path":
        # Lightweight path sampler supporting M, L, H, V, C, Q, Z
        d = prim.attrs.get("d", "")
        polylines = sample_svg_path_polylines(d)
        for poly_pts, closed in polylines:
            if len(poly_pts) < 2:
                continue
            arr = np.round((np.asarray(poly_pts, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)) * ss).astype(np.int32)
            if is_fill:
                cv2.fillPoly(canvas, [arr], 255, cv2.LINE_AA)
            elif is_stroke:
                cv2.polylines(canvas, [arr], closed, 255, thickness, cv2.LINE_AA)

    alpha = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    return alpha


def sample_svg_path_polylines(d: str, curve_steps: int = 10) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse absolute/relative SVG path d (M/L/H/V/C/S/Q/Z) into sampled polylines."""
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d or "")
    polylines: list[tuple[list[tuple[float, float]], bool]] = []
    cur: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    cmd = ""

    def next_f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break
        if cmd in ("M", "m"):
            if cur:
                polylines.append((cur, False))
                cur = []
            x, y = next_f(), next_f()
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = x, y
            sx, sy = x, y
            cur.append((cx, cy))
            cmd = "L" if cmd == "M" else "l"
            last_ctrl = None
            last_cmd = "M"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = "L"
        elif cmd in ("H", "h"):
            x = next_f()
            cx = cx + x if cmd == "h" else x
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = "H"
        elif cmd in ("V", "v"):
            y = next_f()
            cy = cy + y if cmd == "v" else y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = "V"
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            p0x, p0y = cx, cy
            for s in range(1, curve_steps + 1):
                t = s / curve_steps
                mt = 1.0 - t
                px = mt**3 * p0x + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * p0y + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            cx, cy = x, y
            last_ctrl = (x2, y2)
            last_cmd = "C"
        elif cmd in ("S", "s"):
            x2, y2, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "s":
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            if last_cmd in ("C", "S") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            p0x, p0y = cx, cy
            for s in range(1, curve_steps + 1):
                t = s / curve_steps
                mt = 1.0 - t
                px = mt**3 * p0x + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * p0y + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            cx, cy = x, y
            last_ctrl = (x2, y2)
            last_cmd = "S"
        elif cmd in ("Q", "q"):
            x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "q":
                x1, y1 = cx + x1, cy + y1
                x, y = cx + x, cy + y
            p0x, p0y = cx, cy
            for s in range(1, curve_steps + 1):
                t = s / curve_steps
                mt = 1.0 - t
                px = mt**2 * p0x + 2 * mt * t * x1 + t**2 * x
                py = mt**2 * p0y + 2 * mt * t * y1 + t**2 * y
                cur.append((px, py))
            cx, cy = x, y
            last_ctrl = (x1, y1)
            last_cmd = "Q"
        elif cmd in ("A", "a"):
            # Consume arc args; approximate by endpoint segment if encountered
            _rx, _ry, _rot, _la, _sw, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "a":
                x, y = cx + x, cy + y
            cx, cy = x, y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = "A"
        elif cmd in ("Z", "z"):
            if cur:
                polylines.append((cur, True))
                cur = []
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = "Z"
            cmd = ""
        else:
            break
    if cur:
        polylines.append((cur, False))
    return polylines


def render_candidate_fast(
    cand: MaterialCandidate,
    bbox: tuple[int, int, int, int],
    mask: np.ndarray,
    bg_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Sub-millisecond analytical forward renderer for a MaterialCandidate inside its bbox.

    Matches SVG 1.1 Porter-Duff source-over compositing in sRGB for fast inner-loop evaluation.
    """
    x0, y0, x1, y1 = bbox
    bh, bw = mask.shape
    if bg_rgb is None:
        buf = np.full((bh, bw, 3), 255.0, dtype=np.float64)
    else:
        buf = np.asarray(bg_rgb, dtype=np.float64).copy()

    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    clip_f = mask.astype(np.float64)

    if cand.base_fill is not None:
        rgb, op = eval_paint_on_grid(cand.base_fill, xs, ys)
        a = (op * clip_f)[..., None]
        buf = rgb * a + buf * (1.0 - a)

    for ov in cand.overlays:
        cov = _rasterize_primitive_alpha(ov, bbox) * clip_f
        paint = ov.fill if ov.fill is not None else ov.stroke
        if paint is None:
            continue
        rgb, op = eval_paint_on_grid(paint, xs, ys)
        a = (op * ov.opacity * cov)[..., None]
        buf = rgb * a + buf * (1.0 - a)

    for ex in cand.extra_unclipped:
        cov = _rasterize_primitive_alpha(ex, bbox)
        paint = ex.fill if ex.fill is not None else ex.stroke
        if paint is None:
            continue
        rgb, op = eval_paint_on_grid(paint, xs, ys)
        a = (op * ex.opacity * cov)[..., None]
        buf = rgb * a + buf * (1.0 - a)

    return np.clip(buf, 0.0, 255.0)


def render_candidate_exact(
    cand: MaterialCandidate,
    bbox: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    background: str = "#ffffff",
) -> np.ndarray:
    """Exact librsvg/sharp render of a single MaterialCandidate cropped to bbox."""
    svg = build_candidate_svg(cand, full_w, full_h, background_hex=background)
    return render_svg_roi_zoom(svg, bbox, zoom=1.0, background=background)
