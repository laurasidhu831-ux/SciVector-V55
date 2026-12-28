#!/usr/bin/env python3
"""SciVector V15 Rigorous Seam & Topology Auditor.

Implements all 7 mandatory topological & watertightness checks:
  (a) Reverse shared-edge geometric match check (full M/L/H/V/C/S/Q/T/A/Z parser)
  (b) Unexpected background/backdrop leak detection (strips/swaps Canvas_Backdrop;
      catches internal gaps WITH AND WITHOUT Canvas_Backdrop while excluding
      legitimate exterior background, legal transparency, intentional holes, and 1px AA fringes)
  (c) Hole & connectivity check
  (d) Path self-intersection check
  (e) Micro-edge (< 0.05px) & degenerate curve check
  (f) NaN / Inf illegal float check
  (g) Topology consistency check (subpath closure, duplicate IDs, dangling url(#refs), valid viewBox)

Never reads non-existent `structure.seam_score`.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

RENDER_CJS = Path(__file__).resolve().parents[2] / "render.cjs"

_TOKEN_RE = re.compile(
    r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|NaN|inf|Inf|INF)"
)
_ILLEGAL_FLOAT_RE = re.compile(
    r"(?:(?<![A-Za-z_])|(?<=[MLHVCSQTAZmlhvcsqtaz]))[-+]?(?:nan|NaN|NAN|inf|Inf|INF)(?![A-Za-z_])"
)
_URL_REF_RE = re.compile(r"url\(#([^)]+)\)")


def load_rgb_on_white(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Consistent alpha-on-white image loader matching scivector/pipeline.py.

    Returns (rgb_uint8[H,W,3], alpha_uint8[H,W] or None if source had no alpha).
    """
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32)
        alpha = rgba[:, :, 3]
        a = alpha[:, :, None] / 255.0
        rgb = np.clip(rgba[:, :, :3] * a + 255.0 * (1.0 - a), 0.0, 255.0).astype(np.uint8)
        return rgb, alpha.astype(np.uint8)
    return np.asarray(im.convert("RGB"), dtype=np.uint8), None


# Hold no user files or rasters across conversions. Each entry is keyed by
# full SVG content, not the path (many rollback paths overwrite one file).
_render_cache = ContextVar("render_cache", default=None)
_MAX_RGB_BYTES = 48 * 1024 * 1024


@contextmanager
def render_cache_scope():
    token = _render_cache.set(OrderedDict())
    try:
        yield
    finally:
        _render_cache.reset(token)


def render_svg_to_rgb(
    svg_path: Path,
    scale: float = 1.0,
    background: str = "#ffffff",
    seam_fix: bool = False,
) -> np.ndarray:
    cache = _render_cache.get()
    if cache is not None:
        key = (hashlib.sha256(Path(svg_path).read_bytes()).digest(),
               float(scale), background, seam_fix, RENDER_CJS)
        if key in cache:
            cache.move_to_end(key)
            return cache[key].copy()
    node = shutil.which("node") or "node"
    env = {k: v for k, v in os.environ.items() if not k.startswith("DYLD_")}
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "render.png"
        cmd = [
            node,
            str(RENDER_CJS),
            str(svg_path),
            str(out_png),
            "--scale",
            str(scale),
            "--background",
            background,
        ]
        if not seam_fix:
            cmd.append("--no-seam-fix")
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
    if cache is not None and arr.nbytes <= _MAX_RGB_BYTES:
        while cache and (len(cache) >= 32 or
                         sum(x.nbytes for x in cache.values()) + arr.nbytes > _MAX_RGB_BYTES):
            cache.popitem(last=False)
        cache[key] = arr.copy()
    return arr


def _svg_arc_to_points(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    p1: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    """Sample an SVG elliptical arc from p0 to p1 into polyline points (excluding p0, including p1)."""
    x1, y1 = p0
    x2, y2 = p1
    if rx == 0.0 or ry == 0.0 or (abs(x1 - x2) < 1e-12 and abs(y1 - y2) < 1e-12):
        return [p1]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(x_rot_deg % 360.0)
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = c_phi * dx2 + s_phi * dy2
    y1p = -s_phi * dx2 + c_phi * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    rx2, ry2 = rx * rx, ry * ry
    num = max(0.0, rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p)
    den = max(1e-12, rx2 * y1p * y1p + ry2 * x1p * x1p)
    coef = math.sqrt(num / den)
    if bool(large_arc) == bool(sweep):
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = c_phi * cxp - s_phi * cyp + (x1 + x2) * 0.5
    cy = s_phi * cxp + c_phi * cyp + (y1 + y2) * 0.5

    def _vec_ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        nrm = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        ang = math.acos(max(-1.0, min(1.0, dot / nrm)))
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    theta1 = _vec_ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = _vec_ang(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    )
    if not sweep and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for k in range(1, steps + 1):
        ang = theta1 + dtheta * (k / steps)
        ex = rx * math.cos(ang)
        ey = ry * math.sin(ang)
        px = c_phi * ex - s_phi * ey + cx
        py = s_phi * ex + c_phi * ey + cy
        pts.append((px, py))
    pts[-1] = p1
    return pts


def parse_svg_path_subpaths(d: str) -> list[dict[str, Any]]:
    """Parse an SVG path `d` string into structured subpaths with absolute geometric segments.

    Supports M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z.
    Each segment dict has:
      - cmd: 'L' | 'C' | 'Q' | 'A'
      - p0, p1: (x, y)
      - ctrl: list of control points (for C: [c1, c2], for Q: [c1], for L: [], for A: arc params)
      - explicit_close: bool (for implicit closing line from Z)
    """
    tokens = _TOKEN_RE.findall(d)
    i = 0
    n = len(tokens)
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    last_cmd = ""
    last_ctrl_c: tuple[float, float] | None = None
    last_ctrl_q: tuple[float, float] | None = None

    subpaths: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None

    def _next_f() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    def _is_num(idx: int) -> bool:
        if idx >= n:
            return False
        tok = tokens[idx]
        return not (len(tok) == 1 and tok.isalpha())

    while i < n:
        tok = tokens[i]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            i += 1
        else:
            cmd = last_cmd

        if cmd in ("M", "m"):
            first_pair = True
            while _is_num(i) and i + 1 < n:
                x, y = _next_f(), _next_f()
                if cmd == "m":
                    x += cur[0]
                    y += cur[1]
                if first_pair:
                    active = {"start": (x, y), "segments": [], "closed": False}
                    subpaths.append(active)
                    cur = (x, y)
                    start = (x, y)
                    first_pair = False
                else:
                    assert active is not None
                    active["segments"].append({"cmd": "L", "p0": cur, "p1": (x, y), "ctrl": []})
                    cur = (x, y)
            last_cmd = "L" if cmd == "M" else "l"
            last_ctrl_c = None
            last_ctrl_q = None
        elif cmd in ("L", "l"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 1 < n:
                x, y = _next_f(), _next_f()
                if cmd == "l":
                    x += cur[0]
                    y += cur[1]
                active["segments"].append({"cmd": "L", "p0": cur, "p1": (x, y), "ctrl": []})
                cur = (x, y)
            last_cmd = cmd
            last_ctrl_c = None
            last_ctrl_q = None
        elif cmd in ("H", "h"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i):
                x = _next_f()
                if cmd == "h":
                    x += cur[0]
                nxt = (x, cur[1])
                active["segments"].append({"cmd": "L", "p0": cur, "p1": nxt, "ctrl": []})
                cur = nxt
            last_cmd = cmd
            last_ctrl_c = None
            last_ctrl_q = None
        elif cmd in ("V", "v"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i):
                y = _next_f()
                if cmd == "v":
                    y += cur[1]
                nxt = (cur[0], y)
                active["segments"].append({"cmd": "L", "p0": cur, "p1": nxt, "ctrl": []})
                cur = nxt
            last_cmd = cmd
            last_ctrl_c = None
            last_ctrl_q = None
        elif cmd in ("C", "c"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 5 < n:
                x1, y1, x2, y2, x, y = (_next_f() for _ in range(6))
                if cmd == "c":
                    x1 += cur[0]
                    y1 += cur[1]
                    x2 += cur[0]
                    y2 += cur[1]
                    x += cur[0]
                    y += cur[1]
                active["segments"].append(
                    {"cmd": "C", "p0": cur, "p1": (x, y), "ctrl": [(x1, y1), (x2, y2)]}
                )
                last_ctrl_c = (x2, y2)
                last_ctrl_q = None
                cur = (x, y)
            last_cmd = cmd
        elif cmd in ("S", "s"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 3 < n:
                if last_ctrl_c is not None:
                    x1 = 2.0 * cur[0] - last_ctrl_c[0]
                    y1 = 2.0 * cur[1] - last_ctrl_c[1]
                else:
                    x1, y1 = cur
                x2, y2, x, y = (_next_f() for _ in range(4))
                if cmd == "s":
                    x2 += cur[0]
                    y2 += cur[1]
                    x += cur[0]
                    y += cur[1]
                active["segments"].append(
                    {"cmd": "C", "p0": cur, "p1": (x, y), "ctrl": [(x1, y1), (x2, y2)]}
                )
                last_ctrl_c = (x2, y2)
                last_ctrl_q = None
                cur = (x, y)
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 3 < n:
                x1, y1, x, y = (_next_f() for _ in range(4))
                if cmd == "q":
                    x1 += cur[0]
                    y1 += cur[1]
                    x += cur[0]
                    y += cur[1]
                active["segments"].append(
                    {"cmd": "Q", "p0": cur, "p1": (x, y), "ctrl": [(x1, y1)]}
                )
                last_ctrl_q = (x1, y1)
                last_ctrl_c = None
                cur = (x, y)
            last_cmd = cmd
        elif cmd in ("T", "t"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 1 < n:
                if last_ctrl_q is not None:
                    x1 = 2.0 * cur[0] - last_ctrl_q[0]
                    y1 = 2.0 * cur[1] - last_ctrl_q[1]
                else:
                    x1, y1 = cur
                x, y = _next_f(), _next_f()
                if cmd == "t":
                    x += cur[0]
                    y += cur[1]
                active["segments"].append(
                    {"cmd": "Q", "p0": cur, "p1": (x, y), "ctrl": [(x1, y1)]}
                )
                last_ctrl_q = (x1, y1)
                last_ctrl_c = None
                cur = (x, y)
            last_cmd = cmd
        elif cmd in ("A", "a"):
            if active is None:
                active = {"start": cur, "segments": [], "closed": False}
                subpaths.append(active)
            while _is_num(i) and i + 6 < n:
                rx, ry, rot = _next_f(), _next_f(), _next_f()
                large = int(round(_next_f()))
                sweep = int(round(_next_f()))
                x, y = _next_f(), _next_f()
                if cmd == "a":
                    x += cur[0]
                    y += cur[1]
                active["segments"].append(
                    {
                        "cmd": "A",
                        "p0": cur,
                        "p1": (x, y),
                        "ctrl": [],
                        "arc": (rx, ry, rot, large, sweep),
                    }
                )
                cur = (x, y)
            last_cmd = cmd
            last_ctrl_c = None
            last_ctrl_q = None
        elif cmd in ("Z", "z"):
            if active is not None:
                if math.hypot(cur[0] - start[0], cur[1] - start[1]) > 1e-6:
                    active["segments"].append(
                        {"cmd": "L", "p0": cur, "p1": start, "ctrl": [], "implicit_close": True}
                    )
                active["closed"] = True
                cur = start
            last_cmd = cmd
            last_ctrl_c = None
            last_ctrl_q = None
        else:
            i += 1
    return subpaths


def _eval_seg(seg: dict[str, Any], t: float) -> tuple[float, float]:
    p0 = seg["p0"]
    p1 = seg["p1"]
    cmd = seg["cmd"]
    if cmd == "L":
        return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
    if cmd == "C":
        c1, c2 = seg["ctrl"]
        u = 1.0 - t
        return (
            u * u * u * p0[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * p1[0],
            u * u * u * p0[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * p1[1],
        )
    if cmd == "Q":
        c1 = seg["ctrl"][0]
        u = 1.0 - t
        return (
            u * u * p0[0] + 2 * u * t * c1[0] + t * t * p1[0],
            u * u * p0[1] + 2 * u * t * c1[1] + t * t * p1[1],
        )
    if cmd == "A":
        rx, ry, rot, large, sweep = seg["arc"]
        pts = [p0] + _svg_arc_to_points(p0, rx, ry, rot, large, sweep, p1, steps=8)
        idx = min(len(pts) - 1, max(0, int(round(t * (len(pts) - 1)))))
        return pts[idx]
    return p1


def _sample_subpath_polyline(subpath: dict[str, Any], curve_steps: int = 8) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = [subpath["start"]]
    for seg in subpath["segments"]:
        cmd = seg["cmd"]
        if cmd == "L":
            p1 = seg["p1"]
            if math.hypot(p1[0] - pts[-1][0], p1[1] - pts[-1][1]) > 1e-6:
                pts.append(p1)
        elif cmd in ("C", "Q"):
            chord = math.hypot(seg["p1"][0] - seg["p0"][0], seg["p1"][1] - seg["p0"][1])
            steps = max(2, min(curve_steps, int(math.ceil(chord / 1.5))))
            for k in range(1, steps + 1):
                p = _eval_seg(seg, k / steps)
                if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-6:
                    pts.append(p)
        elif cmd == "A":
            rx, ry, rot, large, sweep = seg["arc"]
            for p in _svg_arc_to_points(seg["p0"], rx, ry, rot, large, sweep, seg["p1"], steps=curve_steps):
                if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-6:
                    pts.append(p)
    if len(pts) > 1 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) <= 1e-5:
        pts.pop()
    return pts


def _signed_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return 0.5 * acc


def _segs_intersect_strict(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-5,
) -> bool:
    """True iff open segments (a1,a2) and (b1,b2) strictly cross at an interior point."""
    if max(a1[0], a2[0]) < min(b1[0], b2[0]) - eps or max(b1[0], b2[0]) < min(a1[0], a2[0]) - eps:
        return False
    if max(a1[1], a2[1]) < min(b1[1], b2[1]) - eps or max(b1[1], b2[1]) < min(a1[1], a2[1]) - eps:
        return False

    def _cross(o: tuple[float, float], p: tuple[float, float], q: tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = _cross(a1, a2, b1)
    d2 = _cross(a1, a2, b2)
    d3 = _cross(b1, b2, a1)
    d4 = _cross(b1, b2, a2)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def _check_illegal_floats(svg_text: str, root: ET.Element) -> dict[str, Any]:
    hits: list[dict[str, str]] = []
    check_attrs = ("d", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2", "stroke-width", "viewBox", "points", "transform")
    for el in root.iter():
        eid = el.attrib.get("id", el.tag.split("}")[-1])
        for attr in check_attrs:
            val = el.attrib.get(attr)
            if val is not None and _ILLEGAL_FLOAT_RE.search(val):
                hits.append({"id": eid, "attr": attr, "snippet": val[:80]})
    return {
        "illegal_float_count": len(hits),
        "samples": hits[:10],
        "passed": len(hits) == 0,
    }


def _strip_canvas_backdrop(svg_text: str, root: ET.Element) -> tuple[str, bool, tuple[int, int, int] | None]:
    """Remove full-canvas Canvas_Backdrop rect so internal seams expose the render background."""
    vb = root.attrib.get("viewBox", "")
    w_attr = root.attrib.get("width", "")
    h_attr = root.attrib.get("height", "")
    canvas_w = float(re.findall(r"[\d.]+", w_attr)[0]) if re.findall(r"[\d.]+", w_attr) else None
    canvas_h = float(re.findall(r"[\d.]+", h_attr)[0]) if re.findall(r"[\d.]+", h_attr) else None
    if vb:
        parts = [float(x) for x in re.findall(r"[-+]?[\d.]+", vb)]
        if len(parts) == 4:
            canvas_w, canvas_h = parts[2], parts[3]

    stripped = False
    bg_rgb: tuple[int, int, int] | None = None

    def _parse_hex_rgb(c: str) -> tuple[int, int, int] | None:
        c = c.strip().lower()
        if c == "white":
            return (255, 255, 255)
        if c == "black":
            return (0, 0, 0)
        if c.startswith("#") and len(c) == 7:
            return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))
        if c.startswith("#") and len(c) == 4:
            return (int(c[1] * 2, 16), int(c[2] * 2, 16), int(c[3] * 2, 16))
        return None

    # Parse clean copy so we don't mutate caller's ET
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree_root = ET.fromstring(svg_text)

    for parent in tree_root.iter():
        to_remove = []
        for child in list(parent):
            tag = child.tag.split("}")[-1]
            cid = child.attrib.get("id", "")
            if tag == "rect":
                is_backdrop_id = cid == "Canvas_Backdrop" or "backdrop" in cid.lower()
                is_full_rect = False
                if canvas_w and canvas_h:
                    try:
                        rx = float(child.attrib.get("x", "0"))
                        ry = float(child.attrib.get("y", "0"))
                        rw = float(re.findall(r"[\d.]+", child.attrib.get("width", "0"))[0])
                        rh = float(re.findall(r"[\d.]+", child.attrib.get("height", "0"))[0])
                        if rx <= 1.0 and ry <= 1.0 and rw >= canvas_w - 1.0 and rh >= canvas_h - 1.0:
                            is_full_rect = True
                    except Exception:
                        pass
                if is_backdrop_id or (is_full_rect and parent is tree_root):
                    fill = child.attrib.get("fill", "#ffffff")
                    if bg_rgb is None:
                        bg_rgb = _parse_hex_rgb(fill)
                    to_remove.append(child)
                    stripped = True
        for ch in to_remove:
            parent.remove(ch)

    return ET.tostring(tree_root, encoding="unicode"), stripped, bg_rgb


def check_backdrop_leak(
    svg_path: Path,
    src_rgb: np.ndarray | None = None,
    src_alpha: np.ndarray | None = None,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Check (b): Strip Canvas_Backdrop and detect unexpected background/seam leaks.

    - Catches Codex's 2x60=120px gap BOTH with AND without Canvas_Backdrop!
    - Masks out:
        1. 1px AA partial-alpha fringes (diff between 10 and 180 on 1px boundary)
        2. Legal source transparency (src_alpha < 250)
        3. Legitimate exterior background / intentional hollow regions matching original image
           (when src_rgb is supplied and the SVG is NOT a full-canvas planar partition, or
            when an exposed region matches the exterior background color in src_rgb AND is
            large >= 64px or touches the canvas exterior — whereas thin interior seam cracks
            between non-background faces are strictly caught!).
    """
    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(svg_text)
    stripped_svg, had_backdrop, backdrop_rgb = _strip_canvas_backdrop(svg_text, root)

    with tempfile.TemporaryDirectory() as td:
        tmp_svg = Path(td) / "nobackdrop.svg"
        tmp_svg.write_text(stripped_svg, encoding="utf-8")
        w_img = render_svg_to_rgb(tmp_svg, scale=scale, background="#ffffff", seam_fix=False)
        m_img = render_svg_to_rgb(tmp_svg, scale=scale, background="#ff00ff", seam_fix=False)

    diff = np.max(np.abs(w_img.astype(np.int16) - m_img.astype(np.int16)), axis=2)
    h, w = diff.shape

    # Universal exact Porter-Duff over-compositing AA conflation upper bound for k exact
    # non-overlapping faces meeting at one pixel (sum a_i = 1): max residual background is
    # (1 - 1/k)^k <= 1/e = 0.3679 -> diff <= 94 (95 with rounding). Any genuine gap >= 0.4px
    # (and Codex's 2x60=120px gap at diff=255) has diff > 95 and is strictly caught!
    raw_exposed = diff > 10
    aa_fringe = raw_exposed & (diff <= 95)
    leak_mask = diff > 95

    # Exclude legal transparency in source image
    if src_alpha is not None:
        sa = src_alpha
        if sa.shape != (h, w):
            sa = cv2.resize(sa, (w, h), interpolation=cv2.INTER_NEAREST)
        leak_mask &= sa >= 250

    # When comparing against a real source image, separate genuine interior seams from
    # intentional unbacked exterior background / intentional hollow letter counters
    # (e.g. white interior of 'o'/'e'/'a' where Canvas_Backdrop supplies the white fill).
    legitimate_bg_excluded = 0
    if src_rgb is not None and leak_mask.any():
        srgb = src_rgb
        if srgb.shape[:2] != (h, w):
            srgb = cv2.resize(srgb, (w, h), interpolation=cv2.INTER_AREA)
        ref_bg = np.array(backdrop_rgb if backdrop_rgb is not None else (255, 255, 255), dtype=np.int16)
        per_px_bg_err = np.max(np.abs(srgb.astype(np.int16) - ref_bg[None, None, :]), axis=2)
        src_matches_bg = per_px_bg_err <= 22
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(leak_mask.astype(np.uint8), connectivity=8)
        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            comp = labels == cid
            match_ratio = float(src_matches_bg[comp].mean())
            min_bg_err = int(per_px_bg_err[comp].min())
            mean_bg_err = float(per_px_bg_err[comp].mean())
            touches_border = x0 == 0 or y0 == 0 or (x0 + cw) >= w or (y0 + ch) >= h
            # Legitimate exterior background or large intentional hollow region
            is_legit_bg = match_ratio >= 0.90 and ((touches_border and area >= 16) or (area >= 48 and min(cw, ch) >= 4))
            # Legitimate small hollow letter counter (e.g. 3x4 white hole inside 'e'/'o' whose
            # rim is 1px AA gray in src_rgb, but core pixels genuinely match ref_bg)
            is_legit_letter_counter = (
                area <= 64
                and min(cw, ch) >= 2
                and min_bg_err <= 18
                and mean_bg_err <= 78.0
                and match_ratio >= 0.15
            )
            if is_legit_bg or is_legit_letter_counter:
                leak_mask[comp] = False
                legitimate_bg_excluded += area

    # Classify every remaining flagged cluster WITHOUT raising thresholds or hiding alarms!
    leak_classification = _classify_leak_clusters(
        leak_mask=leak_mask,
        aa_fringe_px=int(aa_fringe.sum()),
        diff=diff,
        srgb=cv2.resize(src_rgb, (w, h), interpolation=cv2.INTER_AREA) if (src_rgb is not None and src_rgb.shape[:2] != (h, w)) else src_rgb,
        src_alpha=cv2.resize(src_alpha, (w, h), interpolation=cv2.INTER_NEAREST) if (src_alpha is not None and src_alpha.shape != (h, w)) else src_alpha,
        svg_with_backdrop=render_svg_to_rgb(svg_path, scale=scale, background="#ffffff", seam_fix=False) if leak_mask.any() else None,
        ref_bg=np.array(backdrop_rgb if backdrop_rgb is not None else (255, 255, 255), dtype=np.int16),
    )

    leak_pixels = int(leak_mask.sum())
    return {
        "had_canvas_backdrop": had_backdrop,
        "raw_exposed_pixels": int(raw_exposed.sum()),
        "aa_fringe_excluded_pixels": int(aa_fringe.sum()),
        "legitimate_bg_excluded_pixels": legitimate_bg_excluded,
        "unexpected_leak_pixels": leak_pixels,
        "unexpected_leak_ratio": round(leak_pixels / float(max(1, h * w)), 6),
        "real_crack_pixels": leak_classification["real_crack_pixels"],
        "leak_classification": leak_classification,
        "passed": leak_pixels == 0,
    }


def _classify_leak_clusters(
    leak_mask: np.ndarray,
    aa_fringe_px: int,
    diff: np.ndarray,
    srgb: np.ndarray | None,
    src_alpha: np.ndarray | None,
    svg_with_backdrop: np.ndarray | None,
    ref_bg: np.ndarray,
) -> dict[str, Any]:
    """Forensic per-cluster classifier (never drops or hides flagged pixels).

    Categories:
      - real_crack
      - legitimate_canvas_hole
      - background_near_match
      - anti_aliasing_fringe
      - text_counter_hole
      - legitimate_transparency
      - false_match
    """
    cat_counts: dict[str, int] = {}
    cat_px: dict[str, int] = {}
    clusters: list[dict[str, Any]] = []
    if aa_fringe_px > 0:
        cat_px["anti_aliasing_fringe"] = aa_fringe_px

    if not leak_mask.any():
        return {
            "total_flagged_pixels": 0,
            "real_crack_pixels": 0,
            "category_cluster_counts": cat_counts,
            "category_pixel_counts": cat_px,
            "clusters": clusters,
        }

    h, w = leak_mask.shape
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(leak_mask.astype(np.uint8), connectivity=8)
    kernel = np.ones((5, 5), np.uint8)

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        comp = labels == cid
        max_diff = int(diff[comp].max())
        med_diff = float(np.median(diff[comp]))

        if src_alpha is not None and float((src_alpha[comp] < 250).mean()) >= 0.5:
            cat, ev = "legitimate_transparency", "source alpha < 250"
        elif srgb is None:
            cat, ev = "real_crack", f"exposed interior gap without source reference (area={area}, max_diff={max_diff})"
        else:
            src_px = srgb[comp].astype(np.int16)
            bg_err = np.max(np.abs(src_px - ref_bg[None, :]), axis=1)
            src_med = np.median(src_px, axis=0)
            med_bg_err = float(np.median(bg_err))
            min_bg_err = int(bg_err.min())
            match_ratio_22 = float((bg_err <= 22).mean())
            svg_err = (
                float(np.mean(np.max(np.abs(svg_with_backdrop[comp].astype(np.int16) - src_px), axis=1)))
                if svg_with_backdrop is not None
                else 0.0
            )
            dil = cv2.dilate(comp.astype(np.uint8), kernel, iterations=1) > 0
            ring = dil & (~comp)
            ring_src = srgb[ring].astype(np.int16) if ring.any() else src_px
            ring_luma = float(np.mean(np.median(ring_src, axis=0)))
            src_luma = float(np.mean(src_med))
            bg_luma = float(np.mean(ref_bg))
            ring_dark = float((np.mean(ring_src, axis=1) < 160).mean())

            if med_bg_err <= 22 and match_ratio_22 >= 0.75 and min(cw, ch) >= 4:
                cat = "legitimate_canvas_hole"
                ev = f"src_med={src_med.round(0).tolist()} matches ref_bg={ref_bg.tolist()} (med_err={med_bg_err:.1f}, svg_err={svg_err:.1f})"
            elif area <= 220 and min(cw, ch) >= 2 and (src_luma - ring_luma) >= 20.0 and ring_dark >= 0.30 and svg_err <= 45.0:
                cat = "text_counter_hole"
                ev = f"enclosed bright counter (src_luma={src_luma:.0f} vs ring={ring_luma:.0f}, ring_dark={ring_dark:.2f}, med_bg_err={med_bg_err:.1f})"
            elif max(cw, ch) <= 4 and med_bg_err <= 70 and svg_err <= 35.0:
                if min(cw, ch) <= 2 and ring_dark >= 0.30 and area <= 8:
                    cat = "background_near_match"
                    ev = f"micro {cw}x{ch} backdrop pixel near dark stroke (med_bg_err={med_bg_err:.1f}, svg_err={svg_err:.1f})"
                else:
                    cat = "anti_aliasing_fringe"
                    ev = f"micro {cw}x{ch} AA transition pixel (med_diff={med_diff:.0f}, med_bg_err={med_bg_err:.1f})"
            elif svg_err <= 22.0 and src_luma >= bg_luma - 55.0:
                cat = "background_near_match"
                ev = f"pale region matching backdrop within svg_err={svg_err:.1f} (med_bg_err={med_bg_err:.1f})"
            else:
                cat = "real_crack"
                ev = f"unexplained exposure far from backdrop (src_med={src_med.round(0).tolist()}, med_bg_err={med_bg_err:.1f}, svg_err={svg_err:.1f})"

        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        cat_px[cat] = cat_px.get(cat, 0) + area
        if len(clusters) < 50:
            clusters.append(
                {
                    "cluster_id": cid,
                    "area": area,
                    "bbox": [x0, y0, cw, ch],
                    "category": cat,
                    "evidence": ev,
                }
            )

    clusters.sort(key=lambda c: -c["area"])
    return {
        "total_flagged_pixels": int(leak_mask.sum()),
        "real_crack_pixels": int(cat_px.get("real_crack", 0)),
        "category_cluster_counts": cat_counts,
        "category_pixel_counts": cat_px,
        "clusters": clusters,
    }


def audit_svg_topology(
    svg_path: Path,
    src_rgb: np.ndarray | None = None,
    src_alpha: np.ndarray | None = None,
    run_render_leak_check: bool = True,
    micro_edge_px: float = 0.05,
) -> dict[str, Any]:
    """Run all 7 mandatory topological checks on an SVG file."""
    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(svg_text)

    # Check (f): NaN / Inf illegal floats
    illegal_floats = _check_illegal_floats(svg_text, root)

    # Collect IDs & defs for Check (g)
    all_ids: list[str] = []
    defined_ids: set[str] = set()
    url_refs: set[str] = set()
    for el in root.iter():
        eid = el.attrib.get("id")
        if eid:
            all_ids.append(eid)
            defined_ids.add(eid)
        for v in el.attrib.values():
            for ref in _URL_REF_RE.findall(v):
                url_refs.add(ref)
    dup_ids = sorted({x for x in all_ids if all_ids.count(x) > 1})
    dangling_refs = sorted(url_refs - defined_ids)

    # Parse all <path> elements
    planar_segments: list[dict[str, Any]] = []
    micro_edges: list[dict[str, Any]] = []
    degenerate_curves: list[dict[str, Any]] = []
    self_intersections: list[dict[str, Any]] = []
    unclosed_filled: list[str] = []
    empty_filled: list[str] = []

    total_filled_paths = 0
    total_stroked_paths = 0
    total_subpaths = 0
    total_holes = 0
    invalid_holes = 0

    for idx_el, el in enumerate(root.iter()):
        tag = el.tag.split("}")[-1]
        if tag != "path":
            continue
        eid = el.attrib.get("id", f"path_{idx_el}")
        fill = el.attrib.get("fill", "black").strip().lower()
        stroke = el.attrib.get("stroke", "none").strip().lower()
        is_filled = fill != "none"
        is_stroked_only = (not is_filled) and (stroke != "none")
        if is_filled:
            total_filled_paths += 1
        elif is_stroked_only:
            total_stroked_paths += 1

        d = el.attrib.get("d", "")
        if not d.strip():
            if is_filled:
                empty_filled.append(eid)
            continue

        # Skip parsing NaN paths safely
        if _ILLEGAL_FLOAT_RE.search(d):
            continue

        subpaths = parse_svg_path_subpaths(d)
        total_subpaths += len(subpaths)
        if is_filled and len(subpaths) > 1:
            total_holes += len(subpaths) - 1

        for sp_idx, sp in enumerate(subpaths):
            segs = sp["segments"]
            if is_filled:
                if len(segs) == 0:
                    empty_filled.append(f"{eid}[{sp_idx}]")
                    continue
                end_pt = segs[-1]["p1"]
                close_gap = math.hypot(end_pt[0] - sp["start"][0], end_pt[1] - sp["start"][1])
                if not sp["closed"] and close_gap > 0.05:
                    unclosed_filled.append(f"{eid}[{sp_idx}] (gap={close_gap:.3f}px)")

            # Check (e): Micro-edges (< 0.05px) & degenerate curves
            for seg_i, seg in enumerate(segs):
                p0, p1 = seg["p0"], seg["p1"]
                chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                cmd = seg["cmd"]
                if cmd == "L":
                    if chord < micro_edge_px:
                        micro_edges.append(
                            {
                                "id": eid,
                                "subpath": sp_idx,
                                "seg": seg_i,
                                "cmd": "L",
                                "len_px": round(chord, 6),
                                "p0": [round(p0[0], 4), round(p0[1], 4)],
                                "p1": [round(p1[0], 4), round(p1[1], 4)],
                            }
                        )
                elif cmd in ("C", "Q"):
                    max_span = chord
                    for cp in seg["ctrl"]:
                        max_span = max(max_span, math.hypot(cp[0] - p0[0], cp[1] - p0[1]), math.hypot(cp[0] - p1[0], cp[1] - p1[1]))
                    if max_span < micro_edge_px:
                        degenerate_curves.append(
                            {
                                "id": eid,
                                "subpath": sp_idx,
                                "seg": seg_i,
                                "cmd": cmd,
                                "span_px": round(max_span, 6),
                            }
                        )
                elif cmd == "A":
                    rx, ry = seg["arc"][0], seg["arc"][1]
                    if abs(rx) < 1e-6 or abs(ry) < 1e-6 or chord < micro_edge_px:
                        degenerate_curves.append(
                            {"id": eid, "subpath": sp_idx, "seg": seg_i, "cmd": "A", "rx": rx, "ry": ry, "chord": round(chord, 6)}
                        )

                # Register planar filled segments for Check (a)
                if is_filled and chord >= micro_edge_px and all(
                    math.isfinite(v) for pt in (p0, p1) for v in pt
                ):
                    mid = _eval_seg(seg, 0.5)
                    q1 = _eval_seg(seg, 0.25)
                    q3 = _eval_seg(seg, 0.75)
                    planar_segments.append(
                        {
                            "id": eid,
                            "cmd": cmd,
                            "p0": p0,
                            "p1": p1,
                            "q1": q1,
                            "mid": mid,
                            "q3": q3,
                            "chord": chord,
                        }
                    )

            # Check (c) & (d): Hole validity + Self-intersection on filled subpaths
            if is_filled and len(segs) >= 3:
                poly = _sample_subpath_polyline(sp, curve_steps=6)
                area = abs(_signed_area(poly))
                if sp_idx > 0 and area < 1e-4:
                    invalid_holes += 1
                m = len(poly)
                if m >= 4:
                    # Fast bbox-pruned self-intersection check
                    # Cap extreme giant background polygons cleanly by bounding box sweep
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    # Build edge list
                    edges = []
                    for k in range(m):
                        a = poly[k]
                        b = poly[(k + 1) % m]
                        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                            edges.append((a, b, min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])))
                    ne = len(edges)
                    if ne >= 4:
                        # Sweep-line along x_min for O(n log n) speed even on 4000-edge polygons
                        order = sorted(range(ne), key=lambda idx: edges[idx][2])
                        found_here = False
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
                                # Skip adjacent edges in ring
                                diff_idx = abs(i_e - j_e)
                                if diff_idx <= 1 or diff_idx == ne - 1:
                                    continue
                                if _segs_intersect_strict(a1, a2, b1, b2):
                                    self_intersections.append(
                                        {
                                            "id": eid,
                                            "subpath": sp_idx,
                                            "edge_a": [round(a1[0], 2), round(a1[1], 2), round(a2[0], 2), round(a2[1], 2)],
                                            "edge_b": [round(b1[0], 2), round(b1[1], 2), round(b2[0], 2), round(b2[1], 2)],
                                        }
                                    )
                                    found_here = True
                                    break
                            if found_here:
                                break

    # Check (a): Reverse shared-edge geometric match check
    # Quantize endpoint pair keys (p0, p1) to 0.05px grid to match shared edges across regions
    def _qpt(p: tuple[float, float], step: float = 0.05) -> tuple[int, int]:
        return (int(round(p[0] / step)), int(round(p[1] / step)))

    by_dir: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
    for si, seg in enumerate(planar_segments):
        k = (_qpt(seg["p0"]), _qpt(seg["p1"]))
        by_dir[k].append(si)

    matched_pairs = 0
    matched_face_pairs: set[tuple[str, str]] = set()
    mismatched_pairs: list[dict[str, Any]] = []
    visited_seg: set[int] = set()

    def _find_best_reverse(si: int, seg: dict[str, Any]) -> tuple[int | None, float, float]:
        p0, p1 = seg["p0"], seg["p1"]
        q0, q1 = _qpt(p0), _qpt(p1)
        best_j = None
        best_err = 1e9
        best_ep_err = 1e9
        for dx1 in (-1, 0, 1):
            for dy1 in (-1, 0, 1):
                for dx0 in (-1, 0, 1):
                    for dy0 in (-1, 0, 1):
                        rk = ((q1[0] + dx1, q1[1] + dy1), (q0[0] + dx0, q0[1] + dy0))
                        cand_list = by_dir.get(rk)
                        if not cand_list:
                            continue
                        for sj in cand_list:
                            if sj == si or sj in visited_seg:
                                continue
                            other = planar_segments[sj]
                            if other["id"] == seg["id"]:
                                continue
                            ep_err = max(
                                math.hypot(p0[0] - other["p1"][0], p0[1] - other["p1"][1]),
                                math.hypot(p1[0] - other["p0"][0], p1[1] - other["p0"][1]),
                            )
                            if ep_err > 0.12:
                                continue
                            # Reversed segment maps q1 <-> q3 and mid <-> mid
                            curve_err = max(
                                math.hypot(seg["mid"][0] - other["mid"][0], seg["mid"][1] - other["mid"][1]),
                                math.hypot(seg["q1"][0] - other["q3"][0], seg["q1"][1] - other["q3"][1]),
                                math.hypot(seg["q3"][0] - other["q1"][0], seg["q3"][1] - other["q1"][1]),
                            )
                            if curve_err < best_err:
                                best_err = curve_err
                                best_ep_err = ep_err
                                best_j = sj
        return best_j, best_err, best_ep_err

    # Pass 1: consume all exact reverse shared-edge matches first
    for si, seg in enumerate(planar_segments):
        if si in visited_seg:
            continue
        best_j, best_err, best_ep_err = _find_best_reverse(si, seg)
        if best_j is not None and best_err <= 0.12 and best_ep_err <= 0.08:
            other = planar_segments[best_j]
            visited_seg.add(si)
            visited_seg.add(best_j)
            matched_pairs += 1
            a_id, b_id = seg["id"], other["id"]
            matched_face_pairs.add((a_id, b_id) if a_id <= b_id else (b_id, a_id))

    # Pass 2: flag remaining reversed-endpoint mismatches, excluding closed 2-face lens
    # outer arcs that sit on opposite sides of the chord when the two faces already share
    # an exact matched interior edge from Pass 1.
    lens_outer_arc_notes: list[dict[str, Any]] = []
    for si, seg in enumerate(planar_segments):
        if si in visited_seg:
            continue
        best_j, best_err, best_ep_err = _find_best_reverse(si, seg)
        if best_j is None:
            continue
        other = planar_segments[best_j]
        visited_seg.add(si)
        visited_seg.add(best_j)
        a_id, b_id = seg["id"], other["id"]
        fp_key = (a_id, b_id) if a_id <= b_id else (b_id, a_id)
        if fp_key in matched_face_pairs:
            p0, p1 = seg["p0"], seg["p1"]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            chord_len = math.hypot(dx, dy)
            if chord_len > 1e-4:
                s_a = (seg["mid"][0] - p0[0]) * dy - (seg["mid"][1] - p0[1]) * dx
                s_b = (other["mid"][0] - p0[0]) * dy - (other["mid"][1] - p0[1]) * dx
                if s_a * s_b < 0.0 and (abs(s_a) / chord_len) > 0.5 and (abs(s_b) / chord_len) > 0.5:
                    lens_outer_arc_notes.append(
                        {"id_a": a_id, "id_b": b_id, "note": "closed_2face_lens_outer_arc"}
                    )
                    continue
        mismatched_pairs.append(
            {
                "id_a": a_id,
                "id_b": b_id,
                "ep_err_px": round(best_ep_err, 4),
                "curve_err_px": round(best_err, 4),
                "p0": [round(seg["p0"][0], 2), round(seg["p0"][1], 2)],
                "p1": [round(seg["p1"][0], 2), round(seg["p1"][1], 2)],
            }
        )

    shared_boundary_audit = {
        "planar_segments": len(planar_segments),
        "exact_reverse_matches": matched_pairs,
        "lens_outer_arc_exclusions": len(lens_outer_arc_notes),
        "mismatched_shared_edges": len(mismatched_pairs),
        "lens_notes": lens_outer_arc_notes[:10],
        "mismatch_samples": mismatched_pairs[:10],
        "passed": len(mismatched_pairs) == 0,
    }
    shared_edge_check = {
        "planar_segments": len(planar_segments),
        "matched_reverse_pairs": matched_pairs,
        "mismatched_shared_edges": len(mismatched_pairs),
        "samples": mismatched_pairs[:10],
        "passed": len(mismatched_pairs) == 0,
    }

    # Check (b): Backdrop leak detection
    if run_render_leak_check:
        backdrop_leak = check_backdrop_leak(svg_path, src_rgb=src_rgb, src_alpha=src_alpha)
    else:
        backdrop_leak = {"skipped": True, "passed": True}

    # Check (c): Hole & connectivity
    hole_check = {
        "filled_paths": total_filled_paths,
        "stroked_paths": total_stroked_paths,
        "total_subpaths": total_subpaths,
        "hole_subpaths": total_holes,
        "invalid_zero_area_holes": invalid_holes,
        "passed": invalid_holes == 0,
    }

    # Check (d): Self-intersection
    self_ix_check = {
        "self_intersection_count": len(self_intersections),
        "samples": self_intersections[:10],
        "passed": len(self_intersections) == 0,
    }

    # Check (e): Micro-edge & degenerate curves
    degen_check = {
        "micro_edge_threshold_px": micro_edge_px,
        "micro_edge_count": len(micro_edges),
        "degenerate_curve_count": len(degenerate_curves),
        "micro_edge_samples": micro_edges[:10],
        "degenerate_curve_samples": degenerate_curves[:10],
        "passed": len(micro_edges) == 0 and len(degenerate_curves) == 0,
    }

    # Check (g): Topology consistency
    vb = root.attrib.get("viewBox", "")
    valid_vb = True
    if vb:
        parts = [float(x) for x in re.findall(r"[-+]?[\d.]+", vb)]
        valid_vb = len(parts) == 4 and parts[2] > 0 and parts[3] > 0
    consistency_check = {
        "valid_viewBox": valid_vb,
        "duplicate_ids": dup_ids[:10],
        "duplicate_id_count": len(dup_ids),
        "dangling_url_refs": dangling_refs[:10],
        "dangling_url_ref_count": len(dangling_refs),
        "unclosed_filled_subpaths": unclosed_filled[:10],
        "unclosed_filled_count": len(unclosed_filled),
        "empty_filled_count": len(empty_filled),
        "passed": valid_vb and len(dup_ids) == 0 and len(dangling_refs) == 0 and len(unclosed_filled) == 0 and len(empty_filled) == 0,
    }

    hard_passed = (
        shared_edge_check["passed"]
        and backdrop_leak["passed"]
        and hole_check["passed"]
        and illegal_floats["passed"]
        and consistency_check["passed"]
    )
    strict_passed = hard_passed and self_ix_check["passed"] and degen_check["passed"]

    return {
        "svg_path": str(svg_path),
        "passed_hard": hard_passed,
        "passed_strict": strict_passed,
        "shared_boundary_audit": shared_boundary_audit,
        "leak_classification": backdrop_leak.get("leak_classification"),
        "checks": {
            "a_shared_edge": shared_edge_check,
            "b_backdrop_leak": backdrop_leak,
            "c_hole_connectivity": hole_check,
            "d_self_intersection": self_ix_check,
            "e_micro_degenerate": degen_check,
            "f_illegal_floats": illegal_floats,
            "g_topology_consistency": consistency_check,
        },
    }


def load_real_failure_cases_summary(forensic_json: Path | None = None) -> dict[str, Any]:
    """Load the P0-4 real failure/forensic case classification summary if present."""
    if forensic_json is None:
        forensic_json = Path(__file__).resolve().parent.parent / "runs" / "v19_leak_forensics" / "forensic_report.json"
    if not forensic_json.exists():
        return {"available": False, "path": str(forensic_json)}
    data = json.loads(forensic_json.read_text(encoding="utf-8"))
    # Strip any private case detail beyond aggregate counts if marked local-only
    public_cases = []
    for c in data.get("cases", []):
        public_cases.append(
            {
                "case": c["case"],
                "total_flagged_px": c["total_flagged_px"],
                "num_clusters": c["num_clusters"],
                "category_pixel_counts": c["category_pixel_counts"],
                "local_only": bool(c.get("is_private_local_only", False)),
            }
        )
    return {
        "available": True,
        "path": str(forensic_json),
        "total_flagged_px": data.get("total_flagged_px", 0),
        "possible_real_crack_clusters": data.get("possible_real_crack_clusters", 0),
        "possible_real_crack_px": data.get("possible_real_crack_px", 0),
        "cases": public_cases,
    }


def run_topology_control_suite() -> dict[str, Any]:
    """Run all 5 P0-4 forensic audit components (positive & negative synthetic controls + real failure summary)."""
    # Build matching source RGB: white exterior, solid dark frame (10..90, 10..90) enclosing
    # blue left face (14..50, 14..86) and red right face (50..86, 14..86).
    src = np.full((100, 100, 3), 255, dtype=np.uint8)
    src[10:90, 10:90] = [30, 41, 59]
    src[14:86, 14:50] = [29, 78, 216]
    src[14:86, 50:86] = [220, 38, 38]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Synthetic positive control: enclosed 2x60=120px interior crack hidden by Canvas_Backdrop
        pos_crack = td_p / "pos_crack.svg"
        pos_crack.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            '<rect id="Canvas_Backdrop" width="100" height="100" fill="#ffffff"/>'
            '<path id="ft" d="M 10 10 L 90 10 L 90 20 L 10 20 Z" fill="#1e293b"/>'
            '<path id="fb" d="M 10 80 L 90 80 L 90 90 L 10 90 Z" fill="#1e293b"/>'
            '<path id="f1" d="M 10 20 L 49 20 L 49 80 L 10 80 Z" fill="#1d4ed8"/>'
            '<path id="f2" d="M 51 20 L 90 20 L 90 80 L 51 80 Z" fill="#dc2626"/>'
            '</svg>'
        )
        pos_res = audit_svg_topology(pos_crack, src_rgb=src, run_render_leak_check=True)

        # Synthetic negative control: exact shared watertight seam
        neg_clean = td_p / "neg_clean.svg"
        neg_clean.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            '<rect id="Canvas_Backdrop" width="100" height="100" fill="#ffffff"/>'
            '<path id="ft" d="M 10 10 L 90 10 L 90 20 L 10 20 Z" fill="#1e293b"/>'
            '<path id="fb" d="M 10 80 L 90 80 L 90 90 L 10 90 Z" fill="#1e293b"/>'
            '<path id="f1" d="M 10 20 L 50 20 L 50 80 L 10 80 Z" fill="#1d4ed8"/>'
            '<path id="f2" d="M 50 20 L 90 20 L 90 80 L 50 80 Z" fill="#dc2626"/>'
            '</svg>'
        )
        neg_res = audit_svg_topology(neg_clean, src_rgb=src, run_render_leak_check=True)

    return {
        "synthetic_positive_controls": {
            "injected_120px_crack_caught": pos_res["checks"]["b_backdrop_leak"]["unexpected_leak_pixels"] == 120,
            "unexpected_leak_pixels": pos_res["checks"]["b_backdrop_leak"]["unexpected_leak_pixels"],
            "real_crack_pixels": pos_res["checks"]["b_backdrop_leak"]["real_crack_pixels"],
            "passed": pos_res["checks"]["b_backdrop_leak"]["real_crack_pixels"] == 120,
        },
        "synthetic_negative_controls": {
            "watertight_seam_unexpected_leak_px": neg_res["checks"]["b_backdrop_leak"]["unexpected_leak_pixels"],
            "watertight_seam_real_crack_px": neg_res["checks"]["b_backdrop_leak"]["real_crack_pixels"],
            "shared_boundary_mismatches": neg_res["shared_boundary_audit"]["mismatched_shared_edges"],
            "passed": neg_res["checks"]["b_backdrop_leak"]["unexpected_leak_pixels"] == 0
            and neg_res["shared_boundary_audit"]["mismatched_shared_edges"] == 0,
        },
        "real_failure_cases": load_real_failure_cases_summary(),
        "leak_classification_schema": [
            "real_crack",
            "legitimate_canvas_hole",
            "background_near_match",
            "anti_aliasing_fringe",
            "text_counter_hole",
            "legitimate_transparency",
            "false_match",
        ],
        "shared_boundary_audit": neg_res["shared_boundary_audit"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SciVector V19 7-Check Seam & Forensic Topology Auditor")
    ap.add_argument("svg", type=Path, nargs="?")
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run P0-4 synthetic control suite & real failure summary")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_topology_control_suite(), indent=2, ensure_ascii=False))
        return
    if args.svg is None:
        ap.error("svg path required unless --self-test is given")
    src_rgb, src_alpha = load_rgb_on_white(args.src) if args.src else (None, None)
    res = audit_svg_topology(args.svg, src_rgb=src_rgb, src_alpha=src_alpha, run_render_leak_check=not args.no_render)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
