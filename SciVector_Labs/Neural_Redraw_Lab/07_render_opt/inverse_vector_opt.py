#!/usr/bin/env python3
"""Topology-Safe Differentiable / Inverse Vector Reconstruction Optimizer (render-lab).

Strictly pure-vector SVG post-optimizer designed for fixed `sci-vector-core-v42a2`
(or compatible layered SVG) outputs inside `Neural_Redraw_Lab/07_render_opt/`.

Two Composable, Watertight Routes:
  - Route A (`grad`): Differentiable Continuous Gradient & Paint Inverse Optimizer
      * Exact SVG 1.1 analytic differentiable rasterization in PyTorch for
        `<linearGradient>` (x1, y1, x2, y2, monotonic offsets, RGB stops) and
        `<radialGradient>` (cx, cy, r, fx, fy with Illustrator-safe ||F-C||<=0.80r,
        optional elliptical gradientTransform, monotonic offsets, RGB stops).
      * Shaded-solid promotion via closed-form PCA/least-squares initialization +
        PyTorch joint refinement (native SVG gradients, zero extra <path>, zero <clipPath>).
      * Exact anti-dark-dip + anti-chroma-spike + monotonic smooth-stop regularization +
        multi-scale Sobel & smooth-shading orientation cosine loss.
      * Synchronizes matching anti-seam hairline strokes (`stroke == old_fill`) so
        color/gradient updates never leave mismatched 0.3px halos.
      * Frozen geometry -> mathematically guaranteed `ShMis == 0`, 0 new cracks, 0 self-ix.

  - Route B (`geom`): Topology-Safe Coupled/Safe-Edge Local Bezier Contour Refinement
      * Watertight Twin Half-Edge B-Rep (`ShMis == 0` by construction): twin edges share
        ONE canonical cubic `(V0, C1, C2, V1)` parameter vector.
      * Hard-locks borders, 2-face lenses, `<clipPath>`/`Layer_Strokes` coincident vertices,
        3+-way T/Y junctions, sharp corners (>36 deg), and tiny high-contrast regions
        (<140 px) to protect pores, arrows, crystal facets, and faint translucent rims.
      * Avoid global pre-fairing on crisp graphics to preserve edge quality.
      * Local narrow-band PyTorch SDF-AA soft-rasterizer + Sobel edge alignment +
        G1/G2 bending/inflection smoothing + foldover/handle-overshoot barrier.
      * Exact bbox-pruned segment-segment self-intersection veto on face + all 1-ring
        twin neighbors (`new_ix <= old_ix`).
      * Compact relative SVG path serialization (`m/l/h/v/c/z`) ONLY for modified faces
        (prevents +40-50% SVG byte inflation).

  - Real-Render Atomic Commit Gate (Per-Object & Per-Image):
      * Uses `resvg_py` when functional, cleanly falling back to the project's official
        persistent Node `sharp`/librsvg daemon (bit-exact with `artisan_iv_eval.py`)
        and logging the active rasterizer backend transparently.
      * After PyTorch optimization, performs a real full-image render and checks EVERY
        modified object's REAL rendered visible-mask error against the pre-opt real render,
        rolling back individual non-improving objects cleanly, then verifies `ShMis == 0`,
        `crack_px <= base_crack_px`, and `check_pure_vector_svg()['pure_vector_ok'] == True`.

STRICT ISOLATION:
  - Read-only access to `SciVector_Core/` and `NeuralVector/`.
  - All writes strictly checked by `common.contract.assert_lab_write_path`.
  - Pure vector compliance verified on every saved SVG.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import re
import resource
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from lxml import etree
from PIL import Image

LAB_ROOT = Path(__file__).resolve().parents[1]
SCIVECTOR_LABS_ROOT = LAB_ROOT.parent
CORE_ROOT = SCIVECTOR_LABS_ROOT.parent / "SciVector_Core"
NEURALVECTOR_SRC = SCIVECTOR_LABS_ROOT / "NeuralVector" / "src"

for _p in (
    str(LAB_ROOT),
    str(CORE_ROOT),
    str(CORE_ROOT / "Artisan_V18_Fork" / "eval"),
    str(NEURALVECTOR_SRC),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.contract import assert_lab_write_path, check_pure_vector_svg, load_rgb_on_white  # noqa: E402
from common.mps_queue import MPSQueueGuard  # noqa: E402
from benchmarks.topology_audit import audit_svg_topology  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
TOKEN_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
URL_RE = re.compile(r"^url\(#([^)]+)\)$", re.IGNORECASE)
TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)")
NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ==============================================================================
# 1. Real SVG Rasterizer Adapter (resvg_py primary, official sharp/librsvg fallback)
# ==============================================================================

_RASTER_BACKEND_NAME: str | None = None


def probe_real_rasterizer() -> str:
    """Detect whether resvg_py is functional; otherwise bind official sharp/librsvg daemon."""
    global _RASTER_BACKEND_NAME
    if _RASTER_BACKEND_NAME is not None:
        return _RASTER_BACKEND_NAME
    try:
        import resvg_py  # type: ignore

        if hasattr(resvg_py, "svg_to_bytes") and callable(resvg_py.svg_to_bytes):
            probe = resvg_py.svg_to_bytes(
                svg_string='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"><rect width="4" height="4" fill="#fff"/></svg>'
            )
            if probe and len(probe) > 8:
                _RASTER_BACKEND_NAME = "resvg_py"
                return _RASTER_BACKEND_NAME
    except Exception:
        pass
    _RASTER_BACKEND_NAME = "sharp_librsvg_daemon (resvg_py native .so unavailable on host)"
    return _RASTER_BACKEND_NAME


def real_render_svg_to_rgb(
    svg_path: Path | None = None,
    *,
    svg_text: str | None = None,
    width: int | None = None,
    height: int | None = None,
    background: str = "#ffffff",
) -> np.ndarray:
    """Render SVG via real raster engine (`resvg_py` if functional, else persistent sharp/librsvg)."""
    backend = probe_real_rasterizer()
    if backend == "resvg_py":
        import resvg_py  # type: ignore

        png_bytes = resvg_py.svg_to_bytes(
            svg_string=svg_text,
            svg_path=str(svg_path) if (svg_path is not None and svg_text is None) else None,
            background=background,
            width=width,
            height=height,
            skip_system_fonts=True,
        )
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        return np.asarray(im, dtype=np.uint8)

    from neuralvector.utils.svg_render import render_svg_to_rgb as sharp_render

    return sharp_render(
        svg_path=svg_path,
        svg_text=svg_text,
        scale=1.0,
        width=width,
        height=height,
        background=background,
    )


# ==============================================================================
# 2. Compact Numeric, Color & Path Geometry Helpers
# ==============================================================================

def fmt(v: float, decimals: int = 2) -> str:
    s = f"{float(v):.{decimals}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def fmt_compact(v: float, decimals: int = 2) -> str:
    """Compact SVG number string (drops leading 0 on (-1, 1) to save bytes)."""
    s = fmt(v, decimals)
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _join_svg_nums(nums: list[str]) -> str:
    out: list[str] = []
    for n in nums:
        if not out:
            out.append(n)
        elif n.startswith("-"):
            out.append(n)
        elif n.startswith(".") and "." in out[-1]:
            out.append(n)
        else:
            out.append(" " + n)
    return "".join(out)


def parse_hex_rgb01(col: str | None) -> np.ndarray | None:
    if not col:
        return None
    m = HEX_RE.match(col.strip())
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def rgb01_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(c) * 255.0), 0, 255)) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb01_luma(rgb: np.ndarray) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) * 255.0


def count_dark_dips(offsets: np.ndarray, colors: np.ndarray) -> int:
    """Exact match to artisan_evaluator suspicious_dark_dip_stops detector."""
    order = np.argsort(offsets)
    cols = colors[order]
    dips = 0
    for k in range(1, len(cols) - 1):
        lp = rgb01_luma(cols[k - 1])
        lc = rgb01_luma(cols[k])
        ln = rgb01_luma(cols[k + 1])
        if min(lp, ln) - lc >= 21.5:
            dips += 1
        c_prev, c_cur, c_next = cols[k - 1] * 255.0, cols[k] * 255.0, cols[k + 1] * 255.0
        mid = 0.5 * (c_prev + c_next)
        if float(np.linalg.norm(c_cur - mid)) >= 27.0 and float(np.linalg.norm(c_prev - c_next)) <= 66.0:
            dips += 1
    return dips


def repair_dark_dip_init(offsets: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Project poisoned mid-stop dark dips / chroma spikes onto clean chord interpolation."""
    order = np.argsort(offsets)
    offs = offsets[order].copy()
    cols = colors[order].copy()
    for _ in range(3):
        changed = False
        for k in range(1, len(cols) - 1):
            lp, lc, ln = rgb01_luma(cols[k - 1]), rgb01_luma(cols[k]), rgb01_luma(cols[k + 1])
            c_prev, c_cur, c_next = cols[k - 1] * 255.0, cols[k] * 255.0, cols[k + 1] * 255.0
            mid = 0.5 * (c_prev + c_next)
            is_dip = (min(lp, ln) - lc >= 18.0) or (
                float(np.linalg.norm(c_cur - mid)) >= 24.0 and float(np.linalg.norm(c_prev - c_next)) <= 70.0
            )
            if is_dip:
                denom = max(float(offs[k + 1] - offs[k - 1]), 1e-4)
                alpha = float(np.clip((offs[k] - offs[k - 1]) / denom, 0.0, 1.0))
                cols[k] = (1.0 - alpha) * cols[k - 1] + alpha * cols[k + 1]
                changed = True
        if not changed:
            break
    out = np.empty_like(colors)
    out[order] = cols
    return out


def parse_subpaths_to_cubics(d_str: str) -> list[tuple[list[np.ndarray], bool]]:
    """Parse SVG path `d` into list of `(list_of_4x2_cubics, is_closed)`."""
    toks = TOKEN_RE.findall(d_str)
    n = len(toks)
    i = 0
    cmd = ""
    cur = np.zeros(2, dtype=np.float64)
    start = np.zeros(2, dtype=np.float64)
    prev_c2: np.ndarray | None = None
    prev_cmd = ""
    out: list[tuple[list[np.ndarray], bool]] = []
    cur_segs: list[np.ndarray] = []

    def nf() -> float:
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    def line_cubic(p0: np.ndarray, p3: np.ndarray) -> np.ndarray:
        c1 = p0 + (p3 - p0) / 3.0
        c2 = p0 + (p3 - p0) * (2.0 / 3.0)
        return np.stack([p0, c1, c2, p3], axis=0)

    while i < n:
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
        if cmd in ("Z", "z"):
            if np.linalg.norm(cur - start) > 1e-4:
                cur_segs.append(line_cubic(cur.copy(), start.copy()))
            if cur_segs:
                out.append((cur_segs, True))
                cur_segs = []
            cur = start.copy()
            prev_c2 = None
            prev_cmd = cmd
            cmd = ""
            continue
        if not cmd:
            break
        rel = cmd.islower()
        uc = cmd.upper()
        try:
            if uc == "M":
                pt = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    pt = cur + pt
                if cur_segs:
                    out.append((cur_segs, False))
                    cur_segs = []
                cur = pt.copy()
                start = pt.copy()
                prev_c2 = None
                prev_cmd = cmd
                cmd = "l" if rel else "L"
            elif uc == "L":
                pt = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    pt = cur + pt
                if np.linalg.norm(pt - cur) > 1e-6:
                    cur_segs.append(line_cubic(cur.copy(), pt.copy()))
                cur = pt
                prev_c2 = None
                prev_cmd = cmd
            elif uc == "H":
                x = nf()
                pt = np.array([cur[0] + x if rel else x, cur[1]], dtype=np.float64)
                if np.linalg.norm(pt - cur) > 1e-6:
                    cur_segs.append(line_cubic(cur.copy(), pt.copy()))
                cur = pt
                prev_c2 = None
                prev_cmd = cmd
            elif uc == "V":
                y = nf()
                pt = np.array([cur[0], cur[1] + y if rel else y], dtype=np.float64)
                if np.linalg.norm(pt - cur) > 1e-6:
                    cur_segs.append(line_cubic(cur.copy(), pt.copy()))
                cur = pt
                prev_c2 = None
                prev_cmd = cmd
            elif uc == "C":
                c1 = np.array([nf(), nf()], dtype=np.float64)
                c2 = np.array([nf(), nf()], dtype=np.float64)
                p3 = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    c1 = cur + c1
                    c2 = cur + c2
                    p3 = cur + p3
                cur_segs.append(np.stack([cur.copy(), c1, c2, p3], axis=0))
                prev_c2 = c2.copy()
                cur = p3
                prev_cmd = cmd
            elif uc == "S":
                c1 = (2.0 * cur - prev_c2) if (prev_c2 is not None and prev_cmd.upper() in ("C", "S")) else cur.copy()
                c2 = np.array([nf(), nf()], dtype=np.float64)
                p3 = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    c2 = cur + c2
                    p3 = cur + p3
                cur_segs.append(np.stack([cur.copy(), c1, c2, p3], axis=0))
                prev_c2 = c2.copy()
                cur = p3
                prev_cmd = cmd
            elif uc == "Q":
                q1 = np.array([nf(), nf()], dtype=np.float64)
                p3 = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    q1 = cur + q1
                    p3 = cur + p3
                c1 = cur + (2.0 / 3.0) * (q1 - cur)
                c2 = p3 + (2.0 / 3.0) * (q1 - p3)
                cur_segs.append(np.stack([cur.copy(), c1, c2, p3], axis=0))
                prev_c2 = q1.copy()
                cur = p3
                prev_cmd = cmd
            elif uc == "T":
                q1 = (2.0 * cur - prev_c2) if (prev_c2 is not None and prev_cmd.upper() in ("Q", "T")) else cur.copy()
                p3 = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    p3 = cur + p3
                c1 = cur + (2.0 / 3.0) * (q1 - cur)
                c2 = p3 + (2.0 / 3.0) * (q1 - p3)
                cur_segs.append(np.stack([cur.copy(), c1, c2, p3], axis=0))
                prev_c2 = q1.copy()
                cur = p3
                prev_cmd = cmd
            elif uc == "A":
                _rx, _ry, _rot, _la, _sw = nf(), nf(), nf(), nf(), nf()
                p3 = np.array([nf(), nf()], dtype=np.float64)
                if rel:
                    p3 = cur + p3
                if np.linalg.norm(p3 - cur) > 1e-6:
                    cur_segs.append(line_cubic(cur.copy(), p3.copy()))
                cur = p3
                prev_c2 = None
                prev_cmd = cmd
            else:
                break
        except (IndexError, ValueError):
            break

    if cur_segs:
        is_cl = np.linalg.norm(cur - start) <= 0.15
        out.append((cur_segs, is_cl))
    return out


def eval_cubic(ctrl: np.ndarray, ts: np.ndarray) -> np.ndarray:
    u = 1.0 - ts
    return (
        (u ** 3)[:, None] * ctrl[0]
        + (3.0 * (u ** 2) * ts)[:, None] * ctrl[1]
        + (3.0 * u * (ts ** 2))[:, None] * ctrl[2]
        + (ts ** 3)[:, None] * ctrl[3]
    )


def unit_tangent(ctrl: np.ndarray, at_end: bool) -> np.ndarray:
    if not at_end:
        v = ctrl[1] - ctrl[0]
        if np.linalg.norm(v) < 1e-5:
            v = ctrl[2] - ctrl[0]
        if np.linalg.norm(v) < 1e-5:
            v = ctrl[3] - ctrl[0]
    else:
        v = ctrl[3] - ctrl[2]
        if np.linalg.norm(v) < 1e-5:
            v = ctrl[3] - ctrl[1]
        if np.linalg.norm(v) < 1e-5:
            v = ctrl[3] - ctrl[0]
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def rasterize_subpaths_mask(
    polys: list[np.ndarray],
    shape_hw: tuple[int, int],
    fill_rule: str = "evenodd",
) -> np.ndarray:
    """Exact SVG evenodd / nonzero polygon mask rasterizer (preserves interior holes)."""
    h, w = shape_hw
    if not polys:
        return np.zeros((h, w), dtype=bool)
    if fill_rule == "evenodd" or len(polys) == 1:
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, polys, 1)
        return m > 0
    wind = np.zeros((h, w), dtype=np.int16)
    tmp = np.zeros((h, w), dtype=np.uint8)
    for p in polys:
        if len(p) < 3:
            continue
        x = p[:, 0].astype(np.float64)
        y = p[:, 1].astype(np.float64)
        area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if abs(area2) < 1e-4:
            continue
        tmp.fill(0)
        cv2.fillPoly(tmp, [p], 1)
        if area2 > 0.0:
            wind += tmp
        else:
            wind -= tmp
    return wind != 0


def _segs_intersect_strict(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    eps: float = 1e-5,
) -> bool:
    if (
        max(a[0], b[0]) < min(c[0], d[0]) - eps
        or max(c[0], d[0]) < min(a[0], b[0]) - eps
        or max(a[1], b[1]) < min(c[1], d[1]) - eps
        or max(c[1], d[1]) < min(a[1], b[1]) - eps
    ):
        return False
    ab = b - a
    cd = d - c
    denom = float(ab[0] * cd[1] - ab[1] * cd[0])
    if abs(denom) < 1e-9:
        return False
    ac = c - a
    t = float(ac[0] * cd[1] - ac[1] * cd[0]) / denom
    u = float(ac[0] * ab[1] - ac[1] * ab[0]) / denom
    return (eps < t < 1.0 - eps) and (eps < u < 1.0 - eps)


def count_face_self_intersections(
    face_loops: list[tuple[list[tuple[int, int]], bool]],
    verts: list[np.ndarray],
    edges: list["SharedEdge"],
    subdiv: int = 4,
    clip_bbox: tuple[float, float, float, float] | None = None,
) -> int:
    """Fast bbox-pruned exact segment-segment self-intersection count on a B-rep face."""
    ts = np.linspace(0.0, 1.0, subdiv + 1)
    segs_a: list[np.ndarray] = []
    segs_b: list[np.ndarray] = []
    segs_loop: list[int] = []
    segs_idx: list[int] = []
    loop_counts: list[int] = []

    for li, (lr, _) in enumerate(face_loops):
        pts_l: list[np.ndarray] = []
        for eid, sgn in lr:
            e = edges[eid]
            ctrl = (
                np.stack([verts[e.v0], e.c1, e.c2, verts[e.v1]], axis=0)
                if sgn == 1
                else np.stack([verts[e.v1], e.c2, e.c1, verts[e.v0]], axis=0)
            )
            ev = eval_cubic(ctrl, ts)
            pts_l.append(ev[:-1])
        if not pts_l:
            loop_counts.append(0)
            continue
        arr = np.vstack(pts_l)
        m = len(arr)
        loop_counts.append(m)
        for k in range(m):
            pa = arr[k]
            pb = arr[(k + 1) % m]
            if clip_bbox is not None:
                cx0, cy0, cx1, cy1 = clip_bbox
                if (
                    max(pa[0], pb[0]) < cx0
                    or min(pa[0], pb[0]) > cx1
                    or max(pa[1], pb[1]) < cy0
                    or min(pa[1], pb[1]) > cy1
                ):
                    continue
            segs_a.append(pa)
            segs_b.append(pb)
            segs_loop.append(li)
            segs_idx.append(k)

    tot = len(segs_a)
    if tot < 3:
        return 0
    A = np.stack(segs_a, axis=0)
    B = np.stack(segs_b, axis=0)
    min_x = np.minimum(A[:, 0], B[:, 0])
    max_x = np.maximum(A[:, 0], B[:, 0])
    min_y = np.minimum(A[:, 1], B[:, 1])
    max_y = np.maximum(A[:, 1], B[:, 1])
    ix = 0
    for i in range(tot):
        li = segs_loop[i]
        ki = segs_idx[i]
        mi = loop_counts[li]
        cand = np.where(
            (min_x[i + 1 :] <= max_x[i] + 1e-4)
            & (max_x[i + 1 :] >= min_x[i] - 1e-4)
            & (min_y[i + 1 :] <= max_y[i] + 1e-4)
            & (max_y[i + 1 :] >= min_y[i] - 1e-4)
        )[0] + (i + 1)
        for j in cand:
            if segs_loop[j] == li:
                kj = segs_idx[j]
                diff = abs(kj - ki)
                if diff <= 1 or diff >= mi - 1:
                    continue
            if _segs_intersect_strict(A[i], B[i], A[j], B[j]):
                ix += 1
    return ix


# ==============================================================================
# 3. SVG Paint Model & Differentiable Analytic Gradient Primitives
# ==============================================================================

@dataclass
class PaintModel:
    kind: str  # "solid" | "linear" | "radial"
    rgb: np.ndarray  # (3,) float32 [0, 1]
    grad_id: str | None = None
    grad_el: etree._Element | None = None
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    r: float = 10.0
    rot_deg: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    has_transform: bool = False
    offsets: np.ndarray | None = None
    colors: np.ndarray | None = None
    fill_opacity: float = 1.0
    has_explicit_opacity: bool = False
    has_matching_antiseam_stroke: bool = False
    modified: bool = False


def parse_radial_transform(tstr: str | None, cx: float, cy: float) -> tuple[float, float, float, bool]:
    if not tstr:
        return 0.0, 1.0, 1.0, False
    rot = 0.0
    sx, sy = 1.0, 1.0
    has_tf = False
    for fn, args in TRANSFORM_RE.findall(tstr):
        nums = [float(x) for x in NUM_RE.findall(args)]
        if fn == "rotate" and nums:
            rot += nums[0]
            has_tf = True
        elif fn == "scale" and nums:
            sx *= nums[0]
            sy *= nums[1] if len(nums) >= 2 else nums[0]
            has_tf = True
        elif fn == "matrix" and len(nums) == 6:
            a, b, c, d, _, _ = nums
            sx = max(0.1, math.hypot(a, b))
            sy = max(0.1, math.hypot(c, d))
            rot = math.degrees(math.atan2(b, a))
            has_tf = True
    return rot, max(0.12, sx), max(0.12, sy), has_tf


def parse_gradient_element(el: etree._Element) -> PaintModel | None:
    ln = etree.QName(el).localname
    gid = el.get("id") or ""
    if (el.get("gradientUnits") or "objectBoundingBox") != "userSpaceOnUse":
        return None
    stops: list[tuple[float, np.ndarray]] = []
    for ch in el:
        if not isinstance(ch.tag, str) or etree.QName(ch).localname != "stop":
            continue
        # Skip gradients with stop-opacity < 1 to avoid breaking translucent fades
        so_s = ch.get("stop-opacity")
        if so_s is not None:
            try:
                if float(so_s) < 0.99:
                    return None
            except ValueError:
                pass
        off_s = (ch.get("offset") or "0").strip()
        off = float(off_s[:-1]) / 100.0 if off_s.endswith("%") else float(off_s or 0.0)
        col = parse_hex_rgb01(ch.get("stop-color"))
        if col is not None:
            stops.append((float(np.clip(off, 0.0, 1.0)), col))
    if len(stops) < 2:
        return None
    stops.sort(key=lambda t: t[0])
    offsets = np.array([s[0] for s in stops], dtype=np.float32)
    colors = np.stack([s[1] for s in stops], axis=0).astype(np.float32)
    mean_rgb = colors.mean(axis=0)

    if ln == "linearGradient":
        x1 = float(el.get("x1") or 0.0)
        y1 = float(el.get("y1") or 0.0)
        x2 = float(el.get("x2") or 10.0)
        y2 = float(el.get("y2") or 0.0)
        return PaintModel(
            kind="linear",
            rgb=mean_rgb,
            grad_id=gid,
            grad_el=el,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            offsets=offsets,
            colors=colors,
        )
    if ln == "radialGradient":
        cx = float(el.get("cx") or 0.0)
        cy = float(el.get("cy") or 0.0)
        fx = float(el.get("fx") if el.get("fx") is not None else cx)
        fy = float(el.get("fy") if el.get("fy") is not None else cy)
        r = max(1.0, float(el.get("r") or 10.0))
        rot_deg, sx, sy, has_tf = parse_radial_transform(el.get("gradientTransform"), cx, cy)
        return PaintModel(
            kind="radial",
            rgb=mean_rgb,
            grad_id=gid,
            grad_el=el,
            cx=cx,
            cy=cy,
            fx=fx,
            fy=fy,
            r=r,
            rot_deg=rot_deg,
            sx=sx,
            sy=sy,
            has_transform=has_tf,
            offsets=offsets,
            colors=colors,
        )
    return None


def eval_stops_torch(t: torch.Tensor, offsets: torch.Tensor, colors: torch.Tensor) -> torch.Tensor:
    """Exact branchless differentiable piecewise-linear SVG gradient stop evaluator."""
    out = colors[0].expand(*t.shape, 3)
    for k in range(offsets.shape[0] - 1):
        denom = torch.clamp(offsets[k + 1] - offsets[k], min=1e-5)
        w = torch.clamp((t - offsets[k]) / denom, 0.0, 1.0)
        out = out + w.unsqueeze(-1) * (colors[k + 1] - colors[k])
    return out


def eval_linear_torch(
    xy: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    offsets: torch.Tensor,
    colors: torch.Tensor,
) -> torch.Tensor:
    v = p2 - p1
    v2 = torch.clamp((v * v).sum(), min=1e-4)
    t = ((xy[..., 0] - p1[0]) * v[0] + (xy[..., 1] - p1[1]) * v[1]) / v2
    t = torch.clamp(t, 0.0, 1.0)
    return eval_stops_torch(t, offsets, colors)


def eval_radial_torch(
    xy: torch.Tensor,
    c: torch.Tensor,
    f_rel: torch.Tensor,
    r: torch.Tensor,
    rot_rad: torch.Tensor,
    sx: torch.Tensor,
    sy: torch.Tensor,
    offsets: torch.Tensor,
    colors: torch.Tensor,
    max_focal_ratio: float = 0.80,
) -> torch.Tensor:
    dx = xy[..., 0] - c[0]
    dy = xy[..., 1] - c[1]
    ca, sa = torch.cos(-rot_rad), torch.sin(-rot_rad)
    rx = dx * ca - dy * sa
    ry = dx * sa + dy * ca
    px = rx / sx + c[0]
    py = ry / sy + c[1]

    # Illustrator/resvg/librsvg safe focal clamp (||F - C|| <= 0.80 * r)
    f_len = torch.sqrt((f_rel * f_rel).sum() + 1e-10)
    max_f = max_focal_ratio * r
    f_scale = torch.clamp(max_f / (f_len + 1e-10), max=1.0)
    fv = f_rel * f_scale

    ddx = px - (c[0] + fv[0])
    ddy = py - (c[1] + fv[1])
    f_dot_d = fv[0] * ddx + fv[1] * ddy
    d2 = ddx * ddx + ddy * ddy
    A = torch.clamp(r * r - (fv[0] * fv[0] + fv[1] * fv[1]), min=1e-3)
    disc = torch.clamp(f_dot_d * f_dot_d + A * d2, min=1e-10)
    t = torch.clamp((f_dot_d + torch.sqrt(disc)) / A, 0.0, 1.0)
    return eval_stops_torch(t, offsets, colors)


def eval_paint_np(xy: np.ndarray, pm: PaintModel) -> np.ndarray:
    with torch.no_grad():
        xy_t = torch.from_numpy(xy.astype(np.float32))
        if pm.kind == "solid":
            rgb = torch.from_numpy(pm.rgb).expand(*xy_t.shape[:-1], 3)
        elif pm.kind == "linear":
            assert pm.offsets is not None and pm.colors is not None
            rgb = eval_linear_torch(
                xy_t,
                torch.tensor([pm.x1, pm.y1], dtype=torch.float32),
                torch.tensor([pm.x2, pm.y2], dtype=torch.float32),
                torch.from_numpy(pm.offsets.astype(np.float32)),
                torch.from_numpy(pm.colors.astype(np.float32)),
            )
        else:
            assert pm.offsets is not None and pm.colors is not None
            rgb = eval_radial_torch(
                xy_t,
                torch.tensor([pm.cx, pm.cy], dtype=torch.float32),
                torch.tensor([pm.fx - pm.cx, pm.fy - pm.cy], dtype=torch.float32),
                torch.tensor(pm.r, dtype=torch.float32),
                torch.tensor(math.radians(pm.rot_deg), dtype=torch.float32),
                torch.tensor(pm.sx, dtype=torch.float32),
                torch.tensor(pm.sy, dtype=torch.float32),
                torch.from_numpy(pm.offsets.astype(np.float32)),
                torch.from_numpy(pm.colors.astype(np.float32)),
            )
        return torch.clamp(rgb, 0.0, 1.0).numpy()


def sobel_2d_torch(img_chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = img_chw.shape[1]
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=img_chw.dtype,
        device=img_chw.device,
    ) / 4.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=img_chw.dtype,
        device=img_chw.device,
    ) / 4.0
    wx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    wy = ky.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    return F.conv2d(img_chw, wx, padding=1, groups=c), F.conv2d(img_chw, wy, padding=1, groups=c)


def point_in_poly_sign_torch(q: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact vectorized even-odd winding sign (-1 inside, +1 outside) in no_grad."""
    with torch.no_grad():
        qx = q[:, 0:1]
        qy = q[:, 1:2]
        ax = a[None, :, 0]
        ay = a[None, :, 1]
        bx = b[None, :, 0]
        by = b[None, :, 1]
        cond_y = (ay > qy) != (by > qy)
        denom = torch.where(torch.abs(by - ay) < 1e-8, torch.full_like(by - ay, 1e-8), by - ay)
        x_int = ax + (qy - ay) * (bx - ax) / denom
        crossings = (cond_y & (qx < x_int)).sum(dim=1)
        inside = (crossings % 2) == 1
        return torch.where(inside, -torch.ones_like(q[:, 0]), torch.ones_like(q[:, 0]))


def init_promoted_gradient(
    xy_in: np.ndarray,
    ref_in: np.ndarray,
    solid_rgb: np.ndarray,
) -> PaintModel | None:
    """Analytically test linear vs radial gradient promotion for a shaded solid region."""
    if len(xy_in) < 40:
        return None
    base_mae = float(np.abs(ref_in - solid_rgb[None, :]).mean()) * 255.0
    if base_mae < 1.35:
        return None

    luma = 0.299 * ref_in[:, 0] + 0.587 * ref_in[:, 1] + 0.114 * ref_in[:, 2]
    # 1. Linear gradient via least-squares luminance plane fit
    A = np.column_stack([xy_in[:, 0], xy_in[:, 1], np.ones(len(xy_in), dtype=np.float32)])
    coef, _, _, _ = np.linalg.lstsq(A, luma, rcond=None)
    gvec = coef[:2]
    gnorm = float(np.linalg.norm(gvec))
    best_pm: PaintModel | None = None
    best_mae = base_mae

    if gnorm > 1e-5:
        u = gvec / gnorm
        proj = xy_in @ u
        p_lo, p_hi = float(np.percentile(proj, 3)), float(np.percentile(proj, 97))
        if p_hi - p_lo >= 2.0:
            center = xy_in.mean(axis=0)
            c_proj = float(center @ u)
            p1 = center + (p_lo - c_proj) * u
            p2 = center + (p_hi - c_proj) * u
            t_lin = np.clip((proj - p_lo) / (p_hi - p_lo), 0.0, 1.0)
            offs = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32)
            cols = np.zeros((4, 3), dtype=np.float32)
            for k, o in enumerate(offs):
                m = np.abs(t_lin - o) <= 0.22
                cols[k] = np.median(ref_in[m], axis=0) if np.any(m) else solid_rgb
            if count_dark_dips(offs, cols) > 0:
                cols = repair_dark_dip_init(offs, cols)
            pm_lin = PaintModel(
                kind="linear",
                rgb=cols.mean(axis=0),
                x1=float(p1[0]),
                y1=float(p1[1]),
                x2=float(p2[0]),
                y2=float(p2[1]),
                offsets=offs,
                colors=cols,
            )
            pred_l = eval_paint_np(xy_in, pm_lin)
            mae_l = float(np.abs(pred_l - ref_in).mean()) * 255.0
            if mae_l < best_mae - 0.22:
                best_mae = mae_l
                best_pm = pm_lin

    # 2. Radial gradient centered on brightest or darkest extreme inside region
    hi_mask = luma >= float(np.percentile(luma, 92))
    lo_mask = luma <= float(np.percentile(luma, 8))
    c_xy = xy_in.mean(axis=0)
    rad_candidates = [xy_in[hi_mask].mean(axis=0), xy_in[lo_mask].mean(axis=0), c_xy]
    for f_xy in rad_candidates:
        dists = np.linalg.norm(xy_in - f_xy[None, :], axis=1)
        r_est = float(np.percentile(dists, 96))
        if r_est < 3.0:
            continue
        t_rad = np.clip(dists / r_est, 0.0, 1.0)
        offs = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32)
        cols = np.zeros((4, 3), dtype=np.float32)
        for k, o in enumerate(offs):
            m = np.abs(t_rad - o) <= 0.22
            cols[k] = np.median(ref_in[m], axis=0) if np.any(m) else solid_rgb
        if count_dark_dips(offs, cols) > 0:
            cols = repair_dark_dip_init(offs, cols)
        # Keep focal within 0.65 * r of center
        df = f_xy - c_xy
        dfn = float(np.linalg.norm(df))
        if dfn > 0.65 * r_est and dfn > 1e-6:
            f_xy = c_xy + df * (0.65 * r_est / dfn)
        pm_rad = PaintModel(
            kind="radial",
            rgb=cols.mean(axis=0),
            cx=float(c_xy[0]),
            cy=float(c_xy[1]),
            fx=float(f_xy[0]),
            fy=float(f_xy[1]),
            r=r_est,
            offsets=offs,
            colors=cols,
        )
        pred_r = eval_paint_np(xy_in, pm_rad)
        mae_r = float(np.abs(pred_r - ref_in).mean()) * 255.0
        if mae_r < best_mae - 0.12:
            best_mae = mae_r
            best_pm = pm_rad

    if best_pm is not None and (base_mae - best_mae) >= 0.25:
        return best_pm
    return None


# ==============================================================================
# 4. Watertight Twin Half-Edge B-Rep & Painter's-Order Z-Visibility Builder
# ==============================================================================

@dataclass
class SharedEdge:
    v0: int
    v1: int
    c1: np.ndarray
    c2: np.ndarray
    faces: list[int]
    is_closed_loop: bool = False
    is_high_contrast: bool = False
    min_face_area: float = 1000.0
    locked_lens: bool = False
    is_straight: bool = False


def build_brep_scene(svg_path: Path, ref_rgb: np.ndarray, base_ren_rgb: np.ndarray) -> dict[str, Any]:
    """Parse SVG into watertight twin half-edge B-rep + exact painter's-order z-visibility buffer."""
    parser = etree.XMLParser(remove_blank_text=False)
    tree = etree.parse(str(svg_path), parser)
    root = tree.getroot()
    h, w = ref_rgb.shape[:2]

    # Parse <defs> gradients
    defs_el = None
    grad_map: dict[str, PaintModel] = {}
    for ch in root:
        if isinstance(ch.tag, str) and etree.QName(ch).localname == "defs":
            defs_el = ch
            for g in ch:
                if not isinstance(g.tag, str):
                    continue
                ln = etree.QName(g).localname
                if ln in ("linearGradient", "radialGradient"):
                    pm = parse_gradient_element(g)
                    if pm is not None and pm.grad_id:
                        grad_map[pm.grad_id] = pm

    # Count gradient sharing so shared gradient definitions are cloned before per-face edits
    grad_ref_count: dict[str, int] = defaultdict(int)
    for el in root.iter():
        if isinstance(el.tag, str):
            f_attr = (el.get("fill") or "").strip()
            m_u = URL_RE.match(f_attr)
            if m_u:
                grad_ref_count[m_u.group(1)] += 1

    # Walk elements in exact painter's order
    target_els: list[etree._Element] = []
    target_subpaths: list[list[tuple[list[np.ndarray], bool]]] = []
    target_fill_rules: list[str] = []
    face_paints: list[PaintModel] = []
    face_bboxes: list[tuple[int, int, int, int]] = []
    face_areas: list[float] = []

    owner_fi = np.full((h, w), -1, dtype=np.int32)
    ext_locked_pts: list[np.ndarray] = []
    ts_r = np.linspace(0.0, 1.0, 5, endpoint=False)

    def _walk(node: etree._Element, in_strokes: bool, in_defs: bool, in_clip: bool) -> None:
        if not isinstance(node.tag, str):
            return
        ln = etree.QName(node).localname
        nid = (node.get("id") or "").lower()
        if ln == "defs" or in_defs:
            return
        if ln == "clipPath" or in_clip:
            for sub in node.iter():
                if isinstance(sub.tag, str) and etree.QName(sub).localname == "path":
                    d_s = sub.get("d") or ""
                    for segs, _ in parse_subpaths_to_cubics(d_s):
                        for seg in segs:
                            ext_locked_pts.append(seg[0])
                            ext_locked_pts.append(seg[3])
            return

        now_strokes = in_strokes or ("stroke" in nid) or ("outline" in nid)
        has_clip_attr = bool(node.get("clip-path"))

        if ln == "g":
            for ch in node:
                _walk(ch, now_strokes, False, False)
            return

        # Non-path foreground primitives (<circle>, <ellipse>, <rect>, <line>) mark occluder (-2)
        if ln in ("circle", "ellipse", "rect", "line", "polyline", "polygon"):
            if ln == "rect":
                try:
                    rw = float(node.get("width") or 0)
                    rh = float(node.get("height") or 0)
                    # Skip full-canvas white backdrop rect
                    if rw >= w * 0.95 and rh >= h * 0.95:
                        return
                    rx = int(round(float(node.get("x") or 0)))
                    ry = int(round(float(node.get("y") or 0)))
                    cv2.rectangle(owner_fi, (rx, ry), (rx + int(round(rw)), ry + int(round(rh))), -2, -1)
                except ValueError:
                    pass
            elif ln == "circle":
                try:
                    cx = int(round(float(node.get("cx") or 0)))
                    cy = int(round(float(node.get("cy") or 0)))
                    r = max(1, int(round(float(node.get("r") or 1))))
                    cv2.circle(owner_fi, (cx, cy), r, -2, -1)
                except ValueError:
                    pass
            elif ln == "ellipse":
                try:
                    cx = int(round(float(node.get("cx") or 0)))
                    cy = int(round(float(node.get("cy") or 0)))
                    rx = max(1, int(round(float(node.get("rx") or 1))))
                    ry = max(1, int(round(float(node.get("ry") or 1))))
                    cv2.ellipse(owner_fi, (cx, cy), (rx, ry), 0, 0, 360, -2, -1)
                except ValueError:
                    pass
            elif ln == "line":
                try:
                    p1 = (int(round(float(node.get("x1") or 0))), int(round(float(node.get("y1") or 0))))
                    p2 = (int(round(float(node.get("x2") or 0))), int(round(float(node.get("y2") or 0))))
                    sw = max(1, int(math.ceil(float(node.get("stroke-width") or 1.0))))
                    cv2.line(owner_fi, p1, p2, -2, sw)
                except ValueError:
                    pass
            return

        if ln != "path":
            return

        d_str = (node.get("d") or "").strip()
        if not d_str:
            return
        sps = parse_subpaths_to_cubics(d_str)
        if not sps:
            return

        fill_attr = (node.get("fill") or "").strip()
        stroke_attr = (node.get("stroke") or "").strip()
        has_transform = bool(node.get("transform"))

        # Rasterize path polygons for z-buffer
        polys_int: list[np.ndarray] = []
        all_pts: list[np.ndarray] = []
        for segs, _ in sps:
            pts_c = [eval_cubic(seg, ts_r) for seg in segs]
            if pts_c:
                pa = np.vstack(pts_c)
                all_pts.append(pa)
                polys_int.append(np.round(pa).astype(np.int32))
        if not polys_int:
            return
        cat_pts = np.vstack(all_pts)
        bx0 = max(0, int(math.floor(cat_pts[:, 0].min())))
        by0 = max(0, int(math.floor(cat_pts[:, 1].min())))
        bx1 = min(w, int(math.ceil(cat_pts[:, 0].max())) + 1)
        by1 = min(h, int(math.ceil(cat_pts[:, 1].max())) + 1)

        # Stroke-only, Layer_Strokes, clipped, or transformed paths -> foreground occluder (-2) & lock vertices
        is_filled = bool(fill_attr) and fill_attr.lower() != "none"
        if now_strokes or has_clip_attr or has_transform or (not is_filled):
            for segs, _ in sps:
                for seg in segs:
                    ext_locked_pts.append(seg[0])
                    ext_locked_pts.append(seg[3])
            if is_filled and (bx1 > bx0 and by1 > by0):
                frule = (node.get("fill-rule") or "nonzero").strip().lower()
                local_polys = [p - np.array([[bx0, by0]], dtype=np.int32) for p in polys_int]
                m = rasterize_subpaths_mask(local_polys, (by1 - by0, bx1 - bx0), frule)
                owner_fi[by0:by1, bx0:bx1][m] = -2
            elif stroke_attr and stroke_attr.lower() != "none":
                try:
                    sw = max(1, int(math.ceil(float(node.get("stroke-width") or 1.2))))
                except ValueError:
                    sw = 2
                for p in polys_int:
                    cv2.polylines(owner_fi, [p], False, -2, sw)
            return

        # Parse PaintModel for editable filled path
        pm: PaintModel | None = None
        m_url = URL_RE.match(fill_attr)
        if m_url:
            gid = m_url.group(1)
            base_pm = grad_map.get(gid)
            if base_pm is not None:
                pm = copy.deepcopy(base_pm)
                # Only allow in-place edit of grad_el if not shared by multiple paths
                pm.grad_el = base_pm.grad_el if grad_ref_count.get(gid, 0) == 1 else None
        else:
            rgb = parse_hex_rgb01(fill_attr)
            if rgb is not None:
                pm = PaintModel(kind="solid", rgb=rgb)

        if pm is None:
            for segs, _ in sps:
                for seg in segs:
                    ext_locked_pts.append(seg[0])
                    ext_locked_pts.append(seg[3])
            if bx1 > bx0 and by1 > by0:
                frule = (node.get("fill-rule") or "nonzero").strip().lower()
                local_polys = [p - np.array([[bx0, by0]], dtype=np.int32) for p in polys_int]
                m = rasterize_subpaths_mask(local_polys, (by1 - by0, bx1 - bx0), frule)
                owner_fi[by0:by1, bx0:bx1][m] = -2
            return

        # Check explicit fill-opacity & matching anti-seam hairline stroke
        op_s = node.get("fill-opacity")
        if op_s is not None:
            try:
                op_v = float(op_s)
                if op_v < 0.995:
                    pm.fill_opacity = op_v
                    pm.has_explicit_opacity = True
            except ValueError:
                pass

        if stroke_attr and stroke_attr.lower() == fill_attr.lower():
            try:
                sw_v = float(node.get("stroke-width") or "0.3")
                if sw_v <= 0.65:
                    pm.has_matching_antiseam_stroke = True
            except ValueError:
                pass

        fi = len(target_els)
        frule = (node.get("fill-rule") or "nonzero").strip().lower()
        area = 0.0
        if bx1 > bx0 and by1 > by0:
            local_polys = [p - np.array([[bx0, by0]], dtype=np.int32) for p in polys_int]
            m = rasterize_subpaths_mask(local_polys, (by1 - by0, bx1 - bx0), frule)
            area = float(m.sum())
            # Translucent shapes still own pixels on top, or mark occluder if very transparent
            if pm.has_explicit_opacity and pm.fill_opacity < 0.85:
                owner_fi[by0:by1, bx0:bx1][m] = -2
                for segs, _ in sps:
                    for seg in segs:
                        ext_locked_pts.append(seg[0])
                        ext_locked_pts.append(seg[3])
                return
            owner_fi[by0:by1, bx0:bx1][m] = fi

        target_els.append(node)
        target_subpaths.append(sps)
        target_fill_rules.append(frule)
        face_paints.append(pm)
        face_bboxes.append((bx0, by0, bx1, by1))
        face_areas.append(area)

    for ch in root:
        _walk(ch, False, False, False)

    # ------------------------------------------------------------------
    # Build Watertight Twin Half-Edge B-Rep (exact match to topology_audit tolerances)
    # ------------------------------------------------------------------
    V_MERGE_R = 0.065
    CELL = 0.20
    verts: list[np.ndarray] = []
    v_grid: dict[tuple[int, int], list[int]] = defaultdict(list)

    def get_or_add_vert(pt: np.ndarray) -> int:
        gx = int(math.floor(pt[0] / CELL))
        gy = int(math.floor(pt[1] / CELL))
        best_v = -1
        best_d2 = V_MERGE_R * V_MERGE_R
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for vid in v_grid.get((gx + dx, gy + dy), ()):
                    d = verts[vid] - pt
                    d2 = float(d[0] * d[0] + d[1] * d[1])
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_v = vid
        if best_v >= 0:
            return best_v
        vid = len(verts)
        verts.append(pt.copy())
        v_grid[(gx, gy)].append(vid)
        return vid

    edges: list[SharedEdge] = []
    edge_lookup: dict[tuple[int, int], list[int]] = defaultdict(list)
    face_loops: list[list[tuple[list[tuple[int, int]], bool]]] = []
    CURVE_TOL = 0.115
    ts_chk = np.array([0.25, 0.50, 0.75], dtype=np.float64)

    for fi, sps in enumerate(target_subpaths):
        f_lps: list[tuple[list[tuple[int, int]], bool]] = []
        for segs, is_closed in sps:
            loop_refs: list[tuple[int, int]] = []
            for seg in segs:
                v0 = get_or_add_vert(seg[0])
                v1 = get_or_add_vert(seg[3])
                c1, c2 = seg[1].copy(), seg[2].copy()
                if v0 == v1:
                    eid = len(edges)
                    edges.append(
                        SharedEdge(
                            v0=v0,
                            v1=v1,
                            c1=c1,
                            c2=c2,
                            faces=[fi],
                            is_closed_loop=True,
                            min_face_area=face_areas[fi],
                        )
                    )
                    loop_refs.append((eid, +1))
                    continue

                key = (min(v0, v1), max(v0, v1))
                matched_eid = -1
                matched_sgn = +1
                pts_me = eval_cubic(np.stack([verts[v0], c1, c2, verts[v1]], axis=0), ts_chk)
                for cand_eid in edge_lookup.get(key, ()):
                    ce = edges[cand_eid]
                    if ce.v0 == v0 and ce.v1 == v1:
                        pts_ce = eval_cubic(np.stack([verts[ce.v0], ce.c1, ce.c2, verts[ce.v1]], axis=0), ts_chk)
                        err = float(np.linalg.norm(pts_me - pts_ce, axis=1).max())
                        if err <= CURVE_TOL:
                            matched_eid = cand_eid
                            matched_sgn = +1
                            break
                    elif ce.v0 == v1 and ce.v1 == v0:
                        pts_ce = eval_cubic(np.stack([verts[ce.v1], ce.c2, ce.c1, verts[ce.v0]], axis=0), ts_chk)
                        err = float(np.linalg.norm(pts_me - pts_ce, axis=1).max())
                        if err <= CURVE_TOL:
                            matched_eid = cand_eid
                            matched_sgn = -1
                            break

                if matched_eid >= 0:
                    ce = edges[matched_eid]
                    if fi not in ce.faces:
                        ce.faces.append(fi)
                    ce.min_face_area = min(ce.min_face_area, face_areas[fi])
                    loop_refs.append((matched_eid, matched_sgn))
                else:
                    eid = len(edges)
                    d_ch = verts[v1] - verts[v0]
                    t1_lin = verts[v0] + d_ch / 3.0
                    t2_lin = verts[v0] + d_ch * (2.0 / 3.0)
                    is_str = (
                        float(np.linalg.norm(c1 - t1_lin)) <= 0.03
                        and float(np.linalg.norm(c2 - t2_lin)) <= 0.03
                    )
                    edges.append(
                        SharedEdge(
                            v0=v0,
                            v1=v1,
                            c1=c1,
                            c2=c2,
                            faces=[fi],
                            is_closed_loop=False,
                            min_face_area=face_areas[fi],
                            is_straight=is_str,
                        )
                    )
                    edge_lookup[key].append(eid)
                    loop_refs.append((eid, +1))
            f_lps.append((loop_refs, is_closed))
        face_loops.append(f_lps)

    # Mark 2-edge lenses, multi-edge (>2 faces) seams, and high-contrast edges
    for fi, f_lps in enumerate(face_loops):
        for lr, _ in f_lps:
            if len(lr) <= 2:
                for eid, _ in lr:
                    edges[eid].locked_lens = True
    for e in edges:
        if len(e.faces) > 2:
            e.locked_lens = True
        if len(e.faces) == 2:
            c0 = face_paints[e.faces[0]].rgb
            c1 = face_paints[e.faces[1]].rgb
            if float(np.linalg.norm(c0 - c1)) * 255.0 >= 42.0:
                e.is_high_contrast = True

    # Global incident edge degree per vertex + external-path vertex locks
    vert_degree: dict[int, int] = defaultdict(int)
    for e in edges:
        if not e.is_closed_loop:
            vert_degree[e.v0] += 1
            vert_degree[e.v1] += 1

    ext_locked_verts: set[int] = set()
    if ext_locked_pts:
        ext_arr = np.stack(ext_locked_pts, axis=0)
        ex_grid: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        for p in ext_arr:
            ex_grid[(int(math.floor(p[0] / 1.0)), int(math.floor(p[1] / 1.0)))].append(p)
        for vid, vp in enumerate(verts):
            gx, gy = int(math.floor(vp[0] / 1.0)), int(math.floor(vp[1] / 1.0))
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for ep in ex_grid.get((gx + dx, gy + dy), ()):
                        if float(np.linalg.norm(vp - ep)) <= 0.55:
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                ext_locked_verts.add(vid)

    return {
        "tree": tree,
        "root": root,
        "defs_el": defs_el,
        "h": h,
        "w": w,
        "owner_fi": owner_fi,
        "target_els": target_els,
        "target_fill_rules": target_fill_rules,
        "face_paints": face_paints,
        "face_bboxes": face_bboxes,
        "face_areas": face_areas,
        "verts": verts,
        "edges": edges,
        "face_loops": face_loops,
        "vert_degree": vert_degree,
        "ext_locked_verts": ext_locked_verts,
        "dirty_faces": set(),
    }


# ==============================================================================
# 5. Route A: Differentiable Continuous Gradient & Paint Inverse Optimization
# ==============================================================================

def _eval_tile_paint_metrics(
    comp: np.ndarray,
    ref_e: np.ndarray,
    eval_m: np.ndarray,
    er_m: np.ndarray,
) -> tuple[float, float, float]:
    mae = float(np.abs(comp[eval_m] - ref_e[eval_m]).mean()) * 255.0
    c_gray = (0.299 * comp[..., 0] + 0.587 * comp[..., 1] + 0.114 * comp[..., 2]) * 255.0
    r_gray = (0.299 * ref_e[..., 0] + 0.587 * ref_e[..., 1] + 0.114 * ref_e[..., 2]) * 255.0
    cgx = cv2.Sobel(c_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 4.0
    cgy = cv2.Sobel(c_gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 4.0
    rgx = cv2.Sobel(r_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 4.0
    rgy = cv2.Sobel(r_gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 4.0
    sob_err = float(np.mean(np.abs(cgx[eval_m] - rgx[eval_m]) + np.abs(cgy[eval_m] - rgy[eval_m])))
    rmag = np.hypot(rgx, rgy)
    cmag = np.hypot(cgx, cgy)
    sm = er_m & (rmag >= 1.5) & (rmag <= 20.0)
    band = float(np.mean(cmag[sm] < 0.35)) if np.any(sm) else 0.0
    return mae, sob_err, band


def optimize_single_face_paint(
    fi: int,
    scene: dict[str, Any],
    ref_rgb01: np.ndarray,
    ren_rgb01: np.ndarray,
    steps: int = 34,
    allow_promote_grad: bool = True,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Differentiable analytic paint optimization for ONE face `fi` (geometry frozen)."""
    pm_orig: PaintModel = scene["face_paints"][fi]
    bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
    h, w = scene["h"], scene["w"]
    pad = 2
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(w, bx1 + pad), min(h, by1 + pad)
    tw, th = x1 - x0, y1 - y0
    if tw < 4 or th < 4:
        return {"status": "skip_tiny"}

    owner_tile = scene["owner_fi"][y0:y1, x0:x1]
    vis_mask = owner_tile == fi
    vis_px = int(vis_mask.sum())
    has_orig_dip = pm_orig.kind in ("linear", "radial") and (
        pm_orig.offsets is not None
        and pm_orig.colors is not None
        and count_dark_dips(pm_orig.offsets, pm_orig.colors) > 0
    )
    if vis_px < (8 if has_orig_dip else 24):
        return {"status": "skip_occluded"}

    vis_eroded = cv2.erode(vis_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(vis_eroded.sum()) < 10:
        vis_eroded = vis_mask

    ref_tile = ref_rgb01[y0:y1, x0:x1]
    ren_tile = ren_rgb01[y0:y1, x0:x1]

    # Fast early skip on already pristine flat solids / clean gradients
    cur_mae = float(np.abs(ren_tile[vis_eroded] - ref_tile[vis_eroded]).mean()) * 255.0
    if (not has_orig_dip) and cur_mae < 0.70:
        return {"status": "skip_clean"}

    stride = 1
    if tw * th > 6400:
        stride = max(2, int(math.ceil(math.sqrt((tw * th) / 6400.0))))

    ys_g = np.arange(0, th, stride, dtype=np.float32)
    xs_g = np.arange(0, tw, stride, dtype=np.float32)
    gy_s, gx_s = np.meshgrid(ys_g, xs_g, indexing="ij")
    xy_grid = np.stack([gx_s + x0 + 0.5, gy_s + y0 + 0.5], axis=-1)
    ref_s = ref_tile[::stride, ::stride]
    ren_s = ren_tile[::stride, ::stride]
    vis_s = vis_mask[::stride, ::stride]
    vis_er_s = vis_eroded[::stride, ::stride]
    if int(vis_er_s.sum()) < 6:
        vis_er_s = vis_s
    if int(vis_er_s.sum()) < 6:
        return {"status": "skip_thin_strided"}
    hs, ws = ref_s.shape[:2]

    # Candidate paint initialization (with shaded-solid promotion & dip repair)
    pm_init = copy.deepcopy(pm_orig)
    pm_init.grad_el = pm_orig.grad_el
    promoted_from_solid = False

    if pm_init.kind in ("linear", "radial"):
        if has_orig_dip and pm_init.offsets is not None and pm_init.colors is not None:
            pm_init.colors = repair_dark_dip_init(pm_init.offsets, pm_init.colors)
    elif pm_init.kind == "solid":
        xy_in = xy_grid[vis_er_s]
        ref_in = ref_s[vis_er_s]
        ref_std = float(ref_in.std(axis=0).mean())
        if allow_promote_grad and int(vis_er_s.sum()) >= 36 and ref_std >= 3.2 / 255.0:
            cand_pm = init_promoted_gradient(xy_in, ref_in, pm_init.rgb)
            if cand_pm is not None:
                cand_pm.has_matching_antiseam_stroke = pm_orig.has_matching_antiseam_stroke
                pm_init = cand_pm
                promoted_from_solid = True
        if not promoted_from_solid:
            # Fast closed-form L1/L2 RGB refinement in NumPy (0.05 ms vs 35 ms PyTorch Adam!)
            opt_rgb = np.clip(0.72 * np.median(ref_in, axis=0) + 0.28 * ref_in.mean(axis=0), 0.0, 1.0).astype(np.float32)
            # Clamp max drift from original solid within 0.14
            delta_c = opt_rgb - pm_orig.rgb
            dn = float(np.linalg.norm(delta_c))
            if dn > 0.14:
                opt_rgb = np.clip(pm_orig.rgb + delta_c * (0.14 / dn), 0.0, 1.0).astype(np.float32)
            if float(np.linalg.norm(opt_rgb - pm_orig.rgb)) * 255.0 < 1.2:
                return {"status": "skip_flat_solid"}
            mae_b = float(np.abs(ren_tile[vis_eroded] - ref_tile[vis_eroded]).mean()) * 255.0
            mae_c = float(np.abs(opt_rgb[None, :] - ref_tile[vis_eroded]).mean()) * 255.0
            d_mae = mae_c - mae_b
            if d_mae > -0.15:
                return {"status": "rolled_back", "reason": "no_solid_gain", "d_mae": round(d_mae, 4)}
            cand_pm = copy.deepcopy(pm_orig)
            cand_pm.rgb = opt_rgb
            cand_pm.modified = True
            scene["face_paints"][fi] = cand_pm
            ren_rgb01[y0:y1, x0:x1][vis_eroded] = opt_rgb
            return {
                "status": "accepted",
                "promoted_grad": False,
                "fixed_dip": False,
                "d_mae": round(d_mae, 4),
                "d_sob": 0.0,
                "d_band": 0.0,
            }

    # Build PyTorch tensors on target device
    xy_t = torch.tensor(xy_grid, dtype=torch.float32, device=device)
    ref_t = torch.tensor(ref_s, dtype=torch.float32, device=device)
    vis_s_t = torch.tensor(vis_s, dtype=torch.bool, device=device)
    vis_er_t = torch.tensor(vis_er_s, dtype=torch.bool, device=device)

    ref_vis_vals = ref_t[vis_er_t]
    ref_mean_t = ref_vis_vals.mean(dim=0)
    ref_min_t = torch.clamp(torch.quantile(ref_vis_vals, 0.02, dim=0) - 0.05, 0.0, 1.0)
    ref_max_t = torch.clamp(torch.quantile(ref_vis_vals, 0.98, dim=0) + 0.05, 0.0, 1.0)
    init_mean_t = torch.tensor(pm_orig.rgb, dtype=torch.float32, device=device)

    param_groups: list[dict[str, Any]] = []
    p_rgb = p_p1 = p_p2 = p_c = p_frel = p_logr = p_rot = p_logsy = p_cols = p_off_logits = None

    if pm_init.kind == "solid":
        p_rgb = torch.tensor(pm_init.rgb, dtype=torch.float32, device=device, requires_grad=True)
        param_groups.append({"params": [p_rgb], "lr": 0.012})
    elif pm_init.kind == "linear":
        assert pm_init.offsets is not None and pm_init.colors is not None
        p_p1 = torch.tensor([pm_init.x1, pm_init.y1], dtype=torch.float32, device=device, requires_grad=True)
        p_p2 = torch.tensor([pm_init.x2, pm_init.y2], dtype=torch.float32, device=device, requires_grad=True)
        p_cols = torch.tensor(pm_init.colors, dtype=torch.float32, device=device, requires_grad=True)
        gaps0 = np.maximum(np.diff(pm_init.offsets), 0.02)
        o0 = float(np.clip(pm_init.offsets[0], 0.0, 0.85))
        oN = float(np.clip(pm_init.offsets[-1], o0 + 0.05, 1.0))
        segs_o = np.concatenate([[max(o0, 1e-3)], gaps0, [max(1.0 - oN, 1e-3)]])
        segs_o = segs_o / segs_o.sum()
        p_off_logits = torch.tensor(
            np.log(np.clip(segs_o, 1e-4, 1.0)), dtype=torch.float32, device=device, requires_grad=True
        )
        param_groups.append({"params": [p_p1, p_p2], "lr": max(0.35, min(tw, th) * 0.016)})
        param_groups.append({"params": [p_cols, p_off_logits], "lr": 0.024})
    else:  # radial
        assert pm_init.offsets is not None and pm_init.colors is not None
        p_c = torch.tensor([pm_init.cx, pm_init.cy], dtype=torch.float32, device=device, requires_grad=True)
        p_frel = torch.tensor(
            [pm_init.fx - pm_init.cx, pm_init.fy - pm_init.cy], dtype=torch.float32, device=device, requires_grad=True
        )
        p_logr = torch.tensor(math.log(max(pm_init.r, 1.5)), dtype=torch.float32, device=device, requires_grad=True)
        p_rot = torch.tensor(math.radians(pm_init.rot_deg), dtype=torch.float32, device=device, requires_grad=True)
        p_logsy = torch.tensor(
            math.log(max(pm_init.sy / max(pm_init.sx, 0.1), 0.15)),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        p_cols = torch.tensor(pm_init.colors, dtype=torch.float32, device=device, requires_grad=True)
        gaps0 = np.maximum(np.diff(pm_init.offsets), 0.02)
        o0 = float(np.clip(pm_init.offsets[0], 0.0, 0.85))
        oN = float(np.clip(pm_init.offsets[-1], o0 + 0.05, 1.0))
        segs_o = np.concatenate([[max(o0, 1e-3)], gaps0, [max(1.0 - oN, 1e-3)]])
        segs_o = segs_o / segs_o.sum()
        p_off_logits = torch.tensor(
            np.log(np.clip(segs_o, 1e-4, 1.0)), dtype=torch.float32, device=device, requires_grad=True
        )
        param_groups.append({"params": [p_c, p_frel], "lr": max(0.30, min(tw, th) * 0.016)})
        param_groups.append({"params": [p_logr, p_rot, p_logsy], "lr": 0.025})
        param_groups.append({"params": [p_cols, p_off_logits], "lr": 0.024})

    # Precompute reference multi-scale Sobel & smooth shading orientation target
    ref_chw = ref_t.permute(2, 0, 1).unsqueeze(0)
    rgx1, rgy1 = sobel_2d_torch(ref_chw)
    r_luma_chw = 0.299 * ref_chw[:, 0:1] + 0.587 * ref_chw[:, 1:2] + 0.114 * ref_chw[:, 2:3]
    rlgx1, rlgy1 = sobel_2d_torch(r_luma_chw)
    rlmag1 = torch.sqrt(rlgx1 ** 2 + rlgy1 ** 2 + 1e-8)
    smooth_sh_mask = vis_er_t[None, None, :, :] & (rlmag1 >= 1.5 / 255.0) & (rlmag1 <= 24.0 / 255.0)
    has_smooth_sh = bool(smooth_sh_mask.any().item())
    use_half = (hs >= 14 and ws >= 14)
    if use_half:
        ref_half = F.avg_pool2d(ref_chw, 2, 2)
        rgx2, rgy2 = sobel_2d_torch(ref_half)
        vis_half = F.avg_pool2d(vis_er_t.float()[None, None], 2, 2) > 0.75
        has_vis_half = bool(vis_half.any().item())
    else:
        has_vis_half = False

    def decode_offsets(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=0)
        return torch.cumsum(probs, dim=0)[:-1]

    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    sx_one = torch.tensor(1.0, dtype=torch.float32, device=device)
    max_r_bound = math.log(max(tw, th) * 4.0 + 40.0)
    mask_sob = vis_er_t[None, None, :, :]
    mask_sob_denom = mask_sob.sum() * 3.0 + 1e-6

    n_steps = 12 if pm_init.kind == "solid" else steps
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        if pm_init.kind == "solid":
            assert p_rgb is not None
            paint_grid = torch.clamp(p_rgb, 0.0, 1.0).expand(hs, ws, 3)
            st_cols = None
        elif pm_init.kind == "linear":
            assert p_p1 is not None and p_p2 is not None and p_off_logits is not None and p_cols is not None
            offs = decode_offsets(p_off_logits)
            st_cols = torch.clamp(p_cols, 0.0, 1.0)
            paint_grid = eval_linear_torch(xy_t, p_p1, p_p2, offs, st_cols)
        else:
            assert (
                p_c is not None
                and p_frel is not None
                and p_logr is not None
                and p_rot is not None
                and p_logsy is not None
                and p_off_logits is not None
                and p_cols is not None
            )
            offs = decode_offsets(p_off_logits)
            st_cols = torch.clamp(p_cols, 0.0, 1.0)
            r_val = torch.exp(torch.clamp(p_logr, math.log(1.5), max_r_bound))
            sy_val = torch.exp(torch.clamp(p_logsy, math.log(0.15), math.log(3.5)))
            paint_grid = eval_radial_torch(xy_t, p_c, p_frel, r_val, p_rot, sx_one, sy_val, offs, st_cols, 0.80)

        diff_in = paint_grid[vis_er_t] - ref_t[vis_er_t]
        loss_pix = 0.72 * diff_in.abs().mean() + 0.28 * (diff_in ** 2).mean()

        loss_sobel = torch.zeros((), dtype=torch.float32, device=device)
        if pm_init.kind != "solid":
            pred_2d = torch.where(vis_s_t.unsqueeze(-1), paint_grid, ref_t)
            pred_chw = pred_2d.permute(2, 0, 1).unsqueeze(0)
            pgx1, pgy1 = sobel_2d_torch(pred_chw)
            loss_sobel = ((pgx1 - rgx1).abs() * mask_sob + (pgy1 - rgy1).abs() * mask_sob).sum() / mask_sob_denom
            if has_smooth_sh:
                p_luma_chw = 0.299 * pred_chw[:, 0:1] + 0.587 * pred_chw[:, 1:2] + 0.114 * pred_chw[:, 2:3]
                plgx1, plgy1 = sobel_2d_torch(p_luma_chw)
                plmag1 = torch.sqrt(plgx1 ** 2 + plgy1 ** 2 + 1e-7)
                cos_sh = (plgx1 * rlgx1 + plgy1 * rlgy1) / (plmag1 * rlmag1 + 1e-6)
                loss_sobel = loss_sobel + 0.065 * (1.0 - cos_sh[smooth_sh_mask]).mean()
            if has_vis_half:
                pred_half = F.avg_pool2d(pred_chw, 2, 2)
                pgx2, pgy2 = sobel_2d_torch(pred_half)
                loss_sobel2 = (
                    (pgx2 - rgx2).abs() * vis_half + (pgy2 - rgy2).abs() * vis_half
                ).sum() / (vis_half.sum() * 3.0 + 1e-6)
                loss_sobel = loss_sobel + 0.65 * loss_sobel2

        cur_mean = paint_grid[vis_er_t].mean(dim=0)
        loss_reg = 0.6 * (F.relu(torch.norm(cur_mean - ref_mean_t) - 0.015) ** 2) + 0.08 * (
            F.relu(torch.norm(cur_mean - init_mean_t) - 0.14) ** 2
        )
        if st_cols is not None and st_cols.shape[0] >= 3:
            st_luma = 0.299 * st_cols[:, 0] + 0.587 * st_cols[:, 1] + 0.114 * st_cols[:, 2]
            # Anti-dark-dip + anti-chroma-spike
            dip_val = torch.minimum(st_luma[:-2], st_luma[2:]) - st_luma[1:-1]
            loss_dip = (F.relu(dip_val - 0.025) ** 2).mean()
            mid_c = 0.5 * (st_cols[:-2] + st_cols[2:])
            dev_mid = torch.norm(st_cols[1:-1] - mid_c, dim=1)
            span_pn = torch.norm(st_cols[:-2] - st_cols[2:], dim=1)
            spike_mask = (span_pn <= 0.28).float()
            loss_spike = (spike_mask * (F.relu(dev_mid - 0.065) ** 2)).mean()
            # Smooth 2nd difference + soft anti-oscillation monotonic luma prior
            loss_scurv = ((st_cols[2:] - 2.0 * st_cols[1:-1] + st_cols[:-2]) ** 2).mean()
            dl = st_luma[1:] - st_luma[:-1]
            loss_osc = (F.relu(-(dl[:-1] * dl[1:]))).mean()
            loss_env = (F.relu(ref_min_t - st_cols) ** 2 + F.relu(st_cols - ref_max_t) ** 2).mean()
            loss_reg = (
                loss_reg
                + 2.4 * loss_dip
                + 2.4 * loss_spike
                + 0.045 * loss_scurv
                + 0.18 * loss_osc
                + 0.28 * loss_env
            )

        loss = loss_pix + 0.35 * loss_sobel + loss_reg
        loss.backward()
        opt.step()
        sched.step()

    # Decode candidate PaintModel
    cand_pm = copy.deepcopy(pm_init)
    cand_pm.grad_el = pm_init.grad_el
    with torch.no_grad():
        if cand_pm.kind == "solid":
            assert p_rgb is not None
            cand_pm.rgb = torch.clamp(p_rgb, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
        elif cand_pm.kind == "linear":
            assert p_p1 is not None and p_p2 is not None and p_off_logits is not None and p_cols is not None
            p1_np = p_p1.detach().cpu().numpy()
            p2_np = p_p2.detach().cpu().numpy()
            cand_pm.x1, cand_pm.y1 = float(p1_np[0]), float(p1_np[1])
            cand_pm.x2, cand_pm.y2 = float(p2_np[0]), float(p2_np[1])
            if math.hypot(cand_pm.x2 - cand_pm.x1, cand_pm.y2 - cand_pm.y1) < 1.0:
                cand_pm.x2 = cand_pm.x1 + 2.0
            cand_pm.offsets = decode_offsets(p_off_logits).detach().cpu().numpy().astype(np.float32)
            cand_pm.colors = torch.clamp(p_cols, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
            cand_pm.rgb = cand_pm.colors.mean(axis=0)
        else:
            assert (
                p_c is not None
                and p_frel is not None
                and p_logr is not None
                and p_rot is not None
                and p_logsy is not None
                and p_off_logits is not None
                and p_cols is not None
            )
            c_np = p_c.detach().cpu().numpy()
            cand_pm.cx, cand_pm.cy = float(c_np[0]), float(c_np[1])
            r_v = float(torch.exp(torch.clamp(p_logr, math.log(1.5), max_r_bound)).item())
            f_v = p_frel.detach().cpu().numpy()
            fn = float(np.linalg.norm(f_v))
            if fn > 0.79 * r_v and fn > 1e-6:
                f_v = f_v * (0.79 * r_v / fn)
            cand_pm.fx = cand_pm.cx + float(f_v[0])
            cand_pm.fy = cand_pm.cy + float(f_v[1])
            cand_pm.r = r_v
            cand_pm.rot_deg = float(math.degrees(float(p_rot.item())))
            cand_pm.sx = 1.0
            cand_pm.sy = float(torch.exp(torch.clamp(p_logsy, math.log(0.15), math.log(3.5))).item())
            cand_pm.has_transform = (abs(cand_pm.rot_deg) > 0.25) or (abs(cand_pm.sy - 1.0) > 0.015)
            cand_pm.offsets = decode_offsets(p_off_logits).detach().cpu().numpy().astype(np.float32)
            cand_pm.colors = torch.clamp(p_cols, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
            cand_pm.rgb = cand_pm.colors.mean(axis=0)
        cand_pm.modified = True

    # Veto: dark dip regression or non-finite values
    if cand_pm.kind in ("linear", "radial"):
        assert cand_pm.offsets is not None and cand_pm.colors is not None
        if not (np.all(np.isfinite(cand_pm.offsets)) and np.all(np.isfinite(cand_pm.colors))):
            return {"status": "rolled_back", "reason": "non_finite"}
        old_dips = (
            count_dark_dips(pm_orig.offsets, pm_orig.colors)
            if (pm_orig.kind in ("linear", "radial") and pm_orig.offsets is not None and pm_orig.colors is not None)
            else 0
        )
        new_dips = count_dark_dips(cand_pm.offsets, cand_pm.colors)
        if new_dips > old_dips or (promoted_from_solid and new_dips > 0):
            return {"status": "rolled_back", "reason": "dark_dip_veto"}

    # Analytic crisp evaluation strictly on eroded interior (`vis_eroded`, exact ~0.2/255
    # parity with real SVG rasterizer — avoids fake 1px AA-border penalty!)
    if tw * th <= 25000:
        yy_f, xx_f = np.meshgrid(
            np.arange(th, dtype=np.float32) + y0 + 0.5,
            np.arange(tw, dtype=np.float32) + x0 + 0.5,
            indexing="ij",
        )
        xy_f = np.stack([xx_f, yy_f], axis=-1)
        paint_f = eval_paint_np(xy_f, cand_pm)
        comp = np.where(vis_eroded[..., None], paint_f, ren_tile)
        mae_b, sob_b, band_b = _eval_tile_paint_metrics(ren_tile, ref_tile, vis_eroded, vis_eroded)
        mae_c, sob_c, band_c = _eval_tile_paint_metrics(comp, ref_tile, vis_eroded, vis_eroded)
    else:
        paint_f = eval_paint_np(xy_grid, cand_pm)
        comp = np.where(vis_er_s[..., None], paint_f, ren_s)
        mae_b, sob_b, band_b = _eval_tile_paint_metrics(ren_s, ref_s, vis_er_s, vis_er_s)
        mae_c, sob_c, band_c = _eval_tile_paint_metrics(comp, ref_s, vis_er_s, vis_er_s)

    d_mae = mae_c - mae_b
    d_sob = sob_c - sob_b
    d_band = band_c - band_b
    min_req_mae = 0.16 if promoted_from_solid else 0.04

    repaired_dip = bool(
        has_orig_dip
        and cand_pm.kind in ("linear", "radial")
        and cand_pm.offsets is not None
        and cand_pm.colors is not None
        and count_dark_dips(cand_pm.offsets, cand_pm.colors) < count_dark_dips(pm_orig.offsets, pm_orig.colors)
    )
    accept = (
        (d_mae <= -min_req_mae and d_sob <= 0.25)
        or (repaired_dip and d_mae <= 0.22 and d_sob <= 0.35)
        or (d_band <= -0.05 and d_mae <= 0.015 and d_sob <= 0.20)
    )
    if not accept:
        return {"status": "rolled_back", "reason": "no_analytic_gain", "d_mae": round(d_mae, 4)}

    scene["face_paints"][fi] = cand_pm
    if comp.shape[:2] == (th, tw):
        ren_rgb01[y0:y1, x0:x1][vis_eroded] = comp[vis_eroded]
    return {
        "status": "accepted",
        "promoted_grad": promoted_from_solid,
        "fixed_dip": repaired_dip,
        "d_mae": round(d_mae, 4),
        "d_sob": round(d_sob, 4),
        "d_band": round(d_band, 4),
    }


# ==============================================================================
# 6. Route B: Topology-Safe Local Bezier Contour Refinement (Coupled B-Rep)
# ==============================================================================

def optimize_single_face_geom(
    fi: int,
    scene: dict[str, Any],
    ref_rgb01: np.ndarray,
    ren_rgb01: np.ndarray,
    steps: int = 30,
    max_move_px: float = 0.55,
) -> dict[str, Any]:
    """Local SDF-AA + Sobel edge-alignment Bezier refinement on coupled B-rep face `fi`.

    Guarantees:
      - Twin edges move identically (`ShMis == 0` by construction).
      - Hard-locked borders, lenses, external-path vertices, T-junctions, sharp corners (>36 deg),
        and tiny high-contrast faces (<140 px).
      - Exact segment-segment self-intersection veto on `fi` AND all 1-ring twin neighbors.
    """
    verts = scene["verts"]
    edges: list[SharedEdge] = scene["edges"]
    face_loops = scene["face_loops"]
    pm_cur: PaintModel = scene["face_paints"][fi]
    owner_fi = scene["owner_fi"]
    h, w = scene["h"], scene["w"]

    loops_fi = face_loops[fi]
    if not loops_fi:
        return {"status": "skip_empty"}

    f_eids_set: set[int] = set()
    f_vids_set: set[int] = set()
    for lr, _ in loops_fi:
        for eid, _ in lr:
            f_eids_set.add(eid)
            f_vids_set.add(edges[eid].v0)
            f_vids_set.add(edges[eid].v1)
    f_eids = sorted(f_eids_set)
    f_vids = sorted(f_vids_set)

    if len(f_eids) > 120 or len(f_eids) < 3:
        return {"status": "skip_edge_count"}
    # Skip purely straight crisp polygons (protects arrows, boxes, crystal facets)
    if all(edges[eid].is_straight for eid in f_eids):
        return {"status": "skip_straight_poly"}

    v_coords = np.array([verts[v] for v in f_vids], dtype=np.float64)
    pad = 4
    x0 = max(0, int(math.floor(v_coords[:, 0].min())) - pad)
    y0 = max(0, int(math.floor(v_coords[:, 1].min())) - pad)
    x1 = min(w, int(math.ceil(v_coords[:, 0].max())) + 1 + pad)
    y1 = min(h, int(math.ceil(v_coords[:, 1].max())) + 1 + pad)
    tw, th = x1 - x0, y1 - y0
    if tw < 6 or th < 6 or tw * th > 16000:
        return {"status": "skip_size"}

    owner_tile = owner_fi[y0:y1, x0:x1]
    vis_mask = owner_tile == fi
    if int(vis_mask.sum()) < 28:
        return {"status": "skip_occluded"}

    frule_fi = scene["target_fill_rules"][fi]
    ts_poly = np.linspace(0.0, 1.0, 5, endpoint=False)
    polys_int = []
    for lr, _ in loops_fi:
        pts_c = []
        for eid, sgn in lr:
            e = edges[eid]
            ctrl = (
                np.stack([verts[e.v0], e.c1, e.c2, verts[e.v1]], axis=0)
                if sgn == 1
                else np.stack([verts[e.v1], e.c2, e.c1, verts[e.v0]], axis=0)
            )
            pts_c.append(eval_cubic(ctrl, ts_poly))
        if pts_c:
            pa = np.vstack(pts_c) - np.array([[x0, y0]], dtype=np.float64)
            polys_int.append(np.round(pa).astype(np.int32))
    poly_bool = rasterize_subpaths_mask(polys_int, (th, tw), frule_fi)

    fg_raw = (poly_bool & (~vis_mask)) | (owner_tile == -2)
    fg_mask = cv2.dilate(fg_raw.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    ref_tile = ref_rgb01[y0:y1, x0:x1]
    ren_tile = ren_rgb01[y0:y1, x0:x1]

    # Clean nearest-exterior color field
    ext_pure = (~poly_bool) & (~fg_mask)
    ext_er = cv2.erode(ext_pure.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if not np.any(ext_er):
        ext_er = ext_pure
    if np.any(ext_er):
        _, labels = cv2.distanceTransformWithLabels(
            (~ext_er).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        ys_z, xs_z = np.where(ext_er)
        lbl_idx = np.clip(labels - 1, 0, len(ys_z) - 1)
        ext_rgb_tile = ren_tile[ys_z[lbl_idx], xs_z[lbl_idx]]
    else:
        ext_rgb_tile = ren_tile.copy()

    d_out = cv2.distanceTransform((~poly_bool).astype(np.uint8), cv2.DIST_L2, 3)
    d_in = cv2.distanceTransform(poly_bool.astype(np.uint8), cv2.DIST_L2, 3)
    band_mask = (((d_out <= 3.0) & (~poly_bool)) | ((d_in <= 3.0) & poly_bool)) & (~fg_mask)
    active_mask = (vis_mask | band_mask) & (~fg_mask)
    if int(band_mask.sum()) < 16 or int(active_mask.sum()) < 28:
        return {"status": "skip_band"}

    # Build vertex lock & max-displacement mask
    vid_to_loc = {v: idx for idx, v in enumerate(f_vids)}
    V0_np = np.array([verts[v] for v in f_vids], dtype=np.float32)
    e_v0_loc = [vid_to_loc[edges[eid].v0] for eid in f_eids]
    e_v1_loc = [vid_to_loc[edges[eid].v1] for eid in f_eids]
    C1_0_np = np.array([edges[eid].c1 for eid in f_eids], dtype=np.float32)
    C2_0_np = np.array([edges[eid].c2 for eid in f_eids], dtype=np.float32)

    vert_degree = scene["vert_degree"]
    ext_locked = scene["ext_locked_verts"]

    v_max_mv = np.full(len(f_vids), max_move_px, dtype=np.float32)
    v_lock_w = np.full(len(f_vids), 0.50, dtype=np.float32)
    loc_inc: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    for li, eid in enumerate(f_eids):
        e = edges[eid]
        if not e.is_closed_loop:
            loc_inc[vid_to_loc[e.v0]].append((li, False))
            loc_inc[vid_to_loc[e.v1]].append((li, True))

    g1_pairs: list[tuple[int, float, int, float]] = []
    for lv, vid in enumerate(f_vids):
        vx, vy = V0_np[lv]
        if (
            vx <= 1.0
            or vx >= w - 2.0
            or vy <= 1.0
            or vy >= h - 2.0
            or vid in ext_locked
            or vert_degree.get(vid, 0) >= 3
        ):
            v_max_mv[lv] = 0.0
            v_lock_w[lv] = 100.0
            continue
        inc = loc_inc.get(lv, [])
        if any(edges[f_eids[li]].locked_lens for li, _ in inc):
            v_max_mv[lv] = 0.0
            v_lock_w[lv] = 100.0
            continue
        min_a = min((edges[f_eids[li]].min_face_area for li, _ in inc), default=1000.0)
        any_hc = any(edges[f_eids[li]].is_high_contrast for li, _ in inc)
        if any_hc and min_a < 140.0:
            v_max_mv[lv] = 0.0
            v_lock_w[lv] = 100.0
            continue
        if any_hc and min_a < 380.0:
            v_max_mv[lv] = min(v_max_mv[lv], 0.30)
            v_lock_w[lv] = 5.0
        if len(inc) == 2:
            (la, enda), (lb, endb) = inc
            ca = np.stack([V0_np[e_v0_loc[la]], C1_0_np[la], C2_0_np[la], V0_np[e_v1_loc[la]]], axis=0)
            cb = np.stack([V0_np[e_v0_loc[lb]], C1_0_np[lb], C2_0_np[lb], V0_np[e_v1_loc[lb]]], axis=0)
            t_in = unit_tangent(ca, True) if enda else -unit_tangent(ca, False)
            t_out = -unit_tangent(cb, True) if endb else unit_tangent(cb, False)
            ang = angle_deg(t_in, t_out)
            if ang <= 32.0:
                g1_pairs.append((la, 1.0 if enda else 0.0, lb, 1.0 if endb else 0.0))
            elif ang > 36.0:
                v_max_mv[lv] = 0.0
                v_lock_w[lv] = 100.0

    edge_free = np.array(
        [0.0 if (edges[eid].locked_lens or edges[eid].is_straight) else 1.0 for eid in f_eids],
        dtype=np.float32,
    )
    if float(v_max_mv.max()) <= 1e-4 and float(edge_free.max()) <= 1e-4:
        return {"status": "skip_locked"}

    # Coordinate grid & frozen paint evaluation on tile
    yy_f, xx_f = np.meshgrid(
        np.arange(th, dtype=np.float32) + y0 + 0.5,
        np.arange(tw, dtype=np.float32) + x0 + 0.5,
        indexing="ij",
    )
    xy_grid = np.stack([xx_f, yy_f], axis=-1)
    paint_grid_np = eval_paint_np(xy_grid, pm_cur)

    # Subsample narrow boundary band <= 600 px
    band_ys, band_xs = np.where(band_mask)
    if len(band_ys) > 600:
        sel = np.linspace(0, len(band_ys) - 1, 600, dtype=np.int64)
        band_ys, band_xs = band_ys[sel], band_xs[sel]

    K_sub = 3
    ts_seg = torch.linspace(0.0, 1.0, K_sub + 1, dtype=torch.float32)
    u_seg = 1.0 - ts_seg
    B_seg = torch.stack(
        [u_seg ** 3, 3 * u_seg ** 2 * ts_seg, 3 * u_seg * ts_seg ** 2, ts_seg ** 3], dim=-1
    )

    eid_to_loc = {eid: li for li, eid in enumerate(f_eids)}
    seg_edge_loc: list[int] = []
    seg_sgn: list[int] = []
    for lr, _ in loops_fi:
        for eid, sgn in lr:
            seg_edge_loc.append(eid_to_loc[eid])
            seg_sgn.append(sgn)

    V0_t = torch.tensor(V0_np, dtype=torch.float32)
    C1_0_t = torch.tensor(C1_0_np, dtype=torch.float32)
    C2_0_t = torch.tensor(C2_0_np, dtype=torch.float32)
    H1_0_t = C1_0_t - V0_t[e_v0_loc]
    H2_0_t = C2_0_t - V0_t[e_v1_loc]
    e_v0_t = torch.tensor(e_v0_loc, dtype=torch.long)
    e_v1_t = torch.tensor(e_v1_loc, dtype=torch.long)
    chord_t = torch.clamp(torch.norm(V0_t[e_v1_t] - V0_t[e_v0_t], dim=1), min=1.2)
    v_max_mv_t = torch.tensor(v_max_mv, dtype=torch.float32)[:, None]
    v_lock_w_t = torch.tensor(v_lock_w, dtype=torch.float32)
    edge_free_t = torch.tensor(edge_free, dtype=torch.float32)[:, None]

    dV = torch.zeros_like(V0_t, requires_grad=True)
    dH1 = torch.zeros_like(H1_0_t, requires_grad=True)
    dH2 = torch.zeros_like(H2_0_t, requires_grad=True)

    q_band_t = torch.tensor(xy_grid[band_ys, band_xs], dtype=torch.float32)
    ref_band_t = torch.tensor(ref_tile[band_ys, band_xs], dtype=torch.float32)
    ext_band_t = torch.tensor(ext_rgb_tile[band_ys, band_xs], dtype=torch.float32)
    paint_band_t = torch.tensor(paint_grid_np[band_ys, band_xs], dtype=torch.float32)
    ref_tile_t = torch.tensor(ref_tile, dtype=torch.float32)
    paint_tile_t = torch.tensor(paint_grid_np, dtype=torch.float32)
    vis_t = torch.tensor(vis_mask, dtype=torch.bool)
    act_t = torch.tensor(active_mask, dtype=torch.bool)

    seg_edge_idx_t = torch.tensor(seg_edge_loc, dtype=torch.long)
    seg_rev_mask_t = torch.tensor([s == -1 for s in seg_sgn], dtype=torch.bool)[:, None, None]

    def eval_polyline_segs(p0_e: torch.Tensor, c1_e: torch.Tensor, c2_e: torch.Tensor, p3_e: torch.Tensor):
        ctrls = torch.stack([p0_e, c1_e, c2_e, p3_e], dim=1)
        pts = torch.einsum("sk,mkd->msd", B_seg, ctrls)
        pts_ord = pts[seg_edge_idx_t]
        pts_dir = torch.where(seg_rev_mask_t, pts_ord.flip(1), pts_ord)
        return pts_dir[:, :-1, :].reshape(-1, 2), pts_dir[:, 1:, :].reshape(-1, 2)

    with torch.no_grad():
        a0, b0 = eval_polyline_segs(V0_t[e_v0_t], C1_0_t, C2_0_t, V0_t[e_v1_t])
        k_near = min(5, a0.shape[0])
        d_s = b0 - a0
        d2_s = (d_s * d_s).sum(-1) + 1e-6
        proj_s = torch.clamp(((q_band_t[:, None, :] - a0[None, :, :]) * d_s[None, :, :]).sum(-1) / d2_s[None, :], 0.0, 1.0)
        cl_s = a0[None, :, :] + proj_s[..., None] * d_s[None, :, :]
        sq_s = ((q_band_t[:, None, :] - cl_s) ** 2).sum(-1)
        near_idx_t = torch.topk(sq_s, k=k_near, dim=1, largest=False).indices

    ref_chw = ref_tile_t.permute(2, 0, 1).unsqueeze(0)
    rgx1, rgy1 = sobel_2d_torch(ref_chw)
    act_sob = act_t[None, None, :, :]
    act_sob_denom = act_sob.sum() * 3.0 + 1e-6

    g1_t = (
        torch.tensor([p[0] for p in g1_pairs], dtype=torch.long),
        torch.tensor([p[1] for p in g1_pairs], dtype=torch.float32)[:, None],
        torch.tensor([p[2] for p in g1_pairs], dtype=torch.long),
        torch.tensor([p[3] for p in g1_pairs], dtype=torch.float32)[:, None],
    ) if g1_pairs else None

    ts_teth = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    u_teth = 1.0 - ts_teth
    bt0 = (u_teth ** 3)[None, :, None]
    bt1 = (3 * u_teth ** 2 * ts_teth)[None, :, None]
    bt2 = (3 * u_teth * ts_teth ** 2)[None, :, None]
    bt3 = (ts_teth ** 3)[None, :, None]
    P_teth0 = bt0 * V0_t[e_v0_t, None, :] + bt1 * C1_0_t[:, None, :] + bt2 * C2_0_t[:, None, :] + bt3 * V0_t[e_v1_t, None, :]

    opt = torch.optim.Adam([{"params": [dV, dH1, dH2], "lr": 0.045}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    tau_aa = 0.45

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        V_cur = V0_t + v_max_mv_t * torch.tanh(dV / torch.clamp(v_max_mv_t, min=0.05))
        p0_e = V_cur[e_v0_t]
        p3_e = V_cur[e_v1_t]
        c1_e = p0_e + H1_0_t + dH1 * edge_free_t
        c2_e = p3_e + H2_0_t + dH2 * edge_free_t
        a_seg, b_seg = eval_polyline_segs(p0_e, c1_e, c2_e, p3_e)

        if step % 4 == 0:
            sign_band = point_in_poly_sign_torch(q_band_t, a_seg, b_seg)

        ai = a_seg[near_idx_t]
        bi = b_seg[near_idx_t]
        ds = bi - ai
        d2s = (ds * ds).sum(-1) + 1e-6
        qa = q_band_t[:, None, :] - ai
        proj = torch.clamp((qa * ds).sum(-1) / d2s, 0.0, 1.0)
        closest = ai + proj[..., None] * ds
        min_dist = torch.sqrt(((q_band_t[:, None, :] - closest) ** 2).sum(-1) + 1e-8).min(dim=1).values
        alpha_band = torch.sigmoid(-(sign_band * min_dist) / tau_aa)
        pred_band = alpha_band[:, None] * paint_band_t + (1.0 - alpha_band[:, None]) * ext_band_t

        diff_bd = pred_band - ref_band_t
        loss_pix = 0.70 * diff_bd.abs().mean() + 0.30 * (diff_bd ** 2).mean()

        pred_2d = ref_tile_t.clone()
        pred_2d[vis_t] = paint_tile_t[vis_t]
        pred_2d[band_ys, band_xs] = pred_band
        pgx1, pgy1 = sobel_2d_torch(pred_2d.permute(2, 0, 1).unsqueeze(0))
        loss_sobel = ((pgx1 - rgx1).abs() * act_sob + (pgy1 - rgy1).abs() * act_sob).sum() / act_sob_denom

        # Smoothness + G1 + intra-cubic inflection suppression + self-ix barrier
        P_cur = bt0 * p0_e[:, None, :] + bt1 * c1_e[:, None, :] + bt2 * c2_e[:, None, :] + bt3 * p3_e[:, None, :]
        loss_teth = ((P_cur - P_teth0) ** 2).mean() * 0.015
        loss_lock = (v_lock_w_t * torch.sum((V_cur - V0_t) ** 2, dim=1)).mean() * 0.010

        b3_v = -p0_e + 3.0 * c1_e - 3.0 * c2_e + p3_e
        b2_0 = p0_e - 2.0 * c1_e + c2_e
        b2_1 = c1_e - 2.0 * c2_e + p3_e
        inv_c2 = 1.0 / (chord_t ** 2)
        loss_curv = (
            torch.sum(b3_v ** 2, dim=1) * inv_c2
            + 0.5 * (torch.sum(b2_0 ** 2, dim=1) + torch.sum(b2_1 ** 2, dim=1)) * inv_c2
        ).mean() * 0.0045

        # Intra-cubic S-curve inflection penalty (cross products of start/end handles vs chord)
        chord_vec = p3_e - p0_e
        h1_v = c1_e - p0_e
        h2_v = p3_e - c2_e
        cr1 = (h1_v[:, 0] * chord_vec[:, 1] - h1_v[:, 1] * chord_vec[:, 0]) * inv_c2
        cr2 = (chord_vec[:, 0] * h2_v[:, 1] - chord_vec[:, 1] * h2_v[:, 0]) * inv_c2
        loss_inflect = F.relu(-(cr1 * cr2)).mean() * 0.025

        loss_g1 = torch.zeros(())
        if g1_t is not None:
            la_t, ea_t, lb_t, eb_t = g1_t
            t1 = ea_t * (p3_e[la_t] - c2_e[la_t]) + (1.0 - ea_t) * (p0_e[la_t] - c1_e[la_t])
            t2 = eb_t * (c2_e[lb_t] - p3_e[lb_t]) + (1.0 - eb_t) * (c1_e[lb_t] - p0_e[lb_t])
            u1 = t1 / (torch.norm(t1, dim=1, keepdim=True) + 1e-4)
            u2 = t2 / (torch.norm(t2, dim=1, keepdim=True) + 1e-4)
            loss_g1 = (1.0 - torch.sum(u1 * u2, dim=1)).mean() * 0.032

        h1_len = torch.norm(h1_v, dim=1)
        h2_len = torch.norm(h2_v, dim=1)
        fold1 = F.relu(-torch.sum(h1_v * chord_vec, dim=1) * inv_c2)
        fold2 = F.relu(-torch.sum(h2_v * chord_vec, dim=1) * inv_c2)
        loss_barrier = 0.06 * (
            F.relu(h1_len / chord_t - 0.68) ** 2
            + F.relu(h2_len / chord_t - 0.68) ** 2
            + fold1 ** 2
            + fold2 ** 2
        ).mean() + 0.005 * (torch.sum(dH1 ** 2, dim=1) + torch.sum(dH2 ** 2, dim=1)).mean()

        loss = loss_pix + 0.35 * loss_sobel + loss_teth + loss_lock + loss_curv + loss_inflect + loss_g1 + loss_barrier
        loss.backward()
        opt.step()
        sched.step()

    # Exact acceptance & zero-new-self-intersection verification on fi + 1-ring twin neighbors
    old_verts_snap = {v: verts[v].copy() for v in f_vids}
    old_edges_snap = {eid: (edges[eid].c1.copy(), edges[eid].c2.copy()) for eid in f_eids}
    affected_faces = sorted({af for eid in f_eids for af in edges[eid].faces})

    with torch.no_grad():
        V_fin = (V0_t + v_max_mv_t * torch.tanh(dV / torch.clamp(v_max_mv_t, min=0.05))).numpy()
        p0_f = V_fin[e_v0_loc]
        p3_f = V_fin[e_v1_loc]
        C1_fin = p0_f + (H1_0_t + dH1 * edge_free_t).numpy()
        C2_fin = p3_f + (H2_0_t + dH2 * edge_free_t).numpy()

    def restore_geom() -> None:
        for vid, v_old in old_verts_snap.items():
            verts[vid] = v_old.copy()
        for eid, (c1_o, c2_o) in old_edges_snap.items():
            edges[eid].c1 = c1_o.copy()
            edges[eid].c2 = c2_o.copy()

    local_clip = (float(x0 - 4), float(y0 - 4), float(x1 + 4), float(y1 + 4))
    old_ix = {af: count_face_self_intersections(face_loops[af], verts, edges, clip_bbox=local_clip) for af in affected_faces}

    def rasterize_alpha_2x() -> np.ndarray:
        ss = 2
        polys_hi = []
        for lr, _ in loops_fi:
            pts_c = []
            for eid, sgn in lr:
                e = edges[eid]
                ctrl = (
                    np.stack([verts[e.v0], e.c1, e.c2, verts[e.v1]], axis=0)
                    if sgn == 1
                    else np.stack([verts[e.v1], e.c2, e.c1, verts[e.v0]], axis=0)
                )
                pts_c.append(eval_cubic(ctrl, ts_poly))
            if pts_c:
                pa = (np.vstack(pts_c) - np.array([[x0, y0]], dtype=np.float64)) * ss
                polys_hi.append(np.round(pa).astype(np.int32))
        mask_hi = rasterize_subpaths_mask(polys_hi, (th * ss, tw * ss), frule_fi).astype(np.uint8) * 255
        a2 = cv2.resize(mask_hi, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return np.where(fg_mask, 0.0, a2)

    alpha_old = rasterize_alpha_2x()

    # Apply temporarily
    for lv, vid in enumerate(f_vids):
        verts[vid] = V_fin[lv].astype(np.float64)
    for li, eid in enumerate(f_eids):
        edges[eid].c1 = C1_fin[li].astype(np.float64)
        edges[eid].c2 = C2_fin[li].astype(np.float64)

    # Check non-finite, micro-edge, and self-intersection vetoes
    for eid in f_eids:
        e = edges[eid]
        if not (
            np.all(np.isfinite(verts[e.v0]))
            and np.all(np.isfinite(verts[e.v1]))
            and np.all(np.isfinite(e.c1))
            and np.all(np.isfinite(e.c2))
        ):
            restore_geom()
            return {"status": "rolled_back", "reason": "non_finite"}
        if (not e.is_closed_loop) and float(np.linalg.norm(verts[e.v1] - verts[e.v0])) < 0.10:
            restore_geom()
            return {"status": "rolled_back", "reason": "micro_edge"}

    for af in affected_faces:
        if count_face_self_intersections(face_loops[af], verts, edges, clip_bbox=local_clip) > old_ix[af]:
            restore_geom()
            return {"status": "rolled_back", "reason": "self_intersection"}

    alpha_new = rasterize_alpha_2x()
    comp = ren_tile.copy()
    da = alpha_new - alpha_old
    exp_m = (da > 0.02) & active_mask
    if np.any(exp_m):
        w_exp = np.clip(da / np.maximum(1.0 - alpha_old, 0.08), 0.0, 1.0)[..., None]
        comp = np.where(exp_m[..., None], w_exp * paint_grid_np + (1.0 - w_exp) * ren_tile, comp)
    shr_m = (da < -0.02) & active_mask
    if np.any(shr_m):
        a_n = alpha_new[..., None]
        comp = np.where(shr_m[..., None], a_n * paint_grid_np + (1.0 - a_n) * ext_rgb_tile, comp)

    mae_b, sob_b, _ = _eval_tile_paint_metrics(ren_tile, ref_tile, active_mask, vis_mask)
    mae_c, sob_c, _ = _eval_tile_paint_metrics(comp, ref_tile, active_mask, vis_mask)
    d_mae = mae_c - mae_b
    d_sob = sob_c - sob_b

    if not ((d_mae <= -0.035 and d_sob <= 0.12) or (d_mae <= -0.015 and d_sob <= -0.08)):
        restore_geom()
        return {"status": "rolled_back", "reason": "no_geom_gain", "d_mae": round(d_mae, 4)}

    for af in affected_faces:
        scene["dirty_faces"].add(af)
    ren_rgb01[y0:y1, x0:x1][active_mask] = comp[active_mask]
    return {
        "status": "accepted",
        "affected_faces": affected_faces,
        "old_verts": old_verts_snap,
        "old_edges": old_edges_snap,
        "d_mae": round(d_mae, 4),
        "d_sob": round(d_sob, 4),
    }


# ==============================================================================
# 7. Compact Relative SVG Serialization (Zero Byte Bloat, Anti-Seam Sync)
# ==============================================================================

def _serialize_loops_compact_relative(
    loops_for_face: list[tuple[list[tuple[int, int]], bool]],
    verts: list[np.ndarray],
    edges: list[SharedEdge],
) -> str:
    """Compact relative SVG path serializer (m/l/h/v/c/z) preserving exact twin coords."""
    d_parts: list[str] = []
    for lr, is_closed in loops_for_face:
        if not lr:
            continue
        eid0, sgn0 = lr[0]
        e0 = edges[eid0]
        p_cur = verts[e0.v0] if sgn0 == +1 else verts[e0.v1]
        # Track rounded serialized cursor so relative coords never accumulate drift!
        cx_s = round(float(p_cur[0]), 2)
        cy_s = round(float(p_cur[1]), 2)
        d_parts.append("M" + _join_svg_nums([fmt_compact(cx_s), fmt_compact(cy_s)]))
        prev_cmd = ""
        for eid, sgn in lr:
            e = edges[eid]
            if sgn == +1:
                c1, c2, p3 = e.c1, e.c2, verts[e.v1]
            else:
                c1, c2, p3 = e.c2, e.c1, verts[e.v0]
            px = round(float(p3[0]), 2)
            py = round(float(p3[1]), 2)
            dx = round(px - cx_s, 2)
            dy = round(py - cy_s, 2)
            t1 = np.array([cx_s, cy_s]) + np.array([dx, dy]) / 3.0
            t2 = np.array([cx_s, cy_s]) + np.array([dx, dy]) * (2.0 / 3.0)
            if float(np.linalg.norm(c1 - t1)) <= 0.025 and float(np.linalg.norm(c2 - t2)) <= 0.025:
                if abs(dy) <= 0.005:
                    cmd = "h"
                    vals = [fmt_compact(dx)]
                elif abs(dx) <= 0.005:
                    cmd = "v"
                    vals = [fmt_compact(dy)]
                else:
                    cmd = "l"
                    vals = [fmt_compact(dx), fmt_compact(dy)]
            else:
                cmd = "c"
                dx1 = round(float(c1[0]) - cx_s, 2)
                dy1 = round(float(c1[1]) - cy_s, 2)
                dx2 = round(float(c2[0]) - cx_s, 2)
                dy2 = round(float(c2[1]) - cy_s, 2)
                vals = [
                    fmt_compact(dx1),
                    fmt_compact(dy1),
                    fmt_compact(dx2),
                    fmt_compact(dy2),
                    fmt_compact(dx),
                    fmt_compact(dy),
                ]
            if cmd == prev_cmd:
                # Chain without repeating command letter
                s_vals = _join_svg_nums(vals)
                if not s_vals.startswith("-"):
                    s_vals = " " + s_vals
                d_parts.append(s_vals)
            else:
                d_parts.append(cmd + _join_svg_nums(vals))
                prev_cmd = cmd
            cx_s, cy_s = px, py
        if is_closed:
            d_parts.append("z")
    return "".join(d_parts)


def serialize_scene_to_svg_bytes(scene: dict[str, Any]) -> tuple[bytes, dict[str, int]]:
    """Serialize current scene state cleanly without mutating original XML outside copies."""
    # Deep-copy XML tree so per-object real-render rollback can re-serialize cleanly!
    root = copy.deepcopy(scene["root"])
    target_orig_els: list[etree._Element] = scene["target_els"]

    # Map original element index by walking root in identical order
    # Better: build id/index mapping using xpath or parallel traversal on copied tree
    orig_root = scene["root"]
    orig_to_idx = {el: idx for idx, el in enumerate(target_orig_els)}
    orig_grad_to_id: dict[etree._Element, str] = {}
    for pm in scene["face_paints"]:
        if pm.grad_el is not None and pm.grad_id:
            orig_grad_to_id[pm.grad_el] = pm.grad_id

    # Parallel traversal to map copied elements cleanly
    copied_targets: list[etree._Element | None] = [None] * len(target_orig_els)
    copied_grads: dict[str, etree._Element] = {}
    defs_el: etree._Element | None = None

    def _pair_walk(n_orig: etree._Element, n_copy: etree._Element) -> None:
        nonlocal defs_el
        idx = orig_to_idx.get(n_orig)
        if idx is not None:
            copied_targets[idx] = n_copy
        if isinstance(n_orig.tag, str):
            ln = etree.QName(n_orig).localname
            if ln == "defs" and defs_el is None:
                defs_el = n_copy
            elif ln in ("linearGradient", "radialGradient"):
                gid = n_copy.get("id")
                if gid:
                    copied_grads[gid] = n_copy
        for co, cc in zip(n_orig, n_copy):
            _pair_walk(co, cc)

    _pair_walk(orig_root, root)
    if defs_el is None:
        defs_el = etree.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, defs_el)

    verts = scene["verts"]
    edges: list[SharedEdge] = scene["edges"]
    face_loops = scene["face_loops"]
    face_paints: list[PaintModel] = scene["face_paints"]
    dirty_faces: set[int] = scene["dirty_faces"]

    # 1. Rewrite ONLY dirty faces using compact relative path serializer
    for fi in sorted(dirty_faces):
        el = copied_targets[fi]
        if el is None:
            continue
        d_new = _serialize_loops_compact_relative(face_loops[fi], verts, edges)
        if d_new:
            el.set("d", d_new)

    # 2. Write modified PaintModels + synchronize anti-seam hairline strokes
    n_updated_grads = 0
    n_promoted_grads = 0
    n_updated_solids = 0
    new_gid = 1

    def set_stops(g_el: etree._Element, offsets: np.ndarray, colors: np.ndarray) -> None:
        for ch in list(g_el):
            g_el.remove(ch)
        order = np.argsort(offsets)
        offs = np.clip(offsets[order], 0.0, 1.0)
        cols = colors[order]
        for o, c in zip(offs, cols):
            st = etree.SubElement(g_el, f"{{{SVG_NS}}}stop")
            st.set("offset", fmt_compact(float(o), 3))
            st.set("stop-color", rgb01_to_hex(c))

    for fi, pm in enumerate(face_paints):
        if not pm.modified:
            continue
        el = copied_targets[fi]
        if el is None:
            continue
        new_fill_str: str | None = None

        if pm.kind == "solid":
            new_fill_str = rgb01_to_hex(pm.rgb)
            el.set("fill", new_fill_str)
            n_updated_solids += 1
        elif pm.kind == "linear":
            assert pm.offsets is not None and pm.colors is not None
            g_el = copied_grads.get(pm.grad_id) if (pm.grad_el is not None and pm.grad_id) else None
            if g_el is not None and etree.QName(g_el).localname == "linearGradient":
                new_fill_str = f"url(#{pm.grad_id})"
                n_updated_grads += 1
            else:
                while f"InvOpt_L{new_gid}" in copied_grads:
                    new_gid += 1
                gid = f"InvOpt_L{new_gid}"
                new_gid += 1
                g_el = etree.SubElement(defs_el, f"{{{SVG_NS}}}linearGradient")
                g_el.set("id", gid)
                g_el.set("gradientUnits", "userSpaceOnUse")
                new_fill_str = f"url(#{gid})"
                el.set("fill", new_fill_str)
                n_promoted_grads += 1
            g_el.set("x1", fmt(pm.x1))
            g_el.set("y1", fmt(pm.y1))
            g_el.set("x2", fmt(pm.x2))
            g_el.set("y2", fmt(pm.y2))
            set_stops(g_el, pm.offsets, pm.colors)
        elif pm.kind == "radial":
            assert pm.offsets is not None and pm.colors is not None
            g_el = copied_grads.get(pm.grad_id) if (pm.grad_el is not None and pm.grad_id) else None
            if g_el is not None and etree.QName(g_el).localname == "radialGradient":
                new_fill_str = f"url(#{pm.grad_id})"
                n_updated_grads += 1
            else:
                while f"InvOpt_R{new_gid}" in copied_grads:
                    new_gid += 1
                gid = f"InvOpt_R{new_gid}"
                new_gid += 1
                g_el = etree.SubElement(defs_el, f"{{{SVG_NS}}}radialGradient")
                g_el.set("id", gid)
                g_el.set("gradientUnits", "userSpaceOnUse")
                new_fill_str = f"url(#{gid})"
                el.set("fill", new_fill_str)
                n_promoted_grads += 1
            g_el.set("cx", fmt(pm.cx))
            g_el.set("cy", fmt(pm.cy))
            g_el.set("fx", fmt(pm.fx))
            g_el.set("fy", fmt(pm.fy))
            g_el.set("r", fmt(max(pm.r, 1.0)))
            if pm.has_transform:
                tf_parts = [f"translate({fmt(pm.cx)} {fmt(pm.cy)})"]
                if abs(pm.rot_deg) > 0.25:
                    tf_parts.append(f"rotate({fmt(pm.rot_deg)})")
                if abs(pm.sy - 1.0) > 0.015:
                    tf_parts.append(f"scale(1 {fmt(pm.sy)})")
                tf_parts.append(f"translate({fmt(-pm.cx)} {fmt(-pm.cy)})")
                g_el.set("gradientTransform", " ".join(tf_parts))
            elif "gradientTransform" in g_el.attrib:
                del g_el.attrib["gradientTransform"]
            set_stops(g_el, pm.offsets, pm.colors)

        # Synchronize matching anti-seam hairline stroke to avoid mismatched 0.3px halos!
        if pm.has_matching_antiseam_stroke and new_fill_str is not None:
            el.set("stroke", new_fill_str)

    svg_bytes = etree.tostring(root, encoding="utf-8", xml_declaration=False)
    stats = {
        "dirty_faces": len(dirty_faces),
        "updated_grads": n_updated_grads,
        "promoted_grads": n_promoted_grads,
        "updated_solids": n_updated_solids,
    }
    return svg_bytes, stats


# ==============================================================================
# 8. Top-Level Inverse Vector Optimizer with Per-Object & Full Real-Render Gate
# ==============================================================================

def _full_mae_u8(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _full_banding_score(ref_u8: np.ndarray, ren_u8: np.ndarray) -> float:
    r_g = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c_g = cv2.cvtColor(ren_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rgx = cv2.Sobel(r_g, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    rgy = cv2.Sobel(r_g, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    cgx = cv2.Sobel(c_g, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    cgy = cv2.Sobel(c_g, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    rmag = np.hypot(rgx, rgy)
    cmag = np.hypot(cgx, cgy)
    sm = (rmag >= 1.5) & (rmag <= 20.0)
    return float(np.mean(cmag[sm] < 0.35)) if np.any(sm) else 0.0


def run_inverse_vector_opt(
    in_svg: Path,
    in_png: Path,
    out_svg: Path,
    mode: str = "grad",
    max_paint_objects: int = 450,
    max_geom_objects: int = 100,
    paint_steps: int = 26,
    geom_steps: int = 24,
    allow_promote_grad: bool = True,
    device_str: str = "cpu",
    verify_topology: bool = True,
) -> dict[str, Any]:
    """Run Route A (`grad`), Route B (`geom`), or `joint` inverse vector optimization.

    Strict atomic guarantees:
      - Per-object REAL-RENDER verification & surgical rollback of any regressing face.
      - Image-level `ShMis == 0`, `crack_px <= base_crack_px`, `pure_vector_ok == True`.
      - If no verified improvement occurs (or any guardrail triggers), copies `in_svg` verbatim!
    """
    assert mode in ("grad", "geom", "joint"), f"Invalid mode: {mode}"
    assert_lab_write_path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    # Single-thread CPU + OpenCV avoids thread-pool contention on small per-object PyTorch graphs
    if device_str == "cpu":
        torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    t0 = time.perf_counter()
    raster_backend = probe_real_rasterizer()

    ref_rgb = load_rgb_on_white(in_png)
    h, w = ref_rgb.shape[:2]
    base_ren = real_render_svg_to_rgb(in_svg, width=w, height=h)
    if base_ren.shape[:2] != (h, w):
        base_ren = cv2.resize(base_ren, (w, h), interpolation=cv2.INTER_AREA)

    base_mae = _full_mae_u8(base_ren, ref_rgb)
    base_band = _full_banding_score(ref_rgb, base_ren)

    ref_rgb01 = ref_rgb.astype(np.float32) / 255.0
    ren_rgb01 = base_ren.astype(np.float32) / 255.0

    t_parse0 = time.perf_counter()
    scene = build_brep_scene(in_svg, ref_rgb, base_ren)
    parse_s = time.perf_counter() - t_parse0

    n_faces = len(scene["target_els"])
    owner_fi = scene["owner_fi"]

    # Pre-score all faces by visible pixel error (and dip/gradient priority)
    err_map = np.abs(ren_rgb01 - ref_rgb01).mean(axis=-1) * 255.0
    face_scores_paint: list[tuple[float, int]] = []
    face_scores_geom: list[tuple[float, int]] = []

    for fi in range(n_faces):
        bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
        if bx1 - bx0 < 4 or by1 - by0 < 4:
            continue
        vis = owner_fi[by0:by1, bx0:bx1] == fi
        vpx = int(vis.sum())
        if vpx < 8:
            continue
        e_mean = float(err_map[by0:by1, bx0:bx1][vis].mean())
        pm = scene["face_paints"][fi]
        has_dip = pm.kind in ("linear", "radial") and (
            pm.offsets is not None and pm.colors is not None and count_dark_dips(pm.offsets, pm.colors) > 0
        )
        # Prioritize dark-dip repairs, existing gradients, and high-error shaded regions
        bonus = 1e6 if has_dip else (2.5 if pm.kind in ("linear", "radial") else 1.0)
        p_score = bonus * (e_mean * math.sqrt(min(vpx, 20000)))
        if has_dip or (vpx >= 24 and e_mean >= 0.75):
            face_scores_paint.append((p_score, fi))

        if mode in ("geom", "joint") and vpx >= 28 and (bx1 - bx0) * (by1 - by0) <= 16000:
            # Score boundary band error for Route B
            b_e = float(err_map[max(0, by0 - 2) : min(h, by1 + 2), max(0, bx0 - 2) : min(w, bx1 + 2)].mean())
            face_scores_geom.append((b_e * math.sqrt(min(vpx, 4000)), fi))

    face_scores_paint.sort(reverse=True)
    face_scores_geom.sort(reverse=True)

    # ------------------------------------------------------------------
    # Stage 1: Route A (Continuous Gradient & Paint Inverse Optimization)
    # ------------------------------------------------------------------
    t_a0 = time.perf_counter()
    route_a_stats: dict[str, Any] = {
        "selected": 0,
        "analytic_accepted": 0,
        "analytic_rolled_back": 0,
        "real_render_kept": 0,
        "real_render_reverted": 0,
        "promoted_grads": 0,
        "fixed_dips": 0,
        "wall_s": 0.0,
    }
    paint_orig_backup: dict[int, PaintModel] = {}
    paint_had_dip: set[int] = set()

    if mode in ("grad", "joint"):
        device = torch.device(device_str)
        sel_a = [fi for _, fi in face_scores_paint[:max_paint_objects]]
        route_a_stats["selected"] = len(sel_a)
        for fi in sel_a:
            orig_pm = copy.deepcopy(scene["face_paints"][fi])
            orig_pm.grad_el = scene["face_paints"][fi].grad_el
            res = optimize_single_face_paint(
                fi=fi,
                scene=scene,
                ref_rgb01=ref_rgb01,
                ren_rgb01=ren_rgb01,
                steps=paint_steps,
                allow_promote_grad=allow_promote_grad,
                device=device,
            )
            if res["status"] == "accepted":
                paint_orig_backup[fi] = orig_pm
                if res.get("fixed_dip"):
                    paint_had_dip.add(fi)
                route_a_stats["analytic_accepted"] += 1
                if res.get("promoted_grad"):
                    route_a_stats["promoted_grads"] += 1
                if res.get("fixed_dip"):
                    route_a_stats["fixed_dips"] += 1
            elif res["status"] == "rolled_back":
                route_a_stats["analytic_rolled_back"] += 1

        # REAL-RENDER PER-OBJECT ATOMIC GATE for Route A (1 real render checks ALL modified objects!)
        if paint_orig_backup:
            cand_bytes_a, _ = serialize_scene_to_svg_bytes(scene)
            cand_ren_a = real_render_svg_to_rgb(svg_text=cand_bytes_a.decode("utf-8"), width=w, height=h)
            if cand_ren_a.shape[:2] != (h, w):
                cand_ren_a = cv2.resize(cand_ren_a, (w, h), interpolation=cv2.INTER_AREA)

            reverted_a: list[int] = []
            for fi, orig_pm in list(paint_orig_backup.items()):
                bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
                vis = owner_fi[by0:by1, bx0:bx1] == fi
                if not np.any(vis):
                    continue
                ref_p = ref_rgb[by0:by1, bx0:bx1][vis].astype(np.float32)
                b_p = base_ren[by0:by1, bx0:bx1][vis].astype(np.float32)
                c_p = cand_ren_a[by0:by1, bx0:bx1][vis].astype(np.float32)
                mae_b_real = float(np.abs(b_p - ref_p).mean())
                mae_c_real = float(np.abs(c_p - ref_p).mean())
                # Keep if real rendered MAE improved OR dip repaired with <= 0.15 real MAE slack
                keep = (mae_c_real < mae_b_real - 0.015) or (fi in paint_had_dip and mae_c_real <= mae_b_real + 0.15)
                if not keep:
                    scene["face_paints"][fi] = orig_pm
                    reverted_a.append(fi)
            route_a_stats["real_render_reverted"] = len(reverted_a)
            route_a_stats["real_render_kept"] = len(paint_orig_backup) - len(reverted_a)
            # Refresh real baseline render after Route A before Route B!
            if route_a_stats["real_render_kept"] > 0:
                if reverted_a:
                    post_a_bytes, _ = serialize_scene_to_svg_bytes(scene)
                    post_a_ren = real_render_svg_to_rgb(svg_text=post_a_bytes.decode("utf-8"), width=w, height=h)
                    if post_a_ren.shape[:2] != (h, w):
                        post_a_ren = cv2.resize(post_a_ren, (w, h), interpolation=cv2.INTER_AREA)
                else:
                    post_a_ren = cand_ren_a
                ren_rgb01 = post_a_ren.astype(np.float32) / 255.0
            else:
                post_a_ren = base_ren
        else:
            post_a_ren = base_ren
    else:
        post_a_ren = base_ren
    route_a_stats["wall_s"] = round(time.perf_counter() - t_a0, 3)

    # ------------------------------------------------------------------
    # Stage 2: Route B (Topology-Safe Coupled Local Bezier Contour Refinement)
    # ------------------------------------------------------------------
    t_b0 = time.perf_counter()
    route_b_stats: dict[str, Any] = {
        "selected": 0,
        "analytic_accepted": 0,
        "analytic_rolled_back": 0,
        "self_ix_vetoed": 0,
        "real_render_kept": 0,
        "real_render_reverted": 0,
        "wall_s": 0.0,
    }
    geom_commits: list[dict[str, Any]] = []
    # Keep full geometry snapshot before Route B for clean full-stage rollback if needed
    pre_b_verts = [v.copy() for v in scene["verts"]] if mode in ("geom", "joint") else None
    pre_b_edges = [(e.c1.copy(), e.c2.copy()) for e in scene["edges"]] if mode in ("geom", "joint") else None

    if mode in ("geom", "joint"):
        sel_b = [fi for _, fi in face_scores_geom[:max_geom_objects]]
        route_b_stats["selected"] = len(sel_b)
        # Enforce 1-ring vertex disjointness among edited faces in a single pass so
        # each accepted face's real-render rollback is strictly independent & crack-free!
        used_verts_pass: set[int] = set()
        for fi in sel_b:
            f_vids = {
                v
                for lr, _ in scene["face_loops"][fi]
                for eid, _ in lr
                for v in (scene["edges"][eid].v0, scene["edges"][eid].v1)
            }
            if f_vids & used_verts_pass:
                continue
            res = optimize_single_face_geom(
                fi=fi,
                scene=scene,
                ref_rgb01=ref_rgb01,
                ren_rgb01=ren_rgb01,
                steps=geom_steps,
            )
            if res["status"] == "accepted":
                used_verts_pass.update(f_vids)
                geom_commits.append({"fi": fi, **res})
                route_b_stats["analytic_accepted"] += 1
            elif res["status"] == "rolled_back":
                route_b_stats["analytic_rolled_back"] += 1
                if res.get("reason") == "self_intersection":
                    route_b_stats["self_ix_vetoed"] += 1

        # REAL-RENDER PER-OBJECT ATOMIC GATE for Route B (disjoint coupled components!)
        if geom_commits:
            cand_bytes_b, _ = serialize_scene_to_svg_bytes(scene)
            cand_ren_b = real_render_svg_to_rgb(svg_text=cand_bytes_b.decode("utf-8"), width=w, height=h)
            if cand_ren_b.shape[:2] != (h, w):
                cand_ren_b = cv2.resize(cand_ren_b, (w, h), interpolation=cv2.INTER_AREA)

            reverted_b = 0
            for rec in geom_commits:
                fi = rec["fi"]
                bx0, by0, bx1, by1 = scene["face_bboxes"][fi]
                x0, y0 = max(0, bx0 - 3), max(0, by0 - 3)
                x1, y1 = min(w, bx1 + 3), min(h, by1 + 3)
                ref_p = ref_rgb[y0:y1, x0:x1].astype(np.float32)
                b_p = post_a_ren[y0:y1, x0:x1].astype(np.float32)
                c_p = cand_ren_b[y0:y1, x0:x1].astype(np.float32)
                mae_b_real = float(np.abs(b_p - ref_p).mean())
                mae_c_real = float(np.abs(c_p - ref_p).mean())
                if mae_c_real >= mae_b_real - 0.008:
                    # Roll back this disjoint coupled component cleanly (zero cracks!)
                    for vid, v_old in rec["old_verts"].items():
                        scene["verts"][vid] = v_old
                    for eid, (c1_o, c2_o) in rec["old_edges"].items():
                        scene["edges"][eid].c1 = c1_o
                        scene["edges"][eid].c2 = c2_o
                    reverted_b += 1

            route_b_stats["real_render_reverted"] = reverted_b
            route_b_stats["real_render_kept"] = len(geom_commits) - reverted_b
            if reverted_b == len(geom_commits):
                # Restore exact untouched dirty_faces when all geom edits reverted
                scene["dirty_faces"].clear()
            elif reverted_b > 0:
                # Recompute dirty_faces strictly from surviving commits
                scene["dirty_faces"].clear()
                for rec in geom_commits:
                    # Check if this commit actually changed any vert or edge
                    changed = any(
                        float(np.linalg.norm(scene["verts"][vid] - v_old)) > 1e-6
                        for vid, v_old in rec["old_verts"].items()
                    ) or any(
                        float(np.linalg.norm(scene["edges"][eid].c1 - c1_o)) > 1e-6
                        or float(np.linalg.norm(scene["edges"][eid].c2 - c2_o)) > 1e-6
                        for eid, (c1_o, c2_o) in rec["old_edges"].items()
                    )
                    if changed:
                        for af in rec["affected_faces"]:
                            scene["dirty_faces"].add(af)
    route_b_stats["wall_s"] = round(time.perf_counter() - t_b0, 3)

    # ------------------------------------------------------------------
    # Stage 3: Final Atomic Full-Image Real-Render & Topology Guard Commit
    # ------------------------------------------------------------------
    t_fin0 = time.perf_counter()
    any_change = (route_a_stats["real_render_kept"] > 0) or (route_b_stats["real_render_kept"] > 0)
    full_rolled_back = False
    rollback_reason = None
    ser_stats = {"dirty_faces": 0, "updated_grads": 0, "promoted_grads": 0, "updated_solids": 0}

    if any_change:
        final_bytes, ser_stats = serialize_scene_to_svg_bytes(scene)
        out_svg.write_bytes(final_bytes)
        final_ren = real_render_svg_to_rgb(out_svg, width=w, height=h)
        if final_ren.shape[:2] != (h, w):
            final_ren = cv2.resize(final_ren, (w, h), interpolation=cv2.INTER_AREA)
        final_mae = _full_mae_u8(final_ren, ref_rgb)
        final_band = _full_banding_score(ref_rgb, final_ren)
        hygiene = check_pure_vector_svg(out_svg)

        topo_ok = True
        topo_summary: dict[str, Any] = {}
        if verify_topology:
            # Verify zero shared-edge mismatches & zero new real cracks!
            t_cand = audit_svg_topology(out_svg, src_rgb=ref_rgb, run_render_leak_check=True)
            cand_shmis = int(t_cand["shared_boundary_audit"]["mismatched_shared_edges"])
            cand_cracks = int(t_cand["checks"]["b_backdrop_leak"].get("real_crack_pixels", 0))
            topo_summary = {"ShMis": cand_shmis, "crack_px": cand_cracks}
            if cand_shmis > 0:
                topo_ok = False
                rollback_reason = f"ShMis={cand_shmis}>0"
            elif cand_cracks > 0:
                t_base = audit_svg_topology(in_svg, src_rgb=ref_rgb, run_render_leak_check=True)
                base_cracks = int(t_base["checks"]["b_backdrop_leak"].get("real_crack_pixels", 0))
                topo_summary["base_crack_px"] = base_cracks
                if cand_cracks > base_cracks:
                    topo_ok = False
                    rollback_reason = f"crack_px_regressed:{base_cracks}->{cand_cracks}"

        if not hygiene["pure_vector_ok"]:
            full_rolled_back = True
            rollback_reason = "pure_vector_failed"
        elif not topo_ok:
            full_rolled_back = True
        elif final_mae > base_mae + 0.002 and final_band >= base_band - 0.005:
            full_rolled_back = True
            rollback_reason = f"no_full_real_gain:mae_{base_mae:.4f}->{final_mae:.4f}"

        if full_rolled_back:
            # If joint failed topology due to Route B, fallback cleanly to Route A if Route A passed!
            if mode == "joint" and route_a_stats["real_render_kept"] > 0 and pre_b_verts is not None and pre_b_edges is not None:
                scene["verts"] = pre_b_verts
                for idx_e, (c1_o, c2_o) in enumerate(pre_b_edges):
                    scene["edges"][idx_e].c1 = c1_o
                    scene["edges"][idx_e].c2 = c2_o
                scene["dirty_faces"].clear()
                route_b_stats["stage_rolled_back"] = rollback_reason
                route_b_stats["real_render_kept"] = 0
                final_bytes, ser_stats = serialize_scene_to_svg_bytes(scene)
                out_svg.write_bytes(final_bytes)
                final_ren = real_render_svg_to_rgb(out_svg, width=w, height=h)
                final_mae = _full_mae_u8(final_ren, ref_rgb)
                final_band = _full_banding_score(ref_rgb, final_ren)
                hygiene = check_pure_vector_svg(out_svg)
                if hygiene["pure_vector_ok"] and (final_mae <= base_mae + 0.002 or final_band < base_band - 0.005):
                    full_rolled_back = False
                    rollback_reason = f"route_b_rolled_back_to_route_a ({rollback_reason})"
                else:
                    out_svg.write_bytes(in_svg.read_bytes())
                    final_mae, final_band = base_mae, base_band
                    hygiene = check_pure_vector_svg(out_svg)
            else:
                out_svg.write_bytes(in_svg.read_bytes())
                final_mae, final_band = base_mae, base_band
                hygiene = check_pure_vector_svg(out_svg)
    else:
        out_svg.write_bytes(in_svg.read_bytes())
        final_mae, final_band = base_mae, base_band
        hygiene = check_pure_vector_svg(out_svg)
        topo_summary = {}

    verify_s = round(time.perf_counter() - t_fin0, 3)
    total_s = round(time.perf_counter() - t0, 3)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

    return {
        "in_svg": str(in_svg),
        "in_png": str(in_png),
        "out_svg": str(out_svg),
        "mode": mode,
        "device": device_str,
        "raster_backend": raster_backend,
        "base_bytes": in_svg.stat().st_size,
        "out_bytes": out_svg.stat().st_size,
        "byte_delta_pct": round((out_svg.stat().st_size - in_svg.stat().st_size) / max(1, in_svg.stat().st_size) * 100.0, 2),
        "base_real_mae": round(base_mae, 4),
        "out_real_mae": round(final_mae, 4),
        "delta_real_mae": round(final_mae - base_mae, 4),
        "base_real_banding": round(base_band, 4),
        "out_real_banding": round(final_band, 4),
        "delta_real_banding": round(final_band - base_band, 4),
        "full_rolled_back": full_rolled_back,
        "rollback_reason": rollback_reason,
        "route_a": route_a_stats,
        "route_b": route_b_stats,
        "serialization": ser_stats,
        "topology": topo_summary,
        "svg_hygiene": hygiene,
        "timings_s": {
            "parse_brep_s": round(parse_s, 3),
            "route_a_s": route_a_stats["wall_s"],
            "route_b_s": route_b_stats["wall_s"],
            "verify_s": verify_s,
            "total_s": total_s,
        },
        "peak_rss_mb": peak_rss_mb,
    }


def benchmark_cpu_vs_mps_route_a(in_svg: Path, in_png: Path, max_objects: int = 40) -> dict[str, Any]:
    """Controlled CPU vs MPS timing benchmark for Route A gradient opt (with MPSQueueGuard)."""
    with tempfile.TemporaryDirectory(prefix="render_lab_bench_") as td:
        td_p = Path(td)
        res_cpu = run_inverse_vector_opt(
            in_svg=in_svg,
            in_png=in_png,
            out_svg=LAB_ROOT / "07_render_opt" / "_tmp_bench_cpu.svg",
            mode="grad",
            max_paint_objects=max_objects,
            paint_steps=25,
            device_str="cpu",
            verify_topology=False,
        )
        (LAB_ROOT / "07_render_opt" / "_tmp_bench_cpu.svg").unlink(missing_ok=True)
        res_mps = None
        if torch.backends.mps.is_available():
            with MPSQueueGuard("render_lab_mps_bench"):
                res_mps = run_inverse_vector_opt(
                    in_svg=in_svg,
                    in_png=in_png,
                    out_svg=LAB_ROOT / "07_render_opt" / "_tmp_bench_mps.svg",
                    mode="grad",
                    max_paint_objects=max_objects,
                    paint_steps=25,
                    device_str="mps",
                    verify_topology=False,
                )
            (LAB_ROOT / "07_render_opt" / "_tmp_bench_mps.svg").unlink(missing_ok=True)
        return {
            "image": in_png.name,
            "max_objects": max_objects,
            "cpu_route_a_s": res_cpu["timings_s"]["route_a_s"],
            "cpu_total_s": res_cpu["timings_s"]["total_s"],
            "cpu_delta_mae": res_cpu["delta_real_mae"],
            "mps_route_a_s": res_mps["timings_s"]["route_a_s"] if res_mps else None,
            "mps_total_s": res_mps["timings_s"]["total_s"] if res_mps else None,
            "mps_delta_mae": res_mps["delta_real_mae"] if res_mps else None,
            "cpu_speedup_vs_mps": (
                round(res_mps["timings_s"]["route_a_s"] / max(1e-4, res_cpu["timings_s"]["route_a_s"]), 2)
                if res_mps
                else None
            ),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Topology-Safe Inverse Vector Reconstruction Optimizer (render-lab)")
    ap.add_argument("--in-svg", type=Path, required=True, help="Input pure-vector SVG (e.g. V42A2 output)")
    ap.add_argument("--in-png", type=Path, required=True, help="Reference raster PNG")
    ap.add_argument("--out-svg", type=Path, required=True, help="Output SVG (must reside inside Neural_Redraw_Lab)")
    ap.add_argument("--mode", choices=["grad", "geom", "joint"], default="joint", help="Optimization route")
    ap.add_argument("--max-paint-objects", type=int, default=450)
    ap.add_argument("--max-geom-objects", type=int, default=100)
    ap.add_argument("--paint-steps", type=int, default=26)
    ap.add_argument("--geom-steps", type=int, default=24)
    ap.add_argument("--no-promote-grad", action="store_true")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--skip-topology", action="store_true")
    ap.add_argument("--meta-json", type=Path, default=None)
    args = ap.parse_args()

    if args.device == "mps":
        with MPSQueueGuard(f"render_lab_invopt_{args.in_svg.stem}"):
            res = run_inverse_vector_opt(
                in_svg=args.in_svg,
                in_png=args.in_png,
                out_svg=args.out_svg,
                mode=args.mode,
                max_paint_objects=args.max_paint_objects,
                max_geom_objects=args.max_geom_objects,
                paint_steps=args.paint_steps,
                geom_steps=args.geom_steps,
                allow_promote_grad=not args.no_promote_grad,
                device_str="mps",
                verify_topology=not args.skip_topology,
            )
    else:
        res = run_inverse_vector_opt(
            in_svg=args.in_svg,
            in_png=args.in_png,
            out_svg=args.out_svg,
            mode=args.mode,
            max_paint_objects=args.max_paint_objects,
            max_geom_objects=args.max_geom_objects,
            paint_steps=args.paint_steps,
            geom_steps=args.geom_steps,
            allow_promote_grad=not args.no_promote_grad,
            device_str="cpu",
            verify_topology=not args.skip_topology,
        )

    if args.meta_json is not None:
        assert_lab_write_path(args.meta_json)
        args.meta_json.parent.mkdir(parents=True, exist_ok=True)
        args.meta_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
