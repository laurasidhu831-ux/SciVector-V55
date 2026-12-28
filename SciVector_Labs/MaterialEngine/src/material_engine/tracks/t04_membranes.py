"""Track 04: Biological Lipid Membrane & Bilayer Reconstruction (Routes A, B, C).

Pure editable SVG 1.1 only (Adobe Illustrator / librsvg / Chrome / Inkscape compatible):
- ZERO <image>, ZERO <filter>/<feGaussianBlur>, ZERO <meshgradient>.
- Strict focal-point clamping ||f - c|| <= 0.85 * r, deterministic output, zero NaN/Inf.
- Zero per-image / coordinate / RGB hacks: 100% physics-, geometry-, and color-science-driven.

Three distinct algorithmic routes:
- Route A: Double-wall curvilinear ribbon shader — extracts medial curve (s, n) with n in [-1, 1]
  for both open curved bilayers and closed annular liposome rings; renders seamless transverse
  profiles via concentric circular/elliptical <radialGradient> OR exact G1-continuous Biarc
  osculating <radialGradient> wedges (zero polygonal kinks, zero white cracks) + optional
  single-primitive translucent longitudinal illumination overlay.
- Route B: Periodic hydrophilic head-group + tail microstructure detection & shading —
  detects 1D circular rings and curved chains of repeating spherical/oval lipid head-groups
  (while rejecting 2D bulk sphere clusters), absorbs fragmented specular shards, harmonizes
  consistent 3D radial illumination direction (auto-selecting world-fixed vs membrane-normal
  frame) and canonical glossy radial shading profile while preserving exact per-head geometry;
  also supports single-region embedded periodic head microstructure & hydrophobic tail stalks.
- Route C: Dual-leaflet translucent boundary blending — splits outer/inner membrane boundary
  contours and combines a clean leaflet wash with soft stop-opacity boundary bands and adaptive
  clipped dual-wall rim strokes for thin membrane sheets & basal membranes.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..color import (
    adaptive_knot_offsets,
    fit_stops_lsq,
    oklab_delta_e,
    oklab_to_rgb,
    rgb_luma,
    rgb_to_oklab,
    simplify_stops,
)
from ..raster import render_candidate_fast
from ..types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    RGB,
    RadialGradientSpec,
    SceneContext,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
    VERSION_ORDER,
)

TRACK_ID = "t04_membranes"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class RibbonGeometry:
    """Curvilinear (s, n) geometric parameterization of an open or closed membrane ribbon."""

    is_closed: bool
    centerline: np.ndarray  # (M, 2) float64 in full image coords
    tangents: np.ndarray  # (M, 2) unit tangents
    normals: np.ndarray  # (M, 2) unit left-normals (-ty, tx)
    s_vals: np.ndarray  # (M,) cumulative arc length in px
    s_norm: np.ndarray  # (M,) in [0, 1]
    arc_length: float
    w_pos: np.ndarray  # (M,) local half-width along +N
    w_neg: np.ndarray  # (M,) local half-width along -N
    mean_hw: float
    elongation: float
    total_bend_rad: float
    circle_cx: float
    circle_cy: float
    circle_r: float
    circle_err: float
    n_map: np.ndarray  # (bh, bw) float64 in [-1, 1] inside mask, NaN outside
    s_map: np.ndarray  # (bh, bw) float64 in [0, 1] inside mask, NaN outside
    outer_curve: np.ndarray  # (M, 2) boundary along +N
    inner_curve: np.ndarray  # (M, 2) boundary along -N


@dataclass
class HeadGroupEnsemble:
    """Detected periodic ring or 1D chain of hydrophilic lipid head-group regions."""

    topology: str  # "ring" or "chain"
    member_indices: list[int]
    absorbed_by_head: dict[int, list[int]] = field(default_factory=dict)
    ring_center: tuple[float, float] | None = None
    ring_radius: float | None = None
    ordered_indices: list[int] = field(default_factory=list)
    tail_indices: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Basic geometry & color helpers
# ---------------------------------------------------------------------------


def _fmt_pt(x: float, y: float) -> str:
    return f"{x:.2f} {y:.2f}"


def _polyline_to_path_d(pts: np.ndarray, closed: bool = False) -> str:
    if len(pts) < 2:
        return ""
    segs = [f"M {pts[0, 0]:.2f} {pts[0, 1]:.2f}"]
    for p in pts[1:]:
        segs.append(f"L {p[0]:.2f} {p[1]:.2f}")
    if closed:
        segs.append("Z")
    return " ".join(segs)


def _polyline_to_smooth_cubic_d(pts: np.ndarray, closed: bool = False, step_tol: float = 1.2) -> str:
    """Convert dense polyline to compact smooth Catmull-Rom cubic Bezier SVG path."""
    if len(pts) < 2:
        return ""
    # Simplify gently with Douglas-Peucker first
    pts32 = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(pts32, epsilon=step_tol, closed=closed).reshape(-1, 2).astype(np.float64)
    if len(approx) < 2:
        approx = np.asarray(pts[[0, -1]], dtype=np.float64)
    if len(approx) == 2:
        return _polyline_to_path_d(approx, closed=closed)
    n = len(approx)
    out = [f"M {approx[0, 0]:.2f} {approx[0, 1]:.2f}"]
    count = n if closed else n - 1
    for i in range(count):
        p0 = approx[(i - 1) % n] if closed else approx[max(0, i - 1)]
        p1 = approx[i % n]
        p2 = approx[(i + 1) % n]
        p3 = approx[(i + 2) % n] if closed else approx[min(n - 1, i + 2)]
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        out.append(
            f"C {c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {p2[0]:.2f} {p2[1]:.2f}"
        )
    if closed:
        out.append("Z")
    return " ".join(out)


def _clamp_rgb(arr: np.ndarray | tuple[float, float, float]) -> RGB:
    return (
        int(min(255, max(0, round(float(arr[0]))))),
        int(min(255, max(0, round(float(arr[1]))))),
        int(min(255, max(0, round(float(arr[2]))))),
    )


def _fit_circle_taubin(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Algebraic least-squares circle fit returning (cx, cy, R, max_abs_err)."""
    x = np.asarray(pts[:, 0], dtype=np.float64)
    y = np.asarray(pts[:, 1], dtype=np.float64)
    if x.size < 3:
        return 0.0, 0.0, 1e6, 1e6
    xm, ym = float(x.mean()), float(y.mean())
    u, v = x - xm, y - ym
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b = u * u + v * v
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        uc, vc, c0 = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = c0 + uc * uc + vc * vc
        if not math.isfinite(r2) or r2 <= 1e-6:
            return xm, ym, 1e6, 1e6
        cx, cy = xm + uc, ym + vc
        R = math.sqrt(r2)
        if not math.isfinite(R) or R > 1e6:
            return xm, ym, 1e6, 1e6
        err = float(np.max(np.abs(np.hypot(x - cx, y - cy) - R)))
        return cx, cy, R, err
    except Exception:
        return xm, ym, 1e6, 1e6


def _zhang_suen_thin(mask_bool: np.ndarray, max_iter: int = 120) -> np.ndarray:
    """Fast vectorized Zhang-Suen morphological thinning (pure NumPy, zero extra deps)."""
    img = mask_bool.astype(np.uint8).copy()
    if img.shape[0] < 3 or img.shape[1] < 3:
        return img > 0
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = img[1:-1, 1:-1]
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0
            rm = (p == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond3 & cond4
            if np.any(rm):
                img[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return img > 0


def _longest_skeleton_path(skel: np.ndarray) -> np.ndarray:
    """Extract longest geodesic path (in pixel coordinates (x, y)) through a skeleton bitmap."""
    ys, xs = np.nonzero(skel)
    n = ys.size
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if n == 1:
        return np.array([[float(xs[0]), float(ys[0])]], dtype=np.float64)

    coord_to_idx: dict[tuple[int, int], int] = {
        (int(ys[i]), int(xs[i])): i for i in range(n)
    }
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        y, x = int(ys[i]), int(xs[i])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = coord_to_idx.get((y + dy, x + dx))
                if j is not None:
                    adj[i].append((j, 1.41421356 if (dy != 0 and dx != 0) else 1.0))

    # Find largest connected component
    visited = np.zeros(n, dtype=bool)
    best_comp: list[int] = []
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp: list[int] = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    def dijkstra_farthest(start: int) -> tuple[int, list[int]]:
        dist = {start: 0.0}
        parent = {start: -1}
        pq: list[tuple[float, int]] = [(0.0, start)]
        far_node = start
        far_dist = 0.0
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist.get(u, 1e18) + 1e-9:
                continue
            if du > far_dist:
                far_dist = du
                far_node = u
            for v, w in adj[u]:
                nd = du + w
                if nd + 1e-9 < dist.get(v, 1e18):
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        path: list[int] = []
        cur = far_node
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return far_node, path

    # Two-sweep weighted tree diameter (exact shortest-geodesic longest path on skeleton)
    end1, _ = dijkstra_farthest(best_comp[0])
    _, path_idx = dijkstra_farthest(end1)
    pts = np.array([[float(xs[i]), float(ys[i])] for i in path_idx], dtype=np.float64)
    return pts


def _resample_smooth_curve(
    pts: np.ndarray,
    is_closed: bool,
    spacing: float = 2.0,
    smooth_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample and smooth a 2D curve, returning (C, T, N, s_vals)."""
    p = np.asarray(pts, dtype=np.float64)
    if is_closed:
        if np.linalg.norm(p[0] - p[-1]) > 1e-3:
            p = np.vstack([p, p[0:1]])
    diffs = np.diff(p, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate([[True], seg_lens > 1e-6])
    p = p[keep]
    if len(p) < 2:
        c = np.vstack([p[0], p[0] + np.array([1.0, 0.0])])
        return c, np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([0.0, 1.0])

    diffs = np.diff(p, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    total_len = float(s[-1])
    if total_len < 1e-3:
        c = np.vstack([p[0], p[0] + np.array([1.0, 0.0])])
        return c, np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([0.0, 1.0])

    n_samples = int(np.clip(round(total_len / max(spacing, 0.75)), 16, 260))
    if is_closed:
        s_new = np.linspace(0.0, total_len, n_samples, endpoint=False)
        cx = np.interp(s_new, s, p[:, 0])
        cy = np.interp(s_new, s, p[:, 1])
        if smooth_sigma > 0.2 and n_samples >= 12:
            cx = gaussian_filter1d(cx, sigma=smooth_sigma, mode="wrap")
            cy = gaussian_filter1d(cy, sigma=smooth_sigma, mode="wrap")
        C = np.stack([cx, cy], axis=-1)
        # Wrap derivatives for closed loop
        dx = 0.5 * (np.roll(cx, -1) - np.roll(cx, 1))
        dy = 0.5 * (np.roll(cy, -1) - np.roll(cy, 1))
        step_d = np.hypot(np.roll(cx, -1) - cx, np.roll(cy, -1) - cy)
        s_vals = np.concatenate([[0.0], np.cumsum(step_d[:-1])])
    else:
        s_new = np.linspace(0.0, total_len, n_samples)
        cx = np.interp(s_new, s, p[:, 0])
        cy = np.interp(s_new, s, p[:, 1])
        if smooth_sigma > 0.2 and n_samples >= 8:
            # Preserve exact endpoints while smoothing interior gently
            sig = min(smooth_sigma, max(0.8, n_samples / 12.0))
            cx_s = gaussian_filter1d(cx, sigma=sig, mode="nearest")
            cy_s = gaussian_filter1d(cy, sigma=sig, mode="nearest")
            # Blend endpoints smoothly over first/last 2 samples
            cx_s[0], cy_s[0] = cx[0], cy[0]
            cx_s[-1], cy_s[-1] = cx[-1], cy[-1]
            cx, cy = cx_s, cy_s
        C = np.stack([cx, cy], axis=-1)
        dx = np.gradient(cx)
        dy = np.gradient(cy)
        step_d = np.hypot(np.diff(cx), np.diff(cy))
        s_vals = np.concatenate([[0.0], np.cumsum(step_d)])

    tnorm = np.maximum(np.hypot(dx, dy), 1e-8)
    T = np.stack([dx / tnorm, dy / tnorm], axis=-1)
    N = np.stack([-T[:, 1], T[:, 0]], axis=-1)
    return C, T, N, s_vals


def _trim_skeleton_corner_spurs(pts_local: np.ndarray, trim_len: float) -> np.ndarray:
    """Trim Y-fork corner spurs (length ~0.85 * half_width) from both ends of a ribbon skeleton."""
    if len(pts_local) < 10 or trim_len <= 0.5:
        return pts_local
    diffs = np.diff(pts_local, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    total = float(s[-1])
    if total < 3.4 * trim_len:
        trim_len = 0.22 * total
    if total - 2.0 * trim_len < 4.0:
        return pts_local
    keep = (s >= trim_len) & (s <= total - trim_len)
    if np.count_nonzero(keep) < 4:
        return pts_local
    return pts_local[keep]


def _extend_open_endpoints(pts_local: np.ndarray, mask_u8: np.ndarray, max_ext: float) -> np.ndarray:
    """Extend open skeleton endpoints smoothly along their osculating arc/tangent until mask boundary."""
    if len(pts_local) < 4:
        return pts_local
    bh, bw = mask_u8.shape
    sig = min(2.8, max(1.0, len(pts_local) / 14.0))
    sm_x = gaussian_filter1d(pts_local[:, 0], sigma=sig, mode="nearest")
    sm_y = gaussian_filter1d(pts_local[:, 1], sigma=sig, mode="nearest")
    sm = np.stack([sm_x, sm_y], axis=-1)

    # Fit global circle to interior core; if arc is very circular, extrapolate endpoints along that exact circle!
    use_circ = False
    cx_c, cy_c, R_c = 0.0, 0.0, 1e6
    if len(sm) >= 12:
        cx_c, cy_c, R_c, cerr_c = _fit_circle_taubin(sm)
        if cerr_c <= max(1.2, 0.14 * max_ext) and 2.0 * max_ext <= R_c <= 2500.0:
            use_circ = True

    def trace_end(p_start: np.ndarray, direction: np.ndarray) -> list[np.ndarray]:
        dnorm = float(np.linalg.norm(direction))
        if dnorm < 1e-6:
            return []
        u = direction / dnorm
        added: list[np.ndarray] = []
        steps = int(math.ceil(max_ext * 2.4)) + 4
        if use_circ:
            a0 = math.atan2(p_start[1] - cy_c, p_start[0] - cx_c)
            r0 = math.hypot(p_start[0] - cx_c, p_start[1] - cy_c)
            # Determine angular sign (+1 or -1) matching tangent u
            t_ccw = np.array([-math.sin(a0), math.cos(a0)], dtype=np.float64)
            sgn = 1.0 if float(np.dot(t_ccw, u)) >= 0.0 else -1.0
            da = sgn / max(r0, 2.0)
            for st in range(1, steps + 1):
                ang = a0 + st * da
                cand = np.array([cx_c + r0 * math.cos(ang), cy_c + r0 * math.sin(ang)], dtype=np.float64)
                xi, yi = int(round(cand[0])), int(round(cand[1]))
                if xi < 0 or xi >= bw or yi < 0 or yi >= bh or mask_u8[yi, xi] == 0:
                    break
                added.append(cand)
            return added
        for st in range(1, steps + 1):
            cand = p_start + u * float(st)
            xi, yi = int(round(cand[0])), int(round(cand[1]))
            if xi < 0 or xi >= bw or yi < 0 or yi >= bh or mask_u8[yi, xi] == 0:
                break
            added.append(cand)
        return added

    k = min(max(4, len(sm) // 8), len(sm) - 1)
    dir0 = sm[0] - sm[k]
    dir1 = sm[-1] - sm[-1 - k]
    pre = trace_end(sm[0], dir0)
    post = trace_end(sm[-1], dir1)
    parts: list[np.ndarray] = []
    if pre:
        parts.append(np.array(pre[::-1], dtype=np.float64))
    parts.append(sm)
    if post:
        parts.append(np.array(post, dtype=np.float64))
    return np.vstack(parts)


# ---------------------------------------------------------------------------
# Block 1: Curvilinear Ribbon Geometry Extraction
# ---------------------------------------------------------------------------


def extract_ribbon_geometry(region: MaterialRegion) -> RibbonGeometry | None:
    """Extract smooth curvilinear (s, n) coordinates for an open curved ribbon or closed ring."""
    mask = region.mask
    if mask is None or mask.size == 0:
        return None
    area = int(np.count_nonzero(mask))
    if area < 36:
        return None

    x0, y0, x1, y1 = region.bbox
    bh, bw = mask.shape
    mask_u8 = (mask.astype(np.uint8) * 255)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    max_r = float(dist.max())
    if max_r < 1.5:
        return None

    # Check if region is a closed annular ring (1 outer contour + significant interior hole)
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    is_closed = False
    outer_idx = -1
    hole_idx = -1
    if contours and hierarchy is not None:
        hier = hierarchy[0]
        outer_areas = [(i, cv2.contourArea(contours[i])) for i in range(len(contours)) if hier[i][3] == -1]
        if outer_areas:
            outer_idx = max(outer_areas, key=lambda t: t[1])[0]
            child = hier[outer_idx][2]
            best_hole_a = 0.0
            while child != -1:
                ha = cv2.contourArea(contours[child])
                if ha > best_hole_a:
                    best_hole_a = ha
                    hole_idx = child
                child = hier[child][0]
            if hole_idx != -1 and best_hole_a >= max(64.0, 0.14 * area):
                is_closed = True

    if is_closed:
        # Exact signed distance field between outer boundary and inner hole!
        outer_filled = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(outer_filled, contours, outer_idx, 255, thickness=-1)
        hole_filled = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(hole_filled, contours, hole_idx, 255, thickness=-1)

        d_out = cv2.distanceTransform(outer_filled, cv2.DIST_L2, 5).astype(np.float64)
        d_in = cv2.distanceTransform((255 - hole_filled), cv2.DIST_L2, 5).astype(np.float64)
        denom = np.maximum(d_in + d_out, 1e-6)
        n_map = np.full((bh, bw), np.nan, dtype=np.float64)
        # Convention: n = +1 at outer boundary (d_out = 0), n = -1 at inner boundary (d_in = 0)
        n_map[mask] = np.clip((d_in[mask] - d_out[mask]) / denom[mask], -1.0, 1.0)

        # Medial curve = contour of (d_in >= d_out) inside outer_filled
        inner_half = ((d_in <= d_out) & (outer_filled > 0)).astype(np.uint8) * 255
        med_cnts, _ = cv2.findContours(inner_half, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not med_cnts:
            return None
        med_cnt = max(med_cnts, key=lambda c: cv2.arcLength(c, True))
        raw_local = med_cnt.reshape(-1, 2).astype(np.float64)
        if len(raw_local) < 8:
            return None
        raw_full = raw_local + np.array([float(x0) + 0.5, float(y0) + 0.5], dtype=np.float64)
        C, T, N, s_vals = _resample_smooth_curve(raw_full, is_closed=True, spacing=2.2, smooth_sigma=2.4)

        # Ensure +N points outward (away from ring centroid) so +N aligns with n > 0!
        centroid = C.mean(axis=0)
        out_dot = float(np.mean(np.sum((C - centroid) * N, axis=1)))
        if out_dot < 0.0:
            C = C[::-1].copy()
            T = (-T[::-1]).copy()
            N = (-N[::-1]).copy()
            step_d = np.hypot(np.roll(C[:, 0], -1) - C[:, 0], np.roll(C[:, 1], -1) - C[:, 1])
            s_vals = np.concatenate([[0.0], np.cumsum(step_d[:-1])])

        arc_len = float(s_vals[-1] + np.linalg.norm(C[0] - C[-1]))
        s_norm = s_vals / max(arc_len, 1e-6)

        # Project mask pixels to C to populate s_map and measure local half-widths
        ys_m, xs_m = np.nonzero(mask)
        pts_m = np.stack([xs_m.astype(np.float64) + x0 + 0.5, ys_m.astype(np.float64) + y0 + 0.5], axis=-1)
        tree = cKDTree(C)
        _, nearest_idx = tree.query(pts_m)
        s_map = np.full((bh, bw), np.nan, dtype=np.float64)
        s_map[ys_m, xs_m] = s_norm[nearest_idx]

        # Measure w_pos, w_neg from d_out / d_in at centerline pixels
        c_xi = np.clip(np.round(C[:, 0] - x0).astype(int), 0, bw - 1)
        c_yi = np.clip(np.round(C[:, 1] - y0).astype(int), 0, bh - 1)
        w_pos = np.maximum(1.5, d_out[c_yi, c_xi])
        w_neg = np.maximum(1.5, d_in[c_yi, c_xi])
        w_pos = gaussian_filter1d(w_pos, sigma=2.0, mode="wrap")
        w_neg = gaussian_filter1d(w_neg, sigma=2.0, mode="wrap")
    else:
        # Open ribbon: thin (downscale if large for speed)
        max_dim = max(bh, bw)
        scale = 0.5 if max_dim > 240 else 1.0
        if scale < 1.0:
            sw, sh = max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))
            m_small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_AREA) > 100
            skel = _zhang_suen_thin(m_small)
            raw_local = _longest_skeleton_path(skel) / scale
        else:
            skel = _zhang_suen_thin(mask)
            raw_local = _longest_skeleton_path(skel)

        if len(raw_local) < 4:
            # Fallback to PCA major axis for compact / short slabs
            ys_m, xs_m = np.nonzero(mask)
            pts_l = np.stack([xs_m.astype(np.float64), ys_m.astype(np.float64)], axis=-1)
            mu = pts_l.mean(axis=0)
            cov = np.cov((pts_l - mu).T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            axis = eigvecs[:, 1]
            proj = (pts_l - mu) @ axis
            p_lo, p_hi = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
            if p_hi - p_lo < 4.0:
                return None
            t_lin = np.linspace(p_lo, p_hi, 24)
            raw_local = mu[None, :] + t_lin[:, None] * axis[None, :]
        else:
            raw_local = _trim_skeleton_corner_spurs(raw_local, trim_len=max(2.0, 0.90 * max_r))
            raw_local = _extend_open_endpoints(raw_local, mask_u8, max_ext=max(4.0, max_r * 1.6))

        raw_full = raw_local + np.array([float(x0) + 0.5, float(y0) + 0.5], dtype=np.float64)
        sp = max(2.2, min(4.5, 0.22 * max_r))
        sig_c = max(2.5, min(5.0, 0.24 * max_r))
        C, T, N, s_vals = _resample_smooth_curve(raw_full, is_closed=False, spacing=sp, smooth_sigma=sig_c)
        arc_len = float(s_vals[-1])
        if arc_len < 6.0:
            return None
        s_norm = s_vals / max(arc_len, 1e-6)

        # Project all mask pixels onto dense centerline via KDTree
        ys_m, xs_m = np.nonzero(mask)
        pts_m = np.stack([xs_m.astype(np.float64) + x0 + 0.5, ys_m.astype(np.float64) + y0 + 0.5], axis=-1)
        tree = cKDTree(C)
        _, nearest_idx = tree.query(pts_m)
        rel = pts_m - C[nearest_idx]
        d_n = rel[:, 0] * N[nearest_idx, 0] + rel[:, 1] * N[nearest_idx, 1]

        M = len(C)
        w_pos = np.full(M, max_r, dtype=np.float64)
        w_neg = np.full(M, max_r, dtype=np.float64)
        # Measure robust local half-width per curve bin
        for i in range(M):
            sel = np.abs(nearest_idx - i) <= 2
            if not np.any(sel):
                continue
            dn_i = d_n[sel]
            pos = dn_i[dn_i >= 0.0]
            neg = -dn_i[dn_i <= 0.0]
            if pos.size >= 3:
                w_pos[i] = max(1.2, float(np.percentile(pos, 96)))
            if neg.size >= 3:
                w_neg[i] = max(1.2, float(np.percentile(neg, 96)))
        # Fill/smooth robustly
        med_p = float(np.median(w_pos))
        med_n = float(np.median(w_neg))
        w_pos = np.clip(w_pos, 0.35 * med_p, 2.2 * med_p)
        w_neg = np.clip(w_neg, 0.35 * med_n, 2.2 * med_n)
        sig_w = min(2.5, max(1.0, M / 14.0))
        w_pos = gaussian_filter1d(w_pos, sigma=sig_w, mode="nearest")
        w_neg = gaussian_filter1d(w_neg, sigma=sig_w, mode="nearest")

        # Shift centerline slightly to exact mid-surface (0.5*(w_pos - w_neg)) so n=0 is true center!
        shift = 0.5 * (w_pos - w_neg)
        C = C + shift[:, None] * N
        # Re-smooth recentered centerline lightly so tangents & bend angle have zero step jitter
        if len(C) >= 10:
            sig_r = min(2.4, max(1.2, len(C) / 16.0))
            cx_r = gaussian_filter1d(C[:, 0], sigma=sig_r, mode="nearest")
            cy_r = gaussian_filter1d(C[:, 1], sigma=sig_r, mode="nearest")
            cx_r[0], cy_r[0] = C[0, 0], C[0, 1]
            cx_r[-1], cy_r[-1] = C[-1, 0], C[-1, 1]
            C = np.stack([cx_r, cy_r], axis=-1)
        # Recompute smooth T, N, half-widths around recentered medial line
        hw_sym = np.maximum(1.2, 0.5 * (w_pos + w_neg))
        w_pos = hw_sym.copy()
        w_neg = hw_sym.copy()
        dx = np.gradient(C[:, 0])
        dy = np.gradient(C[:, 1])
        tn = np.maximum(np.hypot(dx, dy), 1e-8)
        T = np.stack([dx / tn, dy / tn], axis=-1)
        N = np.stack([-T[:, 1], T[:, 0]], axis=-1)
        s_vals = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(C[:, 0]), np.diff(C[:, 1])))])
        arc_len = float(s_vals[-1])
        s_norm = s_vals / max(arc_len, 1e-6)

        tree = cKDTree(C)
        _, nearest_idx = tree.query(pts_m)
        rel = pts_m - C[nearest_idx]
        d_n = rel[:, 0] * N[nearest_idx, 0] + rel[:, 1] * N[nearest_idx, 1]
        n_vals = np.where(
            d_n >= 0.0,
            d_n / np.maximum(w_pos[nearest_idx], 1.0),
            d_n / np.maximum(w_neg[nearest_idx], 1.0),
        )
        n_map = np.full((bh, bw), np.nan, dtype=np.float64)
        s_map = np.full((bh, bw), np.nan, dtype=np.float64)
        n_map[ys_m, xs_m] = np.clip(n_vals, -1.0, 1.0)
        s_map[ys_m, xs_m] = s_norm[nearest_idx]

    mean_hw = float(np.median(0.5 * (w_pos + w_neg)))
    elongation = arc_len / max(2.0 * mean_hw, 1.0)

    # Total integrated bend angle along curve
    if is_closed:
        total_bend = 2.0 * math.pi
    else:
        dots = np.clip(np.sum(T[:-1] * T[1:], axis=1), -1.0, 1.0)
        total_bend = float(np.sum(np.arccos(dots)))

    # Fit circle robustly: compare full-centerline fit vs interior-core fit (immune to end-cap distortion!)
    cx, cy, R, cerr = _fit_circle_taubin(C)
    if not is_closed and len(C) >= 14:
        i_a, i_b = max(1, int(0.14 * len(C))), min(len(C) - 1, int(0.86 * len(C)))
        cx_i, cy_i, R_i, _ = _fit_circle_taubin(C[i_a:i_b])
        if math.isfinite(R_i) and 1.2 * mean_hw <= R_i <= 3500.0:
            err_full_i = float(np.max(np.abs(np.hypot(C[:, 0] - cx_i, C[:, 1] - cy_i) - R_i)))
            err_core_i = float(np.max(np.abs(np.hypot(C[i_a:i_b, 0] - cx_i, C[i_a:i_b, 1] - cy_i) - R_i)))
            # Also check distance-transform ridge if core fit is tight
            if err_core_i < cerr * 0.85 and err_full_i <= max(cerr * 1.15, 1.8):
                cx, cy, R, cerr = cx_i, cy_i, R_i, err_full_i
    outer_curve = C + w_pos[:, None] * N
    inner_curve = C - w_neg[:, None] * N

    return RibbonGeometry(
        is_closed=is_closed,
        centerline=C,
        tangents=T,
        normals=N,
        s_vals=s_vals,
        s_norm=s_norm,
        arc_length=arc_len,
        w_pos=w_pos,
        w_neg=w_neg,
        mean_hw=mean_hw,
        elongation=elongation,
        total_bend_rad=total_bend,
        circle_cx=cx,
        circle_cy=cy,
        circle_r=R,
        circle_err=cerr,
        n_map=n_map,
        s_map=s_map,
        outer_curve=outer_curve,
        inner_curve=inner_curve,
    )


# ---------------------------------------------------------------------------
# Block 2: Transverse Bilayer Profile & Longitudinal Modulation Analysis
# ---------------------------------------------------------------------------


def _analyze_transverse_field(
    geom: RibbonGeometry,
    patch_rgb: np.ndarray,
    mask: np.ndarray,
    pure_mask: np.ndarray,
) -> dict[str, Any]:
    """Decompose membrane pixels into transverse profile P(n), bilayer bands, and longitudinal residual."""
    valid = mask & np.isfinite(geom.n_map)
    if np.count_nonzero(valid) < 20:
        return {"valid": False}

    n_vals = geom.n_map[valid]
    s_vals = geom.s_map[valid]
    rgb_vals = patch_rgb[valid].astype(np.float64)
    lab_vals = rgb_to_oklab(rgb_vals)
    luma_vals = rgb_luma(rgb_vals)
    is_pure = pure_mask[valid] if pure_mask is not None and np.any(pure_mask[valid]) else np.ones(n_vals.size, dtype=bool)

    # Bin into 21 transverse buckets across n in [-1, 1]
    n_bins = 21
    edges = np.linspace(-1.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bidx = np.clip(np.searchsorted(edges, n_vals, side="right") - 1, 0, n_bins - 1)
    bin_lab = np.zeros((n_bins, 3), dtype=np.float64)
    bin_rgb = np.zeros((n_bins, 3), dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    for k in range(3):
        np.add.at(bin_lab[:, k], bidx, lab_vals[:, k])
        np.add.at(bin_rgb[:, k], bidx, rgb_vals[:, k])
    np.add.at(bin_cnt, bidx, 1.0)
    ok = bin_cnt > 0
    if np.count_nonzero(ok) < 5:
        return {"valid": False}
    for k in range(3):
        bin_lab[ok, k] /= bin_cnt[ok]
        bin_rgb[ok, k] /= bin_cnt[ok]
        bin_lab[:, k] = np.interp(centers, centers[ok], bin_lab[ok, k])
        bin_rgb[:, k] = np.interp(centers, centers[ok], bin_rgb[ok, k])

    # Variance decomposition: Var_transverse vs Var_total in OKLab
    mean_lab = lab_vals.mean(axis=0)
    tot_var = float(np.mean(np.sum((lab_vals - mean_lab) ** 2, axis=1)))
    pred_lab = np.column_stack([np.interp(n_vals, centers, bin_lab[:, k]) for k in range(3)])
    resid_lab = lab_vals - pred_lab
    resid_var = float(np.mean(np.sum(resid_lab ** 2, axis=1)))
    trans_var = max(0.0, tot_var - resid_var)
    trans_ratio = trans_var / max(tot_var, 1e-8)

    # Total transverse OKLab ΔE span & pure-interior color spread
    de_spread = float(np.sqrt(tot_var) * 100.0)
    trans_de_span = float(
        np.max(np.linalg.norm(bin_lab[:, None, :] - bin_lab[None, :, :], axis=-1)) * 100.0
    )

    # Check bilayer / dual-leaflet structure:
    # (a) Rim contrast at outer (n~+1) & inner (n~-1) vs middle
    lum_prof = rgb_luma(bin_rgb)
    lum_smooth = gaussian_filter1d(lum_prof, sigma=0.9, mode="nearest")
    rim_outer_delta = float(lum_smooth[-1] - lum_smooth[-4])  # negative = darker outer rim
    rim_inner_delta = float(lum_smooth[0] - lum_smooth[3])  # negative = darker inner rim
    # (b) Two-leaflet asymmetry (outer half n>0.15 vs inner half n<-0.15 distinct color/hue)
    outer_half_lab = bin_lab[centers > 0.15].mean(axis=0)
    inner_half_lab = bin_lab[centers < -0.15].mean(axis=0)
    leaflet_asym_de = float(np.linalg.norm(outer_half_lab - inner_half_lab) * 100.0)
    # (c) Multi-band / non-monotonicity (number of significant slope reversals across n)
    d_lum = np.diff(lum_smooth)
    peaks = int(np.sum((d_lum[:-1] > 1.2) & (d_lum[1:] < -1.2)))
    valleys = int(np.sum((d_lum[:-1] < -1.2) & (d_lum[1:] > 1.2)))
    # (d) Longitudinal residual variation along s
    s_bins = 12
    s_edges = np.linspace(0.0, 1.0, s_bins + 1)
    s_bidx = np.clip(np.searchsorted(s_edges, s_vals, side="right") - 1, 0, s_bins - 1)
    s_res_lab = np.zeros((s_bins, 3), dtype=np.float64)
    s_cnt = np.zeros(s_bins, dtype=np.float64)
    for k in range(3):
        np.add.at(s_res_lab[:, k], s_bidx, resid_lab[:, k])
    np.add.at(s_cnt, s_bidx, 1.0)
    sok = s_cnt > 0
    long_de = 0.0
    if np.count_nonzero(sok) >= 3:
        for k in range(3):
            s_res_lab[sok, k] /= s_cnt[sok]
        long_de = float(
            np.mean(np.linalg.norm(s_res_lab[sok], axis=1)) * 100.0
        )

    # (e) Check for periodic longitudinal microstructure (e.g., repeating lipid beads inside a composite band)
    periodic_score = 0.0
    if not geom.is_closed or geom.arc_length >= 40.0:
        n_s = int(np.clip(round(geom.arc_length / 1.5), 24, 180))
        se = np.linspace(0.0, 1.0, n_s + 1)
        si = np.clip(np.searchsorted(se, s_vals, side="right") - 1, 0, n_s - 1)
        res_l = resid_lab[:, 0] * 100.0  # OKLab L* residual
        sig_s = np.zeros(n_s, dtype=np.float64)
        cnt_s = np.zeros(n_s, dtype=np.float64)
        np.add.at(sig_s, si, res_l)
        np.add.at(cnt_s, si, 1.0)
        v_s = cnt_s > 0
        if np.count_nonzero(v_s) >= 20:
            x_idx = np.arange(n_s, dtype=np.float64)
            sig_s[v_s] /= cnt_s[v_s]
            sig_s = np.interp(x_idx, x_idx[v_s], sig_s[v_s])
            sig_s -= sig_s.mean()
            energy = float(np.sum(sig_s * sig_s))
            if energy > 1e-4 and float(np.std(sig_s)) > 2.2:
                ac = np.correlate(sig_s, sig_s, mode="full")[n_s - 1 :] / energy
                # Search plausible bead pitch in [5px, 32px] -> lags in bins
                px_per_bin = geom.arc_length / max(n_s, 1)
                lag_lo = max(3, int(round(5.0 / max(px_per_bin, 0.5))))
                lag_hi = min(n_s // 3, int(round(32.0 / max(px_per_bin, 0.5))))
                if lag_hi > lag_lo + 2:
                    peak_ac = float(np.max(ac[lag_lo:lag_hi]))
                    if peak_ac > 0.35:
                        periodic_score = float(np.clip((peak_ac - 0.30) / 0.45, 0.0, 1.0))

    return {
        "valid": True,
        "n_vals": n_vals,
        "s_vals": s_vals,
        "rgb_vals": rgb_vals,
        "is_pure": is_pure,
        "centers": centers,
        "bin_rgb": bin_rgb,
        "bin_lab": bin_lab,
        "trans_ratio": trans_ratio,
        "de_spread": de_spread,
        "trans_de_span": trans_de_span,
        "rim_outer_delta": rim_outer_delta,
        "rim_inner_delta": rim_inner_delta,
        "leaflet_asym_de": leaflet_asym_de,
        "peaks": peaks,
        "valleys": valleys,
        "long_de": long_de,
        "periodic_score": periodic_score,
        "mean_rgb": _clamp_rgb(rgb_vals.mean(axis=0)),
    }


def _fit_transverse_stops(
    n_vals: np.ndarray,
    rgb_vals: np.ndarray,
    is_pure: np.ndarray,
    n_stops: int = 11,
    t_from_n_sign: float = 1.0,
) -> tuple[GradientStop, ...]:
    """Fit clean OKLab-guided sRGB transverse stops mapping n in [-1, 1] -> t in [0, 1].

    Uses enough adaptive knots (up to 11, then pruned via OKLab simplify_stops) and light
    regularization so sharp double-wall peaks & hydrophobic troughs render at full contrast.
    """
    t = 0.5 * (1.0 + t_from_n_sign * np.clip(n_vals, -1.0, 1.0))
    w = np.where(is_pure, 1.0, 0.50)
    knots = adaptive_knot_offsets(t, rgb_vals, n_stops=n_stops)
    stops = fit_stops_lsq(
        t,
        rgb_vals,
        offsets=knots,
        weights=w,
        ridge=1.2e-3,
        smooth_reg=1.6e-3,
        suppress_dips=False,  # Bilayers genuinely have central dark hydrophobic troughs & rims!
    )
    return simplify_stops(stops, max_de_err=0.42, min_stops=3)


def _fit_longitudinal_translucent_overlay(
    base_cand: MaterialCandidate,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    geom: RibbonGeometry,
    grad_id: str,
) -> SvgPrimitive | None:
    """Fit a single translucent <linearGradient> overlay capturing smooth longitudinal 3D lighting."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    mask = region.mask
    pred = render_candidate_fast(base_cand, region.bbox, mask)
    valid = mask & np.isfinite(geom.s_map)
    if np.count_nonzero(valid) < 30:
        return None

    resid = patch[valid] - pred[valid]
    if float(np.mean(np.abs(resid))) < 2.2:
        return None

    # Determine dominant 2D axis of longitudinal lighting residual
    ys_m, xs_m = np.nonzero(valid)
    px = xs_m.astype(np.float64) + x0 + 0.5
    py = ys_m.astype(np.float64) + y0 + 0.5
    res_luma = rgb_luma(patch[valid]) - rgb_luma(pred[valid])
    mx, my = float(px.mean()), float(py.mean())
    A = np.column_stack([px - mx, py - my, np.ones_like(px)])
    coef, _, _, _ = np.linalg.lstsq(A, res_luma, rcond=None)
    gx, gy = float(coef[0]), float(coef[1])
    gnorm = math.hypot(gx, gy)
    if gnorm < 1e-4:
        # Fallback to chord direction of centerline
        v = geom.centerline[-1] - geom.centerline[0]
        vlen = float(np.linalg.norm(v))
        if vlen < 4.0:
            return None
        ux, uy = float(v[0] / vlen), float(v[1] / vlen)
    else:
        ux, uy = gx / gnorm, gy / gnorm

    proj = (px - mx) * ux + (py - my) * uy
    p_lo, p_hi = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
    span = p_hi - p_lo
    if span < 6.0:
        return None

    p1x, p1y = mx + p_lo * ux, my + p_lo * uy
    p2x, p2y = mx + p_hi * ux, my + p_hi * uy
    u = np.clip((proj - p_lo) / span, 0.0, 1.0)

    # Fit 5 stops with exact Porter-Duff optimal (color, opacity) minimizing weighted L2 over ALL tones!
    n_st = 5
    offs = np.linspace(0.0, 1.0, n_st)
    stops: list[GradientStop] = []
    p_orig_v = patch[valid]
    p_pred_v = pred[valid]
    alpha_grid = (0.0, 0.03, 0.06, 0.09, 0.13, 0.18, 0.25, 0.34, 0.45)
    for j, o in enumerate(offs):
        hw_u = 1.0 / (n_st - 1)
        w = np.maximum(0.0, 1.0 - np.abs(u - o) / max(hw_u, 1e-4))
        sel = w > 1e-3
        if int(np.count_nonzero(sel)) < 6:
            stops.append(GradientStop(float(o), (128, 128, 128), 0.0))
            continue
        ws = w[sel]
        ws /= ws.sum()
        po = p_orig_v[sel]
        pp = p_pred_v[sel]
        mean_o = np.sum(po * ws[:, None], axis=0)
        mean_p = np.sum(pp * ws[:, None], axis=0)
        diff = mean_o - mean_p
        best_a = 0.0
        best_L = mean_o.copy()
        best_err = float(np.sum(ws[:, None] * (po - pp) ** 2))
        for a_try in alpha_grid[1:]:
            L_try = np.clip(mean_p + diff / a_try, 0.0, 255.0)
            comp = (1.0 - a_try) * pp + a_try * L_try[None, :]
            err = float(np.sum(ws[:, None] * (po - comp) ** 2))
            if err < best_err - 1e-3:
                best_err = err
                best_a = a_try
                best_L = L_try
        if best_a < 0.02:
            stops.append(GradientStop(float(o), _clamp_rgb(mean_o), 0.0))
        else:
            stops.append(GradientStop(float(o), _clamp_rgb(best_L), round(best_a, 4)))

    if max(s.opacity for s in stops) < 0.03:
        return None

    lg = LinearGradientSpec(
        id=grad_id, x1=p1x, y1=p1y, x2=p2x, y2=p2y, stops=tuple(stops)
    )
    pad = 2.0
    rect = SvgPrimitive(
        tag="rect",
        attrs={
            "x": f"{x0 - pad:.2f}",
            "y": f"{y0 - pad:.2f}",
            "width": f"{(x1 - x0) + 2 * pad:.2f}",
            "height": f"{(y1 - y0) + 2 * pad:.2f}",
        },
        fill=lg,
        role="longitudinal_lighting",
    )
    return rect


# ---------------------------------------------------------------------------
# Block 3: Route A — Double-Wall Curvilinear Ribbon Shader (Concentric Radial + G1 Biarc)
# ---------------------------------------------------------------------------


def _build_g1_biarc(
    p0: np.ndarray, t0: np.ndarray, p1: np.ndarray, t1: np.ndarray
) -> list[dict[str, Any]]:
    """Exact G1 equal-tangent biarc connecting (p0, t0) to (p1, t1).

    Guarantees 0.000 px position mismatch and 0.000 deg normal mismatch at every joint.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    t0 = np.asarray(t0, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.float64)
    t0 = t0 / max(float(np.linalg.norm(t0)), 1e-9)
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-9)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-4:
        return []

    # Check if already practically straight
    cross0 = abs(float(v[0] * t0[1] - v[1] * t0[0])) / L
    cross1 = abs(float(v[0] * t1[1] - v[1] * t1[0])) / L
    if cross0 < 0.012 and cross1 < 0.012 and float(np.dot(t0, t1)) > 0.999:
        return [{"kind": "line", "p0": p0, "p1": p1, "t0": t0, "t1": t1}]

    t_sum = t0 + t1
    a = float(np.dot(t_sum, t_sum) - 4.0)
    b = float(-2.0 * np.dot(v, t_sum))
    c = L * L
    if abs(a) < 1e-6:
        d = c / max(abs(b), 1e-6) if abs(b) > 1e-6 else 0.25 * L
    else:
        disc = max(0.0, b * b - 4.0 * a * c)
        r1 = (-b + math.sqrt(disc)) / (2.0 * a)
        r2 = (-b - math.sqrt(disc)) / (2.0 * a)
        d = max(r1, r2)
    if not math.isfinite(d) or d <= 1e-4 or d > 4.0 * L:
        return [{"kind": "line", "p0": p0, "p1": p1, "t0": t0, "t1": t1}]

    q0 = p0 + d * t0
    q1 = p1 - d * t1
    J = 0.5 * (q0 + q1)
    tJ_vec = q1 - q0
    tJ_len = float(np.linalg.norm(tJ_vec))
    if tJ_len < 1e-6:
        return [{"kind": "line", "p0": p0, "p1": p1, "t0": t0, "t1": t1}]
    tJ = tJ_vec / tJ_len

    def _single_arc(pa: np.ndarray, ta: np.ndarray, pb: np.ndarray, tb: np.ndarray) -> dict[str, Any]:
        na = np.array([-ta[1], ta[0]], dtype=np.float64)
        nb = np.array([-tb[1], tb[0]], dtype=np.float64)
        det = float(na[0] * (-nb[1]) - na[1] * (-nb[0]))
        chord = pb - pa
        if abs(det) < 1e-5:
            return {"kind": "line", "p0": pa, "p1": pb, "t0": ta, "t1": tb}
        s = float((chord[0] * (-nb[1]) - chord[1] * (-nb[0])) / det)
        O = pa + s * na
        R = abs(s)
        if not math.isfinite(R) or R > 3500.0 or R < 1e-3:
            return {"kind": "line", "p0": pa, "p1": pb, "t0": ta, "t1": tb}
        sign_n = -1.0 if s > 0.0 else 1.0
        return {
            "kind": "arc",
            "p0": pa,
            "p1": pb,
            "t0": ta,
            "t1": tb,
            "cx": float(O[0]),
            "cy": float(O[1]),
            "R": float(R),
            "sign_n": sign_n,
        }

    return [_single_arc(p0, t0, J, tJ), _single_arc(J, tJ, p1, t1)]


def _biarc_curve_error(arcs: list[dict[str, Any]], pts: np.ndarray) -> tuple[float, int]:
    """Compute max point-to-biarc distance and index of worst point."""
    if not arcs or len(pts) == 0:
        return 1e6, 0
    best_d = np.full(len(pts), 1e9, dtype=np.float64)
    for arc in arcs:
        if arc["kind"] == "line":
            pa, pb = arc["p0"], arc["p1"]
            ab = pb - pa
            ab2 = max(float(np.dot(ab, ab)), 1e-9)
            t = np.clip(((pts - pa) @ ab) / ab2, 0.0, 1.0)
            proj = pa[None, :] + t[:, None] * ab[None, :]
            d = np.hypot(pts[:, 0] - proj[:, 0], pts[:, 1] - proj[:, 1])
        else:
            cx, cy, R = arc["cx"], arc["cy"], arc["R"]
            d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - R)
        best_d = np.minimum(best_d, d)
    worst = int(np.argmax(best_d))
    return float(best_d[worst]), worst


def _decompose_curve_biarcs(
    C: np.ndarray,
    T: np.ndarray,
    mean_hw: float,
    is_closed: bool = False,
    max_arcs: int = 16,
) -> list[dict[str, Any]]:
    """Adaptive recursive G1 biarc decomposition matching C(s) within sub-pixel accuracy."""
    M = len(C)
    tol = max(0.55, 0.075 * mean_hw)
    min_r_safe = max(2.0, 1.25 * mean_hw)

    if is_closed:
        # Split closed loop into 4 quarters first, then refine if needed
        q = [0, M // 4, M // 2, (3 * M) // 4, M]
        C_ext = np.vstack([C, C[0:1]])
        T_ext = np.vstack([T, T[0:1]])
        intervals = [(q[i], q[i + 1]) for i in range(4)]
    else:
        C_ext, T_ext = C, T
        intervals = [(0, M - 1)]

    def refine(i0: int, i1: int, depth: int) -> list[dict[str, Any]]:
        if i1 <= i0 + 1:
            return [{"kind": "line", "p0": C_ext[i0], "p1": C_ext[i1], "t0": T_ext[i0], "t1": T_ext[i1]}]
        arcs = _build_g1_biarc(C_ext[i0], T_ext[i0], C_ext[i1], T_ext[i1])
        err, worst_rel = _biarc_curve_error(arcs, C_ext[i0 : i1 + 1])
        min_r = min((a["R"] for a in arcs if a["kind"] == "arc"), default=1e9)
        # Also guard against overly large angular sweep (> 100 deg)
        max_sweep = 0.0
        for a in arcs:
            if a["kind"] == "arc":
                ang0 = math.atan2(a["p0"][1] - a["cy"], a["p0"][0] - a["cx"])
                ang1 = math.atan2(a["p1"][1] - a["cy"], a["p1"][0] - a["cx"])
                dang = abs((ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi)
                max_sweep = max(max_sweep, dang)
        need_split = (
            (err > tol or min_r < min_r_safe or max_sweep > math.radians(95.0))
            and depth < 3
            and (i1 - i0) >= 6
        )
        if not need_split:
            return arcs
        split = i0 + worst_rel
        if split <= i0 + 2 or split >= i1 - 2:
            split = (i0 + i1) // 2
        return refine(i0, split, depth + 1) + refine(split, i1, depth + 1)

    all_arcs: list[dict[str, Any]] = []
    for a, b in intervals:
        all_arcs.extend(refine(a, b, 0))
        if len(all_arcs) >= max_arcs:
            break
    return all_arcs


def _stops_to_radial_bilayer(
    base_stops: tuple[GradientStop, ...],
    R: float,
    hw: float,
    sign_n: float,
) -> tuple[float, tuple[GradientStop, ...]]:
    """Map transverse stops (t=0 at n=-1, t=1 at n=+1) onto radial gradient offsets [0, 1]."""
    r_outer = R + hw
    mapped: list[GradientStop] = []
    for st in base_stops:
        # t in [0, 1] -> n = 2*t - 1 in [-1, 1]
        n_val = 2.0 * st.offset - 1.0
        r_val = R + sign_n * n_val * hw
        off = float(np.clip(r_val / max(r_outer, 1e-4), 0.0, 1.0))
        mapped.append(GradientStop(round(off, 4), st.color, st.opacity))
    mapped.sort(key=lambda s: s.offset)
    # Deduplicate nearly identical offsets cleanly
    dedup: list[GradientStop] = []
    for s in mapped:
        if dedup and abs(s.offset - dedup[-1].offset) < 1e-4:
            dedup[-1] = s
        else:
            dedup.append(s)
    if dedup and dedup[0].offset > 0.0005:
        dedup.insert(0, GradientStop(0.0, dedup[0].color, dedup[0].opacity))
    if dedup and dedup[-1].offset < 0.9995:
        dedup.append(GradientStop(1.0, dedup[-1].color, dedup[-1].opacity))
    return r_outer, tuple(dedup)


def _reconstruct_route_a_single_radial(
    region: MaterialRegion,
    geom: RibbonGeometry,
    stops_n: tuple[GradientStop, ...],
    orig_rgb: np.ndarray,
    add_longitudinal: bool = True,
) -> MaterialCandidate | None:
    """Route A1: Single concentric <radialGradient> for circular bilayer arcs & closed rings."""
    R = geom.circle_r
    hw = geom.mean_hw
    if R > 3000.0 or R < max(2.0, 1.12 * hw):
        return None
    if geom.circle_err > max(1.6, 0.28 * hw):
        return None

    cx, cy = geom.circle_cx, geom.circle_cy
    # Check whether +N points outward (+1) or inward (-1) from (cx, cy)
    rad_vecs = geom.centerline - np.array([[cx, cy]], dtype=np.float64)
    sign_n = 1.0 if float(np.mean(np.sum(rad_vecs * geom.normals, axis=1))) >= 0.0 else -1.0

    # Refit stops directly against exact radial distance from (cx, cy) for sub-pixel accuracy!
    x0, y0, x1, y1 = region.bbox
    valid = region.mask
    ys_m, xs_m = np.nonzero(valid)
    rx = xs_m.astype(np.float64) + x0 + 0.5 - cx
    ry = ys_m.astype(np.float64) + y0 + 0.5 - cy
    dists = np.hypot(rx, ry)
    r_lo = max(0.5, float(np.percentile(dists, 0.5)))
    r_hi = max(r_lo + 1.5, float(np.percentile(dists, 99.5)))
    r_outer = r_hi
    t_rad = np.clip((dists - r_lo) / max(r_hi - r_lo, 1e-4), 0.0, 1.0)
    rgb_m = orig_rgb[y0:y1, x0:x1][valid].astype(np.float64)
    is_pure = region.pure_mask[valid] if region.pure_mask is not None and np.any(region.pure_mask[valid]) else np.ones(dists.size, dtype=bool)
    w = np.where(is_pure, 1.0, 0.50)
    knots = adaptive_knot_offsets(t_rad, rgb_m, n_stops=11)
    local_stops = fit_stops_lsq(t_rad, rgb_m, offsets=knots, weights=w, ridge=1.2e-3, smooth_reg=1.6e-3, suppress_dips=False)
    local_stops = simplify_stops(local_stops, max_de_err=0.42, min_stops=3)

    # Remap [0, 1] over [r_lo, r_hi] -> [r_lo / r_outer, 1.0]
    rad_stops: list[GradientStop] = []
    for st in local_stops:
        off = float(np.clip((r_lo + st.offset * (r_hi - r_lo)) / r_outer, 0.0, 1.0))
        rad_stops.append(GradientStop(round(off, 4), st.color, 1.0))
    if rad_stops[0].offset > 0.0005:
        rad_stops.insert(0, GradientStop(0.0, rad_stops[0].color, 1.0))
    if rad_stops[-1].offset < 0.9995:
        rad_stops.append(GradientStop(1.0, rad_stops[-1].color, 1.0))

    rg = RadialGradientSpec(
        id=f"T04_AR_{region.region_id}",
        cx=cx,
        cy=cy,
        r=r_outer,
        fx=cx,
        fy=cy,
        stops=tuple(rad_stops),
    )
    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M1 if not add_longitudinal else EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=rg,
        complexity_cost=1.2,
        diagnostics={"route": "route_a_radial", "circle_r": round(R, 2), "circle_err": round(geom.circle_err, 3)},
    )

    if add_longitudinal:
        ov = _fit_longitudinal_translucent_overlay(cand, region, orig_rgb, geom, f"T04_AL_{region.region_id}")
        if ov is not None:
            cand_with_ov = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=[ov],
                complexity_cost=2.0,
                diagnostics={**cand.diagnostics, "longitudinal_overlay": True},
            )
            patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
            m = region.mask
            mae0 = float(np.mean(np.abs(render_candidate_fast(cand, region.bbox, m)[m] - patch[m])))
            mae1 = float(np.mean(np.abs(render_candidate_fast(cand_with_ov, region.bbox, m)[m] - patch[m])))
            if mae1 < mae0 - 0.55:
                cand = cand_with_ov
    return cand


def _reconstruct_route_a_biarc(
    region: MaterialRegion,
    geom: RibbonGeometry,
    stops_n: tuple[GradientStop, ...],
    mean_rgb: RGB,
    orig_rgb: np.ndarray,
    add_longitudinal: bool = True,
) -> MaterialCandidate | None:
    """Route A2: Exact G1 Biarc osculating <radialGradient> wedges (zero kinks, zero cracks)."""
    hw = geom.mean_hw
    arcs = _decompose_curve_biarcs(geom.centerline, geom.tangents, hw, is_closed=geom.is_closed)
    if not arcs:
        return None

    ext = max(hw * 1.65, float(np.max(np.maximum(geom.w_pos, geom.w_neg))) * 1.25 + 2.0)
    overlays: list[SvgPrimitive] = []
    n_arcs = len(arcs)
    for k, arc in enumerate(arcs):
        pa, pb, ta, tb = arc["p0"], arc["p1"], arc["t0"], arc["t1"]
        na = np.array([-ta[1], ta[0]], dtype=np.float64)
        nb = np.array([-tb[1], tb[0]], dtype=np.float64)
        has_next = (k < n_arcs - 1) or geom.is_closed

        if arc["kind"] == "line":
            # Extend slightly past start/end along tangent for 1.6 px underlap underneath next wedge
            pa_e = pa - (1.6 * ta if k == 0 and not geom.is_closed else 0.0 * ta)
            pb_e = pb + (1.6 * tb if has_next or not geom.is_closed else 0.0 * tb)
            w_pts = np.array([pa_e + ext * na, pb_e + ext * nb, pb_e - ext * nb, pa_e - ext * na], dtype=np.float64)
            qd = _polyline_to_path_d(w_pts, closed=True)
            mid = 0.5 * (pa + pb)
            nm = 0.5 * (na + nb)
            nm = nm / max(float(np.linalg.norm(nm)), 1e-8)
            paint: SvgPaint = LinearGradientSpec(
                id=f"T04_BA_{region.region_id}_{k}",
                x1=float(mid[0] - hw * nm[0]),
                y1=float(mid[1] - hw * nm[1]),
                x2=float(mid[0] + hw * nm[0]),
                y2=float(mid[1] + hw * nm[1]),
                stops=stops_n,
            )
        else:
            cx, cy, R, sign_n = arc["cx"], arc["cy"], arc["R"], arc["sign_n"]
            ang0 = math.atan2(pa[1] - cy, pa[0] - cx)
            ang1 = math.atan2(pb[1] - cy, pb[0] - cx)
            dang = (ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi
            if abs(dang) < 1e-5:
                continue
            ov_ang = math.copysign(min(0.08, 1.8 / max(R, 1.0)), dang)
            a_start = ang0 - (ov_ang if k == 0 and not geom.is_closed else 0.0)
            a_end = ang0 + dang + (ov_ang if has_next or not geom.is_closed else 0.0)
            n_w = max(6, int(math.ceil(abs(a_end - a_start) / math.radians(10.0))) + 2)
            angs = np.linspace(a_start, a_end, n_w)
            r_hi = R + ext
            r_lo = max(0.5, R - min(ext, 0.85 * R))
            outer_w = np.stack([cx + r_hi * np.cos(angs), cy + r_hi * np.sin(angs)], axis=-1)
            inner_w = np.stack([cx + r_lo * np.cos(angs[::-1]), cy + r_lo * np.sin(angs[::-1])], axis=-1)
            w_pts = np.vstack([outer_w, inner_w])
            qd = _polyline_to_path_d(w_pts, closed=True)
            r_outer, r_stops = _stops_to_radial_bilayer(stops_n, R, hw, sign_n)
            paint = RadialGradientSpec(
                id=f"T04_BA_{region.region_id}_{k}",
                cx=cx,
                cy=cy,
                r=r_outer,
                fx=cx,
                fy=cy,
                stops=r_stops,
            )
        overlays.append(SvgPrimitive(tag="path", attrs={"d": qd}, fill=paint, role="biarc_bilayer_strip"))

    if not overlays:
        return None

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=SolidPaint(mean_rgb),
        overlays=overlays,
        complexity_cost=1.2 + 0.35 * len(overlays),
        diagnostics={"route": "route_a_biarc", "n_arcs": len(overlays)},
    )

    if add_longitudinal:
        ov = _fit_longitudinal_translucent_overlay(cand, region, orig_rgb, geom, f"T04_BAL_{region.region_id}")
        if ov is not None:
            cand2 = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + [ov],
                complexity_cost=cand.complexity_cost + 0.8,
                diagnostics={**cand.diagnostics, "longitudinal_overlay": True},
            )
            x0, y0, x1, y1 = region.bbox
            patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
            m = region.mask
            mae0 = float(np.mean(np.abs(render_candidate_fast(cand, region.bbox, m)[m] - patch[m])))
            mae1 = float(np.mean(np.abs(render_candidate_fast(cand2, region.bbox, m)[m] - patch[m])))
            if mae1 < mae0 - 0.55:
                cand = cand2
    return cand


def _reconstruct_route_a_linear(
    region: MaterialRegion,
    geom: RibbonGeometry,
    stops_n: tuple[GradientStop, ...],
    orig_rgb: np.ndarray,
    add_longitudinal: bool = False,
) -> MaterialCandidate:
    """Route A3: Single clean transverse <linearGradient> for gentle/straight membrane bands."""
    nm = geom.normals.mean(axis=0)
    nlen = float(np.linalg.norm(nm))
    if nlen < 1e-6:
        nm = np.array([0.0, 1.0], dtype=np.float64)
    else:
        nm = nm / nlen
    x0, y0, x1, y1 = region.bbox
    ys_m, xs_m = np.nonzero(region.mask)
    px = xs_m.astype(np.float64) + x0 + 0.5
    py = ys_m.astype(np.float64) + y0 + 0.5
    mx, my = float(px.mean()), float(py.mean())
    proj = (px - mx) * nm[0] + (py - my) * nm[1]
    p_lo, p_hi = float(np.percentile(proj, 1.0)), float(np.percentile(proj, 99.0))
    if p_hi - p_lo < 2.0:
        p_lo, p_hi = -geom.mean_hw, geom.mean_hw

    t_lin = np.clip((proj - p_lo) / max(p_hi - p_lo, 1e-4), 0.0, 1.0)
    rgb_m = orig_rgb[y0:y1, x0:x1][region.mask].astype(np.float64)
    is_pure = (
        region.pure_mask[region.mask]
        if region.pure_mask is not None and np.any(region.pure_mask[region.mask])
        else np.ones(t_lin.size, dtype=bool)
    )
    knots = adaptive_knot_offsets(t_lin, rgb_m, n_stops=6)
    stops = fit_stops_lsq(
        t_lin, rgb_m, offsets=knots, weights=np.where(is_pure, 1.0, 0.45), ridge=8e-3, smooth_reg=1.2e-2, suppress_dips=False
    )
    stops = simplify_stops(stops, max_de_err=0.65, min_stops=2)
    lg = LinearGradientSpec(
        id=f"T04_ALin_{region.region_id}",
        x1=float(mx + p_lo * nm[0]),
        y1=float(my + p_lo * nm[1]),
        x2=float(mx + p_hi * nm[0]),
        y2=float(my + p_hi * nm[1]),
        stops=stops,
    )
    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M1,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=lg,
        complexity_cost=1.0,
        diagnostics={"route": "route_a_linear"},
    )
    if add_longitudinal:
        ov = _fit_longitudinal_translucent_overlay(cand, region, orig_rgb, geom, f"T04_ALinL_{region.region_id}")
        if ov is not None:
            cand2 = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=EngineVersion.M3,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=[ov],
                complexity_cost=1.8,
                diagnostics={"route": "route_a_linear", "longitudinal_overlay": True},
            )
            patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
            m = region.mask
            if (
                float(np.mean(np.abs(render_candidate_fast(cand2, region.bbox, m)[m] - patch[m])))
                < float(np.mean(np.abs(render_candidate_fast(cand, region.bbox, m)[m] - patch[m]))) - 0.55
            ):
                cand = cand2
    return cand


def _reconstruct_route_a(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    geom: RibbonGeometry,
    field_info: dict[str, Any],
    version: EngineVersion,
    force_sub: str | None = None,
) -> MaterialCandidate | None:
    """Route A coordinator: evaluates concentric radial, G1 biarc, and transverse linear."""
    stops_n = _fit_transverse_stops(
        field_info["n_vals"], field_info["rgb_vals"], field_info["is_pure"], n_stops=11, t_from_n_sign=1.0
    )
    allow_ov = VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M3]
    cands: list[MaterialCandidate] = []

    if force_sub in (None, "radial"):
        c_rad = _reconstruct_route_a_single_radial(region, geom, stops_n, orig_rgb, add_longitudinal=allow_ov)
        if c_rad is not None:
            cands.append(c_rad)

    if force_sub in (None, "biarc") and (VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M3] or force_sub == "biarc"):
        if geom.total_bend_rad >= math.radians(10.0) or force_sub == "biarc":
            c_ba = _reconstruct_route_a_biarc(
                region, geom, stops_n, field_info["mean_rgb"], orig_rgb, add_longitudinal=allow_ov
            )
            if c_ba is not None:
                cands.append(c_ba)

    if force_sub in (None, "linear") or not cands:
        if not geom.is_closed:
            cands.append(_reconstruct_route_a_linear(region, geom, stops_n, orig_rgb, add_longitudinal=allow_ov))

    if not cands:
        return None

    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    m = region.mask
    eval_m = region.pure_mask if (region.pure_mask is not None and np.count_nonzero(region.pure_mask) >= 16) else m
    best_c: MaterialCandidate | None = None
    best_obj = float("inf")
    for c in cands:
        ren = render_candidate_fast(c, region.bbox, m)
        mae = float(np.mean(np.abs(ren[eval_m] - patch[eval_m])))
        de = float(np.mean(oklab_delta_e(ren[eval_m], patch[eval_m])))
        c.predicted_mae = mae
        c.predicted_oklab_de = de
        # Pareto complexity penalty ensures multi-arc biarc wins only when curvature genuinely reduces MAE
        c_pen = 0.34 if c.diagnostics.get("route") == "route_a_biarc" else 0.20
        obj = mae + 0.55 * de + c_pen * c.complexity_cost
        if obj < best_obj:
            best_obj = obj
            best_c = c
    return best_c


# ---------------------------------------------------------------------------
# Block 4: Route B — Periodic Hydrophilic Head-Group + Tail Microstructure
# ---------------------------------------------------------------------------


def _fit_region_ellipse(region: MaterialRegion) -> tuple[float, float, float, float, float]:
    """Fit centered 2D inertia ellipse returning (cx, cy, rx, ry, angle_deg)."""
    x0, y0, x1, y1 = region.bbox
    ys, xs = np.nonzero(region.mask)
    if ys.size < 6:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        r = max(2.0, 0.5 * math.hypot(x1 - x0, y1 - y0))
        return cx, cy, r, r, 0.0
    px = xs.astype(np.float64) + x0 + 0.5
    py = ys.astype(np.float64) + y0 + 0.5
    cx, cy = float(px.mean()), float(py.mean())
    dx, dy = px - cx, py - cy
    cov = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Uniform ellipse has eigenvalues rx^2 / 4, ry^2 / 4
    ry = max(1.8, 2.0 * math.sqrt(max(float(eigvals[0]), 0.25)))
    rx = max(ry, 2.0 * math.sqrt(max(float(eigvals[1]), 0.25)))
    v_maj = eigvecs[:, 1]
    ang = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0])))
    return cx, cy, rx, ry, ang


def _estimate_head_highlight_offset(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> tuple[np.ndarray, float]:
    """Estimate aspect-invariant 2D highlight offset vector u = (ux, uy) and contrast strength.

    Uses OLS 2D luminance gradient direction (immune to oval aspect-ratio bias!) scaled by
    radial highlight peak offset magnitude.
    """
    x0, y0, x1, y1 = region.bbox
    m = region.pure_mask if (region.pure_mask is not None and np.count_nonzero(region.pure_mask) >= 12) else region.mask
    ys, xs = np.nonzero(m)
    if ys.size < 6:
        return np.array([-0.28, -0.28], dtype=np.float64), 0.0
    patch = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
    luma = rgb_luma(patch)
    l_p90, l_p15 = float(np.percentile(luma, 90)), float(np.percentile(luma, 15))
    contrast = max(0.0, l_p90 - l_p15)
    if contrast < 4.0:
        return np.array([-0.25, -0.25], dtype=np.float64), contrast

    px = xs.astype(np.float64) + x0 + 0.5
    py = ys.astype(np.float64) + y0 + 0.5
    r_eq = max(2.0, math.sqrt(rx * ry))

    # 1) Aspect-invariant 2D OLS luminance gradient direction
    A = np.column_stack([px - cx, py - cy, np.ones_like(px)])
    coef, _, _, _ = np.linalg.lstsq(A, luma, rcond=None)
    gx, gy = float(coef[0]), float(coef[1])
    gnorm = math.hypot(gx, gy)

    # 2) Bright-peak centroid offset magnitude
    thr = float(np.percentile(luma, 75))
    w = np.maximum(0.0, luma - thr) ** 1.5
    if float(w.sum()) > 1e-5:
        hx = float(np.sum(px * w) / w.sum())
        hy = float(np.sum(py * w) / w.sum())
        u_cent = np.array([(hx - cx) / r_eq, (hy - cy) / r_eq], dtype=np.float64)
    else:
        u_cent = np.array([-0.28, -0.28], dtype=np.float64)

    if gnorm > 0.35:
        u_dir = np.array([gx / gnorm, gy / gnorm], dtype=np.float64)
        # Project bright-centroid offset onto OLS gradient direction (or use typical glossy offset 0.38)
        mag = float(np.clip(max(float(np.dot(u_cent, u_dir)), 0.34), 0.28, 0.65))
        u = u_dir * mag
    else:
        u = u_cent
        unorm = float(np.linalg.norm(u))
        if unorm > 0.65:
            u = u * (0.65 / unorm)
    return u, contrast


def _head_gradient_geometry(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    ang_deg: float,
    light_offset_xy: tuple[float, float],
    c_shift: float = 1.0,
    r_mult: float = 1.55,
    allow_ellipse: bool = True,
) -> tuple[float, float, float, float, float, str | None, bool, float]:
    """Compute Illustrator-safe SVG 1.1 radial gradient geometry for a 3D lit lipid head-group.

    Returns (gcx, gcy, r_grad, fx, fy, gradient_transform, use_ellipse, aspect).
    """
    r_base = max(rx, ry, 2.0)
    aspect = ry / max(rx, 1e-4)
    use_ellipse = allow_ellipse and (aspect < 0.88) and (r_base >= 4.0)

    ux, uy = float(light_offset_xy[0]), float(light_offset_xy[1])
    # When concentric (c_shift >= 0.95), fx == gcx so ||f - gc|| == 0 regardless of shift; allows broad 3D domes!
    max_u = 2.60 if c_shift >= 0.95 else 0.72
    un = math.hypot(ux, uy)
    if un > max_u:
        ux, uy = ux * (max_u / un), uy * (max_u / un)

    if use_ellipse:
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        lx = ux * ca + uy * sa
        ly = (-ux * sa + uy * ca) / max(aspect, 0.45)
        ln = math.hypot(lx, ly)
        if ln > max_u:
            lx, ly = lx * (max_u / ln), ly * (max_u / ln)
        fx = cx + lx * rx
        fy = cy + ly * rx
        gcx = cx + c_shift * lx * rx
        gcy = cy + c_shift * ly * rx
        r_grad = max(2.2, rx * r_mult)
        gt = f"translate({cx:.2f},{cy:.2f}) rotate({ang_deg:.2f}) scale(1,{aspect:.4f}) translate({-cx:.2f},{-cy:.2f})"
    else:
        r_eq = max(2.2, 0.5 * (rx + ry))
        fx = cx + ux * r_eq
        fy = cy + uy * r_eq
        gcx = cx + c_shift * ux * r_eq
        gcy = cy + c_shift * uy * r_eq
        r_grad = max(2.2, r_eq * r_mult)
        gt = None

    # Enforce strict Illustrator focal safety ||f - gc|| <= 0.78 * r_grad
    fdx, fdy = fx - gcx, fy - gcy
    fd = math.hypot(fdx, fdy)
    lim = 0.78 * r_grad
    if fd > lim and fd > 1e-6:
        fx = gcx + fdx * (lim / fd)
        fy = gcy + fdy * (lim / fd)
    return gcx, gcy, r_grad, fx, fy, gt, use_ellipse, aspect


def _eval_head_t_param(
    px: np.ndarray,
    py: np.ndarray,
    cx: float,
    cy: float,
    ang_deg: float,
    gcx: float,
    gcy: float,
    r_grad: float,
    fx: float,
    fy: float,
    use_ellipse: bool,
    aspect: float,
) -> np.ndarray:
    """Exact SVG 1.1 radial gradient parameter t in [0, 1] matching eval_paint_on_grid."""
    if use_ellipse:
        rad = math.radians(-ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx0, dy0 = px - cx, py - cy
        xg = cx + (dx0 * ca - dy0 * sa)
        yg = cy + (dx0 * sa + dy0 * ca) / max(aspect, 0.45)
    else:
        xg, yg = px, py

    vx, vy = gcx - fx, gcy - fy
    dx, dy = xg - fx, yg - fy
    if abs(vx) < 1e-5 and abs(vy) < 1e-5:
        return np.clip(np.hypot(dx, dy) / max(r_grad, 1e-4), 0.0, 1.0)
    a_c = max(r_grad * r_grad - (vx * vx + vy * vy), 1e-6)
    b_c = dx * vx + dy * vy
    c_c = dx * dx + dy * dy
    return np.clip((-b_c + np.sqrt(np.maximum(0.0, b_c * b_c + a_c * c_c))) / a_c, 0.0, 1.0)


def _build_glossy_head_candidate(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    light_offset_xy: tuple[float, float],
    canonical_stops: tuple[GradientStop, ...] | None = None,
    canonical_lab_shift: np.ndarray | None = None,
    blend_canonical: float = 0.0,
    replaces_ids: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
    c_shift: float | None = None,
    r_mult: float | None = None,
    allow_ellipse: bool = True,
) -> MaterialCandidate:
    """Build a clean, glossy, elliptical 3D radial gradient candidate for one lipid head-group."""
    cx, cy, rx, ry, ang_deg = _fit_region_ellipse(region)
    x0, y0, x1, y1 = region.bbox
    m = region.mask
    ys_m, xs_m = np.nonzero(m)
    px = xs_m.astype(np.float64) + x0 + 0.5
    py = ys_m.astype(np.float64) + y0 + 0.5
    rgb_m = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
    is_pure = (
        region.pure_mask[m]
        if region.pure_mask is not None and np.any(region.pure_mask[m])
        else np.ones(px.size, dtype=bool)
    )
    w = np.where(is_pure, 1.0, 0.50)

    # If (c_shift, r_mult) not fixed by ensemble optimizer, choose best 3D dome optics for this head
    if c_shift is None or r_mult is None:
        opt_grid = [
            (0.0, 1.08, True), (0.65, 1.45, True),
            (1.0, 1.55, False), (1.0, 1.85, False), (1.0, 2.35, False),
        ]
        best_err = float("inf")
        best_tri = (1.0, 1.60, False)
        for cs_t, rm_t, ae_t in opt_grid:
            gcx_t, gcy_t, rg_t, fx_t, fy_t, _, ue_t, asp_t = _head_gradient_geometry(
                cx, cy, rx, ry, ang_deg, light_offset_xy, c_shift=cs_t, r_mult=rm_t, allow_ellipse=ae_t
            )
            tv_t = _eval_head_t_param(px, py, cx, cy, ang_deg, gcx_t, gcy_t, rg_t, fx_t, fy_t, ue_t, asp_t)
            st_t = fit_stops_lsq(tv_t, rgb_m, offsets=[0.0, 0.25, 0.55, 0.82, 1.0], weights=w, ridge=6e-3, smooth_reg=1.0e-2, suppress_dips=True)
            offs_t = np.array([s.offset for s in st_t])
            cols_t = np.array([s.color for s in st_t], dtype=np.float64)
            pred_t = np.column_stack([np.interp(tv_t, offs_t, cols_t[:, ch]) for ch in range(3)])
            err_t = float(np.mean(np.abs(pred_t[is_pure] - rgb_m[is_pure])))
            if err_t < best_err:
                best_err = err_t
                best_tri = (cs_t, rm_t, ae_t)
        c_shift, r_mult, allow_ellipse = best_tri

    gcx, gcy, r_grad, fx, fy, gt, use_ellipse, aspect = _head_gradient_geometry(
        cx, cy, rx, ry, ang_deg, light_offset_xy, c_shift=c_shift, r_mult=r_mult, allow_ellipse=allow_ellipse
    )
    t_vals = _eval_head_t_param(px, py, cx, cy, ang_deg, gcx, gcy, r_grad, fx, fy, use_ellipse, aspect)

    local_offs = np.array([0.0, 0.22, 0.50, 0.78, 1.0], dtype=np.float64)
    local_stops = fit_stops_lsq(t_vals, rgb_m, offsets=local_offs, weights=w, ridge=6e-3, smooth_reg=1.0e-2, suppress_dips=True)

    # Blend with ensemble canonical profile if harmonized in a ring/chain!
    if canonical_stops is not None and blend_canonical > 0.0:
        alpha_c = float(np.clip(blend_canonical, 0.0, 0.90))
        shift_lab = np.zeros(3, dtype=np.float64) if canonical_lab_shift is None else canonical_lab_shift
        blended: list[GradientStop] = []
        l_offs = np.array([s.offset for s in local_stops], dtype=np.float64)
        l_cols = np.array([s.color for s in local_stops], dtype=np.float64)
        for cs in canonical_stops:
            c_lab = rgb_to_oklab(np.array(cs.color, dtype=np.float64)) + shift_lab
            c_rgb = oklab_to_rgb(c_lab)
            l_rgb = np.array([np.interp(cs.offset, l_offs, l_cols[:, k]) for k in range(3)], dtype=np.float64)
            mix_rgb = alpha_c * c_rgb + (1.0 - alpha_c) * l_rgb
            blended.append(GradientStop(cs.offset, _clamp_rgb(mix_rgb), 1.0))
        final_stops = tuple(blended)
    else:
        final_stops = simplify_stops(local_stops, max_de_err=0.75, min_stops=3)

    rg = RadialGradientSpec(
        id=f"T04_HD_{region.region_id}",
        cx=gcx,
        cy=gcy,
        r=r_grad,
        fx=fx,
        fy=fy,
        stops=final_stops,
        gradient_transform=gt,
    ).clamped_focal(0.80)

    ux, uy = float(light_offset_xy[0]), float(light_offset_xy[1])
    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=rg,
        replaces_region_ids=list(replaces_ids) if replaces_ids else [],
        confidence=0.86 if canonical_stops is not None else 0.72,
        complexity_cost=1.1,
        diagnostics={
            "route": "route_b_head_group",
            "harmonized": canonical_stops is not None,
            "elliptical": use_ellipse,
            "c_shift": round(c_shift, 2),
            "r_mult": round(r_mult, 2),
            "light_offset": [round(ux, 3), round(uy, 3)],
            **(extra_meta or {}),
        },
    )
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    ren = render_candidate_fast(cand, region.bbox, m)
    cand.predicted_mae = float(np.mean(np.abs(ren[m] - patch[m])))
    cand.predicted_oklab_de = float(np.mean(oklab_delta_e(ren[m], patch[m])))
    return cand


def _reconstruct_route_b_embedded_microstructure(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    geom: RibbonGeometry,
    field_info: dict[str, Any],
    context: SceneContext | None = None,
) -> MaterialCandidate | None:
    """Route B (single-region composite): smooth background leaflet wash + repeating glossy heads."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    m = region.mask
    if geom.arc_length < 30.0 or geom.mean_hw < 3.0:
        return None

    # First build smooth background leaflet wash via Route A
    bg_cand = _reconstruct_route_a(region, orig_rgb, geom, field_info, EngineVersion.M1)
    if bg_cand is None:
        return None
    bg_ren = render_candidate_fast(bg_cand, region.bbox, m)

    # Sample luminance residual along curve s for outer/inner leaflets to find periodic beads
    valid = m & np.isfinite(geom.s_map) & np.isfinite(geom.n_map)
    res_luma = rgb_luma(patch) - rgb_luma(bg_ren)
    n_bins = int(np.clip(round(geom.arc_length / 1.5), 24, 220))
    se = np.linspace(0.0, 1.0, n_bins + 1)

    best_band_peaks: list[tuple[float, float]] = []  # (s_norm, n_center)
    best_band_r = max(2.8, 0.55 * geom.mean_hw)
    best_band_score = 0.0

    for n_lo, n_hi, n_mid in [(-0.95, 0.95, 0.0), (0.05, 0.95, 0.5), (-0.95, -0.05, -0.5)]:
        sel = valid & (geom.n_map >= n_lo) & (geom.n_map <= n_hi)
        if np.count_nonzero(sel) < 25:
            continue
        si = np.clip(np.searchsorted(se, geom.s_map[sel], side="right") - 1, 0, n_bins - 1)
        prof = np.zeros(n_bins, dtype=np.float64)
        cnt = np.zeros(n_bins, dtype=np.float64)
        np.add.at(prof, si, res_luma[sel])
        np.add.at(cnt, si, 1.0)
        ok = cnt > 0
        if np.count_nonzero(ok) < 16:
            continue
        xi = np.arange(n_bins, dtype=np.float64)
        prof[ok] /= cnt[ok]
        prof = np.interp(xi, xi[ok], prof[ok])
        prof_s = gaussian_filter1d(prof, sigma=1.4, mode="wrap" if geom.is_closed else "nearest")
        amp = float(np.std(prof_s))
        if amp < 2.2:
            continue
        # Detect local maxima separated by >= 5 px
        px_per_bin = geom.arc_length / max(n_bins, 1)
        min_sep = max(3, int(round(max(5.0, 0.85 * geom.mean_hw) / max(px_per_bin, 0.5))))
        cand_peaks: list[int] = []
        for idx in range(1, n_bins - 1):
            if prof_s[idx] > prof_s[idx - 1] and prof_s[idx] >= prof_s[idx + 1] and prof_s[idx] > 0.35 * amp:
                if not cand_peaks or idx - cand_peaks[-1] >= min_sep:
                    cand_peaks.append(idx)
                elif prof_s[idx] > prof_s[cand_peaks[-1]]:
                    cand_peaks[-1] = idx
        if len(cand_peaks) >= 4:
            gaps = np.diff(cand_peaks) * px_per_bin
            med_gap = float(np.median(gaps))
            cv_gap = float(np.std(gaps) / max(med_gap, 1e-4))
            if cv_gap < 0.45:
                sc = amp * (1.0 - cv_gap)
                if sc > best_band_score:
                    best_band_score = sc
                    best_band_r = float(np.clip(0.42 * med_gap, 2.5, geom.mean_hw * 0.85))
                    best_band_peaks = [((p + 0.5) / n_bins, n_mid) for p in cand_peaks]

    if len(best_band_peaks) < 4:
        return None

    # Build clean translucent radial head highlight/shading overlays at each detected periodic bead
    lx, ly = context.global_light_dir if (context and context.global_light_dir) else (-0.42, -0.42)
    l_n = math.hypot(lx, ly)
    if l_n > 1e-6:
        lx, ly = (lx / l_n) * 0.35, (ly / l_n) * 0.35

    overlays: list[SvgPrimitive] = []
    # Pool highlight/shadow colors across all detected bead disks
    hi_rgbs: list[np.ndarray] = []
    lo_rgbs: list[np.ndarray] = []
    bead_centers: list[tuple[float, float]] = []
    for s_p, n_mid in best_band_peaks:
        ci = int(np.clip(round(s_p * (len(geom.centerline) - 1)), 0, len(geom.centerline) - 1))
        hw_i = geom.w_pos[ci] if n_mid >= 0 else geom.w_neg[ci]
        pt = geom.centerline[ci] + n_mid * hw_i * geom.normals[ci]
        bead_centers.append((float(pt[0]), float(pt[1])))
        # Sample patch near bead
        bx, by = int(round(pt[0] - x0)), int(round(pt[1] - y0))
        rad_i = max(2, int(round(best_band_r)))
        y_a, y_b = max(0, by - rad_i), min(patch.shape[0], by + rad_i + 1)
        x_a, x_b = max(0, bx - rad_i), min(patch.shape[1], bx + rad_i + 1)
        sub_m = m[y_a:y_b, x_a:x_b]
        if np.count_nonzero(sub_m) >= 5:
            sub_rgb = patch[y_a:y_b, x_a:x_b][sub_m]
            sub_l = rgb_luma(sub_rgb)
            hi_rgbs.append(sub_rgb[sub_l >= np.percentile(sub_l, 80)].mean(axis=0))
            lo_rgbs.append(sub_rgb[sub_l <= np.percentile(sub_l, 25)].mean(axis=0))

    if not hi_rgbs:
        return None
    hi_col = _clamp_rgb(np.median(hi_rgbs, axis=0))
    lo_col = _clamp_rgb(np.median(lo_rgbs, axis=0))
    mid_col = _clamp_rgb(0.55 * np.median(hi_rgbs, axis=0) + 0.45 * np.median(lo_rgbs, axis=0))

    for k, (bx, by) in enumerate(bead_centers):
        rg = RadialGradientSpec(
            id=f"T04_MB_{region.region_id}_{k}",
            cx=bx,
            cy=by,
            r=best_band_r,
            fx=bx + lx * best_band_r,
            fy=by + ly * best_band_r,
            stops=(
                GradientStop(0.0, hi_col, 0.82),
                GradientStop(0.55, mid_col, 0.65),
                GradientStop(0.88, lo_col, 0.55),
                GradientStop(1.0, lo_col, 0.0),
            ),
        ).clamped_focal(0.75)
        overlays.append(
            SvgPrimitive(
                tag="circle",
                attrs={"cx": f"{bx:.2f}", "cy": f"{by:.2f}", "r": f"{best_band_r:.2f}"},
                fill=rg,
                role="periodic_head_bead",
            )
        )

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M3,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=bg_cand.base_fill,
        overlays=list(bg_cand.overlays) + overlays,
        complexity_cost=1.5 + 0.25 * len(overlays),
        diagnostics={"route": "route_b_embedded_heads", "bead_count": len(overlays), "bead_r": round(best_band_r, 2)},
    )
    ren = render_candidate_fast(cand, region.bbox, m)
    cand.predicted_mae = float(np.mean(np.abs(ren[m] - patch[m])))
    cand.predicted_oklab_de = float(np.mean(oklab_delta_e(ren[m], patch[m])))
    return cand


# ---------------------------------------------------------------------------
# Block 5: Route C — Dual-Leaflet Translucent Boundary Blending
# ---------------------------------------------------------------------------


def _extract_split_boundary_curves(
    region: MaterialRegion, geom: RibbonGeometry
) -> tuple[str, str]:
    """Extract smooth SVG path strings for the outer (+N) and inner (-N) membrane walls."""
    x0, y0, x1, y1 = region.bbox
    mask_u8 = region.mask.astype(np.uint8) * 255
    cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if geom.is_closed and cnts and hier is not None:
        h0 = hier[0]
        outers = [i for i in range(len(cnts)) if h0[i][3] == -1]
        if outers:
            oi = max(outers, key=lambda i: cv2.contourArea(cnts[i]))
            outer_pts = cnts[oi].reshape(-1, 2).astype(np.float64) + np.array([float(x0) + 0.5, float(y0) + 0.5])
            child = h0[oi][2]
            best_hi, best_ha = -1, 0.0
            while child != -1:
                ha = cv2.contourArea(cnts[child])
                if ha > best_ha:
                    best_ha = ha
                    best_hi = child
                child = h0[child][0]
            outer_d = _polyline_to_smooth_cubic_d(outer_pts, closed=True, step_tol=1.0)
            if best_hi != -1:
                inner_pts = cnts[best_hi].reshape(-1, 2).astype(np.float64) + np.array([float(x0) + 0.5, float(y0) + 0.5])
                inner_d = _polyline_to_smooth_cubic_d(inner_pts, closed=True, step_tol=1.0)
                return outer_d, inner_d
            return outer_d, _polyline_to_smooth_cubic_d(geom.inner_curve, closed=True, step_tol=1.0)

    # Open ribbon: use actual contour split into +N and -N walls if clean, else offset curves
    if cnts:
        main_cnt = max(cnts, key=lambda c: cv2.arcLength(c, True)).reshape(-1, 2).astype(np.float64)
        pts_c = main_cnt + np.array([float(x0) + 0.5, float(y0) + 0.5])
        tree = cKDTree(geom.centerline)
        _, ni = tree.query(pts_c)
        rel = pts_c - geom.centerline[ni]
        dn = rel[:, 0] * geom.normals[ni, 0] + rel[:, 1] * geom.normals[ni, 1]
        pos_mask = dn >= 0.0
        neg_mask = dn < 0.0
        if np.count_nonzero(pos_mask) >= 6 and np.count_nonzero(neg_mask) >= 6:
            # Sort each wall monotonically by s along centerline
            pos_pts = pts_c[pos_mask]
            pos_ord = np.argsort(geom.s_norm[ni[pos_mask]])
            pos_pts = pos_pts[pos_ord]
            neg_pts = pts_c[neg_mask]
            neg_ord = np.argsort(geom.s_norm[ni[neg_mask]])
            neg_pts = neg_pts[neg_ord]
            return (
                _polyline_to_smooth_cubic_d(pos_pts, closed=False, step_tol=1.1),
                _polyline_to_smooth_cubic_d(neg_pts, closed=False, step_tol=1.1),
            )

    return (
        _polyline_to_smooth_cubic_d(geom.outer_curve, closed=geom.is_closed, step_tol=1.1),
        _polyline_to_smooth_cubic_d(geom.inner_curve, closed=geom.is_closed, step_tol=1.1),
    )


def _reconstruct_route_c(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    geom: RibbonGeometry,
    field_info: dict[str, Any],
    version: EngineVersion,
) -> MaterialCandidate | None:
    """Route C: Dual-leaflet translucent boundary blending for thin membrane sheets & basal membranes.

    Combines:
    1. Smooth base leaflet wash (single linear or concentric radial),
    2. Translucent stop-opacity outer/inner leaflet fade bands hugging each wall independently,
    3. Adaptive clipped smooth rim strokes when outer/inner boundary contrast is present.
    """
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    m = region.mask
    valid = m & np.isfinite(geom.n_map)
    if np.count_nonzero(valid) < 20:
        return None

    # Base leaflet wash: interior core color/smooth gradient over n in [-0.7, 0.7]
    n_v = geom.n_map[valid]
    rgb_v = patch[valid]
    core = np.abs(n_v) <= 0.55
    core_rgb = _clamp_rgb(np.median(rgb_v[core], axis=0)) if np.count_nonzero(core) >= 8 else field_info["mean_rgb"]

    # Choose best smooth base paint among Solid core, Concentric Radial (for curved sheets), and Transverse Linear
    base_options: list[SvgPaint] = [SolidPaint(core_rgb)]
    if geom.is_closed or (geom.total_bend_rad > math.radians(8.0) and geom.circle_err <= max(2.2, 0.35 * geom.mean_hw)):
        base_cand = _reconstruct_route_a_single_radial(region, geom, (), orig_rgb, add_longitudinal=False)
        if base_cand is not None and base_cand.base_fill is not None:
            base_options.append(base_cand.base_fill)
    if not geom.is_closed:
        nm = geom.normals.mean(axis=0)
        nm = nm / max(float(np.linalg.norm(nm)), 1e-8)
        ys_m, xs_m = np.nonzero(m)
        px = xs_m.astype(np.float64) + x0 + 0.5
        py = ys_m.astype(np.float64) + y0 + 0.5
        mx, my = float(px.mean()), float(py.mean())
        proj = (px - mx) * nm[0] + (py - my) * nm[1]
        p_lo, p_hi = float(np.percentile(proj, 2.0)), float(np.percentile(proj, 98.0))
        if p_hi - p_lo >= 2.0:
            t_lin = np.clip((proj - p_lo) / (p_hi - p_lo), 0.0, 1.0)
            is_p = region.pure_mask[m] if (region.pure_mask is not None and np.any(region.pure_mask[m])) else np.ones(t_lin.size, dtype=bool)
            stops = fit_stops_lsq(
                t_lin, patch[m], offsets=[0.0, 0.33, 0.67, 1.0],
                weights=np.where(is_p, 1.0, 0.4), ridge=1.5e-2, smooth_reg=3.5e-2, suppress_dips=False
            )
            base_options.append(
                LinearGradientSpec(
                    id=f"T04_CB_{region.region_id}",
                    x1=float(mx + p_lo * nm[0]),
                    y1=float(my + p_lo * nm[1]),
                    x2=float(mx + p_hi * nm[0]),
                    y2=float(my + p_hi * nm[1]),
                    stops=simplify_stops(stops, max_de_err=0.7, min_stops=2),
                )
            )

    eval_m = region.pure_mask if (region.pure_mask is not None and np.count_nonzero(region.pure_mask) >= 16) else m
    best_base_paint = base_options[0]
    best_base_mae = float("inf")
    best_base_ren = None
    for bp in base_options:
        tmp = MaterialCandidate(
            track_id=TRACK_ID, material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
            min_version=EngineVersion.M2, region_id=region.region_id,
            clip_path_d=region.path_d, fill_rule=region.fill_rule, base_fill=bp,
        )
        r_tmp = render_candidate_fast(tmp, region.bbox, m)
        m_tmp = float(np.mean(np.abs(r_tmp[eval_m] - patch[eval_m])))
        if m_tmp < best_base_mae - 0.15:
            best_base_mae = m_tmp
            best_base_paint = bp
            best_base_ren = r_tmp

    base_paint = best_base_paint
    base_only = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M2,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        complexity_cost=1.0,
        diagnostics={"route": "route_c_dual_leaflet"},
    )
    base_ren = best_base_ren if best_base_ren is not None else render_candidate_fast(base_only, region.bbox, m)

    # Greedily add ONLY wall-hugging translucent bands / rim strokes that strictly improve MAE!
    outer_d, inner_d = _extract_split_boundary_curves(region, geom)
    accepted_overlays: list[SvgPrimitive] = []
    cur_mae = float(np.mean(np.abs(base_ren[eval_m] - patch[eval_m])))
    cur_ren = base_ren
    hw = geom.mean_hw

    for side_name, side_sign, wall_d in [("outer", 1.0, outer_d), ("inner", -1.0, inner_d)]:
        if not wall_d:
            continue
        for layer_kind, n_thr, sw_mul, sw_lo, sw_hi, op_div, op_lo, op_hi in [
            ("soft_band", 0.48, 1.15, 2.2, 16.0, 95.0, 0.14, 0.55),
            ("rim_stroke", 0.78, 0.42, 1.2, 5.5, 70.0, 0.25, 0.85),
        ]:
            sel = valid & (side_sign * geom.n_map >= n_thr)
            if np.count_nonzero(sel) < 6:
                continue
            orig_s = patch[sel]
            cur_s = cur_ren[sel]
            if float(np.mean(oklab_delta_e(orig_s, cur_s))) < 1.8:
                continue
            delta = np.median(orig_s, axis=0) - np.median(cur_s, axis=0)
            op = float(np.clip(np.linalg.norm(delta) / op_div, op_lo, op_hi))
            col = _clamp_rgb(np.clip(np.median(cur_s, axis=0) + delta / max(op, 0.12), 0.0, 255.0))
            sw = float(np.clip(hw * sw_mul, sw_lo, sw_hi))
            prim = SvgPrimitive(
                tag="path",
                attrs={"d": wall_d},
                fill=None,
                stroke=SolidPaint(col, opacity=round(op, 3)),
                stroke_width=round(sw, 2),
                role=f"{side_name}_leaflet_{layer_kind}",
            )
            trial = MaterialCandidate(
                track_id=TRACK_ID, material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
                min_version=EngineVersion.M2, region_id=region.region_id,
                clip_path_d=region.path_d, fill_rule=region.fill_rule,
                base_fill=base_paint, overlays=accepted_overlays + [prim],
            )
            t_ren = render_candidate_fast(trial, region.bbox, m)
            t_mae = float(np.mean(np.abs(t_ren[eval_m] - patch[eval_m])))
            if t_mae < cur_mae - 0.12:
                accepted_overlays.append(prim)
                cur_mae = t_mae
                cur_ren = t_ren

    cand_c = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
        min_version=EngineVersion.M2,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        overlays=accepted_overlays,
        complexity_cost=1.0 + 0.35 * len(accepted_overlays),
        diagnostics={"route": "route_c_dual_leaflet", "n_wall_layers": len(accepted_overlays)},
    )
    cand_c.predicted_mae = cur_mae
    cand_c.predicted_oklab_de = float(np.mean(oklab_delta_e(cur_ren[eval_m], patch[eval_m])))
    return cand_c


# ---------------------------------------------------------------------------
# Public Single-Region API: score_region & reconstruct
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score likelihood [0.0, 1.0] that `region` is a lipid membrane, bilayer, or lipid head-group."""
    if region.is_stroke_or_text or region.is_background_touching:
        return 0.0
    if region.area < 30 or region.mask is None:
        return 0.0
    H, W = orig_rgb.shape[:2]
    if region.area > 0.35 * H * W:
        return 0.0

    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = orig_rgb[y0:y1, x0:x1]
    m = region.mask
    rgb_m = patch[m].astype(np.float64)
    if rgb_m.shape[0] < 20:
        return 0.0

    lab_m = rgb_to_oklab(rgb_m)
    de_spread = float(np.mean(np.linalg.norm(lab_m - lab_m.mean(axis=0), axis=1)) * 100.0)
    if de_spread < 1.1:
        # Essentially flat solid fill — no membrane shading structure
        return 0.04

    circ = 4.0 * math.pi * region.area / max(region.perimeter * region.perimeter, 1e-6)
    dist = cv2.distanceTransform(m.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    max_r = float(dist.max())

    # Case 1: Small compact glossy oval/sphere (potential single lipid head-group)
    if 36 <= region.area <= 900 and circ >= 0.52 and max_r >= 2.5 and max_r <= 18.0:
        # Moderate score individually (scene-level ensemble detector boosts to ~0.92!)
        luma = rgb_luma(rgb_m)
        l_span = float(np.percentile(luma, 92) - np.percentile(luma, 10))
        if l_span >= 14.0:
            head_score = float(np.clip(0.32 + 0.24 * circ + 0.14 * min(l_span / 55.0, 1.0), 0.0, 0.72))
            return head_score

    # Case 2: Ribbon / curved bilayer / annular liposome / basal membrane sheet
    if max_r < 1.8 or max_r > 42.0:
        return 0.05

    geom = extract_ribbon_geometry(region)
    if geom is None:
        return 0.05
    if not geom.is_closed and geom.elongation < 1.85:
        return 0.08

    info = _analyze_transverse_field(geom, patch, m, region.pure_mask)
    if not info.get("valid"):
        return 0.05

    score = 0.0
    # 1) Geometry: closed annular ring is a huge liposome/membrane signal; high elongation is a ribbon/sheet
    if geom.is_closed:
        score += 0.42
    else:
        score += 0.28 * min(1.0, (geom.elongation - 1.6) / 3.5)
        # Curved ribbons are stronger biological membrane signals than straight rectangles
        score += 0.12 * min(1.0, geom.total_bend_rad / math.radians(35.0))

    # 2) Transverse shading dominance (Var_n / Var_tot)
    trans_ratio = float(info["trans_ratio"])
    trans_span = float(info["trans_de_span"])
    score += 0.28 * min(1.0, trans_ratio / 0.65) * min(1.0, trans_span / 8.0)

    # 3) Bilayer / double-wall / dual-leaflet optical signatures
    # Multi-band (central trough or two peaks), leaflet asymmetry, or outer/inner wall rims
    bilayer_bonus = 0.0
    if info["peaks"] >= 2 or (info["peaks"] >= 1 and info["valleys"] >= 1):
        bilayer_bonus += 0.22
    if info["leaflet_asym_de"] >= 4.5:
        bilayer_bonus += 0.16 * min(1.0, info["leaflet_asym_de"] / 12.0)
    if abs(info["rim_outer_delta"]) >= 6.0 or abs(info["rim_inner_delta"]) >= 6.0:
        bilayer_bonus += 0.14
    if info["periodic_score"] >= 0.35:
        bilayer_bonus += 0.15 * info["periodic_score"]
    score += min(0.32, bilayer_bonus)

    return float(np.clip(score, 0.0, 1.0))


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    *,
    route: str | None = None,
) -> MaterialCandidate | None:
    """Reconstruct a single lipid membrane / bilayer / lipid head region in pure SVG 1.1.

    Parameters
    ----------
    route : optional str
        None (auto-select Pareto-best across Routes A/B/C), or explicitly one of:
        "route_a", "route_a_radial", "route_a_biarc", "route_a_linear",
        "route_b", "route_c".
    """
    if region.mask is None or region.area < 24:
        return None
    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 or y1 <= y0:
        return None
    patch = orig_rgb[y0:y1, x0:x1]
    m = region.mask
    circ = 4.0 * math.pi * region.area / max(region.perimeter * region.perimeter, 1e-6)

    # Single compact lipid head-group path
    is_compact_head = (region.area <= 1200 and circ >= 0.50)
    if route == "route_b" and is_compact_head:
        cx, cy, rx, ry, _ = _fit_region_ellipse(region)
        if context is not None and context.global_light_dir is not None:
            u = np.array(context.global_light_dir, dtype=np.float64) * 0.36
        else:
            u, _ = _estimate_head_highlight_offset(region, orig_rgb, cx, cy, rx, ry)
        return _build_glossy_head_candidate(region, orig_rgb, (float(u[0]), float(u[1])))

    geom = extract_ribbon_geometry(region)
    if geom is None or (not geom.is_closed and geom.elongation < 1.65):
        if is_compact_head and route in (None, "route_b"):
            cx, cy, rx, ry, _ = _fit_region_ellipse(region)
            if context is not None and context.global_light_dir is not None:
                u = np.array(context.global_light_dir, dtype=np.float64) * 0.36
            else:
                u, _ = _estimate_head_highlight_offset(region, orig_rgb, cx, cy, rx, ry)
            return _build_glossy_head_candidate(region, orig_rgb, (float(u[0]), float(u[1])))
        return None

    field_info = _analyze_transverse_field(geom, patch, m, region.pure_mask)
    if not field_info.get("valid"):
        return None

    # Explicit route dispatch (for ablations & benchmarking)
    if route == "route_a":
        return _reconstruct_route_a(region, orig_rgb, geom, field_info, version)
    if route == "route_a_radial":
        return _reconstruct_route_a(region, orig_rgb, geom, field_info, version, force_sub="radial")
    if route == "route_a_biarc":
        return _reconstruct_route_a(region, orig_rgb, geom, field_info, version, force_sub="biarc")
    if route == "route_a_linear":
        return _reconstruct_route_a(region, orig_rgb, geom, field_info, version, force_sub="linear")
    if route == "route_b":
        c_mb = _reconstruct_route_b_embedded_microstructure(region, orig_rgb, geom, field_info, context)
        if c_mb is not None:
            return c_mb
        # Fallback to Route A if no embedded periodic beads exist inside this single ribbon
        return _reconstruct_route_a(region, orig_rgb, geom, field_info, version)
    if route == "route_c":
        return _reconstruct_route_c(region, orig_rgb, geom, field_info, version)

    # Automatic Pareto selection across Routes A, B (embedded), and C
    candidates: list[MaterialCandidate] = []
    ca = _reconstruct_route_a(region, orig_rgb, geom, field_info, version)
    if ca is not None:
        candidates.append(ca)

    if VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M2]:
        cc = _reconstruct_route_c(region, orig_rgb, geom, field_info, version)
        if cc is not None:
            candidates.append(cc)

    if VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M3] and field_info.get("periodic_score", 0.0) >= 0.32:
        cb = _reconstruct_route_b_embedded_microstructure(region, orig_rgb, geom, field_info, context)
        if cb is not None:
            candidates.append(cb)

    if not candidates:
        return None

    best_c: MaterialCandidate | None = None
    best_obj = float("inf")
    for c in candidates:
        mae = c.predicted_mae if c.predicted_mae is not None else 99.0
        de = c.predicted_oklab_de if c.predicted_oklab_de is not None else 99.0
        obj = mae + 0.55 * de + 0.25 * c.complexity_cost
        if obj < best_obj:
            best_obj = obj
            best_c = c
    if best_c is not None:
        best_c.confidence = float(np.clip(score_region(region, orig_rgb, context), 0.45, 0.96))
    return best_c


# ---------------------------------------------------------------------------
# Block 6: Scene-Level Multi-Region Detection & Harmonization
# ---------------------------------------------------------------------------


def _ransac_circle_indices(
    pts: np.ndarray,
    r_med: float,
    min_inliers: int = 6,
) -> tuple[tuple[float, float, float] | None, list[int]]:
    """Deterministic RANSAC circle finder over 2D bead centroids."""
    n = len(pts)
    if n < min_inliers:
        return None, []
    tol = max(4.5, 1.05 * r_med)
    # Deterministic triplet stride covering whole set uniformly
    best_inliers: list[int] = []
    best_circle: tuple[float, float, float] | None = None
    rng = np.random.default_rng(42)
    n_trials = min(350, max(60, n * 6))
    for _ in range(n_trials):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        # Circumcircle of 3 points
        ax, ay = p1[0], p1[1]
        bx, by = p2[0], p2[1]
        cx_, cy_ = p3[0], p3[1]
        d = 2.0 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
        if abs(d) < 1e-4:
            continue
        ux = ((ax * ax + ay * ay) * (by - cy_) + (bx * bx + by * by) * (cy_ - ay) + (cx_ * cx_ + cy_ * cy_) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx_ - bx) + (bx * bx + by * by) * (ax - cx_) + (cx_ * cx_ + cy_ * cy_) * (bx - ax)) / d
        R = math.hypot(ax - ux, ay - uy)
        if R < 3.5 * r_med or R > 80.0 * r_med:
            continue
        rad_d = np.hypot(pts[:, 0] - ux, pts[:, 1] - uy)
        inliers = np.where(np.abs(rad_d - R) <= tol)[0].tolist()
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_circle = (float(ux), float(uy), float(R))

    if best_circle is None or len(best_inliers) < min_inliers:
        return None, []

    # Refine circle on inliers via Taubin fit
    cx, cy, R, _ = _fit_circle_taubin(pts[best_inliers])
    rad_d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    inliers = np.where(np.abs(rad_d - R) <= tol)[0].tolist()
    if len(inliers) < min_inliers:
        return None, []

    # Verify an empty interior to reject bulk clusters.
    interior_same = int(np.count_nonzero(rad_d < 0.72 * R))
    if interior_same > max(2, int(0.18 * len(inliers))):
        return None, []

    # Verify periodic angular coverage & spacing regularity along ring
    angs = np.sort(np.arctan2(pts[inliers, 1] - cy, pts[inliers, 0] - cx))
    diffs = np.diff(np.concatenate([angs, [angs[0] + 2.0 * math.pi]]))
    # Ignore at most 2 large gaps (e.g. partial arc or occluded linker coil!)
    sorted_d = np.sort(diffs)
    core_diffs = sorted_d[:-2] if len(sorted_d) >= 6 else sorted_d[:-1]
    if len(core_diffs) < 3:
        return None, []
    med_da = float(np.median(core_diffs))
    arc_pitch = med_da * R
    if arc_pitch < 1.3 * r_med or arc_pitch > 5.8 * r_med:
        return None, []
    cv_da = float(np.std(core_diffs) / max(med_da, 1e-5))
    if cv_da > 0.55:
        return None, []

    # Order inliers around circle and deduplicate overlapping sub-fragments at nearly identical angles
    ord_ang = np.argsort(np.arctan2(pts[inliers, 1] - cy, pts[inliers, 0] - cx))
    ordered = [inliers[i] for i in ord_ang]
    return (cx, cy, R), ordered


def _extract_1d_bead_chains(
    pts: np.ndarray,
    radii: np.ndarray,
    labs: np.ndarray,
    min_len: int = 5,
) -> list[list[int]]:
    """Extract smooth 1D curved chains of periodic lipid head-groups while rejecting 2D bulk clusters."""
    n = len(pts)
    if n < min_len:
        return []

    # Build sparse proximity + size + color graph
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            rmax, rmin = max(radii[i], radii[j]), min(radii[i], radii[j])
            if rmax / max(rmin, 1e-4) > 1.65:
                continue
            de = float(np.linalg.norm(labs[i] - labs[j]) * 100.0)
            if de > 16.5:
                continue
            d = float(np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]))
            if 1.25 * (radii[i] + radii[j]) <= d <= 4.4 * (radii[i] + radii[j]):
                adj[i].append((j, d))
                adj[j].append((i, d))

    # Reject dense 2D cluster nodes (nodes with >= 4 close neighbors forming triangles!)
    is_1d = np.zeros(n, dtype=bool)
    best_pair: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        nbs = sorted(adj[i], key=lambda t: t[1])
        if len(nbs) == 0:
            continue
        if len(nbs) >= 4:
            # Count triangles among closest 5 neighbors
            top5 = [j for j, _ in nbs[:5]]
            nb_sets = {u: {v for v, _ in adj[u]} for u in top5}
            tri = 0
            for a_i in range(len(top5)):
                for b_i in range(a_i + 1, len(top5)):
                    if top5[b_i] in nb_sets[top5[a_i]]:
                        tri += 1
            if tri >= 2:
                # Interior of a packed sphere cluster.
                continue
        if len(nbs) == 1:
            is_1d[i] = True
            best_pair[i] = [nbs[0][0]]
        else:
            # Find pair of close neighbors most nearly opposite (180 deg) around i
            chosen = None
            best_cos = 1.0
            for a_i in range(min(4, len(nbs))):
                for b_i in range(a_i + 1, min(4, len(nbs))):
                    u, du = nbs[a_i]
                    v, dv = nbs[b_i]
                    if max(du, dv) / max(min(du, dv), 1e-4) > 1.8:
                        continue
                    vu = (pts[u] - pts[i]) / max(du, 1e-6)
                    vv = (pts[v] - pts[i]) / max(dv, 1e-6)
                    c_ang = float(np.dot(vu, vv))
                    if c_ang < best_cos:
                        best_cos = c_ang
                        chosen = (u, v)
            if chosen is not None and best_cos < -0.45:
                is_1d[i] = True
                best_pair[i] = [chosen[0], chosen[1]]

    # Build mutual 1D chain graph
    chain_adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        if not is_1d[i]:
            continue
        for j in best_pair[i]:
            if is_1d[j] and i in best_pair[j]:
                chain_adj[i].append(j)

    visited = np.zeros(n, dtype=bool)
    chains: list[list[int]] = []
    for i in range(n):
        if visited[i] or len(chain_adj[i]) == 0:
            continue
        # Collect connected component of 1D chain
        comp: list[int] = []
        q = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in chain_adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if len(comp) < min_len:
            continue
        # Order chain starting from an endpoint (degree 1) if open, else any node
        endpoints = [u for u in comp if len(chain_adj[u]) == 1]
        start = endpoints[0] if endpoints else comp[0]
        ordered: list[int] = [start]
        seen = {start}
        cur = start
        while True:
            nxt = [v for v in chain_adj[cur] if v not in seen]
            if not nxt:
                break
            cur = nxt[0]
            ordered.append(cur)
            seen.add(cur)
        if len(ordered) < min_len:
            continue
        # Verify smooth turning angles & uniform pitch
        cpts = pts[ordered]
        vecs = np.diff(cpts, axis=0)
        lens = np.hypot(vecs[:, 0], vecs[:, 1])
        cv_len = float(np.std(lens) / max(float(np.mean(lens)), 1e-4))
        if cv_len > 0.45:
            continue
        uv = vecs / np.maximum(lens[:, None], 1e-6)
        turns = np.arccos(np.clip(np.sum(uv[:-1] * uv[1:], axis=1), -1.0, 1.0))
        if len(turns) > 0 and float(np.median(turns)) > math.radians(38.0):
            continue
        chains.append(ordered)

    return chains


def _detect_head_ensembles(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
) -> list[HeadGroupEnsemble]:
    """Detect periodic circular rings & curved 1D chains of lipid head-group regions in a scene."""
    H, W = orig_rgb.shape[:2]
    cand_indices: list[int] = []
    cand_pts: list[tuple[float, float]] = []
    cand_radii: list[float] = []
    cand_labs: list[np.ndarray] = []

    for idx, r in enumerate(regions):
        if r.is_stroke_or_text or r.is_background_touching or r.mask is None:
            continue
        if not (28 <= r.area <= 1600):
            continue
        circ = 4.0 * math.pi * r.area / max(r.perimeter * r.perimeter, 1e-6)
        if circ < 0.44:
            continue
        x0, y0, x1, y1 = r.bbox
        if x1 <= x0 or y1 <= y0 or x1 > W or y1 > H:
            continue
        m = r.pure_mask if (r.pure_mask is not None and np.count_nonzero(r.pure_mask) >= 10) else r.mask
        rgb_m = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
        # Skip near-white background holes / pure black text glyphs
        luma = rgb_luma(rgb_m)
        l_med = float(np.median(luma))
        if l_med > 246.0 or l_med < 18.0:
            continue
        # Must show at least slight shading OR belong to a glossy bead population
        l_span = float(np.percentile(luma, 92) - np.percentile(luma, 8))
        if l_span < 8.0:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        r_eq = math.sqrt(r.area / math.pi)
        lab_med = np.median(rgb_to_oklab(rgb_m), axis=0)
        cand_indices.append(idx)
        cand_pts.append((cx, cy))
        cand_radii.append(r_eq)
        cand_labs.append(lab_med)

    if len(cand_indices) < 5:
        return []

    pts_arr = np.asarray(cand_pts, dtype=np.float64)
    rad_arr = np.asarray(cand_radii, dtype=np.float64)
    lab_arr = np.asarray(cand_labs, dtype=np.float64)

    # Non-transitive medoid-anchored clustering by (OKLab color, bead radius)
    # Prevents single-linkage hue chaining across unrelated regions!
    n_c = len(cand_indices)
    # Compute local neighborhood density in (color, size) space so densest true bead family seeds first
    densities = np.zeros(n_c, dtype=np.int32)
    for i in range(n_c):
        r_ratio = np.maximum(rad_arr, rad_arr[i]) / np.maximum(np.minimum(rad_arr, rad_arr[i]), 1e-4)
        de_i = np.linalg.norm(lab_arr - lab_arr[i], axis=1) * 100.0
        densities[i] = int(np.count_nonzero((r_ratio <= 1.65) & (de_i <= 15.0)))
    seed_order = np.argsort(-densities)
    visited_col = np.zeros(n_c, dtype=bool)
    color_groups: list[list[int]] = []
    for seed in seed_order:
        if visited_col[seed] or densities[seed] < 5:
            continue
        r_ratio = np.maximum(rad_arr, rad_arr[seed]) / np.maximum(np.minimum(rad_arr, rad_arr[seed]), 1e-4)
        de_s = np.linalg.norm(lab_arr - lab_arr[seed], axis=1) * 100.0
        members = np.where((~visited_col) & (r_ratio <= 1.65) & (de_s <= 15.0))[0].tolist()
        if len(members) >= 5:
            # Re-center on group median and filter tightly once (rejecting small coil-cut slivers!)
            med_lab = np.median(lab_arr[members], axis=0)
            med_r = float(np.median(rad_arr[members]))
            rr2 = np.maximum(rad_arr, med_r) / np.maximum(np.minimum(rad_arr, med_r), 1e-4)
            de2 = np.linalg.norm(lab_arr - med_lab, axis=1) * 100.0
            tight = np.where((~visited_col) & (rr2 <= 1.48) & (de2 <= 13.5))[0].tolist()
            if len(tight) >= 5:
                for m_i in tight:
                    visited_col[m_i] = True
                color_groups.append(tight)

    ensembles: list[HeadGroupEnsemble] = []
    used_global: set[int] = set()

    for grp in color_groups:
        sub_pts = pts_arr[grp]
        sub_rad = rad_arr[grp]
        sub_lab = lab_arr[grp]
        r_med = float(np.median(sub_rad))

        # 1) Try circular ring detection for lipid particles and liposomes.
        circ_fit, ring_local = _ransac_circle_indices(sub_pts, r_med, min_inliers=6)
        if circ_fit is not None and len(ring_local) >= 6:
            cx_r, cy_r, R_r = circ_fit
            # Deduplicate overlapping sub-fragments sitting on the exact same bead (keep larger head!)
            dedup_local: list[int] = []
            for li in ring_local:
                g_idx = cand_indices[grp[li]]
                if not dedup_local:
                    dedup_local.append(li)
                    continue
                prev_li = dedup_local[-1]
                prev_g = cand_indices[grp[prev_li]]
                dist_prev = float(np.linalg.norm(sub_pts[li] - sub_pts[prev_li]))
                if dist_prev < 0.85 * min(sub_rad[li], sub_rad[prev_li]):
                    # Overlapping shard on same head: keep the larger area region
                    if regions[g_idx].area > regions[prev_g].area:
                        dedup_local[-1] = li
                else:
                    dedup_local.append(li)
            # Also check wrap-around between last and first
            if len(dedup_local) >= 2:
                d_wrap = float(np.linalg.norm(sub_pts[dedup_local[-1]] - sub_pts[dedup_local[0]]))
                if d_wrap < 0.85 * min(sub_rad[dedup_local[-1]], sub_rad[dedup_local[0]]):
                    if regions[cand_indices[grp[dedup_local[-1]]]].area > regions[cand_indices[grp[dedup_local[0]]]].area:
                        dedup_local[0] = dedup_local.pop()
                    else:
                        dedup_local.pop()
            ring_local = dedup_local
            global_ordered = [cand_indices[grp[i]] for i in ring_local]
            # Check angular span >= 120 deg for true ring, else classify as curved chain
            angs = np.sort(np.arctan2(sub_pts[ring_local, 1] - cy_r, sub_pts[ring_local, 0] - cx_r))
            max_gap = float(np.max(np.diff(np.concatenate([angs, [angs[0] + 2.0 * math.pi]]))))
            topo = "ring" if (2.0 * math.pi - max_gap) >= math.radians(150.0) else "chain"
            ens = HeadGroupEnsemble(
                topology=topo,
                member_indices=list(global_ordered),
                ring_center=(cx_r, cy_r),
                ring_radius=R_r,
                ordered_indices=list(global_ordered),
            )
            ensembles.append(ens)
            used_global.update(global_ordered)
            # Check remaining unassigned in this color group for secondary chains
            rem = [i for i in range(len(grp)) if i not in set(ring_local)]
            if len(rem) >= 5:
                sub_chains = _extract_1d_bead_chains(sub_pts[rem], sub_rad[rem], sub_lab[rem], min_len=5)
                for ch in sub_chains:
                    g_ch = [cand_indices[grp[rem[i]]] for i in ch]
                    if not any(g in used_global for g in g_ch):
                        ensembles.append(HeadGroupEnsemble(topology="chain", member_indices=g_ch, ordered_indices=g_ch))
                        used_global.update(g_ch)
            continue

        # 2) Otherwise extract open curved chains of membrane heads.
        chains = _extract_1d_bead_chains(sub_pts, sub_rad, sub_lab, min_len=5)
        for ch in chains:
            g_ch = [cand_indices[grp[i]] for i in ch]
            if not any(g in used_global for g in g_ch):
                ensembles.append(HeadGroupEnsemble(topology="chain", member_indices=g_ch, ordered_indices=g_ch))
                used_global.update(g_ch)

    # For each detected ensemble: find tiny overlapping highlight shards to absorb + annular hydrophobic tails!
    for ens in ensembles:
        head_set = set(ens.member_indices)
        for h_idx in ens.member_indices:
            hr = regions[h_idx]
            hx0, hy0, hx1, hy1 = hr.bbox
            h_rgb = orig_rgb[hy0:hy1, hx0:hx1][hr.mask].astype(np.float64)
            h_luma = float(np.median(rgb_luma(h_rgb)))
            absorbed: list[int] = []
            for f_idx, fr in enumerate(regions):
                if f_idx in head_set or f_idx in used_global or fr.mask is None or fr.is_stroke_or_text:
                    continue
                if fr.area >= 0.45 * hr.area or fr.area < 4:
                    continue
                fx0, fy0, fx1, fy1 = fr.bbox
                # Quick bbox containment check (with 2 px tolerance)
                if fx0 < hx0 - 2 or fy0 < hy0 - 2 or fx1 > hx1 + 2 or fy1 > hy1 + 2:
                    continue
                # Compute exact mask overlap
                ix0, iy0 = max(hx0, fx0), max(hy0, fy0)
                ix1, iy1 = min(hx1, fx1), min(hy1, fy1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                hm_sub = hr.mask[iy0 - hy0 : iy1 - hy0, ix0 - hx0 : ix1 - hx0]
                fm_sub = fr.mask[iy0 - fy0 : iy1 - fy0, ix0 - fx0 : ix1 - fx0]
                overlap = float(np.count_nonzero(hm_sub & fm_sub)) / max(fr.area, 1)
                if overlap >= 0.58:
                    f_rgb = orig_rgb[fy0:fy1, fx0:fx1][fr.mask].astype(np.float64)
                    f_luma = float(np.median(rgb_luma(f_rgb)))
                    # Absorb bright specular fragments or hue-similar shadow slivers inside the head (never black ink!)
                    f_lab = np.median(rgb_to_oklab(f_rgb), axis=0)
                    h_lab = np.median(rgb_to_oklab(h_rgb), axis=0)
                    de_fh = float(np.linalg.norm(f_lab - h_lab) * 100.0)
                    if f_luma >= 45.0 and (f_luma >= h_luma - 5.0 or de_fh <= 26.0):
                        absorbed.append(f_idx)
                        used_global.add(f_idx)
            if absorbed:
                ens.absorbed_by_head[h_idx] = absorbed

        # Detect hydrophobic tail stalks inside the annular zone of a circular ring
        if ens.topology == "ring" and ens.ring_center is not None and ens.ring_radius is not None:
            cx_r, cy_r = ens.ring_center
            R_r = ens.ring_radius
            for t_idx, tr in enumerate(regions):
                if t_idx in used_global or tr.mask is None or tr.is_stroke_or_text or tr.is_background_touching:
                    continue
                if not (40 <= tr.area <= 1500):
                    continue
                tx0, ty0, tx1, ty1 = tr.bbox
                tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
                dist_c = math.hypot(tcx - cx_r, tcy - cy_r)
                if not (0.62 * R_r <= dist_c <= 0.96 * R_r):
                    continue
                circ_t = 4.0 * math.pi * tr.area / max(tr.perimeter * tr.perimeter, 1e-6)
                if circ_t < 0.42:
                    t_rgb = orig_rgb[ty0:ty1, tx0:tx1][tr.mask].astype(np.float64)
                    if float(np.median(rgb_luma(t_rgb))) < 238.0:
                        ens.tail_indices.append(t_idx)

    return ensembles


def _reconstruct_head_ensemble(
    ens: HeadGroupEnsemble,
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Harmonize 3D radial illumination & canonical glossy shading across a lipid head ring/chain."""
    head_indices = ens.ordered_indices or ens.member_indices
    if len(head_indices) < 4:
        return []

    # Step 1: Measure each head's ellipse & raw highlight offset vector u_k
    ellipses: list[tuple[float, float, float, float, float]] = []
    u_world_list: list[np.ndarray] = []
    u_local_list: list[np.ndarray] = []
    weights_list: list[float] = []
    head_labs: list[np.ndarray] = []

    pts_order = np.array(
        [[0.5 * (regions[i].bbox[0] + regions[i].bbox[2]), 0.5 * (regions[i].bbox[1] + regions[i].bbox[3])] for i in head_indices],
        dtype=np.float64,
    )

    # Local membrane outward unit normal e_r for each head (ring radial OR chain curve normal)
    normals_h = np.zeros((len(head_indices), 2), dtype=np.float64)
    if ens.ring_center is not None:
        rc = np.array(ens.ring_center, dtype=np.float64)
        rv = pts_order - rc[None, :]
        normals_h = rv / np.maximum(np.hypot(rv[:, 0], rv[:, 1])[:, None], 1e-6)
    else:
        dv = np.gradient(pts_order, axis=0)
        dn = np.maximum(np.hypot(dv[:, 0], dv[:, 1])[:, None], 1e-6)
        tv = dv / dn
        normals_h = np.stack([-tv[:, 1], tv[:, 0]], axis=-1)

    for k, h_idx in enumerate(head_indices):
        r = regions[h_idx]
        cx, cy, rx, ry, ang = _fit_region_ellipse(r)
        ellipses.append((cx, cy, rx, ry, ang))
        u_w, contrast = _estimate_head_highlight_offset(r, orig_rgb, cx, cy, rx, ry)
        u_world_list.append(u_w)
        # Express u_w in membrane local frame (normal, tangent)
        n_k = normals_h[k]
        t_k = np.array([-n_k[1], n_k[0]], dtype=np.float64)
        u_loc = np.array([float(np.dot(u_w, n_k)), float(np.dot(u_w, t_k))], dtype=np.float64)
        u_local_list.append(u_loc)
        weights_list.append(max(0.2, contrast))

        x0, y0, x1, y1 = r.bbox
        m = r.pure_mask if (r.pure_mask is not None and np.count_nonzero(r.pure_mask) >= 10) else r.mask
        lab_m = rgb_to_oklab(orig_rgb[y0:y1, x0:x1][m].astype(np.float64))
        head_labs.append(np.median(lab_m, axis=0))

    U_w = np.asarray(u_world_list, dtype=np.float64)
    U_l = np.asarray(u_local_list, dtype=np.float64)
    # Robust coordinate-wise median (immune to heads crossed by linkers/arrows!)
    med_w = np.median(U_w, axis=0)
    med_l = np.median(U_l, axis=0)
    disp_w = float(np.median(np.linalg.norm(U_w - med_w[None, :], axis=1)))
    disp_l = float(np.median(np.linalg.norm(U_l - med_l[None, :], axis=1)))

    # Choose lighting model with lower dispersion across the ensemble (world key light vs radial/normal light)
    use_normal_frame = (disp_l < disp_w * 0.88) and (float(np.linalg.norm(med_l)) > 0.08)
    light_mode = "normal_aligned" if use_normal_frame else "global_key_light"

    # Compute harmonized light offset for every head k
    harm_offsets: list[tuple[float, float]] = []
    for k in range(len(head_indices)):
        if use_normal_frame:
            n_k = normals_h[k]
            t_k = np.array([-n_k[1], n_k[0]], dtype=np.float64)
            v = med_l[0] * n_k + med_l[1] * t_k
            harm_offsets.append((float(v[0]), float(v[1])))
        else:
            harm_offsets.append((float(med_w[0]), float(med_w[1])))

    # Step 2: Jointly select optimal 3D radial dome optics (c_shift, r_mult) & canonical glossy profile!
    ens_med_lab = np.median(np.asarray(head_labs, dtype=np.float64), axis=0)
    canon_offs = np.array([0.0, 0.22, 0.48, 0.76, 1.0], dtype=np.float64)
    # Pre-cache per-head pixel coordinates & color-normalized RGB once
    head_px_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k, h_idx in enumerate(head_indices):
        r = regions[h_idx]
        x0, y0, x1, y1 = r.bbox
        m = r.mask
        ys_m, xs_m = np.nonzero(m)
        px = xs_m.astype(np.float64) + x0 + 0.5
        py = ys_m.astype(np.float64) + y0 + 0.5
        rgb_k = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
        lab_k = rgb_to_oklab(rgb_k) - (head_labs[k] - ens_med_lab)[None, :]
        rgb_norm = oklab_to_rgb(lab_k)
        is_pure = r.pure_mask[m] if (r.pure_mask is not None and np.any(r.pure_mask[m])) else np.ones(px.size, dtype=bool)
        head_dist = float(np.linalg.norm(head_labs[k] - ens_med_lab) * 100.0)
        hw_k = 1.0 if head_dist <= 6.0 else 0.35
        w_k = np.where(is_pure, hw_k, 0.45 * hw_k)
        head_px_cache.append((px, py, rgb_norm, w_k, is_pure))

    # Optimize (c_shift, r_mult, light_scale, allow_ellipse) across entire ensemble!
    best_ens_err = float("inf")
    best_cs, best_rm, best_ls, best_ae = 1.0, 1.65, 1.0, False
    best_canonical_stops: tuple[GradientStop, ...] = ()
    dome_candidates = [
        (0.0, 1.08, 1.0, True),
        (0.55, 1.40, 1.0, True),
        (1.0, 1.55, 1.0, False),
        (1.0, 1.75, 1.25, False),
        (1.0, 2.30, 1.95, False),
        (1.0, 3.10, 2.85, False),
        (1.0, 3.80, 3.60, False),
        (1.0, 1.55, 1.0, True),
    ]
    for cs_try, rm_try, ls_try, ae_try in dome_candidates:
        pooled_t: list[np.ndarray] = []
        pooled_rgb: list[np.ndarray] = []
        pooled_w: list[np.ndarray] = []
        pooled_pure: list[np.ndarray] = []
        for k in range(len(head_indices)):
            cx, cy, rx, ry, ang_deg = ellipses[k]
            ux, uy = harm_offsets[k][0] * ls_try, harm_offsets[k][1] * ls_try
            gcx, gcy, r_grad, fx, fy, _, use_el, asp = _head_gradient_geometry(
                cx, cy, rx, ry, ang_deg, (ux, uy), c_shift=cs_try, r_mult=rm_try, allow_ellipse=ae_try
            )
            px, py, rgb_norm, w_k, is_pure = head_px_cache[k]
            t_v = _eval_head_t_param(px, py, cx, cy, ang_deg, gcx, gcy, r_grad, fx, fy, use_el, asp)
            pooled_t.append(t_v)
            pooled_rgb.append(rgb_norm)
            pooled_w.append(w_k)
            pooled_pure.append(is_pure)
        all_t = np.concatenate(pooled_t)
        all_rgb = np.vstack(pooled_rgb)
        all_w = np.concatenate(pooled_w)
        all_pure = np.concatenate(pooled_pure)
        stops_try = fit_stops_lsq(
            all_t, all_rgb, offsets=canon_offs, weights=all_w, ridge=4e-3, smooth_reg=8e-3, suppress_dips=True
        )
        so = np.array([s.offset for s in stops_try], dtype=np.float64)
        sc = np.array([s.color for s in stops_try], dtype=np.float64)
        pred_all = np.column_stack([np.interp(all_t, so, sc[:, ch]) for ch in range(3)])
        err_try = float(np.mean(np.abs(pred_all[all_pure] - all_rgb[all_pure])))
        if err_try < best_ens_err:
            best_ens_err = err_try
            best_cs, best_rm, best_ls, best_ae = cs_try, rm_try, ls_try, ae_try
            best_canonical_stops = stops_try

    canonical_stops = best_canonical_stops

    # Step 3: Reconstruct every head with harmonized illumination + empirical-Bayes shrinkage!
    out: list[MaterialCandidate] = []
    for k, h_idx in enumerate(head_indices):
        r = regions[h_idx]
        # Clamp per-head tone shift to ±5.5 ΔE so noisy corrupted heads harmonize while keeping macro shadow variation
        raw_shift = head_labs[k] - ens_med_lab
        shift_de = float(np.linalg.norm(raw_shift) * 100.0)
        if shift_de > 5.5:
            raw_shift = raw_shift * (5.5 / shift_de)
        # Empirical-Bayes shrinkage: keeps clean ensemble radial profile while honoring real local tone
        blend_c = float(np.clip(0.72 - 0.18 * min(1.0, r.area / 350.0), 0.48, 0.72))
        rep_ids = [regions[fi].region_id for fi in ens.absorbed_by_head.get(h_idx, [])]
        scaled_off = (harm_offsets[k][0] * best_ls, harm_offsets[k][1] * best_ls)
        cand = _build_glossy_head_candidate(
            r,
            orig_rgb,
            scaled_off,
            canonical_stops=canonical_stops,
            canonical_lab_shift=raw_shift,
            blend_canonical=blend_c,
            replaces_ids=rep_ids,
            c_shift=best_cs,
            r_mult=best_rm,
            allow_ellipse=best_ae,
            extra_meta={
                "ensemble_topology": ens.topology,
                "ensemble_size": len(head_indices),
                "light_mode": light_mode,
                "absorbed_shards": len(rep_ids),
            },
        )
        cand.confidence = 0.91
        out.append(cand)

    # Step 4: Smooth radial-aligned shading on hydrophobic tail stalks inside ring annular zone
    if ens.topology == "ring" and ens.ring_center is not None and ens.tail_indices:
        cx_r, cy_r = ens.ring_center
        for t_idx in ens.tail_indices:
            tr = regions[t_idx]
            x0, y0, x1, y1 = tr.bbox
            m = tr.mask
            ys_m, xs_m = np.nonzero(m)
            px = xs_m.astype(np.float64) + x0 + 0.5
            py = ys_m.astype(np.float64) + y0 + 0.5
            dists = np.hypot(px - cx_r, py - cy_r)
            d_lo, d_hi = float(np.percentile(dists, 2)), float(np.percentile(dists, 98))
            if d_hi - d_lo < 4.0:
                continue
            tcx, tcy = float(px.mean()), float(py.mean())
            rv = np.array([tcx - cx_r, tcy - cy_r], dtype=np.float64)
            rv /= max(float(np.linalg.norm(rv)), 1e-6)
            t_v = np.clip((dists - d_lo) / (d_hi - d_lo), 0.0, 1.0)
            rgb_t = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
            if float(np.mean(np.linalg.norm(rgb_to_oklab(rgb_t) - rgb_to_oklab(rgb_t).mean(axis=0), axis=1)) * 100.0) < 2.2:
                continue
            t_stops = fit_stops_lsq(t_v, rgb_t, offsets=[0.0, 0.5, 1.0], ridge=2e-2, smooth_reg=4e-2, suppress_dips=True)
            lg = LinearGradientSpec(
                id=f"T04_TL_{tr.region_id}",
                x1=float(cx_r + d_lo * rv[0]),
                y1=float(cy_r + d_lo * rv[1]),
                x2=float(cx_r + d_hi * rv[0]),
                y2=float(cy_r + d_hi * rv[1]),
                stops=simplify_stops(t_stops, max_de_err=0.8, min_stops=2),
            )
            tcand = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
                min_version=EngineVersion.M3,
                region_id=tr.region_id,
                clip_path_d=tr.path_d,
                fill_rule=tr.fill_rule,
                base_fill=lg,
                confidence=0.78,
                complexity_cost=1.0,
                diagnostics={"route": "route_b_hydrophobic_tail"},
            )
            ren = render_candidate_fast(tcand, tr.bbox, m)
            patch_t = orig_rgb[y0:y1, x0:x1].astype(np.float64)
            tcand.predicted_mae = float(np.mean(np.abs(ren[m] - patch_t[m])))
            tcand.predicted_oklab_de = float(np.mean(oklab_delta_e(ren[m], patch_t[m])))
            out.append(tcand)

    return out


def _harmonize_fragmented_membranes(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion,
    context: SceneContext | None,
    claimed_ids: set[str],
) -> list[MaterialCandidate]:
    """Group collinear/co-circular fragmented bilayer & basal membrane ribbon segments.

    Fits a unified transverse profile and circular or linear arc across segments
    of basal membranes or curved bilayers while emitting
    z-order-safe per-segment candidates that share seamless shading across crossings!
    """
    ribbon_items: list[tuple[int, MaterialRegion, RibbonGeometry, dict[str, Any], np.ndarray]] = []
    for idx, r in enumerate(regions):
        if r.region_id in claimed_ids or r.is_stroke_or_text or r.is_background_touching:
            continue
        if r.area < 120 or r.mask is None:
            continue
        sc = score_region(r, orig_rgb, context)
        if sc < 0.38:
            continue
        geom = extract_ribbon_geometry(r)
        if geom is None or geom.is_closed or geom.elongation < 2.2:
            continue
        x0, y0, x1, y1 = r.bbox
        info = _analyze_transverse_field(geom, orig_rgb[y0:y1, x0:x1], r.mask, r.pure_mask)
        if not info.get("valid"):
            continue
        lab_med = np.median(rgb_to_oklab(info["rgb_vals"]), axis=0)
        ribbon_items.append((idx, r, geom, info, lab_med))

    if len(ribbon_items) < 2:
        return []

    # Group ribbon segments that have matching color, matching thickness, and TANGENT-ALIGNED endpoints
    m_cnt = len(ribbon_items)
    adj: list[list[int]] = [[] for _ in range(m_cnt)]
    for i in range(m_cnt):
        _, ri, gi, _, lab_i = ribbon_items[i]
        # Outward-pointing unit tangent at each endpoint of i
        ends_i = [(gi.centerline[0], -gi.tangents[0]), (gi.centerline[-1], gi.tangents[-1])]
        for j in range(i + 1, m_cnt):
            _, rj, gj, _, lab_j = ribbon_items[j]
            if max(gi.mean_hw, gj.mean_hw) / max(min(gi.mean_hw, gj.mean_hw), 1e-4) > 1.75:
                continue
            if float(np.linalg.norm(lab_i - lab_j) * 100.0) > 13.5:
                continue
            ends_j = [(gj.centerline[0], -gj.tangents[0]), (gj.centerline[-1], gj.tangents[-1])]
            max_allowed_gap = max(24.0, 3.5 * max(gi.mean_hw, gj.mean_hw))
            aligned = False
            for pi, ti in ends_i:
                for pj, tj in ends_j:
                    v = pj - pi
                    gap = float(np.linalg.norm(v))
                    if gap > max_allowed_gap:
                        continue
                    # Endpoints should point roughly opposite (continuation) and along connector vector!
                    if float(np.dot(ti, tj)) < -0.55:
                        if gap < 3.0:
                            aligned = True
                            break
                        vu = v / gap
                        if float(np.dot(ti, vu)) > 0.55 and float(np.dot(-tj, vu)) > 0.55:
                            aligned = True
                            break
                if aligned:
                    break
            if aligned:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * m_cnt
    out: list[MaterialCandidate] = []
    for i in range(m_cnt):
        if visited[i] or not adj[i]:
            continue
        comp: list[int] = []
        q = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if len(comp) < 2:
            continue

        # Fit shared global circle across all centerlines in this fragmented membrane!
        all_c = np.vstack([ribbon_items[u][2].centerline for u in comp])
        hw_med = float(np.median([ribbon_items[u][2].mean_hw for u in comp]))
        cx, cy, R, cerr = _fit_circle_taubin(all_c)
        use_shared_circle = (R <= 3000.0 and R >= 1.3 * hw_med and cerr <= max(3.5, 0.45 * hw_med))

        if use_shared_circle:
            # Pool radial samples from all segments to learn ONE shared continuous concentric radial gradient!
            all_dists: list[np.ndarray] = []
            all_rgbs: list[np.ndarray] = []
            all_ws: list[np.ndarray] = []
            for u in comp:
                _, r, _, _, _ = ribbon_items[u]
                x0, y0, x1, y1 = r.bbox
                ys_m, xs_m = np.nonzero(r.mask)
                d = np.hypot(xs_m.astype(np.float64) + x0 + 0.5 - cx, ys_m.astype(np.float64) + y0 + 0.5 - cy)
                all_dists.append(d)
                all_rgbs.append(orig_rgb[y0:y1, x0:x1][r.mask].astype(np.float64))
                p = r.pure_mask[r.mask] if (r.pure_mask is not None and np.any(r.pure_mask[r.mask])) else np.ones(d.size, dtype=bool)
                all_ws.append(np.where(p, 1.0, 0.45))
            d_cat = np.concatenate(all_dists)
            rgb_cat = np.vstack(all_rgbs)
            w_cat = np.concatenate(all_ws)
            r_lo = max(0.5, float(np.percentile(d_cat, 1.0)))
            r_hi = max(r_lo + 1.5, float(np.percentile(d_cat, 99.0)))
            t_cat = np.clip((d_cat - r_lo) / (r_hi - r_lo), 0.0, 1.0)
            knots = adaptive_knot_offsets(t_cat, rgb_cat, n_stops=7)
            st_loc = simplify_stops(
                fit_stops_lsq(t_cat, rgb_cat, offsets=knots, weights=w_cat, ridge=1e-2, smooth_reg=1.5e-2, suppress_dips=False),
                max_de_err=0.65,
                min_stops=3,
            )
            rad_stops = [GradientStop(round(float(np.clip((r_lo + s.offset * (r_hi - r_lo)) / r_hi, 0.0, 1.0)), 4), s.color, 1.0) for s in st_loc]
            if rad_stops[0].offset > 0.0005:
                rad_stops.insert(0, GradientStop(0.0, rad_stops[0].color, 1.0))
            if rad_stops[-1].offset < 0.9995:
                rad_stops.append(GradientStop(1.0, rad_stops[-1].color, 1.0))

            group_id = "_".join(ribbon_items[u][1].region_id for u in comp[:3])
            shared_rg = RadialGradientSpec(
                id=f"T04_GRP_{group_id}", cx=cx, cy=cy, r=r_hi, fx=cx, fy=cy, stops=tuple(rad_stops)
            )
            for u in comp:
                _, r, g, info, _ = ribbon_items[u]
                x0, y0, x1, y1 = r.bbox
                patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
                c_shared = MaterialCandidate(
                    track_id=TRACK_ID,
                    material_class=MaterialClass.LIPID_BILAYER_MEMBRANE,
                    min_version=EngineVersion.M3,
                    region_id=r.region_id,
                    clip_path_d=r.path_d,
                    fill_rule=r.fill_rule,
                    base_fill=shared_rg,
                    confidence=0.88,
                    complexity_cost=1.1,
                    diagnostics={"route": "scene_unified_radial_bilayer", "group_size": len(comp), "shared_R": round(R, 1)},
                )
                ren = render_candidate_fast(c_shared, r.bbox, r.mask)
                c_shared.predicted_mae = float(np.mean(np.abs(ren[r.mask] - patch[r.mask])))
                c_shared.predicted_oklab_de = float(np.mean(oklab_delta_e(ren[r.mask], patch[r.mask])))
                out.append(c_shared)
        else:
            # Harmonize the two reconstruction routes for straight or gently curved sheets.
            for u in comp:
                _, r, g, info, _ = ribbon_items[u]
                c = reconstruct(r, orig_rgb, version=version, context=context)
                if c is not None:
                    c.diagnostics["scene_group_size"] = len(comp)
                    c.confidence = max(c.confidence, 0.84)
                    out.append(c)

    return out


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Cross-region lipid membrane & bilayer reconstruction (rings/chains of heads + curved sheets)."""
    if not regions:
        return []
    out: list[MaterialCandidate] = []
    claimed_ids: set[str] = set()

    # 1) Periodic hydrophilic lipid head-group rings & chains (Route B Ensemble Harmonization)
    if VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M2]:
        ensembles = _detect_head_ensembles(regions, orig_rgb)
        for ens in ensembles:
            cands = _reconstruct_head_ensemble(ens, regions, orig_rgb, context=context)
            for c in cands:
                out.append(c)
                claimed_ids.add(c.region_id)
                claimed_ids.update(c.replaces_region_ids)

    # 2) Fragmented curved bilayer ribbons & basal membranes (shared arc / Route A & C)
    if VERSION_ORDER[version] >= VERSION_ORDER[EngineVersion.M2]:
        frag_cands = _harmonize_fragmented_membranes(regions, orig_rgb, version, context, claimed_ids)
        for c in frag_cands:
            if c.region_id not in claimed_ids:
                out.append(c)
                claimed_ids.add(c.region_id)

    return out
