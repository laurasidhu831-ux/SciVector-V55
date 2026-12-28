"""Direction 2: Curved Vessels & Tubular Gradients (弯曲血管与管状渐变).

Implements three physics- and geometry-driven pure SVG 1.1 reconstruction routes:
  - Route A (`reconstruct_route_a`): Medial-axis spine extraction + multi-pass
    smooth variable-width / `<path stroke>` cylindrical core ribbons + unbroken
    cubic-Bezier specular highlight ribbon inside `<clipPath>`.
  - Route B (`reconstruct_route_b`): Curvilinear quad-strip decomposition along
    the smoothed cubic spine with local orthogonal transverse `<linearGradient>`
    (for 3D curved tubes/vessels/cylinders) OR $C^0$-continuous tangent-aligned
    longitudinal `<linearGradient>` strips (for curved fade-in arrows), plus
    seam-free hemispherical end-cap `<radialGradient>` shading.
  - Route C (`reconstruct_route_c`): Hybrid 4-layer Tube-plus-Organelle-Ribbons
    (cristae- & specular-excluded smooth curved base volume + seam-free end-cap
    radial shading + soft `stop-opacity` transverse/oblique interior shadow bands
    such as mitochondrial cristae + unbroken dual-pass glossy specular highlight
    ribbon on top).

Also provides `reconstruct_scene_objects` to detect & unify highlight-split
vessel halves and multi-patch curved organelles (e.g. fragmented mitochondria)
into single continuous curved tubes.

100% pure SVG 1.1 (Adobe Illustrator compliant): ZERO `<image>`, ZERO `<filter>`
/ `<feGaussianBlur>`, ZERO `<meshgradient>`, ZERO per-image/coord/RGB hacks.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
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
    RadialGradientSpec,
    RGB,
    SceneContext,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
)

TRACK_ID = "t02_vessels"


# ---------------------------------------------------------------------------
# Pure-SVG Path & Contour Vectorization Utilities
# ---------------------------------------------------------------------------


def _fmt_pt(v: float) -> str:
    if not math.isfinite(v):
        return "0"
    if abs(v) < 1e-3:
        return "0"
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def polyline_to_cubic_svg_path(
    pts: np.ndarray,
    closed: bool = False,
    tension: float = 0.5,
    corner_deg: float = 68.0,
) -> str:
    """Convert an ordered (N, 2) polyline to a smooth C1 cubic Bezier SVG path.

    Preserves crisp corners (e.g., arrow tips/barbs) whenever turning angle
    exceeds `corner_deg`, while emitting silky smooth cubic curves elsewhere.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return ""
    keep = [0]
    for i in range(1, len(arr)):
        if math.hypot(arr[i, 0] - arr[keep[-1], 0], arr[i, 1] - arr[keep[-1], 1]) > 1e-3:
            keep.append(i)
    arr = arr[keep]
    if closed and len(arr) > 2:
        if math.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) < 1e-3:
            arr = arr[:-1]
    n = len(arr)
    if n < 2:
        return ""
    if n == 2:
        d = f"M {_fmt_pt(arr[0, 0])} {_fmt_pt(arr[0, 1])} L {_fmt_pt(arr[1, 0])} {_fmt_pt(arr[1, 1])}"
        return d + (" Z" if closed else "")

    cos_corner = math.cos(math.radians(corner_deg))
    is_corner = np.zeros(n, dtype=bool)
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            continue
        p_prev = arr[(i - 1) % n]
        p_cur = arr[i]
        p_next = arr[(i + 1) % n]
        v1 = p_cur - p_prev
        v2 = p_next - p_cur
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 > 1e-6 and l2 > 1e-6:
            c = float(np.dot(v1, v2) / (l1 * l2))
            if c < cos_corner:
                is_corner[i] = True

    parts = [f"M {_fmt_pt(arr[0, 0])} {_fmt_pt(arr[0, 1])}"]
    n_segs = n if closed else (n - 1)
    scale = float(tension) / 3.0

    for i in range(n_segs):
        i0 = (i - 1) % n if closed else max(0, i - 1)
        i1 = i
        i2 = (i + 1) % n
        i3 = (i + 2) % n if closed else min(n - 1, i + 2)
        p0, p1, p2, p3 = arr[i0], arr[i1], arr[i2], arr[i3]
        seg_len = float(np.linalg.norm(p2 - p1))
        if seg_len < 1e-4:
            continue

        if is_corner[i1]:
            c1 = p1 + (p2 - p1) / 3.0
        else:
            t1 = (p2 - p0) * scale
            t1_len = float(np.linalg.norm(t1))
            if t1_len > 0.45 * seg_len:
                t1 = t1 * (0.45 * seg_len / t1_len)
            c1 = p1 + t1

        if is_corner[i2]:
            c2 = p2 - (p2 - p1) / 3.0
        else:
            t2 = (p3 - p1) * scale
            t2_len = float(np.linalg.norm(t2))
            if t2_len > 0.45 * seg_len:
                t2 = t2 * (0.45 * seg_len / t2_len)
            c2 = p2 - t2

        parts.append(
            f"C {_fmt_pt(c1[0])} {_fmt_pt(c1[1])} "
            f"{_fmt_pt(c2[0])} {_fmt_pt(c2[1])} "
            f"{_fmt_pt(p2[0])} {_fmt_pt(p2[1])}"
        )

    if closed:
        parts.append("Z")
    return " ".join(parts)


def mask_to_smooth_svg_path(
    mask: np.ndarray,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    simplify_eps: float = 1.0,
) -> str:
    """Vectorize a binary mask into a clean smooth closed cubic-Bezier SVG path."""
    m_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ""
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    subpaths: list[str] = []
    contours = sorted(contours, key=lambda c: abs(cv2.contourArea(c)), reverse=True)
    for cnt in contours:
        if len(cnt) < 3 or abs(cv2.contourArea(cnt)) < 4.0:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64) + 0.5
        if len(pts) >= 9:
            pad = np.vstack([pts[-3:], pts, pts[:3]])
            sm = np.empty_like(pts)
            for k in range(2):
                sm[:, k] = gaussian_filter1d(pad[:, k], sigma=1.1)[3:-3]
            v1 = pts - np.roll(pts, 3, axis=0)
            v2 = np.roll(pts, -3, axis=0) - pts
            l1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-6)
            l2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-6)
            cos_a = np.sum(v1 * v2, axis=1) / (l1 * l2)
            sharp = cos_a < 0.35
            pts = np.where(sharp[:, None], pts, sm)

        approx = cv2.approxPolyDP(pts.astype(np.float32), epsilon=float(simplify_eps), closed=True)
        ap = approx.reshape(-1, 2).astype(np.float64)
        ap[:, 0] += ox
        ap[:, 1] += oy
        d = polyline_to_cubic_svg_path(ap, closed=True, tension=0.45, corner_deg=60.0)
        if d:
            subpaths.append(d)
    return " ".join(subpaths)


# ---------------------------------------------------------------------------
# Medial-Axis Skeletonization & Curvilinear Tube Coordinate Engine
# ---------------------------------------------------------------------------


def _zhang_suen_thinning(mask_bool: np.ndarray, max_iters: int = 80) -> np.ndarray:
    """Fast vectorized Zhang-Suen morphological thinning in pure NumPy."""
    img = mask_bool.astype(np.uint8)
    pad = np.pad(img, 1, mode="constant", constant_values=0)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = pad[:-2, 1:-1]
            p3 = pad[:-2, 2:]
            p4 = pad[1:-1, 2:]
            p5 = pad[2:, 2:]
            p6 = pad[2:, 1:-1]
            p7 = pad[2:, :-2]
            p8 = pad[1:-1, :-2]
            p9 = pad[:-2, :-2]
            center = pad[1:-1, 1:-1]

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
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                pad[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return pad[1:-1, 1:-1] > 0


def _longest_skeleton_path(skel: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Extract spur-pruned dominant main spine polyline (local x, y) from a 1px skeleton.

    Builds a distance-weighted maximum spanning tree, prunes short corner/barb spurs
    relative to local junction thickness, and finds the longest geodesic main trunk.
    """
    ys, xs = np.nonzero(skel)
    n = len(xs)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if n <= 2:
        return np.stack([xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5], axis=-1)

    coord_to_idx: dict[tuple[int, int], int] = {(int(xs[i]), int(ys[i])): i for i in range(n)}
    raw_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        x, y = int(xs[i]), int(ys[i])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = coord_to_idx.get((x + dx, y + dy))
                if j is not None:
                    step_len = 1.41421356237 if (dx != 0 and dy != 0) else 1.0
                    raw_adj[i].append((j, step_len))

    # Largest connected component
    comp_id = np.full(n, -1, dtype=np.int32)
    best_comp: list[int] = []
    cid = 0
    for start in range(n):
        if comp_id[start] != -1:
            continue
        q = deque([start])
        comp_id[start] = cid
        nodes: list[int] = []
        while q:
            u = q.popleft()
            nodes.append(u)
            for v, _ in raw_adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    q.append(v)
        if len(nodes) > len(best_comp):
            best_comp = nodes
        cid += 1

    if len(best_comp) <= 2:
        return np.array([[xs[i] + 0.5, ys[i] + 0.5] for i in best_comp], dtype=np.float64)

    # Distance-weighted maximum spanning tree (eliminates tiny skeleton loops)
    comp_set = set(best_comp)
    edges: list[tuple[float, int, int, float]] = []
    for u in best_comp:
        du = float(dist[ys[u], xs[u]])
        for v, slen in raw_adj[u]:
            if v > u and v in comp_set:
                dv = float(dist[ys[v], xs[v]])
                score = (du + dv) * (1.15 if slen < 1.2 else 1.0)
                edges.append((score, u, v, slen))
    edges.sort(key=lambda e: e[0], reverse=True)

    parent = {u: u for u in best_comp}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree_adj: dict[int, dict[int, float]] = {u: {} for u in best_comp}
    for _, u, v, slen in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            tree_adj[u][v] = slen
            tree_adj[v][u] = slen

    # Stage 1: Prune tiny 1-5px pixel staircase stubs first so no fake junction hides a real barb!
    active = set(best_comp)
    for _ in range(10):
        leaves = [u for u in active if len(tree_adj[u]) == 1]
        if len(leaves) <= 2:
            break
        tiny_stubs: list[tuple[float, list[int], int]] = []
        for leaf in leaves:
            branch: list[int] = [leaf]
            cur, prev, blen = leaf, -1, 0.0
            while True:
                nbrs = [v for v in tree_adj[cur] if v != prev]
                if len(nbrs) != 1:
                    break
                nxt = nbrs[0]
                blen += tree_adj[cur][nxt]
                if len(tree_adj[nxt]) >= 3:
                    if blen <= 5.5:
                        tiny_stubs.append((blen, branch, nxt))
                    break
                if blen > 5.5:
                    break
                branch.append(nxt)
                prev, cur = cur, nxt
        if not tiny_stubs:
            break
        tiny_stubs.sort(key=lambda x: x[0])
        pruned_stub = False
        for _bl, branch, junc in tiny_stubs:
            if len([u for u in active if len(tree_adj[u]) == 1]) <= 2:
                break
            if len(tree_adj[junc]) < 3:
                continue
            for node in branch:
                if node in active:
                    for nb in list(tree_adj[node].keys()):
                        tree_adj[nb].pop(node, None)
                    tree_adj[node].clear()
                    active.remove(node)
            pruned_stub = True
        if not pruned_stub:
            break

    # Stage 2: Prune lateral corner whiskers & arrowhead barbs while protecting straight-ahead tips!
    for _ in range(6):
        leaves = [u for u in active if len(tree_adj[u]) == 1]
        if len(leaves) <= 2:
            break
        spur_candidates: list[tuple[float, float, float, list[int], int]] = []
        for leaf in leaves:
            branch = [leaf]
            cur, prev, blen = leaf, -1, 0.0
            while True:
                nbrs = [v for v in tree_adj[cur] if v != prev]
                if len(nbrs) != 1:
                    break
                nxt = nbrs[0]
                blen += tree_adj[cur][nxt]
                if len(tree_adj[nxt]) >= 3:
                    j_rad = max(float(dist[ys[nxt], xs[nxt]]), 1.0)
                    b_vec = np.array([xs[leaf] - xs[nxt], ys[leaf] - ys[nxt]], dtype=np.float64)
                    b_norm = float(np.linalg.norm(b_vec))
                    align = 0.0
                    if b_norm > 1e-4:
                        b_unit = b_vec / b_norm
                        # Full-subtree BFS on non-branch neighbors to find true main shaft & local incoming tangent!
                        best_far_d = 0.0
                        best_prev_map: dict[int, int | None] = {}
                        best_far_n = nxt
                        for nb in tree_adj[nxt]:
                            if nb == branch[-1]:
                                continue
                            d_s: dict[int, float] = {nxt: 0.0, nb: tree_adj[nxt][nb]}
                            p_s: dict[int, int | None] = {nxt: None, nb: nxt}
                            q_s = deque([nb])
                            while q_s:
                                u_s = q_s.popleft()
                                if d_s[u_s] > best_far_d:
                                    best_far_d = d_s[u_s]
                                    best_far_n = u_s
                                    best_prev_map = p_s
                                for w_s, wt_s in tree_adj[u_s].items():
                                    if w_s not in d_s:
                                        d_s[w_s] = d_s[u_s] + wt_s
                                        p_s[w_s] = u_s
                                        q_s.append(w_s)
                        if best_far_d > 2.0 and best_far_n != nxt:
                            # Trace path from best_far_n back to nxt and sample anchor ~18 steps back along main shaft!
                            tr_path: list[int] = []
                            c_tr: int | None = best_far_n
                            while c_tr is not None and c_tr != nxt:
                                tr_path.append(c_tr)
                                c_tr = best_prev_map.get(c_tr)
                            tr_path.reverse()  # now starts right next to nxt, walking back into shaft
                            if tr_path:
                                anchor = tr_path[min(len(tr_path) - 1, max(4, int(round(1.2 * j_rad))))]
                                t_vec = np.array([xs[nxt] - xs[anchor], ys[nxt] - ys[anchor]], dtype=np.float64)
                                tn = float(np.linalg.norm(t_vec))
                                if tn > 1e-4:
                                    align = float(np.dot(t_vec / tn, b_unit))
                    # Lowest align (sharpest sideways barb!) pruned FIRST!
                    priority = (blen / j_rad) * (0.35 + 0.65 * max(0.0, align))
                    spur_candidates.append((priority, align, blen, branch, nxt))
                    break
                branch.append(nxt)
                prev, cur = cur, nxt
        spur_candidates.sort(key=lambda x: x[0])
        pruned_any = False
        for _prio, align, blen, branch, junc in spur_candidates:
            if len([u for u in active if len(tree_adj[u]) == 1]) <= 2:
                break
            if len(tree_adj[junc]) < 3:
                continue
            j_rad = max(float(dist[ys[junc], xs[junc]]), 1.0)
            is_lateral_spur = (align <= 0.62) and (blen < max(5.0, 2.75 * j_rad))
            is_short_cap_spur = blen < 0.75 * j_rad
            if is_lateral_spur or is_short_cap_spur:
                for node in branch:
                    if node in active:
                        for nb in list(tree_adj[node].keys()):
                            tree_adj[nb].pop(node, None)
                        tree_adj[node].clear()
                        active.remove(node)
                pruned_any = True
        if not pruned_any:
            break

    if not active:
        return np.zeros((0, 2), dtype=np.float64)

    def farthest(src: int) -> tuple[int, dict[int, int | None]]:
        dmap: dict[int, float] = {src: 0.0}
        prev_map: dict[int, int | None] = {src: None}
        q = deque([src])
        far_u = src
        far_d = 0.0
        while q:
            u = q.popleft()
            du = dmap[u]
            if du > far_d:
                far_d = du
                far_u = u
            for v, w in tree_adj[u].items():
                if v not in dmap:
                    dmap[v] = du + w
                    prev_map[v] = u
                    q.append(v)
        return far_u, prev_map

    seed = max(active, key=lambda u: float(dist[ys[u], xs[u]]))
    end_a, _ = farthest(seed)
    end_b, prev_b = farthest(end_a)

    path_nodes: list[int] = []
    cur_n: int | None = end_b
    while cur_n is not None:
        path_nodes.append(cur_n)
        cur_n = prev_b[cur_n]
    path_nodes.reverse()
    return np.array([[xs[i] + 0.5, ys[i] + 0.5] for i in path_nodes], dtype=np.float64)


def _pca_straight_check(mask_bool: np.ndarray, max_dist: float) -> tuple[bool, np.ndarray]:
    """Test whether `mask_bool` is a straight tube/cylinder/pill-half via PCA cross-section slices.

    Returns (is_straight, straight_spine_pts_local).
    """
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 6:
        return False, np.zeros((0, 2), dtype=np.float64)
    pts = np.stack([xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5], axis=-1)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    perp = np.array([-axis[1], axis[0]], dtype=np.float64)
    if axis[0] < -0.15 or (abs(axis[0]) <= 0.15 and axis[1] < 0):
        axis = -axis
        perp = -perp

    u = centered @ axis
    v = centered @ perp
    u_min, u_max = float(u.min()), float(u.max())
    span = u_max - u_min
    if span < 3.0:
        return True, np.vstack([mean - axis, mean + axis])

    # Slice mask across u and measure cross-sectional median v(u) + single-interval check!
    n_bins = max(10, min(36, int(round(span / 2.5))))
    edges = np.linspace(u_min, u_max, n_bins + 1)
    ctrs_u: list[float] = []
    ctrs_v: list[float] = []
    v_widths: list[float] = []
    disconnected_slices = 0

    for i in range(n_bins):
        sel = (u >= edges[i]) & (u <= edges[i + 1])
        if np.count_nonzero(sel) < 2:
            continue
        vs = np.sort(v[sel])
        # Check if slice has a big gap (U-shape or C-curve bent across PCA axis!)
        if len(vs) >= 4 and float(np.max(np.diff(vs))) > max(3.5, 0.35 * max_dist):
            disconnected_slices += 1
        ctrs_u.append(0.5 * (edges[i] + edges[i + 1]))
        ctrs_v.append(float(np.median(vs)))
        v_widths.append(float(vs[-1] - vs[0]))

    if len(ctrs_u) < 4:
        return True, np.vstack([mean + u_min * axis, mean + u_max * axis])

    cu = np.asarray(ctrs_u, dtype=np.float64)
    cv_arr = np.asarray(ctrs_v, dtype=np.float64)
    # Fit a straight line v = a*u + b to interior slices [15%..85%]
    sl = slice(max(1, int(0.12 * len(cu))), max(3, int(0.88 * len(cu))))
    coef = np.polyfit(cu[sl], cv_arr[sl], deg=1)
    pred_v = coef[0] * cu[sl] + coef[1]
    max_dev = float(np.max(np.abs(cv_arr[sl] - pred_v)))
    rms_dev = float(np.sqrt(np.mean((cv_arr[sl] - pred_v) ** 2)))

    # Construct the exact dead-straight centerline from u_min to u_max along the fitted line!
    p_start = mean + u_min * axis + (coef[0] * u_min + coef[1]) * perp
    p_end = mean + u_max * axis + (coef[0] * u_max + coef[1]) * perp
    t_lin = np.linspace(0.0, 1.0, 24)[:, None]
    straight_pts = p_start[None, :] * (1.0 - t_lin) + p_end[None, :] * t_lin

    is_straight = (
        disconnected_slices == 0
        and max_dev <= max(2.2, 0.14 * max_dist)
        and rms_dev <= max(1.2, 0.08 * max_dist)
    )
    return is_straight, straight_pts


def _raycast_distance_in_mask(mask_bool: np.ndarray, x0: float, y0: float, dx: float, dy: float, max_dist: float) -> float:
    """March along (dx, dy) from (x0, y0) inside mask_bool and return distance to exit."""
    h, w = mask_bool.shape
    step = 0.5
    n_steps = max(1, int(math.ceil(max_dist / step)))
    last_in = 0.0
    for k in range(1, n_steps + 1):
        d = k * step
        xi = int(math.floor(x0 + dx * d))
        yi = int(math.floor(y0 + dy * d))
        if xi < 0 or xi >= w or yi < 0 or yi >= h or not mask_bool[yi, xi]:
            return last_in
        last_in = d
    return last_in


def _resample_and_smooth_polyline(pts: np.ndarray, n_samples: int, smooth_sigma: float) -> np.ndarray:
    """Resample polyline uniformly by arc length and smooth without shrinking endpoints."""
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-4:
        return np.repeat(pts[:1], n_samples, axis=0)
    u_new = np.linspace(0.0, total, n_samples)
    rx = np.interp(u_new, cum, pts[:, 0])
    ry = np.interp(u_new, cum, pts[:, 1])
    if smooth_sigma > 0.25 and n_samples >= 7:
        pad = min(n_samples - 1, max(3, int(round(3.0 * smooth_sigma))))
        x_pad = np.concatenate([2 * rx[0] - rx[pad:0:-1], rx, 2 * rx[-1] - rx[-2 : -pad - 2 : -1]])
        y_pad = np.concatenate([2 * ry[0] - ry[pad:0:-1], ry, 2 * ry[-1] - ry[-2 : -pad - 2 : -1]])
        rx = gaussian_filter1d(x_pad, sigma=smooth_sigma)[pad:-pad]
        ry = gaussian_filter1d(y_pad, sigma=smooth_sigma)[pad:-pad]
        sm = np.stack([rx, ry], axis=-1)
        seg2 = np.linalg.norm(np.diff(sm, axis=0), axis=1)
        cum2 = np.concatenate([[0.0], np.cumsum(seg2)])
        if cum2[-1] > 1e-4:
            u2 = np.linspace(0.0, cum2[-1], n_samples)
            rx = np.interp(u2, cum2, sm[:, 0])
            ry = np.interp(u2, cum2, sm[:, 1])
    return np.stack([rx, ry], axis=-1)


@dataclass
class TubeGeometry:
    """Smoothed curvilinear coordinate frame along a tube/vessel/organelle mask."""

    bbox: tuple[int, int, int, int]
    spine_xy: np.ndarray  # (K, 2) global image coordinates
    tangents: np.ndarray  # (K, 2) unit tangent T(s)
    normals: np.ndarray  # (K, 2) continuous unit normal N(s) = (-Ty, Tx)
    r_pos: np.ndarray  # (K,) half-width along +N(s)
    r_neg: np.ndarray  # (K,) half-width along -N(s)
    r_mean: np.ndarray  # (K,) 0.5 * (r_pos + r_neg)
    s_grid: np.ndarray  # (K,) arc-length fraction in [0, 1]
    kappa: np.ndarray  # (K,) signed curvature (1/px)
    arc_length: float
    r_median: float
    r_cv: float
    shaft_r_cv: float
    elongation: float
    total_bend_deg: float
    net_bend_deg: float
    is_straight: bool
    circularity: float
    compactness: float
    has_cap_taper_start: bool
    has_cap_taper_end: bool


def extract_tube_geometry(region: MaterialRegion, n_stations: int = 80) -> TubeGeometry | None:
    """Extract smooth medial spine, tangent/normal frames, and cross-sectional radii."""
    mask = region.mask.astype(bool)
    bh, bw = mask.shape
    area = int(np.count_nonzero(mask))
    if area < 24 or max(bh, bw) < 6:
        return None

    mask_u8 = mask.astype(np.uint8)
    # Fill tiny interior pin-holes (<= 25 px and < 3% area) strictly for medial-axis stability
    # so 1-3px dark/specular pin-holes never split the skeleton into a spurious loop!
    skel_mask = mask
    cnts_h, hier_h = cv2.findContours(mask_u8 * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier_h is not None:
        filled_u8 = mask_u8.copy()
        filled_any = False
        for ci, c in enumerate(cnts_h):
            if hier_h[0][ci][3] != -1:
                h_area = abs(cv2.contourArea(c))
                if h_area <= max(25.0, 0.03 * float(area)):
                    cv2.drawContours(filled_u8, [c], -1, 1, thickness=-1)
                    filled_any = True
        if filled_any:
            skel_mask = filled_u8 > 0
            mask_u8 = filled_u8

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist < 1.5:
        return None

    perim = float(region.perimeter) if region.perimeter > 0 else float(
        sum(cv2.arcLength(c, True) for c in cv2.findContours(mask_u8 * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    )
    circularity = (4.0 * math.pi * area) / max(perim * perim, 1.0)

    # 1. Straight-tube PCA check FIRST (eliminates corner whiskers on straight cylinders & stubby pill halves!)
    is_straight_pca, straight_spine = _pca_straight_check(skel_mask, max_dist)

    if is_straight_pca and len(straight_spine) >= 2:
        full_spine = straight_spine
        is_straight_flag = True
    else:
        is_straight_flag = False
        # Curved tube -> Zhang-Suen skeleton + spur-pruned MST longest trunk
        scale = 1.0
        if max(bh, bw) > 360:
            scale = 360.0 / float(max(bh, bw))
            sw = max(8, int(round(bw * scale)))
            sh = max(8, int(round(bh * scale)))
            m_small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            d_small = cv2.distanceTransform(m_small.astype(np.uint8), cv2.DIST_L2, 5)
            skel = _zhang_suen_thinning(m_small)
            raw_spine = _longest_skeleton_path(skel, d_small) / scale
        else:
            skel = _zhang_suen_thinning(skel_mask)
            raw_spine = _longest_skeleton_path(skel, dist)

        if len(raw_spine) < 4:
            full_spine = straight_spine
            is_straight_flag = True
        else:
            # Deterministic spine direction: left-to-right, or top-to-bottom
            vec = raw_spine[-1] - raw_spine[0]
            if vec[0] < -0.2 * max(abs(vec[0]), abs(vec[1]), 1.0) or (abs(vec[0]) <= 0.2 * abs(vec[1]) and vec[1] < 0):
                raw_spine = raw_spine[::-1].copy()

            # Smooth raw spine lightly to estimate clean outward cap tangents, then extend to mask walls
            k_est = max(2, min(16, len(raw_spine) // 5))
            t_start = raw_spine[0] - raw_spine[k_est]
            t_end = raw_spine[-1] - raw_spine[-1 - k_est]
            ns = float(np.linalg.norm(t_start))
            ne = float(np.linalg.norm(t_end))
            if ns > 1e-6:
                t_start = t_start / ns
            if ne > 1e-6:
                t_end = t_end / ne

            sx0, sy0 = int(np.clip(raw_spine[0, 0], 0, bw - 1)), int(np.clip(raw_spine[0, 1], 0, bh - 1))
            ex0, ey0 = int(np.clip(raw_spine[-1, 0], 0, bw - 1)), int(np.clip(raw_spine[-1, 1], 0, bh - 1))
            r_s = max(float(dist[sy0, sx0]), max_dist * 0.4)
            r_e = max(float(dist[ey0, ex0]), max_dist * 0.4)

            ext_s = _raycast_distance_in_mask(skel_mask, raw_spine[0, 0], raw_spine[0, 1], t_start[0], t_start[1], 1.65 * r_s)
            ext_e = _raycast_distance_in_mask(skel_mask, raw_spine[-1, 0], raw_spine[-1, 1], t_end[0], t_end[1], 1.65 * r_e)

            ext_parts: list[np.ndarray] = []
            if ext_s >= 1.5 and ns > 1e-6:
                steps_s = max(2, int(math.ceil(ext_s / 2.0)))
                fracs = np.linspace(ext_s, 0.0, steps_s, endpoint=False)
                ext_parts.append(raw_spine[0][None, :] + fracs[:, None] * t_start[None, :])
            ext_parts.append(raw_spine)
            if ext_e >= 1.5 and ne > 1e-6:
                steps_e = max(2, int(math.ceil(ext_e / 2.0)))
                fracs = np.linspace(ext_e / steps_e, ext_e, steps_e)
                ext_parts.append(raw_spine[-1][None, :] + fracs[:, None] * t_end[None, :])
            full_spine = np.vstack(ext_parts)

    # 2. Uniform arc-length resampling + curvature-preserving smoothing (avoid shrinking tight S-bends!)
    k = int(n_stations)
    smooth_sig = 0.0 if is_straight_flag else 2.0
    spine_loc = _resample_and_smooth_polyline(full_spine, k, smooth_sigma=smooth_sig)

    def _compute_frames_and_radii(sp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tang = np.gradient(sp, axis=0)
        tn = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)
        tang = tang / tn
        norm = np.stack([-tang[:, 1], tang[:, 0]], axis=-1)
        if float(norm[:, 1].mean()) < -0.1 or (abs(float(norm[:, 1].mean())) <= 0.1 and float(norm[:, 0].mean()) < 0):
            norm = -norm
        rp = np.empty(len(sp), dtype=np.float64)
        rn = np.empty(len(sp), dtype=np.float64)
        max_ray = max(float(max_dist) * 3.5, 16.0)
        for idx in range(len(sp)):
            px, py = float(sp[idx, 0]), float(sp[idx, 1])
            nx, ny = float(norm[idx, 0]), float(norm[idx, 1])
            rp[idx] = _raycast_distance_in_mask(skel_mask, px, py, nx, ny, max_ray)
            rn[idx] = _raycast_distance_in_mask(skel_mask, px, py, -nx, -ny, max_ray)
        return tang, norm, rp, rn

    tang, norm, r_pos, r_neg = _compute_frames_and_radii(spine_loc)

    # 3. Gentle centerline re-centering ONLY for curved tubes (and damped where width jumps sharply like arrowheads!)
    if not is_straight_flag:
        s_grid_tmp = np.linspace(0.0, 1.0, k)
        interior_w = np.clip(np.sin(math.pi * s_grid_tmp) * 1.6, 0.0, 1.0)
        w_sum = r_pos + r_neg
        w_med = max(float(np.median(w_sum[int(0.15 * k) : int(0.85 * k)])), 2.0)
        # Damp shift where cross-section is unusually wide (e.g. arrowhead flare)
        flare_damp = np.where(w_sum > 1.35 * w_med, 0.15, 1.0)
        shift = 0.45 * (r_pos - r_neg) * interior_w * flare_damp
        shift = np.clip(shift, -0.35 * max_dist, 0.35 * max_dist)
        shift = gaussian_filter1d(shift, sigma=3.0)
        spine_centered = spine_loc + shift[:, None] * norm
        spine_loc = _resample_and_smooth_polyline(spine_centered, k, smooth_sigma=1.6)
        tang, norm, r_pos, r_neg = _compute_frames_and_radii(spine_loc)

    r_pos_sm = gaussian_filter1d(median_filter(r_pos, size=3, mode="nearest"), sigma=1.1)
    r_neg_sm = gaussian_filter1d(median_filter(r_neg, size=3, mode="nearest"), sigma=1.1)
    r_pos_sm = np.maximum(r_pos_sm, 0.5)
    r_neg_sm = np.maximum(r_neg_sm, 0.5)
    r_mean = 0.5 * (r_pos_sm + r_neg_sm)
    s_grid = np.linspace(0.0, 1.0, k)

    seg_lens = np.linalg.norm(np.diff(spine_loc, axis=0), axis=1)
    arc_length = float(np.sum(seg_lens))
    if arc_length < 2.0:
        return None
    ds = arc_length / max(k - 1, 1)

    mid_sl = slice(int(0.15 * k), max(int(0.15 * k) + 2, int(0.85 * k)))
    shaft_sl = slice(int(0.12 * k), max(int(0.12 * k) + 2, int(0.72 * k)))
    r_median = max(float(np.median(r_mean[mid_sl])), 1.0)
    r_cv = float(np.std(r_mean[mid_sl]) / max(r_median, 1e-6))
    shaft_med = max(float(np.median(r_mean[shaft_sl])), 1.0)
    shaft_r_cv = float(np.std(r_mean[shaft_sl]) / max(shaft_med, 1e-6))
    elongation = arc_length / max(2.0 * r_median, 1.0)

    dT = np.gradient(tang, axis=0) / max(ds, 1e-4)
    kappa = np.sum(dT * norm, axis=1)

    # Measure macro turning angle on a 13-point coarse sampling of the interior spine so micro-wiggles never inflate bend_deg!
    if is_straight_flag:
        total_bend_deg = 0.0
        net_bend_deg = 0.0
    else:
        coarse_idx = np.linspace(max(1, int(0.06 * k)), min(k - 2, int(0.94 * k)), 13).astype(np.int32)
        c_pts = spine_loc[coarse_idx]
        c_vecs = np.diff(c_pts, axis=0)
        c_lens = np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-6)
        c_unit = c_vecs / c_lens
        dots = np.clip(np.sum(c_unit[:-1] * c_unit[1:], axis=1), -1.0, 1.0)
        total_bend_deg = float(np.degrees(np.sum(np.arccos(dots))))
        net_dot = float(np.clip(np.dot(c_unit[0], c_unit[-1]), -1.0, 1.0))
        net_bend_deg = float(np.degrees(math.acos(net_dot)))
        if total_bend_deg < 9.0:
            is_straight_flag = True

    compactness = float(area) / max(arc_length * 2.0 * r_median, 1.0)
    # Check rounded hemispherical cap taper at start/end
    tip_n = max(3, k // 12)
    has_cap_start = float(np.mean(r_mean[:tip_n])) < 0.78 * r_median
    has_cap_end = float(np.mean(r_mean[-tip_n:])) < 0.78 * r_median

    x0, y0, _, _ = region.bbox
    spine_xy = spine_loc.copy()
    spine_xy[:, 0] += float(x0)
    spine_xy[:, 1] += float(y0)

    return TubeGeometry(
        bbox=region.bbox,
        spine_xy=spine_xy,
        tangents=tang,
        normals=norm,
        r_pos=r_pos_sm,
        r_neg=r_neg_sm,
        r_mean=r_mean,
        s_grid=s_grid,
        kappa=kappa,
        arc_length=arc_length,
        r_median=r_median,
        r_cv=r_cv,
        shaft_r_cv=shaft_r_cv,
        elongation=elongation,
        total_bend_deg=total_bend_deg,
        net_bend_deg=net_bend_deg,
        is_straight=is_straight_flag,
        circularity=circularity,
        compactness=compactness,
        has_cap_taper_start=has_cap_start,
        has_cap_taper_end=has_cap_end,
    )


@dataclass
class TubePixelProjection:
    """Curvilinear (s, d) mapping for interior pixels of a region."""

    ys_loc: np.ndarray
    xs_loc: np.ndarray
    xs_glob: np.ndarray
    ys_glob: np.ndarray
    rgb: np.ndarray
    lab: np.ndarray
    luma: np.ndarray
    s: np.ndarray
    signed_d: np.ndarray
    d_norm: np.ndarray
    local_r: np.ndarray


def project_pixels_to_tube(
    geom: TubeGeometry,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    use_pure: bool = True,
) -> TubePixelProjection:
    """Map mask/pure_mask pixels into curvilinear (s, d_norm) tube coordinates."""
    x0, y0, x1, y1 = region.bbox
    sel_mask = region.pure_mask if (use_pure and np.count_nonzero(region.pure_mask) >= 20) else region.mask
    ys_loc, xs_loc = np.nonzero(sel_mask)
    xs_glob = xs_loc.astype(np.float64) + float(x0) + 0.5
    ys_glob = ys_loc.astype(np.float64) + float(y0) + 0.5

    patch = orig_rgb[y0:y1, x0:x1]
    rgb = patch[ys_loc, xs_loc].astype(np.float64)
    lab = rgb_to_oklab(rgb)
    luma = rgb_luma(rgb)

    pts = np.stack([xs_glob, ys_glob], axis=-1)
    tree = cKDTree(geom.spine_xy)
    _, idx = tree.query(pts, k=1)

    sp = geom.spine_xy[idx]
    tv = geom.tangents[idx]
    nv = geom.normals[idx]
    dp = pts - sp

    along_t = np.sum(dp * tv, axis=-1)
    signed_d = np.sum(dp * nv, axis=-1)
    s = np.clip(geom.s_grid[idx] + along_t / max(geom.arc_length, 1.0), 0.0, 1.0)

    r_p = geom.r_pos[idx]
    r_n = geom.r_neg[idx]
    r_floor = max(0.38 * geom.r_median, 1.2)
    r_side = np.where(signed_d >= 0.0, np.maximum(r_p, r_floor), np.maximum(r_n, r_floor))
    d_norm = np.clip(signed_d / r_side, -1.0, 1.0)
    local_r = np.maximum(geom.r_mean[idx], 1.0)

    return TubePixelProjection(
        ys_loc=ys_loc,
        xs_loc=xs_loc,
        xs_glob=xs_glob,
        ys_glob=ys_glob,
        rgb=rgb,
        lab=lab,
        luma=luma,
        s=s,
        signed_d=signed_d,
        d_norm=d_norm,
        local_r=local_r,
    )


# ---------------------------------------------------------------------------
# Optical / Photometric Field Analysis & Organelle Feature Detection
# ---------------------------------------------------------------------------


@dataclass
class CristaBand:
    s_center: float
    s_half_width: float
    tilt_rad: float
    depth_luma: float
    target_rgb: RGB


@dataclass
class TubeFieldAnalysis:
    oklab_range: float
    luma_std: float
    r2_trans: float
    r2_long: float
    r2_linear_best: float
    long_oklab_span: float
    trans_oklab_span: float
    limb_darkening: float
    d_peak: float
    is_longitudinal_fade: bool
    cristae_bands: list[CristaBand] = field(default_factory=list)
    has_specular_ridge: bool = False
    spec_d_median: float = 0.0
    spec_strength: float = 0.0


def _explained_r2_1d(param: np.ndarray, lab: np.ndarray, n_bins: int = 16) -> tuple[float, float]:
    """Compute fraction of OKLab variance explained by a 1D smooth function of `param`."""
    if len(param) < 12:
        return 0.0, 0.0
    lo, hi = float(param.min()), float(param.max())
    if hi - lo < 1e-5:
        return 0.0, 0.0
    t = (param - lo) / (hi - lo)
    mean_lab = lab.mean(axis=0)
    tot_var = float(np.sum((lab - mean_lab) ** 2))
    if tot_var < 1e-8:
        return 0.0, 0.0

    bidx = np.clip((t * n_bins).astype(np.int32), 0, n_bins - 1)
    bin_sum = np.zeros((n_bins, 3), dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    for c in range(3):
        np.add.at(bin_sum[:, c], bidx, lab[:, c])
    np.add.at(bin_cnt, bidx, 1.0)
    valid = bin_cnt >= 2
    if np.count_nonzero(valid) < 2:
        return 0.0, 0.0
    centers = (np.arange(n_bins) + 0.5) / n_bins
    bin_mean = np.zeros((n_bins, 3), dtype=np.float64)
    for c in range(3):
        bin_mean[valid, c] = bin_sum[valid, c] / bin_cnt[valid]
        bin_mean[:, c] = np.interp(centers, centers[valid], bin_mean[valid, c])
    pred = np.empty_like(lab)
    for c in range(3):
        pred[:, c] = np.interp(t, centers, bin_mean[:, c])
    res_var = float(np.sum((lab - pred) ** 2))
    r2 = float(np.clip(1.0 - res_var / tot_var, 0.0, 1.0))
    v_bins = bin_mean[valid]
    span = float(np.max(np.linalg.norm(v_bins[:, None, :] - v_bins[None, :, :], axis=-1)) * 100.0)
    return r2, span


def _detect_cristae_bands(geom: TubeGeometry, proj: TubePixelProjection) -> list[CristaBand]:
    """Detect periodic/discrete dark transverse or oblique interior shadow bands (e.g. mitochondrial cristae)."""
    if geom.arc_length < 28.0 or geom.r_median < 5.0 or len(proj.s) < 120:
        return []
    # Straight cylinders with open ends should darken at the ends alone.
    barrel = (proj.s >= 0.09) & (proj.s <= 0.91) & (np.abs(proj.d_norm) <= 0.85)
    if np.count_nonzero(barrel) < 80:
        return []

    n_d = 15
    d_edges = np.linspace(-0.85, 0.85, n_d + 1)
    d_centers = 0.5 * (d_edges[:-1] + d_edges[1:])
    d_base = np.full(n_d, np.nan, dtype=np.float64)
    for i in range(n_d):
        sel = barrel & (proj.d_norm >= d_edges[i]) & (proj.d_norm < d_edges[i + 1])
        if np.count_nonzero(sel) >= 6:
            d_base[i] = float(np.percentile(proj.luma[sel], 72))
    valid_d = np.isfinite(d_base)
    if np.count_nonzero(valid_d) < 5:
        return []
    d_base = np.interp(d_centers, d_centers[valid_d], d_base[valid_d])
    d_base = gaussian_filter1d(d_base, sigma=1.0)

    expected_luma = np.interp(proj.d_norm, d_centers, d_base)
    res_luma = proj.luma - expected_luma

    non_spec = barrel & (res_luma < 14.0) & (np.abs(proj.d_norm) <= 0.78)
    if np.count_nonzero(non_spec) < 60:
        return []

    s_ns = proj.s[non_spec]
    d_ns = proj.d_norm[non_spec]
    r_ns = res_luma[non_spec]
    rgb_ns = proj.rgb[non_spec]

    n_s = 72
    s_bins = np.linspace(0.0, 1.0, n_s)
    best_tilt = 0.0
    best_score = -1.0
    best_profile = np.zeros(n_s, dtype=np.float64)
    best_cov = np.zeros(n_s, dtype=np.float64)
    aspect_ratio = geom.r_median / max(geom.arc_length, 1.0)

    for tilt_deg in (-16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0):
        tilt_rad = math.radians(tilt_deg)
        s_shift = s_ns + math.tan(tilt_rad) * d_ns * aspect_ratio
        bidx = np.clip((s_shift * (n_s - 1)).astype(np.int32), 0, n_s - 1)
        prof = np.zeros(n_s, dtype=np.float64)
        cov = np.zeros(n_s, dtype=np.float64)
        for j in range(n_s):
            m = bidx == j
            if np.count_nonzero(m) >= 4:
                rj = r_ns[m]
                prof[j] = float(np.percentile(rj, 35))
                dj = d_ns[m]
                dark = rj < -5.5
                if np.any(dark):
                    cov[j] = float(np.ptp(dj[dark])) / 1.45
        prof_sm = gaussian_filter1d(prof, sigma=1.0)
        slow_trend = gaussian_filter1d(prof_sm, sigma=9.0)
        highpass = prof_sm - slow_trend
        neg = np.minimum(highpass, 0.0)
        sl = slice(int(0.14 * n_s), int(0.86 * n_s))
        sc = float(np.sum((neg[sl] ** 2) * (0.4 + 0.6 * cov[sl])))
        if abs(tilt_deg) < 1e-3:
            sc *= 1.10
        if sc > best_score:
            best_score = sc
            best_tilt = tilt_rad
            best_profile = highpass
            best_cov = cov

    # Strictly interior [0.14, 0.86] so dark end-cap rings of open cylinders never trigger false cristae!
    i_lo = max(2, int(0.14 * n_s))
    i_hi = min(n_s - 3, int(0.86 * n_s))
    seg = best_profile[i_lo : i_hi + 1]
    if seg.size < 6 or float(seg.min()) > -6.5:
        return []

    thresh = min(-5.0, 0.36 * float(seg.min()))
    below = best_profile < thresh
    bands: list[CristaBand] = []
    idx = i_lo
    while idx <= i_hi:
        if not below[idx]:
            idx += 1
            continue
        start = idx
        while idx <= i_hi and below[idx]:
            idx += 1
        end = idx - 1
        width_s = float(end - start + 1) / float(n_s)
        width_px = width_s * geom.arc_length
        peak_i = start + int(np.argmin(best_profile[start : end + 1]))
        depth = float(-best_profile[peak_i])
        trans_cov = float(np.max(best_cov[start : end + 1]))
        if depth >= 6.5 and 0.018 <= width_s <= 0.18 and width_px >= 2.2 and trans_cov >= 0.42:
            s_c = float(s_bins[peak_i])
            hw = max(0.014, 0.56 * width_s)
            s_shift = s_ns + math.tan(best_tilt) * d_ns * aspect_ratio
            in_b = (np.abs(s_shift - s_c) <= hw) & (r_ns < -3.0)
            if np.count_nonzero(in_b) >= 4:
                b_rgb = np.percentile(rgb_ns[in_b], 25, axis=0)
                t_rgb: RGB = (
                    int(np.clip(round(b_rgb[0]), 0, 255)),
                    int(np.clip(round(b_rgb[1]), 0, 255)),
                    int(np.clip(round(b_rgb[2]), 0, 255)),
                )
                bands.append(
                    CristaBand(
                        s_center=s_c,
                        s_half_width=hw,
                        tilt_rad=best_tilt,
                        depth_luma=depth,
                        target_rgb=t_rgb,
                    )
                )

    # Genuine organelle cristae are periodic/multi-band structures (eliminates single-bend false positives!)
    if len(bands) < 2:
        return []
    return bands[:10]


def analyze_tube_field(geom: TubeGeometry, proj: TubePixelProjection) -> TubeFieldAnalysis:
    """Analyze transverse/longitudinal shading variance, limb darkening, cristae & specular ridge."""
    lab = proj.lab
    oklab_p95 = np.percentile(lab, 95, axis=0)
    oklab_p05 = np.percentile(lab, 5, axis=0)
    oklab_range = float(np.linalg.norm(oklab_p95 - oklab_p05) * 100.0)
    luma_std = float(np.std(proj.luma))

    r2_trans, trans_span = _explained_r2_1d(proj.d_norm, lab, n_bins=16)
    r2_long, long_span = _explained_r2_1d(proj.s, lab, n_bins=16)

    r2_lin = 0.0
    xc = proj.xs_glob - float(proj.xs_glob.mean())
    yc = proj.ys_glob - float(proj.ys_glob.mean())
    for k_ang in range(8):
        ang = k_ang * math.pi / 8.0
        u = xc * math.cos(ang) + yc * math.sin(ang)
        r2_u, _ = _explained_r2_1d(u, lab, n_bins=14)
        if r2_u > r2_lin:
            r2_lin = r2_u

    barrel = (proj.s >= 0.08) & (proj.s <= 0.92)
    if np.count_nonzero(barrel) < 25:
        barrel = np.ones(len(proj.s), dtype=bool)
    d_b = proj.d_norm[barrel]
    l_b = proj.luma[barrel]

    rim_sel = np.abs(d_b) >= 0.68
    core_sel = np.abs(d_b) <= 0.62
    if np.count_nonzero(rim_sel) >= 4 and np.count_nonzero(core_sel) >= 4:
        rim_luma = float(np.median(l_b[rim_sel]))
        core_peak = float(np.percentile(l_b[core_sel], 90))
        limb_darkening = core_peak - rim_luma
    else:
        limb_darkening = 0.0

    nb = 21
    edges = np.linspace(-1.0, 1.0, nb + 1)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    prof_l = np.full(nb, np.nan, dtype=np.float64)
    for i in range(nb):
        sel = (d_b >= edges[i]) & (d_b < edges[i + 1])
        if np.count_nonzero(sel) >= 3:
            prof_l[i] = float(np.percentile(l_b[sel], 75))
    if np.any(np.isfinite(prof_l)):
        valid = np.isfinite(prof_l)
        prof_l = np.interp(ctrs, ctrs[valid], prof_l[valid])
        prof_l_sm = gaussian_filter1d(prof_l, sigma=1.0)
        d_peak = float(np.clip(ctrs[int(np.argmax(prof_l_sm))], -0.78, 0.78))
    else:
        d_peak = 0.0

    # Longitudinal fade on curved arrows.
    is_long_fade = (
        r2_long >= 0.60
        and r2_long >= 2.2 * max(r2_trans, 0.04)
        and trans_span < max(10.0, 0.40 * long_span)
        and long_span >= 4.5
    )

    has_spec = False
    spec_d_med = d_peak
    spec_strength = 0.0
    if not is_long_fade and limb_darkening >= 9.0:
        med_l = float(np.median(l_b))
        hi_l = float(np.percentile(l_b, 95))
        spec_strength = hi_l - med_l
        if spec_strength >= 15.0:
            hi_mask = l_b >= (med_l + 0.65 * spec_strength)
            if np.count_nonzero(hi_mask) >= 6:
                d_hi = d_b[hi_mask]
                if float(np.std(d_hi)) < 0.38:
                    has_spec = True
                    spec_d_med = float(np.median(d_hi))

    cristae = [] if is_long_fade else _detect_cristae_bands(geom, proj)

    return TubeFieldAnalysis(
        oklab_range=oklab_range,
        luma_std=luma_std,
        r2_trans=r2_trans,
        r2_long=r2_long,
        r2_linear_best=r2_lin,
        long_oklab_span=long_span,
        trans_oklab_span=trans_span,
        limb_darkening=limb_darkening,
        d_peak=d_peak,
        is_longitudinal_fade=is_long_fade,
        cristae_bands=cristae,
        has_specular_ridge=has_spec,
        spec_d_median=spec_d_med,
        spec_strength=spec_strength,
    )


# ---------------------------------------------------------------------------
# Public Track Contract: score_region
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score [0.0, 1.0] how strongly `region` is a curved/straight vessel, tube, pill,
    curved organelle (e.g. mitochondrion), or curved longitudinal fade arrow.
    """
    if region.is_stroke_or_text:
        return 0.0
    if region.area < 36 or max(region.width, region.height) < 8:
        return 0.0

    if region.is_background_touching and context is not None:
        canvas_area = max(context.width * context.height, 1)
        if region.area > 0.18 * canvas_area:
            return 0.02

    geom = extract_tube_geometry(region, n_stations=64)
    if geom is None or geom.r_median < 1.8:
        return 0.0

    if region.is_background_touching and geom.elongation < 2.6:
        return 0.04

    proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 16:
        return 0.0
    fa = analyze_tube_field(geom, proj)

    if fa.oklab_range < 2.4 and fa.luma_std < 2.0:
        return 0.08

    if geom.circularity > 0.84 and geom.elongation < 1.32 and geom.total_bend_deg < 12.0:
        return 0.14

    elong_score = float(np.clip((geom.elongation - 1.02) / 1.45, 0.0, 1.0))
    unif_score = float(np.clip(1.0 - max(0.0, geom.shaft_r_cv - 0.14) / 0.45, 0.0, 1.0))
    comp_err = abs(geom.compactness - 0.92)
    comp_score = float(np.clip(1.0 - max(0.0, comp_err - 0.24) / 0.55, 0.0, 1.0))
    curve_bonus = float(np.clip((geom.total_bend_deg - 10.0) / 36.0, 0.0, 1.0))

    geom_score = 0.42 * elong_score + 0.34 * unif_score + 0.24 * comp_score

    if fa.is_longitudinal_fade:
        fade_fit = float(np.clip((fa.r2_long - 0.45) / 0.45, 0.0, 1.0))
        if geom.total_bend_deg >= 12.0:
            photo_score = 0.74 + 0.26 * fade_fit
        else:
            photo_score = 0.32 * fade_fit * elong_score
    else:
        trans_fit = float(np.clip((fa.r2_trans - 0.20) / 0.62, 0.0, 1.0))
        limb_fit = float(np.clip((fa.limb_darkening - 4.0) / 28.0, 0.0, 1.0))
        spec_bonus = 0.16 if fa.has_specular_ridge else 0.0
        cristae_bonus = 0.22 if len(fa.cristae_bands) >= 2 else (0.10 if len(fa.cristae_bands) == 1 else 0.0)
        curv_gain = float(np.clip((fa.r2_trans - fa.r2_linear_best + 0.05) / 0.30, 0.0, 1.0))
        photo_score = float(
            np.clip(0.50 * trans_fit + 0.34 * limb_fit + spec_bonus + cristae_bonus + 0.14 * curv_gain * curve_bonus, 0.0, 1.0)
        )

    if (not fa.is_longitudinal_fade) and geom.is_straight and fa.limb_darkening < 4.5 and fa.r2_trans < 0.48:
        photo_score *= 0.45

    total = 0.44 * geom_score + 0.56 * photo_score + 0.12 * curve_bonus * min(geom_score, photo_score + 0.2)
    return float(np.clip(total, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Shared Gradient, Quad, End-Cap & Specular Builders
# ---------------------------------------------------------------------------


def _fit_linear_gradient_along_axis(
    grad_id: str,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    weights: np.ndarray | None = None,
    n_stops: int = 7,
    max_de_prune: float = 0.55,
    ridge: float = 1.0e-2,
    smooth_reg: float = 2.0e-2,
) -> LinearGradientSpec:
    """Fit an OKLab-adaptive multi-stop SVG 1.1 <linearGradient> from p1 to p2."""
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    len2 = max(dx * dx + dy * dy, 1e-6)
    t = np.clip(((xs - p1[0]) * dx + (ys - p1[1]) * dy) / len2, 0.0, 1.0)
    if weights is not None:
        sel = weights > 1e-3 * float(weights.max())
        t_kn = t[sel] if np.count_nonzero(sel) >= 8 else t
        rgb_kn = rgb[sel] if np.count_nonzero(sel) >= 8 else rgb
    else:
        t_kn, rgb_kn = t, rgb
    offs = adaptive_knot_offsets(t_kn, rgb_kn, n_stops=n_stops)
    stops = fit_stops_lsq(t, rgb, offs, weights=weights, ridge=ridge, smooth_reg=smooth_reg, suppress_dips=True)
    stops = simplify_stops(stops, max_de_err=max_de_prune, min_stops=2)
    return LinearGradientSpec(
        id=grad_id,
        x1=float(p1[0]),
        y1=float(p1[1]),
        x2=float(p2[0]),
        y2=float(p2[1]),
        stops=stops,
    )


def _eval_candidate_metrics(
    cand: MaterialCandidate,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Fast analytical MAE and OKLab ΔE on pure_mask for inner-loop verification."""
    x0, y0, x1, y1 = region.bbox
    orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    ren = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=orig_patch)
    eval_m = region.pure_mask if np.count_nonzero(region.pure_mask) >= 16 else region.mask
    diff = np.abs(orig_patch[eval_m] - ren[eval_m])
    mae = float(np.mean(diff))
    de = float(np.mean(oklab_delta_e(orig_patch[eval_m], ren[eval_m])))
    return mae, de, ren


def _build_quad_corners(
    geom: TubeGeometry,
    idx_a: int,
    idx_b: int,
    underlap_px: float = 0.0,
    overhang: float = 1.48,
) -> np.ndarray:
    """Construct a guaranteed non-self-intersecting curvilinear quad between stations idx_a and idx_b."""
    pa = geom.spine_xy[idx_a].copy()
    pb = geom.spine_xy[idx_b].copy()
    ta = geom.tangents[idx_a]
    tb = geom.tangents[idx_b]
    na = geom.normals[idx_a]
    nb = geom.normals[idx_b]

    if idx_a == 0:
        pa = pa - ta * max(3.0, 0.45 * geom.r_median)
    if idx_b == len(geom.spine_xy) - 1:
        pb = pb + tb * max(3.0, 0.45 * geom.r_median)
    elif underlap_px > 0.0:
        pb = pb + tb * underlap_px

    r_ref_a = max(geom.r_median, geom.r_pos[idx_a], geom.r_neg[idx_a])
    r_ref_b = max(geom.r_median, geom.r_pos[idx_b], geom.r_neg[idx_b])
    rp_a = max(geom.r_pos[idx_a] * overhang, r_ref_a * 1.18)
    rn_a = max(geom.r_neg[idx_a] * overhang, r_ref_a * 1.18)
    rp_b = max(geom.r_pos[idx_b] * overhang, r_ref_b * 1.18)
    rn_b = max(geom.r_neg[idx_b] * overhang, r_ref_b * 1.18)

    det = float(na[0] * (-nb[1]) - na[1] * (-nb[0]))
    if abs(det) > 1e-4:
        dp = pb - pa
        u_int = float((dp[0] * (-nb[1]) - dp[1] * (-nb[0])) / det)
        v_int = float((na[0] * dp[1] - na[1] * dp[0]) / det)
        if u_int > 0.0 and v_int > 0.0:
            rp_a = min(rp_a, max(geom.r_pos[idx_a] * 1.05, 0.90 * u_int))
            rp_b = min(rp_b, max(geom.r_pos[idx_b] * 1.05, 0.90 * v_int))
        elif u_int < 0.0 and v_int < 0.0:
            rn_a = min(rn_a, max(geom.r_neg[idx_a] * 1.05, 0.90 * (-u_int)))
            rn_b = min(rn_b, max(geom.r_neg[idx_b] * 1.05, 0.90 * (-v_int)))

    return np.array(
        [
            pa - na * rn_a,
            pb - nb * rn_b,
            pb + nb * rp_b,
            pa + na * rp_a,
        ],
        dtype=np.float64,
    )


def _quad_to_svg_points(quad: np.ndarray) -> str:
    return " ".join(f"{_fmt_pt(p[0])},{_fmt_pt(p[1])}" for p in quad)


def _fit_endcap_radial_overlays(
    cand: MaterialCandidate,
    geom: TubeGeometry,
    proj: TubePixelProjection,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
) -> list[SvgPrimitive]:
    """Fit ZERO-SEAM feathered <circle>+<radialGradient> hemispherical end-cap overlays.

    Every cap gradient decays smoothly to `stop-opacity="0"` strictly BEFORE reaching
    the primitive's circle boundary, guaranteeing ZERO hard-cut cap seams at 800% zoom!
    """
    if geom.r_median < 4.0 or geom.arc_length < 1.3 * geom.r_median:
        return []
    base_mae, _, ren = _eval_candidate_metrics(cand, region, orig_rgb)

    cap_overlays: list[SvgPrimitive] = []
    for side_idx, (s_cond, cap_t_flag, end_k, inward_sign) in enumerate(
        [
            (proj.s <= 0.22, geom.has_cap_taper_start, 0, +1.0),
            (proj.s >= 0.78, geom.has_cap_taper_end, len(geom.spine_xy) - 1, -1.0),
        ]
    ):
        if not cap_t_flag:
            continue
        if np.count_nonzero(s_cond) < 12:
            continue
        ys_c = proj.ys_loc[s_cond]
        xs_c = proj.xs_loc[s_cond]
        ren_c = ren[ys_c, xs_c]
        orig_c = proj.rgb[s_cond]
        cap_mae_before = float(np.mean(np.abs(orig_c - ren_c)))
        if cap_mae_before < 3.5:
            continue

        tip = geom.spine_xy[end_k]
        tang_in = geom.tangents[end_k] * inward_sign
        norm_end = geom.normals[end_k]

        # Test BOTH: (a) tip-centered limb darkening (fades smoothly to 0 inward!)
        # and (b) cap-center radial glow (fades smoothly to 0 outward!)
        # Center of tip-darkening sits right at the tip wall, decaying smoothly to opacity=0 at r_dark!
        best_prim: SvgPrimitive | None = None
        best_side_mae = base_mae
        best_cap_mae = cap_mae_before
        best_ren = ren

        # Candidate A: Tip-centered darkening (dark at tip rho=0, smoothly 0 at rho=1 -> ZERO SEAM!)
        for r_mult in (0.95, 1.25):
            cx = float(tip[0] - tang_in[0] * 0.08 * geom.r_median)
            cy = float(tip[1] - tang_in[1] * 0.08 * geom.r_median)
            r_g = max(geom.r_median * r_mult, 4.0)
            rho = np.clip(np.hypot(proj.xs_glob[s_cond] - cx, proj.ys_glob[s_cond] - cy) / r_g, 0.0, 1.0)
            near = rho <= 0.55
            if np.count_nonzero(near) < 5:
                continue
            mean_res = float(np.mean(rgb_luma(orig_c[near]) - rgb_luma(ren_c[near])))
            if mean_res >= -3.0:
                continue
            target_col = np.percentile(orig_c[near], 25, axis=0)
            bell = np.clip(1.0 - rho, 0.0, 1.0) ** 1.5
            diff = (target_col[None, :] - ren_c) * bell[:, None]
            denom = float(np.sum(diff * diff))
            if denom < 1e-4:
                continue
            alpha_opt = float(np.clip(np.sum(diff * (orig_c - ren_c)) / denom, 0.0, 0.85))
            if alpha_opt < 0.12:
                continue
            col_t: RGB = (
                int(np.clip(round(target_col[0]), 0, 255)),
                int(np.clip(round(target_col[1]), 0, 255)),
                int(np.clip(round(target_col[2]), 0, 255)),
            )
            rg = RadialGradientSpec(
                id=f"{region.region_id}_capd_{side_idx}",
                cx=cx,
                cy=cy,
                r=r_g,
                fx=cx,
                fy=cy,
                stops=(
                    GradientStop(0.00, col_t, round(alpha_opt, 4)),
                    GradientStop(0.40, col_t, round(0.55 * alpha_opt, 4)),
                    GradientStop(0.75, col_t, round(0.18 * alpha_opt, 4)),
                    GradientStop(1.00, col_t, 0.0),
                ),
            ).clamped_focal(0.85)
            prim = SvgPrimitive(
                tag="circle",
                attrs={"cx": _fmt_pt(cx), "cy": _fmt_pt(cy), "r": _fmt_pt(r_g)},
                fill=rg,
                role=f"endcap_dark_{side_idx}",
            )
            tc = MaterialCandidate(
                track_id=cand.track_id,
                material_class=cand.material_class,
                min_version=cand.min_version,
                region_id=cand.region_id,
                clip_path_d=cand.clip_path_d,
                fill_rule=cand.fill_rule,
                base_fill=cand.base_fill,
                overlays=list(cand.overlays) + cap_overlays + [prim],
            )
            n_mae, _, n_ren = _eval_candidate_metrics(tc, region, orig_rgb)
            n_cmae = float(np.mean(np.abs(orig_c - n_ren[ys_c, xs_c])))
            if n_mae < best_side_mae - 0.05 and n_cmae < best_cap_mae - 0.5:
                best_side_mae, best_cap_mae, best_prim, best_ren = n_mae, n_cmae, prim, n_ren

        # Candidate B: Inward hemispherical center glow (bright/colored dome at cap interior, fading to 0 at r_g)
        cx_g = float(tip[0] + tang_in[0] * (0.72 * geom.r_median))
        cy_g = float(tip[1] + tang_in[1] * (0.72 * geom.r_median))
        r_glow = max(geom.r_median * 0.95, 4.0)
        rho_g = np.clip(np.hypot(proj.xs_glob[s_cond] - cx_g, proj.ys_glob[s_cond] - cy_g) / r_glow, 0.0, 1.0)
        core_g = rho_g <= 0.55
        if np.count_nonzero(core_g) >= 5:
            mean_res_g = float(np.mean(rgb_luma(orig_c[core_g]) - rgb_luma(ren_c[core_g])))
            if abs(mean_res_g) >= 3.5:
                target_g = np.percentile(orig_c[core_g], 82 if mean_res_g > 0 else 25, axis=0)
                bell_g = np.clip(1.0 - rho_g, 0.0, 1.0) ** 1.4
                diff_g = (target_g[None, :] - ren_c) * bell_g[:, None]
                den_g = float(np.sum(diff_g * diff_g))
                if den_g > 1e-4:
                    op_g = float(np.clip(np.sum(diff_g * (orig_c - ren_c)) / den_g, 0.0, 0.78))
                    if op_g >= 0.12:
                        col_g: RGB = (
                            int(np.clip(round(target_g[0]), 0, 255)),
                            int(np.clip(round(target_g[1]), 0, 255)),
                            int(np.clip(round(target_g[2]), 0, 255)),
                        )
                        rg_b = RadialGradientSpec(
                            id=f"{region.region_id}_capg_{side_idx}",
                            cx=cx_g,
                            cy=cy_g,
                            r=r_glow,
                            fx=float(cx_g - norm_end[0] * 0.15 * r_glow),
                            fy=float(cy_g - norm_end[1] * 0.15 * r_glow),
                            stops=(
                                GradientStop(0.00, col_g, round(op_g, 4)),
                                GradientStop(0.50, col_g, round(0.48 * op_g, 4)),
                                GradientStop(1.00, col_g, 0.0),
                            ),
                        ).clamped_focal(0.85)
                        prim_b = SvgPrimitive(
                            tag="circle",
                            attrs={"cx": _fmt_pt(cx_g), "cy": _fmt_pt(cy_g), "r": _fmt_pt(r_glow)},
                            fill=rg_b,
                            role=f"endcap_glow_{side_idx}",
                        )
                        tc = MaterialCandidate(
                            track_id=cand.track_id,
                            material_class=cand.material_class,
                            min_version=cand.min_version,
                            region_id=cand.region_id,
                            clip_path_d=cand.clip_path_d,
                            fill_rule=cand.fill_rule,
                            base_fill=cand.base_fill,
                            overlays=list(cand.overlays) + cap_overlays + [prim_b],
                        )
                        n_mae, _, n_ren = _eval_candidate_metrics(tc, region, orig_rgb)
                        n_cmae = float(np.mean(np.abs(orig_c - n_ren[ys_c, xs_c])))
                        if n_mae < best_side_mae - 0.05 and n_cmae < best_cap_mae - 0.5:
                            best_side_mae, best_cap_mae, best_prim, best_ren = n_mae, n_cmae, prim_b, n_ren

        if best_prim is not None:
            cap_overlays.append(best_prim)
            base_mae = best_side_mae
            ren = best_ren

    return cap_overlays


def _fit_specular_ribbon_overlays(
    cand: MaterialCandidate,
    geom: TubeGeometry,
    proj: TubePixelProjection,
    fa: TubeFieldAnalysis,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    force_check: bool = False,
) -> list[SvgPrimitive]:
    """Fit an unbroken, kink-free dual-pass smooth cubic-Bezier specular highlight ribbon."""
    if fa.is_longitudinal_fade or geom.r_median < 2.2:
        return []
    base_mae, _, ren = _eval_candidate_metrics(cand, region, orig_rgb)

    ren_pix = ren[proj.ys_loc, proj.xs_loc]
    res_rgb = proj.rgb - ren_pix
    res_luma = rgb_luma(proj.rgb) - rgb_luma(ren_pix)

    n_s = 28
    s_edges = np.linspace(0.03, 0.97, n_s + 1)
    s_ctrs = 0.5 * (s_edges[:-1] + s_edges[1:])
    s_pts: list[float] = []
    d_pts: list[float] = []
    w_pts: list[float] = []
    peak_rgbs: list[np.ndarray] = []

    luma_p85 = float(np.percentile(proj.luma, 85))
    luma_med = float(np.median(proj.luma))

    for i in range(n_s):
        sel = (proj.s >= s_edges[i]) & (proj.s < s_edges[i + 1]) & (np.abs(proj.d_norm) <= 0.85)
        if np.count_nonzero(sel) < 4:
            continue
        rl = res_luma[sel]
        ol = proj.luma[sel]
        dn = proj.d_norm[sel]
        comb = np.maximum(rl, 0.0) + 0.40 * np.maximum(ol - luma_p85, 0.0)
        best_j = int(np.argmax(comb))
        pk_res = float(rl[best_j])
        pk_orig = float(ol[best_j] - luma_med)
        if pk_res >= 4.0 or (force_check and pk_orig >= 20.0 and pk_res >= 1.0):
            top_m = comb >= 0.78 * float(comb[best_j])
            d_loc = float(np.median(dn[top_m]))
            s_pts.append(float(s_ctrs[i]))
            d_pts.append(d_loc)
            w_pts.append(max(pk_res, 1.0))
            peak_rgbs.append(np.percentile(proj.rgb[sel][top_m], 90, axis=0))

    if len(s_pts) < max(4, int(0.25 * n_s)):
        return []

    s_arr = np.asarray(s_pts, dtype=np.float64)
    d_arr = np.asarray(d_pts, dtype=np.float64)
    w_arr = np.asarray(w_pts, dtype=np.float64)

    d_med = float(np.median(d_arr))
    inliers = np.abs(d_arr - d_med) <= 0.34
    if np.count_nonzero(inliers) < max(4, int(0.22 * n_s)):
        return []
    s_in = s_arr[inliers]
    d_in = d_arr[inliers]
    w_in = w_arr[inliers]

    deg = 1 if (len(s_in) >= 7 and float(np.ptp(s_in)) > 0.38 and not geom.is_straight) else 0
    if deg == 1:
        coef = np.polyfit(s_in, d_in, deg=1, w=np.sqrt(w_in))
        d_poly = lambda sv: np.clip(coef[0] * sv + coef[1], -0.80, 0.80)
    else:
        d_const = float(np.average(d_in, weights=w_in))
        d_poly = lambda sv: np.full_like(sv, np.clip(d_const, -0.80, 0.80))

    s_start = max(0.06, float(s_in.min()) - 0.01)
    s_end = min(0.94, float(s_in.max()) + 0.01)
    if s_end - s_start < 0.22:
        return []

    n_ctrl = 4 if geom.is_straight else int(np.clip(round(geom.arc_length / max(geom.r_median * 0.85, 10.0)), 10, 24))
    s_ctrl = np.linspace(s_start, s_end, n_ctrl)
    k_len = len(geom.spine_xy)
    k_float = s_ctrl * (k_len - 1)
    idx0 = np.clip(np.floor(k_float).astype(np.int32), 0, k_len - 2)
    frac = (k_float - idx0)[:, None]
    sp_c = geom.spine_xy[idx0] * (1.0 - frac) + geom.spine_xy[idx0 + 1] * frac
    nv_c = geom.normals[idx0] * (1.0 - frac) + geom.normals[idx0 + 1] * frac
    nv_c /= np.maximum(np.linalg.norm(nv_c, axis=1, keepdims=True), 1e-8)
    rp_c = geom.r_pos[idx0] * (1.0 - frac[:, 0]) + geom.r_pos[idx0 + 1] * frac[:, 0]
    rn_c = geom.r_neg[idx0] * (1.0 - frac[:, 0]) + geom.r_neg[idx0 + 1] * frac[:, 0]

    d_c = d_poly(s_ctrl)
    r_side_c = np.where(d_c >= 0.0, rp_c, rn_c)
    spec_pts = sp_c + (d_c * r_side_c)[:, None] * nv_c
    spec_path_d = polyline_to_cubic_svg_path(spec_pts, closed=False, tension=0.5, corner_deg=110.0)
    if not spec_path_d:
        return []

    spec_rgb_arr = np.percentile(np.vstack(peak_rgbs), 90, axis=0)
    spec_col: RGB = (
        int(np.clip(round(spec_rgb_arr[0]), 0, 255)),
        int(np.clip(round(spec_rgb_arr[1]), 0, 255)),
        int(np.clip(round(spec_rgb_arr[2]), 0, 255)),
    )

    best_prims: list[SvgPrimitive] = []
    best_mae = base_mae

    d_err = np.abs(proj.d_norm - d_poly(proj.s))
    in_span = (proj.s >= s_start) & (proj.s <= s_end)
    d_px = d_err * proj.local_r
    spec_vec = np.array(spec_col, dtype=np.float64)

    # Test crisp narrow specular cores AND soft wider specular halos (exact closed-form opacities!)
    for core_frac in (0.13, 0.21, 0.30):
        w_core = float(np.clip(core_frac * geom.r_median, 1.3, 0.50 * geom.r_median))
        w_halo = float(np.clip(w_core * 2.4, w_core + 1.5, 1.05 * geom.r_median))

        m_halo = in_span & (d_px <= 0.52 * w_halo) & (d_px > 0.32 * w_core)
        m_core = in_span & (d_px <= 0.52 * w_core)
        if np.count_nonzero(m_core) < 4:
            continue

        if np.count_nonzero(m_halo) >= 4:
            diff_h = spec_vec[None, :] - ren_pix[m_halo]
            den_h = float(np.sum(diff_h * diff_h))
            op_halo = float(np.clip(np.sum(diff_h * res_rgb[m_halo]) / max(den_h, 1e-4), 0.0, 0.58))
        else:
            op_halo = 0.0

        ren_after_h = ren_pix[m_core] * (1.0 - op_halo) + spec_vec[None, :] * op_halo
        diff_c = spec_vec[None, :] - ren_after_h
        den_c = float(np.sum(diff_c * diff_c))
        op_core = float(np.clip(np.sum(diff_c * (proj.rgb[m_core] - ren_after_h)) / max(den_c, 1e-4), 0.0, 0.96))

        prims_try: list[SvgPrimitive] = []
        use_feathered_grad = (geom.total_bend_deg < 55.0) and (
            float(np.linalg.norm(spec_pts[-1] - spec_pts[0])) >= 4.0
        )

        def _make_spec_paint(tag_suffix: str, peak_op: float) -> SvgPaint:
            if use_feathered_grad:
                return LinearGradientSpec(
                    id=f"{region.region_id}_spec_{tag_suffix}_{int(round(core_frac * 100))}",
                    x1=float(spec_pts[0, 0]),
                    y1=float(spec_pts[0, 1]),
                    x2=float(spec_pts[-1, 0]),
                    y2=float(spec_pts[-1, 1]),
                    stops=(
                        GradientStop(0.00, spec_col, 0.0),
                        GradientStop(0.18, spec_col, round(0.85 * peak_op, 4)),
                        GradientStop(0.50, spec_col, round(peak_op, 4)),
                        GradientStop(0.82, spec_col, round(0.85 * peak_op, 4)),
                        GradientStop(1.00, spec_col, 0.0),
                    ),
                )
            return SolidPaint(spec_col, opacity=round(peak_op, 4))

        if op_halo >= 0.07:
            prims_try.append(
                SvgPrimitive(
                    tag="path",
                    attrs={"d": spec_path_d},
                    fill=None,
                    stroke=_make_spec_paint("h", op_halo),
                    stroke_width=w_halo,
                    stroke_linecap="round",
                    stroke_linejoin="round",
                    role="specular_halo",
                )
            )
        if op_core >= 0.10:
            prims_try.append(
                SvgPrimitive(
                    tag="path",
                    attrs={"d": spec_path_d},
                    fill=None,
                    stroke=_make_spec_paint("c", op_core),
                    stroke_width=w_core,
                    stroke_linecap="round",
                    stroke_linejoin="round",
                    role="specular_core",
                )
            )
        if not prims_try:
            continue

        test_cand = MaterialCandidate(
            track_id=cand.track_id,
            material_class=cand.material_class,
            min_version=cand.min_version,
            region_id=cand.region_id,
            clip_path_d=cand.clip_path_d,
            fill_rule=cand.fill_rule,
            base_fill=cand.base_fill,
            overlays=list(cand.overlays) + prims_try,
        )
        m_mae, _, _ = _eval_candidate_metrics(test_cand, region, orig_rgb)
        if m_mae < best_mae - 0.08:
            best_mae = m_mae
            best_prims = prims_try

    return best_prims


# ---------------------------------------------------------------------------
# M1 Baseline: Optimal Single Linear Gradient
# ---------------------------------------------------------------------------


def reconstruct_m1(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    geom: TubeGeometry | None = None,
    proj: TubePixelProjection | None = None,
) -> MaterialCandidate | None:
    """M1 Standard: single optimal OKLab-fitted transverse or longitudinal <linearGradient>."""
    if geom is None:
        geom = extract_tube_geometry(region)
    if geom is None:
        return None
    if proj is None:
        proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 8:
        return None

    mid_k = len(geom.spine_xy) // 2
    center = geom.spine_xy[mid_k]
    n_avg = geom.normals.mean(axis=0)
    if float(np.linalg.norm(n_avg)) < 0.2:
        n_avg = geom.normals[mid_k]
    else:
        n_avg = n_avg / float(np.linalg.norm(n_avg))

    chord = geom.spine_xy[-1] - geom.spine_xy[0]
    c_len = float(np.linalg.norm(chord))
    if c_len < 1e-3:
        chord = np.array([-n_avg[1], n_avg[0]], dtype=np.float64)
    else:
        chord = chord / c_len

    axes = [n_avg, chord]
    best_cand: MaterialCandidate | None = None
    best_mae = float("inf")
    best_de = float("inf")

    for idx_ax, ax in enumerate(axes):
        u = (proj.xs_glob - center[0]) * ax[0] + (proj.ys_glob - center[1]) * ax[1]
        u_lo, u_hi = float(np.percentile(u, 1)), float(np.percentile(u, 99))
        if u_hi - u_lo < 1.0:
            continue
        p1 = center + ax * u_lo
        p2 = center + ax * u_hi
        lg = _fit_linear_gradient_along_axis(
            f"{region.region_id}_m1_{idx_ax}",
            proj.xs_glob,
            proj.ys_glob,
            proj.rgb,
            p1,
            p2,
            n_stops=7,
            max_de_prune=0.60,
        )
        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.CURVED_VESSEL_TUBE,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=lg,
            overlays=[],
            complexity_cost=1.0,
            diagnostics={"route": "M1_linear", "axis_idx": idx_ax},
        )
        mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
        if mae < best_mae:
            best_mae, best_de, best_cand = mae, de, cand

    if best_cand is not None:
        best_cand.predicted_mae = round(best_mae, 4)
        best_cand.predicted_oklab_de = round(best_de, 4)
        best_cand.confidence = float(np.clip(1.0 - best_mae / 45.0, 0.1, 0.95))
    return best_cand


# ---------------------------------------------------------------------------
# Route A: Medial-Axis Multi-Pass Smooth Spine Ribbons + Specular Ribbon
# ---------------------------------------------------------------------------


def _build_variable_width_ribbon_path(
    geom: TubeGeometry,
    d_left: float,
    d_right: float,
    s_min: float = 0.0,
    s_max: float = 1.0,
    n_pts: int = 24,
) -> str:
    """Build a closed smooth cubic-Bezier variable-width ribbon between d_left and d_right."""
    s_vals = np.linspace(s_min, s_max, n_pts)
    k_len = len(geom.spine_xy)
    kf = s_vals * (k_len - 1)
    i0 = np.clip(np.floor(kf).astype(np.int32), 0, k_len - 2)
    fr = (kf - i0)[:, None]
    sp = geom.spine_xy[i0] * (1.0 - fr) + geom.spine_xy[i0 + 1] * fr
    nv = geom.normals[i0] * (1.0 - fr) + geom.normals[i0 + 1] * fr
    nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-8)
    tv = geom.tangents[i0] * (1.0 - fr) + geom.tangents[i0 + 1] * fr
    tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-8)
    rp = geom.r_pos[i0] * (1.0 - fr[:, 0]) + geom.r_pos[i0 + 1] * fr[:, 0]
    rn = geom.r_neg[i0] * (1.0 - fr[:, 0]) + geom.r_neg[i0 + 1] * fr[:, 0]

    if s_min <= 0.02:
        sp[0] = sp[0] - tv[0] * (0.28 * geom.r_median)
    if s_max >= 0.98:
        sp[-1] = sp[-1] + tv[-1] * (0.28 * geom.r_median)

    r_l = np.where(d_left >= 0.0, rp, rn)
    r_r = np.where(d_right >= 0.0, rp, rn)
    left_pts = sp + (d_left * np.maximum(r_l, 0.35 * geom.r_median))[:, None] * nv
    right_pts = sp + (d_right * np.maximum(r_r, 0.35 * geom.r_median))[:, None] * nv

    mid_end = 0.5 * (left_pts[-1] + right_pts[-1]) + tv[-1] * (0.35 * abs(d_right - d_left) * geom.r_median)
    mid_start = 0.5 * (left_pts[0] + right_pts[0]) - tv[0] * (0.35 * abs(d_right - d_left) * geom.r_median)

    poly = np.vstack([left_pts, mid_end[None, :], right_pts[::-1], mid_start[None, :]])
    return polyline_to_cubic_svg_path(poly, closed=True, tension=0.45, corner_deg=85.0)


def reconstruct_route_a(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M2,
    geom: TubeGeometry | None = None,
    proj: TubePixelProjection | None = None,
    fa: TubeFieldAnalysis | None = None,
) -> MaterialCandidate | None:
    """Route A: Medial-axis spine extraction + exact-level multi-pass smooth core ribbons + specular ribbon."""
    if geom is None:
        geom = extract_tube_geometry(region)
    if geom is None:
        return None
    if proj is None:
        proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 12:
        return None
    if fa is None:
        fa = analyze_tube_field(geom, proj)

    if fa.is_longitudinal_fade:
        lg = _fit_linear_gradient_along_axis(
            f"{region.region_id}_ra_long",
            proj.xs_glob,
            proj.ys_glob,
            proj.rgb,
            geom.spine_xy[0],
            geom.spine_xy[-1],
            n_stops=7,
            max_de_prune=0.55,
        )
        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.CURVED_VESSEL_TUBE,
            min_version=version,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=lg,
            overlays=[],
            complexity_cost=1.2,
            diagnostics={"route": "A_spine_ribbons_long_fallback", "bend_deg": round(geom.total_bend_deg, 1)},
        )
        mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
        cand.predicted_mae = round(mae, 4)
        cand.predicted_oklab_de = round(de, 4)
        cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.95))
        return cand

    # 1. Fit smooth 1D transverse profile P(d) in OKLab over d in [-1, 1]
    barrel = (proj.s >= 0.06) & (proj.s <= 0.94)
    if np.count_nonzero(barrel) < 20:
        barrel = np.ones(len(proj.s), dtype=bool)
    d_b = proj.d_norm[barrel]
    rgb_b = proj.rgb[barrel]
    lab_b = proj.lab[barrel]

    n_bins = 27
    edges = np.linspace(-1.0, 1.0, n_bins + 1)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    prof_lab = np.full((n_bins, 3), np.nan, dtype=np.float64)
    for i in range(n_bins):
        sel = (d_b >= edges[i]) & (d_b < edges[i + 1])
        if np.count_nonzero(sel) >= 2:
            prof_lab[i] = np.median(lab_b[sel], axis=0)
    valid = np.isfinite(prof_lab[:, 0])
    if np.count_nonzero(valid) < 3:
        return reconstruct_m1(region, orig_rgb, geom=geom, proj=proj)
    for c in range(3):
        prof_lab[:, c] = np.interp(ctrs, ctrs[valid], prof_lab[valid, c])
        prof_lab[:, c] = gaussian_filter1d(prof_lab[:, c], sigma=1.0)
    prof_rgb = oklab_to_rgb(prof_lab)
    prof_luma = rgb_luma(prof_rgb)

    # 2. Outer dark rim base fill
    rim_sel = np.abs(d_b) >= 0.78
    rim_rgb = np.median(rgb_b[rim_sel], axis=0) if np.count_nonzero(rim_sel) >= 4 else prof_rgb[0]
    base_fill: SvgPaint = SolidPaint(
        (
            int(np.clip(round(rim_rgb[0]), 0, 255)),
            int(np.clip(round(rim_rgb[1]), 0, 255)),
            int(np.clip(round(rim_rgb[2]), 0, 255)),
        )
    )

    # 3. Exact luminance-level-set nested smooth ribbons!
    # For each luminance level L_k from outer rim up to peak, find the EXACT left & right crossings
    # [d_left_k, d_right_k] on P(d) -> captures asymmetric side-lit profiles with ZERO color undershoot!
    peak_i = int(np.argmax(prof_luma))
    d_peak = float(np.clip(ctrs[peak_i], -0.78, 0.78))
    l_min = float(min(prof_luma[0], prof_luma[-1]))
    l_max = float(prof_luma[peak_i])

    n_passes = 11 if version in (EngineVersion.M3, EngineVersion.M4) else 8
    use_stroke = (geom.r_cv <= 0.14) and (abs(d_peak) <= 0.16)
    overlays: list[SvgPrimitive] = []

    n_ctrl = 4 if geom.is_straight else int(np.clip(round(geom.arc_length / max(geom.r_median * 0.85, 9.0)), 10, 24))
    s_ctrl = np.linspace(0.0, 1.0, n_ctrl)
    k_len = len(geom.spine_xy)
    kf = s_ctrl * (k_len - 1)
    i0 = np.clip(np.floor(kf).astype(np.int32), 0, k_len - 2)
    fr = (kf - i0)[:, None]
    sp_c = geom.spine_xy[i0] * (1.0 - fr) + geom.spine_xy[i0 + 1] * fr
    nv_c = geom.normals[i0] * (1.0 - fr) + geom.normals[i0 + 1] * fr
    nv_c /= np.maximum(np.linalg.norm(nv_c, axis=1, keepdims=True), 1e-8)

    # Dense evaluation grid for exact level-set crossing lookup
    d_fine = np.linspace(-1.0, 1.0, 201)
    l_fine = np.interp(d_fine, ctrs, prof_luma)
    rgb_fine = np.stack([np.interp(d_fine, ctrs, prof_rgb[:, c]) for c in range(3)], axis=-1)
    pk_f = int(np.argmax(l_fine))

    fracs = np.linspace(0.10, 0.94, n_passes)
    for pass_idx, frac in enumerate(fracs):
        target_l = l_min + float(frac) * max(l_max - l_min, 1.0)
        # Walk outward from peak on left and right until luminance drops below target_l
        li = pk_f
        while li > 0 and l_fine[li] >= target_l:
            li -= 1
        ri = pk_f
        while ri < len(d_fine) - 1 and l_fine[ri] >= target_l:
            ri += 1
        d_left = float(d_fine[li])
        d_right = float(d_fine[ri])
        if d_right - d_left < 0.04:
            continue

        # Target RGB at this level boundary (weighted mean of left/right crossing RGB -> exact match!)
        if pass_idx == n_passes - 1:
            level_rgb = rgb_fine[pk_f]
        else:
            # Sample midpoint between current crossing and next inner crossing so band center hits exact P(d)
            next_frac = float(fracs[min(pass_idx + 1, n_passes - 1)])
            mid_l = l_min + 0.5 * (float(frac) + next_frac) * max(l_max - l_min, 1.0)
            in_band = (l_fine >= target_l) & (l_fine <= mid_l + 4.0)
            if np.any(in_band):
                level_rgb = np.mean(rgb_fine[in_band], axis=0)
            else:
                level_rgb = 0.5 * (rgb_fine[li] + rgb_fine[ri])

        level_col: RGB = (
            int(np.clip(round(level_rgb[0]), 0, 255)),
            int(np.clip(round(level_rgb[1]), 0, 255)),
            int(np.clip(round(level_rgb[2]), 0, 255)),
        )
        # Opaque exact target levels across 11 thin steps eliminate color undershoot AND Mach steps!
        if use_stroke:
            d_ctr = 0.5 * (d_left + d_right)
            pts_k = sp_c + (d_ctr * geom.r_median) * nv_c
            path_d = polyline_to_cubic_svg_path(pts_k, closed=False, tension=0.5, corner_deg=110.0)
            sw = max(1.2, (d_right - d_left) * geom.r_median)
            overlays.append(
                SvgPrimitive(
                    tag="path",
                    attrs={"d": path_d},
                    fill=None,
                    stroke=SolidPaint(level_col),
                    stroke_width=sw,
                    stroke_linecap="round",
                    stroke_linejoin="round",
                    role=f"spine_ribbon_{pass_idx}",
                )
            )
        else:
            path_d = _build_variable_width_ribbon_path(geom, d_left, d_right, n_pts=n_ctrl)
            overlays.append(
                SvgPrimitive(
                    tag="path",
                    attrs={"d": path_d},
                    fill=SolidPaint(level_col),
                    role=f"var_ribbon_{pass_idx}",
                )
            )

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.CURVED_VESSEL_TUBE,
        min_version=version,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_fill,
        overlays=overlays,
        complexity_cost=1.0 + 0.30 * len(overlays),
        diagnostics={
            "route": "A_spine_ribbons",
            "mode": "stroke" if use_stroke else "variable_ribbon",
            "n_ribbons": len(overlays),
            "d_peak": round(d_peak, 3),
            "bend_deg": round(geom.total_bend_deg, 1),
        },
    )

    spec_prims = _fit_specular_ribbon_overlays(cand, geom, proj, fa, region, orig_rgb, force_check=True)
    if spec_prims:
        cand.overlays.extend(spec_prims)
        cand.diagnostics["has_specular"] = True

    mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
    cand.predicted_mae = round(mae, 4)
    cand.predicted_oklab_de = round(de, 4)
    cand.complexity_cost = 1.0 + 0.30 * len(cand.overlays)
    cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.98))
    return cand


# ---------------------------------------------------------------------------
# Route B: Curvilinear Quad-Strip Decomposition + End-Cap Radial Glows
# ---------------------------------------------------------------------------


def _choose_adaptive_quad_stations(
    geom: TubeGeometry,
    proj: TubePixelProjection,
    fa: TubeFieldAnalysis,
    n_quads: int,
) -> np.ndarray:
    """Choose `n_quads + 1` spine station indices in [0, K-1] adapting to curvature & longitudinal drift."""
    k_len = len(geom.spine_xy)
    if n_quads <= 1:
        return np.array([0, k_len - 1], dtype=np.int32)

    curv_dens = np.abs(geom.kappa) * geom.r_median
    bidx = np.clip((proj.s * (k_len - 1)).astype(np.int32), 0, k_len - 1)
    s_lab = np.zeros((k_len, 3), dtype=np.float64)
    s_cnt = np.zeros(k_len, dtype=np.float64)
    for c in range(3):
        np.add.at(s_lab[:, c], bidx, proj.lab[:, c])
    np.add.at(s_cnt, bidx, 1.0)
    valid = s_cnt > 0
    if np.count_nonzero(valid) >= 3:
        ks = np.arange(k_len, dtype=np.float64)
        for c in range(3):
            s_lab[valid, c] /= s_cnt[valid]
            s_lab[:, c] = np.interp(ks, ks[valid], s_lab[valid, c])
            s_lab[:, c] = gaussian_filter1d(s_lab[:, c], sigma=2.0)
        dlab = np.linalg.norm(np.gradient(s_lab, axis=0), axis=1) * 100.0
    else:
        dlab = np.zeros(k_len, dtype=np.float64)

    dens = 1.0 + 3.5 * curv_dens + 0.30 * dlab
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[:-1] + dens[1:]))])
    cdf /= max(float(cdf[-1]), 1e-8)
    targets = np.linspace(0.0, 1.0, n_quads + 1)
    idx_f = np.interp(targets, cdf, np.arange(k_len, dtype=np.float64))
    idx = np.round(idx_f).astype(np.int32)
    idx[0] = 0
    idx[-1] = k_len - 1
    for i in range(1, len(idx) - 1):
        idx[i] = max(idx[i], idx[i - 1] + 1)
    for i in range(len(idx) - 2, 0, -1):
        idx[i] = min(idx[i], idx[i + 1] - 1)
    return np.unique(idx)


def reconstruct_route_b(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    geom: TubeGeometry | None = None,
    proj: TubePixelProjection | None = None,
    fa: TubeFieldAnalysis | None = None,
    pixel_weight_mask: np.ndarray | None = None,
    force_wide_sigma: bool = False,
    add_endcaps: bool = True,
) -> MaterialCandidate | None:
    """Route B: Curvilinear quad-strip decomposition along smoothed cubic spine.

    Supports BOTH:
      1. C0-continuous tangent-aligned longitudinal quad strips (curved fade arrows)
      2. Orthogonal transverse 3D cylindrical quad strips + seam-free end-cap radial glows
         (collapsing cleanly to 1 gradient for straight cylinders/pills!).
    """
    if geom is None:
        geom = extract_tube_geometry(region)
    if geom is None:
        return None
    if proj is None:
        proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 12:
        return None
    if fa is None:
        fa = analyze_tube_field(geom, proj)

    k_len = len(geom.spine_xy)
    max_quads = 26 if version in (EngineVersion.M4, EngineVersion.M5) else 22

    # --- MODE B1: Curved Longitudinal Fade-In Arrow / Ribbon (Strict C0 Continuous!) ---
    if fa.is_longitudinal_fade:
        if geom.is_straight or geom.total_bend_deg < 10.0:
            lg = _fit_linear_gradient_along_axis(
                f"{region.region_id}_rb_slong",
                proj.xs_glob,
                proj.ys_glob,
                proj.rgb,
                geom.spine_xy[0],
                geom.spine_xy[-1],
                n_stops=7,
                max_de_prune=0.45,
            )
            cand = MaterialCandidate(
                track_id=TRACK_ID,
                material_class=MaterialClass.CURVED_VESSEL_TUBE,
                min_version=version,
                region_id=region.region_id,
                clip_path_d=region.path_d,
                fill_rule=region.fill_rule,
                base_fill=lg,
                overlays=[],
                complexity_cost=1.0,
                diagnostics={"route": "B_quad_strip_straight_long", "n_quads": 1},
            )
            mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
            cand.predicted_mae = round(mae, 4)
            cand.predicted_oklab_de = round(de, 4)
            cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.98))
            return cand

        n_knots = 12
        offs_g = adaptive_knot_offsets(proj.s, proj.rgb, n_stops=n_knots)
        stops_g = fit_stops_lsq(proj.s, proj.rgb, offs_g, ridge=8e-3, smooth_reg=3e-2, suppress_dips=True)
        g_offs = np.array([st.offset for st in stops_g], dtype=np.float64)
        g_cols = np.array([st.color for st in stops_g], dtype=np.float64)

        def eval_c_long(sv: float) -> RGB:
            sv_c = float(np.clip(sv, 0.0, 1.0))
            return (
                int(np.clip(round(float(np.interp(sv_c, g_offs, g_cols[:, 0]))), 0, 255)),
                int(np.clip(round(float(np.interp(sv_c, g_offs, g_cols[:, 1]))), 0, 255)),
                int(np.clip(round(float(np.interp(sv_c, g_offs, g_cols[:, 2]))), 0, 255)),
            )

        n_q = int(np.clip(math.ceil(geom.total_bend_deg / 8.5), 6, min(16, max_quads)))
        stations = _choose_adaptive_quad_stations(geom, proj, fa, n_q)

        base_lg = _fit_linear_gradient_along_axis(
            f"{region.region_id}_rb_lbase",
            proj.xs_glob,
            proj.ys_glob,
            proj.rgb,
            geom.spine_xy[0],
            geom.spine_xy[-1],
            n_stops=6,
            max_de_prune=0.65,
        )
        overlays: list[SvgPrimitive] = []
        for qi in range(len(stations) - 1):
            ia, ib = int(stations[qi]), int(stations[qi + 1])
            sa, sb = float(geom.s_grid[ia]), float(geom.s_grid[ib])
            underlap = 1.0 if qi < len(stations) - 2 else 0.0
            quad = _build_quad_corners(geom, ia, ib, underlap_px=underlap, overhang=1.60)
            pa, pb = geom.spine_xy[ia], geom.spine_xy[ib]
            q_stops = (
                GradientStop(0.0, eval_c_long(sa)),
                GradientStop(0.5, eval_c_long(0.5 * (sa + sb))),
                GradientStop(1.0, eval_c_long(sb)),
            )
            q_stops = simplify_stops(q_stops, max_de_err=0.30, min_stops=2)
            lg_q = LinearGradientSpec(
                id=f"{region.region_id}_rblq_{qi}",
                x1=float(pa[0]),
                y1=float(pa[1]),
                x2=float(pb[0]),
                y2=float(pb[1]),
                stops=q_stops,
            )
            overlays.append(
                SvgPrimitive(
                    tag="polygon",
                    attrs={"points": _quad_to_svg_points(quad)},
                    fill=lg_q,
                    role=f"long_quad_{qi}",
                )
            )

        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.CURVED_VESSEL_TUBE,
            min_version=version,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=base_lg,
            overlays=overlays,
            complexity_cost=1.0 + 0.40 * len(overlays),
            diagnostics={
                "route": "B_quad_strip_curved_long",
                "n_quads": len(overlays),
                "bend_deg": round(geom.total_bend_deg, 1),
            },
        )
        mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
        cand.predicted_mae = round(mae, 4)
        cand.predicted_oklab_de = round(de, 4)
        cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.99))
        return cand

    # --- MODE B2: Transverse 3D Cylindrical Tube (Straight OR Curved) ---
    base_weights = np.ones(len(proj.s), dtype=np.float64)
    if pixel_weight_mask is not None and len(pixel_weight_mask) == len(proj.s):
        base_weights = np.where(pixel_weight_mask, 1.0, 0.02)

    # Straight cylinder / pill half -> 1 single razor-clean orthogonal gradient (+ seam-free end-caps)!
    if geom.is_straight and (geom.shaft_r_cv < 0.22):
        mid_k = k_len // 2
        ctr = geom.spine_xy[mid_k]
        nv = geom.normals[mid_k]
        bw_arr = base_weights * np.where((proj.s >= 0.08) & (proj.s <= 0.92), 1.0, 0.25)
        u_n = (proj.xs_glob - ctr[0]) * nv[0] + (proj.ys_glob - ctr[1]) * nv[1]
        u_lo = float(np.percentile(u_n, 0.5))
        u_hi = float(np.percentile(u_n, 99.5))
        p1 = ctr + nv * u_lo
        p2 = ctr + nv * u_hi
        lg = _fit_linear_gradient_along_axis(
            f"{region.region_id}_rb_strans",
            proj.xs_glob,
            proj.ys_glob,
            proj.rgb,
            p1,
            p2,
            weights=bw_arr,
            n_stops=9,
            max_de_prune=0.40,
            ridge=6e-3,
            smooth_reg=1.2e-2,
        )
        cand = MaterialCandidate(
            track_id=TRACK_ID,
            material_class=MaterialClass.CURVED_VESSEL_TUBE,
            min_version=version,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=lg,
            overlays=[],
            complexity_cost=1.0,
            diagnostics={"route": "B_quad_strip_straight_cyl", "n_quads": 1, "bend_deg": round(geom.total_bend_deg, 1)},
        )
        if add_endcaps:
            caps = _fit_endcap_radial_overlays(cand, geom, proj, region, orig_rgb)
            if caps:
                cand.overlays.extend(caps)
                cand.diagnostics["n_endcaps"] = len(caps)
        mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
        cand.predicted_mae = round(mae, 4)
        cand.predicted_oklab_de = round(de, 4)
        cand.complexity_cost = 1.0 + 0.45 * len(cand.overlays)
        cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.99))
        return cand

    # Curved 3D tube -> curvature-adapted curvilinear transverse quad strip
    est_n = max(
        int(math.ceil(geom.total_bend_deg / 7.5)),
        int(math.ceil(geom.arc_length / max(1.45 * geom.r_median, 12.0))),
    )
    n_q = int(np.clip(est_n, 8, max_quads))
    stations = _choose_adaptive_quad_stations(geom, proj, fa, n_q)

    # Share exact smooth global profile ONLY when explicitly excluding cristae bands (Route C organelles)
    # Otherwise use smooth Gaussian arc-length pooling so tapering vessels & subtle lighting stay razor-accurate!
    use_shared_profile = force_wide_sigma
    sigma_s = 0.28 if force_wide_sigma else max(0.14, min(0.24, 1.8 / max(n_q, 1)))

    m1_base = reconstruct_m1(region, orig_rgb, geom=geom, proj=proj)
    base_fill = m1_base.base_fill if m1_base is not None else SolidPaint((128, 128, 128))

    overlays = []
    barrel_w = base_weights * np.where((proj.s >= 0.08) & (proj.s <= 0.92), 1.0, 0.20)
    t_glob = 0.5 * (proj.d_norm + 1.0)
    sel_g = barrel_w > 0.05
    glob_offs = adaptive_knot_offsets(
        t_glob[sel_g] if np.count_nonzero(sel_g) >= 12 else t_glob,
        proj.rgb[sel_g] if np.count_nonzero(sel_g) >= 12 else proj.rgb,
        n_stops=9,
    )
    glob_stops = fit_stops_lsq(t_glob, proj.rgb, glob_offs, weights=barrel_w, ridge=8e-3, smooth_reg=1.6e-2)
    glob_stops = simplify_stops(glob_stops, max_de_err=0.42, min_stops=3)

    # Smooth local radii along interior while preventing premature clamping at rounded cap end-quads!
    r_neg_sm = gaussian_filter1d(geom.r_neg, sigma=1.4)
    r_pos_sm = gaussian_filter1d(geom.r_pos, sigma=1.4)

    for qi in range(len(stations) - 1):
        ia, ib = int(stations[qi]), int(stations[qi + 1])
        imid = (ia + ib) // 2
        s_mid = float(geom.s_grid[imid])
        underlap = 1.0 if qi < len(stations) - 2 else 0.0
        quad = _build_quad_corners(geom, ia, ib, underlap_px=underlap, overhang=1.48)

        # Half-sagitta center cuts curved-arc gradient offset error in half!
        pa_s, pb_s = geom.spine_xy[ia], geom.spine_xy[ib]
        p_ref = 0.5 * geom.spine_xy[imid] + 0.25 * (pa_s + pb_s)
        nv = geom.normals[imid]

        # On first/last end-cap quads, use the quad's barrel-side max radius so the gradient NEVER clamps prematurely!
        if qi == 0 or qi == len(stations) - 2:
            rn = max(float(np.max(r_neg_sm[ia : ib + 1])), 0.78 * geom.r_median)
            rp = max(float(np.max(r_pos_sm[ia : ib + 1])), 0.78 * geom.r_median)
        else:
            rn = max(float(r_neg_sm[imid]), 0.45 * geom.r_median)
            rp = max(float(r_pos_sm[imid]), 0.45 * geom.r_median)
        p1 = p_ref - nv * rn
        p2 = p_ref + nv * rp

        if use_shared_profile:
            q_stops = glob_stops
        else:
            w_s = np.exp(-0.5 * ((proj.s - s_mid) / sigma_s) ** 2) * base_weights
            if 0.14 < s_mid < 0.86:
                w_s *= np.where((proj.s >= 0.06) & (proj.s <= 0.94), 1.0, 0.20)
            if float(np.sum(w_s)) < 14.0:
                q_stops = glob_stops
            else:
                sel = w_s > 0.02 * float(w_s.max())
                offs_q = adaptive_knot_offsets(t_glob[sel], proj.rgb[sel], n_stops=9)
                q_stops = fit_stops_lsq(
                    t_glob,
                    proj.rgb,
                    offs_q,
                    weights=w_s,
                    ridge=1e-2,
                    smooth_reg=2.0e-2,
                    suppress_dips=True,
                )
                q_stops = simplify_stops(q_stops, max_de_err=0.45, min_stops=3)

        lg_q = LinearGradientSpec(
            id=f"{region.region_id}_rbtq_{qi}",
            x1=float(p1[0]),
            y1=float(p1[1]),
            x2=float(p2[0]),
            y2=float(p2[1]),
            stops=q_stops,
        )
        overlays.append(
            SvgPrimitive(
                tag="polygon",
                attrs={"points": _quad_to_svg_points(quad)},
                fill=lg_q,
                role=f"trans_quad_{qi}",
            )
        )

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=MaterialClass.CURVED_VESSEL_TUBE,
        min_version=version,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_fill,
        overlays=overlays,
        complexity_cost=1.0 + 0.40 * len(overlays),
        diagnostics={
            "route": "B_quad_strip_transverse",
            "n_quads": len(overlays),
            "shared_profile": use_shared_profile,
            "bend_deg": round(geom.total_bend_deg, 1),
        },
    )

    if add_endcaps:
        caps = _fit_endcap_radial_overlays(cand, geom, proj, region, orig_rgb)
        if caps:
            cand.overlays.extend(caps)
            cand.diagnostics["n_endcaps"] = len(caps)

    mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
    cand.predicted_mae = round(mae, 4)
    cand.predicted_oklab_de = round(de, 4)
    cand.complexity_cost = 1.0 + 0.40 * len(cand.overlays)
    cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.99))
    return cand


# ---------------------------------------------------------------------------
# Route C: Hybrid Tube-plus-Organelle-Ribbons (Cristae + Specular + Endcaps)
# ---------------------------------------------------------------------------


def _build_cristae_overlays(
    cand: MaterialCandidate,
    geom: TubeGeometry,
    proj: TubePixelProjection,
    bands: list[CristaBand],
    region: MaterialRegion,
    orig_rgb: np.ndarray,
) -> list[SvgPrimitive]:
    """Synthesize soft `stop-opacity` transverse/oblique shadow bands (mitochondrial cristae)."""
    if not bands:
        return []
    base_mae, _, ren = _eval_candidate_metrics(cand, region, orig_rgb)
    ren_pix = ren[proj.ys_loc, proj.xs_loc]
    k_len = len(geom.spine_xy)
    aspect_ratio = geom.r_median / max(geom.arc_length, 1.0)

    crista_prims: list[SvgPrimitive] = []
    for bi, b in enumerate(bands):
        s_shift = proj.s + math.tan(b.tilt_rad) * proj.d_norm * aspect_ratio
        u = (s_shift - b.s_center) / max(b.s_half_width * 1.45, 0.01)
        in_band = (np.abs(u) <= 1.0) & (np.abs(proj.d_norm) <= 0.88)
        if np.count_nonzero(in_band) < 6:
            continue

        # Exclude bright specular ridge pixels so white highlight OVER cristae doesn't wash out crista contrast!
        l_res = rgb_luma(proj.rgb[in_band]) - rgb_luma(ren_pix[in_band])
        dark_in = l_res < 4.0
        if np.count_nonzero(dark_in) < 4:
            continue

        u_b = u[in_band][dark_in]
        orig_b = proj.rgb[in_band][dark_in]
        ren_b = ren_pix[in_band][dark_in]

        bell = np.clip(1.0 - (u_b ** 2), 0.0, 1.0) ** 1.15
        core_m = np.abs(u_b) <= 0.50
        c_vec = np.percentile(orig_b[core_m], 20, axis=0) if np.count_nonzero(core_m) >= 3 else np.array(b.target_rgb, dtype=np.float64)
        diff = (c_vec[None, :] - ren_b) * bell[:, None]
        denom = float(np.sum(diff * diff))
        if denom < 1e-4:
            continue
        alpha_opt = float(np.clip(np.sum(diff * (orig_b - ren_b)) / denom, 0.0, 0.86))
        if alpha_opt < 0.14:
            continue

        col_c: RGB = (
            int(np.clip(round(c_vec[0]), 0, 255)),
            int(np.clip(round(c_vec[1]), 0, 255)),
            int(np.clip(round(c_vec[2]), 0, 255)),
        )

        kc = int(np.clip(round(b.s_center * (k_len - 1)), 1, k_len - 2))
        pc = geom.spine_xy[kc]
        tc = geom.tangents[kc]
        nc = geom.normals[kc]
        ct, st = math.cos(b.tilt_rad), math.sin(b.tilt_rad)
        n_ob = nc * ct - tc * st
        t_ob = tc * ct + nc * st

        hw_px = max(1.8, b.s_half_width * 1.45 * geom.arc_length)
        r_ext_p = max(geom.r_pos[kc] * 1.28, geom.r_median * 1.18)
        r_ext_n = max(geom.r_neg[kc] * 1.28, geom.r_median * 1.18)

        p_left = pc - t_ob * hw_px
        p_right = pc + t_ob * hw_px
        poly = np.array(
            [
                p_left - n_ob * r_ext_n,
                p_right - n_ob * r_ext_n,
                p_right + n_ob * r_ext_p,
                p_left + n_ob * r_ext_p,
            ],
            dtype=np.float64,
        )
        lg_b = LinearGradientSpec(
            id=f"{region.region_id}_crista_{bi}",
            x1=float(p_left[0]),
            y1=float(p_left[1]),
            x2=float(p_right[0]),
            y2=float(p_right[1]),
            stops=(
                GradientStop(0.00, col_c, 0.0),
                GradientStop(0.22, col_c, round(0.70 * alpha_opt, 4)),
                GradientStop(0.50, col_c, round(alpha_opt, 4)),
                GradientStop(0.78, col_c, round(0.70 * alpha_opt, 4)),
                GradientStop(1.00, col_c, 0.0),
            ),
        )
        crista_prims.append(
            SvgPrimitive(
                tag="polygon",
                attrs={"points": _quad_to_svg_points(poly)},
                fill=lg_b,
                role=f"crista_band_{bi}",
            )
        )

    if not crista_prims:
        return []

    test_cand = MaterialCandidate(
        track_id=cand.track_id,
        material_class=cand.material_class,
        min_version=cand.min_version,
        region_id=cand.region_id,
        clip_path_d=cand.clip_path_d,
        fill_rule=cand.fill_rule,
        base_fill=cand.base_fill,
        overlays=list(cand.overlays) + crista_prims,
    )
    new_mae, _, _ = _eval_candidate_metrics(test_cand, region, orig_rgb)
    if new_mae < base_mae - 0.15:
        return crista_prims
    return []


def reconstruct_route_c(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    geom: TubeGeometry | None = None,
    proj: TubePixelProjection | None = None,
    fa: TubeFieldAnalysis | None = None,
) -> MaterialCandidate | None:
    """Route C: Hybrid 4-layer Tube-plus-Organelle-Ribbons reconstruction.

    Layer 1: Cristae- & specular-excluded smooth curved base volume
    Layer 2: Seam-free hemispherical end-cap <radialGradient> shading
    Layer 3: Soft `stop-opacity` transverse/oblique interior shadow bands (cristae)
    Layer 4: Unbroken dual-pass smooth cubic-Bezier specular highlight ribbon ON TOP!
    """
    if geom is None:
        geom = extract_tube_geometry(region)
    if geom is None:
        return None
    if proj is None:
        proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 12:
        return None
    if fa is None:
        fa = analyze_tube_field(geom, proj)

    if fa.is_longitudinal_fade:
        cand = reconstruct_route_b(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa, add_endcaps=False)
        if cand is not None:
            cand.diagnostics["route"] = "C_hybrid_long_fade"
        return cand

    has_cristae = len(fa.cristae_bands) > 0
    aspect_ratio = geom.r_median / max(geom.arc_length, 1.0)

    body_mask = np.ones(len(proj.s), dtype=bool)
    if has_cristae:
        for b in fa.cristae_bands:
            s_shift = proj.s + math.tan(b.tilt_rad) * proj.d_norm * aspect_ratio
            body_mask &= np.abs(s_shift - b.s_center) > (1.20 * b.s_half_width)
        if np.count_nonzero(body_mask) < max(24, int(0.16 * len(proj.s))):
            body_mask = np.ones(len(proj.s), dtype=bool)
            has_cristae = False

    # When cristae exist alongside a bright specular ridge, exclude the crisp specular core from the base
    # so the pure-green/colored body + dark cristae sit cleanly UNDERNEATH the continuous bright specular ribbon!
    if has_cristae and fa.has_specular_ridge:
        l_p82 = float(np.percentile(proj.luma, 82))
        spec_core = (proj.luma >= l_p82) & (np.abs(proj.d_norm - fa.spec_d_median) <= 0.26)
        if np.count_nonzero(body_mask & (~spec_core)) >= max(24, int(0.16 * len(proj.s))):
            body_mask = body_mask & (~spec_core)

    cand = reconstruct_route_b(
        region,
        orig_rgb,
        version=version,
        geom=geom,
        proj=proj,
        fa=fa,
        pixel_weight_mask=body_mask if has_cristae else None,
        force_wide_sigma=has_cristae,
        add_endcaps=True,
    )
    if cand is None:
        return None
    cand.diagnostics["route"] = "C_hybrid_organelle"
    cand.diagnostics["n_base_overlays"] = len(cand.overlays)

    if has_cristae:
        crista_prims = _build_cristae_overlays(cand, geom, proj, fa.cristae_bands, region, orig_rgb)
        if crista_prims:
            cand.overlays.extend(crista_prims)
            cand.diagnostics["n_cristae"] = len(crista_prims)

    spec_prims = _fit_specular_ribbon_overlays(
        cand,
        geom,
        proj,
        fa,
        region,
        orig_rgb,
        force_check=(has_cristae or fa.has_specular_ridge),
    )
    if spec_prims:
        cand.overlays.extend(spec_prims)
        cand.diagnostics["n_specular_passes"] = len(spec_prims)

    mae, de, _ = _eval_candidate_metrics(cand, region, orig_rgb)
    cand.predicted_mae = round(mae, 4)
    cand.predicted_oklab_de = round(de, 4)
    cand.complexity_cost = 1.0 + 0.40 * len(cand.overlays)
    cand.confidence = float(np.clip(1.0 - mae / 45.0, 0.1, 0.99))
    return cand


# ---------------------------------------------------------------------------
# Public Track Contract: reconstruct
# ---------------------------------------------------------------------------


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    route: Literal["auto", "A", "B", "C"] = "auto",
) -> MaterialCandidate | None:
    """Reconstruct pure SVG 1.1 tubular / curved-vessel / organelle material for `region`."""
    geom = extract_tube_geometry(region)
    if geom is None:
        return None
    proj = project_pixels_to_tube(geom, region, orig_rgb, use_pure=True)
    if len(proj.s) < 10:
        return None
    fa = analyze_tube_field(geom, proj)

    if route == "A":
        return reconstruct_route_a(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)
    if route == "B":
        return reconstruct_route_b(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)
    if route == "C":
        return reconstruct_route_c(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)

    if version == EngineVersion.M1:
        return reconstruct_m1(region, orig_rgb, geom=geom, proj=proj)

    if version == EngineVersion.M2:
        if fa.is_longitudinal_fade and geom.total_bend_deg >= 12.0:
            return reconstruct_route_b(region, orig_rgb, version=EngineVersion.M2, geom=geom, proj=proj, fa=fa, add_endcaps=False)
        return reconstruct_route_a(region, orig_rgb, version=EngineVersion.M2, geom=geom, proj=proj, fa=fa)

    cand_c = reconstruct_route_c(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)
    if fa.is_longitudinal_fade:
        return cand_c

    cand_b = reconstruct_route_b(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)
    candidates = [c for c in (cand_c, cand_b) if c is not None]
    if not candidates:
        return reconstruct_route_a(region, orig_rgb, version=version, geom=geom, proj=proj, fa=fa)

    def _obj(c: MaterialCandidate) -> float:
        mae = c.predicted_mae if c.predicted_mae is not None else 999.0
        return mae + 0.06 * c.complexity_cost

    best = min(candidates, key=_obj)
    m1 = reconstruct_m1(region, orig_rgb, geom=geom, proj=proj)
    if m1 is not None and m1.predicted_mae is not None and best.predicted_mae is not None:
        if m1.predicted_mae <= best.predicted_mae + 0.15:
            return m1
    return best


# ---------------------------------------------------------------------------
# Cross-Region Unification: reconstruct_scene_objects
# ---------------------------------------------------------------------------


def _bbox_expanded_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 3) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _regions_touch(ra: MaterialRegion, rb: MaterialRegion, dilate_px: int = 2) -> bool:
    """Exact local-window mask adjacency test with small dilation tolerance."""
    if not _bbox_expanded_intersects(ra.bbox, rb.bbox, pad=dilate_px + 1):
        return False
    x0 = min(ra.bbox[0], rb.bbox[0])
    y0 = min(ra.bbox[1], rb.bbox[1])
    x1 = max(ra.bbox[2], rb.bbox[2])
    y1 = max(ra.bbox[3], rb.bbox[3])
    ix0 = max(x0, max(ra.bbox[0], rb.bbox[0]) - dilate_px - 1)
    iy0 = max(y0, max(ra.bbox[1], rb.bbox[1]) - dilate_px - 1)
    ix1 = min(x1, min(ra.bbox[2], rb.bbox[2]) + dilate_px + 1)
    iy1 = min(y1, min(ra.bbox[3], rb.bbox[3]) + dilate_px + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    wh, ww = iy1 - iy0, ix1 - ix0
    ma = np.zeros((wh, ww), dtype=np.uint8)
    mb = np.zeros((wh, ww), dtype=np.uint8)

    def _blit(dst: np.ndarray, reg: MaterialRegion) -> None:
        bx0, by0, bx1, by1 = reg.bbox
        sx0, sy0 = max(bx0, ix0), max(by0, iy0)
        sx1, sy1 = min(bx1, ix1), min(by1, iy1)
        if sx1 > sx0 and sy1 > sy0:
            dst[sy0 - iy0 : sy1 - iy0, sx0 - ix0 : sx1 - ix0] = reg.mask[sy0 - by0 : sy1 - by0, sx0 - bx0 : sx1 - bx0].astype(np.uint8)

    _blit(ma, ra)
    _blit(mb, rb)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        ma = cv2.dilate(ma, k, iterations=1)
    return bool(np.any((ma > 0) & (mb > 0)))


def _hue_angle_deg(a: float, b: float) -> float:
    return math.degrees(math.atan2(b, a))


def _hue_diff_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _merge_region_cluster(
    cluster: list[MaterialRegion],
    orig_rgb: np.ndarray,
    close_gap_px: int = 1,
    cluster_tag: str = "tube",
) -> MaterialRegion | None:
    """Build a unified MaterialRegion with smooth closed cubic-Bezier silhouette from constituent regions."""
    x0 = min(r.bbox[0] for r in cluster)
    y0 = min(r.bbox[1] for r in cluster)
    x1 = max(r.bbox[2] for r in cluster)
    y1 = max(r.bbox[3] for r in cluster)
    bh, bw = y1 - y0, x1 - x0
    if bh < 4 or bw < 4:
        return None
    union = np.zeros((bh, bw), dtype=np.uint8)
    for r in cluster:
        rx0, ry0, rx1, ry1 = r.bbox
        union[ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] |= r.mask.astype(np.uint8)

    if close_gap_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_gap_px + 1, 2 * close_gap_px + 1))
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, k)

    n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    if n_cc <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_cc = int(np.argmax(areas)) + 1
    if float(areas[best_cc - 1]) / max(float(np.sum(areas)), 1.0) < 0.92:
        return None
    mask_u = cc_labels == best_cc
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pure_u = cv2.erode(mask_u.astype(np.uint8), k_er, iterations=1) > 0
    if np.count_nonzero(pure_u) < 16:
        pure_u = mask_u.copy()

    path_d = mask_to_smooth_svg_path(mask_u, offset_xy=(float(x0), float(y0)), simplify_eps=1.0)
    if not path_d:
        return None
    cnts, _ = cv2.findContours(mask_u.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in cnts))

    ids = [r.region_id for r in cluster]
    return MaterialRegion(
        region_id=f"T02_{cluster_tag}_{ids[0]}",
        z_index=min(r.z_index for r in cluster),
        path_d=path_d,
        bbox=(x0, y0, x1, y1),
        mask=mask_u,
        pure_mask=pure_u,
        area=int(np.count_nonzero(mask_u)),
        perimeter=perim,
        fill_rule="nonzero",
        source_region_ids=ids,
    )


def _cluster_flat_mae(cluster: list[MaterialRegion], orig_rgb: np.ndarray) -> float:
    """Baseline MAE if each fragmented region were rendered as its mean solid color."""
    tot_err = 0.0
    tot_px = 0
    for r in cluster:
        x0, y0, x1, y1 = r.bbox
        pix = orig_rgb[y0:y1, x0:x1][r.mask].astype(np.float64)
        if len(pix) == 0:
            continue
        mean_c = np.mean(pix, axis=0)
        tot_err += float(np.sum(np.abs(pix - mean_c[None, :])))
        tot_px += len(pix) * 3
    return tot_err / max(tot_px, 1)


def reconstruct_scene_objects(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
) -> list[MaterialCandidate]:
    """Detect & unify cross-region fragmented curved tubes:

      1. Highlight-split vessel halves: parallel same-hue slender dark halves
         separated by (or flanking) a brighter specular highlight strip.
      2. Multi-patch curved organelles: contiguous same-hue-family transverse
         patches + embedded bright highlight shards (e.g. fragmented green
         mitochondria with cristae) whose union forms ONE clean curved tube.
    """
    if len(regions) < 2:
        return []

    h_img, w_img = orig_rgb.shape[:2]
    canvas_area = max(h_img * w_img, 1)

    elig: list[MaterialRegion] = []
    stats: dict[str, dict[str, Any]] = {}
    for r in regions:
        if r.is_stroke_or_text or r.area < 12:
            continue
        if r.is_background_touching and r.area > 0.16 * canvas_area:
            continue
        x0, y0, x1, y1 = r.bbox
        m = r.pure_mask if np.count_nonzero(r.pure_mask) >= 6 else r.mask
        pix = orig_rgb[y0:y1, x0:x1][m].astype(np.float64)
        if len(pix) < 6:
            continue
        lab = rgb_to_oklab(pix)
        m_lab = np.median(lab, axis=0)
        chroma = float(math.hypot(m_lab[1], m_lab[2]))
        hue = _hue_angle_deg(float(m_lab[1]), float(m_lab[2]))
        elig.append(r)
        stats[r.region_id] = {
            "L": float(m_lab[0]),
            "a": float(m_lab[1]),
            "b": float(m_lab[2]),
            "chroma": chroma,
            "hue": hue,
        }

    if len(elig) < 2:
        return []

    adj: dict[str, set[str]] = {r.region_id: set() for r in elig}
    by_id: dict[str, MaterialRegion] = {r.region_id: r for r in elig}
    n_e = len(elig)
    for i in range(n_e):
        for j in range(i + 1, n_e):
            if _regions_touch(elig[i], elig[j], dilate_px=2):
                adj[elig[i].region_id].add(elig[j].region_id)
                adj[elig[j].region_id].add(elig[i].region_id)

    # Unified Highlight-Bridged Connected-Component Clustering:
    # Collects BOTH highlight-split vessel halves (2 chromatic flanks + bright highlight bridge)
    # AND multi-patch curved organelles (e.g. 4..20 green mitochondrion body/cristae/highlight patches)
    # in ONE pass without greedy pairwise fragmentation!
    consumed: set[str] = set()
    results: list[MaterialCandidate] = []

    # Sort seeds largest-first for deterministic traversal
    seed_order = sorted(
        [r.region_id for r in elig if stats[r.region_id]["chroma"] >= 0.042],
        key=lambda rid: by_id[rid].area,
        reverse=True,
    )

    for sid in seed_order:
        if sid in consumed:
            continue
        seed_hue = stats[sid]["hue"]

        def _is_compatible_highlight(hid: str, ref_L: float, ref_hue: float) -> bool:
            sh = stats[hid]
            # Bright desaturated/tinted highlight strip or shard
            if sh["L"] <= ref_L + 0.04:
                return False
            return (sh["chroma"] <= 0.115) or (_hue_diff_deg(sh["hue"], ref_hue) <= 42.0)

        # BFS expanding through:
        # (a) directly adjacent same-hue chromatic patches (hue_diff <= 38 deg), AND
        # (b) bright highlight strips/islands bridging two same-hue chromatic patches!
        comp_chrom: list[str] = [sid]
        comp_hi: list[str] = []
        in_comp: set[str] = {sid}
        q = deque([sid])

        while q:
            u = q.popleft()
            su = stats[u]
            for v in adj[u]:
                if v in consumed or v in in_comp:
                    continue
                sv = stats[v]
                if sv["chroma"] >= 0.038 and _hue_diff_deg(sv["hue"], seed_hue) <= 38.0:
                    in_comp.add(v)
                    comp_chrom.append(v)
                    q.append(v)
                elif _is_compatible_highlight(v, su["L"], seed_hue):
                    # Check if highlight `v` bridges to another same-hue chromatic patch OR is an embedded shard
                    other_chrom = [
                        w for w in adj[v]
                        if w != u and w not in consumed
                        and stats[w]["chroma"] >= 0.038
                        and _hue_diff_deg(stats[w]["hue"], seed_hue) <= 38.0
                    ]
                    if other_chrom or by_id[v].area <= 0.55 * max(by_id[u].area, 1):
                        in_comp.add(v)
                        comp_hi.append(v)
                        for w in other_chrom:
                            if w not in in_comp:
                                in_comp.add(w)
                                comp_chrom.append(w)
                                q.append(w)

        # Also attach any remaining small bright highlight shards touching >= 1 chromatic member of the final cluster
        comp_L_med = float(np.median([stats[cid]["L"] for cid in comp_chrom]))
        comp_area_tot = sum(by_id[cid].area for cid in comp_chrom)
        for u in list(comp_chrom):
            for v in adj[u]:
                if v in consumed or v in in_comp:
                    continue
                if _is_compatible_highlight(v, comp_L_med, seed_hue) and by_id[v].area <= 0.55 * comp_area_tot:
                    in_comp.add(v)
                    comp_hi.append(v)

        full_ids = comp_chrom + comp_hi
        if len(full_ids) < 2:
            continue

        # Classify unification mode: highlight-split vessel (2-3 parallel flanking pieces with a bright ridge)
        # vs multi-patch curved organelle (e.g., 4+ fragmented mitochondrion body/cristae/highlight patches)
        ls_comp = sorted([stats[cid]["L"] for cid in full_ids])
        has_bright_ridge_piece = (len(comp_hi) >= 1) or (len(full_ids) == 3 and (ls_comp[-1] - ls_comp[1]) >= 0.08)
        is_split_vessel = (len(full_ids) <= 3 and has_bright_ridge_piece) or (len(full_ids) == 2 and len(comp_chrom) == 2)
        if len(comp_chrom) == 2 and len(comp_hi) == 0:
            # For 2 directly-touching chromatic patches without a highlight bridge, require tube-like halves
            ga = extract_tube_geometry(by_id[comp_chrom[0]], n_stations=32)
            gb = extract_tube_geometry(by_id[comp_chrom[1]], n_stations=32)
            if ga is None or gb is None or (min(ga.elongation, gb.elongation) < 1.3 and max(ga.elongation, gb.elongation) < 2.2):
                continue

        cluster_regs = [by_id[cid] for cid in full_ids]
        tag = "vessel_unified" if is_split_vessel else "organelle_unified"
        merged = _merge_region_cluster(cluster_regs, orig_rgb, close_gap_px=1, cluster_tag=tag)
        if merged is None:
            continue

        geom_u = extract_tube_geometry(merged, n_stations=64)
        if geom_u is None:
            continue
        # Strict tubular / bean silhouette gate so unrelated touching blobs NEVER merge!
        if geom_u.elongation < 1.55 or geom_u.shaft_r_cv > 0.38 or geom_u.compactness < 0.55 or geom_u.compactness > 1.28:
            continue

        sc_u = score_region(merged, orig_rgb, context=context)
        if sc_u < 0.55:
            continue

        proj_u = project_pixels_to_tube(geom_u, merged, orig_rgb, use_pure=True)
        fa_u = analyze_tube_field(geom_u, proj_u)
        if (not fa_u.is_longitudinal_fade) and fa_u.limb_darkening < 5.0 and fa_u.r2_trans < 0.42:
            continue

        cand = reconstruct(merged, orig_rgb, version=version, context=context)
        if cand is None or cand.predicted_mae is None or cand.predicted_oklab_de is None:
            continue

        flat_cluster_mae = _cluster_flat_mae(cluster_regs, orig_rgb)
        # Single-solid baseline on the merged mask proves genuine shading gain vs flat fill
        x0, y0, x1, y1 = merged.bbox
        m_pix = orig_rgb[y0:y1, x0:x1][merged.pure_mask].astype(np.float64)
        solid_merged_mae = float(np.mean(np.abs(m_pix - np.mean(m_pix, axis=0)[None, :]))) if len(m_pix) > 0 else 999.0

        # Accept if unified smooth 3D tube either beats/matches fragmented flat MAE OR eliminates severe
        # staircase fragmentation (>= 3 patches with high tube score, strong gain over solid, and low OKLab dE)
        accept = (cand.predicted_mae <= flat_cluster_mae + 1.5) or (
            len(full_ids) >= 3
            and sc_u >= 0.70
            and cand.predicted_oklab_de <= 8.5
            and cand.predicted_mae <= 0.72 * solid_merged_mae
        )
        if accept:
            cand.replaces_region_ids = full_ids
            cand.diagnostics["scene_unification"] = (
                "highlight_split_vessel" if is_split_vessel else "multi_patch_curved_organelle"
            )
            cand.diagnostics["merged_count"] = len(full_ids)
            cand.diagnostics["flat_cluster_mae"] = round(flat_cluster_mae, 4)
            cand.diagnostics["solid_merged_mae"] = round(solid_merged_mae, 4)
            results.append(cand)
            consumed.update(full_ids)

    return results
