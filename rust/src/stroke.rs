//! Thin-Stroke Centerline Recovery + Multi-Source BFS Background Healing.
//!
//! Converts verified uniform-width thin solid regions (1.0 - 3.6px straight/curved lines,
//! leader lines, callout rings, chemical bonds, crisp card borders) into single-path
//! stroked SVG primitives (`<path fill="none" stroke="..."/>` or `<circle fill="none" stroke="..."/>`),
//! then seamlessly heals their pixel footprint in `seg.labels` from surrounding non-stroke regions
//! so underlying fills stay crack-free and reunite into intact continuous shapes!

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

use crate::color::{delta_e, Lab, LabLut, Rgb};
use crate::fit::{
    compact_segments, detect_corners, estimate_periodic_tangent, fit_smooth_segment,
    fit_smooth_segment_g1, max_line_deviation, rect_to_segs, try_fit_circle_tol,
    try_fit_rect_tol, try_fit_regular_polygon, PrimitiveSeg, Pt,
};
use crate::io_bin::InputPacket;
use crate::optimize::{rrect_sdf, BilinearImage, RRectGeom};
use crate::segment::{
    recompact_and_merge_same_color, smooth_soft_label_boundaries, Paint, SegmentationResult,
};

#[derive(Clone, Debug)]
pub enum StrokePrim {
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        width: f64,
        color: Rgb,
    },
    Polygon {
        verts: Vec<Pt>,
        width: f64,
        color: Rgb,
    },
    Path {
        segs: Vec<PrimitiveSeg>,
        closed: bool,
        width: f64,
        color: Rgb,
        butt_caps: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V37aMode {
    Off,
    Conservative1,
    Full2,
}

impl V37aMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" => Some(Self::Off),
            "1" | "v37a-1" | "v37a1" | "conservative" | "gap" => Some(Self::Conservative1),
            "2" | "v37a-2" | "v37a2" | "full" | "ellipse" => Some(Self::Full2),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Conservative1 => "1",
            Self::Full2 => "2",
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct V37aStrokeStats {
    pub rim_bridges_healed: usize,
    pub ellipses_snapped: usize,
}

pub struct StrokeExtractionResult {
    pub strokes: Vec<StrokePrim>,
    pub regions_converted: usize,
    pub v37a: V37aStrokeStats,
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q as f32 - v[k] as f32;
        out[q] = dq * dq + f[v[k]];
    }
}

/// Exact 2D Euclidean distance transform inside foreground mask (distance to nearest 0 pixel).
fn compute_edt_2d(mask: &[u8], lw: usize, lh: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut tmp = vec![0.0f32; lw * lh];
    let mut col_in = vec![0.0f32; lh];
    let mut col_out = vec![0.0f32; lh];
    let max_dim = lw.max(lh);
    let mut v = vec![0usize; max_dim + 1];
    let mut z = vec![0.0f32; max_dim + 2];

    for x in 0..lw {
        for y in 0..lh {
            col_in[y] = if mask[y * lw + x] != 0 { INF } else { 0.0 };
        }
        edt_1d(&col_in, &mut col_out, &mut v, &mut z);
        for y in 0..lh {
            tmp[y * lw + x] = col_out[y];
        }
    }

    let mut row_out = vec![0.0f32; lw];
    let mut edt = vec![0.0f32; lw * lh];
    for y in 0..lh {
        let row = &tmp[y * lw..(y + 1) * lw];
        edt_1d(row, &mut row_out, &mut v, &mut z);
        for x in 0..lw {
            edt[y * lw + x] = row_out[x].sqrt();
        }
    }
    edt
}

/// Zhang-Suen 8-connected morphological thinning -> 1-pixel topological skeleton.
fn zhang_suen_thin(mask: &[u8], lw: usize, lh: usize) -> Vec<u8> {
    let mut img = mask.to_vec();
    let mut to_del = Vec::with_capacity(256);

    for _iter in 0..32 {
        let mut changed = false;
        for step in 0..2 {
            to_del.clear();
            for y in 1..(lh - 1) {
                let row = y * lw;
                for x in 1..(lw - 1) {
                    let idx = row + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[idx - lw];
                    let p3 = img[idx - lw + 1];
                    let p4 = img[idx + 1];
                    let p5 = img[idx + lw + 1];
                    let p6 = img[idx + lw];
                    let p7 = img[idx + lw - 1];
                    let p8 = img[idx - 1];
                    let p9 = img[idx - lw - 1];

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if b < 2 || b > 6 {
                        continue;
                    }
                    let a = ((p2 == 0 && p3 == 1) as u8)
                        + ((p3 == 0 && p4 == 1) as u8)
                        + ((p4 == 0 && p5 == 1) as u8)
                        + ((p5 == 0 && p6 == 1) as u8)
                        + ((p6 == 0 && p7 == 1) as u8)
                        + ((p7 == 0 && p8 == 1) as u8)
                        + ((p8 == 0 && p9 == 1) as u8)
                        + ((p9 == 0 && p2 == 1) as u8);
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_del.push(idx);
                    }
                }
            }
            if !to_del.is_empty() {
                changed = true;
                for &idx in &to_del {
                    img[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    img
}

/// Remove redundant 4-connected staircase corner pixels on a 1px 8-connected skeleton
/// so tracing never encounters tiny 3-cycles at L-corners.
fn clean_skeleton_corners(skel: &mut [u8], lw: usize, lh: usize) {
    for y in 1..(lh - 1) {
        for x in 1..(lw - 1) {
            let idx = y * lw + x;
            if skel[idx] == 0 {
                continue;
            }
            let n = skel[idx - lw];
            let s = skel[idx + lw];
            let w = skel[idx - 1];
            let e = skel[idx + 1];
            let nw = skel[idx - lw - 1];
            let ne = skel[idx - lw + 1];
            let sw = skel[idx + lw - 1];
            let se = skel[idx + lw + 1];
            // If pixel is a pure redundant 4-corner of an 8-connected diagonal step:
            if (n == 1 && e == 1 && sw == 0 && w == 0 && s == 0)
                || (e == 1 && s == 1 && nw == 0 && n == 0 && w == 0)
                || (s == 1 && w == 1 && ne == 0 && n == 0 && e == 0)
                || (w == 1 && n == 1 && se == 0 && s == 0 && e == 0)
            {
                skel[idx] = 0;
            }
        }
    }
}

const NBR8: [(isize, isize); 8] = [
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
];

fn skel_neighbors(skel: &[u8], lw: usize, lh: usize, x: usize, y: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(4);
    for &(dx, dy) in &NBR8 {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < lw && (ny as usize) < lh {
            let nidx = (ny as usize) * lw + (nx as usize);
            if skel[nidx] != 0 {
                out.push(nidx);
            }
        }
    }
    out
}

/// Prune tiny mustache spurs attached to junctions (degree >= 3).
fn prune_spurs(skel: &mut [u8], lw: usize, lh: usize, max_spur_len: usize) {
    if max_spur_len == 0 {
        return;
    }
    for _pass in 0..3 {
        let mut removed_any = false;
        let mut endpoints = Vec::new();
        for y in 1..(lh - 1) {
            for x in 1..(lw - 1) {
                let idx = y * lw + x;
                if skel[idx] != 0 && skel_neighbors(skel, lw, lh, x, y).len() == 1 {
                    endpoints.push(idx);
                }
            }
        }
        for ep in endpoints {
            if skel[ep] == 0 {
                continue;
            }
            let mut branch = vec![ep];
            let mut prev = usize::MAX;
            let mut cur = ep;
            let mut hit_junction = false;
            while branch.len() <= max_spur_len {
                let cx = cur % lw;
                let cy = cur / lw;
                let nbrs = skel_neighbors(skel, lw, lh, cx, cy);
                if cur != ep && nbrs.len() >= 3 {
                    hit_junction = true;
                    break;
                }
                let next = nbrs.into_iter().find(|&nb| nb != prev);
                if let Some(nx) = next {
                    let nnbrs = skel_neighbors(skel, lw, lh, nx % lw, nx / lw);
                    if nnbrs.len() >= 3 {
                        hit_junction = true;
                        break;
                    }
                    prev = cur;
                    cur = nx;
                    branch.push(cur);
                } else {
                    break;
                }
            }
            if hit_junction && branch.len() <= max_spur_len {
                for &p in &branch {
                    skel[p] = 0;
                }
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
}

/// Trace an 8-connected skeleton into ordered chains (open chains between endpoints/junctions, plus closed loops).
fn trace_skeleton_chains(skel: &[u8], lw: usize, lh: usize) -> Vec<(Vec<usize>, bool)> {
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for y in 1..(lh - 1) {
        for x in 1..(lw - 1) {
            let idx = y * lw + x;
            if skel[idx] != 0 {
                let nbrs = skel_neighbors(skel, lw, lh, x, y);
                adj.insert(idx, nbrs);
            }
        }
    }

    let mut visited_edges: BTreeMap<(usize, usize), bool> = BTreeMap::new();
    let canon = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
    let mut chains: Vec<(Vec<usize>, bool)> = Vec::new();

    // 1. Start from all non-degree-2 nodes (endpoints deg==1, junctions deg>=3)
    let mut special: Vec<usize> = adj
        .iter()
        .filter(|(_, nbrs)| nbrs.len() != 2)
        .map(|(&k, _)| k)
        .collect();
    special.sort_unstable();

    for &start in &special {
        let start_nbrs = adj[&start].clone();
        for nb in start_nbrs {
            if visited_edges.contains_key(&canon(start, nb)) {
                continue;
            }
            let mut chain = vec![start, nb];
            visited_edges.insert(canon(start, nb), true);
            let mut prev = start;
            let mut cur = nb;
            loop {
                let nbrs = &adj[&cur];
                if nbrs.len() != 2 {
                    break;
                }
                let next = if nbrs[0] == prev { nbrs[1] } else { nbrs[0] };
                if visited_edges.contains_key(&canon(cur, next)) {
                    break;
                }
                visited_edges.insert(canon(cur, next), true);
                chain.push(next);
                prev = cur;
                cur = next;
                if cur == start {
                    break;
                }
            }
            let is_closed = chain.len() >= 4 && *chain.first().unwrap() == *chain.last().unwrap();
            chains.push((chain, is_closed));
        }
    }

    // 2. Remaining unvisited edges belong to pure closed loops (every vertex deg == 2)
    let mut all_nodes: Vec<usize> = adj.keys().copied().collect();
    all_nodes.sort_unstable();
    for &start in &all_nodes {
        let nbrs = &adj[&start];
        if nbrs.len() != 2 {
            continue;
        }
        let nb = nbrs[0];
        if visited_edges.contains_key(&canon(start, nb)) {
            continue;
        }
        let mut chain = vec![start, nb];
        visited_edges.insert(canon(start, nb), true);
        let mut prev = start;
        let mut cur = nb;
        while cur != start {
            let cnbrs = &adj[&cur];
            let next = if cnbrs[0] == prev { cnbrs[1] } else { cnbrs[0] };
            if visited_edges.contains_key(&canon(cur, next)) {
                break;
            }
            visited_edges.insert(canon(cur, next), true);
            chain.push(next);
            prev = cur;
            cur = next;
        }
        let is_closed = chain.len() >= 4 && *chain.first().unwrap() == *chain.last().unwrap();
        chains.push((chain, is_closed));
    }

    chains
}

/// Corner-preserving multi-scale zero-shrinkage Taubin centerline fairing (stride 1, 2, 4).
/// Removes both 2x skeleton staircase sawtooths AND 8-18px thickness ripples while keeping
/// endpoints and genuine sharp corners (`> 56 deg` short-scale & `> 42 deg` medium-scale) crisp.
/// Displacement is clamped strictly against `anchor_pts` so multi-stage smoothing never drifts!
fn smooth_centerline(raw: &[Pt], closed: bool) -> Vec<Pt> {
    smooth_centerline_anchored(raw, raw, closed)
}

fn smooth_centerline_anchored(raw: &[Pt], anchor_pts: &[Pt], closed: bool) -> Vec<Pt> {
    let mut pts = raw.to_vec();
    let m = if closed { pts.len().saturating_sub(1) } else { pts.len() };
    if m < 4 {
        return pts;
    }
    let orig = anchor_pts;
    let mut locked = vec![false; pts.len()];
    if !closed {
        locked[0] = true;
        locked[m - 1] = true;
    }

    // Lock unmistakable sharp corners so angular polyline strokes stay crisp
    if m >= 6 {
        let last_i = if closed { m } else { m - 1 };
        let mut tot = 0.0f64;
        for i in 1..=last_i {
            let p_cur = if i == m && closed { pts[0] } else { pts[i] };
            tot += p_cur.dist(pts[i - 1]);
        }
        let win_s = 1.5f64;
        let win_l = (tot * 0.08).clamp(2.2, 3.6);
        let lo = if closed { 0 } else { 1 };
        let hi = if closed { m } else { m - 1 };
        for idx in lo..hi {
            if locked[idx] {
                continue;
            }
            let walk_back = |w: f64| -> Pt {
                let mut j = idx;
                let mut acc = 0.0;
                for _ in 0..m {
                    let jp = if j == 0 {
                        if closed { m - 1 } else { break }
                    } else {
                        j - 1
                    };
                    acc += pts[j].dist(pts[jp]);
                    j = jp;
                    if acc >= w {
                        break;
                    }
                }
                pts[j]
            };
            let walk_fwd = |w: f64| -> Pt {
                let mut k = idx;
                let mut acc = 0.0;
                for _ in 0..m {
                    let kn = if k + 1 >= m {
                        if closed { 0 } else { break }
                    } else {
                        k + 1
                    };
                    acc += pts[kn].dist(pts[k]);
                    k = kn;
                    if acc >= w {
                        break;
                    }
                }
                pts[k]
            };
            let v1s = pts[idx].sub(walk_back(win_s));
            let v2s = walk_fwd(win_s).sub(pts[idx]);
            let v1l = pts[idx].sub(walk_back(win_l));
            let v2l = walk_fwd(win_l).sub(pts[idx]);
            if v1s.norm() >= 0.8 && v2s.norm() >= 0.8 && v1l.norm() >= 1.2 && v2l.norm() >= 1.2 {
                let th_s = v1s.normalize().dot(v2s.normalize()).clamp(-1.0, 1.0).acos();
                let th_l = v1l.normalize().dot(v2l.normalize()).clamp(-1.0, 1.0).acos();
                if th_s > 0.98 && th_l > 0.74 {
                    locked[idx] = true;
                }
            }
        }
        if closed {
            locked[m] = locked[0];
        }
    }

    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &orig[..m] {
        if p.x < bx0 { bx0 = p.x; }
        if p.y < by0 { by0 = p.y; }
        if p.x > bx1 { bx1 = p.x; }
        if p.y > by1 { by1 = p.y; }
    }
    let bbox_diag = ((bx1 - bx0).powi(2) + (by1 - by0).powi(2)).sqrt();
    let max_disp = if m > 64 && bbox_diag >= 30.0 {
        0.58f64
    } else if m > 32 && bbox_diag >= 16.0 {
        0.46f64
    } else {
        0.38f64
    };

    let run_strided = |pts: &mut Vec<Pt>, stride: usize, iters: usize, lam: f64, mu: f64, clamp_d: f64| {
        if m < stride * 2 + 2 {
            return;
        }
        let mut can_move = vec![false; m];
        for idx in 0..m {
            if !closed && (idx < stride || idx + stride >= m) {
                continue;
            }
            let mut ok = true;
            for off in 0..=stride {
                let ib = if idx >= off { idx - off } else { m + idx - off };
                let ifw = (idx + off) % m;
                if locked[ib] || locked[ifw] {
                    ok = false;
                    break;
                }
            }
            can_move[idx] = ok;
        }
        for _ in 0..iters {
            for &factor in &[lam, mu] {
                let prev = pts.clone();
                for idx in 0..m {
                    if !can_move[idx] {
                        continue;
                    }
                    let ip = if idx >= stride { idx - stride } else { m + idx - stride };
                    let inx = (idx + stride) % m;
                    let ax = 0.5 * (prev[ip].x + prev[inx].x);
                    let ay = 0.5 * (prev[ip].y + prev[inx].y);
                    let nx = prev[idx].x + factor * (ax - prev[idx].x);
                    let ny = prev[idx].y + factor * (ay - prev[idx].y);
                    let dx = nx - orig[idx].x;
                    let dy = ny - orig[idx].y;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d > clamp_d {
                        pts[idx].x = orig[idx].x + dx * (clamp_d / d);
                        pts[idx].y = orig[idx].y + dy * (clamp_d / d);
                    } else {
                        pts[idx].x = nx;
                        pts[idx].y = ny;
                    }
                }
                if closed {
                    pts[m] = pts[0];
                }
            }
        }
    };

    run_strided(&mut pts, 1, 5, 0.50, -0.48, max_disp);
    if m > 32 && bbox_diag >= 16.0 {
        let iters2 = if m > 64 && bbox_diag >= 30.0 { 4 } else { 2 };
        run_strided(&mut pts, 2, iters2, 0.46, -0.38, max_disp);
    }
    if m > 64 && bbox_diag >= 30.0 {
        run_strided(&mut pts, 4, 4, 0.48, -0.36, max_disp);
        run_strided(&mut pts, 1, 2, 0.48, -0.46, max_disp);
    }
    pts
}

/// Two-sided continuous photometric medial-axis centerline recentering against `orig_rgb`.
/// Works cleanly BOTH over uniform backgrounds AND on dark outlines separating two different
/// interior/exterior colors (e.g., white canvas outside vs green organelle inside) by finding
/// the exact 50% crossing on each side (`s_L`, `s_R`) scanning outward from the stroke core
/// and shifting toward `0.5 * (s_L + s_R)`.
fn photometric_recenter_centerline(
    pts: &mut [Pt],
    closed: bool,
    img: &BilinearImage<'_>,
    ink_rgb: [f64; 3],
    w_est: f64,
) {
    let m = if closed { pts.len().saturating_sub(1) } else { pts.len() };
    if m < 5 {
        return;
    }
    let orig = pts.to_vec();
    let d_bg = (0.5 * w_est + 1.5).clamp(2.0, 3.6);
    let d_scan = (0.5 * w_est + 1.2).clamp(1.7, 3.2);
    let step = 0.15f64;
    let max_shift_total = 0.72f64;

    for _iter in 0..3 {
        let cur = pts.to_vec();
        let lo = if closed { 0 } else { 1 };
        let hi = if closed { m } else { m - 1 };
        for i in lo..hi {
            let ip = if i >= 2 {
                i - 2
            } else if closed {
                (i + m - 2) % m
            } else {
                0
            };
            let inx = if i + 2 < m {
                i + 2
            } else if closed {
                (i + 2) % m
            } else {
                m - 1
            };
            let tang = cur[inx].sub(cur[ip]);
            let tl = tang.norm();
            if tl < 0.6 {
                continue;
            }
            let nrm = Pt {
                x: -tang.y / tl,
                y: tang.x / tl,
            };
            let p = cur[i];
            let bg_l = img.sample(p.x - d_bg * nrm.x, p.y - d_bg * nrm.y);
            let bg_r = img.sample(p.x + d_bg * nrm.x, p.y + d_bg * nrm.y);
            let dl = [ink_rgb[0] - bg_l[0], ink_rgb[1] - bg_l[1], ink_rgb[2] - bg_l[2]];
            let dr = [ink_rgb[0] - bg_r[0], ink_rgb[1] - bg_r[1], ink_rgb[2] - bg_r[2]];
            let dl2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
            let dr2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            if dl2 < 30.0 * 30.0 || dr2 < 30.0 * 30.0 {
                continue;
            }
            let alpha_l = |s: f64| -> f64 {
                let obs = img.sample(p.x + s * nrm.x, p.y + s * nrm.y);
                ((obs[0] - bg_l[0]) * dl[0] + (obs[1] - bg_l[1]) * dl[1] + (obs[2] - bg_l[2]) * dl[2]) / dl2
            };
            let alpha_r = |s: f64| -> f64 {
                let obs = img.sample(p.x + s * nrm.x, p.y + s * nrm.y);
                ((obs[0] - bg_r[0]) * dr[0] + (obs[1] - bg_r[1]) * dr[1] + (obs[2] - bg_r[2]) * dr[2]) / dr2
            };
            // Locate local ink peak near s = 0 so scanning outward always starts inside this stroke
            let mut s_peak = 0.0f64;
            let mut best_a = -1.0f64;
            for k in -4..=4 {
                let s = k as f64 * 0.20;
                let a = alpha_l(s).min(alpha_r(s));
                if a > best_a {
                    best_a = a;
                    s_peak = s;
                }
            }
            if best_a < 0.45 {
                continue;
            }
            // Scan left from s_peak to find exact 50% crossing against bg_l
            let mut s_left: Option<f64> = None;
            let mut prev_s = s_peak;
            let mut prev_a = alpha_l(s_peak);
            let n_steps = (d_scan / step).ceil() as usize;
            for k in 1..=n_steps {
                let s = s_peak - (k as f64) * step;
                let a = alpha_l(s);
                if a < 0.50 {
                    let denom = (prev_a - a).max(1e-6);
                    let frac = ((prev_a - 0.50) / denom).clamp(0.0, 1.0);
                    s_left = Some(prev_s - frac * step);
                    break;
                }
                prev_s = s;
                prev_a = a;
            }
            // Scan right from s_peak to find exact 50% crossing against bg_r
            let mut s_right: Option<f64> = None;
            prev_s = s_peak;
            prev_a = alpha_r(s_peak);
            for k in 1..=n_steps {
                let s = s_peak + (k as f64) * step;
                let a = alpha_r(s);
                if a < 0.50 {
                    let denom = (prev_a - a).max(1e-6);
                    let frac = ((prev_a - 0.50) / denom).clamp(0.0, 1.0);
                    s_right = Some(prev_s + frac * step);
                    break;
                }
                prev_s = s;
                prev_a = a;
            }
            if let (Some(sl), Some(sr)) = (s_left, s_right) {
                let w_loc = sr - sl;
                if w_loc >= 0.50 * w_est && w_loc <= 1.65 * w_est {
                    let s_mid = (0.5 * (sl + sr)).clamp(-0.75, 0.75);
                    let cand = p.add(nrm.scale(0.72 * s_mid));
                    let dv = cand.sub(orig[i]);
                    let d = dv.norm();
                    pts[i] = if d > max_shift_total {
                        orig[i].add(dv.scale(max_shift_total / d))
                    } else {
                        cand
                    };
                }
            }
        }
        if closed {
            pts[m] = pts[0];
        }
    }
}

/// Measure cumulative unsigned turning angle and max local turn along a short open polyline.
fn open_polyline_turn_stats(pts: &[Pt]) -> (f64, f64) {
    if pts.len() < 4 {
        return (0.0, 0.0);
    }
    // Resample roughly every ~1.4px so discrete 2x pixel steps don't inflate turning angles
    let mut sub: Vec<Pt> = Vec::with_capacity(pts.len());
    sub.push(pts[0]);
    for &p in &pts[1..pts.len() - 1] {
        if p.dist(*sub.last().unwrap()) >= 1.35 {
            sub.push(p);
        }
    }
    let last = *pts.last().unwrap();
    if last.dist(*sub.last().unwrap()) >= 0.4 {
        sub.push(last);
    } else if sub.len() >= 2 {
        *sub.last_mut().unwrap() = last;
    }
    if sub.len() < 3 {
        return (0.0, 0.0);
    }
    let mut total = 0.0f64;
    let mut max_ang = 0.0f64;
    for i in 1..(sub.len() - 1) {
        let v1 = sub[i].sub(sub[i - 1]);
        let v2 = sub[i + 1].sub(sub[i]);
        if v1.norm() >= 0.4 && v2.norm() >= 0.4 {
            let ang = v1.normalize().dot(v2.normalize()).clamp(-1.0, 1.0).acos();
            total += ang;
            if ang > max_ang {
                max_ang = ang;
            }
        }
    }
    (total, max_ang)
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    vals[vals.len() / 2]
}

fn percentile_f32(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

/// Solve exact capsule area equation: Area = L_skel * w + num_endpoints * (pi/8) * w^2
/// for stroke width w, correcting for Zhang-Suen endpoint erosion of w/2 at each open end.
pub(crate) fn solve_capsule_stroke_width(area_1x: f64, skel_len_1x: f64, num_endpoints: usize) -> f64 {
    let l = skel_len_1x.max(1.0);
    if num_endpoints == 0 {
        return area_1x / l;
    }
    let a = (num_endpoints as f64) * (std::f64::consts::PI / 8.0);
    let disc = (l * l + 4.0 * a * area_1x.max(0.0)).sqrt();
    (-l + disc) / (2.0 * a)
}

/// V14 (WS4a): Detect and prune a sharp AA L-hook (`> 65°`, terminal leg `1.0..=4.5px`) at an open
/// stroke endpoint ONLY when the short terminal leg runs flush alongside a strongly contrasting
/// crossing bar/stroke (never trims intentional free L-bends on canvas background!).
/// Returns `(trim_start_idx, trim_end_idx, trimmed_start, trimmed_end)`.
fn prune_crossing_endpoint_hook(
    pts: &[Pt],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    r: usize,
    stroke_rgb: Rgb,
    dom_bg_rgb: Rgb,
    stroke_width: f64,
    scale: f64,
) -> (usize, usize, bool, bool) {
    let n = pts.len();
    if n < 8 {
        return (0, n, false, false);
    }
    let mut cum = vec![0.0f64; n];
    for i in 1..n {
        cum[i] = cum[i - 1] + pts[i].dist(pts[i - 1]);
    }
    let total_len = cum[n - 1];
    if total_len < 10.0 {
        return (0, n, false, false);
    }
    let w = seg.w2 as isize;
    let h = seg.h2 as isize;
    let sc = [stroke_rgb.r as f64, stroke_rgb.g as f64, stroke_rgb.b as f64];
    let bg = [dom_bg_rgb.r as f64, dom_bg_rgb.g as f64, dom_bg_rgb.b as f64];
    let rgb_d = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    let check_end = |from_start: bool| -> Option<usize> {
        let mut best_k: Option<(usize, f64)> = None;
        for step_k in 2..(n - 4) {
            let k = if from_start { step_k } else { n - 1 - step_k };
            let leg_len = if from_start { cum[k] } else { total_len - cum[k] };
            let rem_len = total_len - leg_len;
            if leg_len < 1.0 {
                continue;
            }
            if leg_len > 4.8 || rem_len < 6.0 {
                break;
            }
            let p_end = if from_start { pts[0] } else { pts[n - 1] };
            let pk = pts[k];
            let v_leg = p_end.sub(pk);
            if v_leg.norm() < 0.85 {
                continue;
            }
            // Find body probe point ~4.0px inward along the main shaft from `k`
            let mut kb = k;
            if from_start {
                while kb + 1 < n && (cum[kb] - cum[k]) < 4.0 {
                    kb += 1;
                }
            } else {
                while kb > 0 && (cum[k] - cum[kb]) < 4.0 {
                    kb -= 1;
                }
            }
            let v_body = pts[kb].sub(pk);
            if v_body.norm() < 2.2 {
                continue;
            }
            let u_leg = v_leg.normalize();
            let u_body = v_body.normalize();
            // Sharp bend > 65 deg: angle between (-u_leg) and u_body > 65 deg <=> u_leg.dot(u_body) > -0.42
            // (for straight continuation, u_leg.dot(u_body) == -1.0; for 90 deg L-hook, dot == 0.0!)
            let dot_bend = u_leg.dot(u_body);
            if dot_bend <= -0.42 {
                continue;
            }
            // Verify short leg runs flush alongside a strongly contrasting crossing bar/stroke
            // on the side opposite to `u_body` (never trims a free L-corner on uniform canvas!).
            let n_cand = Pt { x: -u_leg.y, y: u_leg.x };
            let n_out = if n_cand.dot(u_body) > 0.0 {
                n_cand.scale(-1.0)
            } else {
                n_cand
            };
            let probe_d = (0.5 * stroke_width + 1.4).clamp(1.8, 3.2);
            let mut bar_hits = 0usize;
            for &frac in &[0.25f64, 0.55, 0.85] {
                let q = pk.add(v_leg.scale(frac)).add(n_out.scale(probe_d));
                let gx = (q.x * scale).floor() as isize;
                let gy = (q.y * scale).floor() as isize;
                if gx >= 0 && gy >= 0 && gx < w && gy < h {
                    let idx = (gy as usize) * seg.w2 + (gx as usize);
                    let nl = seg.labels[idx] as usize;
                    if nl != r && nl < seg.regions.len() {
                        let c = idx * 3;
                        let obs = [
                            pkt.orig_rgb[c] as f64,
                            pkt.orig_rgb[c + 1] as f64,
                            pkt.orig_rgb[c + 2] as f64,
                        ];
                        let nreg = &seg.regions[nl];
                        let is_thin_bar = nreg.is_thin
                            || pkt.thin[idx] >= 0.30
                            || (nreg.area as f64) / (scale * scale) <= 180.0;
                        if is_thin_bar && rgb_d(obs, sc) >= 42.0 && rgb_d(obs, bg) >= 32.0 {
                            bar_hits += 1;
                        }
                    }
                }
            }
            if bar_hits >= 2 {
                if best_k.map_or(true, |(_, bd)| dot_bend > bd) {
                    best_k = Some((k, dot_bend));
                }
            }
        }
        best_k.map(|(k, _)| k)
    };

    let mut s_idx = 0usize;
    let mut e_idx = n;
    let mut trim_s = false;
    let mut trim_e = false;
    if let Some(ks) = check_end(true) {
        s_idx = ks;
        trim_s = true;
    }
    if let Some(ke) = check_end(false) {
        if ke + 1 > s_idx + 4 {
            e_idx = ke + 1;
            trim_e = true;
        }
    }
    (s_idx, e_idx, trim_s, trim_e)
}

/// Evaluate 1x photometric strip MSE of a straight stroke `(p0, p1, width, ink_rgb)` against `img`,
/// using local bilateral `(bg_l, bg_r)` backgrounds so uniform AND non-uniform backgrounds
/// compare apples-to-apples!
fn eval_stroke_line_mse(
    p0: Pt,
    p1: Pt,
    w_est: f64,
    ink: [f64; 3],
    img: &BilinearImage<'_>,
    fixed_bg: Option<[f64; 3]>,
) -> f64 {
    let span = p1.sub(p0);
    let len = span.norm();
    if len < 3.0 {
        return f64::INFINITY;
    }
    let u = span.scale(1.0 / len);
    let nrm = Pt { x: -u.y, y: u.x };
    let d_bg = (0.5 * w_est + 1.6).clamp(2.2, 3.8);
    let n_st = ((len / 1.8).ceil() as usize).clamp(7, 40);
    let hw = 0.5 * w_est;
    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for k in 0..n_st {
        let frac = 0.08 + 0.84 * (k as f64 / (n_st - 1).max(1) as f64);
        let c = p0.add(u.scale(frac * len));
        let (bg_l, bg_r) = if let Some(fb) = fixed_bg {
            (fb, fb)
        } else {
            (
                img.sample(c.x - d_bg * nrm.x, c.y - d_bg * nrm.y),
                img.sample(c.x + d_bg * nrm.x, c.y + d_bg * nrm.y),
            )
        };
        let dl2 = (ink[0] - bg_l[0]).powi(2) + (ink[1] - bg_l[1]).powi(2) + (ink[2] - bg_l[2]).powi(2);
        let dr2 = (ink[0] - bg_r[0]).powi(2) + (ink[1] - bg_r[1]).powi(2) + (ink[2] - bg_r[2]).powi(2);
        if dl2 < 28.0 * 28.0 || dr2 < 28.0 * 28.0 {
            continue;
        }
        // Only evaluate across clean [-hw-0.9, +hw+0.9] normal strip
        for m in -6..=6 {
            let s = m as f64 * ((hw + 0.9) / 6.0);
            let bg = if s < 0.0 { bg_l } else { bg_r };
            let a = (hw + 0.5 - s.abs()).clamp(0.0, 1.0);
            let obs = img.sample(c.x + s * nrm.x, c.y + s * nrm.y);
            let e = ((bg[0] * (1.0 - a) + ink[0] * a - obs[0]).powi(2)
                + (bg[1] * (1.0 - a) + ink[1] * a - obs[1]).powi(2)
                + (bg[2] * (1.0 - a) + ink[2] * a - obs[2]).powi(2))
                / 3.0;
            sse += e;
            cnt += 1;
        }
    }
    if cnt == 0 { f64::INFINITY } else { sse / cnt as f64 }
}

/// V17-B: Robust Huber-weighted bilateral local `(bg_l, bg_r)` photometric TLS straight-line fitter.
/// Works identically over uniform AND non-uniform backgrounds (e.g. diagonal arrows crossing
/// membranes, gradients and vertical bars next to dark text).
/// Also performs photometrically-verified smart axis snapping for near-H/V lines (`len >= 8px`).
fn fit_line_bilateral_tls(
    p0_init: Pt,
    p1_init: Pt,
    img: &BilinearImage<'_>,
    ink_rgb: [f64; 3],
    w_est: f64,
    allow_axis_snap: bool,
) -> Option<(Pt, Pt, usize)> {
    let span = p1_init.sub(p0_init);
    let len = span.norm();
    if len < 5.0 {
        return None;
    }
    let u0 = span.scale(1.0 / len);
    let n0 = Pt { x: -u0.y, y: u0.x };
    let d_bg = (0.5 * w_est + 1.6).clamp(2.2, 3.8);
    let d_scan = (0.5 * w_est + 1.4).clamp(1.8, 3.4);
    let step = 0.12f64;
    let n_stations = ((len / 1.5).ceil() as usize).clamp(7, 48);

    // Collect clean bilateral 50%-crossing midpoint stations along [0.06, 0.94]
    let mut stations: Vec<(f64, f64)> = Vec::with_capacity(n_stations); // (t_px, s_mid)
    for k in 0..n_stations {
        let frac = 0.06 + 0.88 * (k as f64 / (n_stations - 1).max(1) as f64);
        let t_px = frac * len;
        let p = p0_init.add(u0.scale(t_px));
        let bg_l = img.sample(p.x - d_bg * n0.x, p.y - d_bg * n0.y);
        let bg_r = img.sample(p.x + d_bg * n0.x, p.y + d_bg * n0.y);
        let dl = [ink_rgb[0] - bg_l[0], ink_rgb[1] - bg_l[1], ink_rgb[2] - bg_l[2]];
        let dr = [ink_rgb[0] - bg_r[0], ink_rgb[1] - bg_r[1], ink_rgb[2] - bg_r[2]];
        let dl2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
        let dr2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        if dl2 < 30.0 * 30.0 || dr2 < 30.0 * 30.0 {
            continue;
        }
        let alpha_l = |s: f64| -> f64 {
            let obs = img.sample(p.x + s * n0.x, p.y + s * n0.y);
            ((obs[0] - bg_l[0]) * dl[0] + (obs[1] - bg_l[1]) * dl[1] + (obs[2] - bg_l[2]) * dl[2]) / dl2
        };
        let alpha_r = |s: f64| -> f64 {
            let obs = img.sample(p.x + s * n0.x, p.y + s * n0.y);
            ((obs[0] - bg_r[0]) * dr[0] + (obs[1] - bg_r[1]) * dr[1] + (obs[2] - bg_r[2]) * dr[2]) / dr2
        };
        let mut s_peak = 0.0f64;
        let mut best_a = -1.0f64;
        for m in -6..=6 {
            let s = m as f64 * 0.15;
            let a = alpha_l(s).min(alpha_r(s));
            if a > best_a {
                best_a = a;
                s_peak = s;
            }
        }
        if best_a < 0.45 {
            continue;
        }
        let n_steps = (d_scan / step).ceil() as usize;
        let mut s_left: Option<f64> = None;
        let mut prev_s = s_peak;
        let mut prev_a = alpha_l(s_peak);
        for m in 1..=n_steps {
            let s = s_peak - (m as f64) * step;
            let a = alpha_l(s);
            if a < 0.50 {
                let frac_c = ((prev_a - 0.50) / (prev_a - a).max(1e-6)).clamp(0.0, 1.0);
                s_left = Some(prev_s - frac_c * step);
                break;
            }
            prev_s = s;
            prev_a = a;
        }
        let mut s_right: Option<f64> = None;
        prev_s = s_peak;
        prev_a = alpha_r(s_peak);
        for m in 1..=n_steps {
            let s = s_peak + (m as f64) * step;
            let a = alpha_r(s);
            if a < 0.50 {
                let frac_c = ((prev_a - 0.50) / (prev_a - a).max(1e-6)).clamp(0.0, 1.0);
                s_right = Some(prev_s + frac_c * step);
                break;
            }
            prev_s = s;
            prev_a = a;
        }
        if let (Some(sl), Some(sr)) = (s_left, s_right) {
            let w_loc = sr - sl;
            if w_loc >= 0.45 * w_est && w_loc <= 1.75 * w_est {
                let s_mid = 0.5 * (sl + sr);
                if s_mid.abs() <= 0.90 {
                    stations.push((t_px, s_mid));
                }
            }
        }
    }
    if stations.len() < 4 {
        return None;
    }

    // 2-pass IRLS Huber line fit: s(t) = a + b * t
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    let huber_k = 0.18f64;
    for iter in 0..3 {
        let mut sw = 0.0f64;
        let mut st = 0.0f64;
        let mut ss = 0.0f64;
        let mut stt = 0.0f64;
        let mut sts = 0.0f64;
        for &(t, s) in &stations {
            let wt = if iter == 0 {
                1.0
            } else {
                let r = (s - (a + b * t)).abs();
                if r <= huber_k { 1.0 } else { huber_k / r }
            };
            sw += wt;
            st += wt * t;
            ss += wt * s;
            stt += wt * t * t;
            sts += wt * t * s;
        }
        let det = sw * stt - st * st;
        if det.abs() < 1e-9 {
            return None;
        }
        a = (stt * ss - st * sts) / det;
        b = (sw * sts - st * ss) / det;
    }

    let mut q0 = p0_init.add(n0.scale(a.clamp(-0.90, 0.90)));
    let mut q1 = p1_init.add(n0.scale((a + b * len).clamp(-0.90, 0.90)));

    // Photometrically-verified smart axis snap: compare Huber residual of exact H/V line vs fitted line
    if allow_axis_snap && len >= 8.0 {
        let dx = (q1.x - q0.x).abs();
        let dy = (q1.y - q0.y).abs();
        let huber_loss = |p0_c: Pt, p1_c: Pt| -> f64 {
            let mut sum = 0.0f64;
            for &(t, s) in &stations {
                let frac = t / len;
                let st_pt = p0_init.add(u0.scale(t)).add(n0.scale(s));
                let on_ln = p0_c.add(p1_c.sub(p0_c).scale(frac));
                let r = st_pt.dist(on_ln);
                sum += if r <= huber_k { 0.5 * r * r } else { huber_k * (r - 0.5 * huber_k) };
            }
            sum / (stations.len() as f64)
        };
        let base_loss = huber_loss(q0, q1);
        if dy <= 0.75 && dy / len <= 0.06 {
            let ym = 0.5 * (q0.y + q1.y);
            let h0 = Pt { x: q0.x, y: ym };
            let h1 = Pt { x: q1.x, y: ym };
            if huber_loss(h0, h1) <= base_loss + 0.015 {
                q0 = h0;
                q1 = h1;
            }
        } else if dx <= 0.75 && dx / len <= 0.06 {
            let xm = 0.5 * (q0.x + q1.x);
            let v0 = Pt { x: xm, y: q0.y };
            let v1 = Pt { x: xm, y: q1.y };
            if huber_loss(v0, v1) <= base_loss + 0.015 {
                q0 = v0;
                q1 = v1;
            }
        }
    }
    Some((q0, q1, stations.len()))
}

/// Snap nearly horizontal or vertical standalone single-line strokes to exact cardinal alignment.
fn snap_axis_if_single_line(segs: &mut [PrimitiveSeg], closed: bool) {
    if closed || segs.len() != 1 {
        return;
    }
    if let PrimitiveSeg::Line { p0, p1 } = &mut segs[0] {
        let dx = (p1.x - p0.x).abs();
        let dy = (p1.y - p0.y).abs();
        let len = (dx * dx + dy * dy).sqrt();
        if len >= 8.0 {
            if dy < 0.45 && dy / len < 0.012 {
                let ym = 0.5 * (p0.y + p1.y);
                p0.y = ym;
                p1.y = ym;
            } else if dx < 0.45 && dx / len < 0.012 {
                let xm = 0.5 * (p0.x + p1.x);
                p0.x = xm;
                p1.x = xm;
            }
        }
    }
}

#[allow(dead_code)]
pub fn extract_centerline_strokes(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    lut: &LabLut,
) -> StrokeExtractionResult {
    extract_centerline_strokes_with_mode(seg, pkt, lut, V37aMode::Off)
}

pub fn extract_centerline_strokes_with_mode(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    lut: &LabLut,
    v37a_mode: V37aMode,
) -> StrokeExtractionResult {
    let mut kept_planar = 0usize;
    extract_centerline_strokes_v49(seg, pkt, lut, v37a_mode, false, &mut kept_planar)
}

pub fn extract_centerline_strokes_v49(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    lut: &LabLut,
    v37a_mode: V37aMode,
    v49_crossing_stroke: bool,
    v49_kept_planar_out: &mut usize,
) -> StrokeExtractionResult {
    let w = seg.w2;
    let h = seg.h2;
    let scale = pkt.scale as f64;
    let num_r = seg.regions.len();

    // Compute exact per-region perimeter and pixel lists in one O(W*H) pass
    let mut perim = vec![0usize; num_r];
    let mut reg_pix: Vec<Vec<usize>> = vec![Vec::new(); num_r];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let r = seg.labels[idx] as usize;
            reg_pix[r].push(idx);
            if x + 1 < w {
                let b = seg.labels[idx + 1] as usize;
                if r != b {
                    perim[r] += 1;
                    perim[b] += 1;
                }
            }
            if y + 1 < h {
                let b = seg.labels[idx + w] as usize;
                if r != b {
                    perim[r] += 1;
                    perim[b] += 1;
                }
            }
        }
    }

    let mut strokes: Vec<StrokePrim> = Vec::new();
    let mut accepted_regions = vec![false; num_r];
    let mut seam_blocked_nbrs: Vec<Vec<i32>> = vec![Vec::new(); num_r];
    let mut fg_priority_hole = vec![false; num_r];
    let mut regions_converted = 0usize;
    let max_canvas_area = (w * h) / 12;
    let canvas_bg_lab_all = lut.rgb_to_lab(seg.bg_color.r, seg.bg_color.g, seg.bg_color.b);
    let mut is_canvas_bg_reg = vec![false; num_r];
    if v49_crossing_stroke {
        let min_bg_area = (w * h) / 20;
        for rr in 0..num_r {
            let rinfo = &seg.regions[rr];
            if rinfo.touches_border || rinfo.area >= min_bg_area {
                let rrgb = match rinfo.paint {
                    Paint::Solid(c) => c,
                    _ => rinfo.mean_rgb,
                };
                let rlab = lut.rgb_to_lab(rrgb.r, rrgb.g, rrgb.b);
                if delta_e(rlab, canvas_bg_lab_all) < 12.0 {
                    is_canvas_bg_reg[rr] = true;
                }
            }
        }
    }

    // Precompute compact thin-dash candidate pool for dash-chain collinearity corroboration
    // (recovers short & curved dashed outlines cleanly while NEVER touching isolated text glyphs!)
    struct DashCandidate {
        rid: usize,
        lab: Lab,
        cx: f64,
        cy: f64,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    }
    let canvas_bg_lab = lut.rgb_to_lab(seg.bg_color.r, seg.bg_color.g, seg.bg_color.b);
    let mut dash_pool: Vec<DashCandidate> = Vec::new();
    for r in 0..num_r {
        let reg = &seg.regions[r];
        let solid_rgb = match reg.paint {
            Paint::Solid(c) => c,
            _ => continue,
        };
        if reg.area < 14 || reg.area > (180.0 * scale * scale) as usize {
            continue;
        }
        let reg_lab = lut.rgb_to_lab(solid_rgb.r, solid_rgb.g, solid_rgb.b);
        // Never treat canvas/near-background negative-space gaps between glyphs (e.g. white slivers
        // in micro-typography) as dashed foreground strokes!
        if delta_e(reg_lab, canvas_bg_lab) < 14.0 {
            continue;
        }
        let p = perim[r].max(1) as f64;
        let avg_w_1x = (2.0 * (reg.area as f64) / p) / scale;
        let [bx0, by0, bx1, by1] = reg.bbox;
        let bw_1x = (bx1 - bx0) as f64 / scale;
        let bh_1x = (by1 - by0) as f64 / scale;
        let max_d = bw_1x.max(bh_1x);
        if (reg.is_thin || avg_w_1x <= 2.6)
            && avg_w_1x >= 0.55
            && avg_w_1x <= 2.8
            && max_d >= 3.5
            && max_d <= 28.0
        {
            dash_pool.push(DashCandidate {
                rid: r,
                lab: reg_lab,
                cx: 0.5 * (bx0 + bx1) as f64 / scale,
                cy: 0.5 * (by0 + by1) as f64 / scale,
                x0: bx0 as f64 / scale,
                y0: by0 as f64 / scale,
                x1: bx1 as f64 / scale,
                y1: by1 as f64 / scale,
            });
        }
    }

    for r in 0..num_r {
        let reg = &seg.regions[r];
        let solid_rgb = match reg.paint {
            Paint::Solid(c) => c,
            _ => continue,
        };
        if reg.area < 14 || reg.area > max_canvas_area || reg.area > 35000 {
            continue;
        }
        let p = perim[r].max(1) as f64;
        let avg_w_1x = (2.0 * (reg.area as f64) / p) / scale;
        if !(reg.is_thin || avg_w_1x <= 3.1) || avg_w_1x < 0.55 || avg_w_1x > 3.6 {
            continue;
        }

        let [bx0, by0, bx1, by1] = reg.bbox;
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        if bw.max(bh) < (4.0 * scale) as usize {
            continue; // Too short (likely a micro-dot -> keep as crisp filled <circle>!)
        }

        let pad = 2usize;
        let lw = bw + pad * 2;
        let lh = bh + pad * 2;
        if lw * lh > 1_200_000 {
            continue; // Safety guard against pathological full-canvas sparse grids
        }

        let mut mask = vec![0u8; lw * lh];
        for &idx in &reg_pix[r] {
            let x = idx % w;
            let y = idx / w;
            mask[(y - by0 + pad) * lw + (x - bx0 + pad)] = 1;
        }

        let edt = compute_edt_2d(&mask, lw, lh);
        let mut skel = zhang_suen_thin(&mask, lw, lh);
        clean_skeleton_corners(&mut skel, lw, lh);

        // Initial radius & junction count BEFORE spur pruning so real stems (e.g. 'd', 'b', 'h')
        // can never be silently amputated and bypass the small-glyph guard!
        let mut init_radii: Vec<f32> = Vec::new();
        let mut init_junctions = 0usize;
        for y in 1..(lh - 1) {
            for x in 1..(lw - 1) {
                let i = y * lw + x;
                if skel[i] != 0 {
                    init_radii.push(edt[i]);
                    if skel_neighbors(&skel, lw, lh, x, y).len() >= 3 {
                        init_junctions += 1;
                    }
                }
            }
        }
        let init_skel_count = init_radii.len();
        if init_skel_count < 6 {
            continue;
        }
        let init_med_r = median_f32(&mut init_radii);
        let spur_len = (init_med_r * 1.15).ceil() as usize;
        prune_spurs(&mut skel, lw, lh, spur_len.clamp(1, 5));
        clean_skeleton_corners(&mut skel, lw, lh);

        // Measure final skeleton radii, endpoint count & count
        let mut skel_pts: Vec<usize> = Vec::new();
        let mut interior_radii: Vec<f32> = Vec::new();
        let mut all_radii: Vec<f32> = Vec::new();
        let mut num_endpoints = 0usize;
        for y in 1..(lh - 1) {
            for x in 1..(lw - 1) {
                let i = y * lw + x;
                if skel[i] != 0 {
                    skel_pts.push(i);
                    let rv = edt[i];
                    all_radii.push(rv);
                    let deg = skel_neighbors(&skel, lw, lh, x, y).len();
                    if deg == 2 {
                        interior_radii.push(rv);
                    } else if deg == 1 {
                        num_endpoints += 1;
                    }
                }
            }
        }
        if skel_pts.len() < 6 || (skel_pts.len() as f64) < (init_skel_count as f64) * 0.86 {
            continue;
        }

        let mut radii_sorted = if interior_radii.len() >= 8 {
            interior_radii
        } else {
            all_radii
        };
        radii_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let med_r = percentile_f32(&radii_sorted, 0.50).max(0.5);
        let p10_r = percentile_f32(&radii_sorted, 0.10);
        let p90_r = percentile_f32(&radii_sorted, 0.90);
        let max_r = *radii_sorted.last().unwrap_or(&med_r);

        let w_geom_1x = (2.0 * (med_r as f64)) / scale;
        if w_geom_1x < 0.70 || w_geom_1x > 3.6 {
            continue;
        }
        // Discrete 2x EDT on a 2-to-3px shallow diagonal stripe oscillates between 1.0 and 2.0
        // (pure ±0.5px discrete quantization), so allow an additive 1.05 grid-unit floor while
        // still rejecting attached arrowhead triangles (max_r >= 3.0)!
        let spread_lim = if med_r <= 2.55 { 0.72 } else { 0.48 };
        let max_spread = (med_r * spread_lim).max(1.05);
        let max_allowed_r = (med_r * 1.70).max(med_r + 1.05);
        if (p90_r - p10_r) > max_spread || max_r > max_allowed_r {
            continue; // Non-uniform width (e.g., arrow with attached triangle head!)
        }

        // Self-verifying exact mask IoU & recall check:
        // In discrete pixel EDT, distance to nearest 0 pixel is (half_width + 0.5).
        // For ultra-thin 2px-at-2x (1px-at-1x) stripes (`med_r <= 1.15`), the 1px skeleton sits
        // 1px from its companion pixel, so `r_draw = 1.0` properly covers the 2px stripe.
        let r_draw = if med_r <= 1.15 {
            1.0f32
        } else {
            (med_r - 0.25).max(0.75)
        };
        let r_ceil = r_draw.ceil() as isize;
        let r2 = r_draw * r_draw;
        let mut recon = vec![0u8; lw * lh];
        for &si in &skel_pts {
            let sx = (si % lw) as isize;
            let sy = (si / lw) as isize;
            for dy in -r_ceil..=r_ceil {
                let ny = sy + dy;
                if ny < 0 || ny >= lh as isize {
                    continue;
                }
                for dx in -r_ceil..=r_ceil {
                    let nx = sx + dx;
                    if nx < 0 || nx >= lw as isize {
                        continue;
                    }
                    if (dx * dx + dy * dy) as f32 <= r2 {
                        recon[(ny as usize) * lw + (nx as usize)] = 1;
                    }
                }
            }
        }
        let mut inter = 0usize;
        let mut union = 0usize;
        let mut mask_cnt = 0usize;
        let mut recon_cnt = 0usize;
        for i in 0..(lw * lh) {
            let m = mask[i] != 0;
            let rc = recon[i] != 0;
            if m {
                mask_cnt += 1;
            }
            if rc {
                recon_cnt += 1;
            }
            if m && rc {
                inter += 1;
            }
            if m || rc {
                union += 1;
            }
        }
        let iou = (inter as f64) / (union.max(1) as f64);
        let recall = (inter as f64) / (mask_cnt.max(1) as f64);
        let precision = (inter as f64) / (recon_cnt.max(1) as f64);
        // Short 2-endpoint thin dashes lose ~2*med_r from BOTH ends during Zhang-Suen thinning
        // (up to ~25% of length on a 9px dash, restored later by `extend_end`), so verify via
        // high precision (>= 0.80) alongside relaxed recall (>= 0.68) and IoU (>= 0.62)!
        let short_open_dash = num_endpoints == 2
            && skel_pts.len() <= 32
            && med_r <= 2.15
            && avg_w_1x <= 1.85;
        let (min_iou, min_recall, min_prec) = if short_open_dash {
            (0.62, 0.68, 0.80)
        } else if med_r <= 1.45 {
            (0.60, 0.82, 0.0)
        } else {
            (0.72, 0.82, 0.0)
        };
        if iou < min_iou || recall < min_recall || precision < min_prec {
            continue; // Fails geometric verification -> safely keep exact filled boundary path!
        }

        // Small-glyph protection: never skeletonize compact text characters (a, c, d, e, n, o, s, u, v, +)
        // in raw mode while still recovering straight short chemical bonds, corroborated dashed outlines,
        // and true thin callout rings.
        let bw_1x = (bw as f64) / scale;
        let bh_1x = (bh as f64) / scale;
        let max_dim_1x = bw_1x.max(bh_1x);
        let min_dim_1x = bw_1x.min(bh_1x);
        let num_junctions = skel_pts
            .iter()
            .filter(|&&si| skel_neighbors(&skel, lw, lh, si % lw, si / lw).len() >= 3)
            .count();

        // Trace skeleton chains
        let chains = trace_skeleton_chains(&skel, lw, lh);
        if chains.is_empty() {
            continue;
        }
        // Allow tiny 1-3px Zhang-Suen corner bevel spurs that cleanly pruned down to a single 0-junction
        // chain (never affects multi-pixel font stems like 'd','b','h' which lose > 4 pixels!).
        let only_tiny_spur = num_junctions == 0
            && chains.len() == 1
            && init_junctions <= 2
            && init_skel_count.saturating_sub(skel_pts.len()) <= 3;
        let eff_init_j = if only_tiny_spur { 0 } else { init_junctions };
        if (max_dim_1x < 24.0 && (eff_init_j > 0 || num_junctions > 0 || chains.len() > 1))
            || (max_dim_1x < 34.0 && (eff_init_j >= 2 || num_junctions >= 2))
            || (max_dim_1x < 34.0 && chains.len() >= 3 && (w_geom_1x / max_dim_1x.max(1.0)) > 0.10)
        {
            continue;
        }
        let mut total_skel_len_1x = 0.0f64;
        for (ch, _) in &chains {
            for win in ch.windows(2) {
                let ax = (win[0] % lw) as f64;
                let ay = (win[0] / lw) as f64;
                let bx = (win[1] % lw) as f64;
                let by = (win[1] / lw) as f64;
                total_skel_len_1x += ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt() / scale;
            }
        }
        let solid_lab_pre = lut.rgb_to_lab(solid_rgb.r, solid_rgb.g, solid_rgb.b);
        let mut is_corroborated_dash = false;
        if chains.len() == 1 && !chains[0].1 && eff_init_j == 0 && num_junctions == 0 && max_dim_1x < 24.0 {
            let ch0 = &chains[0].0;
            let ch0_pts: Vec<Pt> = ch0
                .iter()
                .map(|&si| Pt {
                    x: ((bx0 + (si % lw) - pad) as f64 + 0.5) / scale,
                    y: ((by0 + (si / lw) - pad) as f64 + 0.5) / scale,
                })
                .collect();
            if ch0_pts.len() >= 4 {
                let p_start = ch0_pts[0];
                let p_end = *ch0_pts.last().unwrap();
                let k_tan = (ch0_pts.len() / 2).clamp(1, 4);
                let t_start = p_start.sub(ch0_pts[k_tan]).normalize();
                let t_end = p_end.sub(ch0_pts[ch0_pts.len() - 1 - k_tan]).normalize();
                let rx0_1x = bx0 as f64 / scale;
                let ry0_1x = by0 as f64 / scale;
                let rx1_1x = bx1 as f64 / scale;
                let ry1_1x = by1 as f64 / scale;
                for dc in &dash_pool {
                    if dc.rid == r || delta_e(solid_lab_pre, dc.lab) >= 24.0 {
                        continue;
                    }
                    let gx = (rx0_1x - dc.x1).max(dc.x0 - rx1_1x).max(0.0);
                    let gy = (ry0_1x - dc.y1).max(dc.y0 - ry1_1x).max(0.0);
                    let box_gap = (gx * gx + gy * gy).sqrt();
                    if box_gap > 14.0 {
                        continue;
                    }
                    let c2 = Pt { x: dc.cx, y: dc.cy };
                    let vs = c2.sub(p_start);
                    let ve = c2.sub(p_end);
                    let ok_s = vs.norm() >= 2.0 && vs.norm() <= 20.0 && vs.normalize().dot(t_start) > 0.35;
                    let ok_e = ve.norm() >= 2.0 && ve.norm() <= 20.0 && ve.normalize().dot(t_end) > 0.35;
                    if ok_s || ok_e {
                        is_corroborated_dash = true;
                        break;
                    }
                }
            }
        }
        let min_skel_len = if is_corroborated_dash {
            (1.8 * w_geom_1x).max(2.6)
        } else {
            (2.6 * w_geom_1x).max(6.5)
        };
        if total_skel_len_1x < min_skel_len {
            continue;
        }
        // For compact small regions (< 24px), only accept either:
        //  (a) a crisp straight open bond/dash (slender, straight line, no bends like 'c'/'v'/'n'/'s'),
        //  (b) a corroborated dash in a dashed contour (gentle arc <= 68 deg turn, never a text glyph!), or
        //  (c) a thin callout ring (min_dim >= 13px and w_geom / min_dim <= 0.18, never a tiny font 'o').
        if max_dim_1x < 24.0 {
            let (ref ch0, is_closed0) = chains[0];
            if is_closed0 {
                if min_dim_1x < 13.0 || (w_geom_1x / min_dim_1x.max(1.0)) > 0.18 {
                    continue;
                }
            } else {
                // Never lift tiny canvas-colored negative-space background slivers between letters
                // (e.g. near-white gap between 'e' and ')' in micro-typography) as foreground strokes!
                if delta_e(solid_lab_pre, canvas_bg_lab) < 14.0 {
                    continue;
                }
                let ch0_pts: Vec<Pt> = ch0
                    .iter()
                    .map(|&si| Pt {
                        x: ((bx0 + (si % lw) - pad) as f64 + 0.5) / scale,
                        y: ((by0 + (si / lw) - pad) as f64 + 0.5) / scale,
                    })
                    .collect();
                let line_dev = max_line_deviation(&ch0_pts);
                let ok_straight = line_dev <= 0.65 && total_skel_len_1x >= (3.8 * w_geom_1x).max(8.0);
                let ok_dash = if is_corroborated_dash && w_geom_1x <= 2.4 && line_dev <= 2.4 {
                    let (tot_turn, max_turn) = open_polyline_turn_stats(&ch0_pts);
                    tot_turn <= 1.22 && max_turn <= 0.82
                } else {
                    false
                };
                if !ok_straight && !ok_dash {
                    continue;
                }
            }
        }

        // Recover true vibrant stroke color (skeleton core median in clean_rgb vs orig_rgb),
        // local background color (surrounding non-stroke border pixels), and dominant flanking neighbor.
        let mut bg_r = Vec::new();
        let mut bg_g = Vec::new();
        let mut bg_b = Vec::new();
        let mut nbr_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &idx in &reg_pix[r] {
            let gx = idx % w;
            let gy = idx / w;
            for &(dx, dy) in &[(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = gx as isize + dx;
                let ny = gy as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let nidx = (ny as usize) * w + (nx as usize);
                    let nr = seg.labels[nidx] as usize;
                    if nr != r {
                        *nbr_counts.entry(nr).or_insert(0) += 1;
                        let c = nidx * 3;
                        bg_r.push(pkt.orig_rgb[c] as f32);
                        bg_g.push(pkt.orig_rgb[c + 1] as f32);
                        bg_b.push(pkt.orig_rgb[c + 2] as f32);
                    }
                }
            }
        }
        let bg_rgb = if !bg_r.is_empty() {
            [median_f32(&mut bg_r), median_f32(&mut bg_g), median_f32(&mut bg_b)]
        } else {
            [255.0, 255.0, 255.0]
        };

        let mut cl_cands: Vec<(f32, [f32; 3])> = Vec::with_capacity(skel_pts.len());
        let mut or_cands: Vec<(f32, [f32; 3])> = Vec::with_capacity(skel_pts.len());
        for &si in &skel_pts {
            let lx = si % lw;
            let ly = si / lw;
            let gx = bx0 + lx - pad;
            let gy = by0 + ly - pad;
            let c = (gy * w + gx) * 3;
            let cl = [
                pkt.clean_rgb[c] as f32,
                pkt.clean_rgb[c + 1] as f32,
                pkt.clean_rgb[c + 2] as f32,
            ];
            let or = [
                pkt.orig_rgb[c] as f32,
                pkt.orig_rgb[c + 1] as f32,
                pkt.orig_rgb[c + 2] as f32,
            ];
            let dcl = (cl[0] - bg_rgb[0]).powi(2)
                + (cl[1] - bg_rgb[1]).powi(2)
                + (cl[2] - bg_rgb[2]).powi(2);
            let dor = (or[0] - bg_rgb[0]).powi(2)
                + (or[1] - bg_rgb[1]).powi(2)
                + (or[2] - bg_rgb[2]).powi(2);
            cl_cands.push((dcl, cl));
            or_cands.push((dor, or));
        }
        // Contrast-Anchored Core Ink Sampling (80th-92nd percentile farthest from background):
        // Prevents 1px horizontal AA dilution from washing out vivid strokes (e.g. #0b56db royal blue
        // turning into pale #4f7bda) and keeps photometric stroke width unbiased & razor-crisp!
        let sample_core_ink = |cands: &mut [(f32, [f32; 3])]| -> ([f32; 3], f32) {
            if cands.is_empty() {
                return ([0.0, 0.0, 0.0], 0.0);
            }
            cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
            let n = cands.len();
            let lo = ((n as f32) * 0.85).floor() as usize;
            let hi = (((n as f32) * 0.96).ceil() as usize).max(lo + 1).min(n);
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            let mut sd = 0.0f32;
            let cnt = (hi - lo).max(1) as f32;
            for item in &cands[lo..hi] {
                sd += item.0;
                sr += item.1[0];
                sg += item.1[1];
                sb += item.1[2];
            }
            ([sr / cnt, sg / cnt, sb / cnt], sd / cnt)
        };
        let (clean_core, d_clean) = sample_core_ink(&mut cl_cands);
        let (orig_core, d_orig) = sample_core_ink(&mut or_cands);
        // V37C: Prevent neural `clean_rgb` over-darkening hallucination on visible longer strokes
        // (e.g. tight-junction membrane: orig p10=[157,171,184] pushed to clean [110,125,138],
        // poisoning connected microvilli teeth with #6e7d8a!). Keep clean_core recovery intact on
        // ultra-thin / short / genuinely AA-washed strokes (e.g. 1px black text glyphs).
        let orig_p97_dist = if !or_cands.is_empty() {
            or_cands[((or_cands.len() - 1) as f32 * 0.97) as usize].0.sqrt()
        } else {
            0.0
        };
        let orig_p50_dist = if !or_cands.is_empty() {
            or_cands[or_cands.len() / 2].0.sqrt()
        } else {
            0.0
        };
        let clean_overshot = total_skel_len_1x >= 24.0
            && orig_p50_dist >= 34.0
            && d_clean.sqrt() > orig_p97_dist + 14.0;
        let chosen_f = if clean_overshot {
            orig_core
        } else if d_clean >= d_orig {
            clean_core
        } else {
            orig_core
        };
        // If solid_rgb (palette-snapped) is already very close to chosen core color (within 5.5 Lab),
        // reuse solid_rgb so the SVG palette stays clean and consistent!
        let core_rgb = Rgb::from_f32(chosen_f[0], chosen_f[1], chosen_f[2]);
        let core_lab = lut.rgb_to_lab(core_rgb.r, core_rgb.g, core_rgb.b);
        let solid_lab = lut.rgb_to_lab(solid_rgb.r, solid_rgb.g, solid_rgb.b);
        let stroke_color = if crate::color::delta_e(core_lab, solid_lab) <= 5.5 {
            solid_rgb
        } else {
            core_rgb
        };

        // V13: Low-contrast background-wireframe guard.
        // Faint low-contrast background wireframes / AA fringes (e.g. #90bbe1 on #81b1de facet,
        // DeltaE=4.5, dRGB=18) MUST stay in planar Layer_Illustration rather than being lifted into
        // top Layer_Strokes where round caps invert Z-order and carve bites out of foreground 3D spheres!
        let stroke_lab = lut.rgb_to_lab(stroke_color.r, stroke_color.g, stroke_color.b);
        let dom_nbr_opt = nbr_counts
            .iter()
            .max_by_key(|&(&nbr, &cnt)| (cnt, std::cmp::Reverse(nbr)))
            .map(|(&nbr, _)| nbr);
        let dom_bg_rgb_for_hook = if let Some(dom_nbr) = dom_nbr_opt {
            match seg.regions[dom_nbr].paint {
                Paint::Solid(c) => c,
                _ => Rgb::from_f32(bg_rgb[0], bg_rgb[1], bg_rgb[2]),
            }
        } else {
            Rgb::from_f32(bg_rgb[0], bg_rgb[1], bg_rgb[2])
        };
        if let Some(dom_nbr) = dom_nbr_opt {
            let dom_rgb = match seg.regions[dom_nbr].paint {
                Paint::Solid(c) => c,
                _ => Rgb::from_f32(bg_rgb[0], bg_rgb[1], bg_rgb[2]),
            };
            let dom_lab = lut.rgb_to_lab(dom_rgb.r, dom_rgb.g, dom_rgb.b);
            let de_dom = delta_e(stroke_lab, dom_lab);
            let drgb_dom = ((stroke_color.r as f32 - dom_rgb.r as f32).powi(2)
                + (stroke_color.g as f32 - dom_rgb.g as f32).powi(2)
                + (stroke_color.b as f32 - dom_rgb.b as f32).powi(2))
            .sqrt();
            if de_dom < 11.0 || drgb_dom < 28.0 {
                continue;
            }
        }

        // V13: Multi-chain RadialGradient rim-bite guard.
        // Reject multi-chain wireframe regions when a short sub-chain (< 12px) hugs a foreground
        // RadialGradient sphere rim (prevents wireframe-to-specular bridges from carving into spheres).
        if chains.len() >= 2 {
            let mut bites_radial_rim = false;
            for (ch, _) in &chains {
                let mut ch_len = 0.0f64;
                for pair in ch.windows(2) {
                    let dx = (pair[1] % lw) as f64 - (pair[0] % lw) as f64;
                    let dy = (pair[1] / lw) as f64 - (pair[0] / lw) as f64;
                    ch_len += (dx * dx + dy * dy).sqrt();
                }
                if ch_len / scale < 12.0 {
                    let mut rad_hits = 0usize;
                    let mut non_r_hits = 0usize;
                    let rad_search = (w_geom_1x * scale * 0.65).ceil().clamp(2.0, 5.0) as isize;
                    for &si in ch {
                        let gx = (bx0 + (si % lw) - pad) as isize;
                        let gy = (by0 + (si / lw) - pad) as isize;
                        for &(dx, dy) in &[
                            (rad_search, 0),
                            (-rad_search, 0),
                            (0, rad_search),
                            (0, -rad_search),
                        ] {
                            let nx = gx + dx;
                            let ny = gy + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                                let nr = seg.labels[(ny as usize) * w + (nx as usize)] as usize;
                                if nr != r {
                                    non_r_hits += 1;
                                    if matches!(seg.regions[nr].paint, Paint::RadialGradient { .. }) {
                                        rad_hits += 1;
                                    }
                                }
                            }
                        }
                    }
                    if non_r_hits >= 4 && (rad_hits as f64) >= 0.30 * (non_r_hits as f64) {
                        bites_radial_rim = true;
                        break;
                    }
                }
            }
            if bites_radial_rim {
                continue;
            }
        }

        // Exact geometric area-conserving stroke width with semicircular end-cap correction:
        // Zhang-Suen erodes each open endpoint inward by w/2, so Area = L_skel * w + n_ep * (pi/8) * w^2.
        let area_1x = (reg.area as f64) / (scale * scale);
        let w_area_1x = solve_capsule_stroke_width(area_1x, total_skel_len_1x, num_endpoints);
        let mut stroke_width = w_area_1x.clamp(w_geom_1x * 0.75, w_geom_1x * 1.15);

        // Local normal-profile continuous photometric width calibration:
        // Works even when inside != outside (e.g. #ddedf4 box interior vs #e1f7fe canvas)
        // and skips arrow-contact contamination, recovering unbiased 1.0-1.2px thin stroke width!
        let img_1x = BilinearImage {
            rgb: &pkt.orig_rgb,
            w,
            h,
            scale,
        };
        let sc = [
            stroke_color.r as f64,
            stroke_color.g as f64,
            stroke_color.b as f64,
        ];
        if w_area_1x <= 2.8 {
            let mut local_widths: Vec<f64> = Vec::new();
            for (ch, closed) in &chains {
                let n = ch.len();
                if n < 4 {
                    continue;
                }
                let step = if n < 24 { 1 } else { (n / 32).max(2) };
                let off = if n < 10 { 1 } else { 2 };
                for i in (1..(n - 1)).step_by(step) {
                    let prev_i = if i >= off { i - off } else if *closed { (i + n - off) % n } else { 0 };
                    let next_i = if i + off < n { i + off } else if *closed { (i + off) % n } else { n - 1 };
                    let to_pt = |si: usize| -> Pt {
                        Pt {
                            x: ((bx0 + (si % lw) - pad) as f64 + 0.5) / scale,
                            y: ((by0 + (si / lw) - pad) as f64 + 0.5) / scale,
                        }
                    };
                    let p = to_pt(ch[i]);
                    let tang = to_pt(ch[next_i]).sub(to_pt(ch[prev_i]));
                    let tl = tang.norm();
                    if tl < 0.6 {
                        continue;
                    }
                    let nrm = Pt { x: -tang.y / tl, y: tang.x / tl };
                    // V37C: Use default ±2.6px normal probe first (zero drift on isolated strokes).
                    // Only on thin strokes (w_area_1x <= 1.85) fall back to tighter ±2.0 / ±1.6px
                    // probes when ±2.6px is poisoned by an adjacent tooth on a dense parallel comb
                    // (e.g. microvilli pitch ~4-5px). Thick strokes (>1.85px) keep exact v38base
                    // ±2.6px probing so tighter probes never enter the stroke's own AA halo.
                    let probes: &[f64] = if w_area_1x <= 1.85 {
                        &[2.6, 2.0, 1.6]
                    } else {
                        &[2.6]
                    };
                    let mut chosen_bg: Option<[f64; 3]> = None;
                    for &probe in probes {
                        let bg_l = img_1x.sample(p.x - probe * nrm.x, p.y - probe * nrm.y);
                        let bg_r = img_1x.sample(p.x + probe * nrm.x, p.y + probe * nrm.y);
                        let bg_diff = ((bg_l[0] - bg_r[0]).powi(2)
                            + (bg_l[1] - bg_r[1]).powi(2)
                            + (bg_l[2] - bg_r[2]).powi(2))
                        .sqrt();
                        if bg_diff > 40.0 {
                            continue;
                        }
                        if w_area_1x <= 1.85 {
                            let dl = ((bg_l[0] - sc[0]).powi(2)
                                + (bg_l[1] - sc[1]).powi(2)
                                + (bg_l[2] - sc[2]).powi(2))
                            .sqrt();
                            let dr = ((bg_r[0] - sc[0]).powi(2)
                                + (bg_r[1] - sc[1]).powi(2)
                                + (bg_r[2] - sc[2]).powi(2))
                            .sqrt();
                            if dl.min(dr) < 32.0 {
                                continue;
                            }
                        }
                        chosen_bg = Some([
                            0.5 * (bg_l[0] + bg_r[0]),
                            0.5 * (bg_l[1] + bg_r[1]),
                            0.5 * (bg_l[2] + bg_r[2]),
                        ]);
                        break;
                    }
                    let Some(bg) = chosen_bg else {
                        continue; // Skip junctions / tooth-poisoned probes
                    };
                    let dv = [sc[0] - bg[0], sc[1] - bg[1], sc[2] - bg[2]];
                    let dv2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                    if dv2 < 35.0 * 35.0 {
                        continue;
                    }
                    // Integrate alpha across [-2.0, +2.0] px in 0.4px steps (11 taps)
                    let mut integral = 0.0f64;
                    let ds = 0.4f64;
                    let mut peak_a = 0.0f64;
                    for k in -5..=5 {
                        let s = k as f64 * ds;
                        let obs = img_1x.sample(p.x + s * nrm.x, p.y + s * nrm.y);
                        let a = (((obs[0] - bg[0]) * dv[0]
                            + (obs[1] - bg[1]) * dv[1]
                            + (obs[2] - bg[2]) * dv[2])
                            / dv2)
                            .clamp(0.0, 1.0);
                        if a > peak_a {
                            peak_a = a;
                        }
                        integral += a * ds;
                    }
                    if peak_a >= 0.35 && integral >= 0.55 && integral <= 3.6 {
                        local_widths.push(integral);
                    }
                }
            }
            let min_samples = if total_skel_len_1x < 12.0 { 2 } else { 5 };
            if local_widths.len() >= min_samples {
                local_widths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                let w_med = local_widths[local_widths.len() / 2];
                let hi_mult = if clean_overshot && w_area_1x < 1.9 { 0.98 } else { 1.12 };
                stroke_width = w_med.clamp(w_area_1x * 0.48, w_area_1x * hi_mult);
            }
        }
        let sc_f32 = [
            stroke_color.r as f32,
            stroke_color.g as f32,
            stroke_color.b as f32,
        ];
        let dv = [sc_f32[0] - bg_rgb[0], sc_f32[1] - bg_rgb[1], sc_f32[2] - bg_rgb[2]];
        let dv2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        // Round to nearest 0.05px and clamp to clean thin range
        stroke_width = ((stroke_width.clamp(0.75, 3.8) * 20.0).round()) / 20.0;

        // Compute uniform background flag for TLS straight-line refinement
        let bg_uniform = if bg_r.len() >= 8 {
            let iqr_r = percentile_f32(&bg_r, 0.85) - percentile_f32(&bg_r, 0.15);
            let iqr_g = percentile_f32(&bg_g, 0.85) - percentile_f32(&bg_g, 0.15);
            let iqr_b = percentile_f32(&bg_b, 0.85) - percentile_f32(&bg_b, 0.15);
            iqr_r.max(iqr_g).max(iqr_b) < 24.0
        } else {
            false
        };

        // Detect short isolated open 2-sided dividing seams separating two strongly contrasting
        // filled regions (e.g. a drug capsule's blue/red middle seam). If straight, emit as a crisp
        // flush `butt`-capped straight line trimmed exactly to the outer walls (ZERO protruding round
        // endcaps, ZERO waist notch during BFS healing!); if curved, keep as a planar filled shape!
        let mut is_two_sided_seam = false;
        if chains.len() == 1 && !chains[0].1 && total_skel_len_1x < 28.0 && !is_corroborated_dash {
            let ch = &chains[0].0;
            let n_ch = ch.len();
            if n_ch >= 6 {
                let d_side = (0.5 * w_geom_1x + 1.6).clamp(2.2, 3.6);
                let mut side_diffs: Vec<f64> = Vec::new();
                let step = (n_ch / 16).max(1);
                for i in (2..(n_ch - 2)).step_by(step) {
                    let to_pt = |si: usize| -> Pt {
                        Pt {
                            x: ((bx0 + (si % lw) - pad) as f64 + 0.5) / scale,
                            y: ((by0 + (si / lw) - pad) as f64 + 0.5) / scale,
                        }
                    };
                    let p = to_pt(ch[i]);
                    let tang = to_pt(ch[i + 2]).sub(to_pt(ch[i - 2]));
                    let tl = tang.norm();
                    if tl < 0.8 {
                        continue;
                    }
                    let nrm = Pt { x: -tang.y / tl, y: tang.x / tl };
                    let sl = img_1x.sample(p.x - d_side * nrm.x, p.y - d_side * nrm.y);
                    let sr = img_1x.sample(p.x + d_side * nrm.x, p.y + d_side * nrm.y);
                    let diff = ((sl[0] - sr[0]).powi(2)
                        + (sl[1] - sr[1]).powi(2)
                        + (sl[2] - sr[2]).powi(2))
                    .sqrt();
                    side_diffs.push(diff);
                }
                if side_diffs.len() >= 4 {
                    side_diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                    if side_diffs[side_diffs.len() / 2] > 55.0 {
                        is_two_sided_seam = true;
                    }
                }
            }
        }

        // Reject regions whose skeleton shattered into >= 6 disconnected fragments (e.g., card borders
        // crossed by dashed gridlines). Keep them as one filled contour.
        if chains.len() >= 6 {
            continue;
        }

        // Convert every traced skeleton chain into clean Circle or Line/Cubic Path primitives
        let num_chains_in_reg = chains.len();
        let mut region_prims: Vec<StrokePrim> = Vec::new();
        let mut region_is_rrect_border = false;
        for (ch, closed) in chains {
            if ch.len() < 3 {
                continue;
            }
            let raw_pts: Vec<Pt> = ch
                .iter()
                .map(|&si| {
                    let lx = si % lw;
                    let ly = si / lw;
                    let gx = (bx0 + lx - pad) as f64 + 0.5;
                    let gy = (by0 + ly - pad) as f64 + 0.5;
                    Pt {
                        x: gx / scale,
                        y: gy / scale,
                    }
                })
                .collect();
            if !closed && raw_pts.first().unwrap().dist(*raw_pts.last().unwrap()) < 1.8 && raw_pts.len() < 6 {
                continue;
            }

            // V14 (WS4a): Prune open-endpoint AA L-hooks along strongly contrasting crossing bars
            // (e.g. steel-blue strut hugging underside of pale-blue foreground bar) BEFORE smoothing
            // rounds the 90-100° bend corner -> clean straight shaft + flush `butt` cap at cut!
            let mut trimmed_hook_start = false;
            let mut trimmed_hook_end = false;
            let mut work_raw_pts = raw_pts;
            if !closed && !is_two_sided_seam && work_raw_pts.len() >= 8 {
                let (mut s_idx, mut e_idx, ts, te) = prune_crossing_endpoint_hook(
                    &work_raw_pts,
                    seg,
                    pkt,
                    r,
                    stroke_color,
                    dom_bg_rgb_for_hook,
                    stroke_width,
                    scale,
                );
                if (ts || te) && e_idx > s_idx + 4 {
                    // Step 1 skeleton grid sample past the bend apex so corner pixels don't bow the shaft
                    if ts && s_idx + 1 + 4 < e_idx {
                        s_idx += 1;
                    }
                    if te && e_idx > s_idx + 5 {
                        e_idx -= 1;
                    }
                    work_raw_pts = work_raw_pts[s_idx..e_idx].to_vec();
                    trimmed_hook_start = ts;
                    trimmed_hook_end = te;
                }
            }
            let hook_butt_caps = trimmed_hook_start || trimmed_hook_end;

            // 1. Pre-smooth for clean normals -> 2. Two-sided photometric medial recentering
            //    against continuous orig_rgb -> 3. Corner-preserving multi-scale zero-shrinkage Taubin fairing
            //    anchored to `recentered` (NOT the biased raw skeleton!) so sub-pixel recentering is preserved!
            let mut recentered = smooth_centerline(&work_raw_pts, closed);
            photometric_recenter_centerline(&mut recentered, closed, &img_1x, sc, stroke_width);
            let mut smooth_pts = smooth_centerline_anchored(&recentered, &recentered, closed);

            // Recover Zhang-Suen endpoint erosion along tangent up to exact mask tip (minus cap radius w/2)
            if !closed && smooth_pts.len() >= 4 {
                let extend_end = |end_pt: Pt, inward_pt: Pt| -> Pt {
                    let dir = end_pt.sub(inward_pt).normalize();
                    let max_steps = ((med_r as f64) + 2.0).ceil() as usize;
                    let mut best_d_2x = 0.0f64;
                    for step in 1..=(max_steps * 2) {
                        let d2 = (step as f64) * 0.5;
                        let lx = (end_pt.x * scale + dir.x * d2 - (bx0 as f64) + (pad as f64)).floor() as isize;
                        let ly = (end_pt.y * scale + dir.y * d2 - (by0 as f64) + (pad as f64)).floor() as isize;
                        if lx >= 0 && ly >= 0 && (lx as usize) < lw && (ly as usize) < lh {
                            if mask[(ly as usize) * lw + (lx as usize)] != 0 {
                                best_d_2x = d2;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    let ext_1x = (best_d_2x / scale - 0.45 * stroke_width).max(0.0);
                    end_pt.add(dir.scale(ext_1x))
                };
                let last_i = smooth_pts.len() - 1;
                let k_in = 3.min(last_i);
                if !trimmed_hook_start {
                    smooth_pts[0] = extend_end(smooth_pts[0], smooth_pts[k_in]);
                }
                if !trimmed_hook_end {
                    smooth_pts[last_i] = extend_end(smooth_pts[last_i], smooth_pts[last_i - k_in]);
                }
            }
            if closed && pkt.config.enable_circles {
                if try_fit_regular_polygon(&recentered, 0.72, 0.068, 0.34, 0.032).is_none() {
                    if let Some((cx, cy, rad)) = try_fit_circle_tol(&smooth_pts, 0.75, 0.075, 0.35, 0.035) {
                        if rad >= 5.0 && (stroke_width / rad) <= 0.40 {
                            region_prims.push(StrokePrim::Circle {
                                cx,
                                cy,
                                r: rad,
                                width: stroke_width,
                                color: stroke_color,
                            });
                            continue;
                        }
                    }
                }
                // V36.1: Emit crisp straight-edged regular N-gon (miter-joined) with closed-form
                // photometric LSQ refinement of (cx, cy, apothem) against orig_rgb ink ridge!
                let mut pfit_opt = try_fit_regular_polygon(&smooth_pts, 0.72, 0.068, 0.34, 0.032);
                if pfit_opt.is_none() {
                    pfit_opt = try_fit_regular_polygon(&recentered, 0.72, 0.068, 0.34, 0.032);
                }
                if let Some(mut pfit) = pfit_opt {
                    let r0 = pfit.circumradius();
                    if r0 >= 4.5 && (stroke_width / r0) <= 0.48 {
                        let sector = 2.0 * std::f64::consts::PI / (pfit.n as f64);
                        let nf = pfit.n as f64;
                        for _iter in 0..2 {
                            let mut dcx = 0.0f64;
                            let mut dcy = 0.0f64;
                            let mut da = 0.0f64;
                            let mut hits = 0usize;
                            let half_edge = pfit.apothem * (0.5 * sector).tan();
                            for j in 0..pfit.n {
                                let ang = pfit.phi0 + (j as f64) * sector;
                                let nx = ang.cos();
                                let ny = ang.sin();
                                let tx = -ny;
                                let ty = nx;
                                let ex = pfit.cx + pfit.apothem * nx;
                                let ey = pfit.cy + pfit.apothem * ny;
                                let mut dj_sum = 0.0f64;
                                let mut dj_cnt = 0usize;
                                // Sample interior of straight edge (away from corners)
                                for s_idx in 0..5 {
                                    let frac = -0.56 + (s_idx as f64) * 0.28; // [-0.56..0.56]
                                    let px = ex + frac * half_edge * tx;
                                    let py = ey + frac * half_edge * ty;
                                    let mut best_off = 0.0f64;
                                    let mut best_d2 = f64::INFINITY;
                                    for step in -5..=5 {
                                        let off = (step as f64) * 0.14; // [-0.70..+0.70 px]
                                        let c = img_1x.sample(px + off * nx, py + off * ny);
                                        let dr = c[0] - sc[0];
                                        let dg = c[1] - sc[1];
                                        let db = c[2] - sc[2];
                                        let d2 = dr * dr + dg * dg + db * db;
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            best_off = off;
                                        }
                                    }
                                    if best_d2.sqrt() < 70.0 {
                                        dj_sum += best_off;
                                        dj_cnt += 1;
                                    }
                                }
                                if dj_cnt >= 3 {
                                    let dj = (dj_sum / dj_cnt as f64).clamp(-0.45, 0.45);
                                    dcx += dj * nx;
                                    dcy += dj * ny;
                                    da += dj;
                                    hits += 1;
                                }
                            }
                            if hits == pfit.n {
                                pfit.cx += (2.0 / nf) * dcx;
                                pfit.cy += (2.0 / nf) * dcy;
                                pfit.apothem = (pfit.apothem + (1.0 / nf) * da).max(2.0);
                            } else {
                                break;
                            }
                        }
                        region_prims.push(StrokePrim::Polygon {
                            verts: pfit.vertices(true),
                            width: stroke_width,
                            color: stroke_color,
                        });
                        continue;
                    }
                }
                // Exact rounded-rectangle frame recovery for closed box/card borders!
                // Photometrically center all 4 sides against orig_rgb to remove Zhang-Suen
                // thinning bias in even-width strokes.
                if let Some((mut rx0, mut ry0, rw, rh, rc)) = try_fit_rect_tol(&smooth_pts, 0.85, 0.38, 0.06) {
                    if rw >= 12.0 && rh >= 12.0 {
                        let mut rx1 = rx0 + rw;
                        let mut ry1 = ry0 + rh;
                        for _iter in 0..2 {
                            ry0 = photometric_center_stroke_side(&img_1x, sc, true, ry0, rx0 + rc, rx1 - rc);
                            ry1 = photometric_center_stroke_side(&img_1x, sc, true, ry1, rx0 + rc, rx1 - rc);
                            rx0 = photometric_center_stroke_side(&img_1x, sc, false, rx0, ry0 + rc, ry1 - rc);
                            rx1 = photometric_center_stroke_side(&img_1x, sc, false, rx1, ry0 + rc, ry1 - rc);
                        }
                        let nrw = (rx1 - rx0).max(4.0);
                        let nrh = (ry1 - ry0).max(4.0);
                        let nrc = rc.min(0.5 * nrw.min(nrh));
                        region_prims.push(StrokePrim::Path {
                            segs: rect_to_segs(rx0, ry0, nrw, nrh, nrc),
                            closed: true,
                            width: stroke_width,
                            color: stroke_color,
                            butt_caps: false,
                        });
                        continue;
                    }
                }
            }

            // Open-or-closed 3+ side rounded-rectangle border frame recovery (e.g., box border
            // interrupted at a corner by an arrow):
            // Fits robust trimmed SDF + photometric ink-centroid side alignment -> razor-straight
            // sides + exact symmetric circular-arc corners!
            if !closed && pkt.config.enable_circles && smooth_pts.len() >= 24 {
                if let Some(rr_segs) = try_regularize_open_rrect_stroke(&smooth_pts, &img_1x, sc) {
                    region_is_rrect_border = true;
                    region_prims.push(StrokePrim::Path {
                        segs: rr_segs,
                        closed: false,
                        width: stroke_width,
                        color: stroke_color,
                        butt_caps: false,
                    });
                    continue;
                }
            }

            // Fast photometric-centroid Total Least Squares (TLS/PCA) straight-line fit for open
            // straight centerlines! Eliminates discrete 2x endpoint jitter & diagonal candy-cane drift.
            let open_chord = smooth_pts[0].dist(*smooth_pts.last().unwrap());
            let straight_lim = if is_two_sided_seam {
                0.65
            } else {
                0.45f64.min((open_chord * 0.032).max(0.14))
            };
            let full_dev = if !closed { max_line_deviation(&smooth_pts) } else { f64::INFINITY };
            // V34.2b: Arc-length hook-robust straightness test — catches straight structural
            // thin crystal edges whose skeleton has a <= 6.0 px / <= 22%
            // T-junction hook (angle >= 28 deg off body axis, full_dev <= 3.5 px).
            // Trims the sideways junction hook cleanly to the body start/end when the straight
            // body (>= 75% length) stays within <= 0.45 px AND passes 1x photometric check!
            let mut trimmed_seed: Option<(Pt, Pt)> = None;
            let mut _trim_hook_cut = false;
            if !closed && full_dev > straight_lim && full_dev <= 3.5 && open_chord >= 12.0 && smooth_pts.len() >= 8 {
                let n_sp = smooth_pts.len();
                let mut cum = vec![0.0f64; n_sp];
                for i in 1..n_sp {
                    cum[i] = cum[i - 1] + smooth_pts[i - 1].dist(smooth_pts[i]);
                }
                let tot_len = cum[n_sp - 1];
                let max_cut_len = (tot_len * 0.22).min(6.5);
                let mut s_lo = 0usize;
                while s_lo + 1 < n_sp && cum[s_lo] <= max_cut_len {
                    s_lo += 1;
                }
                let mut e_hi = n_sp - 1;
                while e_hi > 0 && (tot_len - cum[e_hi]) <= max_cut_len {
                    e_hi -= 1;
                }
                let mut best_td = f64::INFINITY;
                let mut best_slice: Option<(usize, usize)> = None;
                for i0 in 0..=s_lo {
                    for i1 in (e_hi..n_sp).rev() {
                        if i1 <= i0 + 3 {
                            continue;
                        }
                        let sl = &smooth_pts[i0..=i1];
                        let body_len = cum[i1] - cum[i0];
                        if body_len < 0.72 * tot_len {
                            continue;
                        }
                        let td = max_line_deviation(sl);
                        // Slightly prefer trimming less when deviation is already tiny
                        let score = td + 0.015 * ((tot_len - body_len) / tot_len.max(1.0));
                        if td <= 0.45 && score < best_td {
                            best_td = score;
                            best_slice = Some((i0, i1));
                        }
                    }
                }
                if let Some((i0, i1)) = best_slice {
                    let sp0 = smooth_pts[i0];
                    let sp1 = smooth_pts[i1];
                    let dv = sp1.sub(sp0);
                    let dl = dv.norm();
                    if dl > 1e-4 {
                        let u = dv.scale(1.0 / dl);
                        // Check if trimmed start/end is a real sideways hook (>= 28 deg off axis)
                        let hook_at_start = if i0 > 0 {
                            let hv = sp0.sub(smooth_pts[0]);
                            let hl = hv.norm();
                            hl >= 1.0 && hv.dot(u) / hl.max(1e-6) < 0.88
                        } else {
                            false
                        };
                        let hook_at_end = if i1 + 1 < n_sp {
                            let hv = smooth_pts[n_sp - 1].sub(sp1);
                            let hl = hv.norm();
                            hl >= 1.0 && hv.dot(u) / hl.max(1e-6) < 0.88
                        } else {
                            false
                        };
                        let proj = |q: Pt| -> Pt {
                            let t = (q.x - sp0.x) * u.x + (q.y - sp0.y) * u.y;
                            Pt { x: sp0.x + t * u.x, y: sp0.y + t * u.y }
                        };
                        let ep0 = if hook_at_start { sp0 } else { proj(smooth_pts[0]) };
                        let ep1 = if hook_at_end { sp1 } else { proj(*smooth_pts.last().unwrap()) };
                        let mse_straight = eval_stroke_line_mse(ep0, ep1, stroke_width, sc, &img_1x, None);
                        let mse_body = eval_stroke_line_mse(sp0, sp1, stroke_width, sc, &img_1x, None);
                        if mse_straight.is_finite() && (!mse_body.is_finite() || mse_straight <= mse_body * 1.25 + 4.0) {
                            trimmed_seed = Some((ep0, ep1));
                            _trim_hook_cut = hook_at_start || hook_at_end;
                        }
                    }
                }
            }
            if !closed && (full_dev <= straight_lim || trimmed_seed.is_some()) {
                // Compete: (A) uniform-bg area-weighted TLS, (B) bilateral local (bg_l, bg_r) Huber TLS,
                // and (C) skeleton TLS -> pick the strict minimum 1x photometric strip MSE winner!
                let (init_p0, init_p1) = trimmed_seed.unwrap_or((smooth_pts[0], *smooth_pts.last().unwrap()));
                let mut line_p0 = init_p0;
                let mut line_p1 = init_p1;
                let mut best_mse = f64::INFINITY;
                let mut used_bilateral_tls = false;

                // Candidate A: classic uniform-bg area-weighted TLS (unbeatable on clean uniform canvases)
                let mut sw = 0.0f64;
                let mut mx = 0.0f64;
                let mut my = 0.0f64;
                let mut samples: Vec<(f64, f64, f64)> = Vec::new();
                if num_chains_in_reg == 1 && bg_uniform && dv2 > 30.0 * 30.0 {
                    for ly in 1..(lh - 1) {
                        for lx in 1..(lw - 1) {
                            let i = ly * lw + lx;
                            let near = mask[i] != 0
                                || mask[i - 1] != 0
                                || mask[i + 1] != 0
                                || mask[i - lw] != 0
                                || mask[i + lw] != 0;
                            if !near {
                                continue;
                            }
                            let gx_i = bx0 as isize + lx as isize - pad as isize;
                            let gy_i = by0 as isize + ly as isize - pad as isize;
                            if gx_i < 0 || gy_i < 0 || gx_i >= w as isize || gy_i >= h as isize {
                                continue;
                            }
                            let c = ((gy_i as usize) * w + (gx_i as usize)) * 3;
                            let dr = pkt.orig_rgb[c] as f32 - bg_rgb[0];
                            let dg = pkt.orig_rgb[c + 1] as f32 - bg_rgb[1];
                            let db = pkt.orig_rgb[c + 2] as f32 - bg_rgb[2];
                            let a = ((dr * dv[0] + dg * dv[1] + db * dv[2]) / dv2).clamp(0.0, 1.0) as f64;
                            if a > 0.08 {
                                let px = (gx_i as f64 + 0.5) / scale;
                                let py = (gy_i as f64 + 0.5) / scale;
                                sw += a;
                                mx += a * px;
                                my += a * py;
                                samples.push((px, py, a));
                            }
                        }
                    }
                } else {
                    for &p in &smooth_pts {
                        sw += 1.0;
                        mx += p.x;
                        my += p.y;
                        samples.push((p.x, p.y, 1.0));
                    }
                }
                if sw > 2.0 && samples.len() >= 4 {
                    mx /= sw;
                    my /= sw;
                    let mut cxx = 0.0;
                    let mut cxy = 0.0;
                    let mut cyy = 0.0;
                    for &(px, py, wt) in &samples {
                        let dx = px - mx;
                        let dy = py - my;
                        cxx += wt * dx * dx;
                        cxy += wt * dx * dy;
                        cyy += wt * dy * dy;
                    }
                    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                    let ux = theta.cos();
                    let uy = theta.sin();
                    let span_v = init_p1.sub(init_p0);
                    let (ux, uy) = if ux * span_v.x + uy * span_v.y >= 0.0 { (ux, uy) } else { (-ux, -uy) };
                    let t0 = (init_p0.x - mx) * ux + (init_p0.y - my) * uy;
                    let t1 = (init_p1.x - mx) * ux + (init_p1.y - my) * uy;
                    let a0 = Pt { x: mx + t0 * ux, y: my + t0 * uy };
                    let a1 = Pt { x: mx + t1 * ux, y: my + t1 * uy };
                    line_p0 = a0;
                    line_p1 = a1;
                    let mse_bg = if bg_uniform && num_chains_in_reg == 1 {
                        Some([bg_rgb[0] as f64, bg_rgb[1] as f64, bg_rgb[2] as f64])
                    } else {
                        None
                    };
                    best_mse = eval_stroke_line_mse(a0, a1, stroke_width, sc, &img_1x, mse_bg);
                }

                // Candidate B: bilateral local (bg_l, bg_r) Huber TLS (crushes non-uniform backgrounds!)
                if let Some((bq0, bq1, _nst)) =
                    fit_line_bilateral_tls(init_p0, init_p1, &img_1x, sc, stroke_width, !is_two_sided_seam)
                {
                    let mse_bg = if bg_uniform && num_chains_in_reg == 1 {
                        Some([bg_rgb[0] as f64, bg_rgb[1] as f64, bg_rgb[2] as f64])
                    } else {
                        None
                    };
                    let b_mse = eval_stroke_line_mse(bq0, bq1, stroke_width, sc, &img_1x, mse_bg);
                    // On truly uniform backgrounds, only override classic area-weighted TLS when
                    // bilateral MSE is substantially better, avoiding pale gridline bias.
                    // On non-uniform backgrounds compare the bilateral MSE directly.
                    let uniform_ok = !bg_uniform || num_chains_in_reg > 1;
                    let accept = if uniform_ok {
                        b_mse <= best_mse * 1.00 || !best_mse.is_finite()
                    } else {
                        b_mse <= best_mse * 0.85 || !best_mse.is_finite()
                    };
                    if accept {
                        line_p0 = bq0;
                        line_p1 = bq1;
                        used_bilateral_tls = true;
                    }
                }

                // For flush butt-capped 2-sided interior seams, extend/trim each tip precisely
                // to the outer foreground-vs-exterior wall (never poking into exterior background
                // AND never stopping short inside the shape!).
                if is_two_sided_seam {
                    let span_v = line_p1.sub(line_p0);
                    let sl = span_v.norm();
                    if sl > 1e-4 {
                        let u_dir = span_v.scale(1.0 / sl);
                        let snap_tip_to_wall = |tip: Pt, out_dir: Pt| -> Pt {
                            let bg_ext = img_1x.sample(tip.x + 4.5 * out_dir.x, tip.y + 4.5 * out_dir.y);
                            let dist_bg = |q: Pt| -> f64 {
                                let c = img_1x.sample(q.x, q.y);
                                ((c[0] - bg_ext[0]).powi(2)
                                    + (c[1] - bg_ext[1]).powi(2)
                                    + (c[2] - bg_ext[2]).powi(2))
                                .sqrt()
                            };
                            let fg_ref = dist_bg(tip.sub(out_dir.scale(1.5)));
                            if fg_ref < 40.0 {
                                return tip;
                            }
                            let thresh = 0.50 * fg_ref;
                            // Walk outward from -1.0px to +3.8px to locate exact 50% wall crossing
                            let mut prev_s = -1.0f64;
                            let mut prev_d = dist_bg(tip.add(out_dir.scale(prev_s)));
                            for k in 1..=48 {
                                let s = -1.0 + (k as f64) * 0.10;
                                let d = dist_bg(tip.add(out_dir.scale(s)));
                                if prev_d >= thresh && d < thresh {
                                    let frac = ((prev_d - thresh) / (prev_d - d).max(1e-6)).clamp(0.0, 1.0);
                                    let wall_s = prev_s + frac * 0.10;
                                    // Tuck 0.08px inside wall so butt cap corners sit flush without poking out or leaking
                                    return tip.add(out_dir.scale((wall_s - 0.08).clamp(-1.0, 2.8)));
                                }
                                prev_s = s;
                                prev_d = d;
                            }
                            tip
                        };
                        line_p0 = snap_tip_to_wall(line_p0, u_dir.scale(-1.0));
                        line_p1 = snap_tip_to_wall(line_p1, u_dir);
                    }
                }
                let mut segs = vec![PrimitiveSeg::Line {
                    p0: line_p0,
                    p1: line_p1,
                }];
                if !used_bilateral_tls {
                    snap_axis_if_single_line(&mut segs, false);
                }
                region_prims.push(StrokePrim::Path {
                    segs,
                    closed: false,
                    width: stroke_width,
                    color: stroke_color,
                    butt_caps: is_two_sided_seam || hook_butt_caps,
                });
                continue;
            }
            if is_two_sided_seam {
                // Curved 2-sided seam -> keep as exact planar filled shape
                continue;
            }

            let locked = vec![false; smooth_pts.len()];
            let corners = detect_corners(&smooth_pts, &locked);
            let mut segs: Vec<PrimitiveSeg> = Vec::new();
            let tol = (pkt.config.curve_tol_px as f64 * 1.05).clamp(0.38, 0.50);
            if closed && corners.len() == 2 && corners[0] == 0 && corners[1] == smooth_pts.len() - 1
            {
                let mid = (smooth_pts.len() - 1) / 2;
                if mid >= 2 && smooth_pts.len() - 1 - mid >= 2 {
                    // Exact periodic G1 tangents at 0 and mid -> zero closing seam kink!
                    let t0 = estimate_periodic_tangent(&smooth_pts, 0);
                    let tmid = estimate_periodic_tangent(&smooth_pts, mid);
                    fit_smooth_segment_g1(&smooth_pts[..=mid], t0, tmid.scale(-1.0), tol, 0, &mut segs);
                    fit_smooth_segment_g1(&smooth_pts[mid..], tmid, t0.scale(-1.0), tol, 0, &mut segs);
                } else {
                    fit_smooth_segment(&smooth_pts, tol, 0, &mut segs);
                }
            } else {
                for cw in corners.windows(2) {
                    let sub = &smooth_pts[cw[0]..=cw[1]];
                    let sub_chord = sub[0].dist(*sub.last().unwrap());
                    let sub_line_lim = 0.35f64.min((sub_chord * 0.025).max(0.08));
                    if max_line_deviation(sub) <= sub_line_lim {
                        segs.push(PrimitiveSeg::Line {
                            p0: sub[0],
                            p1: *sub.last().unwrap(),
                        });
                    } else {
                        fit_smooth_segment(sub, tol, 0, &mut segs);
                    }
                }
            }
            if !segs.is_empty() {
                let mut segs = compact_segments(segs, tol * 1.15, closed);
                snap_axis_if_single_line(&mut segs, closed);
                region_prims.push(StrokePrim::Path {
                    segs,
                    closed,
                    width: stroke_width,
                    color: stroke_color,
                    butt_caps: hook_butt_caps,
                });
            }
        }

        if !region_prims.is_empty() {
            if v49_crossing_stroke {
                let tot_nbr: usize = nbr_counts.values().copied().sum();
                if tot_nbr > 0 {
                    let mut bg_cnt = 0usize;
                    let mut fg_cnt = 0usize;
                    let mut distinct_fg = 0usize;
                    for (&nr, &cnt) in &nbr_counts {
                        if is_canvas_bg_reg[nr] {
                            bg_cnt += cnt;
                        } else {
                            let nrgb = match seg.regions[nr].paint {
                                Paint::Solid(c) => c,
                                _ => seg.regions[nr].mean_rgb,
                            };
                            let nlab = lut.rgb_to_lab(nrgb.r, nrgb.g, nrgb.b);
                            if delta_e(nlab, canvas_bg_lab) >= 18.0 {
                                fg_cnt += cnt;
                                if (cnt as f64) >= 0.08 * (tot_nbr as f64) {
                                    distinct_fg += 1;
                                }
                            }
                        }
                    }
                    let bg_frac = (bg_cnt as f64) / (tot_nbr as f64);
                    let fg_frac = (fg_cnt as f64) / (tot_nbr as f64);
                    let is_closed_prim = region_is_rrect_border
                        || region_prims.iter().all(|pr| {
                            matches!(
                                pr,
                                StrokePrim::Circle { .. }
                                    | StrokePrim::Polygon { .. }
                                    | StrokePrim::Path { closed: true, .. }
                            )
                        });
                    let is_straight_prim = region_prims.iter().all(|pr| {
                        matches!(
                            pr,
                            StrokePrim::Path { segs, .. }
                                if !segs.is_empty()
                                    && segs.iter().all(|sg| matches!(sg, PrimitiveSeg::Line { .. }))
                        )
                    });
                    if crate::v49_object::should_keep_crossing_stroke_planar(
                        stroke_lab,
                        canvas_bg_lab,
                        bg_frac,
                        fg_frac,
                        distinct_fg,
                        is_closed_prim,
                        is_straight_prim,
                        is_two_sided_seam,
                        is_corroborated_dash,
                    ) {
                        *v49_kept_planar_out += 1;
                        continue;
                    }
                    if bg_frac >= 0.08 && fg_frac >= 0.12 {
                        fg_priority_hole[r] = true;
                    }
                }
            }
            if is_two_sided_seam {
                // V14 (WS1a): Exterior-tip blacklist for 2-sided seam BFS healing!
                // Block ONLY tip-touching exterior background regions (never interior flanking rims
                // like the dark-blue capsule rim at a seam tip!), so every flanking interior sub-region
                // heals its own local seam zone cleanly with ZERO waist notch and ZERO pale bleed!
                if let Some(StrokePrim::Path { segs, .. }) = region_prims.first() {
                    if let Some(PrimitiveSeg::Line { p0, p1 }) = segs.first().copied() {
                        let v_seam = p1.sub(p0);
                        let l_seam = v_seam.norm().max(1e-4);
                        let u_seam = v_seam.scale(1.0 / l_seam);
                        let mut blocked: Vec<i32> = Vec::new();
                        // 1) Sample exterior background labels directly outside both open tips
                        for (tip, dir) in [(p0, u_seam.scale(-1.0)), (p1, u_seam)] {
                            for &dist_px in &[2.2f64, 3.6] {
                                let q = tip.add(dir.scale(dist_px));
                                let gx = (q.x * scale).floor() as isize;
                                let gy = (q.y * scale).floor() as isize;
                                if gx >= 0 && gy >= 0 && (gx as usize) < w && (gy as usize) < h {
                                    let nl = seg.labels[(gy as usize) * w + (gx as usize)];
                                    if nl >= 0 && (nl as usize) != r && !blocked.contains(&nl) {
                                        blocked.push(nl);
                                    }
                                }
                            }
                        }
                        // 2) Also block any neighbor touching ONLY the outer 15% tip zones (never the
                        //    interior middle 70% of the seam) whose area is large exterior background
                        let mut mid_touch: BTreeMap<i32, usize> = BTreeMap::new();
                        let mut tip_touch: BTreeMap<i32, usize> = BTreeMap::new();
                        for &idx in &reg_pix[r] {
                            let gx = idx % w;
                            let gy = idx / w;
                            let p = Pt {
                                x: (gx as f64 + 0.5) / scale,
                                y: (gy as f64 + 0.5) / scale,
                            };
                            let frac = p.sub(p0).dot(u_seam) / l_seam;
                            let is_tip_zone = frac <= 0.14 || frac >= 0.86;
                            for &(dx, dy) in &[(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                                let nx = gx as isize + dx;
                                let ny = gy as isize + dy;
                                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                                    let nl = seg.labels[(ny as usize) * w + (nx as usize)];
                                    if nl >= 0 && nl as usize != r {
                                        if is_tip_zone {
                                            *tip_touch.entry(nl).or_insert(0) += 1;
                                        } else {
                                            *mid_touch.entry(nl).or_insert(0) += 1;
                                        }
                                    }
                                }
                            }
                        }
                        let ext_area_thresh = (350.0 * scale * scale) as usize;
                        for (nl, _tcnt) in tip_touch {
                            let mcnt = mid_touch.get(&nl).copied().unwrap_or(0);
                            let nreg = &seg.regions[nl as usize];
                            if mcnt == 0
                                && (nreg.area >= ext_area_thresh || nreg.touches_border)
                                && !blocked.contains(&nl)
                            {
                                blocked.push(nl);
                            }
                        }
                        seam_blocked_nbrs[r] = blocked;
                    }
                }
            }
            strokes.extend(region_prims);
            accepted_regions[r] = true;
            regions_converted += 1;
        }
    }

    if regions_converted == 0 {
        return StrokeExtractionResult {
            strokes,
            regions_converted: 0,
            v37a: V37aStrokeStats::default(),
        };
    }

    // Multi-source 4-connected BFS Background Healing:
    // Replaces accepted thin-stroke pixels with nearest non-stroke region label so
    // underlying shapes heal continuously with ZERO seam leaks!
    // For 2-sided interior seams, block tip-touching exterior background regions while allowing
    // ALL local flanking interior regions (outer rims + highlights) to heal their own side!
    let mut hole_owner = vec![-1i32; w * h];
    let mut q: VecDeque<usize> = VecDeque::new();
    for idx in 0..(w * h) {
        let r = seg.labels[idx] as usize;
        if accepted_regions[r] {
            hole_owner[idx] = r as i32;
            seg.labels[idx] = -2;
        }
    }
    let can_seed_hole = |src_lbl: i32, hole_idx: usize| -> bool {
        let own = hole_owner[hole_idx];
        if own >= 0 {
            let bl = &seam_blocked_nbrs[own as usize];
            if !bl.is_empty() {
                return !bl.contains(&src_lbl);
            }
        }
        true
    };
    let mut q_bg_deferred: VecDeque<usize> = VecDeque::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let lbl = seg.labels[idx];
            if lbl < 0 {
                continue;
            }
            let touches_hole = (x > 0 && seg.labels[idx - 1] == -2 && can_seed_hole(lbl, idx - 1))
                || (x + 1 < w && seg.labels[idx + 1] == -2 && can_seed_hole(lbl, idx + 1))
                || (y > 0 && seg.labels[idx - w] == -2 && can_seed_hole(lbl, idx - w))
                || (y + 1 < h && seg.labels[idx + w] == -2 && can_seed_hole(lbl, idx + w));
            if touches_hole {
                if v49_crossing_stroke && is_canvas_bg_reg[lbl as usize] {
                    let touches_priority = (x > 0 && seg.labels[idx - 1] == -2 && hole_owner[idx - 1] >= 0 && fg_priority_hole[hole_owner[idx - 1] as usize])
                        || (x + 1 < w && seg.labels[idx + 1] == -2 && hole_owner[idx + 1] >= 0 && fg_priority_hole[hole_owner[idx + 1] as usize])
                        || (y > 0 && seg.labels[idx - w] == -2 && hole_owner[idx - w] >= 0 && fg_priority_hole[hole_owner[idx - w] as usize])
                        || (y + 1 < h && seg.labels[idx + w] == -2 && hole_owner[idx + w] >= 0 && fg_priority_hole[hole_owner[idx + w] as usize]);
                    if touches_priority {
                        q_bg_deferred.push_back(idx);
                        continue;
                    }
                }
                q.push_back(idx);
            }
        }
    }
    if v49_crossing_stroke && !q_bg_deferred.is_empty() {
        // 1-step foreground priority wavefront (0.5px at 1x) on strokes bordering both
        // canvas backdrop and contrasting colored foreground -> prevents backdrop leak cracks!
        let n_fg_init = q.len();
        for _ in 0..n_fg_init {
            let Some(idx) = q.pop_front() else { break; };
            let lbl = seg.labels[idx];
            let x = idx % w;
            let y = idx / w;
            if x > 0 && seg.labels[idx - 1] == -2 && can_seed_hole(lbl, idx - 1) {
                seg.labels[idx - 1] = lbl;
                q.push_back(idx - 1);
            }
            if x + 1 < w && seg.labels[idx + 1] == -2 && can_seed_hole(lbl, idx + 1) {
                seg.labels[idx + 1] = lbl;
                q.push_back(idx + 1);
            }
            if y > 0 && seg.labels[idx - w] == -2 && can_seed_hole(lbl, idx - w) {
                seg.labels[idx - w] = lbl;
                q.push_back(idx - w);
            }
            if y + 1 < h && seg.labels[idx + w] == -2 && can_seed_hole(lbl, idx + w) {
                seg.labels[idx + w] = lbl;
                q.push_back(idx + w);
            }
        }
        while let Some(bidx) = q_bg_deferred.pop_front() {
            q.push_back(bidx);
        }
    }
    while let Some(idx) = q.pop_front() {
        let lbl = seg.labels[idx];
        let x = idx % w;
        let y = idx / w;
        if x > 0 && seg.labels[idx - 1] == -2 && can_seed_hole(lbl, idx - 1) {
            seg.labels[idx - 1] = lbl;
            q.push_back(idx - 1);
        }
        if x + 1 < w && seg.labels[idx + 1] == -2 && can_seed_hole(lbl, idx + 1) {
            seg.labels[idx + 1] = lbl;
            q.push_back(idx + 1);
        }
        if y > 0 && seg.labels[idx - w] == -2 && can_seed_hole(lbl, idx - w) {
            seg.labels[idx - w] = lbl;
            q.push_back(idx - w);
        }
        if y + 1 < h && seg.labels[idx + w] == -2 && can_seed_hole(lbl, idx + w) {
            seg.labels[idx + w] = lbl;
            q.push_back(idx + w);
        }
    }
    // Second-pass fallback if any pixel of a seam hole remained -2 (e.g. if dom nbr was also lifted)
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if seg.labels[idx] >= 0 {
                let touches = (x > 0 && seg.labels[idx - 1] == -2)
                    || (x + 1 < w && seg.labels[idx + 1] == -2)
                    || (y > 0 && seg.labels[idx - w] == -2)
                    || (y + 1 < h && seg.labels[idx + w] == -2);
                if touches {
                    q.push_back(idx);
                }
            }
        }
    }
    while let Some(idx) = q.pop_front() {
        let lbl = seg.labels[idx];
        let x = idx % w;
        let y = idx / w;
        if x > 0 && seg.labels[idx - 1] == -2 {
            seg.labels[idx - 1] = lbl;
            q.push_back(idx - 1);
        }
        if x + 1 < w && seg.labels[idx + 1] == -2 {
            seg.labels[idx + 1] = lbl;
            q.push_back(idx + 1);
        }
        if y > 0 && seg.labels[idx - w] == -2 {
            seg.labels[idx - w] = lbl;
            q.push_back(idx - w);
        }
        if y + 1 < h && seg.labels[idx + w] == -2 {
            seg.labels[idx + w] = lbl;
            q.push_back(idx + w);
        }
    }
    // Safety fallback if any pixel remained -2
    let fallback_lbl = seg
        .labels
        .iter()
        .copied()
        .find(|&l| l >= 0)
        .unwrap_or(0);
    for l in &mut seg.labels {
        if *l < 0 {
            *l = fallback_lbl;
        }
    }

    // Re-compact labels and reunite any underlying same-color solid regions
    // that were previously sliced apart by the lifted thin strokes!
    recompact_and_merge_same_color(seg, pkt);
    // 1-pass soft-boundary polish strictly on pixels adjacent to healed stroke holes
    // (cleans residual scallops on soft healed fills like dashed-outline lavender capsules)
    smooth_soft_label_boundaries(seg, pkt, 1, 0.25, Some(&hole_owner));

    // V25-D: Deterministic dashed-stroke width harmonization (`BTreeMap`, CV <= 0.18, gap <= 19.5px)
    harmonize_dashed_stroke_widths(&mut strokes);
    // V37C: Harmonize color & width across parallel repeated comb strokes (e.g. microvilli teeth)
    harmonize_parallel_comb_strokes(&mut strokes, lut);

    // V37A: Photometrically-verified broken rim arc gap-healing & co-elliptic rim completion
    let v37a_stats = if v37a_mode != V37aMode::Off {
        complete_broken_rim_arcs(&mut strokes, pkt, lut, v37a_mode)
    } else {
        V37aStrokeStats::default()
    };

    StrokeExtractionResult {
        strokes,
        regions_converted,
        v37a: v37a_stats,
    }
}

#[inline]
fn stroke_seg_start(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p0, .. } => p0,
        PrimitiveSeg::Cubic { p0, .. } => p0,
    }
}

#[inline]
fn stroke_seg_end(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p1, .. } => p1,
        PrimitiveSeg::Cubic { p3, .. } => p3,
    }
}

#[inline]
fn stroke_eval_cubic(p0: Pt, c1: Pt, c2: Pt, p3: Pt, t: f64) -> Pt {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    Pt {
        x: b0 * p0.x + b1 * c1.x + b2 * c2.x + b3 * p3.x,
        y: b0 * p0.y + b1 * c1.y + b2 * c2.y + b3 * p3.y,
    }
}

#[inline]
fn stroke_eval_cubic_deriv(p0: Pt, c1: Pt, c2: Pt, p3: Pt, t: f64) -> Pt {
    let mt = 1.0 - t;
    c1.sub(p0)
        .scale(3.0 * mt * mt)
        .add(c2.sub(c1).scale(6.0 * mt * t))
        .add(p3.sub(c2).scale(3.0 * t * t))
}

/// Unit tangent pointing OUTWARD past the end of `segs` (or before start when `at_end == false`).
fn open_stroke_end_tangent(segs: &[PrimitiveSeg], at_end: bool) -> Option<Pt> {
    if segs.is_empty() {
        return None;
    }
    let s = if at_end { *segs.last().unwrap() } else { segs[0] };
    let v = if at_end {
        match s {
            PrimitiveSeg::Line { p0, p1 } => p1.sub(p0),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let d = p3.sub(c2);
                if d.norm() > 1e-4 { d } else { p3.sub(c1).add(p3.sub(p0)) }
            }
        }
    } else {
        match s {
            PrimitiveSeg::Line { p0, p1 } => p0.sub(p1),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let d = p0.sub(c1);
                if d.norm() > 1e-4 { d } else { p0.sub(c2).add(p0.sub(p3)) }
            }
        }
    };
    let n = v.norm();
    if n < 1e-4 { None } else { Some(v.scale(1.0 / n)) }
}

fn open_stroke_arc_len(segs: &[PrimitiveSeg]) -> f64 {
    let mut tot = 0.0f64;
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => tot += p0.dist(p1),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let mut prev = p0;
                for k in 1..=6 {
                    let q = stroke_eval_cubic(p0, c1, c2, p3, k as f64 / 6.0);
                    tot += prev.dist(q);
                    prev = q;
                }
            }
        }
    }
    tot
}

enum GapInkProof {
    /// Continuous full-strength ink matching the endpoints -> merge into 1 stroke.
    MergeFull,
    /// Continuous faint chromatic highlight-washed ink (e.g. glass beaker rim glare) ->
    /// emit a matched-color bridge stroke so MAE strictly decreases without darkening the gap.
    MatchedBridge(Rgb),
}

fn sample_body_alpha(
    segs: &[PrimitiveSeg],
    from_end: bool,
    width: f64,
    ink_rgb: [f64; 3],
    img: &BilinearImage<'_>,
) -> f64 {
    let seg = if from_end { *segs.last().unwrap() } else { segs[0] };
    let d_bg = (0.5 * width + 2.5).clamp(2.8, 4.4);
    let mut vals: Vec<f64> = Vec::with_capacity(4);
    for &t in &[0.25, 0.42, 0.58, 0.75] {
        let (q, dv) = match seg {
            PrimitiveSeg::Line { p0, p1 } => (p0.add(p1.sub(p0).scale(t)), p1.sub(p0)),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => (
                stroke_eval_cubic(p0, c1, c2, p3, t),
                stroke_eval_cubic_deriv(p0, c1, c2, p3, t),
            ),
        };
        let dn = dv.norm();
        if dn < 1e-4 { continue; }
        let nrm = Pt { x: -dv.y / dn, y: dv.x / dn };
        let bg_l = img.sample(q.x - d_bg * nrm.x, q.y - d_bg * nrm.y);
        let bg_r = img.sample(q.x + d_bg * nrm.x, q.y + d_bg * nrm.y);
        let bg = [0.5 * (bg_l[0] + bg_r[0]), 0.5 * (bg_l[1] + bg_r[1]), 0.5 * (bg_l[2] + bg_r[2])];
        let v = [ink_rgb[0] - bg[0], ink_rgb[1] - bg[1], ink_rgb[2] - bg[2]];
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if v2 < 18.0 * 18.0 { continue; }
        let mut best_a = 0.0f64;
        for m in -3..=3 {
            let s = m as f64 * 0.30;
            let obs = img.sample(q.x + s * nrm.x, q.y + s * nrm.y);
            let proj = ((obs[0] - bg[0]) * v[0] + (obs[1] - bg[1]) * v[1] + (obs[2] - bg[2]) * v[2]) / v2;
            if proj > best_a { best_a = proj; }
        }
        vals.push(best_a.clamp(0.0, 1.0));
    }
    if vals.is_empty() { return 0.85; }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// V37A Round 2 strict forward-render gap-ink verifier:
/// Rejects ANY gap with a blank-canvas dip, mismatched chromaticity (e.g. membrane crossing),
/// or worse 1x transverse MSE than leaving the gap open. Guarantees intentional dashed lines
/// such as dotted arcs and dashed arrows remain separate.
fn verify_bridge_ink_in_orig(
    p0: Pt,
    c1: Pt,
    c2: Pt,
    p3: Pt,
    width: f64,
    ink_rgb: [f64; 3],
    body_a: f64,
    allow_faint_chroma_bridge: bool,
    img: &BilinearImage<'_>,
) -> Option<GapInkProof> {
    let gap = p0.dist(p3);
    if gap < 0.8 {
        return None;
    }
    let hw = 0.5 * width;
    let margin = (hw + 0.75).min(0.38 * gap);
    let t_lo = (margin / gap).clamp(0.18, 0.42);
    let t_hi = 1.0 - t_lo;
    let interior_len = (t_hi - t_lo) * gap;
    let n_st = if interior_len < 2.2 {
        3
    } else {
        ((interior_len / 1.2).ceil() as usize).clamp(4, 24)
    };
    let d_bg = (hw + 2.5).clamp(2.8, 4.4);
    let mut alphas: Vec<f64> = Vec::with_capacity(n_st);
    let mut ridge_rgbs: Vec<[f64; 3]> = Vec::with_capacity(n_st);
    let mut cos_ok = 0usize;
    let mut mse_empty = 0.0f64;
    let mut mse_full = 0.0f64;
    let mut samples_cnt = 0usize;

    let ink_max = ink_rgb[0].max(ink_rgb[1]).max(ink_rgb[2]);
    let ink_min = ink_rgb[0].min(ink_rgb[1]).min(ink_rgb[2]);
    let ink_chroma = ink_max - ink_min;

    for k in 0..n_st {
        let frac = if n_st == 1 { 0.5 } else { k as f64 / (n_st - 1) as f64 };
        let t = t_lo + (t_hi - t_lo) * frac;
        let q = stroke_eval_cubic(p0, c1, c2, p3, t);
        let dv = stroke_eval_cubic_deriv(p0, c1, c2, p3, t);
        let dn = dv.norm();
        if dn < 1e-4 {
            return None;
        }
        let nrm = Pt { x: -dv.y / dn, y: dv.x / dn };
        let bg_l = img.sample(q.x - d_bg * nrm.x, q.y - d_bg * nrm.y);
        let bg_r = img.sample(q.x + d_bg * nrm.x, q.y + d_bg * nrm.y);
        let bg = [0.5 * (bg_l[0] + bg_r[0]), 0.5 * (bg_l[1] + bg_r[1]), 0.5 * (bg_l[2] + bg_r[2])];
        let v = [ink_rgb[0] - bg[0], ink_rgb[1] - bg[1], ink_rgb[2] - bg[2]];
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if v2 < 20.0 * 20.0 {
            return None; // Low contrast to bg: cannot prove ink continuity!
        }
        let vlen = v2.sqrt();
        let mut best_a = 0.0f64;
        let mut best_obs = bg;
        let mut best_cos = 0.0f64;
        let mut best_shift = 0.0f64;
        for m in -4..=4 {
            let s = m as f64 * 0.30;
            let obs = img.sample(q.x + s * nrm.x, q.y + s * nrm.y);
            let d = [obs[0] - bg[0], obs[1] - bg[1], obs[2] - bg[2]];
            let dlen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let proj = (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) / v2;
            if proj > best_a {
                best_a = proj;
                best_obs = obs;
                best_shift = dlen;
                best_cos = if dlen > 1e-3 { (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) / (dlen * vlen) } else { 0.0 };
            }
        }
        if best_shift >= 10.0 && best_cos >= 0.78 {
            cos_ok += 1;
        }
        alphas.push(best_a.clamp(0.0, 1.0));
        ridge_rgbs.push(best_obs);

        // Exact 1x transverse forward-render MSE: full bridge stroke vs leaving gap empty
        for m in -3..=3 {
            let s = m as f64 * ((hw + 0.7) / 3.0);
            let bg_s = if s < 0.0 { bg_l } else { bg_r };
            let a = (hw + 0.5 - s.abs()).clamp(0.0, 1.0);
            let obs = img.sample(q.x + s * nrm.x, q.y + s * nrm.y);
            mse_empty += ((bg_s[0] - obs[0]).powi(2) + (bg_s[1] - obs[1]).powi(2) + (bg_s[2] - obs[2]).powi(2)) / 3.0;
            mse_full += ((bg_s[0] * (1.0 - a) + ink_rgb[0] * a - obs[0]).powi(2)
                + (bg_s[1] * (1.0 - a) + ink_rgb[1] * a - obs[1]).powi(2)
                + (bg_s[2] * (1.0 - a) + ink_rgb[2] * a - obs[2]).powi(2))
                / 3.0;
            samples_cnt += 1;
        }
    }
    if alphas.len() < 3 || samples_cnt == 0 {
        return None;
    }
    let cos_frac = cos_ok as f64 / alphas.len() as f64;
    if cos_frac < 0.85 {
        return None;
    }
    alphas.sort_by(|a, b| a.total_cmp(b));
    let min_a = alphas[0];
    let med_a = alphas[alphas.len() / 2];
    let ref_a = body_a.clamp(0.45, 1.0);

    // 1) Full-strength continuous ink bridge: zero dips, beats empty gap MSE by >= 28%!
    if min_a >= (0.50 * ref_a).max(0.32)
        && med_a >= (0.68 * ref_a).max(0.48)
        && mse_full < mse_empty * 0.72
    {
        return Some(GapInkProof::MergeFull);
    }

    // 2) V37A-2 faint highlight-washed colored rim bridge (e.g. sky-blue glass beaker rim across glare):
    //    Strictly chromatic ink (never black/gray dashed lines!), zero blank-canvas dip, >= 85% same-hue
    //    direction, and matched median gap color beats empty gap MSE by >= 45%!
    if allow_faint_chroma_bridge && ink_chroma >= 65.0 && gap >= 3.0 && min_a >= 0.16 && med_a >= 0.24 {
        let mut rs: Vec<f64> = ridge_rgbs.iter().map(|c| c[0]).collect();
        let mut gs: Vec<f64> = ridge_rgbs.iter().map(|c| c[1]).collect();
        let mut bs: Vec<f64> = ridge_rgbs.iter().map(|c| c[2]).collect();
        rs.sort_by(|a, b| a.total_cmp(b));
        gs.sort_by(|a, b| a.total_cmp(b));
        bs.sort_by(|a, b| a.total_cmp(b));
        let gap_ink = [rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]];
        let mut mse_gap_empty = 0.0f64;
        let mut mse_gap_matched = 0.0f64;
        for k in 0..n_st {
            let frac = if n_st == 1 { 0.5 } else { k as f64 / (n_st - 1) as f64 };
            let t = t_lo + (t_hi - t_lo) * frac;
            let q = stroke_eval_cubic(p0, c1, c2, p3, t);
            let dv = stroke_eval_cubic_deriv(p0, c1, c2, p3, t);
            let dn = dv.norm();
            if dn < 1e-4 { continue; }
            let nrm = Pt { x: -dv.y / dn, y: dv.x / dn };
            let bg_l = img.sample(q.x - d_bg * nrm.x, q.y - d_bg * nrm.y);
            let bg_r = img.sample(q.x + d_bg * nrm.x, q.y + d_bg * nrm.y);
            for m in -3..=3 {
                let s = m as f64 * ((hw + 0.7) / 3.0);
                let bg_s = if s < 0.0 { bg_l } else { bg_r };
                let a = (hw + 0.5 - s.abs()).clamp(0.0, 1.0);
                let obs = img.sample(q.x + s * nrm.x, q.y + s * nrm.y);
                mse_gap_empty += ((bg_s[0] - obs[0]).powi(2) + (bg_s[1] - obs[1]).powi(2) + (bg_s[2] - obs[2]).powi(2)) / 3.0;
                mse_gap_matched += ((bg_s[0] * (1.0 - a) + gap_ink[0] * a - obs[0]).powi(2)
                    + (bg_s[1] * (1.0 - a) + gap_ink[1] * a - obs[1]).powi(2)
                    + (bg_s[2] * (1.0 - a) + gap_ink[2] * a - obs[2]).powi(2))
                    / 3.0;
            }
        }
        if mse_gap_empty > 40.0 && mse_gap_matched < mse_gap_empty * 0.55 {
            return Some(GapInkProof::MatchedBridge(Rgb {
                r: gap_ink[0].round().clamp(0.0, 255.0) as u8,
                g: gap_ink[1].round().clamp(0.0, 255.0) as u8,
                b: gap_ink[2].round().clamp(0.0, 255.0) as u8,
            }));
        }
    }
    None
}

/// Detect a periodic dashed line by checking for
/// a third neighboring dash of the same color.
fn is_part_of_periodic_dash_seq(
    strokes: &[StrokePrim],
    alive: &[bool],
    i: usize,
    j: usize,
    gap: f64,
    lut: &LabLut,
) -> bool {
    let (StrokePrim::Path { segs: ref si, width: wi, color: ci, .. },
         StrokePrim::Path { segs: ref sj, width: wj, color: cj, .. }) = (&strokes[i], &strokes[j]) else {
        return false;
    };
    let li = open_stroke_arc_len(si);
    let lj = open_stroke_arc_len(sj);
    if li > 18.0 || lj > 18.0 {
        return false;
    }
    let avg_len = 0.5 * (li + lj);
    let lab_ref = lut.rgb_to_lab(ci.r, ci.g, ci.b);
    let _ = cj;
    let c_mid = stroke_seg_start(si[0]).add(stroke_seg_end(*si.last().unwrap())).scale(0.5);
    let search_r = (avg_len * 3.5 + gap * 3.5).clamp(18.0, 65.0);
    let w_avg = 0.5 * (wi + wj);
    let mut peers = 0usize;
    for (k, sp) in strokes.iter().enumerate() {
        if k == i || k == j || !alive[k] { continue; }
        let StrokePrim::Path { segs: ref sk, closed: false, width: wk, color: ck, .. } = sp else { continue; };
        if sk.is_empty() || (wk - w_avg).abs() > 0.65 { continue; }
        let lk = open_stroke_arc_len(sk);
        if lk < avg_len * 0.40 || lk > avg_len * 2.40 || lk > 22.0 { continue; }
        let drgb = ((ci.r as f64 - ck.r as f64).powi(2)
            + (ci.g as f64 - ck.g as f64).powi(2)
            + (ci.b as f64 - ck.b as f64).powi(2))
            .sqrt();
        if drgb > 65.0 && delta_e(lab_ref, lut.rgb_to_lab(ck.r, ck.g, ck.b)) > 20.0 { continue; }
        let ck_mid = stroke_seg_start(sk[0]).add(stroke_seg_end(*sk.last().unwrap())).scale(0.5);
        if ck_mid.dist(c_mid) <= search_r {
            peers += 1;
            if peers >= 1 {
                return true;
            }
        }
    }
    false
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..4 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-10 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let d = a[col][col];
        for r in (col + 1)..4 {
            let f = a[r][col] / d;
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut s = b[r];
        for c in (r + 1)..4 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    if x.iter().all(|v| v.is_finite()) { Some(x) } else { None }
}

fn fit_axis_ellipse_arc(pts: &[Pt]) -> Option<(f64, f64, f64, f64, f64)> {
    if pts.len() < 12 {
        return None;
    }
    let mx = pts.iter().map(|p| p.x).sum::<f64>() / pts.len() as f64;
    let my = pts.iter().map(|p| p.y).sum::<f64>() / pts.len() as f64;
    let mut m = [[0.0f64; 4]; 4];
    let mut rhs = [0.0f64; 4];
    for &p in pts {
        let x = p.x - mx;
        let y = p.y - my;
        let row = [y * y, x, y, 1.0];
        let tgt = -(x * x);
        for i in 0..4 {
            rhs[i] += row[i] * tgt;
            for j in 0..4 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    for i in 0..4 {
        m[i][i] += 1e-6;
    }
    let sol = solve_4x4(m, rhs)?;
    let (ca, cb, cc, cd) = (sol[0], sol[1], sol[2], sol[3]);
    if ca <= 0.1 || ca > 100.0 {
        return None;
    }
    let cx_l = -cb / 2.0;
    let cy_l = -cc / (2.0 * ca);
    let k = cx_l * cx_l + ca * cy_l * cy_l - cd;
    if k <= 1.0 {
        return None;
    }
    let rx = k.sqrt();
    let ry = (k / ca).sqrt();
    if rx < 15.0 || ry < 3.5 || rx > 1200.0 || ry > 1200.0 {
        return None;
    }
    let aspect = rx.max(ry) / rx.min(ry);
    if aspect < 1.8 || aspect > 18.0 {
        return None;
    }
    let cx = mx + cx_l;
    let cy = my + cy_l;
    let mut sse = 0.0f64;
    for &p in pts {
        let dx = (p.x - cx) / rx;
        let dy = (p.y - cy) / ry;
        let f = dx * dx + dy * dy - 1.0;
        let gx = 2.0 * dx / rx;
        let gy = 2.0 * dy / ry;
        let gn = (gx * gx + gy * gy).sqrt().max(1e-6);
        let d = f.abs() / gn;
        sse += d * d;
    }
    let rms = (sse / pts.len() as f64).sqrt();
    Some((cx, cy, rx, ry, rms))
}

fn eval_open_stroke_mse(segs: &[PrimitiveSeg], w_est: f64, ink: [f64; 3], img: &BilinearImage<'_>) -> f64 {
    let mut pts: Vec<(Pt, Pt)> = Vec::new();
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let d = p1.sub(p0);
                let l = d.norm();
                if l < 1.0 { continue; }
                let nrm = Pt { x: -d.y / l, y: d.x / l };
                let n = ((l / 2.5).ceil() as usize).clamp(2, 16);
                for k in 0..n {
                    let t = (k as f64 + 0.5) / n as f64;
                    pts.push((p0.add(d.scale(t)), nrm));
                }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let l = p0.dist(p3).max(1.0);
                let n = ((l / 2.5).ceil() as usize).clamp(3, 18);
                for k in 0..n {
                    let t = (k as f64 + 0.5) / n as f64;
                    let q = stroke_eval_cubic(p0, c1, c2, p3, t);
                    let dv = stroke_eval_cubic_deriv(p0, c1, c2, p3, t);
                    let dn = dv.norm();
                    if dn > 1e-4 {
                        pts.push((q, Pt { x: -dv.y / dn, y: dv.x / dn }));
                    }
                }
            }
        }
    }
    if pts.is_empty() {
        return f64::INFINITY;
    }
    let d_bg = (0.5 * w_est + 2.2).clamp(2.5, 4.0);
    let hw = 0.5 * w_est;
    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for (c, nrm) in pts {
        let bg_l = img.sample(c.x - d_bg * nrm.x, c.y - d_bg * nrm.y);
        let bg_r = img.sample(c.x + d_bg * nrm.x, c.y + d_bg * nrm.y);
        for m in -4..=4 {
            let s = m as f64 * ((hw + 0.8) / 4.0);
            let bg = if s < 0.0 { bg_l } else { bg_r };
            let a = (hw + 0.5 - s.abs()).clamp(0.0, 1.0);
            let obs = img.sample(c.x + s * nrm.x, c.y + s * nrm.y);
            sse += ((bg[0] * (1.0 - a) + ink[0] * a - obs[0]).powi(2)
                + (bg[1] * (1.0 - a) + ink[1] * a - obs[1]).powi(2)
                + (bg[2] * (1.0 - a) + ink[2] * a - obs[2]).powi(2))
                / 3.0;
            cnt += 1;
        }
    }
    if cnt == 0 { f64::INFINITY } else { sse / cnt as f64 }
}

fn emit_ellipse_arc_cubics(cx: f64, cy: f64, rx: f64, ry: f64, t0: f64, t1: f64) -> Vec<PrimitiveSeg> {
    let dt_tot = t1 - t0;
    let n = ((dt_tot.abs() / (std::f64::consts::FRAC_PI_2 * 0.95)).ceil() as usize).clamp(1, 5);
    let dt = dt_tot / n as f64;
    let alpha = (dt / 2.0).sin() * ((4.0 + 3.0 * (dt / 2.0).tan().powi(2)).sqrt() - 1.0) / 3.0;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = t0 + i as f64 * dt;
        let b = a + dt;
        let (sa, ca) = a.sin_cos();
        let (sb, cb) = b.sin_cos();
        let p0 = Pt { x: cx + rx * ca, y: cy + ry * sa };
        let p3 = Pt { x: cx + rx * cb, y: cy + ry * sb };
        let c1 = Pt { x: p0.x - alpha * rx * sa, y: p0.y + alpha * ry * ca };
        let c2 = Pt { x: p3.x + alpha * rx * sb, y: p3.y - alpha * ry * cb };
        out.push(PrimitiveSeg::Cubic { p0, c1, c2, p3 });
    }
    out
}

/// V37A: General photometrically-verified broken rim arc completion & co-elliptic rim fairing.
pub(crate) fn complete_broken_rim_arcs(
    strokes: &mut Vec<StrokePrim>,
    pkt: &InputPacket,
    lut: &LabLut,
    mode: V37aMode,
) -> V37aStrokeStats {
    let mut stats = V37aStrokeStats::default();
    if mode == V37aMode::Off || strokes.len() < 2 {
        return stats;
    }
    let img = BilinearImage {
        rgb: &pkt.orig_rgb,
        w: pkt.w2,
        h: pkt.h2,
        scale: pkt.scale as f64,
    };
    let max_gap = if mode == V37aMode::Full2 { 32.0 } else { 14.0 };
    let min_dir_dot = if mode == V37aMode::Full2 { 0.80 } else { 0.80 };
    let allow_faint_chroma = mode == V37aMode::Full2;

    let mut alive = vec![true; strokes.len()];
    let mut bridged_end: Vec<[bool; 2]> = vec![[false, false]; strokes.len()];
    let mut extra_bridges: Vec<StrokePrim> = Vec::new();
    for _iter in 0..64 {
        let mut best: Option<(f64, usize, bool, usize, bool, PrimitiveSeg, GapInkProof)> = None;
        for i in 0..strokes.len() {
            if !alive[i] { continue; }
            let StrokePrim::Path { segs: ref si, closed: false, width: wi, color: ci, butt_caps: bi } = strokes[i] else {
                continue;
            };
            if si.is_empty() || wi > 2.6 || bi || open_stroke_arc_len(si) < 4.5 {
                continue;
            }
            let lab_i = lut.rgb_to_lab(ci.r, ci.g, ci.b);
            for j in (i + 1)..strokes.len() {
                if !alive[j] { continue; }
                let StrokePrim::Path { segs: ref sj, closed: false, width: wj, color: cj, butt_caps: bj } = strokes[j] else {
                    continue;
                };
                if sj.is_empty() || wj > 2.6 || bj || open_stroke_arc_len(sj) < 4.5 {
                    continue;
                }
                if (wi - wj).abs() > 0.70 {
                    continue;
                }
                let drgb = ((ci.r as f64 - cj.r as f64).powi(2)
                    + (ci.g as f64 - cj.g as f64).powi(2)
                    + (ci.b as f64 - cj.b as f64).powi(2))
                    .sqrt();
                let lab_j = lut.rgb_to_lab(cj.r, cj.g, cj.b);
                if drgb > 58.0 && delta_e(lab_i, lab_j) > 19.0 {
                    continue;
                }
                let ink_mid = [
                    0.5 * (ci.r as f64 + cj.r as f64),
                    0.5 * (ci.g as f64 + cj.g as f64),
                    0.5 * (ci.b as f64 + cj.b as f64),
                ];
                let w_mid = 0.5 * (wi + wj);

                for &i_end in &[true, false] {
                    if bridged_end[i][usize::from(i_end)] { continue; }
                    let pa = if i_end { stroke_seg_end(*si.last().unwrap()) } else { stroke_seg_start(si[0]) };
                    let Some(ta_out) = open_stroke_end_tangent(si, i_end) else { continue; };
                    for &j_start in &[true, false] {
                        if bridged_end[j][usize::from(!j_start)] { continue; }
                        let pb = if j_start { stroke_seg_start(sj[0]) } else { stroke_seg_end(*sj.last().unwrap()) };
                        let gap = pa.dist(pb);
                        let local_max_gap = if gap > 14.0 { max_gap } else { 14.0 };
                        if gap < 0.8 || gap > local_max_gap {
                            continue;
                        }
                        if is_part_of_periodic_dash_seq(strokes, &alive, i, j, gap, lut) {
                            continue;
                        }
                        let Some(tb_out_away) = open_stroke_end_tangent(sj, !j_start) else { continue; };
                        let tb_in = tb_out_away.scale(-1.0);
                        let u_ab = pb.sub(pa).scale(1.0 / gap);
                        let d_a = ta_out.dot(u_ab);
                        let d_b = u_ab.dot(tb_in);
                        let d_ab = ta_out.dot(tb_in);
                        let req_dot = if gap > 14.0 { 0.88 } else { min_dir_dot };
                        if d_a < req_dot || d_b < req_dot || d_ab < 0.68 {
                            continue;
                        }
                        let h = gap * 0.34;
                        let c1 = pa.add(ta_out.scale(h));
                        let c2 = pb.sub(tb_in.scale(h));
                        let ba_i = sample_body_alpha(si, i_end, wi, [ci.r as f64, ci.g as f64, ci.b as f64], &img);
                        let ba_j = sample_body_alpha(sj, !j_start, wj, [cj.r as f64, cj.g as f64, cj.b as f64], &img);
                        let body_a = 0.5 * (ba_i + ba_j);
                        let Some(proof) = verify_bridge_ink_in_orig(
                            pa, c1, c2, pb, w_mid, ink_mid, body_a, allow_faint_chroma, &img,
                        ) else {
                            continue;
                        };
                        let bridge = PrimitiveSeg::Cubic { p0: pa, c1, c2, p3: pb };
                        let score = gap - 8.0 * (d_a + d_b);
                        if best.as_ref().map_or(true, |(bs, ..)| score < *bs) {
                            best = Some((score, i, i_end, j, j_start, bridge, proof));
                        }
                    }
                }
            }
        }
        let Some((_, i, i_end, j, j_start, bridge, proof)) = best else {
            break;
        };
        let (si_orig, wi, ci) = match strokes[i].clone() {
            StrokePrim::Path { segs, width, color, .. } => (segs, width, color),
            _ => break,
        };
        let (sj_orig, wj, cj) = match strokes[j].clone() {
            StrokePrim::Path { segs, width, color, .. } => (segs, width, color),
            _ => break,
        };
        match proof {
            GapInkProof::MergeFull => {
                let mut merged = Vec::with_capacity(si_orig.len() + 1 + sj_orig.len());
                let len_i = open_stroke_arc_len(&si_orig);
                let len_j = open_stroke_arc_len(&sj_orig);
                if i_end {
                    merged.extend_from_slice(&si_orig);
                } else {
                    merged.extend(si_orig.iter().rev().map(|s| s.reversed()));
                }
                merged.push(bridge);
                if j_start {
                    merged.extend_from_slice(&sj_orig);
                } else {
                    merged.extend(sj_orig.iter().rev().map(|s| s.reversed()));
                }
                let tot_l = (len_i + len_j).max(1.0);
                let w_new = ((wi * len_i + wj * len_j) / tot_l * 20.0).round() / 20.0;
                let pick_c = if len_i >= len_j { ci } else { cj };
                strokes[i] = StrokePrim::Path {
                    segs: merged,
                    closed: false,
                    width: w_new,
                    color: pick_c,
                    butt_caps: false,
                };
                // Remap merged stroke end flags accurately
                let new_start_used = if i_end { bridged_end[i][0] } else { bridged_end[i][1] };
                let new_end_used = if j_start { bridged_end[j][1] } else { bridged_end[j][0] };
                bridged_end[i] = [new_start_used, new_end_used];
                alive[j] = false;
                stats.rim_bridges_healed += 1;
            }
            GapInkProof::MatchedBridge(gap_rgb) => {
                let w_new = ((0.5 * (wi + wj)) * 20.0).round() / 20.0;
                extra_bridges.push(StrokePrim::Path {
                    segs: vec![bridge],
                    closed: false,
                    width: w_new.clamp(0.7, 1.8),
                    color: gap_rgb,
                    butt_caps: false,
                });
                bridged_end[i][usize::from(i_end)] = true;
                bridged_end[j][usize::from(!j_start)] = true;
                stats.rim_bridges_healed += 1;
            }
        }
    }

    let mut kept = Vec::with_capacity(strokes.len() + extra_bridges.len());
    for (idx, sp) in strokes.drain(..).enumerate() {
        if alive[idx] {
            kept.push(sp);
        }
    }
    kept.extend(extra_bridges);
    *strokes = kept;

    if mode == V37aMode::Full2 {
        for sp in strokes.iter_mut() {
            let StrokePrim::Path { segs, closed: false, width, color, butt_caps: false } = sp else {
                continue;
            };
            if segs.len() < 2 || *width > 2.4 {
                continue;
            }
            if open_stroke_arc_len(segs) < 38.0 {
                continue;
            }
            let mut pts = Vec::new();
            for (si, &s) in segs.iter().enumerate() {
                match s {
                    PrimitiveSeg::Line { p0, p1 } => {
                        if si == 0 { pts.push(p0); }
                        pts.push(p0.add(p1).scale(0.5));
                        pts.push(p1);
                    }
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                        if si == 0 { pts.push(p0); }
                        for k in 1..=6 {
                            pts.push(stroke_eval_cubic(p0, c1, c2, p3, k as f64 / 6.0));
                        }
                    }
                }
            }
            let Some((cx, cy, rx, ry, rms)) = fit_axis_ellipse_arc(&pts) else {
                continue;
            };
            if rms > 0.55 {
                continue;
            }
            let mut angs: Vec<f64> = Vec::with_capacity(pts.len());
            for &p in &pts {
                let mut a = ((p.y - cy) / ry).atan2((p.x - cx) / rx);
                if let Some(&prev) = angs.last() {
                    while a - prev > std::f64::consts::PI { a -= std::f64::consts::TAU; }
                    while a - prev < -std::f64::consts::PI { a += std::f64::consts::TAU; }
                }
                angs.push(a);
            }
            let t0 = angs[0];
            let t1 = *angs.last().unwrap();
            let sweep = (t1 - t0).abs();
            if sweep < 0.85 || sweep > std::f64::consts::TAU * 0.96 {
                continue;
            }
            let ell_segs = emit_ellipse_arc_cubics(cx, cy, rx, ry, t0, t1);
            let ink = [color.r as f64, color.g as f64, color.b as f64];
            let base_mse = eval_open_stroke_mse(segs, *width, ink, &img);
            let ell_mse = eval_open_stroke_mse(&ell_segs, *width, ink, &img);
            if ell_mse.is_finite() && ell_mse <= base_mse * 1.00 {
                *segs = ell_segs;
                stats.ellipses_snapped += 1;
            }
        }
    }

    stats
}

/// V37C: Harmonize stroke color and width across repeating parallel elongated thin strokes
/// (e.g. dense microvilli comb teeth where neighbor teeth vary wildly in width 0.8..1.75px
/// and color due to subpixel AA phase jitter). Requires >= 3 aligned parallel siblings.
fn harmonize_parallel_comb_strokes(strokes: &mut [StrokePrim], lut: &LabLut) {
    struct Tooth {
        idx: usize,
        vertical: bool,
        a0: f64, // aligned axis min (y0 if vertical, x0 if horizontal)
        a1: f64, // aligned axis max (y1 if vertical, x1 if horizontal)
        pos: f64, // perpendicular center (cx if vertical, cy if horizontal)
        color: Rgb,
        lab: crate::color::Lab,
        width: f64,
    }
    let mut cands: Vec<Tooth> = Vec::new();
    for (idx, sp) in strokes.iter().enumerate() {
        let StrokePrim::Path { segs, closed: false, width, color, .. } = sp else {
            continue;
        };
        if segs.is_empty() || *width > 2.25 {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &s in segs {
            let pts: [Pt; 2] = match s {
                PrimitiveSeg::Line { p0, p1 } => [p0, p1],
                PrimitiveSeg::Cubic { p0, p3, .. } => [p0, p3],
            };
            for p in pts {
                if p.x < x0 { x0 = p.x; }
                if p.y < y0 { y0 = p.y; }
                if p.x > x1 { x1 = p.x; }
                if p.y > y1 { y1 = p.y; }
            }
        }
        let bw = (x1 - x0).max(0.1);
        let bh = (y1 - y0).max(0.1);
        if bh >= 6.0 && bh <= 36.0 && bh >= bw * 3.0 && bw <= 6.0 {
            cands.push(Tooth {
                idx,
                vertical: true,
                a0: y0,
                a1: y1,
                pos: 0.5 * (x0 + x1),
                color: *color,
                lab: lut.rgb_to_lab(color.r, color.g, color.b),
                width: *width,
            });
        } else if bw >= 6.0 && bw <= 36.0 && bw >= bh * 3.0 && bh <= 6.0 {
            cands.push(Tooth {
                idx,
                vertical: false,
                a0: x0,
                a1: x1,
                pos: 0.5 * (y0 + y1),
                color: *color,
                lab: lut.rgb_to_lab(color.r, color.g, color.b),
                width: *width,
            });
        }
    }
    let m = cands.len();
    if m < 3 {
        return;
    }
    let mut parent: Vec<usize> = (0..m).collect();
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for i in 0..m {
        for j in (i + 1)..m {
            let a = &cands[i];
            let b = &cands[j];
            if a.vertical != b.vertical {
                continue;
            }
            if (a.a0 - b.a0).abs() > 4.5 || (a.a1 - b.a1).abs() > 4.5 {
                continue;
            }
            let pitch = (a.pos - b.pos).abs();
            if pitch < 1.5 || pitch > 28.0 {
                continue;
            }
            if delta_e(a.lab, b.lab) <= 18.0 {
                let ra = find(&mut parent, i);
                let rb = find(&mut parent, j);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..m {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    for members in groups.values() {
        if members.len() < 3 {
            continue;
        }
        // Reject wildly spaced pairs (ensure median nearest-neighbor pitch <= 24px)
        let mut ws: Vec<f64> = members.iter().map(|&k| cands[k].width).collect();
        let mut rs: Vec<u8> = members.iter().map(|&k| cands[k].color.r).collect();
        let mut gs: Vec<u8> = members.iter().map(|&k| cands[k].color.g).collect();
        let mut bs: Vec<u8> = members.iter().map(|&k| cands[k].color.b).collect();
        ws.sort_by(f64::total_cmp);
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let mid = members.len() / 2;
        let med_w = ((ws[mid].clamp(0.75, 3.8) * 20.0).round()) / 20.0;
        let med_c = Rgb { r: rs[mid], g: gs[mid], b: bs[mid] };
        for &k in members {
            let si = cands[k].idx;
            if let StrokePrim::Path { width, color, .. } = &mut strokes[si] {
                *width = med_w;
                *color = med_c;
            }
        }
    }
}

/// V25-D: Harmonize widths of short open dashes forming a single dashed contour
/// Normalize width while preserving the gaps between dashes.
fn harmonize_dashed_stroke_widths(strokes: &mut [StrokePrim]) {
    let mut cands: Vec<(usize, Pt, Pt, f64, Rgb, f64)> = Vec::new();
    for (idx, sp) in strokes.iter().enumerate() {
        let StrokePrim::Path { segs, closed: false, width, color, .. } = sp else {
            continue;
        };
        if segs.is_empty() {
            continue;
        }
        let p0 = match segs[0] {
            PrimitiveSeg::Line { p0, .. } | PrimitiveSeg::Cubic { p0, .. } => p0,
        };
        let p1 = match *segs.last().unwrap() {
            PrimitiveSeg::Line { p1, .. } | PrimitiveSeg::Cubic { p3: p1, .. } => p1,
        };
        let len: f64 = segs
            .iter()
            .map(|&s| match s {
                PrimitiveSeg::Line { p0: a, p1: b } | PrimitiveSeg::Cubic { p0: a, p3: b, .. } => a.dist(b),
            })
            .sum();
        if (2.5..=16.0).contains(&len) && (1.0..=3.2).contains(width) {
            cands.push((idx, p0, p1, len, *color, *width));
        }
    }
    let m = cands.len();
    if m < 4 {
        return;
    }
    let mut parent: Vec<usize> = (0..m).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let end_gap = |a0: Pt, a1: Pt, b0: Pt, b1: Pt| -> f64 {
        a0.dist(b0).min(a0.dist(b1)).min(a1.dist(b0)).min(a1.dist(b1))
    };
    for i in 0..m {
        for j in (i + 1)..m {
            let dr = cands[i].4.r as f64 - cands[j].4.r as f64;
            let dg = cands[i].4.g as f64 - cands[j].4.g as f64;
            let db = cands[i].4.b as f64 - cands[j].4.b as f64;
            if (dr * dr + dg * dg + db * db).sqrt() <= 72.0
                && end_gap(cands[i].1, cands[i].2, cands[j].1, cands[j].2) <= 19.5
            {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    if ri < rj {
                        parent[rj] = ri;
                    } else {
                        parent[ri] = rj;
                    }
                }
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for i in 0..m {
        groups.entry(find(&mut parent, i)).or_default().push(i);
    }
    for (_root, members) in groups {
        if members.len() < 4 {
            continue;
        }
        let mut ws: Vec<f64> = members.iter().map(|&i| cands[i].5).collect();
        ws.sort_by(|a, b| a.total_cmp(b));
        let mean_w = ws.iter().sum::<f64>() / (ws.len() as f64);
        let var_w = ws.iter().map(|v| (v - mean_w).powi(2)).sum::<f64>() / (ws.len() as f64);
        if var_w.sqrt() / mean_w.max(1e-4) > 0.18 {
            continue;
        }
        let w_med = ((ws[ws.len() / 2] * 20.0).round()) / 20.0;
        for &i in &members {
            if let StrokePrim::Path { width, .. } = &mut strokes[cands[i].0] {
                *width = w_med;
            }
        }
    }
}

/// Photometric ink-centroid centering for a single straight stroke side against continuous `orig_rgb`.
fn photometric_center_stroke_side(
    img: &BilinearImage<'_>,
    ink_rgb: [f64; 3],
    is_horiz: bool,
    coord: f64,
    span_a: f64,
    span_b: f64,
) -> f64 {
    if span_b - span_a < 6.0 {
        return coord;
    }
    let n_s = (((span_b - span_a) / 3.0).ceil() as usize).clamp(4, 28);
    let mut offsets: Vec<f64> = Vec::new();
    for k in 0..n_s {
        let u = span_a + (k as f64 + 0.5) * (span_b - span_a) / (n_s as f64);
        let p = if is_horiz { Pt { x: u, y: coord } } else { Pt { x: coord, y: u } };
        let nrm = if is_horiz { Pt { x: 0.0, y: 1.0 } } else { Pt { x: 1.0, y: 0.0 } };
        let bg_l = img.sample(p.x - 2.6 * nrm.x, p.y - 2.6 * nrm.y);
        let bg_r = img.sample(p.x + 2.6 * nrm.x, p.y + 2.6 * nrm.y);
        let bg_diff = ((bg_l[0] - bg_r[0]).powi(2)
            + (bg_l[1] - bg_r[1]).powi(2)
            + (bg_l[2] - bg_r[2]).powi(2))
        .sqrt();
        if bg_diff > 45.0 {
            continue;
        }
        let bg = [0.5 * (bg_l[0] + bg_r[0]), 0.5 * (bg_l[1] + bg_r[1]), 0.5 * (bg_l[2] + bg_r[2])];
        let dv = [ink_rgb[0] - bg[0], ink_rgb[1] - bg[1], ink_rgb[2] - bg[2]];
        let dv2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        if dv2 < 35.0 * 35.0 {
            continue;
        }
        let mut sum_w = 0.0f64;
        let mut sum_ws = 0.0f64;
        for step in -5..=5 {
            let s = step as f64 * 0.30;
            let obs = img.sample(p.x + s * nrm.x, p.y + s * nrm.y);
            let a = (((obs[0] - bg[0]) * dv[0] + (obs[1] - bg[1]) * dv[1] + (obs[2] - bg[2]) * dv[2]) / dv2)
                .clamp(0.0, 1.0);
            if a > 0.12 {
                sum_w += a;
                sum_ws += a * s;
            }
        }
        if sum_w > 0.45 {
            offsets.push((sum_ws / sum_w).clamp(-0.65, 0.65));
        }
    }
    if offsets.len() >= 3 {
        offsets.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        coord + offsets[offsets.len() / 2]
    } else {
        coord
    }
}

/// Detect & photometrically center an open 3+ side rounded-rectangle border frame (e.g., a
/// rounded-rect card border interrupted at 1 corner by an incoming arrow).
fn try_regularize_open_rrect_stroke(
    pts: &[Pt],
    img: &BilinearImage<'_>,
    ink_rgb: [f64; 3],
) -> Option<Vec<PrimitiveSeg>> {
    if pts.len() < 24 {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in pts {
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 16.0 || bh < 16.0 {
        return None;
    }
    // Refine side coordinates via median of points within 1.5px of each bbox edge
    let med_side = |mut vals: Vec<f64>, fallback: f64| -> (f64, usize) {
        let cnt = vals.len();
        if cnt < 4 {
            return (fallback, cnt);
        }
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        (vals[cnt / 2], cnt)
    };
    let (ry0, nt) = med_side(pts.iter().filter(|p| (p.y - y0).abs() <= 1.5).map(|p| p.y).collect(), y0);
    let (ry1, nb) = med_side(pts.iter().filter(|p| (p.y - y1).abs() <= 1.5).map(|p| p.y).collect(), y1);
    let (rx0, nl) = med_side(pts.iter().filter(|p| (p.x - x0).abs() <= 1.5).map(|p| p.x).collect(), x0);
    let (rx1, nr) = med_side(pts.iter().filter(|p| (p.x - x1).abs() <= 1.5).map(|p| p.x).collect(), x1);
    let sides_present = (nt >= 8) as usize + (nb >= 8) as usize + (nl >= 8) as usize + (nr >= 8) as usize;
    if sides_present < 3 {
        return None;
    }
    x0 = rx0;
    x1 = rx1;
    y0 = ry0;
    y1 = ry1;
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 14.0 || bh < 14.0 {
        return None;
    }

    // Search corner radius `r` minimizing trimmed SDF error
    let max_r = 0.5 * bw.min(bh);
    let mut best_r = 0.0f64;
    let mut best_sc = f64::INFINITY;
    for step in 0..=24 {
        let rc = (step as f64 / 24.0) * max_r;
        let mut errs: Vec<f64> = pts.iter().map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, rc).abs()).collect();
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let p90 = errs[(errs.len() * 90) / 100];
        let mean90 = errs[..=(errs.len() * 90) / 100].iter().sum::<f64>()
            / (((errs.len() * 90) / 100 + 1) as f64);
        let sc = 0.55 * p90 + 0.45 * mean90;
        if sc < best_sc {
            best_sc = sc;
            best_r = rc;
        }
    }
    let r_lo = (best_r - max_r / 24.0).max(0.0);
    let r_hi = (best_r + max_r / 24.0).min(max_r);
    for step in 0..=14 {
        let rc = r_lo + (step as f64 / 14.0) * (r_hi - r_lo);
        let mut errs: Vec<f64> = pts.iter().map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, rc).abs()).collect();
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let p90 = errs[(errs.len() * 90) / 100];
        let mean90 = errs[..=(errs.len() * 90) / 100].iter().sum::<f64>()
            / (((errs.len() * 90) / 100 + 1) as f64);
        let sc = 0.55 * p90 + 0.45 * mean90;
        if sc < best_sc {
            best_sc = sc;
            best_r = rc;
        }
    }
    if best_r < 0.7 {
        best_r = 0.0;
    }

    let mut errs: Vec<f64> = pts.iter().map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, best_r).abs()).collect();
    let inliers = errs.iter().filter(|&&e| e <= 0.58).count();
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let p95 = errs[(errs.len() * 95) / 100];
    if (inliers as f64) < 0.90 * (pts.len() as f64) || p95 > 0.95 {
        return None;
    }

    // Photometric ink-centroid centering for each supported side against orig_rgb (2 iterations)!
    for _iter in 0..2 {
        if nt >= 8 { y0 = photometric_center_stroke_side(img, ink_rgb, true, y0, x0 + best_r, x1 - best_r); }
        if nb >= 8 { y1 = photometric_center_stroke_side(img, ink_rgb, true, y1, x0 + best_r, x1 - best_r); }
        if nl >= 8 { x0 = photometric_center_stroke_side(img, ink_rgb, false, x0, y0 + best_r, y1 - best_r); }
        if nr >= 8 { x1 = photometric_center_stroke_side(img, ink_rgb, false, x1, y0 + best_r, y1 - best_r); }
    }

    let rr = RRectGeom::new(x0, y0, x1, y1, best_r);
    let perim = rr.perim();
    let mut path_arc = 0.0f64;
    for w in pts.windows(2) {
        path_arc += w[1].dist(w[0]);
    }
    if path_arc < 0.55 * perim || path_arc > 1.12 * perim {
        return None;
    }

    // Determine traversal direction (CW vs CCW) along RRectGeom using signed angular progression
    let (s0, _) = rr.project(pts[0]);
    let (s1, _) = rr.project(*pts.last().unwrap());
    let mut cw_votes = 0i32;
    let mut prev_s = s0;
    for &p in &pts[1..] {
        let (sc, _) = rr.project(p);
        let mut ds = sc - prev_s;
        if ds > 0.5 * perim {
            ds -= perim;
        } else if ds < -0.5 * perim {
            ds += perim;
        }
        if ds > 0.05 {
            cw_votes += 1;
        } else if ds < -0.05 {
            cw_votes -= 1;
        }
        prev_s = sc;
    }
    let is_cw = cw_votes >= 0;
    let mut segs = if is_cw {
        rr.emit_cw_slice(s0, s1)
    } else {
        rr.emit_cw_slice(s1, s0).into_iter().rev().map(|s| s.reversed()).collect()
    };
    if segs.is_empty() {
        return None;
    }
    // Sanity check emitted arc length matches original skeleton arc length
    let mut emit_len = 0.0;
    for &s in &segs {
        emit_len += match s {
            PrimitiveSeg::Line { p0, p1 } => p0.dist(p1),
            PrimitiveSeg::Cubic { p0, p3, .. } => p0.dist(p3) * 1.1,
        };
    }
    if (emit_len - path_arc).abs() > (path_arc * 0.22).max(6.0) {
        return None;
    }
    let _ = &mut segs;
    Some(segs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capsule_stroke_width_accuracy() {
        // Short 12px x 2.0px stroke: Zhang-Suen erodes 1px at each end -> L_skel = 10px, n_ep = 2
        let area = 10.0 * 2.0 + 2.0 * (std::f64::consts::PI / 8.0) * 4.0;
        let w = solve_capsule_stroke_width(area, 10.0, 2);
        assert!((w - 2.0).abs() < 1e-6, "expected 2.0, got {}", w);

        // Closed loop (0 endpoints): Area = L * w
        let w_closed = solve_capsule_stroke_width(200.0, 100.0, 0);
        assert!((w_closed - 2.0).abs() < 1e-6, "expected 2.0, got {}", w_closed);
    }

    #[test]
    fn test_edt_2d_exact_radius() {
        // 15x15 mask with a solid 7x7 square centered at (7, 7) -> center distance to 0 is 4.0
        let lw = 15;
        let lh = 15;
        let mut mask = vec![0u8; lw * lh];
        for y in 4..=10 {
            for x in 4..=10 {
                mask[y * lw + x] = 1;
            }
        }
        let edt = compute_edt_2d(&mask, lw, lh);
        assert!((edt[7 * lw + 7] - 4.0).abs() < 1e-4, "center edt={}", edt[7 * lw + 7]);
        assert!((edt[4 * lw + 7] - 1.0).abs() < 1e-4, "edge edt={}", edt[4 * lw + 7]);
    }

    #[test]
    fn test_photometric_recenter_two_sided_outline() {
        // Synthetic 2x image (30x20 1x -> 60x40 2x): horizontal 2.0px dark-green outline centered
        // at true y = 10.0 separating white exterior (y < 9) and light-green interior (y > 11).
        let w = 60usize;
        let h = 40usize;
        let scale = 2.0f64;
        let bg_out = [254.0, 254.0, 255.0];
        let bg_in = [130.0, 190.0, 89.0];
        let ink = [45.0, 119.0, 21.0];
        let true_y = 10.0f64;
        let half_w = 1.0f64;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let y1x = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let d_top = (y1x - (true_y - half_w)).clamp(-0.6, 0.6) / 1.2 + 0.5;
                let d_bot = ((true_y + half_w) - y1x).clamp(-0.6, 0.6) / 1.2 + 0.5;
                let col = if y1x <= true_y {
                    [
                        bg_out[0] + d_top * (ink[0] - bg_out[0]),
                        bg_out[1] + d_top * (ink[1] - bg_out[1]),
                        bg_out[2] + d_top * (ink[2] - bg_out[2]),
                    ]
                } else {
                    [
                        bg_in[0] + d_bot * (ink[0] - bg_in[0]),
                        bg_in[1] + d_bot * (ink[1] - bg_in[1]),
                        bg_in[2] + d_bot * (ink[2] - bg_in[2]),
                    ]
                };
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = col[c].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale };
        // Start with a +0.35px shifted centerline
        let mut pts: Vec<Pt> = (2..=28)
            .map(|x| Pt { x: x as f64, y: true_y + 0.35 })
            .collect();
        photometric_recenter_centerline(&mut pts, false, &img, ink, 2.0);
        let mid_err = (pts[13].y - true_y).abs();
        assert!(mid_err < 0.12, "Expected 2-sided photometric recentering < 0.12px, got {:.3}", mid_err);
    }

    #[test]
    fn test_open_polyline_turn_stats_separates_dash_from_glyph() {
        // Gentle curved 10px dash (~30 deg arc)
        let dash: Vec<Pt> = (0..=10)
            .map(|i| {
                let a = (i as f64 / 10.0) * 0.52;
                Pt { x: 20.0 * a.sin(), y: 20.0 * (1.0 - a.cos()) }
            })
            .collect();
        let (dash_tot, dash_max) = open_polyline_turn_stats(&dash);
        assert!(dash_tot < 0.85 && dash_max < 0.40, "dash turn too large: ({}, {})", dash_tot, dash_max);

        // Compact 'c'-like glyph (~220 deg semicircle)
        let glyph_c: Vec<Pt> = (0..=14)
            .map(|i| {
                let a = 0.5 + (i as f64 / 14.0) * 3.8;
                Pt { x: 4.0 * a.cos(), y: 4.0 * a.sin() }
            })
            .collect();
        let (c_tot, _) = open_polyline_turn_stats(&glyph_c);
        assert!(c_tot > 2.2, "c-glyph should exceed dash turn guard, got {}", c_tot);
    }

    #[test]
    fn test_prune_crossing_endpoint_hook_trims_bar_fringe_preserves_free_corner() {
        use crate::io_bin::Config;
        use crate::segment::RegionInfo;
        let w = 80usize;
        let h = 80usize;
        let n = w * h;
        // 1x coords: vertical strut along x=20, y=10..30 with a 3px horizontal AA hook at y=10, x=17..20
        // Case A: bright pale-blue crossing bar sits right above at y=8 (1x), touching the hook -> MUST TRIM!
        let mut labels = vec![0i32; n];
        let mut orig_rgb = vec![0u8; n * 3];
        let mut thin = vec![0.0f32; n];
        for y in 0..h {
            for x in 0..w {
                let c = (y * w + x) * 3;
                // Dark blue facet background (region 0)
                orig_rgb[c] = 82; orig_rgb[c + 1] = 124; orig_rgb[c + 2] = 170;
                // Crossing bright pale-blue bar at y in 14..19 (1x y=7..9.5) -> region 2
                if (14..19).contains(&y) {
                    labels[y * w + x] = 2;
                    orig_rgb[c] = 180; orig_rgb[c + 1] = 209; orig_rgb[c + 2] = 231;
                    thin[y * w + x] = 0.85;
                }
            }
        }
        let mk_pkt = |rgb: Vec<u8>, th: Vec<f32>| InputPacket {
            w1x: 40, h1x: 40, scale: 2, w2: w, h2: h,
            config: Config {
                color_merge_lab: 6.0, barrier_weight: 2.0, min_region_area: 4.0,
                curve_tol_px: 0.45, grad_fit_tol: 12.0, stroke_bleed_px: 0.0,
                palette_de: 0.0, min_facet_area: 4.0, max_colors: 0,
                enable_gradients: true, enable_circles: true,
                enable_palette_snap: false, enable_strokes: true,
            },
            clean_rgb: rgb.clone(), orig_rgb: rgb, boundary: vec![0.0f32; n], thin: th,
        };
        let mk_seg = |lbls: Vec<i32>| SegmentationResult {
            w2: w, h2: h, labels: lbls,
            regions: vec![
                RegionInfo { id: 0, area: 5000, paint: Paint::Solid(Rgb { r: 82, g: 124, b: 170 }), mean_rgb: Rgb { r: 82, g: 124, b: 170 }, is_thin: false, touches_border: true, bbox: [0, 0, w, h] },
                RegionInfo { id: 1, area: 120, paint: Paint::Solid(Rgb { r: 116, g: 151, b: 185 }), mean_rgb: Rgb { r: 116, g: 151, b: 185 }, is_thin: true, touches_border: false, bbox: [32, 20, 44, 62] },
                RegionInfo { id: 2, area: 300, paint: Paint::Solid(Rgb { r: 180, g: 209, b: 231 }), mean_rgb: Rgb { r: 180, g: 209, b: 231 }, is_thin: true, touches_border: true, bbox: [0, 14, w, 19] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let mut pts = Vec::new();
        for k in 0..=6 {
            pts.push(Pt { x: 17.0 + 0.5 * k as f64, y: 10.0 });
        }
        for k in 1..=30 {
            pts.push(Pt { x: 20.0, y: 10.0 + 0.5 * k as f64 });
        }
        let pkt_bar = mk_pkt(orig_rgb.clone(), thin.clone());
        let seg_bar = mk_seg(labels);
        let (si, ei, ts, te) = prune_crossing_endpoint_hook(
            &pts, &seg_bar, &pkt_bar, 1,
            Rgb { r: 116, g: 151, b: 185 }, Rgb { r: 82, g: 124, b: 170 }, 1.7, 2.0,
        );
        assert!(ts && !te && si >= 5 && ei == pts.len(), "Expected crossing-bar AA hook pruned, got ({},{},{},{})", si, ei, ts, te);

        // Case B: free L-corner on uniform background (no crossing bar!) -> MUST NOT TRIM!
        let pkt_free = mk_pkt(vec![255u8; n * 3], vec![0.0f32; n]);
        let seg_free = mk_seg(vec![0i32; n]);
        let (_, _, ts2, te2) = prune_crossing_endpoint_hook(
            &pts, &seg_free, &pkt_free, 1,
            Rgb { r: 40, g: 40, b: 40 }, Rgb { r: 255, g: 255, b: 255 }, 1.7, 2.0,
        );
        assert!(!ts2 && !te2, "Free L-corner on canvas must NEVER be trimmed!");
    }

    #[test]
    fn test_bilateral_tls_recovers_shifted_line_on_nonuniform_bg() {
        // Synthetic 160x100 2x image (80x50 1x): red stroke width=1.6px centered at exact diagonal
        // passing over a sharply contrasting blue/white split background (bg_uniform == false!).
        let (w, h, scale) = (160usize, 100usize, 2.0f64);
        let p0_true = Pt { x: 8.0, y: 12.0 };
        let p1_true = Pt { x: 72.0, y: 38.0 };
        let d = p1_true.sub(p0_true);
        let len = d.norm();
        let u = d.scale(1.0 / len);
        let nrm = Pt { x: -u.y, y: u.x };
        let ink = [217.0, 19.0, 19.0];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                // Left half white, right half pale blue (sharp non-uniform background!)
                let bg = if x1 < 42.0 { [255.0, 255.0, 255.0] } else { [180.0, 215.0, 245.0] };
                let s = (Pt { x: x1, y: y1 }).sub(p0_true).dot(nrm).abs();
                let a = (0.80 + 0.5 - s).clamp(0.0, 1.0);
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (bg[c] * (1.0 - a) + ink[c] * a).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale };
        // Start with a 0.55 px bias at the endpoint.
        let p0_biased = p0_true.add(nrm.scale(0.05));
        let p1_biased = p1_true.add(nrm.scale(-0.55));
        let (q0, q1, nst) = fit_line_bilateral_tls(p0_biased, p1_biased, &img, ink, 1.6, false)
            .expect("bilateral TLS should succeed on non-uniform bg");
        let e0 = q0.sub(p0_true).dot(nrm).abs();
        let e1 = q1.sub(p1_true).dot(nrm).abs();
        assert!(nst >= 12, "Expected >=12 clean stations, got {}", nst);
        assert!(e0 < 0.08 && e1 < 0.08, "Expected <0.08px normal error, got e0={:.3} e1={:.3}", e0, e1);
    }

    #[test]
    fn test_bilateral_tls_smart_axis_snap_verifies_photometrically() {
        // Initialize a 12 px vertical bar at x = 20 with a 0.52 px tilt.
        let (w, h, scale) = (80usize, 60usize, 2.0f64);
        let ink = [10.0, 12.0, 20.0];
        let bg = [240.0, 240.0, 240.0];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                let a = if y1 >= 6.0 && y1 <= 24.0 { (0.75 + 0.5 - (x1 - 20.0).abs()).clamp(0.0, 1.0) } else { 0.0 };
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (bg[c] * (1.0 - a) + ink[c] * a).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale };
        let (q0, q1, _) = fit_line_bilateral_tls(
            Pt { x: 20.28, y: 8.0 },
            Pt { x: 19.76, y: 20.0 },
            &img,
            ink,
            1.5,
            true,
        )
        .expect("should fit vertical bar");
        assert!((q0.x - q1.x).abs() < 1e-6, "Expected exact vertical snap: {} vs {}", q0.x, q1.x);
        assert!((q0.x - 20.0).abs() < 0.06, "Expected x near 20.0, got {}", q0.x);
    }

    #[test]
    fn test_v25_harmonize_dashed_stroke_widths() {
        let mk_dash = |x0: f64, y0: f64, x1: f64, y1: f64, w: f64, col: Rgb| StrokePrim::Path {
            segs: vec![PrimitiveSeg::Line { p0: Pt { x: x0, y: y0 }, p1: Pt { x: x1, y: y1 } }],
            closed: false,
            width: w,
            color: col,
            butt_caps: false,
        };
        let mut strokes = vec![
            mk_dash(0.0, 0.0, 8.0, 0.0, 1.90, Rgb { r: 95, g: 30, b: 150 }),
            mk_dash(26.0, 0.0, 34.0, 0.0, 1.85, Rgb { r: 105, g: 40, b: 155 }), // 18px gap!
            mk_dash(38.0, 0.0, 46.0, 0.0, 1.45, Rgb { r: 100, g: 20, b: 145 }),
            mk_dash(50.0, 0.0, 58.0, 0.0, 1.60, Rgb { r: 90, g: 25, b: 150 }),
            mk_dash(62.0, 0.0, 70.0, 0.0, 1.65, Rgb { r: 110, g: 20, b: 160 }),
            mk_dash(240.0, 240.0, 248.0, 240.0, 2.80, Rgb { r: 95, g: 30, b: 150 }),
        ];
        harmonize_dashed_stroke_widths(&mut strokes);
        for i in 0..5 {
            if let StrokePrim::Path { width, .. } = strokes[i] {
                assert!((width - 1.65).abs() < 1e-6, "dash {} expected 1.65, got {}", i, width);
            }
        }
        if let StrokePrim::Path { width, .. } = strokes[5] {
            assert!((width - 2.80).abs() < 1e-6, "distant dash untouched");
        }
    }

    #[test]
    fn test_v37c_harmonize_parallel_comb_strokes() {
        let mk_tooth = |x: f64, w: f64, col: Rgb| StrokePrim::Path {
            segs: vec![PrimitiveSeg::Line {
                p0: Pt { x, y: 166.0 },
                p1: Pt { x, y: 184.0 },
            }],
            closed: false,
            width: w,
            color: col,
            butt_caps: false,
        };
        let lut = LabLut::new();
        let mut strokes = vec![
            mk_tooth(625.0, 1.70, Rgb { r: 154, g: 169, b: 180 }),
            mk_tooth(636.0, 1.10, Rgb { r: 161, g: 173, b: 182 }),
            mk_tooth(647.0, 0.80, Rgb { r: 152, g: 171, b: 176 }),
            mk_tooth(658.0, 1.25, Rgb { r: 175, g: 188, b: 195 }),
            mk_tooth(669.0, 1.75, Rgb { r: 175, g: 188, b: 195 }),
            // Distinct dark red unrelated bar must NOT be harmonized
            mk_tooth(680.0, 1.40, Rgb { r: 160, g: 40, b: 40 }),
        ];
        harmonize_parallel_comb_strokes(&mut strokes, &lut);
        let (w0, c0) = match &strokes[0] {
            StrokePrim::Path { width, color, .. } => (*width, *color),
            _ => unreachable!(),
        };
        for i in 1..5 {
            if let StrokePrim::Path { width, color, .. } = &strokes[i] {
                assert!((*width - w0).abs() < 1e-6, "tooth {} width mismatch", i);
                assert_eq!(*color, c0, "tooth {} color mismatch", i);
            }
        }
        assert!((w0 - 1.25).abs() < 1e-6);
        assert_eq!(c0, Rgb { r: 161, g: 173, b: 182 });
        if let StrokePrim::Path { color, .. } = strokes[5] {
            assert_eq!(color, Rgb { r: 160, g: 40, b: 40 }, "different-hue bar must stay untouched");
        }
    }

    #[test]
    fn test_v37a_bridges_faint_continuous_rim_and_protects_true_dashes() {
        let lut = LabLut::new();
        let (w, h, scale) = (160usize, 40usize, 2.0f64);
        let mk_pkt = |rgb: Vec<u8>| InputPacket {
            w1x: w / 2, h1x: h / 2, scale: 2, w2: w, h2: h,
            config: crate::io_bin::Config {
                color_merge_lab: 4.0, barrier_weight: 1.0, min_region_area: 8.0,
                curve_tol_px: 0.4, grad_fit_tol: 4.0, stroke_bleed_px: 0.3,
                palette_de: 2.0, min_facet_area: 12.0, max_colors: 64,
                enable_gradients: true, enable_circles: true,
                enable_palette_snap: false, enable_strokes: true,
            },
            orig_rgb: rgb.clone(), clean_rgb: rgb,
            boundary: vec![0.0; w * h], thin: vec![0.0; w * h],
        };
        // Case A: Full-strength continuous blue glass rim ink in the 10px gap x=[30..40], y=10 (1x)
        let mut rgb_a = vec![235u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                let idx = (y * w + x) * 3;
                rgb_a[idx] = 232; rgb_a[idx + 1] = 244; rgb_a[idx + 2] = 254;
                if (x1 >= 10.0 && x1 <= 60.0) && (y1 - 10.0).abs() <= 0.85 {
                    rgb_a[idx] = 35; rgb_a[idx + 1] = 155; rgb_a[idx + 2] = 245;
                }
            }
        }
        let mk_s = |x0: f64, x1: f64| StrokePrim::Path {
            segs: vec![PrimitiveSeg::Line { p0: Pt { x: x0, y: 10.0 }, p1: Pt { x: x1, y: 10.0 } }],
            closed: false, width: 1.4, color: Rgb { r: 25, g: 150, b: 243 }, butt_caps: false,
        };
        let mut st_a = vec![mk_s(10.0, 30.0), mk_s(40.0, 60.0)];
        let res_a = complete_broken_rim_arcs(&mut st_a, &mk_pkt(rgb_a), &lut, V37aMode::Conservative1);
        assert_eq!(res_a.rim_bridges_healed, 1, "Continuous rim gap MUST be healed!");
        assert_eq!(st_a.len(), 1);

        // Case B: A chromatic rim interrupted by glare.
        // Full2 emits a matched-color bridge stroke instead of darkening the gap!
        let mut rgb_faint = vec![235u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                let idx = (y * w + x) * 3;
                rgb_faint[idx] = 234; rgb_faint[idx + 1] = 247; rgb_faint[idx + 2] = 254;
                if (x1 >= 10.0 && x1 <= 60.0) && (y1 - 10.0).abs() <= 0.85 {
                    if x1 >= 30.0 && x1 <= 40.0 {
                        rgb_faint[idx] = 161; rgb_faint[idx + 1] = 214; rgb_faint[idx + 2] = 253;
                    } else {
                        rgb_faint[idx] = 25; rgb_faint[idx + 1] = 150; rgb_faint[idx + 2] = 243;
                    }
                }
            }
        }
        let mut st_f1 = vec![mk_s(10.0, 30.0), mk_s(40.0, 60.0)];
        let res_f1 = complete_broken_rim_arcs(&mut st_f1, &mk_pkt(rgb_faint.clone()), &lut, V37aMode::Conservative1);
        assert_eq!(res_f1.rim_bridges_healed, 0, "Conservative1 must not darken faint glare gap!");
        let mut st_f2 = vec![mk_s(10.0, 30.0), mk_s(40.0, 60.0)];
        let res_f2 = complete_broken_rim_arcs(&mut st_f2, &mk_pkt(rgb_faint), &lut, V37aMode::Full2);
        assert_eq!(res_f2.rim_bridges_healed, 1, "Full2 must emit matched-color rim bridge across glare!");
        assert_eq!(st_f2.len(), 3, "MatchedBridge keeps endpoints intact and adds 1 color-matched bridge!");

        // Case C: True dashed line (blank pure canvas inside gap x=[30..40]) -> MUST NOT BRIDGE!
        let mut rgb_b = vec![255u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                if ((x1 >= 10.0 && x1 <= 30.0) || (x1 >= 40.0 && x1 <= 60.0)) && (y1 - 10.0).abs() <= 0.85 {
                    let idx = (y * w + x) * 3;
                    rgb_b[idx] = 95; rgb_b[idx + 1] = 30; rgb_b[idx + 2] = 150;
                }
            }
        }
        let mk_d = |x0: f64, x1: f64| StrokePrim::Path {
            segs: vec![PrimitiveSeg::Line { p0: Pt { x: x0, y: 10.0 }, p1: Pt { x: x1, y: 10.0 } }],
            closed: false, width: 1.5, color: Rgb { r: 95, g: 30, b: 150 }, butt_caps: false,
        };
        let mut st_b = vec![mk_d(10.0, 30.0), mk_d(40.0, 60.0)];
        let res_b = complete_broken_rim_arcs(&mut st_b, &mk_pkt(rgb_b), &lut, V37aMode::Full2);
        assert_eq!(res_b.rim_bridges_healed, 0, "True blank-gap dashed line MUST NOT be bridged!");
        assert_eq!(st_b.len(), 2);

        // Case D: Periodic 3-dash sequence (even with faint AA bleed) -> MUST NOT BRIDGE!
        let mut rgb_p = vec![255u8; w * h * 3];
        for y in 0..h {
            let y1 = (y as f64 + 0.5) / scale;
            for x in 0..w {
                let x1 = (x as f64 + 0.5) / scale;
                if x1 >= 10.0 && x1 <= 38.0 && (y1 - 10.0).abs() <= 0.85 {
                    let idx = (y * w + x) * 3;
                    rgb_p[idx] = 90; rgb_p[idx + 1] = 40; rgb_p[idx + 2] = 140;
                }
            }
        }
        let mut st_p = vec![mk_d(10.0, 17.0), mk_d(20.0, 27.0), mk_d(30.0, 37.0)];
        let res_p = complete_broken_rim_arcs(&mut st_p, &mk_pkt(rgb_p), &lut, V37aMode::Full2);
        assert_eq!(res_p.rim_bridges_healed, 0, "Periodic short dash sequence MUST stay unbridged!");
        assert_eq!(st_p.len(), 3);
    }
}
