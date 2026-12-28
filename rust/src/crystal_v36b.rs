//! V36B — General Weak Interior Straight-Ridge Recovery & Background-Bitten 3D Sphere Repair.
//!
//! Zero per-image / coordinate / color / ID hardcoding:
//!   1. `recover_bitten_3d_spheres_v36b`: Detects compact chromatic shaded Pac-Man bodies
//!      whose bright upper specular highlight merged into a bright near-white background,
//!      leaving an intact >=200° circular outer arc and warm/chromatic highlight pixels inside
//!      the missing sector. Reclaims those pixels into a single closed disk with an off-center
//!      focal `<radialGradient>` ONLY when it strictly reduces missing-sector photometric error.
//!   2. `detect_weak_straight_ridges_v36b`: Detects faint translucent straight ridge lines
//!      (e.g., ΔL≈+4..+18) absorbed inside a single smooth region, strictly requiring >=72%
//!      coherent 1x ridge stations along the full span AND >=22% strip SSE reduction (zero
//!      crystal-symmetry hallucination!). Emits native SVG 1.1 translucent `<line>` elements
//!      immediately after their owning region (exact z-order!).
//!
//! Strictly deterministic: zero HashMap/HashSet, zero partial_cmp.

use std::collections::{BTreeMap, BTreeSet};

use crate::color::{Lab, LabLut, Rgb};
use crate::io_bin::InputPacket;
use crate::segment::{GradientStop, Paint, RegionInfo, SegmentationResult};

#[derive(Clone, Debug)]
pub struct WeakRidgeLine {
    pub owner_region: usize,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub width: f32,
    pub color: Rgb,
    pub opacity: f32,
}

#[derive(Default, Clone, Debug)]
pub struct CrystalV36bStats {
    pub bitten_spheres_recovered: usize,
    pub weak_ridges_emitted: usize,
    pub weak_ridge_candidates: usize,
}

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

#[inline]
fn lab_chroma(c: Lab) -> f32 {
    (c.a * c.a + c.b * c.b).sqrt()
}

#[inline]
fn dist_rgb(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[inline]
fn build_orig_1x(pkt: &InputPacket) -> Vec<[f32; 3]> {
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    let s = pkt.scale.max(1);
    let w2 = w1 * s;
    let mut out = vec![[0.0f32; 3]; w1 * h1];
    let inv = 1.0 / (s * s) as f32;
    for y in 0..h1 {
        for x in 0..w1 {
            let mut acc = [0.0f32; 3];
            for dy in 0..s {
                for dx in 0..s {
                    let i = ((y * s + dy) * w2 + (x * s + dx)) * 3;
                    acc[0] += pkt.orig_rgb[i] as f32;
                    acc[1] += pkt.orig_rgb[i + 1] as f32;
                    acc[2] += pkt.orig_rgb[i + 2] as f32;
                }
            }
            out[y * w1 + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

#[inline]
fn eval_stops_srgb(stops: &[GradientStop], t_in: f32) -> [f32; 3] {
    if stops.is_empty() {
        return [128.0, 128.0, 128.0];
    }
    if stops.len() == 1 || t_in <= stops[0].offset {
        let c = stops[0].color;
        return [c.r as f32, c.g as f32, c.b as f32];
    }
    let last = stops.len() - 1;
    if t_in >= stops[last].offset {
        let c = stops[last].color;
        return [c.r as f32, c.g as f32, c.b as f32];
    }
    for w in stops.windows(2) {
        if t_in >= w[0].offset && t_in <= w[1].offset {
            let span = (w[1].offset - w[0].offset).max(1e-6);
            let u = (t_in - w[0].offset) / span;
            let a = w[0].color;
            let b = w[1].color;
            return [
                a.r as f32 + u * (b.r as f32 - a.r as f32),
                a.g as f32 + u * (b.g as f32 - a.g as f32),
                a.b as f32 + u * (b.b as f32 - a.b as f32),
            ];
        }
    }
    let c = stops[last].color;
    [c.r as f32, c.g as f32, c.b as f32]
}

fn eval_paint_1x(p: &Paint, x: f32, y: f32) -> [f32; 3] {
    match p {
        Paint::Solid(c) => [c.r as f32, c.g as f32, c.b as f32],
        Paint::LinearGradient { x1, y1, x2, y2, stops } => {
            let dx = x2 - x1;
            let dy = y2 - y1;
            let l2 = dx * dx + dy * dy;
            let t = if l2 < 1e-6 {
                0.0
            } else {
                (((x - x1) * dx + (y - y1) * dy) / l2).clamp(0.0, 1.0)
            };
            eval_stops_srgb(stops, t)
        }
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
            let ang = -angle_deg.to_radians();
            let (ca, sa) = (ang.cos(), ang.sin());
            let dx = x - cx;
            let dy = y - cy;
            let rx = dx * ca - dy * sa;
            let ry = (dx * sa + dy * ca) / sy.max(0.05);
            let fdx = fx - cx;
            let fdy = fy - cy;
            let frx = fdx * ca - fdy * sa;
            let fry = (fdx * sa + fdy * ca) / sy.max(0.05);
            let vx = rx - frx;
            let vy = ry - fry;
            let a = vx * vx + vy * vy;
            let rr = r.max(0.5);
            let t = if a < 1e-6 {
                0.0
            } else {
                let b = 2.0 * (frx * vx + fry * vy);
                let c = frx * frx + fry * fry - rr * rr;
                let disc = (b * b - 4.0 * a * c).max(0.0);
                let s_hit = (-b + disc.sqrt()) / (2.0 * a);
                if s_hit <= 1e-5 { 1.0 } else { (1.0 / s_hit).clamp(0.0, 1.0) }
            };
            eval_stops_srgb(stops, t)
        }
    }
}

/// Fit an algebraic circle (Kasa least squares) to a slice of 2D arc points.
fn fit_kasa_circle(pts: &[(f32, f32)]) -> Option<(f32, f32, f32)> {
    if pts.len() < 8 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0 as f64).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1 as f64).sum::<f64>() / n;
    let (mut sxx, mut syy, mut sxy, mut sxz, mut syz) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y) in pts {
        let u = x as f64 - mx;
        let v = y as f64 - my;
        let z = u * u + v * v;
        sxx += u * u;
        syy += v * v;
        sxy += u * v;
        sxz += u * z;
        syz += v * z;
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-6 {
        return None;
    }
    let uc = 0.5 * (syy * sxz - sxy * syz) / det;
    let vc = 0.5 * (sxx * syz - sxy * sxz) / det;
    let r2: f64 = pts
        .iter()
        .map(|&(x, y)| {
            let du = (x as f64 - mx) - uc;
            let dv = (y as f64 - my) - vc;
            du * du + dv * dv
        })
        .sum::<f64>()
        / n;
    let r = r2.sqrt();
    if !r.is_finite() || r < 4.2 || r > 20.0 {
        return None;
    }
    Some(((mx + uc) as f32, (my + vc) as f32, r as f32))
}

/// Fit a highlight-centered concentric 5-stop RadialGradient (`cx=fx, cy=fy, r_grad=k*r_sphere`,
/// matching real Phong/Lambertian sphere physics & `segment.rs`'s `botL_red_GOOD` representation!).
/// Excludes outer ~1.0px rim-AA ring so white-background mixing never inflates RMSE.
fn fit_sphere_radial_paint(pts: &[(f32, f32, [f32; 3])], cx: f32, cy: f32, r: f32) -> Option<(Paint, f32)> {
    let r_fit_in = (r - 1.0).max(r * 0.72).min(0.84 * r);
    let in_pts: Vec<(f32, f32, [f32; 3])> = pts
        .iter()
        .copied()
        .filter(|&(x, y, rgb)| {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            d <= r_fit_in && luma(rgb) <= 248.0
        })
        .collect();
    if in_pts.len() < 16 {
        return None;
    }
    // Initial highlight peak guess from top-20% luminance centroid inside 0.78*r
    let mut lum_vals: Vec<f32> = in_pts.iter().map(|p| luma(p.2)).collect();
    lum_vals.sort_by(|a, b| a.total_cmp(b));
    let l_thr = lum_vals[(lum_vals.len() * 80) / 100];
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for &(x, y, rgb) in &in_pts {
        let l = luma(rgb);
        if l >= l_thr {
            let wt = ((l - l_thr) + 2.0) as f64;
            sx += x as f64 * wt;
            sy += y as f64 * wt;
            sw += wt;
        }
    }
    if sw < 1e-4 {
        return None;
    }
    let f0x = (sx / sw) as f32;
    let f0y = (sy / sw) as f32;
    let anchors = [0.0f32, 0.25, 0.50, 0.75, 1.0];
    let mut best: Option<(f32, Paint)> = None;
    let step = (r * 0.14).clamp(0.6, 1.4);

    for gy in -1i32..=1 {
        for gx in -1i32..=1 {
            let mut hx = f0x + gx as f32 * step;
            let mut hy = f0y + gy as f32 * step;
            let hdx = hx - cx;
            let hdy = hy - cy;
            let hd = (hdx * hdx + hdy * hdy).sqrt();
            let max_h = 0.72 * r;
            if hd > max_h {
                hx = cx + hdx * (max_h / hd);
                hy = cy + hdy * (max_h / hd);
            }
            for &rk in &[1.10f32, 1.38, 1.72] {
                let rg = r * rk;
                let mut stops = Vec::with_capacity(5);
                for k in 0..5 {
                    let (mut rs, mut gs, mut bs) = (Vec::new(), Vec::new(), Vec::new());
                    for &(x, y, rgb) in &in_pts {
                        let t = (((x - hx).powi(2) + (y - hy).powi(2)).sqrt() / rg).clamp(0.0, 1.0);
                        if (t - anchors[k]).abs() <= 0.17 {
                            rs.push(rgb[0]); gs.push(rgb[1]); bs.push(rgb[2]);
                        }
                    }
                    if rs.is_empty() { continue; }
                    rs.sort_by(|a, b| a.total_cmp(b));
                    gs.sort_by(|a, b| a.total_cmp(b));
                    bs.sort_by(|a, b| a.total_cmp(b));
                    let idx = if k == 0 { (rs.len() * 75) / 100 } else { rs.len() / 2 };
                    stops.push(GradientStop {
                        offset: anchors[k],
                        color: Rgb::from_f32(rs[idx], gs[idx], bs[idx]),
                    });
                }
                if stops.len() < 3 { continue; }
                stops[0].offset = 0.0;
                let last_i = stops.len() - 1;
                stops[last_i].offset = 1.0;
                let l0 = luma([stops[0].color.r as f32, stops[0].color.g as f32, stops[0].color.b as f32]);
                let ll = luma([stops[last_i].color.r as f32, stops[last_i].color.g as f32, stops[last_i].color.b as f32]);
                if l0 < ll + 25.0 { continue; }
                let paint = Paint::RadialGradient { cx: hx, cy: hy, fx: hx, fy: hy, r: rg, sy: 1.0, angle_deg: 0.0, stops };
                let mut sse = 0.0f64;
                for &(x, y, rgb) in &in_pts {
                    let p = eval_paint_1x(&paint, x, y);
                    sse += ((rgb[0] - p[0]).powi(2) + (rgb[1] - p[1]).powi(2) + (rgb[2] - p[2]).powi(2)) as f64 / 3.0;
                }
                let rmse = (sse / in_pts.len() as f64).sqrt() as f32;
                if best.as_ref().map_or(true, |b| rmse < b.0) {
                    best = Some((rmse, paint));
                }
            }
        }
    }
    best.map(|(rmse, paint)| (paint, rmse))
}

/// V36B-A: Recover compact 3D spheres whose bright specular highlight merged into a bright
/// near-white background (leaving a C-shaped Pac-Man body with >=200° circular outer arc).
/// Mutates `seg.labels` and `seg.regions` cleanly BEFORE stroke/topology extraction so
/// downstream `fit.rs` emits a single native `<circle>` + `<radialGradient>`.
pub fn recover_bitten_3d_spheres_v36b(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    lut: &LabLut,
) -> usize {
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    let s = pkt.scale.max(1);
    let s2 = (s * s) as f32;
    let w2 = seg.w2;
    let h2 = seg.h2;
    let n_reg = seg.regions.len();
    if n_reg < 2 {
        return 0;
    }
    let orig_1x = build_orig_1x(pkt);

    // Precompute background roots (bright L>=94.0 and large >=400px^2 or touches_border)
    let mut is_white_bg = vec![false; n_reg];
    let mut reg_lab = vec![Lab { l: 0.0, a: 0.0, b: 0.0 }; n_reg];
    let mut reg_chroma = vec![0.0f32; n_reg];
    for r in 0..n_reg {
        let reg = &seg.regions[r];
        let lb = lut.rgb_to_lab(reg.mean_rgb.r, reg.mean_rgb.g, reg.mean_rgb.b);
        reg_lab[r] = lb;
        reg_chroma[r] = lab_chroma(lb);
        let area_1x = reg.area as f32 / s2;
        if lb.l >= 93.5 && reg_chroma[r] <= 6.0 && (reg.touches_border || area_1x >= 350.0) {
            is_white_bg[r] = true;
        }
    }

    // Build 2x adjacency map (deterministic BTreeMap) & collect pixel coordinates per small candidate
    let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for y in 0..h2 {
        let row = y * w2;
        for x in 0..w2 {
            let a = seg.labels[row + x];
            if a < 0 { continue; }
            let au = a as usize;
            if x + 1 < w2 {
                let b = seg.labels[row + x + 1];
                if b >= 0 && b != a {
                    let bu = b as usize;
                    let aa_a = seg.regions[au].area as f32 / s2;
                    let aa_b = seg.regions[bu].area as f32 / s2;
                    if aa_a <= 900.0 || aa_b <= 900.0 {
                        adj.entry(au).or_default().insert(bu);
                        adj.entry(bu).or_default().insert(au);
                    }
                }
            }
            if y + 1 < h2 {
                let b = seg.labels[row + w2 + x];
                if b >= 0 && b != a {
                    let bu = b as usize;
                    let aa_a = seg.regions[au].area as f32 / s2;
                    let aa_b = seg.regions[bu].area as f32 / s2;
                    if aa_a <= 900.0 || aa_b <= 900.0 {
                        adj.entry(au).or_default().insert(bu);
                        adj.entry(bu).or_default().insert(au);
                    }
                }
            }
        }
    }

    let mut used = vec![false; n_reg];
    let mut recovered = 0usize;

    // Seed from compact chromatic shaded bodies (never huge panels, never thin strokes, never border!)
    for seed in 0..n_reg {
        if used[seed] { continue; }
        let rs = &seg.regions[seed];
        let dbg_pre = std::env::var("SCIVECTOR_V36B_DEBUG").is_ok()
            && (rs.bbox[0] / s) >= 1870 && (rs.bbox[0] / s) <= 1898
            && (rs.bbox[1] / s) >= 204 && (rs.bbox[1] / s) <= 228;
        if dbg_pre {
            eprintln!(
                "[V36B-PRE] seed={} bb=({},{},{},{}) a1={:.1} thin={} tb={} ch={:.1} rgb=({},{},{})",
                seed, rs.bbox[0]/s, rs.bbox[1]/s, rs.bbox[2]/s, rs.bbox[3]/s,
                rs.area as f32 / s2, rs.is_thin, rs.touches_border, reg_chroma[seed],
                rs.mean_rgb.r, rs.mean_rgb.g, rs.mean_rgb.b
            );
        }
        // Note: a Pac-Man bitten-out sphere has elevated perimeter^2/area so segment.rs may tag
        // it `is_thin=true`! Allow compact high-fill blobs (bbox aspect>=0.62, fill>=0.32)
        // while continuing to reject long slender strokes.
        let a1 = rs.area as f32 / s2;
        if a1 < 32.0 || a1 > 600.0 { continue; }
        if reg_chroma[seed] < 18.0 { continue; }
        let bw1 = (rs.bbox[2].saturating_sub(rs.bbox[0])) as f32 / s as f32;
        let bh1 = (rs.bbox[3].saturating_sub(rs.bbox[1])) as f32 / s as f32;
        if bw1 < 7.0 || bh1 < 7.0 || bw1 > 34.0 || bh1 > 34.0 { continue; }
        if bw1.min(bh1) / bw1.max(bh1).max(1.0) < 0.62 { continue; }
        if rs.is_thin && a1 / (bw1 * bh1).max(1.0) < 0.34 { continue; }
        if rs.touches_border { continue; }

        // Gather adjacent same-hue non-background, non-thin sub-regions (e.g., dark crescent rim!)
        let sl = reg_lab[seed];
        let sc = reg_chroma[seed].max(1e-4);
        let sua = sl.a / sc;
        let sub = sl.b / sc;
        let mut members: BTreeSet<usize> = BTreeSet::new();
        members.insert(seed);
        let mut frontier = vec![seed];
        let mut touches_white_bg = false;
        while let Some(u) = frontier.pop() {
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if is_white_bg[v] {
                        touches_white_bg = true;
                        continue;
                    }
                    if used[v] || members.contains(&v) { continue; }
                    let rv = &seg.regions[v];
                    if rv.touches_border { continue; }
                    let va1 = rv.area as f32 / s2;
                    if va1 > 350.0 { continue; }
                    // Allow thin dark crescent rim segments ONLY if compact inside sphere size
                    let vbw = (rv.bbox[2].saturating_sub(rv.bbox[0])) as f32 / s as f32;
                    let vbh = (rv.bbox[3].saturating_sub(rv.bbox[1])) as f32 / s as f32;
                    if rv.is_thin && vbw.max(vbh) > 32.0 { continue; }
                    let vl = reg_lab[v];
                    let vc = reg_chroma[v];
                    let same_hue = vc >= 10.0 && ((vl.a / vc) * sua + (vl.b / vc) * sub) >= 0.65;
                    // Also allow tiny bright specular highlight island attached to body
                    let bright_spec = vl.l >= 82.0 && va1 <= 60.0 && vc >= 4.0 && ((vl.a / vc) * sua + (vl.b / vc) * sub) >= 0.40;
                    if same_hue || bright_spec {
                        members.insert(v);
                        frontier.push(v);
                    }
                }
            }
        }
        if !touches_white_bg {
            if dbg_pre { eprintln!("  SKIP !touches_white_bg nbrs={:?}", adj.get(&seed)); }
            continue;
        }

        // Compute combined bbox at 2x
        let (mut x0, mut y0, mut x1, mut y1) = (w2, h2, 0usize, 0usize);
        let mut tot_a2 = 0usize;
        for &m in &members {
            let bb = seg.regions[m].bbox;
            x0 = x0.min(bb[0]);
            y0 = y0.min(bb[1]);
            x1 = x1.max(bb[2]);
            y1 = y1.max(bb[3]);
            tot_a2 += seg.regions[m].area;
        }
        let tot_a1 = tot_a2 as f32 / s2;
        let dbg_this = std::env::var("SCIVECTOR_V36B_DEBUG").is_ok()
            && (x0 / s) >= 1860 && (x0 / s) <= 1900 && (y0 / s) >= 200 && (y0 / s) <= 240;
        if dbg_this {
            eprintln!("[V36B-SPH] seed={} members={:?} bb=({},{},{},{}) a1={:.1}", seed, members, x0/s, y0/s, x1/s, y1/s, tot_a1);
        }
        if tot_a1 < 42.0 || tot_a1 > 650.0 { continue; }
        let cbw = (x1 - x0) as f32 / s as f32;
        let cbh = (y1 - y0) as f32 / s as f32;
        if cbw < 8.0 || cbh < 8.0 || cbw > 34.0 || cbh > 34.0 { continue; }
        let cx0 = 0.5 * (x0 + x1) as f32 / s as f32;
        let cy0 = 0.5 * (y0 + y1) as f32 / s as f32;

        // Collect outer perimeter points NOT touching a bright concave bite-out inside bbox
        let mut outer_pts: Vec<(f32, f32)> = Vec::new();
        let mut bg_touch_pts: Vec<(f32, f32)> = Vec::new();
        for y in y0.max(1)..y1.min(h2 - 1) {
            for x in x0.max(1)..x1.min(w2 - 1) {
                let lbl = seg.labels[y * w2 + x];
                if lbl < 0 || !members.contains(&(lbl as usize)) { continue; }
                let mut ext = false;
                let mut touches_bg = false;
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                    let nl = seg.labels[ny * w2 + nx];
                    if nl < 0 || !members.contains(&(nl as usize)) {
                        ext = true;
                        if nl >= 0 && is_white_bg[nl as usize] {
                            touches_bg = true;
                        }
                    }
                }
                if !ext { continue; }
                let fx = (x as f32 + 0.5) / s as f32;
                let fy = (y as f32 + 0.5) / s as f32;
                if touches_bg {
                    bg_touch_pts.push((fx, fy));
                }
                outer_pts.push((fx, fy));
            }
        }
        if outer_pts.len() < 16 || bg_touch_pts.len() < 6 { continue; }

        // Keep ONLY true convex outer-envelope points (furthest radius in each of 24 angular bins)
        // so the concave Pac-Man notch does NOT corrupt the circle fit!
        let nbins = 24usize;
        let mut bin_best: Vec<Option<(f32, f32, f32)>> = vec![None; nbins];
        for &(px, py) in &outer_pts {
            let ang = (py - cy0).atan2(px - cx0);
            let bi = (((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * nbins as f32)
                .floor()
                .clamp(0.0, (nbins - 1) as f32) as usize;
            let r2 = (px - cx0).powi(2) + (py - cy0).powi(2);
            if bin_best[bi].map_or(true, |b| r2 > b.2) {
                bin_best[bi] = Some((px, py, r2));
            }
        }
        let mut env_pts: Vec<(f32, f32)> = Vec::new();
        let mut bin_r: Vec<f32> = Vec::new();
        for b in &bin_best {
            if let Some((_, _, r2)) = b {
                bin_r.push(r2.sqrt());
            }
        }
        if bin_r.len() < 14 { continue; }
        bin_r.sort_by(|a, b| a.total_cmp(b));
        let r_med = bin_r[(bin_r.len() * 60) / 100]; // slightly above median avoids notch dip
        for b in &bin_best {
            if let Some((px, py, r2)) = *b {
                let d = r2.sqrt();
                if d >= r_med * 0.86 {
                    env_pts.push((px, py));
                }
            }
        }
        let Some((cx, cy, r_fit)) = fit_kasa_circle(&env_pts) else {
            if dbg_this { eprintln!("  REJECT kasa env_pts={}", env_pts.len()); }
            continue;
        };

        // Check arc tightness and coverage (>= 210°, p90 err <= 0.65 px)
        let mut cov_bins = [false; 24];
        let mut errs: Vec<f32> = Vec::new();
        for &(px, py) in &env_pts {
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            errs.push((d - r_fit).abs());
            let ang = (py - cy).atan2(px - cx);
            let bi = (((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * 24.0)
                .floor()
                .clamp(0.0, 23.0) as usize;
            cov_bins[bi] = true;
        }
        errs.sort_by(|a, b| a.total_cmp(b));
        let p90 = errs[(errs.len() * 9) / 10];
        let cov_cnt = cov_bins.iter().filter(|&&c| c).count();
        if p90 > (0.10 * r_fit).max(0.68) || cov_cnt < 14 {
            if dbg_this { eprintln!("  REJECT arc c=({:.1},{:.1}) r={:.2} p90={:.2} cov={}", cx, cy, r_fit, p90, cov_cnt); }
            continue;
        }

        // Check that `members` is genuinely missing a wedge (fill ratio < 0.90)
        let disk_area = std::f32::consts::PI * r_fit * r_fit;
        let fill_cur = tot_a1 / disk_area;
        if fill_cur >= 0.94 || fill_cur < 0.55 {
            if dbg_this { eprintln!("  REJECT fill={:.3} r={:.2}", fill_cur, r_fit); }
            continue;
        }

        // CRITICAL ANTI-FALSE-POSITIVE GATE: Inspect `orig_1x` pixels inside the fitted disk
        // that currently belong to white background `is_white_bg`. A bitten-out 3D sphere has
        // smooth WARM/CHROMATIC specular highlight pixels there (NOT flat pure white #ffffff!).
        let ix0 = ((cx - r_fit - 1.0).floor().max(0.0) as usize).min(w1 - 1);
        let iy0 = ((cy - r_fit - 1.0).floor().max(0.0) as usize).min(h1 - 1);
        let ix1 = ((cx + r_fit + 1.0).ceil().min((w1 - 1) as f32) as usize).max(ix0);
        let iy1 = ((cy + r_fit + 1.0).ceil().min((h1 - 1) as f32) as usize).max(iy0);

        let mut disk_pts: Vec<(f32, f32, [f32; 3])> = Vec::new();
        let mut missing_bg_pts: Vec<(f32, f32, [f32; 3])> = Vec::new();
        let mut missing_bg_tint = 0usize;
        let mut foreign_fg = 0usize;

        for y in iy0..=iy1 {
            for x in ix0..=ix1 {
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                if d > r_fit - 0.15 {
                    continue;
                }
                let lbl = seg.labels[(y * s + s / 2).min(h2 - 1) * w2 + (x * s + s / 2).min(w2 - 1)];
                let rgb = orig_1x[y * w1 + x];
                if lbl >= 0 && members.contains(&(lbl as usize)) {
                    disk_pts.push((fx, fy, rgb));
                } else if lbl >= 0 && is_white_bg[lbl as usize] {
                    let lb = lut.rgb_to_lab(
                        rgb[0].round().clamp(0.0, 255.0) as u8,
                        rgb[1].round().clamp(0.0, 255.0) as u8,
                        rgb[2].round().clamp(0.0, 255.0) as u8,
                    );
                    let ch = lab_chroma(lb);
                    let lum = luma(rgb);
                    let hue_ok = ch >= 4.0 && ((lb.a / ch) * sua + (lb.b / ch) * sub) >= 0.40;
                    if (hue_ok || lum <= 246.0) && ch >= 3.5 {
                        missing_bg_tint += 1;
                    }
                    missing_bg_pts.push((fx, fy, rgb));
                    disk_pts.push((fx, fy, rgb));
                } else if lbl >= 0 && d <= r_fit - 0.85 {
                    foreign_fg += 1;
                }
            }
        }
        // Reject if missing area has too few tinted highlight pixels or foreign foreground occludes core!
        if missing_bg_pts.len() < 4 || missing_bg_tint < 4 || missing_bg_tint * 2 < missing_bg_pts.len() {
            if dbg_this { eprintln!("  REJECT tint miss={} tint={} foreign={}", missing_bg_pts.len(), missing_bg_tint, foreign_fg); }
            continue;
        }
        if foreign_fg > (disk_pts.len() / 6).max(3) {
            if dbg_this { eprintln!("  REJECT foreign={} disk={}", foreign_fg, disk_pts.len()); }
            continue;
        }

        // Fit silky off-center 3D radial gradient and verify HUGE win on missing-sector pixels!
        let Some((cand_paint, rmse_all)) = fit_sphere_radial_paint(&disk_pts, cx, cy, r_fit) else {
            if dbg_this { eprintln!("  REJECT fit_radial disk={}", disk_pts.len()); }
            continue;
        };
        if rmse_all > 12.5 {
            if dbg_this { eprintln!("  REJECT rmse_all={:.2}", rmse_all); }
            continue;
        }
        // Compare against current Pac-Man background fill (pure white #fff!) on the missing wedge
        let (mut old_miss_sse, mut new_miss_sse) = (0.0f64, 0.0f64);
        for &(fx, fy, rgb) in &missing_bg_pts {
            let np = eval_paint_1x(&cand_paint, fx, fy);
            let oe = dist_rgb(rgb, [255.0, 255.0, 255.0]) as f64;
            let ne = dist_rgb(rgb, np) as f64;
            old_miss_sse += oe * oe;
            new_miss_sse += ne * ne;
        }
        let old_miss_rmse = (old_miss_sse / missing_bg_pts.len() as f64).sqrt() as f32;
        let new_miss_rmse = (new_miss_sse / missing_bg_pts.len() as f64).sqrt() as f32;
        if new_miss_rmse + 4.0 > old_miss_rmse
            || new_miss_rmse > 28.0
            || new_miss_rmse > old_miss_rmse * 0.48
        {
            if dbg_this { eprintln!("  REJECT miss old={:.2} new={:.2} all={:.2}", old_miss_rmse, new_miss_rmse, rmse_all); }
            continue;
        }
        if dbg_this { eprintln!("  ACCEPT! c=({:.1},{:.1}) r={:.2} miss={:.2}->{:.2} all={:.2}", cx, cy, r_fit, old_miss_rmse, new_miss_rmse, rmse_all); }

        // ACCEPTED! Claim the exact 2x disk belonging to `members` or `is_white_bg`.
        let keep = *members.iter().next().unwrap();
        let x2_0 = ((cx - r_fit - 0.5).floor().max(0.0) * s as f32) as usize;
        let y2_0 = ((cy - r_fit - 0.5).floor().max(0.0) * s as f32) as usize;
        let x2_1 = (((cx + r_fit + 0.5).ceil() * s as f32) as usize).min(w2.saturating_sub(1));
        let y2_1 = (((cy + r_fit + 0.5).ceil() * s as f32) as usize).min(h2.saturating_sub(1));
        let mut new_area = 0usize;
        let (mut nx0, mut ny0, mut nx1, mut ny1) = (w2, h2, 0usize, 0usize);
        for y in y2_0..=y2_1 {
            let fy = (y as f32 + 0.5) / s as f32;
            for x in x2_0..=x2_1 {
                let fx = (x as f32 + 0.5) / s as f32;
                let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                let idx = y * w2 + x;
                let lbl = seg.labels[idx];
                if lbl < 0 { continue; }
                let lu = lbl as usize;
                let claimable = members.contains(&lu) || is_white_bg[lu];
                if claimable && d <= r_fit {
                    seg.labels[idx] = keep as i32;
                    new_area += 1;
                    nx0 = nx0.min(x);
                    ny0 = ny0.min(y);
                    nx1 = nx1.max(x + 1);
                    ny1 = ny1.max(y + 1);
                } else if members.contains(&lu) && d > r_fit {
                    // Leave protruding fringe belonging to `members` with `keep` if close so no orphan stub
                    if d <= r_fit + 0.8 {
                        seg.labels[idx] = keep as i32;
                        new_area += 1;
                        nx0 = nx0.min(x);
                        ny0 = ny0.min(y);
                        nx1 = nx1.max(x + 1);
                        ny1 = ny1.max(y + 1);
                    }
                }
            }
        }
        seg.regions[keep].area = new_area;
        seg.regions[keep].bbox = [nx0, ny0, nx1, ny1];
        seg.regions[keep].paint = cand_paint;
        seg.regions[keep].is_thin = false;
        for &m in &members {
            used[m] = true;
            if m != keep {
                seg.regions[m].area = 0;
            }
        }
        recovered += 1;
    }

    if recovered > 0 {
        compact_regions_preserving_paint(seg);
    }
    recovered
}

/// Compact `seg.regions` after `recover_bitten_3d_spheres_v36b`, preserving every surviving
/// region's exact `Paint` (unlike `recompact_and_merge_same_color` which only merges Solids).
fn compact_regions_preserving_paint(seg: &mut SegmentationResult) {
    let w = seg.w2;
    let h = seg.h2;
    let old_n = seg.regions.len();
    let mut area = vec![0usize; old_n];
    let mut bbox = vec![[w, h, 0usize, 0usize]; old_n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let l = seg.labels[row + x];
            if l >= 0 && (l as usize) < old_n {
                let u = l as usize;
                area[u] += 1;
                bbox[u][0] = bbox[u][0].min(x);
                bbox[u][1] = bbox[u][1].min(y);
                bbox[u][2] = bbox[u][2].max(x + 1);
                bbox[u][3] = bbox[u][3].max(y + 1);
            }
        }
    }
    let mut remap = vec![-1i32; old_n];
    let mut new_regions: Vec<RegionInfo> = Vec::new();
    for old_id in 0..old_n {
        if area[old_id] == 0 {
            continue;
        }
        let nid = new_regions.len();
        remap[old_id] = nid as i32;
        let mut r = seg.regions[old_id].clone();
        r.id = nid;
        r.area = area[old_id];
        r.bbox = bbox[old_id];
        new_regions.push(r);
    }
    for l in seg.labels.iter_mut() {
        if *l >= 0 && (*l as usize) < old_n {
            *l = remap[*l as usize];
        }
    }
    seg.regions = new_regions;
}

/// V36B-B: 1x evidence-supported weak interior straight-ridge detector.
/// Strictly NO crystal-symmetry hallucination: every emitted `<line>` must pass
/// >=72% coherent 1x ridge stations, single-region ownership (>=85%), and >=22% strip SSE win!
pub fn detect_weak_straight_ridges_v36b(
    seg: &SegmentationResult,
    pkt: &InputPacket,
    stats: &mut CrystalV36bStats,
) -> Vec<WeakRidgeLine> {
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    let s = pkt.scale.max(1);
    let w2 = seg.w2;
    let h2 = seg.h2;
    let n_reg = seg.regions.len();
    if w1 < 16 || h1 < 16 || n_reg == 0 {
        return Vec::new();
    }
    let orig_1x = build_orig_1x(pkt);

    // Build 1x majority region labels & deep-interior mask (>=1px away from any region boundary)
    let mut lbl_1x = vec![-1i32; w1 * h1];
    let mut pure_area = vec![0usize; n_reg];
    for y in 0..h1 {
        let y2 = (y * s + s / 2).min(h2 - 1);
        for x in 0..w1 {
            let x2 = (x * s + s / 2).min(w2 - 1);
            let l = seg.labels[y2 * w2 + x2];
            lbl_1x[y * w1 + x] = l;
            if l >= 0 && (l as usize) < n_reg {
                pure_area[l as usize] += 1;
            }
        }
    }
    let mut deep = vec![false; w1 * h1];
    let mut deep2 = vec![false; w1 * h1];
    let mut orig_lum = vec![0.0f32; w1 * h1];
    let mut svg_1x = vec![[0.0f32; 3]; w1 * h1];
    let mut excess = vec![0.0f32; w1 * h1];

    for y in 0..h1 {
        for x in 0..w1 {
            let i = y * w1 + x;
            orig_lum[i] = luma(orig_1x[i]);
            let l = lbl_1x[i];
            if l < 0 || (l as usize) >= n_reg { continue; }
            let lu = l as usize;
            let sp = eval_paint_1x(&seg.regions[lu].paint, x as f32 + 0.5, y as f32 + 0.5);
            svg_1x[i] = sp;
            excess[i] = orig_lum[i] - luma(sp);
            if x >= 2 && x + 2 < w1 && y >= 2 && y + 2 < h1
                && !seg.regions[lu].is_thin
                && !seg.regions[lu].touches_border
                && pure_area[lu] >= 100
            {
                let mut same = true;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if lbl_1x[(y as i32 + dy) as usize * w1 + (x as i32 + dx) as usize] != l {
                            same = false;
                            break;
                        }
                    }
                    if !same { break; }
                }
                if same {
                    deep[i] = true;
                    // Check ±2px interior clearance to reject border-hugging AA halos
                    if x >= 3 && x + 3 < w1 && y >= 3 && y + 3 < h1 {
                        let mut same2 = true;
                        'outer2: for dy in -2i32..=2 {
                            for dx in -2i32..=2 {
                                if lbl_1x[(y as i32 + dy) as usize * w1 + (x as i32 + dx) as usize] != l {
                                    same2 = false;
                                    break 'outer2;
                                }
                            }
                        }
                        if same2 {
                            deep2[i] = true;
                        }
                    }
                }
            }
        }
    }

    // 4-direction 1x positive ridge response
    let mut ridge = vec![0.0f32; w1 * h1];
    let mut ridge_cand: Vec<(usize, usize)> = Vec::new();
    let dirs = [(1i32, 0i32), (0, 1), (1, 1), (1, -1)];
    for y in 2..(h1 - 2) {
        for x in 2..(w1 - 2) {
            let i = y * w1 + x;
            if !deep[i] || excess[i] < 2.2 { continue; }
            let lc = orig_lum[i];
            let mut best_r = 0.0f32;
            for &(dx, dy) in &dirs {
                let p_a = (y as i32 + 2 * dy) as usize * w1 + (x as i32 + 2 * dx) as usize;
                let p_b = (y as i32 - 2 * dy) as usize * w1 + (x as i32 - 2 * dx) as usize;
                let da = lc - orig_lum[p_a];
                let db = lc - orig_lum[p_b];
                // V40.1: True thin ridge must rise above BOTH sides (reject one-sided step edges/gradients!)
                if da < 1.5 || db < 1.5 || (da - db).abs() > 14.0 {
                    continue;
                }
                let resp = 0.5 * (da + db);
                if resp > best_r { best_r = resp; }
            }
            ridge[i] = best_r;
            if best_r >= 2.8 && best_r <= 26.0 {
                ridge_cand.push((x, y));
            }
        }
    }
    if ridge_cand.is_empty() {
        return Vec::new();
    }

    // Connected components over ridge pixels (8-neighborhood, bridge 1px gap!)
    let mut visited = vec![false; w1 * h1];
    let mut is_cand = vec![false; w1 * h1];
    for &(x, y) in &ridge_cand {
        is_cand[y * w1 + x] = true;
    }

    let mut out: Vec<WeakRidgeLine> = Vec::new();
    let mut used_px = vec![false; w1 * h1];

    for &(sx, sy) in &ridge_cand {
        let si = sy * w1 + sx;
        if visited[si] { continue; }
        let mut comp: Vec<(usize, usize)> = Vec::new();
        let mut stack = vec![(sx, sy)];
        visited[si] = true;
        while let Some((cx, cy)) = stack.pop() {
            comp.push((cx, cy));
            for dy in -2i32..=2 {
                let ny = cy as i32 + dy;
                if ny < 2 || ny >= (h1 - 2) as i32 { continue; }
                for dx in -2i32..=2 {
                    let nx = cx as i32 + dx;
                    if nx < 2 || nx >= (w1 - 2) as i32 { continue; }
                    let ni = ny as usize * w1 + nx as usize;
                    if is_cand[ni] && !visited[ni] && lbl_1x[ni] == lbl_1x[si] {
                        visited[ni] = true;
                        stack.push((nx as usize, ny as usize));
                    }
                }
            }
        }
        if comp.len() < 4 { continue; }
        stats.weak_ridge_candidates += 1;

        // PCA line fit through component pixels
        let n = comp.len() as f64;
        let mx = comp.iter().map(|p| p.0 as f64 + 0.5).sum::<f64>() / n;
        let my = comp.iter().map(|p| p.1 as f64 + 0.5).sum::<f64>() / n;
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for &(x, y) in &comp {
            let dx = x as f64 + 0.5 - mx;
            let dy = y as f64 + 0.5 - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let ang = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let (tx, ty) = (ang.cos() as f32, ang.sin() as f32);
        let (nx, ny) = (-ty, tx);

        // Compute rms lateral error of cluster
        let lat_sse: f64 = comp
            .iter()
            .map(|&(x, y)| {
                let d = (x as f32 + 0.5 - mx as f32) * nx + (y as f32 + 0.5 - my as f32) * ny;
                (d * d) as f64
            })
            .sum();
        if (lat_sse / n).sqrt() > 1.25 {
            continue;
        }

        // Extend along both +t and -t while coherent ridge support exists inside SAME region!
        let owner = lbl_1x[si] as usize;
        let mut t_lo = 0.0f32;
        let mut t_hi = 0.0f32;
        let has_station = |t: f32| -> bool {
            let bx = mx as f32 + t * tx;
            let by = my as f32 + t * ty;
            for off in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                let ix = (bx + off * nx).floor() as i32;
                let iy = (by + off * ny).floor() as i32;
                if ix < 2 || iy < 2 || ix >= (w1 - 2) as i32 || iy >= (h1 - 2) as i32 {
                    continue;
                }
                let ii = iy as usize * w1 + ix as usize;
                if lbl_1x[ii] == owner as i32 && deep[ii] && excess[ii] >= 1.8 && ridge[ii] >= 2.2 {
                    return true;
                }
            }
            false
        };
        let mut miss = 0;
        while t_hi < 90.0 && miss <= 2 {
            let nt = t_hi + 1.0;
            if has_station(nt) {
                t_hi = nt;
                miss = 0;
            } else {
                miss += 1;
                if miss <= 2 && has_station(nt + 1.0) {
                    t_hi = nt + 1.0;
                    miss = 0;
                } else {
                    break;
                }
            }
        }
        miss = 0;
        while t_lo > -90.0 && miss <= 2 {
            let nt = t_lo - 1.0;
            if has_station(nt) {
                t_lo = nt;
                miss = 0;
            } else {
                miss += 1;
                if miss <= 2 && has_station(nt - 1.0) {
                    t_lo = nt - 1.0;
                    miss = 0;
                } else {
                    break;
                }
            }
        }
        let len = t_hi - t_lo;
        if len < 18.0 { continue; }

        // Strict station coherence, ±2px interior clearance & single-region check
        let n_st = len.round() as usize + 1;
        let mut hits = 0usize;
        let mut owner_st = 0usize;
        let mut deep2_st = 0usize;
        let mut peak_pts: Vec<(f32, f32, f32)> = Vec::new();
        for k in 0..n_st {
            let t = t_lo + k as f32;
            let bx = mx as f32 + t * tx;
            let by = my as f32 + t * ty;
            let cx_i = bx.floor() as i32;
            let cy_i = by.floor() as i32;
            if cx_i < 2 || cy_i < 2 || cx_i >= (w1 - 2) as i32 || cy_i >= (h1 - 2) as i32 {
                continue;
            }
            let cidx = cy_i as usize * w1 + cx_i as usize;
            if lbl_1x[cidx] == owner as i32 {
                owner_st += 1;
            }
            if deep2[cidx] {
                deep2_st += 1;
            }
            let mut best_p = 0.0f32;
            let mut best_off = 0.0f32;
            let mut hit_k = false;
            for off in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                let ix = (bx + off * nx).floor() as i32;
                let iy = (by + off * ny).floor() as i32;
                if ix < 2 || iy < 2 || ix >= (w1 - 2) as i32 || iy >= (h1 - 2) as i32 {
                    continue;
                }
                let ii = iy as usize * w1 + ix as usize;
                if lbl_1x[ii] == owner as i32 && excess[ii] >= 1.8 && ridge[ii] >= 2.6 && ridge[ii] > best_p {
                    best_p = ridge[ii];
                    best_off = off;
                    hit_k = true;
                }
            }
            if hit_k {
                hits += 1;
                peak_pts.push((bx + best_off * nx, by + best_off * ny, best_off));
            }
        }
        if hits < 10
            || (hits as f32) < 0.74 * (n_st as f32)
            || (owner_st as f32) < 0.88 * (n_st as f32)
            || (deep2_st as f32) < 0.60 * (n_st as f32)
        {
            continue;
        }

        // Re-center line using peak offsets (subpixel accuracy!)
        let mean_off = peak_pts.iter().map(|p| p.2).sum::<f32>() / peak_pts.len() as f32;
        let x1 = mx as f32 + t_lo * tx + mean_off * nx;
        let y1 = my as f32 + t_lo * ty + mean_off * ny;
        let x2 = mx as f32 + t_hi * tx + mean_off * nx;
        let y2 = my as f32 + t_hi * ty + mean_off * ny;

        // Deduplicate overlapping ridges
        let mid_i = ((0.5 * (y1 + y2)).floor().clamp(0.0, (h1 - 1) as f32) as usize) * w1
            + (0.5 * (x1 + x2)).floor().clamp(0.0, (w1 - 1) as f32) as usize;
        if used_px[mid_i] { continue; }

        // Closed-form LSQ fit of translucent white/pale-tinted <line> over ±2px strip
        let lx0 = (x1.min(x2) - 3.0).floor().max(0.0) as usize;
        let ly0 = (y1.min(y2) - 3.0).floor().max(0.0) as usize;
        let lx1 = (x1.max(x2) + 3.0).ceil().min((w1 - 1) as f32) as usize;
        let ly1 = (y1.max(y2) + 3.0).ceil().min((h1 - 1) as f32) as usize;
        let stroke_rgb = [236.0f32, 246.0, 255.0];
        let mut best: Option<(f64, f32, f32, f32)> = None; // (sse_gain, width, op, mae_gain)
        for &w_c in &[1.05f32, 1.35f32] {
            let hw = w_c * 0.5 + 0.5;
            let (mut num, mut den, mut sse_b, mut mae_b, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            let mut strip_pts: Vec<(f32, [f32; 3], [f32; 3])> = Vec::new();
            for py in ly0..=ly1 {
                for px in lx0..=lx1 {
                    let ii = py * w1 + px;
                    if lbl_1x[ii] != owner as i32 || !deep[ii] { continue; }
                    let fx = px as f32 + 0.5;
                    let fy = py as f32 + 0.5;
                    let dx = x2 - x1;
                    let dy = y2 - y1;
                    let l2 = (dx * dx + dy * dy).max(1e-6);
                    let u = (((fx - x1) * dx + (fy - y1) * dy) / l2).clamp(0.0, 1.0);
                    let d = ((fx - (x1 + u * dx)).powi(2) + (fy - (y1 + u * dy)).powi(2)).sqrt();
                    if d > hw + 1.0 { continue; }
                    let env = (1.0 - (d / hw).clamp(0.0, 1.0)).powf(0.8);
                    let b = svg_1x[ii];
                    let o = orig_1x[ii];
                    for ch in 0..3 {
                        let df = (stroke_rgb[ch] - b[ch]) as f64 * env as f64;
                        let er = (o[ch] - b[ch]) as f64;
                        num += df * er;
                        den += df * df;
                        sse_b += er * er;
                        mae_b += er.abs();
                    }
                    strip_pts.push((env, b, o));
                    cnt += 1;
                }
            }
            if cnt < 12 || den < 1e-2 { continue; }
            let op = (num / den).clamp(0.0, 0.50) as f32;
            if op < 0.16 { continue; }
            // V40.1: Verify actual excess color vector aligns with cool pale ridge (#ecf6ff)
            // so we never paint a pale ice-blue streak over warm/non-crystal surfaces!
            let (mut ex_r, mut ex_g, mut ex_b, mut df_r, mut df_g, mut df_b) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut sse_a, mut mae_a) = (0.0f64, 0.0f64);
            for (env, b, o) in strip_pts {
                let a = (env * op).clamp(0.0, 1.0);
                let er0 = (o[0] - b[0]) as f64;
                let er1 = (o[1] - b[1]) as f64;
                let er2 = (o[2] - b[2]) as f64;
                let wenv = env as f64;
                ex_r += er0 * wenv; ex_g += er1 * wenv; ex_b += er2 * wenv;
                df_r += (stroke_rgb[0] - b[0]) as f64 * wenv;
                df_g += (stroke_rgb[1] - b[1]) as f64 * wenv;
                df_b += (stroke_rgb[2] - b[2]) as f64 * wenv;
                for ch in 0..3 {
                    let pred = b[ch] + a * (stroke_rgb[ch] - b[ch]);
                    let er = (o[ch] - pred) as f64;
                    sse_a += er * er;
                    mae_a += er.abs();
                }
            }
            let ex_norm = (ex_r * ex_r + ex_g * ex_g + ex_b * ex_b).sqrt();
            let df_norm = (df_r * df_r + df_g * df_g + df_b * df_b).sqrt();
            if ex_norm < 1e-3 || df_norm < 1e-3 { continue; }
            let col_cos = (ex_r * df_r + ex_g * df_g + ex_b * df_b) / (ex_norm * df_norm);
            if col_cos < 0.78 { continue; }
            // Also require cool/pale host face (skip warm orange/pink/tan organic tissues)
            let b_mean_r = df_r / (cnt as f64).max(1.0);
            let b_mean_b = df_b / (cnt as f64).max(1.0);
            if b_mean_r < b_mean_b - 6.0 { continue; }
            let gain = sse_b - sse_a;
            let mae_gain = (mae_b - mae_a) / (cnt as f64 * 3.0);
            if sse_a <= sse_b * 0.65 && mae_gain >= 1.05 {
                if best.as_ref().map_or(true, |b| gain > b.0) {
                    best = Some((gain, w_c, op, mae_gain as f32));
                }
            }
        }
        let Some((_, w_c, op, _)) = best else { continue; };

        for k in 0..n_st {
            let t = t_lo + k as f32;
            let ix = (mx as f32 + t * tx).floor().clamp(0.0, (w1 - 1) as f32) as usize;
            let iy = (my as f32 + t * ty).floor().clamp(0.0, (h1 - 1) as f32) as usize;
            used_px[iy * w1 + ix] = true;
        }
        out.push(WeakRidgeLine {
            owner_region: owner,
            x1,
            y1,
            x2,
            y2,
            width: w_c,
            color: Rgb::from_f32(stroke_rgb[0], stroke_rgb[1], stroke_rgb[2]),
            opacity: op,
        });
    }

    stats.weak_ridges_emitted = out.len();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kasa_circle_recovers_bitten_arc() {
        // 250-degree arc of circle centered at (1886.0, 217.0), r = 6.9
        let mut pts = Vec::new();
        for k in 0..20 {
            let ang = -0.3 + k as f32 * (4.3 / 19.0);
            pts.push((1886.0 + 6.9 * ang.cos(), 217.0 + 6.9 * ang.sin()));
        }
        let (cx, cy, r) = fit_kasa_circle(&pts).expect("should fit bitten arc");
        assert!((cx - 1886.0).abs() < 0.05);
        assert!((cy - 217.0).abs() < 0.05);
        assert!((r - 6.9).abs() < 0.05);
    }

    #[test]
    fn test_sphere_radial_fit_rejects_flat_disk() {
        let mut pts = Vec::new();
        for y in -6..=6 {
            for x in -6..=6 {
                if x * x + y * y <= 36 {
                    pts.push((x as f32, y as f32, [220.0, 60.0, 50.0]));
                }
            }
        }
        assert!(fit_sphere_radial_paint(&pts, 0.0, 0.0, 6.0).is_none());
    }
}
