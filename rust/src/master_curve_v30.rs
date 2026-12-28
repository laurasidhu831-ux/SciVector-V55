//! V30.2 High-Tension Illustrator Master Curve Engine.
//!
//! Operates directly on the crack-free planar `(BoundaryGraph, FittedChain[], JunctionGraph)`
//! while consulting the **untouched radiance/region statistics** (`SegmentationResult`,
//! `InputPacket`) for photometric/contrast-guarded drift control:
//!   1. **Adaptive Photometric Guard**: hard-locks `RadialGradient` sphere silhouettes
//!      and caps T-junction and fairing drift at 0.35 px on small,
//!      thin, or high-contrast regions so sharp nodes, tiny crimson specs, and crisp pore
//!      corners never soften.
//!   2. **Contrast-Guarded Cross-T-Junction Fairing**: relaxes smooth degree-3 T-junctions
//!      toward their collinear parent chord while syncing all 3 incident endpoints bit-exactly
//!      (`ShMis = 0`, `real_crack = 0`).
//!   3. **Watertight Multi-Scale Taubin Fairing + High-Tension Cubic MDL Refit**: resamples
//!      each unlocked chain with exact `jgraph.pos` endpoints, detects true anatomical corners
//!      at multi-scale chord windows (`±5..7 px`), applies non-shrinking Taubin smoothing on
//!      smooth spans, fits sweeping low-anchor cubics (Schneider-style recursive max-error
//!      splitting with multi-scale chord tangents & relaxed `0.85–1.25 px` tolerance on smooth
//!      non-corner chains), enforces straight-line MDL collapse, and aligns internal smooth
//!      joins to exact G1 continuity.
//!   4. **Final Bit-Exact Junction Sync**: guarantees mathematical watertightness (`seam = 0`).
//!
//! Strictly deterministic (zero `HashMap`/`HashSet`/`partial_cmp`). Rust Edition 2021.

use crate::fit::{FittedChain, PrimitiveSeg, Pt};
use crate::io_bin::InputPacket;
use crate::optimize::JunctionGraph;
use crate::segment::{Paint, SegmentationResult};
use crate::topology::BoundaryGraph;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V30Mode {
    Off,
    V30A,
    V30B,
    V30C,
    Artisan2,
}

impl V30Mode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "none" => Some(Self::Off),
            "a" | "v30a" => Some(Self::V30A),
            "b" | "v30b" => Some(Self::V30B),
            "c" | "v30c" => Some(Self::V30C),
            "artisan2" | "artisan2_safe" | "artisan2-safe" | "v302" | "v341" | "ht" | "high-tension" | "high_tension" => Some(Self::Artisan2),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V30Params {
    pub fit_tol_px: f64,
    pub fit_tol_small_hc_px: f64,
    pub line_tol_px: f64,
    pub min_seg_px: f64,
    pub corner_deg: f64,
    pub g1_join_deg: f64,
    pub corner_window_px: f64,
    pub taubin_iters: usize,
    pub taubin_lambda: f64,
    pub taubin_mu: f64,
    pub taubin_max_disp_px: f64,
    pub t_fair_strength: f64,
    pub t_fair_iters: usize,
    pub max_t_move_px: f64,
    pub max_t_move_small_hc_px: f64,
    pub small_area_1x_thresh: f64,
    pub high_contrast_rgb_thresh: f64,
    pub max_refit_depth: usize,
    pub curvature_weight: f64,
    pub promote_polyline_to_cubic: bool,
    pub resample_step_px: f64,
}

impl V30Params {
    pub fn for_mode(mode: V30Mode) -> Option<Self> {
        match mode {
            V30Mode::Off => None,
            V30Mode::V30A => Some(Self {
                fit_tol_px: 0.48,
                fit_tol_small_hc_px: 0.28,
                line_tol_px: 0.26,
                min_seg_px: 3.0,
                corner_deg: 36.0,
                g1_join_deg: 32.0,
                corner_window_px: 4.5,
                taubin_iters: 2,
                taubin_lambda: 0.36,
                taubin_mu: -0.37,
                taubin_max_disp_px: 0.45,
                t_fair_strength: 0.45,
                t_fair_iters: 2,
                max_t_move_px: 0.55,
                max_t_move_small_hc_px: 0.25,
                small_area_1x_thresh: 130.0,
                high_contrast_rgb_thresh: 95.0,
                max_refit_depth: 7,
                curvature_weight: 0.08,
                promote_polyline_to_cubic: true,
                resample_step_px: 1.25,
            }),
            V30Mode::V30B => Some(Self {
                fit_tol_px: 0.78,
                fit_tol_small_hc_px: 0.35,
                line_tol_px: 0.38,
                min_seg_px: 4.2,
                corner_deg: 44.0,
                g1_join_deg: 40.0,
                corner_window_px: 5.5,
                taubin_iters: 4,
                taubin_lambda: 0.45,
                taubin_mu: -0.47,
                taubin_max_disp_px: 0.80,
                t_fair_strength: 0.65,
                t_fair_iters: 3,
                max_t_move_px: 0.85,
                max_t_move_small_hc_px: 0.32,
                small_area_1x_thresh: 130.0,
                high_contrast_rgb_thresh: 90.0,
                max_refit_depth: 7,
                curvature_weight: 0.14,
                promote_polyline_to_cubic: true,
                resample_step_px: 1.25,
            }),
            V30Mode::V30C => Some(Self {
                fit_tol_px: 1.15,
                fit_tol_small_hc_px: 0.42,
                line_tol_px: 0.50,
                min_seg_px: 5.5,
                corner_deg: 52.0,
                g1_join_deg: 48.0,
                corner_window_px: 6.5,
                taubin_iters: 6,
                taubin_lambda: 0.50,
                taubin_mu: -0.52,
                taubin_max_disp_px: 1.20,
                t_fair_strength: 0.82,
                t_fair_iters: 4,
                max_t_move_px: 1.20,
                max_t_move_small_hc_px: 0.35,
                small_area_1x_thresh: 130.0,
                high_contrast_rgb_thresh: 90.0,
                max_refit_depth: 6,
                curvature_weight: 0.22,
                promote_polyline_to_cubic: true,
                resample_step_px: 1.30,
            }),
            // Flagship High-Tension Illustrator Curve Engine:
            // Sweeping low-anchor cubics on smooth organic contours (`fit_tol ≈ 1.05 px`,
            // non-shrinking Taubin + G1 join alignment) with strict `<= 0.35 px` cap on
            // small/thin/high-contrast features and full radial-sphere protection.
            V30Mode::Artisan2 => Some(Self {
                fit_tol_px: 1.08,
                fit_tol_small_hc_px: 0.24,
                line_tol_px: 0.42,
                min_seg_px: 5.2,
                corner_deg: 50.0,
                g1_join_deg: 46.0,
                corner_window_px: 6.2,
                taubin_iters: 6,
                taubin_lambda: 0.50,
                taubin_mu: -0.52,
                taubin_max_disp_px: 1.08,
                t_fair_strength: 0.78,
                t_fair_iters: 4,
                max_t_move_px: 0.98,
                max_t_move_small_hc_px: 0.22,
                small_area_1x_thresh: 145.0,
                high_contrast_rgb_thresh: 82.0,
                max_refit_depth: 6,
                curvature_weight: 0.20,
                promote_polyline_to_cubic: true,
                resample_step_px: 1.25,
            }),
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct V30Stats {
    pub segs_before: usize,
    pub segs_after: usize,
    pub pairs_merged: usize,
    pub chains_refit_ht: usize,
    pub lines_promoted_to_cubic: usize,
    pub g1_joins_aligned: usize,
    pub t_junctions_faired: usize,
    pub t_junctions_capped_hc: usize,
    pub radial_chains_protected: usize,
    pub curvature_energy_before: f64,
    pub curvature_energy_after: f64,
}

#[derive(Clone, Copy, Debug)]
struct ChainRisk {
    is_radial_protected: bool,
    is_small_or_hc: bool,
    is_thin_hc_lock: bool,
    is_organic_compact_pore: bool,
}

#[inline]
fn rgb_dist(a: crate::color::Rgb, b: crate::color::Rgb) -> f64 {
    let dr = a.r as f64 - b.r as f64;
    let dg = a.g as f64 - b.g as f64;
    let db = a.b as f64 - b.b as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

fn is_compact_radial_region(reg: &crate::segment::RegionInfo, scale: f64) -> bool {
    if !matches!(reg.paint, Paint::RadialGradient { .. }) {
        return false;
    }
    let bw = (reg.bbox[2].saturating_sub(reg.bbox[0]) as f64) / scale.max(1.0);
    let bh = (reg.bbox[3].saturating_sub(reg.bbox[1]) as f64) / scale.max(1.0);
    let max_d = bw.max(bh).max(1.0);
    let min_d = bw.min(bh).max(1.0);
    let area1x = (reg.area as f64) / (scale * scale).max(1.0);
    let aspect = max_d / min_d;
    let fill = area1x / (bw * bh).max(1.0);
    // Compact shaded circular or elliptical sphere or glossy organelle.
    area1x >= 28.0 && aspect <= 2.15 && fill >= 0.35
}

fn classify_chain_risk(
    graph: &BoundaryGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    seg_res: &SegmentationResult,
    scale: f64,
    params: &V30Params,
) -> Vec<ChainRisk> {
    let s2 = (scale * scale).max(1.0);
    let mut risks = Vec::with_capacity(graph.chains.len());
    for cid in 0..graph.chains.len() {
        let (lr, rr) = chain_sides.get(cid).copied().unwrap_or((None, None));
        let mut min_area = f64::INFINITY;
        let mut is_thin = false;
        let mut is_rad = false;
        let mut c_left = seg_res.bg_color;
        let mut c_right = seg_res.bg_color;

        let mut is_thin_hc_lock = false;
        let mut min_perim_area_ratio = 0.0f64;
        let mut smaller_par = f64::INFINITY;
        let mut smaller_is_thin = false;

        if let Some(lid) = lr {
            if lid < seg_res.regions.len() {
                let r = &seg_res.regions[lid];
                let a = (r.area as f64) / s2;
                let bw = (r.bbox[2].saturating_sub(r.bbox[0]) as f64) / scale.max(1.0);
                let bh = (r.bbox[3].saturating_sub(r.bbox[1]) as f64) / scale.max(1.0);
                let perim_est = 2.0 * (bw + bh);
                let par = (perim_est * perim_est) / a.max(1.0);
                min_perim_area_ratio = min_perim_area_ratio.max(par);
                if a < min_area {
                    smaller_par = par;
                    smaller_is_thin = r.is_thin;
                }
                min_area = min_area.min(a);
                is_thin |= r.is_thin;
                is_rad |= is_compact_radial_region(r, scale);
                c_left = r.mean_rgb;
            }
        }
        if let Some(rid) = rr {
            if rid < seg_res.regions.len() {
                let r = &seg_res.regions[rid];
                let a = (r.area as f64) / s2;
                let bw = (r.bbox[2].saturating_sub(r.bbox[0]) as f64) / scale.max(1.0);
                let bh = (r.bbox[3].saturating_sub(r.bbox[1]) as f64) / scale.max(1.0);
                let perim_est = 2.0 * (bw + bh);
                let par = (perim_est * perim_est) / a.max(1.0);
                min_perim_area_ratio = min_perim_area_ratio.max(par);
                if a < min_area {
                    smaller_par = par;
                    smaller_is_thin = r.is_thin;
                }
                min_area = min_area.min(a);
                is_thin |= r.is_thin;
                is_rad |= is_compact_radial_region(r, scale);
                c_right = r.mean_rgb;
            }
        }
        if !min_area.is_finite() {
            min_area = 0.0;
        }
        let contrast = rgb_dist(c_left, c_right);
        let ll = 0.299 * c_left.r as f64 + 0.587 * c_left.g as f64 + 0.114 * c_left.b as f64;
        let lr_lum = 0.299 * c_right.r as f64 + 0.587 * c_right.g as f64 + 0.114 * c_right.b as f64;
        let (dark_c, light_c, dark_luma_min, light_luma_max) = if ll <= lr_lum {
            (c_left, c_right, ll, lr_lum)
        } else {
            (c_right, c_left, lr_lum, ll)
        };
        let chroma_of = |c: crate::color::Rgb| -> f64 {
            let mx = c.r.max(c.g).max(c.b) as f64;
            let mn = c.r.min(c.g).min(c.b) as f64;
            if mx > 1.0 { (mx - mn) / mx } else { 0.0 }
        };
        let is_neutral_ink_on_light = chroma_of(dark_c) <= 0.18
            && dark_luma_min <= 115.0
            && light_luma_max >= 210.0
            && chroma_of(light_c) <= 0.14;
        // V37B: Compact rounded chromatic biological pores/cells (measured on the ENCLOSED
        // smaller region, NOT the sprawling host matrix! `area >= 18 px^2`, `!smaller_is_thin`,
        // `smaller_par <= 25`, non-neutral ink) escape the rigid 0.24px pixel-staircase lock
        // so their walls become sweeping Illustrator Bezier rims!
        let is_organic_compact_pore = !smaller_is_thin
            && !is_rad
            && min_area >= 18.0
            && smaller_par <= 25.0
            && !is_neutral_ink_on_light
            && contrast >= params.high_contrast_rgb_thresh;
        // V34.1 hard-lock thin/small high-contrast dark strokes, curved arrows, and text ink
        // (avoids bloated crescent wedges and protects text glyphs).
        if contrast >= 75.0
            && !is_organic_compact_pore
            && (is_thin || min_area < 400.0 || min_perim_area_ratio > 28.0)
            && dark_luma_min < 150.0
        {
            is_thin_hc_lock = true;
        }
        let is_small_or_hc = is_thin
            || min_area < params.small_area_1x_thresh
            || contrast >= params.high_contrast_rgb_thresh
            || min_perim_area_ratio > 28.0;
        risks.push(ChainRisk {
            is_radial_protected: is_rad,
            is_small_or_hc,
            is_thin_hc_lock,
            is_organic_compact_pore,
        });
    }
    risks
}

#[inline]
fn seg_p0(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p0, .. } => p0,
        PrimitiveSeg::Cubic { p0, .. } => p0,
    }
}

#[inline]
fn seg_p3(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p1, .. } => p1,
        PrimitiveSeg::Cubic { p3, .. } => p3,
    }
}

#[inline]
fn eval_seg(s: PrimitiveSeg, t: f64) -> Pt {
    match s {
        PrimitiveSeg::Line { p0, p1 } => Pt {
            x: p0.x + (p1.x - p0.x) * t,
            y: p0.y + (p1.y - p0.y) * t,
        },
        PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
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
    }
}

#[inline]
fn seg_len_approx(s: PrimitiveSeg) -> f64 {
    match s {
        PrimitiveSeg::Line { p0, p1 } => p0.dist(p1),
        PrimitiveSeg::Cubic { p0, .. } => {
            let mut acc = 0.0;
            let mut prev = p0;
            for k in 1..=6 {
                let p = eval_seg(s, (k as f64) / 6.0);
                acc += prev.dist(p);
                prev = p;
            }
            acc
        }
    }
}

#[inline]
fn unit_vec(v: Pt) -> Pt {
    let n = v.norm();
    if n > 1e-8 { v.scale(1.0 / n) } else { Pt { x: 1.0, y: 0.0 } }
}

#[inline]
fn seg_start_tan(s: PrimitiveSeg) -> Pt {
    let v = match s {
        PrimitiveSeg::Line { p0, p1 } => p1.sub(p0),
        PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
            let d1 = c1.sub(p0);
            if d1.norm() > 1e-4 {
                d1
            } else {
                let d2 = c2.sub(p0);
                if d2.norm() > 1e-4 { d2 } else { p3.sub(p0) }
            }
        }
    };
    unit_vec(v)
}

#[inline]
fn seg_end_tan(s: PrimitiveSeg) -> Pt {
    let v = match s {
        PrimitiveSeg::Line { p0, p1 } => p1.sub(p0),
        PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
            let d1 = p3.sub(c2);
            if d1.norm() > 1e-4 {
                d1
            } else {
                let d2 = p3.sub(c1);
                if d2.norm() > 1e-4 { d2 } else { p3.sub(p0) }
            }
        }
    };
    unit_vec(v)
}

#[inline]
fn turning_angle_deg(t_in: Pt, t_out: Pt) -> f64 {
    t_in.dot(t_out).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Discrete curvature-variation energy approximation `Σ (κ_{i+1} - κ_i)² ds` along a segment.
fn seg_curv_var_energy(s: PrimitiveSeg, n: usize) -> f64 {
    match s {
        PrimitiveSeg::Line { .. } => 0.0,
        PrimitiveSeg::Cubic { .. } => {
            let pts: Vec<Pt> = (0..=n).map(|k| eval_seg(s, (k as f64) / (n as f64))).collect();
            let mut kappas = Vec::with_capacity(n.saturating_sub(1));
            let mut lens = Vec::with_capacity(n.saturating_sub(1));
            for i in 1..n {
                let a = pts[i].sub(pts[i - 1]);
                let b = pts[i + 1].sub(pts[i]);
                let la = a.norm();
                let lb = b.norm();
                let ds = 0.5 * (la + lb);
                if la > 1e-5 && lb > 1e-5 && ds > 1e-5 {
                    let cross = a.x * b.y - a.y * b.x;
                    let ang = (cross / (la * lb)).clamp(-1.0, 1.0).asin();
                    kappas.push(ang / ds);
                    lens.push(ds);
                }
            }
            if kappas.len() < 2 {
                return 0.0;
            }
            let mut e = 0.0;
            for i in 1..kappas.len() {
                let dk = kappas[i] - kappas[i - 1];
                let ds = 0.5 * (lens[i] + lens[i - 1]);
                e += dk * dk * ds;
            }
            e
        }
    }
}

/// Arc-length resample an existing `FittedChain` into evenly spaced ordered points,
/// preserving exact start/end vertices so watertightness holds unconditionally.
fn resample_chain_uniform(fc: &FittedChain, step_px: f64, is_closed: bool) -> Vec<Pt> {
    if fc.segs.is_empty() {
        return Vec::new();
    }
    let mut dense: Vec<Pt> = Vec::with_capacity(fc.segs.len() * 6 + 1);
    for (si, &s) in fc.segs.iter().enumerate() {
        let len = seg_len_approx(s);
        let kmax = ((len / (step_px * 0.65)).ceil() as usize).clamp(3, 18);
        let k0 = if si == 0 { 0 } else { 1 };
        for k in k0..=kmax {
            dense.push(eval_seg(s, (k as f64) / (kmax as f64)));
        }
    }
    if dense.len() < 3 {
        return dense;
    }
    let mut arc = vec![0.0f64; dense.len()];
    for i in 1..dense.len() {
        arc[i] = arc[i - 1] + dense[i].dist(dense[i - 1]);
    }
    let total = arc[dense.len() - 1];
    if total < step_px * 1.5 {
        return vec![dense[0], *dense.last().unwrap()];
    }
    let n_out = ((total / step_px).round() as usize).max(3);
    let ds = total / (n_out as f64);
    let mut out = Vec::with_capacity(n_out + 1);
    out.push(dense[0]);
    let mut j = 0usize;
    for k in 1..n_out {
        let target = (k as f64) * ds;
        while j + 1 < dense.len() && arc[j + 1] < target {
            j += 1;
        }
        let seg_l = (arc[j + 1] - arc[j]).max(1e-8);
        let t = ((target - arc[j]) / seg_l).clamp(0.0, 1.0);
        out.push(Pt {
            x: dense[j].x + (dense[j + 1].x - dense[j].x) * t,
            y: dense[j].y + (dense[j + 1].y - dense[j].y) * t,
        });
    }
    if is_closed {
        out.push(dense[0]);
    } else {
        out.push(*dense.last().unwrap());
    }
    out
}

/// Cumulative arc-length table for a polyline.
fn polyline_arc(pts: &[Pt]) -> Vec<f64> {
    let mut arc = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        arc[i] = arc[i - 1] + pts[i].dist(pts[i - 1]);
    }
    arc
}

/// Detect genuine anatomical corners using a multi-scale chord window `±win_px`.
/// Returns boolean mask of length `pts.len()` (`true` = hard-locked corner).
fn detect_multiscale_corners(pts: &[Pt], is_closed: bool, win_px: f64, corner_deg: f64) -> Vec<bool> {
    let n = pts.len();
    let mut is_corner = vec![false; n];
    if n < 5 {
        return is_corner;
    }
    let m = if is_closed { n - 1 } else { n };
    if m < 4 {
        return is_corner;
    }
    let step_est = {
        let mut s = 0.0;
        for i in 1..n {
            s += pts[i].dist(pts[i - 1]);
        }
        (s / ((n - 1) as f64)).max(0.4)
    };
    let w_idx = ((win_px / step_est).round() as usize).clamp(2, (m / 3).max(2));
    let mut angles = vec![0.0f64; m];
    for i in 0..m {
        if !is_closed && (i < w_idx || i + w_idx >= m) {
            continue;
        }
        let pi_prev = if is_closed { (i + m - w_idx) % m } else { i - w_idx };
        let pi_next = if is_closed { (i + w_idx) % m } else { i + w_idx };
        let v_in = pts[i].sub(pts[pi_prev]);
        let v_out = pts[pi_next].sub(pts[i]);
        if v_in.norm() < 0.8 || v_out.norm() < 0.8 {
            continue;
        }
        angles[i] = turning_angle_deg(unit_vec(v_in), unit_vec(v_out));
    }
    // Non-maximum suppression inside `±w_idx` so only the true apex is locked
    let nms = (w_idx / 2).max(2);
    for i in 0..m {
        if angles[i] < corner_deg {
            continue;
        }
        let mut is_peak = true;
        for d in 1..=nms {
            let l = if is_closed { (i + m - d) % m } else if i >= d { i - d } else { continue };
            let r = if is_closed { (i + d) % m } else if i + d < m { i + d } else { continue };
            if angles[l] > angles[i] || (angles[r] >= angles[i] && r > i) {
                is_peak = false;
                break;
            }
        }
        if is_peak {
            is_corner[i] = true;
        }
    }
    if is_closed && is_corner[0] {
        is_corner[n - 1] = true;
    }
    if !is_closed {
        is_corner[0] = true;
        is_corner[n - 1] = true;
    }
    is_corner
}

/// Non-shrinking Taubin `(λ, μ)` fairing on interior non-corner vertices of a polyline,
/// with strict per-vertex max displacement cap from original coordinates.
fn taubin_fair_polyline(
    pts: &mut [Pt],
    locked: &[bool],
    is_closed: bool,
    iters: usize,
    lambda: f64,
    mu: f64,
    max_disp_px: f64,
) {
    let n = pts.len();
    if n < 4 || iters == 0 || max_disp_px <= 1e-4 {
        return;
    }
    let orig = pts.to_vec();
    let m = if is_closed { n - 1 } else { n };
    let mut buf = pts.to_vec();

    for _ in 0..iters {
        for &w in &[lambda, mu] {
            for i in 0..m {
                if locked[i] || (!is_closed && (i == 0 || i == m - 1)) {
                    buf[i] = pts[i];
                    continue;
                }
                let prev = if is_closed { (i + m - 1) % m } else { i - 1 };
                let next = if is_closed { (i + 1) % m } else { i + 1 };
                let avg = Pt {
                    x: 0.5 * (pts[prev].x + pts[next].x),
                    y: 0.5 * (pts[prev].y + pts[next].y),
                };
                let mut cand = Pt {
                    x: pts[i].x + (avg.x - pts[i].x) * w,
                    y: pts[i].y + (avg.y - pts[i].y) * w,
                };
                let off = cand.sub(orig[i]);
                let d = off.norm();
                if d > max_disp_px {
                    cand = orig[i].add(off.scale(max_disp_px / d));
                }
                buf[i] = cand;
            }
            if is_closed {
                buf[n - 1] = buf[0];
            }
            pts.copy_from_slice(&buf);
        }
    }
}

/// Multi-scale unit tangent estimate at start/end of a sampled slice (smooths residual micro-noise).
fn estimate_span_end_tangents(pts: &[Pt], win_px: f64) -> (Pt, Pt) {
    let n = pts.len();
    if n < 2 {
        return (Pt { x: 1.0, y: 0.0 }, Pt { x: -1.0, y: 0.0 });
    }
    let mut acc_s = 0.0;
    let mut i_s = 1usize;
    while i_s + 1 < n && acc_s < win_px {
        acc_s += pts[i_s].dist(pts[i_s - 1]);
        i_s += 1;
    }
    // Slight weighting toward closer point on sharp bends while filtering 1px jitter
    let t0 = unit_vec(pts[i_s].sub(pts[0]));

    let mut acc_e = 0.0;
    let mut i_e = n - 2;
    while i_e > 0 && acc_e < win_px {
        acc_e += pts[i_e + 1].dist(pts[i_e]);
        i_e -= 1;
    }
    let t3_back = unit_vec(pts[i_e].sub(pts[n - 1]));
    (t0, t3_back)
}

/// Fit a single endpoint-interpolating, tangent-anchored cubic Bézier via chord-length LSQ.
fn fit_cubic_lsq_tangents(pts: &[Pt], t0: Pt, t3_back: Pt) -> PrimitiveSeg {
    let n = pts.len();
    let p0 = pts[0];
    let p3 = pts[n - 1];
    let chord = p0.dist(p3);
    if n < 4 || chord < 1e-4 {
        return PrimitiveSeg::Line { p0, p1: p3 };
    }
    let u_raw = polyline_arc(pts);
    let tot = u_raw[n - 1].max(1e-6);

    let mut c00 = 0.0f64;
    let mut c01 = 0.0f64;
    let mut c11 = 0.0f64;
    let mut x0 = 0.0f64;
    let mut x1 = 0.0f64;
    for i in 0..n {
        let t = u_raw[i] / tot;
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;
        let a1 = t0.scale(b1);
        let a2 = t3_back.scale(b2);
        let rhs = Pt {
            x: pts[i].x - (b0 + b1) * p0.x - (b2 + b3) * p3.x,
            y: pts[i].y - (b0 + b1) * p0.y - (b2 + b3) * p3.y,
        };
        c00 += a1.dot(a1);
        c01 += a1.dot(a2);
        c11 += a2.dot(a2);
        x0 += a1.dot(rhs);
        x1 += a2.dot(rhs);
    }
    let det = c00 * c11 - c01 * c01;
    let (mut alpha1, mut alpha2) = if det.abs() > 1e-9 {
        ((c11 * x0 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (tot / 3.0, tot / 3.0)
    };
    let min_h = 0.06 * tot;
    let max_h = 0.72 * tot;
    if !alpha1.is_finite() || alpha1 < min_h || alpha1 > max_h {
        alpha1 = (tot / 3.0).clamp(min_h, max_h);
    }
    if !alpha2.is_finite() || alpha2 < min_h || alpha2 > max_h {
        alpha2 = (tot / 3.0).clamp(min_h, max_h);
    }
    PrimitiveSeg::Cubic {
        p0,
        c1: p0.add(t0.scale(alpha1)),
        c2: p3.add(t3_back.scale(alpha2)),
        p3,
    }
}

/// Measure worst point-to-segment distance and index of worst sample.
fn worst_err_and_idx(pts: &[Pt], cand: PrimitiveSeg, m: usize) -> (f64, usize) {
    let curve: Vec<Pt> = (0..=m).map(|k| eval_seg(cand, (k as f64) / (m as f64))).collect();
    let mut worst = 0.0f64;
    let mut worst_i = pts.len() / 2;
    for (idx, &p) in pts.iter().enumerate() {
        let mut best_d2 = f64::INFINITY;
        for w in curve.windows(2) {
            let a = w[0];
            let b = w[1];
            let ab = b.sub(a);
            let ab2 = ab.dot(ab);
            let t = if ab2 > 1e-12 {
                (p.sub(a).dot(ab) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = a.add(ab.scale(t));
            let dv = p.sub(q);
            let d2 = dv.dot(dv);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d = best_d2.sqrt();
        if d > worst {
            worst = d;
            worst_i = idx;
        }
    }
    (worst, worst_i)
}

/// Recursive Schneider-style high-tension cubic fitter on a smooth corner-free span.
/// Averages unit tangent at interior split points so every internal join is **G1 continuous**.
fn fit_smooth_span_recursive(
    pts: &[Pt],
    t0: Pt,
    t3_back: Pt,
    fit_tol: f64,
    line_tol: f64,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<PrimitiveSeg>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let p0 = pts[0];
    let p3 = pts[n - 1];
    if n <= 3 || p0.dist(p3) < 0.8 {
        out.push(PrimitiveSeg::Line { p0, p1: p3 });
        return;
    }

    // 1. Exact straight-line MDL check (keeps straight segments razor-crisp!)
    let line_cand = PrimitiveSeg::Line { p0, p1: p3 };
    let (line_err, _) = worst_err_and_idx(pts, line_cand, 2);
    if line_err <= line_tol {
        out.push(line_cand);
        return;
    }

    // 2. Single sweeping tangent-anchored cubic Bézier
    let cubic = fit_cubic_lsq_tangents(pts, t0, t3_back);
    let sample_m = (n * 2).clamp(16, 36);
    let (err, split_raw) = worst_err_and_idx(pts, cubic, sample_m);

    // Reject wild overshoot loops even if sampled points appear close
    let span_len: f64 = pts.windows(2).map(|w| w[0].dist(w[1])).sum();
    let chord_len = p0.dist(p3);
    let handles_ok = match cubic {
        PrimitiveSeg::Cubic { c1, c2, .. } => {
            // V34.2: Tight anti-balloon handle cap — still permits full 90-120 deg circular arcs
            // (~0.39*chord_len to 0.55*span_len) while killing bulbous micro-lobe overshoots!
            let max_ext = (chord_len * 0.62 + 0.4).min(span_len * 0.65 + 0.4);
            c1.dist(p0) <= max_ext && c2.dist(p3) <= max_ext
        }
        PrimitiveSeg::Line { .. } => true,
    };

    if (err <= fit_tol && handles_ok) || depth >= max_depth || n < 6 {
        if handles_ok {
            out.push(cubic);
        } else {
            // Safe chord fallback
            let mid_t = unit_vec(p3.sub(p0));
            let h = (p0.dist(p3) / 3.0).max(0.2);
            out.push(PrimitiveSeg::Cubic {
                p0,
                c1: p0.add(mid_t.scale(h)),
                c2: p3.sub(mid_t.scale(h)),
                p3,
            });
        }
        return;
    }

    // 3. Split cleanly at worst error point, clamping away from ends
    let split = split_raw.clamp(2, n - 3);
    // Estimate shared G1 unit tangent across split using a symmetric local window
    let l_idx = split.saturating_sub(2);
    let r_idx = (split + 2).min(n - 1);
    let t_split = unit_vec(pts[r_idx].sub(pts[l_idx]));

    fit_smooth_span_recursive(
        &pts[..=split],
        t0,
        t_split.scale(-1.0),
        fit_tol,
        line_tol,
        depth + 1,
        max_depth,
        out,
    );
    fit_smooth_span_recursive(
        &pts[split..],
        t_split,
        t3_back,
        fit_tol,
        line_tol,
        depth + 1,
        max_depth,
        out,
    );
}

/// Enforce exact G1 tangent continuity at gentle non-corner internal joins between consecutive
/// cubics (eliminates 20°–75° micro-kinks and curvature sign-flip jitter!).
fn align_internal_smooth_joins(segs: &mut [PrimitiveSeg], max_deg: f64) -> usize {
    if segs.len() < 2 {
        return 0;
    }
    let mut aligned = 0usize;
    for i in 0..(segs.len() - 1) {
        let t_out = seg_end_tan(segs[i]);
        let t_in = seg_start_tan(segs[i + 1]);
        let ang = turning_angle_deg(t_out, t_in);
        if ang < 1.5 || ang >= max_deg {
            continue;
        }
        let l1 = seg_len_approx(segs[i]);
        let l2 = seg_len_approx(segs[i + 1]);
        let w1 = l1 / (l1 + l2).max(1e-6);
        let shared = unit_vec(Pt {
            x: t_out.x * w1 + t_in.x * (1.0 - w1),
            y: t_out.y * w1 + t_in.y * (1.0 - w1),
        });
        let mut touched = false;
        if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = segs[i] {
            let h = c2.dist(p3).clamp(0.15, p0.dist(p3) * 0.60 + 0.15);
            segs[i] = PrimitiveSeg::Cubic {
                p0,
                c1,
                c2: p3.sub(shared.scale(h)),
                p3,
            };
            touched = true;
        }
        if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = segs[i + 1] {
            let h = c1.dist(p0).clamp(0.15, p0.dist(p3) * 0.60 + 0.15);
            segs[i + 1] = PrimitiveSeg::Cubic {
                p0,
                c1: p0.add(shared.scale(h)),
                c2,
                p3,
            };
            touched = true;
        }
        if touched {
            aligned += 1;
        }
    }
    aligned
}

/// Signed polygon area via shoelace formula.
fn poly_signed_area(pts: &[Pt]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0f64;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    0.5 * s
}

#[inline]
fn segs_properly_intersect(a: Pt, b: Pt, c: Pt, d: Pt) -> bool {
    let orient = |p: Pt, q: Pt, r: Pt| -> f64 {
        (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < -1e-6) && (o3 * o4 < -1e-6)
}

fn sample_segs_polyline(segs: &[PrimitiveSeg], samples_per_seg: usize) -> Vec<Pt> {
    let mut out = Vec::with_capacity(segs.len() * samples_per_seg + 1);
    for (si, &s) in segs.iter().enumerate() {
        let k0 = if si == 0 { 0 } else { 1 };
        let kmax = if matches!(s, PrimitiveSeg::Line { .. }) { 1 } else { samples_per_seg };
        for k in k0..=kmax {
            out.push(eval_seg(s, (k as f64) / (kmax as f64)));
        }
    }
    out
}

fn has_non_adjacent_self_ix(pts: &[Pt], is_closed: bool) -> bool {
    let m = pts.len().saturating_sub(1);
    if m < 4 || m > 220 {
        return false;
    }
    for i in 0..m {
        for j in (i + 2)..m {
            if is_closed && i == 0 && j + 1 == m {
                continue;
            }
            if segs_properly_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]) {
                return true;
            }
        }
    }
    false
}

/// Refit a single unlocked chain using multi-scale corner locking + Taubin fairing +
/// high-tension recursive cubic MDL fitting with V34.1 area/winding/self-ix/thin-stroke guards.
fn refit_chain_high_tension(
    fc: &mut FittedChain,
    is_closed: bool,
    risk: ChainRisk,
    params: &V30Params,
    stats: &mut V30Stats,
) {
    if fc.segs.is_empty() || risk.is_radial_protected || risk.is_thin_hc_lock {
        return;
    }
    let old_n = fc.segs.len();
    let orig_samples = sample_segs_polyline(&fc.segs, 6);
    let all_lines_in = fc.segs.iter().all(|s| matches!(s, PrimitiveSeg::Line { .. }));
    let total_len: f64 = fc.segs.iter().map(|&s| seg_len_approx(s)).sum();
    if total_len < params.min_seg_px * 0.9 && old_n <= 1 {
        return;
    }

    // 1. Uniform arc-length resampling (exact start/end vertices preserved!)
    let mut pts = resample_chain_uniform(fc, params.resample_step_px, is_closed);
    if pts.len() < 4 {
        return;
    }

    // 2. Multi-scale corner lock (ignores 1–2px staircase bumps, preserves true corners!)
    let local_corner_deg = if risk.is_small_or_hc {
        params.corner_deg.min(36.0)
    } else {
        params.corner_deg
    };
    let corner_mask = detect_multiscale_corners(&pts, is_closed, params.corner_window_px, local_corner_deg);
    let corner_indices: Vec<usize> = (0..pts.len()).filter(|&i| corner_mask[i]).collect();

    // 3. Adaptive photometric fairing strength & fit tolerance
    let (fit_tol, line_tol, taubin_iters, taubin_disp) = if risk.is_organic_compact_pore {
        (
            0.56f64.min(params.fit_tol_px),
            (params.line_tol_px * 0.72).min(0.30),
            params.taubin_iters.min(3),
            params.taubin_max_disp_px.min(0.40),
        )
    } else if risk.is_small_or_hc {
        (
            params.fit_tol_small_hc_px,
            (params.line_tol_px * 0.65).min(0.28),
            params.taubin_iters.min(1),
            params.taubin_max_disp_px.min(0.22),
        )
    } else {
        (
            params.fit_tol_px,
            params.line_tol_px,
            params.taubin_iters,
            params.taubin_max_disp_px,
        )
    };

    taubin_fair_polyline(
        &mut pts,
        &corner_mask,
        is_closed,
        taubin_iters,
        params.taubin_lambda,
        params.taubin_mu,
        taubin_disp,
    );

    // 4. Split polyline at locked corners and run recursive high-tension cubic refit on each span
    let mut new_segs: Vec<PrimitiveSeg> = Vec::with_capacity(old_n);
    if is_closed && corner_indices.len() < 2 {
        // Smooth closed organic loop (no sharp corners): split at two opposite vertices
        let m = pts.len() - 1;
        let half = m / 2;
        if half >= 3 {
            let s1 = pts[..=half].to_vec();
            let s2 = pts[half..].to_vec();
            // Shared periodic tangents at 0 and half
            let t0 = unit_vec(pts[2].sub(pts[m - 2]));
            let th = unit_vec(pts[(half + 2) % m].sub(pts[half - 2]));
            fit_smooth_span_recursive(&s1, t0, th.scale(-1.0), fit_tol, line_tol, 0, params.max_refit_depth, &mut new_segs);
            fit_smooth_span_recursive(&s2, th, t0.scale(-1.0), fit_tol, line_tol, 0, params.max_refit_depth, &mut new_segs);
        } else {
            return;
        }
    } else {
        // Build ordered corner spans
        let mut breaks = Vec::new();
        if !is_closed {
            breaks.push(0usize);
            for &ci in &corner_indices {
                if ci > 0 && ci < pts.len() - 1 {
                    breaks.push(ci);
                }
            }
            breaks.push(pts.len() - 1);
        } else {
            // Closed loop with >= 2 corners: rotate cleanly from first corner
            let first = corner_indices[0];
            let m = pts.len() - 1;
            let mut rotated = Vec::with_capacity(m + 1);
            for k in 0..m {
                rotated.push(pts[(first + k) % m]);
            }
            rotated.push(pts[first]);
            let mut rot_breaks = Vec::new();
            for &ci in &corner_indices {
                if ci < m {
                    let ri = (ci + m - first) % m;
                    rot_breaks.push(ri);
                }
            }
            rot_breaks.sort_unstable();
            rot_breaks.dedup();
            rot_breaks.push(m);
            pts = rotated;
            breaks = rot_breaks;
        }

        for w in breaks.windows(2) {
            let a = w[0];
            let b = w[1];
            if b <= a {
                continue;
            }
            let slice = &pts[a..=b];
            let (t0, t3_back) = estimate_span_end_tangents(slice, if risk.is_small_or_hc { 2.5 } else { 4.2 });
            fit_smooth_span_recursive(
                slice,
                t0,
                t3_back,
                fit_tol,
                line_tol,
                0,
                params.max_refit_depth,
                &mut new_segs,
            );
        }
    }

    // Reject degenerate / zero-area outputs (prevents `empty_filled_count > 0` in topology_audit!)
    let valid_segs: Vec<PrimitiveSeg> = new_segs
        .into_iter()
        .filter(|s| match *s {
            PrimitiveSeg::Line { p0, p1 } => p0.dist(p1) > 1e-3,
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                p0.dist(p3) > 1e-3 || p0.dist(c1) > 1e-2 || p0.dist(c2) > 1e-2
            }
        })
        .collect();
    if valid_segs.is_empty() {
        return;
    }
    if is_closed && (valid_segs.len() < 2 || (valid_segs.len() == 2 && valid_segs.iter().all(|s| matches!(s, PrimitiveSeg::Line { .. })))) {
        return;
    }
    let mut new_segs = valid_segs;

    // 5. Internal G1 tangent alignment on non-corner joins (SKIP on small/high-contrast edges!)
    let aligned_here = if risk.is_small_or_hc {
        0
    } else {
        align_internal_smooth_joins(&mut new_segs, params.g1_join_deg)
    };

    // 5b. Geometric safety gates for circle fills and handle overshoot.
    let new_samples = sample_segs_polyline(&new_segs, 6);
    if is_closed {
        let orig_area = poly_signed_area(&orig_samples);
        let new_area = poly_signed_area(&new_samples);
        if orig_area.abs() > 2.0 {
            if orig_area * new_area <= 0.0 {
                return; // winding flip rejected!
            }
            if (new_area - orig_area).abs() / orig_area.abs() > 0.03 {
                return; // >3% area drift rejected (protects closed circles/fills!)
            }
        }
    }
    // Check max chord deviation against ORIGINAL unfaired samples (guards against handle ballooning!)
    let max_dev_cap = if risk.is_organic_compact_pore {
        0.60
    } else if risk.is_small_or_hc {
        0.35
    } else {
        params.fit_tol_px * 1.25 + 0.15
    };
    let mut worst_dev = 0.0f64;
    for &p in &orig_samples {
        let mut best_d2 = f64::INFINITY;
        for w in new_samples.windows(2) {
            let a = w[0];
            let b = w[1];
            let ab = b.sub(a);
            let ab2 = ab.dot(ab);
            let t = if ab2 > 1e-12 { (p.sub(a).dot(ab) / ab2).clamp(0.0, 1.0) } else { 0.0 };
            let dv = p.sub(a.add(ab.scale(t)));
            let d2 = dv.dot(dv);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d = best_d2.sqrt();
        if d > worst_dev {
            worst_dev = d;
        }
    }
    if worst_dev > max_dev_cap {
        return;
    }
    // Reject any newly introduced chord self-intersection!
    if has_non_adjacent_self_ix(&new_samples, is_closed) && !has_non_adjacent_self_ix(&orig_samples, is_closed) {
        return;
    }

    // 6. Accept only when we meaningfully simplify or promote jagged polylines without blowing up energy
    let new_n = new_segs.len();
    let orig_e: f64 = fc.segs.iter().map(|&s| seg_curv_var_energy(s, 8)).sum();
    let new_e: f64 = new_segs.iter().map(|&s| seg_curv_var_energy(s, 8)).sum();
    let has_cubic_out = new_segs.iter().any(|s| matches!(s, PrimitiveSeg::Cubic { .. }));
    let energy_ok = all_lines_in
        || orig_e < 1e-3
        || new_e <= orig_e * (2.6 + params.curvature_weight * 5.0) + 0.35;

    let accept = energy_ok
        && (new_n < old_n
            || (new_n == old_n && ((all_lines_in && has_cubic_out && params.promote_polyline_to_cubic) || new_e < orig_e * 0.92 || aligned_here > 0)));

    if accept {
        if new_n < old_n {
            stats.pairs_merged += old_n - new_n;
        }
        if all_lines_in && has_cubic_out {
            stats.lines_promoted_to_cubic += 1;
        }
        stats.g1_joins_aligned += aligned_here;
        stats.chains_refit_ht += 1;
        fc.segs = new_segs;
    }
}

/// Smoothly update an endpoint handle when its shared junction vertex moves.
fn relax_endpoint_handle(fc: &mut FittedChain, is_start: bool, new_tang: Pt, scale_blend: f64) {
    if fc.segs.is_empty() {
        return;
    }
    if is_start {
        if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = fc.segs[0] {
            let h = c1.dist(p0).min(p0.dist(p3) * 0.55);
            if h > 0.25 {
                let target = p0.add(new_tang.scale(h));
                fc.segs[0] = PrimitiveSeg::Cubic {
                    p0,
                    c1: Pt {
                        x: c1.x + (target.x - c1.x) * scale_blend,
                        y: c1.y + (target.y - c1.y) * scale_blend,
                    },
                    c2,
                    p3,
                };
            }
        }
    } else {
        let last = fc.segs.len() - 1;
        if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = fc.segs[last] {
            let h = c2.dist(p3).min(p0.dist(p3) * 0.55);
            if h > 0.25 {
                let target = p3.add(new_tang.scale(-h));
                fc.segs[last] = PrimitiveSeg::Cubic {
                    p0,
                    c1,
                    c2: Pt {
                        x: c2.x + (target.x - c2.x) * scale_blend,
                        y: c2.y + (target.y - c2.y) * scale_blend,
                    },
                    p3,
                };
            }
        }
    }
}

/// Pass 1: Photometric/contrast-guarded cross-T-junction silhouette fairing.
/// Strictly locks radial-sphere junctions and caps drift at `<= max_t_move_small_hc_px`
/// (`<= 0.34 px` in `artisan2`) on small, thin, or high-contrast regions.
fn fair_cross_t_junctions(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    locked_chains: &[bool],
    risks: &[ChainRisk],
    params: &V30Params,
    stats: &mut V30Stats,
) {
    let n_j = jgraph.pos.len();
    for _iter in 0..params.t_fair_iters {
        let mut moves: Vec<(usize, Pt, (usize, bool), (usize, bool), Pt, bool)> = Vec::new();
        for jid in 0..n_j {
            if jgraph.pinned[jid] || jgraph.incident[jid].len() != 3 {
                continue;
            }
            let inc = &jgraph.incident[jid];
            let skip = inc.iter().any(|&(cid, _)| {
                locked_chains.get(cid).copied().unwrap_or(false)
                    || risks[cid].is_radial_protected
                    || risks[cid].is_thin_hc_lock
                    || graph.chains[cid].closed
                    || fitted[cid].circle_fit.is_some()
                    || fitted[cid].ellipse_fit.is_some()
                    || fitted[cid].rect_fit.is_some()
                    || fitted[cid].segs.is_empty()
            });
            if skip {
                continue;
            }
            let small_hc = inc.iter().any(|&(cid, _)| risks[cid].is_small_or_hc && !risks[cid].is_organic_compact_pore);
            let move_cap = if small_hc {
                params.max_t_move_small_hc_px
            } else {
                params.max_t_move_px
            };
            let strength = if small_hc {
                params.t_fair_strength * 0.55
            } else {
                params.t_fair_strength
            };

            let mut dirs = [Pt { x: 0.0, y: 0.0 }; 3];
            let mut anchors = [Pt { x: 0.0, y: 0.0 }; 3];
            let p_j = jgraph.pos[jid];
            for k in 0..3 {
                let (cid, is_start) = inc[k];
                let s = if is_start {
                    fitted[cid].segs[0]
                } else {
                    *fitted[cid].segs.last().unwrap()
                };
                let q = if is_start { eval_seg(s, 0.35) } else { eval_seg(s, 0.65) };
                let end_q = if is_start { seg_p3(s) } else { seg_p0(s) };
                let v = if q.dist(p_j) > 0.6 { q.sub(p_j) } else { end_q.sub(p_j) };
                dirs[k] = unit_vec(v);
                anchors[k] = if q.dist(p_j) > 0.8 { q } else { end_q };
            }

            let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
            let mut best_pair = (0usize, 1usize);
            let mut best_dot = 1.0f64;
            for &(a, b) in &pairs {
                let d = dirs[a].dot(dirs[b]);
                if d < best_dot {
                    best_dot = d;
                    best_pair = (a, b);
                }
            }
            let bend_deg = (-best_dot).clamp(-1.0, 1.0).acos().to_degrees();
            // Protect sharp corners even more tightly on high-contrast/small shapes
            let local_corner_deg = if small_hc { params.corner_deg.min(34.0) } else { params.corner_deg };
            if bend_deg >= local_corner_deg {
                continue;
            }
            let (ia, ib) = best_pair;
            let pa = anchors[ia];
            let pb = anchors[ib];
            let la = pa.dist(p_j);
            let lb = pb.dist(p_j);
            if la < 0.75 || lb < 0.75 {
                continue;
            }
            let t = la / (la + lb);
            let target = Pt {
                x: pa.x + (pb.x - pa.x) * t,
                y: pa.y + (pb.y - pa.y) * t,
            };
            let mut cand = p_j.add(target.sub(p_j).scale(strength));
            let off_orig = cand.sub(jgraph.orig[jid]);
            let d_orig = off_orig.norm();
            let mut was_capped = false;
            if d_orig > move_cap {
                cand = jgraph.orig[jid].add(off_orig.scale(move_cap / d_orig));
                was_capped = small_hc;
            }
            if cand.dist(p_j) < 0.02 {
                continue;
            }
            let tang_ab = pb.sub(pa);
            if tang_ab.norm() < 1e-6 {
                continue;
            }
            moves.push((jid, cand, inc[ia], inc[ib], unit_vec(tang_ab), was_capped));
        }
        if moves.is_empty() {
            break;
        }
        for (jid, cand, arm_a, arm_b, tang_ab, was_capped) in moves {
            jgraph.pos[jid] = cand;
            relax_endpoint_handle(&mut fitted[arm_a.0], arm_a.1, if arm_a.1 { tang_ab.scale(-1.0) } else { tang_ab }, 0.65);
            relax_endpoint_handle(&mut fitted[arm_b.0], arm_b.1, if arm_b.1 { tang_ab } else { tang_ab.scale(-1.0) }, 0.65);
            stats.t_junctions_faired += 1;
            if was_capped {
                stats.t_junctions_capped_hc += 1;
            }
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// Top-level V30.2 High-Tension Master Curve Reconstruction entry point.
pub fn run_master_curve_v30(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    pkt: &InputPacket,
    mode: V30Mode,
) -> V30Stats {
    let mut stats = V30Stats::default();
    let Some(params) = V30Params::for_mode(mode) else {
        return stats;
    };

    let risks = classify_chain_risk(graph, chain_sides, seg_res, pkt.scale as f64, &params);
    stats.radial_chains_protected = risks.iter().filter(|r| r.is_radial_protected).count();
    stats.segs_before = fitted.iter().map(|fc| fc.segs.len()).sum();
    stats.curvature_energy_before = fitted
        .iter()
        .flat_map(|fc| fc.segs.iter())
        .map(|&s| seg_curv_var_energy(s, 8))
        .sum();

    // Pass 1: Contrast-guarded cross-T-junction silhouette fairing (watertight!)
    fair_cross_t_junctions(graph, fitted, jgraph, locked_chains, &risks, &params, &mut stats);

    // Pass 2: Watertight Taubin fairing + High-Tension Recursive Cubic MDL Refit
    for (cid, fc) in fitted.iter_mut().enumerate() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
            || fc.segs.is_empty()
        {
            continue;
        }
        refit_chain_high_tension(fc, graph.chains[cid].closed, risks[cid], &params, &mut stats);
    }

    // Pass 3: Bit-exact shared vertex sync -> ZERO cracks (`ShMis=0`, `real_crack=0`)!
    jgraph.sync_to_chains(fitted);

    stats.segs_after = fitted.iter().map(|fc| fc.segs.len()).sum();
    stats.curvature_energy_after = fitted
        .iter()
        .flat_map(|fc| fc.segs.iter())
        .map(|&s| seg_curv_var_energy(s, 8))
        .sum();
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_risk(small_hc: bool, radial: bool) -> ChainRisk {
        ChainRisk {
            is_radial_protected: radial,
            is_small_or_hc: small_hc,
            is_thin_hc_lock: false,
            is_organic_compact_pore: false,
        }
    }

    #[test]
    fn test_v302_collapses_noisy_stairstep_to_sweeping_cubic_and_keeps_corner() {
        let params = V30Params::for_mode(V30Mode::Artisan2).unwrap();
        // Smooth circular arc with slight ±0.25px staircase jitter across 10 short lines
        let r = 35.0f64;
        let n = 10usize;
        let mut pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let a = (i as f64) * 0.11;
            let jitter = if i == 0 || i == n { 0.0 } else if i % 2 == 0 { 0.25 } else { -0.25 };
            pts.push(Pt { x: (r + jitter) * a.cos(), y: (r + jitter) * a.sin() });
        }
        let segs: Vec<PrimitiveSeg> = pts.windows(2).map(|w| PrimitiveSeg::Line { p0: w[0], p1: w[1] }).collect();
        let mut fc = FittedChain {
            segs,
            softness: 0.5,
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
        };
        let p_start = pts[0];
        let p_end = pts[n];
        let mut st = V30Stats::default();
        refit_chain_high_tension(&mut fc, false, mk_risk(false, false), &params, &mut st);
        assert!(fc.segs.len() <= 2, "10 jittery arc segments should collapse to 1-2 sweeping cubics, got {}", fc.segs.len());
        assert!(seg_p0(fc.segs[0]).dist(p_start) < 1e-6, "start vertex must remain watertight");
        assert!(seg_p3(*fc.segs.last().unwrap()).dist(p_end) < 1e-6, "end vertex must remain watertight");

        // Sharp 90° L-corner MUST stay locked (at least 2 segments meeting cleanly at corner)
        let corner_segs = vec![
            PrimitiveSeg::Line { p0: Pt { x: 0.0, y: 0.0 }, p1: Pt { x: 10.0, y: 0.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 0.0 }, p1: Pt { x: 10.0, y: 10.0 } },
        ];
        let mut fc_c = FittedChain {
            segs: corner_segs,
            softness: 0.5,
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
        };
        refit_chain_high_tension(&mut fc_c, false, mk_risk(false, false), &params, &mut st);
        assert!(fc_c.segs.len() >= 2, "90° corner must NOT be collapsed into 1 curve!");
    }

    #[test]
    fn test_v302_radial_protection_and_small_hc_caps() {
        let params = V30Params::for_mode(V30Mode::Artisan2).unwrap();
        assert!(params.max_t_move_small_hc_px <= 0.35, "small high-contrast cap must be <= 0.35px");
        assert!(params.fit_tol_small_hc_px < params.fit_tol_px);

        // Radial-protected chain MUST be left untouched!
        let orig_segs = vec![
            PrimitiveSeg::Line { p0: Pt { x: 0.0, y: 0.0 }, p1: Pt { x: 3.0, y: 0.2 } },
            PrimitiveSeg::Line { p0: Pt { x: 3.0, y: 0.2 }, p1: Pt { x: 6.0, y: 0.0 } },
        ];
        let mut fc = FittedChain {
            segs: orig_segs.clone(),
            softness: 0.5,
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
        };
        let mut st = V30Stats::default();
        refit_chain_high_tension(&mut fc, false, mk_risk(false, true), &params, &mut st);
        assert_eq!(fc.segs.len(), orig_segs.len());
        assert_eq!(st.chains_refit_ht, 0);
    }

    #[test]
    fn test_v302_g1_join_alignment_smooths_micro_kink() {
        let mut segs = vec![
            PrimitiveSeg::Cubic {
                p0: Pt { x: 0.0, y: 0.0 },
                c1: Pt { x: 3.0, y: 0.0 },
                c2: Pt { x: 7.0, y: 0.0 },
                p3: Pt { x: 10.0, y: 0.0 },
            },
            PrimitiveSeg::Cubic {
                p0: Pt { x: 10.0, y: 0.0 },
                c1: Pt { x: 12.5, y: 1.5 }, // ~31 deg kink
                c2: Pt { x: 17.0, y: 1.0 },
                p3: Pt { x: 20.0, y: 0.0 },
            },
        ];
        let aligned = align_internal_smooth_joins(&mut segs, 45.0);
        assert_eq!(aligned, 1);
        let ang = turning_angle_deg(seg_end_tan(segs[0]), seg_start_tan(segs[1]));
        assert!(ang < 1.0, "G1 join should reduce micro-kink to <1°, got {}°", ang);
    }

    #[test]
    fn test_v37b_organic_pore_classification_vs_neutral_ink() {
        let params = V30Params::for_mode(V30Mode::Artisan2).unwrap();
        let mk_reg = |id: usize, area_2x: usize, bw_2x: usize, bh_2x: usize, r: u8, g: u8, b: u8| {
            crate::segment::RegionInfo {
                id,
                area: area_2x,
                paint: Paint::Solid(crate::color::Rgb { r, g, b }),
                mean_rgb: crate::color::Rgb { r, g, b },
                is_thin: false,
                touches_border: false,
                bbox: [0, 0, bw_2x, bh_2x],
            }
        };
        let mk_graph = |n_chains: usize| BoundaryGraph {
            chains: (0..n_chains)
                .map(|id| crate::topology::SharedChain {
                    id,
                    pts: Vec::new(),
                    closed: true,
                })
                .collect(),
            faces: Vec::new(),
        };
        // Chain 0: warm brown trabecular bone pore (~50 px^2 in 1x) inside peach bone
        let seg_pore = SegmentationResult {
            w2: 100,
            h2: 100,
            labels: Vec::new(),
            regions: vec![
                mk_reg(0, 4000, 100, 100, 247, 217, 189),
                mk_reg(1, 200, 16, 16, 160, 93, 57),
            ],
            bg_color: crate::color::Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        let r_pore = classify_chain_risk(&mk_graph(1), &[(Some(0), Some(1))], &seg_pore, 2.0, &params);
        assert!(r_pore[0].is_organic_compact_pore, "Compact chromatic bone pore should get smooth fairing!");
        assert!(!r_pore[0].is_thin_hc_lock, "Compact chromatic bone pore must not be pixel-staircase locked!");

        // Chain 0: neutral black glyph (~50 px^2 in 1x) on white canvas -> MUST STAY LOCKED!
        let seg_ink = SegmentationResult {
            w2: 100,
            h2: 100,
            labels: Vec::new(),
            regions: vec![
                mk_reg(0, 4000, 100, 100, 255, 255, 255),
                mk_reg(1, 200, 16, 16, 30, 30, 30),
            ],
            bg_color: crate::color::Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        let r_ink = classify_chain_risk(&mk_graph(1), &[(Some(0), Some(1))], &seg_ink, 2.0, &params);
        assert!(!r_ink[0].is_organic_compact_pore, "Neutral black text ink must NOT unlock organic fairing!");
        assert!(r_ink[0].is_thin_hc_lock, "Neutral black text ink must stay hard-locked!");
    }
}
