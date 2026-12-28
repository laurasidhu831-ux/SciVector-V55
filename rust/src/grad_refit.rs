//! V17-D: Post-Optimization Joint 1× Native RGB Gradient Refit, Rotated Elliptical
//! Shading Upgrade, Missing-Gradient Recovery & Exact-1× Solid Color Check.
//!
//! Architectural principles (zero per-image/coord/color hacks, zero raster/blur):
//!   1. Runs strictly AFTER `optimize::optimize_curve_graph_with_flags`, so geometry is
//!      already final and locked (paint edits can NEVER mask or induce contour drift!).
//!   2. Evaluates directly against the 1× native RGB domain (`scale × scale` box average
//!      of `pkt.orig_rgb`) on pure interior pixels (every subpixel inside `(ix, iy)` belongs
//!      to the exact target region -> zero foreground occlusion, zero background bleed!).
//!   3. Jointly refines `(cx, cy, fx, fy, r, sy, angle_deg)` for RadialGradients (freeing
//!      `(cx, cy)` and upgrading isotropic circles to rotated elliptical shading when
//!      both spatial & iso-luminance covariance justify it!), and `(theta, smin, smax)` for
//!      LinearGradients, with closed-form ridge-regularized LSQ stop colors + 1D knot-offset
//!      refinement + SVG 1.1 focal clamping (`||f - c|| <= 0.85 * r`).
//!   4. Competes Linear <-> Radial cross-type upgrades and enforces strict atomic paint
//!      rollback using exact quantized `Rgb` (`u8`) stop colors!

use std::cmp::Ordering;

use crate::color::Rgb;
use crate::fit::FittedChain;
use crate::io_bin::InputPacket;
use crate::segment::{eval_stops, GradientStop, Paint, SegmentationResult};
use crate::topology::BoundaryGraph;

#[derive(Clone, Copy, Debug)]
pub struct GradRefitFlags {
    /// Post-optimization 1× native refit of existing Linear/Radial gradients (including cross-type & rotated ellipse).
    pub grad_refit: bool,
    /// Recover missing gradients on non-thin Solid faces with smooth high interior variance.
    pub missing_grad_recover: bool,
    /// Correct clearly biased flat Solid colors toward exact 1× interior trimmed mean.
    pub solid_refit: bool,
    /// V42A2: Enforce `has_poisoned_stop_dip` guard so stop refitting never introduces dark/spike dips.
    pub anti_dip_guard: bool,
    /// V49: Clamp radial gradient focal distance strictly to `<= 0.78 * r`.
    pub focal_clamp: bool,
}

impl Default for GradRefitFlags {
    fn default() -> Self {
        Self {
            grad_refit: false,
            missing_grad_recover: false,
            solid_refit: false,
            anti_dip_guard: false,
            focal_clamp: false,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct GradRefitStats {
    pub linear_refit_accepted: usize,
    pub radial_refit_accepted: usize,
    pub lin_to_rad_upgraded: usize,
    pub rad_to_lin_upgraded: usize,
    pub ell_rot_upgraded: usize,
    pub solid_to_grad_recovered: usize,
    pub solid_color_refit: usize,
    pub grads_rejected_rollback: usize,
    pub dips_blocked: usize,
    pub dips_repaired: usize,
}

/// Exact 1× native RGB (`f32` in `[0, 255]`): uses V16's clamped-hinge inverse `INTER_CUBIC`
/// deconvolution when `scale == 2` (~0.006 MAE vs true 1× source!), falling back to `scale × scale`
/// box average otherwise.
fn build_orig_1x(pkt: &InputPacket) -> Vec<[f32; 3]> {
    let s = pkt.scale.max(1);
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    if s == 2 {
        let rec = crate::candidate::deconvolve_inter_cubic_2x(w1, h1, &pkt.orig_rgb);
        return rec
            .chunks_exact(3)
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect();
    }
    let w2 = w1 * s;
    let mut out = vec![[0.0f32; 3]; w1 * h1];
    let inv = 1.0f32 / ((s * s) as f32);
    for y in 0..h1 {
        let y2 = y * s;
        for x in 0..w1 {
            let x2 = x * s;
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            for dy in 0..s {
                let row = (y2 + dy) * w2;
                for dx in 0..s {
                    let c = (row + x2 + dx) * 3;
                    if c + 2 < pkt.orig_rgb.len() {
                        sr += pkt.orig_rgb[c] as f32;
                        sg += pkt.orig_rgb[c + 1] as f32;
                        sb += pkt.orig_rgb[c + 2] as f32;
                    }
                }
            }
            out[y * w1 + x] = [sr * inv, sg * inv, sb * inv];
        }
    }
    out
}

/// Collect pure 1× interior pixels (all `scale × scale` subpixels belong to `region_id`).
fn collect_pure_1x_pixels(
    seg: &SegmentationResult,
    orig_1x: &[[f32; 3]],
    w1: usize,
    h1: usize,
    scale: usize,
) -> Vec<Vec<(f32, f32, [f32; 3])>> {
    let n_reg = seg.regions.len();
    let mut out: Vec<Vec<(f32, f32, [f32; 3])>> = vec![Vec::new(); n_reg];
    let w2 = seg.w2;
    let s = scale.max(1);
    for y in 0..h1 {
        let y2 = y * s;
        for x in 0..w1 {
            let x2 = x * s;
            let rid0 = seg.labels[y2 * w2 + x2];
            if rid0 < 0 || (rid0 as usize) >= n_reg {
                continue;
            }
            let mut all_same = true;
            'chk: for dy in 0..s {
                let row = (y2 + dy) * w2;
                for dx in 0..s {
                    if seg.labels[row + x2 + dx] != rid0 {
                        all_same = false;
                        break 'chk;
                    }
                }
            }
            if all_same {
                let rgb = orig_1x[y * w1 + x];
                out[rid0 as usize].push((x as f32 + 0.5, y as f32 + 0.5, rgb));
            }
        }
    }
    out
}

#[inline]
fn eval_linear_t(x: f32, y: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len2 = (dx * dx + dy * dy).max(1e-6);
    (((x - x1) * dx + (y - y1) * dy) / len2).clamp(0.0, 1.0)
}

#[inline]
fn eval_radial_t(
    x: f32,
    y: f32,
    ccx: f32,
    ccy: f32,
    ffx_g: f32,
    ffy_g: f32,
    r_use: f32,
    sy_use: f32,
    ang_deg: f32,
) -> f32 {
    let inv_sy = 1.0 / sy_use.max(0.12);
    let dx_p = x - ccx;
    let dy_p = y - ccy;
    let (xg, yg) = if ang_deg.abs() > 0.1 {
        let rad = ang_deg.to_radians();
        let ca = rad.cos();
        let sa = rad.sin();
        let u = ca * dx_p + sa * dy_p;
        let v = -sa * dx_p + ca * dy_p;
        (ccx + u, ccy + v * inv_sy)
    } else {
        (x, ccy + dy_p * inv_sy)
    };
    let vx = ccx - ffx_g;
    let vy = ccy - ffy_g;
    let use_focal = vx.abs() > 1e-3 || vy.abs() > 1e-3;
    let rr = r_use.max(1e-3);
    if use_focal {
        let a_coef = (rr * rr - (vx * vx + vy * vy)).max(1e-4);
        let dx = xg - ffx_g;
        let dy = yg - ffy_g;
        let b_coef = dx * vx + dy * vy;
        let c_coef = dx * dx + dy * dy;
        let disc = (b_coef * b_coef + a_coef * c_coef).max(0.0).sqrt();
        ((-b_coef + disc) / a_coef).clamp(0.0, 1.0)
    } else {
        let d = ((xg - ccx).powi(2) + (yg - ccy).powi(2)).sqrt();
        (d / rr).clamp(0.0, 1.0)
    }
}

/// Transform user-space focal point `(fx_u, fy_u)` to SVG gradient space and clamp strictly
/// inside `0.85 * r` for 100% SVG 1.1 / Adobe Illustrator stability.
#[inline]
fn user_focal_to_clamped_grad(
    ccx: f32,
    ccy: f32,
    fx_u: f32,
    fy_u: f32,
    r_use: f32,
    sy_use: f32,
    ang_deg: f32,
    max_focal_ratio: f32,
) -> (f32, f32) {
    let inv_sy = 1.0 / sy_use.max(0.12);
    let dx = fx_u - ccx;
    let dy = fy_u - ccy;
    let (mut fx_g, mut fy_g) = if ang_deg.abs() > 0.1 {
        let rad = ang_deg.to_radians();
        let ca = rad.cos();
        let sa = rad.sin();
        (ccx + ca * dx + sa * dy, ccy + (-sa * dx + ca * dy) * inv_sy)
    } else {
        (fx_u, ccy + dy * inv_sy)
    };
    let vx = fx_g - ccx;
    let vy = fy_g - ccy;
    let vd = (vx * vx + vy * vy).sqrt();
    let max_fd = r_use.max(1.5) * max_focal_ratio;
    if vd > max_fd && vd > 1e-6 {
        let sc = max_fd / vd;
        fx_g = ccx + vx * sc;
        fy_g = ccy + vy * sc;
    }
    (fx_g, fy_g)
}

/// Canonicalize elliptical radial parameters so `sy <= 1.0` (rotating by 90° if `sy > 1.0`).
#[inline]
fn canonicalize_ellipse(r: f32, sy: f32, ang_deg: f32) -> (f32, f32, f32) {
    let mut nr = r.max(1.5);
    let mut nsy = sy.clamp(0.14, 7.0);
    let mut na = ang_deg;
    if nsy > 1.0 {
        nr *= nsy;
        nsy = (1.0 / nsy).clamp(0.14, 1.0);
        na += 90.0;
    }
    while na > 90.0 {
        na -= 180.0;
    }
    while na <= -90.0 {
        na += 180.0;
    }
    if nsy > 0.965 {
        nsy = 1.0;
        na = 0.0;
    }
    if na.abs() < 1.5 {
        na = 0.0;
    }
    (nr, nsy, na)
}

fn solve_nxn(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for r in (i + 1)..n {
            if a[r][i].abs() > max_v {
                max_v = a[r][i].abs();
                piv = r;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let d = a[i][i];
        for r in (i + 1)..n {
            let f = a[r][i] / d;
            for c in i..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Evaluate RMSE and MAE of a `Paint` directly on `samples` (in 1× native RGB).
fn eval_paint_err(paint: &Paint, samples: &[(f32, f32, [f32; 3])]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut sse = 0.0f64;
    let mut sae = 0.0f64;
    match paint {
        Paint::Solid(c) => {
            let cr = c.r as f32;
            let cg = c.g as f32;
            let cb = c.b as f32;
            for &(_, _, rgb) in samples {
                let dr = (rgb[0] - cr) as f64;
                let dg = (rgb[1] - cg) as f64;
                let db = (rgb[2] - cb) as f64;
                sse += (dr * dr + dg * dg + db * db) / 3.0;
                sae += (dr.abs() + dg.abs() + db.abs()) / 3.0;
            }
        }
        Paint::LinearGradient { x1, y1, x2, y2, stops } => {
            for &(x, y, rgb) in samples {
                let t = eval_linear_t(x, y, *x1, *y1, *x2, *y2);
                let p = eval_stops(stops, t);
                let dr = (rgb[0] - p[0]) as f64;
                let dg = (rgb[1] - p[1]) as f64;
                let db = (rgb[2] - p[2]) as f64;
                sse += (dr * dr + dg * dg + db * db) / 3.0;
                sae += (dr.abs() + dg.abs() + db.abs()) / 3.0;
            }
        }
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
            for &(x, y, rgb) in samples {
                let t = eval_radial_t(x, y, *cx, *cy, *fx, *fy, *r, *sy, *angle_deg);
                let p = eval_stops(stops, t);
                let dr = (rgb[0] - p[0]) as f64;
                let dg = (rgb[1] - p[1]) as f64;
                let db = (rgb[2] - p[2]) as f64;
                sse += (dr * dr + dg * dg + db * db) / 3.0;
                sae += (dr.abs() + dg.abs() + db.abs()) / 3.0;
            }
        }
    }
    let inv = 1.0 / (samples.len() as f64);
    ((sse * inv).sqrt() as f32, (sae * inv) as f32)
}

fn solve_stop_colors_lsq(
    samples: &[(f32, [f32; 3])],
    knots: &[f32],
    init_cols: &[[f32; 3]],
    c_min: [f32; 3],
    c_max: [f32; 3],
) -> Option<(Vec<[f32; 3]>, f64)> {
    let nk = knots.len();
    if nk < 2 || samples.len() < nk {
        return None;
    }
    let mut ata = vec![vec![0.0f64; nk]; nk];
    let mut atr = vec![0.0f64; nk];
    let mut atg = vec![0.0f64; nk];
    let mut atb = vec![0.0f64; nk];
    for &(t_raw, rgb) in samples {
        let t = t_raw.clamp(0.0, 1.0);
        let mut seg = nk - 2;
        for i in 0..(nk - 1) {
            if t <= knots[i + 1] {
                seg = i;
                break;
            }
        }
        let span = (knots[seg + 1] - knots[seg]).max(1e-6);
        let w1 = ((t - knots[seg]) / span).clamp(0.0, 1.0) as f64;
        let w0 = 1.0 - w1;
        ata[seg][seg] += w0 * w0;
        ata[seg][seg + 1] += w0 * w1;
        ata[seg + 1][seg] += w0 * w1;
        ata[seg + 1][seg + 1] += w1 * w1;
        atr[seg] += w0 * rgb[0] as f64;
        atr[seg + 1] += w1 * rgb[0] as f64;
        atg[seg] += w0 * rgb[1] as f64;
        atg[seg + 1] += w1 * rgb[1] as f64;
        atb[seg] += w0 * rgb[2] as f64;
        atb[seg + 1] += w1 * rgb[2] as f64;
    }
    // Strong anchor on under-sampled/unobserved boundary knots prevents ±60..120 RGB overshoot!
    let base_reg = (samples.len() as f64 * 0.012).max(1.0);
    let end_reg = (samples.len() as f64 * 0.08).max(6.0);
    let mut low_support = vec![false; nk];
    for k in 0..nk {
        let diag = ata[k][k];
        let is_low = diag < 4.0;
        low_support[k] = is_low;
        let reg = if is_low || ((k == 0 || k + 1 == nk) && diag < 8.0) {
            end_reg
        } else {
            base_reg
        };
        ata[k][k] += reg;
        atr[k] += reg * init_cols[k][0] as f64;
        atg[k] += reg * init_cols[k][1] as f64;
        atb[k] += reg * init_cols[k][2] as f64;
    }
    let sr = solve_nxn(ata.clone(), atr)?;
    let sg = solve_nxn(ata.clone(), atg)?;
    let sb = solve_nxn(ata, atb)?;
    let cols: Vec<[f32; 3]> = (0..nk)
        .map(|k| {
            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let raw = match ch { 0 => sr[k], 1 => sg[k], _ => sb[k] } as f32;
                let lo_g = (c_min[ch] - 6.0).max(0.0);
                let hi_g = (c_max[ch] + 6.0).min(255.0);
                let (lo, hi) = if low_support[k] || k == 0 || k + 1 == nk {
                    (
                        lo_g.max(init_cols[k][ch] - 12.0),
                        hi_g.min(init_cols[k][ch] + 12.0),
                    )
                } else {
                    (lo_g, hi_g)
                };
                out[ch] = raw.clamp(lo.min(hi), lo.max(hi));
            }
            out
        })
        .collect();
    let mut sse = 0.0f64;
    for &(t_raw, rgb) in samples {
        let t = t_raw.clamp(0.0, 1.0);
        let mut seg = nk - 2;
        for i in 0..(nk - 1) {
            if t <= knots[i + 1] {
                seg = i;
                break;
            }
        }
        let span = (knots[seg + 1] - knots[seg]).max(1e-6);
        let u = ((t - knots[seg]) / span).clamp(0.0, 1.0);
        let c0 = cols[seg];
        let c1 = cols[seg + 1];
        let dr = (rgb[0] - (c0[0] * (1.0 - u) + c1[0] * u)) as f64;
        let dg = (rgb[1] - (c0[1] * (1.0 - u) + c1[1] * u)) as f64;
        let db = (rgb[2] - (c0[2] * (1.0 - u) + c1[2] * u)) as f64;
        sse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    Some((cols, (sse / samples.len() as f64).sqrt()))
}

/// Robust 1D gradient stop fitting with closed-form LSQ stop colors and optional
/// 1D knot-offset optimization (places stops precisely on specular shoulders & shadow knees).
fn fit_1d_stops_1x(samples: &[(f32, [f32; 3])], max_stops: usize, refine_knots: bool) -> (Vec<GradientStop>, f32) {
    const NBINS: usize = 24;
    let mut t_lo = 1.0f32;
    let mut t_hi = 0.0f32;
    for &(t, _) in samples {
        let tc = t.clamp(0.0, 1.0);
        if tc < t_lo { t_lo = tc; }
        if tc > t_hi { t_hi = tc; }
    }
    let active_band = t_lo > 0.12 && (t_hi - t_lo) > 0.05;
    let bin_min = if active_band { t_lo } else { 0.0 };
    let bin_span = if active_band { (t_hi - t_lo).max(1e-4) } else { 1.0 };

    let mut bins: Vec<Vec<(f32, [f32; 3])>> = vec![Vec::new(); NBINS];
    for &(t, rgb) in samples {
        let tc = t.clamp(0.0, 1.0);
        let u = ((tc - bin_min) / bin_span).clamp(0.0, 0.9999);
        bins[(u * (NBINS as f32)) as usize].push((tc, rgb));
    }
    let mut pts: Vec<(f32, [f32; 3])> = Vec::with_capacity(NBINS);
    for bin in &bins {
        if bin.is_empty() {
            continue;
        }
        let mut ts: Vec<f32> = bin.iter().map(|v| v.0).collect();
        let mut rs: Vec<f32> = bin.iter().map(|v| v.1[0]).collect();
        let mut gs: Vec<f32> = bin.iter().map(|v| v.1[1]).collect();
        let mut bs: Vec<f32> = bin.iter().map(|v| v.1[2]).collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        gs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        bs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let mid = rs.len() / 2;
        pts.push((ts[mid], [rs[mid], gs[mid], bs[mid]]));
    }
    if pts.len() < 2 {
        let c = pts
            .first()
            .map(|p| Rgb::from_f32(p.1[0], p.1[1], p.1[2]))
            .unwrap_or(Rgb { r: 128, g: 128, b: 128 });
        let stops = vec![
            GradientStop { offset: 0.0, color: c },
            GradientStop { offset: 1.0, color: c },
        ];
        let mut sse = 0.0f64;
        for &(_, rgb) in samples {
            let dr = (rgb[0] - c.r as f32) as f64;
            let dg = (rgb[1] - c.g as f32) as f64;
            let db = (rgb[2] - c.b as f32) as f64;
            sse += (dr * dr + dg * dg + db * db) / 3.0;
        }
        return (stops, (sse / samples.len().max(1) as f64).sqrt() as f32);
    }

    let mut c_min = [255.0f32; 3];
    let mut c_max = [0.0f32; 3];
    for &(_, rgb) in &pts {
        for ch in 0..3 {
            if rgb[ch] < c_min[ch] { c_min[ch] = rgb[ch]; }
            if rgb[ch] > c_max[ch] { c_max[ch] = rgb[ch]; }
        }
    }

    let target_start = if active_band { t_lo } else { 0.0 };
    let target_end = if active_band && t_hi < 0.92 { t_hi } else { 1.0 };
    let mut ext_pts: Vec<(f32, [f32; 3])> = Vec::with_capacity(pts.len() + 2);
    let m = pts.len();
    if pts[0].0 > target_start + 0.005 {
        let j = 2.min(m - 1);
        let dt = (pts[j].0 - pts[0].0).max(0.04);
        let step = ((pts[0].0 - target_start) / dt).min(0.35);
        let c0 = [
            (pts[0].1[0] - step * (pts[j].1[0] - pts[0].1[0])).clamp((c_min[0] - 8.0).max(0.0), (c_max[0] + 8.0).min(255.0)),
            (pts[0].1[1] - step * (pts[j].1[1] - pts[0].1[1])).clamp((c_min[1] - 8.0).max(0.0), (c_max[1] + 8.0).min(255.0)),
            (pts[0].1[2] - step * (pts[j].1[2] - pts[0].1[2])).clamp((c_min[2] - 8.0).max(0.0), (c_max[2] + 8.0).min(255.0)),
        ];
        ext_pts.push((target_start, c0));
    }
    ext_pts.extend_from_slice(&pts);
    if pts[m - 1].0 < target_end - 0.005 {
        let j = m.saturating_sub(3);
        let dt = (pts[m - 1].0 - pts[j].0).max(0.04);
        let step = ((target_end - pts[m - 1].0) / dt).min(0.35);
        let c1 = [
            (pts[m - 1].1[0] + step * (pts[m - 1].1[0] - pts[j].1[0])).clamp((c_min[0] - 8.0).max(0.0), (c_max[0] + 8.0).min(255.0)),
            (pts[m - 1].1[1] + step * (pts[m - 1].1[1] - pts[j].1[1])).clamp((c_min[1] - 8.0).max(0.0), (c_max[1] + 8.0).min(255.0)),
            (pts[m - 1].1[2] + step * (pts[m - 1].1[2] - pts[j].1[2])).clamp((c_min[2] - 8.0).max(0.0), (c_max[2] + 8.0).min(255.0)),
        ];
        ext_pts.push((target_end, c1));
    }
    ext_pts.first_mut().unwrap().0 = target_start;
    ext_pts.last_mut().unwrap().0 = target_end;

    let mut keep = vec![0usize, ext_pts.len() - 1];
    while keep.len() < max_stops {
        keep.sort_unstable();
        let mut best_idx = None;
        let mut best_err = 2.1f32;
        for w in keep.windows(2) {
            let i0 = w[0];
            let i1 = w[1];
            let (t0, c0) = ext_pts[i0];
            let (t1, c1) = ext_pts[i1];
            let span = (t1 - t0).max(1e-6);
            for k in (i0 + 1)..i1 {
                let (tk, ck) = ext_pts[k];
                if tk - t0 < 0.055 || t1 - tk < 0.055 {
                    continue;
                }
                let u = (tk - t0) / span;
                let dr = ck[0] - (c0[0] * (1.0 - u) + c1[0] * u);
                let dg = ck[1] - (c0[1] * (1.0 - u) + c1[1] * u);
                let db = ck[2] - (c0[2] * (1.0 - u) + c1[2] * u);
                let err = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
                if err > best_err {
                    best_err = err;
                    best_idx = Some(k);
                }
            }
        }
        if let Some(k) = best_idx {
            keep.push(k);
        } else {
            break;
        }
    }
    keep.sort_unstable();

    let mut knots: Vec<f32> = keep.iter().map(|&k| ext_pts[k].0).collect();
    let mut cols: Vec<[f32; 3]> = keep.iter().map(|&k| ext_pts[k].1).collect();
    let mut cur_rmse = 999.0f64;

    if let Some((c0, r0)) = solve_stop_colors_lsq(samples, &knots, &cols, c_min, c_max) {
        cols = c0;
        cur_rmse = r0;
    }

    if refine_knots && knots.len() > 2 && samples.len() >= knots.len() * 8 {
        let init_cols = cols.clone();
        for &dt in &[0.06f32, 0.025f32] {
            for k in 1..(knots.len() - 1) {
                let lo = knots[k - 1] + 0.06;
                let hi = knots[k + 1] - 0.06;
                if lo >= hi {
                    continue;
                }
                let orig_k = knots[k];
                for cand in [(orig_k - dt).clamp(lo, hi), (orig_k + dt).clamp(lo, hi)] {
                    if (cand - orig_k).abs() < 1e-4 {
                        continue;
                    }
                    knots[k] = cand;
                    if let Some((tc, tr)) = solve_stop_colors_lsq(samples, &knots, &init_cols, c_min, c_max) {
                        if tr + 0.015 < cur_rmse {
                            cur_rmse = tr;
                            cols = tc;
                            break;
                        } else {
                            knots[k] = orig_k;
                        }
                    } else {
                        knots[k] = orig_k;
                    }
                }
            }
        }
    }

    let mut refined: Vec<GradientStop> = knots
        .iter()
        .zip(cols.iter())
        .map(|(&off, &c)| GradientStop {
            offset: off.clamp(0.0, 1.0),
            color: Rgb::from_f32(c[0], c[1], c[2]),
        })
        .collect();

    // Prune truly collinear interior stops (< 0.90 RGB deviation) for clean editable Illustrator gradients
    while refined.len() > 2 {
        let mut worst_i = None;
        let mut min_dev = 0.90f32;
        for i in 1..(refined.len() - 1) {
            let a = &refined[i - 1];
            let b = &refined[i];
            let c = &refined[i + 1];
            let u = ((b.offset - a.offset) / (c.offset - a.offset).max(1e-6)).clamp(0.0, 1.0);
            let dr = b.color.r as f32 - (a.color.r as f32 * (1.0 - u) + c.color.r as f32 * u);
            let dg = b.color.g as f32 - (a.color.g as f32 * (1.0 - u) + c.color.g as f32 * u);
            let db = b.color.b as f32 - (a.color.b as f32 * (1.0 - u) + c.color.b as f32 * u);
            let dev = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
            if dev < min_dev {
                min_dev = dev;
                worst_i = Some(i);
            }
        }
        if let Some(rm) = worst_i {
            refined.remove(rm);
        } else {
            break;
        }
    }
    let mut sse = 0.0f64;
    for &(t, rgb) in samples {
        let p = eval_stops(&refined, t.clamp(0.0, 1.0));
        let dr = (rgb[0] - p[0]) as f64;
        let dg = (rgb[1] - p[1]) as f64;
        let db = (rgb[2] - p[2]) as f64;
        sse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    (refined, (sse / samples.len().max(1) as f64).sqrt() as f32)
}

fn max_stop_span_rgb(stops: &[GradientStop]) -> f32 {
    let mut mx = 0.0f32;
    for i in 0..stops.len() {
        for j in (i + 1)..stops.len() {
            let a = stops[i].color;
            let b = stops[j].color;
            let d = ((a.r as f32 - b.r as f32).powi(2)
                + (a.g as f32 - b.g as f32).powi(2)
                + (a.b as f32 - b.b as f32).powi(2))
            .sqrt();
            if d > mx {
                mx = d;
            }
        }
    }
    mx
}

fn stratified_subsample(pts: &[(f32, f32, [f32; 3])], max_n: usize) -> Vec<(f32, f32, [f32; 3])> {
    if pts.len() <= max_n {
        return pts.to_vec();
    }
    let step = (pts.len() as f64) / (max_n as f64);
    let mut out = Vec::with_capacity(max_n);
    let mut i = 0usize;
    while out.len() < max_n {
        let idx = ((i as f64) * step) as usize;
        if idx >= pts.len() {
            break;
        }
        out.push(pts[idx]);
        i += 1;
    }
    out
}

/// Compute 2D PCA `(cx, cy, sy, angle_deg)` from weighted points.
fn weighted_pca(pts: &[(f32, f32, [f32; 3])], weights: impl Fn(f32, f32, [f32; 3]) -> f64) -> Option<(f32, f32, f32, f32)> {
    let mut sw = 0.0f64;
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &(x, y, rgb) in pts {
        let w = weights(x, y, rgb);
        if w > 0.0 {
            sw += w;
            mx += w * x as f64;
            my += w * y as f64;
        }
    }
    if sw < 1e-6 {
        return None;
    }
    mx /= sw;
    my /= sw;
    let mut cxx = 0.0f64;
    let mut cxy = 0.0f64;
    let mut cyy = 0.0f64;
    for &(x, y, rgb) in pts {
        let w = weights(x, y, rgb);
        if w > 0.0 {
            let dx = x as f64 - mx;
            let dy = y as f64 - my;
            cxx += w * dx * dx;
            cxy += w * dx * dy;
            cyy += w * dy * dy;
        }
    }
    let tr = cxx + cyy;
    if tr < 1e-4 {
        return None;
    }
    let diff = cxx - cyy;
    let rad = (diff * diff + 4.0 * cxy * cxy).sqrt();
    let lam_max = 0.5 * (tr + rad);
    let lam_min = 0.5 * (tr - rad).max(0.0);
    let sy = ((lam_min / lam_max.max(1e-6)).sqrt() as f32).clamp(0.16, 1.0);
    let ang = (0.5 * (2.0 * cxy).atan2(diff)).to_degrees() as f32;
    Some((mx as f32, my as f32, sy, ang))
}

fn build_linear_from_angle(
    theta_rad: f32,
    samples: &[(f32, f32, [f32; 3])],
    max_stops: usize,
    refine_knots: bool,
) -> Option<(f32, Paint)> {
    let ux = theta_rad.cos();
    let uy = theta_rad.sin();
    let mut smin = f32::INFINITY;
    let mut smax = f32::NEG_INFINITY;
    let mut mx = 0.0f32;
    let mut my = 0.0f32;
    for &(x, y, _) in samples {
        let s = x * ux + y * uy;
        if s < smin { smin = s; }
        if s > smax { smax = s; }
        mx += x;
        my += y;
    }
    let span = smax - smin;
    if span < 2.0 {
        return None;
    }
    mx /= samples.len() as f32;
    my /= samples.len() as f32;
    let t_s: Vec<(f32, [f32; 3])> = samples
        .iter()
        .map(|&(x, y, rgb)| ((((x * ux + y * uy) - smin) / span).clamp(0.0, 1.0), rgb))
        .collect();
    let (stops, rmse) = fit_1d_stops_1x(&t_s, max_stops.min(6), refine_knots);
    let sc = mx * ux + my * uy;
    Some((
        rmse,
        Paint::LinearGradient {
            x1: mx + (smin - sc) * ux,
            y1: my + (smin - sc) * uy,
            x2: mx + (smax - sc) * ux,
            y2: my + (smax - sc) * uy,
            stops,
        },
    ))
}

fn fit_best_linear_1x(
    samples: &[(f32, f32, [f32; 3])],
    init_angle_rad: Option<f32>,
) -> Option<(f32, Paint)> {
    if samples.len() < 16 {
        return None;
    }
    let inv_n = 1.0 / (samples.len() as f64);
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &(x, y, _) in samples {
        mx += x as f64;
        my += y as f64;
    }
    mx *= inv_n;
    my *= inv_n;
    let mut a = [[0.0f64; 3]; 3];
    let mut br = [0.0f64; 3];
    let mut bg = [0.0f64; 3];
    let mut bb = [0.0f64; 3];
    for &(x, y, rgb) in samples {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        a[0][0] += dx * dx;
        a[0][1] += dx * dy;
        a[0][2] += dx;
        a[1][1] += dy * dy;
        a[1][2] += dy;
        a[2][2] += 1.0;
        br[0] += dx * rgb[0] as f64; br[1] += dy * rgb[0] as f64; br[2] += rgb[0] as f64;
        bg[0] += dx * rgb[1] as f64; bg[1] += dy * rgb[1] as f64; bg[2] += rgb[1] as f64;
        bb[0] += dx * rgb[2] as f64; bb[1] += dy * rgb[2] as f64; bb[2] += rgb[2] as f64;
    }
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let mut cand_angles: Vec<f32> = Vec::with_capacity(6);
    if let Some(th) = init_angle_rad {
        cand_angles.push(th);
    }
    if let (Some(cr), Some(cg), Some(cb)) = (
        solve_nxn(vec![a[0].to_vec(), a[1].to_vec(), a[2].to_vec()], br.to_vec()),
        solve_nxn(vec![a[0].to_vec(), a[1].to_vec(), a[2].to_vec()], bg.to_vec()),
        solve_nxn(vec![a[0].to_vec(), a[1].to_vec(), a[2].to_vec()], bb.to_vec()),
    ) {
        let j00 = cr[0] * cr[0] + cg[0] * cg[0] + cb[0] * cb[0];
        let j01 = cr[0] * cr[1] + cg[0] * cg[1] + cb[0] * cb[1];
        let j11 = cr[1] * cr[1] + cg[1] * cg[1] + cb[1] * cb[1];
        if j00 + j11 > 1e-8 {
            cand_angles.push((0.5 * (2.0 * j01).atan2(j00 - j11)) as f32);
        }
    }
    // Geometric minor axis (cylinders/bars)
    if a[0][0] + a[1][1] > 1e-4 {
        let major = 0.5 * (2.0 * a[0][1]).atan2(a[0][0] - a[1][1]);
        cand_angles.push((major + std::f64::consts::FRAC_PI_2) as f32);
        cand_angles.push(major as f32);
    }
    cand_angles.push(0.0);
    cand_angles.push(std::f32::consts::FRAC_PI_2);

    let mut best_th = 0.0f32;
    let mut best_rmse = f32::INFINITY;
    for th in cand_angles {
        if let Some((r, _)) = build_linear_from_angle(th, samples, 7, false) {
            if r < best_rmse {
                best_rmse = r;
                best_th = th;
            }
        }
    }
    if !best_rmse.is_finite() {
        return None;
    }

    // Multi-scale angle refinement (±10° -> ±4° -> ±1.5° -> ±0.5°)
    for &step_deg in &[10.0f32, 4.0f32, 1.5f32, 0.5f32] {
        let dth = step_deg.to_radians();
        for cand in [best_th - dth, best_th + dth] {
            if let Some((r, _)) = build_linear_from_angle(cand, samples, 7, false) {
                if r + 0.015 < best_rmse {
                    best_rmse = r;
                    best_th = cand;
                }
            }
        }
    }

    // Snap near-cardinal angles cleanly if virtually lossless
    let deg = best_th.to_degrees();
    for &card in &[-180.0f32, -90.0, -45.0, 0.0, 45.0, 90.0, 180.0] {
        if (deg - card).abs() <= 1.5 {
            let ct = card.to_radians();
            if let Some((r, _)) = build_linear_from_angle(ct, samples, 7, false) {
                if r <= best_rmse + 0.04 {
                    best_th = ct;
                    break;
                }
            }
        }
    }

    build_linear_from_angle(best_th, samples, 7, true)
}

#[derive(Clone, Copy)]
struct RadialParams {
    cx: f32,
    cy: f32,
    fx_u: f32, // user-space focal point
    fy_u: f32,
    r: f32,
    sy: f32,
    ang_deg: f32,
}

fn eval_radial_params(
    p: RadialParams,
    samples: &[(f32, f32, [f32; 3])],
    max_stops: usize,
    refine_knots: bool,
    max_focal_ratio: f32,
) -> (f32, Vec<GradientStop>, f32, f32) {
    let (nr, nsy, na) = canonicalize_ellipse(p.r, p.sy, p.ang_deg);
    let (fx_g, fy_g) = user_focal_to_clamped_grad(p.cx, p.cy, p.fx_u, p.fy_u, nr, nsy, na, max_focal_ratio);
    let t_s: Vec<(f32, [f32; 3])> = samples
        .iter()
        .map(|&(x, y, rgb)| (eval_radial_t(x, y, p.cx, p.cy, fx_g, fy_g, nr, nsy, na), rgb))
        .collect();
    let (stops, rmse) = fit_1d_stops_1x(&t_s, max_stops.min(6), refine_knots);
    (rmse, stops, fx_g, fy_g)
}

fn grad_focal_to_user(cx: f32, cy: f32, fx_g: f32, fy_g: f32, sy: f32, ang_deg: f32) -> (f32, f32) {
    let dx = fx_g - cx;
    let dy = (fy_g - cy) * sy;
    if ang_deg.abs() > 0.1 {
        let rad = ang_deg.to_radians();
        let ca = rad.cos();
        let sa = rad.sin();
        (cx + ca * dx - sa * dy, cy + sa * dx + ca * dy)
    } else {
        (cx + dx, cy + dy)
    }
}

fn fit_best_radial_1x(
    samples: &[(f32, f32, [f32; 3])],
    init_paint: Option<&Paint>,
    geom_circle: Option<(f32, f32, f32)>,
    max_focal_ratio: f32,
) -> Option<(f32, Paint)> {
    if samples.len() < 16 {
        return None;
    }
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    let mut lums: Vec<(f32, f32, f32)> = Vec::with_capacity(samples.len());
    let mut lum_min = f32::INFINITY;
    let mut lum_max = f32::NEG_INFINITY;
    for &(x, y, rgb) in samples {
        if x < x0 { x0 = x; }
        if y < y0 { y0 = y; }
        if x > x1 { x1 = x; }
        if y > y1 { y1 = y; }
        let l = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
        if l < lum_min { lum_min = l; }
        if l > lum_max { lum_max = l; }
        lums.push((l, x, y));
    }
    let bw = (x1 - x0).max(1.0);
    let bh = (y1 - y0).max(1.0);
    if bw.min(bh) < 3.0 {
        return None;
    }
    let max_dim = bw.max(bh);
    let mid_cx = 0.5 * (x0 + x1);
    let mid_cy = 0.5 * (y0 + y1);
    lums.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let k = (lums.len() / 16).clamp(2, 48);
    let hi_cx = lums[lums.len() - k..].iter().map(|v| v.1).sum::<f32>() / (k as f32);
    let hi_cy = lums[lums.len() - k..].iter().map(|v| v.2).sum::<f32>() / (k as f32);
    let lo_cx = lums[..k].iter().map(|v| v.1).sum::<f32>() / (k as f32);
    let lo_cy = lums[..k].iter().map(|v| v.2).sum::<f32>() / (k as f32);

    let max_r_from = |cx: f32, cy: f32, sy: f32, ang_deg: f32| -> f32 {
        let inv_sy = 1.0 / sy.max(0.14);
        let rad = ang_deg.to_radians();
        let ca = rad.cos();
        let sa = rad.sin();
        let mut mr = 1.5f32;
        for &(x, y, _) in samples {
            let dx = x - cx;
            let dy = y - cy;
            let (u, v) = if ang_deg.abs() > 0.1 {
                (ca * dx + sa * dy, (-sa * dx + ca * dy) * inv_sy)
            } else {
                (dx, dy * inv_sy)
            };
            let d = (u * u + v * v).sqrt();
            if d > mr { mr = d; }
        }
        (mr * 1.04).max(2.0)
    };

    let mut seeds: Vec<RadialParams> = Vec::with_capacity(14);
    let mut keep_ext_center = false;
    if let Some(Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, .. }) = init_paint {
        let (fx_u, fy_u) = grad_focal_to_user(*cx, *cy, *fx, *fy, *sy, *angle_deg);
        seeds.push(RadialParams { cx: *cx, cy: *cy, fx_u, fy_u, r: *r, sy: *sy, ang_deg: *angle_deg });
        if *cx < x0 - 2.0 || *cx > x1 + 2.0 || *cy < y0 - 2.0 || *cy > y1 + 2.0 {
            keep_ext_center = true;
        }
    }
    if let Some((gcx, gcy, gr)) = geom_circle {
        seeds.push(RadialParams { cx: gcx, cy: gcy, fx_u: hi_cx, fy_u: hi_cy, r: gr * 1.02, sy: 1.0, ang_deg: 0.0 });
        seeds.push(RadialParams { cx: gcx, cy: gcy, fx_u: gcx, fy_u: gcy, r: gr * 1.02, sy: 1.0, ang_deg: 0.0 });
    }
    let r_mid = max_r_from(mid_cx, mid_cy, 1.0, 0.0);
    seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: hi_cx, fy_u: hi_cy, r: r_mid, sy: 1.0, ang_deg: 0.0 });
    seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: lo_cx, fy_u: lo_cy, r: r_mid, sy: 1.0, ang_deg: 0.0 });
    seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: mid_cx, fy_u: mid_cy, r: r_mid, sy: 1.0, ang_deg: 0.0 });
    seeds.push(RadialParams { cx: hi_cx, cy: hi_cy, fx_u: hi_cx, fy_u: hi_cy, r: max_r_from(hi_cx, hi_cy, 1.0, 0.0), sy: 1.0, ang_deg: 0.0 });
    seeds.push(RadialParams { cx: lo_cx, cy: lo_cy, fx_u: lo_cx, fy_u: lo_cy, r: max_r_from(lo_cx, lo_cy, 1.0, 0.0), sy: 1.0, ang_deg: 0.0 });

    // Axis-aligned elliptical seeds
    let asp = bw.min(bh) / bw.max(bh);
    if asp < 0.88 {
        let (_, sy_a, ang_a) = canonicalize_ellipse(1.0, bh / bw, 0.0);
        let r_a = max_r_from(mid_cx, mid_cy, sy_a, ang_a);
        seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: mid_cx, fy_u: mid_cy, r: r_a, sy: sy_a, ang_deg: ang_a });
        seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: hi_cx, fy_u: hi_cy, r: r_a, sy: sy_a, ang_deg: ang_a });
    }
    // Rotated elliptical seeds from 2D spatial PCA
    if let Some((pcx, pcy, psy, pang)) = weighted_pca(samples, |_, _, _| 1.0) {
        if psy < 0.90 {
            let r_p = max_r_from(pcx, pcy, psy, pang);
            seeds.push(RadialParams { cx: pcx, cy: pcy, fx_u: pcx, fy_u: pcy, r: r_p, sy: psy, ang_deg: pang });
            seeds.push(RadialParams { cx: pcx, cy: pcy, fx_u: hi_cx, fy_u: hi_cy, r: r_p, sy: psy, ang_deg: pang });
        }
    }
    // Iso-luminance covariance PCA seed (captures tilted elliptical highlight/shadow lobes even on clipped/non-elliptical faces!)
    let lum_span = (lum_max - lum_min).max(1.0);
    if lum_span > 16.0 {
        if let Some((lcx, lcy, lsy, lang)) = weighted_pca(samples, |_, _, rgb| {
            let l = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
            let u = ((l - lum_min) / lum_span).clamp(0.0, 1.0);
            (u * u) as f64
        }) {
            if lsy < 0.90 {
                let r_l = max_r_from(lcx, lcy, lsy, lang);
                seeds.push(RadialParams { cx: lcx, cy: lcy, fx_u: lcx, fy_u: lcy, r: r_l, sy: lsy, ang_deg: lang });
                seeds.push(RadialParams { cx: lcx, cy: lcy, fx_u: hi_cx, fy_u: hi_cy, r: r_l, sy: lsy, ang_deg: lang });
                // Also try isotropic-center at mid with highlight lobe orientation
                let r_m = max_r_from(mid_cx, mid_cy, lsy, lang);
                seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: hi_cx, fy_u: hi_cy, r: r_m, sy: lsy, ang_deg: lang });
            }
        }
        // Coarse orientation sweep for tilted elliptical shading lobes on clipped/rectangular faces
        for &ang_t in &[-60.0f32, -30.0, 0.0, 30.0, 60.0, 90.0] {
            let r_t = max_r_from(mid_cx, mid_cy, 0.60, ang_t);
            seeds.push(RadialParams { cx: mid_cx, cy: mid_cy, fx_u: hi_cx, fy_u: hi_cy, r: r_t, sy: 0.60, ang_deg: ang_t });
        }
    }

    // Score all seeds (no knot refinement yet for speed)
    let mut best_p = seeds[0];
    let mut best_rmse = f32::INFINITY;
    for s in seeds {
        let (r, _, _, _) = eval_radial_params(s, samples, 7, false, max_focal_ratio);
        if r < best_rmse {
            best_rmse = r;
            best_p = s;
        }
    }
    if !best_rmse.is_finite() {
        return None;
    }

    // Multi-scale coordinate descent over (cx, cy, fx_u, fy_u, r, sy, ang_deg)
    let cx_lo = x0 - 0.35 * max_dim;
    let cx_hi = x1 + 0.35 * max_dim;
    let cy_lo = y0 - 0.35 * max_dim;
    let cy_hi = y1 + 0.35 * max_dim;
    let is_ext = best_p.cx < x0 - 1.5 || best_p.cx > x1 + 1.5 || best_p.cy < y0 - 1.5 || best_p.cy > y1 + 1.5;

    if is_ext && keep_ext_center {
        for &frac in &[0.12f32, 0.05f32, 0.02f32] {
            let dc = (best_p.r * frac).clamp(0.5, 14.0);
            for (dx, dy) in [(dc, 0.0), (-dc, 0.0), (0.0, dc), (0.0, -dc)] {
                let tcx = best_p.cx + dx;
                let tcy = best_p.cy + dy;
                let tr = max_r_from(tcx, tcy, best_p.sy, best_p.ang_deg);
                let cand = RadialParams { cx: tcx, cy: tcy, fx_u: tcx, fy_u: tcy, r: tr, sy: best_p.sy, ang_deg: best_p.ang_deg };
                let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                if rmse + 0.02 < best_rmse {
                    best_rmse = rmse;
                    best_p = cand;
                }
            }
        }
    } else {
        for &frac in &[0.20f32, 0.09f32, 0.04f32, 0.015f32] {
            // Do 2 sub-iterations at each coarse scale so coupled (cx,cy,fx,fy,r,sy,ang) converges tightly
            let sub_iters = if frac >= 0.08 { 2 } else { 1 };
            for _ in 0..sub_iters {
            let prev_rmse = best_rmse;
            let dc = (max_dim * frac).max(0.25);
            let dr = (best_p.r * frac).max(0.25);
            let dsy = (frac * 0.65).clamp(0.03, 0.16);
            let dang = (frac * 55.0).clamp(1.5, 15.0);

            // Center (cx, cy) — shifts both center & keeps focal offset smoothly
            for (dx, dy) in [(dc, 0.0), (-dc, 0.0), (0.0, dc), (0.0, -dc)] {
                let cand = RadialParams {
                    cx: (best_p.cx + dx).clamp(cx_lo, cx_hi),
                    cy: (best_p.cy + dy).clamp(cy_lo, cy_hi),
                    ..best_p
                };
                let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                if rmse + 0.015 < best_rmse {
                    best_rmse = rmse;
                    best_p = cand;
                }
            }
            // Focal point (fx_u, fy_u)
            for (dx, dy) in [(dc, 0.0), (-dc, 0.0), (0.0, dc), (0.0, -dc)] {
                let cand = RadialParams {
                    fx_u: (best_p.fx_u + dx).clamp(x0 - 0.1 * max_dim, x1 + 0.1 * max_dim),
                    fy_u: (best_p.fy_u + dy).clamp(y0 - 0.1 * max_dim, y1 + 0.1 * max_dim),
                    ..best_p
                };
                let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                if rmse + 0.015 < best_rmse {
                    best_rmse = rmse;
                    best_p = cand;
                }
            }
            // Radius r
            for tr in [best_p.r + dr, (best_p.r - dr).max(1.5)] {
                let cand = RadialParams { r: tr, ..best_p };
                let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                if rmse + 0.015 < best_rmse {
                    best_rmse = rmse;
                    best_p = cand;
                }
            }
            // Elliptical scale sy (only accept deviation from 1.0 when meaningfully helpful)
            for tsy in [(best_p.sy - dsy).max(0.18), (best_p.sy + dsy).min(1.0)] {
                if (tsy - best_p.sy).abs() < 0.01 {
                    continue;
                }
                let cand = RadialParams { sy: tsy, ..best_p };
                let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                let margin = if (best_p.sy - 1.0).abs() < 0.02 && (tsy - 1.0).abs() >= 0.04 { 0.08 } else { 0.015 };
                if rmse + margin < best_rmse {
                    best_rmse = rmse;
                    best_p = cand;
                }
            }
            // Rotation angle (only when elliptical)
            if best_p.sy < 0.94 {
                for ta in [best_p.ang_deg - dang, best_p.ang_deg + dang] {
                    let cand = RadialParams { ang_deg: ta, ..best_p };
                    let (rmse, _, _, _) = eval_radial_params(cand, samples, 7, false, max_focal_ratio);
                    if rmse + 0.015 < best_rmse {
                        best_rmse = rmse;
                        best_p = cand;
                    }
                }
            }
            if best_rmse + 0.02 >= prev_rmse {
                break;
            }
            }
        }
    }

    // Final canonicalization + knot-offset-refined stop solve
    let (nr, nsy, na) = canonicalize_ellipse(best_p.r, best_p.sy, best_p.ang_deg);
    let (rmse_final, stops, fx_g, fy_g) = eval_radial_params(
        RadialParams { r: nr, sy: nsy, ang_deg: na, ..best_p },
        samples,
        7,
        true,
        max_focal_ratio,
    );
    // Clean tiny near-centered focal offsets so Illustrator shows pure centered radial gradients
    let (fx_out, fy_out) = if (fx_g - best_p.cx).abs() <= 0.12 && (fy_g - best_p.cy).abs() <= 0.12 {
        (best_p.cx, best_p.cy)
    } else {
        (fx_g, fy_g)
    };
    if !best_p.cx.is_finite() || !best_p.cy.is_finite() || !nr.is_finite() || !fx_out.is_finite() || !fy_out.is_finite() {
        return None;
    }
    Some((
        rmse_final,
        Paint::RadialGradient {
            cx: best_p.cx,
            cy: best_p.cy,
            fx: fx_out,
            fy: fy_out,
            r: nr,
            sy: nsy,
            angle_deg: na,
            stops,
        },
    ))
}

/// Measure mean adjacent-pixel RGB gradient inside a 1× region to reject grainy texture/noise/text.
fn interior_hf_ratio(pts: &[(f32, f32, [f32; 3])], w1: usize, h1: usize, orig_1x: &[[f32; 3]], seg: &SegmentationResult, rid: i32, scale: usize) -> f32 {
    let s = scale.max(1);
    let w2 = seg.w2;
    let mut sum_d = 0.0f64;
    let mut cnt = 0usize;
    let step = (pts.len() / 300).max(1);
    for &(xf, yf, c0) in pts.iter().step_by(step) {
        let x = xf as usize;
        let y = yf as usize;
        if x + 1 < w1 {
            let x2 = (x + 1) * s;
            let y2 = y * s;
            if seg.labels[y2 * w2 + x2] == rid {
                let c1 = orig_1x[y * w1 + (x + 1)];
                let d = ((c0[0] - c1[0]).abs() + (c0[1] - c1[1]).abs() + (c0[2] - c1[2]).abs()) / 3.0;
                sum_d += d as f64;
                cnt += 1;
            }
        }
        if y + 1 < h1 {
            let x2 = x * s;
            let y2 = (y + 1) * s;
            if seg.labels[y2 * w2 + x2] == rid {
                let c1 = orig_1x[(y + 1) * w1 + x];
                let d = ((c0[0] - c1[0]).abs() + (c0[1] - c1[1]).abs() + (c0[2] - c1[2]).abs()) / 3.0;
                sum_d += d as f64;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        999.0
    } else {
        (sum_d / cnt as f64) as f32
    }
}

fn trim_mean_rgb(pts: &[(f32, f32, [f32; 3])]) -> Rgb {
    let mut rs: Vec<f32> = pts.iter().map(|v| v.2[0]).collect();
    let mut gs: Vec<f32> = pts.iter().map(|v| v.2[1]).collect();
    let mut bs: Vec<f32> = pts.iter().map(|v| v.2[2]).collect();
    rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    gs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = rs.len();
    let lo = n / 5;
    let hi = (n - lo).max(lo + 1);
    let cnt = (hi - lo) as f32;
    let mr = rs[lo..hi].iter().sum::<f32>() / cnt;
    let mg = gs[lo..hi].iter().sum::<f32>() / cnt;
    let mb = bs[lo..hi].iter().sum::<f32>() / cnt;
    Rgb::from_f32(mr, mg, mb)
}

/// V42A2: Guard a candidate refitted gradient against poisoned stop dips.
/// If `anti_dip_guard` is off, evaluates directly (100% V40.1 bit-exact parity).
/// When on, sanitizes or rejects any candidate carrying `has_poisoned_stop_dip`.
fn guard_candidate_paint(
    cand: Paint,
    anti_dip_guard: bool,
    val_pts: &[(f32, f32, [f32; 3])],
    stats: &mut GradRefitStats,
) -> Option<(Paint, f32, f32)> {
    if !anti_dip_guard {
        let (r, m) = eval_paint_err(&cand, val_pts);
        return Some((cand, r, m));
    }
    if !crate::v42a_rag::has_poisoned_stop_dip(&cand) {
        let (r, m) = eval_paint_err(&cand, val_pts);
        return Some((cand, r, m));
    }
    if let Some(clean_p) = crate::v42a_rag::sanitize_poisoned_stop_dips(&cand) {
        let (r, m) = eval_paint_err(&clean_p, val_pts);
        return Some((clean_p, r, m));
    }
    stats.dips_blocked += 1;
    None
}

pub fn refit_gradients_and_materials_1x(
    seg: &mut SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    pkt: &InputPacket,
    flags: GradRefitFlags,
) -> GradRefitStats {
    let mut stats = GradRefitStats::default();
    if !flags.grad_refit && !flags.missing_grad_recover && !flags.solid_refit {
        return stats;
    }
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    let scale = pkt.scale.max(1);
    let orig_1x = build_orig_1x(pkt);
    let pure_by_reg = collect_pure_1x_pixels(seg, &orig_1x, w1, h1, scale);

    // Map single-loop exact circle fits (if any) to region IDs so radial gradients can seed directly!
    let mut region_circle: Vec<Option<(f32, f32, f32)>> = vec![None; seg.regions.len()];
    for face in &graph.faces {
        if face.loops.len() == 1 && face.loops[0].chains.len() == 1 {
            let cid = face.loops[0].chains[0].chain_id;
            if let Some((cx, cy, r)) = fitted[cid].circle_fit {
                region_circle[face.region_id] = Some((cx as f32, cy as f32, r as f32));
            }
        }
    }

    for rid in 0..seg.regions.len() {
        let pts_all = &pure_by_reg[rid];
        if pts_all.len() < 16 {
            continue;
        }
        let val_pts = stratified_subsample(pts_all, 1800);
        let opt_pts = stratified_subsample(pts_all, 650);
        let cur_paint = seg.regions[rid].paint.clone();
        let (old_rmse, old_mae) = eval_paint_err(&cur_paint, &val_pts);

        match cur_paint {
            Paint::LinearGradient { x1, y1, x2, y2, .. } if flags.grad_refit => {
                let init_ang = (y2 - y1).atan2(x2 - x1);
                let cand_lin = fit_best_linear_1x(&opt_pts, Some(init_ang));
                let cand_rad = if opt_pts.len() >= 24 {
                    fit_best_radial_1x(&opt_pts, None, region_circle[rid], if flags.focal_clamp { crate::v49_object::V49_MAX_FOCAL_RATIO } else { 0.85 })
                } else {
                    None
                };

                let mut chosen: Option<(Paint, bool)> = None;
                let mut best_mae = old_mae;
                let mut best_rmse = old_rmse;

                if let Some((_, lp)) = cand_lin {
                    if let Some((lp_g, lr, lm)) = guard_candidate_paint(lp, flags.anti_dip_guard, &val_pts, &mut stats) {
                        if lm < best_mae - 0.06 && lr <= best_rmse + 0.05 {
                            best_mae = lm;
                            best_rmse = lr;
                            chosen = Some((lp_g, false));
                        }
                    }
                }
                if let Some((_, rp)) = cand_rad {
                    if let Some((rp_g, rr, rm)) = guard_candidate_paint(rp, flags.anti_dip_guard, &val_pts, &mut stats) {
                        // Cross-type upgrade Linear -> Radial requires a decisive margin
                        if rm < best_mae - 0.22 && rr < best_rmse * 0.94 && rm < old_mae - 0.22 {
                            chosen = Some((rp_g, true));
                        }
                    }
                }
                if let Some((np, is_rad)) = chosen {
                    let stops = match &np {
                        Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
                        Paint::Solid(_) => &[][..],
                    };
                    if max_stop_span_rgb(stops) >= 6.0 {
                        if is_rad {
                            if let Paint::RadialGradient { sy, angle_deg, .. } = &np {
                                if (*sy - 1.0).abs() > 0.04 && angle_deg.abs() > 1.5 {
                                    stats.ell_rot_upgraded += 1;
                                }
                            }
                            stats.lin_to_rad_upgraded += 1;
                        } else {
                            stats.linear_refit_accepted += 1;
                        }
                        seg.regions[rid].paint = np;
                    }
                } else if flags.anti_dip_guard && crate::v42a_rag::has_poisoned_stop_dip(&cur_paint) {
                    if let Some(san) = crate::v42a_rag::sanitize_poisoned_stop_dips(&cur_paint) {
                        let stops = match &san {
                            Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
                            Paint::Solid(_) => &[][..],
                        };
                        let (sr, sm) = eval_paint_err(&san, &val_pts);
                        if max_stop_span_rgb(stops) >= 6.0 && sm <= old_mae + 0.55 && sr <= old_rmse + 0.85 {
                            seg.regions[rid].paint = san;
                            stats.dips_repaired += 1;
                        } else {
                            stats.grads_rejected_rollback += 1;
                        }
                    } else {
                        stats.grads_rejected_rollback += 1;
                    }
                } else {
                    stats.grads_rejected_rollback += 1;
                }
            }
            Paint::RadialGradient { sy: old_sy, angle_deg: old_ang, .. } if flags.grad_refit => {
                let cand_rad = fit_best_radial_1x(&opt_pts, Some(&cur_paint), region_circle[rid], if flags.focal_clamp { crate::v49_object::V49_MAX_FOCAL_RATIO } else { 0.85 });
                // V34.3: Allow small elongated highlight strips (>= 12 interior 1x pixels)
                // to compete Radial -> Linear so cool-fading tails aren't locked white!
                let cand_lin = if opt_pts.len() >= 12 {
                    fit_best_linear_1x(&opt_pts, None)
                } else {
                    None
                };

                let mut chosen: Option<(Paint, bool)> = None;
                let mut best_mae = old_mae;
                let mut best_rmse = old_rmse;

                if let Some((_, rp)) = cand_rad {
                    if let Some((rp_g, rr, rm)) = guard_candidate_paint(rp, flags.anti_dip_guard, &val_pts, &mut stats) {
                        if rm < best_mae - 0.06 && rr <= best_rmse + 0.05 {
                            best_mae = rm;
                            best_rmse = rr;
                            chosen = Some((rp_g, true));
                        }
                    }
                }
                if let Some((_, lp)) = cand_lin {
                    if let Some((lp_g, lr, lm)) = guard_candidate_paint(lp, flags.anti_dip_guard, &val_pts, &mut stats) {
                        // Cross-type switch Radial -> Linear: slightly easier for strongly elongated strips
                        let is_elongated = old_sy < 0.72 && region_circle[rid].is_none();
                        let (mae_m, rmse_f) = if is_elongated { (0.12, 0.97) } else { (0.25, 0.93) };
                        if lm < best_mae - mae_m && lr < best_rmse * rmse_f && lm < old_mae - mae_m {
                            chosen = Some((lp_g, false));
                        }
                    }
                }
                if let Some((np, is_rad)) = chosen {
                    let stops = match &np {
                        Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
                        Paint::Solid(_) => &[][..],
                    };
                    if max_stop_span_rgb(stops) >= 6.0 {
                        if is_rad {
                            if let Paint::RadialGradient { sy, angle_deg, .. } = &np {
                                let was_ell_rot = (old_sy - 1.0).abs() > 0.04 && old_ang.abs() > 1.5;
                                let is_ell_rot = (*sy - 1.0).abs() > 0.04 && angle_deg.abs() > 1.5;
                                if !was_ell_rot && is_ell_rot {
                                    stats.ell_rot_upgraded += 1;
                                }
                            }
                            stats.radial_refit_accepted += 1;
                        } else {
                            stats.rad_to_lin_upgraded += 1;
                        }
                        seg.regions[rid].paint = np;
                    }
                } else if flags.anti_dip_guard && crate::v42a_rag::has_poisoned_stop_dip(&cur_paint) {
                    if let Some(san) = crate::v42a_rag::sanitize_poisoned_stop_dips(&cur_paint) {
                        let stops = match &san {
                            Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
                            Paint::Solid(_) => &[][..],
                        };
                        let (sr, sm) = eval_paint_err(&san, &val_pts);
                        if max_stop_span_rgb(stops) >= 6.0 && sm <= old_mae + 0.55 && sr <= old_rmse + 0.85 {
                            seg.regions[rid].paint = san;
                            stats.dips_repaired += 1;
                        } else {
                            stats.grads_rejected_rollback += 1;
                        }
                    } else {
                        stats.grads_rejected_rollback += 1;
                    }
                } else {
                    stats.grads_rejected_rollback += 1;
                }
            }
            Paint::Solid(_) => {
                if seg.regions[rid].touches_border || seg.regions[rid].is_thin {
                    continue;
                }
                let mut upgraded_to_grad = false;
                if flags.missing_grad_recover && pts_all.len() >= 36 && old_rmse >= 4.2 && old_mae >= 3.0 {
                    // Reject flat solid icons/dots whose apparent variance comes ONLY from a 1px rim AA/border ring!
                    // Keep strictly deep interior 1× pixels whose 4-neighbors also belong to `rid`.
                    let rid_i = rid as i32;
                    let deep_pts: Vec<(f32, f32, [f32; 3])> = pts_all
                        .iter()
                        .copied()
                        .filter(|&(xf, yf, _)| {
                            let x = xf as usize;
                            let y = yf as usize;
                            if x == 0 || y == 0 || x + 1 >= w1 || y + 1 >= h1 {
                                return false;
                            }
                            let w2 = seg.w2;
                            seg.labels[(y * scale) * w2 + ((x - 1) * scale)] == rid_i
                                && seg.labels[(y * scale) * w2 + ((x + 1) * scale)] == rid_i
                                && seg.labels[((y - 1) * scale) * w2 + (x * scale)] == rid_i
                                && seg.labels[((y + 1) * scale) * w2 + (x * scale)] == rid_i
                        })
                        .collect();
                    // V17-D2 guard (#78 Tip 2): require >= 100 deep interior pixels so tiny r~7px
                    // solid dots retain a uniform fill near antialiased edges.
                    let (deep_rmse, deep_mae) = if deep_pts.len() >= 100 {
                        eval_paint_err(&cur_paint, &stratified_subsample(&deep_pts, 800))
                    } else {
                        (0.0, 0.0)
                    };
                    if deep_pts.len() >= 100 && deep_rmse >= 3.8 && deep_mae >= 2.6 {
                    let hf = interior_hf_ratio(&opt_pts, w1, h1, &orig_1x, seg, rid_i, scale);
                    if hf <= old_rmse * 0.58 {
                        let deep_opt = stratified_subsample(&deep_pts, 650);
                        let cand_lin = fit_best_linear_1x(&deep_opt, None);
                        let cand_rad = fit_best_radial_1x(&deep_opt, None, region_circle[rid], if flags.focal_clamp { crate::v49_object::V49_MAX_FOCAL_RATIO } else { 0.85 });
                        let mut best: Option<(f32, f32, Paint)> = None;
                        for cand in [cand_lin, cand_rad].into_iter().flatten() {
                            let Some((cand_p, cr, cm)) = guard_candidate_paint(cand.1, flags.anti_dip_guard, &val_pts, &mut stats) else {
                                continue;
                            };
                            let stops = match &cand_p {
                                Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
                                Paint::Solid(_) => &[][..],
                            };
                            if max_stop_span_rgb(stops) >= 14.0
                                && cr <= old_rmse * 0.45
                                && cr <= 8.0
                                && cm <= old_mae * 0.48
                            {
                                if best.as_ref().map_or(true, |b| cm < b.1) {
                                    best = Some((cr, cm, cand_p));
                                }
                            }
                        }
                        if let Some((_, _, np)) = best {
                            seg.regions[rid].paint = np;
                            stats.solid_to_grad_recovered += 1;
                            upgraded_to_grad = true;
                        }
                    }
                    }
                }
                if !upgraded_to_grad && flags.solid_refit && pts_all.len() >= 16 && old_mae >= 1.8 {
                    let tm = trim_mean_rgb(&val_pts);
                    let cand = Paint::Solid(tm);
                    let (nr, nm) = eval_paint_err(&cand, &val_pts);
                    if nm < old_mae - 1.5 && nm < old_mae * 0.85 && nr <= old_rmse * 0.96 {
                        seg.regions[rid].paint = cand;
                        stats.solid_color_refit += 1;
                    }
                }
            }
            _ => {}
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radial_refit_recovers_offcenter_rotated_ellipse() {
        let cx = 24.0f32;
        let cy = 22.0f32;
        let r = 18.0f32;
        let sy = 0.55f32;
        let ang = 32.0f32;
        let (fx_g, fy_g) = user_focal_to_clamped_grad(cx, cy, cx - 5.0, cy - 3.0, r, sy, ang, 0.85);
        let gt_stops = vec![
            GradientStop { offset: 0.0, color: Rgb { r: 245, g: 248, b: 255 } },
            GradientStop { offset: 0.45, color: Rgb { r: 80, g: 140, b: 235 } },
            GradientStop { offset: 1.0, color: Rgb { r: 18, g: 38, b: 105 } },
        ];
        let mut samples = Vec::new();
        for iy in 6..38 {
            for ix in 6..42 {
                let x = ix as f32 + 0.5;
                let y = iy as f32 + 0.5;
                let t = eval_radial_t(x, y, cx, cy, fx_g, fy_g, r, sy, ang);
                let rgb = eval_stops(&gt_stops, t);
                samples.push((x, y, rgb));
            }
        }
        // Start from deliberately bad centered isotropic circle!
        let bad_init = Paint::RadialGradient {
            cx: 24.0, cy: 22.0, fx: 24.0, fy: 22.0, r: 24.0, sy: 1.0, angle_deg: 0.0,
            stops: vec![
                GradientStop { offset: 0.0, color: Rgb { r: 200, g: 200, b: 230 } },
                GradientStop { offset: 1.0, color: Rgb { r: 40, g: 60, b: 120 } },
            ],
        };
        let (_, bad_mae) = eval_paint_err(&bad_init, &samples);
        let (_, fitted) = fit_best_radial_1x(&samples, Some(&bad_init), None, 0.85).unwrap();
        let (_, new_mae) = eval_paint_err(&fitted, &samples);
        assert!(bad_mae > 15.0, "bad_mae should be large, got {}", bad_mae);
        assert!(new_mae < 2.0, "rotated elliptical radial refit should recover near-exact shading, got {}", new_mae);
    }

    #[test]
    fn test_linear_refit_recovers_angle_and_stops() {
        let gt_stops = vec![
            GradientStop { offset: 0.0, color: Rgb { r: 20, g: 40, b: 90 } },
            GradientStop { offset: 0.35, color: Rgb { r: 120, g: 190, b: 245 } },
            GradientStop { offset: 1.0, color: Rgb { r: 250, g: 250, b: 255 } },
        ];
        let ang = 28.0f32.to_radians();
        let ux = ang.cos();
        let uy = ang.sin();
        let mut samples = Vec::new();
        for iy in 0..32 {
            for ix in 0..48 {
                let x = ix as f32 + 0.5;
                let y = iy as f32 + 0.5;
                let t = ((x * ux + y * uy) / 60.0).clamp(0.0, 1.0);
                samples.push((x, y, eval_stops(&gt_stops, t)));
            }
        }
        let (_, fitted) = fit_best_linear_1x(&samples, Some(0.0)).unwrap();
        let (_, mae) = eval_paint_err(&fitted, &samples);
        assert!(mae < 1.2, "linear refit MAE should be < 1.2, got {}", mae);
    }

    #[test]
    fn test_stops_clamp_prevents_unobserved_rim_overshoot() {
        // Samples only occupy t in [0.15, 0.80] with a steep drop near 0.80 (classic pure-interior sphere!).
        let mut samples = Vec::new();
        for i in 0..80 {
            let t = 0.15 + 0.65 * (i as f32 / 79.0);
            let r = (240.0 - 150.0 * t * t).clamp(0.0, 255.0);
            let g = (120.0 - 90.0 * t * t).clamp(0.0, 255.0);
            let b = (120.0 - 90.0 * t * t).clamp(0.0, 255.0);
            samples.push((t, [r, g, b]));
        }
        let (stops, _) = fit_1d_stops_1x(&samples, 6, true);
        let c_end = eval_stops(&stops, 1.0);
        let c_obs_hi = eval_stops(&stops, 0.80);
        // Must NEVER wildly overshoot back toward bright pink (unlike old unclamped LSQ -> #c17b7b!)
        assert!(
            c_end[0] <= c_obs_hi[0] + 15.0 && c_end[0] >= 0.0,
            "rim overshoot detected: c_obs_hi={:?} c_end={:?} stops={:?}",
            c_obs_hi,
            c_end,
            stops
        );
    }

    #[test]
    fn test_canonicalize_ellipse_keeps_sy_le_1() {
        let (r, sy, a) = canonicalize_ellipse(10.0, 2.0, 15.0);
        assert!((r - 20.0).abs() < 1e-4);
        assert!((sy - 0.5).abs() < 1e-4);
        assert!((a - (-75.0)).abs() < 1e-4);
    }

    #[test]
    fn test_grad_refit_anti_dip_guard_sanitizes_poisoned_candidate() {
        let bad = Paint::LinearGradient {
            x1: 0.0,
            y1: 0.0,
            x2: 20.0,
            y2: 0.0,
            stops: vec![
                GradientStop { offset: 0.0, color: Rgb { r: 230, g: 215, b: 220 } },
                GradientStop { offset: 0.5, color: Rgb { r: 110, g: 85, b: 125 } },
                GradientStop { offset: 1.0, color: Rgb { r: 225, g: 210, b: 215 } },
            ],
        };
        let samples = vec![
            (2.0, 1.0, [228.0, 213.0, 218.0]),
            (10.0, 1.0, [227.0, 212.0, 217.0]),
            (18.0, 1.0, [226.0, 211.0, 216.0]),
        ];
        let mut st = GradRefitStats::default();
        let (clean, _, mae) = guard_candidate_paint(bad, true, &samples, &mut st)
            .expect("anti-dip guard should sanitize poisoned dip stop");
        assert!(!crate::v42a_rag::has_poisoned_stop_dip(&clean));
        assert!(mae < 3.0, "cleaned stop MAE should stay low, got {}", mae);
    }
}
