//! V26 Artisan Material, Color-Field Unification, OKLab Stop Refit & Curved-Tube
//! Layered Reconstruction Engine (100% Pure SVG 1.1, Adobe Illustrator Compatible).
//!
//! Zero per-image / coordinate / color / Reg-ID hacks.
//! Zero embedded bitmaps, zero `<feGaussianBlur>` raster filters, 100% deterministic
//! (`BTreeMap` / `BTreeSet` / `total_cmp` — zero `HashMap`/`HashSet`/`partial_cmp`).
//!
//! Stages:
//!   1. V26-B: OKLab-guided gradient stop optimization + 1px-eroded AA-bleed flare &
//!      suppression of narrow interior spikes to prevent slits.
//!   2. V26-A: 7-class boundary classifier (`TrueIndependentPartition`,
//!      `ContinuousIllumination`, `QuantizedBanding`, `AABlend`, `TransparentOverlay`,
//!      `GradientHighlight`, `StructuralShadow`) + zero-seam union color-field merge.
//!   3. V26-C/D: Curved-tube translucent layered material reconstruction inside exact
//!      `BoundaryGraph` union silhouettes (`<clipPath>`):
//!        - `Base_Body`: deeper rim/edge base fill
//!        - `Base_Volume`: 10-pass smooth curved-spine core strokes + optional radial end glows
//!        - `Cristae_Bands`: local-normal soft `<linearGradient stop-opacity>` shadow bands
//!        - `Specular_Highlight`: 6-pass constant-width continuous white ribbon (`stroke-opacity`)
//!        - Untouched crisp outer stroke around the exact `BoundaryGraph` contour!

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::color::Rgb;
use crate::fit::{eval_paint_at, FittedChain, Pt};
use crate::io_bin::InputPacket;
use crate::segment::{GradientStop, Paint, SegmentationResult};
use crate::topology::{BoundaryGraph, ChainRef};

#[derive(Clone, Copy, Debug)]
pub struct MaterialV26Flags {
    pub spike_suppress: bool,
    pub field_unify: bool,
    pub curved_tube_layers: bool,
}

impl Default for MaterialV26Flags {
    fn default() -> Self {
        Self {
            spike_suppress: true,
            field_unify: true,
            curved_tube_layers: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BoundaryClass {
    TrueIndependentPartition,
    ContinuousIllumination,
    QuantizedBanding,
    AABlend,
    TransparentOverlay,
    GradientHighlight,
    StructuralShadow,
}

#[derive(Default, Debug, Clone)]
pub struct MaterialV26Stats {
    pub spike_stops_fixed: usize,
    pub flare_stops_fixed: usize,
    pub ripple_stops_smoothed: usize,
    pub bnd_true_partition: usize,
    pub bnd_continuous_illum: usize,
    pub bnd_quantized_band: usize,
    pub bnd_aa_blend: usize,
    pub bnd_transparent: usize,
    pub bnd_highlight: usize,
    pub bnd_shadow: usize,
    pub field_groups_merged: usize,
    pub field_regions_merged: usize,
    pub field_merges_blocked_radial: usize,
    pub field_merges_blocked_compact: usize,
    pub field_merges_blocked_member_rmse: usize,
    pub tube_bodies_accepted: usize,
    pub tube_regions_replaced: usize,
    pub tube_bodies_rejected: usize,
}

#[derive(Clone, Debug)]
pub struct UnifiedFieldGroup {
    pub id: usize,
    pub region_ids: Vec<usize>,
    pub paint: Paint,
    pub loops: Vec<Vec<ChainRef>>,
}

#[derive(Clone, Debug)]
pub struct SoftShadowBand {
    pub color: Rgb,
    pub opacity: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub quad: [Pt; 4],
}

#[derive(Clone, Debug)]
pub struct SoftRadialGlow {
    pub cx: f32,
    pub cy: f32,
    pub r: f32,
    pub color: Rgb,
    pub opacity: f32,
}

#[derive(Clone, Debug)]
pub struct SoftStrokeRibbon {
    pub spine: Vec<Pt>,
    pub is_quad: bool,
    pub color: Rgb,
    pub width_outer: f32,
    pub inner_ratio: f32, // e.g. 0.14 for core, 0.22 for highlight
    pub total_opacity: f32,
    pub n_passes: usize,
}

/// Deterministic edge-tapered concentric ribbon pass opacities whose cumulative
/// composite equals `total_opacity` while softening the outermost stroke edge!
/// Shared verbatim between `eval_nested_ribbon_alpha` and `svg_writer::write_nested_ribbon`.
pub fn ribbon_pass_opacities(n_passes: usize, total_opacity: f32) -> Vec<f32> {
    if n_passes == 0 {
        return Vec::new();
    }
    let tot = total_opacity.clamp(0.0, 0.96);
    if n_passes == 1 {
        return vec![tot];
    }
    let mut weights = Vec::with_capacity(n_passes);
    let mut w_sum = 0.0f32;
    for i in 0..n_passes {
        let t = (i + 1) as f32 / n_passes as f32;
        // Soft linear ramp on outer half, constant plateau inside -> gentle outer feathering
        // with smooth inner volume (zero sharp step cliffs!).
        let w = (0.18 + 0.82 * (t * 1.8).min(1.0)).max(0.05);
        weights.push(w);
        w_sum += w;
    }
    let log_rem = (1.0 - tot).max(1e-4).ln();
    weights
        .into_iter()
        .map(|w| (1.0 - (log_rem * (w / w_sum)).exp()).clamp(0.0, 0.96))
        .collect()
}

/// Pure SVG 1.1 native curved-tube layered material group clipped to exact `BoundaryGraph` silhouette.
#[derive(Clone, Debug)]
pub struct LayeredTubeGroup {
    pub id: usize,
    pub region_ids: Vec<usize>,
    pub clip_loops: Vec<Vec<ChainRef>>,
    pub base_body_color: Rgb,
    pub volume_ribbon: SoftStrokeRibbon,
    pub end_glows: Vec<SoftRadialGlow>,
    pub shadow_bands: Vec<SoftShadowBand>,
    pub highlight_ribbon: Option<SoftStrokeRibbon>,
}

#[derive(Default, Clone, Debug)]
pub struct MaterialV26Output {
    pub stats: MaterialV26Stats,
    pub unified_groups: Vec<UnifiedFieldGroup>,
    pub tube_groups: Vec<LayeredTubeGroup>,
    pub suppressed_regions: BTreeSet<usize>,
}

// ---------------------------------------------------------------------------
// Perceptual Color Math (OKLab — winner in V26-B 4-colorspace benchmark!)
// ---------------------------------------------------------------------------

#[inline]
fn srgb_to_lin_ch(v: f32) -> f32 {
    let c = (v / 255.0).clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn rgb_to_oklab(c: [f32; 3]) -> [f32; 3] {
    let r = srgb_to_lin_ch(c[0]);
    let g = srgb_to_lin_ch(c[1]);
    let b = srgb_to_lin_ch(c[2]);
    let l = (0.41222147 * r + 0.53633254 * g + 0.05144599 * b).max(0.0).cbrt();
    let m = (0.21190350 * r + 0.68069955 * g + 0.10739696 * b).max(0.0).cbrt();
    let s = (0.08830246 * r + 0.28171884 * g + 0.62997870 * b).max(0.0).cbrt();
    [
        0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
        1.97799850 * l - 2.42859221 * m + 0.45059371 * s,
        0.02590404 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}

#[inline]
pub fn oklab_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let la = rgb_to_oklab(a);
    let lb = rgb_to_oklab(b);
    let dl = la[0] - lb[0];
    let da = la[1] - lb[1];
    let db = la[2] - lb[2];
    (dl * dl + da * da + db * db).sqrt()
}

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    ((dr * dr + dg * dg + db * db) / 3.0).sqrt()
}

#[inline]
fn rgb_to_hsv(c: [f32; 3]) -> (f32, f32, f32) {
    let r = c[0] / 255.0;
    let g = c[1] / 255.0;
    let b = c[2] / 255.0;
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let s = if mx > 1e-4 { d / mx } else { 0.0 };
    let h = if d < 1e-5 {
        0.0
    } else if (mx - r).abs() < 1e-5 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (mx - g).abs() < 1e-5 {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h, s, mx)
}

#[inline]
fn hue_dist_deg(h1: f32, h2: f32) -> f32 {
    let d = (h1 - h2).abs() % 360.0;
    d.min(360.0 - d)
}

#[inline]
fn blend_srgb(bg: [f32; 3], fg: [f32; 3], a: f32) -> [f32; 3] {
    let ac = a.clamp(0.0, 1.0);
    [
        bg[0] * (1.0 - ac) + fg[0] * ac,
        bg[1] * (1.0 - ac) + fg[1] * ac,
        bg[2] * (1.0 - ac) + fg[2] * ac,
    ]
}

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

fn build_pure_label_1x(seg: &SegmentationResult, w1: usize, h1: usize, scale: usize) -> Vec<i32> {
    let s = scale.max(1);
    let w2 = seg.w2;
    let mut out = vec![-1i32; w1 * h1];
    for y in 0..h1 {
        let y2 = y * s;
        for x in 0..w1 {
            let x2 = x * s;
            let rid0 = seg.labels[y2 * w2 + x2];
            if rid0 < 0 {
                continue;
            }
            let mut same = true;
            'c: for dy in 0..s {
                let row = (y2 + dy) * w2;
                for dx in 0..s {
                    if seg.labels[row + x2 + dx] != rid0 {
                        same = false;
                        break 'c;
                    }
                }
            }
            if same {
                out[y * w1 + x] = rid0;
            }
        }
    }
    out
}

fn collect_eroded_1x(
    pure_lbl: &[i32],
    orig_1x: &[[f32; 3]],
    w1: usize,
    h1: usize,
    n_reg: usize,
) -> (Vec<Vec<(f32, f32, [f32; 3])>>, Vec<Vec<(f32, f32, [f32; 3])>>) {
    let mut pure = vec![Vec::new(); n_reg];
    let mut eroded = vec![Vec::new(); n_reg];
    for y in 0..h1 {
        for x in 0..w1 {
            let rid = pure_lbl[y * w1 + x];
            if rid < 0 || (rid as usize) >= n_reg {
                continue;
            }
            let ru = rid as usize;
            let item = (x as f32 + 0.5, y as f32 + 0.5, orig_1x[y * w1 + x]);
            pure[ru].push(item);
            if x > 0
                && y > 0
                && x + 1 < w1
                && y + 1 < h1
                && pure_lbl[y * w1 + (x - 1)] == rid
                && pure_lbl[y * w1 + (x + 1)] == rid
                && pure_lbl[(y - 1) * w1 + x] == rid
                && pure_lbl[(y + 1) * w1 + x] == rid
            {
                eroded[ru].push(item);
            }
        }
    }
    (pure, eroded)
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
    cx: f32,
    cy: f32,
    fx: f32,
    fy: f32,
    r: f32,
    sy: f32,
    ang_deg: f32,
) -> f32 {
    let inv_sy = 1.0 / sy.max(0.12);
    let dx_p = x - cx;
    let dy_p = y - cy;
    let (xg, yg) = if ang_deg.abs() > 0.1 {
        let rad = ang_deg.to_radians();
        let (ca, sa) = (rad.cos(), rad.sin());
        (cx + ca * dx_p + sa * dy_p, cy + (-sa * dx_p + ca * dy_p) * inv_sy)
    } else {
        (x, cy + dy_p * inv_sy)
    };
    let vx = cx - fx;
    let vy = cy - fy;
    let rr = r.max(1e-3);
    if vx.abs() > 1e-3 || vy.abs() > 1e-3 {
        let a_coef = (rr * rr - (vx * vx + vy * vy)).max(1e-4);
        let dx = xg - fx;
        let dy = yg - fy;
        let b_coef = dx * vx + dy * vy;
        let c_coef = dx * dx + dy * dy;
        let disc = (b_coef * b_coef + a_coef * c_coef).max(0.0).sqrt();
        ((-b_coef + disc) / a_coef).clamp(0.0, 1.0)
    } else {
        let d = ((xg - cx).powi(2) + (yg - cy).powi(2)).sqrt();
        (d / rr).clamp(0.0, 1.0)
    }
}

fn eval_paint_t_at(paint: &Paint, x: f32, y: f32) -> f32 {
    match paint {
        Paint::Solid(_) => 0.0,
        Paint::LinearGradient { x1, y1, x2, y2, .. } => eval_linear_t(x, y, *x1, *y1, *x2, *y2),
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, .. } => {
            eval_radial_t(x, y, *cx, *cy, *fx, *fy, *r, *sy, *angle_deg)
        }
    }
}

fn eval_paint_samples_rmse(paint: &Paint, samples: &[(f32, f32, [f32; 3])]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sse = 0.0f64;
    for &(x, y, rgb) in samples {
        let p = eval_paint_at(paint, x as f64, y as f64);
        let dr = rgb[0] as f64 - p[0];
        let dg = rgb[1] as f64 - p[1];
        let db = rgb[2] as f64 - p[2];
        sse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    (sse / samples.len() as f64).sqrt() as f32
}

fn eval_paint_samples_trimmed_rmse(paint: &Paint, samples: &[(f32, f32, [f32; 3])], keep_frac: f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut errs: Vec<f32> = Vec::with_capacity(samples.len());
    for &(x, y, rgb) in samples {
        let p = eval_paint_at(paint, x as f64, y as f64);
        let dr = rgb[0] as f64 - p[0];
        let dg = rgb[1] as f64 - p[1];
        let db = rgb[2] as f64 - p[2];
        errs.push(((dr * dr + dg * dg + db * db) / 3.0) as f32);
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let keep = ((errs.len() as f32 * keep_frac).round() as usize).clamp(1, errs.len());
    let sum: f64 = errs[..keep].iter().map(|&v| v as f64).sum();
    (sum / keep as f64).sqrt() as f32
}

fn paint_with_stops(paint: &Paint, stops: Vec<GradientStop>) -> Paint {
    match paint {
        Paint::Solid(c) => Paint::Solid(*c),
        Paint::LinearGradient { x1, y1, x2, y2, .. } => Paint::LinearGradient {
            x1: *x1, y1: *y1, x2: *x2, y2: *y2, stops,
        },
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, .. } => Paint::RadialGradient {
            cx: *cx, cy: *cy, fx: *fx, fy: *fy, r: *r, sy: *sy, angle_deg: *angle_deg, stops,
        },
    }
}

// ---------------------------------------------------------------------------
// Stage 1 — V26-B: Poisoned Stop Spike & AA Boundary Flare Suppression
// ---------------------------------------------------------------------------

fn color_reversal_score(c_prev: [f32; 3], c_cur: [f32; 3], c_next: [f32; 3]) -> f32 {
    let mut best = 0.0f32;
    for ch in 0..3 {
        let d1 = c_cur[ch] - c_prev[ch];
        let d2 = c_cur[ch] - c_next[ch];
        if d1 * d2 > 0.0 {
            best = best.max(d1.abs().min(d2.abs()));
        }
    }
    best
}

fn is_boundary_flare(c_end: [f32; 3], c_adj: [f32; 3], c_in: [f32; 3]) -> f32 {
    let mut flare = 0.0f32;
    for ch in 0..3 {
        let trend = c_adj[ch] - c_in[ch];
        let tip = c_end[ch] - c_adj[ch];
        if trend * tip < 0.0 && tip.abs() >= 10.0 {
            flare = flare.max(tip.abs());
        }
    }
    flare
}

pub fn suppress_bad_stops_v26(
    seg: &mut SegmentationResult,
    eroded_by_reg: &[Vec<(f32, f32, [f32; 3])>],
    pure_by_reg: &[Vec<(f32, f32, [f32; 3])>],
    stats: &mut MaterialV26Stats,
) {
    for rid in 0..seg.regions.len() {
        let paint = seg.regions[rid].paint.clone();
        let stops = match &paint {
            Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
            Paint::Solid(_) => continue,
        };
        if stops.len() < 3 {
            continue;
        }
        let use_trim = eroded_by_reg[rid].len() < 12;
        let eval_pts = if !use_trim {
            &eroded_by_reg[rid]
        } else if pure_by_reg[rid].len() >= 10 {
            &pure_by_reg[rid]
        } else {
            continue;
        };

        let mut cur_stops = stops.clone();
        let mut changed = false;

        // Pass A: Remove narrow non-monotonic spikes from interior shading.
        let mut idx = 1;
        while idx + 1 < cur_stops.len() && cur_stops.len() >= 3 {
            let p0 = &cur_stops[idx - 1];
            let p1 = &cur_stops[idx];
            let p2 = &cur_stops[idx + 1];
            let c0 = [p0.color.r as f32, p0.color.g as f32, p0.color.b as f32];
            let c1 = [p1.color.r as f32, p1.color.g as f32, p1.color.b as f32];
            let c2 = [p2.color.r as f32, p2.color.g as f32, p2.color.b as f32];
            let rev = color_reversal_score(c0, c1, c2);
            let span = (p2.offset - p0.offset).max(1e-5);
            let u = ((p1.offset - p0.offset) / span).clamp(0.0, 1.0);
            let interp = [
                c0[0] + u * (c2[0] - c0[0]),
                c0[1] + u * (c2[1] - c0[1]),
                c0[2] + u * (c2[2] - c0[2]),
            ];
            let dev = (c1[0] - interp[0])
                .abs()
                .max((c1[1] - interp[1]).abs())
                .max((c1[2] - interp[2]).abs());

            if (span <= 0.25 && rev >= 12.0 && dev >= 18.0) || (rev >= 26.0 && dev >= 32.0) {
                let old_p = paint_with_stops(&paint, cur_stops.clone());
                let old_e = if use_trim {
                    eval_paint_samples_trimmed_rmse(&old_p, eval_pts, 0.85)
                } else {
                    eval_paint_samples_rmse(&old_p, eval_pts)
                };
                let mut cand = cur_stops.clone();
                cand.remove(idx);
                let cand_p = paint_with_stops(&paint, cand.clone());
                let new_e = if use_trim {
                    eval_paint_samples_trimmed_rmse(&cand_p, eval_pts, 0.85)
                } else {
                    eval_paint_samples_rmse(&cand_p, eval_pts)
                };
                let near_cnt = eval_pts
                    .iter()
                    .filter(|&&(x, y, _)| {
                        let t = eval_paint_t_at(&paint, x, y);
                        t >= p0.offset + (p1.offset - p0.offset) * 0.5
                            && t <= p1.offset + (p2.offset - p1.offset) * 0.5
                    })
                    .count();
                let extreme_isolated = span <= 0.18
                    && rev >= 32.0
                    && dev >= 40.0
                    && near_cnt <= (eval_pts.len() / 8).max(4);
                if extreme_isolated || new_e <= old_e + 0.55 {
                    cur_stops = cand;
                    stats.spike_stops_fixed += 1;
                    changed = true;
                    continue;
                }
            }
            idx += 1;
        }

        // Pass B: Suppress AA-bleed boundary flares at t=0 and t=1
        for is_end in [true, false] {
            if cur_stops.len() < 3 {
                break;
            }
            let n = cur_stops.len();
            let (i_end, i_adj, i_in) = if is_end { (n - 1, n - 2, n - 3) } else { (0, 1, 2) };
            let dt = (cur_stops[i_end].offset - cur_stops[i_adj].offset).abs();
            let c_end = [cur_stops[i_end].color.r as f32, cur_stops[i_end].color.g as f32, cur_stops[i_end].color.b as f32];
            let c_adj = [cur_stops[i_adj].color.r as f32, cur_stops[i_adj].color.g as f32, cur_stops[i_adj].color.b as f32];
            let c_in = [cur_stops[i_in].color.r as f32, cur_stops[i_in].color.g as f32, cur_stops[i_in].color.b as f32];
            let flare = is_boundary_flare(c_end, c_adj, c_in);
            let jump = (c_end[0] - c_adj[0]).abs().max((c_end[1] - c_adj[1]).abs()).max((c_end[2] - c_adj[2]).abs());
            let edge_t = cur_stops[i_adj].offset;
            let edge_cnt = eval_pts
                .iter()
                .filter(|&&(x, y, _)| {
                    let t = eval_paint_t_at(&paint, x, y);
                    if is_end { t >= edge_t + dt * 0.25 } else { t <= edge_t - dt * 0.25 }
                })
                .count();
            let edge_frac = edge_cnt as f32 / eval_pts.len().max(1) as f32;
            if dt <= 0.22 && ((flare >= 12.0 && edge_frac <= 0.25) || (dt <= 0.12 && jump >= 22.0 && edge_frac <= 0.16)) {
                let old_p = paint_with_stops(&paint, cur_stops.clone());
                let old_e = eval_paint_samples_rmse(&old_p, eval_pts);
                let mut cand = cur_stops.clone();
                let din = (cur_stops[i_adj].offset - cur_stops[i_in].offset).abs().max(0.05);
                let step = (dt / din).min(0.45);
                let mut nc = c_adj;
                for ch in 0..3 {
                    let trend = c_adj[ch] - c_in[ch];
                    nc[ch] = if trend.abs() < 3.0 {
                        c_adj[ch]
                    } else {
                        (c_adj[ch] + trend * step).clamp(0.0, 255.0)
                    };
                }
                cand[i_end].color = Rgb::from_f32(nc[0], nc[1], nc[2]);
                let cand_p = paint_with_stops(&paint, cand.clone());
                let new_e = eval_paint_samples_rmse(&cand_p, eval_pts);
                if new_e <= old_e + 0.35 {
                    cur_stops = cand;
                    stats.flare_stops_fixed += 1;
                    changed = true;
                }
            }
        }

        // Pass C (V32): Prune micro-jitter duplicate stops & gentle non-monotonic banding ripples
        // ONLY when true 1x interior RMSE stays within tight tolerance (0.12 RGB).
        let mut idx_c = 1;
        while idx_c + 1 < cur_stops.len() && cur_stops.len() >= 4 {
            let p0 = &cur_stops[idx_c - 1];
            let p1 = &cur_stops[idx_c];
            let p2 = &cur_stops[idx_c + 1];
            let c0 = [p0.color.r as f32, p0.color.g as f32, p0.color.b as f32];
            let c1 = [p1.color.r as f32, p1.color.g as f32, p1.color.b as f32];
            let c2 = [p2.color.r as f32, p2.color.g as f32, p2.color.b as f32];
            let dt_prev = (p1.offset - p0.offset).abs();
            let dt_next = (p2.offset - p1.offset).abs();
            let d_prev = rgb_dist(c0, c1);
            let d_next = rgb_dist(c1, c2);
            let span = (p2.offset - p0.offset).max(1e-5);
            let u = ((p1.offset - p0.offset) / span).clamp(0.0, 1.0);
            let interp = [
                c0[0] + u * (c2[0] - c0[0]),
                c0[1] + u * (c2[1] - c0[1]),
                c0[2] + u * (c2[2] - c0[2]),
            ];
            let dev = rgb_dist(c1, interp);
            let rev = color_reversal_score(c0, c1, c2);
            let micro_dup = (dt_prev <= 0.045 && d_prev <= 4.5) || (dt_next <= 0.045 && d_next <= 4.5);
            let gentle_ripple = span <= 0.30 && rev >= 6.0 && dev >= 4.0 && dev <= 22.0;
            let flat_collinear = dev <= 2.2;
            if micro_dup || gentle_ripple || flat_collinear {
                let old_p = paint_with_stops(&paint, cur_stops.clone());
                let old_e = if use_trim {
                    eval_paint_samples_trimmed_rmse(&old_p, eval_pts, 0.85)
                } else {
                    eval_paint_samples_rmse(&old_p, eval_pts)
                };
                let mut cand = cur_stops.clone();
                cand.remove(idx_c);
                let cand_p = paint_with_stops(&paint, cand.clone());
                let new_e = if use_trim {
                    eval_paint_samples_trimmed_rmse(&cand_p, eval_pts, 0.85)
                } else {
                    eval_paint_samples_rmse(&cand_p, eval_pts)
                };
                if new_e <= old_e + 0.12 {
                    cur_stops = cand;
                    stats.ripple_stops_smoothed += 1;
                    changed = true;
                    continue;
                }
            }
            idx_c += 1;
        }

        if changed {
            seg.regions[rid].paint = paint_with_stops(&paint, cur_stops);
        }
    }
}

// ---------------------------------------------------------------------------
// Union Loop Extraction (cancels interior shared half-edges -> zero seam!)
// ---------------------------------------------------------------------------

fn build_union_loops(region_ids: &[usize], graph: &BoundaryGraph) -> Vec<Vec<ChainRef>> {
    let reg_set: BTreeSet<usize> = region_ids.iter().copied().collect();
    let mut directed_counts: BTreeMap<(usize, bool), i32> = BTreeMap::new();
    for face in &graph.faces {
        if !reg_set.contains(&face.region_id) {
            continue;
        }
        for fl in &face.loops {
            for cref in &fl.chains {
                let opp = (cref.chain_id, !cref.forward);
                if let Some(c) = directed_counts.get_mut(&opp) {
                    *c -= 1;
                    if *c == 0 {
                        directed_counts.remove(&opp);
                    }
                } else {
                    *directed_counts.entry((cref.chain_id, cref.forward)).or_insert(0) += 1;
                }
            }
        }
    }
    let mut remaining: Vec<ChainRef> = Vec::new();
    for ((cid, fwd), cnt) in directed_counts {
        for _ in 0..cnt {
            remaining.push(ChainRef { chain_id: cid, forward: fwd });
        }
    }
    if remaining.is_empty() {
        return Vec::new();
    }
    let start_end = |cr: ChainRef| -> ((i32, i32), (i32, i32)) {
        let pts = &graph.chains[cr.chain_id].pts;
        let p0 = pts.first().unwrap();
        let p1 = pts.last().unwrap();
        if cr.forward {
            ((p0.x, p0.y), (p1.x, p1.y))
        } else {
            ((p1.x, p1.y), (p0.x, p0.y))
        }
    };
    let mut by_start: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, &cr) in remaining.iter().enumerate() {
        let (s, _) = start_end(cr);
        by_start.entry(s).or_default().push(i);
    }
    let mut used = vec![false; remaining.len()];
    let mut loops = Vec::new();
    for i in 0..remaining.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let cr0 = remaining[i];
        let (loop_start, mut cur_end) = start_end(cr0);
        let mut lp = vec![cr0];
        if graph.chains[cr0.chain_id].closed || cur_end == loop_start {
            loops.push(lp);
            continue;
        }
        let mut guard = 0usize;
        while cur_end != loop_start && guard < remaining.len() + 4 {
            guard += 1;
            let Some(ni) = by_start.get(&cur_end).and_then(|l| l.iter().copied().find(|&k| !used[k])) else {
                break;
            };
            used[ni] = true;
            let ncr = remaining[ni];
            let (_, nend) = start_end(ncr);
            lp.push(ncr);
            cur_end = nend;
        }
        if cur_end == loop_start {
            loops.push(lp);
        }
    }
    loops
}

fn compute_loop_signed_area(lp: &[ChainRef], graph: &BoundaryGraph) -> f64 {
    let mut sum = 0.0f64;
    for cr in lp {
        let pts = &graph.chains[cr.chain_id].pts;
        if pts.len() < 2 {
            continue;
        }
        if cr.forward {
            for w in pts.windows(2) {
                sum += w[0].x as f64 * w[1].y as f64 - w[1].x as f64 * w[0].y as f64;
            }
        } else {
            for w in pts.windows(2).rev() {
                sum += w[1].x as f64 * w[0].y as f64 - w[0].x as f64 * w[1].y as f64;
            }
        }
    }
    0.5 * sum
}

// ---------------------------------------------------------------------------
// OKLab-Weighted Multi-Stop Linear & Rotated Elliptical Gradient Fitting
// ---------------------------------------------------------------------------

fn dp_select_stops_oklab(pts: &[(f32, [f32; 3])], max_stops: usize, min_gap: f32) -> Vec<GradientStop> {
    let mut keep = vec![0usize, pts.len() - 1];
    while keep.len() < max_stops && keep.len() < pts.len() {
        keep.sort_unstable();
        let mut best_k = None;
        let mut best_e = 0.012f32; // OKLab perceptual threshold (~2.2 RGB equivalent!)
        for w in keep.windows(2) {
            let (i0, i1) = (w[0], w[1]);
            let (t0, c0) = pts[i0];
            let (t1, c1) = pts[i1];
            let d = (t1 - t0).max(1e-5);
            for k in (i0 + 1)..i1 {
                let (tk, ck) = pts[k];
                if tk - t0 < min_gap || t1 - tk < min_gap {
                    continue;
                }
                let u = (tk - t0) / d;
                let pred = [
                    c0[0] + u * (c1[0] - c0[0]),
                    c0[1] + u * (c1[1] - c0[1]),
                    c0[2] + u * (c1[2] - c0[2]),
                ];
                let e = oklab_dist(ck, pred);
                if e > best_e {
                    best_e = e;
                    best_k = Some(k);
                }
            }
        }
        if let Some(k) = best_k {
            keep.push(k);
        } else {
            break;
        }
    }
    keep.sort_unstable();
    keep.into_iter()
        .map(|k| GradientStop {
            offset: pts[k].0.clamp(0.0, 1.0),
            color: Rgb::from_f32(pts[k].1[0], pts[k].1[1], pts[k].1[2]),
        })
        .collect()
}

fn fit_linear_oklab(samples: &[(f32, f32, [f32; 3])], theta: f32, max_stops: usize) -> Option<(Paint, f32)> {
    if samples.len() < 12 {
        return None;
    }
    let (ux, uy) = (theta.cos(), theta.sin());
    let (mut s_min, mut s_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(x, y, _) in samples {
        let s = x * ux + y * uy;
        if s < s_min { s_min = s; }
        if s > s_max { s_max = s; }
    }
    let span = (s_max - s_min).max(1.0);
    let nb = 16usize;
    let mut bins: Vec<Vec<[f32; 3]>> = vec![Vec::new(); nb];
    let mut ts_sum = vec![0.0f64; nb];
    for &(x, y, rgb) in samples {
        let t = ((x * ux + y * uy - s_min) / span).clamp(0.0, 0.9999);
        let bi = (t * nb as f32) as usize;
        bins[bi].push(rgb);
        ts_sum[bi] += t as f64;
    }
    let mut pts: Vec<(f32, [f32; 3])> = Vec::new();
    for bi in 0..nb {
        let b = &bins[bi];
        if b.is_empty() { continue; }
        let mut rs: Vec<f32> = b.iter().map(|c| c[0]).collect();
        let mut gs: Vec<f32> = b.iter().map(|c| c[1]).collect();
        let mut bs: Vec<f32> = b.iter().map(|c| c[2]).collect();
        rs.sort_by(|a, b| a.total_cmp(b));
        gs.sort_by(|a, b| a.total_cmp(b));
        bs.sort_by(|a, b| a.total_cmp(b));
        let m = rs.len() / 2;
        pts.push(((ts_sum[bi] / b.len() as f64) as f32, [rs[m], gs[m], bs[m]]));
    }
    if pts.len() < 2 {
        return None;
    }
    pts.first_mut().unwrap().0 = 0.0;
    pts.last_mut().unwrap().0 = 1.0;
    let stops = dp_select_stops_oklab(&pts, max_stops, 0.08);
    let (mut mx, mut my) = (0.0f32, 0.0f32);
    for &(x, y, _) in samples {
        mx += x;
        my += y;
    }
    mx /= samples.len() as f32;
    my /= samples.len() as f32;
    let s_mid = mx * ux + my * uy;
    let p = Paint::LinearGradient {
        x1: mx + (s_min - s_mid) * ux,
        y1: my + (s_min - s_mid) * uy,
        x2: mx + (s_max - s_mid) * ux,
        y2: my + (s_max - s_mid) * uy,
        stops,
    };
    let e = eval_paint_samples_rmse(&p, samples);
    Some((p, e))
}

fn fit_best_linear_oklab(samples: &[(f32, f32, [f32; 3])], max_stops: usize) -> Option<(Paint, f32)> {
    let n = samples.len() as f64;
    if samples.len() < 12 {
        return None;
    }
    let (mut mx, mut my, mut ml) = (0.0, 0.0, 0.0);
    for &(x, y, rgb) in samples {
        mx += x as f64;
        my += y as f64;
        ml += luma(rgb) as f64;
    }
    mx /= n; my /= n; ml /= n;
    let (mut sxx, mut syy, mut sxy, mut sxl, mut syl) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y, rgb) in samples {
        let (dx, dy, dl) = (x as f64 - mx, y as f64 - my, luma(rgb) as f64 - ml);
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
        sxl += dx * dl; syl += dy * dl;
    }
    let mut cands = Vec::new();
    let det = sxx * syy - sxy * sxy;
    if det.abs() > 1e-4 {
        let gx = (syy * sxl - sxy * syl) / det;
        let gy = (sxx * syl - sxy * sxl) / det;
        if gx.abs() + gy.abs() > 1e-5 {
            cands.push(gy.atan2(gx) as f32);
        }
    }
    for k in 0..8 {
        cands.push((k as f32) * std::f32::consts::PI / 8.0);
    }
    let mut best: Option<(Paint, f32)> = None;
    for ang in cands {
        if let Some((p, r)) = fit_linear_oklab(samples, ang, max_stops) {
            if best.as_ref().map_or(true, |b| r < b.1) {
                best = Some((p, r));
            }
        }
    }
    best
}

fn fit_best_radial_oklab(samples: &[(f32, f32, [f32; 3])], max_stops: usize) -> Option<(Paint, f32)> {
    if samples.len() < 24 {
        return None;
    }
    let n = samples.len() as f32;
    let (mut mx, mut my) = (0.0f32, 0.0f32);
    let mut lumas: Vec<f32> = samples.iter().map(|v| luma(v.2)).collect();
    lumas.sort_by(|a, b| a.total_cmp(b));
    let l_hi = lumas[(lumas.len() * 82) / 100];
    let (mut hx, mut hy, mut hc) = (0.0f32, 0.0f32, 0usize);
    for &(x, y, rgb) in samples {
        mx += x; my += y;
        if luma(rgb) >= l_hi { hx += x; hy += y; hc += 1; }
    }
    mx /= n; my /= n;
    if hc > 0 { hx /= hc as f32; hy /= hc as f32; } else { hx = mx; hy = my; }
    let (mut sxx, mut syy, mut sxy, mut max_d) = (0.0f32, 0.0f32, 0.0f32, 2.0f32);
    for &(x, y, _) in samples {
        let (dx, dy) = (x - mx, y - my);
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
        let d = (dx * dx + dy * dy).sqrt();
        if d > max_d { max_d = d; }
    }
    sxx /= n; syy /= n; sxy /= n;
    let ang_pca = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let disc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy).sqrt();
    let l1 = (0.5 * (sxx + syy + disc)).max(1.0);
    let l2 = (0.5 * (sxx + syy - disc)).max(1.0);
    let sy_pca = (l2 / l1).sqrt().clamp(0.32, 1.0);
    let r_pca = (l1.sqrt() * 2.1).max(3.0);

    let seeds = [
        (mx, my, mx, my, max_d * 1.02, 1.0f32, 0.0f32),
        (mx, my, hx, hy, max_d * 1.05, 1.0f32, 0.0f32),
        (mx, my, mx, my, r_pca, sy_pca, ang_pca.to_degrees()),
        (mx, my, hx, hy, r_pca, sy_pca, ang_pca.to_degrees()),
    ];
    let mut best: Option<(Paint, f32)> = None;
    for (cx, cy, fx_u, fy_u, r, sy, ang_deg) in seeds {
        let inv_sy = 1.0 / sy.max(0.15);
        let (dx, dy) = (fx_u - cx, fy_u - cy);
        let (mut fx, mut fy) = if ang_deg.abs() > 0.1 {
            let rad = ang_deg.to_radians();
            let (ca, sa) = (rad.cos(), rad.sin());
            (cx + ca * dx + sa * dy, cy + (-sa * dx + ca * dy) * inv_sy)
        } else {
            (fx_u, cy + dy * inv_sy)
        };
        let fd = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
        if fd > r * 0.80 && fd > 1e-4 {
            let sc = r * 0.80 / fd;
            fx = cx + (fx - cx) * sc;
            fy = cy + (fy - cy) * sc;
        }
        let nb = 12usize;
        let mut bins: Vec<Vec<[f32; 3]>> = vec![Vec::new(); nb];
        let mut ts_sum = vec![0.0f64; nb];
        for &(x, y, rgb) in samples {
            let t = eval_radial_t(x, y, cx, cy, fx, fy, r, sy, ang_deg).clamp(0.0, 0.9999);
            let bi = (t * nb as f32) as usize;
            bins[bi].push(rgb);
            ts_sum[bi] += t as f64;
        }
        let mut pts: Vec<(f32, [f32; 3])> = Vec::new();
        for bi in 0..nb {
            let b = &bins[bi];
            if b.is_empty() { continue; }
            let mut rs: Vec<f32> = b.iter().map(|c| c[0]).collect();
            let mut gs: Vec<f32> = b.iter().map(|c| c[1]).collect();
            let mut bs: Vec<f32> = b.iter().map(|c| c[2]).collect();
            rs.sort_by(|a, b| a.total_cmp(b));
            gs.sort_by(|a, b| a.total_cmp(b));
            bs.sort_by(|a, b| a.total_cmp(b));
            let m = rs.len() / 2;
            pts.push(((ts_sum[bi] / b.len() as f64) as f32, [rs[m], gs[m], bs[m]]));
        }
        if pts.len() < 2 { continue; }
        pts.first_mut().unwrap().0 = 0.0;
        pts.last_mut().unwrap().0 = 1.0;
        let stops = dp_select_stops_oklab(&pts, max_stops, 0.09);
        let p = Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg: ang_deg, stops };
        let e = eval_paint_samples_rmse(&p, samples);
        if best.as_ref().map_or(true, |b| e < b.1) {
            best = Some((p, e));
        }
    }
    best
}

fn fit_solid_median(samples: &[(f32, f32, [f32; 3])]) -> (Paint, f32) {
    let mut rs: Vec<f32> = samples.iter().map(|v| v.2[0]).collect();
    let mut gs: Vec<f32> = samples.iter().map(|v| v.2[1]).collect();
    let mut bs: Vec<f32> = samples.iter().map(|v| v.2[2]).collect();
    rs.sort_by(|a, b| a.total_cmp(b));
    gs.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    let m = rs.len() / 2;
    let p = Paint::Solid(Rgb::from_f32(rs[m], gs[m], bs[m]));
    let e = eval_paint_samples_rmse(&p, samples);
    (p, e)
}

fn subsample(pts: &[(f32, f32, [f32; 3])], max_n: usize) -> Vec<(f32, f32, [f32; 3])> {
    if pts.len() <= max_n {
        return pts.to_vec();
    }
    let step = pts.len() as f64 / max_n as f64;
    (0..max_n).map(|i| pts[((i as f64 * step) as usize).min(pts.len() - 1)]).collect()
}

// ---------------------------------------------------------------------------
// Stage 2 — V26-A: 7-Class Boundary Classifier + Unified Continuous Color Fields
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self { Self { parent: (0..n).collect() } }
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.parent[r] != r { r = self.parent[r]; }
        let mut c = x;
        while self.parent[c] != r {
            let p = self.parent[c];
            self.parent[c] = r;
            c = p;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb { return; }
        if ra < rb { self.parent[rb] = ra; } else { self.parent[ra] = rb; }
    }
}

#[derive(Default)]
struct WallObs {
    jumps: Vec<f32>,
    local_grads: Vec<f32>,
    svg_jumps: Vec<f32>,
}

fn classify_boundary(
    ma: [f32; 3],
    mb: [f32; 3],
    mean_jump: f32,
    p75_jump: f32,
    mean_svg_jump: f32,
    med_lgrad: f32,
) -> BoundaryClass {
    let (ha, sa, va) = rgb_to_hsv(ma);
    let (hb, sb, vb) = rgb_to_hsv(mb);
    let d_mean = rgb_dist(ma, mb);
    let hue_d = hue_dist_deg(ha, hb);

    // Preserve independent regions with opposing hues or high solid contrast.
    if d_mean > 38.0 || (sa > 0.16 && sb > 0.16 && hue_d > 38.0) {
        return BoundaryClass::TrueIndependentPartition;
    }
    // High-value desaturated bright patch adjacent to saturated body -> specular highlight boundary
    if (va > 0.80 && sa < 0.28 && sb > 0.22) || (vb > 0.80 && sb < 0.28 && sa > 0.22) {
        return BoundaryClass::GradientHighlight;
    }
    // Same-hue strong luminance drop -> structural shadow / cristae band
    if sa > 0.16 && sb > 0.16 && hue_d <= 34.0 && (va - vb).abs() > 0.14 && p75_jump >= 13.0 {
        return BoundaryClass::StructuralShadow;
    }
    // Tiny low-jump ramp -> AA blend or quantized color banding
    if p75_jump < 10.5 && mean_jump < 8.5 {
        if mean_svg_jump > mean_jump + 2.5 {
            return BoundaryClass::QuantizedBanding;
        }
        return BoundaryClass::ContinuousIllumination;
    }
    // Local slope ratio proves continuous shading rather than hard edge!
    let ratio = mean_jump / med_lgrad.max(1.0);
    if mean_jump < 9.8 && ratio < 1.9 && p75_jump < 13.0 {
        if mean_svg_jump > mean_jump + 2.0 {
            return BoundaryClass::QuantizedBanding;
        }
        return BoundaryClass::ContinuousIllumination;
    }
    if mean_jump < 14.0 && d_mean < 16.0 {
        return BoundaryClass::AABlend;
    }
    if d_mean >= 16.0 && d_mean <= 38.0 && hue_d <= 22.0 && (sa - sb).abs() > 0.14 {
        return BoundaryClass::TransparentOverlay;
    }
    BoundaryClass::TrueIndependentPartition
}

/// V32 P0 Guard (#215): forbid swallowing a RadialGradient sphere/vesicle into a
/// LinearGradient or Solid background, and guard merges of mismatched radial centers/sizes.
fn can_merge_paint_pair(pa: &Paint, pb: &Paint, area_a: usize, area_b: usize) -> bool {
    match (pa, pb) {
        (Paint::RadialGradient { .. }, Paint::RadialGradient { .. }) => {
            let (Paint::RadialGradient { cx: cxa, cy: cya, r: ra, .. },
                 Paint::RadialGradient { cx: cxb, cy: cyb, r: rb, .. }) = (pa, pb) else {
                unreachable!()
            };
            let dist = ((cxa - cxb).powi(2) + (cya - cyb).powi(2)).sqrt();
            let r_max = ra.max(*rb).max(1.0);
            let min_a = area_a.min(area_b) as f64;
            let max_a = area_a.max(area_b).max(1) as f64;
            dist <= 0.35 * r_max && (min_a / max_a) >= 0.35
        }
        (Paint::RadialGradient { .. }, _) | (_, Paint::RadialGradient { .. }) => false,
        _ => true,
    }
}

/// V32 P0 Guard (#215): detect compact low-contrast circular/oval translucent spheres,
/// vesicles, and rounded pores with genuine radial core-to-rim perceptual falloff.
fn is_compact_radial_object(pts: &[(f32, f32, [f32; 3])]) -> bool {
    if pts.len() < 40 {
        return false;
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for &(x, y, _) in pts {
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
        sx += x as f64;
        sy += y as f64;
    }
    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    let aspect = bw.max(bh) / bw.min(bh);
    if aspect > 1.85 {
        return false;
    }
    let cx = (sx / pts.len() as f64) as f32;
    let cy = (sy / pts.len() as f64) as f32;
    let r_est = 0.5 * bw.max(bh);
    if r_est < 4.0 {
        return false;
    }
    let mut core_sum = [0.0f64; 3];
    let mut rim_sum = [0.0f64; 3];
    let (mut core_n, mut rim_n) = (0usize, 0usize);
    for &(x, y, rgb) in pts {
        let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() / r_est;
        if d <= 0.45 {
            for c in 0..3 { core_sum[c] += rgb[c] as f64; }
            core_n += 1;
        } else if d >= 0.72 {
            for c in 0..3 { rim_sum[c] += rgb[c] as f64; }
            rim_n += 1;
        }
    }
    if core_n < 6 || rim_n < 8 {
        return false;
    }
    let core_rgb = [
        (core_sum[0] / core_n as f64) as f32,
        (core_sum[1] / core_n as f64) as f32,
        (core_sum[2] / core_n as f64) as f32,
    ];
    let rim_rgb = [
        (rim_sum[0] / rim_n as f64) as f32,
        (rim_sum[1] / rim_n as f64) as f32,
        (rim_sum[2] / rim_n as f64) as f32,
    ];
    oklab_dist(core_rgb, rim_rgb) >= 0.015
}

pub fn unify_color_fields_v26(
    seg: &mut SegmentationResult,
    graph: &BoundaryGraph,
    orig_1x: &[[f32; 3]],
    pure_lbl: &[i32],
    eroded_by_reg: &[Vec<(f32, f32, [f32; 3])>],
    pure_by_reg: &[Vec<(f32, f32, [f32; 3])>],
    w1: usize,
    h1: usize,
    out: &mut MaterialV26Output,
) {
    let n_reg = seg.regions.len();
    let mut walls: BTreeMap<(usize, usize), WallObs> = BTreeMap::new();

    for y in 1..h1.saturating_sub(1) {
        for x in 1..w1.saturating_sub(1) {
            let ra = pure_lbl[y * w1 + x];
            if ra < 0 || (ra as usize) >= n_reg { continue; }
            let rau = ra as usize;
            if out.suppressed_regions.contains(&rau) || seg.regions[rau].is_thin || seg.regions[rau].touches_border {
                continue;
            }
            let ca = orig_1x[y * w1 + x];
            let pa = eval_paint_at(&seg.regions[rau].paint, x as f64 + 0.5, y as f64 + 0.5);
            let pa_f = [pa[0] as f32, pa[1] as f32, pa[2] as f32];
            for (nx, ny, bx, by, ax, ay) in [(x + 1, y, x + 2, y, x - 1, y), (x, y + 1, x, y + 2, x, y - 1)] {
                if nx >= w1 || ny >= h1 { continue; }
                let rb = pure_lbl[ny * w1 + nx];
                if rb < 0 || rb == ra || (rb as usize) >= n_reg { continue; }
                let rbu = rb as usize;
                if out.suppressed_regions.contains(&rbu) || seg.regions[rbu].is_thin || seg.regions[rbu].touches_border {
                    continue;
                }
                let cb = orig_1x[ny * w1 + nx];
                let pb = eval_paint_at(&seg.regions[rbu].paint, nx as f64 + 0.5, ny as f64 + 0.5);
                let pb_f = [pb[0] as f32, pb[1] as f32, pb[2] as f32];
                let key = if rau < rbu { (rau, rbu) } else { (rbu, rau) };
                let e = walls.entry(key).or_default();
                e.jumps.push(rgb_dist(ca, cb));
                e.svg_jumps.push(rgb_dist(pa_f, pb_f));
                let mut lg = 0.0f32;
                let mut lc = 0.0f32;
                if ax < w1 && ay < h1 && pure_lbl[ay * w1 + ax] == ra {
                    lg += rgb_dist(ca, orig_1x[ay * w1 + ax]);
                    lc += 1.0;
                }
                if bx < w1 && by < h1 && pure_lbl[by * w1 + bx] == rb {
                    lg += rgb_dist(cb, orig_1x[by * w1 + bx]);
                    lc += 1.0;
                }
                if lc > 0.0 {
                    e.local_grads.push(lg / lc);
                }
            }
        }
    }

    let mut uf = UnionFind::new(n_reg);
    let mut dissolved_edges: Vec<(usize, usize, f32)> = Vec::new();
    for ((ra, rb), mut st) in walls {
        if st.jumps.len() < 4 { continue; }
        st.jumps.sort_by(|a, b| a.total_cmp(b));
        st.svg_jumps.sort_by(|a, b| a.total_cmp(b));
        let nj = st.jumps.len();
        let mean_jump = st.jumps.iter().sum::<f32>() / nj as f32;
        let p75_jump = st.jumps[(nj * 3) / 4];
        let mean_svg_jump = st.svg_jumps.iter().sum::<f32>() / nj as f32;
        let med_lgrad = if st.local_grads.is_empty() {
            1.5
        } else {
            st.local_grads.sort_by(|a, b| a.total_cmp(b));
            st.local_grads[st.local_grads.len() / 2].max(1.0)
        };
        let ma = [seg.regions[ra].mean_rgb.r as f32, seg.regions[ra].mean_rgb.g as f32, seg.regions[ra].mean_rgb.b as f32];
        let mb = [seg.regions[rb].mean_rgb.r as f32, seg.regions[rb].mean_rgb.g as f32, seg.regions[rb].mean_rgb.b as f32];
        let cls = classify_boundary(ma, mb, mean_jump, p75_jump, mean_svg_jump, med_lgrad);
        match cls {
            BoundaryClass::TrueIndependentPartition => out.stats.bnd_true_partition += 1,
            BoundaryClass::ContinuousIllumination => out.stats.bnd_continuous_illum += 1,
            BoundaryClass::QuantizedBanding => out.stats.bnd_quantized_band += 1,
            BoundaryClass::AABlend => out.stats.bnd_aa_blend += 1,
            BoundaryClass::TransparentOverlay => out.stats.bnd_transparent += 1,
            BoundaryClass::GradientHighlight => out.stats.bnd_highlight += 1,
            BoundaryClass::StructuralShadow => out.stats.bnd_shadow += 1,
        }
        if matches!(cls, BoundaryClass::ContinuousIllumination | BoundaryClass::QuantizedBanding)
            && pure_by_reg[ra].len() >= 16
            && pure_by_reg[rb].len() >= 16
        {
            if !can_merge_paint_pair(
                &seg.regions[ra].paint,
                &seg.regions[rb].paint,
                pure_by_reg[ra].len(),
                pure_by_reg[rb].len(),
            ) {
                out.stats.field_merges_blocked_radial += 1;
                continue;
            }
            let a_compact = is_compact_radial_object(&pure_by_reg[ra]);
            let b_compact = is_compact_radial_object(&pure_by_reg[rb]);
            if a_compact || b_compact {
                let ratio = pure_by_reg[ra].len().min(pure_by_reg[rb].len()) as f32
                    / pure_by_reg[ra].len().max(pure_by_reg[rb].len()).max(1) as f32;
                if ratio < 0.45 {
                    out.stats.field_merges_blocked_compact += 1;
                    continue;
                }
            }
            uf.union(ra, rb);
            dissolved_edges.push((ra, rb, mean_svg_jump));
        }
    }

    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for r in 0..n_reg {
        groups.entry(uf.find(r)).or_default().push(r);
    }
    for (_root, members) in groups {
        if members.len() < 2 { continue; }
        let total_pure: usize = members.iter().map(|&r| pure_by_reg[r].len()).sum();
        if total_pure < 48 || total_pure > 120_000 { continue; }
        if members.iter().any(|r| out.suppressed_regions.contains(r)) { continue; }
        let mut fit_pts = Vec::new();
        let mut val_pts = Vec::new();
        let mut old_sse = 0.0f64;
        let mut old_cnt = 0usize;
        for &rid in &members {
            let e = if eroded_by_reg[rid].len() >= 10 { &eroded_by_reg[rid] } else { &pure_by_reg[rid] };
            fit_pts.extend_from_slice(e);
            val_pts.extend_from_slice(&pure_by_reg[rid]);
            for &(x, y, rgb) in &pure_by_reg[rid] {
                let p = eval_paint_at(&seg.regions[rid].paint, x as f64, y as f64);
                let (dr, dg, db) = (rgb[0] as f64 - p[0], rgb[1] as f64 - p[1], rgb[2] as f64 - p[2]);
                old_sse += (dr * dr + dg * dg + db * db) / 3.0;
                old_cnt += 1;
            }
        }
        if fit_pts.len() < 24 || old_cnt == 0 { continue; }
        let old_rmse = (old_sse / old_cnt as f64).sqrt() as f32;
        let fit_sub = subsample(&fit_pts, 1200);
        let val_sub = subsample(&val_pts, 2000);
        let mset: BTreeSet<usize> = members.iter().copied().collect();
        let mut seam_sum = 0.0f32;
        let mut seam_cnt = 0usize;
        for &(a, b, sj) in &dissolved_edges {
            if mset.contains(&a) && mset.contains(&b) { seam_sum += sj; seam_cnt += 1; }
        }
        let avg_seam = if seam_cnt > 0 { seam_sum / seam_cnt as f32 } else { 0.0 };
        let mut best: Option<(Paint, f32)> = Some(fit_solid_median(&fit_sub));
        if let Some(lin) = fit_best_linear_oklab(&fit_sub, 6) {
            if lin.1 < best.as_ref().unwrap().1 { best = Some(lin); }
        }
        if let Some(rad) = fit_best_radial_oklab(&fit_sub, 6) {
            if rad.1 < best.as_ref().unwrap().1 { best = Some(rad); }
        }
        let Some((cand_paint, _)) = best else { continue; };
        let new_rmse = eval_paint_samples_rmse(&cand_paint, &val_sub);
        let accept = (new_rmse < old_rmse - 0.08 && new_rmse <= 8.5)
            || (avg_seam >= 3.5 && new_rmse <= old_rmse + 0.12 && new_rmse <= 6.5);
        if !accept { continue; }
        // V32 P0 Per-Member Local RMSE Guard (#215): prevent huge background regions from
        // diluting a small translucent sphere/organelle's local error explosion!
        let mut member_veto = false;
        for &rid in &members {
            if pure_by_reg[rid].len() < 12 { continue; }
            let m_sub = subsample(&pure_by_reg[rid], 500);
            let m_old = eval_paint_samples_rmse(&seg.regions[rid].paint, &m_sub);
            let m_new = eval_paint_samples_rmse(&cand_paint, &m_sub);
            let tol = if matches!(seg.regions[rid].paint, Paint::RadialGradient { .. })
                || is_compact_radial_object(&pure_by_reg[rid])
            {
                0.35
            } else {
                1.5
            };
            if m_new > m_old + tol {
                member_veto = true;
                break;
            }
        }
        if member_veto {
            out.stats.field_merges_blocked_member_rmse += 1;
            continue;
        }
        let loops = build_union_loops(&members, graph);
        if !loops.iter().any(|lp| compute_loop_signed_area(lp, graph) > 1.0) { continue; }
        for &rid in &members {
            seg.regions[rid].paint = cand_paint.clone();
            out.suppressed_regions.insert(rid);
        }
        out.stats.field_groups_merged += 1;
        out.stats.field_regions_merged += members.len();
        out.unified_groups.push(UnifiedFieldGroup {
            id: out.unified_groups.len() + 1,
            region_ids: members,
            paint: cand_paint,
            loops,
        });
    }
}

// ---------------------------------------------------------------------------
// Stage 3 — V26-C/D: Curved-Tube 10-Pass Layered Organelle Reconstruction
//   Exact BoundaryGraph `<clipPath>` silhouette (0.00px rim error!)
//   + Base Body + 10-Pass Curved Core Ribbon + Radial End Glows
//   + Local-Normal Soft Transverse Cristae Bands (`stop-opacity`)
//   + 6-Pass Constant-Width Continuous Specular Highlight Ribbon (`stroke-opacity`)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct QuadSpine {
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    samples: Vec<(f32, f32, f32, f32, f32)>, // (s, x, y, tx, ty)
}

impl QuadSpine {
    fn eval(&self, s: f32) -> (f32, f32, f32, f32, f32, f32) {
        let t = s.clamp(0.0, 1.0);
        let mt = 1.0 - t;
        let x = mt * mt * self.p0.0 + 2.0 * mt * t * self.p1.0 + t * t * self.p2.0;
        let y = mt * mt * self.p0.1 + 2.0 * mt * t * self.p1.1 + t * t * self.p2.1;
        let dx = 2.0 * mt * (self.p1.0 - self.p0.0) + 2.0 * t * (self.p2.0 - self.p1.0);
        let dy = 2.0 * mt * (self.p1.1 - self.p0.1) + 2.0 * t * (self.p2.1 - self.p1.1);
        let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
        let (tx, ty) = (dx / dl, dy / dl);
        let (mut nx, mut ny) = (-ty, tx);
        if ny < 0.0 { nx = -nx; ny = -ny; }
        (x, y, tx, ty, nx, ny)
    }

    fn project(&self, px: f32, py: f32) -> (f32, f32, f32) {
        // Returns (s_arc, dist, signed_normal_dist)
        let mut best_d2 = f32::INFINITY;
        let mut best_i = 0usize;
        for (i, &(_, cx, cy, _, _)) in self.samples.iter().enumerate() {
            let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        let (s, cx, cy, tx, ty) = self.samples[best_i];
        let (mut nx, mut ny) = (-ty, tx);
        if ny < 0.0 { nx = -nx; ny = -ny; }
        let sdist = (px - cx) * nx + (py - cy) * ny;
        (s, best_d2.sqrt(), sdist)
    }

    fn shifted_sub_quad(&self, s0: f32, s1: f32, offset: f32) -> QuadSpine {
        let sm = 0.5 * (s0 + s1);
        let eval_off = |s: f32| -> (f32, f32) {
            let (bx, by, _, _, nx, ny) = self.eval(s);
            (bx + offset * nx, by + offset * ny)
        };
        let p0 = eval_off(s0);
        let pm = eval_off(sm);
        let p2 = eval_off(s1);
        let p1 = (2.0 * pm.0 - 0.5 * (p0.0 + p2.0), 2.0 * pm.1 - 0.5 * (p0.1 + p2.1));
        let mut samples = Vec::with_capacity(49);
        for i in 0..=48 {
            let t = i as f32 / 48.0;
            let mt = 1.0 - t;
            let x = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
            let y = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
            let dx = 2.0 * mt * (p1.0 - p0.0) + 2.0 * t * (p2.0 - p1.0);
            let dy = 2.0 * mt * (p1.1 - p0.1) + 2.0 * t * (p2.1 - p1.1);
            let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
            samples.push((t, x, y, dx / dl, dy / dl));
        }
        QuadSpine { p0, p1, p2, samples }
    }
}

fn fit_curved_spine(body_pts: &[(f32, f32, [f32; 3])]) -> Option<(QuadSpine, f32, f32)> {
    // Returns (spine, median_half_width, arc_len)
    let n = body_pts.len() as f32;
    if body_pts.len() < 80 { return None; }
    let (mut mx, mut my) = (0.0f32, 0.0f32);
    for &(x, y, _) in body_pts { mx += x; my += y; }
    mx /= n; my /= n;
    let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
    for &(x, y, _) in body_pts {
        let (dx, dy) = (x - mx, y - my);
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    let ang = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let disc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy).sqrt();
    let l1 = (0.5 * (sxx + syy + disc)).max(1.0);
    let l2 = (0.5 * (sxx + syy - disc)).max(1.0);
    // Elongation check: must be tubular/capsule-like (not a round sphere or square!)
    if l1 / l2 < 2.2 {
        return None;
    }
    let (mut ux, mut uy) = (ang.cos(), ang.sin());
    if ux < 0.0 { ux = -ux; uy = -uy; }
    let (mut vx, mut vy) = (-uy, ux);
    if vy < 0.0 { vx = -vx; vy = -vy; }

    let (mut u_lo, mut u_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(x, y, _) in body_pts {
        let u = (x - mx) * ux + (y - my) * uy;
        if u < u_lo { u_lo = u; }
        if u > u_hi { u_hi = u; }
    }
    let u_span = (u_hi - u_lo).max(1.0);

    // Quadratic regression v(u) on PCA coordinates -> captures curved horseshoe organelles EXACTLY!
    // Center u around 0 via u_n in [-1, 1] for perfect numerical conditioning
    let u_mid = 0.5 * (u_lo + u_hi);
    let hu = (0.5 * u_span).max(1.0);
    let (mut m00, mut m01, mut m02, mut m11, mut m12, mut m22) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut b0, mut b1, mut b2) = (0.0f64, 0.0, 0.0);
    let mut vs_abs = Vec::with_capacity(body_pts.len());
    for &(x, y, _) in body_pts {
        let dx = x - mx;
        let dy = y - my;
        let un = ((dx * ux + dy * uy - u_mid) / hu) as f64;
        let v = (dx * vx + dy * vy) as f64;
        let u2 = un * un;
        m00 += 1.0; m01 += un; m02 += u2;
        m11 += u2; m12 += u2 * un; m22 += u2 * u2;
        b0 += v; b1 += un * v; b2 += u2 * v;
        vs_abs.push(v);
    }
    // Solve 3x3 symmetric system via Gaussian elimination
    let mut a = [[m00, m01, m02, b0], [m01, m11, m12, b1], [m02, m12, m22, b2]];
    for i in 0..3 {
        let mut piv = i;
        for r in (i + 1)..3 {
            if a[r][i].abs() > a[piv][i].abs() { piv = r; }
        }
        if a[piv][i].abs() < 1e-8 { return None; }
        a.swap(i, piv);
        let d = a[i][i];
        for c in i..4 { a[i][c] /= d; }
        for r in 0..3 {
            if r == i { continue; }
            let f = a[r][i];
            for c in i..4 { a[r][c] -= f * a[i][c]; }
        }
    }
    let (c0, c1, c2) = (a[0][3] as f32, a[1][3] as f32, a[2][3] as f32);

    // Estimate tube half-width from perpendicular residual spread (p92 of |v - v_fit(u)|)
    let mut res_v: Vec<f32> = Vec::with_capacity(body_pts.len());
    for &(x, y, _) in body_pts {
        let dx = x - mx;
        let dy = y - my;
        let un = (dx * ux + dy * uy - u_mid) / hu;
        let v = dx * vx + dy * vy;
        let vf = c0 + c1 * un + c2 * un * un;
        res_v.push((v - vf).abs());
    }
    res_v.sort_by(|a, b| a.total_cmp(b));
    let r_in = res_v[(res_v.len() * 92) / 100].clamp(4.0, 28.0);
    // Inset endpoints by ~0.72 * r_in so rounded stroke caps hug the curved tips cleanly!
    let inset_n = ((r_in * 0.72) / hu).clamp(0.0, 0.35);
    let ua = -1.0 + inset_n;
    let ub = 1.0 - inset_n;
    let um = 0.0f32;
    let pt_at = |un: f32| -> (f32, f32) {
        let u = u_mid + un * hu;
        let v = c0 + c1 * un + c2 * un * un;
        (mx + u * ux + v * vx, my + u * uy + v * vy)
    };
    let p0 = pt_at(ua);
    let p2 = pt_at(ub);
    let pm = pt_at(um);
    let p1 = (2.0 * pm.0 - 0.5 * (p0.0 + p2.0), 2.0 * pm.1 - 0.5 * (p0.1 + p2.1));

    let mut samples = Vec::with_capacity(49);
    let mut arc_len = 0.0f32;
    let mut prev: Option<(f32, f32)> = None;
    for i in 0..=48 {
        let t = i as f32 / 48.0;
        let mt = 1.0 - t;
        let x = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
        let y = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
        let dx = 2.0 * mt * (p1.0 - p0.0) + 2.0 * t * (p2.0 - p1.0);
        let dy = 2.0 * mt * (p1.1 - p0.1) + 2.0 * t * (p2.1 - p1.1);
        let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
        if let Some((px0, py0)) = prev {
            arc_len += ((x - px0).powi(2) + (y - py0).powi(2)).sqrt();
        }
        prev = Some((x, y));
        samples.push((t, x, y, dx / dl, dy / dl));
    }
    if arc_len < r_in * 2.2 {
        return None;
    }
    Some((QuadSpine { p0, p1, p2, samples }, r_in, arc_len))
}

#[inline]
fn eval_nested_ribbon_alpha_ops(d: f32, r_out: f32, inner_ratio: f32, pass_ops: &[f32]) -> f32 {
    let n_passes = pass_ops.len();
    if d > r_out || n_passes == 0 {
        return 0.0;
    }
    let mut rem = 1.0f32;
    for (i, &op) in pass_ops.iter().enumerate() {
        let frac = if n_passes > 1 { i as f32 / (n_passes - 1) as f32 } else { 0.0 };
        let ri = r_out * (1.0 - (1.0 - inner_ratio) * frac);
        if d <= ri {
            rem *= 1.0 - op;
        }
    }
    1.0 - rem
}

#[cfg(test)]
#[inline]
fn eval_nested_ribbon_alpha(d: f32, r_out: f32, inner_ratio: f32, n_passes: usize, total_op: f32) -> f32 {
    let ops = ribbon_pass_opacities(n_passes, total_op);
    eval_nested_ribbon_alpha_ops(d, r_out, inner_ratio, &ops)
}

#[inline]
fn eval_band_alpha(x: f32, y: f32, b: &SoftShadowBand) -> f32 {
    let dx = b.x2 - b.x1;
    let dy = b.y2 - b.y1;
    let len2 = (dx * dx + dy * dy).max(1e-5);
    let t = ((x - b.x1) * dx + (y - b.y1) * dy) / len2;
    if t <= 0.0 || t >= 1.0 { return 0.0; }
    let q0 = b.quad[0];
    let q3 = b.quad[3];
    let (vx, vy) = ((q3.x - q0.x) as f32, (q3.y - q0.y) as f32);
    let vlen2 = (vx * vx + vy * vy).max(1e-5);
    let v = ((x - q0.x as f32) * vx + (y - q0.y as f32) * vy) / vlen2;
    if v < 0.0 || v > 1.0 { return 0.0; }
    let env = if t < 0.30 { t / 0.30 } else if t > 0.70 { (1.0 - t) / 0.30 } else { 1.0 };
    b.opacity * env
}

#[inline]
fn eval_glow_alpha(x: f32, y: f32, eg: &SoftRadialGlow) -> f32 {
    let ed = ((x - eg.cx).powi(2) + (y - eg.cy).powi(2)).sqrt() / eg.r.max(1.0);
    if ed >= 1.0 {
        return 0.0;
    }
    // Exact 3-stop piecewise-linear match to SVG `<radialGradient>` (0 -> 1.0, 0.45 -> 0.30, 1.0 -> 0.0)
    let env = if ed <= 0.45 {
        1.0 - (ed / 0.45) * 0.70
    } else {
        0.30 * (1.0 - (ed - 0.45) / 0.55)
    };
    eg.opacity * env
}

fn eval_tube_pixel(
    x: f32,
    y: f32,
    vol_spine: &QuadSpine,
    hi_spine: Option<&QuadSpine>,
    g: &LayeredTubeGroup,
    vol_ops: &[f32],
    hi_ops: &[f32],
) -> [f32; 3] {
    let mut c = [g.base_body_color.r as f32, g.base_body_color.g as f32, g.base_body_color.b as f32];
    let (_, d_vol, _) = vol_spine.project(x, y);
    let vr = &g.volume_ribbon;
    let va = eval_nested_ribbon_alpha_ops(d_vol, vr.width_outer * 0.5, vr.inner_ratio, vol_ops);
    if va > 1e-4 {
        c = blend_srgb(c, [vr.color.r as f32, vr.color.g as f32, vr.color.b as f32], va);
    }
    for eg in &g.end_glows {
        let ga = eval_glow_alpha(x, y, eg);
        if ga > 1e-4 {
            c = blend_srgb(c, [eg.color.r as f32, eg.color.g as f32, eg.color.b as f32], ga);
        }
    }
    for sb in &g.shadow_bands {
        let ba = eval_band_alpha(x, y, sb);
        if ba > 1e-4 {
            c = blend_srgb(c, [sb.color.r as f32, sb.color.g as f32, sb.color.b as f32], ba);
        }
    }
    if let (Some(hr), Some(hs)) = (&g.highlight_ribbon, hi_spine) {
        let (_, d_hi, _) = hs.project(x, y);
        let ha = eval_nested_ribbon_alpha_ops(d_hi, hr.width_outer * 0.5, hr.inner_ratio, hi_ops);
        if ha > 1e-4 {
            c = blend_srgb(c, [255.0, 255.0, 255.0], ha);
        }
    }
    c
}

fn eval_quality_on_mask(
    mask_set: &BTreeSet<(i32, i32)>,
    orig_1x: &[[f32; 3]],
    w1: usize,
    eval_fn: &dyn Fn(f32, f32) -> [f32; 3],
) -> (f32, usize, f32) {
    let (mut sae, mut cnt, mut art_st, mut lap_sum, mut lap_cnt) = (0.0f64, 0usize, 0usize, 0.0f64, 0usize);
    for &(x, y) in mask_set {
        let co = orig_1x[y as usize * w1 + x as usize];
        let cr = eval_fn(x as f32 + 0.5, y as f32 + 0.5);
        sae += ((cr[0] - co[0]).abs() + (cr[1] - co[1]).abs() + (cr[2] - co[2]).abs()) as f64 / 3.0;
        cnt += 1;
        for (nx, ny) in [(x + 1, y), (x, y + 1)] {
            if mask_set.contains(&(nx, ny)) {
                let no = orig_1x[ny as usize * w1 + nx as usize];
                let nr = eval_fn(nx as f32 + 0.5, ny as f32 + 0.5);
                let go = rgb_dist(co, no);
                let gr = rgb_dist(cr, nr);
                if gr - go > 6.5 && gr > 10.0 { art_st += 1; }
            }
        }
        if mask_set.contains(&(x - 1, y)) && mask_set.contains(&(x + 1, y))
            && mask_set.contains(&(x, y - 1)) && mask_set.contains(&(x, y + 1))
        {
            let lo = (luma(orig_1x[y as usize * w1 + (x - 1) as usize])
                + luma(orig_1x[y as usize * w1 + (x + 1) as usize])
                + luma(orig_1x[(y - 1) as usize * w1 + x as usize])
                + luma(orig_1x[(y + 1) as usize * w1 + x as usize])
                - 4.0 * luma(co)).abs();
            let lr = (luma(eval_fn(x as f32 - 0.5, y as f32 + 0.5))
                + luma(eval_fn(x as f32 + 1.5, y as f32 + 0.5))
                + luma(eval_fn(x as f32 + 0.5, y as f32 - 0.5))
                + luma(eval_fn(x as f32 + 0.5, y as f32 + 1.5))
                - 4.0 * luma(cr)).abs();
            lap_sum += (lr - lo).max(0.0) as f64;
            lap_cnt += 1;
        }
    }
    (
        if cnt > 0 { (sae / cnt as f64) as f32 } else { 0.0 },
        art_st,
        if lap_cnt > 0 { (lap_sum / lap_cnt as f64) as f32 } else { 0.0 },
    )
}

pub fn decompose_curved_tubes_v26(
    seg: &SegmentationResult,
    graph: &BoundaryGraph,
    _fitted: &[FittedChain],
    orig_1x: &[[f32; 3]],
    pure_by_reg: &[Vec<(f32, f32, [f32; 3])>],
    w1: usize,
    out: &mut MaterialV26Output,
) {
    let n_reg = seg.regions.len();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_reg];
    for face in &graph.faces {
        let ra = face.region_id;
        for fl in &face.loops {
            for &rb in &fl.nbr_regions {
                if rb < n_reg && rb != ra {
                    adj[ra].insert(rb);
                    adj[rb].insert(ra);
                }
            }
        }
    }
    let reg_hsv: Vec<(f32, f32, f32)> = seg
        .regions
        .iter()
        .map(|r| rgb_to_hsv([r.mean_rgb.r as f32, r.mean_rgb.g as f32, r.mean_rgb.b as f32]))
        .collect();

    let mut visited = vec![false; n_reg];
    let mut seen_comps: BTreeSet<Vec<usize>> = BTreeSet::new();
    for seed in 0..n_reg {
        if visited[seed] || out.suppressed_regions.contains(&seed) { continue; }
        let rs = &seg.regions[seed];
        if rs.touches_border || rs.is_thin { continue; }
        let (sh, ss, sv) = reg_hsv[seed];
        // Require a genuine saturated body seed (not a bright specular spot!)
        if ss < 0.30 || sv < 0.38 || sv > 0.96 || pure_by_reg[seed].len() < 30 { continue; }

        // Gather cohesive same-hue body component + enclosed bright specular fragments!
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        let mut seen = BTreeSet::new();
        seen.insert(seed);
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if seen.contains(&v) || out.suppressed_regions.contains(&v) { continue; }
                let rv = &seg.regions[v];
                if rv.touches_border || rv.is_thin { continue; }
                let (vh, vs, vv) = reg_hsv[v];
                // Keep deep dark outer outline strokes out, while keeping mid-dark cristae connected!
                let same_hue = vs >= 0.16 && vv >= 0.36 && hue_dist_deg(sh, vh) <= 34.0;
                let spec_tint = vv >= 0.72 && vs <= 0.45 && pure_by_reg[v].len() <= 1400
                    && (vs < 0.14 || hue_dist_deg(sh, vh) <= 45.0);
                if same_hue || spec_tint {
                    seen.insert(v);
                    q.push_back(v);
                }
            }
        }
        if comp.len() < 5 { continue; }
        // Only keep specular regions genuinely enclosed (>= 60% neighbors inside body!)
        let raw_set: BTreeSet<usize> = comp.iter().copied().collect();
        comp.retain(|&r| {
            let (_, vs, vv) = reg_hsv[r];
            if vv >= 0.78 && vs <= 0.30 {
                let tot = adj[r].len().max(1);
                let ins = adj[r].iter().filter(|n| raw_set.contains(n)).count();
                ins * 5 >= tot * 3
            } else {
                true
            }
        });
        comp.sort_unstable();
        if comp.len() < 5 || !seen_comps.insert(comp.clone()) { continue; }
        for &r in &comp { visited[r] = true; }

        let mut body_pts: Vec<(f32, f32, [f32; 3])> = Vec::new();
        let mut mask_set: BTreeSet<(i32, i32)> = BTreeSet::new();
        let mut lbl_map: BTreeMap<(i32, i32), usize> = BTreeMap::new();
        for &rid in &comp {
            for &(xf, yf, rgb) in &pure_by_reg[rid] {
                body_pts.push((xf, yf, rgb));
                let k = (xf as i32, yf as i32);
                mask_set.insert(k);
                lbl_map.insert(k, rid);
            }
        }
        if body_pts.len() < 320 || body_pts.len() > 12_000 { continue; }

        let Some((spine, r_in, arc_len)) = fit_curved_spine(&body_pts) else { continue; };
        let raw_loops = build_union_loops(&comp, graph);
        let clip_loops: Vec<Vec<ChainRef>> = raw_loops
            .into_iter()
            .filter(|lp| compute_loop_signed_area(lp, graph).abs() > 2.0)
            .collect();
        if clip_loops.is_empty() { continue; }

        // Precompute (s, d, sdist, luma) for every pixel + tube-compactness check
        let mut proj: Vec<(f32, f32, f32)> = Vec::with_capacity(body_pts.len());
        let mut lumas: Vec<f32> = Vec::with_capacity(body_pts.len());
        let mut in_tube = 0usize;
        for &(x, y, rgb) in &body_pts {
            let p = spine.project(x, y);
            if p.1 <= r_in * 1.40 {
                in_tube += 1;
            }
            proj.push(p);
            lumas.push(luma(rgb));
        }
        // Reject irregular cells/blobs whose pixels don't hug a constant-width curved tube!
        if in_tube * 100 < body_pts.len() * 78 {
            continue;
        }
        lumas.sort_by(|a, b| a.total_cmp(b));
        let l_p10 = lumas[lumas.len() / 10];
        let l_p92 = lumas[(lumas.len() * 92) / 100];

        // Closed-form 2x2 LSQ for (base_body_color, core_color) across non-specular, non-dark-rim
        // body pixels using EXACT shifted QuadSpine Euclidean distances matching emitted SVG!
        let vol_passes = 16usize;
        let vol_inner = 0.22f32;
        let vol_tot_op = 0.94f32;
        let vol_ops = ribbon_pass_opacities(vol_passes, vol_tot_op);
        let mut best_vol: Option<(f64, Rgb, Rgb, SoftStrokeRibbon, QuadSpine)> = None;
        for &vol_rho in &[-0.50f32, -0.35, -0.20, 0.0, 0.20, 0.35, 0.50] {
            let v_shift = vol_rho * r_in;
            let vq = spine.shifted_sub_quad(0.0, 1.0, v_shift);
            let mut dv_arr = Vec::with_capacity(body_pts.len());
            for &(x, y, _) in &body_pts {
                dv_arr.push(vq.project(x, y).1);
            }
            for &w_mult in &[2.00f32, 2.50, 3.05] {
                let w_out = r_in * w_mult;
                let r_out = w_out * 0.5;
                let (mut m00, mut m01, mut m11) = (0.0f64, 0.0f64, 0.0f64);
                let (mut b0, mut b1) = ([0.0f64; 3], [0.0f64; 3]);
                for (i, &(_, _, rgb)) in body_pts.iter().enumerate() {
                    let lv = luma(rgb);
                    if lv > l_p92 || lv < l_p10 { continue; }
                    let a = eval_nested_ribbon_alpha_ops(dv_arr[i], r_out, vol_inner, &vol_ops) as f64;
                    let ma = 1.0 - a;
                    m00 += ma * ma;
                    m01 += ma * a;
                    m11 += a * a;
                    for ch in 0..3 {
                        b0[ch] += ma * rgb[ch] as f64;
                        b1[ch] += a * rgb[ch] as f64;
                    }
                }
                m00 += 0.5; m11 += 0.5;
                let det = m00 * m11 - m01 * m01;
                if det.abs() < 1e-4 { continue; }
                let mut cb_f = [0.0f32; 3];
                let mut cc_f = [0.0f32; 3];
                for ch in 0..3 {
                    cb_f[ch] = ((m11 * b0[ch] - m01 * b1[ch]) / det).clamp(0.0, 255.0) as f32;
                    cc_f[ch] = ((-m01 * b0[ch] + m00 * b1[ch]) / det).clamp(0.0, 255.0) as f32;
                }
                if luma(cc_f) < luma(cb_f) - 4.0 { continue; }
                let mut sse = 0.0f64;
                for (i, &(_, _, rgb)) in body_pts.iter().enumerate() {
                    let lv = luma(rgb);
                    if lv > l_p92 || lv < l_p10 { continue; }
                    let a = eval_nested_ribbon_alpha_ops(dv_arr[i], r_out, vol_inner, &vol_ops);
                    let pred = blend_srgb(cb_f, cc_f, a);
                    for ch in 0..3 {
                        let e = (rgb[ch] - pred[ch]) as f64;
                        sse += e * e;
                    }
                }
                if best_vol.as_ref().map_or(true, |b| sse < b.0) {
                    let vspine = vec![
                        Pt { x: vq.p0.0 as f64, y: vq.p0.1 as f64 },
                        Pt { x: vq.p1.0 as f64, y: vq.p1.1 as f64 },
                        Pt { x: vq.p2.0 as f64, y: vq.p2.1 as f64 },
                    ];
                    best_vol = Some((
                        sse,
                        Rgb::from_f32(cb_f[0], cb_f[1], cb_f[2]),
                        Rgb::from_f32(cc_f[0], cc_f[1], cc_f[2]),
                        SoftStrokeRibbon {
                            spine: vspine,
                            is_quad: true,
                            color: Rgb::from_f32(cc_f[0], cc_f[1], cc_f[2]),
                            width_outer: w_out,
                            inner_ratio: vol_inner,
                            total_opacity: vol_tot_op,
                            n_passes: vol_passes,
                        },
                        vq.clone(),
                    ));
                }
            }
        }
        let Some((_, base_body_color, core_color, volume_ribbon, vol_spine)) = best_vol else {
            continue;
        };

        // Optional soft bright radial end-cap glows (only if ends are measurably brighter!)
        let eval_base_vol = |x: f32, y: f32| -> [f32; 3] {
            let c0 = [base_body_color.r as f32, base_body_color.g as f32, base_body_color.b as f32];
            let (_, d, _) = vol_spine.project(x, y);
            let va = eval_nested_ribbon_alpha_ops(d, volume_ribbon.width_outer * 0.5, volume_ribbon.inner_ratio, &vol_ops);
            blend_srgb(c0, [core_color.r as f32, core_color.g as f32, core_color.b as f32], va)
        };
        let glow_color = Rgb::from_f32(
            core_color.r as f32 * 0.55 + 255.0 * 0.45,
            core_color.g as f32 * 0.55 + 255.0 * 0.45,
            core_color.b as f32 * 0.55 + 255.0 * 0.45,
        );
        let gc_f = [glow_color.r as f32, glow_color.g as f32, glow_color.b as f32];
        let mut end_glows = Vec::new();
        for s_end in [0.06f32, 0.94f32] {
            let (ex, ey, _, _, _, _) = spine.eval(s_end);
            let r_g = (r_in * 1.25).clamp(6.0, 26.0);
            let probe = SoftRadialGlow { cx: ex, cy: ey, r: r_g, color: glow_color, opacity: 1.0 };
            let (mut num, mut den, mut cnt) = (0.0f64, 0.0f64, 0usize);
            for &(x, y, rgb) in &body_pts {
                let w = eval_glow_alpha(x, y, &probe) as f64;
                if w > 0.01 {
                    let b = eval_base_vol(x, y);
                    if luma(rgb) - luma(b) > 6.0 {
                        cnt += 1;
                    }
                    for ch in 0..3 {
                        let df = (gc_f[ch] - b[ch]) as f64 * w;
                        num += df * (rgb[ch] - b[ch]) as f64;
                        den += df * df;
                    }
                }
            }
            if cnt >= 10 && den > 1e-2 {
                let op = (num / den).clamp(0.0, 0.88) as f32;
                if op >= 0.16 {
                    end_glows.push(SoftRadialGlow { cx: ex, cy: ey, r: r_g, color: glow_color, opacity: op });
                }
            }
        }

        // Helper for base + end glows
        let eval_vol_glow = |x: f32, y: f32| -> [f32; 3] {
            let mut c = eval_base_vol(x, y);
            for eg in &end_glows {
                let ga = eval_glow_alpha(x, y, eg);
                if ga > 1e-4 {
                    c = blend_srgb(c, [eg.color.r as f32, eg.color.g as f32, eg.color.b as f32], ga);
                }
            }
            c
        };

        // Detect soft local-normal transverse cristae bands along spine s in [0, 1]
        let nb = 36usize;
        let mut prof_bins: Vec<Vec<f32>> = vec![Vec::new(); nb];
        for (i, &(_, _, rgb)) in body_pts.iter().enumerate() {
            let (s, _, sdist) = proj[i];
            let b = eval_vol_glow(body_pts[i].0, body_pts[i].1);
            // Ignore bright specular pixels & extreme rim when measuring cristae dip profile
            if sdist.abs() <= r_in * 0.78 && luma(rgb) - luma(b) < 20.0 {
                let bi = ((s * nb as f32) as usize).min(nb - 1);
                prof_bins[bi].push(luma(rgb) - luma(b));
            }
        }
        let mut prof = vec![0.0f32; nb];
        let mut has = vec![false; nb];
        for bi in 0..nb {
            if prof_bins[bi].len() >= 3 {
                prof_bins[bi].sort_by(|a, b| a.total_cmp(b));
                prof[bi] = prof_bins[bi][prof_bins[bi].len() / 2];
                has[bi] = true;
            }
        }
        let mut smooth_p = prof.clone();
        for bi in 1..(nb - 1) {
            if has[bi] {
                let l = if has[bi - 1] { prof[bi - 1] } else { prof[bi] };
                let r = if has[bi + 1] { prof[bi + 1] } else { prof[bi] };
                smooth_p[bi] = 0.25 * l + 0.5 * prof[bi] + 0.25 * r;
            }
        }
        let mut band_centers: Vec<f32> = Vec::new();
        for bi in 2..(nb - 2) {
            if has[bi] && smooth_p[bi] < -4.5 && smooth_p[bi] <= smooth_p[bi - 1] && smooth_p[bi] <= smooth_p[bi + 1] {
                let sc = (bi as f32 + 0.5) / nb as f32;
                if band_centers.last().map_or(true, |&prev| sc - prev >= 0.14) {
                    band_centers.push(sc);
                }
            }
        }
        band_centers.truncate(3);

        let mut shadow_bands = Vec::new();
        for bc in band_centers {
            let (bx, by, tx, ty, nx, ny) = spine.eval(bc);
            let mut best_band: Option<(f64, SoftShadowBand)> = None;
            for &hw_frac in &[0.060f32, 0.082, 0.105] {
                let hw = (arc_len * hw_frac).clamp(3.2, 9.5);
                let hv = r_in * 1.18;
                let (x1, y1) = (bx - tx * hw, by - ty * hw);
                let (x2, y2) = (bx + tx * hw, by + ty * hw);
                let quad = [
                    Pt { x: (x1 - nx * hv) as f64, y: (y1 - ny * hv) as f64 },
                    Pt { x: (x2 - nx * hv) as f64, y: (y2 - ny * hv) as f64 },
                    Pt { x: (x2 + nx * hv) as f64, y: (y2 + ny * hv) as f64 },
                    Pt { x: (x1 + nx * hv) as f64, y: (y1 + ny * hv) as f64 },
                ];
                let (mut rs, mut gs, mut bs) = (Vec::new(), Vec::new(), Vec::new());
                let band_probe = SoftShadowBand { color: base_body_color, opacity: 1.0, x1, y1, x2, y2, quad };
                for &(x, y, rgb) in &body_pts {
                    if eval_band_alpha(x, y, &band_probe) >= 0.40 {
                        let b = eval_vol_glow(x, y);
                        if luma(rgb) - luma(b) < -2.0 {
                            rs.push(rgb[0]); gs.push(rgb[1]); bs.push(rgb[2]);
                        }
                    }
                }
                if rs.len() < 8 { continue; }
                rs.sort_by(|a, b| a.total_cmp(b));
                gs.sort_by(|a, b| a.total_cmp(b));
                bs.sort_by(|a, b| a.total_cmp(b));
                let m = (rs.len() * 35) / 100;
                let c_sh = Rgb::from_f32(rs[m] * 0.92, gs[m] * 0.92, bs[m] * 0.92);
                let c_sh_f = [c_sh.r as f32, c_sh.g as f32, c_sh.b as f32];
                let mut band = SoftShadowBand { color: c_sh, opacity: 1.0, x1, y1, x2, y2, quad };
                let (mut num, mut den, mut sse_b) = (0.0f64, 0.0f64, 0.0f64);
                for &(x, y, rgb) in &body_pts {
                    let env = eval_band_alpha(x, y, &band);
                    if env <= 0.01 { continue; }
                    let b = eval_vol_glow(x, y);
                    if luma(rgb) - luma(b) > 20.0 { continue; }
                    for ch in 0..3 {
                        let df = (c_sh_f[ch] - b[ch]) as f64 * env as f64;
                        let er = (rgb[ch] - b[ch]) as f64;
                        num += df * er;
                        den += df * df;
                        sse_b += er * er;
                    }
                }
                if den < 1e-2 { continue; }
                let op = (num / den).clamp(0.0, 0.92) as f32;
                if op < 0.20 { continue; }
                band.opacity = op;
                let mut sse_a = 0.0f64;
                for &(x, y, rgb) in &body_pts {
                    let a = eval_band_alpha(x, y, &band);
                    if a <= 0.01 { continue; }
                    let b = eval_vol_glow(x, y);
                    if luma(rgb) - luma(b) > 20.0 { continue; }
                    let c = blend_srgb(b, c_sh_f, a);
                    for ch in 0..3 {
                        let er = (rgb[ch] - c[ch]) as f64;
                        sse_a += er * er;
                    }
                }
                let gain = sse_b - sse_a;
                if sse_a < sse_b * 0.92 && best_band.as_ref().map_or(true, |b| gain > b.0) {
                    best_band = Some((gain, band));
                }
            }
            if let Some((_, b)) = best_band {
                shadow_bands.push(b);
            }
        }

        // V37B: Symmetric Constant-Width Smooth Specular Highlight Ribbon (fixes asymmetric [-0.62, 0.20] clip!)
        let eval_under = |x: f32, y: f32| -> [f32; 3] {
            let mut c = eval_vol_glow(x, y);
            for sb in &shadow_bands {
                let a = eval_band_alpha(x, y, sb);
                if a > 1e-4 {
                    c = blend_srgb(c, [sb.color.r as f32, sb.color.g as f32, sb.color.b as f32], a);
                }
            }
            c
        };
        let white = [255.0f32, 255.0, 255.0];
        let (mut rho_sum, mut rho_w, mut hi_cnt) = (0.0f32, 0.0f32, 0usize);
        let mut hi_ss: Vec<f32> = Vec::new();
        for (i, &(x, y, rgb)) in body_pts.iter().enumerate() {
            let cu = eval_under(x, y);
            let dl = luma(rgb) - luma(cu);
            let wl2 = (white[0] - cu[0]).powi(2) + (white[1] - cu[1]).powi(2) + (white[2] - cu[2]).powi(2);
            if dl >= 12.0 && wl2 > 300.0 {
                let alpha = (((rgb[0] - cu[0]) * (white[0] - cu[0])
                    + (rgb[1] - cu[1]) * (white[1] - cu[1])
                    + (rgb[2] - cu[2]) * (white[2] - cu[2])) / wl2).clamp(0.0, 1.0);
                if alpha >= 0.14 {
                    let (s, _, sdist) = proj[i];
                    rho_sum += (sdist / r_in).clamp(-0.75, 0.75) * alpha;
                    rho_w += alpha;
                    hi_ss.push(s);
                    hi_cnt += 1;
                }
            }
        }
        let mut highlight_ribbon: Option<SoftStrokeRibbon> = None;
        let mut hi_quad_opt: Option<QuadSpine> = None;
        let hi_passes = 12usize;
        let hi_inner = 0.16f32;
        let mut hi_ops_final: Vec<f32> = Vec::new();
        if hi_cnt >= 8 && rho_w > 1e-3 {
            hi_ss.sort_by(|a, b| a.total_cmp(b));
            let s_lo = hi_ss[hi_ss.len() / 20].max(0.05);
            let s_hi = hi_ss[(hi_ss.len() * 19) / 20].min(0.95);
            if s_hi - s_lo >= 0.28 {
                let hi_rho = (rho_sum / rho_w).clamp(-0.68, 0.68);
                let hq = spine.shifted_sub_quad(s_lo, s_hi, hi_rho * r_in);
                let hi_pts = vec![
                    Pt { x: hq.p0.0 as f64, y: hq.p0.1 as f64 },
                    Pt { x: hq.p1.0 as f64, y: hq.p1.1 as f64 },
                    Pt { x: hq.p2.0 as f64, y: hq.p2.1 as f64 },
                ];
                let mut dh_arr = Vec::with_capacity(body_pts.len());
                for &(x, y, _) in &body_pts {
                    dh_arr.push(hq.project(x, y).1);
                }
                let env_ops = ribbon_pass_opacities(hi_passes, 0.88);
                let mut best_gain = 0.0f64;
                for &w_cand in &[3.6f32, 5.4, 7.6, 10.2, 13.0] {
                    let r_out = w_cand * 0.5;
                    let (mut num, mut den, mut sse_b) = (0.0f64, 0.0f64, 0.0f64);
                    for (i, &(x, y, rgb)) in body_pts.iter().enumerate() {
                        let d = dh_arr[i];
                        if d > r_out { continue; }
                        let env = eval_nested_ribbon_alpha_ops(d, r_out, hi_inner, &env_ops) / 0.88;
                        let cu = eval_under(x, y);
                        for ch in 0..3 {
                            let dw = (white[ch] - cu[ch]) as f64 * env as f64;
                            let er = (rgb[ch] - cu[ch]) as f64;
                            num += dw * er;
                            den += dw * dw;
                            sse_b += er * er;
                        }
                    }
                    if den < 1e-2 { continue; }
                    let op = (num / den).clamp(0.0, 0.94) as f32;
                    if op < 0.16 { continue; }
                    let cur_ops = ribbon_pass_opacities(hi_passes, op);
                    let mut sse_a = 0.0f64;
                    for (i, &(x, y, rgb)) in body_pts.iter().enumerate() {
                        let d = dh_arr[i];
                        if d > r_out { continue; }
                        let ha = eval_nested_ribbon_alpha_ops(d, r_out, hi_inner, &cur_ops);
                        let cu = eval_under(x, y);
                        let c = blend_srgb(cu, white, ha);
                        for ch in 0..3 {
                            let er = (rgb[ch] - c[ch]) as f64;
                            sse_a += er * er;
                        }
                    }
                    if sse_b - sse_a > best_gain {
                        best_gain = sse_b - sse_a;
                        hi_ops_final = cur_ops;
                        hi_quad_opt = Some(hq.clone());
                        highlight_ribbon = Some(SoftStrokeRibbon {
                            spine: hi_pts.clone(),
                            is_quad: true,
                            color: Rgb { r: 255, g: 255, b: 255 },
                            width_outer: w_cand,
                            inner_ratio: hi_inner,
                            total_opacity: op,
                            n_passes: hi_passes,
                        });
                    }
                }
            }
        }

        let cand = LayeredTubeGroup {
            id: out.tube_groups.len() + 1,
            region_ids: comp.clone(),
            clip_loops,
            base_body_color,
            volume_ribbon,
            end_glows,
            shadow_bands,
            highlight_ribbon,
        };

        // Strict V37B Verification Gate: compare exact rendered candidate vs fragmented render!
        let eval_old = |x: f32, y: f32| -> [f32; 3] {
            let rid = *lbl_map.get(&(x as i32, y as i32)).unwrap_or(&comp[0]);
            let p = eval_paint_at(&seg.regions[rid].paint, x as f64, y as f64);
            [p[0] as f32, p[1] as f32, p[2] as f32]
        };
        let eval_new = |x: f32, y: f32| -> [f32; 3] {
            eval_tube_pixel(x, y, &vol_spine, hi_quad_opt.as_ref(), &cand, &vol_ops, &hi_ops_final)
        };
        let (old_mae, old_st, old_lap) = eval_quality_on_mask(&mask_set, orig_1x, w1, &eval_old);
        let (new_mae, new_st, new_lap) = eval_quality_on_mask(&mask_set, orig_1x, w1, &eval_new);

        let accept = (new_mae < old_mae - 0.10 && new_st <= old_st)
            || (new_mae <= old_mae + 2.2 && (new_st as f32) <= (old_st as f32) * 0.60 && new_lap <= old_lap * 1.15)
            || (new_mae < old_mae - 1.5 && new_st <= old_st + 12);
        if std::env::var("SCIVECTOR_V26_DEBUG").is_ok() {
            let eval_dbg_vol = |x: f32, y: f32| -> [f32; 3] {
                let c0 = [cand.base_body_color.r as f32, cand.base_body_color.g as f32, cand.base_body_color.b as f32];
                let (_, d, _) = vol_spine.project(x, y);
                let va = eval_nested_ribbon_alpha_ops(d, cand.volume_ribbon.width_outer * 0.5, cand.volume_ribbon.inner_ratio, &vol_ops);
                blend_srgb(c0, [cand.volume_ribbon.color.r as f32, cand.volume_ribbon.color.g as f32, cand.volume_ribbon.color.b as f32], va)
            };
            let eval_dbg_vg = |x: f32, y: f32| -> [f32; 3] {
                let mut c = eval_dbg_vol(x, y);
                for eg in &cand.end_glows {
                    let ga = eval_glow_alpha(x, y, eg);
                    if ga > 1e-4 { c = blend_srgb(c, [eg.color.r as f32, eg.color.g as f32, eg.color.b as f32], ga); }
                }
                c
            };
            let eval_dbg_un = |x: f32, y: f32| -> [f32; 3] {
                let mut c = eval_dbg_vg(x, y);
                for sb in &cand.shadow_bands {
                    let ba = eval_band_alpha(x, y, sb);
                    if ba > 1e-4 { c = blend_srgb(c, [sb.color.r as f32, sb.color.g as f32, sb.color.b as f32], ba); }
                }
                c
            };
            let (vol_m, vol_s, _) = eval_quality_on_mask(&mask_set, orig_1x, w1, &eval_dbg_vol);
            let (vg_m, _, _) = eval_quality_on_mask(&mask_set, orig_1x, w1, &eval_dbg_vg);
            let (un_m, _, _) = eval_quality_on_mask(&mask_set, orig_1x, w1, &eval_dbg_un);
            eprintln!(
                "[V26-TUBE] seed={} comp={} area={} r={:.1} arc={:.1} p0=({:.0},{:.0}) p2=({:.0},{:.0}) cb=({},{},{}) cc=({},{},{}) stages=(vol={:.2}/{}s,glow={:.2},band={:.2},hi={:.2}) old=({:.2}m {}s {:.2}l) new=({:.2}m {}s {:.2}l) bands={} hi={} glows={} -> {}",
                seed, comp.len(), body_pts.len(), r_in, arc_len,
                spine.p0.0, spine.p0.1, spine.p2.0, spine.p2.1,
                cand.base_body_color.r, cand.base_body_color.g, cand.base_body_color.b,
                cand.volume_ribbon.color.r, cand.volume_ribbon.color.g, cand.volume_ribbon.color.b,
                vol_m, vol_s, vg_m, un_m, new_mae,
                old_mae, old_st, old_lap, new_mae, new_st, new_lap,
                cand.shadow_bands.len(), cand.highlight_ribbon.is_some() as u8, cand.end_glows.len(),
                if accept { "ACCEPT" } else { "REJECT" }
            );
        }
        if !accept {
            out.stats.tube_bodies_rejected += 1;
            continue;
        }
        for &r in &comp {
            out.suppressed_regions.insert(r);
        }
        out.stats.tube_bodies_accepted += 1;
        out.stats.tube_regions_replaced += comp.len();
        out.tube_groups.push(cand);
    }
}

/// V34.4 Pass D: Repair bleached highlight-gradient outer tails (e.g. narrow specular strips
/// where 1x pure-interior erosion drops the darker cool-fading edge pixels, locking the outer
/// stop near pure white instead of fading back into the underlying hue like sky blue!).
/// Strictly general, deterministic, and gated on full-sample 1x RMSE improvement >= 0.8 RGB.
fn repair_bleached_gradient_tails_v34(
    seg: &mut SegmentationResult,
    orig_1x: &[[f32; 3]],
    w1: usize,
    h1: usize,
    scale: usize,
) -> usize {
    let n_reg = seg.regions.len();
    let s = scale.max(1);
    let w2 = seg.w2;
    let h2 = seg.h2;
    // Collect majority-assigned 1x pixels (non-eroded!) only for candidate bright-tail gradients
    let mut cand_rids: Vec<usize> = Vec::new();
    for rid in 0..n_reg {
        let p = &seg.regions[rid].paint;
        let stops = match p {
            Paint::RadialGradient { stops, .. } | Paint::LinearGradient { stops, .. } => stops,
            Paint::Solid(_) => continue,
        };
        if stops.len() < 2 {
            continue;
        }
        let last = stops.last().unwrap().color;
        let last_lum = 0.299 * last.r as f32 + 0.587 * last.g as f32 + 0.114 * last.b as f32;
        if last_lum >= 210.0 {
            cand_rids.push(rid);
        }
    }
    if cand_rids.is_empty() {
        return 0;
    }
    let mut is_cand = vec![false; n_reg];
    for &rid in &cand_rids {
        is_cand[rid] = true;
    }
    let mut all_1x: Vec<Vec<(f32, f32, [f32; 3])>> = vec![Vec::new(); n_reg];
    for y in 0..h1 {
        let y2 = (y * s + s / 2).min(h2.saturating_sub(1));
        for x in 0..w1 {
            let x2 = (x * s + s / 2).min(w2.saturating_sub(1));
            let lbl = seg.labels[y2 * w2 + x2];
            if lbl < 0 {
                continue;
            }
            let rid = lbl as usize;
            if rid < n_reg && is_cand[rid] {
                all_1x[rid].push((x as f32 + 0.5, y as f32 + 0.5, orig_1x[y * w1 + x]));
            }
        }
    }
    let mut fixed = 0usize;
    for rid in cand_rids {
        let pts = &all_1x[rid];
        if pts.len() < 16 || pts.len() > 2500 {
            continue;
        }
        let old_paint = seg.regions[rid].paint.clone();
        let (stops_old, is_rad) = match &old_paint {
            Paint::RadialGradient { stops, .. } => (stops, true),
            Paint::LinearGradient { stops, .. } => (stops, false),
            Paint::Solid(_) => continue,
        };
        let c0 = stops_old[0].color;
        let c0_f = [c0.r as f32, c0.g as f32, c0.b as f32];
        let cl = stops_old.last().unwrap().color;
        let cl_f = [cl.r as f32, cl.g as f32, cl.b as f32];
        let cl_lum = 0.299 * cl_f[0] + 0.587 * cl_f[1] + 0.114 * cl_f[2];
        // Gather valid outer-tail pixels (t >= 0.72), rejecting opposite-hue dark stroke bleed!
        let mut tail_rs = Vec::new();
        let mut tail_gs = Vec::new();
        let mut tail_bs = Vec::new();
        let mut tail_pts: Vec<(f32, f32)> = Vec::new();
        let mut valid_pts: Vec<(f32, f32, [f32; 3])> = Vec::with_capacity(pts.len());
        let mut core_x = 0.0f32;
        let mut core_y = 0.0f32;
        let mut core_n = 0usize;
        for &(x, y, rgb) in pts {
            let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
            // Reject extreme dark/opposite-hue AA bleed from neighboring dark strokes
            if lum < 110.0 || oklab_dist(rgb, c0_f) > 0.30 {
                continue;
            }
            valid_pts.push((x, y, rgb));
            let t = eval_paint_t_at(&old_paint, x, y);
            if t <= 0.38 {
                core_x += x;
                core_y += y;
                core_n += 1;
            } else if t >= 0.68 {
                tail_rs.push(rgb[0]);
                tail_gs.push(rgb[1]);
                tail_bs.push(rgb[2]);
                tail_pts.push((x, y));
            }
        }
        if tail_rs.len() < 4 || valid_pts.len() < 12 {
            continue;
        }
        tail_rs.sort_by(|a, b| a.total_cmp(b));
        tail_gs.sort_by(|a, b| a.total_cmp(b));
        tail_bs.sort_by(|a, b| a.total_cmp(b));
        let mi = tail_rs.len() / 2;
        let tail_rgb = [tail_rs[mi], tail_gs[mi], tail_bs[mi]];
        let tail_lum = 0.299 * tail_rgb[0] + 0.587 * tail_rgb[1] + 0.114 * tail_rgb[2];
        let tail_dist = ((tail_rgb[0] - cl_f[0]).powi(2)
            + (tail_rgb[1] - cl_f[1]).powi(2)
            + (tail_rgb[2] - cl_f[2]).powi(2))
        .sqrt();
        let tail_fix_ok = tail_lum <= cl_lum - 18.0 && tail_dist >= 22.0;

        let new_stops = if tail_fix_ok {
            let tail_c = Rgb {
                r: tail_rgb[0].round().clamp(0.0, 255.0) as u8,
                g: tail_rgb[1].round().clamp(0.0, 255.0) as u8,
                b: tail_rgb[2].round().clamp(0.0, 255.0) as u8,
            };
            let mid_c = Rgb {
                r: (0.55 * c0_f[0] + 0.45 * tail_rgb[0]).round().clamp(0.0, 255.0) as u8,
                g: (0.55 * c0_f[1] + 0.45 * tail_rgb[1]).round().clamp(0.0, 255.0) as u8,
                b: (0.55 * c0_f[2] + 0.45 * tail_rgb[2]).round().clamp(0.0, 255.0) as u8,
            };
            Some(vec![
                GradientStop { offset: 0.0, color: c0 },
                GradientStop { offset: 0.52, color: mid_c },
                GradientStop { offset: 1.0, color: tail_c },
            ])
        } else {
            None
        };
        let old_rmse = eval_paint_samples_rmse(&old_paint, &valid_pts);
        let mut best_rmse = old_rmse;
        let mut best_paint: Option<Paint> = None;

        if let Some(ref ns) = new_stops {
            // Candidate 1: keep geometry, update tail stops smoothly down to actual tail color
            let cand_same = match &old_paint {
                Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, .. } => Paint::RadialGradient {
                    cx: *cx, cy: *cy, fx: *fx, fy: *fy, r: *r, sy: *sy, angle_deg: *angle_deg,
                    stops: ns.clone(),
                },
                Paint::LinearGradient { x1, y1, x2, y2, .. } => Paint::LinearGradient {
                    x1: *x1, y1: *y1, x2: *x2, y2: *y2,
                    stops: ns.clone(),
                },
                Paint::Solid(c) => Paint::Solid(*c),
            };
            let r1 = eval_paint_samples_rmse(&cand_same, &valid_pts);
            if r1 + 0.8 < best_rmse {
                best_rmse = r1;
                best_paint = Some(cand_same);
            }

            // Candidate 2: if radial, also compete a directional LinearGradient from core -> tail centroid
            if is_rad && core_n >= 2 {
                let tx = tail_pts.iter().map(|p| p.0).sum::<f32>() / tail_pts.len() as f32;
                let ty = tail_pts.iter().map(|p| p.1).sum::<f32>() / tail_pts.len() as f32;
                let cx0 = core_x / core_n as f32;
                let cy0 = core_y / core_n as f32;
                if ((tx - cx0).powi(2) + (ty - cy0).powi(2)).sqrt() >= 3.0 {
                    let cand_lin = Paint::LinearGradient {
                        x1: cx0,
                        y1: cy0,
                        x2: tx,
                        y2: ty,
                        stops: ns.clone(),
                    };
                    let r2 = eval_paint_samples_rmse(&cand_lin, &valid_pts);
                    if r2 + 0.8 < best_rmse {
                        best_rmse = r2;
                        best_paint = Some(cand_lin);
                    }
                }
            }
        }

        // Candidate 3 (V34.5): For elongated bright-tail RadialGradients whose spatial shading
        // is actually directional across the bar (e.g. white highlight bar cooling sideways to
        // sky blue — impossible for a radial ring whose t=1 hits BOTH ends!), fit an OLS
        // luminance plane and compete a crisp 3-stop LinearGradient along its true gradient axis!
        if is_rad && old_rmse >= 8.0 && valid_pts.len() >= 20 {
            let n = valid_pts.len() as f64;
            let mx = valid_pts.iter().map(|p| p.0 as f64).sum::<f64>() / n;
            let my = valid_pts.iter().map(|p| p.1 as f64).sum::<f64>() / n;
            let ml = valid_pts
                .iter()
                .map(|p| 0.299 * p.2[0] as f64 + 0.587 * p.2[1] as f64 + 0.114 * p.2[2] as f64)
                .sum::<f64>()
                / n;
            let (mut sxx, mut syy, mut sxy, mut sxl, mut syl) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for p in &valid_pts {
                let dx = p.0 as f64 - mx;
                let dy = p.1 as f64 - my;
                let dl = 0.299 * p.2[0] as f64 + 0.587 * p.2[1] as f64 + 0.114 * p.2[2] as f64 - ml;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
                sxl += dx * dl;
                syl += dy * dl;
            }
            let det = sxx * syy - sxy * sxy;
            if det > 1.0 {
                let gx = (syy * sxl - sxy * syl) / det;
                let gy = (sxx * syl - sxy * sxl) / det;
                let gn = (gx * gx + gy * gy).sqrt();
                if gn > 0.5 {
                    let ux = gx / gn;
                    let uy = gy / gn;
                    let mut proj: Vec<(f64, [f32; 3])> = valid_pts
                        .iter()
                        .map(|p| ((p.0 as f64 - mx) * ux + (p.1 as f64 - my) * uy, p.2))
                        .collect();
                    proj.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let lo_t = proj[proj.len() / 10].0;
                    let hi_t = proj[(proj.len() * 9) / 10].0;
                    if hi_t - lo_t >= 2.5 {
                        let med_slice = |sl: &[(f64, [f32; 3])]| -> Rgb {
                            let mut rs: Vec<f32> = sl.iter().map(|v| v.1[0]).collect();
                            let mut gs: Vec<f32> = sl.iter().map(|v| v.1[1]).collect();
                            let mut bs: Vec<f32> = sl.iter().map(|v| v.1[2]).collect();
                            rs.sort_by(|a, b| a.total_cmp(b));
                            gs.sort_by(|a, b| a.total_cmp(b));
                            bs.sort_by(|a, b| a.total_cmp(b));
                            let k = sl.len() / 2;
                            Rgb {
                                r: rs[k].round().clamp(0.0, 255.0) as u8,
                                g: gs[k].round().clamp(0.0, 255.0) as u8,
                                b: bs[k].round().clamp(0.0, 255.0) as u8,
                            }
                        };
                        let q = (proj.len() / 5).max(3);
                        let c_lo = med_slice(&proj[..q]);
                        let c_mid = med_slice(&proj[proj.len() / 2 - q / 2..(proj.len() / 2 + q / 2).max(proj.len() / 2 - q / 2 + 1)]);
                        let c_hi = med_slice(&proj[proj.len() - q..]);
                        let cand_plane = Paint::LinearGradient {
                            x1: (mx + lo_t * ux) as f32,
                            y1: (my + lo_t * uy) as f32,
                            x2: (mx + hi_t * ux) as f32,
                            y2: (my + hi_t * uy) as f32,
                            stops: vec![
                                GradientStop { offset: 0.0, color: c_lo },
                                GradientStop { offset: 0.5, color: c_mid },
                                GradientStop { offset: 1.0, color: c_hi },
                            ],
                        };
                        let r3 = eval_paint_samples_rmse(&cand_plane, &valid_pts);
                        if r3 + 0.8 < best_rmse {
                            best_paint = Some(cand_plane);
                        }
                    }
                }
            }
        }
        if let Some(np) = best_paint {
            seg.regions[rid].paint = np;
            fixed += 1;
        }
    }
    fixed
}

pub fn run_material_v26(
    seg: &mut SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    pkt: &InputPacket,
    flags: MaterialV26Flags,
) -> MaterialV26Output {
    let mut out = MaterialV26Output::default();
    if !flags.spike_suppress && !flags.field_unify && !flags.curved_tube_layers {
        return out;
    }
    let w1 = pkt.w1x;
    let h1 = pkt.h1x;
    let scale = pkt.scale.max(1);
    let orig_1x = build_orig_1x(pkt);
    let pure_lbl = build_pure_label_1x(seg, w1, h1, scale);
    let (pure_by_reg, eroded_by_reg) = collect_eroded_1x(&pure_lbl, &orig_1x, w1, h1, seg.regions.len());

    if flags.spike_suppress {
        suppress_bad_stops_v26(seg, &eroded_by_reg, &pure_by_reg, &mut out.stats);
    }
    if flags.curved_tube_layers {
        decompose_curved_tubes_v26(seg, graph, fitted, &orig_1x, &pure_by_reg, w1, &mut out);
    }
    if flags.field_unify {
        unify_color_fields_v26(seg, graph, &orig_1x, &pure_lbl, &eroded_by_reg, &pure_by_reg, w1, h1, &mut out);
    }
    if flags.spike_suppress {
        out.stats.ripple_stops_smoothed += repair_bleached_gradient_tails_v34(seg, &orig_1x, w1, h1, scale);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oklab_roundtrip_ordering() {
        let white = [255.0, 255.0, 255.0];
        let light_blue = [210.0, 232.0, 252.0];
        let dark_red = [180.0, 20.0, 20.0];
        assert!(oklab_dist(white, light_blue) < oklab_dist(white, dark_red));
    }

    #[test]
    fn test_boundary_classifier_protects_true_partitions_and_dissolves_banding() {
        let c1 = classify_boundary([230.0, 40.0, 30.0], [20.0, 120.0, 240.0], 90.0, 95.0, 90.0, 2.0);
        assert_eq!(c1, BoundaryClass::TrueIndependentPartition);
        let c2 = classify_boundary([135.0, 175.0, 215.0], [140.0, 180.0, 220.0], 4.0, 6.0, 8.5, 3.0);
        assert_eq!(c2, BoundaryClass::QuantizedBanding);
        let c3 = classify_boundary([220.0, 240.0, 255.0], [40.0, 140.0, 235.0], 25.0, 30.0, 28.0, 3.0);
        assert_eq!(c3, BoundaryClass::TrueIndependentPartition);
    }

    #[test]
    fn test_spike_reversal_catches_21_pill_hairline() {
        let rev = color_reversal_score([222.0, 247.0, 255.0], [169.0, 149.0, 183.0], [227.0, 244.0, 253.0]);
        assert!(rev >= 50.0);
    }

    #[test]
    fn test_nested_ribbon_alpha_is_monotonic_and_bounded() {
        let a_center = eval_nested_ribbon_alpha(0.0, 10.0, 0.30, 10, 0.88);
        let a_mid = eval_nested_ribbon_alpha(5.0, 10.0, 0.30, 10, 0.88);
        let a_edge = eval_nested_ribbon_alpha(9.5, 10.0, 0.30, 10, 0.88);
        let a_out = eval_nested_ribbon_alpha(11.0, 10.0, 0.30, 10, 0.88);
        assert!(a_center >= a_mid && a_mid >= a_edge && a_edge > 0.0 && a_out == 0.0);
        assert!(a_center <= 0.90);
    }

    #[test]
    fn test_v32_protects_radial_sphere_from_linear_cytoplasm_merge() {
        // A translucent pale-blue sphere over a linear background gradient.
        let sphere_paint = Paint::RadialGradient {
            cx: 531.82,
            cy: 610.15,
            fx: 530.58,
            fy: 610.15,
            r: 26.3,
            sy: 1.0,
            angle_deg: 0.0,
            stops: vec![
                GradientStop { offset: 0.0, color: Rgb { r: 127, g: 181, b: 222 } },
                GradientStop { offset: 1.0, color: Rgb { r: 108, g: 167, b: 205 } },
            ],
        };
        let cyto_paint = Paint::LinearGradient {
            x1: 547.82,
            y1: 673.69,
            x2: 525.82,
            y2: 579.64,
            stops: vec![
                GradientStop { offset: 0.0, color: Rgb { r: 112, g: 167, b: 221 } },
                GradientStop { offset: 1.0, color: Rgb { r: 121, g: 179, b: 228 } },
            ],
        };
        assert!(!can_merge_paint_pair(&sphere_paint, &cyto_paint, 1200, 15000));
        assert!(!can_merge_paint_pair(&cyto_paint, &sphere_paint, 15000, 1200));
        // Synthetic circular disk with subtle radial falloff (core #7fb5de -> rim #6ca7cd)
        let mut disk = Vec::new();
        for iy in -12i32..=12 {
            for ix in -12i32..=12 {
                let d = ((ix * ix + iy * iy) as f32).sqrt() / 12.0;
                if d <= 1.0 {
                    let c = [127.0 + d * (108.0 - 127.0), 181.0 + d * (167.0 - 181.0), 222.0 + d * (205.0 - 222.0)];
                    disk.push((532.0 + ix as f32, 610.0 + iy as f32, c));
                }
            }
        }
        assert!(is_compact_radial_object(&disk));
        // Flat disk must NOT trigger compact-radial guard
        let flat: Vec<_> = disk.iter().map(|&(x, y, _)| (x, y, [115.0, 170.0, 215.0])).collect();
        assert!(!is_compact_radial_object(&flat));
    }

    #[test]
    fn test_v37b_tapered_ribbon_soft_edge_and_shifted_quad_parity() {
        let ops = ribbon_pass_opacities(16, 0.94);
        assert_eq!(ops.len(), 16);
        assert!(ops[0] < 0.08, "Outermost ribbon pass must feather gently, got {}", ops[0]);
        let rem: f32 = ops.iter().map(|&op| 1.0 - op).product();
        assert!(((1.0 - rem) - 0.94).abs() < 1e-3, "Cumulative alpha must match total_opacity");
        // Verify shifted_sub_quad keeps exact normal distance parity on curved spine
        let samples = (0..=48)
            .map(|i| {
                let t = i as f32 / 48.0;
                let mt = 1.0 - t;
                let (p0, p1, p2) = ((0.0f32, 0.0f32), (30.0f32, -20.0f32), (60.0f32, 0.0f32));
                let x = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
                let y = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
                let dx = 2.0 * mt * (p1.0 - p0.0) + 2.0 * t * (p2.0 - p1.0);
                let dy = 2.0 * mt * (p1.1 - p0.1) + 2.0 * t * (p2.1 - p1.1);
                let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
                (t, x, y, dx / dl, dy / dl)
            })
            .collect();
        let sp = QuadSpine { p0: (0.0, 0.0), p1: (30.0, -20.0), p2: (60.0, 0.0), samples };
        let sq = sp.shifted_sub_quad(0.0, 1.0, 5.0);
        let (_, _, _, _, nx, ny) = sp.eval(0.5);
        let (mx, my, _, _, _, _) = sp.eval(0.5);
        let (_, d_shift, _) = sq.project(mx + 5.0 * nx, my + 5.0 * ny);
        assert!(d_shift < 0.35, "Shifted quad must pass through exact normal offset, got {}", d_shift);
    }
}
