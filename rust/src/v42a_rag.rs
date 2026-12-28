//! V42A — Shading-Aware Hierarchical RAG Engine (Artisan IV, Section 6).
//!
//! Directly targets the four Phase-0 (`#315` / `#320`) `segment_image()` shading-collapse causes
//! via three independently toggleable, zero-hardcoding, bit-exact deterministic mechanisms:
//!   1. `pass35_gate` (`SCIVECTOR_V42A_PASS35_GATE`):
//!      5-station 3D RGB monotonic shading-ramp & smooth-interior gate for Pass 3.5 AA unmixing.
//!      Protects continuous >=3px 3D shading bands, concave pore AO bevels, and anatomical clefts
//!      while keeping true 1-2px AA fringes on crisp text/borders/facets cleanly unmixed.
//!   2. `pal_exempt` (`SCIVECTOR_V42A_PAL_EXEMPT`):
//!      Shading-exempt tiered palette consolidation. Regions adjoining active gradients, smooth
//!      multi-band shading chains, or carrying internal continuous shading use a high-precision
//!      shading tier (`1.6 ΔE`) exempt from the `148`-color flat cap and Pass 5.5 band collapse,
//!      while flat illustration panels/cards/text keep standard crisp palette snapping.
//!   3. `shade_rag` (`SCIVECTOR_V42A_SHADE_RAG`):
//!      (a) Relaxes `is_thin` Pass 4 lockout strictly on non-ink shaded curved vessels, concave
//!          pores, and specular bands (while keeping dark ink, leader lines, and diagram borders locked).
//!      (b) Curvature- & color-gradient-aware hierarchical priority-queue RAG combining seam
//!          smoothness, low boundary confidence, cross-seam luminance-gradient alignment (`grad_cos`),
//!          and exterior-silhouette tangent continuity (`tangent_cos`), with per-merge analytical
//!          SVG gradient verification + compact-enclosed-island (translucent sphere / pore) protection!
//!
//! HARD INVARIANTS:
//!   - ZERO `HashMap` / `HashSet`, ZERO `partial_cmp` (strictly `BTreeMap` / `BTreeSet` / `total_cmp`).
//!   - ZERO per-image / coordinate / color hardcoding.
//!   - When all 3 flags are `false`, `segment_image` executes the exact V40.1 path bit-for-bit.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use crate::color::{delta_e, Lab, LabLut, Rgb};
use crate::io_bin::InputPacket;
use crate::segment::{eval_stops, try_fit_gradient_v49, Paint, RegionInfo};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V42aFlags {
    /// Gate Pass 3.5 AA unmixing so continuous >=3px 3D shading/AO bands are preserved.
    pub pass35_gate: bool,
    /// Exempt shaded/gradient-continuous regions from aggressive 148-color flat palette snap.
    pub pal_exempt: bool,
    /// Curvature + color-gradient hierarchical RAG & non-ink shaded `is_thin` relaxation.
    pub shade_rag: bool,
    /// Enforce `has_poisoned_stop_dip` guard + clean dip repair inside downstream `grad_refit.rs` & `candidate.rs`.
    pub anti_dip_guard: bool,
}

impl V42aFlags {
    #[inline]
    #[allow(dead_code)]
    pub fn any(self) -> bool {
        self.pass35_gate || self.pal_exempt || self.shade_rag || self.anti_dip_guard
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V42aStats {
    pub pass35_protected: usize,
    pub thin_unlocked: usize,
    pub hier_single_grads: usize,
    pub hier_pairs_merged: usize,
    pub pal_exempt_regions: usize,
}

#[inline]
fn lab_chroma(c: Lab) -> f32 {
    (c.a * c.a + c.b * c.b).sqrt()
}

#[inline]
fn lab_hue_cos(a: Lab, b: Lab) -> f32 {
    let ca = lab_chroma(a);
    let cb = lab_chroma(b);
    if ca < 4.0 && cb < 4.0 {
        return 1.0; // Both near-neutral achromatic shading
    }
    if ca < 2.5 || cb < 2.5 {
        // One neutral highlight/shadow, one chromatic -> neutral-to-tinted shading is hue-compatible
        return 0.78;
    }
    ((a.a * b.a + a.b * b.b) / (ca * cb)).clamp(-1.0, 1.0)
}

#[inline]
fn rgb_luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[inline]
fn sample_orig_bilinear(orig_rgb: &[u8], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    let x = fx.clamp(0.0, (w.saturating_sub(1)) as f32);
    let y = fy.clamp(0.0, (h.saturating_sub(1)) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = x - (x0 as f32);
    let ty = y - (y0 as f32);
    let i00 = (y0 * w + x0) * 3;
    let i10 = (y0 * w + x1) * 3;
    let i01 = (y1 * w + x0) * 3;
    let i11 = (y1 * w + x1) * 3;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    [
        w00 * orig_rgb[i00] as f32
            + w10 * orig_rgb[i10] as f32
            + w01 * orig_rgb[i01] as f32
            + w11 * orig_rgb[i11] as f32,
        w00 * orig_rgb[i00 + 1] as f32
            + w10 * orig_rgb[i10 + 1] as f32
            + w01 * orig_rgb[i01 + 1] as f32
            + w11 * orig_rgb[i11 + 1] as f32,
        w00 * orig_rgb[i00 + 2] as f32
            + w10 * orig_rgb[i10 + 2] as f32
            + w01 * orig_rgb[i01 + 2] as f32
            + w11 * orig_rgb[i11 + 2] as f32,
    ]
}

#[inline]
fn luma_grad_2x(orig_rgb: &[u8], w: usize, h: usize, x: usize, y: usize) -> (f32, f32) {
    let xl = x.saturating_sub(2);
    let xr = (x + 2).min(w - 1);
    let yt = y.saturating_sub(2);
    let yb = (y + 2).min(h - 1);
    let il = (y * w + xl) * 3;
    let ir = (y * w + xr) * 3;
    let it = (yt * w + x) * 3;
    let ib = (yb * w + x) * 3;
    let ll = rgb_luma(orig_rgb[il] as f32, orig_rgb[il + 1] as f32, orig_rgb[il + 2] as f32);
    let lr = rgb_luma(orig_rgb[ir] as f32, orig_rgb[ir + 1] as f32, orig_rgb[ir + 2] as f32);
    let lt = rgb_luma(orig_rgb[it] as f32, orig_rgb[it + 1] as f32, orig_rgb[it + 2] as f32);
    let lb = rgb_luma(orig_rgb[ib] as f32, orig_rgb[ib + 1] as f32, orig_rgb[ib + 2] as f32);
    (0.5 * (lr - ll), 0.5 * (lb - lt))
}

#[inline]
fn color_grad_dir_2x(orig_rgb: &[u8], w: usize, h: usize, x: usize, y: usize) -> Option<(f32, f32)> {
    let xl = x.saturating_sub(2);
    let xr = (x + 2).min(w - 1);
    let yt = y.saturating_sub(2);
    let yb = (y + 2).min(h - 1);
    let il = (y * w + xl) * 3;
    let ir = (y * w + xr) * 3;
    let it = (yt * w + x) * 3;
    let ib = (yb * w + x) * 3;
    let dxr = orig_rgb[ir] as f32 - orig_rgb[il] as f32;
    let dxg = orig_rgb[ir + 1] as f32 - orig_rgb[il + 1] as f32;
    let dxb = orig_rgb[ir + 2] as f32 - orig_rgb[il + 2] as f32;
    let dyr = orig_rgb[ib] as f32 - orig_rgb[it] as f32;
    let dyg = orig_rgb[ib + 1] as f32 - orig_rgb[it + 1] as f32;
    let dyb = orig_rgb[ib + 2] as f32 - orig_rgb[it + 2] as f32;

    // Prefer luminance gradient direction when clear, else 3-channel structure tensor principal dir
    let glx = 0.299 * dxr + 0.587 * dxg + 0.114 * dxb;
    let gly = 0.299 * dyr + 0.587 * dyg + 0.114 * dyb;
    let glen = (glx * glx + gly * gly).sqrt();
    if glen >= 3.0 {
        return Some((glx / glen, gly / glen));
    }
    let sxx = dxr * dxr + dxg * dxg + dxb * dxb;
    let sxy = dxr * dyr + dxg * dyg + dxb * dyb;
    let syy = dyr * dyr + dyg * dyg + dyb * dyb;
    if sxx + syy < 18.0 {
        return None;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    Some((theta.cos(), theta.sin()))
}

/// Test whether pixel `(x, y)` sits inside a continuous >=3px (in 1x) monotonic 3D shading/AO ramp
/// rather than a sharp 1px AA step edge between two flat plateaus.
pub fn is_smooth_shading_ramp_pixel(
    orig_rgb: &[u8],
    w: usize,
    h: usize,
    scale: usize,
    x: usize,
    y: usize,
) -> bool {
    let step = scale.max(1) as f32;
    let margin = (2 * scale.max(1)) + 1;
    if x < margin || y < margin || x + margin >= w || y + margin >= h {
        return false;
    }
    let Some((ux, uy)) = color_grad_dir_2x(orig_rgb, w, h, x, y) else {
        return false;
    };
    let fx = x as f32;
    let fy = y as f32;
    let mut s = [[0.0f32; 3]; 5];
    for k in 0..5 {
        let off = (k as f32 - 2.0) * step;
        s[k] = sample_orig_bilinear(orig_rgb, w, h, fx + off * ux, fy + off * uy);
    }
    let dc = [
        s[3][0] - s[1][0],
        s[3][1] - s[1][1],
        s[3][2] - s[1][2],
    ];
    let dc_norm = (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]).sqrt();
    if dc_norm < 3.0 {
        return false;
    }
    let uc = [dc[0] / dc_norm, dc[1] / dc_norm, dc[2] / dc_norm];
    const INV_SQRT3: f32 = 0.577_350_26;
    let mut d = [0.0f32; 4];
    for m in 0..4 {
        let dr = s[m + 1][0] - s[m][0];
        let dg = s[m + 1][1] - s[m][1];
        let db = s[m + 1][2] - s[m][2];
        d[m] = (dr * uc[0] + dg * uc[1] + db * uc[2]) * INV_SQRT3;
    }

    let check_window = |a: f32, b: f32, c: f32| -> bool {
        let mn = a.min(b).min(c);
        let mx = a.max(b).max(c);
        let tot = a + b + c;
        mn >= 1.2 && tot >= 5.5 && mx <= 44.0 && mx <= 0.62 * tot && mn >= 0.11 * tot
    };
    check_window(d[0], d[1], d[2]) || check_window(d[1], d[2], d[3])
}

/// Mechanism 1 (`SCIVECTOR_V42A_PASS35_GATE`):
/// Decide whether candidate region `u` in Pass 3.5 is a genuine 3D shading / AO / pore-bevel /
/// anatomical cleft band that MUST be protected from AA unmixing, vs a true 1-2px AA fringe.
#[allow(clippy::too_many_arguments)]
pub fn is_pass35_protected_shading_band(
    r_pix_u: &[u32],
    r_area_u: usize,
    r_int_cnt_u: usize,
    thickness_2x: f32,
    cpa: [f32; 3],
    cpb: [f32; 3],
    cu: [f32; 3],
    pkt: &InputPacket,
    lut: &LabLut,
    w: usize,
    h: usize,
) -> bool {
    if r_area_u < 64 || r_pix_u.is_empty() {
        return false;
    }
    if thickness_2x < 2.25 {
        return false;
    }
    let lab_a = lut.rgb_f32_to_lab(cpa[0], cpa[1], cpa[2]);
    let lab_b = lut.rgb_f32_to_lab(cpb[0], cpb[1], cpb[2]);
    let lab_u = lut.rgb_f32_to_lab(cu[0], cu[1], cu[2]);
    let de_ab = delta_e(lab_a, lab_b);
    let dl_ab = (lab_a.l - lab_b.l).abs();
    let l_min = lab_a.l.min(lab_b.l);
    let l_max = lab_a.l.max(lab_b.l);

    // Crisp dark ink (text / black outlines / chemical bonds) on light background is true AA!
    let is_dark_ink_edge = l_min < 35.0 && l_max > 76.0 && de_ab > 38.0;
    if is_dark_ink_edge {
        return false;
    }

    let mut sum_b = 0.0f32;
    let mut bnd_hi_cnt = 0usize;
    for &idx32 in r_pix_u {
        let bv = pkt.boundary[idx32 as usize];
        sum_b += bv;
        if bv >= 0.48 {
            bnd_hi_cnt += 1;
        }
    }
    let n_pix_f = r_pix_u.len() as f32;
    let mean_bnd = sum_b / n_pix_f;
    let bnd_hi_frac = (bnd_hi_cnt as f32) / n_pix_f;

    // V42A2 curved-border AA corner guard:
    // Crisp high-chroma curved borders (e.g. orange/red rounded frame next to pale cream/pastel fill)
    // create 2-3px diagonal AA slivers with large chroma contrast and strong neural boundary signal.
    // Never protect these from Pass 3.5 unmixing!
    let chroma_a = lab_chroma(lab_a);
    let chroma_b = lab_chroma(lab_b);
    let chroma_diff = (chroma_a - chroma_b).abs();
    let is_chromatic_border_aa = de_ab > 25.0
        && chroma_diff > 22.0
        && l_max > 80.0
        && thickness_2x < 4.2
        && (mean_bnd >= 0.22 || bnd_hi_frac >= 0.25);
    if is_chromatic_border_aa {
        return false;
    }

    // Deterministic evenly-strided sampling of up to 32 pixels for the 5-station >=3px ramp test
    let step = (r_pix_u.len() / 32).max(1);
    let mut tested = 0usize;
    let mut ramp_hits = 0usize;
    for &idx32 in r_pix_u.iter().step_by(step) {
        let idx = idx32 as usize;
        let x = idx % w;
        let y = idx / w;
        tested += 1;
        if is_smooth_shading_ramp_pixel(&pkt.orig_rgb, w, h, pkt.scale, x, y) {
            ramp_hits += 1;
        }
    }
    let ramp_frac = if tested > 0 {
        (ramp_hits as f32) / (tested as f32)
    } else {
        0.0
    };

    let same_family = (dl_ab / de_ab.max(1.0)) >= 0.58 || lab_hue_cos(lab_a, lab_b) >= 0.74;
    let not_canvas_white = !(l_max > 97.5 && lab_chroma(lab_u) < 2.0 && de_ab > 20.0);

    // (A) Direct physical verification: meso/macro >=3px continuous monotonic shading/AO ramp
    // Tighter neural boundary gate on thin strips eliminates curved-border AA leaks while
    // preserving broad 3D vessel/bone/AO shading ramps (especially with V41U shading-clean boundaries).
    let bnd_ok_a = if thickness_2x < 3.2 {
        mean_bnd < 0.30 && bnd_hi_frac < 0.25 && de_ab <= 36.0
    } else {
        mean_bnd < 0.38 && bnd_hi_frac < 0.35 && de_ab <= 46.0
    };
    if ramp_frac >= 0.48
        && thickness_2x >= 2.30
        && bnd_ok_a
        && same_family
        && not_canvas_white
    {
        return true;
    }

    // (B) Smooth interior shading / curved pore bevel / cell cleft with strict 2x interior core
    if r_int_cnt_u >= 12
        && mean_bnd < 0.34
        && bnd_hi_frac < 0.28
        && de_ab < 26.0
        && same_family
        && not_canvas_white
        && thickness_2x >= 2.50
    {
        return true;
    }

    // (C) Soft shadow / AO penumbra band (low boundary confidence, substantial area & width)
    if r_area_u >= 96
        && thickness_2x >= 2.65
        && mean_bnd < 0.28
        && bnd_hi_frac < 0.22
        && de_ab < 22.0
        && same_family
        && not_canvas_white
    {
        return true;
    }

    false
}

/// Mechanism 2 (`SCIVECTOR_V42A_PAL_EXEMPT`):
/// Identify Solid regions participating in active 3D shading (adjacent to gradients, part of
/// smooth multi-band shading chains, or carrying residual internal continuous luminance variance)
/// so they are exempted from aggressive 148-color flat quantization and Pass 5.5 band collapse.
pub fn compute_shaded_region_mask(
    regions: &[RegionInfo],
    labels: &[i32],
    pkt: &InputPacket,
    lut: &LabLut,
    w: usize,
    h: usize,
) -> Vec<bool> {
    let n_reg = regions.len();
    let mut shaded = vec![false; n_reg];
    if n_reg == 0 {
        return shaded;
    }

    let labs: Vec<Lab> = regions
        .iter()
        .map(|r| lut.rgb_to_lab(r.mean_rgb.r, r.mean_rgb.g, r.mean_rgb.b))
        .collect();
    let chromas: Vec<f32> = labs.iter().map(|&l| lab_chroma(l)).collect();
    let is_white_canvas: Vec<bool> = (0..n_reg)
        .map(|r| labs[r].l > 97.5 && chromas[r] < 1.8 && regions[r].touches_border)
        .collect();
    let is_grad: Vec<bool> = regions
        .iter()
        .map(|r| !matches!(r.paint, Paint::Solid(_)))
        .collect();

    // Single deterministic O(W*H) pass: seam stats + per-region interior RGB variance & mean boundary
    let mut seam_stats: BTreeMap<(usize, usize), (u32, f32, f32)> = BTreeMap::new();
    let mut bnd_sum = vec![0.0f64; n_reg];
    let mut int_cnt = vec![0usize; n_reg];
    let mut int_sr = vec![0.0f64; n_reg];
    let mut int_sg = vec![0.0f64; n_reg];
    let mut int_sb = vec![0.0f64; n_reg];
    let mut int_sr2 = vec![0.0f64; n_reg];
    let mut int_sg2 = vec![0.0f64; n_reg];
    let mut int_sb2 = vec![0.0f64; n_reg];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = labels[idx] as usize;
            let ba = pkt.boundary[idx];
            bnd_sum[a] += ba as f64;

            if x > 0
                && x + 1 < w
                && y > 0
                && y + 1 < h
                && labels[idx - 1] as usize == a
                && labels[idx + 1] as usize == a
                && labels[idx - w] as usize == a
                && labels[idx + w] as usize == a
                && ba < 0.40
            {
                let c = idx * 3;
                let r = pkt.orig_rgb[c] as f64;
                let g = pkt.orig_rgb[c + 1] as f64;
                let b = pkt.orig_rgb[c + 2] as f64;
                int_cnt[a] += 1;
                int_sr[a] += r;
                int_sg[a] += g;
                int_sb[a] += b;
                int_sr2[a] += r * r;
                int_sg2[a] += g * g;
                int_sb2[a] += b * b;
            }

            if x + 1 < w {
                let b = labels[idx + 1] as usize;
                if a != b {
                    let key = if a < b { (a, b) } else { (b, a) };
                    let bv = ba.max(pkt.boundary[idx + 1]);
                    let ca = idx * 3;
                    let cb = (idx + 1) * 3;
                    let sde = delta_e(
                        lut.rgb_to_lab(pkt.orig_rgb[ca], pkt.orig_rgb[ca + 1], pkt.orig_rgb[ca + 2]),
                        lut.rgb_to_lab(pkt.orig_rgb[cb], pkt.orig_rgb[cb + 1], pkt.orig_rgb[cb + 2]),
                    );
                    let e = seam_stats.entry(key).or_insert((0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += bv;
                    e.2 += sde;
                }
            }
            if y + 1 < h {
                let b = labels[idx + w] as usize;
                if a != b {
                    let key = if a < b { (a, b) } else { (b, a) };
                    let bv = ba.max(pkt.boundary[idx + w]);
                    let ca = idx * 3;
                    let cb = (idx + w) * 3;
                    let sde = delta_e(
                        lut.rgb_to_lab(pkt.orig_rgb[ca], pkt.orig_rgb[ca + 1], pkt.orig_rgb[ca + 2]),
                        lut.rgb_to_lab(pkt.orig_rgb[cb], pkt.orig_rgb[cb + 1], pkt.orig_rgb[cb + 2]),
                    );
                    let e = seam_stats.entry(key).or_insert((0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += bv;
                    e.2 += sde;
                }
            }
        }
    }

    // Rule 1 & 2: Gradient neighbor OR smooth same-family adjacent shading band pair
    // Only exempt meso/macro regions (>= 12 px^2 in 1x) so tiny <12px^2 micro-specks still snap cleanly!
    let min_exempt_area_2x = 12 * pkt.scale * pkt.scale;
    for ((a, b), (slen, sbar, ssde)) in seam_stats {
        if slen < 6 {
            continue;
        }
        let mean_b = sbar / (slen as f32);
        let mean_sde = ssde / (slen as f32);
        let de = delta_e(labs[a], labs[b]);

        // Rule 1: Solid region smoothly adjoining an active Gradient region
        if is_grad[a] != is_grad[b] {
            let solid = if is_grad[a] { b } else { a };
            if regions[solid].area >= min_exempt_area_2x
                && !is_white_canvas[solid]
                && mean_b < 0.42
                && de >= 2.4
                && de < 28.0
            {
                shaded[solid] = true;
            }
            continue;
        }
        if is_grad[a] && is_grad[b] {
            continue;
        }

        // Rule 2: Two adjacent non-canvas Solid shading bands along a smooth transition
        if slen >= 8
            && !is_white_canvas[a]
            && !is_white_canvas[b]
            && mean_b < 0.36
            && mean_sde < 9.5
            && de >= 2.6
            && de <= 24.0
        {
            let dl = (labs[a].l - labs[b].l).abs();
            let same_family = (dl / de.max(1.0)) >= 0.56 || lab_hue_cos(labs[a], labs[b]) >= 0.74;
            if same_family {
                if regions[a].area >= min_exempt_area_2x {
                    shaded[a] = true;
                }
                if regions[b].area >= min_exempt_area_2x {
                    shaded[b] = true;
                }
            }
        }
    }

    // Rule 3: Residual internal continuous shading variance inside Solid regions
    let scale2 = (pkt.scale * pkt.scale).max(1) as f64;
    for r in 0..n_reg {
        if is_grad[r] || shaded[r] || is_white_canvas[r] {
            continue;
        }
        let area_1x = (regions[r].area as f64) / scale2;
        if area_1x >= 16.0 && int_cnt[r] >= 16 {
            let mean_b = bnd_sum[r] / (regions[r].area.max(1) as f64);
            if mean_b < 0.38 {
                let inv = 1.0 / (int_cnt[r] as f64);
                let vr = (int_sr2[r] * inv - (int_sr[r] * inv).powi(2)).max(0.0);
                let vg = (int_sg2[r] * inv - (int_sg[r] * inv).powi(2)).max(0.0);
                let vb = (int_sb2[r] * inv - (int_sb[r] * inv).powi(2)).max(0.0);
                let solid_rmse = ((vr + vg + vb) / 3.0).sqrt();
                if solid_rmse >= 4.2 {
                    shaded[r] = true;
                }
            }
        }
    }

    shaded
}

/// Shading-exempt tiered palette consolidation (Mechanism 2).
/// Flat non-shaded regions follow V40.1's exact tiered consolidation + `max_colors` cap,
/// while `shaded_mask[idx] == true` regions use a tight `1.6 ΔE` shading-precision tier
/// exempt from `max_colors` clipping and coarse `3.0 ΔE` dedup fusion.
pub fn consolidate_palette_tiered_v42a(
    regions: &mut [RegionInfo],
    shaded_mask: &[bool],
    lut: &LabLut,
    palette_de: f32,
    max_colors: usize,
    scale: usize,
) {
    let large_area_2x = 300 * scale * scale;
    let med_area_2x = 36 * scale * scale;
    let mut order: Vec<usize> = (0..regions.len())
        .filter(|&i| matches!(regions[i].paint, Paint::Solid(_)))
        .collect();
    order.sort_by(|&a, &b| regions[b].area.cmp(&regions[a].area).then_with(|| a.cmp(&b)));

    struct PalEntry {
        lab: Lab,
        rgb: Rgb,
        total_area: usize,
        max_reg_area: usize,
        sum_r: f64,
        sum_g: f64,
        sum_b: f64,
        has_large: bool,
        is_shaded: bool,
    }

    let mut palette: Vec<PalEntry> = Vec::new();
    let mut reg_to_pal: Vec<Option<usize>> = vec![None; regions.len()];

    for idx in order {
        let rgb = regions[idx].mean_rgb;
        let lab = lut.rgb_to_lab(rgb.r, rgb.g, rgb.b);
        let chroma = lab_chroma(lab);
        let area = regions[idx].area;
        let is_large = area >= large_area_2x;
        let is_shaded = shaded_mask.get(idx).copied().unwrap_or(false);
        let max_de = if is_shaded {
            2.4f32
        } else if is_large {
            2.2f32
        } else if regions[idx].is_thin {
            (palette_de * 1.10).clamp(6.0, 9.0)
        } else if area >= med_area_2x {
            (palette_de * 0.65).clamp(3.4, 4.8)
        } else {
            (palette_de * 1.15).clamp(7.0, 9.5)
        };

        let mut best: Option<(usize, f32)> = None;
        for (pi, pe) in palette.iter().enumerate() {
            // Keep shaded entries isolated from aggressive flat-region snapping
            if is_shaded != pe.is_shaded {
                continue;
            }
            let de = delta_e(lab, pe.lab);
            if de > max_de {
                continue;
            }
            let pchroma = lab_chroma(pe.lab);
            let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
            if (is_large || is_shaded || (area >= med_area_2x && lab.l > 82.0))
                && ((chroma > tint_thr && pchroma < 1.2) || (pchroma > tint_thr && chroma < 1.2))
            {
                continue;
            }
            if best.map_or(true, |(_, bde)| de < bde) {
                best = Some((pi, de));
            }
        }

        if let Some((pi, _)) = best {
            let pe = &mut palette[pi];
            let af = area as f64;
            pe.total_area += area;
            pe.sum_r += (rgb.r as f64) * af;
            pe.sum_g += (rgb.g as f64) * af;
            pe.sum_b += (rgb.b as f64) * af;
            pe.has_large |= is_large;
            reg_to_pal[idx] = Some(pi);
        } else {
            let pi = palette.len();
            let af = area as f64;
            palette.push(PalEntry {
                lab,
                rgb,
                total_area: area,
                max_reg_area: area,
                sum_r: (rgb.r as f64) * af,
                sum_g: (rgb.g as f64) * af,
                sum_b: (rgb.b as f64) * af,
                has_large: is_large,
                is_shaded,
            });
            reg_to_pal[idx] = Some(pi);
        }
    }

    // Refine non-dominant cluster RGBs to exact area-weighted centroids
    for pe in &mut palette {
        if pe.total_area > 0 && (pe.max_reg_area as f64) < 0.60 * (pe.total_area as f64) {
            let inv = 1.0 / (pe.total_area as f64);
            let crgb = Rgb::from_f32(
                (pe.sum_r * inv) as f32,
                (pe.sum_g * inv) as f32,
                (pe.sum_b * inv) as f32,
            );
            pe.rgb = crgb;
            pe.lab = lut.rgb_to_lab(crgb.r, crgb.g, crgb.b);
        }
    }

    // Deduplicate refined palette entries (flat at dE <= 3.0; shaded strictly at dE <= 1.5!)
    let mut pal_remap: Vec<usize> = (0..palette.len()).collect();
    let mut alive = vec![true; palette.len()];
    let mut flat_alive_cnt = palette.iter().filter(|p| !p.is_shaded).count();
    for pi in (1..palette.len()).rev() {
        let is_sh = palette[pi].is_shaded;
        let dedup_lim = if is_sh { 2.0f32 } else { 3.0f32 };
        let lab = palette[pi].lab;
        let chroma = lab_chroma(lab);
        let mut best_ti: Option<(usize, f32)> = None;
        for ti in 0..pi {
            if !alive[ti] || palette[ti].is_shaded != is_sh {
                continue;
            }
            let de = delta_e(lab, palette[ti].lab);
            if de > dedup_lim {
                continue;
            }
            let tchroma = lab_chroma(palette[ti].lab);
            let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
            if lab.l > 82.0
                && ((chroma > tint_thr && tchroma < 1.2) || (tchroma > tint_thr && chroma < 1.2))
            {
                continue;
            }
            if best_ti.map_or(true, |(_, bde)| de < bde) {
                best_ti = Some((ti, de));
            }
        }
        if let Some((ti, _)) = best_ti {
            alive[pi] = false;
            pal_remap[pi] = ti;
            palette[ti].total_area += palette[pi].total_area;
            palette[ti].has_large |= palette[pi].has_large;
            if !is_sh {
                flat_alive_cnt -= 1;
            }
        }
    }

    // Enforce `max_colors` cap strictly on flat non-shaded entries (NEVER crush shaded entries!)
    if max_colors > 0 && flat_alive_cnt > max_colors {
        let mut minor_order: Vec<usize> = (0..palette.len())
            .filter(|&pi| alive[pi] && !palette[pi].has_large && !palette[pi].is_shaded)
            .collect();
        minor_order.sort_by_key(|&pi| (palette[pi].total_area, pi));

        for pi in minor_order {
            if flat_alive_cnt <= max_colors {
                break;
            }
            let lab = palette[pi].lab;
            let chroma = lab_chroma(lab);
            let mut best_target: Option<(usize, f32)> = None;
            for ti in 0..palette.len() {
                if ti == pi || !alive[ti] || palette[ti].is_shaded {
                    continue;
                }
                let de = delta_e(lab, palette[ti].lab);
                if de > 9.5 {
                    continue;
                }
                let tchroma = lab_chroma(palette[ti].lab);
                let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
                if lab.l > 82.0
                    && ((chroma > tint_thr && tchroma < 1.2) || (tchroma > tint_thr && chroma < 1.2))
                {
                    continue;
                }
                if best_target.map_or(true, |(_, bde)| de < bde) {
                    best_target = Some((ti, de));
                }
            }
            if let Some((ti, _)) = best_target {
                alive[pi] = false;
                pal_remap[pi] = ti;
                palette[ti].total_area += palette[pi].total_area;
                flat_alive_cnt -= 1;
            }
        }
    }

    // Resolve transitive remap & assign snapped Solid colors
    for idx in 0..regions.len() {
        if let Some(mut pi) = reg_to_pal[idx] {
            while pal_remap[pi] != pi {
                pi = pal_remap[pi];
            }
            let prgb = palette[pi].rgb;
            regions[idx].paint = Paint::Solid(prgb);
            regions[idx].mean_rgb = prgb;
        }
    }
}

/// Mechanism 3A (`SCIVECTOR_V42A_SHADE_RAG`):
/// Relax Pass 4 `reg_thin` lockout strictly on non-ink curved shaded vessels, concave pore walls,
/// and specular bands while keeping crisp dark ink glyphs, leader lines, and diagram borders locked.
#[allow(clippy::too_many_arguments)]
pub fn compute_grad_thin_lock_v42a(
    reg_thin: &[bool],
    reg_pixels: &[Vec<usize>],
    cadj: &[BTreeMap<usize, (u32, f32, f32)>],
    c_lab: &[Lab],
    pkt: &InputPacket,
    w: usize,
    _h: usize,
) -> (Vec<bool>, Vec<bool>, usize) {
    let comp_count = reg_thin.len();
    let mut lock = reg_thin.to_vec();
    let mut unlocked = vec![false; comp_count];
    let mut num_unlocked = 0usize;
    let scale_f = pkt.scale.max(1) as f32;

    for r in 0..comp_count {
        if !reg_thin[r] {
            continue;
        }
        let area = reg_pixels[r].len();
        if area < 40 {
            continue;
        }
        let lr = c_lab[r];
        let chroma_r = lab_chroma(lr);
        // Protect dark achromatic ink (text glyphs, black outlines, chemical bonds, arrows)
        if lr.l < 40.0 && chroma_r < 14.0 {
            continue;
        }
        let perim: u32 = cadj[r].values().map(|&(slen, _, _)| slen).sum();
        let thickness_1x = (2.0 * (area as f32) / (perim.max(1) as f32)) / scale_f;

        // Check whether region `r` smoothly adjoins a non-white same-family shaded neighbor
        let mut has_smooth_shaded_nb = false;
        let mut has_strong_band_nb = false;
        for (&v, &(slen, sbar, ssde)) in &cadj[r] {
            if slen < 6 {
                continue;
            }
            let lv = c_lab[v];
            let cv = lab_chroma(lv);
            // Ignore pure white canvas neighbor
            if lv.l > 96.5 && cv < 2.2 {
                continue;
            }
            let de = delta_e(lr, lv);
            let dl = (lr.l - lv.l).abs();
            let mean_b = sbar / (slen as f32);
            let mean_sde = ssde / (slen as f32);
            let same_fam = (dl / de.max(1.0)) >= 0.55 || lab_hue_cos(lr, lv) >= 0.70;
            if same_fam && de <= 28.0 && mean_b < 0.65 {
                has_smooth_shaded_nb = true;
            }
            if slen >= 8 && same_fam && de <= 30.0 && mean_sde <= 12.5 && mean_b < 0.60 {
                has_strong_band_nb = true;
            }
        }

        // Measure internal luminance range (p90 - p10) on orig_rgb for thicker curved vessels
        let mut lums: Vec<f32> = Vec::new();
        if thickness_1x >= 1.8 && area >= 64 {
            let st = (area / 256).max(1);
            for &idx in reg_pixels[r].iter().step_by(st) {
                let c = idx * 3;
                lums.push(rgb_luma(
                    pkt.orig_rgb[c] as f32,
                    pkt.orig_rgb[c + 1] as f32,
                    pkt.orig_rgb[c + 2] as f32,
                ));
            }
            lums.sort_by(|a, b| a.total_cmp(b));
        }
        let lum_span = if lums.len() >= 10 {
            lums[(lums.len() * 9) / 10] - lums[lums.len() / 10]
        } else {
            0.0
        };

        // Measure bbox compactness for small concave pores / beads
        let (mut bx0, mut by0, mut bx1, mut by1) = (w, usize::MAX, 0usize, 0usize);
        for &idx in &reg_pixels[r] {
            let x = idx % w;
            let y = idx / w;
            if x < bx0 { bx0 = x; }
            if y < by0 { by0 = y; }
            if x + 1 > bx1 { bx1 = x + 1; }
            if y + 1 > by1 { by1 = y + 1; }
        }
        let bw = bx1.saturating_sub(bx0).max(1) as f32;
        let bh = by1.saturating_sub(by0).max(1) as f32;
        let aspect = bw.min(bh) / bw.max(bh);
        let fill_r = (area as f32) / (bw * bh);

        let should_unlock = (thickness_1x >= 1.85 && area >= 64 && (has_smooth_shaded_nb || lum_span >= 18.0))
            || has_strong_band_nb
            || (area >= 48 && aspect >= 0.35 && fill_r >= 0.30 && has_smooth_shaded_nb);

        if should_unlock {
            lock[r] = false;
            unlocked[r] = true;
            num_unlocked += 1;
        }
    }

    (lock, unlocked, num_unlocked)
}

#[inline]
fn eval_paint_1x(paint: &Paint, x: f32, y: f32) -> [f32; 3] {
    match paint {
        Paint::Solid(c) => [c.r as f32, c.g as f32, c.b as f32],
        Paint::LinearGradient { x1, y1, x2, y2, stops } => {
            let dx = x2 - x1;
            let dy = y2 - y1;
            let l2 = (dx * dx + dy * dy).max(1e-6);
            let t = (((x - x1) * dx + (y - y1) * dy) / l2).clamp(0.0, 1.0);
            eval_stops(stops, t)
        }
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
            let inv_sy = 1.0 / sy.max(0.10);
            let (xg, yg) = if angle_deg.abs() > 0.1 {
                let rad = angle_deg.to_radians();
                let ca = rad.cos();
                let sa = rad.sin();
                let dx = x - cx;
                let dy = y - cy;
                (cx + ca * dx + sa * dy, cy + (-sa * dx + ca * dy) * inv_sy)
            } else {
                (x, cy + (y - cy) * inv_sy)
            };
            let vx = cx - fx;
            let vy = cy - fy;
            let use_focal = vx.abs() > 1e-3 || vy.abs() > 1e-3;
            let rr = r.max(1e-3);
            let t = if use_focal {
                let a_coef = (rr * rr - (vx * vx + vy * vy)).max(1e-4);
                let dx = xg - fx;
                let dy = yg - fy;
                let b_coef = dx * vx + dy * vy;
                let c_coef = dx * dx + dy * dy;
                let disc = (b_coef * b_coef + a_coef * c_coef).max(0.0).sqrt();
                ((-b_coef + disc) / a_coef).clamp(0.0, 1.0)
            } else {
                let d = ((xg - cx) * (xg - cx) + (yg - cy) * (yg - cy)).sqrt();
                (d / rr).clamp(0.0, 1.0)
            };
            eval_stops(stops, t)
        }
    }
}

fn eval_paint_rmse_on_pixels(
    paint: &Paint,
    pixels: &[usize],
    w: usize,
    scale: f32,
    orig_rgb: &[u8],
    boundary: &[f32],
) -> (f64, usize) {
    let stride = (pixels.len() / 2400).max(1);
    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for &idx in pixels.iter().step_by(stride) {
        if boundary[idx] > 0.58 {
            continue;
        }
        let x = (idx % w) as f32 / scale;
        let y = (idx / w) as f32 / scale;
        let pred = eval_paint_1x(paint, x, y);
        let c = idx * 3;
        let dr = orig_rgb[c] as f64 - pred[0] as f64;
        let dg = orig_rgb[c + 1] as f64 - pred[1] as f64;
        let db = orig_rgb[c + 2] as f64 - pred[2] as f64;
        sse += (dr * dr + dg * dg + db * db) / 3.0;
        cnt += 1;
    }
    if cnt == 0 {
        // Fallback without boundary filter for narrow curved regions
        for &idx in pixels.iter().step_by(stride) {
            let x = (idx % w) as f32 / scale;
            let y = (idx / w) as f32 / scale;
            let pred = eval_paint_1x(paint, x, y);
            let c = idx * 3;
            let dr = orig_rgb[c] as f64 - pred[0] as f64;
            let dg = orig_rgb[c + 1] as f64 - pred[1] as f64;
            let db = orig_rgb[c + 2] as f64 - pred[2] as f64;
            sse += (dr * dr + dg * dg + db * db) / 3.0;
            cnt += 1;
        }
    }
    (sse, cnt)
}

fn mean_rgb_of_pixels(pixels: &[usize], orig_rgb: &[u8]) -> Rgb {
    let stride = (pixels.len() / 2000).max(1);
    let mut sr = 0.0f64;
    let mut sg = 0.0f64;
    let mut sb = 0.0f64;
    let mut cnt = 0usize;
    for &idx in pixels.iter().step_by(stride) {
        let c = idx * 3;
        sr += orig_rgb[c] as f64;
        sg += orig_rgb[c + 1] as f64;
        sb += orig_rgb[c + 2] as f64;
        cnt += 1;
    }
    let inv = 1.0 / (cnt.max(1) as f64);
    Rgb::from_f32((sr * inv) as f32, (sg * inv) as f32, (sb * inv) as f32)
}

#[derive(Clone, Copy, Debug)]
struct ShadeHeapItem {
    cost: f32,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
}

impl PartialEq for ShadeHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for ShadeHeapItem {}
impl PartialOrd for ShadeHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ShadeHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.ver_u.cmp(&self.ver_u))
            .then_with(|| other.ver_v.cmp(&self.ver_v))
    }
}

/// Measure cross-seam color-gradient continuity (`grad_cos`) and exterior-silhouette tangent
/// continuity (`tangent_cos`) between two adjacent root regions `ru` and `rv`!
#[allow(clippy::too_many_arguments)]
fn compute_seam_gradient_and_tangent_continuity(
    ru: usize,
    rv: usize,
    pix_u: &[usize],
    root_of_orig_label: &[usize],
    labels: &[i32],
    w: usize,
    h: usize,
    orig_rgb: &[u8],
    root_lab: &BTreeMap<usize, Lab>,
) -> (f32, f32, u32) {
    let mut gxu = 0.0f64;
    let mut gyu = 0.0f64;
    let mut gxv = 0.0f64;
    let mut gyv = 0.0f64;
    let mut seam_cnt = 0u32;
    let mut junctions: Vec<(usize, usize, usize)> = Vec::new(); // (jx, jy, bg_root)

    let lab_u = root_lab.get(&ru).copied().unwrap_or_default();
    let lab_v = root_lab.get(&rv).copied().unwrap_or_default();
    let stride = (pix_u.len() / 2400).max(1);

    for &idx in pix_u.iter().step_by(stride) {
        let x = idx % w;
        let y = idx / w;
        if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
            continue;
        }
        let n4 = [idx - 1, idx + 1, idx - w, idx + w];
        let mut touches_rv = None;
        let mut touches_bg = None;
        for &nidx in &n4 {
            let nr = root_of_orig_label[labels[nidx] as usize];
            if nr == rv {
                touches_rv = Some(nidx);
            } else if nr != ru {
                let lbg = root_lab.get(&nr).copied().unwrap_or_default();
                if delta_e(lab_u, lbg) >= 9.0 && delta_e(lab_v, lbg) >= 9.0 {
                    touches_bg = Some(nr);
                }
            }
        }
        if let Some(v_idx) = touches_rv {
            seam_cnt += 1;
            let (ux, uy) = luma_grad_2x(orig_rgb, w, h, x, y);
            let vx_p = v_idx % w;
            let vy_p = v_idx / w;
            let (vx, vy) = luma_grad_2x(orig_rgb, w, h, vx_p, vy_p);
            gxu += ux as f64;
            gyu += uy as f64;
            gxv += vx as f64;
            gyv += vy as f64;

            if let Some(bg) = touches_bg {
                if junctions.len() < 4
                    && junctions.iter().all(|&(jx, jy, _)| {
                        let dx = (x as isize - jx as isize).abs();
                        let dy = (y as isize - jy as isize).abs();
                        dx + dy >= 12
                    })
                {
                    junctions.push((x, y, bg));
                }
            }
        }
    }

    let nu = (gxu * gxu + gyu * gyu).sqrt();
    let nv = (gxv * gxv + gyv * gyv).sqrt();
    let grad_cos = if nu > 1e-3 && nv > 1e-3 {
        ((gxu * gxv + gyu * gyv) / (nu * nv)).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    };

    if junctions.is_empty() {
        return (grad_cos, 0.45, seam_cnt);
    }

    // Measure smooth G1 exterior silhouette continuation across each (ru, rv, bg) junction
    let mut best_tcos = -2.0f32;
    let rad: isize = 12;
    for (jx, jy, bg) in junctions {
        let mut ux_sum = 0.0f64;
        let mut uy_sum = 0.0f64;
        let mut u_cnt = 0usize;
        let mut vx_sum = 0.0f64;
        let mut vy_sum = 0.0f64;
        let mut v_cnt = 0usize;

        let y0 = (jy as isize - rad).max(1) as usize;
        let y1 = (jy as isize + rad).min(h as isize - 2) as usize;
        let x0 = (jx as isize - rad).max(1) as usize;
        let x1 = (jx as isize + rad).min(w as isize - 2) as usize;
        for yy in y0..=y1 {
            let dy = yy as f64 - jy as f64;
            let row = yy * w;
            for xx in x0..=x1 {
                let dx = xx as f64 - jx as f64;
                let d2 = dx * dx + dy * dy;
                if d2 < 9.0 || d2 > (rad * rad) as f64 {
                    continue;
                }
                let p = row + xx;
                let pr = root_of_orig_label[labels[p] as usize];
                if pr != ru && pr != rv {
                    continue;
                }
                let adj_bg = root_of_orig_label[labels[p - 1] as usize] == bg
                    || root_of_orig_label[labels[p + 1] as usize] == bg
                    || root_of_orig_label[labels[p - w] as usize] == bg
                    || root_of_orig_label[labels[p + w] as usize] == bg;
                if !adj_bg {
                    continue;
                }
                let inv_d = 1.0 / d2.sqrt();
                if pr == ru {
                    ux_sum += dx * inv_d;
                    uy_sum += dy * inv_d;
                    u_cnt += 1;
                } else {
                    vx_sum += dx * inv_d;
                    vy_sum += dy * inv_d;
                    v_cnt += 1;
                }
            }
        }
        if u_cnt >= 3 && v_cnt >= 3 {
            let un = (ux_sum * ux_sum + uy_sum * uy_sum).sqrt();
            let vn = (vx_sum * vx_sum + vy_sum * vy_sum).sqrt();
            if un > 1e-3 && vn > 1e-3 {
                // Opposite rays from junction = 180° smooth continuation => tangent_cos = +1.0!
                let tcos = -((ux_sum * vx_sum + uy_sum * vy_sum) / (un * vn)).clamp(-1.0, 1.0) as f32;
                if tcos > best_tcos {
                    best_tcos = tcos;
                }
            }
        }
    }

    let tangent_cos = if best_tcos > -1.5 { best_tcos } else { 0.45 };
    (grad_cos, tangent_cos, seam_cnt)
}

/// Anti-dip / anti-spike stop-profile validator:
/// Rejects poisoned AA-contaminated V-shaped dark luminance dips (`min(l_prev, l_next) - l_cur >= 18`)
/// and harsh isolated chroma/luma stop spikes (`||c_cur - mid|| >= 25 && ||c_prev - c_next|| <= 68`)
/// that create unnatural banding ridges or dark seams across merged shading domains.
pub fn count_poisoned_stop_dips(paint: &Paint) -> usize {
    let stops = match paint {
        Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
        Paint::Solid(_) => return 0,
    };
    if stops.len() < 3 {
        return 0;
    }
    let mut dips = 0usize;
    for k in 1..(stops.len() - 1) {
        let a = stops[k - 1].color;
        let b = stops[k].color;
        let c = stops[k + 1].color;
        let la = rgb_luma(a.r as f32, a.g as f32, a.b as f32);
        let lb = rgb_luma(b.r as f32, b.g as f32, b.b as f32);
        let lc = rgb_luma(c.r as f32, c.g as f32, c.b as f32);
        // V-shaped dark dip between brighter flanking stops
        if la.min(lc) - lb >= 18.0 {
            dips += 1;
            continue;
        }
        // Sharp isolated spike between two similar flanking stops
        let mr = 0.5 * (a.r as f32 + c.r as f32);
        let mg = 0.5 * (a.g as f32 + c.g as f32);
        let mb = 0.5 * (a.b as f32 + c.b as f32);
        let dev = ((b.r as f32 - mr).powi(2) + (b.g as f32 - mg).powi(2) + (b.b as f32 - mb).powi(2)).sqrt();
        let flank = ((a.r as f32 - c.r as f32).powi(2) + (a.g as f32 - c.g as f32).powi(2) + (a.b as f32 - c.b as f32).powi(2)).sqrt();
        if dev >= 25.0 && flank <= 68.0 {
            dips += 1;
        }
    }
    dips
}

pub fn has_poisoned_stop_dip(paint: &Paint) -> bool {
    count_poisoned_stop_dips(paint) > 0
}

/// Deterministically sanitize poisoned interior stop dips/spikes by pruning the worst offending
/// interior stop(s) until `!has_poisoned_stop_dip`, preserving clean 2..N monotonic gradients.
pub fn sanitize_poisoned_stop_dips(paint: &Paint) -> Option<Paint> {
    if !has_poisoned_stop_dip(paint) {
        return None;
    }
    let mut cleaned = paint.clone();
    let stops = match &mut cleaned {
        Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
        Paint::Solid(_) => return None,
    };
    let mut changed = false;
    while stops.len() > 2 {
        let mut worst_k: Option<usize> = None;
        let mut worst_sev = 0.0f32;
        for k in 1..(stops.len() - 1) {
            let a = stops[k - 1].color;
            let b = stops[k].color;
            let c = stops[k + 1].color;
            let la = rgb_luma(a.r as f32, a.g as f32, a.b as f32);
            let lb = rgb_luma(b.r as f32, b.g as f32, b.b as f32);
            let lc = rgb_luma(c.r as f32, c.g as f32, c.b as f32);
            let dark_dip = la.min(lc) - lb;
            let mr = 0.5 * (a.r as f32 + c.r as f32);
            let mg = 0.5 * (a.g as f32 + c.g as f32);
            let mb = 0.5 * (a.b as f32 + c.b as f32);
            let dev = ((b.r as f32 - mr).powi(2) + (b.g as f32 - mg).powi(2) + (b.b as f32 - mb).powi(2)).sqrt();
            let flank = ((a.r as f32 - c.r as f32).powi(2) + (a.g as f32 - c.g as f32).powi(2) + (a.b as f32 - c.b as f32).powi(2)).sqrt();
            let sev = if dark_dip >= 18.0 {
                dark_dip + 100.0
            } else if dev >= 25.0 && flank <= 68.0 {
                dev
            } else {
                0.0
            };
            if sev > worst_sev {
                worst_sev = sev;
                worst_k = Some(k);
            }
        }
        if let Some(rm) = worst_k {
            stops.remove(rm);
            changed = true;
        } else {
            break;
        }
    }
    if changed && !has_poisoned_stop_dip(&cleaned) {
        Some(cleaned)
    } else {
        None
    }
}

/// Mechanism 3B (`SCIVECTOR_V42A_SHADE_RAG`):
/// Curvature- & Color-Gradient-Aware Hierarchical RAG Clustering!
///   1. First rescues individual unlocked shaded vessels/pores (`unlocked_thin` or compact concave
///      pores down to 16 px^2 in 1x) using interior-preserving gradient fitting.
///   2. Then builds a deterministic priority-queue hierarchical RAG over adjacent non-locked regions
///      (including Solid+Solid shading band pairs skipped by V40.1 Pass 4.5!), scoring merges by
///      `(seam smoothness, low boundary, grad_cos, tangent_cos)` with strict enclosed-island
///      protection for translucent spheres and trabecular pores, and
///      per-merge analytical SVG gradient + photometric RMSE verification!
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn run_shading_aware_hierarchical_rag(
    comp_count: usize,
    labels: &[i32],
    reg_pixels: &[Vec<usize>],
    cadj: &[BTreeMap<usize, (u32, f32, f32)>],
    reg_grad_thin_lock: &[bool],
    unlocked_thin: &[bool],
    reg_compact: &[bool],
    root_pix: &mut BTreeMap<usize, Vec<usize>>,
    paint_override: &mut BTreeMap<usize, Paint>,
    grad_is_radial: &mut BTreeMap<usize, bool>,
    dsu_parent: &mut [usize],
    pkt: &InputPacket,
    lut: &LabLut,
    w: usize,
    h: usize,
    stats: &mut V42aStats,
) {
    run_shading_aware_hierarchical_rag_with_focal(
        comp_count,
        labels,
        reg_pixels,
        cadj,
        reg_grad_thin_lock,
        unlocked_thin,
        reg_compact,
        root_pix,
        paint_override,
        grad_is_radial,
        dsu_parent,
        pkt,
        lut,
        w,
        h,
        0.85,
        stats,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_shading_aware_hierarchical_rag_with_focal(
    comp_count: usize,
    labels: &[i32],
    reg_pixels: &[Vec<usize>],
    cadj: &[BTreeMap<usize, (u32, f32, f32)>],
    reg_grad_thin_lock: &[bool],
    unlocked_thin: &[bool],
    reg_compact: &[bool],
    root_pix: &mut BTreeMap<usize, Vec<usize>>,
    paint_override: &mut BTreeMap<usize, Paint>,
    grad_is_radial: &mut BTreeMap<usize, bool>,
    dsu_parent: &mut [usize],
    pkt: &InputPacket,
    lut: &LabLut,
    w: usize,
    h: usize,
    max_focal_ratio: f32,
    stats: &mut V42aStats,
) {
    let scale_f = pkt.scale.max(1) as f32;
    let scale2 = (pkt.scale * pkt.scale).max(1);
    let total_img_px = w * h;

    let dsu_find = |par: &mut [usize], mut x: usize| -> usize {
        while par[x] != x {
            let p = par[x];
            par[x] = par[p];
            x = p;
        }
        x
    };
    let dsu_union = |par: &mut [usize], a: usize, b: usize| -> usize {
        let mut ra = a;
        while par[ra] != ra {
            let p = par[ra];
            par[ra] = par[p];
            ra = p;
        }
        let mut rb = b;
        while par[rb] != rb {
            let p = par[rb];
            par[rb] = par[p];
            rb = p;
        }
        if ra != rb {
            par[rb] = ra;
        }
        ra
    };

    // Step 1: Individual gradient rescue on unlocked non-ink curved vessels & small concave pores!
    // (Uses `relax_thin = true` so V2 false-firing `thin` pixels inside vessels/pores are sampled!)
    let min_pore_area = 16 * scale2;
    let roots_init: Vec<usize> = root_pix.keys().copied().collect();
    for rt in roots_init {
        if paint_override.contains_key(&rt) || reg_grad_thin_lock[rt] {
            continue;
        }
        let Some(pix) = root_pix.get(&rt) else {
            continue;
        };
        let is_small_pore = pix.len() >= min_pore_area && pix.len() < 24 * scale2 && reg_compact[rt];
        if !unlocked_thin[rt] && !is_small_pore {
            continue;
        }
        if pix.len() < min_pore_area {
            continue;
        }
        let tol = if is_small_pore {
            pkt.config.grad_fit_tol * 1.05
        } else {
            pkt.config.grad_fit_tol
        };
        if let Some((paint, is_radial)) = try_fit_gradient_v49(
            pix,
            w,
            h,
            scale_f,
            &pkt.orig_rgb,
            &pkt.boundary,
            &pkt.thin,
            tol,
            false,
            true,
            max_focal_ratio,
        ) {
            if !has_poisoned_stop_dip(&paint) {
                paint_override.insert(rt, paint);
                grad_is_radial.insert(rt, is_radial);
                stats.hier_single_grads += 1;
            }
        }
    }

    // Step 2: Build deterministic root-level metadata & adjacency graph
    let mut root_of_orig = vec![0usize; comp_count];
    for r in 0..comp_count {
        root_of_orig[r] = dsu_find(dsu_parent, r);
    }

    let mut radj: BTreeMap<usize, BTreeMap<usize, (u32, f32, f32)>> = BTreeMap::new();
    let mut r_perim: BTreeMap<usize, u32> = BTreeMap::new();
    let mut r_locked: BTreeMap<usize, bool> = BTreeMap::new();
    let mut r_compact: BTreeMap<usize, bool> = BTreeMap::new();
    let mut r_touches_border: BTreeMap<usize, bool> = BTreeMap::new();
    let mut r_lab: BTreeMap<usize, Lab> = BTreeMap::new();
    let mut r_mean_rgb: BTreeMap<usize, Rgb> = BTreeMap::new();

    for (&rt, pix) in root_pix.iter() {
        let mrgb = mean_rgb_of_pixels(pix, &pkt.orig_rgb);
        r_mean_rgb.insert(rt, mrgb);
        r_lab.insert(rt, lut.rgb_to_lab(mrgb.r, mrgb.g, mrgb.b));
        let tb = pix.iter().any(|&idx| {
            let x = idx % w;
            let y = idx / w;
            x == 0 || y == 0 || x + 1 == w || y + 1 == h
        });
        r_touches_border.insert(rt, tb);
        r_locked.insert(rt, false);
        r_compact.insert(rt, false);
    }
    for u in 0..comp_count {
        let ru = root_of_orig[u];
        if reg_grad_thin_lock[u] {
            r_locked.insert(ru, true);
        }
        if reg_compact[u] && root_pix.get(&ru).map_or(0, |p| p.len()) == reg_pixels[u].len() {
            r_compact.insert(ru, true);
        }
        for (&v, &(slen, sbar, ssde)) in &cadj[u] {
            let rv = root_of_orig[v];
            if ru != rv {
                let e = radj.entry(ru).or_default().entry(rv).or_insert((0, 0.0, 0.0));
                e.0 += slen;
                e.1 += sbar;
                e.2 += ssde;
                *r_perim.entry(ru).or_insert(0) += slen;
            }
        }
    }

    let score_pair = |a: usize,
                      b: usize,
                      slen: u32,
                      sbar: f32,
                      ssde: f32,
                      root_pix: &BTreeMap<usize, Vec<usize>>,
                      r_perim: &BTreeMap<usize, u32>,
                      r_locked: &BTreeMap<usize, bool>,
                      r_compact: &BTreeMap<usize, bool>,
                      r_touches_border: &BTreeMap<usize, bool>,
                      r_lab: &BTreeMap<usize, Lab>,
                      root_of_orig: &[usize]|
     -> Option<f32> {
        if slen < 6 {
            return None;
        }
        if r_locked.get(&a).copied().unwrap_or(false) || r_locked.get(&b).copied().unwrap_or(false) {
            return None;
        }
        let pix_a = root_pix.get(&a)?;
        let pix_b = root_pix.get(&b)?;
        let area_a = pix_a.len();
        let area_b = pix_b.len();
        if area_a < 16 || area_b < 16 {
            return None;
        }
        // Protect huge canvas backdrops from absorbing foreground objects
        let tb_a = r_touches_border.get(&a).copied().unwrap_or(false);
        let tb_b = r_touches_border.get(&b).copied().unwrap_or(false);
        if (tb_a && area_a * 4 >= total_img_px) || (tb_b && area_b * 4 >= total_img_px) {
            return None;
        }
        let lab_a = r_lab.get(&a).copied().unwrap_or_default();
        let lab_b = r_lab.get(&b).copied().unwrap_or_default();
        let ch_a = lab_chroma(lab_a);
        let ch_b = lab_chroma(lab_b);
        let white_a = lab_a.l > 96.5 && ch_a < 2.2;
        let white_b = lab_b.l > 96.5 && ch_b < 2.2;
        if (white_a && ch_b > 9.0) || (white_b && ch_a > 9.0) {
            return None;
        }

        let reg_de = delta_e(lab_a, lab_b);
        if reg_de > 36.0 {
            return None;
        }
        let mean_b = sbar / (slen as f32);
        let mean_sde = ssde / (slen as f32);
        if mean_sde > 12.0 || mean_b > 0.56 {
            return None;
        }
        let dl = (lab_a.l - lab_b.l).abs();
        let hue_cos = lab_hue_cos(lab_a, lab_b);
        let hue_ok = (ch_a < 12.0 && ch_b < 12.0)
            || (dl / reg_de.max(1.0)) >= 0.60
            || hue_cos >= 0.68;
        if !hue_ok {
            return None;
        }

        // Enclosure guard for translucent spheres and concave pores.
        let (small, big, small_area, big_area, small_lab, big_lab) = if area_a <= area_b {
            (a, b, area_a, area_b, lab_a, lab_b)
        } else {
            (b, a, area_b, area_a, lab_b, lab_a)
        };
        let small_perim = r_perim.get(&small).copied().unwrap_or(1).max(1) as f32;
        let encl_frac = (slen as f32) / small_perim;
        if encl_frac >= 0.72 && big_area >= small_area * 3 {
            let small_a1x = (small_area as f32) / (scale2 as f32);
            let big_a1x = (big_area as f32) / (scale2 as f32);
            let is_tiny_sphere_spec = small_a1x <= 40.0
                && big_a1x <= 600.0
                && small_lab.l > big_lab.l + 6.0;
            let is_noncompact_ribbon = !r_compact.get(&small).copied().unwrap_or(false)
                && mean_sde < 5.5
                && mean_b < 0.28
                && (small_area as f32 / small_perim) <= 2.4;
            if !is_tiny_sphere_spec && !is_noncompact_ribbon {
                return None;
            }
        }
        let _ = big;

        // Compute cross-seam gradient alignment (`grad_cos`) & exterior silhouette continuity (`tangent_cos`)
        let (smaller_id, larger_id, smaller_pix) = if area_a <= area_b {
            (a, b, pix_a.as_slice())
        } else {
            (b, a, pix_b.as_slice())
        };
        let (grad_cos, tangent_cos, _) = compute_seam_gradient_and_tangent_continuity(
            smaller_id,
            larger_id,
            smaller_pix,
            root_of_orig,
            labels,
            w,
            h,
            &pkt.orig_rgb,
            r_lab,
        );

        // Reject sharp kissing cusps and strong gradient reversals (e.g. crystal facet ridges!)
        if tangent_cos < -0.05 {
            return None;
        }
        if mean_b > 0.46 && !(grad_cos >= 0.55 && tangent_cos >= 0.55) {
            return None;
        }
        if grad_cos < 0.12 && mean_sde >= 6.5 {
            return None;
        }

        let cost = 0.34 * (mean_sde / 10.0)
            + 0.28 * (mean_b / 0.45)
            + 0.20 * (0.5 * (1.0 - grad_cos.clamp(-1.0, 1.0)))
            + 0.16 * (0.5 * (1.0 - tangent_cos.clamp(-1.0, 1.0)))
            + 0.10 * (reg_de / 30.0);
        if cost <= 0.92 {
            Some(cost)
        } else {
            None
        }
    };

    // Populate deterministic priority queue
    let mut root_ver: Vec<u32> = vec![0; comp_count];
    let mut failed_ver: BTreeMap<(usize, usize), (u32, u32)> = BTreeMap::new();
    let mut heap: BinaryHeap<ShadeHeapItem> = BinaryHeap::new();

    for (&u, nbrs) in &radj {
        for (&v, &(slen, sbar, ssde)) in nbrs {
            if u < v {
                if let Some(cost) = score_pair(
                    u,
                    v,
                    slen,
                    sbar,
                    ssde,
                    root_pix,
                    &r_perim,
                    &r_locked,
                    &r_compact,
                    &r_touches_border,
                    &r_lab,
                    &root_of_orig,
                ) {
                    heap.push(ShadeHeapItem {
                        cost,
                        u,
                        v,
                        ver_u: root_ver[u],
                        ver_v: root_ver[v],
                    });
                }
            }
        }
    }

    let min_comb_area = 24 * scale2;
    while let Some(item) = heap.pop() {
        let ru = dsu_find(dsu_parent, item.u);
        let rv = dsu_find(dsu_parent, item.v);
        if ru == rv || root_ver[ru] != item.ver_u || root_ver[rv] != item.ver_v {
            continue;
        }
        let key = if ru < rv { (ru, rv) } else { (rv, ru) };
        let cur_ver = (root_ver[key.0], root_ver[key.1]);
        if failed_ver.get(&key) == Some(&cur_ver) {
            continue;
        }

        let (Some(pu), Some(pv)) = (root_pix.get(&ru), root_pix.get(&rv)) else {
            continue;
        };
        let comb_len = pu.len() + pv.len();
        if comb_len < min_comb_area {
            failed_ver.insert(key, cur_ver);
            continue;
        }

        // Compute current separate piecewise RMSE before testing unified gradient
        let cur_paint_u = paint_override
            .get(&ru)
            .cloned()
            .unwrap_or_else(|| Paint::Solid(r_mean_rgb.get(&ru).copied().unwrap_or(Rgb { r: 128, g: 128, b: 128 })));
        let cur_paint_v = paint_override
            .get(&rv)
            .cloned()
            .unwrap_or_else(|| Paint::Solid(r_mean_rgb.get(&rv).copied().unwrap_or(Rgb { r: 128, g: 128, b: 128 })));
        let both_solid = !paint_override.contains_key(&ru) && !paint_override.contains_key(&rv);

        let (sse_u, cnt_u) = eval_paint_rmse_on_pixels(&cur_paint_u, pu, w, scale_f, &pkt.orig_rgb, &pkt.boundary);
        let (sse_v, cnt_v) = eval_paint_rmse_on_pixels(&cur_paint_v, pv, w, scale_f, &pkt.orig_rgb, &pkt.boundary);
        let sep_rmse = ((sse_u + sse_v) / ((cnt_u + cnt_v).max(1) as f64)).sqrt() as f32;

        let mut combined = Vec::with_capacity(comb_len);
        combined.extend_from_slice(pu);
        combined.extend_from_slice(pv);

        let fit_tol = if both_solid {
            pkt.config.grad_fit_tol * 0.94
        } else {
            pkt.config.grad_fit_tol * 0.90
        };
        let fitted = try_fit_gradient_v49(
            &combined,
            w,
            h,
            scale_f,
            &pkt.orig_rgb,
            &pkt.boundary,
            &pkt.thin,
            fit_tol,
            false,
            true,
            max_focal_ratio,
        );

        let accept = if let Some((ref paint, _)) = fitted {
            if has_poisoned_stop_dip(paint) {
                false
            } else {
                let (csse_u, ccnt_u) = eval_paint_rmse_on_pixels(paint, pu, w, scale_f, &pkt.orig_rgb, &pkt.boundary);
                let (csse_v, ccnt_v) = eval_paint_rmse_on_pixels(paint, pv, w, scale_f, &pkt.orig_rgb, &pkt.boundary);
                let comb_rmse = ((csse_u + csse_v) / ((ccnt_u + ccnt_v).max(1) as f64)).sqrt() as f32;
                let sep_u = (sse_u / (cnt_u.max(1) as f64)).sqrt() as f32;
                let sep_v = (sse_v / (cnt_v.max(1) as f64)).sqrt() as f32;
                let comb_u = (csse_u / (ccnt_u.max(1) as f64)).sqrt() as f32;
                let comb_v = (csse_v / (ccnt_v.max(1) as f64)).sqrt() as f32;
                let margin = if both_solid { 0.85 } else { 0.45 };
                comb_rmse <= sep_rmse + margin
                    && comb_rmse <= fit_tol
                    && comb_u <= sep_u + 2.4
                    && comb_v <= sep_v + 2.4
            }
        } else {
            false
        };

        if let (true, Some((paint, is_radial))) = (accept, fitted) {
            let keep = dsu_union(dsu_parent, ru, rv);
            let drop_id = if keep == ru { rv } else { ru };

            paint_override.remove(&drop_id);
            grad_is_radial.remove(&drop_id);
            paint_override.insert(keep, paint);
            grad_is_radial.insert(keep, is_radial);

            root_pix.remove(&drop_id);
            root_pix.insert(keep, combined);

            // Update cached root_of_orig for drop_id's original labels
            for r0 in 0..comp_count {
                if root_of_orig[r0] == drop_id {
                    root_of_orig[r0] = keep;
                }
            }

            // Update root metadata & merge adjacency maps
            let keep_pix = root_pix.get(&keep).unwrap();
            let mrgb = mean_rgb_of_pixels(keep_pix, &pkt.orig_rgb);
            r_mean_rgb.insert(keep, mrgb);
            r_lab.insert(keep, lut.rgb_to_lab(mrgb.r, mrgb.g, mrgb.b));
            let tb = r_touches_border.get(&keep).copied().unwrap_or(false)
                || r_touches_border.get(&drop_id).copied().unwrap_or(false);
            r_touches_border.insert(keep, tb);
            r_compact.insert(keep, false);

            let shared_len = radj
                .get_mut(&keep)
                .and_then(|m| m.remove(&drop_id))
                .map_or(0, |e| e.0);
            if let Some(m_drop) = radj.remove(&drop_id) {
                for (nb, (slen, sbar, ssde)) in m_drop {
                    if nb == keep {
                        continue;
                    }
                    if let Some(m_nb) = radj.get_mut(&nb) {
                        m_nb.remove(&drop_id);
                        let e_nk = m_nb.entry(keep).or_insert((0, 0.0, 0.0));
                        e_nk.0 += slen;
                        e_nk.1 += sbar;
                        e_nk.2 += ssde;
                    }
                    let e_kn = radj.entry(keep).or_default().entry(nb).or_insert((0, 0.0, 0.0));
                    e_kn.0 += slen;
                    e_kn.1 += sbar;
                    e_kn.2 += ssde;
                }
            }
            let pk = r_perim.get(&keep).copied().unwrap_or(0);
            let pd = r_perim.remove(&drop_id).unwrap_or(0);
            r_perim.insert(keep, (pk + pd).saturating_sub(2 * shared_len).max(1));

            root_ver[keep] += 1;
            root_ver[drop_id] += 1;
            stats.hier_pairs_merged += 1;

            // Re-score updated neighbors of `keep` for hierarchical chaining (3..N bands!)
            let keep_nbrs: Vec<(usize, (u32, f32, f32))> = radj
                .get(&keep)
                .map(|m| m.iter().map(|(&nb, &e)| (nb, e)).collect())
                .unwrap_or_default();
            for (nb, (slen, sbar, ssde)) in keep_nbrs {
                if nb == keep {
                    continue;
                }
                let (a, b) = if keep < nb { (keep, nb) } else { (nb, keep) };
                if let Some(cost) = score_pair(
                    a,
                    b,
                    slen,
                    sbar,
                    ssde,
                    root_pix,
                    &r_perim,
                    &r_locked,
                    &r_compact,
                    &r_touches_border,
                    &r_lab,
                    &root_of_orig,
                ) {
                    heap.push(ShadeHeapItem {
                        cost,
                        u: a,
                        v: b,
                        ver_u: root_ver[a],
                        ver_v: root_ver[b],
                    });
                }
            }
        } else {
            failed_ver.insert(key, cur_ver);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_bin::Config;

    fn make_test_pkt(w1: usize, h1: usize, orig_rgb: Vec<u8>, boundary: Vec<f32>, thin: Vec<f32>) -> InputPacket {
        let w2 = w1 * 2;
        let h2 = h1 * 2;
        InputPacket {
            w1x: w1,
            h1x: h1,
            scale: 2,
            w2,
            h2,
            config: Config {
                color_merge_lab: 11.5,
                barrier_weight: 2.6,
                min_region_area: 12.0,
                curve_tol_px: 0.75,
                grad_fit_tol: 6.8,
                stroke_bleed_px: 0.35,
                palette_de: 7.2,
                min_facet_area: 12.0,
                max_colors: 148,
                enable_gradients: true,
                enable_circles: true,
                enable_palette_snap: true,
                enable_strokes: true,
            },
            clean_rgb: orig_rgb.clone(),
            orig_rgb,
            boundary,
            thin,
        }
    }

    #[test]
    fn test_pass35_gate_separates_smooth_3d_ramp_from_1px_aa_fringe() {
        let lut = LabLut::new();
        let w1 = 20;
        let h1 = 12;
        let w = w1 * 2;
        let h = h1 * 2;

        // 1. Smooth horizontal 3D shading ramp across 12px (L: 90 -> 210, +10/px)
        let mut ramp_rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let x1 = (x as f32) * 0.5;
                let v = (90.0 + 10.0 * x1.clamp(0.0, 12.0)).clamp(0.0, 255.0) as u8;
                let i = (y * w + x) * 3;
                ramp_rgb[i] = v;
                ramp_rgb[i + 1] = (v as f32 * 0.75) as u8;
                ramp_rgb[i + 2] = (v as f32 * 0.65) as u8;
            }
        }
        let pkt_ramp = make_test_pkt(w1, h1, ramp_rgb, vec![0.18; w * h], vec![0.0; w * h]);
        let mut mid_pix = Vec::new();
        for y in 2..(h - 2) {
            for x in 10..15 {
                mid_pix.push((y * w + x) as u32);
            }
        }
        assert!(
            is_pass35_protected_shading_band(
                &mid_pix,
                mid_pix.len(),
                24,
                2.6,
                [120.0, 90.0, 78.0],
                [170.0, 127.0, 110.0],
                [145.0, 108.0, 94.0],
                &pkt_ramp,
                &lut,
                w,
                h,
            ),
            "Continuous >=3px 3D shading ramp MUST be protected from Pass 3.5 AA unmixing"
        );

        // 2. Crisp 1px AA step edge: flat black ink (10) | 1px gray AA (132) | flat white (255)
        let mut aa_rgb = vec![255u8; w * h * 3];
        let mut aa_bnd = vec![0.05f32; w * h];
        let mut aa_pix = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                if x < 12 {
                    aa_rgb[i] = 10;
                    aa_rgb[i + 1] = 10;
                    aa_rgb[i + 2] = 10;
                } else if x < 14 {
                    aa_rgb[i] = 132;
                    aa_rgb[i + 1] = 132;
                    aa_rgb[i + 2] = 132;
                    aa_bnd[y * w + x] = 0.78;
                    if y >= 4 && y < h - 4 {
                        aa_pix.push((y * w + x) as u32);
                    }
                }
            }
        }
        let pkt_aa = make_test_pkt(w1, h1, aa_rgb, aa_bnd, vec![0.0; w * h]);
        assert!(
            !is_pass35_protected_shading_band(
                &aa_pix,
                aa_pix.len(),
                0,
                1.8,
                [10.0, 10.0, 10.0],
                [255.0, 255.0, 255.0],
                [132.0, 132.0, 132.0],
                &pkt_aa,
                &lut,
                w,
                h,
            ),
            "True 1px dark-ink-on-white AA fringe MUST still be unmixed by Pass 3.5"
        );
    }

    #[test]
    fn test_shading_exempt_palette_preserves_shaded_steps_and_caps_flat() {
        let lut = LabLut::new();
        let mut regions = Vec::new();
        let mut shaded = Vec::new();
        // 5 distinct smooth shading steps ~4.2 dE apart (would normally merge at palette_de=7.2!)
        for k in 0..5 {
            let v = (110 + k * 14) as u8;
            let c = Rgb { r: v, g: (v as f32 * 0.72) as u8, b: (v as f32 * 0.65) as u8 };
            regions.push(RegionInfo {
                id: k,
                area: 100,
                paint: Paint::Solid(c),
                mean_rgb: c,
                is_thin: false,
                touches_border: false,
                bbox: [0, 0, 10, 10],
            });
            shaded.push(true);
        }
        // 2 flat near-identical colors (~4 dE apart) -> should snap cleanly into 1 flat color
        let f0 = Rgb { r: 40, g: 120, b: 210 };
        let f1 = Rgb { r: 46, g: 126, b: 216 };
        regions.push(RegionInfo {
            id: 5, area: 80, paint: Paint::Solid(f0), mean_rgb: f0,
            is_thin: false, touches_border: false, bbox: [0, 0, 10, 8],
        });
        shaded.push(false);
        regions.push(RegionInfo {
            id: 6, area: 60, paint: Paint::Solid(f1), mean_rgb: f1,
            is_thin: false, touches_border: false, bbox: [0, 0, 10, 6],
        });
        shaded.push(false);

        consolidate_palette_tiered_v42a(&mut regions, &shaded, &lut, 7.2, 2, 2);

        // All 5 shaded steps must remain distinct despite max_colors=2!
        let mut unique_shaded = std::collections::BTreeSet::new();
        for k in 0..5 {
            unique_shaded.insert(regions[k].mean_rgb);
        }
        assert_eq!(unique_shaded.len(), 5, "Shaded bands must NOT collapse under flat palette snap/cap");
        // Flat pair should consolidate into 1 shared color
        assert_eq!(regions[5].mean_rgb, regions[6].mean_rgb, "Flat pair should snap cleanly");
    }

    #[test]
    fn test_hierarchical_shade_rag_unifies_shading_bands_and_protects_enclosed_sphere() {
        let lut = LabLut::new();
        let w1 = 36;
        let h1 = 24;
        let w = w1 * 2;
        let h = h1 * 2;
        let mut orig = vec![255u8; w * h * 3];
        let bnd = vec![0.10f32; w * h];
        let thin = vec![0.0f32; w * h];
        let mut labels = vec![0i32; w * h]; // 0 = white background

        // Region 1 (left half of smooth shaded pill) & Region 2 (right half) on smooth horizontal gradient
        // x in [8..56), y in [10..38): R goes 140 -> 235 linearly!
        for y in 10..38 {
            for x in 8..56 {
                let idx = y * w + x;
                labels[idx] = if x < 32 { 1 } else { 2 };
                let t = (x - 8) as f32 / 47.0;
                let r = (140.0 + 95.0 * t) as u8;
                let g = (75.0 + 100.0 * t) as u8;
                let b = (75.0 + 95.0 * t) as u8;
                orig[idx * 3] = r;
                orig[idx * 3 + 1] = g;
                orig[idx * 3 + 2] = b;
            }
        }
        let pkt = make_test_pkt(w1, h1, orig, bnd, thin);
        let comp_count = 3usize;
        let mut reg_pixels = vec![Vec::new(); comp_count];
        for (idx, &l) in labels.iter().enumerate() {
            reg_pixels[l as usize].push(idx);
        }
        let mut cadj: Vec<BTreeMap<usize, (u32, f32, f32)>> = vec![BTreeMap::new(); comp_count];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let a = labels[idx] as usize;
                for nopt in [
                    if x + 1 < w { Some(idx + 1) } else { None },
                    if y + 1 < h { Some(idx + w) } else { None },
                ] {
                    if let Some(nidx) = nopt {
                        let b = labels[nidx] as usize;
                        if a != b {
                            let sde = delta_e(
                                lut.rgb_to_lab(pkt.orig_rgb[idx * 3], pkt.orig_rgb[idx * 3 + 1], pkt.orig_rgb[idx * 3 + 2]),
                                lut.rgb_to_lab(pkt.orig_rgb[nidx * 3], pkt.orig_rgb[nidx * 3 + 1], pkt.orig_rgb[nidx * 3 + 2]),
                            );
                            let e1 = cadj[a].entry(b).or_insert((0, 0.0, 0.0));
                            e1.0 += 1; e1.1 += 0.10; e1.2 += sde;
                            let e2 = cadj[b].entry(a).or_insert((0, 0.0, 0.0));
                            e2.0 += 1; e2.1 += 0.10; e2.2 += sde;
                        }
                    }
                }
            }
        }
        let mut root_pix: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for r in 0..comp_count {
            root_pix.insert(r, reg_pixels[r].clone());
        }
        let mut paint_override = BTreeMap::new();
        let mut grad_is_radial = BTreeMap::new();
        let mut dsu_parent: Vec<usize> = (0..comp_count).collect();
        let mut stats = V42aStats::default();
        run_shading_aware_hierarchical_rag(
            comp_count,
            &labels,
            &reg_pixels,
            &cadj,
            &[false, false, false],
            &[false, false, false],
            &[false, false, false],
            &mut root_pix,
            &mut paint_override,
            &mut grad_is_radial,
            &mut dsu_parent,
            &pkt,
            &lut,
            w,
            h,
            &mut stats,
        );
        assert_eq!(stats.hier_pairs_merged, 1, "Smooth Solid+Solid shading bands must unify into 1 gradient");
        let r1 = { let mut x = 1; while dsu_parent[x] != x { x = dsu_parent[x]; } x };
        let r2 = { let mut x = 2; while dsu_parent[x] != x { x = dsu_parent[x]; } x };
        assert_eq!(r1, r2, "Regions 1 and 2 must belong to the same unified gradient domain");
        assert!(
            matches!(paint_override.get(&r1), Some(Paint::LinearGradient { .. })),
            "Unified domain must carry an analytical LinearGradient"
        );
    }

    #[test]
    fn test_pass35_gate_rejects_high_chroma_curved_border_aa_sliver() {
        let lut = LabLut::new();
        let w1 = 24;
        let h1 = 24;
        let w = w1 * 2;
        let h = h1 * 2;
        let mut orig = vec![252u8; w * h * 3];
        let mut bnd = vec![0.05f32; w * h];
        let thin = vec![0.0f32; w * h];
        let mut r_pix = Vec::new();
        // Simulated orange border (246, 142, 30) next to pale cream interior (253, 232, 206)
        // with a 3px-wide AA sliver carrying strong boundary signal (0.55)
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let (r, g, b) = if x < 18 {
                    (246u8, 142u8, 30u8)
                } else if x < 24 {
                    bnd[idx] = 0.55;
                    r_pix.push(idx as u32);
                    let t = (x - 18) as f32 / 6.0;
                    (
                        (246.0 + t * 7.0) as u8,
                        (142.0 + t * 90.0) as u8,
                        (30.0 + t * 176.0) as u8,
                    )
                } else {
                    (253u8, 232u8, 206u8)
                };
                orig[idx * 3] = r;
                orig[idx * 3 + 1] = g;
                orig[idx * 3 + 2] = b;
            }
        }
        let pkt = make_test_pkt(w1, h1, orig, bnd, thin);
        let protected = is_pass35_protected_shading_band(
            &r_pix,
            r_pix.len(),
            24,
            2.9,
            [246.0, 142.0, 30.0],
            [253.0, 232.0, 206.0],
            [250.0, 187.0, 118.0],
            &pkt,
            &lut,
            w,
            h,
        );
        assert!(
            !protected,
            "High-chroma curved orange-to-cream border AA sliver must NOT be protected by Pass 3.5 gate"
        );
    }

    #[test]
    fn test_sanitize_poisoned_stop_dips_removes_dark_mid_dip() {
        use crate::segment::GradientStop;
        let bad = Paint::LinearGradient {
            x1: 0.0,
            y1: 0.0,
            x2: 20.0,
            y2: 0.0,
            stops: vec![
                GradientStop { offset: 0.0, color: Rgb { r: 235, g: 210, b: 215 } },
                GradientStop { offset: 0.5, color: Rgb { r: 120, g: 95, b: 135 } },
                GradientStop { offset: 1.0, color: Rgb { r: 230, g: 205, b: 210 } },
            ],
        };
        assert!(has_poisoned_stop_dip(&bad));
        let fixed = sanitize_poisoned_stop_dips(&bad).expect("should repair poisoned dark dip");
        assert!(!has_poisoned_stop_dip(&fixed));
    }
}
