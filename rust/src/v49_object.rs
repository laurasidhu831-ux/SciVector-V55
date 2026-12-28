//! V49 — Source-Level Object Reconstruction & Watertight Micro-Feature Guards (Artisan V).
//!
//! Three independently toggleable, zero-hardcoding, bit-exact deterministic Rust mechanisms:
//!   1. `focal_clamp` (`--v49-focal-clamp` / `SCIVECTOR_V49_FOCAL_CLAMP`):
//!      Enforces `dist(f, c) <= 0.78 * r` upstream across every radial gradient fitter
//!      (`segment.rs`, `grad_refit.rs`, `candidate.rs`, `material_v26.rs`) and hard-clamps
//!      in `svg_writer.rs::intern_radial` (`<= 0.774 * r` pre-rounding so serialized SVG
//!      strictly satisfies `<= 0.780 * r` everywhere — eliminating `RADIAL_FOCAL_OUT_OF_SAFE_RADIUS`).
//!   2. `pass35_cleft` (`--v49-pass35-cleft` / `SCIVECTOR_V49_PASS35_CLEFT`):
//!      Physically separates true linear-blend AA fringes from real `1-2px` micro-features in
//!      Pass 3.5: protects local luminance extrema (dark osteocyte clefts, inter-sphere contact
//!      valleys, bright specular rims), super-chromatic thin capillaries/filaments, and
//!      protruding thin branches (`pla >= 0.64*perim, plb <= 0.25*perim`) from destructive
//!      2-way / 3-way AA unmixing, while leaving genuine AA fringes cleanly unmixed.
//!   3. `crossing_stroke` (`--v49-crossing-stroke` / `SCIVECTOR_V49_CROSSING_STROKE`):
//!      (a) Pass 3.68 Lab-hue consistency guard (`de_uv <= 30`, `lab_hue_cos >= 0.88` for
//!          chromatic thin borders) so colored frames never fuse into different-hue touching vessels.
//!      (b) Protects pale shading rims and open curved thin strokes crossing both canvas backdrop
//!          and contrasting colored foreground from fragile centerline-hole extraction, keeping
//!          them as exact watertight planar paths (`crack_px = 0`), plus a 1-step foreground
//!          priority head-start in BFS healing so remaining crossing strokes never leak canvas backdrop.
//!
//! HARD INVARIANTS:
//!   - ZERO `HashMap` / `HashSet`, ZERO `.partial_cmp()`.
//!   - ZERO per-image / coordinate / color / filename hardcoding.
//!   - When all flags are `false`, execution is 100% bit-exact identical to frozen V40.1 / V42A2.

use crate::color::{delta_e, Lab};

/// Upstream radial gradient focal-radius safety cap for fitting (`<= 0.78 * r`).
pub const V49_MAX_FOCAL_RATIO: f32 = 0.78;
/// Pre-serialization focal-radius safety cap (`<= 0.774 * r`) so 2-decimal SVG formatting
/// strictly satisfies `hypot(fx - cx, fy - cy) <= 0.780 * r` even on small radii (`r >= 2`).
pub const V49_EMIT_FOCAL_RATIO: f32 = 0.774;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V49Flags {
    /// Clamp ALL emitted radial gradient focals to `<= 0.78 * r` upstream.
    pub focal_clamp: bool,
    /// Pass 3.5 AA vs shadow/cleft/pore-rim/capillary physical distinction.
    pub pass35_cleft: bool,
    /// Crossing thin stroke watertight preservation + Pass 3.68 Lab-hue guard.
    pub crossing_stroke: bool,
}

impl V49Flags {
    #[inline]
    #[allow(dead_code)]
    pub fn any(self) -> bool {
        self.focal_clamp || self.pass35_cleft || self.crossing_stroke
    }

    #[inline]
    pub fn max_focal_ratio(self, legacy_ratio: f32) -> f32 {
        if self.focal_clamp {
            V49_MAX_FOCAL_RATIO
        } else {
            legacy_ratio
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V49Stats {
    pub pass35_clefts_protected: usize,
    pub pass368_hue_blocked: usize,
    pub crossing_strokes_kept_planar: usize,
    pub radial_focals_clamped: usize,
}

#[inline]
pub fn lab_chroma(c: Lab) -> f32 {
    (c.a * c.a + c.b * c.b).sqrt()
}

#[inline]
pub fn lab_hue_cos(a: Lab, b: Lab) -> f32 {
    let ca = lab_chroma(a);
    let cb = lab_chroma(b);
    if ca < 4.0 && cb < 4.0 {
        return 1.0;
    }
    if ca < 2.5 || cb < 2.5 {
        return 0.78;
    }
    ((a.a * b.a + a.b * b.b) / (ca * cb)).clamp(-1.0, 1.0)
}

/// Clamp gradient-space radial focal `(fx, fy)` strictly inside `max_ratio * r` of `(cx, cy)`.
/// Returns `(clamped_fx, clamped_fy, was_clamped)`.
#[inline]
pub fn clamp_radial_focal(
    cx: f32,
    cy: f32,
    fx: f32,
    fy: f32,
    r: f32,
    max_ratio: f32,
) -> (f32, f32, bool) {
    if !r.is_finite() || r <= 1e-4 || !max_ratio.is_finite() || max_ratio <= 0.0 {
        return (cx, cy, (fx - cx).abs() > 1e-4 || (fy - cy).abs() > 1e-4);
    }
    let vx = fx - cx;
    let vy = fy - cy;
    let d = (vx * vx + vy * vy).sqrt();
    let lim = r * max_ratio;
    if d > lim && d > 1e-6 {
        let sc = lim / d;
        (cx + vx * sc, cy + vy * sc, true)
    } else {
        (fx, fy, false)
    }
}

/// Pass 3.5 physical distinction: decide whether candidate sliver `u` is a genuine thin
/// anatomical/structural micro-feature (local dark valley / cleft, bright specular rim,
/// super-chromatic thin capillary, or protruding branch) rather than a convex AA blend
/// of `parent_labs`.
#[allow(clippy::too_many_arguments)]
pub fn is_pass35_protected_micro_feature(
    lab_u: Lab,
    lab_proj: Lab,
    parent_labs: &[Lab],
    area: usize,
    perim: f32,
    pla: u32,
    plb: u32,
    bbox_max_span_2x: usize,
    is_two_way: bool,
) -> bool {
    if parent_labs.len() < 2 || area < 16 {
        return false;
    }

    let mut min_l = f32::INFINITY;
    let mut max_l = f32::NEG_INFINITY;
    let mut max_c = 0.0f32;
    let mut max_de_parents = 0.0f32;
    for i in 0..parent_labs.len() {
        let li = parent_labs[i].l;
        if li < min_l {
            min_l = li;
        }
        if li > max_l {
            max_l = li;
        }
        let ci = lab_chroma(parent_labs[i]);
        if ci > max_c {
            max_c = ci;
        }
        for j in (i + 1)..parent_labs.len() {
            let d = delta_e(parent_labs[i], parent_labs[j]);
            if d > max_de_parents {
                max_de_parents = d;
            }
        }
    }

    let is_dark_ink_edge = min_l < 35.0 && max_l > 76.0 && max_de_parents > 38.0;
    let cu_c = lab_chroma(lab_u);

    // (1) Local luminance extremum: true convex AA blend lies strictly BETWEEN min_l and max_l.
    // A sliver strictly darker than ALL its neighbors by >= 6.5 L* (dark osteocyte cleft,
    // inter-sphere contact groove, pore rim shadow) or brighter by >= 6.5 L* (bright specular
    // filament) is physically NOT an AA fringe.
    if area >= 18 && !is_dark_ink_edge {
        if lab_u.l < min_l - 6.5 || lab_u.l > max_l + 6.5 {
            return true;
        }
    }

    // (2) Super-chromatic or distinct-hue thin capillary/filament:
    // Linear RGB blending is chroma-convex (never increases chroma above max parent chroma).
    if area >= 16 && cu_c >= 16.0 && cu_c > max_c + 7.5 {
        return true;
    }
    if area >= 18 && !is_dark_ink_edge && cu_c >= 20.0 && lab_hue_cos(lab_u, lab_proj) < 0.86 {
        return true;
    }

    // (3) Protruding thin branch / capillary twig / cleft (2-way only):
    // A true AA fringe is sandwiched between `pa` and `pb` (~40-50% perimeter each).
    // A protruding twig/cleft extending from `pb` into surrounding matrix `pa` touches `pa`
    // along BOTH flanks + tip (`pla >= 0.64 * perim`) and `pb` only at its narrow root
    // (`plb <= 0.25 * perim`, `plb <= 0.36 * pla`), with real spatial extent (`>= 3px` at 1x).
    if is_two_way && area >= 32 && bbox_max_span_2x >= 6 && perim > 1.0 {
        let fa = (pla as f32) / perim;
        let fb = (plb as f32) / perim;
        let is_small_ink_corner = min_l < 35.0 && max_l > 76.0 && max_de_parents > 42.0 && area < 88;
        if !is_small_ink_corner
            && fa >= 0.64
            && fb <= 0.25
            && (plb as f32) <= 0.36 * (pla as f32)
            && delta_e(lab_u, parent_labs[0]) >= 8.5
        {
            return true;
        }
    }

    false
}

/// Pass 3.68 Lab-hue consistency guard for thin-to-thin same-ink border fusion.
/// Allows genuine subpixel AA dilution of the same ink (e.g. `#0b56db` <-> `#587ed6`),
/// while blocking distinct-hue chromatic collisions (e.g. orange rounded box border vs
/// touching red capillary).
#[inline]
pub fn pass368_thin_hue_compatible(lab_u: Lab, lab_v: Lab, de_uv: f32) -> bool {
    if de_uv > 44.0 {
        return false;
    }
    let cu = lab_chroma(lab_u);
    let cv = lab_chroma(lab_v);
    if cu >= 16.0 && cv >= 16.0 && lab_hue_cos(lab_u, lab_v) < 0.88 {
        return false;
    }
    true
}

/// Decide whether a thin stroke candidate in `stroke.rs` should stay as an exact watertight
/// planar filled path rather than being lifted into `Layer_Strokes` (which punches a hole
/// and runs BFS background healing).
#[allow(clippy::too_many_arguments)]
pub fn should_keep_crossing_stroke_planar(
    stroke_lab: Lab,
    canvas_bg_lab: Lab,
    canvas_bg_perim_frac: f64,
    colored_fg_perim_frac: f64,
    distinct_fg_cnt: usize,
    is_closed: bool,
    is_straight_line: bool,
    is_two_sided_seam: bool,
    is_corroborated_dash: bool,
) -> bool {
    if is_two_sided_seam || is_corroborated_dash {
        return false;
    }
    if colored_fg_perim_frac < 0.12 {
        return false; // Pure-canvas stroke -> safe to extract as centerline stroke
    }

    // (A) Pale / low-contrast shading rim sitting between canvas backdrop & colored foreground
    //     (e.g. light blue-grey `#c3cbd2` highlight rim next to white canvas). Lifting this into
    //     Layer_Strokes causes BFS to flood white canvas under the rim -> backdrop crack leaks!
    let de_stroke_bg = delta_e(stroke_lab, canvas_bg_lab);
    if stroke_lab.l > 58.0
        && de_stroke_bg < 32.0
        && canvas_bg_perim_frac >= 0.08
        && colored_fg_perim_frac >= 0.12
    {
        return true;
    }

    // (B) Open curved crossing stroke bridging canvas backdrop and contrasting colored foreground
    //     (e.g. thin curved dark PEG coils / filaments crossing phospholipid tails onto white canvas).
    //     Closed box/circle outlines and straight leader/border segments remain centerline strokes.
    if !is_closed
        && !is_straight_line
        && canvas_bg_perim_frac >= 0.10
        && colored_fg_perim_frac >= 0.15
    {
        return true;
    }

    // (C) Open curved stroke grazing multiple contrasting foreground regions alongside backdrop.
    if !is_closed
        && !is_straight_line
        && distinct_fg_cnt >= 2
        && colored_fg_perim_frac >= 0.35
        && canvas_bg_perim_frac >= 0.05
    {
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::LabLut;

    #[test]
    fn test_v49_radial_focal_clamp_strictly_within_078r() {
        let (fx, fy, clamped) = clamp_radial_focal(100.0, 200.0, 108.8, 200.0, 10.0, V49_MAX_FOCAL_RATIO);
        assert!(clamped);
        let ratio = ((fx - 100.0).hypot(fy - 200.0)) / 10.0;
        assert!(ratio <= 0.7801 && ratio >= 0.779, "ratio={}", ratio);

        // Emit clamp survives 2-decimal rounding even on tiny r = 2.0
        let (efx, efy, eclamped) = clamp_radial_focal(50.0, 50.0, 51.9, 50.0, 2.0, V49_EMIT_FOCAL_RATIO);
        assert!(eclamped);
        let fx_r = (efx * 100.0).round() / 100.0;
        let fy_r = (efy * 100.0).round() / 100.0;
        let ratio_rounded = ((fx_r - 50.0).hypot(fy_r - 50.0)) / 2.0;
        assert!(ratio_rounded <= 0.78, "rounded ratio={}", ratio_rounded);

        // Concentric stays untouched
        let (cx2, cy2, c2) = clamp_radial_focal(10.0, 20.0, 10.0, 20.0, 15.0, V49_MAX_FOCAL_RATIO);
        assert!(!c2 && cx2 == 10.0 && cy2 == 20.0);
    }

    #[test]
    fn test_v49_pass35_protects_clefts_and_capillaries_not_text_aa() {
        let lut = LabLut::new();
        // Case 1: Pale osteocyte dark cleft between two warm beige/pink cell lobes -> MUST PROTECT
        let lab_a = lut.rgb_to_lab(236, 198, 178);
        let lab_b = lut.rgb_to_lab(228, 186, 166);
        let lab_cleft = lut.rgb_to_lab(190, 145, 130);
        let lab_proj = lut.rgb_to_lab(232, 192, 172);
        assert!(is_pass35_protected_micro_feature(
            lab_cleft,
            lab_proj,
            &[lab_a, lab_b],
            42,
            34.0,
            18,
            16,
            14,
            true,
        ));

        // Case 2: Thin red capillary twig protruding from dark-red trunk into beige bone -> MUST PROTECT
        let lab_bone = lut.rgb_to_lab(240, 224, 198);
        let lab_trunk = lut.rgb_to_lab(182, 54, 52);
        let lab_twig = lut.rgb_to_lab(212, 118, 108);
        let lab_p2 = lut.rgb_to_lab(211, 139, 125);
        assert!(is_pass35_protected_micro_feature(
            lab_twig,
            lab_p2,
            &[lab_bone, lab_trunk],
            48,
            40.0,
            31, // 77.5% beige bone flanks
            6,  // 15% narrow trunk root
            16,
            true,
        ));

        // Case 3: Standard 1px grey AA fringe between black text and white canvas -> MUST NOT PROTECT
        let lab_white = lut.rgb_to_lab(255, 255, 255);
        let lab_black = lut.rgb_to_lab(18, 18, 18);
        let lab_aa = lut.rgb_to_lab(140, 140, 140);
        assert!(!is_pass35_protected_micro_feature(
            lab_aa,
            lab_aa,
            &[lab_white, lab_black],
            36,
            36.0,
            18,
            18,
            14,
            true,
        ));
    }

    #[test]
    fn test_v49_pass368_blocks_orange_vs_red_allows_same_blue_ink() {
        let lut = LabLut::new();
        let lab_orange = lut.rgb_to_lab(244, 151, 36);
        let lab_red = lut.rgb_to_lab(212, 82, 76);
        let de_or = delta_e(lab_orange, lab_red);
        assert!(!pass368_thin_hue_compatible(lab_orange, lab_red, de_or));

        let lab_blue = lut.rgb_to_lab(11, 86, 219);
        let lab_blue_aa = lut.rgb_to_lab(88, 126, 214);
        let de_bl = delta_e(lab_blue, lab_blue_aa);
        assert!(pass368_thin_hue_compatible(lab_blue, lab_blue_aa, de_bl));
    }

    #[test]
    fn test_v49_crossing_stroke_guard() {
        let lut = LabLut::new();
        let bg = lut.rgb_to_lab(253, 253, 253);
        let pale_rim = lut.rgb_to_lab(195, 203, 210); // #c3cbd2
        let dark_ink = lut.rgb_to_lab(24, 24, 26);

        // Pale rim between canvas and colored shape -> keep planar
        assert!(should_keep_crossing_stroke_planar(
            pale_rim, bg, 0.40, 0.55, 1, false, false, false, false
        ));
        // Open curved dark coil crossing colored shape onto canvas -> keep planar
        assert!(should_keep_crossing_stroke_planar(
            dark_ink, bg, 0.55, 0.35, 1, false, false, false, false
        ));
        // Closed rounded-box border -> still extract as clean centerline stroke
        assert!(!should_keep_crossing_stroke_planar(
            dark_ink, bg, 0.50, 0.50, 1, true, false, false, false
        ));
        // Straight line -> still extract as clean centerline stroke
        assert!(!should_keep_crossing_stroke_planar(
            dark_ink, bg, 0.50, 0.45, 1, false, true, false, false
        ));
        // Pure-canvas curved arrow -> still extract as clean centerline stroke
        assert!(!should_keep_crossing_stroke_planar(
            dark_ink, bg, 0.94, 0.04, 1, false, false, false, false
        ));
    }
}
