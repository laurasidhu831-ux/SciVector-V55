//! Illustrator-compliant compact SVG writer with:
//!   - Shared-chain lossless geometry simplification (<= 0.05px Hausdorff, exact forward/reverse parity)
//!   - Gradient deduplication (DeltaRGB <= 1, normalized geometry <= 0.2px), collinear stop pruning,
//!     and zero unused <defs>
//!   - Compact relative path serialization (m/l/h/v/c/s/z) with exact integer delta tracking (zero drift),
//!     repeated command omission, safe `s` smooth cubic chaining (< 0.005px C1 match),
//!     leading-zero dropping, and compact whitespace/hex formatting
//!   - Native gradients, exact circles/ellipses/rects, centerline thin-stroke layer (<g id="Layer_Strokes">),
//!     zero-seam layering, and structured JSON telemetry.

use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;

use crate::color::Rgb;
use crate::fit::{FittedChain, PrimitiveSeg, Pt};
use crate::crystal_v36b::WeakRidgeLine;
use crate::material_v26::{MaterialV26Output, SoftStrokeRibbon};
use crate::segment::{GradientStop, Paint, SegmentationResult};
use crate::stroke::StrokePrim;
use crate::topology::BoundaryGraph;

/// Default coordinate quantization scale: 100 = 0.01px (exact).
/// Overridable via env `SCIVECTOR_COORD_SCALE=10` (0.1px, max rounding err 0.05px) for A/B testing.
#[inline]
fn active_coord_scale() -> i64 {
    match std::env::var("SCIVECTOR_COORD_SCALE") {
        Ok(v) if v.trim() == "10" => 10,
        _ => 100,
    }
}

#[inline]
fn fmt_f(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{}", r.round() as i64)
    } else {
        let s = format!("{:.2}", r);
        let t = s.trim_end_matches('0').trim_end_matches('.');
        if let Some(rest) = t.strip_prefix("0.") {
            format!(".{}", rest)
        } else if let Some(rest) = t.strip_prefix("-0.") {
            format!("-.{}", rest)
        } else {
            t.to_string()
        }
    }
}

/// Format an integer quantized coordinate delta (in units of `1/scale` px) compactly:
/// strips trailing fractional zeros and drops leading zero for (-1, 1).
#[inline]
fn fmt_q_into(out: &mut String, q: i64, scale: i64) {
    if q == 0 {
        out.push('0');
        return;
    }
    let aq = if q < 0 {
        out.push('-');
        -q
    } else {
        q
    };
    let ip = aq / scale;
    let fp = aq % scale;
    if fp == 0 {
        let _ = write!(out, "{}", ip);
        return;
    }
    if ip != 0 {
        let _ = write!(out, "{}", ip);
    }
    out.push('.');
    if scale == 100 {
        let d1 = (fp / 10) as u8;
        let d2 = (fp % 10) as u8;
        out.push((b'0' + d1) as char);
        if d2 != 0 {
            out.push((b'0' + d2) as char);
        }
    } else if scale == 10 {
        out.push((b'0' + fp as u8) as char);
    } else {
        let dec = if scale == 1000 { 3 } else { 2 };
        let s = format!("{:0width$}", fp, width = dec);
        out.push_str(s.trim_end_matches('0'));
    }
}

/// Compact hex color (#abc when pairable, otherwise #abcdef).
#[inline]
fn rgb_to_compact_hex(c: Rgb) -> String {
    if (c.r >> 4) == (c.r & 0x0f)
        && (c.g >> 4) == (c.g & 0x0f)
        && (c.b >> 4) == (c.b & 0x0f)
    {
        format!("#{:x}{:x}{:x}", c.r & 0x0f, c.g & 0x0f, c.b & 0x0f)
    } else {
        format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b)
    }
}

/// Compact gradient stop offset (e.g. 0, 1, .14, .235).
#[inline]
fn fmt_stop_offset(offset: f32) -> String {
    let clamped = offset.clamp(0.0, 1.0);
    let pct_q = (clamped * 1000.0).round() as i64; // 0.1% steps
    if pct_q <= 0 {
        return "0".to_string();
    }
    if pct_q >= 1000 {
        return "1".to_string();
    }
    if pct_q % 10 == 0 {
        let p = pct_q / 10; // 1..99
        let mut s = String::with_capacity(4);
        s.push('.');
        s.push((b'0' + (p / 10) as u8) as char);
        if p % 10 != 0 {
            s.push((b'0' + (p % 10) as u8) as char);
        }
        s
    } else {
        format!(".{:03}", pct_q)
    }
}

/// Simplify collinear interior gradient stops within `max_channel_err <= 1.0` RGB.
fn simplify_stops(stops: &[GradientStop], max_err: f32) -> Vec<GradientStop> {
    if stops.len() <= 2 {
        return stops.to_vec();
    }
    let mut kept: Vec<GradientStop> = Vec::with_capacity(stops.len());
    kept.push(stops[0].clone());
    for i in 1..(stops.len() - 1) {
        let a = kept.last().unwrap();
        let b = &stops[i];
        let c = &stops[i + 1];
        let span = c.offset - a.offset;
        if span > 1e-5 {
            let u = ((b.offset - a.offset) / span).clamp(0.0, 1.0);
            let er = (b.color.r as f32 - (a.color.r as f32 + u * (c.color.r as f32 - a.color.r as f32))).abs();
            let eg = (b.color.g as f32 - (a.color.g as f32 + u * (c.color.g as f32 - a.color.g as f32))).abs();
            let eb = (b.color.b as f32 - (a.color.b as f32 + u * (c.color.b as f32 - a.color.b as f32))).abs();
            if er.max(eg).max(eb) <= max_err {
                continue;
            }
        }
        kept.push(b.clone());
    }
    kept.push(stops.last().unwrap().clone());
    kept
}

#[derive(Clone, Debug)]
struct LinearGradDef {
    id: String,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    stops: Vec<GradientStop>,
}

#[derive(Clone, Debug)]
struct RadialGradDef {
    id: String,
    cx: f32,
    cy: f32,
    fx: f32,
    fy: f32,
    r: f32,
    sy: f32,
    angle_deg: f32,
    stops: Vec<GradientStop>,
}

#[inline]
fn stops_close(a: &[GradientStop], b: &[GradientStop]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (sa, sb) in a.iter().zip(b.iter()) {
        if (sa.offset - sb.offset).abs() > 0.006 {
            return false;
        }
        let dr = (sa.color.r as i32 - sb.color.r as i32).abs();
        let dg = (sa.color.g as i32 - sb.color.g as i32).abs();
        let db = (sa.color.b as i32 - sb.color.b as i32).abs();
        if dr > 1 || dg > 1 || db > 1 {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct GradPool {
    linear: Vec<LinearGradDef>,
    radial: Vec<RadialGradDef>,
    lin_buckets: BTreeMap<(i32, i32, i32, i32, usize), Vec<usize>>,
    rad_buckets: BTreeMap<(i32, i32, i32, usize), Vec<usize>>,
    deduped_count: usize,
    focal_clamp: bool,
    focals_clamped: usize,
}

impl GradPool {
    fn intern_linear(
        &mut self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        stops: &[GradientStop],
    ) -> String {
        let simp = simplify_stops(stops, 1.0);
        let bkey = (
            (x1 * 2.0).round() as i32,
            (y1 * 2.0).round() as i32,
            (x2 * 2.0).round() as i32,
            (y2 * 2.0).round() as i32,
            simp.len(),
        );
        if let Some(cands) = self.lin_buckets.get(&bkey) {
            for &idx in cands {
                let g = &self.linear[idx];
                if (g.x1 - x1).abs() <= 0.25
                    && (g.y1 - y1).abs() <= 0.25
                    && (g.x2 - x2).abs() <= 0.25
                    && (g.y2 - y2).abs() <= 0.25
                    && stops_close(&g.stops, &simp)
                {
                    self.deduped_count += 1;
                    return g.id.clone();
                }
            }
        }
        let id_num = self.linear.len() + 1;
        let id = format!("SciGrad_L{}", id_num);
        let idx = self.linear.len();
        self.linear.push(LinearGradDef {
            id: id.clone(),
            x1,
            y1,
            x2,
            y2,
            stops: simp,
        });
        self.lin_buckets.entry(bkey).or_default().push(idx);
        id
    }

    fn intern_radial(
        &mut self,
        cx: f32,
        cy: f32,
        fx: f32,
        fy: f32,
        r: f32,
        sy: f32,
        angle_deg: f32,
        stops: &[GradientStop],
    ) -> String {
        let (fx, fy) = if self.focal_clamp {
            let (cfx, cfy, was_clamped) = crate::v49_object::clamp_radial_focal(
                cx,
                cy,
                fx,
                fy,
                r,
                crate::v49_object::V49_EMIT_FOCAL_RATIO,
            );
            if was_clamped {
                self.focals_clamped += 1;
            }
            (cfx, cfy)
        } else {
            (fx, fy)
        };
        let simp = simplify_stops(stops, 1.0);
        let bkey = (
            (cx * 2.0).round() as i32,
            (cy * 2.0).round() as i32,
            (r * 2.0).round() as i32,
            simp.len(),
        );
        if let Some(cands) = self.rad_buckets.get(&bkey) {
            for &idx in cands {
                let g = &self.radial[idx];
                if (g.cx - cx).abs() <= 0.25
                    && (g.cy - cy).abs() <= 0.25
                    && (g.fx - fx).abs() <= 0.25
                    && (g.fy - fy).abs() <= 0.25
                    && (g.r - r).abs() <= 0.25
                    && (g.sy - sy).abs() <= 0.01
                    && (g.angle_deg - angle_deg).abs() <= 0.25
                    && stops_close(&g.stops, &simp)
                {
                    self.deduped_count += 1;
                    return g.id.clone();
                }
            }
        }
        let id_num = self.radial.len() + 1;
        let id = format!("SciGrad_R{}", id_num);
        let idx = self.radial.len();
        self.radial.push(RadialGradDef {
            id: id.clone(),
            cx,
            cy,
            fx,
            fy,
            r,
            sy,
            angle_deg,
            stops: simp,
        });
        self.rad_buckets.entry(bkey).or_default().push(idx);
        id
    }

    fn write_defs(&self, out: &mut String) {
        for g in &self.linear {
            let _ = write!(
                out,
                "<linearGradient id=\"{}\" gradientUnits=\"userSpaceOnUse\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\">",
                g.id,
                fmt_f(g.x1 as f64),
                fmt_f(g.y1 as f64),
                fmt_f(g.x2 as f64),
                fmt_f(g.y2 as f64),
            );
            for st in &g.stops {
                let _ = write!(
                    out,
                    "<stop offset=\"{}\" stop-color=\"{}\"/>",
                    fmt_stop_offset(st.offset),
                    rgb_to_compact_hex(st.color),
                );
            }
            out.push_str("</linearGradient>");
        }
        for g in &self.radial {
            let has_focal = (g.fx - g.cx).abs() > 0.05 || (g.fy - g.cy).abs() > 0.05;
            let has_ell = (g.sy - 1.0).abs() > 0.05;
            let has_rot = g.angle_deg.abs() > 0.5;
            let tf_str = if has_ell && has_rot {
                format!(
                    " gradientTransform=\"translate({} {}) rotate({}) scale(1 {}) translate({} {})\"",
                    fmt_f(g.cx as f64),
                    fmt_f(g.cy as f64),
                    fmt_f(g.angle_deg as f64),
                    fmt_f(g.sy as f64),
                    fmt_f(-(g.cx as f64)),
                    fmt_f(-(g.cy as f64)),
                )
            } else if has_ell {
                format!(
                    " gradientTransform=\"translate({} {}) scale(1 {}) translate({} {})\"",
                    fmt_f(g.cx as f64),
                    fmt_f(g.cy as f64),
                    fmt_f(g.sy as f64),
                    fmt_f(-(g.cx as f64)),
                    fmt_f(-(g.cy as f64)),
                )
            } else {
                String::new()
            };
            if has_focal {
                let _ = write!(
                    out,
                    "<radialGradient id=\"{}\" gradientUnits=\"userSpaceOnUse\" cx=\"{}\" cy=\"{}\" fx=\"{}\" fy=\"{}\" r=\"{}\"{}>",
                    g.id,
                    fmt_f(g.cx as f64),
                    fmt_f(g.cy as f64),
                    fmt_f(g.fx as f64),
                    fmt_f(g.fy as f64),
                    fmt_f(g.r as f64),
                    tf_str,
                );
            } else {
                let _ = write!(
                    out,
                    "<radialGradient id=\"{}\" gradientUnits=\"userSpaceOnUse\" cx=\"{}\" cy=\"{}\" r=\"{}\"{}>",
                    g.id,
                    fmt_f(g.cx as f64),
                    fmt_f(g.cy as f64),
                    fmt_f(g.r as f64),
                    tf_str,
                );
            }
            for st in &g.stops {
                let _ = write!(
                    out,
                    "<stop offset=\"{}\" stop-color=\"{}\"/>",
                    fmt_stop_offset(st.offset),
                    rgb_to_compact_hex(st.color),
                );
            }
            out.push_str("</radialGradient>");
        }
    }
}

/// Perpendicular distance from point `p` to segment `[a, b]` and its normalized projection `t`.
#[inline]
fn pt_to_line_dist_t(p: Pt, a: Pt, b: Pt) -> (f64, f64) {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-12 {
        return (((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt(), 0.0);
    }
    let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2;
    let proj_x = a.x + t * dx;
    let proj_y = a.y + t * dy;
    (((p.x - proj_x).powi(2) + (p.y - proj_y).powi(2)).sqrt(), t)
}

/// Lossless shared-chain simplification (strict `<= tol` Hausdorff bound, guaranteed exact
/// forward/reverse shared-edge parity because it runs ONCE per shared chain before face assembly!).
fn simplify_chain_segs(segs: &[PrimitiveSeg], tol: f64) -> Vec<PrimitiveSeg> {
    if segs.is_empty() {
        return Vec::new();
    }
    // Pass 1: Flatten straight cubics to lines when both control points stay within `tol` of chord
    let mut flat: Vec<PrimitiveSeg> = Vec::with_capacity(segs.len());
    for &seg in segs {
        match seg {
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                if p0.x.is_finite()
                    && p0.y.is_finite()
                    && c1.x.is_finite()
                    && c1.y.is_finite()
                    && c2.x.is_finite()
                    && c2.y.is_finite()
                    && p3.x.is_finite()
                    && p3.y.is_finite()
                {
                    let (d1, t1) = pt_to_line_dist_t(c1, p0, p3);
                    let (d2, t2) = pt_to_line_dist_t(c2, p0, p3);
                    if t1 >= 0.0 && t1 <= 1.0 && t2 >= 0.0 && t2 <= 1.0 && d1 <= tol && d2 <= tol {
                        flat.push(PrimitiveSeg::Line { p0, p1: p3 });
                        continue;
                    }
                }
                flat.push(seg);
            }
            PrimitiveSeg::Line { .. } => flat.push(seg),
        }
    }

    // Pass 2: Merge consecutive collinear line segments with exact cumulative interior-vertex check
    let mut out: Vec<PrimitiveSeg> = Vec::with_capacity(flat.len());
    let mut interior_pts: Vec<Pt> = Vec::new();
    for seg in flat {
        match seg {
            PrimitiveSeg::Line { p0, p1 } => {
                if !p0.x.is_finite() || !p0.y.is_finite() || !p1.x.is_finite() || !p1.y.is_finite()
                {
                    interior_pts.clear();
                    out.push(seg);
                    continue;
                }
                if let Some(PrimitiveSeg::Line { p0: prev_p0, p1: prev_p1 }) = out.last().copied() {
                    if (prev_p1.x - p0.x).abs() < 1e-6 && (prev_p1.y - p0.y).abs() < 1e-6 {
                        let mut ok = true;
                        let (dm, tm) = pt_to_line_dist_t(prev_p1, prev_p0, p1);
                        if tm < 0.0 || tm > 1.0 || dm > tol {
                            ok = false;
                        } else {
                            for &ipt in &interior_pts {
                                let (di, ti) = pt_to_line_dist_t(ipt, prev_p0, p1);
                                if ti < 0.0 || ti > 1.0 || di > tol {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            interior_pts.push(prev_p1);
                            *out.last_mut().unwrap() = PrimitiveSeg::Line { p0: prev_p0, p1 };
                            continue;
                        }
                    }
                }
                interior_pts.clear();
                out.push(seg);
            }
            PrimitiveSeg::Cubic { .. } => {
                interior_pts.clear();
                out.push(seg);
            }
        }
    }
    out
}

pub struct SvgStats {
    pub num_paths: usize,
    pub num_circles: usize,
    pub num_ellipses: usize,
    pub num_rects: usize,
    pub num_centerline_strokes: usize,
    pub num_stroke_circles: usize,
    pub num_linear_grads: usize,
    pub num_radial_grads: usize,
    pub num_line_segs: usize,
    pub num_cubic_segs: usize,
}

#[derive(Default)]
struct PathWriter {
    d: String,
    cur_q: (i64, i64),
    start_q: (i64, i64),
    has_subpath: bool,
    first_pt: bool,
    last_cmd: u8,
    prev_has_num: bool,
    /// Relative offset of previous cubic's c2 relative to previous endpoint: (c2_q - end_q).
    /// Reflected c1 delta for next smooth `s` command is (-last_c2_rel.0, -last_c2_rel.1).
    last_c2_rel: Option<(i64, i64)>,
    scale: i64,
    /// Strict C1 reflection tolerance in quantized integer units (for 0.01px -> 0 units = <0.005px!).
    smooth_tol_q: i64,
}

impl PathWriter {
    fn new(scale: i64) -> Self {
        Self {
            scale,
            smooth_tol_q: if scale >= 100 { 0 } else { 0 },
            ..Self::default()
        }
    }

    #[inline]
    fn qpt(&self, x: f64, y: f64) -> (i64, i64) {
        let sf = self.scale as f64;
        ((x * sf).round() as i64, (y * sf).round() as i64)
    }

    #[inline]
    fn begin_subpath(&mut self) {
        self.first_pt = true;
        self.last_c2_rel = None;
    }

    #[inline]
    fn emit_cmd(&mut self, cmd: u8) {
        if cmd != self.last_cmd {
            self.d.push(cmd as char);
            self.last_cmd = cmd;
            self.prev_has_num = false;
        }
    }

    #[inline]
    fn emit_num(&mut self, q: i64) {
        if self.prev_has_num && q >= 0 {
            self.d.push(' ');
        }
        fmt_q_into(&mut self.d, q, self.scale);
        self.prev_has_num = true;
    }

    #[inline]
    fn emit_move(&mut self, q0: (i64, i64)) {
        if !self.has_subpath {
            self.emit_cmd(b'M');
            self.emit_num(q0.0);
            self.emit_num(q0.1);
            self.last_cmd = b'L'; // SVG implicit command after M is L
            self.has_subpath = true;
        } else {
            let dx = q0.0 - self.cur_q.0;
            let dy = q0.1 - self.cur_q.1;
            self.emit_cmd(b'm');
            self.emit_num(dx);
            self.emit_num(dy);
            self.last_cmd = b'l'; // SVG implicit command after m is l
        }
        self.cur_q = q0;
        self.start_q = q0;
        self.first_pt = false;
        self.last_c2_rel = None;
    }

    #[inline]
    fn push_seg(&mut self, seg: PrimitiveSeg, stats: &mut SvgStats) {
        match seg {
            PrimitiveSeg::Line { p0, p1 } => {
                if !p0.x.is_finite() || !p0.y.is_finite() || !p1.x.is_finite() || !p1.y.is_finite()
                {
                    return;
                }
                let q0 = self.qpt(p0.x, p0.y);
                let q1 = self.qpt(p1.x, p1.y);
                if self.first_pt {
                    self.emit_move(q0);
                }
                let dx = q1.0 - self.cur_q.0;
                let dy = q1.1 - self.cur_q.1;
                // V15 topological degeneracy guard: skip zero-length serialized micro-lines
                if dx == 0 && dy == 0 {
                    return;
                }
                if dy == 0 {
                    self.emit_cmd(b'h');
                    self.emit_num(dx);
                } else if dx == 0 {
                    self.emit_cmd(b'v');
                    self.emit_num(dy);
                } else {
                    self.emit_cmd(b'l');
                    self.emit_num(dx);
                    self.emit_num(dy);
                }
                self.cur_q = q1;
                self.last_c2_rel = None;
                stats.num_line_segs += 1;
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                if !p0.x.is_finite()
                    || !p0.y.is_finite()
                    || !c1.x.is_finite()
                    || !c1.y.is_finite()
                    || !c2.x.is_finite()
                    || !c2.y.is_finite()
                    || !p3.x.is_finite()
                    || !p3.y.is_finite()
                {
                    return;
                }
                let q0 = self.qpt(p0.x, p0.y);
                let qc1 = self.qpt(c1.x, c1.y);
                let qc2 = self.qpt(c2.x, c2.y);
                let q3 = self.qpt(p3.x, p3.y);
                if self.first_pt {
                    self.emit_move(q0);
                }
                if self.cur_q == q3 && qc1 == q3 && qc2 == q3 {
                    return;
                }
                let dx1 = qc1.0 - self.cur_q.0;
                let dy1 = qc1.1 - self.cur_q.1;
                let dx2 = qc2.0 - self.cur_q.0;
                let dy2 = qc2.1 - self.cur_q.1;
                let dx = q3.0 - self.cur_q.0;
                let dy = q3.1 - self.cur_q.1;

                let can_smooth = if let Some((rc2x, rc2y)) = self.last_c2_rel {
                    (dx1 + rc2x).abs() <= self.smooth_tol_q
                        && (dy1 + rc2y).abs() <= self.smooth_tol_q
                } else {
                    false
                };
                if can_smooth {
                    self.emit_cmd(b's');
                    self.emit_num(dx2);
                    self.emit_num(dy2);
                    self.emit_num(dx);
                    self.emit_num(dy);
                } else {
                    self.emit_cmd(b'c');
                    self.emit_num(dx1);
                    self.emit_num(dy1);
                    self.emit_num(dx2);
                    self.emit_num(dy2);
                    self.emit_num(dx);
                    self.emit_num(dy);
                }
                self.last_c2_rel = Some((dx2 - dx, dy2 - dy));
                self.cur_q = q3;
                stats.num_cubic_segs += 1;
            }
        }
    }

    #[inline]
    fn close_subpath(&mut self) {
        if !self.first_pt {
            self.d.push('z');
            // Per SVG 1.1 spec, `z`/`Z` resets current point to the initial point of the current subpath!
            self.cur_q = self.start_q;
            self.last_cmd = b'z';
            self.prev_has_num = false;
            self.last_c2_rel = None;
        }
    }
}

#[allow(dead_code)]
pub fn write_svg(
    w1x: usize,
    h1x: usize,
    seg: &SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    strokes: &[StrokePrim],
    stroke_bleed_px: f32,
) -> (String, SvgStats) {
    let empty = MaterialV26Output::default();
    write_svg_with_material(w1x, h1x, seg, graph, fitted, strokes, stroke_bleed_px, &empty)
}

fn serialize_loops_d(
    loops: &[Vec<crate::topology::ChainRef>],
    simplified_chains: &[Vec<PrimitiveSeg>],
    coord_scale: i64,
    stats: &mut SvgStats,
) -> String {
    let mut pw = PathWriter::new(coord_scale);
    for lp in loops {
        if lp.is_empty() { continue; }
        pw.begin_subpath();
        for cref in lp {
            let csegs = &simplified_chains[cref.chain_id];
            if cref.forward {
                for &s in csegs { pw.push_seg(s, stats); }
            } else {
                for &s in csegs.iter().rev() { pw.push_seg(s.reversed(), stats); }
            }
        }
        pw.close_subpath();
    }
    pw.d
}

fn write_nested_ribbon(body: &mut String, r: &SoftStrokeRibbon) {
    if r.spine.len() < 2 || r.n_passes == 0 { return; }
    let mut d = String::new();
    if r.is_quad && r.spine.len() == 3 {
        let _ = write!(
            d,
            "M{} {}Q{} {} {} {}",
            fmt_f(r.spine[0].x),
            fmt_f(r.spine[0].y),
            fmt_f(r.spine[1].x),
            fmt_f(r.spine[1].y),
            fmt_f(r.spine[2].x),
            fmt_f(r.spine[2].y)
        );
    } else {
        let _ = write!(d, "M{} {}", fmt_f(r.spine[0].x), fmt_f(r.spine[0].y));
        for p in &r.spine[1..] {
            let _ = write!(d, "L{} {}", fmt_f(p.x), fmt_f(p.y));
        }
    }
    let hex = rgb_to_compact_hex(r.color);
    let ops = crate::material_v26::ribbon_pass_opacities(r.n_passes, r.total_opacity);
    for (i, op) in ops.into_iter().enumerate() {
        let frac = if r.n_passes > 1 { i as f32 / (r.n_passes - 1) as f32 } else { 0.0 };
        let w = r.width_outer * (1.0 - (1.0 - r.inner_ratio) * frac);
        let _ = write!(
            body,
            "<path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\" stroke-linejoin=\"round\" stroke-opacity=\"{}\"/>",
            d, hex, fmt_f(w as f64), fmt_f(op as f64)
        );
    }
}

#[allow(dead_code)]
pub fn write_svg_with_material(
    w1x: usize,
    h1x: usize,
    seg: &SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    strokes: &[StrokePrim],
    stroke_bleed_px: f32,
    mat: &MaterialV26Output,
) -> (String, SvgStats) {
    write_svg_with_material_and_ridges(w1x, h1x, seg, graph, fitted, strokes, stroke_bleed_px, mat, &[])
}

pub fn write_svg_with_material_and_ridges(
    w1x: usize,
    h1x: usize,
    seg: &SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    strokes: &[StrokePrim],
    stroke_bleed_px: f32,
    mat: &MaterialV26Output,
    weak_ridges: &[WeakRidgeLine],
) -> (String, SvgStats) {
    let mut dummy_clamped = 0usize;
    write_svg_with_material_and_ridges_v49(
        w1x,
        h1x,
        seg,
        graph,
        fitted,
        strokes,
        stroke_bleed_px,
        mat,
        weak_ridges,
        false,
        &mut dummy_clamped,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn write_svg_with_material_and_ridges_v49(
    w1x: usize,
    h1x: usize,
    seg: &SegmentationResult,
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    strokes: &[StrokePrim],
    stroke_bleed_px: f32,
    mat: &MaterialV26Output,
    weak_ridges: &[WeakRidgeLine],
    focal_clamp: bool,
    focals_clamped_out: &mut usize,
) -> (String, SvgStats) {
    let coord_scale = active_coord_scale();
    // Pre-simplify every shared chain ONCE (<= 0.05px Hausdorff) so forward & reverse
    // traversals remain 100% mathematically identical with zero seams!
    let simplified_chains: Vec<Vec<PrimitiveSeg>> = fitted
        .iter()
        .map(|fc| simplify_chain_segs(&fc.segs, 0.05))
        .collect();

    let mut grad_pool = GradPool {
        focal_clamp,
        ..GradPool::default()
    };
    let mut mat_defs = String::new();
    let mut body = String::new();
    let mut stroke_body = String::new();
    let mut reg_to_uni: Vec<Option<usize>> = vec![None; seg.regions.len()];
    for (gi, g) in mat.unified_groups.iter().enumerate() {
        for &r in &g.region_ids { if r < reg_to_uni.len() { reg_to_uni[r] = Some(gi); } }
    }
    let mut uni_emitted = vec![false; mat.unified_groups.len()];
    let mut reg_to_tube: Vec<Option<usize>> = vec![None; seg.regions.len()];
    for (gi, g) in mat.tube_groups.iter().enumerate() {
        for &r in &g.region_ids { if r < reg_to_tube.len() { reg_to_tube[r] = Some(gi); } }
    }
    let mut tube_emitted = vec![false; mat.tube_groups.len()];
    let mut stats = SvgStats {
        num_paths: 0,
        num_circles: 0,
        num_ellipses: 0,
        num_rects: 0,
        num_centerline_strokes: 0,
        num_stroke_circles: 0,
        num_linear_grads: 0,
        num_radial_grads: 0,
        num_line_segs: 0,
        num_cubic_segs: 0,
    };

    let mut region_to_face: Vec<Option<usize>> = vec![None; seg.regions.len()];
    let mut face_outer_area: Vec<f64> = vec![0.0; graph.faces.len()];
    for (fi, face) in graph.faces.iter().enumerate() {
        region_to_face[face.region_id] = Some(fi);
        let max_pos = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .map(|fl| fl.signed_area)
            .fold(0.0f64, f64::max);
        face_outer_area[fi] = if max_pos > 0.0 {
            max_pos
        } else {
            seg.regions[face.region_id].area as f64
        };
    }

    let mut face_order: Vec<usize> = (0..graph.faces.len()).collect();
    face_order.sort_by(|&a, &b| {
        face_outer_area[b]
            .partial_cmp(&face_outer_area[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let ra = &seg.regions[graph.faces[a].region_id];
                let rb = &seg.regions[graph.faces[b].region_id];
                ra.is_thin
                    .cmp(&rb.is_thin)
                    .then_with(|| rb.area.cmp(&ra.area))
                    .then_with(|| a.cmp(&b))
            })
    });

    let mut skip_face = vec![false; graph.faces.len()];
    let mut backed_by_solid: Vec<Option<Rgb>> = vec![None; seg.regions.len()];
    for (fi, face) in graph.faces.iter().enumerate() {
        let reg = &seg.regions[face.region_id];
        if reg.touches_border {
            if let Paint::Solid(c) = reg.paint {
                if c == seg.bg_color {
                    skip_face[fi] = true;
                    for fl in &face.loops {
                        if fl.signed_area < 0.0 && fl.nbr_regions.len() == 1 {
                            backed_by_solid[fl.nbr_regions[0]] = Some(seg.bg_color);
                        }
                    }
                }
            }
        }
    }

    // Background canvas rect eliminates any renderer cutout seam leak
    let _ = write!(
        body,
        "<rect id=\"Canvas_Backdrop\" width=\"{}\" height=\"{}\" fill=\"{}\"/>",
        w1x,
        h1x,
        rgb_to_compact_hex(seg.bg_color)
    );

    for fi in face_order {
        if skip_face[fi] {
            continue;
        }
        let face = &graph.faces[fi];
        let reg = &seg.regions[face.region_id];

        // V26-C/D: Emit curved-tube layered material group at exact z-order slot!
        if let Some(tgi) = reg_to_tube[reg.id] {
            if !tube_emitted[tgi] {
                tube_emitted[tgi] = true;
                let tg = &mat.tube_groups[tgi];
                let clip_d = serialize_loops_d(&tg.clip_loops, &simplified_chains, coord_scale, &mut stats);
                if !clip_d.is_empty() {
                    let clip_id = format!("ArtClip_{}", tg.id);
                    let _ = write!(mat_defs, "<clipPath id=\"{}\"><path d=\"{}\" clip-rule=\"evenodd\"/></clipPath>", clip_id, clip_d);
                    let _ = write!(body, "<g id=\"ArtTube_{}\" clip-path=\"url(#{})\">", tg.id, clip_id);
                    let _ = write!(body, "<path d=\"{}\" fill-rule=\"evenodd\" fill=\"{}\"/>", clip_d, rgb_to_compact_hex(tg.base_body_color));
                    write_nested_ribbon(&mut body, &tg.volume_ribbon);
                    for (ei, eg) in tg.end_glows.iter().enumerate() {
                        let gid = format!("ArtGlow_{}_{}", tg.id, ei + 1);
                        let hex = rgb_to_compact_hex(eg.color);
                        let _ = write!(
                            mat_defs,
                            "<radialGradient id=\"{}\" gradientUnits=\"userSpaceOnUse\" cx=\"{}\" cy=\"{}\" r=\"{}\"><stop offset=\"0\" stop-color=\"{}\" stop-opacity=\"{}\"/><stop offset=\".45\" stop-color=\"{}\" stop-opacity=\"{}\"/><stop offset=\"1\" stop-color=\"{}\" stop-opacity=\"0\"/></radialGradient>",
                            gid, fmt_f(eg.cx as f64), fmt_f(eg.cy as f64), fmt_f(eg.r as f64), hex, fmt_f(eg.opacity as f64), hex, fmt_f((eg.opacity * 0.30) as f64), hex
                        );
                        let _ = write!(body, "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"url(#{})\"/>", fmt_f(eg.cx as f64), fmt_f(eg.cy as f64), fmt_f(eg.r as f64), gid);
                        stats.num_radial_grads += 1;
                    }
                    for (bi, sb) in tg.shadow_bands.iter().enumerate() {
                        let bid = format!("ArtBand_{}_{}", tg.id, bi + 1);
                        let hex = rgb_to_compact_hex(sb.color);
                        let op = fmt_f(sb.opacity as f64);
                        let _ = write!(
                            mat_defs,
                            "<linearGradient id=\"{}\" gradientUnits=\"userSpaceOnUse\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"><stop offset=\"0\" stop-color=\"{}\" stop-opacity=\"0\"/><stop offset=\".3\" stop-color=\"{}\" stop-opacity=\"{}\"/><stop offset=\".7\" stop-color=\"{}\" stop-opacity=\"{}\"/><stop offset=\"1\" stop-color=\"{}\" stop-opacity=\"0\"/></linearGradient>",
                            bid, fmt_f(sb.x1 as f64), fmt_f(sb.y1 as f64), fmt_f(sb.x2 as f64), fmt_f(sb.y2 as f64), hex, hex, op, hex, op, hex
                        );
                        let q = &sb.quad;
                        let _ = write!(
                            body,
                            "<path d=\"M{} {}L{} {}L{} {}L{} {}Z\" fill=\"url(#{})\"/>",
                            fmt_f(q[0].x), fmt_f(q[0].y), fmt_f(q[1].x), fmt_f(q[1].y),
                            fmt_f(q[2].x), fmt_f(q[2].y), fmt_f(q[3].x), fmt_f(q[3].y), bid
                        );
                        stats.num_linear_grads += 1;
                    }
                    if let Some(hr) = &tg.highlight_ribbon {
                        write_nested_ribbon(&mut body, hr);
                    }
                    body.push_str("</g>");
                    stats.num_paths += 1;
                }
            }
            continue;
        }

        // V26-A: Emit unified continuous color-field union silhouette at exact z-order slot!
        if let Some(ugi) = reg_to_uni[reg.id] {
            if !uni_emitted[ugi] {
                uni_emitted[ugi] = true;
                let ug = &mat.unified_groups[ugi];
                let ud = serialize_loops_d(&ug.loops, &simplified_chains, coord_scale, &mut stats);
                if !ud.is_empty() {
                    let ufill = match &ug.paint {
                        Paint::Solid(rgb) => rgb_to_compact_hex(*rgb),
                        Paint::LinearGradient { x1, y1, x2, y2, stops } => {
                            format!("url(#{})", grad_pool.intern_linear(*x1, *y1, *x2, *y2, stops))
                        }
                        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
                            format!("url(#{})", grad_pool.intern_radial(*cx, *cy, *fx, *fy, *r, *sy, *angle_deg, stops))
                        }
                    };
                    let _ = write!(body, "<path id=\"UniField_{}\" d=\"{}\" fill-rule=\"evenodd\" fill=\"{}\"/>", ug.id, ud, ufill);
                    stats.num_paths += 1;
                }
            }
            continue;
        }
        let cur_outer_area = face_outer_area[fi];
        let cur_solid_rgb = match reg.paint {
            Paint::Solid(c) => Some(c),
            _ => None,
        };

        let mut kept_loops: Vec<&crate::topology::FaceLoop> = Vec::with_capacity(face.loops.len());
        for fl in &face.loops {
            if fl.signed_area >= 0.0 {
                kept_loops.push(fl);
                continue;
            }
            if fl.nbr_regions.len() == 1 {
                let inner_r = fl.nbr_regions[0];
                if let (Some(anc_col), Some(inner_fi)) =
                    (backed_by_solid[reg.id], region_to_face[inner_r])
                {
                    let inner_face = &graph.faces[inner_fi];
                    let inner_reg = &seg.regions[inner_r];
                    if !skip_face[inner_fi]
                        && inner_face.loops.len() == 1
                        && face_outer_area[inner_fi] < cur_outer_area
                    {
                        if let Paint::Solid(ic) = inner_reg.paint {
                            if ic == anc_col {
                                kept_loops.push(fl);
                                skip_face[inner_fi] = true;
                                continue;
                            }
                        }
                    }
                }
            }
            let all_inner_strictly_after = !fl.nbr_regions.is_empty()
                && fl.nbr_regions.iter().all(|&ir| {
                    region_to_face[ir].map_or(false, |ifi| {
                        !skip_face[ifi] && face_outer_area[ifi] < cur_outer_area
                    })
                });
            let can_omit_hole = all_inner_strictly_after
                && (fl.nbr_regions.len() == 1 || (!reg.is_thin && reg.area >= 64));
            if can_omit_hole {
                if let Some(sc) = cur_solid_rgb {
                    for &ir in &fl.nbr_regions {
                        if backed_by_solid[ir].is_none() {
                            backed_by_solid[ir] = Some(sc);
                        }
                    }
                }
                continue;
            }
            kept_loops.push(fl);
        }

        // First build geometry (only intern gradients if the shape actually emits non-empty geometry!)
        // Suppress stroke bleed on multi-loop hollow cutouts and on stacked faces backed by an
        // intact solid parent with zero unbacked coplanar sibling seams (V16 Q1).
        let is_hollow = kept_loops.len() > 1;
        let is_solid_backed_clean = kept_loops.len() == 1
            && kept_loops[0].signed_area > 0.0
            && backed_by_solid[reg.id].map_or(false, |back_col| {
                kept_loops[0].nbr_regions.len() == 1
                    || kept_loops[0].nbr_regions.iter().all(|&nr| {
                        region_to_face[nr].map_or(true, |nfi| skip_face[nfi])
                            || matches!(seg.regions[nr].paint, Paint::Solid(nc) if nc == back_col)
                    })
            });
        let is_grad_paint = !matches!(reg.paint, Paint::Solid(_));
        let stroke_attr = |fill_attr: &str| -> String {
            if !is_grad_paint
                && !reg.is_thin
                && !is_hollow
                && !is_solid_backed_clean
                && stroke_bleed_px > 0.01
                && reg.area >= 48
            {
                format!(
                    " stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"",
                    fill_attr,
                    fmt_f(stroke_bleed_px as f64)
                )
            } else {
                String::new()
            }
        };

        let intern_fill = |pool: &mut GradPool| -> String {
            match &reg.paint {
                Paint::Solid(rgb) => rgb_to_compact_hex(*rgb),
                Paint::LinearGradient { x1, y1, x2, y2, stops } => {
                    let gid = pool.intern_linear(*x1, *y1, *x2, *y2, stops);
                    format!("url(#{})", gid)
                }
                Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
                    let gid = pool.intern_radial(*cx, *cy, *fx, *fy, *r, *sy, *angle_deg, stops);
                    format!("url(#{})", gid)
                }
            }
        };

        if kept_loops.len() == 1 && kept_loops[0].chains.len() == 1 {
            let cref = kept_loops[0].chains[0];
            let fc = &fitted[cref.chain_id];
            if let Some((cx, cy, r)) = fc.circle_fit {
                let fill_attr = intern_fill(&mut grad_pool);
                let _ = write!(
                    body,
                    "<circle id=\"Reg_{}\" cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{}\"/>",
                    reg.id,
                    fmt_f(cx),
                    fmt_f(cy),
                    fmt_f(r),
                    fill_attr
                );
                stats.num_circles += 1;
                continue;
            }
            if let Some((cx, cy, rx, ry)) = fc.ellipse_fit {
                let fill_attr = intern_fill(&mut grad_pool);
                let _ = write!(
                    body,
                    "<ellipse id=\"Reg_{}\" cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\" fill=\"{}\"/>",
                    reg.id,
                    fmt_f(cx),
                    fmt_f(cy),
                    fmt_f(rx),
                    fmt_f(ry),
                    fill_attr
                );
                stats.num_ellipses += 1;
                continue;
            }
            if let Some((x, y, w, h, rx)) = fc.rect_fit {
                let fill_attr = intern_fill(&mut grad_pool);
                let s_str = stroke_attr(&fill_attr);
                if rx > 0.5 {
                    let _ = write!(
                        body,
                        "<rect id=\"Reg_{}\" x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"{}\" fill=\"{}\"{}/>",
                        reg.id,
                        fmt_f(x),
                        fmt_f(y),
                        fmt_f(w),
                        fmt_f(h),
                        fmt_f(rx),
                        fill_attr,
                        s_str
                    );
                } else {
                    let _ = write!(
                        body,
                        "<rect id=\"Reg_{}\" x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\"{}/>",
                        reg.id,
                        fmt_f(x),
                        fmt_f(y),
                        fmt_f(w),
                        fmt_f(h),
                        fill_attr,
                        s_str
                    );
                }
                stats.num_rects += 1;
                continue;
            }
        }

        let mut pw = PathWriter::new(coord_scale);
        for fl in &kept_loops {
            pw.begin_subpath();
            for &cref in &fl.chains {
                let csegs = &simplified_chains[cref.chain_id];
                if cref.forward {
                    for &s in csegs {
                        pw.push_seg(s, &mut stats);
                    }
                } else {
                    for &s in csegs.iter().rev() {
                        pw.push_seg(s.reversed(), &mut stats);
                    }
                }
            }
            pw.close_subpath();
        }

        if pw.d.is_empty() {
            continue;
        }

        let fill_attr = intern_fill(&mut grad_pool);
        let fill_rule = if kept_loops.len() > 1 {
            " fill-rule=\"evenodd\""
        } else {
            ""
        };
        let s_str = stroke_attr(&fill_attr);
        let _ = write!(
            body,
            "<path id=\"Reg_{}\" d=\"{}\" fill=\"{}\"{}{}/>",
            reg.id, pw.d, fill_attr, fill_rule, s_str
        );
        stats.num_paths += 1;
        // V36B: Emit evidence-supported translucent weak straight interior ridges immediately
        // after their owning region so foreground spheres/bonds stay cleanly on top!
        for (ri, wr) in weak_ridges.iter().enumerate() {
            if wr.owner_region == reg.id {
                let _ = write!(
                    body,
                    "<line id=\"WeakRidge_{}\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"{}\" stroke-opacity=\"{}\" stroke-linecap=\"round\"/>",
                    ri + 1,
                    fmt_f(wr.x1 as f64),
                    fmt_f(wr.y1 as f64),
                    fmt_f(wr.x2 as f64),
                    fmt_f(wr.y2 as f64),
                    rgb_to_compact_hex(wr.color),
                    fmt_f(wr.width as f64),
                    fmt_f(wr.opacity as f64),
                );
            }
        }
    }

    // Centerline thin-stroke primitives on top of healed filled geometry
    for (si, sp) in strokes.iter().enumerate() {
        match sp {
            StrokePrim::Circle {
                cx,
                cy,
                r,
                width,
                color,
            } => {
                let _ = write!(
                    stroke_body,
                    "<circle id=\"Stroke_{}\" cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"/>",
                    si,
                    fmt_f(*cx),
                    fmt_f(*cy),
                    fmt_f(*r),
                    rgb_to_compact_hex(*color),
                    fmt_f(*width),
                );
                stats.num_stroke_circles += 1;
                stats.num_centerline_strokes += 1;
            }
            StrokePrim::Polygon {
                verts,
                width,
                color,
            } => {
                if verts.len() < 3 {
                    continue;
                }
                let mut d = String::new();
                let _ = write!(
                    d,
                    "M{} {}",
                    fmt_f(verts[0].x),
                    fmt_f(verts[0].y)
                );
                for v in &verts[1..] {
                    let _ = write!(
                        d,
                        "L{} {}",
                        fmt_f(v.x),
                        fmt_f(v.y)
                    );
                }
                d.push('Z');
                let _ = write!(
                    stroke_body,
                    "<path id=\"Stroke_{}\" d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"miter\" stroke-miterlimit=\"3\"/>",
                    si,
                    d,
                    rgb_to_compact_hex(*color),
                    fmt_f(*width),
                );
                stats.num_centerline_strokes += 1;
            }
            StrokePrim::Path {
                segs,
                closed,
                width,
                color,
                butt_caps,
            } => {
                let csegs = simplify_chain_segs(segs, 0.05);
                let mut pw = PathWriter::new(coord_scale);
                pw.begin_subpath();
                for &s in &csegs {
                    pw.push_seg(s, &mut stats);
                }
                if *closed {
                    pw.close_subpath();
                }
                if pw.d.is_empty() {
                    continue;
                }
                let cap_str = if *butt_caps { "butt" } else { "round" };
                let _ = write!(
                    stroke_body,
                    "<path id=\"Stroke_{}\" d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"{}\" stroke-linejoin=\"round\"/>",
                    si,
                    pw.d,
                    rgb_to_compact_hex(*color),
                    fmt_f(*width),
                    cap_str,
                );
                stats.num_centerline_strokes += 1;
            }
        }
    }

    stats.num_linear_grads = grad_pool.linear.len();
    stats.num_radial_grads = grad_pool.radial.len();
    *focals_clamped_out = grad_pool.focals_clamped;

    let mut defs = String::new();
    grad_pool.write_defs(&mut defs);
    defs.push_str(&mat_defs);

    let mut svg = String::with_capacity(defs.len() + body.len() + stroke_body.len() + 256);
    let _ = write!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        w1x, h1x, w1x, h1x
    );
    if !defs.is_empty() {
        svg.push_str("<defs>");
        svg.push_str(&defs);
        svg.push_str("</defs>");
    }
    svg.push_str("<g id=\"Layer_Illustration\">");
    svg.push_str(&body);
    svg.push_str("</g>");
    if !stroke_body.is_empty() {
        svg.push_str("<g id=\"Layer_Strokes\">");
        svg.push_str(&stroke_body);
        svg.push_str("</g>");
    }
    svg.push_str("</svg>\n");

    (svg, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_stats() -> SvgStats {
        SvgStats {
            num_paths: 0,
            num_circles: 0,
            num_ellipses: 0,
            num_rects: 0,
            num_centerline_strokes: 0,
            num_stroke_circles: 0,
            num_linear_grads: 0,
            num_radial_grads: 0,
            num_line_segs: 0,
            num_cubic_segs: 0,
        }
    }

    #[test]
    fn test_svg_writer_skips_zero_length_serialized_micro_line_preserving_shared_edges() {
        let p_prev = Pt { x: 1875.0, y: 260.0 };
        let p_a = Pt { x: 1878.2891116479, y: 255.9674506831 };
        let p_b = Pt { x: 1878.2892288618, y: 255.9673741186 };
        let p_next = Pt { x: 1882.0, y: 253.5 };
        let segs_fwd = [
            PrimitiveSeg::Line { p0: p_prev, p1: p_a },
            PrimitiveSeg::Line { p0: p_a, p1: p_b },
            PrimitiveSeg::Line { p0: p_b, p1: p_next },
        ];
        let mut stats = empty_stats();
        let mut pw_fwd = PathWriter::new(100);
        pw_fwd.begin_subpath();
        for &s in &segs_fwd {
            pw_fwd.push_seg(s, &mut stats);
        }
        assert_eq!(stats.num_line_segs, 2, "Zero-length micro-line must be skipped: d={}", pw_fwd.d);
        assert_eq!(pw_fwd.d, "M1875 260l3.29-4.03 3.71-2.47");

        // Verify exact reverse traversal produces exact negated relative deltas!
        let mut pw_rev = PathWriter::new(100);
        pw_rev.begin_subpath();
        stats.num_line_segs = 0;
        for &s in segs_fwd.iter().rev() {
            pw_rev.push_seg(s.reversed(), &mut stats);
        }
        assert_eq!(stats.num_line_segs, 2);
        assert_eq!(pw_rev.d, "M1882 253.5l-3.71 2.47-3.29 4.03");
    }

    #[test]
    fn test_compact_path_hv_and_safe_smooth_cubic_chaining() {
        let mut stats = empty_stats();
        let mut pw = PathWriter::new(100);
        pw.begin_subpath();
        // Horizontal + vertical segments + exact G1 smooth cubic pair
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 20.0 }, p1: Pt { x: 25.5, y: 20.0 } }, &mut stats);
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 25.5, y: 20.0 }, p1: Pt { x: 25.5, y: 19.25 } }, &mut stats);
        pw.push_seg(
            PrimitiveSeg::Cubic {
                p0: Pt { x: 25.5, y: 19.25 },
                c1: Pt { x: 26.0, y: 19.25 },
                c2: Pt { x: 27.0, y: 20.0 },
                p3: Pt { x: 28.0, y: 20.0 },
            },
            &mut stats,
        );
        // Reflected c1 of previous c2(27,20) across p3(28,20) is (29,20) -> MUST emit `s`!
        pw.push_seg(
            PrimitiveSeg::Cubic {
                p0: Pt { x: 28.0, y: 20.0 },
                c1: Pt { x: 29.0, y: 20.0 },
                c2: Pt { x: 30.0, y: 21.0 },
                p3: Pt { x: 31.0, y: 21.0 },
            },
            &mut stats,
        );
        // Non-matching c1 (31,20) instead of (32,21) -> MUST emit `c`!
        pw.push_seg(
            PrimitiveSeg::Cubic {
                p0: Pt { x: 31.0, y: 21.0 },
                c1: Pt { x: 31.5, y: 20.5 },
                c2: Pt { x: 33.0, y: 22.0 },
                p3: Pt { x: 34.0, y: 22.0 },
            },
            &mut stats,
        );
        pw.close_subpath();
        assert_eq!(pw.d, "M10 20h15.5v-.75c.5 0 1.5 .75 2.5 .75s2 1 3 1c.5-.5 2 1 3 1z");
    }

    #[test]
    fn test_multiloop_relative_move_resets_cur_to_subpath_start_on_close() {
        let mut stats = empty_stats();
        let mut pw = PathWriter::new(100);
        pw.begin_subpath();
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 10.0 }, p1: Pt { x: 50.0, y: 10.0 } }, &mut stats);
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 50.0, y: 10.0 }, p1: Pt { x: 50.0, y: 50.0 } }, &mut stats);
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 50.0, y: 50.0 }, p1: Pt { x: 10.0, y: 50.0 } }, &mut stats);
        pw.close_subpath(); // resets cur_q to (10, 10)
        pw.begin_subpath();
        pw.push_seg(PrimitiveSeg::Line { p0: Pt { x: 20.0, y: 20.0 }, p1: Pt { x: 30.0, y: 20.0 } }, &mut stats);
        pw.close_subpath();
        // Second subpath MUST be `m10 10` (relative to (10, 10)), NOT `m10 -30`!
        assert_eq!(pw.d, "M10 10h40v40h-40zm10 10h10z");
    }

    #[test]
    fn test_simplify_chain_segs_flat_cubic_and_collinear_lines() {
        let segs = [
            PrimitiveSeg::Line { p0: Pt { x: 0.0, y: 0.0 }, p1: Pt { x: 10.0, y: 0.02 } },
            PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 0.02 }, p1: Pt { x: 20.0, y: 0.0 } },
            PrimitiveSeg::Cubic {
                p0: Pt { x: 20.0, y: 0.0 },
                c1: Pt { x: 25.0, y: 0.01 },
                c2: Pt { x: 30.0, y: -0.01 },
                p3: Pt { x: 35.0, y: 0.0 },
            },
        ];
        let simp_fwd = simplify_chain_segs(&segs, 0.05);
        assert_eq!(simp_fwd.len(), 1);
        match simp_fwd[0] {
            PrimitiveSeg::Line { p0, p1 } => {
                assert!((p0.x - 0.0).abs() < 1e-9 && (p1.x - 35.0).abs() < 1e-9);
            }
            _ => panic!("Expected single merged line"),
        }
        // Verify reverse traversal simplifies identically!
        let rev: Vec<PrimitiveSeg> = segs.iter().rev().map(|s| s.reversed()).collect();
        let simp_rev = simplify_chain_segs(&rev, 0.05);
        assert_eq!(simp_rev.len(), 1);
        match simp_rev[0] {
            PrimitiveSeg::Line { p0, p1 } => {
                assert!((p0.x - 35.0).abs() < 1e-9 && (p1.x - 0.0).abs() < 1e-9);
            }
            _ => panic!("Expected single reversed merged line"),
        }
    }

    #[test]
    fn test_gradient_dedup_and_stop_simplification() {
        let mut pool = GradPool::default();
        let stops_a = vec![
            GradientStop { offset: 0.0, color: Rgb { r: 0, g: 0, b: 0 } },
            GradientStop { offset: 0.5, color: Rgb { r: 128, g: 128, b: 128 } }, // collinear within 0.5!
            GradientStop { offset: 1.0, color: Rgb { r: 255, g: 255, b: 255 } },
        ];
        let stops_b = vec![
            GradientStop { offset: 0.0, color: Rgb { r: 1, g: 0, b: 0 } }, // dRGB <= 1
            GradientStop { offset: 1.0, color: Rgb { r: 254, g: 255, b: 255 } },
        ];
        let id1 = pool.intern_linear(10.0, 20.0, 100.0, 20.0, &stops_a);
        let id2 = pool.intern_linear(10.1, 20.0, 100.0, 20.1, &stops_b);
        assert_eq!(id1, id2, "Near-identical gradients (dRGB<=1, geom<=0.25px) must deduplicate");
        assert_eq!(pool.linear.len(), 1);
        assert_eq!(pool.linear[0].stops.len(), 2, "Collinear midpoint stop should be pruned");
        assert_eq!(pool.deduped_count, 1);

        let mut defs = String::new();
        pool.write_defs(&mut defs);
        assert!(defs.contains("stop-color=\"#000\""), "Compact 3-digit hex expected: {}", defs);
        assert!(defs.contains("stop-color=\"#fff\""), "Compact 3-digit hex expected: {}", defs);
    }
}
