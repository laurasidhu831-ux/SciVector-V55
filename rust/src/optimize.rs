//! V8 Global Continuous Sub-Pixel Photometric & Geometric Curve-Graph Optimizer.
//!
//! Operates directly on the crack-free planar `BoundaryGraph` + `FittedChain`s:
//!   1. Exact bilinear 1x continuous image sampling + analytical anti-aliased edge model
//!      (smoothstep sigma = 0.65px, third-color contamination gating).
//!   2. Global damped Gauss-Newton photometric optimization of all curve control points
//!      and shared topological junction vertices (2x2 normal-equation solver per junction),
//!      with collinear T-junction through-edge alignment.
//!   3. T-junction-aware rounded-rectangle card regularization (robust trimmed SDF +
//!      continuous photometric refinement + crack-free planar projection).
//!   4. Sharp arrowhead apex recovery (collapses tiny blunt tip stubs at straight borders
//!      to the exact geometric intersection of converging arrowhead wings).
//!   5. Photometric-verified global segment consolidation (merges smooth cubics whenever
//!      continuous rendering error vs orig_rgb stays within tight tolerance).

use std::collections::BTreeMap;

use crate::fit::{eval_paint_at, FittedChain, PrimitiveSeg, Pt};
use crate::io_bin::InputPacket;
use crate::segment::SegmentationResult;
use crate::topology::{BoundaryGraph, GridPt};

const AA_SIGMA: f64 = 0.65;
const PROFILE_OFFSETS: [f64; 5] = [-0.90, -0.45, 0.0, 0.45, 0.90];

#[inline]
pub(crate) fn eval_cubic(p0: Pt, c1: Pt, c2: Pt, p3: Pt, t: f64) -> Pt {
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
fn eval_cubic_deriv(p0: Pt, c1: Pt, c2: Pt, p3: Pt, t: f64) -> Pt {
    let mt = 1.0 - t;
    let d0 = c1.sub(p0).scale(3.0 * mt * mt);
    let d1 = c2.sub(c1).scale(6.0 * mt * t);
    let d2 = p3.sub(c2).scale(3.0 * t * t);
    d0.add(d1).add(d2)
}

#[inline]
fn aa_alpha_and_deriv(s: f64) -> (f64, f64) {
    let u = s / (2.0 * AA_SIGMA) + 0.5;
    if u <= 0.0 {
        (0.0, 0.0)
    } else if u >= 1.0 {
        (1.0, 0.0)
    } else {
        let a = u * u * (3.0 - 2.0 * u);
        let da = 6.0 * u * (1.0 - u) / (2.0 * AA_SIGMA);
        (a, da)
    }
}

/// Continuous bilinear RGB sampler on `orig_rgb` (stored at `scale` x resolution, pixel centers at +0.5).
pub struct BilinearImage<'a> {
    pub rgb: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub scale: f64,
}

impl<'a> BilinearImage<'a> {
    #[inline]
    pub fn sample(&self, x1x: f64, y1x: f64) -> [f64; 3] {
        let fx = (x1x * self.scale - 0.5).clamp(0.0, (self.w - 1) as f64);
        let fy = (y1x * self.scale - 0.5).clamp(0.0, (self.h - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let i00 = (y0 * self.w + x0) * 3;
        let i10 = (y0 * self.w + x1) * 3;
        let i01 = (y1 * self.w + x0) * 3;
        let i11 = (y1 * self.w + x1) * 3;
        let mut out = [0.0f64; 3];
        for c in 0..3 {
            out[c] = w00 * self.rgb[i00 + c] as f64
                + w10 * self.rgb[i10 + c] as f64
                + w01 * self.rgb[i01 + c] as f64
                + w11 * self.rgb[i11 + c] as f64;
        }
        out
    }
}

/// Compute scale-invariant continuous Gauss-Newton normal shift `delta_d` (in 1x px)
/// and confidence weight for a boundary point `q` with unit normal `n_right` pointing from
/// `c_left` (-n) toward `c_right` (+n). Returns `Some((delta_d, weight, rms_err))`.
#[inline]
fn photometric_normal_step(
    img: &BilinearImage<'_>,
    q: Pt,
    n_right: Pt,
    c_left: [f64; 3],
    c_right: [f64; 3],
) -> Option<(f64, f64, f64)> {
    let dc = [
        c_right[0] - c_left[0],
        c_right[1] - c_left[1],
        c_right[2] - c_left[2],
    ];
    let dc2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];
    if dc2 < 14.0 * 14.0 {
        return None;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut err2 = 0.0f64;
    let mut valid_w = 0.0f64;
    for &s in &PROFILE_OFFSETS {
        let p = q.add(n_right.scale(s));
        let obs = img.sample(p.x, p.y);
        // Gate out third-color contamination (e.g. a nearby thin stroke or black arrow)
        // by checking perpendicular RGB distance from the [c_left, c_right] color segment.
        let v = [obs[0] - c_left[0], obs[1] - c_left[1], obs[2] - c_left[2]];
        let t_proj = ((v[0] * dc[0] + v[1] * dc[1] + v[2] * dc[2]) / dc2).clamp(-0.15, 1.15);
        let proj = [
            c_left[0] + t_proj * dc[0],
            c_left[1] + t_proj * dc[1],
            c_left[2] + t_proj * dc[2],
        ];
        let perp2 = (obs[0] - proj[0]).powi(2)
            + (obs[1] - proj[1]).powi(2)
            + (obs[2] - proj[2]).powi(2);
        if perp2 > 30.0 * 30.0 {
            continue;
        }
        let w_tap = if perp2 > 16.0 * 16.0 { 0.35 } else { 1.0 };
        let (a, da) = aa_alpha_and_deriv(s);
        let pred = [
            c_left[0] + a * dc[0],
            c_left[1] + a * dc[1],
            c_left[2] + a * dc[2],
        ];
        let res = [pred[0] - obs[0], pred[1] - obs[1], pred[2] - obs[2]];
        err2 += w_tap * (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
        valid_w += w_tap;
        if da > 1e-6 {
            let dot = res[0] * dc[0] + res[1] * dc[1] + res[2] * dc[2];
            num += w_tap * da * dot;
            den += w_tap * da * da * dc2;
        }
    }
    if den < 1e-3 || valid_w < 1.5 {
        return None;
    }
    // Positive delta_d shifts boundary along +n_right; negative shifts along -n_right.
    let delta_d = (num / den).clamp(-0.85, 0.85);
    let rms = (err2 / (3.0 * valid_w)).sqrt();
    let conf = (dc2.sqrt() / 80.0).clamp(0.25, 1.5);
    Some((delta_d, conf, rms))
}

/// Evaluate continuous photometric RMS error along a sequence of segments separating `left_reg` and `right_reg`.
fn eval_segs_photometric_rms(
    segs: &[PrimitiveSeg],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
    left_reg: Option<usize>,
    right_reg: Option<usize>,
) -> Option<f64> {
    let (Some(lr), Some(rr)) = (left_reg, right_reg) else {
        return None;
    };
    let mut sum_err2 = 0.0f64;
    let mut cnt = 0usize;
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let len = p0.dist(p1);
                if len < 0.25 {
                    continue;
                }
                let t_dir = p1.sub(p0).scale(1.0 / len);
                let n_right = Pt { x: -t_dir.y, y: t_dir.x };
                let k = ((len / 1.5).ceil() as usize).clamp(2, 12);
                for j in 0..k {
                    let t = (j as f64 + 0.5) / (k as f64);
                    let q = p0.add(p1.sub(p0).scale(t));
                    let cl = eval_paint_at(&seg_res.regions[lr].paint, q.x - n_right.x, q.y - n_right.y);
                    let cr = eval_paint_at(&seg_res.regions[rr].paint, q.x + n_right.x, q.y + n_right.y);
                    if let Some((_, _, rms)) = photometric_normal_step(img, q, n_right, cl, cr) {
                        sum_err2 += rms * rms;
                        cnt += 1;
                    }
                }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let chord = p0.dist(p3);
                if chord < 0.25 {
                    continue;
                }
                let k = ((chord / 1.5).ceil() as usize).clamp(4, 14);
                for j in 0..k {
                    let t = (j as f64 + 0.5) / (k as f64);
                    let q = eval_cubic(p0, c1, c2, p3, t);
                    let d = eval_cubic_deriv(p0, c1, c2, p3, t);
                    let dn = d.norm();
                    if dn < 1e-6 {
                        continue;
                    }
                    let n_right = Pt { x: -d.y / dn, y: d.x / dn };
                    let cl = eval_paint_at(&seg_res.regions[lr].paint, q.x - n_right.x, q.y - n_right.y);
                    let cr = eval_paint_at(&seg_res.regions[rr].paint, q.x + n_right.x, q.y + n_right.y);
                    if let Some((_, _, rms)) = photometric_normal_step(img, q, n_right, cl, cr) {
                        sum_err2 += rms * rms;
                        cnt += 1;
                    }
                }
            }
        }
    }
    if cnt == 0 {
        None
    } else {
        Some((sum_err2 / cnt as f64).sqrt())
    }
}

#[inline]
pub(crate) fn seg_start(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p0, .. } => p0,
        PrimitiveSeg::Cubic { p0, .. } => p0,
    }
}

#[inline]
pub(crate) fn seg_end(s: PrimitiveSeg) -> Pt {
    match s {
        PrimitiveSeg::Line { p1, .. } => p1,
        PrimitiveSeg::Cubic { p3, .. } => p3,
    }
}

#[inline]
pub(crate) fn set_seg_start(s: &mut PrimitiveSeg, new_p: Pt) {
    match s {
        PrimitiveSeg::Line { p0, .. } => *p0 = new_p,
        PrimitiveSeg::Cubic { p0, c1, .. } => {
            let delta = new_p.sub(*p0);
            *p0 = new_p;
            // Shift adjacent handle partially so local tangent stays smooth when endpoint moves
            *c1 = c1.add(delta.scale(0.65));
        }
    }
}

#[inline]
pub(crate) fn set_seg_end(s: &mut PrimitiveSeg, new_p: Pt) {
    match s {
        PrimitiveSeg::Line { p1, .. } => *p1 = new_p,
        PrimitiveSeg::Cubic { c2, p3, .. } => {
            let delta = new_p.sub(*p3);
            *p3 = new_p;
            *c2 = c2.add(delta.scale(0.65));
        }
    }
}

pub(crate) struct JunctionGraph {
    pub(crate) pos: Vec<Pt>,
    pub(crate) orig: Vec<Pt>,
    pub(crate) pinned: Vec<bool>,
    pub(crate) incident: Vec<Vec<(usize, bool)>>, // (chain_id, is_start)
    pub(crate) chain_endpoints: Vec<Option<(usize, usize)>>,
}

impl JunctionGraph {
    pub(crate) fn build(graph: &BoundaryGraph, fitted: &[FittedChain], w2: i32, h2: i32, scale: f64) -> Self {
        let mut gp_to_jid: BTreeMap<GridPt, usize> = BTreeMap::new();
        let mut pos = Vec::new();
        let mut orig = Vec::new();
        let mut pinned = Vec::new();
        let mut incident: Vec<Vec<(usize, bool)>> = Vec::new();
        let mut chain_endpoints = vec![None; graph.chains.len()];

        let mut get_jid = |gp: GridPt| -> usize {
            if let Some(&id) = gp_to_jid.get(&gp) {
                return id;
            }
            let id = pos.len();
            let pt = Pt {
                x: gp.x as f64 / scale,
                y: gp.y as f64 / scale,
            };
            pos.push(pt);
            orig.push(pt);
            pinned.push(gp.x <= 0 || gp.y <= 0 || gp.x >= w2 || gp.y >= h2);
            gp_to_jid.insert(gp, id);
            id
        };

        for (cid, ch) in graph.chains.iter().enumerate() {
            if ch.closed || ch.pts.len() < 2 || fitted[cid].segs.is_empty() {
                continue;
            }
            let j0 = get_jid(ch.pts[0]);
            let j1 = get_jid(*ch.pts.last().unwrap());
            chain_endpoints[cid] = Some((j0, j1));
        }
        incident.resize_with(pos.len(), Vec::new);
        for (cid, ep) in chain_endpoints.iter().enumerate() {
            if let Some((j0, j1)) = *ep {
                incident[j0].push((cid, true));
                incident[j1].push((cid, false));
            }
        }

        // Pin any junction incident to an analytical circle/ellipse/rect primitive
        for (cid, fc) in fitted.iter().enumerate() {
            if fc.circle_fit.is_some() || fc.ellipse_fit.is_some() || fc.rect_fit.is_some() {
                if let Some((j0, j1)) = chain_endpoints[cid] {
                    pinned[j0] = true;
                    pinned[j1] = true;
                }
            }
        }

        Self {
            pos,
            orig,
            pinned,
            incident,
            chain_endpoints,
        }
    }

    /// Apply current `pos[jid]` bit-identically to every incident chain endpoint (zero cracks!).
    pub(crate) fn sync_to_chains(&self, fitted: &mut [FittedChain]) {
        for (jid, inc) in self.incident.iter().enumerate() {
            let p = self.pos[jid];
            for &(cid, is_start) in inc {
                let segs = &mut fitted[cid].segs;
                if segs.is_empty() {
                    continue;
                }
                if is_start {
                    set_seg_start(&mut segs[0], p);
                } else {
                    let last = segs.len() - 1;
                    set_seg_end(&mut segs[last], p);
                }
            }
        }
    }
}

/// Evaluate exact signed distance and closest point on rounded rectangle `(x0, y0, x1, y1, r)`.
#[inline]
pub(crate) fn rrect_sdf(px: f64, py: f64, x0: f64, y0: f64, x1: f64, y1: f64, r: f64) -> f64 {
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = 0.5 * (x1 - x0);
    let hy = 0.5 * (y1 - y0);
    let rc = r.clamp(0.0, hx.min(hy));
    let qx = (px - cx).abs() - (hx - rc).max(0.0);
    let qy = (py - cy).abs() - (hy - rc).max(0.0);
    let out_d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let in_d = qx.max(qy).min(0.0);
    out_d + in_d - rc
}

/// Parameterize a point on/near a CW rounded rectangle `(x0, y0, x1, y1, r)` into arc length `s in [0, perim)`
/// and exact projected point on the perimeter.
/// Perimeter order (CW in screen Y-down):
///   0: Top edge    (x0+r, y0) -> (x1-r, y0)
///   1: TR arc      center (x1-r, y0+r), angle -pi/2 -> 0
///   2: Right edge  (x1, y0+r) -> (x1, y1-r)
///   3: BR arc      center (x1-r, y1-r), angle 0 -> pi/2
///   4: Bottom edge (x1-r, y1) -> (x0+r, y1)
///   5: BL arc      center (x0+r, y1-r), angle pi/2 -> pi
///   6: Left edge   (x0, y1-r) -> (x0, y0+r)
///   7: TL arc      center (x0+r, y0+r), angle pi -> 3pi/2
pub(crate) struct RRectGeom {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub r: f64,
    seg_s: [f64; 9], // cumulative arc-length boundaries for the 8 pieces
}

impl RRectGeom {
    pub(crate) fn new(x0: f64, y0: f64, x1: f64, y1: f64, r: f64) -> Self {
        let w = (x1 - x0).max(1e-4);
        let h = (y1 - y0).max(1e-4);
        let rc = r.clamp(0.0, 0.5 * w.min(h));
        let sw = (w - 2.0 * rc).max(0.0);
        let sh = (h - 2.0 * rc).max(0.0);
        let arc = std::f64::consts::FRAC_PI_2 * rc;
        let lens = [sw, arc, sh, arc, sw, arc, sh, arc];
        let mut seg_s = [0.0f64; 9];
        for i in 0..8 {
            seg_s[i + 1] = seg_s[i] + lens[i];
        }
        Self { x0, y0, x1, y1, r: rc, seg_s }
    }

    #[inline]
    pub(crate) fn perim(&self) -> f64 {
        self.seg_s[8]
    }

    fn eval(&self, s_raw: f64) -> Pt {
        let p = self.perim();
        let mut s = s_raw % p;
        if s < 0.0 {
            s += p;
        }
        let r = self.r;
        if s <= self.seg_s[1] {
            Pt { x: self.x0 + r + (s - self.seg_s[0]), y: self.y0 }
        } else if s <= self.seg_s[2] && r > 1e-6 {
            let a = -std::f64::consts::FRAC_PI_2 + (s - self.seg_s[1]) / r;
            Pt { x: self.x1 - r + r * a.cos(), y: self.y0 + r + r * a.sin() }
        } else if s <= self.seg_s[3] {
            Pt { x: self.x1, y: self.y0 + r + (s - self.seg_s[2]) }
        } else if s <= self.seg_s[4] && r > 1e-6 {
            let a = (s - self.seg_s[3]) / r;
            Pt { x: self.x1 - r + r * a.cos(), y: self.y1 - r + r * a.sin() }
        } else if s <= self.seg_s[5] {
            Pt { x: self.x1 - r - (s - self.seg_s[4]), y: self.y1 }
        } else if s <= self.seg_s[6] && r > 1e-6 {
            let a = std::f64::consts::FRAC_PI_2 + (s - self.seg_s[5]) / r;
            Pt { x: self.x0 + r + r * a.cos(), y: self.y1 - r + r * a.sin() }
        } else if s <= self.seg_s[7] {
            Pt { x: self.x0, y: self.y1 - r - (s - self.seg_s[6]) }
        } else if r > 1e-6 {
            let a = std::f64::consts::PI + (s - self.seg_s[7]) / r;
            Pt { x: self.x0 + r + r * a.cos(), y: self.y0 + r + r * a.sin() }
        } else {
            Pt { x: self.x0, y: self.y0 }
        }
    }

    /// Exact closest point & CW arc-length parameter `s in [0, perim)` on this rounded rectangle.
    pub(crate) fn project(&self, p: Pt) -> (f64, Pt) {
        let r = self.r;
        let ix0 = self.x0 + r;
        let ix1 = self.x1 - r;
        let iy0 = self.y0 + r;
        let iy1 = self.y1 - r;

        let mut best_d2 = f64::INFINITY;
        let mut best_s = 0.0;
        let mut best_pt = Pt { x: ix0, y: self.y0 };
        let mut try_cand = |s: f64, q: Pt| {
            let d2 = (p.x - q.x).powi(2) + (p.y - q.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
                best_pt = q;
            }
        };

        // 4 straight edges
        let tx = p.x.clamp(ix0, ix1);
        try_cand(self.seg_s[0] + (tx - ix0), Pt { x: tx, y: self.y0 });
        try_cand(self.seg_s[4] + (ix1 - tx), Pt { x: tx, y: self.y1 });
        let ty = p.y.clamp(iy0, iy1);
        try_cand(self.seg_s[2] + (ty - iy0), Pt { x: self.x1, y: ty });
        try_cand(self.seg_s[6] + (iy1 - ty), Pt { x: self.x0, y: ty });

        // 4 corner circular arcs
        if r > 1e-6 {
            let arcs = [
                (1usize, ix1, iy0, -std::f64::consts::FRAC_PI_2, 0.0),
                (3usize, ix1, iy1, 0.0, std::f64::consts::FRAC_PI_2),
                (5usize, ix0, iy1, std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
                (7usize, ix0, iy0, std::f64::consts::PI, 1.5 * std::f64::consts::PI),
            ];
            for (idx, cx, cy, a0, a1) in arcs {
                let mut ang = (p.y - cy).atan2(p.x - cx);
                if idx == 7 && ang < 0.0 {
                    ang += 2.0 * std::f64::consts::PI;
                }
                let ac = ang.clamp(a0, a1);
                let q = Pt { x: cx + r * ac.cos(), y: cy + r * ac.sin() };
                try_cand(self.seg_s[idx] + (ac - a0) * r, q);
            }
        }
        (best_s, best_pt)
    }

    /// Emit exact CW segments (Lines + exact circular-arc Cubics) from `s_start` to `s_end`
    /// traveling forward CW (wrapping around `perim` if `s_end <= s_start`).
    pub(crate) fn emit_cw_slice(&self, s_start: f64, s_end: f64) -> Vec<PrimitiveSeg> {
        let perim = self.perim();
        let mut span = (s_end - s_start) % perim;
        if span <= 1e-6 {
            span += perim;
        }
        let mut out = Vec::new();
        let mut cur = s_start % perim;
        if cur < 0.0 {
            cur += perim;
        }
        let mut rem = span;
        let r = self.r;

        while rem > 1e-5 {
            // Find which of the 8 pieces `cur` is in
            let mut piece = 7usize;
            for i in 0..8 {
                if cur < self.seg_s[i + 1] - 1e-9 {
                    piece = i;
                    break;
                }
            }
            let piece_end = self.seg_s[piece + 1];
            let step = (piece_end - cur).min(rem);
            if step <= 1e-6 {
                cur = piece_end % perim;
                continue;
            }
            let s0 = cur;
            let s1 = cur + step;
            let p0 = self.eval(s0);
            let p1 = self.eval(s1);
            if piece % 2 == 0 || r <= 1e-6 {
                // Straight edge
                if p0.dist(p1) > 1e-5 {
                    out.push(PrimitiveSeg::Line { p0, p1 });
                }
            } else {
                // Exact circular arc cubic Bezier for sweep angle dtheta = step / r <= pi/2
                let dtheta = step / r;
                if dtheta > 1e-4 {
                    let k = (4.0 / 3.0) * (dtheta / 4.0).tan() * r;
                    let (cx, cy, a_base) = match piece {
                        1 => (self.x1 - r, self.y0 + r, -std::f64::consts::FRAC_PI_2),
                        3 => (self.x1 - r, self.y1 - r, 0.0),
                        5 => (self.x0 + r, self.y1 - r, std::f64::consts::FRAC_PI_2),
                        _ => (self.x0 + r, self.y0 + r, std::f64::consts::PI),
                    };
                    let a0 = a_base + (s0 - self.seg_s[piece]) / r;
                    let a1 = a0 + dtheta;
                    let t0 = Pt { x: -a0.sin(), y: a0.cos() };
                    let t1 = Pt { x: -a1.sin(), y: a1.cos() };
                    let q0 = Pt { x: cx + r * a0.cos(), y: cy + r * a0.sin() };
                    let q3 = Pt { x: cx + r * a1.cos(), y: cy + r * a1.sin() };
                    out.push(PrimitiveSeg::Cubic {
                        p0: q0,
                        c1: q0.add(t0.scale(k)),
                        c2: q3.sub(t1.scale(k)),
                        p3: q3,
                    });
                }
            }
            cur = (cur + step) % perim;
            rem -= step;
        }
        out
    }
}

/// Check if `q` is within `max_d` of any point in `pts` (prevents photometric sampling across
/// occluded gaps / notches such as overlapping badges or open U-frame sides).
#[inline]
fn near_any_pt(q: Pt, pts: &[Pt], max_d2: f64) -> bool {
    pts.iter().any(|p| {
        let dx = p.x - q.x;
        let dy = p.y - q.y;
        dx * dx + dy * dy <= max_d2
    })
}

/// Sample a chain's midpoint (at half cumulative chord length) and total chord length.
fn chain_midpoint_and_len(segs: &[PrimitiveSeg]) -> (Pt, f64) {
    let mut lens: Vec<f64> = Vec::with_capacity(segs.len());
    let mut tot = 0.0f64;
    for &s in segs {
        let l = match s {
            PrimitiveSeg::Line { p0, p1 } => p0.dist(p1),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let mut acc = 0.0;
                let mut prev = p0;
                for k in 1..=8 {
                    let cur = eval_cubic(p0, c1, c2, p3, k as f64 / 8.0);
                    acc += prev.dist(cur);
                    prev = cur;
                }
                acc
            }
        };
        lens.push(l);
        tot += l;
    }
    let half = 0.5 * tot;
    let mut run = 0.0;
    for (i, &s) in segs.iter().enumerate() {
        let l = lens[i];
        if run + l >= half && l > 1e-6 {
            let t = ((half - run) / l).clamp(0.0, 1.0);
            let pm = match s {
                PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
            };
            return (pm, tot);
        }
        run += l;
    }
    let fallback = segs.first().map(|&s| seg_start(s)).unwrap_or(Pt { x: 0.0, y: 0.0 });
    (fallback, tot)
}

/// Orientation-proof exact `RRectGeom` slice emitter for any chain (closed or open, CW or CCW).
fn emit_rrect_chain_slice(
    rr: &RRectGeom,
    orig_segs: &[PrimitiveSeg],
    closed: bool,
    p_start: Pt,
    p_end: Pt,
) -> Option<Vec<PrimitiveSeg>> {
    if orig_segs.is_empty() {
        return None;
    }
    let perim = rr.perim();
    if closed {
        // Compute signed area of original closed chain in Y-down screen coords (+ = CW, - = CCW)
        let mut pts: Vec<Pt> = Vec::new();
        for &s in orig_segs {
            match s {
                PrimitiveSeg::Line { p0, .. } => pts.push(p0),
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                    for k in 0..4 {
                        pts.push(eval_cubic(p0, c1, c2, p3, k as f64 / 4.0));
                    }
                }
            }
        }
        let mut a2 = 0.0f64;
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            a2 += a.x * b.y - b.x * a.y;
        }
        let mut new_segs = rr.emit_cw_slice(0.0, perim);
        if a2 < 0.0 {
            new_segs = new_segs.into_iter().rev().map(|s| s.reversed()).collect();
        }
        return if new_segs.is_empty() { None } else { Some(new_segs) };
    }

    let (p_mid, orig_arc) = chain_midpoint_and_len(orig_segs);
    if orig_arc < 1.0 {
        return None;
    }
    let (s0, _) = rr.project(p_start);
    let (s1, _) = rr.project(p_end);
    let (sm, _) = rr.project(p_mid);
    let cw_span = (s1 - s0).rem_euclid(perim);
    let ccw_span = (s0 - s1).rem_euclid(perim);
    let cw_mid = (sm - s0).rem_euclid(perim);
    let go_cw = if cw_span < 1e-4 {
        false
    } else if ccw_span < 1e-4 {
        true
    } else {
        cw_mid <= cw_span
    };
    let chosen_span = if go_cw { cw_span } else { ccw_span };
    if (chosen_span - orig_arc).abs() > (orig_arc * 0.30).max(5.0) {
        return None;
    }
    let mut new_segs = if go_cw {
        rr.emit_cw_slice(s0, s1)
    } else {
        rr.emit_cw_slice(s1, s0).into_iter().rev().map(|s| s.reversed()).collect()
    };
    if new_segs.is_empty() {
        return None;
    }
    // If an open-tip endcap junction sits slightly off the exact arc (e.g. a C-frame where
    // inner & outer backgrounds meet directly at the open tip), connect it with a tiny straight
    // endcap segment rather than distorting the circular arc!
    let first_pt = seg_start(new_segs[0]);
    if p_start.dist(first_pt) > 0.35 {
        new_segs.insert(0, PrimitiveSeg::Line { p0: p_start, p1: first_pt });
    } else {
        set_seg_start(&mut new_segs[0], p_start);
    }
    let last_idx = new_segs.len() - 1;
    let last_pt = seg_end(new_segs[last_idx]);
    if p_end.dist(last_pt) > 0.35 {
        new_segs.push(PrimitiveSeg::Line { p0: last_pt, p1: p_end });
    } else {
        set_seg_end(&mut new_segs[last_idx], p_end);
    }
    Some(new_segs)
}

/// Sample dense points along a slice of `PrimitiveSeg`s.
fn sample_segs_dense(segs: &[PrimitiveSeg], out: &mut Vec<Pt>) {
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let k = ((p0.dist(p1) / 1.0).ceil() as usize).clamp(1, 48);
                for j in 0..k {
                    out.push(p0.add(p1.sub(p0).scale(j as f64 / k as f64)));
                }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let k = ((p0.dist(p3) / 0.8).ceil() as usize).clamp(3, 32);
                for j in 0..k {
                    out.push(eval_cubic(p0, c1, c2, p3, j as f64 / k as f64));
                }
            }
        }
    }
}

/// Photometrically refine corner radius `best_r` on `(x0, y0, x1, y1)` using only covered corner arcs.
fn refine_rrect_radius_photometric(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    r_init: f64,
    dom_pts: &[Pt],
    img: &BilinearImage<'_>,
    bg_paint: &crate::segment::Paint,
    fg_paint: &crate::segment::Paint,
) -> f64 {
    let bw = x1 - x0;
    let bh = y1 - y0;
    let max_r = 0.5 * bw.min(bh);
    let mut r = r_init.clamp(0.0, max_r);
    if r < 1.5 {
        return r;
    }
    let eval_corner_rms = |rc: f64| -> Option<(f64, usize)> {
        if rc < 1.5 {
            return None;
        }
        let corners = [
            (x1 - rc, y0 + rc, -std::f64::consts::FRAC_PI_2),
            (x1 - rc, y1 - rc, 0.0),
            (x0 + rc, y1 - rc, std::f64::consts::FRAC_PI_2),
            (x0 + rc, y0 + rc, std::f64::consts::PI),
        ];
        let mut sse = 0.0;
        let mut cnt = 0usize;
        for (cx, cy, a0) in corners {
            for k in 1..=5 {
                let phi = (k as f64 / 6.0) * std::f64::consts::FRAC_PI_2;
                let ang = a0 + phi;
                let ca = ang.cos();
                let sa = ang.sin();
                let q = Pt { x: cx + rc * ca, y: cy + rc * sa };
                if !near_any_pt(q, dom_pts, 2.5 * 2.5) {
                    continue;
                }
                let n_in = Pt { x: -ca, y: -sa };
                let cl = eval_paint_at(bg_paint, q.x - n_in.x, q.y - n_in.y);
                let cr = eval_paint_at(fg_paint, q.x + n_in.x, q.y + n_in.y);
                if let Some((_, _, rms)) = photometric_normal_step(img, q, n_in, cl, cr) {
                    sse += rms * rms;
                    cnt += 1;
                }
            }
        }
        if cnt >= 4 { Some(((sse / cnt as f64).sqrt(), cnt)) } else { None }
    };

    for _iter in 0..4 {
        let corners = [
            (x1 - r, y0 + r, -std::f64::consts::FRAC_PI_2),
            (x1 - r, y1 - r, 0.0),
            (x0 + r, y1 - r, std::f64::consts::FRAC_PI_2),
            (x0 + r, y0 + r, std::f64::consts::PI),
        ];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (cx, cy, a0) in corners {
            for k in 1..=5 {
                let phi = (k as f64 / 6.0) * std::f64::consts::FRAC_PI_2;
                let ang = a0 + phi;
                let ca = ang.cos();
                let sa = ang.sin();
                let q = Pt { x: cx + r * ca, y: cy + r * sa };
                if !near_any_pt(q, dom_pts, 2.5 * 2.5) {
                    continue;
                }
                let n_in = Pt { x: -ca, y: -sa };
                let cl = eval_paint_at(bg_paint, q.x - n_in.x, q.y - n_in.y);
                let cr = eval_paint_at(fg_paint, q.x + n_in.x, q.y + n_in.y);
                if let Some((dd, wt, _)) = photometric_normal_step(img, q, n_in, cl, cr) {
                    let jac = phi.cos() + phi.sin() - 1.0;
                    if jac > 0.05 {
                        num += wt * jac * dd;
                        den += wt * jac * jac;
                    }
                }
            }
        }
        if den > 0.2 {
            let dr = (num / den).clamp(-0.85, 0.85);
            r = (r + dr).clamp(0.0, max_r);
        }
    }
    // Snap near-capsule pills cleanly to exact semicircular endcaps (`r = max_r`) if photometric fit holds
    if max_r >= 6.0 && (max_r - r) <= 1.25 {
        if let (Some((rms_r, _)), Some((rms_max, _))) = (eval_corner_rms(r), eval_corner_rms(max_r)) {
            if rms_max <= rms_r + 1.2 {
                r = max_r;
            }
        }
    }
    r
}

/// Detect & photometrically refine T-junction-aware rounded-rectangle cards (even when arrows
/// touch their edges!) and concentric rounded-rectangle border frames (closed 2-loop, C-shaped,
/// and 3-sided U-frames), projecting all chains crack-free onto exact Lines + circular arcs.
fn regularize_rounded_rect_cards(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
) -> Vec<bool> {
    let mut chain_locked_by_card = vec![false; graph.chains.len()];
    // (border_rid, inner_rid, x0, y0, x1, y1, r_in)
    let mut concentric_cands: Vec<(usize, usize, f64, f64, f64, f64, f64)> = Vec::new();

    for face in &graph.faces {
        let rid = face.region_id;
        let reg = &seg_res.regions[rid];
        if reg.is_thin || reg.touches_border {
            continue;
        }
        // Only target clean flat/gradient filled cards >= 18x18 px (area_2x >= 1200)
        if reg.area < 1200 {
            continue;
        }
        // Find primary outer loop (largest positive signed area)
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if outer.chains.is_empty() {
            continue;
        }
        // If already an exact analytical circle/ellipse/rect primitive, skip re-fitting,
        // EXCEPT still register already-fitted rounded-rect fills as concentric border anchors!
        if outer.chains.len() == 1 {
            let cr = outer.chains[0];
            let fc = &fitted[cr.chain_id];
            if let Some((rx0, ry0, rw, rh, r_rx)) = fc.rect_fit {
                let other = if cr.forward {
                    chain_sides[cr.chain_id].0
                } else {
                    chain_sides[cr.chain_id].1
                };
                if let Some(dom_bg) = other {
                    if !seg_res.regions[dom_bg].touches_border {
                        concentric_cands.push((dom_bg, rid, rx0, ry0, rx0 + rw, ry0 + rh, r_rx));
                    }
                }
                chain_locked_by_card[cr.chain_id] = true;
                continue;
            }
            if fc.circle_fit.is_some() || fc.ellipse_fit.is_some() {
                continue;
            }
        }
        // Skip if any chain on this loop was already locked by another card
        if outer.chains.iter().any(|cr| chain_locked_by_card[cr.chain_id]) {
            continue;
        }

        // Sample densely along the outer loop (in CW order, region on RIGHT)
        let mut pts: Vec<(Pt, usize, bool)> = Vec::new(); // (pt, chain_id, is_dom_bg)
        // Determine dominant exterior neighbor by total arc length
        let mut nbr_len: BTreeMap<usize, f64> = BTreeMap::new();
        let mut total_perim = 0.0f64;
        for cr in &outer.chains {
            let cid = cr.chain_id;
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            let mut clen = 0.0;
            for &s in &fitted[cid].segs {
                clen += seg_start(s).dist(seg_end(s));
            }
            total_perim += clen;
            if let Some(o) = other {
                *nbr_len.entry(o).or_insert(0.0) += clen;
            }
        }
        if total_perim < 60.0 {
            continue;
        }
        let Some((&dom_bg, &dom_bg_len)) = nbr_len
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
        else {
            continue;
        };
        // Card must primarily sit inside one dominant exterior background (>= 72% of perimeter)
        if dom_bg_len < 0.72 * total_perim {
            continue;
        }

        for cr in &outer.chains {
            let cid = cr.chain_id;
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            let is_dom = other == Some(dom_bg);
            let segs = &fitted[cid].segs;
            let iter_segs: Vec<PrimitiveSeg> = if cr.forward {
                segs.clone()
            } else {
                segs.iter().rev().map(|s| s.reversed()).collect()
            };
            for s in iter_segs {
                match s {
                    PrimitiveSeg::Line { p0, p1 } => {
                        let k = ((p0.dist(p1) / 1.0).ceil() as usize).clamp(1, 48);
                        for j in 0..k {
                            let t = j as f64 / k as f64;
                            pts.push((p0.add(p1.sub(p0).scale(t)), cid, is_dom));
                        }
                    }
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                        let k = ((p0.dist(p3) / 0.8).ceil() as usize).clamp(3, 32);
                        for j in 0..k {
                            let t = j as f64 / k as f64;
                            pts.push((eval_cubic(p0, c1, c2, p3, t), cid, is_dom));
                        }
                    }
                }
            }
        }
        if pts.len() < 32 {
            continue;
        }

        // Robust bbox estimation from dominant-background boundary points (5th..95th side medians)
        let mut xs: Vec<f64> = pts.iter().filter(|p| p.2).map(|p| p.0.x).collect();
        let mut ys: Vec<f64> = pts.iter().filter(|p| p.2).map(|p| p.0.y).collect();
        if xs.len() < 24 {
            continue;
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut x0 = xs[0];
        let mut x1 = *xs.last().unwrap();
        let mut y0 = ys[0];
        let mut y1 = *ys.last().unwrap();
        let bw = x1 - x0;
        let bh = y1 - y0;
        if bw < 18.0 || bh < 18.0 {
            continue;
        }
        // Refine x0, x1, y0, y1 using median of points within 1.5px of each side band
        let refine_side = |vals: &[f64], fallback: f64| -> f64 {
            if vals.len() < 4 {
                return fallback;
            }
            let mut v = vals.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[v.len() / 2]
        };
        let top_ys: Vec<f64> = pts.iter().filter(|p| p.2 && (p.0.y - y0).abs() <= 1.5).map(|p| p.0.y).collect();
        let bot_ys: Vec<f64> = pts.iter().filter(|p| p.2 && (p.0.y - y1).abs() <= 1.5).map(|p| p.0.y).collect();
        let lft_xs: Vec<f64> = pts.iter().filter(|p| p.2 && (p.0.x - x0).abs() <= 1.5).map(|p| p.0.x).collect();
        let rgt_xs: Vec<f64> = pts.iter().filter(|p| p.2 && (p.0.x - x1).abs() <= 1.5).map(|p| p.0.x).collect();
        y0 = refine_side(&top_ys, y0);
        y1 = refine_side(&bot_ys, y1);
        x0 = refine_side(&lft_xs, x0);
        x1 = refine_side(&rgt_xs, x1);
        let bw = x1 - x0;
        let bh = y1 - y0;
        if bw < 16.0 || bh < 16.0 {
            continue;
        }

        // Grid search corner radius `r` minimizing 85th-percentile SDF error over dominant-bg points
        let max_r = 0.5 * bw.min(bh);
        let dom_pts: Vec<Pt> = pts.iter().filter(|p| p.2).map(|p| p.0).collect();
        let mut best_r = 0.0f64;
        let mut best_score = f64::INFINITY;
        for step in 0..=24 {
            let rc = (step as f64 / 24.0) * max_r;
            let mut errs: Vec<f64> = dom_pts
                .iter()
                .map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, rc).abs())
                .collect();
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p85 = errs[(errs.len() * 85) / 100];
            let mean85 = errs[..=(errs.len() * 85) / 100].iter().sum::<f64>()
                / (((errs.len() * 85) / 100 + 1) as f64);
            let sc = 0.55 * p85 + 0.45 * mean85;
            if sc < best_score {
                best_score = sc;
                best_r = rc;
            }
        }
        // Fine local refinement of `r`
        let r_lo = (best_r - max_r / 24.0).max(0.0);
        let r_hi = (best_r + max_r / 24.0).min(max_r);
        for step in 0..=16 {
            let rc = r_lo + (step as f64 / 16.0) * (r_hi - r_lo);
            let mut errs: Vec<f64> = dom_pts
                .iter()
                .map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, rc).abs())
                .collect();
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p85 = errs[(errs.len() * 85) / 100];
            let mean85 = errs[..=(errs.len() * 85) / 100].iter().sum::<f64>()
                / (((errs.len() * 85) / 100 + 1) as f64);
            let sc = 0.55 * p85 + 0.45 * mean85;
            if sc < best_score {
                best_score = sc;
                best_r = rc;
            }
        }
        if best_r < 0.7 {
            best_r = 0.0;
        }

        // Strict geometric acceptance gate:
        // 1. >= 90% of dominant-bg points within 0.48px AND 95th-pct <= 0.90px
        // 2. ALL 4 straight sides (or full pill endcaps) actually supported (rejects cylinders/blobs!)
        let mut all_errs: Vec<f64> = dom_pts
            .iter()
            .map(|p| rrect_sdf(p.x, p.y, x0, y0, x1, y1, best_r).abs())
            .collect();
        let inliers = all_errs.iter().filter(|&&e| e <= 0.48).count();
        all_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95 = all_errs[(all_errs.len() * 95) / 100];
        if (inliers as f64) < 0.90 * (dom_pts.len() as f64) || p95 > 0.90 {
            continue;
        }
        // Check 4-side straight coverage (if a side has straight length >= 4px, require points near it!)
        let sw = (bw - 2.0 * best_r).max(0.0);
        let sh = (bh - 2.0 * best_r).max(0.0);
        let side_ok = |cond: &dyn Fn(Pt) -> bool, min_span: f64| -> bool {
            if min_span < 4.0 {
                return true;
            }
            let cnt = dom_pts.iter().filter(|&&p| cond(p)).count();
            (cnt as f64) >= (min_span * 0.45).max(3.0)
        };
        let top_ok = side_ok(&|p| (p.y - y0).abs() <= 0.55 && p.x >= x0 + best_r && p.x <= x1 - best_r, sw);
        let bot_ok = side_ok(&|p| (p.y - y1).abs() <= 0.55 && p.x >= x0 + best_r && p.x <= x1 - best_r, sw);
        let lft_ok = side_ok(&|p| (p.x - x0).abs() <= 0.55 && p.y >= y0 + best_r && p.y <= y1 - best_r, sh);
        let rgt_ok = side_ok(&|p| (p.x - x1).abs() <= 0.55 && p.y >= y0 + best_r && p.y <= y1 - best_r, sh);
        if !(top_ok && bot_ok && lft_ok && rgt_ok) {
            continue;
        }
        // Reject near-circles/capsules where r ~ 0.5*min(bw, bh) AND aspect ~ 1 (those belong to circle_fit)
        if best_r > 0.46 * bw.min(bh) && (bw.min(bh) / bw.max(bh)) > 0.85 {
            continue;
        }

        // Photometric refinement of (x0, y0, x1, y1) directly against continuous orig_rgb!
        for _iter in 0..4 {
            let mut dx0_num = 0.0; let mut dx0_den = 0.0;
            let mut dx1_num = 0.0; let mut dx1_den = 0.0;
            let mut dy0_num = 0.0; let mut dy0_den = 0.0;
            let mut dy1_num = 0.0; let mut dy1_den = 0.0;

            let cur_sw = (x1 - x0 - 2.0 * best_r).max(0.0);
            let cur_sh = (y1 - y0 - 2.0 * best_r).max(0.0);
            let n_h = ((cur_sw / 2.0).ceil() as usize).clamp(3, 24);
            for k in 0..n_h {
                let x = x0 + best_r + (k as f64 + 0.5) * cur_sw / (n_h as f64);
                let q_top = Pt { x, y: y0 };
                if near_any_pt(q_top, &dom_pts, 2.5 * 2.5) {
                    let cl = eval_paint_at(&seg_res.regions[dom_bg].paint, x, y0 - 1.2);
                    let cr = eval_paint_at(&reg.paint, x, y0 + 1.2);
                    if let Some((dd, w, _)) = photometric_normal_step(img, q_top, Pt { x: 0.0, y: 1.0 }, cl, cr) {
                        dy0_num += w * dd;
                        dy0_den += w;
                    }
                }
                let q_bot = Pt { x, y: y1 };
                if near_any_pt(q_bot, &dom_pts, 2.5 * 2.5) {
                    let cl = eval_paint_at(&seg_res.regions[dom_bg].paint, x, y1 + 1.2);
                    let cr = eval_paint_at(&reg.paint, x, y1 - 1.2);
                    if let Some((dd, w, _)) = photometric_normal_step(img, q_bot, Pt { x: 0.0, y: -1.0 }, cl, cr) {
                        dy1_num -= w * dd;
                        dy1_den += w;
                    }
                }
            }
            let n_v = ((cur_sh / 2.0).ceil() as usize).clamp(3, 24);
            for k in 0..n_v {
                let y = y0 + best_r + (k as f64 + 0.5) * cur_sh / (n_v as f64);
                let q_rgt = Pt { x: x1, y };
                if near_any_pt(q_rgt, &dom_pts, 2.5 * 2.5) {
                    let cl = eval_paint_at(&seg_res.regions[dom_bg].paint, x1 + 1.2, y);
                    let cr = eval_paint_at(&reg.paint, x1 - 1.2, y);
                    if let Some((dd, w, _)) = photometric_normal_step(img, q_rgt, Pt { x: -1.0, y: 0.0 }, cl, cr) {
                        dx1_num -= w * dd;
                        dx1_den += w;
                    }
                }
                let q_lft = Pt { x: x0, y };
                if near_any_pt(q_lft, &dom_pts, 2.5 * 2.5) {
                    let cl = eval_paint_at(&seg_res.regions[dom_bg].paint, x0 - 1.2, y);
                    let cr = eval_paint_at(&reg.paint, x0 + 1.2, y);
                    if let Some((dd, w, _)) = photometric_normal_step(img, q_lft, Pt { x: 1.0, y: 0.0 }, cl, cr) {
                        dx0_num += w * dd;
                        dx0_den += w;
                    }
                }
            }
            if dx0_den > 0.5 { x0 += (dx0_num / dx0_den).clamp(-0.35, 0.35); }
            if dx1_den > 0.5 { x1 += (dx1_num / dx1_den).clamp(-0.35, 0.35); }
            if dy0_den > 0.5 { y0 += (dy0_num / dy0_den).clamp(-0.35, 0.35); }
            if dy1_den > 0.5 { y1 += (dy1_num / dy1_den).clamp(-0.35, 0.35); }
        }

        // Photometrically refine corner radius `best_r` (fixes slightly under-fitted pill endcaps!)
        best_r = refine_rrect_radius_photometric(
            x0,
            y0,
            x1,
            y1,
            best_r,
            &dom_pts,
            img,
            &seg_res.regions[dom_bg].paint,
            &reg.paint,
        );

        // Verify all non-pinned junctions on this card's dominant-bg chains project cleanly (<= 1.15px)
        let rr = RRectGeom::new(x0, y0, x1, y1, best_r);
        let mut can_project = true;
        let mut j_targets: Vec<(usize, Pt)> = Vec::new();
        for cr in &outer.chains {
            let cid = cr.chain_id;
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other != Some(dom_bg) {
                continue;
            }
            if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                for jid in [j0, j1] {
                    if jgraph.pinned[jid] {
                        can_project = false;
                        break;
                    }
                    let (_, proj) = rr.project(jgraph.pos[jid]);
                    if proj.dist(jgraph.orig[jid]) > 1.25 {
                        can_project = false;
                        break;
                    }
                    j_targets.push((jid, proj));
                }
            }
            if !can_project {
                break;
            }
        }
        if !can_project {
            continue;
        }

        // Apply crack-free projection onto exact rounded-rectangle straight sides + Kappa arcs!
        for (jid, proj) in j_targets {
            jgraph.pos[jid] = proj;
        }
        jgraph.sync_to_chains(fitted);

        for cr in &outer.chains {
            let cid = cr.chain_id;
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other != Some(dom_bg) {
                continue;
            }
            let (p0, p1) = if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                (jgraph.pos[j0], jgraph.pos[j1])
            } else {
                let s0 = fitted[cid].segs.first().map(|&s| seg_start(s)).unwrap_or(Pt { x: 0.0, y: 0.0 });
                let s1 = fitted[cid].segs.last().map(|&s| seg_end(s)).unwrap_or(s0);
                (s0, s1)
            };
            if let Some(new_segs) = emit_rrect_chain_slice(&rr, &fitted[cid].segs, graph.chains[cid].closed, p0, p1) {
                fitted[cid].segs = new_segs;
                chain_locked_by_card[cid] = true;
            }
        }
        // Record enclosing border candidate for exact concentric uniform-width border regularization!
        if !seg_res.regions[dom_bg].touches_border {
            concentric_cands.push((dom_bg, rid, x0, y0, x1, y1, best_r));
        }
    }

    // Pass 3b: Exact Concentric Border Regularization for BOTH closed 2-loop AND C-shaped 1-loop
    // filled rounded rectangles and capsule borders, including notched rings
    // and closed cards with fitted inner rectangles.
    let mut reg_to_face: BTreeMap<usize, usize> = BTreeMap::new();
    for (fi, f) in graph.faces.iter().enumerate() {
        reg_to_face.insert(f.region_id, fi);
    }
    let mut border_done = vec![false; seg_res.regions.len()];

    for (border_rid, inner_rid, ix0, iy0, ix1, iy1, ir) in concentric_cands {
        if border_done[border_rid] {
            continue;
        }
        let Some(&fi) = reg_to_face.get(&border_rid) else {
            continue;
        };
        let bface = &graph.faces[fi];
        let breg = &seg_res.regions[border_rid];
        let Some(outer) = bface
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if outer.chains.is_empty() {
            continue;
        }
        // Find dominant exterior background neighbor EXCLUDING the already-locked inner fill chains!
        // Handle C-shaped borders with a substantial inner boundary.
        let mut ext_len: BTreeMap<usize, f64> = BTreeMap::new();
        let mut tot_ext_len = 0.0f64;
        for cr in &outer.chains {
            let cid = cr.chain_id;
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other == Some(inner_rid) || chain_locked_by_card[cid] {
                continue;
            }
            let clen: f64 = fitted[cid].segs.iter().map(|&s| seg_start(s).dist(seg_end(s))).sum();
            tot_ext_len += clen;
            if let Some(o) = other {
                *ext_len.entry(o).or_insert(0.0) += clen;
            }
        }
        let Some((&ext_bg, &dom_ext_len)) = ext_len
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
        else {
            continue;
        };
        if tot_ext_len < 50.0 || dom_ext_len < 0.72 * tot_ext_len {
            continue;
        }

        // Sample exterior points touching `ext_bg` and measure radial offset from inner rounded rect
        let mut ext_pts: Vec<Pt> = Vec::new();
        for cr in &outer.chains {
            let cid = cr.chain_id;
            if chain_locked_by_card[cid] {
                continue;
            }
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other != Some(ext_bg) {
                continue;
            }
            sample_segs_dense(&fitted[cid].segs, &mut ext_pts);
        }
        if ext_pts.len() < 24 {
            continue;
        }
        let offsets: Vec<f64> = ext_pts
            .iter()
            .map(|p| rrect_sdf(p.x, p.y, ix0, iy0, ix1, iy1, ir))
            .collect();
        let mut sorted_off = offsets.clone();
        sorted_off.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut w_b = sorted_off[sorted_off.len() / 2];
        if w_b < 0.75 || w_b > 6.5 {
            continue;
        }
        let inliers = offsets.iter().filter(|&&d| (d - w_b).abs() <= 0.80).count();
        let mut devs: Vec<f64> = offsets.iter().map(|&d| (d - w_b).abs()).collect();
        devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95_dev = devs[(devs.len() * 95) / 100];
        if (inliers as f64) < 0.78 * (offsets.len() as f64) || p95_dev > 1.65 {
            continue;
        }

        // Photometrically refine the SINGLE uniform scalar border thickness `w_b` directly against orig_rgb,
        // strictly masking samples to portions near `ext_pts` (never sampling across badge notches!).
        for _iter in 0..4 {
            let rr_out = RRectGeom::new(ix0 - w_b, iy0 - w_b, ix1 + w_b, iy1 + w_b, ir + w_b);
            let mut dw_num = 0.0f64;
            let mut dw_den = 0.0f64;
            let n_samp = 64usize;
            for k in 0..n_samp {
                let s = (k as f64 + 0.5) * rr_out.perim() / (n_samp as f64);
                let q = rr_out.eval(s);
                if !near_any_pt(q, &ext_pts, 2.5 * 2.5) {
                    continue;
                }
                let q_next = rr_out.eval(s + 0.25);
                let tang = q_next.sub(q);
                let tl = tang.norm();
                if tl < 1e-6 {
                    continue;
                }
                let n_right = Pt { x: -tang.y / tl, y: tang.x / tl };
                let cl = eval_paint_at(&seg_res.regions[ext_bg].paint, q.x - n_right.x, q.y - n_right.y);
                let cr = eval_paint_at(&breg.paint, q.x + n_right.x, q.y + n_right.y);
                if let Some((dd, wt, _)) = photometric_normal_step(img, q, n_right, cl, cr) {
                    dw_num -= wt * dd;
                    dw_den += wt;
                }
            }
            if dw_den > 1.0 {
                w_b = (w_b + (dw_num / dw_den).clamp(-0.35, 0.35)).clamp(0.75, 6.5);
            }
        }

        let rr_out = RRectGeom::new(ix0 - w_b, iy0 - w_b, ix1 + w_b, iy1 + w_b, ir + w_b);
        let mut can_proj = true;
        let mut j_targets: Vec<(usize, Pt)> = Vec::new();
        for cr in &outer.chains {
            let cid = cr.chain_id;
            if chain_locked_by_card[cid] {
                continue;
            }
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other != Some(ext_bg) {
                continue;
            }
            if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                for jid in [j0, j1] {
                    if jgraph.pinned[jid] {
                        can_proj = false;
                        break;
                    }
                    let (_, proj) = rr_out.project(jgraph.pos[jid]);
                    if proj.dist(jgraph.orig[jid]) > 1.85 {
                        can_proj = false;
                        break;
                    }
                    j_targets.push((jid, proj));
                }
            }
            if !can_proj {
                break;
            }
        }
        if !can_proj {
            continue;
        }
        for (jid, proj) in j_targets {
            jgraph.pos[jid] = proj;
        }
        jgraph.sync_to_chains(fitted);
        let mut any_updated = false;
        for cr in &outer.chains {
            let cid = cr.chain_id;
            if chain_locked_by_card[cid] {
                continue;
            }
            let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
            if other != Some(ext_bg) {
                continue;
            }
            let (p0, p1) = if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                (jgraph.pos[j0], jgraph.pos[j1])
            } else {
                let s0 = fitted[cid].segs.first().map(|&s| seg_start(s)).unwrap_or(Pt { x: 0.0, y: 0.0 });
                let s1 = fitted[cid].segs.last().map(|&s| seg_end(s)).unwrap_or(s0);
                (s0, s1)
            };
            if let Some(new_segs) = emit_rrect_chain_slice(&rr_out, &fitted[cid].segs, graph.chains[cid].closed, p0, p1) {
                fitted[cid].segs = new_segs;
                if graph.chains[cid].closed && fitted[cid].rect_fit.is_some() {
                    fitted[cid].rect_fit = Some((
                        ix0 - w_b,
                        iy0 - w_b,
                        (ix1 - ix0) + 2.0 * w_b,
                        (iy1 - iy0) + 2.0 * w_b,
                        ir + w_b,
                    ));
                }
                chain_locked_by_card[cid] = true;
                any_updated = true;
            }
        }
        if any_updated {
            border_done[border_rid] = true;
        }
    }

    // Pass 3c: Direct Self-Contained Concentric Rounded-Rect Border Frame Regularization.
    // Include closed two-loop frames with a thin top highlight,
    // four-sided open container frames and
    // three-sided U-frames, projecting both inner and outer chains onto
    // exact concentric `RRectGeom`s with mathematically uniform border thickness `w_b`!
    let scale2 = img.scale * img.scale;
    for bface in &graph.faces {
        let brid = bface.region_id;
        if border_done[brid] {
            continue;
        }
        let breg = &seg_res.regions[brid];
        if breg.touches_border {
            continue;
        }
        let Some(outer) = bface
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if outer.chains.is_empty() {
            continue;
        }
        let big_hole = bface
            .loops
            .iter()
            .filter(|fl| fl.signed_area < 0.0 && fl.signed_area.abs() >= 0.35 * outer.signed_area)
            .min_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal));

        // Partition chains into `out_cids` (touching `ext_bg`) and `in_cids` (touching `in_bg`)
        let (ext_bg, in_bg, out_cids, in_cids, ext_len, in_len): (usize, usize, Vec<usize>, Vec<usize>, f64, f64) =
            if let Some(hole) = big_hole {
                let mut o_map: BTreeMap<usize, f64> = BTreeMap::new();
                let mut o_tot = 0.0;
                for cr in &outer.chains {
                    let cid = cr.chain_id;
                    let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
                    let l: f64 = fitted[cid].segs.iter().map(|&s| seg_start(s).dist(seg_end(s))).sum();
                    o_tot += l;
                    if let Some(o) = other {
                        *o_map.entry(o).or_insert(0.0) += l;
                    }
                }
                let mut i_map: BTreeMap<usize, f64> = BTreeMap::new();
                let mut i_tot = 0.0;
                for cr in &hole.chains {
                    let cid = cr.chain_id;
                    let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
                    let l: f64 = fitted[cid].segs.iter().map(|&s| seg_start(s).dist(seg_end(s))).sum();
                    i_tot += l;
                    if let Some(o) = other {
                        *i_map.entry(o).or_insert(0.0) += l;
                    }
                }
                let Some((&eb, &el)) = o_map.iter().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0))) else {
                    continue;
                };
                let Some((&ib, &il)) = i_map.iter().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0))) else {
                    continue;
                };
                if eb == ib || o_tot < 80.0 || i_tot < 70.0 || el < 0.72 * o_tot || il < 0.62 * i_tot {
                    continue;
                }
                let oc: Vec<usize> = outer
                    .chains
                    .iter()
                    .filter(|cr| (if cr.forward { chain_sides[cr.chain_id].0 } else { chain_sides[cr.chain_id].1 }) == Some(eb))
                    .map(|cr| cr.chain_id)
                    .collect();
                // For a closed 2-loop border ring, all chains on `hole.chains` form the inner boundary
                // even where a small interior highlight shares an edge.
                let ic: Vec<usize> = hole.chains.iter().map(|cr| cr.chain_id).collect();
                (eb, ib, oc, ic, el, i_tot)
            } else {
                // Single-loop C-shaped or U-shaped frame: classify every substantial chain (`len >= 6px`)
                // as OUTER vs INNER directly by CW inward normal orientation relative to loop bbox center!
                // Allow thin antialiasing slivers and adjacent panels to split a straight side.
                let mut all_pts: Vec<Pt> = Vec::new();
                let mut tot = 0.0;
                for cr in &outer.chains {
                    let cid = cr.chain_id;
                    let l: f64 = fitted[cid].segs.iter().map(|&s| seg_start(s).dist(seg_end(s))).sum();
                    tot += l;
                    sample_segs_dense(&fitted[cid].segs, &mut all_pts);
                }
                if tot < 140.0 || all_pts.len() < 40 {
                    continue;
                }
                let mut min_x = f64::INFINITY; let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY; let mut max_y = f64::NEG_INFINITY;
                for p in &all_pts {
                    min_x = min_x.min(p.x); max_x = max_x.max(p.x);
                    min_y = min_y.min(p.y); max_y = max_y.max(p.y);
                }
                let cx = 0.5 * (min_x + max_x);
                let cy = 0.5 * (min_y + max_y);

                let mut oc: Vec<usize> = Vec::new();
                let mut ic: Vec<usize> = Vec::new();
                let mut o_map: BTreeMap<usize, f64> = BTreeMap::new();
                let mut i_map: BTreeMap<usize, f64> = BTreeMap::new();
                let mut el = 0.0f64;
                let mut il = 0.0f64;

                for cr in &outer.chains {
                    let cid = cr.chain_id;
                    let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
                    let mut clen = 0.0f64;
                    let mut vote = 0.0f64;
                    for &raw_s in &fitted[cid].segs {
                        let s = if cr.forward { raw_s } else { raw_s.reversed() };
                        let p0 = seg_start(s);
                        let p1 = seg_end(s);
                        let chord = p1.sub(p0);
                        let l = chord.norm();
                        if l < 1e-4 {
                            continue;
                        }
                        clen += l;
                        // In CW `outer` loop, border ink is on RIGHT: n_right = (-dy, +dx) / l.
                        // Outer wall has ink toward center (dot > 0); inner wall has ink away from center (dot < 0).
                        let mid = p0.add(p1).scale(0.5);
                        let to_c = Pt { x: cx - mid.x, y: cy - mid.y };
                        let tc_n = to_c.norm().max(1e-4);
                        let n_right = Pt { x: -chord.y / l, y: chord.x / l };
                        vote += l * ((to_c.x * n_right.x + to_c.y * n_right.y) / tc_n);
                    }
                    if clen < 6.0 {
                        continue; // skip tiny open-tip endcap stubs
                    }
                    if vote > 0.25 * clen {
                        oc.push(cid);
                        el += clen;
                        if let Some(o) = other {
                            *o_map.entry(o).or_insert(0.0) += clen;
                        }
                    } else if vote < -0.25 * clen {
                        ic.push(cid);
                        il += clen;
                        if let Some(o) = other {
                            *i_map.entry(o).or_insert(0.0) += clen;
                        }
                    }
                }
                if el < 0.35 * tot || il < 0.35 * tot || (el + il) < 0.84 * tot {
                    continue;
                }
                let Some((&eb, _)) = o_map.iter().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0))) else {
                    continue;
                };
                let Some((&ib, _)) = i_map.iter().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0))) else {
                    continue;
                };
                if eb == ib {
                    continue;
                }
                (eb, ib, oc, ic, el, il)
            };

        if out_cids.is_empty() || in_cids.is_empty() {
            continue;
        }
        if out_cids.iter().chain(in_cids.iter()).any(|&cid| {
            chain_locked_by_card[cid]
                || fitted[cid].circle_fit.is_some()
                || fitted[cid].ellipse_fit.is_some()
        }) {
            continue;
        }

        // Thin-frame area sanity check (rejects filled blobs, thick arrows, organelles!)
        let avg_w = (breg.area as f64 / scale2) / (0.5 * (ext_len + in_len)).max(1.0);
        if avg_w < 0.70 || avg_w > 6.5 {
            continue;
        }

        let mut in_pts = Vec::new();
        for &cid in &in_cids { sample_segs_dense(&fitted[cid].segs, &mut in_pts); }
        let mut out_pts = Vec::new();
        for &cid in &out_cids { sample_segs_dense(&fitted[cid].segs, &mut out_pts); }
        if in_pts.len() < 24 || out_pts.len() < 24 {
            continue;
        }

        let side_bounds = |pts: &[Pt]| -> (f64, f64, f64, f64) {
            let mut x0 = f64::INFINITY; let mut x1 = f64::NEG_INFINITY;
            let mut y0 = f64::INFINITY; let mut y1 = f64::NEG_INFINITY;
            for p in pts {
                x0 = x0.min(p.x); x1 = x1.max(p.x);
                y0 = y0.min(p.y); y1 = y1.max(p.y);
            }
            let med = |mut v: Vec<f64>, fb: f64| -> f64 {
                if v.len() < 4 { return fb; }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                v[v.len() / 2]
            };
            let ty = med(pts.iter().filter(|p| (p.y - y0).abs() <= 1.8).map(|p| p.y).collect(), y0);
            let by = med(pts.iter().filter(|p| (p.y - y1).abs() <= 1.8).map(|p| p.y).collect(), y1);
            let lx = med(pts.iter().filter(|p| (p.x - x0).abs() <= 1.8).map(|p| p.x).collect(), x0);
            let rx = med(pts.iter().filter(|p| (p.x - x1).abs() <= 1.8).map(|p| p.x).collect(), x1);
            (lx, ty, rx, by)
        };

        let (mut ix0, mut iy0, mut ix1, mut iy1) = side_bounds(&in_pts);
        let (ox0, oy0, ox1, oy1) = side_bounds(&out_pts);
        let bw = ix1 - ix0;
        let bh = iy1 - iy0;
        if bw < 22.0 || bh < 22.0 {
            continue;
        }

        // Check which sides have genuine consistent positive border offset (ox0 < ix0, ox1 > ix1, etc.)
        let mut side_ws: Vec<f64> = Vec::new();
        let top_sup = (iy0 - oy0) >= 0.65 && (iy0 - oy0) <= 6.5
            && in_pts.iter().filter(|p| (p.y - iy0).abs() <= 1.2).count() >= 6
            && out_pts.iter().filter(|p| (p.y - oy0).abs() <= 1.2).count() >= 6;
        let bot_sup = (oy1 - iy1) >= 0.65 && (oy1 - iy1) <= 6.5
            && in_pts.iter().filter(|p| (p.y - iy1).abs() <= 1.2).count() >= 6
            && out_pts.iter().filter(|p| (p.y - oy1).abs() <= 1.2).count() >= 6;
        let lft_sup = (ix0 - ox0) >= 0.65 && (ix0 - ox0) <= 6.5
            && in_pts.iter().filter(|p| (p.x - ix0).abs() <= 1.2).count() >= 6
            && out_pts.iter().filter(|p| (p.x - ox0).abs() <= 1.2).count() >= 6;
        let rgt_sup = (ox1 - ix1) >= 0.65 && (ox1 - ix1) <= 6.5
            && in_pts.iter().filter(|p| (p.x - ix1).abs() <= 1.2).count() >= 6
            && out_pts.iter().filter(|p| (p.x - ox1).abs() <= 1.2).count() >= 6;
        if top_sup { side_ws.push(iy0 - oy0); }
        if bot_sup { side_ws.push(oy1 - iy1); }
        if lft_sup { side_ws.push(ix0 - ox0); }
        if rgt_sup { side_ws.push(ox1 - ix1); }
        if side_ws.len() < 3 {
            continue;
        }
        side_ws.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if side_ws[side_ws.len() - 1] - side_ws[0] > 2.2 {
            continue;
        }
        let mut w_b = side_ws[side_ws.len() / 2];

        // If one side is open because another layer clips the border,
        // test clipped-corner & straight-open offsets for that open side!
        let mut iy0_cands: Vec<f64> = vec![iy0];
        if !top_sup {
            iy0_cands.push(iy0 - 6.0);
            iy0_cands.push(iy0 - 12.0);
            iy0_cands.push(iy0 - 24.0);
        }
        let mut best_cfg: Option<(f64, f64, f64, f64, f64, f64, f64)> = None; // (score, ix0, iy0, ix1, iy1, r_in, w_b)
        for &cand_iy0 in &iy0_cands {
            let c_bh = iy1 - cand_iy0;
            let c_max_r = 0.5 * bw.min(c_bh);
            let mut local_best_r = 0.0f64;
            let mut local_best_sc = f64::INFINITY;
            for step in 0..=28 {
                let rc = (step as f64 / 28.0) * c_max_r;
                let mut e_in: Vec<f64> = in_pts.iter().map(|p| rrect_sdf(p.x, p.y, ix0, cand_iy0, ix1, iy1, rc).abs()).collect();
                let mut e_out: Vec<f64> = out_pts
                    .iter()
                    .map(|p| rrect_sdf(p.x, p.y, ix0 - w_b, cand_iy0 - w_b, ix1 + w_b, iy1 + w_b, rc + w_b).abs())
                    .collect();
                e_in.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                e_out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p90 = 0.5 * (e_in[(e_in.len() * 90) / 100] + e_out[(e_out.len() * 90) / 100]);
                let mean = 0.5 * (e_in.iter().sum::<f64>() / e_in.len() as f64 + e_out.iter().sum::<f64>() / e_out.len() as f64);
                let sc = 0.6 * p90 + 0.4 * mean;
                if sc < local_best_sc {
                    local_best_sc = sc;
                    local_best_r = rc;
                }
            }
            let r_lo = (local_best_r - c_max_r / 28.0).max(0.0);
            let r_hi = (local_best_r + c_max_r / 28.0).min(c_max_r);
            for step in 0..=16 {
                let rc = r_lo + (step as f64 / 16.0) * (r_hi - r_lo);
                let mut e_in: Vec<f64> = in_pts.iter().map(|p| rrect_sdf(p.x, p.y, ix0, cand_iy0, ix1, iy1, rc).abs()).collect();
                let mut e_out: Vec<f64> = out_pts
                    .iter()
                    .map(|p| rrect_sdf(p.x, p.y, ix0 - w_b, cand_iy0 - w_b, ix1 + w_b, iy1 + w_b, rc + w_b).abs())
                    .collect();
                e_in.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                e_out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p90 = 0.5 * (e_in[(e_in.len() * 90) / 100] + e_out[(e_out.len() * 90) / 100]);
                let mean = 0.5 * (e_in.iter().sum::<f64>() / e_in.len() as f64 + e_out.iter().sum::<f64>() / e_out.len() as f64);
                let sc = 0.6 * p90 + 0.4 * mean;
                if sc < local_best_sc {
                    local_best_sc = sc;
                    local_best_r = rc;
                }
            }
            if best_cfg.map_or(true, |b| local_best_sc < b.0) {
                best_cfg = Some((local_best_sc, ix0, cand_iy0, ix1, iy1, local_best_r, w_b));
            }
        }
        let Some((_, c_ix0, c_iy0, c_ix1, c_iy1, mut best_r, _)) = best_cfg else {
            continue;
        };
        ix0 = c_ix0; iy0 = c_iy0; ix1 = c_ix1; iy1 = c_iy1;
        if best_r < 0.7 { best_r = 0.0; }

        // Re-estimate `w_b` cleanly from out_pts SDF relative to `(ix0, iy0, ix1, iy1, best_r)`
        let mut offs: Vec<f64> = out_pts.iter().map(|p| rrect_sdf(p.x, p.y, ix0, iy0, ix1, iy1, best_r)).collect();
        offs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        w_b = offs[offs.len() / 2].clamp(0.70, 6.5);

        // Strict dual-contour geometric acceptance gate (protects non-rrect shapes!)
        let mut e_in: Vec<f64> = in_pts.iter().map(|p| rrect_sdf(p.x, p.y, ix0, iy0, ix1, iy1, best_r).abs()).collect();
        let mut e_out: Vec<f64> = out_pts
            .iter()
            .map(|p| rrect_sdf(p.x, p.y, ix0 - w_b, iy0 - w_b, ix1 + w_b, iy1 + w_b, best_r + w_b).abs())
            .collect();
        let in_ok = e_in.iter().filter(|&&e| e <= 0.72).count() as f64 / e_in.len() as f64;
        let out_ok = e_out.iter().filter(|&&e| e <= 0.72).count() as f64 / e_out.len() as f64;
        e_in.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        e_out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95_in = e_in[(e_in.len() * 95) / 100];
        let p95_out = e_out[(e_out.len() * 95) / 100];
        if in_ok < 0.86 || out_ok < 0.86 || p95_in > 1.45 || p95_out > 1.45 {
            continue;
        }
        let c_bw = ix1 - ix0;
        let c_bh = iy1 - iy0;
        if best_r > 0.46 * c_bw.min(c_bh) && (c_bw.min(c_bh) / c_bw.max(c_bh)) > 0.85 {
            continue;
        }

        // Joint photometric refinement of `(ix0, iy0, ix1, iy1)` on inner edges and uniform scalar `w_b` on outer edges
        for _iter in 0..4 {
            let mut dx0_n = 0.0; let mut dx0_d = 0.0;
            let mut dx1_n = 0.0; let mut dx1_d = 0.0;
            let mut dy0_n = 0.0; let mut dy0_d = 0.0;
            let mut dy1_n = 0.0; let mut dy1_d = 0.0;
            let sw = (ix1 - ix0 - 2.0 * best_r).max(0.0);
            let sh = (iy1 - iy0 - 2.0 * best_r).max(0.0);
            if sw >= 4.0 {
                let nh = ((sw / 4.0).ceil() as usize).clamp(4, 24);
                for k in 0..nh {
                    let x = ix0 + best_r + (k as f64 + 0.5) * sw / (nh as f64);
                    if top_sup {
                        let q = Pt { x, y: iy0 };
                        if near_any_pt(q, &in_pts, 2.5 * 2.5) {
                            let cl = eval_paint_at(&breg.paint, x, iy0 - 0.8);
                            let cr = eval_paint_at(&seg_res.regions[in_bg].paint, x, iy0 + 1.2);
                            if let Some((dd, wt, _)) = photometric_normal_step(img, q, Pt { x: 0.0, y: 1.0 }, cl, cr) {
                                dy0_n += wt * dd; dy0_d += wt;
                            }
                        }
                    }
                    if bot_sup {
                        let q = Pt { x, y: iy1 };
                        if near_any_pt(q, &in_pts, 2.5 * 2.5) {
                            let cl = eval_paint_at(&breg.paint, x, iy1 + 0.8);
                            let cr = eval_paint_at(&seg_res.regions[in_bg].paint, x, iy1 - 1.2);
                            if let Some((dd, wt, _)) = photometric_normal_step(img, q, Pt { x: 0.0, y: -1.0 }, cl, cr) {
                                dy1_n -= wt * dd; dy1_d += wt;
                            }
                        }
                    }
                }
            }
            if sh >= 4.0 {
                let nv = ((sh / 4.0).ceil() as usize).clamp(4, 24);
                for k in 0..nv {
                    let y = iy0 + best_r + (k as f64 + 0.5) * sh / (nv as f64);
                    if lft_sup {
                        let q = Pt { x: ix0, y };
                        if near_any_pt(q, &in_pts, 2.5 * 2.5) {
                            let cl = eval_paint_at(&breg.paint, ix0 - 0.8, y);
                            let cr = eval_paint_at(&seg_res.regions[in_bg].paint, ix0 + 1.2, y);
                            if let Some((dd, wt, _)) = photometric_normal_step(img, q, Pt { x: 1.0, y: 0.0 }, cl, cr) {
                                dx0_n += wt * dd; dx0_d += wt;
                            }
                        }
                    }
                    if rgt_sup {
                        let q = Pt { x: ix1, y };
                        if near_any_pt(q, &in_pts, 2.5 * 2.5) {
                            let cl = eval_paint_at(&breg.paint, ix1 + 0.8, y);
                            let cr = eval_paint_at(&seg_res.regions[in_bg].paint, ix1 - 1.2, y);
                            if let Some((dd, wt, _)) = photometric_normal_step(img, q, Pt { x: -1.0, y: 0.0 }, cl, cr) {
                                dx1_n -= wt * dd; dx1_d += wt;
                            }
                        }
                    }
                }
            }
            if dx0_d > 0.5 { ix0 += (dx0_n / dx0_d).clamp(-0.35, 0.35); }
            if dx1_d > 0.5 { ix1 += (dx1_n / dx1_d).clamp(-0.35, 0.35); }
            if dy0_d > 0.5 { iy0 += (dy0_n / dy0_d).clamp(-0.35, 0.35); }
            if dy1_d > 0.5 { iy1 += (dy1_n / dy1_d).clamp(-0.35, 0.35); }

            // Refine uniform scalar `w_b` along covered exterior boundary
            let rr_out_tmp = RRectGeom::new(ix0 - w_b, iy0 - w_b, ix1 + w_b, iy1 + w_b, best_r + w_b);
            let mut dw_n = 0.0; let mut dw_d = 0.0;
            let n_samp = 64usize;
            for k in 0..n_samp {
                let s = (k as f64 + 0.5) * rr_out_tmp.perim() / (n_samp as f64);
                let q = rr_out_tmp.eval(s);
                if !near_any_pt(q, &out_pts, 2.5 * 2.5) {
                    continue;
                }
                let qn = rr_out_tmp.eval(s + 0.25);
                let tang = qn.sub(q);
                let tl = tang.norm();
                if tl < 1e-6 { continue; }
                let n_right = Pt { x: -tang.y / tl, y: tang.x / tl };
                let cl = eval_paint_at(&seg_res.regions[ext_bg].paint, q.x - n_right.x, q.y - n_right.y);
                let cr = eval_paint_at(&breg.paint, q.x + n_right.x, q.y + n_right.y);
                if let Some((dd, wt, _)) = photometric_normal_step(img, q, n_right, cl, cr) {
                    dw_n -= wt * dd;
                    dw_d += wt;
                }
            }
            if dw_d > 1.0 {
                w_b = (w_b + (dw_n / dw_d).clamp(-0.35, 0.35)).clamp(0.70, 6.5);
            }
        }
        best_r = refine_rrect_radius_photometric(
            ix0,
            iy0,
            ix1,
            iy1,
            best_r,
            &in_pts,
            img,
            &breg.paint,
            &seg_res.regions[in_bg].paint,
        );

        let rr_in = RRectGeom::new(ix0, iy0, ix1, iy1, best_r);
        let rr_out = RRectGeom::new(ix0 - w_b, iy0 - w_b, ix1 + w_b, iy1 + w_b, best_r + w_b);

        // Verify all junctions on both inner and outer chains project cleanly (<= 1.85px).
        // Two consecutive chains on the SAME side (inner-inner or outer-outer) may legitimately share
        // a junction; only reject if one junction is shared between INNER and OUTER loops!
        let mut can_proj = true;
        let mut j_targets: BTreeMap<usize, Pt> = BTreeMap::new();
        let mut j_side: BTreeMap<usize, bool> = BTreeMap::new(); // true = outer, false = inner
        for (&cid, is_outer, rr_target) in in_cids
            .iter()
            .map(|c| (c, false, &rr_in))
            .chain(out_cids.iter().map(|c| (c, true, &rr_out)))
        {
            if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                for jid in [j0, j1] {
                    if jgraph.pinned[jid] {
                        can_proj = false;
                        break;
                    }
                    if let Some(&prev_outer) = j_side.get(&jid) {
                        if prev_outer != is_outer {
                            // Direct open-tip junction of a C-frame where inner & outer backgrounds
                            // meet across the gap. Keep this tip junction anchored
                            // at its current position if it lies cleanly within the border band!
                            let (_, p_in) = rr_in.project(jgraph.pos[jid]);
                            let (_, p_out) = rr_out.project(jgraph.pos[jid]);
                            if p_in.dist(jgraph.pos[jid]) <= w_b + 1.5 && p_out.dist(jgraph.pos[jid]) <= w_b + 1.5 {
                                j_targets.insert(jid, jgraph.pos[jid]);
                                continue;
                            }
                            can_proj = false;
                            break;
                        }
                        continue;
                    }
                    let (_, proj) = rr_target.project(jgraph.pos[jid]);
                    if proj.dist(jgraph.orig[jid]) > 1.85 {
                        can_proj = false;
                        break;
                    }
                    j_targets.insert(jid, proj);
                    j_side.insert(jid, is_outer);
                }
            }
            if !can_proj { break; }
        }
        if !can_proj {
            continue;
        }

        // Pre-verify slice generation succeeds for all chains before mutating `jgraph`
        let mut pending_slices: Vec<(usize, bool, Vec<PrimitiveSeg>)> = Vec::new();
        let mut slices_ok = true;
        for (&cid, is_outer, rr_target) in in_cids
            .iter()
            .map(|c| (c, false, &rr_in))
            .chain(out_cids.iter().map(|c| (c, true, &rr_out)))
        {
            let (p0, p1) = if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                (j_targets[&j0], j_targets[&j1])
            } else {
                let s0 = fitted[cid].segs.first().map(|&s| seg_start(s)).unwrap_or(Pt { x: 0.0, y: 0.0 });
                let s1 = fitted[cid].segs.last().map(|&s| seg_end(s)).unwrap_or(s0);
                (s0, s1)
            };
            if let Some(new_segs) = emit_rrect_chain_slice(rr_target, &fitted[cid].segs, graph.chains[cid].closed, p0, p1) {
                pending_slices.push((cid, is_outer, new_segs));
            } else {
                slices_ok = false;
                break;
            }
        }
        if !slices_ok || pending_slices.is_empty() {
            continue;
        }

        for (jid, proj) in j_targets {
            jgraph.pos[jid] = proj;
        }
        jgraph.sync_to_chains(fitted);
        for (cid, is_outer, new_segs) in pending_slices {
            fitted[cid].segs = new_segs;
            if graph.chains[cid].closed && fitted[cid].rect_fit.is_some() {
                if is_outer {
                    fitted[cid].rect_fit = Some((
                        ix0 - w_b,
                        iy0 - w_b,
                        (ix1 - ix0) + 2.0 * w_b,
                        (iy1 - iy0) + 2.0 * w_b,
                        best_r + w_b,
                    ));
                } else {
                    fitted[cid].rect_fit = Some((ix0, iy0, ix1 - ix0, iy1 - iy0, best_r));
                }
            }
            chain_locked_by_card[cid] = true;
        }
        border_done[brid] = true;
    }

    chain_locked_by_card
}

/// Helper: RGB Euclidean distance between two regions' representative paints at `p`.
#[inline]
fn region_rgb_dist(seg_res: &SegmentationResult, ra: usize, rb: usize, p: Pt) -> f64 {
    let ca = eval_paint_at(&seg_res.regions[ra].paint, p.x, p.y);
    let cb = eval_paint_at(&seg_res.regions[rb].paint, p.x, p.y);
    ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2) + (ca[2] - cb[2]).powi(2)).sqrt()
}

struct ThroughArm {
    cid: usize,
    is_start: bool,
    u_out: Pt,
    v_macro: Pt,
    p_probe: Pt,
    t_to_j: Pt,
    left_out: Option<usize>,
    right_out: Option<usize>,
}

/// Identify if two arms at a degree-3 junction `jid` form a smooth through-contour
/// (straight collinear `< 20 deg`, curved smooth `< 35 deg`, or high-contrast outer contour
/// split by a faint shading/halo seam up to `< 47 deg` macro angle).
fn find_smooth_through_pair(
    jid: usize,
    jgraph: &JunctionGraph,
    fitted: &[FittedChain],
    chain_sides: &[(Option<usize>, Option<usize>)],
    seg_res: &SegmentationResult,
) -> Option<(ThroughArm, ThroughArm, f64)> {
    let inc = &jgraph.incident[jid];
    if inc.len() != 3 {
        return None;
    }
    let jp = jgraph.pos[jid];
    let mut arms: Vec<ThroughArm> = Vec::with_capacity(3);
    for &(cid, is_start) in inc {
        let segs = &fitted[cid].segs;
        if segs.is_empty() {
            return None;
        }
        let seg0 = if is_start {
            segs[0]
        } else {
            segs[segs.len() - 1].reversed()
        };
        let u_out = seg_start_tangent(seg0)?;
        // Walk past a tiny < 1.2px micro-stub if a 2nd segment exists on this chain
        let probe_seg = if seg_start(seg0).dist(seg_end(seg0)) < 1.2 && segs.len() >= 2 {
            if is_start {
                segs[1]
            } else {
                segs[segs.len() - 2].reversed()
            }
        } else {
            seg0
        };
        let (p_probe, t_to_j) = match probe_seg {
            PrimitiveSeg::Line { p0, p1 } => {
                let len = p0.dist(p1);
                if len < 0.45 {
                    return None;
                }
                let t = (2.8 / len).clamp(0.15, 0.92);
                (p0.add(p1.sub(p0).scale(t)), p0.sub(p1).scale(1.0 / len))
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let chord = p0.dist(p3);
                if chord < 0.45 {
                    return None;
                }
                let t = (2.8 / chord).clamp(0.14, 0.72);
                let q = eval_cubic(p0, c1, c2, p3, t);
                let d = eval_cubic_deriv(p0, c1, c2, p3, t);
                let dn = d.norm();
                let t_back = if dn > 1e-5 {
                    d.scale(-1.0 / dn)
                } else {
                    p0.sub(p3).scale(1.0 / chord)
                };
                (q, t_back)
            }
        };
        let mv = p_probe.sub(jp);
        if mv.norm() < 0.45 {
            return None;
        }
        let v_macro = mv.normalize();
        let (left_out, right_out) = if is_start {
            chain_sides[cid]
        } else {
            (chain_sides[cid].1, chain_sides[cid].0)
        };
        arms.push(ThroughArm {
            cid,
            is_start,
            u_out,
            v_macro,
            p_probe,
            t_to_j,
            left_out,
            right_out,
        });
    }

    let mut best: Option<(usize, usize, f64, bool)> = None;
    for ia in 0..3 {
        for ib in (ia + 1)..3 {
            let dot_local = arms[ia].u_out.dot(arms[ib].u_out);
            let dot_macro = arms[ia].v_macro.dot(arms[ib].v_macro);
            let dot_best = dot_local.min(dot_macro);
            if dot_best >= -0.58 {
                continue;
            }
            // Contrast-consistency guard: NEVER pair a high-contrast outer silhouette arm
            // (e.g. red pill dRGB=260) with a faint low-contrast shading/halo arm (dRGB=17),
            // even if the halo exits tangentially (`dot_local = -0.996`)!
            let dc_a = match (arms[ia].left_out, arms[ia].right_out) {
                (Some(l), Some(r)) => region_rgb_dist(seg_res, l, r, jp),
                _ => 0.0,
            };
            let dc_b = match (arms[ib].left_out, arms[ib].right_out) {
                (Some(l), Some(r)) => region_rgb_dist(seg_res, l, r, jp),
                _ => 0.0,
            };
            let min_dc = dc_a.min(dc_b);
            let max_dc = dc_a.max(dc_b);
            if max_dc > 45.0 && min_dc < 42.0 && min_dc < 0.35 * max_dc {
                continue;
            }

            let ic = 3 - ia - ib;
            let shared_info = if arms[ia].left_out.is_some()
                && arms[ia].left_out == arms[ib].right_out
            {
                Some((arms[ia].left_out.unwrap(), arms[ia].right_out, arms[ib].left_out))
            } else if arms[ia].right_out.is_some()
                && arms[ia].right_out == arms[ib].left_out
            {
                Some((arms[ia].right_out.unwrap(), arms[ia].left_out, arms[ib].right_out))
            } else {
                None
            };
            let (contrast_dom, contrast_strong) = if let Some((r_com, Some(r1), Some(r2))) = shared_info {
                let d_out = region_rgb_dist(seg_res, r_com, r1, jp)
                    .min(region_rgb_dist(seg_res, r_com, r2, jp));
                let d_in = region_rgb_dist(seg_res, r1, r2, jp);
                (d_out > d_in * 1.15, d_out > d_in * 2.5 && d_in < 48.0)
            } else {
                (false, false)
            };

            let mut ok = dot_local < -0.94;
            if !ok && shared_info.is_some() {
                let third_transverse = arms[ic].v_macro.dot(arms[ia].v_macro).abs() < 0.78
                    && arms[ic].v_macro.dot(arms[ib].v_macro).abs() < 0.78;
                let third_transverse_soft = arms[ic].v_macro.dot(arms[ia].v_macro).abs() < 0.90
                    && arms[ic].v_macro.dot(arms[ib].v_macro).abs() < 0.90;
                if dot_best < -0.82 && (third_transverse || contrast_dom) {
                    ok = true;
                } else if contrast_strong && dot_macro < -0.68 {
                    // High-contrast outer silhouette split by a faint halo/shading seam
                    // (e.g. red capsule vs faint pink halo): recover smooth arc through jog!
                    ok = true;
                } else if contrast_strong && third_transverse_soft && dot_local < -0.58 {
                    // Tight high-contrast circle/arc (e.g. r=6px ion dot crossed by a faint
                    // transverse background horizon): macro probe bends sharply around tight r,
                    // so trust strong contrast + transverse 3rd arm to restore G1 continuity!
                    ok = true;
                }
            }
            if ok {
                let better = match best {
                    None => true,
                    Some((_, _, b_dot, b_strong)) => {
                        (contrast_strong && !b_strong)
                            || (contrast_strong == b_strong && dot_best < b_dot)
                    }
                };
                if better {
                    best = Some((ia, ib, dot_best, contrast_strong));
                }
            }
        }
    }
    let (ia, ib, dot, _) = best?;
    let mut iter = arms.into_iter().enumerate();
    let mut a_out = None;
    let mut b_out = None;
    while let Some((idx, arm)) = iter.next() {
        if idx == ia {
            a_out = Some(arm);
        } else if idx == ib {
            b_out = Some(arm);
        }
    }
    Some((a_out?, b_out?, dot))
}

/// Align adjacent Cubic handles across smooth degree-3 T-junctions without moving any vertex
/// (preserves bit-exact `seam = 0` while eliminating cross-junction tangent kinks!).
fn align_cross_junction_g1(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    enable_handle_clamp: bool,
) {
    let num_j = jgraph.pos.len();
    for jid in 0..num_j {
        if jgraph.pinned[jid] || jgraph.incident[jid].len() != 3 {
            continue;
        }
        let any_locked = jgraph.incident[jid].iter().any(|&(cid, _)| {
            locked_chains.get(cid).copied().unwrap_or(false)
                || graph.chains[cid].closed
                || fitted[cid].circle_fit.is_some()
                || fitted[cid].ellipse_fit.is_some()
                || fitted[cid].rect_fit.is_some()
        });
        if any_locked {
            continue;
        }
        let Some((arm_a, arm_b, dot)) =
            find_smooth_through_pair(jid, jgraph, fitted, chain_sides, seg_res)
        else {
            continue;
        };
        if arm_a.cid == arm_b.cid {
            continue;
        }
        let seg_a = if arm_a.is_start {
            fitted[arm_a.cid].segs[0]
        } else {
            *fitted[arm_a.cid].segs.last().unwrap()
        };
        let seg_b = if arm_b.is_start {
            fitted[arm_b.cid].segs[0]
        } else {
            *fitted[arm_b.cid].segs.last().unwrap()
        };
        let a_is_line = matches!(seg_a, PrimitiveSeg::Line { .. });
        let b_is_line = matches!(seg_b, PrimitiveSeg::Line { .. });
        if a_is_line && b_is_line {
            continue;
        }
        // Unit tangent pointing from arm_a through jid into arm_b.
        // V17-B sharp-corner guard: never bend genuinely sharp corners / arrow barbs (`dot > -0.68`)
        // into smooth curves via cross-junction tangent alignment.
        if dot > -0.68 {
            continue;
        }
        // If local endpoint tangents were bent by a discrete jog (u_a.dot(u_b) >= -0.82),
        // use the EXACT analytical 3-point circumcircle tangent at `jp` through `(p_probe_a, jp, p_probe_b)`:
        // `T_B = (B - A)/|B - A|^2 + (C - B)/|C - B|^2`, which is exact for any circle & asymmetric chords!
        let jp = jgraph.pos[jid];
        let kink_bent = !a_is_line && !b_is_line && arm_a.u_out.dot(arm_b.u_out) >= -0.82;
        let t_shared = if a_is_line {
            if dot >= -0.86 || seg_start(seg_a).dist(seg_end(seg_a)) < 2.0 {
                continue;
            }
            arm_a.u_out.scale(-1.0)
        } else if b_is_line {
            if dot >= -0.86 || seg_start(seg_b).dist(seg_end(seg_b)) < 2.0 {
                continue;
            }
            arm_b.u_out
        } else if !kink_bent {
            arm_b.u_out.sub(arm_a.u_out).normalize()
        } else {
            let ua = jp.sub(arm_a.p_probe);
            let vb = arm_b.p_probe.sub(jp);
            let ua2 = ua.dot(ua).max(1e-6);
            let vb2 = vb.dot(vb).max(1e-6);
            let t_circ = ua.scale(1.0 / ua2).add(vb.scale(1.0 / vb2));
            if t_circ.norm() > 1e-6 {
                t_circ.normalize()
            } else {
                arm_b.p_probe.sub(arm_a.p_probe).normalize()
            }
        };
        let align_arm = |segs: &mut [PrimitiveSeg], is_start: bool, target_out: Pt| {
            let idx = if is_start { 0 } else { segs.len() - 1 };
            if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = segs[idx] {
                let chord = p0.dist(p3);
                if chord < 1e-4 {
                    return;
                }
                let max_handle_move = if kink_bent && chord <= 14.0 { 3.3 } else { 1.5 };
                let max_len_frac = if kink_bent && chord <= 14.0 { 0.36 } else { 0.45 };
                if is_start {
                    let v1 = c1.sub(p0);
                    let orig_l = v1.norm();
                    if orig_l > 1e-4 {
                        let base_c1 = if enable_handle_clamp && kink_bent && chord <= 16.0 && orig_l > chord * 0.72 {
                            p0.add(v1.scale((chord * 0.62) / orig_l))
                        } else {
                            c1
                        };
                        let lb = orig_l.min(chord * max_len_frac);
                        let new_c1 = p0.add(target_out.scale(lb));
                        let chosen = if new_c1.dist(base_c1) <= max_handle_move {
                            new_c1
                        } else {
                            base_c1
                        };
                        segs[idx] = PrimitiveSeg::Cubic {
                            p0,
                            c1: chosen,
                            c2,
                            p3,
                        };
                    }
                } else {
                    let v2 = c2.sub(p3);
                    let orig_l = v2.norm();
                    if orig_l > 1e-4 {
                        let base_c2 = if enable_handle_clamp && kink_bent && chord <= 16.0 && orig_l > chord * 0.72 {
                            p3.add(v2.scale((chord * 0.62) / orig_l))
                        } else {
                            c2
                        };
                        let la = orig_l.min(chord * max_len_frac);
                        let new_c2 = p3.add(target_out.scale(la));
                        let chosen = if new_c2.dist(base_c2) <= max_handle_move {
                            new_c2
                        } else {
                            base_c2
                        };
                        segs[idx] = PrimitiveSeg::Cubic {
                            p0,
                            c1,
                            c2: chosen,
                            p3,
                        };
                    }
                }
            }
        };

        if !a_is_line {
            align_arm(&mut fitted[arm_a.cid].segs, arm_a.is_start, t_shared.scale(-1.0));
        }
        if !b_is_line {
            align_arm(&mut fitted[arm_b.cid].segs, arm_b.is_start, t_shared);
        }
    }
}

/// Global damped Gauss-Newton continuous photometric optimization of curve control points & junctions.
fn optimize_photometric_graph(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
) {
    // Record initial control points for displacement safety clamping
    let init_segs: Vec<Vec<PrimitiveSeg>> = fitted.iter().map(|fc| fc.segs.clone()).collect();
    let num_j = jgraph.pos.len();

    for _iter in 0..4 {
        // 2x2 normal-equation accumulators for shared junctions: A * dJ = b
        let mut j_a00 = vec![0.0f64; num_j];
        let mut j_a01 = vec![0.0f64; num_j];
        let mut j_a11 = vec![0.0f64; num_j];
        let mut j_bx = vec![0.0f64; num_j];
        let mut j_by = vec![0.0f64; num_j];

        for (cid, fc) in fitted.iter_mut().enumerate() {
            if fc.circle_fit.is_some() || fc.ellipse_fit.is_some() || fc.rect_fit.is_some() {
                continue;
            }
            let (Some(lr), Some(rr)) = chain_sides[cid] else {
                continue;
            };
            let nsegs = fc.segs.len();
            if nsegs == 0 {
                continue;
            }
            let closed = graph.chains[cid].closed;

            // Accumulate photometric normal steps on segment interior anchors & cubic handles
            // Anchor index `a` in `0..=nsegs` (for closed, anchor nsegs == anchor 0).
            let n_anch = if closed { nsegs } else { nsegs + 1 };
            let mut a_dx = vec![0.0f64; n_anch];
            let mut a_dy = vec![0.0f64; n_anch];
            let mut a_w = vec![0.0f64; n_anch];
            let mut c1_dx = vec![0.0f64; nsegs];
            let mut c1_dy = vec![0.0f64; nsegs];
            let mut c1_w = vec![0.0f64; nsegs];
            let mut c2_dx = vec![0.0f64; nsegs];
            let mut c2_dy = vec![0.0f64; nsegs];
            let mut c2_w = vec![0.0f64; nsegs];

            for (si, &s) in fc.segs.iter().enumerate() {
                let a0 = si;
                let a1 = if closed { (si + 1) % nsegs } else { si + 1 };
                match s {
                    PrimitiveSeg::Line { p0, p1 } => {
                        let len = p0.dist(p1);
                        if len < 0.4 {
                            continue;
                        }
                        let t_dir = p1.sub(p0).scale(1.0 / len);
                        let n_right = Pt { x: -t_dir.y, y: t_dir.x };
                        let k = ((len / 1.8).ceil() as usize).clamp(2, 12);
                        for j in 0..k {
                            let t = (j as f64 + 0.5) / (k as f64);
                            let q = p0.add(p1.sub(p0).scale(t));
                            let cl = eval_paint_at(&seg_res.regions[lr].paint, q.x - n_right.x, q.y - n_right.y);
                            let cr = eval_paint_at(&seg_res.regions[rr].paint, q.x + n_right.x, q.y + n_right.y);
                            let Some((dd, conf, _)) = photometric_normal_step(img, q, n_right, cl, cr) else {
                                continue;
                            };
                            let b0 = 1.0 - t;
                            let b1 = t;
                            let w0 = conf * b0 * b0;
                            let w1 = conf * b1 * b1;
                            a_dx[a0] += w0 * dd * n_right.x;
                            a_dy[a0] += w0 * dd * n_right.y;
                            a_w[a0] += w0;
                            a_dx[a1] += w1 * dd * n_right.x;
                            a_dy[a1] += w1 * dd * n_right.y;
                            a_w[a1] += w1;

                            // Also feed shared junction 2x2 normal equations if endpoint is a junction
                            if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                                if si == 0 && t < 0.5 {
                                    let wt = conf * b0;
                                    j_a00[j0] += wt * n_right.x * n_right.x;
                                    j_a01[j0] += wt * n_right.x * n_right.y;
                                    j_a11[j0] += wt * n_right.y * n_right.y;
                                    j_bx[j0] += wt * dd * n_right.x;
                                    j_by[j0] += wt * dd * n_right.y;
                                }
                                if si + 1 == nsegs && t > 0.5 {
                                    let wt = conf * b1;
                                    j_a00[j1] += wt * n_right.x * n_right.x;
                                    j_a01[j1] += wt * n_right.x * n_right.y;
                                    j_a11[j1] += wt * n_right.y * n_right.y;
                                    j_bx[j1] += wt * dd * n_right.x;
                                    j_by[j1] += wt * dd * n_right.y;
                                }
                            }
                        }
                    }
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                        let chord = p0.dist(p3);
                        if chord < 0.4 {
                            continue;
                        }
                        let k = ((chord / 1.6).ceil() as usize).clamp(4, 14);
                        for j in 0..k {
                            let t = (j as f64 + 0.5) / (k as f64);
                            let q = eval_cubic(p0, c1, c2, p3, t);
                            let d = eval_cubic_deriv(p0, c1, c2, p3, t);
                            let dn = d.norm();
                            if dn < 1e-6 {
                                continue;
                            }
                            let n_right = Pt { x: -d.y / dn, y: d.x / dn };
                            let cl = eval_paint_at(&seg_res.regions[lr].paint, q.x - n_right.x, q.y - n_right.y);
                            let cr = eval_paint_at(&seg_res.regions[rr].paint, q.x + n_right.x, q.y + n_right.y);
                            let Some((dd, conf, _)) = photometric_normal_step(img, q, n_right, cl, cr) else {
                                continue;
                            };
                            let mt = 1.0 - t;
                            let b0 = mt * mt * mt;
                            let b1 = 3.0 * mt * mt * t;
                            let b2 = 3.0 * mt * t * t;
                            let b3 = t * t * t;
                            a_dx[a0] += conf * b0 * dd * n_right.x;
                            a_dy[a0] += conf * b0 * dd * n_right.y;
                            a_w[a0] += conf * b0;
                            c1_dx[si] += conf * b1 * dd * n_right.x;
                            c1_dy[si] += conf * b1 * dd * n_right.y;
                            c1_w[si] += conf * b1;
                            c2_dx[si] += conf * b2 * dd * n_right.x;
                            c2_dy[si] += conf * b2 * dd * n_right.y;
                            c2_w[si] += conf * b2;
                            a_dx[a1] += conf * b3 * dd * n_right.x;
                            a_dy[a1] += conf * b3 * dd * n_right.y;
                            a_w[a1] += conf * b3;

                            if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                                if si == 0 && t < 0.35 {
                                    let wt = conf * b0;
                                    j_a00[j0] += wt * n_right.x * n_right.x;
                                    j_a01[j0] += wt * n_right.x * n_right.y;
                                    j_a11[j0] += wt * n_right.y * n_right.y;
                                    j_bx[j0] += wt * dd * n_right.x;
                                    j_by[j0] += wt * dd * n_right.y;
                                }
                                if si + 1 == nsegs && t > 0.65 {
                                    let wt = conf * b3;
                                    j_a00[j1] += wt * n_right.x * n_right.x;
                                    j_a01[j1] += wt * n_right.x * n_right.y;
                                    j_a11[j1] += wt * n_right.y * n_right.y;
                                    j_bx[j1] += wt * dd * n_right.x;
                                    j_by[j1] += wt * dd * n_right.y;
                                }
                            }
                        }
                    }
                }
            }

            // Apply damped updates to interior anchors & cubic handles (clamped vs init_segs)
            let clamp_pt = |cand: Pt, orig: Pt, lim: f64| -> Pt {
                let v = cand.sub(orig);
                let d = v.norm();
                if d > lim {
                    orig.add(v.scale(lim / d))
                } else {
                    cand
                }
            };
            let damp = 0.45;
            let step_scale = 0.55;
            // V13: Dampen hard-step Gauss-Newton on soft interior shading ramps (`fc.softness > 0`).
            // On crisp edges (`soft == 0.0`), all constants stay 100% bit-identical to V12!
            let soft = fc.softness.clamp(0.0, 1.0);
            let eff_step = step_scale * (1.0 - 0.75 * soft).max(0.10);
            let anchor_lim = 0.55 * (1.0 - 0.60 * soft).max(0.18);
            let handle_lim = 0.72 * (1.0 - 0.85 * soft).max(0.08);
            let mut new_anchors: Vec<Pt> = Vec::with_capacity(n_anch);
            for a in 0..n_anch {
                let cur_p = if a < nsegs {
                    seg_start(fc.segs[a])
                } else {
                    seg_end(fc.segs[nsegs - 1])
                };
                if !closed && (a == 0 || a == nsegs) {
                    new_anchors.push(cur_p); // Endpoints solved globally via JunctionGraph!
                    continue;
                }
                let orig_p = if a < nsegs {
                    seg_start(init_segs[cid][a])
                } else {
                    seg_end(init_segs[cid][nsegs - 1])
                };
                if a_w[a] > 1e-4 {
                    let dx = eff_step * a_dx[a] / (a_w[a] + damp);
                    let dy = eff_step * a_dy[a] / (a_w[a] + damp);
                    new_anchors.push(clamp_pt(Pt { x: cur_p.x + dx, y: cur_p.y + dy }, orig_p, anchor_lim));
                } else {
                    new_anchors.push(cur_p);
                }
            }
            for si in 0..nsegs {
                let a0 = si;
                let a1 = if closed { (si + 1) % nsegs } else { si + 1 };
                let p0_new = new_anchors[a0];
                let p1_new = new_anchors[a1];
                match (&mut fc.segs[si], init_segs[cid][si]) {
                    (PrimitiveSeg::Line { p0, p1 }, _) => {
                        *p0 = p0_new;
                        *p1 = p1_new;
                    }
                    (
                        PrimitiveSeg::Cubic { p0, c1, c2, p3 },
                        PrimitiveSeg::Cubic { c1: oc1, c2: oc2, .. },
                    ) => {
                        let dp0 = p0_new.sub(*p0);
                        let dp1 = p1_new.sub(*p3);
                        *p0 = p0_new;
                        *p3 = p1_new;
                        if soft > 0.55 {
                            // Translate handles rigidly with their anchors instead of letting the
                            // hard-step AA_SIGMA=0.65px GN solver inject S-wiggles on 5px ramps.
                            *c1 = c1.add(dp0);
                            *c2 = c2.add(dp1);
                        } else {
                            if c1_w[si] > 1e-4 {
                                let dx = eff_step * c1_dx[si] / (c1_w[si] + damp);
                                let dy = eff_step * c1_dy[si] / (c1_w[si] + damp);
                                *c1 = clamp_pt(Pt { x: c1.x + dx, y: c1.y + dy }, oc1, handle_lim);
                            }
                            if c2_w[si] > 1e-4 {
                                let dx = eff_step * c2_dx[si] / (c2_w[si] + damp);
                                let dy = eff_step * c2_dy[si] / (c2_w[si] + damp);
                                *c2 = clamp_pt(Pt { x: c2.x + dx, y: c2.y + dy }, oc2, handle_lim);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Solve global 2x2 junction updates (plus collinear & smooth-curved Hermite T-junction fairing!)
        for jid in 0..num_j {
            if jgraph.pinned[jid] {
                continue;
            }
            // Pull degree-3 smooth through-contour junctions onto their 4th-order Hermite curve midpoint
            // (eliminates discrete 2x staircase T-jogs on both straight edges and curved silhouettes!)
            if let Some((arm_a, arm_b, dot)) =
                find_smooth_through_pair(jid, jgraph, fitted, chain_sides, seg_res)
            {
                let pa = arm_a.p_probe;
                let pb = arm_b.p_probe;
                let lv = pb.sub(pa);
                let ll = lv.norm();
                if ll > 2.4 {
                    let n = Pt { x: -lv.y / ll, y: lv.x / ll };
                    // Exact 4th-order cubic Hermite midpoint H(0.5) = 0.5*(pa+pb) + 0.125*L*(t_pa + t_pb)
                    // Preserves circular arc curvature with O(alpha^4) accuracy (zero flattening!)
                    let m_hermite = pa
                        .add(pb)
                        .scale(0.5)
                        .add(arm_a.t_to_j.add(arm_b.t_to_j).scale(0.125 * ll));
                    let signed_d = m_hermite.sub(jgraph.pos[jid]).dot(n);
                    let wt = if dot < -0.94 { 3.5 } else { 2.6 };
                    j_a00[jid] += wt * n.x * n.x;
                    j_a01[jid] += wt * n.x * n.y;
                    j_a11[jid] += wt * n.y * n.y;
                    j_bx[jid] += wt * signed_d * n.x;
                    j_by[jid] += wt * signed_d * n.y;
                }
            }

            let lam = 1.25;
            let a00 = j_a00[jid] + lam;
            let a01 = j_a01[jid];
            let a11 = j_a11[jid] + lam;
            let det = a00 * a11 - a01 * a01;
            if det.abs() > 1e-6 {
                let dx = 0.55 * (a11 * j_bx[jid] - a01 * j_by[jid]) / det;
                let dy = 0.55 * (-a01 * j_bx[jid] + a00 * j_by[jid]) / det;
                let cand = Pt {
                    x: jgraph.pos[jid].x + dx,
                    y: jgraph.pos[jid].y + dy,
                };
                let v = cand.sub(jgraph.orig[jid]);
                let d = v.norm();
                jgraph.pos[jid] = if d > 0.50 {
                    jgraph.orig[jid].add(v.scale(0.50 / d))
                } else {
                    cand
                };
            }
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// Sharpen free-standing rounded/blunt acute arrowhead tips (`⊃ -> ▷`):
/// Whenever two straight (or nearly-straight `Cubic` with handle dev <= 0.55px) wing segments
/// (`chord >= 3.5px`) on a chain converge at an acute interior angle (< 81 deg, i.e. `u1.dot(u2) < -0.15`
/// — NEVER matches 90-deg rounded-rect corners!) separated only by 1 tiny blunt cap segment
/// (`chord <= 2.2px`), extend both wings to their exact geometric intersection `P_apex`!
fn sharpen_freestanding_arrow_tips(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    photo_ctx: Option<(&[(Option<usize>, Option<usize>)], &BilinearImage<'_>, &SegmentationResult)>,
) {
    let wing_chord = |s: PrimitiveSeg| -> Option<(Pt, Pt, f64)> {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let l = p0.dist(p1);
                if l >= 1.2 {
                    Some((p0, p1, l))
                } else {
                    None
                }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let len = p0.dist(p3);
                if len < 1.2 {
                    return None;
                }
                let nx = -(p3.y - p0.y) / len;
                let ny = (p3.x - p0.x) / len;
                let d1 = ((c1.x - p0.x) * nx + (c1.y - p0.y) * ny).abs();
                let d2 = ((c2.x - p0.x) * nx + (c2.y - p0.y) * ny).abs();
                if d1 <= 0.60 && d2 <= 0.60 {
                    Some((p0, p3, len))
                } else {
                    None
                }
            }
        }
    };

    let try_apex = |cid: usize, s1: PrimitiveSeg, s2: PrimitiveSeg| -> Option<(Pt, Pt, Pt)> {
        let (l1_p0, l1_p1, len1) = wing_chord(s1)?;
        let (l2_p0, l2_p1, len2) = wing_chord(s2)?;
        // Allow asymmetric barb corner (e.g. 1.4px back-of-barb meeting 10px arrowhead wing)
        // while requiring at least one long straight wing >= 4.0px!
        if len1.max(len2) < 4.0 || len1.min(len2) < 1.2 {
            return None;
        }
        let gap = l1_p1.dist(l2_p0);
        if gap > 2.2 {
            return None;
        }
        let u1 = l1_p1.sub(l1_p0).scale(1.0 / len1);
        let u2 = l2_p1.sub(l2_p0).scale(1.0 / len2);
        // Require genuine acute tip (interior angle 14..81 deg -> turn 99..166 deg -> dot in [-0.97, -0.15])
        let dot = u1.dot(u2);
        if dot > -0.15 || dot < -0.97 {
            return None;
        }
        let cross = u1.x * u2.y - u1.y * u2.x;
        if cross.abs() < 0.15 {
            return None;
        }
        let d = l2_p0.sub(l1_p1);
        let t1 = (d.x * u2.y - d.y * u2.x) / cross;
        let t2 = (u1.x * d.y - u1.y * d.x) / cross;
        // Asymmetric short-wing barbs shouldn't extrapolate far into empty space
        let max_ext = if len1.min(len2) < 2.6 { 1.35 } else { 2.4 };
        if t1 > -0.15 && t1 <= max_ext && t2 > -0.15 && t2 <= max_ext {
            let apex = l1_p1.add(u1.scale(t1));
            if apex.dist(l1_p1) <= max_ext && apex.dist(l2_p0) <= max_ext {
                // Photometric ink verification: prevent extrapolating tiny shadow bumps along a shaft
                // into artificial spikes on an empty background.
                if let Some((chain_sides, img, seg_res)) = photo_ctx {
                    if let (Some(lr), Some(rr)) = chain_sides[cid] {
                        let mid_cap = l1_p1.add(l2_p0).scale(0.5);
                        if apex.dist(mid_cap) > 0.45 {
                            // cross > 0 (CW right turn in Y-down) => wedge interior is on RIGHT (rr)
                            let (fg_r, bg_r) = if cross > 0.0 { (rr, lr) } else { (lr, rr) };
                            let probe = mid_cap.add(apex.sub(mid_cap).scale(0.55));
                            let c_fg = eval_paint_at(&seg_res.regions[fg_r].paint, mid_cap.x, mid_cap.y);
                            let c_bg = eval_paint_at(&seg_res.regions[bg_r].paint, apex.x, apex.y);
                            let dc = [c_fg[0] - c_bg[0], c_fg[1] - c_bg[1], c_fg[2] - c_bg[2]];
                            let dc2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];
                            if dc2 >= 20.0 * 20.0 {
                                let obs = img.sample(probe.x, probe.y);
                                let alpha = ((obs[0] - c_bg[0]) * dc[0]
                                    + (obs[1] - c_bg[1]) * dc[1]
                                    + (obs[2] - c_bg[2]) * dc[2])
                                    / dc2;
                                if alpha < 0.16 {
                                    return None;
                                }
                            }
                        }
                    }
                }
                return Some((l1_p0, apex, l2_p1));
            }
        }
        None
    };

    // Helper: endpoint tangent & length for concave re-entrant inner-notch sharpening
    // (works even when the arrow shaft is a curved Cubic!).
    let seg_end_dir = |s: PrimitiveSeg| -> Option<(Pt, Pt, f64)> {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let l = p0.dist(p1);
                if l >= 1.2 { Some((p1, p1.sub(p0).scale(1.0 / l), l)) } else { None }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let chord = p0.dist(p3);
                if chord < 1.2 { return None; }
                let d = p3.sub(c2);
                let dn = d.norm();
                let u = if dn > 1e-4 { d.scale(1.0 / dn) } else { p3.sub(c1).normalize() };
                Some((p3, u, chord))
            }
        }
    };
    let seg_start_dir = |s: PrimitiveSeg| -> Option<(Pt, Pt, f64)> {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                let l = p0.dist(p1);
                if l >= 1.2 { Some((p0, p1.sub(p0).scale(1.0 / l), l)) } else { None }
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let chord = p0.dist(p3);
                if chord < 1.2 { return None; }
                let d = c1.sub(p0);
                let dn = d.norm();
                let u = if dn > 1e-4 { d.scale(1.0 / dn) } else { c2.sub(p0).normalize() };
                Some((p0, u, chord))
            }
        }
    };

    // Concave (re-entrant) ~90 deg inner notch sharpening (orientation-independent using chain_sides!).
    // Requires at least ONE side to be a straight/nearly-straight edge (e.g. arrowhead back meeting
    // a straight or curved shaft) + photometric background verification, so rounded concave glyph
    // counters (e.g. 'c', 'e', 's' bowls where BOTH sides are curved Cubics) NEVER pinch into V-spikes!
    let try_concave_notch = |cid: usize, s1: PrimitiveSeg, s2: PrimitiveSeg, want_neg_cross: bool| -> Option<Pt> {
        if wing_chord(s1).is_none() && wing_chord(s2).is_none() {
            return None;
        }
        let (p1_end, u1, l1) = seg_end_dir(s1)?;
        let (p2_start, u2, l2) = seg_start_dir(s2)?;
        if l1.max(l2) < 4.0 || l1.min(l2) < 1.2 {
            return None;
        }
        if p1_end.dist(p2_start) > 2.4 {
            return None;
        }
        let cross = u1.x * u2.y - u1.y * u2.x;
        let is_concave = if want_neg_cross { cross < -0.50 } else { cross > 0.50 };
        if !is_concave {
            return None;
        }
        let d = p2_start.sub(p1_end);
        let t1 = (d.x * u2.y - d.y * u2.x) / cross;
        let t2 = (u1.x * d.y - u1.y * d.x) / cross;
        if t1 > -0.15 && t1 <= 2.4 && t2 > -0.15 && t2 <= 2.4 {
            let apex = p1_end.add(u1.scale(t1));
            if apex.dist(p1_end) <= 2.4 && apex.dist(p2_start) <= 2.4 {
                if let Some((chain_sides, img, seg_res)) = photo_ctx {
                    if let (Some(lr), Some(rr)) = chain_sides[cid] {
                        let mid_cap = p1_end.add(p2_start).scale(0.5);
                        if apex.dist(mid_cap) > 0.40 {
                            // For a concave notch, carving outward to `apex` expands background into foreground.
                            // CW loop (want_neg_cross): interior fg is on RIGHT (rr), exterior bg on LEFT (lr).
                            let (fg_r, bg_r) = if want_neg_cross { (rr, lr) } else { (lr, rr) };
                            let probe = mid_cap.add(apex.sub(mid_cap).scale(0.55));
                            let c_fg = eval_paint_at(&seg_res.regions[fg_r].paint, apex.x, apex.y);
                            let c_bg = eval_paint_at(&seg_res.regions[bg_r].paint, mid_cap.x, mid_cap.y);
                            let dc = [c_fg[0] - c_bg[0], c_fg[1] - c_bg[1], c_fg[2] - c_bg[2]];
                            let dc2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];
                            if dc2 >= 20.0 * 20.0 {
                                let obs = img.sample(probe.x, probe.y);
                                let alpha_fg = ((obs[0] - c_bg[0]) * dc[0]
                                    + (obs[1] - c_bg[1]) * dc[1]
                                    + (obs[2] - c_bg[2]) * dc[2])
                                    / dc2;
                                // If the probe is solid foreground ink (> 0.68), do NOT carve a fake V-spike into it!
                                if alpha_fg > 0.68 {
                                    return None;
                                }
                            }
                        }
                    }
                }
                return Some(apex);
            }
        }
        None
    };

    for (cid, fc) in fitted.iter_mut().enumerate() {
        if fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
            || fc.segs.len() < 3
        {
            continue;
        }
        let closed = graph.chains[cid].closed;
        // Orientation of closed loop: CW (+area -> interior on RIGHT -> concave = neg cross),
        // CCW (-area -> interior on LEFT -> concave = pos cross)!
        let (has_orient, want_neg_cross) = if closed {
            let mut a2 = 0.0f64;
            for &s in &fc.segs {
                let p0 = seg_start(s);
                let p1 = seg_end(s);
                a2 += p0.x * p1.y - p1.x * p0.y;
            }
            (a2.abs() > 1.0, a2 > 0.0)
        } else {
            (false, true)
        };
        // Run 2 passes so adjacent concave inner notch + barb tip both sharpen cleanly!
        for _pass in 0..2 {
            let mut out: Vec<PrimitiveSeg> = Vec::with_capacity(fc.segs.len());
            let n = fc.segs.len();
            let mut i = 0usize;
            let mut changed = false;
            while i < n {
                if i + 2 < n {
                    let cap_chord = seg_start(fc.segs[i + 1]).dist(seg_end(fc.segs[i + 1]));
                    if cap_chord <= 2.2 {
                        if let Some((a0, apex, b1)) = try_apex(cid, fc.segs[i], fc.segs[i + 2]) {
                            out.push(PrimitiveSeg::Line { p0: a0, p1: apex });
                            fc.segs[i + 2] = PrimitiveSeg::Line { p0: apex, p1: b1 };
                            i += 2;
                            changed = true;
                            continue;
                        }
                    }
                    if has_orient && cap_chord <= 2.4 {
                        if let Some(apex) = try_concave_notch(cid, fc.segs[i], fc.segs[i + 2], want_neg_cross) {
                            let mut s1 = fc.segs[i];
                            let mut s2 = fc.segs[i + 2];
                            set_seg_end(&mut s1, apex);
                            set_seg_start(&mut s2, apex);
                            out.push(s1);
                            fc.segs[i + 2] = s2;
                            i += 2;
                            changed = true;
                            continue;
                        }
                    }
                }
                out.push(fc.segs[i]);
                i += 1;
            }
            if closed && out.len() >= 3 {
                let m = out.len();
                let cap_c = seg_start(out[m - 1]).dist(seg_end(out[m - 1]));
                if cap_c <= 2.2 {
                    if let Some((a0, apex, b1)) = try_apex(cid, out[m - 2], out[0]) {
                        out[m - 2] = PrimitiveSeg::Line { p0: a0, p1: apex };
                        out[0] = PrimitiveSeg::Line { p0: apex, p1: b1 };
                        out.remove(m - 1);
                        changed = true;
                    } else if has_orient {
                        if let Some(apex) = try_concave_notch(cid, out[m - 2], out[0], want_neg_cross) {
                            set_seg_end(&mut out[m - 2], apex);
                            set_seg_start(&mut out[0], apex);
                            out.remove(m - 1);
                            changed = true;
                        }
                    }
                }
            }
            if closed && out.len() >= 3 {
                let m = out.len();
                let cap_c = seg_start(out[0]).dist(seg_end(out[0]));
                if cap_c <= 2.2 {
                    if let Some((a0, apex, b1)) = try_apex(cid, out[m - 1], out[1]) {
                        out[m - 1] = PrimitiveSeg::Line { p0: a0, p1: apex };
                        out[1] = PrimitiveSeg::Line { p0: apex, p1: b1 };
                        out.remove(0);
                        changed = true;
                    } else if has_orient {
                        if let Some(apex) = try_concave_notch(cid, out[m - 1], out[1], want_neg_cross) {
                            set_seg_end(&mut out[m - 1], apex);
                            set_seg_start(&mut out[1], apex);
                            out.remove(0);
                            changed = true;
                        }
                    }
                }
            }
            fc.segs = out;
            if !changed {
                break;
            }
        }
        // Pass 3: Un-scoop soft concave Line-to-Cubic / Cubic-to-Line inner fillets
        // (e.g. straight vertical arrowhead back meeting curved shaft whose first handle `c1`
        // bends > 18 deg back toward the arrowhead back, creating a rounded fillet!).
        if has_orient && fc.segs.len() >= 2 {
            let n = fc.segs.len();
            let pairs = if closed { n } else { n - 1 };
            for i in 0..pairs {
                let j = (i + 1) % n;
                match (fc.segs[i], fc.segs[j]) {
                    (
                        PrimitiveSeg::Line { p0: la0, p1: mid },
                        PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
                    ) => {
                        let ll = la0.dist(mid);
                        let cl = b0.dist(b3);
                        if ll >= 3.0 && cl >= 4.0 && mid.dist(b0) < 1e-3 {
                            let u_line = mid.sub(la0).scale(1.0 / ll);
                            let u_ch = b3.sub(b0).scale(1.0 / cl);
                            let cross = u_line.x * u_ch.y - u_line.y * u_ch.x;
                            let is_conc = if want_neg_cross { cross < -0.50 } else { cross > 0.50 };
                            if is_conc {
                                let vb = b1.sub(b0);
                                let lb = vb.norm();
                                if lb > 0.3 && lb < cl * 0.45 {
                                    let ub = vb.scale(1.0 / lb);
                                    // Check if c1 leans back toward u_line (dot(ub, u_line) > dot(u_ch, u_line) + 0.18)
                                    if ub.dot(u_line) > u_ch.dot(u_line) + 0.18 && ub.dot(u_ch) < 0.94 {
                                        // Pull c1 onto smooth curve tangent aligned with b2->b3 / chord!
                                        let t_far = b3.sub(b2);
                                        let u_ideal = if t_far.norm() > 1e-4 {
                                            u_ch.scale(0.75).add(t_far.normalize().scale(0.25)).normalize()
                                        } else {
                                            u_ch
                                        };
                                        fc.segs[j] = PrimitiveSeg::Cubic {
                                            p0: b0,
                                            c1: b0.add(u_ideal.scale(lb)),
                                            c2: b2,
                                            p3: b3,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    (
                        PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: a2, p3: mid },
                        PrimitiveSeg::Line { p0: b0, p1: lb1 },
                    ) => {
                        let ll = b0.dist(lb1);
                        let cl = a0.dist(mid);
                        if ll >= 3.0 && cl >= 4.0 && mid.dist(b0) < 1e-3 {
                            let u_line = lb1.sub(b0).scale(1.0 / ll);
                            let u_ch = mid.sub(a0).scale(1.0 / cl);
                            let cross = u_ch.x * u_line.y - u_ch.y * u_line.x;
                            let is_conc = if want_neg_cross { cross < -0.50 } else { cross > 0.50 };
                            if is_conc {
                                let va = mid.sub(a2);
                                let la = va.norm();
                                if la > 0.3 && la < cl * 0.45 {
                                    let ua = va.scale(1.0 / la);
                                    if ua.dot(u_line) > u_ch.dot(u_line) + 0.18 && ua.dot(u_ch) < 0.94 {
                                        let t_near = a1.sub(a0);
                                        let u_ideal = if t_near.norm() > 1e-4 {
                                            u_ch.scale(0.75).add(t_near.normalize().scale(0.25)).normalize()
                                        } else {
                                            u_ch
                                        };
                                        fc.segs[i] = PrimitiveSeg::Cubic {
                                            p0: a0,
                                            c1: a1,
                                            c2: mid.sub(u_ideal.scale(la)),
                                            p3: mid,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Collapse tiny blunt arrowhead tip stubs (`<= 4.5px`) resting against a straight border into
/// the exact sharp geometric apex where the two converging arrowhead wings intersect (even when
/// one wing has a tiny `<= 2.8px` vertical/curved pixel-jog right before the border!).
fn sharpen_arrowhead_tips(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
) {
    struct TipCollapse {
        stub_cid: usize,
        j0: usize,
        j1: usize,
        apex: Pt,
        trim_wings: Vec<(usize, bool)>, // (wing_cid, trim_from_start)
    }
    let mut collapses: Vec<TipCollapse> = Vec::new();
    let mut used_j = vec![false; jgraph.pos.len()];

    for (cid, fc) in fitted.iter().enumerate() {
        if graph.chains[cid].closed || fc.segs.len() > 2 {
            continue;
        }
        let Some((j0, j1)) = jgraph.chain_endpoints[cid] else {
            continue;
        };
        if j0 == j1
            || used_j[j0]
            || used_j[j1]
            || jgraph.pinned[j0]
            || jgraph.pinned[j1]
        {
            continue;
        }
        let p0 = jgraph.pos[j0];
        let p1 = jgraph.pos[j1];
        let stub_len = p0.dist(p1);
        if stub_len < 0.45 || stub_len > 4.5 {
            continue;
        }
        if jgraph.incident[j0].len() != 3 || jgraph.incident[j1].len() != 3 {
            continue;
        }
        let stub_dir = p1.sub(p0).scale(1.0 / stub_len);

        // Locate the converging straight wing leaving `jid` (walking past at most 1 tiny `<= 2.8px` tip-jog!)
        // Returns `(wing_anchor, unit_dir_away_from_tip, wing_cid, is_start, had_tiny_jog)`.
        let find_wing = |jid: usize, skip_cid: usize| -> Option<(Pt, Pt, usize, bool, bool)> {
            let mut cands = Vec::new();
            for &(ocid, is_start) in &jgraph.incident[jid] {
                if ocid == skip_cid || fitted[ocid].segs.is_empty() {
                    continue;
                }
                let nsegs = fitted[ocid].segs.len();
                let seg0 = if is_start {
                    fitted[ocid].segs[0]
                } else {
                    fitted[ocid].segs[nsegs - 1].reversed()
                };
                let l0 = seg_start(seg0).dist(seg_end(seg0));
                if l0 >= 3.5 {
                    let u = seg_end(seg0).sub(seg_start(seg0)).scale(1.0 / l0);
                    if u.dot(stub_dir).abs() < 0.90 {
                        cands.push((seg_start(seg0), u, ocid, is_start, false));
                    }
                } else if l0 <= 2.8 && nsegs >= 2 {
                    // Check the straight wing immediately behind the tiny tip-jog!
                    let seg1 = if is_start {
                        fitted[ocid].segs[1]
                    } else {
                        fitted[ocid].segs[nsegs - 2].reversed()
                    };
                    if let PrimitiveSeg::Line { p0: q0, p1: q1 } = seg1 {
                        let l1 = q0.dist(q1);
                        if l1 >= 4.0 {
                            let u = q1.sub(q0).scale(1.0 / l1);
                            if u.dot(stub_dir).abs() < 0.90 {
                                cands.push((q0, u, ocid, is_start, true));
                            }
                        }
                    }
                }
            }
            if cands.len() == 1 {
                Some(cands[0])
            } else {
                None
            }
        };

        let (Some((a0, u0, c0, st0, jog0)), Some((a1, u1, c1, st1, jog1))) =
            (find_wing(j0, cid), find_wing(j1, cid))
        else {
            continue;
        };
        let cross = u0.x * u1.y - u0.y * u1.x;
        if cross.abs() < 0.16 {
            continue;
        }
        let cos_ang = u0.dot(u1);
        if cos_ang < 0.20 || cos_ang > 0.96 {
            continue; // Require acute arrowhead cone angle (16..78 deg)
        }
        // Solve a0 + t0 * u0 = a1 + t1 * u1 (wings leave apex -> intersection is at t0 <= 0.6, t1 <= 0.6)
        let d = a1.sub(a0);
        let t0 = (d.x * u1.y - d.y * u1.x) / cross;
        let t1 = (d.x * u0.y - d.y * u0.x) / cross;
        if t0 > 0.6 || t1 > 0.6 || t0 < -4.8 || t1 < -4.8 {
            continue;
        }
        let apex = a0.add(u0.scale(t0));
        // Project apex cleanly onto the base border line through p0 -> p1
        let proj_t = apex.sub(p0).dot(stub_dir).clamp(-0.6, stub_len + 0.6);
        let apex_on_base = p0.add(stub_dir.scale(proj_t));
        if apex.dist(apex_on_base) <= 2.6
            && apex_on_base.dist(jgraph.orig[j0]) <= 4.2
            && apex_on_base.dist(jgraph.orig[j1]) <= 4.2
        {
            let mut trim_wings = Vec::new();
            if jog0 {
                trim_wings.push((c0, st0));
            }
            if jog1 {
                trim_wings.push((c1, st1));
            }
            used_j[j0] = true;
            used_j[j1] = true;
            collapses.push(TipCollapse {
                stub_cid: cid,
                j0,
                j1,
                apex: apex_on_base,
                trim_wings,
            });
        }
    }

    if !collapses.is_empty() {
        for col in collapses {
            for (wcid, trim_start) in col.trim_wings {
                if fitted[wcid].segs.len() >= 2 {
                    if trim_start {
                        fitted[wcid].segs.remove(0);
                    } else {
                        fitted[wcid].segs.pop();
                    }
                }
            }
            fitted[col.stub_cid].segs = vec![PrimitiveSeg::Line {
                p0: col.apex,
                p1: col.apex,
            }];
            jgraph.pos[col.j0] = col.apex;
            jgraph.pos[col.j1] = col.apex;
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// Eliminate tiny curved/step pixel-jogs (`<= 2.4px`) where a long straight diagonal arrow shaft
/// (`len >= 6px`) meets a straight collinear card edge at a 3-way T-junction!
fn clean_shaft_tail_jogs(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
) {
    let mut updates: Vec<(usize, Pt, usize, bool)> = Vec::new();
    for jid in 0..jgraph.pos.len() {
        if jgraph.pinned[jid] || jgraph.incident[jid].len() != 3 {
            continue;
        }
        let jp = jgraph.pos[jid];
        // Identify the 2 collinear base arms passing straight through `jid`
        let inc = &jgraph.incident[jid];
        let mut arm_dirs: Vec<(usize, bool, Pt, f64)> = Vec::new();
        for &(cid, is_start) in inc {
            if graph.chains[cid].closed || fitted[cid].segs.is_empty() {
                continue;
            }
            let seg = if is_start {
                fitted[cid].segs[0]
            } else {
                fitted[cid].segs[fitted[cid].segs.len() - 1].reversed()
            };
            let v = seg_end(seg).sub(jp);
            let l = v.norm();
            if l > 1e-3 {
                arm_dirs.push((cid, is_start, v.scale(1.0 / l), l));
            }
        }
        if arm_dirs.len() != 3 {
            continue;
        }
        let mut base_pair: Option<(usize, usize, usize)> = None;
        for a in 0..3 {
            for b in (a + 1)..3 {
                if arm_dirs[a].2.dot(arm_dirs[b].2) < -0.96 {
                    let third = 3 - a - b;
                    base_pair = Some((a, b, third));
                }
            }
        }
        let Some((ia, _ib, ith)) = base_pair else {
            continue;
        };
        let base_dir = arm_dirs[ia].2;
        let (scid, is_start, _, jog_len) = arm_dirs[ith];
        if jog_len > 2.4 || fitted[scid].segs.len() < 2 {
            continue;
        }
        let nsegs = fitted[scid].segs.len();
        let next_seg = if is_start {
            fitted[scid].segs[1]
        } else {
            fitted[scid].segs[nsegs - 2].reversed()
        };
        let PrimitiveSeg::Line { p0: q0, p1: q1 } = next_seg else {
            continue;
        };
        let slen = q0.dist(q1);
        if slen < 6.0 {
            continue;
        }
        let sdir = q1.sub(q0).scale(1.0 / slen);
        // Require diagonal/angled shaft meeting base edge (not parallel)
        let cross = sdir.x * base_dir.y - sdir.y * base_dir.x;
        if cross.abs() < 0.25 {
            continue;
        }
        // Intersect shaft line (q0 + t * sdir) with base line (jp + u * base_dir)
        let d = jp.sub(q0);
        let t = (d.x * base_dir.y - d.y * base_dir.x) / cross;
        if t < -3.2 || t > 0.5 {
            continue;
        }
        let p_hit = q0.add(sdir.scale(t));
        if p_hit.dist(jp) <= 2.2 && p_hit.dist(jgraph.orig[jid]) <= 2.4 {
            updates.push((jid, p_hit, scid, is_start));
        }
    }
    if !updates.is_empty() {
        for (jid, p_hit, scid, is_start) in updates {
            if fitted[scid].segs.len() >= 2 {
                if is_start {
                    fitted[scid].segs.remove(0);
                } else {
                    fitted[scid].segs.pop();
                }
            }
            jgraph.pos[jid] = p_hit;
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// Helper: sample points & exact endpoint tangents of a segment for photometric consolidation.
#[inline]
pub(crate) fn seg_start_tangent(s: PrimitiveSeg) -> Option<Pt> {
    let v = match s {
        PrimitiveSeg::Line { p0, p1 } => p1.sub(p0),
        PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
            let d = c1.sub(p0);
            if d.norm() > 1e-4 { d } else {
                let d2 = c2.sub(p0);
                if d2.norm() > 1e-4 { d2 } else { p3.sub(p0) }
            }
        }
    };
    let n = v.norm();
    if n > 1e-5 { Some(v.scale(1.0 / n)) } else { None }
}

#[inline]
pub(crate) fn seg_end_tangent(s: PrimitiveSeg) -> Option<Pt> {
    let v = match s {
        PrimitiveSeg::Line { p0, p1 } => p1.sub(p0),
        PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
            let d = p3.sub(c2);
            if d.norm() > 1e-4 { d } else {
                let d2 = p3.sub(c1);
                if d2.norm() > 1e-4 { d2 } else { p3.sub(p0) }
            }
        }
    };
    let n = v.norm();
    if n > 1e-5 { Some(v.scale(1.0 / n)) } else { None }
}

/// Try to merge two adjacent segments `(prev, seg)` (`LL -> L`, `CC -> C`, `LC -> C`, `CL -> C`,
/// or short-faceted `LL -> C`) whenever geometric error and continuous photometric RMS vs `orig_rgb`
/// stay strictly within tight bounds (never rounds sharp corners or bends long straight shafts!).
fn try_merge_pair_photometric(
    prev: PrimitiveSeg,
    seg: PrimitiveSeg,
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
    lr: Option<usize>,
    rr: Option<usize>,
    softness: f64,
) -> Option<PrimitiveSeg> {
    let mid = seg_end(prev);
    let b0 = seg_start(seg);
    if mid.dist(b0) > 1e-3 {
        return None;
    }
    let a0 = seg_start(prev);
    let b3 = seg_end(seg);
    let ta_out = seg_end_tangent(prev)?;
    let tb_in = seg_start_tangent(seg)?;
    let join_dot = ta_out.dot(tb_in);
    let soft = softness.clamp(0.0, 1.0);
    let is_soft = soft > 0.30;

    // 1) Collinear / nearly-collinear Line + Line -> single Line
    if let (PrimitiveSeg::Line { .. }, PrimitiveSeg::Line { .. }) = (prev, seg) {
        let chord = a0.dist(b3);
        if chord > 1e-4 && join_dot >= 0.94 {
            let ux = (b3.x - a0.x) / chord;
            let uy = (b3.y - a0.y) / chord;
            let perp = ((mid.x - a0.x) * (-uy) + (mid.y - a0.y) * ux).abs();
            let perp_lim = if is_soft { 0.34 + 0.20 * soft } else { 0.34 };
            if perp <= perp_lim {
                let cand = PrimitiveSeg::Line { p0: a0, p1: b3 };
                let before_rms = eval_segs_photometric_rms(&[prev, seg], img, seg_res, lr, rr);
                let after_rms = eval_segs_photometric_rms(&[cand], img, seg_res, lr, rr);
                let line_slack = if is_soft { 0.50 + 0.45 * soft } else { 0.50 };
                let photo_ok = match (before_rms, after_rms) {
                    (Some(br), Some(ar)) => ar <= br + line_slack,
                    _ => perp <= 0.22,
                };
                if photo_ok {
                    return Some(cand);
                }
            }
        }
    }

    // 2) Smooth Cubic+Cubic, Line+Cubic, Cubic+Line, or short curved-facet Line+Line -> single Cubic
    let (is_cc, allow_cubic, max_geom_lim, rms_slack, max_sweep) = match (prev, seg) {
        (PrimitiveSeg::Cubic { .. }, PrimitiveSeg::Cubic { .. }) => {
            if is_soft {
                (true, join_dot > 0.72, 0.40 + 0.50 * soft, 0.42 + 0.70 * soft, 1.75)
            } else {
                (true, join_dot > 0.84, 0.40, 0.42, 1.75)
            }
        }
        (PrimitiveSeg::Line { p0, p1 }, PrimitiveSeg::Cubic { .. }) => {
            let ll = p0.dist(p1);
            if is_soft {
                let ok = join_dot >= 0.78 && (ll <= 8.0 || join_dot >= 0.94);
                (false, ok, 0.42 + 0.38 * soft, 0.45 + 0.65 * soft, 1.65)
            } else {
                let ok = join_dot >= 0.86 && (ll <= 5.5 || join_dot >= 0.96);
                (false, ok, 0.42, 0.45, 1.65)
            }
        }
        (PrimitiveSeg::Cubic { .. }, PrimitiveSeg::Line { p0, p1 }) => {
            let ll = p0.dist(p1);
            if is_soft {
                let ok = join_dot >= 0.78 && (ll <= 8.0 || join_dot >= 0.94);
                (false, ok, 0.42 + 0.38 * soft, 0.45 + 0.65 * soft, 1.65)
            } else {
                let ok = join_dot >= 0.86 && (ll <= 5.5 || join_dot >= 0.96);
                (false, ok, 0.42, 0.45, 1.65)
            }
        }
        (PrimitiveSeg::Line { p0: p0a, p1: p1a }, PrimitiveSeg::Line { p0: p0b, p1: p1b }) => {
            let la = p0a.dist(p1a);
            let lb = p0b.dist(p1b);
            if is_soft {
                let ok = join_dot < 0.999
                    && ((la <= 6.5 && lb <= 6.5 && join_dot >= 0.75)
                        || (la <= 3.6 && lb <= 3.6 && join_dot >= 0.65));
                (false, ok, 0.40 + 0.35 * soft, 0.42 + 0.60 * soft, 1.55)
            } else {
                // Fold short polyline facets on gentle bends (<= 30 deg for <= 4.8px, or <= 44 deg for
                // micro-facets <= 3.2px on tiny blobs/cells/vesicles), strictly gated by photometric RMS!
                let ok = join_dot < 0.999
                    && ((la <= 4.8 && lb <= 4.8 && join_dot >= 0.86)
                        || (la <= 3.2 && lb <= 3.2 && join_dot >= 0.72));
                let glim = if join_dot < 0.86 { 0.36 } else { 0.40 };
                (false, ok, glim, 0.42, 1.50)
            }
        }
    };
    if !allow_cubic {
        return None;
    }

    let lt = seg_start_tangent(prev)?;
    let rt_fwd = seg_end_tangent(seg)?;
    // Reject merging high-sweep arcs (> ~100 deg) so straight-side + semicircular-cap silhouettes
    // never collapse into egg-warped cubics!
    let sweep = lt.dot(ta_out).clamp(-1.0, 1.0).acos()
        + tb_in.dot(rt_fwd).clamp(-1.0, 1.0).acos();
    if sweep > max_sweep {
        return None;
    }
    let rt = rt_fwd.scale(-1.0); // points inward from b3 toward c2
    let mut samples = Vec::with_capacity(13);
    for k in 0..=6 {
        let t = k as f64 / 6.0;
        let pt = match prev {
            PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
        };
        samples.push(pt);
    }
    for k in 1..=6 {
        let t = k as f64 / 6.0;
        let pt = match seg {
            PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
        };
        samples.push(pt);
    }
    let mut u = vec![0.0f64; samples.len()];
    for i in 1..samples.len() {
        u[i] = u[i - 1] + samples[i].dist(samples[i - 1]);
    }
    let tot = u[samples.len() - 1].max(1e-9);
    for v in &mut u {
        *v /= tot;
    }
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;
    for i in 0..samples.len() {
        let ui = u[i];
        let mt = 1.0 - ui;
        let b0_v = mt * mt * mt;
        let b1_v = 3.0 * mt * mt * ui;
        let b2_v = 3.0 * mt * ui * ui;
        let b3_v = ui * ui * ui;
        let aa1 = lt.scale(b1_v);
        let aa2 = rt.scale(b2_v);
        c00 += aa1.dot(aa1);
        c01 += aa1.dot(aa2);
        c11 += aa2.dot(aa2);
        let base = a0.scale(b0_v + b1_v).add(b3.scale(b2_v + b3_v));
        let rhs = samples[i].sub(base);
        x0 += aa1.dot(rhs);
        x1 += aa2.dot(rhs);
    }
    let det = c00 * c11 - c01 * c01;
    let chord = a0.dist(b3);
    if chord < 1e-4 {
        return None;
    }
    let (al1, al2) = if det.abs() > 1e-9 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (chord / 3.0, chord / 3.0)
    };
    if !(al1 > 1e-4 && al2 > 1e-4 && al1 < chord * 1.1 && al2 < chord * 1.1) {
        return None;
    }
    let cand = PrimitiveSeg::Cubic {
        p0: a0,
        c1: a0.add(lt.scale(al1)),
        c2: b3.add(rt.scale(al2)),
        p3: b3,
    };
    let mut max_geom = 0.0f64;
    for (si, &sp) in samples.iter().enumerate() {
        let e = eval_cubic(a0, a0.add(lt.scale(al1)), b3.add(rt.scale(al2)), b3, u[si]).dist(sp);
        if e > max_geom {
            max_geom = e;
        }
    }
    if max_geom > max_geom_lim {
        return None;
    }
    let before_rms = eval_segs_photometric_rms(&[prev, seg], img, seg_res, lr, rr);
    let after_rms = eval_segs_photometric_rms(&[cand], img, seg_res, lr, rr);
    let base_fb = if is_cc { 0.45 } else { 0.30 };
    let fallback_lim = if is_soft { base_fb + 0.35 * soft } else { base_fb };
    let photo_ok = match (before_rms, after_rms) {
        (Some(br), Some(ar)) => ar <= br + rms_slack,
        _ => max_geom <= fallback_lim,
    };
    if photo_ok { Some(cand) } else { None }
}

/// V13: Whole-chain silky soft-arc refit for smooth interior shading boundaries (`softness > 0.35`).
/// Uniformly resamples a multi-segment chain with no sharp corners (`min_join_dot > 0.40`), applies
/// pinned-endpoint zero-shrinkage Taubin fairing, and refits with minimal sweeping cubics while
/// preserving bit-exact open endpoints (guaranteeing zero planar seam cracks!).
fn refit_soft_chain_silky(
    segs: &[PrimitiveSeg],
    closed: bool,
    softness: f64,
) -> Option<Vec<PrimitiveSeg>> {
    let soft = softness.clamp(0.0, 1.0);
    if soft <= 0.35 || segs.len() < 3 {
        return None;
    }
    let n = segs.len();
    // Preserve genuine corners: bail only if an interior junction flanked by two substantial
    // segments (>= 2.0px each) bends > ~66 deg (never let a 0.6px micro-hairpin spike veto refit!).
    let n_joins = if closed { n } else { n - 1 };
    for i in 0..n_joins {
        let a = segs[i];
        let b = segs[(i + 1) % n];
        let la = seg_start(a).dist(seg_end(a));
        let lb = seg_start(b).dist(seg_end(b));
        if la >= 2.0 && lb >= 2.0 {
            let ta = seg_end_tangent(a)?;
            let tb = seg_start_tangent(b)?;
            if ta.dot(tb) <= 0.40 {
                return None;
            }
        }
    }

    let orig_start = seg_start(segs[0]);
    let orig_end = seg_end(segs[n - 1]);
    let mut pts: Vec<Pt> = Vec::with_capacity(n * 8);
    for (si, &seg) in segs.iter().enumerate() {
        let est_len = match seg {
            PrimitiveSeg::Line { p0, p1 } => p0.dist(p1),
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                0.5 * (p0.dist(p3) + p0.dist(c1) + c1.dist(c2) + c2.dist(p3))
            }
        };
        let steps = (est_len / 0.75).ceil().clamp(2.0, 24.0) as usize;
        let k_start = if si == 0 { 0 } else { 1 };
        let k_end = if closed && si + 1 == n { steps - 1 } else { steps };
        for k in k_start..=k_end {
            let t = k as f64 / steps as f64;
            let p = match seg {
                PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
            };
            pts.push(p);
        }
    }
    let m = pts.len();
    if (closed && m < 8) || (!closed && m < 6) {
        return None;
    }

    // 4 passes of pinned-endpoint zero-shrinkage Taubin fairing (0.48, -0.42), displacement-clamped
    let orig_pts = pts.clone();
    let max_disp = 0.65 + 0.55 * soft;
    let mut tmp = pts.clone();
    for _pass in 0..4 {
        for &w in &[0.48f64, -0.42f64] {
            for i in 0..m {
                if !closed && (i == 0 || i + 1 == m) {
                    tmp[i] = orig_pts[i];
                    continue;
                }
                let prev = pts[(i + m - 1) % m];
                let next = pts[(i + 1) % m];
                let mid = Pt {
                    x: 0.5 * (prev.x + next.x),
                    y: 0.5 * (prev.y + next.y),
                };
                let mut cand = Pt {
                    x: pts[i].x + w * (mid.x - pts[i].x),
                    y: pts[i].y + w * (mid.y - pts[i].y),
                };
                let d = cand.sub(orig_pts[i]);
                let dn = d.norm();
                if dn > max_disp {
                    cand = orig_pts[i].add(d.scale(max_disp / dn));
                }
                tmp[i] = cand;
            }
            std::mem::swap(&mut pts, &mut tmp);
        }
    }

    let tol = 0.60 + 0.45 * soft;
    let mut cand: Vec<PrimitiveSeg> = Vec::new();
    if closed {
        // Rotate cyclic ring to start at the smoothest seam vertex so periodic split never hits a bend
        let mut best_idx = 0usize;
        let mut best_dot = -2.0f64;
        for i in 0..m {
            let p_prev = pts[(i + m - 1) % m];
            let p_cur = pts[i];
            let p_next = pts[(i + 1) % m];
            let v1 = p_cur.sub(p_prev);
            let v2 = p_next.sub(p_cur);
            let n1 = v1.norm();
            let n2 = v2.norm();
            if n1 > 1e-6 && n2 > 1e-6 {
                let d = v1.dot(v2) / (n1 * n2);
                if d > best_dot {
                    best_dot = d;
                    best_idx = i;
                }
            }
        }
        let mut closed_pts = Vec::with_capacity(m + 1);
        for k in 0..m {
            closed_pts.push(pts[(best_idx + k) % m]);
        }
        closed_pts.push(closed_pts[0]);
        let mid = (closed_pts.len() - 1) / 2;
        if mid >= 2 && closed_pts.len() - 1 - mid >= 2 {
            let t0 = crate::fit::estimate_periodic_tangent(&closed_pts, 0);
            let tmid = crate::fit::estimate_periodic_tangent(&closed_pts, mid);
            crate::fit::fit_smooth_segment_g1(
                &closed_pts[..=mid],
                t0,
                tmid.scale(-1.0),
                tol,
                0,
                &mut cand,
            );
            crate::fit::fit_smooth_segment_g1(
                &closed_pts[mid..],
                tmid,
                t0.scale(-1.0),
                tol,
                0,
                &mut cand,
            );
        } else {
            crate::fit::fit_smooth_segment(&closed_pts, tol, 0, &mut cand);
        }
    } else {
        pts[0] = orig_start;
        pts[m - 1] = orig_end;
        crate::fit::fit_smooth_segment(&pts, tol, 0, &mut cand);
    }

    cand = crate::fit::compact_segments(cand, (tol * 1.35).min(1.55), closed);
    if cand.is_empty() || cand.len() >= n || (closed && cand.len() < 3) {
        return None;
    }

    // Re-pin exact endpoints on open chains (zero seam crack!) and close loop cleanly on closed chains
    if !closed {
        match &mut cand[0] {
            PrimitiveSeg::Line { p0, .. } | PrimitiveSeg::Cubic { p0, .. } => *p0 = orig_start,
        }
        match cand.last_mut().unwrap() {
            PrimitiveSeg::Line { p1, .. } => *p1 = orig_end,
            PrimitiveSeg::Cubic { p3, .. } => *p3 = orig_end,
        }
    } else {
        let p_close = seg_start(cand[0]);
        match cand.last_mut().unwrap() {
            PrimitiveSeg::Line { p1, .. } => *p1 = p_close,
            PrimitiveSeg::Cubic { p3, .. } => *p3 = p_close,
        }
    }
    Some(cand)
}

/// V13: Eliminate short S-wiggle inflections (`c1` and `c2` on opposite sides of chord, `d1 * d2 < -0.02`)
/// on soft interior cubics (`0.5 < chord < 12.0px`), snapping the smaller opposite-side excursion onto the
/// chord (`0.0`) and damping the larger one so `d1_new * d2_new == 0.0` (zero S-wiggle!), keeping endpoints bit-exact.
fn dewiggle_soft_cubic(seg: PrimitiveSeg, damp_factor: f64) -> Option<PrimitiveSeg> {
    if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = seg {
        let v = p3.sub(p0);
        let chord = v.norm();
        if chord > 0.5 && chord < 12.0 {
            let u = v.scale(1.0 / chord);
            let n = Pt { x: -u.y, y: u.x };
            let v1 = c1.sub(p0);
            let v2 = c2.sub(p0);
            let t1 = v1.dot(u);
            let d1 = v1.dot(n);
            let t2 = v2.dot(u);
            let d2 = v2.dot(n);
            if d1 * d2 < -0.02 {
                let (d1_new, d2_new) = if d1.abs() <= d2.abs() {
                    (0.0, d2 * damp_factor)
                } else {
                    (d1 * damp_factor, 0.0)
                };
                let c1_new = p0.add(u.scale(t1)).add(n.scale(d1_new));
                let c2_new = p0.add(u.scale(t2)).add(n.scale(d2_new));
                return Some(PrimitiveSeg::Cubic {
                    p0,
                    c1: c1_new,
                    c2: c2_new,
                    p3,
                });
            }
        }
    }
    None
}

/// Photometric-verified curve coarsening: merges consecutive smooth `LL`, `LC`, `CL`, and `CC` pairs
/// into clean Lines / sweeping Cubics whenever continuous photometric error vs `orig_rgb` stays tight!
fn photometric_consolidate_chains(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
) {
    for (cid, fc) in fitted.iter_mut().enumerate() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
            || fc.segs.len() < 2
        {
            continue;
        }
        let (lr, rr) = chain_sides[cid];
        if lr.is_none() || rr.is_none() {
            continue;
        }
        let closed = graph.chains[cid].closed;
        let min_segs = if closed { 3 } else { 1 };
        for _pass in 0..3 {
            // Absorb smooth `Cubic - micro-Line(<= 2.2px) - Cubic` stubs into G1-joined Cubics
            if fc.segs.len() >= 3 {
                let mut cleaned: Vec<PrimitiveSeg> = Vec::with_capacity(fc.segs.len());
                let mut i = 0usize;
                let n = fc.segs.len();
                while i < n {
                    if i + 2 < n {
                        if let (
                            PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: a2, p3: a3 },
                            PrimitiveSeg::Line { p0: l0, p1: l1 },
                            PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
                        ) = (fc.segs[i], fc.segs[i + 1], fc.segs[i + 2])
                        {
                            let ll = l0.dist(l1);
                            if ll > 1e-4 && ll <= 2.2 && a3.dist(l0) < 1e-3 && l1.dist(b0) < 1e-3 {
                                let u_l = l1.sub(l0).scale(1.0 / ll);
                                let ta = seg_end_tangent(fc.segs[i]);
                                let tb = seg_start_tangent(fc.segs[i + 2]);
                                if let (Some(ua), Some(ub)) = (ta, tb) {
                                    if ua.dot(u_l) > 0.88 && u_l.dot(ub) > 0.88 && ua.dot(ub) > 0.86 {
                                        let m_mid = l0.add(l1).scale(0.5);
                                        let la = (a3.sub(a2).norm() + 0.5 * ll).min(a0.dist(m_mid) * 0.45);
                                        let lb = (b1.sub(b0).norm() + 0.5 * ll).min(m_mid.dist(b3) * 0.45);
                                        let ca = PrimitiveSeg::Cubic {
                                            p0: a0,
                                            c1: a1,
                                            c2: m_mid.sub(u_l.scale(la)),
                                            p3: m_mid,
                                        };
                                        let cb = PrimitiveSeg::Cubic {
                                            p0: m_mid,
                                            c1: m_mid.add(u_l.scale(lb)),
                                            c2: b2,
                                            p3: b3,
                                        };
                                        let br = eval_segs_photometric_rms(
                                            &[fc.segs[i], fc.segs[i + 1], fc.segs[i + 2]],
                                            img,
                                            seg_res,
                                            lr,
                                            rr,
                                        );
                                        let ar = eval_segs_photometric_rms(&[ca, cb], img, seg_res, lr, rr);
                                        let ok = match (br, ar) {
                                            (Some(b_v), Some(a_v)) => a_v <= b_v + 0.45,
                                            _ => ll <= 1.2,
                                        };
                                        if ok {
                                            cleaned.push(ca);
                                            fc.segs[i + 2] = cb;
                                            i += 2;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    cleaned.push(fc.segs[i]);
                    i += 1;
                }
                fc.segs = cleaned;
            }
            let mut out: Vec<PrimitiveSeg> = Vec::with_capacity(fc.segs.len());
            let mut merged_any = false;
            for seg in fc.segs.iter().copied() {
                if let Some(prev) = out.last().copied() {
                    if !closed || out.len() + 1 >= min_segs {
                        if let Some(cand) =
                            try_merge_pair_photometric(prev, seg, img, seg_res, lr, rr, fc.softness)
                        {
                            *out.last_mut().unwrap() = cand;
                            merged_any = true;
                            continue;
                        }
                    }
                }
                out.push(seg);
            }
            // Also check closed-loop wrap-around (last + first) when loop has >= 4 segments
            if closed && out.len() >= 4 {
                let last = *out.last().unwrap();
                let first = out[0];
                if let Some(cand) =
                    try_merge_pair_photometric(last, first, img, seg_res, lr, rr, fc.softness)
                {
                    out[0] = cand;
                    out.pop();
                    merged_any = true;
                }
            }
            fc.segs = out;
            if !merged_any {
                break;
            }
        }

        // V13: Whole-chain silky soft-arc refit for smooth interior shading chains (`softness > 0.35`)
        if fc.softness > 0.35 && fc.segs.len() >= 3 {
            if let Some(cand) = refit_soft_chain_silky(&fc.segs, closed, fc.softness) {
                let br = eval_segs_photometric_rms(&fc.segs, img, seg_res, lr, rr);
                let ar = eval_segs_photometric_rms(&cand, img, seg_res, lr, rr);
                let ok = match (br, ar) {
                    (Some(b_v), Some(a_v)) => a_v <= b_v + 0.90 * fc.softness,
                    _ => true,
                };
                if ok {
                    fc.segs = cand;
                }
            }
        }

        // V13: Short S-wiggle lateral damping on soft interior cubics (`softness > 0.30`)
        if fc.softness > 0.30 {
            for seg in &mut fc.segs {
                if let Some(cand) = dewiggle_soft_cubic(*seg, 0.35) {
                    let br = eval_segs_photometric_rms(&[*seg], img, seg_res, lr, rr);
                    let ar = eval_segs_photometric_rms(&[cand], img, seg_res, lr, rr);
                    let ok = match (br, ar) {
                        (Some(b_v), Some(a_v)) => a_v <= b_v + 0.55 * fc.softness,
                        _ => true,
                    };
                    if ok {
                        *seg = cand;
                    }
                }
            }
        }
    }
}

/// Solve a 3x3 symmetric linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..3 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] / diag;
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut rhs = b[r];
        for c in (r + 1)..3 {
            rhs -= a[r][c] * x[c];
        }
        x[r] = rhs / a[r][r];
    }
    Some(x)
}

/// Weighted algebraic Kasa circle fit shifted to weighted centroid for high numerical precision.
fn fit_circle_kasa_weighted(pts: &[Pt], weights: &[f64]) -> Option<(f64, f64, f64)> {
    if pts.len() < 6 || pts.len() != weights.len() {
        return None;
    }
    let mut sw = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for (&p, &w) in pts.iter().zip(weights.iter()) {
        if w > 0.0 {
            sw += w;
            sx += w * p.x;
            sy += w * p.y;
        }
    }
    if sw < 1e-6 {
        return None;
    }
    let mx = sx / sw;
    let my = sy / sw;
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for (&p, &w) in pts.iter().zip(weights.iter()) {
        if w <= 0.0 {
            continue;
        }
        let u = p.x - mx;
        let v = p.y - my;
        let s = u * u + v * v;
        let row = [u, v, 1.0];
        for i in 0..3 {
            b[i] += w * row[i] * s;
            for j in 0..3 {
                a[i][j] += w * row[i] * row[j];
            }
        }
    }
    let sol = solve_3x3(a, b)?;
    let ux = 0.5 * sol[0];
    let uy = 0.5 * sol[1];
    let r2 = sol[2] + ux * ux + uy * uy;
    if r2 <= 1e-4 {
        return None;
    }
    Some((mx + ux, my + uy, r2.sqrt()))
}

/// Compute cumulative signed angular sweep (radians; positive = CW in SVG Y-down coords)
/// of `segs` traversed forward around `(cx, cy)`.
fn chain_signed_sweep(segs: &[PrimitiveSeg], cx: f64, cy: f64) -> f64 {
    let mut sweep = 0.0f64;
    let mut prev_a: Option<f64> = None;
    let mut push_pt = |p: Pt| {
        let a = (p.y - cy).atan2(p.x - cx);
        if let Some(pa) = prev_a {
            let mut da = a - pa;
            if da > std::f64::consts::PI {
                da -= 2.0 * std::f64::consts::PI;
            } else if da < -std::f64::consts::PI {
                da += 2.0 * std::f64::consts::PI;
            }
            sweep += da;
        }
        prev_a = Some(a);
    };
    for (si, s) in segs.iter().enumerate() {
        match *s {
            PrimitiveSeg::Line { p0, p1 } => {
                if si == 0 {
                    push_pt(p0);
                }
                push_pt(p1);
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                if si == 0 {
                    push_pt(p0);
                }
                for t in [0.25, 0.5, 0.75, 1.0] {
                    let u = 1.0 - t;
                    let p = Pt {
                        x: u * u * u * p0.x
                            + 3.0 * u * u * t * c1.x
                            + 3.0 * u * t * t * c2.x
                            + t * t * t * p3.x,
                        y: u * u * u * p0.y
                            + 3.0 * u * u * t * c1.y
                            + 3.0 * u * t * t * c2.y
                            + t * t * t * p3.y,
                    };
                    push_pt(p);
                }
            }
        }
    }
    sweep
}

/// Emit exact Kappa circular-arc Cubics (sub-arcs <= pi/2) along `(cx, cy, r)` from `p_start` to
/// `p_end` in the requested direction (`cw_in_chain_dir` = increasing angle in SVG Y-down coords).
/// Returns `None` if the emitted arc length or midpoint disagrees with the original chain, so we
/// never collapse a near-full circle or invert a loop's winding direction!
fn emit_circle_chain_arcs(
    cx: f64,
    cy: f64,
    r: f64,
    p_start: Pt,
    p_end: Pt,
    cw_in_chain_dir: bool,
    orig_mid: Pt,
    orig_arc_len: f64,
) -> Option<Vec<PrimitiveSeg>> {
    // Check the actual arc length (`orig_arc_len`) of filled discs
    // before collapsing a chain whose endpoints are <= 0.65px apart! Previously, a near-full-circle
    // chain (`~850px` arc with a `0.50px` closing gap!) took the micro-line / wrong-direction
    // `dtheta_cw` branch and collapsed into a `0.028px` stub, burying the entire sphere interior!
    if p_start.dist(p_end) <= 0.65 && orig_mid.dist(p_start.add(p_end).scale(0.5)) <= 1.5 && orig_arc_len <= 1.8 {
        return Some(vec![PrimitiveSeg::Line { p0: p_start, p1: p_end }]);
    }
    let tau = 2.0 * std::f64::consts::PI;
    let a0 = (p_start.y - cy).atan2(p_start.x - cx);
    let a1 = (p_end.y - cy).atan2(p_end.x - cx);
    let dtheta_cw = (a1 - a0).rem_euclid(tau);
    if dtheta_cw < 1e-4 || (tau - dtheta_cw) < 1e-4 {
        return None;
    }
    let dtheta = if cw_in_chain_dir {
        dtheta_cw
    } else {
        -(tau - dtheta_cw)
    };
    // Guard against opposite-arc wrap (e.g. +0.002 rad vs -(2π - 0.002) rad when projected
    // endpoints cross on a near-full circle): NEVER flip `dtheta`'s sign, which would invert the
    // hole winding of an enclosing annulus (`wn = +1 + +1 = +2` under nonzero fill-rule!).
    let len_chosen = r * dtheta.abs();
    if orig_arc_len > 1.8 && (len_chosen - orig_arc_len).abs() > 0.35 * orig_arc_len.max(6.0) {
        return None;
    }
    let am = a0 + 0.5 * dtheta;
    let p_arc_mid = Pt {
        x: cx + r * am.cos(),
        y: cy + r * am.sin(),
    };
    let p_opp_mid = Pt {
        x: cx - r * am.cos(),
        y: cy - r * am.sin(),
    };
    if p_arc_mid.dist(orig_mid) > p_opp_mid.dist(orig_mid) + 0.5 {
        return None;
    }
    let n_sub = (dtheta.abs() / (std::f64::consts::FRAC_PI_2 + 0.06))
        .ceil()
        .max(1.0) as usize;
    let step = dtheta / (n_sub as f64);
    let k = (4.0 / 3.0) * (step * 0.25).tan();
    let mut out = Vec::with_capacity(n_sub);
    for i in 0..n_sub {
        let th_a = a0 + (i as f64) * step;
        let th_b = a0 + ((i + 1) as f64) * step;
        let pa = if i == 0 {
            p_start
        } else {
            Pt { x: cx + r * th_a.cos(), y: cy + r * th_a.sin() }
        };
        let pb = if i + 1 == n_sub {
            p_end
        } else {
            Pt { x: cx + r * th_b.cos(), y: cy + r * th_b.sin() }
        };
        let ta = Pt { x: -th_a.sin(), y: th_a.cos() };
        let tb = Pt { x: -th_b.sin(), y: th_b.cos() };
        out.push(PrimitiveSeg::Cubic {
            p0: pa,
            c1: pa.add(ta.scale(r * k)),
            c2: pb.sub(tb.scale(r * k)),
            p3: pb,
        });
    }
    Some(out)
}

/// V13: T-Junction-Aware Circle Regularization (`regularize_circular_faces`).
/// Recovers crisp circular contours for spheres/circles whose outer loop is split by T-junctions
/// into >= 2 open chains (e.g. 3D atoms touched by crystal wireframes/bonds, circular badges), where
/// single-chain `fit.rs:try_fit_circle` cannot run. Uses trimmed IRLS Kasa + continuous photometric
/// refinement + crack-free junction projection (`seam = 0`) + exact Kappa circular-arc Cubics!
fn regularize_circular_faces(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &mut [bool],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
) {
    let scale2 = img.scale * img.scale;
    // Process RadialGradient spheres first so touching solid facets defer to 3D sphere circles.
    let mut face_order: Vec<usize> = (0..graph.faces.len()).collect();
    face_order.sort_by_key(|&fi| {
        let reg = &seg_res.regions[graph.faces[fi].region_id];
        let is_rad = matches!(reg.paint, crate::segment::Paint::RadialGradient { .. });
        (!is_rad, std::cmp::Reverse(reg.area))
    });

    for fi in face_order {
        let face = &graph.faces[fi];
        let fid = face.region_id;
        let reg = &seg_res.regions[fid];
        if reg.touches_border {
            continue;
        }
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if outer.chains.len() < 2 {
            continue;
        }
        // Skip if any chain on the outer loop is already locked or already an exact primitive
        if outer.chains.iter().any(|cr| {
            let cid = cr.chain_id;
            locked_chains[cid]
                || fitted[cid].circle_fit.is_some()
                || fitted[cid].ellipse_fit.is_some()
                || fitted[cid].rect_fit.is_some()
                || graph.chains[cid].closed
        }) {
            continue;
        }
        let is_radial = matches!(reg.paint, crate::segment::Paint::RadialGradient { .. });

        // Sample dense CW points along `outer.chains` (every ~0.6px)
        let mut pts: Vec<Pt> = Vec::new();
        for cr in &outer.chains {
            let cid = cr.chain_id;
            let segs = &fitted[cid].segs;
            if cr.forward {
                for &s in segs {
                    let est = seg_start(s).dist(seg_end(s));
                    let steps = (est / 0.60).ceil().clamp(2.0, 24.0) as usize;
                    for k in 0..steps {
                        let t = k as f64 / steps as f64;
                        let p = match s {
                            PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                        };
                        pts.push(p);
                    }
                }
            } else {
                for &raw_s in segs.iter().rev() {
                    let s = raw_s.reversed();
                    let est = seg_start(s).dist(seg_end(s));
                    let steps = (est / 0.60).ceil().clamp(2.0, 24.0) as usize;
                    for k in 0..steps {
                        let t = k as f64 / steps as f64;
                        let p = match s {
                            PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                        };
                        pts.push(p);
                    }
                }
            }
        }
        if pts.len() < 24 {
            continue;
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in &pts {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        let bw = max_x - min_x;
        let bh = max_y - min_y;
        // Allow slightly elongated bbox (>= 0.65) so a small circle with a touching top stem
        // such as solid dots attached to short dashes, can enter trimmed circle fitting.
        let min_aspect = if is_radial { 0.84 } else { 0.55 };
        if bw < 8.0 || bh < 8.0 || (bw.min(bh) / bw.max(bh)) < min_aspect {
            continue;
        }

        // Initial Kasa + up to 8 trimmed-inlier IRLS passes (early exit on convergence; recovers exact
        // circle even when a 25% protruding stem initially biases unweighted Kasa by > 1px!)
        let mut weights = vec![1.0f64; pts.len()];
        let Some((mut cx, mut cy, mut r)) = fit_circle_kasa_weighted(&pts, &weights) else {
            continue;
        };
        for _irls in 0..8 {
            let mut errs: Vec<f64> = pts
                .iter()
                .map(|p| (((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt() - r).abs())
                .collect();
            let mut sorted_e = errs.clone();
            sorted_e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med_e = sorted_e[sorted_e.len() / 2];
            let thresh = (1.85 * med_e).max(0.32).min(0.95);
            for (w, &e) in weights.iter_mut().zip(errs.iter()) {
                if e <= thresh {
                    *w = 1.0;
                } else if e <= 2.0 * thresh {
                    let ratio = thresh / e;
                    *w = ratio * ratio;
                } else {
                    *w = 0.01;
                }
            }
            if let Some((nx, ny, nr)) = fit_circle_kasa_weighted(&pts, &weights) {
                let shift = (nx - cx).abs() + (ny - cy).abs() + (nr - r).abs();
                cx = nx;
                cy = ny;
                r = nr;
                if shift < 1e-3 {
                    break;
                }
            }
            errs.clear();
        }
        if r < 4.0 {
            continue;
        }

        // Strict circularity, percentile, octant coverage & area gates
        let inlier_tol = if is_radial {
            (0.048 * r).max(0.55)
        } else {
            (0.045 * r).max(0.55)
        };
        let mut errs: Vec<f64> = Vec::with_capacity(pts.len());
        let mut non_stem_errs: Vec<f64> = Vec::with_capacity(pts.len());
        let mut oct_mask = 0u8;
        let mut inlier_cnt = 0usize;
        let mut max_err = 0.0f64;
        let mut out_angles: Vec<f64> = Vec::new();
        let mut has_inward_outlier = false;
        for &p in &pts {
            let dx = p.x - cx;
            let dy = p.y - cy;
            let d = (dx * dx + dy * dy).sqrt();
            let e = (d - r).abs();
            errs.push(e);
            if e > max_err {
                max_err = e;
            }
            if e <= inlier_tol {
                inlier_cnt += 1;
                non_stem_errs.push(e);
                let ang = dy.atan2(dx) + std::f64::consts::PI;
                let oct = ((ang / std::f64::consts::FRAC_PI_4).floor() as usize).min(7);
                oct_mask |= 1u8 << oct;
            } else if e > inlier_tol * 1.4 {
                if d < r {
                    non_stem_errs.push(e);
                    if e > (inlier_tol * 1.8).max(0.95) {
                        has_inward_outlier = true;
                    }
                } else {
                    out_angles.push(dy.atan2(dx));
                }
            } else {
                non_stem_errs.push(e);
            }
        }
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        non_stem_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let inlier_frac = (inlier_cnt as f64) / (pts.len() as f64);
        let inlier_octs = oct_mask.count_ones();
        let p90_non_stem = if non_stem_errs.is_empty() {
            99.0
        } else {
            non_stem_errs[(non_stem_errs.len() * 9) / 10]
        };
        let p80 = errs[(errs.len() * 8) / 10];
        let p95 = errs[(errs.len() * 95) / 100];
        let area_1x = (reg.area as f64) / scale2;
        let fill_ratio = area_1x / (std::f64::consts::PI * r * r);

        // Check whether a Solid face is a circle with 1 compact protruding stem (e.g. ion dot + top dash):
        // Measure radial accuracy on NON-STEM points (`p90_non_stem`) instead of raw `p75` so a 25-30%
        // protruding stem never pushes the percentile gate inside the stem itself!
        let mut stemmed_circle = false;
        let full_passed = if is_radial {
            (bw.min(bh) / bw.max(bh)) >= 0.85
                && inlier_frac >= 0.80
                && p80 <= (0.052 * r).max(0.60)
                && inlier_octs >= 7
                && max_err <= (0.24 * r).max(2.6)
                && fill_ratio >= 0.82
                && fill_ratio <= 1.12
        } else {
            (bw.min(bh) / bw.max(bh)) >= 0.85
                && inlier_frac >= 0.90
                && p95 <= (0.055 * r).max(0.65)
                && inlier_octs == 8
                && max_err <= (0.14 * r).max(1.4)
                && fill_ratio >= 0.88
                && fill_ratio <= 1.08
        };
        if !full_passed && !is_radial && !has_inward_outlier && !out_angles.is_empty() {
            // Compute minimal circular angular span containing all outward outliers
            out_angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut max_gap = 0.0f64;
            for k in 0..out_angles.len() {
                let a = out_angles[k];
                let b = if k + 1 < out_angles.len() {
                    out_angles[k + 1]
                } else {
                    out_angles[0] + 2.0 * std::f64::consts::PI
                };
                if b - a > max_gap {
                    max_gap = b - a;
                }
            }
            let out_span = (2.0 * std::f64::consts::PI - max_gap).max(0.0);
            if inlier_frac >= 0.65
                && inlier_octs >= 7
                && p90_non_stem <= (0.058 * r).max(0.55)
                && out_span <= 1.15 // <= 66 deg outward stem sector
                && fill_ratio >= 0.88
                && fill_ratio <= 1.38
            {
                stemmed_circle = true;
            }
        }
        if !full_passed && !stemmed_circle {
            continue;
        }

        // 2 continuous photometric Gauss-Newton refinement steps on (cx, cy, r) against orig_rgb
        let (cx0, cy0, r0) = (cx, cy, r);
        for _gn in 0..2 {
            let mut ata = [[0.0f64; 3]; 3];
            let mut atb = [0.0f64; 3];
            let mut n_obs = 0usize;
            for cr in &outer.chains {
                let cid = cr.chain_id;
                let other = if cr.forward { chain_sides[cid].0 } else { chain_sides[cid].1 };
                let Some(other_rid) = other else {
                    continue;
                };
                for &s in &fitted[cid].segs {
                    let est = seg_start(s).dist(seg_end(s));
                    let steps = (est / 1.0).ceil().clamp(2.0, 14.0) as usize;
                    for k in 0..steps {
                        let t = (k as f64 + 0.5) / (steps as f64);
                        let p = match s {
                            PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                        };
                        let dx = p.x - cx;
                        let dy = p.y - cy;
                        let d = (dx * dx + dy * dy).sqrt();
                        if d < 1.0 || (d - r).abs() > inlier_tol * 1.35 {
                            continue;
                        }
                        let n_out = Pt { x: dx / d, y: dy / d };
                        let q = Pt { x: cx + r * n_out.x, y: cy + r * n_out.y };
                        let c_in = eval_paint_at(
                            &reg.paint,
                            q.x - 1.2 * n_out.x,
                            q.y - 1.2 * n_out.y,
                        );
                        let c_out = eval_paint_at(
                            &seg_res.regions[other_rid].paint,
                            q.x + 1.2 * n_out.x,
                            q.y + 1.2 * n_out.y,
                        );
                        if let Some((dd, conf, _)) = photometric_normal_step(img, q, n_out, c_in, c_out) {
                            let j = [n_out.x, n_out.y, 1.0];
                            for row in 0..3 {
                                atb[row] += conf * j[row] * dd;
                                for col in 0..3 {
                                    ata[row][col] += conf * j[row] * j[col];
                                }
                            }
                            n_obs += 1;
                        }
                    }
                }
            }
            if n_obs < 10 {
                break;
            }
            for d in 0..3 {
                ata[d][d] += 2.0;
            }
            if let Some(delta) = solve_3x3(ata, atb) {
                let ncx = (cx + 0.65 * delta[0]).clamp(cx0 - 0.65, cx0 + 0.65);
                let ncy = (cy + 0.65 * delta[1]).clamp(cy0 - 0.65, cy0 + 0.65);
                let nr = (r + 0.65 * delta[2]).clamp((r0 - 0.65).max(3.5), r0 + 0.65);
                cx = ncx;
                cy = ncy;
                r = nr;
            } else {
                break;
            }
        }

        // Determine which chains belong to the circle rim (all chains for full circles;
        // for stemmed circles, classify each chain as full on-circle arc OR mixed arc+stem+arc,
        // projecting circle endpoints & emitting exact Kappa arcs while keeping protruding stems intact!).
        let chain_tol = (0.075 * r).max(0.85);
        let seg_on_circle = |s: PrimitiveSeg| -> bool {
            for k in 0..=4 {
                let t = k as f64 / 4.0;
                let p = match s {
                    PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                };
                if (((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt() - r).abs() > chain_tol {
                    return false;
                }
            }
            true
        };
        let mut target_chains: Vec<(&crate::topology::ChainRef, bool)> = Vec::with_capacity(outer.chains.len());
        if stemmed_circle {
            let mut full_arc_cnt = 0usize;
            for cr in &outer.chains {
                let segs = &fitted[cr.chain_id].segs;
                let all_on = segs.iter().all(|&s| seg_on_circle(s));
                if all_on {
                    full_arc_cnt += 1;
                    target_chains.push((cr, true));
                } else if segs.len() >= 3 && (seg_on_circle(segs[0]) || seg_on_circle(*segs.last().unwrap())) {
                    // Mixed chain: leading/trailing circular arcs flanking a protruding stem!
                    target_chains.push((cr, false));
                }
            }
            if full_arc_cnt == 0 {
                continue;
            }
        } else {
            for cr in &outer.chains {
                target_chains.push((cr, true));
            }
        }

        // Project all target circular-arc junctions radially onto `(cx, cy, r)` (bail if any junction is
        // pinned or exceeds move tolerance -> 100% crack-free planar guarantee!)
        let max_j_move = if is_radial { 2.2 } else { 1.4 };
        let mut j_targets: BTreeMap<usize, Pt> = BTreeMap::new();
        let mut can_proj = true;
        for &(cr, _) in &target_chains {
            let cid = cr.chain_id;
            let Some((j0, j1)) = jgraph.chain_endpoints[cid] else {
                can_proj = false;
                break;
            };
            for jid in [j0, j1] {
                if j_targets.contains_key(&jid) {
                    continue;
                }
                if jgraph.pinned[jid] {
                    can_proj = false;
                    break;
                }
                let p = jgraph.pos[jid];
                let v = Pt { x: p.x - cx, y: p.y - cy };
                let vn = v.norm();
                if vn < 1.0 {
                    can_proj = false;
                    break;
                }
                let proj = Pt {
                    x: cx + r * (v.x / vn),
                    y: cy + r * (v.y / vn),
                };
                if proj.dist(jgraph.orig[jid]) > max_j_move {
                    can_proj = false;
                    break;
                }
                j_targets.insert(jid, proj);
            }
            if !can_proj {
                break;
            }
        }
        if !can_proj {
            continue;
        }

        // Pre-validate every target chain's emitted circular arc(s) BEFORE mutating `jgraph` or `fitted`!
        let mut new_chain_segs: Vec<(usize, Vec<PrimitiveSeg>)> = Vec::with_capacity(target_chains.len());
        let mut all_arcs_ok = true;
        for &(cr, is_full_arc) in &target_chains {
            let cid = cr.chain_id;
            let (j0, j1) = jgraph.chain_endpoints[cid].unwrap();
            let p_start = j_targets[&j0];
            let p_end = j_targets[&j1];
            let segs = &fitted[cid].segs;
            if is_full_arc {
                let (orig_mid, orig_arc_len) = chain_midpoint_and_len(segs);
                let orig_cw = chain_signed_sweep(segs, cx, cy) >= 0.0;
                if let Some(arc_segs) =
                    emit_circle_chain_arcs(cx, cy, r, p_start, p_end, orig_cw, orig_mid, orig_arc_len)
                {
                    new_chain_segs.push((cid, arc_segs));
                } else {
                    all_arcs_ok = false;
                    break;
                }
            } else {
                // Mixed stem chain: replace contiguous leading & trailing on-circle runs with exact Kappa arcs
                let n = segs.len();
                let mut lead = 0usize;
                while lead < n && seg_on_circle(segs[lead]) {
                    lead += 1;
                }
                let mut trail = n;
                while trail > lead && seg_on_circle(segs[trail - 1]) {
                    trail -= 1;
                }
                let mut built: Vec<PrimitiveSeg> = Vec::with_capacity(n);
                if lead > 0 {
                    let s_end = seg_end(segs[lead - 1]);
                    let v_e = Pt { x: s_end.x - cx, y: s_end.y - cy };
                    let p_e = if v_e.norm() > 1.0 {
                        Pt { x: cx + r * v_e.x / v_e.norm(), y: cy + r * v_e.y / v_e.norm() }
                    } else {
                        s_end
                    };
                    let (om, oal) = chain_midpoint_and_len(&segs[..lead]);
                    let orig_cw = chain_signed_sweep(&segs[..lead], cx, cy) >= 0.0;
                    if let Some(mut arcs) =
                        emit_circle_chain_arcs(cx, cy, r, p_start, p_e, orig_cw, om, oal)
                    {
                        built.append(&mut arcs);
                    } else {
                        all_arcs_ok = false;
                        break;
                    }
                    // Keep stem connected bit-exact to `p_e`
                    for k in lead..trail {
                        let mut s = segs[k];
                        if k == lead {
                            match &mut s {
                                PrimitiveSeg::Line { p0, .. } | PrimitiveSeg::Cubic { p0, .. } => *p0 = p_e,
                            }
                        }
                        built.push(s);
                    }
                } else {
                    for k in 0..trail {
                        built.push(segs[k]);
                    }
                }
                if trail < n {
                    let s_st = seg_start(segs[trail]);
                    let v_s = Pt { x: s_st.x - cx, y: s_st.y - cy };
                    let p_s = if v_s.norm() > 1.0 {
                        Pt { x: cx + r * v_s.x / v_s.norm(), y: cy + r * v_s.y / v_s.norm() }
                    } else {
                        s_st
                    };
                    // Sync preceding stem segment's end to `p_s` bit-exact
                    if let Some(prev_s) = built.last_mut() {
                        match prev_s {
                            PrimitiveSeg::Line { p1, .. } => *p1 = p_s,
                            PrimitiveSeg::Cubic { p3, .. } => *p3 = p_s,
                        }
                    }
                    let (om, oal) = chain_midpoint_and_len(&segs[trail..]);
                    let orig_cw = chain_signed_sweep(&segs[trail..], cx, cy) >= 0.0;
                    if let Some(mut arcs) =
                        emit_circle_chain_arcs(cx, cy, r, p_s, p_end, orig_cw, om, oal)
                    {
                        built.append(&mut arcs);
                    } else {
                        all_arcs_ok = false;
                        break;
                    }
                }
                new_chain_segs.push((cid, built));
            }
        }
        if !all_arcs_ok {
            continue;
        }

        // Commit junction projections, sync transverse chains (`seam = 0`), emit exact arcs & lock!
        for (jid, proj) in j_targets {
            jgraph.pos[jid] = proj;
            jgraph.pinned[jid] = true;
        }
        jgraph.sync_to_chains(fitted);
        for (cid, arc_segs) in new_chain_segs {
            fitted[cid].segs = arc_segs;
            fitted[cid].circle_fit = None;
            fitted[cid].ellipse_fit = None;
            fitted[cid].rect_fit = None;
            locked_chains[cid] = true;
        }
    }
}

/// Probe a chain outward from one of its endpoints `(cid, is_start)` at arc distance `target_d`.
/// Returns `(probe_pt, tangent_pointing_back_toward_endpoint, total_chain_chord)`.
fn probe_chain_from_end(
    segs: &[PrimitiveSeg],
    is_start: bool,
    target_d: f64,
) -> Option<(Pt, Pt, f64)> {
    if segs.is_empty() {
        return None;
    }
    let p_end0 = if is_start {
        seg_start(segs[0])
    } else {
        seg_end(*segs.last().unwrap())
    };
    let p_other = if is_start {
        seg_end(*segs.last().unwrap())
    } else {
        seg_start(segs[0])
    };
    let tot_chord = p_end0.dist(p_other);
    let mut acc = 0.0f64;
    let n = segs.len();
    for step_i in 0..n {
        let raw_s = if is_start { segs[step_i] } else { segs[n - 1 - step_i] };
        let s = if is_start { raw_s } else { raw_s.reversed() };
        let slen = seg_start(s).dist(seg_end(s));
        if slen < 1e-4 {
            continue;
        }
        if acc + slen >= target_d || step_i + 1 == n {
            let rem = (target_d - acc).clamp(0.0, slen);
            let t = (rem / slen).clamp(0.12, 1.0);
            let (q, t_back) = match s {
                PrimitiveSeg::Line { p0, p1 } => {
                    (p0.add(p1.sub(p0).scale(t)), p0.sub(p1).scale(1.0 / slen))
                }
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                    let q = eval_cubic(p0, c1, c2, p3, t);
                    let d = eval_cubic_deriv(p0, c1, c2, p3, t);
                    let dn = d.norm();
                    let tb = if dn > 1e-5 {
                        d.scale(-1.0 / dn)
                    } else {
                        p0.sub(p3).scale(1.0 / slen)
                    };
                    (q, tb)
                }
            };
            return Some((q, t_back, tot_chord));
        }
        acc += slen;
    }
    None
}

/// V15 Modular Optimization Flags: 6 independent toggleable sub-modules + V16 candidate hook.
/// V15 default matches the proven clean baseline (all sphere/seam/hook/sliver wins ON,
/// broad global wall-fairing OFF by default for ablation & V16 local candidate competition).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizeFlags {
    /// 1. Grazing `< 1.35px` micro-stub bridge across deg-3 junctions
    pub micro_stub_bridge: bool,
    /// 2. T-junction vertex position fairing along bright slender interior ribbons
    pub tjunc_pos_fair: bool,
    /// 3. Continuous single-wall polynomial cubic fit across consecutive T-junctions
    pub ribbon_wall_fit: bool,
    /// 4. Cross-T-junction handle-only G1 tangent alignment (`align_cross_junction_g1`)
    pub tangent_align: bool,
    /// 5. Safe short-arc oversized Bezier handle clamp (`chord <= 16px, len > 0.52*chord`)
    pub handle_clamp: bool,
    /// 6. Curvature regularization pass on smooth multi-segment open cubic chains
    pub curvature_opt: bool,
    /// V16 hook: Local forward-render pixel-coverage candidate competition & auto-rollback
    pub candidate_compete: bool,
    /// V30.2 High-Tension Illustrator master curve reconstruction mode
    pub v30_mode: crate::master_curve_v30::V30Mode,
    /// V37A broken glass rim / vessel highlight-bridged fairing mode
    pub v37a_mode: crate::stroke::V37aMode,
}

impl OptimizeFlags {
    pub fn v15_default() -> Self {
        Self {
            micro_stub_bridge: false,
            tjunc_pos_fair: false,
            ribbon_wall_fit: false,
            tangent_align: true,
            handle_clamp: false,
            curvature_opt: false,
            candidate_compete: false,
            v30_mode: crate::master_curve_v30::V30Mode::Off,
            v37a_mode: crate::stroke::V37aMode::Off,
        }
    }

    pub fn v17_default() -> Self {
        Self {
            ribbon_wall_fit: true,
            candidate_compete: true,
            ..Self::v15_default()
        }
    }
}

impl Default for OptimizeFlags {
    fn default() -> Self {
        Self::v17_default()
    }
}

/// Helper: identify slender multi-T-junction bright interior ribbons (`w_avg <= 6.2px`, `diag/w >= 4.2`,
/// outer loop split by `>= 5` chains, non-border Solid region).
pub(crate) fn identify_slender_ribbons(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg_res: &SegmentationResult,
    scale: f64,
) -> Vec<bool> {
    let scale2 = (scale * scale).max(1.0);
    let mut is_slender_ribbon = vec![false; seg_res.regions.len()];
    for face in &graph.faces {
        let rid = face.region_id;
        let reg = &seg_res.regions[rid];
        if reg.touches_border || !matches!(reg.paint, crate::segment::Paint::Solid(_)) {
            continue;
        }
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if outer.chains.len() < 5 {
            continue;
        }
        let mut perim = 0.0f64;
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for cr in &outer.chains {
            for &s in &fitted[cr.chain_id].segs {
                let p0 = seg_start(s);
                let p1 = seg_end(s);
                perim += p0.dist(p1);
                x0 = x0.min(p0.x).min(p1.x);
                y0 = y0.min(p0.y).min(p1.y);
                x1 = x1.max(p0.x).max(p1.x);
                y1 = y1.max(p0.y).max(p1.y);
            }
        }
        if perim < 24.0 {
            continue;
        }
        let area_1x = (reg.area as f64) / scale2;
        let w_avg = 2.0 * area_1x / perim;
        let diag = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        if area_1x >= 20.0 && area_1x <= 700.0 && w_avg >= 1.0 && w_avg <= 6.2 && diag >= 16.0 && diag / w_avg >= 4.2 {
            is_slender_ribbon[rid] = true;
        }
    }
    is_slender_ribbon
}

/// V15 Module 1 (`micro_stub_bridge`): Bridge `< 1.35px` grazing-halo or ribbon micro-stubs
/// between two deg-3 junctions onto the clean through-chord (`seam = 0`).
fn bridge_grazing_micro_stubs(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    is_slender_ribbon: &[bool],
) -> Vec<bool> {
    let is_free_chain = |cid: usize, fitted: &[FittedChain]| -> bool {
        !locked_chains.get(cid).copied().unwrap_or(false)
            && !graph.chains[cid].closed
            && fitted[cid].circle_fit.is_none()
            && fitted[cid].ellipse_fit.is_none()
            && fitted[cid].rect_fit.is_none()
            && !fitted[cid].segs.is_empty()
    };
    let is_free_deg3_j = |jid: usize, jgraph: &JunctionGraph, fitted: &[FittedChain]| -> bool {
        !jgraph.pinned[jid]
            && jgraph.incident[jid].len() == 3
            && jgraph.incident[jid].iter().all(|&(cid, _)| is_free_chain(cid, fitted))
    };
    let lum_at = |rid: usize, p: Pt| -> f64 {
        let c = eval_paint_at(&seg_res.regions[rid].paint, p.x, p.y);
        0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    };

    let mut faired_j = vec![false; jgraph.pos.len()];
    let mut bridged_cids: Vec<(usize, usize, usize, Pt, Pt)> = Vec::new();
    for cid_m in 0..graph.chains.len() {
        if !is_free_chain(cid_m, fitted) {
            continue;
        }
        let Some((j1, j2)) = jgraph.chain_endpoints[cid_m] else {
            continue;
        };
        if j1 == j2 || !is_free_deg3_j(j1, jgraph, fitted) || !is_free_deg3_j(j2, jgraph, fitted) {
            continue;
        }
        let p1 = jgraph.pos[j1];
        let p2 = jgraph.pos[j2];
        let stub_len = p1.dist(p2);
        if stub_len < 1e-4 || stub_len >= 1.35 {
            continue;
        }
        let (ml, mr) = chain_sides[cid_m];
        let mid_pt = p1.add(p2).scale(0.5);

        let inc1: Vec<(usize, bool)> = jgraph.incident[j1]
            .iter()
            .copied()
            .filter(|&(c, _)| c != cid_m)
            .collect();
        let inc2: Vec<(usize, bool)> = jgraph.incident[j2]
            .iter()
            .copied()
            .filter(|&(c, _)| c != cid_m)
            .collect();
        if inc1.len() != 2 || inc2.len() != 2 {
            continue;
        }

        let mut best_bridge: Option<(f64, Pt, Pt)> = None;
        for &(ca, sa) in &inc1 {
            let (al, ar) = if sa { chain_sides[ca] } else { (chain_sides[ca].1, chain_sides[ca].0) };
            for &(cb, sb) in &inc2 {
                if ca == cb {
                    continue;
                }
                let (bl, br) = if sb { chain_sides[cb] } else { (chain_sides[cb].1, chain_sides[cb].0) };
                let side_match = if let (Some(r_com), Some(oa), Some(om), Some(ob)) = (ml, al, mr, br) {
                    if ar == Some(r_com) && bl == Some(r_com) {
                        Some((r_com, oa, om, ob))
                    } else {
                        None
                    }
                } else {
                    None
                }
                .or_else(|| {
                    if let (Some(r_com), Some(oa), Some(om), Some(ob)) = (mr, ar, ml, bl) {
                        if al == Some(r_com) && br == Some(r_com) {
                            Some((r_com, oa, om, ob))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                });
                let Some((r_com, oa, om, ob)) = side_match else {
                    continue;
                };
                let d_out = region_rgb_dist(seg_res, r_com, oa, mid_pt)
                    .min(region_rgb_dist(seg_res, r_com, om, mid_pt))
                    .min(region_rgb_dist(seg_res, r_com, ob, mid_pt));
                let d_in = region_rgb_dist(seg_res, oa, om, mid_pt)
                    .max(region_rgb_dist(seg_res, ob, om, mid_pt));
                let contrast_ok = d_out > 50.0 && d_out > 1.35 * d_in && d_in < 65.0;
                let ribbon_ok = if is_slender_ribbon[r_com]
                    && !seg_res.regions[oa].touches_border
                    && !seg_res.regions[om].touches_border
                    && !seg_res.regions[ob].touches_border
                {
                    let lc = lum_at(r_com, mid_pt);
                    let la = lum_at(oa, mid_pt);
                    let lm = lum_at(om, mid_pt);
                    let lb = lum_at(ob, mid_pt);
                    let d_max = region_rgb_dist(seg_res, r_com, oa, mid_pt)
                        .max(region_rgb_dist(seg_res, r_com, om, mid_pt))
                        .max(region_rgb_dist(seg_res, r_com, ob, mid_pt));
                    lc >= 135.0 && lc > la.max(lm).max(lb) + 12.0 && d_max <= 260.0
                } else {
                    false
                };
                if !contrast_ok && !ribbon_ok {
                    continue;
                }
                let Some((pa, ta_to_j1, _)) = probe_chain_from_end(&fitted[ca].segs, sa, 4.0) else {
                    continue;
                };
                let Some((pb, tb_to_j2, _)) = probe_chain_from_end(&fitted[cb].segs, sb, 4.0) else {
                    continue;
                };
                let v_ab = pb.sub(pa);
                let l_ab = v_ab.norm();
                if l_ab < 2.4 {
                    continue;
                }
                let u_ab = v_ab.scale(1.0 / l_ab);
                let tb_fwd = tb_to_j2.scale(-1.0);
                let min_dot = if ribbon_ok { 0.45 } else { 0.65 };
                if ta_to_j1.dot(u_ab) <= min_dot || tb_fwd.dot(u_ab) <= min_dot {
                    continue;
                }
                let s1 = (p1.sub(pa).dot(u_ab) / l_ab).clamp(0.15, 0.85);
                let s2 = (p2.sub(pa).dot(u_ab) / l_ab).clamp(0.15, 0.85);
                let c1 = pa.add(v_ab.scale(s1));
                let c2 = pa.add(v_ab.scale(s2));
                let clamp_j = |cand: Pt, orig: Pt| -> Pt {
                    let dv = cand.sub(orig);
                    let dn = dv.norm();
                    if dn > 0.90 { orig.add(dv.scale(0.90 / dn)) } else { cand }
                };
                let np1 = clamp_j(c1, jgraph.orig[j1]);
                let np2 = clamp_j(c2, jgraph.orig[j2]);
                let score = if contrast_ok { d_out - d_in } else { d_out + 10.0 };
                if best_bridge.map_or(true, |(bs, _, _)| score > bs) {
                    best_bridge = Some((score, np1, np2));
                }
            }
        }
        if let Some((_, np1, np2)) = best_bridge {
            bridged_cids.push((cid_m, j1, j2, np1, np2));
        }
    }
    if !bridged_cids.is_empty() {
        for &(cid_m, j1, j2, np1, np2) in &bridged_cids {
            jgraph.pos[j1] = np1;
            jgraph.pos[j2] = np2;
            faired_j[j1] = true;
            faired_j[j2] = true;
            fitted[cid_m].segs = vec![PrimitiveSeg::Line { p0: np1, p1: np2 }];
        }
        jgraph.sync_to_chains(fitted);
    }
    faired_j
}

/// V15 Module 2 (`tjunc_pos_fair`): Zero-shrinkage Taubin (`+0.58/-0.55`) T-junction position
/// fairing strictly along bright non-border interior slender highlight ribbons (`seam = 0`).
fn fair_ribbon_tjunc_positions(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    is_slender_ribbon: &[bool],
) {
    let is_free_chain = |cid: usize, fitted: &[FittedChain]| -> bool {
        !locked_chains.get(cid).copied().unwrap_or(false)
            && !graph.chains[cid].closed
            && fitted[cid].circle_fit.is_none()
            && fitted[cid].ellipse_fit.is_none()
            && fitted[cid].rect_fit.is_none()
            && !fitted[cid].segs.is_empty()
    };
    let is_free_deg3_j = |jid: usize, jgraph: &JunctionGraph, fitted: &[FittedChain]| -> bool {
        !jgraph.pinned[jid]
            && jgraph.incident[jid].len() == 3
            && jgraph.incident[jid].iter().all(|&(cid, _)| is_free_chain(cid, fitted))
    };
    let lum_at = |rid: usize, p: Pt| -> f64 {
        let c = eval_paint_at(&seg_res.regions[rid].paint, p.x, p.y);
        0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    };

    let num_j = jgraph.pos.len();
    for pass in 0..8 {
        let step_w = if (pass & 1) == 0 { 0.58 } else { -0.55 };
        let mut updates: Vec<(usize, Pt)> = Vec::new();
        for jid in 0..num_j {
            if !is_free_deg3_j(jid, jgraph, fitted) {
                continue;
            }
            let jp = jgraph.pos[jid];
            let inc = &jgraph.incident[jid];
            struct WallArm {
                p_probe: Pt,
                v_macro: Pt,
                left_out: Option<usize>,
                right_out: Option<usize>,
            }
            let mut arms: Vec<WallArm> = Vec::with_capacity(3);
            let mut ok_arms = true;
            for &(cid, is_start) in inc {
                let Some((mut p_probe, _, tot_chord)) =
                    probe_chain_from_end(&fitted[cid].segs, is_start, 5.5)
                else {
                    ok_arms = false;
                    break;
                };
                if tot_chord > 0.45 && tot_chord < 8.0 {
                    if let Some((ja, jb)) = jgraph.chain_endpoints[cid] {
                        let j_oth = if is_start { jb } else { ja };
                        p_probe = jgraph.pos[j_oth];
                    }
                }
                let mv = p_probe.sub(jp);
                if mv.norm() < 0.45 {
                    ok_arms = false;
                    break;
                }
                let (left_out, right_out) = if is_start {
                    chain_sides[cid]
                } else {
                    (chain_sides[cid].1, chain_sides[cid].0)
                };
                arms.push(WallArm {
                    p_probe,
                    v_macro: mv.normalize(),
                    left_out,
                    right_out,
                });
            }
            if !ok_arms || arms.len() != 3 {
                continue;
            }
            let mut best_pair: Option<(usize, usize, f64)> = None;
            for ia in 0..3 {
                for ib in (ia + 1)..3 {
                    let dot_macro = arms[ia].v_macro.dot(arms[ib].v_macro);
                    if dot_macro >= -0.62 {
                        continue;
                    }
                    let shared = if arms[ia].left_out.is_some()
                        && arms[ia].left_out == arms[ib].right_out
                    {
                        Some((arms[ia].left_out.unwrap(), arms[ia].right_out, arms[ib].left_out))
                    } else if arms[ia].right_out.is_some()
                        && arms[ia].right_out == arms[ib].left_out
                    {
                        Some((arms[ia].right_out.unwrap(), arms[ia].left_out, arms[ib].right_out))
                    } else {
                        None
                    };
                    let Some((r_com, Some(r1), Some(r2))) = shared else {
                        continue;
                    };
                    if !is_slender_ribbon[r_com]
                        || seg_res.regions[r1].touches_border
                        || seg_res.regions[r2].touches_border
                    {
                        continue;
                    }
                    let lc = lum_at(r_com, jp);
                    let l1 = lum_at(r1, jp);
                    let l2 = lum_at(r2, jp);
                    let d_max = region_rgb_dist(seg_res, r_com, r1, jp)
                        .max(region_rgb_dist(seg_res, r_com, r2, jp));
                    if !(lc >= 135.0 && lc > l1.max(l2) + 12.0 && d_max <= 260.0) {
                        continue;
                    }
                    let sc = -dot_macro;
                    if best_pair.map_or(true, |(_, _, bs)| sc > bs) {
                        best_pair = Some((ia, ib, sc));
                    }
                }
            }
            let Some((ia, ib, _)) = best_pair else {
                continue;
            };
            let pa = arms[ia].p_probe;
            let pb = arms[ib].p_probe;
            let lv = pb.sub(pa);
            let l_ab = lv.norm();
            let da = pa.dist(jp);
            let db = pb.dist(jp);
            if l_ab < 1.8 || da < 0.4 || db < 0.4 {
                continue;
            }
            let u_wall = lv.scale(1.0 / l_ab);
            let n_wall = Pt { x: -u_wall.y, y: u_wall.x };
            let s = (da / (da + db)).clamp(0.15, 0.85);
            let target = pa.add(lv.scale(s));
            let shift_n = target.sub(jp).dot(n_wall);
            let cand = jp.add(n_wall.scale(step_w * shift_n));
            let dv = cand.sub(jgraph.orig[jid]);
            let dn = dv.norm();
            let clamped = if dn > 1.05 {
                jgraph.orig[jid].add(dv.scale(1.05 / dn))
            } else {
                cand
            };
            updates.push((jid, clamped));
        }
        if updates.is_empty() {
            break;
        }
        for (jid, pos) in updates {
            jgraph.pos[jid] = pos;
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// V15 Module 3 (`ribbon_wall_fit`): Continuous Single-Wall Polynomial Cubic Fit across
/// consecutive deg-3 T-junctions on slender bright interior ribbons (generalizing Codex's
/// `ribbon/geometry_probe.py`: fits `f(t) = c0*t(1-t) + c1*t(1-t)(2t-1)` perpendicular to the
/// wall chord `a -> b`, fixes terminal endpoints, re-parameterizes every sub-chain with exact
/// Hermite derivatives -> `~0°` internal join angles & 100% bit-exact `seam = 0`!).
pub(crate) fn fit_single_wall_cubic_poly(
    wall_cids: &[(usize, bool)], // (chain_id, forward_along_wall)
    fitted: &[FittedChain],
    jgraph: &JunctionGraph,
) -> Option<(Vec<(usize, Pt)>, Vec<(usize, Vec<PrimitiveSeg>)>)> {
    if wall_cids.len() < 2 {
        return None;
    }
    let first_end = jgraph.chain_endpoints[wall_cids[0].0]?;
    let last_end = jgraph.chain_endpoints[wall_cids[wall_cids.len() - 1].0]?;
    let j_start = if wall_cids[0].1 { first_end.0 } else { first_end.1 };
    let j_end = if wall_cids[wall_cids.len() - 1].1 { last_end.1 } else { last_end.0 };
    let pa = jgraph.pos[j_start];
    let pb = jgraph.pos[j_end];
    let chord_v = pb.sub(pa);
    let length = chord_v.norm();
    if length < 6.0 {
        return None;
    }
    let axis = chord_v.scale(1.0 / length);
    let normal = Pt { x: -axis.y, y: axis.x };

    // Collect dense samples along all chains of this wall and verify monotonic u in [0, 1]
    let mut u_vals: Vec<f64> = Vec::new();
    let mut b_vals: Vec<f64> = Vec::new();
    let mut chain_j_u: Vec<(usize, bool, usize, usize, f64, f64)> = Vec::with_capacity(wall_cids.len());
    let mut prev_u = -0.02f64;
    for &(cid, fwd) in wall_cids {
        let (ja, jb) = jgraph.chain_endpoints[cid]?;
        let (j0, j1) = if fwd { (ja, jb) } else { (jb, ja) };
        let u0 = jgraph.pos[j0].sub(pa).dot(axis) / length;
        let u1 = jgraph.pos[j1].sub(pa).dot(axis) / length;
        if u1 <= u0 + 1e-4 || u0 < prev_u - 0.03 || u1 > 1.03 {
            return None;
        }
        prev_u = u1;
        chain_j_u.push((cid, fwd, j0, j1, u0.clamp(0.0, 1.0), u1.clamp(0.0, 1.0)));

        let segs = &fitted[cid].segs;
        let iter_segs: Vec<PrimitiveSeg> = if fwd {
            segs.clone()
        } else {
            segs.iter().rev().map(|s| s.reversed()).collect()
        };
        for s in iter_segs {
            let sl = seg_start(s).dist(seg_end(s));
            let n = ((sl * 8.0).ceil() as usize).clamp(6, 40);
            for k in 0..=n {
                let t = k as f64 / n as f64;
                let q = match s {
                    PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                };
                let rel = q.sub(pa);
                let u = (rel.dot(axis) / length).clamp(0.0, 1.0);
                let bv = rel.dot(normal);
                u_vals.push(u);
                b_vals.push(bv);
            }
        }
    }
    if u_vals.len() < 8 {
        return None;
    }

    // 2x2 least-squares fit of f(t) = c0 * t*(1-t) + c1 * t*(1-t)*(2t-1)
    let mut a00 = 1e-6f64;
    let mut a01 = 0.0f64;
    let mut a11 = 1e-6f64;
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    for (&u, &bv) in u_vals.iter().zip(b_vals.iter()) {
        let phi0 = u * (1.0 - u);
        let phi1 = phi0 * (2.0 * u - 1.0);
        a00 += phi0 * phi0;
        a01 += phi0 * phi1;
        a11 += phi1 * phi1;
        r0 += phi0 * bv;
        r1 += phi1 * bv;
    }
    let det = a00 * a11 - a01 * a01;
    if det.abs() < 1e-10 {
        return None;
    }
    let c0 = (a11 * r0 - a01 * r1) / det;
    let c1 = (-a01 * r0 + a00 * r1) / det;

    let f_val = |t: f64| -> f64 { c0 * t * (1.0 - t) + c1 * t * (1.0 - t) * (2.0 * t - 1.0) };
    let df_val = |t: f64| -> f64 { c0 * (1.0 - 2.0 * t) + c1 * (-6.0 * t * t + 6.0 * t - 1.0) };
    let eval_pt = |t: f64| -> Pt { pa.add(axis.scale(t * length)).add(normal.scale(f_val(t))) };
    let eval_deriv = |t: f64| -> Pt { axis.scale(length).add(normal.scale(df_val(t))) };

    // Safety check: RMS residual <= 1.25px and max interior vertex shift <= 1.45px
    let mut sse = 0.0f64;
    for (&u, &bv) in u_vals.iter().zip(b_vals.iter()) {
        let e = bv - f_val(u);
        sse += e * e;
    }
    let rms = (sse / u_vals.len() as f64).sqrt();
    if rms > 1.25 {
        return None;
    }

    let mut j_updates: Vec<(usize, Pt)> = Vec::new();
    let mut chain_updates: Vec<(usize, Vec<PrimitiveSeg>)> = Vec::with_capacity(chain_j_u.len());
    for (idx, &(cid, fwd, j0, j1, t0, t1)) in chain_j_u.iter().enumerate() {
        let p0 = if idx == 0 { pa } else { eval_pt(t0) };
        let p3 = if idx + 1 == chain_j_u.len() { pb } else { eval_pt(t1) };
        if idx > 0 {
            if p0.dist(jgraph.orig[j0]) > 1.45 {
                return None;
            }
            j_updates.push((j0, p0));
        }
        let h = (t1 - t0) / 3.0;
        let c1_pt = p0.add(eval_deriv(t0).scale(h));
        let c2_pt = p3.sub(eval_deriv(t1).scale(h));
        let seg = PrimitiveSeg::Cubic {
            p0,
            c1: c1_pt,
            c2: c2_pt,
            p3,
        };
        let emitted = if fwd { seg } else { seg.reversed() };
        chain_updates.push((cid, vec![emitted]));
        let _ = j1;
    }
    Some((j_updates, chain_updates))
}

/// Check if a chain contains a GENUINE sharp interior corner or hairpin ribbon tip
/// (two substantial arms `>= 2.0px` meeting at a turn `> 65 deg`, or a real reversal along the chain).
/// Ignores tiny `< 1.8px` discrete T-junction staircase jogs so continuous ribbon wall fits can
/// remove quantization kinks while preserving genuine sharp tips.
fn chain_has_sharp_interior_turn(segs: &[PrimitiveSeg], max_turn_deg: f64) -> bool {
    if segs.is_empty() {
        return false;
    }
    let cos_lim = max_turn_deg.max(60.0).to_radians().cos();
    // Flatten chain into a coarse polyline (sampling cubics at ~0.5px steps)
    let mut pts: Vec<Pt> = Vec::new();
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                if pts.is_empty() { pts.push(p0); }
                pts.push(p1);
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                if pts.is_empty() { pts.push(p0); }
                let steps = ((p0.dist(p3) * 2.0).ceil() as usize).clamp(4, 16);
                for k in 1..=steps {
                    pts.push(eval_cubic(p0, c1, c2, p3, k as f64 / steps as f64));
                }
            }
        }
    }
    if pts.len() < 3 {
        return false;
    }
    // Arc-length table
    let mut arc = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        arc[i] = arc[i - 1] + pts[i].dist(pts[i - 1]);
    }
    let tot = *arc.last().unwrap();
    if tot < 4.5 {
        return false;
    }
    // Probe turning angle between substantial incoming & outgoing chords (`win = 2.2px`)
    let win = (tot * 0.25).clamp(2.2, 4.5);
    for i in 1..(pts.len() - 1) {
        if arc[i] < 2.0 || tot - arc[i] < 2.0 {
            continue;
        }
        let mut jl = i;
        while jl > 0 && arc[i] - arc[jl] < win {
            jl -= 1;
        }
        let mut jr = i;
        while jr + 1 < pts.len() && arc[jr] - arc[i] < win {
            jr += 1;
        }
        let v1 = pts[i].sub(pts[jl]);
        let v2 = pts[jr].sub(pts[i]);
        if v1.norm() >= 1.8 && v2.norm() >= 1.8 {
            if v1.normalize().dot(v2.normalize()) < cos_lim {
                return true;
            }
        }
    }
    false
}

/// Composite one face onto a row of quarter-pixel sample positions. The ray
/// test uses x < crossing. An intersection on a sample therefore belongs to
/// the span on its right. Compute each crossing once, retaining the original
/// operand order (including the closing edge) and even-odd rule across holes.
fn paint_ribbon_row(
    loops: &[Vec<(f64, f64)>],
    bbox: (f64, f64, f64, f64),
    region: usize,
    xs: &[f64],
    y: f64,
    row: &mut [usize],
    crossings: &mut Vec<f64>,
) {
    if y < bbox.1 || y > bbox.3 {
        return;
    }
    crossings.clear();
    for points in loops {
        let Some(&(mut xj, mut yj)) = points.last() else { continue };
        for &(xi, yi) in points {
            if (yi > y) != (yj > y) {
                let cross = (xj - xi) * (y - yi) / (yj - yi) + xi;
                if !cross.is_nan() {
                    crossings.push(cross);
                }
            }
            (xj, yj) = (xi, yi);
        }
    }
    if crossings.is_empty() {
        return;
    }
    crossings.sort_unstable_by(f64::total_cmp);
    let left = xs.partition_point(|&x| x < bbox.0);
    let mut end = xs.partition_point(|&x| x <= bbox.2);
    let mut inside = false;
    for &cross in crossings.iter().rev() {
        if end <= left {
            return;
        }
        let start = left + xs[left..end].partition_point(|&x| x < cross);
        if inside {
            row[start..end].fill(region);
        }
        end = start;
        inside = !inside;
    }
    if inside && left < end {
        row[left..end].fill(region);
    }
}

/// Fast 4x4 stratified subpixel forward-render scorer over a tight 1x ROI matching
/// `svg_writer.rs` painter's order (outer enclosed area descending, skipping `bg_color` border face).
/// Returns `(pix_mae, edge_mae)` against a 2x2-averaged 1x reference from `img`.
fn ribbon_roi_4x4_score(
    roi: (i32, i32, i32, i32),
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg_res: &SegmentationResult,
    img: &BilinearImage<'_>,
) -> (f64, f64) {
    let w1x = (img.w as f64 / img.scale).floor() as i32;
    let h1x = (img.h as f64 / img.scale).floor() as i32;
    let x0 = roi.0.clamp(0, w1x);
    let y0 = roi.1.clamp(0, h1x);
    let x1 = roi.2.clamp(0, w1x);
    let y1 = roi.3.clamp(0, h1x);
    if x1 <= x0 || y1 <= y0 {
        return (0.0, 0.0);
    }
    let rw = (x1 - x0) as usize;
    let rh = (y1 - y0) as usize;

    // 1. Sample 1x reference RGB & color-gradient edge weight across ROI
    let mut ref_rgb = vec![[0.0f64; 3]; rw * rh];
    let scale_i = img.scale.round().max(1.0) as usize;
    for py in 0..rh {
        let gy = (y0 + py as i32) as usize;
        for px in 0..rw {
            let gx = (x0 + px as i32) as usize;
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            let mut cnt = 0.0f64;
            for sy in 0..scale_i {
                let yy = gy * scale_i + sy;
                if yy >= img.h {
                    continue;
                }
                for sx in 0..scale_i {
                    let xx = gx * scale_i + sx;
                    if xx >= img.w {
                        continue;
                    }
                    let idx = (yy * img.w + xx) * 3;
                    sr += img.rgb[idx] as f64;
                    sg += img.rgb[idx + 1] as f64;
                    sb += img.rgb[idx + 2] as f64;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                ref_rgb[py * rw + px] = [sr / cnt, sg / cnt, sb / cnt];
            }
        }
    }
    let mut is_edge = vec![false; rw * rh];
    for py in 0..rh {
        for px in 0..rw {
            let c = ref_rgb[py * rw + px];
            let mut gmax = 0.0f64;
            if px + 1 < rw {
                let n = ref_rgb[py * rw + px + 1];
                gmax = gmax.max((c[0] - n[0]).abs().max((c[1] - n[1]).abs()).max((c[2] - n[2]).abs()));
            }
            if py + 1 < rh {
                let n = ref_rgb[(py + 1) * rw + px];
                gmax = gmax.max((c[0] - n[0]).abs().max((c[1] - n[1]).abs()).max((c[2] - n[2]).abs()));
            }
            if px > 0 {
                let n = ref_rgb[py * rw + px - 1];
                gmax = gmax.max((c[0] - n[0]).abs().max((c[1] - n[1]).abs()).max((c[2] - n[2]).abs()));
            }
            if py > 0 {
                let n = ref_rgb[(py - 1) * rw + px];
                gmax = gmax.max((c[0] - n[0]).abs().max((c[1] - n[1]).abs()).max((c[2] - n[2]).abs()));
            }
            is_edge[py * rw + px] = gmax >= 18.0;
        }
    }

    // 2. Gather overlapping faces in exact painter's order (outer_area descending, then is_thin, then area)
    struct PolyFace {
        region_id: usize,
        outer_area: f64,
        is_thin: bool,
        area: usize,
        bbox: (f64, f64, f64, f64),
        loops: Vec<Vec<(f64, f64)>>,
    }
    let rx0 = x0 as f64;
    let ry0 = y0 as f64;
    let rx1 = x1 as f64;
    let ry1 = y1 as f64;
    let mut pfaces: Vec<PolyFace> = Vec::new();
    for face in &graph.faces {
        let reg = &seg_res.regions[face.region_id];
        if reg.touches_border {
            if let crate::segment::Paint::Solid(c) = reg.paint {
                if c == seg_res.bg_color {
                    continue;
                }
            }
        }
        // Quick bbox reject using region pixel bbox in 1x coords
        let fx0 = (reg.bbox[0] as f64) / img.scale - 3.0;
        let fy0 = (reg.bbox[1] as f64) / img.scale - 3.0;
        let fx1 = (reg.bbox[2] as f64) / img.scale + 3.0;
        let fy1 = (reg.bbox[3] as f64) / img.scale + 3.0;
        if fx1 < rx0 || fx0 > rx1 || fy1 < ry0 || fy0 > ry1 {
            continue;
        }
        let mut outer_area = 0.0f64;
        let mut loops: Vec<Vec<(f64, f64)>> = Vec::with_capacity(face.loops.len());
        let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for fl in &face.loops {
            if fl.signed_area > outer_area {
                outer_area = fl.signed_area;
            }
            let mut pts: Vec<(f64, f64)> = Vec::new();
            for &cr in &fl.chains {
                let segs = &fitted[cr.chain_id].segs;
                if cr.forward {
                    for &s in segs {
                        match s {
                            PrimitiveSeg::Line { p0, p1 } => {
                                if pts.is_empty() {
                                    pts.push((p0.x, p0.y));
                                }
                                pts.push((p1.x, p1.y));
                            }
                            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                                if pts.is_empty() {
                                    pts.push((p0.x, p0.y));
                                }
                                let steps = ((p0.dist(p3) * 1.5).ceil() as usize).clamp(4, 14);
                                for k in 1..=steps {
                                    let q = eval_cubic(p0, c1, c2, p3, k as f64 / steps as f64);
                                    pts.push((q.x, q.y));
                                }
                            }
                        }
                    }
                } else {
                    for &s in segs.iter().rev() {
                        match s.reversed() {
                            PrimitiveSeg::Line { p0, p1 } => {
                                if pts.is_empty() {
                                    pts.push((p0.x, p0.y));
                                }
                                pts.push((p1.x, p1.y));
                            }
                            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                                if pts.is_empty() {
                                    pts.push((p0.x, p0.y));
                                }
                                let steps = ((p0.dist(p3) * 1.5).ceil() as usize).clamp(4, 14);
                                for k in 1..=steps {
                                    let q = eval_cubic(p0, c1, c2, p3, k as f64 / steps as f64);
                                    pts.push((q.x, q.y));
                                }
                            }
                        }
                    }
                }
            }
            if pts.len() >= 3 {
                for &(px, py) in &pts {
                    if px < bx0 { bx0 = px; }
                    if py < by0 { by0 = py; }
                    if px > bx1 { bx1 = px; }
                    if py > by1 { by1 = py; }
                }
                loops.push(pts);
            }
        }
        if loops.is_empty() || bx1 < rx0 || bx0 > rx1 || by1 < ry0 || by0 > ry1 {
            continue;
        }
        if outer_area <= 0.0 {
            outer_area = reg.area as f64;
        }
        pfaces.push(PolyFace {
            region_id: face.region_id,
            outer_area,
            is_thin: reg.is_thin,
            area: reg.area,
            bbox: (bx0, by0, bx1, by1),
            loops,
        });
    }
    // Paint bottom to top. Later spans overwrite earlier faces.
    pfaces.sort_by(|a, b| {
        b.outer_area
            .partial_cmp(&a.outer_area)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.is_thin.cmp(&b.is_thin).then_with(|| b.area.cmp(&a.area)))
    });

    let bg = [
        seg_res.bg_color.r as f64,
        seg_res.bg_color.g as f64,
        seg_res.bg_color.b as f64,
    ];
    let mut tot_err = 0.0f64;
    let mut edge_err = 0.0f64;
    let mut edge_cnt = 0usize;
    let sub_offs = [0.125f64, 0.375, 0.625, 0.875];
    let xs: Vec<f64> = (0..rw)
        .flat_map(|px| sub_offs.map(|ox| (x0 + px as i32) as f64 + ox))
        .collect();
    let mut rows = vec![usize::MAX; 4 * xs.len()];
    let mut crossings = Vec::new();
    for py in 0..rh {
        let base_y = (y0 + py as i32) as f64;
        rows.fill(usize::MAX);
        for (&oy, row) in sub_offs.iter().zip(rows.chunks_exact_mut(xs.len())) {
            for face in &pfaces {
                paint_ribbon_row(
                    &face.loops, face.bbox, face.region_id, &xs, base_y + oy,
                    row, &mut crossings,
                );
            }
        }
        // Keep the previous pixel/subpixel summation order, including paint
        // evaluation at the original coordinates for non-solid gradients.
        for px in 0..rw {
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            for (iy, &oy) in sub_offs.iter().enumerate() {
                let sy = base_y + oy;
                for ix in (4 * px)..(4 * px + 4) {
                    let region = rows[iy * xs.len() + ix];
                    let col = if region == usize::MAX {
                        bg
                    } else {
                        eval_paint_at(&seg_res.regions[region].paint, xs[ix], sy)
                    };
                    sr += col[0];
                    sg += col[1];
                    sb += col[2];
                }
            }
            let r_pred = sr / 16.0;
            let g_pred = sg / 16.0;
            let b_pred = sb / 16.0;
            let tr = ref_rgb[py * rw + px];
            let err = ((r_pred - tr[0]).abs() + (g_pred - tr[1]).abs() + (b_pred - tr[2]).abs()) / 3.0;
            tot_err += err;
            if is_edge[py * rw + px] {
                edge_err += err;
                edge_cnt += 1;
            }
        }
    }
    let pix_mae = tot_err / ((rw * rh).max(1) as f64);
    let edge_mae = if edge_cnt > 0 {
        edge_err / (edge_cnt as f64)
    } else {
        pix_mae
    };
    (pix_mae, edge_mae)
}

/// Measure total (sum) internal G1 join angle (degrees) across all interior junctions of the given walls.
/// Using the sum (rather than max) ensures single-wall candidates get full credit for eliminating
/// kinks on their own wall even when the opposite wall is left untouched!
fn walls_sum_join_angle_deg(walls: &[Vec<(usize, bool)>], fitted: &[FittedChain]) -> f64 {
    let mut sum_deg = 0.0f64;
    for wall in walls {
        for w in wall.windows(2) {
            let (ca, fa) = w[0];
            let (cb, fb) = w[1];
            if fitted[ca].segs.is_empty() || fitted[cb].segs.is_empty() {
                continue;
            }
            let sa = if fa {
                *fitted[ca].segs.last().unwrap()
            } else {
                fitted[ca].segs[0].reversed()
            };
            let sb = if fb {
                fitted[cb].segs[0]
            } else {
                fitted[cb].segs.last().unwrap().reversed()
            };
            if let (Some(ta), Some(tb)) = (seg_end_tangent(sa), seg_start_tangent(sb)) {
                let deg = ta.dot(tb).clamp(-1.0, 1.0).acos().to_degrees();
                if deg > 3.0 {
                    sum_deg += deg;
                }
            }
        }
    }
    sum_deg
}

/// Verify no incident wall-touching loop has inverted area sign or collapsed to zero area.
fn verify_ribbon_loop_areas(
    touched_regions: &[usize],
    orig_areas: &[(usize, f64)],
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
) -> bool {
    let loop_area = |chains: &[crate::topology::ChainRef]| -> f64 {
        let mut pts: Vec<Pt> = Vec::new();
        for &cr in chains {
            let segs = &fitted[cr.chain_id].segs;
            if cr.forward {
                for &s in segs {
                    let p0 = seg_start(s);
                    if !p0.x.is_finite() || !p0.y.is_finite() {
                        return 0.0;
                    }
                    pts.push(p0);
                    if let PrimitiveSeg::Cubic { p0: a, c1, c2, p3 } = s {
                        if !c1.x.is_finite() || !c1.y.is_finite() || !c2.x.is_finite() || !c2.y.is_finite() {
                            return 0.0;
                        }
                        pts.push(eval_cubic(a, c1, c2, p3, 0.5));
                    }
                }
            } else {
                for &s in segs.iter().rev() {
                    let sr = s.reversed();
                    let p0 = seg_start(sr);
                    if !p0.x.is_finite() || !p0.y.is_finite() {
                        return 0.0;
                    }
                    pts.push(p0);
                    if let PrimitiveSeg::Cubic { p0: a, c1, c2, p3 } = sr {
                        if !c1.x.is_finite() || !c1.y.is_finite() || !c2.x.is_finite() || !c2.y.is_finite() {
                            return 0.0;
                        }
                        pts.push(eval_cubic(a, c1, c2, p3, 0.5));
                    }
                }
            }
        }
        if pts.len() < 3 {
            return 0.0;
        }
        let mut a2 = 0.0f64;
        for i in 0..pts.len() {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % pts.len()];
            a2 += p0.x * p1.y - p1.x * p0.y;
        }
        0.5 * a2
    };
    for &(fi, oa) in orig_areas {
        if let Some(outer) = graph.faces[fi]
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        {
            let na = loop_area(&outer.chains);
            if !na.is_finite() || na <= 0.25 || (oa > 1.0 && na < oa * 0.45) {
                return false;
            }
        }
    }
    let _ = touched_regions;
    true
}

/// Sample a continuous wall run `(wall_cids)` as `(u, normal_offset)` relative to `(pa, axis, normal)`.
fn sample_wall_in_frame(
    wall_cids: &[(usize, bool)],
    fitted: &[FittedChain],
    jgraph: &JunctionGraph,
    pa: Pt,
    axis: Pt,
    normal: Pt,
    length: f64,
) -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, bool, usize, usize, f64, f64)>)> {
    let mut u_vals = Vec::new();
    let mut b_vals = Vec::new();
    let mut chain_j_u = Vec::with_capacity(wall_cids.len());
    let mut prev_u = -0.05f64;
    for &(cid, fwd) in wall_cids {
        let (ja, jb) = jgraph.chain_endpoints[cid]?;
        let (j0, j1) = if fwd { (ja, jb) } else { (jb, ja) };
        let u0 = jgraph.pos[j0].sub(pa).dot(axis) / length;
        let u1 = jgraph.pos[j1].sub(pa).dot(axis) / length;
        if u1 <= u0 + 1e-4 || u0 < prev_u - 0.05 || u1 > 1.05 {
            return None;
        }
        prev_u = u1;
        chain_j_u.push((cid, fwd, j0, j1, u0.clamp(0.0, 1.0), u1.clamp(0.0, 1.0)));
        let segs = &fitted[cid].segs;
        let iter_segs: Vec<PrimitiveSeg> = if fwd {
            segs.clone()
        } else {
            segs.iter().rev().map(|s| s.reversed()).collect()
        };
        for s in iter_segs {
            let sl = seg_start(s).dist(seg_end(s));
            let n = ((sl * 6.0).ceil() as usize).clamp(4, 28);
            for k in 0..=n {
                let t = k as f64 / n as f64;
                let q = match s {
                    PrimitiveSeg::Line { p0, p1 } => p0.add(p1.sub(p0).scale(t)),
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => eval_cubic(p0, c1, c2, p3, t),
                };
                let rel = q.sub(pa);
                let u = (rel.dot(axis) / length).clamp(0.0, 1.0);
                let bv = rel.dot(normal);
                u_vals.push(u);
                b_vals.push(bv);
            }
        }
    }
    Some((u_vals, b_vals, chain_j_u))
}

/// Evaluate ribbon width coefficient of variation across two opposing walls in a shared frame.
fn ribbon_width_cv(
    w_up: &[(usize, bool)],
    w_lo: &[(usize, bool)],
    fitted: &[FittedChain],
    jgraph: &JunctionGraph,
) -> Option<f64> {
    let f0 = jgraph.chain_endpoints[w_up[0].0]?;
    let f1 = jgraph.chain_endpoints[w_up[w_up.len() - 1].0]?;
    let pa = jgraph.pos[if w_up[0].1 { f0.0 } else { f0.1 }];
    let pb = jgraph.pos[if w_up[w_up.len() - 1].1 { f1.1 } else { f1.0 }];
    let chord = pb.sub(pa);
    let len = chord.norm();
    if len < 6.0 {
        return None;
    }
    let axis = chord.scale(1.0 / len);
    let normal = Pt { x: -axis.y, y: axis.x };
    let (uu, bu, _) = sample_wall_in_frame(w_up, fitted, jgraph, pa, axis, normal, len)?;
    let w_lo_rev: Vec<(usize, bool)> = w_lo.iter().rev().map(|&(c, f)| (c, !f)).collect();
    let (ul, bl, _) = sample_wall_in_frame(&w_lo_rev, fitted, jgraph, pa, axis, normal, len)
        .or_else(|| sample_wall_in_frame(w_lo, fitted, jgraph, pa, axis, normal, len))?;
    let interp = |us: &[f64], bs: &[f64], t: f64| -> Option<f64> {
        let mut best_l: Option<(f64, f64)> = None;
        let mut best_r: Option<(f64, f64)> = None;
        for (&u, &b) in us.iter().zip(bs.iter()) {
            if u <= t && best_l.map_or(true, |(bu, _)| u > bu) {
                best_l = Some((u, b));
            }
            if u >= t && best_r.map_or(true, |(bu, _)| u < bu) {
                best_r = Some((u, b));
            }
        }
        match (best_l, best_r) {
            (Some((u0, b0)), Some((u1, b1))) => {
                if (u1 - u0).abs() < 1e-6 {
                    Some(0.5 * (b0 + b1))
                } else {
                    Some(b0 + (b1 - b0) * (t - u0) / (u1 - u0))
                }
            }
            _ => None,
        }
    };
    let mut ws = Vec::new();
    for k in 1..=9 {
        let t = k as f64 / 10.0;
        if let (Some(yu), Some(yl)) = (interp(&uu, &bu, t), interp(&ul, &bl, t)) {
            let wv = (yu - yl).abs();
            if wv > 0.2 {
                ws.push(wv);
            }
        }
    }
    if ws.len() < 4 {
        return None;
    }
    let mean = ws.iter().sum::<f64>() / ws.len() as f64;
    if mean < 0.3 {
        return None;
    }
    let var = ws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ws.len() as f64;
    Some(var.sqrt() / mean)
}

/// Fit a smooth centerline + smooth variable-width profile across two opposing walls of a ribbon.
/// Both `m(u)` (centerline) and `hw(u)` (half-width) are low-degree polynomials pinned at endpoints,
/// guaranteeing smooth thickness transitions & exact `seam = 0` shared-edge parity!
fn fit_centerline_varwidth_pair(
    w_a: &[(usize, bool)],
    w_b: &[(usize, bool)],
    fitted: &[FittedChain],
    jgraph: &JunctionGraph,
) -> Option<(Vec<(usize, Pt)>, Vec<(usize, Vec<PrimitiveSeg>)>)> {
    let fa0 = jgraph.chain_endpoints[w_a[0].0]?;
    let fa1 = jgraph.chain_endpoints[w_a[w_a.len() - 1].0]?;
    let pa = jgraph.pos[if w_a[0].1 { fa0.0 } else { fa0.1 }];
    let pb = jgraph.pos[if w_a[w_a.len() - 1].1 { fa1.1 } else { fa1.0 }];
    let chord = pb.sub(pa);
    let len = chord.norm();
    if len < 8.0 {
        return None;
    }
    let axis = chord.scale(1.0 / len);
    let normal = Pt { x: -axis.y, y: axis.x };
    let (ua, ba, cja) = sample_wall_in_frame(w_a, fitted, jgraph, pa, axis, normal, len)?;
    let w_b_rev: Vec<(usize, bool)> = w_b.iter().rev().map(|&(c, f)| (c, !f)).collect();
    let (w_b_aligned, ub, bb, cjb) =
        if let Some(res) = sample_wall_in_frame(&w_b_rev, fitted, jgraph, pa, axis, normal, len) {
            (w_b_rev, res.0, res.1, res.2)
        } else {
            let res = sample_wall_in_frame(w_b, fitted, jgraph, pa, axis, normal, len)?;
            (w_b.to_vec(), res.0, res.1, res.2)
        };
    let _ = w_b_aligned;

    let fit_poly2 = |us: &[f64], bs: &[f64]| -> Option<(f64, f64)> {
        let (mut a00, mut a01, mut a11, mut r0, mut r1) = (1e-6, 0.0, 1e-6, 0.0, 0.0);
        for (&u, &bv) in us.iter().zip(bs.iter()) {
            let p0 = u * (1.0 - u);
            let p1 = p0 * (2.0 * u - 1.0);
            a00 += p0 * p0;
            a01 += p0 * p1;
            a11 += p1 * p1;
            r0 += p0 * bv;
            r1 += p1 * bv;
        }
        let det = a00 * a11 - a01 * a01;
        if det.abs() < 1e-10 {
            return None;
        }
        Some(((a11 * r0 - a01 * r1) / det, (-a01 * r0 + a00 * r1) / det))
    };

    // Fit smooth initial polynomials to both walls, then decompose into smooth centerline m(u) + half-width hw(u)
    let (a0, a1) = fit_poly2(&ua, &ba)?;
    let (b0, b1) = fit_poly2(&ub, &bb)?;
    let u_min_b = cjb.first()?.4;
    let u_max_b = cjb.last()?.5;
    if u_max_b - u_min_b < 0.45 {
        return None;
    }
    let b_start_end = {
        let fb0 = jgraph.chain_endpoints[cjb.first()?.0]?;
        let fb1 = jgraph.chain_endpoints[cjb.last()?.0]?;
        let pb0 = jgraph.pos[if cjb.first()?.1 { fb0.0 } else { fb0.1 }];
        let pb1 = jgraph.pos[if cjb.last()?.1 { fb1.1 } else { fb1.0 }];
        (pb0.sub(pa).dot(normal), pb1.sub(pa).dot(normal))
    };
    let fa_poly = |t: f64| a0 * t * (1.0 - t) + a1 * t * (1.0 - t) * (2.0 * t - 1.0);
    let fb_base = |t: f64| {
        let s = ((t - u_min_b) / (u_max_b - u_min_b).max(1e-4)).clamp(0.0, 1.0);
        b_start_end.0 * (1.0 - s) + b_start_end.1 * s
    };
    let fb_poly = |t: f64| fb_base(t) + b0 * t * (1.0 - t) + b1 * t * (1.0 - t) * (2.0 * t - 1.0);
    // Centerline & half-width sampled across overlap, keeping half-width smooth quadratic (degree 2, no pinch!)
    let mut um = Vec::new();
    let mut mm = Vec::new();
    let mut hws = Vec::new();
    for k in 0..=20 {
        let t = u_min_b + (k as f64 / 20.0) * (u_max_b - u_min_b);
        let ya = fa_poly(t);
        let yb = fb_poly(t);
        um.push(t);
        mm.push(0.5 * (ya + yb));
        hws.push(0.5 * (yb - ya));
    }
    let sign = if hws.iter().sum::<f64>() >= 0.0 { 1.0 } else { -1.0 };
    let (m0, m1) = fit_poly2(&um, &mm)?;
    // Fit quadratic (symmetric smooth arch) half-width deviation relative to linear endpoint taper
    let hw_lin = |t: f64| {
        let s = ((t - u_min_b) / (u_max_b - u_min_b).max(1e-4)).clamp(0.0, 1.0);
        let h0 = 0.5 * sign * b_start_end.0;
        let h1 = 0.5 * sign * b_start_end.1;
        h0 * (1.0 - s) + h1 * s
    };
    let hw_res: Vec<f64> = um.iter().zip(hws.iter()).map(|(&t, &h)| sign * h - hw_lin(t)).collect();
    let mut s_num = 0.0f64;
    let mut s_den = 1e-6f64;
    for (&t, &r) in um.iter().zip(hw_res.iter()) {
        let phi = t * (1.0 - t);
        s_num += phi * r;
        s_den += phi * phi;
    }
    let hw_c = s_num / s_den;
    let hw_val = |t: f64| (hw_lin(t) + hw_c * t * (1.0 - t)).max(0.35);
    let m_val = |t: f64| {
        let s = ((t - u_min_b) / (u_max_b - u_min_b).max(1e-4)).clamp(0.0, 1.0);
        let ml = 0.5 * (b_start_end.0 * (1.0 - s) + b_start_end.1 * s);
        ml + m0 * t * (1.0 - t) + m1 * t * (1.0 - t) * (2.0 * t - 1.0)
    };
    // Reconstruct both walls strictly from (m(t), hw(t)) while preserving terminal endpoints
    let ya_raw = |t: f64| m_val(t) - sign * hw_val(t);
    let yb_raw = |t: f64| m_val(t) + sign * hw_val(t);
    let da0 = -ya_raw(0.0);
    let da1 = -ya_raw(1.0);
    let db0 = b_start_end.0 - yb_raw(u_min_b);
    let db1 = b_start_end.1 - yb_raw(u_max_b);
    let ya_fn = |t: f64| ya_raw(t) + da0 * (1.0 - t) + da1 * t;
    let yb_fn = |t: f64| {
        let s = ((t - u_min_b) / (u_max_b - u_min_b).max(1e-4)).clamp(0.0, 1.0);
        yb_raw(t) + db0 * (1.0 - s) + db1 * s
    };
    let eps = 1e-4f64;
    let emit_wall = |cj: &[(usize, bool, usize, usize, f64, f64)],
                     yfn: &dyn Fn(f64) -> f64,
                     p_start: Pt,
                     p_end: Pt,
                     ju: &mut Vec<(usize, Pt)>,
                     cu: &mut Vec<(usize, Vec<PrimitiveSeg>)>|
     -> bool {
        let eval_pt = |t: f64| pa.add(axis.scale(t * len)).add(normal.scale(yfn(t)));
        let eval_d = |t: f64| {
            let t_l = (t - eps).max(0.0);
            let t_r = (t + eps).min(1.0);
            let dy = (yfn(t_r) - yfn(t_l)) / (t_r - t_l).max(1e-6);
            axis.scale(len).add(normal.scale(dy))
        };
        for (idx, &(cid, fwd, j0, _j1, t0, t1)) in cj.iter().enumerate() {
            let p0 = if idx == 0 { p_start } else { eval_pt(t0) };
            let p3 = if idx + 1 == cj.len() { p_end } else { eval_pt(t1) };
            if idx > 0 {
                if p0.dist(jgraph.orig[j0]) > 1.45 {
                    return false;
                }
                ju.push((j0, p0));
            }
            let h = (t1 - t0) / 3.0;
            let seg = PrimitiveSeg::Cubic {
                p0,
                c1: p0.add(eval_d(t0).scale(h)),
                c2: p3.sub(eval_d(t1).scale(h)),
                p3,
            };
            cu.push((cid, vec![if fwd { seg } else { seg.reversed() }]));
        }
        true
    };
    let mut j_ups = Vec::new();
    let mut c_ups = Vec::new();
    let pb0_orig = jgraph.pos[if cja.first()?.1 { jgraph.chain_endpoints[cja.first()?.0]?.0 } else { jgraph.chain_endpoints[cja.first()?.0]?.1 }];
    let pb1_orig = jgraph.pos[if cja.last()?.1 { jgraph.chain_endpoints[cja.last()?.0]?.1 } else { jgraph.chain_endpoints[cja.last()?.0]?.0 }];
    let wb0 = jgraph.pos[if cjb.first()?.1 { jgraph.chain_endpoints[cjb.first()?.0]?.0 } else { jgraph.chain_endpoints[cjb.first()?.0]?.1 }];
    let wb1 = jgraph.pos[if cjb.last()?.1 { jgraph.chain_endpoints[cjb.last()?.0]?.1 } else { jgraph.chain_endpoints[cjb.last()?.0]?.0 }];
    if !emit_wall(&cja, &ya_fn, pb0_orig, pb1_orig, &mut j_ups, &mut c_ups) {
        return None;
    }
    if !emit_wall(&cjb, &yb_fn, wb0, wb1, &mut j_ups, &mut c_ups) {
        return None;
    }
    // Check RMS against original wall samples
    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for (&u, &b) in ua.iter().zip(ba.iter()) {
        let e = b - ya_fn(u);
        sse += e * e;
        cnt += 1;
    }
    for (&u, &b) in ub.iter().zip(bb.iter()) {
        let e = b - yb_fn(u);
        sse += e * e;
        cnt += 1;
    }
    if cnt == 0 || (sse / cnt as f64).sqrt() > 1.25 {
        return None;
    }
    Some((j_ups, c_ups))
}

/// V17-C Upgraded `fit_continuous_ribbon_walls`:
///   - Fixes V15 tip-eating bug by rejecting/splitting any chain with sharp interior turns
///     or a hairpin U-turn reversal.
///   - Competes **Original** vs **Each Single-Wall Fit** (upper only / lower only) vs **Dual-Wall Fit**
///     vs **Centerline + Smooth Variable-Width Profile** using exact 4x4 stratified 1x pixel coverage
///     (`ribbon_roi_4x4_score`), internal G1 join angle, and width CV (`seam = 0` guaranteed!).
fn fit_continuous_ribbon_walls(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    img: &BilinearImage<'_>,
    is_slender_ribbon: &[bool],
) {
    fit_continuous_ribbon_walls_ex(graph, fitted, jgraph, chain_sides, locked_chains, seg_res, img, is_slender_ribbon, true);
}

fn fit_continuous_ribbon_walls_ex(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    img: &BilinearImage<'_>,
    is_slender_ribbon: &[bool],
    require_bright_interior: bool,
) {
    let is_free_chain = |cid: usize, fitted: &[FittedChain]| -> bool {
        !locked_chains.get(cid).copied().unwrap_or(false)
            && !graph.chains[cid].closed
            && fitted[cid].circle_fit.is_none()
            && fitted[cid].ellipse_fit.is_none()
            && fitted[cid].rect_fit.is_none()
            && !fitted[cid].segs.is_empty()
            && !chain_has_sharp_interior_turn(&fitted[cid].segs, 48.0)
    };
    let lum_at = |rid: usize, p: Pt| -> f64 {
        let c = eval_paint_at(&seg_res.regions[rid].paint, p.x, p.y);
        0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    };

    for face in &graph.faces {
        let rid = face.region_id;
        if !is_slender_ribbon[rid] {
            continue;
        }
        let dbg_rib = std::env::var("DEBUG_RIBBON").is_ok() && rid == 1211;
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.partial_cmp(&b.signed_area).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        let m = outer.chains.len();
        if m < 5 {
            continue;
        }
        // Mark corners: chain-to-chain sharp turns, pinned/non-deg3 junctions, locked/primitive chains,
        // AND any chain carrying an interior sharp corner / hairpin tip!
        let mut is_chain_tip = vec![false; m];
        for i in 0..m {
            is_chain_tip[i] = !is_free_chain(outer.chains[i].chain_id, fitted);
        }
        let mut is_corner = vec![false; m];
        for i in 0..m {
            let i_prev = (i + m - 1) % m;
            if is_chain_tip[i_prev] || is_chain_tip[i] {
                is_corner[i] = true;
                continue;
            }
            let c_prev = outer.chains[i_prev];
            let c_cur = outer.chains[i];
            let Some((jp0, jp1)) = jgraph.chain_endpoints[c_prev.chain_id] else {
                is_corner[i] = true;
                continue;
            };
            let j_mid = if c_prev.forward { jp1 } else { jp0 };
            if jgraph.pinned[j_mid] || jgraph.incident[j_mid].len() != 3 {
                is_corner[i] = true;
                continue;
            }
            let p_a = if c_prev.forward { jgraph.pos[jp0] } else { jgraph.pos[jp1] };
            let Some((jc0, jc1)) = jgraph.chain_endpoints[c_cur.chain_id] else {
                is_corner[i] = true;
                continue;
            };
            let p_b = if c_cur.forward { jgraph.pos[jc1] } else { jgraph.pos[jc0] };
            let jp = jgraph.pos[j_mid];
            let v1 = jp.sub(p_a);
            let v2 = p_b.sub(jp);
            if v1.norm() < 0.25 || v2.norm() < 0.25 || v1.normalize().dot(v2.normalize()) < 0.60 {
                is_corner[i] = true;
                continue;
            }
            let r1 = if c_prev.forward { chain_sides[c_prev.chain_id].0 } else { chain_sides[c_prev.chain_id].1 };
            let r2 = if c_cur.forward { chain_sides[c_cur.chain_id].0 } else { chain_sides[c_cur.chain_id].1 };
            if let (Some(n1), Some(n2)) = (r1, r2) {
                let lc = lum_at(rid, jp);
                let l1 = lum_at(n1, jp);
                let l2 = lum_at(n2, jp);
                let contrast_ok = if require_bright_interior {
                    lc >= 135.0 && lc > l1.max(l2) + 12.0
                } else {
                    region_rgb_dist(seg_res, rid, n1, jp).min(region_rgb_dist(seg_res, rid, n2, jp)) >= 20.0
                };
                if seg_res.regions[n1].touches_border
                    || seg_res.regions[n2].touches_border
                    || !contrast_ok
                {
                    is_corner[i] = true;
                }
            } else {
                is_corner[i] = true;
            }
        }
        let Some(first_c) = is_corner.iter().position(|&b| b) else {
            continue;
        };

        // Partition loop into contiguous tip-free smooth walls (`len >= 2`)
        let mut walls: Vec<Vec<(usize, bool)>> = Vec::new();
        let mut idx = first_c;
        let mut visited = 0usize;
        while visited < m {
            if is_chain_tip[idx] {
                idx = (idx + 1) % m;
                visited += 1;
                continue;
            }
            let mut wall: Vec<(usize, bool)> = Vec::new();
            loop {
                let cr = outer.chains[idx];
                wall.push((cr.chain_id, cr.forward));
                idx = (idx + 1) % m;
                visited += 1;
                if is_corner[idx] || is_chain_tip[idx] || visited >= m {
                    break;
                }
            }
            if wall.len() >= 2 && wall.iter().all(|&(cid, _)| is_free_chain(cid, fitted)) {
                walls.push(wall);
            }
        }
        if dbg_rib {
            eprintln!(
                "DBG_RIB Reg_{}: m={} tips={:?} corners={:?} walls={:?}",
                rid, m, is_chain_tip, is_corner, walls
            );
        }
        if walls.is_empty() {
            continue;
        }

        // Compute tight ROI around the whole ribbon for exact 4x4 coverage scoring
        let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut touched_j: Vec<usize> = Vec::new();
        let mut touched_c: Vec<usize> = Vec::new();
        for wall in &walls {
            for &(cid, _) in wall {
                if !touched_c.contains(&cid) {
                    touched_c.push(cid);
                }
                if let Some((ja, jb)) = jgraph.chain_endpoints[cid] {
                    if !touched_j.contains(&ja) { touched_j.push(ja); }
                    if !touched_j.contains(&jb) { touched_j.push(jb); }
                    for &(ic, _) in &jgraph.incident[ja] {
                        if !touched_c.contains(&ic) { touched_c.push(ic); }
                    }
                    for &(ic, _) in &jgraph.incident[jb] {
                        if !touched_c.contains(&ic) { touched_c.push(ic); }
                    }
                }
                for &s in &fitted[cid].segs {
                    for p in [seg_start(s), seg_end(s)] {
                        bx0 = bx0.min(p.x); by0 = by0.min(p.y);
                        bx1 = bx1.max(p.x); by1 = by1.max(p.y);
                    }
                }
            }
        }
        if !bx0.is_finite() {
            continue;
        }
        let roi = (
            (bx0.floor() as i32) - 3,
            (by0.floor() as i32) - 3,
            (bx1.ceil() as i32) + 3,
            (by1.ceil() as i32) + 3,
        );

        // Snapshot baseline junctions, chains, and incident face areas for atomic rollback
        let saved_j: Vec<(usize, Pt)> = touched_j.iter().map(|&jid| (jid, jgraph.pos[jid])).collect();
        let saved_c: Vec<(usize, Vec<PrimitiveSeg>)> =
            touched_c.iter().map(|&cid| (cid, fitted[cid].segs.clone())).collect();
        let mut touched_regions: Vec<usize> = vec![rid];
        for &cid in &touched_c {
            if let Some(lr) = chain_sides[cid].0 {
                if !touched_regions.contains(&lr) { touched_regions.push(lr); }
            }
            if let Some(rr) = chain_sides[cid].1 {
                if !touched_regions.contains(&rr) { touched_regions.push(rr); }
            }
        }
        let orig_areas: Vec<(usize, f64)> = graph
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| touched_regions.contains(&f.region_id))
            .filter_map(|(fi, f)| {
                f.loops
                    .iter()
                    .filter(|fl| fl.signed_area > 0.0)
                    .map(|fl| fl.signed_area / (img.scale * img.scale).max(1.0))
                    .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))))
                    .map(|a| (fi, a))
            })
            .collect();

        let restore = |jgraph: &mut JunctionGraph, fitted: &mut [FittedChain]| {
            for &(jid, pos) in &saved_j {
                jgraph.pos[jid] = pos;
            }
            for (cid, segs) in &saved_c {
                fitted[*cid].segs = segs.clone();
            }
            jgraph.sync_to_chains(fitted);
        };

        let (orig_mae, orig_edge) = ribbon_roi_4x4_score(roi, graph, fitted, seg_res, img);
        let orig_kink = walls_sum_join_angle_deg(&walls, fitted);
        let orig_wcv = if walls.len() == 2 {
            ribbon_width_cv(&walls[0], &walls[1], fitted, jgraph).unwrap_or(0.0)
        } else {
            0.0
        };
        let energy_of = |mae: f64, em: f64, kink_sum: f64, wcv: f64| -> f64 {
            mae + 0.45 * em + 0.008 * kink_sum + 1.2 * wcv
        };
        let orig_e = energy_of(orig_mae, orig_edge, orig_kink, orig_wcv);

        // Build candidate hypotheses:
        //   (1) Each single-wall polynomial cubic fit independently (Codex's winning 1-wall strategy!)
        //   (2) Dual-wall combined fit (all smooth walls together)
        //   (3) Centerline + smooth variable-width profile (when 2 opposing walls overlap)
        type WallPatch = (Vec<(usize, Pt)>, Vec<(usize, Vec<PrimitiveSeg>)>);
        let mut cands: Vec<(&'static str, WallPatch)> = Vec::new();
        let mut per_wall_fits: Vec<Option<WallPatch>> = Vec::with_capacity(walls.len());
        for wall in &walls {
            let wf = fit_single_wall_cubic_poly(wall, fitted, jgraph);
            if let Some(ref patch) = wf {
                cands.push(("single_wall", patch.clone()));
            }
            per_wall_fits.push(wf);
        }
        if walls.len() >= 2 && per_wall_fits.iter().all(|o| o.is_some()) {
            let mut ju = Vec::new();
            let mut cu = Vec::new();
            for p in per_wall_fits.iter().flatten() {
                ju.extend_from_slice(&p.0);
                cu.extend_from_slice(&p.1);
            }
            cands.push(("dual_wall", (ju, cu)));
        }
        if walls.len() == 2 {
            if let Some(vw) = fit_centerline_varwidth_pair(&walls[0], &walls[1], fitted, jgraph) {
                cands.push(("centerline_vw", vw));
            }
        }

        let mut best_e = orig_e;
        let mut best_patch: Option<WallPatch> = None;
        if dbg_rib {
            eprintln!(
                "DBG_RIB orig: mae={:.4} em={:.4} kink={:.1} wcv={:.4} E={:.4} ncands={}",
                orig_mae, orig_edge, orig_kink, orig_wcv, orig_e, cands.len()
            );
        }
        for (kind, (ju, cu)) in cands {
            for &(jid, pos) in &ju {
                jgraph.pos[jid] = pos;
            }
            jgraph.sync_to_chains(fitted);
            for (cid, segs) in &cu {
                fitted[*cid].segs = segs.clone();
            }
            jgraph.sync_to_chains(fitted);

            if !verify_ribbon_loop_areas(&touched_regions, &orig_areas, graph, fitted) {
                if dbg_rib { eprintln!("  cand {}: VETO area", kind); }
                restore(jgraph, fitted);
                continue;
            }
            let (mae, em) = ribbon_roi_4x4_score(roi, graph, fitted, seg_res, img);
            let kink = walls_sum_join_angle_deg(&walls, fitted);
            let wcv = if walls.len() == 2 {
                ribbon_width_cv(&walls[0], &walls[1], fitted, jgraph).unwrap_or(orig_wcv)
            } else {
                orig_wcv
            };
            let cand_e = energy_of(mae, em, kink, wcv);

            let kink_drop = orig_kink - kink;
            let (strict_ok, smooth_ok) = if require_bright_interior {
                (
                    mae <= orig_mae + 0.06 && em <= orig_edge + 0.16,
                    (kink_drop >= 25.0 || (orig_wcv > 0.08 && wcv <= orig_wcv * 0.75))
                        && mae <= orig_mae + 0.25
                        && em <= orig_edge + 0.50,
                )
            } else {
                // V37A-2 vascular wall fairing: tight photometric rollback so vessels never shift off 1x AA edge!
                (
                    mae <= orig_mae + 0.005 && em <= orig_edge + 0.03,
                    (kink_drop >= 25.0 || (orig_wcv > 0.08 && wcv <= orig_wcv * 0.75))
                        && mae <= orig_mae + 0.03
                        && em <= orig_edge + 0.08,
                )
            };
            if dbg_rib {
                eprintln!(
                    "  cand {}: mae={:.4} ({:+.4}) em={:.4} ({:+.4}) kink={:.1} wcv={:.4} E={:.4} strict={} smooth={}",
                    kind, mae, mae - orig_mae, em, em - orig_edge, kink, wcv, cand_e, strict_ok, smooth_ok
                );
            }
            if (strict_ok || smooth_ok) && cand_e < best_e - 0.05 {
                best_e = cand_e;
                best_patch = Some((ju, cu));
            }
            restore(jgraph, fitted);
        }

        if let Some((ju, cu)) = best_patch {
            for (jid, pos) in ju {
                jgraph.pos[jid] = pos;
            }
            jgraph.sync_to_chains(fitted);
            for (cid, segs) in cu {
                fitted[cid].segs = segs;
            }
            jgraph.sync_to_chains(fitted);
        }
    }
}

/// Snap long nearly horizontal or vertical lines after photometric verification.
/// A marker at a T-junction may have displaced one endpoint.
/// Mutates shared junction endpoints atomically (`seam = 0`) ONLY when bilateral 1x edge sampling
/// along the interior 70% confirms exact H/V alignment (std <= 0.18px) and zero area inversion.
fn snap_long_near_axis_lines(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    img: &BilinearImage<'_>,
    seg_res: &SegmentationResult,
) {
    let mut j_updates: Vec<(usize, Pt)> = Vec::new();
    let mut moved_j = vec![false; jgraph.pos.len()];

    for cid in 0..graph.chains.len() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || graph.chains[cid].closed
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].segs.is_empty()
        {
            continue;
        }
        let (Some(lr), Some(rr)) = chain_sides[cid] else {
            continue;
        };
        let n_segs = fitted[cid].segs.len();
        for si in 0..n_segs {
            let PrimitiveSeg::Line { p0, p1 } = fitted[cid].segs[si] else {
                continue;
            };
            let dx = (p1.x - p0.x).abs();
            let dy = (p1.y - p0.y).abs();
            let len = (dx * dx + dy * dy).sqrt();
            if len < 24.0 {
                continue;
            }
            let is_horiz = dy >= 0.08 && dy <= 0.85 && dy / len <= 0.015;
            let is_vert = dx >= 0.08 && dx <= 0.85 && dx / len <= 0.015;
            if !is_horiz && !is_vert {
                continue;
            }
            let mid_p = p0.add(p1).scale(0.5);
            let c_l = eval_paint_at(&seg_res.regions[lr].paint, mid_p.x, mid_p.y);
            let c_r = eval_paint_at(&seg_res.regions[rr].paint, mid_p.x, mid_p.y);
            let contrast = ((c_l[0] - c_r[0]).powi(2) + (c_l[1] - c_r[1]).powi(2) + (c_l[2] - c_r[2]).powi(2)).sqrt();
            if contrast < 35.0 {
                continue;
            }
            let nrm = if is_horiz {
                if p1.x >= p0.x { Pt { x: 0.0, y: 1.0 } } else { Pt { x: 0.0, y: -1.0 } }
            } else if p1.y >= p0.y {
                Pt { x: -1.0, y: 0.0 }
            } else {
                Pt { x: 1.0, y: 0.0 }
            };
            // Sample 1x photometric normal step along interior 70% (skipping end T-junction contamination!)
            let n_samp = ((len * 0.12).ceil() as usize).clamp(5, 25);
            let mut coords: Vec<f64> = Vec::with_capacity(n_samp);
            for k in 0..n_samp {
                let t = 0.15 + 0.70 * (k as f64 / (n_samp - 1).max(1) as f64);
                let q = p0.add(p1.sub(p0).scale(t));
                let cl = eval_paint_at(&seg_res.regions[lr].paint, q.x, q.y);
                let cr = eval_paint_at(&seg_res.regions[rr].paint, q.x, q.y);
                if let Some((dd, _, _)) = photometric_normal_step(img, q, nrm, cl, cr) {
                    if dd.abs() <= 0.75 {
                        let est = if is_horiz { q.y + dd * nrm.y } else { q.x + dd * nrm.x };
                        coords.push(est);
                    }
                }
            }
            if coords.len() < 4 {
                continue;
            }
            coords.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = coords[coords.len() / 2];
            let var = coords.iter().map(|v| (v - med).powi(2)).sum::<f64>() / coords.len() as f64;
            if var.sqrt() > 0.18 {
                continue; // Genuinely sloped edge, do NOT snap!
            }
            let np0 = if is_horiz { Pt { x: p0.x, y: med } } else { Pt { x: med, y: p0.y } };
            let np1 = if is_horiz { Pt { x: p1.x, y: med } } else { Pt { x: med, y: p1.y } };
            if np0.dist(p0) > 0.85 || np1.dist(p1) > 0.85 {
                continue;
            }
            // Check endpoint junctions if at chain boundaries (keep seam = 0 bit-exact!)
            let at_start = si == 0;
            let at_end = si + 1 == n_segs;
            if at_start || at_end {
                if let Some((j0, j1)) = jgraph.chain_endpoints[cid] {
                    if at_start && (jgraph.pinned[j0] || moved_j[j0] || np0.dist(jgraph.orig[j0]) > 0.90) {
                        continue;
                    }
                    if at_end && (jgraph.pinned[j1] || moved_j[j1] || np1.dist(jgraph.orig[j1]) > 0.90) {
                        continue;
                    }
                    if at_start && at_end && j0 == j1 {
                        continue;
                    }
                    if at_start {
                        moved_j[j0] = true;
                        j_updates.push((j0, np0));
                    }
                    if at_end {
                        moved_j[j1] = true;
                        j_updates.push((j1, np1));
                    }
                }
            }
            // Update the segment AND its adjacent interior neighbors inside this SharedChain (seam = 0!)
            fitted[cid].segs[si] = PrimitiveSeg::Line { p0: np0, p1: np1 };
            if si > 0 {
                set_seg_end(&mut fitted[cid].segs[si - 1], np0);
            }
            if si + 1 < n_segs {
                set_seg_start(&mut fitted[cid].segs[si + 1], np1);
            }
        }
    }

    if !j_updates.is_empty() {
        for (jid, pos) in j_updates {
            jgraph.pos[jid] = pos;
        }
        jgraph.sync_to_chains(fitted);
    }
}

/// V15 Module 6 (`curvature_opt`): Handle-only C1/curvature balance on smooth multi-segment
/// open Cubic chains (preserves endpoints bit-exact -> `seam = 0`, skips sharp corners `dot < 0.88`).
fn regularize_open_cubic_curvature(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    locked_chains: &[bool],
) {
    for (cid, fc) in fitted.iter_mut().enumerate() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || graph.chains[cid].closed
            || fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
            || fc.segs.len() < 2
        {
            continue;
        }
        let n = fc.segs.len();
        for i in 0..(n - 1) {
            if let (
                PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: a2, p3: a3 },
                PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
            ) = (fc.segs[i], fc.segs[i + 1])
            {
                let v_in = a3.sub(a2);
                let v_out = b1.sub(b0);
                let l_in = v_in.norm();
                let l_out = v_out.norm();
                if l_in < 0.5 || l_out < 0.5 {
                    continue;
                }
                let u_in = v_in.scale(1.0 / l_in);
                let u_out = v_out.scale(1.0 / l_out);
                if u_in.dot(u_out) < 0.88 {
                    continue;
                }
                let chord_a = a0.dist(a3).max(1e-4);
                let chord_b = b0.dist(b3).max(1e-4);
                let u_mid = u_in.add(u_out).normalize();
                let clamp_la = l_in.min(0.45 * chord_a);
                let clamp_lb = l_out.min(0.45 * chord_b);
                let new_a2 = a3.sub(u_mid.scale(clamp_la));
                let new_b1 = b0.add(u_mid.scale(clamp_lb));
                if new_a2.dist(a2) <= 0.65 && new_b1.dist(b1) <= 0.65 {
                    fc.segs[i] = PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: new_a2, p3: a3 };
                    fc.segs[i + 1] = PrimitiveSeg::Cubic { p0: b0, c1: new_b1, c2: b2, p3: b3 };
                }
            }
        }
    }
}

/// Dispatcher for V15/V17 Modules 1–3 (`micro_stub_bridge`, `tjunc_pos_fair`, `ribbon_wall_fit`).
fn fair_through_wall_junctions(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg_res: &SegmentationResult,
    img: &BilinearImage<'_>,
    scale: f64,
    flags: OptimizeFlags,
) {
    if !flags.micro_stub_bridge && !flags.tjunc_pos_fair && !flags.ribbon_wall_fit {
        return;
    }
    let is_slender_ribbon = identify_slender_ribbons(graph, fitted, seg_res, scale);
    if flags.micro_stub_bridge {
        let _ = bridge_grazing_micro_stubs(
            graph,
            fitted,
            jgraph,
            chain_sides,
            locked_chains,
            seg_res,
            &is_slender_ribbon,
        );
    }
    if flags.tjunc_pos_fair {
        fair_ribbon_tjunc_positions(
            graph,
            fitted,
            jgraph,
            chain_sides,
            locked_chains,
            seg_res,
            &is_slender_ribbon,
        );
    }
    if flags.ribbon_wall_fit {
        fit_continuous_ribbon_walls(
            graph,
            fitted,
            jgraph,
            chain_sides,
            locked_chains,
            seg_res,
            img,
            &is_slender_ribbon,
        );
    }
    if flags.v37a_mode == crate::stroke::V37aMode::Full2 {
        let is_vascular = identify_slender_vascular_tubes(graph, fitted, seg_res, scale, &is_slender_ribbon);
        fit_continuous_ribbon_walls_ex(
            graph,
            fitted,
            jgraph,
            chain_sides,
            locked_chains,
            seg_res,
            img,
            &is_vascular,
            false,
        );
    }
}

/// V37A-2: General detector for slender high-chroma vascular/tubular bodies & their pale axial
/// specular highlights on narrow vessels or capillaries.
/// Strictly excludes already-processed bright ribbons, circles/ellipses/rects, borders & gradients.
fn is_saturated_or_highlight_tube(r: f64, g: f64, b: f64) -> bool {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let chroma = max_c - min_c;
    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
    // Vivid tubular wall (e.g. crimson vessel / green organelle / blue tube) OR pale axial specular glare
    (chroma >= 62.0 && lum >= 35.0 && lum <= 215.0) || (lum >= 180.0 && chroma <= 80.0)
}

fn identify_slender_vascular_tubes(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg_res: &SegmentationResult,
    scale: f64,
    already_ribbon: &[bool],
) -> Vec<bool> {
    let scale2 = (scale * scale).max(1.0);
    let mut is_vasc = vec![false; seg_res.regions.len()];
    for face in &graph.faces {
        let rid = face.region_id;
        if already_ribbon[rid] {
            continue;
        }
        let reg = &seg_res.regions[rid];
        if reg.touches_border {
            continue;
        }
        let crate::segment::Paint::Solid(rgb) = reg.paint else {
            continue;
        };
        if !is_saturated_or_highlight_tube(rgb.r as f64, rgb.g as f64, rgb.b as f64) {
            continue;
        }
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| a.signed_area.total_cmp(&b.signed_area))
        else {
            continue;
        };
        if outer.chains.len() < 5 {
            continue;
        }
        let mut perim = 0.0f64;
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for cr in &outer.chains {
            for &s in &fitted[cr.chain_id].segs {
                let p0 = seg_start(s);
                let p1 = seg_end(s);
                perim += p0.dist(p1);
                x0 = x0.min(p0.x).min(p1.x);
                y0 = y0.min(p0.y).min(p1.y);
                x1 = x1.max(p0.x).max(p1.x);
                y1 = y1.max(p0.y).max(p1.y);
            }
        }
        if perim < 22.0 {
            continue;
        }
        let area_1x = (reg.area as f64) / scale2;
        let w_avg = 2.0 * area_1x / perim;
        let diag = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        if area_1x >= 18.0 && area_1x <= 1800.0 && w_avg >= 1.2 && w_avg <= 11.5 && diag >= 16.0 && diag / w_avg >= 3.0 {
            is_vasc[rid] = true;
        }
    }
    is_vasc
}

pub struct OptimizeStats {
    pub cards_regularized: usize,
    pub total_segs_before: usize,
    pub total_segs_after: usize,
    pub v16: crate::candidate::CandidateStats,
    pub v30: crate::master_curve_v30::V30Stats,
}

/// Top-level V17 Continuous Sub-Pixel Photometric & Geometric Curve-Graph Optimizer entry point.
#[allow(dead_code)]
pub fn optimize_curve_graph(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    seg_res: &mut SegmentationResult,
    pkt: &InputPacket,
) -> OptimizeStats {
    optimize_curve_graph_with_flags(graph, fitted, seg_res, pkt, OptimizeFlags::v17_default())
}

pub fn optimize_curve_graph_with_flags(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    seg_res: &mut SegmentationResult,
    pkt: &InputPacket,
    flags: OptimizeFlags,
) -> OptimizeStats {
    let total_segs_before: usize = fitted.iter().map(|fc| fc.segs.len()).sum();
    let mut v16_stats = crate::candidate::CandidateStats::default();

    // 1. Map every SharedChain to its exact flanking (left_reg, right_reg)
    let mut chain_sides: Vec<(Option<usize>, Option<usize>)> = vec![(None, None); graph.chains.len()];
    for face in &graph.faces {
        for fl in &face.loops {
            for cr in &fl.chains {
                if cr.forward {
                    chain_sides[cr.chain_id].1 = Some(face.region_id);
                } else {
                    chain_sides[cr.chain_id].0 = Some(face.region_id);
                }
            }
        }
    }

    let img = BilinearImage {
        rgb: &pkt.orig_rgb,
        w: seg_res.w2,
        h: seg_res.h2,
        scale: pkt.scale as f64,
    };

    let mut jgraph = JunctionGraph::build(
        graph,
        fitted,
        seg_res.w2 as i32,
        seg_res.h2 as i32,
        pkt.scale as f64,
    );

    // 2. Global Continuous Photometric Curve-Graph Optimization (Gauss-Newton + T-junction collinearity)
    optimize_photometric_graph(graph, fitted, &mut jgraph, &chain_sides, &img, seg_res);

    // 3. T-Junction-Aware Rounded-Rectangle Card & Concentric Border Regularization (photometrically verified, crack-free)
    let segs_pre_card: usize = fitted.iter().map(|fc| fc.segs.len()).sum();
    let mut locked_card_chains = regularize_rounded_rect_cards(graph, fitted, &mut jgraph, &chain_sides, &img, seg_res);
    // 3b. V13: T-Junction-Aware Circle Regularization (spheres/circles split by wireframes/bonds, crack-free!)
    regularize_circular_faces(graph, fitted, &mut jgraph, &chain_sides, &mut locked_card_chains, &img, seg_res);
    let segs_post_card: usize = fitted.iter().map(|fc| fc.segs.len()).sum();

    // 4. Sharp Arrowhead Apex Recovery (free-standing rounded tips `⊃ -> ▷` with photometric ink
    //    verification, contact blunt stubs, and straight diagonal arrow-shaft tail jogs at card edges)
    sharpen_freestanding_arrow_tips(graph, fitted, Some((&chain_sides, &img, seg_res)));
    sharpen_arrowhead_tips(graph, fitted, &mut jgraph);
    clean_shaft_tail_jogs(graph, fitted, &mut jgraph);

    // 5. Photometric-Verified Global Segment Coarsening (silky sweeping curves; skips locked exact RRect arcs!)
    let pre_coarsen = if flags.candidate_compete {
        Some(fitted.to_vec())
    } else {
        None
    };
    let orig1x_ref = if flags.candidate_compete {
        Some(crate::candidate::Orig1xRef::from_packet(pkt))
    } else {
        None
    };
    photometric_consolidate_chains(graph, fitted, &chain_sides, &locked_card_chains, &img, seg_res);
    if let (Some(pre), Some(ref o1x)) = (pre_coarsen, &orig1x_ref) {
        crate::candidate::verify_or_rollback_coarsening(
            &pre,
            fitted,
            graph,
            seg_res,
            pkt,
            o1x,
            &chain_sides,
            &locked_card_chains,
            &mut v16_stats,
        );
    }

    // 5b. V15/V17 Modular T-Junction / Ribbon Sub-Modules (tip-protected 4-way coverage competition!)
    fair_through_wall_junctions(
        graph,
        fitted,
        &mut jgraph,
        &chain_sides,
        &locked_card_chains,
        seg_res,
        &img,
        img.scale,
        flags,
    );

    // 5c. V17-B: Photometrically-verified long near-axis straight-line snap (e.g. tilted plot axes!)
    snap_long_near_axis_lines(
        graph,
        fitted,
        &mut jgraph,
        &chain_sides,
        &locked_card_chains,
        &img,
        seg_res,
    );

    // 6. Final bit-exact junction sync guarantee (0 seam cracks!) BEFORE handle-only G1 polish
    //    so sync's handle shift never undoes G1 alignment!
    jgraph.sync_to_chains(fitted);

    // 7. Handle-only G1 polish: per-chain interior (CC, LC, CL) + cross-T-junction smooth through-edges
    //    (never moves any shared endpoint vertex -> bit-exact seam = 0!)
    for (cid, fc) in fitted.iter_mut().enumerate() {
        if locked_card_chains.get(cid).copied().unwrap_or(false)
            || fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
            || fc.segs.len() < 2
        {
            continue;
        }
        fc.segs = crate::fit::compact_segments(
            std::mem::take(&mut fc.segs),
            0.0, // no extra geometric merge, G1 tangent polish only
            graph.chains[cid].closed,
        );
    }
    if flags.tangent_align {
        align_cross_junction_g1(
            graph,
            fitted,
            &jgraph,
            &chain_sides,
            &locked_card_chains,
            seg_res,
            flags.handle_clamp,
        );
    }
    if flags.curvature_opt {
        regularize_open_cubic_curvature(graph, fitted, &locked_card_chains);
    }

    // 7b. Final soft-chain S-wiggle cleanup after G1 polish (endpoints bit-exact -> seam = 0!)
    for (cid, fc) in fitted.iter_mut().enumerate() {
        if fc.softness <= 0.30
            || locked_card_chains.get(cid).copied().unwrap_or(false)
            || fc.circle_fit.is_some()
            || fc.ellipse_fit.is_some()
            || fc.rect_fit.is_some()
        {
            continue;
        }
        let (lr, rr) = chain_sides[cid];
        for seg in &mut fc.segs {
            if let Some(cand) = dewiggle_soft_cubic(*seg, 0.55) {
                let br = eval_segs_photometric_rms(&[*seg], &img, seg_res, lr, rr);
                let ar = eval_segs_photometric_rms(&[cand], &img, seg_res, lr, rr);
                let ok = match (br, ar) {
                    (Some(b_v), Some(a_v)) => a_v <= b_v + 0.65 * fc.softness,
                    _ => true,
                };
                if ok {
                    *seg = cand;
                }
            }
        }
    }

    // 8. V16/V17 Local Forward-Render Pixel-Coverage Candidate Competition & Auto-Rollback
    if let Some(ref o1x) = orig1x_ref {
        crate::candidate::run_v16_candidate_competition(
            graph,
            fitted,
            &mut jgraph,
            &chain_sides,
            &locked_card_chains,
            seg_res,
            pkt,
            o1x,
            !flags.ribbon_wall_fit,
            &mut v16_stats,
        );
    }

    // 9. V30.2 High-Tension Illustrator Master Curve Reconstruction (contrast-guarded & watertight!)
    let v30_stats = crate::master_curve_v30::run_master_curve_v30(
        graph,
        fitted,
        &mut jgraph,
        &chain_sides,
        &locked_card_chains,
        seg_res,
        pkt,
        flags.v30_mode,
    );

    let total_segs_after: usize = fitted.iter().map(|fc| fc.segs.len()).sum();
    OptimizeStats {
        cards_regularized: segs_pre_card.saturating_sub(segs_post_card),
        total_segs_before,
        total_segs_after,
        v16: v16_stats,
        v30: v30_stats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ribbon_spans_match_pointwise_ray_cast() {
        // Exact vertex/edge hits, coincident edges, holes, self intersections,
        // clipping to the sample window and overlaps in painter order.
        let xs: Vec<_> = (0..80).map(|i| 2.125 + i as f64 / 4.0).collect();
        let mut scratch = Vec::new();
        let mut faces = vec![
            vec![vec![(-2., 1.), (22., 1.), (22., 20.), (-2., 20.)]],
            vec![
                vec![(2.125, 1.125), (18.625, 1.125), (18.625, 21.), (2.125, 21.)],
                vec![(6.125, 6.125), (11., 15.), (15.875, 6.125), (6.125, 6.125)],
            ],
            vec![vec![(5., 4.), (18., 21.), (18., 4.), (5., 21.), (5., 21.)]],
        ];
        let mut state: u32 = 73;
        let mut coord = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f64 / 500_000.0 - 4.0
        };
        for n in 3..20 {
            faces.push(vec![(0..n).map(|_| (coord(), coord())).collect()]);
        }
        for iy in 0..88 {
            let y = 0.125 + iy as f64 / 4.;
            let mut row = vec![usize::MAX; xs.len()];
            let mut expected = row.clone();
            for (id, loops) in faces.iter().enumerate() {
                let mut bbox = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                for &(x, y) in loops.iter().flatten() {
                    bbox = (bbox.0.min(x), bbox.1.min(y), bbox.2.max(x), bbox.3.max(y));
                }
                paint_ribbon_row(loops, bbox, id, &xs, y, &mut row, &mut scratch);
                for (px, &x) in xs.iter().enumerate() {
                    let mut inside = false;
                    for lp in loops {
                        let mut j = lp.len() - 1;
                        for i in 0..lp.len() {
                            let (xi, yi) = lp[i];
                            let (xj, yj) = lp[j];
                            if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                                inside = !inside;
                            }
                            j = i;
                        }
                    }
                    if inside {
                        expected[px] = id;
                    }
                }
                assert_eq!(row, expected, "face {id}, y={y}");
            }
        }
    }

    #[test]
    fn test_photometric_normal_step_recovers_exact_subpixel_edge() {
        // Synthetic 40x20 2x image (20x10 in 1x) with exact vertical AA edge at x = 10.35 (1x)
        let w = 40usize;
        let h = 20usize;
        let scale = 2.0f64;
        let true_x = 10.35f64;
        let c_left = [225.0, 247.0, 254.0];
        let c_right = [20.0, 90.0, 210.0];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let x1x = (x as f64 + 0.5) / scale;
                let (a, _) = aa_alpha_and_deriv(x1x - true_x);
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (c_left[c] + a * (c_right[c] - c_left[c])).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale };
        // Start with 0.35px error at x = 10.00
        let mut x_est = 10.00f64;
        for _ in 0..5 {
            let (dd, _, _) = photometric_normal_step(
                &img,
                Pt { x: x_est, y: 5.0 },
                Pt { x: 1.0, y: 0.0 },
                c_left,
                c_right,
            )
            .expect("valid edge step");
            x_est += dd;
        }
        assert!(
            (x_est - true_x).abs() < 0.03,
            "Expected sub-pixel convergence to {:.3}, got {:.3}",
            true_x,
            x_est
        );
    }

    #[test]
    fn test_rrect_geom_project_and_slice_continuity() {
        let rr = RRectGeom::new(10.0, 20.0, 90.0, 60.0, 8.0);
        let segs = rr.emit_cw_slice(0.0, rr.perim());
        assert_eq!(segs.len(), 8, "Rounded rect should emit 4 lines + 4 arcs");
        for w in segs.windows(2) {
            assert!(seg_end(w[0]).dist(seg_start(w[1])) < 1e-6);
        }
        assert!(seg_end(*segs.last().unwrap()).dist(seg_start(segs[0])) < 1e-6);
    }

    #[test]
    fn test_freestanding_blunt_arrow_tip_sharpens_to_exact_apex() {
        use crate::topology::{BoundaryGraph, SharedChain};
        // 53-deg right-pointing arrowhead whose nose at (20, 10) was rounded into a 0.8px cap
        let chain = SharedChain { id: 0, pts: Vec::new(), closed: true };
        let graph = BoundaryGraph { chains: vec![chain], faces: Vec::new() };
        let mut fitted = vec![FittedChain {
            segs: vec![
                PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 5.0 }, p1: Pt { x: 19.2, y: 9.6 } },
                PrimitiveSeg::Cubic {
                    p0: Pt { x: 19.2, y: 9.6 },
                    c1: Pt { x: 19.7, y: 9.85 },
                    c2: Pt { x: 19.7, y: 10.15 },
                    p3: Pt { x: 19.2, y: 10.4 },
                },
                PrimitiveSeg::Line { p0: Pt { x: 19.2, y: 10.4 }, p1: Pt { x: 10.0, y: 15.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 15.0 }, p1: Pt { x: 10.0, y: 5.0 } },
            ],
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
            softness: 0.0,
        }];
        sharpen_freestanding_arrow_tips(&graph, &mut fitted, None);
        assert_eq!(fitted[0].segs.len(), 3, "Blunt cap should collapse into exact 3-line triangle!");
        let tip = seg_end(fitted[0].segs[0]);
        assert!((tip.x - 20.0).abs() < 1e-4 && (tip.y - 10.0).abs() < 1e-4, "Unexpected apex {:?}", tip);
    }

    #[test]
    fn test_cross_junction_g1_alignment_preserves_zero_seam() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, GridPt, SharedChain};

        // 3 chains meeting at j0 = (20, 20):
        //   chain 0: (10, 20) -> (20, 20) [ends at j0, slight +14 deg upward exit tangent]
        //   chain 1: (20, 20) -> (30, 20) [starts at j0, slight -14 deg downward entry tangent]
        //   chain 2: (20, 20) -> (20, 30) [transverse low-contrast seam]
        let c0 = SharedChain { id: 0, pts: vec![GridPt { x: 20, y: 40 }, GridPt { x: 40, y: 40 }], closed: false };
        let c1 = SharedChain { id: 1, pts: vec![GridPt { x: 40, y: 40 }, GridPt { x: 60, y: 40 }], closed: false };
        let c2 = SharedChain { id: 2, pts: vec![GridPt { x: 40, y: 40 }, GridPt { x: 40, y: 60 }], closed: false };
        let graph = BoundaryGraph { chains: vec![c0, c1, c2], faces: Vec::new() };
        let mut fitted = vec![
            FittedChain {
                segs: vec![PrimitiveSeg::Cubic {
                    p0: Pt { x: 10.0, y: 20.0 },
                    c1: Pt { x: 13.0, y: 20.0 },
                    c2: Pt { x: 17.0, y: 19.2 }, // angled toward j0
                    p3: Pt { x: 20.0, y: 20.0 },
                }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Cubic {
                    p0: Pt { x: 20.0, y: 20.0 },
                    c1: Pt { x: 23.0, y: 19.2 }, // 30 deg kink against c0!
                    c2: Pt { x: 27.0, y: 20.0 },
                    p3: Pt { x: 30.0, y: 20.0 },
                }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Line {
                    p0: Pt { x: 20.0, y: 20.0 },
                    p1: Pt { x: 20.0, y: 30.0 },
                }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
        ];
        // Region 0 = bright red pill (above both c0 & c1), Region 1 & 2 = faint pink halos below
        let mk_reg = |id: usize, r: u8, g: u8, b: u8| RegionInfo {
            id, area: 100, paint: Paint::Solid(Rgb { r, g, b }),
            mean_rgb: Rgb { r, g, b }, is_thin: false, touches_border: false, bbox: [0, 0, 10, 10],
        };
        let seg_res = SegmentationResult {
            w2: 100, h2: 100, labels: Vec::new(),
            regions: vec![mk_reg(0, 245, 17, 10), mk_reg(1, 254, 207, 200), mk_reg(2, 254, 224, 215)],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let chain_sides = vec![(Some(0), Some(1)), (Some(0), Some(2)), (Some(2), Some(1))];
        let jgraph = JunctionGraph::build(&graph, &fitted, 100, 100, 2.0);
        let locked = vec![false; 3];
        align_cross_junction_g1(&graph, &mut fitted, &jgraph, &chain_sides, &locked, &seg_res, false);

        // Verify shared vertex stayed bit-exact (seam = 0) AND handles are now G1 collinear!
        let p_end0 = seg_end(fitted[0].segs[0]);
        let p_start1 = seg_start(fitted[1].segs[0]);
        assert!(p_end0.dist(Pt { x: 20.0, y: 20.0 }) < 1e-12);
        assert!(p_start1.dist(Pt { x: 20.0, y: 20.0 }) < 1e-12);
        let t0 = seg_end_tangent(fitted[0].segs[0]).unwrap();
        let t1 = seg_start_tangent(fitted[1].segs[0]).unwrap();
        assert!(t0.dot(t1) > 0.999, "Cross-T-junction not G1 aligned: dot={}", t0.dot(t1));
    }

    #[test]
    fn test_concave_notch_protects_curved_glyph_counter_bowls() {
        use crate::topology::{BoundaryGraph, SharedChain};
        // Closed CW glyph-'c'-like counter: two curved inner Cubics separated by a 1.78px horizontal cap
        let chain = SharedChain { id: 0, pts: Vec::new(), closed: true };
        let graph = BoundaryGraph { chains: vec![chain], faces: Vec::new() };
        let mut fitted = vec![FittedChain {
            segs: vec![
                // Outer top arch CW
                PrimitiveSeg::Cubic {
                    p0: Pt { x: 1146.3, y: 622.6 },
                    c1: Pt { x: 1147.3, y: 618.0 },
                    c2: Pt { x: 1152.5, y: 618.0 },
                    p3: Pt { x: 1154.8, y: 621.5 },
                },
                // Top inner counter curve (genuinely curved Cubic, NOT a straight arrowhead back!)
                PrimitiveSeg::Cubic {
                    p0: Pt { x: 1154.8, y: 621.5 },
                    c1: Pt { x: 1153.2, y: 623.2 },
                    c2: Pt { x: 1152.4, y: 621.9 },
                    p3: Pt { x: 1151.64, y: 621.04 },
                },
                // Short 1.78px cap at top of inner counter
                PrimitiveSeg::Line {
                    p0: Pt { x: 1151.64, y: 621.04 },
                    p1: Pt { x: 1149.86, y: 621.00 },
                },
                // Left inner counter bowl (genuinely curved Cubic!)
                PrimitiveSeg::Cubic {
                    p0: Pt { x: 1149.86, y: 621.00 },
                    c1: Pt { x: 1148.5, y: 623.0 },
                    c2: Pt { x: 1148.5, y: 626.0 },
                    p3: Pt { x: 1150.43, y: 628.07 },
                },
                // Bottom outer arch closing loop
                PrimitiveSeg::Cubic {
                    p0: Pt { x: 1150.43, y: 628.07 },
                    c1: Pt { x: 1146.0, y: 630.0 },
                    c2: Pt { x: 1145.5, y: 626.0 },
                    p3: Pt { x: 1146.3, y: 622.6 },
                },
            ],
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
            softness: 0.0,
        }];
        sharpen_freestanding_arrow_tips(&graph, &mut fitted, None);
        assert_eq!(
            fitted[0].segs.len(),
            5,
            "Curved glyph counter must NOT be collapsed into a V-spike!"
        );
        // Verify top-inner counter anchor stayed at y ~ 621.0 (not shot up to 619.96)
        assert!((seg_start(fitted[0].segs[3]).y - 621.0).abs() < 1e-4);
    }

    #[test]
    fn test_soft_chain_dewiggle_and_silky_refit_preserves_endpoints() {
        // 1) S-wiggle cubic (chord = 6px, c1 above chord +0.9, c2 below chord -0.9)
        let wig = PrimitiveSeg::Cubic {
            p0: Pt { x: 10.0, y: 20.0 },
            c1: Pt { x: 12.0, y: 20.9 },
            c2: Pt { x: 14.0, y: 19.1 },
            p3: Pt { x: 16.0, y: 20.0 },
        };
        let fixed = dewiggle_soft_cubic(wig, 0.35).expect("should detect and damp S-wiggle");
        if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = fixed {
            assert!(p0.dist(Pt { x: 10.0, y: 20.0 }) < 1e-12);
            assert!(p3.dist(Pt { x: 16.0, y: 20.0 }) < 1e-12);
            assert!((c1.y - 20.0).abs() < 0.35, "c1 lateral excursion not damped: {}", c1.y);
            assert!((c2.y - 20.0).abs() < 0.35, "c2 lateral excursion not damped: {}", c2.y);
        } else {
            panic!("Expected Cubic");
        }

        // 2) Smooth 6-segment wavy open arc -> silky refit reduces segments and preserves endpoints bit-exact
        let mut wavy_segs = Vec::new();
        let n_seg = 6usize;
        let pts: Vec<Pt> = (0..=n_seg)
            .map(|i| {
                let t = i as f64 / n_seg as f64;
                let x = 10.0 + 30.0 * t;
                let base_y = 20.0 + 6.0 * (std::f64::consts::PI * t).sin();
                let jitter = if i == 0 || i == n_seg {
                    0.0
                } else if i % 2 == 0 {
                    0.35
                } else {
                    -0.35
                };
                Pt { x, y: base_y + jitter }
            })
            .collect();
        for w in pts.windows(2) {
            wavy_segs.push(PrimitiveSeg::Line { p0: w[0], p1: w[1] });
        }
        let refit = refit_soft_chain_silky(&wavy_segs, false, 0.85)
            .expect("soft wavy chain should refit into fewer smooth cubics");
        assert!(refit.len() < wavy_segs.len(), "Expected fewer segs, got {}", refit.len());
        assert!(seg_start(refit[0]).dist(pts[0]) < 1e-12, "Start endpoint drifted!");
        assert!(seg_end(*refit.last().unwrap()).dist(*pts.last().unwrap()) < 1e-12, "End endpoint drifted!");
    }

    #[test]
    fn test_regularize_circular_faces_heals_notched_sphere_zero_seam() {
        use crate::color::Rgb;
        use crate::segment::{GradientStop, Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, ChainRef, FaceLoop, GridPt, RegionFace, SharedChain};

        // Synthetic 3D RadialGradient sphere centered at (50, 50), r = 15, split into 4 open CW chains
        // with a flat chord + inward rim notch on chain 0 + a transverse wireframe chain touching j0.
        let cx = 50.0f64;
        let cy = 50.0f64;
        let r = 15.0f64;
        let angs = [0.0f64, std::f64::consts::FRAC_PI_2, std::f64::consts::PI, 1.5 * std::f64::consts::PI];
        let jpts: Vec<Pt> = angs
            .iter()
            .map(|&a| Pt { x: cx + r * a.cos(), y: cy + r * a.sin() })
            .collect();
        let to_grid = |p: Pt| GridPt { x: (p.x * 2.0).round() as i32, y: (p.y * 2.0).round() as i32 };
        let mk_arc = |a0: f64, a1: f64, notch: bool| -> Vec<PrimitiveSeg> {
            let mut segs = Vec::new();
            let n = 6usize;
            for i in 0..n {
                let t0 = a0 + (a1 - a0) * (i as f64 / n as f64);
                let t1 = a0 + (a1 - a0) * ((i + 1) as f64 / n as f64);
                let r0 = if notch && i == 3 { r - 1.4 } else { r };
                let r1 = if notch && i == 2 { r - 1.4 } else { r };
                segs.push(PrimitiveSeg::Line {
                    p0: Pt { x: cx + r0 * t0.cos(), y: cy + r0 * t0.sin() },
                    p1: Pt { x: cx + r1 * t1.cos(), y: cy + r1 * t1.sin() },
                });
            }
            segs
        };

        let chains = vec![
            SharedChain { id: 0, pts: vec![to_grid(jpts[0]), to_grid(jpts[1])], closed: false },
            SharedChain { id: 1, pts: vec![to_grid(jpts[1]), to_grid(jpts[2])], closed: false },
            SharedChain { id: 2, pts: vec![to_grid(jpts[2]), to_grid(jpts[3])], closed: false },
            SharedChain { id: 3, pts: vec![to_grid(jpts[3]), to_grid(jpts[0])], closed: false },
            // Transverse wireframe bond touching jpts[0] = (65, 50)
            SharedChain { id: 4, pts: vec![to_grid(jpts[0]), GridPt { x: 170, y: 100 }], closed: false },
        ];
        let face0 = RegionFace {
            region_id: 0,
            loops: vec![FaceLoop {
                chains: (0..4).map(|id| ChainRef { chain_id: id, forward: true }).collect(),
                closed_pts_count: 24,
                signed_area: std::f64::consts::PI * r * r,
                nbr_regions: vec![1],
            }],
        };
        let graph = BoundaryGraph { chains, faces: vec![face0] };
        let mut fitted = vec![
            FittedChain { segs: mk_arc(angs[0], angs[1], true), circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: mk_arc(angs[1], angs[2], false), circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: mk_arc(angs[2], angs[3], false), circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: mk_arc(angs[3], 2.0 * std::f64::consts::PI, false), circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: jpts[0], p1: Pt { x: 85.0, y: 50.0 } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
        ];
        // Synthetic 2x image (200x200) with crisp blue sphere on white background
        let w = 200usize;
        let h = 200usize;
        let mut rgb = vec![255u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let x1x = (x as f64 + 0.5) / 2.0;
                let y1x = (y as f64 + 0.5) / 2.0;
                let d = ((x1x - cx).powi(2) + (y1x - cy).powi(2)).sqrt();
                if d <= r {
                    let c = (y * w + x) * 3;
                    rgb[c] = 85; rgb[c + 1] = 155; rgb[c + 2] = 232;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale: 2.0 };
        let seg_res = SegmentationResult {
            w2: w, h2: h, labels: Vec::new(),
            regions: vec![
                RegionInfo {
                    id: 0,
                    area: (std::f64::consts::PI * r * r * 4.0).round() as usize,
                    paint: Paint::RadialGradient {
                        cx: cx as f32, cy: cy as f32, fx: (cx - 4.0) as f32, fy: (cy - 4.0) as f32, r: r as f32,
                        sy: 1.0, angle_deg: 0.0,
                        stops: vec![
                            GradientStop { offset: 0.0, color: Rgb { r: 240, g: 250, b: 255 } },
                            GradientStop { offset: 1.0, color: Rgb { r: 85, g: 155, b: 232 } },
                        ],
                    },
                    mean_rgb: Rgb { r: 120, g: 180, b: 240 },
                    is_thin: false, touches_border: false, bbox: [70, 70, 130, 130],
                },
                RegionInfo {
                    id: 1, area: 35000, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }),
                    mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w, h],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 1,
        };
        let chain_sides = vec![(Some(1), Some(0)), (Some(1), Some(0)), (Some(1), Some(0)), (Some(1), Some(0)), (Some(1), Some(1))];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w as i32, h as i32, 2.0);
        let mut locked = vec![false; 5];
        regularize_circular_faces(&graph, &mut fitted, &mut jgraph, &chain_sides, &mut locked, &img, &seg_res);

        // Verify all 4 sphere chains collapsed to 1 exact circular Cubic each, notch healed, and seam = 0!
        for cid in 0..4 {
            assert!(locked[cid], "Sphere chain {} should be regularized & locked", cid);
            assert_eq!(fitted[cid].segs.len(), 1, "Quarter-circle chain {} should emit 1 exact Kappa cubic", cid);
            if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = fitted[cid].segs[0] {
                let mid = eval_cubic(p0, c1, c2, p3, 0.5);
                let dist_r = (((mid.x - cx).powi(2) + (mid.y - cy).powi(2)).sqrt() - r).abs();
                assert!(dist_r < 0.25, "Notch on chain {} not healed to true circle: err={:.3}", cid, dist_r);
            } else {
                panic!("Expected Cubic arc");
            }
        }
        // Transverse wireframe chain 4 must stay bit-exact connected to sphere chain 0 start!
        assert!(
            seg_start(fitted[4].segs[0]).dist(seg_start(fitted[0].segs[0])) < 1e-12,
            "Transverse bond seam cracked!"
        );
    }

    #[test]
    fn test_find_smooth_through_pair_rejects_faint_halo_hijack() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, GridPt, SharedChain};

        // High-contrast red pill (reg 0 = #f5110a) bordered by two faint pink halos
        // (reg 1 = #fecfc8, reg 2 = #fee0d7, dRGB = 17.5).
        // At junction j0 = (100, 100):
        //   chain 0 (red vs reg1): comes in from upper-right (106, 97) -> (100, 100) [u_out = (+0.89, -0.45)]
        //   chain 1 (red vs reg2): goes left (100, 100) -> (94, 98.5) [u_out = (-0.97, -0.24)]
        //   chain 2 (reg1 vs reg2, faint halo!): exits almost collinearly with chain 1 to (106, 101.5)
        //     [u_out = (+0.97, +0.24), dot(chain1, chain2) = -1.000!]
        // `find_smooth_through_pair` MUST select (chain 0, chain 1) (the red outer silhouette!),
        // NEVER letting faint halo chain 2 hijack chain 1!
        let chains = vec![
            SharedChain { id: 0, pts: vec![GridPt { x: 212, y: 194 }, GridPt { x: 200, y: 200 }], closed: false },
            SharedChain { id: 1, pts: vec![GridPt { x: 200, y: 200 }, GridPt { x: 188, y: 197 }], closed: false },
            SharedChain { id: 2, pts: vec![GridPt { x: 200, y: 200 }, GridPt { x: 212, y: 203 }], closed: false },
        ];
        let graph = BoundaryGraph { chains, faces: Vec::new() };
        let fitted = vec![
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: Pt { x: 106.0, y: 97.0 }, p1: Pt { x: 100.0, y: 100.0 } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: Pt { x: 100.0, y: 100.0 }, p1: Pt { x: 94.0, y: 98.5 } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: Pt { x: 100.0, y: 100.0 }, p1: Pt { x: 106.0, y: 101.5 } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.9,
            },
        ];
        let mk_reg = |id: usize, r: u8, g: u8, b: u8| RegionInfo {
            id, area: 200, paint: Paint::Solid(Rgb { r, g, b }),
            mean_rgb: Rgb { r, g, b }, is_thin: false, touches_border: false, bbox: [0, 0, 20, 20],
        };
        let seg_res = SegmentationResult {
            w2: 300, h2: 300, labels: Vec::new(),
            regions: vec![mk_reg(0, 245, 17, 10), mk_reg(1, 254, 207, 200), mk_reg(2, 254, 224, 215)],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        // Chain 0: left=reg1, right=reg0 (red on right); Chain 1: left=reg2, right=reg0; Chain 2: left=reg1, right=reg2
        let chain_sides = vec![(Some(1), Some(0)), (Some(2), Some(0)), (Some(1), Some(2))];
        let jgraph = JunctionGraph::build(&graph, &fitted, 300, 300, 2.0);
        let j0 = jgraph.chain_endpoints[1].unwrap().0;
        let (a, b, _) = find_smooth_through_pair(j0, &jgraph, &fitted, &chain_sides, &seg_res)
            .expect("should select red silhouette pair");
        let mut pair = [a.cid, b.cid];
        pair.sort();
        assert_eq!(pair, [0, 1], "Faint halo chain 2 hijacked red outer silhouette! Got {:?}", pair);
    }

    #[test]
    fn test_regularize_stemmed_circle_with_26pct_stem_zero_seam() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, ChainRef, FaceLoop, GridPt, RegionFace, SharedChain};

        // Solid red circle with radius 6 centered at (50, 52),
        // crossed by horizontal horizon at y=55.5 and topped by a 2x5px stem (26% of perimeter!).
        let cx = 50.0f64;
        let cy = 52.0f64;
        let r = 6.0f64;
        // Two horizon junctions at y = 55.2 (theta ~ 0.56 rad and pi - 0.56 = 2.58 rad)
        let a_r = 0.56f64;
        let a_l = std::f64::consts::PI - a_r;
        let jr = Pt { x: cx + r * a_r.cos(), y: cy + r * a_r.sin() };
        let jl = Pt { x: cx + r * a_l.cos(), y: cy + r * a_l.sin() };
        let to_g = |p: Pt| GridPt { x: (p.x * 2.0).round() as i32, y: (p.y * 2.0).round() as i32 };
        let stem_l_base = Pt { x: 49.0, y: cy - (r * r - 1.0f64).sqrt() };
        let stem_r_base = Pt { x: 51.0, y: cy - (r * r - 1.0f64).sqrt() };
        let stem_l_top = Pt { x: 49.0, y: stem_l_base.y - 5.0 };
        let stem_r_top = Pt { x: 51.0, y: stem_r_base.y - 5.0 };

        // Chain 0: bottom arc (with slight 0.6px egg bulge before regularization!)
        let bot_arc = vec![PrimitiveSeg::Cubic {
            p0: jr,
            c1: Pt { x: 52.5, y: 58.9 },
            c2: Pt { x: 48.0, y: 59.8 },
            p3: jl,
        }];
        // Chain 1: left arc + 3 stem lines + right arc
        let top_stem = vec![
            PrimitiveSeg::Cubic {
                p0: jl,
                c1: Pt { x: 42.9, y: 51.4 },
                c2: Pt { x: 44.5, y: 47.4 },
                p3: stem_l_base,
            },
            PrimitiveSeg::Line { p0: stem_l_base, p1: stem_l_top },
            PrimitiveSeg::Line { p0: stem_l_top, p1: stem_r_top },
            PrimitiveSeg::Line { p0: stem_r_top, p1: stem_r_base },
            PrimitiveSeg::Cubic {
                p0: stem_r_base,
                c1: Pt { x: 55.5, y: 47.4 },
                c2: Pt { x: 57.1, y: 51.4 },
                p3: jr,
            },
        ];
        let chains = vec![
            SharedChain { id: 0, pts: vec![to_g(jr), to_g(jl)], closed: false },
            SharedChain { id: 1, pts: vec![to_g(jl), to_g(jr)], closed: false },
            // Transverse horizon chain from jr outward
            SharedChain { id: 2, pts: vec![to_g(jr), GridPt { x: 140, y: to_g(jr).y }], closed: false },
        ];
        let face0 = RegionFace {
            region_id: 0,
            loops: vec![FaceLoop {
                chains: vec![
                    ChainRef { chain_id: 0, forward: true },
                    ChainRef { chain_id: 1, forward: true },
                ],
                closed_pts_count: 40,
                signed_area: std::f64::consts::PI * r * r + 10.0,
                nbr_regions: vec![1, 2],
            }],
        };
        let graph = BoundaryGraph { chains, faces: vec![face0] };
        let mut fitted = vec![
            FittedChain { segs: bot_arc, circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: top_stem, circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: jr, p1: Pt { x: 70.0, y: jr.y } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
        ];
        let w = 200usize;
        let h = 200usize;
        let mut rgb = vec![255u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let x1x = (x as f64 + 0.5) / 2.0;
                let y1x = (y as f64 + 0.5) / 2.0;
                let in_circ = ((x1x - cx).powi(2) + (y1x - cy).powi(2)).sqrt() <= r;
                let in_stem = x1x >= 49.0 && x1x <= 51.0 && y1x >= stem_l_top.y && y1x <= cy;
                let c = (y * w + x) * 3;
                if in_circ || in_stem {
                    rgb[c] = 239; rgb[c + 1] = 67; rgb[c + 2] = 67;
                } else if y1x > jr.y {
                    rgb[c] = 239; rgb[c + 1] = 249; rgb[c + 2] = 255;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale: 2.0 };
        let mk_reg = |id: usize, area: usize, r_: u8, g_: u8, b_: u8, tb: bool| RegionInfo {
            id, area, paint: Paint::Solid(Rgb { r: r_, g: g_, b: b_ }),
            mean_rgb: Rgb { r: r_, g: g_, b: b_ }, is_thin: false, touches_border: tb, bbox: [0, 0, w, h],
        };
        let seg_res = SegmentationResult {
            w2: w, h2: h, labels: Vec::new(),
            regions: vec![
                mk_reg(0, ((std::f64::consts::PI * r * r + 10.0) * 4.0) as usize, 239, 67, 67, false),
                mk_reg(1, 20000, 255, 255, 255, true),
                mk_reg(2, 20000, 239, 249, 255, true),
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let chain_sides = vec![(Some(2), Some(0)), (Some(1), Some(0)), (Some(1), Some(2))];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w as i32, h as i32, 2.0);
        let mut locked = vec![false; 3];
        regularize_circular_faces(&graph, &mut fitted, &mut jgraph, &chain_sides, &mut locked, &img, &seg_res);

        assert!(locked[0] && locked[1], "Stemmed circle arcs should regularize & lock even with 26% stem!");
        // Bottom arc midpoint must now lie cleanly on y ~ cy + r = 58.0 (egg bulge eliminated!)
        let mut max_y = 0.0f64;
        for &s in &fitted[0].segs {
            if let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = s {
                for k in 0..=8 {
                    let q = eval_cubic(p0, c1, c2, p3, k as f64 / 8.0);
                    max_y = max_y.max(q.y);
                }
            }
        }
        assert!((max_y - (cy + r)).abs() < 0.30, "Bottom bulge not eliminated: max_y={:.3} vs {:.3}", max_y, cy + r);
        // Transverse horizon chain 2 stays bit-exact synced (`seam = 0`)
        assert!(seg_start(fitted[2].segs[0]).dist(seg_start(fitted[0].segs[0])) < 1e-12);
    }

    #[test]
    fn test_fair_through_wall_bridges_micro_stub_and_fairs_ribbon_zero_seam() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, GridPt, SharedChain};

        // High-contrast red silhouette (reg 0 = #f5110a) on right, grazing pale-pink halo (reg 1 = #fecfc8,
        // reg 2 = #fee0d7) on left, with a 0.5px inward step-notch micro-chain (cid 1) between j1 and j2:
        //   cid 0: (10, 20) -> (20, 20.6) [inward dip at j1!]
        //   cid 1: (20, 20.6) -> (20.5, 20.6) [0.5px micro-stub!]
        //   cid 2: (20.5, 20.6) -> (30, 20) [returns to y=20]
        //   cid 3: halo exiting j1 up to (20, 12)
        //   cid 4: halo exiting j2 up to (20.5, 12)
        let to_g = |x: f64, y: f64| GridPt { x: (x * 2.0).round() as i32, y: (y * 2.0).round() as i32 };
        let chains = vec![
            SharedChain { id: 0, pts: vec![to_g(10.0, 20.0), to_g(20.0, 20.6)], closed: false },
            SharedChain { id: 1, pts: vec![to_g(20.0, 20.6), to_g(20.5, 20.6)], closed: false },
            SharedChain { id: 2, pts: vec![to_g(20.5, 20.6), to_g(30.0, 20.0)], closed: false },
            SharedChain { id: 3, pts: vec![to_g(20.0, 20.6), to_g(20.0, 12.0)], closed: false },
            SharedChain { id: 4, pts: vec![to_g(20.5, 20.6), to_g(20.5, 12.0)], closed: false },
        ];
        let graph = BoundaryGraph { chains, faces: Vec::new() };
        let mk_line = |x0: f64, y0: f64, x1: f64, y1: f64| FittedChain {
            segs: vec![PrimitiveSeg::Line { p0: Pt { x: x0, y: y0 }, p1: Pt { x: x1, y: y1 } }],
            circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
        };
        let mut fitted = vec![
            mk_line(10.0, 20.0, 20.0, 20.6),
            mk_line(20.0, 20.6, 20.5, 20.6),
            mk_line(20.5, 20.6, 30.0, 20.0),
            mk_line(20.0, 20.6, 20.0, 12.0),
            mk_line(20.5, 20.6, 20.5, 12.0),
        ];
        let mk_reg = |id: usize, r: u8, g: u8, b: u8| RegionInfo {
            id, area: 300, paint: Paint::Solid(Rgb { r, g, b }),
            mean_rgb: Rgb { r, g, b }, is_thin: false, touches_border: false, bbox: [0, 0, 80, 80],
        };
        let seg_res = SegmentationResult {
            w2: 100, h2: 100, labels: Vec::new(),
            regions: vec![mk_reg(0, 245, 17, 10), mk_reg(1, 254, 207, 200), mk_reg(2, 254, 224, 215)],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        // Red reg 0 is on RIGHT of cid 0, 1, 2; halos reg 1/2 on LEFT
        let chain_sides = vec![
            (Some(2), Some(0)),
            (Some(1), Some(0)),
            (Some(2), Some(0)),
            (Some(2), Some(1)),
            (Some(1), Some(2)),
        ];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, 100, 100, 2.0);
        let locked = vec![false; 5];
        let dummy_rgb = vec![255u8; 100 * 100 * 3];
        let dummy_img = BilinearImage { rgb: &dummy_rgb, w: 100, h: 100, scale: 2.0 };
        let mut flags_off = OptimizeFlags::v15_default();
        flags_off.micro_stub_bridge = false;
        fair_through_wall_junctions(&graph, &mut fitted, &mut jgraph, &chain_sides, &locked, &seg_res, &dummy_img, 2.0, flags_off);
        assert!((seg_start(fitted[1].segs[0]).y - 20.6).abs() < 1e-9, "OFF flag must leave micro-stub untouched!");

        let mut flags_on = OptimizeFlags::v15_default();
        flags_on.micro_stub_bridge = true;
        fair_through_wall_junctions(&graph, &mut fitted, &mut jgraph, &chain_sides, &locked, &seg_res, &dummy_img, 2.0, flags_on);

        // Both micro-stub endpoints should pull cleanly up toward y ~ 20.0..20.3 AND stay bit-exact synced!
        let p_j1 = seg_start(fitted[1].segs[0]);
        let p_j2 = seg_end(fitted[1].segs[0]);
        assert!(p_j1.y < 20.42 && p_j2.y < 20.42, "Inward micro-stub notch was not bridged: y1={:.3} y2={:.3}", p_j1.y, p_j2.y);
        assert!(p_j1.dist(seg_end(fitted[0].segs[0])) < 1e-12 && p_j1.dist(seg_start(fitted[3].segs[0])) < 1e-12, "Seam cracked at j1!");
        assert!(p_j2.dist(seg_start(fitted[2].segs[0])) < 1e-12 && p_j2.dist(seg_start(fitted[4].segs[0])) < 1e-12, "Seam cracked at j2!");
    }

    #[test]
    fn test_single_wall_cubic_poly_eliminates_join_kink_zero_seam() {
        use crate::topology::{BoundaryGraph, GridPt, SharedChain};
        // 3 consecutive chains along a gentle parabolic wall with a 1.0px zigzag kink at middle junctions:
        // (0, 10) -> (10, 11.4) -> (20, 10.6) -> (30, 10)
        let to_g = |x: f64, y: f64| GridPt { x: (x * 2.0).round() as i32, y: (y * 2.0).round() as i32 };
        let chains = vec![
            SharedChain { id: 0, pts: vec![to_g(0.0, 10.0), to_g(10.0, 11.4)], closed: false },
            SharedChain { id: 1, pts: vec![to_g(10.0, 11.4), to_g(20.0, 10.6)], closed: false },
            SharedChain { id: 2, pts: vec![to_g(20.0, 10.6), to_g(30.0, 10.0)], closed: false },
        ];
        let graph = BoundaryGraph { chains, faces: Vec::new() };
        let mk_line = |x0: f64, y0: f64, x1: f64, y1: f64| FittedChain {
            segs: vec![PrimitiveSeg::Line { p0: Pt { x: x0, y: y0 }, p1: Pt { x: x1, y: y1 } }],
            circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
        };
        let mut fitted = vec![
            mk_line(0.0, 10.0, 10.0, 11.4),
            mk_line(10.0, 11.4, 20.0, 10.6),
            mk_line(20.0, 10.6, 30.0, 10.0),
        ];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, 100, 100, 2.0);
        let wall = vec![(0usize, true), (1usize, true), (2usize, true)];
        let (j_ups, c_ups) = fit_single_wall_cubic_poly(&wall, &fitted, &jgraph)
            .expect("Single-wall polynomial fit must succeed");
        for (jid, pos) in j_ups {
            jgraph.pos[jid] = pos;
        }
        jgraph.sync_to_chains(&mut fitted);
        for (cid, segs) in c_ups {
            fitted[cid].segs = segs;
        }
        jgraph.sync_to_chains(&mut fitted);

        // Check C1 continuity at BOTH internal joins (join angle < 0.5 deg) & bit-exact endpoints!
        for w in fitted.windows(2) {
            let p_end = seg_end(w[0].segs[0]);
            let p_st = seg_start(w[1].segs[0]);
            assert!(p_end.dist(p_st) < 1e-12, "Seam cracked at join!");
            let t0 = seg_end_tangent(w[0].segs[0]).unwrap();
            let t1 = seg_start_tangent(w[1].segs[0]).unwrap();
            let deg = t0.dot(t1).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(deg < 0.5, "Internal join angle must be ~0 deg, got {:.3}", deg);
        }
        // Terminal endpoints stay locked bit-exact
        assert!(seg_start(fitted[0].segs[0]).dist(Pt { x: 0.0, y: 10.0 }) < 1e-12);
        assert!(seg_end(fitted[2].segs[0]).dist(Pt { x: 30.0, y: 10.0 }) < 1e-12);
    }

    #[test]
    fn test_handle_clamp_preserves_180deg_semicircle_o_glyph_and_capsule_cap() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        use crate::topology::{BoundaryGraph, GridPt, SharedChain};

        // Exact 180-deg semicircle cubic (e.g. 'O' bottom bowl or capsule cap, r=6, chord=12):
        // Analytical Bezier handle length is (4/3)*r = 8.0 = 0.667 * chord!
        // Even with handle_clamp=true, smooth 180-deg semicircular arcs MUST NOT shrink!
        let to_g = |x: f64, y: f64| GridPt { x: (x * 2.0).round() as i32, y: (y * 2.0).round() as i32 };
        let p0 = Pt { x: 20.0, y: 20.0 };
        let p3 = Pt { x: 32.0, y: 20.0 };
        let c1 = Pt { x: 20.0, y: 28.0 }; // 0.667 * chord = 8.0 downward!
        let c2 = Pt { x: 32.0, y: 28.0 };
        let chains = vec![
            SharedChain { id: 0, pts: vec![to_g(20.0, 20.0), to_g(32.0, 20.0)], closed: false },
            SharedChain { id: 1, pts: vec![to_g(20.0, 10.0), to_g(20.0, 20.0)], closed: false },
            SharedChain { id: 2, pts: vec![to_g(20.0, 20.0), to_g(12.0, 20.0)], closed: false },
        ];
        let graph = BoundaryGraph { chains, faces: Vec::new() };
        let mut fitted = vec![
            FittedChain {
                segs: vec![PrimitiveSeg::Cubic { p0, c1, c2, p3 }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0: Pt { x: 20.0, y: 10.0 }, p1: p0 }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
            FittedChain {
                segs: vec![PrimitiveSeg::Line { p0, p1: Pt { x: 12.0, y: 20.0 } }],
                circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0,
            },
        ];
        let mk_reg = |id: usize, r: u8, g: u8, b: u8| RegionInfo {
            id, area: 300, paint: Paint::Solid(Rgb { r, g, b }),
            mean_rgb: Rgb { r, g, b }, is_thin: false, touches_border: false, bbox: [0, 0, 100, 100],
        };
        let seg_res = SegmentationResult {
            w2: 100, h2: 100, labels: Vec::new(),
            regions: vec![mk_reg(0, 164, 49, 43), mk_reg(1, 252, 225, 226), mk_reg(2, 250, 210, 212)],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let chain_sides = vec![(Some(1), Some(0)), (Some(2), Some(0)), (Some(2), Some(1))];
        let jgraph = JunctionGraph::build(&graph, &fitted, 100, 100, 2.0);
        let locked = vec![false; 3];
        align_cross_junction_g1(&graph, &mut fitted, &jgraph, &chain_sides, &locked, &seg_res, true);
        if let PrimitiveSeg::Cubic { c1: nc1, .. } = fitted[0].segs[0] {
            let hlen = nc1.dist(p0);
            assert!(hlen >= 5.3, "180-deg semicircle handle was crushed! hlen={:.2}", hlen);
        } else {
            panic!("Expected cubic");
        }
    }

    #[test]
    fn test_chain_has_sharp_interior_turn_protects_ribbon_tip_and_allows_smooth_wall() {
        // A hairpin ribbon tip spans two consecutive segments.
        let tip_chain = vec![
            PrimitiveSeg::Line { p0: Pt { x: 20.0, y: 10.0 }, p1: Pt { x: 10.0, y: 12.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 10.0, y: 12.0 }, p1: Pt { x: 18.0, y: 8.5 } },
        ];
        assert!(
            chain_has_sharp_interior_turn(&tip_chain, 48.0),
            "Hairpin ribbon tip inside a single chain MUST be protected!"
        );
        // Smooth slightly-curved wall segment (gentle 12-deg bend)
        let smooth_wall = vec![
            PrimitiveSeg::Cubic {
                p0: Pt { x: 10.0, y: 10.0 },
                c1: Pt { x: 13.3, y: 10.4 },
                c2: Pt { x: 16.6, y: 10.6 },
                p3: Pt { x: 20.0, y: 10.5 },
            },
            PrimitiveSeg::Cubic {
                p0: Pt { x: 20.0, y: 10.5 },
                c1: Pt { x: 23.3, y: 10.4 },
                c2: Pt { x: 26.6, y: 10.1 },
                p3: Pt { x: 30.0, y: 9.6 },
            },
        ];
        assert!(
            !chain_has_sharp_interior_turn(&smooth_wall, 48.0),
            "Gentle smooth wall must be allowed into continuous ribbon wall fit!"
        );
    }

    #[test]
    fn test_near_axis_line_snap_fixes_tilted_plot_axis_zero_seam() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo};
        use crate::topology::{ChainRef, FaceLoop, RegionFace, SharedChain};
        // Synthetic 160x60 2x image (80x30 1x) with crisp exact horizontal edge at y = 15.0 (1x)
        let (w, h, scale) = (160usize, 60usize, 2.0f64);
        let true_y = 15.0f64;
        let c_top = [255.0, 255.0, 255.0];
        let c_bot = [15.0, 23.0, 42.0];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let y1x = (y as f64 + 0.5) / scale;
            let (a, _) = aa_alpha_and_deriv(y1x - true_y);
            for x in 0..w {
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (c_top[c] + a * (c_bot[c] - c_top[c])).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let img = BilinearImage { rgb: &rgb, w, h, scale };
        let j0 = Pt { x: 10.0, y: 15.48 }; // Displace this endpoint vertically by 0.48 px.
        let j1 = Pt { x: 70.0, y: 14.96 };
        let graph = BoundaryGraph {
            chains: vec![
                SharedChain { id: 0, pts: vec![GridPt { x: 20, y: 30 }, GridPt { x: 140, y: 30 }], closed: false },
                SharedChain { id: 1, pts: vec![GridPt { x: 140, y: 30 }, GridPt { x: 20, y: 30 }], closed: false },
            ],
            faces: vec![
                RegionFace {
                    region_id: 0,
                    loops: vec![FaceLoop {
                        chains: vec![ChainRef { chain_id: 0, forward: true }, ChainRef { chain_id: 1, forward: true }],
                        closed_pts_count: 4, signed_area: 500.0, nbr_regions: vec![1],
                    }],
                },
                RegionFace {
                    region_id: 1,
                    loops: vec![FaceLoop {
                        chains: vec![ChainRef { chain_id: 0, forward: false }, ChainRef { chain_id: 1, forward: false }],
                        closed_pts_count: 4, signed_area: 500.0, nbr_regions: vec![0],
                    }],
                },
            ],
        };
        let mut fitted = vec![
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: j0, p1: j1 }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: j1, p1: j0 }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
        ];
        let seg_res = SegmentationResult {
            w2: w, h2: h, labels: Vec::new(),
            regions: vec![
                RegionInfo { id: 0, area: 1000, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: false, bbox: [0, 0, w, h / 2] },
                RegionInfo { id: 1, area: 1000, paint: Paint::Solid(Rgb { r: 15, g: 23, b: 42 }), mean_rgb: Rgb { r: 15, g: 23, b: 42 }, is_thin: false, touches_border: false, bbox: [0, h / 2, w, h] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let chain_sides = vec![(Some(0), Some(1)), (Some(1), Some(0))];
        let locked = vec![false; 2];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w as i32, h as i32, scale);
        snap_long_near_axis_lines(&graph, &mut fitted, &mut jgraph, &chain_sides, &locked, &img, &seg_res);
        let PrimitiveSeg::Line { p0: n0, p1: n1 } = fitted[0].segs[0] else { panic!("Expected line"); };
        let PrimitiveSeg::Line { p0: r0, p1: r1 } = fitted[1].segs[0] else { panic!("Expected line"); };
        assert!((n0.y - n1.y).abs() < 1e-6, "Expected exact horizontal snap: {} vs {}", n0.y, n1.y);
        assert!((n0.y - true_y).abs() < 0.08, "Expected y near {}, got {}", true_y, n0.y);
        assert_eq!(n0.y, r1.y, "Shared junction must stay bit-exact (seam = 0)!");
        assert_eq!(n1.y, r0.y, "Shared junction must stay bit-exact (seam = 0)!");
    }

    #[test]
    fn test_v37a_vascular_tube_color_filter() {
        // Vivid crimson blood vessel wall and pale pink axial specular highlight accepted
        assert!(is_saturated_or_highlight_tube(196.0, 52.0, 48.0));
        assert!(is_saturated_or_highlight_tube(245.0, 198.0, 196.0));
        // Vivid teal/green/blue scientific tubes accepted
        assert!(is_saturated_or_highlight_tube(35.0, 155.0, 120.0));
        // Neutral dark/mid gray, pure black outlines, and tan low-chroma bone rejected
        assert!(!is_saturated_or_highlight_tube(20.0, 20.0, 22.0));
        assert!(!is_saturated_or_highlight_tube(110.0, 112.0, 115.0));
        assert!(!is_saturated_or_highlight_tube(165.0, 148.0, 128.0));
    }

    #[test]
    fn test_v35_emit_circle_chain_arcs_preserves_winding_and_never_collapses() {
        let (cx, cy, r) = (365.0, 295.0, 128.0);
        // Normal CW near-full circle (`a0 < a1` wrapped: ~359.7° CW)
        let p_start = Pt { x: 442.0, y: 194.5 };
        let p_end = Pt { x: 442.5, y: 194.5 };
        let orig_mid = Pt { x: 237.0, y: 295.0 };
        let orig_arc_len = 2.0 * std::f64::consts::PI * r - 0.5;
        // If `cw_in_chain_dir == true` and endpoints sit `p_end` slightly CW of `p_start`
        // (`dtheta_cw ≈ 0.004 rad`), must refuse to flip winding and return None!
        assert!(
            emit_circle_chain_arcs(cx, cy, r, p_start, p_end, true, orig_mid, orig_arc_len).is_none(),
            "must never flip CW/CCW sign when projected endpoints cross on a near-full circle!"
        );
        // With matching `cw_in_chain_dir == false` (CCW ~359.7°), emits full 4-arc CCW circle!
        let arcs = emit_circle_chain_arcs(cx, cy, r, p_start, p_end, false, orig_mid, orig_arc_len)
            .expect("matching CCW near-full circle must emit full 4-arc circle!");
        let (_, new_len) = chain_midpoint_and_len(&arcs);
        assert!(arcs.len() >= 4 && new_len > 700.0, "got {} segs, len={}", arcs.len(), new_len);
        assert!(
            chain_signed_sweep(&arcs, cx, cy) < -5.5,
            "emitted CCW arc must have negative signed sweep!"
        );
    }
}
