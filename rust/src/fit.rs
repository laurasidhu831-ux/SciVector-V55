//! Primitive-first sub-pixel curve fitter:
//!   1. Corner-preserving sub-pixel smoothing (removes 2x pixel staircase while locking junctions & sharp corners)
//!   2. Closed-loop algebraic Circle / Ellipse detection (ribosomes, vesicles, holes, spheres)
//!   3. Corner splitting + Line + Axis-snap (0/90/45 deg)
//!   4. Schneider recursive G1 Cubic Bezier fitting with exact reversible control points.

use crate::segment::{eval_stops, Paint, RegionInfo};
use crate::topology::{GridPt, SharedChain};

#[inline]
pub fn eval_paint_at(paint: &Paint, x1x: f64, y1x: f64) -> [f64; 3] {
    match paint {
        Paint::Solid(c) => [c.r as f64, c.g as f64, c.b as f64],
        Paint::LinearGradient { x1, y1, x2, y2, stops } => {
            let dx = (*x2 - *x1) as f64;
            let dy = (*y2 - *y1) as f64;
            let len2 = (dx * dx + dy * dy).max(1e-6);
            let t = (((x1x - *x1 as f64) * dx + (y1x - *y1 as f64) * dy) / len2).clamp(0.0, 1.0) as f32;
            let c = eval_stops(stops, t);
            [c[0] as f64, c[1] as f64, c[2] as f64]
        }
        Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, stops } => {
            let rr = (*r as f64).max(1e-4);
            let inv_sy = 1.0 / (*sy as f64).max(0.10);
            let dx_p = x1x - *cx as f64;
            let dy_p = y1x - *cy as f64;
            let (xg, yg) = if angle_deg.abs() > 0.1 {
                let rad = (*angle_deg as f64).to_radians();
                let ca = rad.cos();
                let sa = rad.sin();
                (*cx as f64 + ca * dx_p + sa * dy_p, *cy as f64 + (-sa * dx_p + ca * dy_p) * inv_sy)
            } else {
                (x1x, *cy as f64 + dy_p * inv_sy)
            };
            let vx = (*cx - *fx) as f64;
            let vy = (*cy - *fy) as f64;
            let a_coef = (rr * rr - (vx * vx + vy * vy)).max(1e-4);
            let t = if vx.abs() > 1e-4 || vy.abs() > 1e-4 {
                let dx = xg - *fx as f64;
                let dy = yg - *fy as f64;
                let b_coef = dx * vx + dy * vy;
                let c_coef = dx * dx + dy * dy;
                let disc = (b_coef * b_coef + a_coef * c_coef).max(0.0).sqrt();
                ((-b_coef + disc) / a_coef).clamp(0.0, 1.0) as f32
            } else {
                let d = ((xg - *cx as f64).powi(2) + (yg - *cy as f64).powi(2)).sqrt();
                (d / rr).clamp(0.0, 1.0) as f32
            };
            let c = eval_stops(stops, t);
            [c[0] as f64, c[1] as f64, c[2] as f64]
        }
    }
}

pub struct SubpixelRef<'a> {
    pub orig_rgb: &'a [u8],
    pub boundary: &'a [f32],
    pub labels: &'a [i32],
    pub regions: &'a [RegionInfo],
    pub w2: usize,
    pub h2: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Pt {
    pub x: f64,
    pub y: f64,
}

impl Pt {
    #[inline]
    pub fn sub(self, o: Pt) -> Pt {
        Pt { x: self.x - o.x, y: self.y - o.y }
    }
    #[inline]
    pub fn add(self, o: Pt) -> Pt {
        Pt { x: self.x + o.x, y: self.y + o.y }
    }
    #[inline]
    pub fn scale(self, s: f64) -> Pt {
        Pt { x: self.x * s, y: self.y * s }
    }
    #[inline]
    pub fn dot(self, o: Pt) -> f64 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn norm(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    #[inline]
    pub fn dist(self, o: Pt) -> f64 {
        self.sub(o).norm()
    }
    #[inline]
    pub fn normalize(self) -> Pt {
        let n = self.norm();
        if n < 1e-12 {
            Pt { x: 1.0, y: 0.0 }
        } else {
            Pt { x: self.x / n, y: self.y / n }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum PrimitiveSeg {
    Line { p0: Pt, p1: Pt },
    Cubic { p0: Pt, c1: Pt, c2: Pt, p3: Pt },
}

impl PrimitiveSeg {
    #[inline]
    pub fn reversed(self) -> Self {
        match self {
            PrimitiveSeg::Line { p0, p1 } => PrimitiveSeg::Line { p0: p1, p1: p0 },
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => PrimitiveSeg::Cubic {
                p0: p3,
                c1: c2,
                c2: c1,
                p3: p0,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct FittedChain {
    pub segs: Vec<PrimitiveSeg>,
    pub circle_fit: Option<(f64, f64, f64)>, // (cx, cy, r) if clean closed circle
    pub ellipse_fit: Option<(f64, f64, f64, f64)>, // (cx, cy, rx, ry) if clean axis-aligned ellipse
    pub rect_fit: Option<(f64, f64, f64, f64, f64)>, // (x, y, w, h, rx) if clean axis-aligned (rounded) rect
    pub softness: f64, // 0.0 = crisp step edge/card/ink, 1.0 = pure soft interior shading ramp/halo
}

/// Compute a 100% reversal-symmetric boundary `softness in [0.0, 1.0]` directly from the
/// crack pixels flanking `raw_grid`. Returns `0.0` strictly on crisp edges, pastel card sides,
/// thin strokes, small glyphs/micro-dots (`area < 64`), and rigid straight sides; scores `0.5-1.0`
/// on soft interior shading ramps & low-contrast halos so they fair into silky Vectorizer-grade arcs!
fn compute_chain_softness(
    raw_grid: &[GridPt],
    scale: f64,
    sr: &SubpixelRef<'_>,
    max_rigid_len: f64,
) -> f64 {
    // Protect long straight rectangular card/table/divider walls (>= 10px rigid run),
    // while allowing curved soft interior shading ramps & low-contrast halos to fair smoothly!
    if max_rigid_len >= 10.0 || raw_grid.len() < 4 {
        return 0.0;
    }
    let w2 = sr.w2 as i32;
    let h2 = sr.h2 as i32;
    let mut b_vals: Vec<f64> = Vec::with_capacity(raw_grid.len());
    let mut dc_vals: Vec<f64> = Vec::with_capacity(raw_grid.len());
    let mut step1_vals: Vec<f64> = Vec::with_capacity(raw_grid.len());
    let mut sharp_vals: Vec<f64> = Vec::with_capacity(raw_grid.len());
    let mut ramp_vals: Vec<f64> = Vec::with_capacity(raw_grid.len());
    let mut same_hue_votes = 0usize;
    let mut hue_total = 0usize;
    let mut min_area = usize::MAX;

    let sample_rgb = |x: i32, y: i32| -> [f64; 3] {
        let cx = x.clamp(0, w2 - 1) as usize;
        let cy = y.clamp(0, h2 - 1) as usize;
        let o = (cy * sr.w2 + cx) * 3;
        [sr.orig_rgb[o] as f64, sr.orig_rgb[o + 1] as f64, sr.orig_rgb[o + 2] as f64]
    };
    let rgb_dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    // Approximate chromatic opponent vector (R-G, 0.5*(R+G)-B) for fast same-hue test
    let same_hue_interior = |a: [f64; 3], b: [f64; 3]| -> bool {
        let la = 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2];
        let lb = 0.299 * b[0] + 0.587 * b[1] + 0.114 * b[2];
        // Never treat dark-ink-on-white or high-contrast figure-on-white background as same-hue shading
        if (la > 240.0 && lb < 200.0) || (lb > 240.0 && la < 200.0) {
            return false;
        }
        let u_a = a[0] - a[1];
        let v_a = 0.5 * (a[0] + a[1]) - a[2];
        let u_b = b[0] - b[1];
        let v_b = 0.5 * (b[0] + b[1]) - b[2];
        let na = (u_a * u_a + v_a * v_a).sqrt();
        let nb = (u_b * u_b + v_b * v_b).sqrt();
        if na < 18.0 || nb < 18.0 {
            return false;
        }
        (u_a * u_b + v_a * v_b) / (na * nb) >= 0.78
    };

    for w in raw_grid.windows(2) {
        let u = w[0];
        let v = w[1];
        let (ia, ib, s1_a, s1_b, s3_a, s3_b, xa, ya, xb, yb) = if u.y == v.y {
            let y = u.y;
            let x = u.x.min(v.x);
            if y <= 0 || y >= h2 || x < 0 || x >= w2 {
                continue;
            }
            let ia = ((y - 1) as usize) * sr.w2 + (x as usize);
            let ib = (y as usize) * sr.w2 + (x as usize);
            (
                ia,
                ib,
                sample_rgb(x, y - 2),
                sample_rgb(x, y + 1),
                sample_rgb(x, y - 6),
                sample_rgb(x, y + 5),
                (x as f64 + 0.5) / scale,
                ((y - 1) as f64 + 0.5) / scale,
                (x as f64 + 0.5) / scale,
                (y as f64 + 0.5) / scale,
            )
        } else if u.x == v.x {
            let x = u.x;
            let y = u.y.min(v.y);
            if x <= 0 || x >= w2 || y < 0 || y >= h2 {
                continue;
            }
            let ia = (y as usize) * sr.w2 + ((x - 1) as usize);
            let ib = (y as usize) * sr.w2 + (x as usize);
            (
                ia,
                ib,
                sample_rgb(x - 2, y),
                sample_rgb(x + 1, y),
                sample_rgb(x - 6, y),
                sample_rgb(x + 5, y),
                ((x - 1) as f64 + 0.5) / scale,
                (y as f64 + 0.5) / scale,
                (x as f64 + 0.5) / scale,
                (y as f64 + 0.5) / scale,
            )
        } else {
            continue;
        };

        let la = sr.labels[ia];
        let lb = sr.labels[ib];
        if la < 0 || lb < 0 || la == lb {
            continue;
        }
        let ra = &sr.regions[la as usize];
        let rb = &sr.regions[lb as usize];
        min_area = min_area.min(ra.area).min(rb.area);
        b_vals.push(sr.boundary[ia].max(sr.boundary[ib]) as f64);
        let ca = eval_paint_at(&ra.paint, xa, ya);
        let cb = eval_paint_at(&rb.paint, xb, yb);
        let dc = rgb_dist(ca, cb);
        let step_1x = rgb_dist(s1_a, s1_b);
        let step_3x = rgb_dist(s3_a, s3_b);
        let sharp = (step_1x / dc.max(8.0)).min(1.5);
        let ramp_ratio = (step_1x / step_3x.max(12.0)).min(1.5);
        dc_vals.push(dc);
        step1_vals.push(step_1x);
        sharp_vals.push(sharp);
        ramp_vals.push(ramp_ratio);
        hue_total += 1;
        if same_hue_interior(
            [ra.mean_rgb.r as f64, ra.mean_rgb.g as f64, ra.mean_rgb.b as f64],
            [rb.mean_rgb.r as f64, rb.mean_rgb.g as f64, rb.mean_rgb.b as f64],
        ) {
            same_hue_votes += 1;
        }
    }

    if b_vals.len() < 4 {
        return 0.0;
    }
    let median_f64 = |v: &mut [f64]| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let k = v.len();
        if k % 2 == 1 { v[k / 2] } else { 0.5 * (v[k / 2 - 1] + v[k / 2]) }
    };
    // Exact median statistics are 100% reversal-symmetric AND immune to high-boundary endpoint
    // contamination where an interior shading chain touches a crisp outer rim!
    let med_b = median_f64(&mut b_vals);
    let med_dc = median_f64(&mut dc_vals);
    let med_step1 = median_f64(&mut step1_vals);
    let med_sharp = median_f64(&mut sharp_vals);
    let med_ramp = median_f64(&mut ramp_vals);
    let is_same_hue = hue_total > 0 && same_hue_votes * 2 >= hue_total;

    let area_floor = if med_dc < 36.0 && med_step1 < 22.0 { 16 } else { 40 };
    if min_area < area_floor {
        return 0.0;
    }

    // Channel 1: Low-barrier interior ramp (classic V13 criterion)
    let s_chan1 = if med_b < 0.28 && !(max_rigid_len > 0.0 && med_b >= 0.14) {
        let s_b = ((0.28 - med_b) / 0.16).clamp(0.0, 1.0);
        let s_ramp = ((0.62 - med_sharp) / 0.30).clamp(0.0, 1.0);
        let s_lowc = ((42.0 - med_dc) / 24.0).clamp(0.0, 1.0);
        let s_zero_b = ((0.08 - med_b) / 0.06).clamp(0.0, 1.0) * 0.85;
        s_b * s_ramp.max(s_lowc).max(s_zero_b)
    } else {
        0.0
    };

    // Channel 2: Low-contrast curved shading halo (e.g. pale pink #fecfc8 vs #fec2b7, dRGB=17.5,
    // step_1x=3.6 — even when contrast-normalized neural `boundary` fires high!).
    let s_chan2 = if med_dc < 34.0 && med_step1 < 20.0 && med_ramp < 0.58 {
        let sc = ((34.0 - med_dc) / 18.0).clamp(0.0, 1.0);
        let sr_ = ((0.58 - med_ramp) / 0.30).clamp(0.35, 1.0);
        sc * sr_ * 0.92
    } else {
        0.0
    };

    // Channel 3: Wide same-hue interior shading ramp (e.g. blue pill #6caee5 vs #1179df RadialGradient,
    // where 1px step is much smaller than 3px span: `med_ramp < 0.66`, NEVER crisp outer edges at 0.95+!).
    let s_chan3 = if is_same_hue && med_ramp < 0.66 && med_step1 < 95.0 {
        ((0.66 - med_ramp) / 0.28).clamp(0.0, 1.0) * 0.88
    } else {
        0.0
    };

    s_chan1.max(s_chan2).max(s_chan3).clamp(0.0, 1.0)
}

/// Identify true rigid straight sides and sharp 90-degree corners directly on the
/// uniform 2x grid polyline, then perform uniform-step zero-shrinkage Taubin smoothing
/// (adaptive to boundary softness) so both crisp outer contours AND soft interior shading
/// blocks are butter-smooth with ZERO octagonal chamfering and ZERO staircase sawtooths!
fn smooth_subpixel_chain(
    raw_grid: &[GridPt],
    scale: f64,
    closed: bool,
    subpix: Option<&SubpixelRef<'_>>,
) -> (Vec<Pt>, Vec<bool>, Vec<(usize, usize)>, f64) {
    let n = raw_grid.len();
    let mut pts: Vec<Pt> = raw_grid
        .iter()
        .map(|p| Pt {
            x: p.x as f64 / scale,
            y: p.y as f64 / scale,
        })
        .collect();
    if n <= 3 {
        let locked = vec![true; n];
        return (pts, locked, Vec::new(), 0.0);
    }

    // Decompose grid edges into maximal collinear runs: (start_idx, end_idx, dx, dy, len_px)
    // where (dx, dy) is unit grid step in {-1, 0, 1}.
    #[derive(Clone, Copy)]
    struct GridRun {
        s: usize,
        e: usize,
        dx: i32,
        dy: i32,
        len_px: f64,
    }
    let mut runs: Vec<GridRun> = Vec::new();
    let mut i = 0usize;
    while i + 1 < n {
        let dx = (raw_grid[i + 1].x - raw_grid[i].x).signum();
        let dy = (raw_grid[i + 1].y - raw_grid[i].y).signum();
        let mut j = i + 1;
        while j + 1 < n {
            let ndx = (raw_grid[j + 1].x - raw_grid[j].x).signum();
            let ndy = (raw_grid[j + 1].y - raw_grid[j].y).signum();
            if ndx != dx || ndy != dy {
                break;
            }
            j += 1;
        }
        let steps = (j - i) as f64;
        runs.push(GridRun {
            s: i,
            e: j,
            dx,
            dy,
            len_px: steps / scale,
        });
        i = j;
    }

    let nr = runs.len();
    let step_unit = 1.0 / scale + 0.05; // 0.55px at 2x
    let mut locked = vec![false; n];
    let mut locked_corners = vec![false; n];
    let mut rigid_spans: Vec<(usize, usize)> = Vec::new();

    if !closed {
        locked[0] = true;
        locked[n - 1] = true;
        locked_corners[0] = true;
        locked_corners[n - 1] = true;
    }

    let prev_run = |ri: usize| -> Option<GridRun> {
        if ri > 0 {
            Some(runs[ri - 1])
        } else if closed && nr >= 2 {
            Some(runs[nr - 1])
        } else {
            None
        }
    };
    let next_run = |ri: usize| -> Option<GridRun> {
        if ri + 1 < nr {
            Some(runs[ri + 1])
        } else if closed && nr >= 2 {
            Some(runs[0])
        } else {
            None
        }
    };

    // 1. Lock true sharp 90-degree box/arrow/typography corners!
    //    Includes 1.0px font stem tips meeting >= 3.0px stems, while filtering out curved
    //    staircase Z-steps so smooth contours never receive false 90-degree corner splits.
    for ri in 0..nr {
        let cur = runs[ri];
        if let Some(nxt) = next_run(ri) {
            let dot = cur.dx * nxt.dx + cur.dy * nxt.dy;
            let nxt_idx = if ri + 1 < nr {
                Some(ri + 1)
            } else if closed && nr >= 2 {
                Some(0)
            } else {
                None
            };
            let prev_is_z = prev_run(ri)
                .map_or(false, |p| (p.dx * nxt.dx + p.dy * nxt.dy) > 0);
            let next2_is_z = nxt_idx
                .and_then(|ni| next_run(ni))
                .map_or(false, |n2| (n2.dx * cur.dx + n2.dy * cur.dy) > 0);
            let is_sharp_90 = (cur.len_px >= 2.0 && nxt.len_px >= 2.0)
                || (cur.len_px >= 1.0 && nxt.len_px >= 3.0 && !prev_is_z)
                || (cur.len_px >= 3.0 && nxt.len_px >= 1.0 && !next2_is_z);
            if dot == 0 && is_sharp_90 {
                locked[cur.e] = true;
                locked_corners[cur.e] = true;
                if closed && cur.e == n - 1 {
                    locked[0] = true;
                    locked_corners[0] = true;
                }
            }
        }
    }

    // 2. Identify true rigid straight sides (e.g., rectangle & rounded-rectangle straight sides)
    //    WITHOUT EVER locking Z-shaped shallow-diagonal staircases!
    //    Key geometric invariant:
    //      - Rounded-rectangle straight side: both ends curve in the SAME perpendicular direction (U-shape: prev_dir . next_dir < 0 in directed path, i.e., prev_perp == next_perp -> prev.dot(next) < 0!)
    //      - Shallow diagonal staircase tread: left riser enters from one side and right riser exits to the OPPOSITE side (Z-shape: prev_dir == next_dir -> prev.dot(next) > 0!)
    for ri in 0..nr {
        let cur = runs[ri];
        if cur.len_px < 4.0 {
            continue;
        }
        let pr = prev_run(ri);
        let nr_opt = next_run(ri);
        let prev_is_jog = pr.map_or(false, |r| r.len_px <= step_unit);
        let next_is_jog = nr_opt.map_or(false, |r| r.len_px <= step_unit);

        let is_z_staircase = if let (Some(p), Some(nx)) = (pr, nr_opt) {
            // In directed walk: p enters cur, nx leaves cur.
            // Z-staircase (shallow diagonal): p and nx point in the SAME direction (p.dx==nx.dx && p.dy==nx.dy)!
            // U-turn (rounded rect top edge): p goes UP into top edge, nx goes DOWN out of top edge (p.dot(nx) < 0)!
            let same_perp = (p.dx * nx.dx + p.dy * nx.dy) > 0;
            same_perp && (prev_is_jog || next_is_jog)
        } else {
            false
        };
        if is_z_staircase {
            continue; // Shallow diagonal tread -> MUST stay free to smooth into 1 straight diagonal line!
        }

        // Distinguish a true rectangle/rounded-rect straight side from a gentle curve apex!
        // On a gentle curved arc (e.g. curved arrow or cell membrane), the runs beyond the 1-step jogs
        // (`prev2`, `next2`) are parallel Bresenham treads >= 1.8px in the same direction as `cur`.
        let prev2_is_arc_tread = if prev_is_jog {
            let p2_idx = if ri >= 2 {
                Some(ri - 2)
            } else if closed && nr >= 3 {
                Some((ri + nr - 2) % nr)
            } else {
                None
            };
            p2_idx.map_or(false, |idx2| {
                let r2 = runs[idx2];
                (r2.dx * cur.dx + r2.dy * cur.dy) > 0 && r2.len_px >= 1.8
            })
        } else {
            false
        };
        let next2_is_arc_tread = if next_is_jog {
            let n2_idx = if ri + 2 < nr {
                Some(ri + 2)
            } else if closed && nr >= 3 {
                Some((ri + 2) % nr)
            } else {
                None
            };
            n2_idx.map_or(false, |idx2| {
                let r2 = runs[idx2];
                (r2.dx * cur.dx + r2.dy * cur.dy) > 0 && r2.len_px >= 1.8
            })
        } else {
            false
        };
        if prev2_is_arc_tread || next2_is_arc_tread {
            continue; // Gentle curved arc apex -> MUST stay free to fair into one silky Cubic!
        }

        // Rigid straight side if neither end is a jog (>= 4.0px), OR non-arc U-shaped side >= 10.0px!
        if (!prev_is_jog && !next_is_jog) || cur.len_px >= 10.0 {
            // Leave a tiny transition margin at staircase ends so rounded corners flow smoothly
            let trim_s = if prev_is_jog {
                ((1.5 * scale).round() as usize).min((cur.e - cur.s) / 4)
            } else {
                0
            };
            let trim_e = if next_is_jog {
                ((1.5 * scale).round() as usize).min((cur.e - cur.s) / 4)
            } else {
                0
            };
            let ls = cur.s + trim_s;
            let le = cur.e.saturating_sub(trim_e);
            if le > ls && ((le - ls) as f64 / scale) >= 3.5 {
                for k in ls..=le {
                    locked[k] = true;
                }
                rigid_spans.push((ls, le));
            }
        }
    }

    // Compute reversal-symmetric boundary softness (0.0 on crisp/thin/card edges, 0.5-1.0 on soft shading ramps).
    let max_rigid_len = rigid_spans
        .iter()
        .map(|&(s, e)| (e.saturating_sub(s)) as f64 / scale)
        .fold(0.0f64, f64::max);
    let softness = if let Some(sr) = subpix {
        compute_chain_softness(raw_grid, scale, sr, max_rigid_len)
    } else {
        0.0
    };
    // On soft interior shading ramps, release short (< 3.5px) 90-degree staircase locks AND any short
    // (< 12px) axis-aligned tangent rigid locks, then shave 1-2 subpixel hairpin spikes before Taubin
    // fairing! Open chain endpoints stay strictly pinned bit-exact for seam = 0.
    if softness > 0.35 {
        if !rigid_spans.is_empty() && max_rigid_len < 12.0 {
            for &(ls, le) in &rigid_spans {
                for k in ls..=le {
                    let is_open_ep = !closed && (k == 0 || k == n - 1);
                    if !is_open_ep {
                        locked[k] = false;
                        locked_corners[k] = false;
                    }
                }
            }
            rigid_spans.clear();
        }
        for ri in 0..nr {
            let cur = runs[ri];
            if let Some(nxt) = next_run(ri) {
                if cur.len_px < 3.5 || nxt.len_px < 3.5 {
                    let idx = cur.e;
                    let is_open_ep = !closed && (idx == 0 || idx == n - 1);
                    if !is_open_ep {
                        locked[idx] = false;
                        locked_corners[idx] = false;
                        if closed && idx == n - 1 {
                            locked[0] = false;
                            locked_corners[0] = false;
                        }
                    }
                }
            }
        }
        // Shave micro-hairpin spikes (1..3 subpixel reversals where flanking points span < 1.35px)
        // directly on soft interior contours before Taubin fairing; never touches open endpoints!
        let m_loop = if closed { n - 1 } else { n };
        if m_loop >= 6 {
            for _shave in 0..2 {
                let mut shaved = pts.clone();
                for i in 0..m_loop {
                    if locked[i] || (!closed && (i < 2 || i + 2 >= m_loop)) {
                        continue;
                    }
                    let pm = pts[(i + m_loop - 1) % m_loop];
                    let pp = pts[(i + 1) % m_loop];
                    let p2m = pts[(i + m_loop - 2) % m_loop];
                    let p2p = pts[(i + 2) % m_loop];
                    let v1 = pts[i].sub(pm);
                    let v2 = pp.sub(pts[i]);
                    let n1 = v1.norm();
                    let n2 = v2.norm();
                    if n1 > 1e-4 && n2 > 1e-4 && v1.dot(v2) / (n1 * n2) < -0.25 && pm.dist(pp) < 1.2 {
                        shaved[i] = pm.add(pp).scale(0.5);
                    } else if p2m.dist(p2p) < 1.35 && pts[i].dist(p2m.add(p2p).scale(0.5)) > 0.32 {
                        shaved[i] = p2m.add(p2p).scale(0.5);
                    }
                }
                pts = shaved;
                if closed {
                    pts[n - 1] = pts[0];
                }
            }
        }
    }

    // 2.5. Exact Symmetric Sub-Pixel Photometric Iso-Contour Projection:
    //      Projects each non-junction crack vertex toward the exact 50% bilinear color crossing
    //      between its two flanking solid regions in orig_rgb_2x (bit-exact invariant under
    //      forward/reverse chain traversal -> zero seam cracks!).
    let mut projected_cnt = 0usize;
    let m = if closed { n - 1 } else { n };
    if let Some(sr) = subpix {
        let w2 = sr.w2 as i32;
        let h2 = sr.h2 as i32;
        let solve_4tap = |ia2: Option<usize>, ia: usize, ib: usize, ib2: Option<usize>, la: i32, lb: i32, ca: [f64; 3], cb: [f64; 3]| -> Option<f64> {
            let dr = cb[0] - ca[0];
            let dg = cb[1] - ca[1];
            let db = cb[2] - ca[2];
            let d2 = dr * dr + dg * dg + db * db;
            if d2 < 18.0 * 18.0 {
                return None;
            }
            let proj = |pix: usize| -> f64 {
                let c = pix * 3;
                ((sr.orig_rgb[c] as f64 - ca[0]) * dr
                    + (sr.orig_rgb[c + 1] as f64 - ca[1]) * dg
                    + (sr.orig_rgb[c + 2] as f64 - ca[2]) * db)
                    / d2
            };
            let ta = proj(ia);
            let tb = proj(ib);
            let dt = tb - ta;
            // Case 1: exact 50% crossing in central interval [-0.25, +0.25] px
            if dt >= 0.18 && ta <= 0.54 && tb >= 0.46 {
                let s = ((0.5 - ta) / dt).clamp(0.02, 0.98);
                return Some((s - 0.5) / scale);
            }
            // Case 2: discrete 2x crack was shifted 1 step into region `la` -> check [-0.75, -0.25]
            if ta > 0.52 && tb >= ta - 0.05 {
                if let Some(p2) = ia2 {
                    if sr.labels[p2] == la {
                        let ta2 = proj(p2);
                        let dt2 = ta - ta2;
                        if dt2 >= 0.24 && ta2 <= 0.52 && ta >= 0.48 {
                            let u = ((0.5 - ta2) / dt2).clamp(0.38, 1.0);
                            return Some((-1.5 + u) / scale);
                        }
                    }
                }
            }
            // Case 3: discrete 2x crack was shifted 1 step into region `lb` -> check [+0.25, +0.75]
            if tb < 0.48 && ta <= tb + 0.05 {
                if let Some(p2) = ib2 {
                    if sr.labels[p2] == lb {
                        let tb2 = proj(p2);
                        let dt2 = tb2 - tb;
                        if dt2 >= 0.24 && tb <= 0.52 && tb2 >= 0.48 {
                            let u = ((0.5 - tb) / dt2).clamp(0.0, 0.62);
                            return Some((0.5 + u) / scale);
                        }
                    }
                }
            }
            None
        };

        let edge_shift = |u: GridPt, v: GridPt| -> (Option<f64>, Option<f64>) {
            if u.y == v.y {
                // Horizontal crack at y = u.y, x = min(u.x, v.x)
                let y = u.y;
                let x = u.x.min(v.x);
                if y <= 0 || y >= h2 || x < 0 || x >= w2 {
                    return (None, None);
                }
                let ia = ((y - 1) as usize) * sr.w2 + (x as usize);
                let ib = (y as usize) * sr.w2 + (x as usize);
                let la = sr.labels[ia];
                let lb = sr.labels[ib];
                if la < 0 || lb < 0 || la == lb {
                    return (None, None);
                }
                let ia2 = if y >= 2 { Some(((y - 2) as usize) * sr.w2 + (x as usize)) } else { None };
                let ib2 = if y + 1 < h2 { Some(((y + 1) as usize) * sr.w2 + (x as usize)) } else { None };
                let xa = (x as f64 + 0.5) / scale;
                let ya = ((y - 1) as f64 + 0.5) / scale;
                let yb = (y as f64 + 0.5) / scale;
                let ca = eval_paint_at(&sr.regions[la as usize].paint, xa, ya);
                let cb = eval_paint_at(&sr.regions[lb as usize].paint, xa, yb);
                (None, solve_4tap(ia2, ia, ib, ib2, la, lb, ca, cb))
            } else if u.x == v.x {
                // Vertical crack at x = u.x, y = min(u.y, v.y)
                let x = u.x;
                let y = u.y.min(v.y);
                if x <= 0 || x >= w2 || y < 0 || y >= h2 {
                    return (None, None);
                }
                let ia = (y as usize) * sr.w2 + ((x - 1) as usize);
                let ib = (y as usize) * sr.w2 + (x as usize);
                let la = sr.labels[ia];
                let lb = sr.labels[ib];
                if la < 0 || lb < 0 || la == lb {
                    return (None, None);
                }
                let ia2 = if x >= 2 { Some((y as usize) * sr.w2 + ((x - 2) as usize)) } else { None };
                let ib2 = if x + 1 < w2 { Some((y as usize) * sr.w2 + ((x + 1) as usize)) } else { None };
                let xa = ((x - 1) as f64 + 0.5) / scale;
                let xb = (x as f64 + 0.5) / scale;
                let ya = (y as f64 + 0.5) / scale;
                let ca = eval_paint_at(&sr.regions[la as usize].paint, xa, ya);
                let cb = eval_paint_at(&sr.regions[lb as usize].paint, xb, ya);
                (solve_4tap(ia2, ia, ib, ib2, la, lb, ca, cb), None)
            } else {
                (None, None)
            }
        };

        let mut in_rigid = vec![false; n];
        for &(ls, le) in &rigid_spans {
            for k in ls..=le {
                in_rigid[k] = true;
            }
        }

        let num_edges = if closed { m } else { n - 1 };
        let mut e_dx = vec![None; num_edges];
        let mut e_dy = vec![None; num_edges];
        for ei in 0..num_edges {
            let u = raw_grid[ei];
            let v = raw_grid[ei + 1];
            let (dx, dy) = edge_shift(u, v);
            e_dx[ei] = dx;
            e_dy[ei] = dy;
        }

        // 2.5a. 1D Uniform Sub-Pixel Photometric Projection for Rigid Straight Spans:
        //       Computes the robust median perpendicular photometric crossing shift along each
        //       horizontal/vertical rigid straight side and translates the ENTIRE side rigidly
        //       (including exact perpendicular corner intersections!) while keeping T-junction
        //       endpoints pinned bit-exact.
        let mut rigid_dx: Vec<Option<f64>> = vec![None; m];
        let mut rigid_dy: Vec<Option<f64>> = vec![None; m];
        for &(ls, le) in &rigid_spans {
            if le <= ls || le >= n {
                continue;
            }
            if !closed && (ls == 0 || le == n - 1) {
                continue; // Never detach open-chain T-junction endpoints
            }
            let is_horiz = raw_grid[ls].y == raw_grid[le].y;
            let is_vert = raw_grid[ls].x == raw_grid[le].x;
            if !is_horiz && !is_vert {
                continue;
            }
            let mut vals: Vec<f64> = Vec::with_capacity(le - ls);
            for ei in ls..le {
                if ei >= num_edges {
                    break;
                }
                if is_horiz {
                    if let Some(d) = e_dy[ei] {
                        vals.push(d);
                    }
                } else if let Some(d) = e_dx[ei] {
                    vals.push(d);
                }
            }
            let span_edges = le - ls;
            if vals.len() >= 3 && (vals.len() * 100) >= span_edges * 30 {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = vals[vals.len() / 2].clamp(-0.32, 0.32);
                for k in ls..=le {
                    let ki = if closed && k == m { 0 } else { k };
                    if ki < m {
                        if is_horiz {
                            rigid_dy[ki] = Some(med);
                        } else {
                            rigid_dx[ki] = Some(med);
                        }
                    }
                }
            }
        }
        for idx in 0..m {
            let mut moved = false;
            if let Some(dx) = rigid_dx[idx] {
                pts[idx].x += dx;
                moved = true;
            }
            if let Some(dy) = rigid_dy[idx] {
                pts[idx].y += dy;
                moved = true;
            }
            if moved {
                projected_cnt += 1;
            }
        }

        for idx in 0..m {
            if !closed && (idx == 0 || idx == n - 1) {
                continue; // Pin T-junction endpoints bit-exact
            }
            if in_rigid[idx] {
                continue; // Already shifted uniformly above to preserve razor-straight 0/90 deg sides
            }
            let prev_e = if idx == 0 { m - 1 } else { idx - 1 };
            let next_e = idx;
            let mut sx = 0.0;
            let mut cx = 0;
            let mut sy = 0.0;
            let mut cy = 0;
            if let Some(d) = e_dx[prev_e] { sx += d; cx += 1; }
            if next_e < num_edges {
                if let Some(d) = e_dx[next_e] { sx += d; cx += 1; }
            }
            if let Some(d) = e_dy[prev_e] { sy += d; cy += 1; }
            if next_e < num_edges {
                if let Some(d) = e_dy[next_e] { sy += d; cy += 1; }
            }
            // Dampen 4-tap hard-step projection on soft shading ramps where a 1px step model is noisy
            let proj_scale = if softness > 0.35 {
                (1.0 - 0.70 * softness).max(0.15)
            } else {
                1.0
            };
            if cx > 0 {
                pts[idx].x += ((sx / cx as f64) * proj_scale).clamp(-0.30, 0.30);
            }
            if cy > 0 {
                pts[idx].y += ((sy / cy as f64) * proj_scale).clamp(-0.30, 0.30);
            }
            if cx > 0 || cy > 0 {
                projected_cnt += 1;
            }
        }
        if closed {
            pts[m] = pts[0];
        }
    }

    // 3. Corner-preserving scale-adaptive clamped zero-shrinkage Taubin fairing:
    //    First detect unmistakable sharp corners (e.g. arrowhead tips, shaft-head inner notches,
    //    polygon apices) on the sub-pixel projected polyline so smoothing NEVER rounds sharp tips!
    //    Then apply stronger multi-pass zero-shrinkage Taubin fairing on long smooth curves
    //    (eliminating 6-12px pixel micro-wiggles for silky Illustrator-grade sweeps).
    let orig_pts = pts.clone();
    let m = if closed { pts.len() - 1 } else { pts.len() };
    let mut smooth_locked = locked.clone();
    if m >= 6 {
        // Compute cumulative arc length symmetrically for corner locking
        let last_i = if closed { m } else { m - 1 };
        let mut s_arc = vec![0.0f64; last_i + 1];
        for i in 1..=last_i {
            let p_cur = if i == m && closed { pts[0] } else { pts[i] };
            s_arc[i] = s_arc[i - 1] + p_cur.dist(pts[i - 1]);
        }
        let tot = s_arc[last_i];
        let win_s = 1.5f64;
        let win_l = (tot * 0.08).clamp(2.2, 3.6);
        let loop_start = if closed { 0 } else { 1 };
        let loop_end = if closed { m } else { m - 1 };
        for idx in loop_start..loop_end {
            if smooth_locked[idx] {
                continue;
            }
            // Walk symmetrically backward/forward along polyline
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
            let p_bs = walk_back(win_s);
            let p_fs = walk_fwd(win_s);
            let v1s = pts[idx].sub(p_bs);
            let v2s = p_fs.sub(pts[idx]);
            let p_bl = walk_back(win_l);
            let p_fl = walk_fwd(win_l);
            let v1l = pts[idx].sub(p_bl);
            let v2l = p_fl.sub(pts[idx]);
            if v1s.norm() >= 0.8 && v2s.norm() >= 0.8 && v1l.norm() >= 1.2 && v2l.norm() >= 1.2 {
                let th_s = v1s.normalize().dot(v2s.normalize()).clamp(-1.0, 1.0).acos();
                let th_l = v1l.normalize().dot(v2l.normalize()).clamp(-1.0, 1.0).acos();
                // Lock genuine sharp corners (> 56 deg short-scale & > 42 deg medium-scale on crisp edges;
                // raised to ~79 deg / ~66 deg on soft interior shading ramps so 2px bays never lock!).
                let th_s_lim = if softness > 0.35 { 0.98 + 0.40 * softness } else { 0.98 };
                let th_l_lim = if softness > 0.35 { 0.74 + 0.42 * softness } else { 0.74 };
                if th_s > th_s_lim && th_l > th_l_lim {
                    smooth_locked[idx] = true;
                }
            }
        }
        if closed {
            smooth_locked[m] = smooth_locked[0];
        }
    }

    // Compute geometric bounding-box diagonal so multi-scale fairing ONLY runs on genuinely
    // large sweeping curves (cell walls, curved arrows, Golgi folds) OR verified soft interior
    // shading boundaries — NEVER over-smoothing small crisp badges/icons/dots or thin lines!
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &orig_pts[..m] {
        if p.x < bx0 { bx0 = p.x; }
        if p.y < by0 { by0 = p.y; }
        if p.x > bx1 { bx1 = p.x; }
        if p.y > by1 { by1 = p.y; }
    }
    let bbox_diag = ((bx1 - bx0).powi(2) + (by1 - by0).powi(2)).sqrt();

    let well_projected = (projected_cnt as f64) >= 0.35 * (m.max(1) as f64);
    let base_disp = if m > 72 && bbox_diag >= 34.0 {
        0.56f64
    } else if m > 36 && bbox_diag >= 18.0 {
        0.44f64
    } else if well_projected {
        0.30f64
    } else {
        0.38f64
    };
    let max_disp = base_disp + 0.65 * softness;
    // Helper: 100% reversal-symmetric strided ZERO-SHRINKAGE Taubin fairing pass.
    // Only moves vertex `idx` when ALL vertices within `±stride` are unlocked so sharp
    // arrowhead tips, box corners, and T-junctions are NEVER rounded!
    let run_strided_taubin = |pts: &mut Vec<Pt>, stride: usize, iters: usize, lam: f64, mu: f64, clamp_d: f64| {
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
                if smooth_locked[ib] || smooth_locked[ifw] {
                    ok = false;
                    break;
                }
            }
            can_move[idx] = ok;
        }
        for _ in 0..iters {
            for &factor in &[lam, mu] {
                if factor.abs() < 1e-9 {
                    continue;
                }
                let prev_pts = pts.clone();
                for idx in 0..m {
                    if !can_move[idx] {
                        continue;
                    }
                    let ip = if idx >= stride { idx - stride } else { m + idx - stride };
                    let inx = (idx + stride) % m;
                    let avg_x = 0.5 * (prev_pts[ip].x + prev_pts[inx].x);
                    let avg_y = 0.5 * (prev_pts[ip].y + prev_pts[inx].y);
                    let nx = prev_pts[idx].x + factor * (avg_x - prev_pts[idx].x);
                    let ny = prev_pts[idx].y + factor * (avg_y - prev_pts[idx].y);
                    let dx = nx - orig_pts[idx].x;
                    let dy = ny - orig_pts[idx].y;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d > clamp_d {
                        pts[idx].x = orig_pts[idx].x + dx * (clamp_d / d);
                        pts[idx].y = orig_pts[idx].y + dy * (clamp_d / d);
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

    if m >= 4 {
        // Stage 1: Fine 1-ring zero-shrinkage Taubin eliminates 1-2px 2x pixel staircase sawtooths
        let mut iters1 = if m > 72 && bbox_diag >= 34.0 {
            6
        } else if m > 36 && bbox_diag >= 18.0 {
            5
        } else if well_projected {
            4
        } else {
            5
        };
        if softness > 0.35 {
            iters1 += 2;
        }
        run_strided_taubin(&mut pts, 1, iters1, 0.50, -0.48, max_disp);
        // Stage 2: Medium stride-2 balanced Taubin (1.0px half-window) fairs 4-8px wiggles
        if (m > 36 && bbox_diag >= 18.0) || (softness > 0.35 && m >= 12 && bbox_diag >= 6.0) {
            let iters2 = if (m > 72 && bbox_diag >= 34.0) || softness > 0.55 { 4 } else { 2 };
            run_strided_taubin(&mut pts, 2, iters2, 0.46, -0.38, max_disp);
        }
        // Stage 3: Broad stride-4 balanced Taubin (2.0px half-window) attenuates 8-18px
        // organic mask ripples by ~50% while keeping macro circle shrinkage < 0.1px
        // and NEVER firing on small crisp badges or short thin-line segments!
        if (m > 72 && bbox_diag >= 34.0) || (softness > 0.35 && m >= 24 && bbox_diag >= 12.0) {
            run_strided_taubin(&mut pts, 4, 4, 0.48, -0.36, max_disp);
            run_strided_taubin(&mut pts, 1, 2, 0.48, -0.46, max_disp);
        }
        // Stage 4: Ultra-broad stride-6 fairing strictly for long soft interior shading curves
        if softness > 0.45 && m >= 52 && bbox_diag >= 24.0 {
            run_strided_taubin(&mut pts, 6, 4, 0.48, -0.34, max_disp);
            run_strided_taubin(&mut pts, 1, 2, 0.48, -0.46, max_disp);
        }
    }

    (pts, locked_corners, rigid_spans, softness)
}

/// Parameters of a fitted regular N-gon (N in {5, 6, 7, 8}) whose edge-normal sits at `phi0`.
#[derive(Clone, Copy, Debug)]
pub struct RegularPolyFit {
    pub n: usize,
    pub cx: f64,
    pub cy: f64,
    pub phi0: f64,
    pub apothem: f64,
}

impl RegularPolyFit {
    #[inline]
    pub fn circumradius(&self) -> f64 {
        let half_sec = std::f64::consts::PI / (self.n as f64);
        self.apothem / half_sec.cos().max(1e-6)
    }

    /// Generate exact ordered vertices of the regular N-gon (`ccw = true` for positive signed area in math coords).
    pub fn vertices(&self, ccw: bool) -> Vec<Pt> {
        let r = self.circumradius();
        let sector = 2.0 * std::f64::consts::PI / (self.n as f64);
        let half_sec = 0.5 * sector;
        let mut verts = Vec::with_capacity(self.n);
        for k in 0..self.n {
            let idx = if ccw { k } else { (self.n - k) % self.n };
            let a = self.phi0 - half_sec + (idx as f64) * sector;
            verts.push(Pt {
                x: self.cx + r * a.cos(),
                y: self.cy + r * a.sin(),
            });
        }
        verts
    }
}

/// Convert closed polygon vertices into exact straight `PrimitiveSeg::Line` segments.
pub fn polygon_to_line_segs(verts: &[Pt]) -> Vec<PrimitiveSeg> {
    let n = verts.len();
    let mut segs = Vec::with_capacity(n);
    for i in 0..n {
        segs.push(PrimitiveSeg::Line {
            p0: verts[i],
            p1: verts[(i + 1) % n],
        });
    }
    segs
}

/// Exact rotation- and scale-invariant Polygon-vs-Circle/Ellipse model competition.
/// Tests regular N-gons for N in {5, 6, 7, 8} in normalized (u, v) = ((x-cx)/rx, (y-cy)/ry) space.
/// Returns `Some(RegularPolyFit)` when an N-sided polygon clearly explains the contour better than a circle/ellipse.
pub fn regular_polygon_fit_params(
    pts: &[Pt],
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
) -> Option<RegularPolyFit> {
    let m = pts.len();
    if m < 6 || rx < 1.5 || ry < 1.5 {
        return None;
    }
    let r_eff = 0.5 * (rx + ry);

    // Map loop vertices to normalized ellipse-circle frame and compute mean radius.
    let mut qs: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(m); // (u, v, rho, theta)
    let mut sum_r = 0.0f64;
    for &p in pts {
        let u = (p.x - cx) / rx;
        let v = (p.y - cy) / ry;
        let rho = (u * u + v * v).sqrt();
        let theta = v.atan2(u);
        qs.push((u, v, rho, theta));
        sum_r += rho;
    }
    let mean_r = sum_r / (m as f64);
    if mean_r < 0.25 {
        return None;
    }

    // Arc-length weighted sampling (include edge midpoints too!) so a crisp 6-vertex
    // hexagon isn't dominated only by its 6 corner vertices, where r == R is constant!
    let mut samples: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(m * 4);
    for i in 0..m {
        let a = qs[i];
        let b = qs[(i + 1) % m];
        let du = b.0 - a.0;
        let dv = b.1 - a.1;
        let seg = (du * du + dv * dv).sqrt();
        let n_sub = if seg > 0.20 {
            ((seg / 0.14).ceil() as usize).clamp(2, 8)
        } else {
            1
        };
        for s in 0..n_sub {
            let t = (s as f64) / (n_sub as f64);
            let u = a.0 + t * du;
            let v = a.1 + t * dv;
            let rho = (u * u + v * v).sqrt();
            let theta = v.atan2(u);
            samples.push((u, v, rho, theta));
        }
    }
    let ns = samples.len();
    if ns < 12 {
        return None;
    }
    let s_mean_r = samples.iter().map(|s| s.2).sum::<f64>() / (ns as f64);
    let circ_mse = samples
        .iter()
        .map(|s| {
            let d = s.2 - s_mean_r;
            d * d
        })
        .sum::<f64>()
        / (ns as f64);
    let circ_rmse = circ_mse.sqrt();
    // Near-perfect circle: no polygon can meaningfully beat it.
    if circ_rmse * r_eff < 0.055 {
        return None;
    }

    // Precompute radial harmonic power for k = 2..=12 (normalized by s_mean_r).
    let mut total_pow = 0.0f64;
    let mut harm_amp = [0.0f64; 13];
    let mut harm_phase = [0.0f64; 13];
    for k in 2..=12usize {
        let kf = k as f64;
        let mut a = 0.0f64;
        let mut b = 0.0f64;
        for &s in &samples {
            let dr = (s.2 - s_mean_r) / s_mean_r;
            let ang = kf * s.3;
            a += dr * ang.cos();
            b += dr * ang.sin();
        }
        let inv = 2.0 / (ns as f64);
        a *= inv;
        b *= inv;
        let p2 = a * a + b * b;
        total_pow += p2;
        harm_amp[k] = p2.sqrt();
        harm_phase[k] = b.atan2(a) / kf;
    }
    if total_pow < 1e-8 {
        return None;
    }

    let mut best_fit: Option<RegularPolyFit> = None;
    let mut best_ratio = 1.0f64;
    for &n in &[5usize, 6, 7, 8] {
        // Minimum fundamental harmonic amplitude for a regular N-gon
        // (theoretical sharp N-gon: N=5: 0.088, N=6: 0.057, N=7: 0.041, N=8: 0.031;
        // allow ~50% attenuation from AA corner rounding while rejecting random circle wobble).
        let min_amp = match n {
            5 => 0.040,
            6 => 0.019,
            7 => 0.021,
            8 => 0.018,
            _ => 0.050,
        };
        let amp = harm_amp[n];
        let pow_frac = (amp * amp) / total_pow;
        let min_pow = if n == 6 { 0.34 } else { 0.38 };
        if amp < min_amp || pow_frac < min_pow {
            continue;
        }
        let nf = n as f64;
        let sector = 2.0 * std::f64::consts::PI / nf;
        let half_sec = 0.5 * sector;
        let cos_hs = half_sec.cos();
        // harm_phase[n] points to a corner (max radius), so shift by half_sec to point to an edge normal (min radius)!
        let phi0 = harm_phase[n] + half_sec;

        // Closed-form optimal circumradius R for regular N-gon with vertices at phi0 + k*sector:
        // In each folded sector alpha in [-pi/N, pi/N], the edge sits at rho(alpha) = (R * cos(pi/N)) / cos(alpha).
        // Optimal apothem A = R * cos(pi/N) minimizes sum_i (rho_i*cos(alpha_i) - A)^2 => A = mean(rho_i * cos(alpha_i)).
        let mut sum_proj = 0.0f64;
        for &s in &samples {
            let mut rel = (s.3 - phi0).rem_euclid(sector);
            if rel > half_sec {
                rel -= sector;
            }
            sum_proj += s.2 * rel.cos();
        }
        let apothem = sum_proj / (ns as f64);
        if apothem <= 0.1 || apothem / cos_hs <= 0.1 {
            continue;
        }
        let mut mid_sum = 0.0f64;
        let mut mid_cnt = 0usize;
        let mut cor_sum = 0.0f64;
        let mut cor_cnt = 0usize;
        let poly_mse = samples
            .iter()
            .map(|s| {
                let mut rel = (s.3 - phi0).rem_euclid(sector);
                if rel > half_sec {
                    rel -= sector;
                }
                let d = s.2 * rel.cos() - apothem;
                let a_frac = rel.abs() / half_sec.max(1e-6);
                if a_frac < 0.30 {
                    mid_sum += d;
                    mid_cnt += 1;
                } else if a_frac > 0.70 {
                    cor_sum += d;
                    cor_cnt += 1;
                }
                d * d
            })
            .sum::<f64>()
            / (ns as f64);
        let poly_rmse = poly_mse.sqrt();
        // V40.1: Reject wavy N-lobed organic clouds/flowers where edge midpoints pinch inward
        // relative to bulging rounded lobes, and enforce an absolute straight-edge residual cap.
        if poly_rmse > 0.034 {
            continue;
        }
        if mid_cnt >= 3 && cor_cnt >= 3 {
            let mid_mean = mid_sum / (mid_cnt as f64);
            let cor_mean = cor_sum / (cor_cnt as f64);
            if (mid_mean < -0.018 && (cor_mean - mid_mean) > 0.035)
                || (cor_mean - mid_mean) > 0.055
            {
                continue;
            }
        }
        let ratio = poly_rmse / circ_rmse.max(1e-9);
        let abs_gain_px = (circ_rmse - poly_rmse) * r_eff;

        // Accept polygon over circle/ellipse when polygon cuts RMSE sharply
        // AND yields a meaningful pixel-space improvement (>= 0.05 px).
        let max_ratio = if n == 6 { 0.76 } else { 0.72 };
        if ratio < max_ratio && abs_gain_px >= 0.05 && ratio < best_ratio {
            best_ratio = ratio;
            best_fit = Some(RegularPolyFit {
                n,
                cx,
                cy,
                phi0,
                apothem: apothem * r_eff,
            });
        }
    }
    best_fit
}

pub fn regular_polygon_beats_ellipse(
    pts: &[Pt],
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
) -> Option<usize> {
    regular_polygon_fit_params(pts, cx, cy, rx, ry).map(|f| f.n)
}

/// Fit an exact regular N-gon (N in {5, 6, 7, 8}) to a closed point loop `pts[0..m]`.
/// Returns `Some(RegularPolyFit)` only when the polygon strictly beats a circle AND satisfies
/// pixel-space max/mean edge residuals and full octant coverage (zero false positives on circles).
pub fn try_fit_regular_polygon(
    pts: &[Pt],
    min_max_tol: f64,
    rel_max_tol: f64,
    min_mean_tol: f64,
    rel_mean_tol: f64,
) -> Option<RegularPolyFit> {
    let m = pts.len().saturating_sub(1);
    if m < 6 {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for &p in &pts[..m] {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 3.5 || bh < 3.5 || (bw.min(bh) / bw.max(bh)) < 0.78 {
        return None;
    }
    // Kasa center estimate
    let mx = pts[..m].iter().map(|p| p.x).sum::<f64>() / (m as f64);
    let my = pts[..m].iter().map(|p| p.y).sum::<f64>() / (m as f64);
    let (mut suu, mut suv, mut svv, mut suuu, mut svvv, mut suvv, mut svuu) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &p in &pts[..m] {
        let u = p.x - mx;
        let v = p.y - my;
        suu += u * u;
        suv += u * v;
        svv += v * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let rhs1 = 0.5 * (suuu + suvv);
    let rhs2 = 0.5 * (svvv + svuu);
    let uc = (rhs1 * svv - rhs2 * suv) / det;
    let vc = (suu * rhs2 - suv * rhs1) / det;
    let cx = mx + uc;
    let cy = my + vc;
    let rk = (uc * uc + vc * vc + (suu + svv) / (m as f64)).sqrt();
    if rk < 2.2 {
        return None;
    }
    let mut octants = 0u8;
    for &p in &pts[..m] {
        let ang = (p.y - cy).atan2(p.x - cx) + std::f64::consts::PI;
        let oct = ((ang / std::f64::consts::FRAC_PI_4).floor() as usize).min(7);
        octants |= 1u8 << oct;
    }
    if octants != 0xFF {
        return None;
    }
    let fit = regular_polygon_fit_params(&pts[..m], cx, cy, rk, rk)?;
    let r = fit.circumradius();
    let sector = 2.0 * std::f64::consts::PI / (fit.n as f64);
    let half_sec = 0.5 * sector;
    let mut max_dev = 0.0f64;
    let mut sum_dev = 0.0f64;
    let mut face_hits = 0u16;
    for &p in &pts[..m] {
        let dx = p.x - fit.cx;
        let dy = p.y - fit.cy;
        let rho = (dx * dx + dy * dy).sqrt();
        let ang = dy.atan2(dx);
        let shifted = (ang - fit.phi0 + half_sec).rem_euclid(2.0 * std::f64::consts::PI);
        let face_idx = ((shifted / sector).floor() as usize).min(fit.n - 1);
        face_hits |= 1u16 << face_idx;
        let rel = shifted - (face_idx as f64 + 0.5) * sector;
        let d = (rho * rel.cos() - fit.apothem).abs();
        if d > max_dev {
            max_dev = d;
        }
        sum_dev += d;
    }
    let full_mask = (1u16 << fit.n) - 1;
    if (face_hits & full_mask) != full_mask {
        return None;
    }
    let mean_dev = sum_dev / (m as f64);
    let tol_max = min_max_tol.max(rel_max_tol * r);
    let tol_mean = min_mean_tol.max(rel_mean_tol * r);
    if max_dev <= tol_max && mean_dev <= tol_mean {
        Some(fit)
    } else {
        None
    }
}

/// Algebraic Kasa circle fit on a closed point loop (pts[0..m]).
pub fn try_fit_circle(pts: &[Pt]) -> Option<(f64, f64, f64)> {
    try_fit_circle_tol(pts, 0.48, 0.042, 0.24, 0.020)
}

pub fn try_fit_circle_tol(
    pts: &[Pt],
    min_max_tol: f64,
    rel_max_tol: f64,
    min_mean_tol: f64,
    rel_mean_tol: f64,
) -> Option<(f64, f64, f64)> {
    let m = pts.len().saturating_sub(1);
    if m < 6 {
        return None;
    }
    // Check bounding box aspect ratio first
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for &p in &pts[..m] {
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 1.8 || bh < 1.8 {
        return None;
    }
    let aspect = bw.min(bh) / bw.max(bh);
    if aspect < 0.84 {
        return None;
    }

    // Center coordinates for numerical stability
    let mx = pts[..m].iter().map(|p| p.x).sum::<f64>() / (m as f64);
    let my = pts[..m].iter().map(|p| p.y).sum::<f64>() / (m as f64);

    let mut suu = 0.0;
    let mut suv = 0.0;
    let mut svv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;
    for &p in &pts[..m] {
        let u = p.x - mx;
        let v = p.y - my;
        suu += u * u;
        suv += u * v;
        svv += v * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let rhs1 = 0.5 * (suuu + suvv);
    let rhs2 = 0.5 * (svvv + svuu);
    let uc = (rhs1 * svv - rhs2 * suv) / det;
    let vc = (suu * rhs2 - suv * rhs1) / det;
    let cx = mx + uc;
    let cy = my + vc;
    let r = (uc * uc + vc * vc + (suu + svv) / (m as f64)).sqrt();
    if r < 1.05 {
        return None;
    }

    let mut max_err = 0.0f64;
    let mut sum_err = 0.0f64;
    let mut octants = 0u8;
    let mut area2 = 0.0f64;
    let mut perim = 0.0f64;
    for i in 0..m {
        let p = pts[i];
        let q = pts[(i + 1) % m];
        let dx = p.x - cx;
        let dy = p.y - cy;
        let e = ((dx * dx + dy * dy).sqrt() - r).abs();
        if e > max_err {
            max_err = e;
        }
        sum_err += e;

        // Track 8 angular octants around (cx, cy) — a true circle covers ALL 8 octants!
        let ang = dy.atan2(dx) + std::f64::consts::PI; // [0, 2*PI]
        let oct = ((ang / (std::f64::consts::FRAC_PI_4)).floor() as usize).min(7);
        octants |= 1u8 << oct;

        // Exact polygon area, perimeter, and edge-midpoint radial deviation
        // (prevents straight-sided rounded rectangles or L-brackets from ever fooling Kasa fit!)
        area2 += p.x * q.y - q.x * p.y;
        let seg_len = p.dist(q);
        perim += seg_len;
        if r > 5.0 && seg_len > r * 0.62 {
            return None; // Long straight side -> rectangle / L-bracket, NOT a circle!
        }
        let mx_e = 0.5 * (p.x + q.x) - cx;
        let my_e = 0.5 * (p.y + q.y) - cy;
        let me = ((mx_e * mx_e + my_e * my_e).sqrt() - r).abs();
        if me > max_err {
            max_err = me;
        }
    }
    if octants != 0xFF {
        return None;
    }
    if regular_polygon_beats_ellipse(&pts[..m], cx, cy, r, r).is_some() {
        return None;
    }
    let abs_area = 0.5 * area2.abs();
    let circle_area = std::f64::consts::PI * r * r;
    let circle_perim = 2.0 * std::f64::consts::PI * r;
    let area_ratio = abs_area / circle_area.max(1e-6);
    let perim_ratio = perim / circle_perim.max(1e-6);
    if area_ratio < 0.88 || area_ratio > 1.12 || perim_ratio < 0.88 || perim_ratio > 1.15 {
        return None;
    }

    let mean_err = sum_err / (m as f64);
    let tol_max = min_max_tol.max(rel_max_tol * r);
    let tol_mean = min_mean_tol.max(rel_mean_tol * r);
    if max_err <= tol_max && mean_err <= tol_mean {
        Some((cx, cy, r))
    } else {
        None
    }
}

/// Exact axis-aligned Ellipse primitive detector for closed loops (e.g. nuclei, mitochondria, drop shadows).
pub fn try_fit_ellipse(pts: &[Pt]) -> Option<(f64, f64, f64, f64)> {
    let m = pts.len().saturating_sub(1);
    if m < 10 {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for &p in &pts[..m] {
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 5.0 || bh < 5.0 {
        return None;
    }
    let aspect = bw.min(bh) / bw.max(bh);
    if aspect < 0.16 || aspect > 0.92 {
        return None;
    }

    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let mut rx = 0.5 * bw;
    let mut ry = 0.5 * bh;

    // Area check immediately rejects rounded rectangles (rect area = 1.273 * pi*rx*ry vs ellipse 1.000!)
    let mut area2 = 0.0f64;
    for i in 0..m {
        let p = pts[i];
        let q = pts[(i + 1) % m];
        area2 += p.x * q.y - q.x * p.y;
    }
    let abs_area = 0.5 * area2.abs();
    let ell_area = std::f64::consts::PI * rx * ry;
    let area_ratio = abs_area / ell_area.max(1e-6);
    if area_ratio < 0.93 || area_ratio > 1.07 {
        return None;
    }

    // Refine (rx, ry) uniformly to match exact mean normalized radius
    let mut sum_nr = 0.0f64;
    for &p in &pts[..m] {
        let u = (p.x - cx) / rx;
        let v = (p.y - cy) / ry;
        sum_nr += (u * u + v * v).sqrt();
    }
    let scale_r = (sum_nr / m as f64).clamp(0.95, 1.05);
    rx *= scale_r;
    ry *= scale_r;

    let min_r = rx.min(ry);
    let mut max_err = 0.0f64;
    let mut sum_err = 0.0f64;
    let mut octants = 0u8;
    for i in 0..m {
        let p = pts[i];
        let q = pts[(i + 1) % m];
        let u = (p.x - cx) / rx;
        let v = (p.y - cy) / ry;
        let nr = (u * u + v * v).sqrt();
        // First-order Euclidean distance from (px, py) to ellipse boundary
        let g = ((u / rx).powi(2) + (v / ry).powi(2)).sqrt().max(1e-6);
        let e = ((nr - 1.0) / g).abs() * (1.0 / nr.max(0.5));
        if e > max_err { max_err = e; }
        sum_err += e;

        let ang = v.atan2(u) + std::f64::consts::PI;
        let oct = ((ang / std::f64::consts::FRAC_PI_4).floor() as usize).min(7);
        octants |= 1u8 << oct;

        // Edge midpoint check prevents polygonal/pill shapes from slipping through
        let mu = (0.5 * (p.x + q.x) - cx) / rx;
        let mv = (0.5 * (p.y + q.y) - cy) / ry;
        let mnr = (mu * mu + mv * mv).sqrt();
        let mg = ((mu / rx).powi(2) + (mv / ry).powi(2)).sqrt().max(1e-6);
        let me = ((mnr - 1.0) / mg).abs() * (1.0 / mnr.max(0.5));
        if me > max_err { max_err = me; }
    }
    if octants != 0xFF {
        return None;
    }
    let r_iso = 0.5 * (rx + ry);
    if regular_polygon_beats_ellipse(&pts[..m], cx, cy, rx, ry).is_some()
        || (aspect >= 0.80 && regular_polygon_beats_ellipse(&pts[..m], cx, cy, r_iso, r_iso).is_some())
    {
        return None;
    }
    let mean_err = sum_err / (m as f64);
    let tol_max = 0.40f64.max(0.025 * min_r);
    let tol_mean = 0.19f64.max(0.012 * min_r);
    if max_err <= tol_max && mean_err <= tol_mean {
        Some((cx, cy, rx, ry))
    } else {
        None
    }
}

/// Exact analytical SDF axis-aligned Rectangle / Rounded-Rectangle (`<rect rx>`) detector.
pub fn try_fit_rect(pts: &[Pt]) -> Option<(f64, f64, f64, f64, f64)> {
    try_fit_rect_tol(pts, 0.36, 0.16, 0.035)
}

pub fn try_fit_rect_tol(
    pts: &[Pt],
    max_tol: f64,
    mean_tol: f64,
    area_tol: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let m = pts.len().saturating_sub(1);
    if m < 4 {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut area2 = 0.0f64;
    for i in 0..m {
        let p = pts[i];
        let q = pts[(i + 1) % m];
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
        area2 += p.x * q.y - q.x * p.y;
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 3.5 || bh < 3.5 {
        return None;
    }
    let abs_area = 0.5 * area2.abs();
    let box_area = bw * bh;
    if abs_area > box_area * 1.04 || abs_area < box_area * 0.72 {
        return None;
    }
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = 0.5 * bw;
    let hy = 0.5 * bh;
    let max_r = hx.min(hy);

    // Analytic corner radius estimate from exact corner cutout area: (4 - pi) * r^2 = bw*bh - area
    let r_est = (((box_area - abs_area).max(0.0)) / (4.0 - std::f64::consts::PI))
        .sqrt()
        .clamp(0.0, max_r);

    let eval_sdf = |r: f64| -> (f64, f64) {
        let rc = r.clamp(0.0, max_r);
        let qbx = (hx - rc).max(0.0);
        let qby = (hy - rc).max(0.0);
        let pt_err = |px: f64, py: f64| -> f64 {
            let qx = (px - cx).abs() - qbx;
            let qy = (py - cy).abs() - qby;
            let out_d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let in_d = qx.max(qy).min(0.0);
            (out_d + in_d - rc).abs()
        };
        let mut max_e = 0.0f64;
        let mut sum_e = 0.0f64;
        for i in 0..m {
            let p = pts[i];
            let q = pts[(i + 1) % m];
            let e = pt_err(p.x, p.y);
            if e > max_e { max_e = e; }
            sum_e += e;
            let me = pt_err(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
            if me > max_e { max_e = me; }
        }
        (max_e, sum_e / m as f64)
    };

    let cands = [0.0, r_est * 0.78, r_est * 0.90, r_est, (r_est * 1.12).min(max_r), (r_est * 1.25).min(max_r)];
    let mut best_r = 0.0f64;
    let mut best_max = f64::INFINITY;
    let mut best_mean = f64::INFINITY;
    for &rc in &cands {
        let (me, ae) = eval_sdf(rc);
        if me < best_max {
            best_max = me;
            best_mean = ae;
            best_r = rc;
        }
    }
    // Check area consistency for the chosen r
    let pred_area = box_area - (4.0 - std::f64::consts::PI) * best_r * best_r;
    let area_err = (abs_area - pred_area).abs() / pred_area.max(1.0);
    if best_max <= max_tol && best_mean <= mean_tol && area_err <= area_tol {
        let out_r = if best_r < 0.65 { 0.0 } else { best_r };
        Some((x0, y0, bw, bh, out_r))
    } else {
        None
    }
}

/// Convert exact axis-aligned (rounded) rectangle `(x, y, w, h, rx)` into laser-straight
/// Lines and exact Kappa 90-degree circular-arc Cubics!
pub fn rect_to_segs(x: f64, y: f64, w: f64, h: f64, rx: f64) -> Vec<PrimitiveSeg> {
    let r = rx.clamp(0.0, 0.5 * w.min(h));
    if r < 0.5 {
        let p0 = Pt { x, y };
        let p1 = Pt { x: x + w, y };
        let p2 = Pt { x: x + w, y: y + h };
        let p3 = Pt { x, y: y + h };
        return vec![
            PrimitiveSeg::Line { p0, p1 },
            PrimitiveSeg::Line { p0: p1, p1: p2 },
            PrimitiveSeg::Line { p0: p2, p1: p3 },
            PrimitiveSeg::Line { p0: p3, p1: p0 },
        ];
    }
    let k = 0.5522847498307936 * r;
    let x1 = x + w;
    let y1 = y + h;
    let mut segs = Vec::with_capacity(8);
    // Top straight edge
    if w > 2.0 * r + 1e-3 {
        segs.push(PrimitiveSeg::Line {
            p0: Pt { x: x + r, y },
            p1: Pt { x: x1 - r, y },
        });
    }
    // Top-right arc
    segs.push(PrimitiveSeg::Cubic {
        p0: Pt { x: x1 - r, y },
        c1: Pt { x: x1 - r + k, y },
        c2: Pt { x: x1, y: y + r - k },
        p3: Pt { x: x1, y: y + r },
    });
    // Right straight edge
    if h > 2.0 * r + 1e-3 {
        segs.push(PrimitiveSeg::Line {
            p0: Pt { x: x1, y: y + r },
            p1: Pt { x: x1, y: y1 - r },
        });
    }
    // Bottom-right arc
    segs.push(PrimitiveSeg::Cubic {
        p0: Pt { x: x1, y: y1 - r },
        c1: Pt { x: x1, y: y1 - r + k },
        c2: Pt { x: x1 - r + k, y: y1 },
        p3: Pt { x: x1 - r, y: y1 },
    });
    // Bottom straight edge
    if w > 2.0 * r + 1e-3 {
        segs.push(PrimitiveSeg::Line {
            p0: Pt { x: x1 - r, y: y1 },
            p1: Pt { x: x + r, y: y1 },
        });
    }
    // Bottom-left arc
    segs.push(PrimitiveSeg::Cubic {
        p0: Pt { x: x + r, y: y1 },
        c1: Pt { x: x + r - k, y: y1 },
        c2: Pt { x, y: y1 - r + k },
        p3: Pt { x, y: y1 - r },
    });
    // Left straight edge
    if h > 2.0 * r + 1e-3 {
        segs.push(PrimitiveSeg::Line {
            p0: Pt { x, y: y1 - r },
            p1: Pt { x, y: y + r },
        });
    }
    // Top-left arc
    segs.push(PrimitiveSeg::Cubic {
        p0: Pt { x, y: y + r },
        c1: Pt { x, y: y + r - k },
        c2: Pt { x: x + r - k, y },
        p3: Pt { x: x + r, y },
    });
    segs
}

/// Convert circle (cx, cy, r) with given winding (cw_in_screen) into 4 exact Kappa cubic Bezier segments.
fn circle_to_cubics(cx: f64, cy: f64, r: f64, positive_area: bool) -> Vec<PrimitiveSeg> {
    let k = 0.5522847498307936 * r;
    let p_top = Pt { x: cx, y: cy - r };
    let p_right = Pt { x: cx + r, y: cy };
    let p_bot = Pt { x: cx, y: cy + r };
    let p_left = Pt { x: cx - r, y: cy };

    let cw = vec![
        PrimitiveSeg::Cubic {
            p0: p_top,
            c1: Pt { x: cx + k, y: cy - r },
            c2: Pt { x: cx + r, y: cy - k },
            p3: p_right,
        },
        PrimitiveSeg::Cubic {
            p0: p_right,
            c1: Pt { x: cx + r, y: cy + k },
            c2: Pt { x: cx + k, y: cy + r },
            p3: p_bot,
        },
        PrimitiveSeg::Cubic {
            p0: p_bot,
            c1: Pt { x: cx - k, y: cy + r },
            c2: Pt { x: cx - r, y: cy + k },
            p3: p_left,
        },
        PrimitiveSeg::Cubic {
            p0: p_left,
            c1: Pt { x: cx - r, y: cy - k },
            c2: Pt { x: cx - k, y: cy - r },
            p3: p_top,
        },
    ];
    if positive_area {
        cw
    } else {
        cw.into_iter().rev().map(|s| s.reversed()).collect()
    }
}

/// Detect true sharp corners via adaptive curvature-peak contrast so smooth small circles,
/// rounded-rectangle corners, and 'O'/'e'/'c' glyphs NEVER receive false corner splits!
pub fn detect_corners(pts: &[Pt], locked: &[bool]) -> Vec<usize> {
    detect_corners_soft(pts, locked, 0.0)
}

fn detect_corners_soft(pts: &[Pt], locked: &[bool], softness: f64) -> Vec<usize> {
    let n = pts.len();
    let mut corners = vec![0usize];
    if n <= 3 {
        if n > 1 {
            corners.push(n - 1);
        }
        return corners;
    }

    // Arc-length table
    let mut s = vec![0.0f64; n];
    for i in 1..n {
        s[i] = s[i - 1] + pts[i].dist(pts[i - 1]);
    }
    let total_arc = s[n - 1];
    let win_s = 1.4f64;
    let win = (total_arc * 0.10).clamp(1.8, 3.0);

    // Turning angle theta[i] at dual scales (short 1.4px for crisp arrowhead tips/notches + medium chord)
    let mut theta = vec![0.0f64; n];
    let mut theta_s = vec![0.0f64; n];
    let mut j_idx = vec![0usize; n];
    let mut k_idx = vec![n - 1; n];
    for i in 1..(n - 1) {
        let mut js = i;
        while js > 0 && (s[i] - s[js]) < win_s {
            js -= 1;
        }
        let mut ks = i;
        while ks + 1 < n && (s[ks] - s[i]) < win_s {
            ks += 1;
        }
        let v1s = pts[i].sub(pts[js]);
        let v2s = pts[ks].sub(pts[i]);
        if v1s.norm() >= 0.55 && v2s.norm() >= 0.55 {
            theta_s[i] = v1s.normalize().dot(v2s.normalize()).clamp(-1.0, 1.0).acos();
        }

        let mut j = i;
        while j > 0 && (s[i] - s[j]) < win {
            j -= 1;
        }
        let mut k = i;
        while k + 1 < n && (s[k] - s[i]) < win {
            k += 1;
        }
        j_idx[i] = j;
        k_idx[i] = k;
        let v1 = pts[i].sub(pts[j]);
        let v2 = pts[k].sub(pts[i]);
        if v1.norm() >= 0.65 && v2.norm() >= 0.65 {
            let cos_a = v1.normalize().dot(v2.normalize()).clamp(-1.0, 1.0);
            theta[i] = cos_a.acos();
        }
    }

    let mut is_corner = vec![false; n];
    for i in 1..(n - 1) {
        if locked[i] {
            // Locked true 90-degree box/arrow corner (require genuine >= 49 deg turn at medium scale)
            let v1 = pts[i].sub(pts[j_idx[i]]).normalize();
            let v2 = pts[k_idx[i]].sub(pts[i]).normalize();
            if v1.dot(v2) < 0.65 {
                is_corner[i] = true;
                continue;
            }
        }
        let th = theta[i];
        let ths = theta_s[i];
        if softness > 0.35 {
            // Soft interior shading ramp: only split at unmistakable > 85 deg corners
            if th > 1.48 || (ths > 1.45 && th > 1.10) {
                is_corner[i] = true;
            }
        } else if th > 1.15 || (ths > 1.08 && th > 0.66) {
            // > 66 deg turn (or tight arrowhead apex / inner shaft-head notch): crisp corner
            is_corner[i] = true;
        } else if th > 0.88 {
            // 50..67 deg turn: require strong curvature PEAK vs flat flanking curve
            // (eliminates false C0 kinks on wavy organic membranes while preserving polygon vertices)
            let flank = theta[j_idx[i]].max(theta[k_idx[i]]);
            if th > 1.75 * flank && flank < 0.38 {
                is_corner[i] = true;
            }
        }
    }

    // Non-maximum suppression within 2.2px arc length + endpoint exclusion margin
    // so we never emit tiny < 1.8px micro-L stubs immediately adjacent to T-junctions.
    let mut i = 1;
    while i < n - 1 {
        if !is_corner[i] {
            i += 1;
            continue;
        }
        let mut best_i = i;
        let mut best_th = -1.0f64;
        let start_s = s[i];
        while i < n - 1 && (s[i] - start_s) <= 2.2 {
            if is_corner[i] && theta[i] > best_th {
                best_th = theta[i];
                best_i = i;
            }
            i += 1;
        }
        let end_dist = s[best_i].min(total_arc - s[best_i]);
        let min_end_margin = if locked[best_i] || theta_s[best_i] > 1.25 {
            1.15
        } else {
            1.80
        };
        if end_dist >= min_end_margin {
            corners.push(best_i);
        }
    }

    if *corners.last().unwrap() != n - 1 {
        corners.push(n - 1);
    }
    corners
}

#[inline]
fn eval_cubic(p0: Pt, c1: Pt, c2: Pt, p3: Pt, u: f64) -> Pt {
    let mt = 1.0 - u;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * u;
    let b2 = 3.0 * mt * u * u;
    let b3 = u * u * u;
    Pt {
        x: b0 * p0.x + b1 * c1.x + b2 * c2.x + b3 * p3.x,
        y: b0 * p0.y + b1 * c1.y + b2 * c2.y + b3 * p3.y,
    }
}

fn chord_params(pts: &[Pt]) -> Vec<f64> {
    let n = pts.len();
    let mut u = vec![0.0f64; n];
    for i in 1..n {
        u[i] = u[i - 1] + pts[i].dist(pts[i - 1]);
    }
    let total = u[n - 1].max(1e-9);
    for v in &mut u {
        *v /= total;
    }
    u[n - 1] = 1.0;
    u
}

fn fit_single_cubic(pts: &[Pt], u: &[f64], t1: Pt, t2: Pt) -> (Pt, Pt, Pt, Pt) {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;

    for i in 0..pts.len() {
        let ui = u[i];
        let mt = 1.0 - ui;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * ui;
        let b2 = 3.0 * mt * ui * ui;
        let b3 = ui * ui * ui;

        let a1 = t1.scale(b1);
        let a2 = t2.scale(b2);
        c00 += a1.dot(a1);
        c01 += a1.dot(a2);
        c11 += a2.dot(a2);

        let base = p0.scale(b0 + b1).add(p3.scale(b2 + b3));
        let rhs = pts[i].sub(base);
        x0 += a1.dot(rhs);
        x1 += a2.dot(rhs);
    }

    let det = c00 * c11 - c01 * c01;
    let chord = p0.dist(p3);
    let fallback = chord / 3.0;
    let (mut alpha1, mut alpha2) = if det.abs() > 1e-9 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (fallback, fallback)
    };

    let eps = 1e-6 * chord;
    if alpha1 < eps || alpha2 < eps || alpha1 > chord * 1.15 || alpha2 > chord * 1.15 {
        alpha1 = fallback;
        alpha2 = fallback;
    }

    // Clamp handle lengths so control points can NEVER balloon far outside polyline deviation!
    let mut max_dev = 0.5f64;
    let chord_dir = p3.sub(p0).normalize();
    let nx = -chord_dir.y;
    let ny = chord_dir.x;
    for &p in pts {
        let d = ((p.x - p0.x) * nx + (p.y - p0.y) * ny).abs();
        if d > max_dev {
            max_dev = d;
        }
    }
    let c1 = p0.add(t1.scale(alpha1));
    let c2 = p3.add(t2.scale(alpha2));
    let c1_perp = ((c1.x - p0.x) * nx + (c1.y - p0.y) * ny).abs();
    let c2_perp = ((c2.x - p0.x) * nx + (c2.y - p0.y) * ny).abs();
    let perp_limit = (max_dev * 2.2).max(1.5);
    if c1_perp > perp_limit {
        alpha1 *= perp_limit / c1_perp;
    }
    if c2_perp > perp_limit {
        alpha2 *= perp_limit / c2_perp;
    }
    (p0, p0.add(t1.scale(alpha1)), p3.add(t2.scale(alpha2)), p3)
}

fn polyline_arc_len(pts: &[Pt]) -> f64 {
    let mut acc = 0.0;
    for w in pts.windows(2) {
        acc += w[1].dist(w[0]);
    }
    acc
}

/// V13: Exact 3-point quadratic/circular extrapolated endpoint tangent for short curved spans
/// (`span_arc < 24px`, `max_line_dev / chord > 0.06`). On a r=6px circular arc split at a T-junction,
/// a 3.5px secant window spans 33° and biases the tangent by ~25° (producing an acorn pinch);
/// `normalize(2*u01 - u02)` from `(p0, p(s1), p(s2))` recovers the exact circle tangent to < 1°!
fn estimate_curved_endpoint_tangent(pts: &[Pt], from_start: bool, span_arc: f64) -> Option<Pt> {
    let n = pts.len();
    if n < 5 || span_arc >= 24.0 || span_arc < 3.0 {
        return None;
    }
    let chord = pts[0].dist(pts[n - 1]);
    if chord < 1.5 || (max_line_deviation(pts) / chord) <= 0.06 {
        return None;
    }
    let s1 = (span_arc * 0.14).clamp(1.2, 2.2);
    let s2 = (span_arc * 0.28).clamp(2.4, 4.4);
    let p0 = if from_start { pts[0] } else { pts[n - 1] };
    let mut p1: Option<Pt> = None;
    let mut p2: Option<Pt> = None;
    let mut dist = 0.0f64;
    if from_start {
        for i in 1..n {
            let seg = pts[i].dist(pts[i - 1]);
            let prev_d = dist;
            dist += seg;
            if p1.is_none() && dist >= s1 && seg > 1e-6 {
                let frac = ((s1 - prev_d) / seg).clamp(0.0, 1.0);
                p1 = Some(pts[i - 1].add(pts[i].sub(pts[i - 1]).scale(frac)));
            }
            if p2.is_none() && dist >= s2 && seg > 1e-6 {
                let frac = ((s2 - prev_d) / seg).clamp(0.0, 1.0);
                p2 = Some(pts[i - 1].add(pts[i].sub(pts[i - 1]).scale(frac)));
                break;
            }
        }
    } else {
        for i in (0..(n - 1)).rev() {
            let seg = pts[i].dist(pts[i + 1]);
            let prev_d = dist;
            dist += seg;
            if p1.is_none() && dist >= s1 && seg > 1e-6 {
                let frac = ((s1 - prev_d) / seg).clamp(0.0, 1.0);
                p1 = Some(pts[i + 1].add(pts[i].sub(pts[i + 1]).scale(frac)));
            }
            if p2.is_none() && dist >= s2 && seg > 1e-6 {
                let frac = ((s2 - prev_d) / seg).clamp(0.0, 1.0);
                p2 = Some(pts[i + 1].add(pts[i].sub(pts[i + 1]).scale(frac)));
                break;
            }
        }
    }
    let (q1, q2) = (p1?, p2?);
    let v1 = q1.sub(p0);
    let v2 = q2.sub(p0);
    if v1.norm() < 0.6 || v2.norm() < 1.2 {
        return None;
    }
    let u01 = v1.normalize();
    let u02 = v2.normalize();
    if u01.dot(u02) <= 0.60 {
        return None;
    }
    let extrap = u01.scale(2.0).sub(u02);
    if extrap.norm() < 1e-5 {
        return None;
    }
    let t = extrap.normalize();
    if t.dot(u01) > 0.70 { Some(t) } else { None }
}

fn estimate_left_tangent(pts: &[Pt]) -> Pt {
    // Scale-adaptive macro tangent window: 3.5px on short spans, up to 7.0px on long smooth curves
    let span_arc = polyline_arc_len(pts);
    if let Some(t_curv) = estimate_curved_endpoint_tangent(pts, true, span_arc) {
        return t_curv;
    }
    let win = (span_arc * 0.14).clamp(3.5, 7.0);
    let mut acc = Pt { x: 0.0, y: 0.0 };
    let mut dist = 0.0;
    for i in 1..pts.len() {
        let step = pts[i].sub(pts[i - 1]);
        let slen = step.norm();
        if slen < 1e-9 {
            continue;
        }
        let w = slen / (1.0 + 0.5 * dist);
        acc = acc.add(step.normalize().scale(w));
        dist += slen;
        if dist >= win {
            break;
        }
    }
    if acc.norm() < 1e-9 {
        pts[pts.len() - 1].sub(pts[0]).normalize()
    } else {
        acc.normalize()
    }
}

fn estimate_right_tangent(pts: &[Pt]) -> Pt {
    let n = pts.len();
    let span_arc = polyline_arc_len(pts);
    if let Some(t_curv) = estimate_curved_endpoint_tangent(pts, false, span_arc) {
        return t_curv;
    }
    let win = (span_arc * 0.14).clamp(3.5, 7.0);
    let mut acc = Pt { x: 0.0, y: 0.0 };
    let mut dist = 0.0;
    for i in (0..(n - 1)).rev() {
        let step = pts[i].sub(pts[i + 1]);
        let slen = step.norm();
        if slen < 1e-9 {
            continue;
        }
        let w = slen / (1.0 + 0.5 * dist);
        acc = acc.add(step.normalize().scale(w));
        dist += slen;
        if dist >= win {
            break;
        }
    }
    if acc.norm() < 1e-9 {
        pts[0].sub(pts[n - 1]).normalize()
    } else {
        acc.normalize()
    }
}

pub fn max_line_deviation(pts: &[Pt]) -> f64 {
    let p0 = pts[0];
    let p1 = pts[pts.len() - 1];
    let v = p1.sub(p0);
    let len = v.norm();
    if len < 1e-9 {
        return pts.iter().map(|p| p.dist(p0)).fold(0.0, f64::max);
    }
    let nx = -v.y / len;
    let ny = v.x / len;
    let mut max_d = 0.0f64;
    for &p in &pts[1..pts.len() - 1] {
        let d = ((p.x - p0.x) * nx + (p.y - p0.y) * ny).abs();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

fn estimate_center_tangent(pts: &[Pt], si: usize) -> Pt {
    let n = pts.len();
    let span_arc = polyline_arc_len(pts);
    let win = (span_arc * 0.12).clamp(3.0, 6.0);
    let mut acc = Pt { x: 0.0, y: 0.0 };
    let mut dist = 0.0;
    for k in (si + 1)..n {
        let step = pts[k].sub(pts[k - 1]);
        let slen = step.norm();
        if slen < 1e-9 {
            continue;
        }
        let w = slen / (1.0 + 0.5 * dist);
        acc = acc.add(step.normalize().scale(w));
        dist += slen;
        if dist >= win {
            break;
        }
    }
    let mut dist_b = 0.0;
    for k in (0..si).rev() {
        let step = pts[k + 1].sub(pts[k]);
        let slen = step.norm();
        if slen < 1e-9 {
            continue;
        }
        let w = slen / (1.0 + 0.5 * dist_b);
        acc = acc.add(step.normalize().scale(w));
        dist_b += slen;
        if dist_b >= win {
            break;
        }
    }
    if acc.norm() < 1e-9 {
        pts[(si + 1).min(n - 1)].sub(pts[si.saturating_sub(1)]).normalize()
    } else {
        acc.normalize()
    }
}

pub(crate) fn estimate_periodic_tangent(pts: &[Pt], idx: usize) -> Pt {
    // pts[0..m] is closed (pts[m] == pts[0])
    let m = pts.len().saturating_sub(1);
    if m < 3 {
        return Pt { x: 1.0, y: 0.0 };
    }
    let span_arc = polyline_arc_len(pts);
    let win = (span_arc * 0.10).clamp(3.0, 6.0);
    let mut acc = Pt { x: 0.0, y: 0.0 };
    let mut dist_f = 0.0;
    let mut cur = idx % m;
    for _ in 0..m.min(20) {
        let nxt = (cur + 1) % m;
        let step = pts[nxt].sub(pts[cur]);
        let slen = step.norm();
        if slen >= 1e-9 {
            acc = acc.add(step.normalize().scale(slen / (1.0 + 0.5 * dist_f)));
            dist_f += slen;
            if dist_f >= win {
                break;
            }
        }
        cur = nxt;
    }
    let mut dist_b = 0.0;
    let mut cur = idx % m;
    for _ in 0..m.min(20) {
        let prv = (cur + m - 1) % m;
        let step = pts[cur].sub(pts[prv]);
        let slen = step.norm();
        if slen >= 1e-9 {
            acc = acc.add(step.normalize().scale(slen / (1.0 + 0.5 * dist_b)));
            dist_b += slen;
            if dist_b >= win {
                break;
            }
        }
        cur = prv;
    }
    if acc.norm() < 1e-9 {
        pts[(idx + 1) % m].sub(pts[(idx + m - 1) % m]).normalize()
    } else {
        acc.normalize()
    }
}

pub fn fit_smooth_segment(pts: &[Pt], tol: f64, depth: u32, out: &mut Vec<PrimitiveSeg>) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let t1 = estimate_left_tangent(pts);
    let t2 = estimate_right_tangent(pts);
    fit_smooth_segment_g1_flags(pts, t1, t2, tol, depth, false, false, out);
}

pub(crate) fn fit_smooth_segment_g1(
    pts: &[Pt],
    t1: Pt,
    t2: Pt,
    tol: f64,
    depth: u32,
    out: &mut Vec<PrimitiveSeg>,
) {
    fit_smooth_segment_g1_flags(pts, t1, t2, tol, depth, true, true, out);
}

/// Distance from point `p` to the infinite line through `a` and `b` (or `dist(p, a)` if degenerate).
#[inline]
fn point_line_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let v = b.sub(a);
    let len = v.norm();
    if len < 1e-9 {
        return p.dist(a);
    }
    ((p.x - a.x) * (-v.y) + (p.y - a.y) * v.x).abs() / len
}

/// Convert nearly-straight cubics into compact Lines, merge consecutive collinear Lines,
/// merge consecutive smooth G1 Cubics, and enforce exact G1 tangent alignment across
/// Cubic-Cubic, Line-Cubic, and Cubic-Line smooth transitions (eliminating octagonal corner chamfers!).
pub fn compact_segments(segs: Vec<PrimitiveSeg>, merge_tol: f64, closed: bool) -> Vec<PrimitiveSeg> {
    let mut simplified: Vec<PrimitiveSeg> = Vec::with_capacity(segs.len());
    for seg in segs {
        match seg {
            PrimitiveSeg::Line { p0, p1 } => {
                if p0.dist(p1) < 1e-4 {
                    continue;
                }
                simplified.push(PrimitiveSeg::Line { p0, p1 });
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                let chord = p0.dist(p3);
                if chord < 1e-4 {
                    continue;
                }
                let d1 = point_line_dist(c1, p0, p3);
                let d2 = point_line_dist(c2, p0, p3);
                let dir = p3.sub(p0).scale(1.0 / chord);
                let t1 = c1.sub(p0).dot(dir) / chord;
                let t2 = c2.sub(p0).dot(dir) / chord;
                let v1 = c1.sub(p0);
                let v2 = p3.sub(c2);
                let tan_lim = if chord >= 16.0 { 0.985 } else { 0.9945 };
                let u1_ok = v1.norm() < 1e-4 || v1.normalize().dot(dir) > tan_lim;
                let u2_ok = v2.norm() < 1e-4 || v2.normalize().dot(dir) > tan_lim;
                let flat_tol = 0.18f64.min((chord * 0.024).max(0.05));
                if d1 <= flat_tol
                    && d2 <= flat_tol
                    && u1_ok
                    && u2_ok
                    && t1 >= -0.05
                    && t1 <= 1.05
                    && t2 >= -0.05
                    && t2 <= 1.05
                {
                    simplified.push(PrimitiveSeg::Line { p0, p1: p3 });
                } else {
                    simplified.push(PrimitiveSeg::Cubic { p0, c1, c2, p3 });
                }
            }
        }
    }

    let try_merge_pair = |prev: PrimitiveSeg, seg: PrimitiveSeg| -> Option<PrimitiveSeg> {
        // 1. Collinear Line + Line -> single Line
        if let (PrimitiveSeg::Line { p0: a, p1: b }, PrimitiveSeg::Line { p0: b0, p1: c }) = (prev, seg) {
            if b.dist(b0) < 1e-3 {
                let v1 = b.sub(a);
                let v2 = c.sub(b);
                let lim = 0.26;
                if v1.dot(v2) > 0.0 && point_line_dist(b, a, c) <= lim {
                    return Some(PrimitiveSeg::Line { p0: a, p1: c });
                }
            }
            return None;
        }
        if merge_tol <= 0.05 {
            return None;
        }
        let seg_start_pt = |s: PrimitiveSeg| match s {
            PrimitiveSeg::Line { p0, .. } => p0,
            PrimitiveSeg::Cubic { p0, .. } => p0,
        };
        let seg_end_pt = |s: PrimitiveSeg| match s {
            PrimitiveSeg::Line { p1, .. } => p1,
            PrimitiveSeg::Cubic { p3, .. } => p3,
        };
        let seg_t_start = |s: PrimitiveSeg| -> Option<Pt> {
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
        };
        let seg_t_end = |s: PrimitiveSeg| -> Option<Pt> {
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
        };

        let mid = seg_end_pt(prev);
        let b0 = seg_start_pt(seg);
        if mid.dist(b0) >= 1e-3 {
            return None;
        }
        let ta_out = seg_t_end(prev)?;
        let tb_in = seg_t_start(seg)?;
        let join_dot = ta_out.dot(tb_in);

        let (allow, err_lim, max_sweep) = match (prev, seg) {
            (PrimitiveSeg::Cubic { .. }, PrimitiveSeg::Cubic { .. }) => {
                (join_dot > 0.84, merge_tol.min(0.46), 1.75)
            }
            (PrimitiveSeg::Line { p0, p1 }, PrimitiveSeg::Cubic { .. }) => {
                let ll = p0.dist(p1);
                let ok = (ll <= 6.0 && join_dot > 0.88) || (ll <= 12.0 && join_dot > 0.97);
                (ok, (merge_tol * 0.82).min(0.38), 1.65)
            }
            (PrimitiveSeg::Cubic { .. }, PrimitiveSeg::Line { p0, p1 }) => {
                let ll = p0.dist(p1);
                let ok = (ll <= 6.0 && join_dot > 0.88) || (ll <= 12.0 && join_dot > 0.97);
                (ok, (merge_tol * 0.82).min(0.38), 1.65)
            }
            _ => (false, 0.0, 0.0),
        };
        if !allow {
            return None;
        }

        let lt = seg_t_start(prev)?;
        let rt_fwd = seg_t_end(seg)?;
        // Prevent over-merging high-sweep arcs (> ~100 deg) into egg-warped cubics!
        let sweep = lt.dot(ta_out).clamp(-1.0, 1.0).acos()
            + tb_in.dot(rt_fwd).clamp(-1.0, 1.0).acos();
        if sweep > max_sweep {
            return None;
        }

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
        let rt = rt_fwd.scale(-1.0);
        let mut u = chord_params(&samples);
        let mut fitted = fit_single_cubic(&samples, &u, lt, rt);
        for _nr in 0..2 {
            let (mp0, mc1, mc2, mp3) = fitted;
            for si in 1..(samples.len() - 1) {
                let ui = u[si];
                let q = eval_cubic(mp0, mc1, mc2, mp3, ui);
                let mt = 1.0 - ui;
                let d1 = mc1.sub(mp0).scale(3.0 * mt * mt)
                    .add(mc2.sub(mc1).scale(6.0 * mt * ui))
                    .add(mp3.sub(mc2).scale(3.0 * ui * ui));
                let d2 = mc2.sub(mc1.scale(2.0)).add(mp0).scale(6.0 * mt)
                    .add(mp3.sub(mc2.scale(2.0)).add(mc1).scale(6.0 * ui));
                let diff = q.sub(samples[si]);
                let den = d1.dot(d1) + diff.dot(d2);
                if den.abs() > 1e-9 {
                    u[si] = (ui - diff.dot(d1) / den).clamp(0.0, 1.0);
                }
            }
            fitted = fit_single_cubic(&samples, &u, lt, rt);
        }
        let (mp0, mc1, mc2, mp3) = fitted;
        let mut max_e = 0.0f64;
        for (si, &sp) in samples.iter().enumerate() {
            let e = eval_cubic(mp0, mc1, mc2, mp3, u[si]).dist(sp);
            if e > max_e {
                max_e = e;
            }
        }
        if max_e <= err_lim {
            Some(PrimitiveSeg::Cubic {
                p0: mp0,
                c1: mc1,
                c2: mc2,
                p3: mp3,
            })
        } else {
            None
        }
    };

    // V35 fix: Exact cumulative interior-vertex check for collinear Line+Line merging
    // This prevents cumulative drift and shape collapse across many short segments.
    let mut cur: Vec<PrimitiveSeg> = Vec::with_capacity(simplified.len());
    {
        let mut interior_pts: Vec<Pt> = Vec::new();
        for seg in simplified {
            match seg {
                PrimitiveSeg::Line { p0, p1 } => {
                    if let Some(PrimitiveSeg::Line { p0: a, p1: b }) = cur.last().copied() {
                        if b.dist(p0) < 1e-3 {
                            let v1 = b.sub(a);
                            let v2 = p1.sub(b);
                            let lim = 0.26;
                            let mut ok = v1.dot(v2) > 0.0 && point_line_dist(b, a, p1) <= lim;
                            if ok {
                                for &ip in &interior_pts {
                                    if point_line_dist(ip, a, p1) > lim {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                interior_pts.push(b);
                                *cur.last_mut().unwrap() = PrimitiveSeg::Line { p0: a, p1 };
                                continue;
                            }
                        }
                    }
                    interior_pts.clear();
                    cur.push(seg);
                }
                _ => {
                    interior_pts.clear();
                    cur.push(seg);
                }
            }
        }
    }
    for _pass in 0..5 {
        let mut out: Vec<PrimitiveSeg> = Vec::with_capacity(cur.len());
        let mut merged_any = false;
        let min_segs = if closed { 3 } else { 1 };
        for seg in cur {
            if let Some(prev) = out.last().copied() {
                if !closed || out.len() + 1 >= min_segs {
                    // Collinear Line+Line already handled with exact cumulative deviation above!
                    if !(matches!(prev, PrimitiveSeg::Line { .. }) && matches!(seg, PrimitiveSeg::Line { .. })) {
                        if let Some(merged) = try_merge_pair(prev, seg) {
                            *out.last_mut().unwrap() = merged;
                            merged_any = true;
                            continue;
                        }
                    }
                }
            }
            out.push(seg);
        }
        if closed && out.len() >= 4 {
            let last = *out.last().unwrap();
            let first = out[0];
            if !(matches!(last, PrimitiveSeg::Line { .. }) && matches!(first, PrimitiveSeg::Line { .. })) {
                if let Some(merged) = try_merge_pair(last, first) {
                    out[0] = merged;
                    out.pop();
                    merged_any = true;
                }
            }
        }
        cur = out;
        if !merged_any {
            break;
        }
    }

    // Exact Reversal-Symmetric G1 Tangent Polish (including closed-loop wrap joint!):
    // Aligns Cubic-Cubic, Line-Cubic, and Cubic-Line smooth transitions to their shared
    // unit tangent, weighting by handle length and bounding lateral handle shift so a tiny
    // noisy segment can NEVER bow a long straight/gentle Cubic!
    let align_pair = |seg_a: &mut PrimitiveSeg, seg_b: &mut PrimitiveSeg| {
        match (*seg_a, *seg_b) {
            (
                PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: a2, p3: mid },
                PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
            ) => {
                if mid.dist(b0) < 1e-4 {
                    let va = mid.sub(a2);
                    let vb = b1.sub(b0);
                    let la = va.norm();
                    let lb = vb.norm();
                    if la > 1e-4 && lb > 1e-4 {
                        let ua = va.scale(1.0 / la);
                        let ub = vb.scale(1.0 / lb);
                        let dot = ua.dot(ub);
                        if dot > 0.84 {
                            // Weight shared tangent by handle length so a tiny 1px cap never swings a 40px handle!
                            let wa = la.clamp(0.5, 24.0);
                            let wb = lb.clamp(0.5, 24.0);
                            let t_shared = ua.scale(wa).add(ub.scale(wb)).normalize();
                            let new_a2 = mid.sub(t_shared.scale(la));
                            let new_b1 = b0.add(t_shared.scale(lb));
                            if new_a2.dist(a2) <= 1.25 && new_b1.dist(b1) <= 1.25 {
                                *seg_a = PrimitiveSeg::Cubic {
                                    p0: a0,
                                    c1: a1,
                                    c2: new_a2,
                                    p3: mid,
                                };
                                *seg_b = PrimitiveSeg::Cubic {
                                    p0: b0,
                                    c1: new_b1,
                                    c2: b2,
                                    p3: b3,
                                };
                            }
                        }
                    }
                }
            }
            (
                PrimitiveSeg::Line { p0: a0, p1: mid },
                PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
            ) => {
                let ll = a0.dist(mid);
                if mid.dist(b0) < 1e-4 && ll >= 3.0 {
                    let u_line = mid.sub(a0).scale(1.0 / ll);
                    let vb = b1.sub(b0);
                    let lb = vb.norm();
                    if lb > 1e-4 {
                        let ub = vb.scale(1.0 / lb);
                        if u_line.dot(ub) > 0.90 {
                            let new_b1 = b0.add(u_line.scale(lb));
                            if new_b1.dist(b1) <= 1.0 {
                                *seg_b = PrimitiveSeg::Cubic {
                                    p0: b0,
                                    c1: new_b1,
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
                PrimitiveSeg::Line { p0: b0, p1: b1 },
            ) => {
                let ll = b0.dist(b1);
                if mid.dist(b0) < 1e-4 && ll >= 3.0 {
                    let u_line = b1.sub(b0).scale(1.0 / ll);
                    let va = mid.sub(a2);
                    let la = va.norm();
                    if la > 1e-4 {
                        let ua = va.scale(1.0 / la);
                        if ua.dot(u_line) > 0.90 {
                            let new_a2 = mid.sub(u_line.scale(la));
                            if new_a2.dist(a2) <= 1.0 {
                                *seg_a = PrimitiveSeg::Cubic {
                                    p0: a0,
                                    c1: a1,
                                    c2: new_a2,
                                    p3: mid,
                                };
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    };
    for i in 0..cur.len().saturating_sub(1) {
        let (left, right) = cur.split_at_mut(i + 1);
        align_pair(&mut left[i], &mut right[0]);
    }
    if closed && cur.len() >= 2 {
        let last_idx = cur.len() - 1;
        let (first_slice, rest) = cur.split_at_mut(1);
        align_pair(&mut rest[last_idx - 1], &mut first_slice[0]);
    }

    cur
}

fn fit_smooth_segment_g1_flags(
    pts: &[Pt],
    t1: Pt,
    t2: Pt,
    tol: f64,
    depth: u32,
    g1_start: bool,
    g1_end: bool,
    out: &mut Vec<PrimitiveSeg>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let chord = pts[0].dist(pts[n - 1]);
    // Chord-relative & tangent-aware line collapse:
    // - Long straight diagonals (chord >= 16px) collapse to 1 crisp Line.
    // - Curved sub-spans inside a G1 recursive split NEVER collapse to a Line if endpoint
    //   tangents disagree with the chord (> ~7 deg), preventing C-L / L-C kinks!
    let line_tol = if chord >= 14.0 {
        (tol * 1.05).min(0.48)
    } else {
        (tol * 0.65).min(0.28).min((chord * 0.028).max(0.05))
    };
    let dev = max_line_deviation(pts);
    let mut allow_line = n == 2 || dev <= line_tol;
    if allow_line && n >= 3 && chord > 1e-4 {
        let u_chord = pts[n - 1].sub(pts[0]).scale(1.0 / chord);
        // Only enforce endpoint-tangent alignment on G1 interior/periodic splits!
        // Standalone spans (depth == 0 between corners/junctions) with dev <= line_tol
        // MUST collapse to a razor-straight Line even if 2x endpoint staircase tangents jitter!
        if g1_start && t1.dot(u_chord) < 0.992 {
            allow_line = false;
        }
        if g1_end && t2.scale(-1.0).dot(u_chord) < 0.992 {
            allow_line = false;
        }
    }
    if allow_line {
        out.push(PrimitiveSeg::Line { p0: pts[0], p1: pts[n - 1] });
        return;
    }

    let mut u = chord_params(pts);
    let mut best = fit_single_cubic(pts, &u, t1, t2);

    // 2 Newton-Raphson reparameterization refinements
    for _ in 0..2 {
        let (p0, c1, c2, p3) = best;
        for i in 1..(n - 1) {
            let ui = u[i];
            let q = eval_cubic(p0, c1, c2, p3, ui);
            let mt = 1.0 - ui;
            let d1 = c1.sub(p0).scale(3.0 * mt * mt)
                .add(c2.sub(c1).scale(6.0 * mt * ui))
                .add(p3.sub(c2).scale(3.0 * ui * ui));
            let d2 = c2.sub(c1.scale(2.0)).add(p0).scale(6.0 * mt)
                .add(p3.sub(c2.scale(2.0)).add(c1).scale(6.0 * ui));
            let diff = q.sub(pts[i]);
            let num = diff.dot(d1);
            let den = d1.dot(d1) + diff.dot(d2);
            if den.abs() > 1e-9 {
                u[i] = (ui - num / den).clamp(0.0, 1.0);
            }
        }
        best = fit_single_cubic(pts, &u, t1, t2);
    }

    let (p0, c1, c2, p3) = best;
    let mut max_err = 0.0f64;
    let mut split_idx = n / 2;
    for i in 1..(n - 1) {
        let e = eval_cubic(p0, c1, c2, p3, u[i]).dist(pts[i]);
        if e > max_err {
            max_err = e;
            split_idx = i;
        }
    }
    for i in 0..(n - 1) {
        if pts[i].dist(pts[i + 1]) >= 2.5 {
            let umid = 0.5 * (u[i] + u[i + 1]);
            let pmid = pts[i].add(pts[i + 1]).scale(0.5);
            let e = eval_cubic(p0, c1, c2, p3, umid).dist(pmid);
            if e > max_err {
                max_err = e;
                split_idx = if i > 0 { i } else { i + 1 };
            }
        }
    }

    // V35 fix: Long smooth multi-U-turn chains (e.g. mitochondrial cristae with 4,800+ grid pts)
    // can legitimately need recursion depth > 10 under unbalanced max-error splitting.
    // Raise max depth to 16, and if still over tolerance with `n >= 6`, bisect evenly at `n/2`
    // (up to depth 20) instead of dumping raw `pts.windows(2)` micro-lines that collapse curves!
    if max_err <= tol || n <= 3 || depth >= 20 {
        if max_err > tol * 2.5 {
            for w in pts.windows(2) {
                out.push(PrimitiveSeg::Line { p0: w[0], p1: w[1] });
            }
        } else {
            out.push(PrimitiveSeg::Cubic { p0, c1, c2, p3 });
        }
    } else if depth >= 16 && n >= 6 {
        let si = n / 2;
        let t_mid = estimate_center_tangent(pts, si);
        fit_smooth_segment_g1_flags(&pts[..=si], t1, t_mid.scale(-1.0), tol, depth + 1, g1_start, true, out);
        fit_smooth_segment_g1_flags(&pts[si..], t_mid, t2, tol, depth + 1, true, g1_end, out);
    } else {
        let si = split_idx.clamp(1, n - 2);
        // True G1 tangent continuity across every internal recursive split!
        let t_mid = estimate_center_tangent(pts, si);
        fit_smooth_segment_g1_flags(&pts[..=si], t1, t_mid.scale(-1.0), tol, depth + 1, g1_start, true, out);
        fit_smooth_segment_g1_flags(&pts[si..], t_mid, t2, tol, depth + 1, true, g1_end, out);
    }
}

#[allow(dead_code)]
pub fn fit_shared_chain(chain: &SharedChain, scale: f64, curve_tol: f64, enable_circles: bool) -> FittedChain {
    fit_shared_chain_subpixel(chain, scale, curve_tol, enable_circles, None)
}

pub fn fit_shared_chain_subpixel(
    chain: &SharedChain,
    scale: f64,
    curve_tol: f64,
    enable_circles: bool,
    subpix: Option<&SubpixelRef<'_>>,
) -> FittedChain {
    let (mut pts, mut locked_corners, mut rigid_spans, softness) =
        smooth_subpixel_chain(&chain.pts, scale, chain.closed, subpix);

    if chain.closed && enable_circles {
        if let Some((cx, cy, r)) = try_fit_circle(&pts) {
            let m = pts.len() - 1;
            let mut area2 = 0.0f64;
            for i in 0..m {
                area2 += pts[i].x * pts[i + 1].y - pts[i + 1].x * pts[i].y;
            }
            let segs = circle_to_cubics(cx, cy, r, area2 >= 0.0);
            return FittedChain {
                segs,
                circle_fit: Some((cx, cy, r)),
                ellipse_fit: None,
                rect_fit: None,
                softness,
            };
        }
        // V36.1: Crisp straight-edged regular N-gon emission for standalone closed regular polygon fills!
        if let Some(pfit) = try_fit_regular_polygon(&pts, 0.45, 0.042, 0.22, 0.020) {
            let m = pts.len() - 1;
            let mut area2 = 0.0f64;
            for i in 0..m {
                area2 += pts[i].x * pts[i + 1].y - pts[i + 1].x * pts[i].y;
            }
            let segs = polygon_to_line_segs(&pfit.vertices(area2 >= 0.0));
            return FittedChain {
                segs,
                circle_fit: None,
                ellipse_fit: None,
                rect_fit: None,
                softness,
            };
        }
    }

    let ellipse_fit = if chain.closed && enable_circles {
        try_fit_ellipse(&pts)
    } else {
        None
    };
    let rect_fit = if chain.closed && enable_circles && ellipse_fit.is_none() {
        try_fit_rect(&pts)
    } else {
        None
    };

    // For closed loops containing rigid straight sides (e.g. rounded rectangles), rotate the loop
    // to start at the start of the first rigid span so no corner arc is split across index 0!
    if chain.closed && !rigid_spans.is_empty() && pts.len() > 4 {
        let m = pts.len() - 1;
        let rot = rigid_spans[0].0 % m;
        if rot > 0 {
            let mut new_pts = Vec::with_capacity(m + 1);
            let mut new_locked = Vec::with_capacity(m + 1);
            for k in 0..m {
                let src = (rot + k) % m;
                new_pts.push(pts[src]);
                new_locked.push(locked_corners[src]);
            }
            new_pts.push(new_pts[0]);
            new_locked.push(new_locked[0]);
            let mut new_spans = Vec::with_capacity(rigid_spans.len());
            for (ls, le) in rigid_spans {
                let len = le - ls;
                let nls = (ls + m - rot) % m;
                let nle = nls + len;
                if nle <= m {
                    new_spans.push((nls, nle));
                }
            }
            new_spans.sort_by_key(|&(s, _)| s);
            pts = new_pts;
            locked_corners = new_locked;
            rigid_spans = new_spans;
        }
    }

    let mut segs = Vec::new();
    let n = pts.len();

    let adaptive_tol = |sub: &[Pt]| -> f64 {
        let arc = polyline_arc_len(sub);
        let chord = sub.first().zip(sub.last()).map_or(0.0, |(a, b)| a.dist(*b));
        let base = if arc <= 16.0 || (chord < 10.0 && arc < 28.0) {
            curve_tol
        } else {
            let t = ((arc - 16.0) / 20.0).clamp(0.0, 1.0);
            curve_tol * (1.0 + 0.32 * t)
        };
        base * (1.0 + 0.80 * softness)
    };

    let emit_sub = |sub_pts: &[Pt], sub_locked: &[bool], is_full_closed: bool, segs: &mut Vec<PrimitiveSeg>| {
        if sub_pts.len() < 2 {
            return;
        }
        let corners = detect_corners_soft(sub_pts, sub_locked, softness);
        if is_full_closed && corners.len() == 2 && corners[0] == 0 && corners[1] == sub_pts.len() - 1 {
            let mid = (sub_pts.len() - 1) / 2;
            let ltol = adaptive_tol(sub_pts);
            if mid >= 2 && sub_pts.len() - 1 - mid >= 2 {
                // Exact periodic G1 tangents at both 0 and mid -> zero closing seam kink!
                let t0 = estimate_periodic_tangent(sub_pts, 0);
                let tmid = estimate_periodic_tangent(sub_pts, mid);
                fit_smooth_segment_g1(&sub_pts[..=mid], t0, tmid.scale(-1.0), ltol, 0, segs);
                fit_smooth_segment_g1(&sub_pts[mid..], tmid, t0.scale(-1.0), ltol, 0, segs);
            } else {
                fit_smooth_segment(sub_pts, ltol, 0, segs);
            }
        } else {
            for w in corners.windows(2) {
                let slice = &sub_pts[w[0]..=w[1]];
                let ltol = adaptive_tol(slice);
                fit_smooth_segment(slice, ltol, 0, segs);
            }
        }
    };

    // Split ONLY at verified rigid straight sides (NEVER at Z-shaped shallow diagonal staircases or gentle arc apexes!)
    let mut cur = 0usize;
    let had_rigid = !rigid_spans.is_empty();
    for (ls, le) in rigid_spans {
        if ls < cur || le <= ls || le >= n {
            continue;
        }
        if ls > cur {
            emit_sub(&pts[cur..=ls], &locked_corners[cur..=ls], false, &mut segs);
        }
        segs.push(PrimitiveSeg::Line { p0: pts[ls], p1: pts[le] });
        cur = le;
    }
    if cur < n - 1 {
        emit_sub(&pts[cur..], &locked_corners[cur..], chain.closed && !had_rigid, &mut segs);
    }

    let segs = compact_segments(segs, curve_tol * (1.28 + 0.60 * softness), chain.closed);

    FittedChain {
        segs,
        circle_fit: None,
        ellipse_fit,
        rect_fit,
        softness,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_circle_fit_accepts_true_circle() {
        let mut pts = Vec::new();
        let n = 48;
        for i in 0..=n {
            let a = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64);
            pts.push(Pt {
                x: 50.0 + 18.0 * a.cos(),
                y: 60.0 + 18.0 * a.sin(),
            });
        }
        let fit = try_fit_circle(&pts).expect("true circle should fit");
        assert!((fit.0 - 50.0).abs() < 0.05);
        assert!((fit.1 - 60.0).abs() < 0.05);
        assert!((fit.2 - 18.0).abs() < 0.05);
    }

    #[test]
    fn test_regular_polygons_rejected_by_circle_and_ellipse_fit() {
        let make_ngon = |n: usize, r: f64, rot_deg: f64, samples_per_edge: usize, round_frac: f64| -> Vec<Pt> {
            let rot = rot_deg.to_radians();
            let mut verts = Vec::with_capacity(n);
            for k in 0..n {
                let a = rot + (k as f64) * 2.0 * std::f64::consts::PI / (n as f64);
                verts.push(Pt { x: 100.0 + r * a.cos(), y: 100.0 + r * a.sin() });
            }
            let mut pts = Vec::new();
            for k in 0..n {
                let p0 = verts[k];
                let p1 = verts[(k + 1) % n];
                for s in 0..samples_per_edge {
                    let t = (s as f64) / (samples_per_edge as f64);
                    let mut x = p0.x + t * (p1.x - p0.x);
                    let mut y = p0.y + t * (p1.y - p0.y);
                    if round_frac > 0.0 {
                        // Mild AA-like radial rounding toward circle of equal mean radius
                        let dx = x - 100.0;
                        let dy = y - 100.0;
                        let d = (dx * dx + dy * dy).sqrt();
                        let target = r * (0.5 * (1.0 + (std::f64::consts::PI / n as f64).cos()));
                        let new_d = d * (1.0 - round_frac) + target * round_frac;
                        x = 100.0 + dx * (new_d / d.max(1e-9));
                        y = 100.0 + dy * (new_d / d.max(1e-9));
                    }
                    pts.push(Pt { x, y });
                }
            }
            pts.push(pts[0]);
            pts
        };

        for &n in &[5usize, 6, 7, 8] {
            for &diam in &[6.0f64, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 32.0] {
                let r = 0.5 * diam;
                for &rot in &[0.0f64, 15.0, 30.0] {
                    // Sharp dense polygon (e.g. 2x traced contour)
                    let poly = make_ngon(n, r, rot, 6, 0.0);
                    assert!(
                        try_fit_circle(&poly).is_none(),
                        "sharp {n}-gon d={diam} rot={rot} must NOT fit circle"
                    );
                    assert!(
                        try_fit_circle_tol(&poly, 0.75, 0.075, 0.35, 0.035).is_none(),
                        "sharp {n}-gon d={diam} rot={rot} must NOT fit stroke circle"
                    );
                    assert!(
                        try_fit_ellipse(&poly).is_none(),
                        "sharp {n}-gon d={diam} rot={rot} must NOT fit ellipse"
                    );
                    // Mildly AA-rounded polygon (1x/2x subpixel-smoothed)
                    if diam >= 10.0 {
                        let rounded = make_ngon(n, r, rot, 6, 0.25);
                        assert!(
                            try_fit_circle_tol(&rounded, 0.75, 0.075, 0.35, 0.035).is_none(),
                            "AA-rounded {n}-gon d={diam} rot={rot} must NOT fit stroke circle"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_true_circles_across_diameters_still_accepted() {
        for &diam in &[6.0f64, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 32.0] {
            let r = 0.5 * diam;
            let n = 48;
            let mut pts = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let a = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64);
                // Deterministic pseudo-quantization wobble (~0.10 px)
                let wob = if i == n { 0.0 } else { 0.10 * ((i * 7 + 3) as f64 * 1.13).sin() };
                pts.push(Pt {
                    x: 80.0 + (r + wob) * a.cos(),
                    y: 80.0 + (r + wob) * a.sin(),
                });
            }
            assert!(
                try_fit_circle(&pts).is_some(),
                "true circle d={diam} with ±0.10px wobble must still fit circle"
            );
            assert!(
                try_fit_circle_tol(&pts, 0.75, 0.075, 0.35, 0.035).is_some(),
                "true circle d={diam} with ±0.10px wobble must still fit stroke circle"
            );
            assert!(
                try_fit_regular_polygon(&pts, 0.72, 0.068, 0.34, 0.032).is_none(),
                "true circle d={diam} with ±0.10px wobble must NEVER fit regular polygon"
            );
        }
    }

    #[test]
    fn test_try_fit_regular_polygon_recovers_crisp_vertices() {
        for &n in &[5usize, 6, 7, 8] {
            for &diam in &[8.0f64, 14.0, 20.0, 32.0] {
                let r = 0.5 * diam;
                let rot = 17.0f64.to_radians();
                let mut pts = Vec::new();
                for k in 0..n {
                    let a0 = rot + (k as f64) * 2.0 * std::f64::consts::PI / (n as f64);
                    let a1 = rot + ((k + 1) as f64) * 2.0 * std::f64::consts::PI / (n as f64);
                    for s in 0..6 {
                        let t = (s as f64) / 6.0;
                        pts.push(Pt {
                            x: 50.0 + r * (a0.cos() + t * (a1.cos() - a0.cos())),
                            y: 60.0 + r * (a0.sin() + t * (a1.sin() - a0.sin())),
                        });
                    }
                }
                pts.push(pts[0]);
                let pfit = try_fit_regular_polygon(&pts, 0.72, 0.068, 0.34, 0.032)
                    .expect("crisp regular N-gon should fit");
                assert_eq!(pfit.n, n);
                assert!((pfit.cx - 50.0).abs() < 0.05);
                assert!((pfit.cy - 60.0).abs() < 0.05);
                assert!((pfit.circumradius() - r).abs() < 0.05);
                assert_eq!(pfit.vertices(true).len(), n);
            }
        }
    }

    #[test]
    fn test_wavy_5lobed_organic_cloud_rejected_as_pentagon() {
        // Deeply wavy 5-lobed organic clouds (valleys pinch inward at edge midpoints) MUST reject.
        for &amp in &[0.12f64, 0.16, 0.22] {
            let mut pts = Vec::new();
            for k in 0..60 {
                let ang = (k as f64) * 2.0 * std::f64::consts::PI / 60.0;
                let r = 14.0 * (1.0 + amp * (5.0 * ang).cos());
                pts.push(Pt {
                    x: 80.0 + r * ang.cos(),
                    y: 80.0 + r * ang.sin(),
                });
            }
            pts.push(pts[0]);
            assert!(
                try_fit_regular_polygon(&pts, 0.72, 0.068, 0.34, 0.032).is_none(),
                "wavy 5-lobed organic cloud (amp={amp}) must not become a pentagon"
            );
        }
        // Positive control: AA-softened small hexagon (corners rounded slightly inward) MUST still fit N=6!
        let mut raw6 = Vec::new();
        for k in 0..60 {
            let th = (k as f64) * 2.0 * std::f64::consts::PI / 60.0;
            let sector = std::f64::consts::PI / 3.0;
            let rel = th.rem_euclid(sector) - 0.5 * sector;
            let r = 8.0 / rel.cos();
            raw6.push(Pt { x: 80.0 + r * th.cos(), y: 80.0 + r * th.sin() });
        }
        let mut sm6: Vec<Pt> = (0..60)
            .map(|i| {
                let (mut sx, mut sy) = (0.0, 0.0);
                for d in -2isize..=2 {
                    let p = raw6[(i as isize + d).rem_euclid(60) as usize];
                    sx += p.x; sy += p.y;
                }
                Pt { x: sx / 5.0, y: sy / 5.0 }
            })
            .collect();
        sm6.push(sm6[0]);
        let pfit = try_fit_regular_polygon(&sm6, 0.72, 0.068, 0.34, 0.032)
            .expect("AA-softened small hexagon must still fit N=6");
        assert_eq!(pfit.n, 6);
    }

    #[test]
    fn test_circle_fit_rejects_square_and_l_bracket() {
        // Square with 20x20 sides
        let sq = vec![
            Pt { x: 0.0, y: 0.0 },
            Pt { x: 10.0, y: 0.0 },
            Pt { x: 20.0, y: 0.0 },
            Pt { x: 20.0, y: 10.0 },
            Pt { x: 20.0, y: 20.0 },
            Pt { x: 10.0, y: 20.0 },
            Pt { x: 0.0, y: 20.0 },
            Pt { x: 0.0, y: 10.0 },
            Pt { x: 0.0, y: 0.0 },
        ];
        assert!(try_fit_circle(&sq).is_none(), "square must not fit circle");

        // Thin L-bracket loop
        let lb = vec![
            Pt { x: 0.0, y: 0.0 },
            Pt { x: 80.0, y: 0.0 },
            Pt { x: 80.0, y: 2.0 },
            Pt { x: 2.0, y: 2.0 },
            Pt { x: 2.0, y: 80.0 },
            Pt { x: 0.0, y: 80.0 },
            Pt { x: 0.0, y: 0.0 },
        ];
        assert!(try_fit_circle(&lb).is_none(), "L-bracket must not fit circle");
    }

    #[test]
    fn test_shallow_diagonal_collapses_to_single_line() {
        // Rasterize a 244px shallow 1:11 diagonal on a 2x grid (488 x 44 grid units)
        let mut pts = Vec::new();
        let mut cx = 0i32;
        let mut cy = 0i32;
        pts.push(GridPt { x: cx, y: cy });
        for step in 0..44 {
            let target_x = ((step + 1) * 488) / 44;
            while cx < target_x {
                cx += 1;
                pts.push(GridPt { x: cx, y: cy });
            }
            cy += 1;
            pts.push(GridPt { x: cx, y: cy });
        }
        let chain = SharedChain {
            id: 0,
            pts,
            closed: false,
        };
        let fitted = fit_shared_chain(&chain, 2.0, 0.50, true);
        assert!(
            fitted.segs.len() <= 2,
            "Shallow 1:11 diagonal fragmented into {} segments instead of 1 Line!",
            fitted.segs.len()
        );
    }

    #[test]
    fn test_ellipse_fit_accepts_ellipse_rejects_rect() {
        let mut ell = Vec::new();
        let n = 64;
        for i in 0..=n {
            let a = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64);
            ell.push(Pt {
                x: 100.0 + 40.0 * a.cos(),
                y: 80.0 + 20.0 * a.sin(),
            });
        }
        let fit = try_fit_ellipse(&ell).expect("true ellipse should fit");
        assert!((fit.0 - 100.0).abs() < 0.1);
        assert!((fit.1 - 80.0).abs() < 0.1);
        assert!((fit.2 - 40.0).abs() < 0.2);
        assert!((fit.3 - 20.0).abs() < 0.2);
        assert!(try_fit_rect(&ell).is_none(), "ellipse must not fit rect");
    }

    #[test]
    fn test_rect_fit_accepts_sharp_and_rounded_rejects_l_bracket() {
        let rect = vec![
            Pt { x: 10.0, y: 20.0 },
            Pt { x: 50.0, y: 20.0 },
            Pt { x: 90.0, y: 20.0 },
            Pt { x: 90.0, y: 40.0 },
            Pt { x: 90.0, y: 60.0 },
            Pt { x: 50.0, y: 60.0 },
            Pt { x: 10.0, y: 60.0 },
            Pt { x: 10.0, y: 40.0 },
            Pt { x: 10.0, y: 20.0 },
        ];
        let rf = try_fit_rect(&rect).expect("sharp rect should fit");
        assert!((rf.0 - 10.0).abs() < 0.1 && (rf.1 - 20.0).abs() < 0.1);
        assert!((rf.2 - 80.0).abs() < 0.1 && (rf.3 - 40.0).abs() < 0.1);
        assert!(rf.4 < 0.1, "sharp rect should have rx=0, got {}", rf.4);
        assert!(try_fit_ellipse(&rect).is_none(), "rect must not fit ellipse");

        // Rounded rectangle (x=0..100, y=0..60, rx=12)
        let mut rr = Vec::new();
        let corners = [
            (88.0, 12.0, -std::f64::consts::FRAC_PI_2, 0.0),
            (88.0, 48.0, 0.0, std::f64::consts::FRAC_PI_2),
            (12.0, 48.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
            (12.0, 12.0, std::f64::consts::PI, 1.5 * std::f64::consts::PI),
        ];
        for &(cx, cy, a0, a1) in &corners {
            for k in 0..=8 {
                let a = a0 + (a1 - a0) * (k as f64 / 8.0);
                rr.push(Pt { x: cx + 12.0 * a.cos(), y: cy + 12.0 * a.sin() });
            }
        }
        rr.push(rr[0]);
        let rrf = try_fit_rect(&rr).expect("rounded rect should fit");
        assert!((rrf.4 - 12.0).abs() < 1.2, "expected rx~12, got {}", rrf.4);
        assert!(try_fit_ellipse(&rr).is_none(), "rounded rect must not fit ellipse");
    }

    #[test]
    fn test_multiscale_fairing_silky_arc_and_sharp_arrow_tip() {
        // 1. Gentle curved arrow arc (R=100px, 60px chord) with 2x grid staircase + 12px wave noise
        let mut arc_pts = Vec::new();
        let mut cx = 0i32;
        let mut cy = 0i32;
        arc_pts.push(GridPt { x: cx, y: cy });
        for x in 1..=120 {
            let xf = x as f64 / 2.0;
            let ideal_y = 14.0 * (std::f64::consts::PI * xf / 60.0).sin()
                + 0.45 * (2.0 * std::f64::consts::PI * xf / 12.0).sin();
            let ty = (ideal_y * 2.0).round() as i32;
            while cx < x {
                cx += 1;
                arc_pts.push(GridPt { x: cx, y: cy });
            }
            while cy != ty {
                cy += (ty - cy).signum();
                arc_pts.push(GridPt { x: cx, y: cy });
            }
        }
        let arc_chain = SharedChain { id: 1, pts: arc_pts, closed: false };
        let fitted = fit_shared_chain(&arc_chain, 2.0, 0.42, true);
        assert!(
            fitted.segs.len() <= 5,
            "Gentle 60px curved arc fragmented into {} segments instead of silky <= 5!",
            fitted.segs.len()
        );
        // Verify G1 continuity at every interior cubic-cubic joint
        for w in fitted.segs.windows(2) {
            if let (
                PrimitiveSeg::Cubic { c2: a2, p3: mid, .. },
                PrimitiveSeg::Cubic { p0: b0, c1: b1, .. },
            ) = (w[0], w[1])
            {
                let ta = mid.sub(a2).normalize();
                let tb = b1.sub(b0).normalize();
                assert!(ta.dot(tb) > 0.99, "Interior cubic joint not G1-aligned: dot={}", ta.dot(tb));
            }
        }
    }

    #[test]
    fn test_g1_line_cubic_alignment_and_periodic_loop_smoothness() {
        // 1. Line -> Cubic smooth joint (12 deg mismatch) should align G1 via compact_segments
        let segs = vec![
            PrimitiveSeg::Line {
                p0: Pt { x: 0.0, y: 0.0 },
                p1: Pt { x: 10.0, y: 0.0 },
            },
            PrimitiveSeg::Cubic {
                p0: Pt { x: 10.0, y: 0.0 },
                c1: Pt { x: 13.0, y: 0.65 }, // ~12 deg off horizontal
                c2: Pt { x: 18.0, y: 3.0 },
                p3: Pt { x: 20.0, y: 8.0 },
            },
        ];
        let out = compact_segments(segs, 0.0, false);
        assert_eq!(out.len(), 2);
        if let PrimitiveSeg::Cubic { p0, c1, .. } = out[1] {
            let ub = c1.sub(p0).normalize();
            assert!(ub.x > 0.999 && ub.y.abs() < 1e-3, "Line-Cubic not G1 aligned: {:?}", ub);
        } else {
            panic!("Expected Cubic");
        }

        // 2. Smooth curved bean-shaped closed loop fitted via periodic G1 should have 0 interior L-C kinks
        let n = 64usize;
        let mut loop_pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let a = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64);
            let x = 50.0 + 30.0 * a.cos();
            let y = 50.0 + 16.0 * a.sin() + 4.5 * (2.0 * a).sin();
            loop_pts.push(Pt { x, y });
        }
        let mid = n / 2;
        let t0 = estimate_periodic_tangent(&loop_pts, 0);
        let tmid = estimate_periodic_tangent(&loop_pts, mid);
        let mut fitted = Vec::new();
        fit_smooth_segment_g1(&loop_pts[..=mid], t0, tmid.scale(-1.0), 0.42, 0, &mut fitted);
        fit_smooth_segment_g1(&loop_pts[mid..], tmid, t0.scale(-1.0), 0.42, 0, &mut fitted);
        let compacted = compact_segments(fitted, 0.45, true);
        assert!(compacted.len() >= 4, "Closed bean should not collapse below 4 segs");
        for i in 0..compacted.len() {
            let a = compacted[i];
            let b = compacted[(i + 1) % compacted.len()];
            if let (
                PrimitiveSeg::Cubic { c2: a2, p3: mid_p, .. },
                PrimitiveSeg::Cubic { p0: b0, c1: b1, .. },
            ) = (a, b)
            {
                let ta = mid_p.sub(a2).normalize();
                let tb = b1.sub(b0).normalize();
                assert!(ta.dot(tb) > 0.995, "Closed loop joint {} not G1: dot={}", i, ta.dot(tb));
            }
        }
    }

    #[test]
    fn test_chain_softness_separates_ramp_from_crisp_step_and_is_reversal_symmetric() {
        use crate::color::Rgb;
        use crate::segment::{Paint, RegionInfo, SegmentationResult};
        let w = 60usize;
        let h = 40usize;
        let n = w * h;
        let mut labels = vec![0i32; n];
        for y in 0..h {
            for x in 30..w {
                labels[y * w + x] = 1;
            }
        }
        let mk_seg = |labels: Vec<i32>| SegmentationResult {
            w2: w,
            h2: h,
            labels,
            regions: vec![
                RegionInfo {
                    id: 0, area: 1200, paint: Paint::Solid(Rgb { r: 100, g: 160, b: 230 }),
                    mean_rgb: Rgb { r: 100, g: 160, b: 230 }, is_thin: false, touches_border: false,
                    bbox: [0, 0, 30, h],
                },
                RegionInfo {
                    id: 1, area: 1200, paint: Paint::Solid(Rgb { r: 40, g: 100, b: 200 }),
                    mean_rgb: Rgb { r: 40, g: 100, b: 200 }, is_thin: false, touches_border: false,
                    bbox: [30, 0, w, h],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 0,
        };

        let raw_grid: Vec<GridPt> = (4..36).map(|y| GridPt { x: 30, y }).collect();
        let mut rev_grid = raw_grid.clone();
        rev_grid.reverse();

        // 1. Crisp hard step at x=30 (boundary = 0.80) -> softness MUST be 0.0!
        let mut crisp_rgb = vec![0u8; n * 3];
        for y in 0..h {
            for x in 0..w {
                let c = (y * w + x) * 3;
                if x < 30 {
                    crisp_rgb[c] = 100; crisp_rgb[c + 1] = 160; crisp_rgb[c + 2] = 230;
                } else {
                    crisp_rgb[c] = 40; crisp_rgb[c + 1] = 100; crisp_rgb[c + 2] = 200;
                }
            }
        }
        let crisp_b = vec![0.80f32; n];
        let seg1 = mk_seg(labels.clone());
        let sr_crisp = SubpixelRef {
            orig_rgb: &crisp_rgb,
            boundary: &crisp_b,
            labels: &seg1.labels,
            regions: &seg1.regions,
            w2: seg1.w2,
            h2: seg1.h2,
        };
        let s_crisp = compute_chain_softness(&raw_grid, 2.0, &sr_crisp, 0.0);
        assert_eq!(s_crisp, 0.0, "Crisp high-boundary edge must have softness=0.0, got {}", s_crisp);

        // 2. Wide 16-subpixel (8px) smooth shading ramp at x=30 (boundary = 0.06) -> softness > 0.65 AND reversal-symmetric!
        let mut ramp_rgb = vec![0u8; n * 3];
        for y in 0..h {
            for x in 0..w {
                let t = ((x as f64 - 22.0) / 16.0).clamp(0.0, 1.0);
                let c = (y * w + x) * 3;
                ramp_rgb[c] = (100.0 - 60.0 * t).round() as u8;
                ramp_rgb[c + 1] = (160.0 - 60.0 * t).round() as u8;
                ramp_rgb[c + 2] = (230.0 - 30.0 * t).round() as u8;
            }
        }
        let soft_b = vec![0.06f32; n];
        let seg2 = mk_seg(labels);
        let sr_soft = SubpixelRef {
            orig_rgb: &ramp_rgb,
            boundary: &soft_b,
            labels: &seg2.labels,
            regions: &seg2.regions,
            w2: seg2.w2,
            h2: seg2.h2,
        };
        let s_fwd = compute_chain_softness(&raw_grid, 2.0, &sr_soft, 0.0);
        let s_rev = compute_chain_softness(&rev_grid, 2.0, &sr_soft, 0.0);
        assert!(s_fwd > 0.65, "Wide smooth interior ramp should score high softness, got {}", s_fwd);
        assert!((s_fwd - s_rev).abs() < 1e-12, "Softness must be 100% reversal-symmetric: {} vs {}", s_fwd, s_rev);
    }

    #[test]
    fn test_curved_endpoint_tangent_recovers_exact_small_circle_tangent() {
        // Quarter-circle arc of radius r = 6.0px from theta=0 to theta=pi/2 (120 deg arc length ~ 12.6px)
        let r = 6.0f64;
        let pts: Vec<Pt> = (0..=24)
            .map(|i| {
                let th = (i as f64 / 24.0) * (2.0 * std::f64::consts::PI / 3.0);
                Pt { x: 50.0 + r * th.cos(), y: 50.0 + r * th.sin() }
            })
            .collect();
        let t_left = estimate_left_tangent(&pts);
        // True left tangent at theta=0 is (0, +1)
        let err_left_deg = t_left.dot(Pt { x: 0.0, y: 1.0 }).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err_left_deg < 3.0, "Left circle tangent error too large: {:.2} deg", err_left_deg);

        let t_right = estimate_right_tangent(&pts);
        // True inward right tangent at theta=120 deg points backward (-(-sin 120, cos 120)) = (sin 120, -cos 120)
        let th_end = 2.0 * std::f64::consts::PI / 3.0;
        let true_right = Pt { x: th_end.sin(), y: -th_end.cos() };
        let err_right_deg = t_right.dot(true_right).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err_right_deg < 3.0, "Right circle tangent error too large: {:.2} deg", err_right_deg);
    }
}
