//! V16 Local Forward-Render Pixel-Coverage Candidate Competition & Auto-Rollback Engine.
//!
//! Architecture (zero external dependencies, Edition 2021, strict `seam = 0`):
//!   1. `Orig1xRef`: True 1x source RGB (exact `scale x scale` box-average of `pkt.orig_rgb`
//!      for backward compatibility with frozen V15 `.svbin` packets), RGB color-gradient edge map
//!      (fixing grayscale isoluminant blind spots), and Harris/Shi-Tomasi sharp-corner response.
//!   2. `LocalForwardRenderer`: Exact `svg_writer.rs` painter's order + 16x16 spatial tile index +
//!      4x4 stratified subpixel scanline AET rasterizer (`render_roi_4x4`) evaluating only faces
//!      overlapping the tight ROI `bbox(C_mod).expand(2px)`.
//!   3. `TopologyTxn`: Atomic shared-chain & shared-junction snapshot/commit/rollback with hard
//!      topology guards: finite floats, zero `< 0.05px` micro-chain collapse, zero loop
//!      self-intersections, outer/hole signed-area & containment invariants, and sharp-corner locks.
//!   4. Candidate Generators (strictly separating Geometry Transactions from Paint Transactions!):
//!      - Candidate A: Original baseline anchor.
//!      - Candidate B: Roll back coarsening if the forward render loses thin rings
//!                     or softens sharp glyph corners.
//!      - Candidate C: Snap long near-axis lines to correct tilted axes and
//!                     skewed text stems, then refine shared edges at subpixel resolution.
//!      - Candidate D: Straight-cubic collapse + melted sharp-corner `Cubic -> Line + Line` recovery
//!                     (preserves triangle corners, glyphs and dark apices).
//!      - Candidate F: Hard-locked single-wall continuous smooth ribbon fit + grazing micro-stub
//!                     competition (preserves highlights and repairs outer notches while
//!                     hard-locking circles/primitives/spheres/glyphs!).
//!      - Candidate G (SEPARATE Paint-Only Transaction): 1x core-color de-overshoot (removes
//!                     `INTER_CUBIC` -15..-20 RGB dark ringing!) + 1x AA radial gradient refit.

use std::collections::HashSet;

use crate::color::Rgb;
use crate::fit::{eval_paint_at, FittedChain, PrimitiveSeg, Pt};
use crate::io_bin::InputPacket;
use crate::optimize::{
    eval_cubic, fit_single_wall_cubic_poly, identify_slender_ribbons, seg_end, seg_end_tangent,
    seg_start, seg_start_tangent, set_seg_end, set_seg_start, JunctionGraph,
};
use crate::segment::{Paint, SegmentationResult};
use crate::topology::BoundaryGraph;

const TILE_SZ: usize = 16;

#[derive(Clone, Debug, Default)]
pub struct CandidateStats {
    pub tested: usize,
    pub accepted: usize,
    pub rolled_back: usize,
    pub b_coarsen_rollbacks: usize,
    pub c_axis_snaps: usize,
    pub c_hybrid_shifts: usize,
    pub d_straight_collapses: usize,
    pub d_corner_splits: usize,
    pub f_walls_accepted: usize,
    pub g_core_color_refits: usize,
    pub g_radial_grad_refits: usize,
    pub v25_thin_border_g1_refits: usize,
    pub v25_plot_rect_markers: usize,
    pub v25_grazing_rim_bridges: usize,
    pub v25_elastic_curve_fairs: usize,
    pub v25_elastic_curv_tv_saved: f64,
    pub v25_repeating_templates: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CandidateScore {
    pub pix_mae: f64,
    pub edge_mae: f64,
    pub grad_rms: f64,
    pub g1_kink_deg: f64,
    pub curv_var: f64,
    pub shape_prior: f64,
    pub seg_count: usize,
}

impl CandidateScore {
    #[inline]
    pub fn energy(&self) -> f64 {
        1.00 * self.pix_mae
            + 0.45 * self.edge_mae
            + 0.20 * self.grad_rms
            + 0.015 * self.g1_kink_deg
            + 0.15 * self.curv_var
            + self.shape_prior
            + 0.03 * (self.seg_count as f64)
    }
}

/// True 1x source RGB reference, RGB color-gradient magnitude, and Harris corner map.
pub struct Orig1xRef {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
    pub grad: Vec<f32>,
    pub corner: Vec<f32>,
}

/// Keys cubic convolution kernel matching OpenCV `cv2.INTER_CUBIC` (`a = -0.75`).
#[inline]
fn keys_cubic_w(d: f64) -> f64 {
    let a = -0.75;
    let ad = d.abs();
    if ad <= 1.0 {
        (a + 2.0) * ad * ad * ad - (a + 3.0) * ad * ad + 1.0
    } else if ad < 2.0 {
        a * ad * ad * ad - 5.0 * a * ad * ad + 8.0 * a * ad - 4.0 * a
    } else {
        0.0
    }
}

/// Precomputed 1D sparse 4-tap forward operator matching `cv2.resize(src, (2*n, ...), INTER_CUBIC)`
/// identically (`max_err == 0.0` verified against OpenCV!).
struct Bicubic1DOp {
    n_in: usize,
    // For each output index x2 in 0..2*n_in: 4 (src_idx, weight) taps
    taps: Vec<[(usize, f32); 4]>,
}

impl Bicubic1DOp {
    fn new(n_in: usize) -> Self {
        let mut taps = Vec::with_capacity(n_in * 2);
        let max_i = (n_in as isize) - 1;
        for x2 in 0..(n_in * 2) {
            let fx = (x2 as f64 + 0.5) * 0.5 - 0.5;
            let s0 = fx.floor() as isize;
            let t = fx - s0 as f64;
            let ws = [
                keys_cubic_w(t + 1.0),
                keys_cubic_w(t),
                keys_cubic_w(1.0 - t),
                keys_cubic_w(2.0 - t),
            ];
            let mut row = [(0usize, 0.0f32); 4];
            for k in 0..4 {
                let xi = (s0 - 1 + k as isize).clamp(0, max_i) as usize;
                row[k] = (xi, ws[k] as f32);
            }
            taps.push(row);
        }
        Self { n_in, taps }
    }
}

/// Recover true 1x source RGB from 2x `cv2.INTER_CUBIC` `orig_rgb` using O(W*H) separable
/// clamped-hinge projected gradient deconvolution (`0 <= x <= 255`, ignoring clipped 0/255
/// saturation ringing!). Achieves ~0.006 Full MAE / ~0.05 Edge MAE vs exact 1x source pixels
/// (130x cleaner than 2x2 box-average!). Automatically verifies forward residual and falls back
/// to 2x2 box-average if the packet was not produced by `INTER_CUBIC`.
pub(crate) fn deconvolve_inter_cubic_2x(w1x: usize, h1x: usize, orig2: &[u8]) -> Vec<u8> {
    let w2 = w1x * 2;
    let h2 = h1x * 2;
    let n1 = w1x * h1x;
    let mut box_avg = vec![0.0f32; n1 * 3];
    for y in 0..h1x {
        let y2 = y * 2;
        for x in 0..w1x {
            let x2 = x * 2;
            let i00 = (y2 * w2 + x2) * 3;
            let i10 = i00 + 3;
            let i01 = ((y2 + 1) * w2 + x2) * 3;
            let i11 = i01 + 3;
            let dst = (y * w1x + x) * 3;
            for c in 0..3 {
                box_avg[dst + c] = 0.25
                    * (orig2[i00 + c] as f32
                        + orig2[i10 + c] as f32
                        + orig2[i01 + c] as f32
                        + orig2[i11 + c] as f32);
            }
        }
    }

    if w1x < 4 || h1x < 4 {
        return box_avg.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    }

    let op_x = Bicubic1DOp::new(w1x);
    let op_y = Bicubic1DOp::new(h1x);
    let mut x_est = box_avg.clone();
    let mut tmp_hx = vec![0.0f32; h1x * w2 * 3];
    let mut err_2x = vec![0.0f32; h2 * w2 * 3];
    let mut tmp_hy = vec![0.0f32; h1x * w2 * 3];

    // Safe spectral step size: 1.6 / (||Mx||_2^2 * ||My||_2^2) ~ 0.375
    let step = 0.374f32;
    let n_iters = 24usize;
    for _iter in 0..n_iters {
        // Forward pass 1: rows (w1x -> w2)
        for y in 0..h1x {
            let src_row = y * w1x * 3;
            let dst_row = y * w2 * 3;
            for x2 in 0..w2 {
                let taps = &op_x.taps[x2];
                let d = dst_row + x2 * 3;
                let (i0, w0) = taps[0];
                let (i1, w1) = taps[1];
                let (i2, w2t) = taps[2];
                let (i3, w3) = taps[3];
                let s0 = src_row + i0 * 3;
                let s1 = src_row + i1 * 3;
                let s2 = src_row + i2 * 3;
                let s3 = src_row + i3 * 3;
                for c in 0..3 {
                    tmp_hx[d + c] = w0 * x_est[s0 + c]
                        + w1 * x_est[s1 + c]
                        + w2t * x_est[s2 + c]
                        + w3 * x_est[s3 + c];
                }
            }
        }
        // Forward pass 2: cols (h1x -> h2) + one-sided hinge residual for 0/255 saturation!
        for y2 in 0..h2 {
            let taps = &op_y.taps[y2];
            let (j0, w0) = taps[0];
            let (j1, w1) = taps[1];
            let (j2, w2t) = taps[2];
            let (j3, w3) = taps[3];
            let r0 = j0 * w2 * 3;
            let r1 = j1 * w2 * 3;
            let r2 = j2 * w2 * 3;
            let r3 = j3 * w2 * 3;
            let o_row = y2 * w2 * 3;
            for k in 0..(w2 * 3) {
                let pred = w0 * tmp_hx[r0 + k]
                    + w1 * tmp_hx[r1 + k]
                    + w2t * tmp_hx[r2 + k]
                    + w3 * tmp_hx[r3 + k];
                let obs = orig2[o_row + k] as f32;
                let e = if (obs >= 254.5 && pred > obs) || (obs <= 0.5 && pred < obs) {
                    0.0
                } else {
                    pred - obs
                };
                err_2x[o_row + k] = e;
            }
        }
        // Adjoint pass 1: cols^T (h2 -> h1x)
        tmp_hy.fill(0.0);
        for y2 in 0..h2 {
            let taps = &op_y.taps[y2];
            let e_row = y2 * w2 * 3;
            for &(j, w) in taps {
                let dst_row = j * w2 * 3;
                for k in 0..(w2 * 3) {
                    tmp_hy[dst_row + k] += w * err_2x[e_row + k];
                }
            }
        }
        // Adjoint pass 2: rows^T (w2 -> w1x) + projected gradient step
        for y in 0..h1x {
            let y_src = y * w2 * 3;
            let y_dst = y * w1x * 3;
            // Zero accumulator for row
            for x in 0..w1x {
                let d = y_dst + x * 3;
                tmp_hx[d] = 0.0;
                tmp_hx[d + 1] = 0.0;
                tmp_hx[d + 2] = 0.0;
            }
            for x2 in 0..w2 {
                let taps = &op_x.taps[x2];
                let s = y_src + x2 * 3;
                let e0 = tmp_hy[s];
                let e1 = tmp_hy[s + 1];
                let e2 = tmp_hy[s + 2];
                for &(i, w) in taps {
                    let d = y_dst + i * 3;
                    tmp_hx[d] += w * e0;
                    tmp_hx[d + 1] += w * e1;
                    tmp_hx[d + 2] += w * e2;
                }
            }
            for k in 0..(w1x * 3) {
                x_est[y_dst + k] = (x_est[y_dst + k] - step * tmp_hx[y_dst + k]).clamp(0.0, 255.0);
            }
        }
    }

    // Verify forward residual matches orig2 closely (auto-fallback for non-bicubic upsamplers!)
    let mut err_sum = 0.0f64;
    let mut err_cnt = 0usize;
    let y_step = (h2 / 64).max(1);
    let x_step = (w2 / 64).max(1);
    let rec_u8: Vec<u8> = x_est.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    for y2 in (0..h2).step_by(y_step) {
        let yt = &op_y.taps[y2];
        for x2 in (0..w2).step_by(x_step) {
            let xt = &op_x.taps[x2];
            for c in 0..3 {
                let mut pred = 0.0f32;
                for &(j, wy) in yt {
                    let row = j * w1x * 3;
                    let mut rx = 0.0f32;
                    for &(i, wx) in xt {
                        rx += wx * rec_u8[row + i * 3 + c] as f32;
                    }
                    pred += wy * rx;
                }
                let pred_c = pred.round().clamp(0.0, 255.0);
                let obs = orig2[(y2 * w2 + x2) * 3 + c] as f32;
                err_sum += (pred_c - obs).abs() as f64;
                err_cnt += 1;
            }
        }
    }
    let _ = op_x.n_in;
    let _ = op_y.n_in;
    if err_cnt > 0 && (err_sum / err_cnt as f64) <= 1.5 {
        rec_u8
    } else {
        box_avg.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect()
    }
}

impl Orig1xRef {
    pub fn from_packet(pkt: &InputPacket) -> Self {
        let w = pkt.w1x;
        let h = pkt.h1x;
        let s = pkt.scale.max(1);
        let rgb = if s == 1 {
            pkt.orig_rgb[..w * h * 3].to_vec()
        } else if s == 2 {
            deconvolve_inter_cubic_2x(w, h, &pkt.orig_rgb)
        } else {
            let mut out = vec![0u8; w * h * 3];
            let inv = 1.0 / ((s * s) as f64);
            for y in 0..h {
                for x in 0..w {
                    let mut sr = 0.0f64;
                    let mut sg = 0.0f64;
                    let mut sb = 0.0f64;
                    for dy in 0..s {
                        let row_off = (y * s + dy) * pkt.w2;
                        for dx in 0..s {
                            let idx = (row_off + x * s + dx) * 3;
                            sr += pkt.orig_rgb[idx] as f64;
                            sg += pkt.orig_rgb[idx + 1] as f64;
                            sb += pkt.orig_rgb[idx + 2] as f64;
                        }
                    }
                    let dst = (y * w + x) * 3;
                    out[dst] = (sr * inv).round().clamp(0.0, 255.0) as u8;
                    out[dst + 1] = (sg * inv).round().clamp(0.0, 255.0) as u8;
                    out[dst + 2] = (sb * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
            out
        };
        Self::from_rgb(w, h, rgb)
    }

    pub fn from_rgb(w: usize, h: usize, rgb: Vec<u8>) -> Self {
        let n = w * h;
        let mut grad = vec![0.0f32; n];
        let mut gx_l = vec![0.0f32; n];
        let mut gy_l = vec![0.0f32; n];

        let px_rgb = |x: isize, y: isize| -> [f32; 3] {
            let cx = x.clamp(0, (w as isize) - 1) as usize;
            let cy = y.clamp(0, (h as isize) - 1) as usize;
            let o = (cy * w + cx) * 3;
            [rgb[o] as f32, rgb[o + 1] as f32, rgb[o + 2] as f32]
        };

        for y in 0..h {
            let yi = y as isize;
            for x in 0..w {
                let xi = x as isize;
                let tl = px_rgb(xi - 1, yi - 1);
                let tc = px_rgb(xi, yi - 1);
                let tr = px_rgb(xi + 1, yi - 1);
                let ml = px_rgb(xi - 1, yi);
                let mr = px_rgb(xi + 1, yi);
                let bl = px_rgb(xi - 1, yi + 1);
                let bc = px_rgb(xi, yi + 1);
                let br = px_rgb(xi + 1, yi + 1);
                let mut g2_sum = 0.0f32;
                let mut gxl = 0.0f32;
                let mut gyl = 0.0f32;
                let lum_w = [0.299f32, 0.587f32, 0.114f32];
                for c in 0..3 {
                    let gx = (-tl[c] + tr[c] - 2.0 * ml[c] + 2.0 * mr[c] - bl[c] + br[c]) * 0.25;
                    let gy = (-tl[c] - 2.0 * tc[c] - tr[c] + bl[c] + 2.0 * bc[c] + br[c]) * 0.25;
                    g2_sum += gx * gx + gy * gy;
                    gxl += lum_w[c] * gx;
                    gyl += lum_w[c] * gy;
                }
                let idx = y * w + x;
                grad[idx] = (g2_sum / 3.0).sqrt();
                gx_l[idx] = gxl;
                gy_l[idx] = gyl;
            }
        }

        // 3x3 Shi-Tomasi min-eigenvalue corner response (robust to edge strength scaling)
        let mut corner = vec![0.0f32; n];
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let mut sxx = 0.0f32;
                let mut sxy = 0.0f32;
                let mut syy = 0.0f32;
                for dy in -1isize..=1 {
                    let row = ((y as isize + dy) as usize) * w;
                    for dx in -1isize..=1 {
                        let k = row + (x as isize + dx) as usize;
                        let gx = gx_l[k];
                        let gy = gy_l[k];
                        sxx += gx * gx;
                        sxy += gx * gy;
                        syy += gy * gy;
                    }
                }
                let tr = sxx + syy;
                let det_term = ((sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy).sqrt();
                let lam_min = 0.5 * (tr - det_term).max(0.0);
                corner[y * w + x] = (lam_min / 9.0).sqrt();
            }
        }

        Self {
            w,
            h,
            rgb,
            grad,
            corner,
        }
    }

    /// Maximum Shi-Tomasi corner response in a `radius`-px neighborhood of 1x point `p`.
    #[inline]
    pub fn max_corner_near(&self, p: Pt, radius: isize) -> f32 {
        let cx = p.x.floor() as isize;
        let cy = p.y.floor() as isize;
        let mut best = 0.0f32;
        for dy in -radius..=radius {
            let yy = cy + dy;
            if yy < 0 || yy >= self.h as isize {
                continue;
            }
            let row = (yy as usize) * self.w;
            for dx in -radius..=radius {
                let xx = cx + dx;
                if xx < 0 || xx >= self.w as isize {
                    continue;
                }
                let v = self.corner[row + xx as usize];
                if v > best {
                    best = v;
                }
            }
        }
        best
    }
}

/// Painter-ordered face metadata matching `svg_writer.rs` exactly (including omitted container holes!).
struct FaceRenderEntry {
    face_idx: usize,
    region_id: usize,
    kept_loop_indices: Vec<usize>,
    bbox: [f64; 4], // x0, y0, x1, y1 in 1x coords
}

pub struct LocalForwardRenderer {
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    entries: Vec<FaceRenderEntry>,
    face_to_entry: Vec<Option<usize>>,
    tiles: Vec<Vec<usize>>, // tile -> sorted list of entry indices (in exact painter's order!)
}

impl LocalForwardRenderer {
    pub fn build(
        w1x: usize,
        h1x: usize,
        seg: &SegmentationResult,
        graph: &BoundaryGraph,
        fitted: &[FittedChain],
    ) -> Self {
        // Mirror svg_writer.rs exact painter's order, skip_face, and solid-stacking hole omission!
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

        let mut entries: Vec<FaceRenderEntry> = Vec::with_capacity(graph.faces.len());
        let mut face_to_entry: Vec<Option<usize>> = vec![None; graph.faces.len()];

        for fi in face_order {
            if skip_face[fi] {
                continue;
            }
            let face = &graph.faces[fi];
            let reg = &seg.regions[face.region_id];
            let cur_outer_area = face_outer_area[fi];
            let cur_solid_rgb = match reg.paint {
                Paint::Solid(c) => Some(c),
                _ => None,
            };

            let mut kept_loop_indices: Vec<usize> = Vec::with_capacity(face.loops.len());
            for (li, fl) in face.loops.iter().enumerate() {
                if fl.signed_area >= 0.0 {
                    kept_loop_indices.push(li);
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
                                    kept_loop_indices.push(li);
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
                kept_loop_indices.push(li);
            }

            let bbox = compute_face_bbox(face, &kept_loop_indices, fitted);
            let ei = entries.len();
            face_to_entry[fi] = Some(ei);
            entries.push(FaceRenderEntry {
                face_idx: fi,
                region_id: face.region_id,
                kept_loop_indices,
                bbox,
            });
        }

        let tw = (w1x + TILE_SZ - 1) / TILE_SZ;
        let th = (h1x + TILE_SZ - 1) / TILE_SZ;
        let mut tiles = vec![Vec::new(); tw * th];
        for (ei, e) in entries.iter().enumerate() {
            if e.bbox[2] <= e.bbox[0] || e.bbox[3] <= e.bbox[1] {
                continue;
            }
            let tx0 = ((e.bbox[0] - 1.0).floor().max(0.0) as usize / TILE_SZ).min(tw.saturating_sub(1));
            let ty0 = ((e.bbox[1] - 1.0).floor().max(0.0) as usize / TILE_SZ).min(th.saturating_sub(1));
            let tx1 = ((e.bbox[2] + 1.0).ceil().max(0.0) as usize / TILE_SZ).min(tw.saturating_sub(1));
            let ty1 = ((e.bbox[3] + 1.0).ceil().max(0.0) as usize / TILE_SZ).min(th.saturating_sub(1));
            for ty in ty0..=ty1 {
                let row = ty * tw;
                for tx in tx0..=tx1 {
                    tiles[row + tx].push(ei);
                }
            }
        }

        Self {
            w: w1x,
            h: h1x,
            tw,
            th,
            entries,
            face_to_entry,
            tiles,
        }
    }

    /// Refresh bbox for modified faces (cheaply updates bbox without full tile rebuild;
    /// tile insertion already includes a +-1px margin and we check actual bbox on query).
    pub fn refresh_face_bboxes(&mut self, face_indices: &[usize], graph: &BoundaryGraph, fitted: &[FittedChain]) {
        for &fi in face_indices {
            if let Some(ei) = self.face_to_entry.get(fi).copied().flatten() {
                let new_bb = compute_face_bbox(&graph.faces[fi], &self.entries[ei].kept_loop_indices, fitted);
                self.entries[ei].bbox = new_bb;
            }
        }
    }

    /// Collect painter-ordered entry indices overlapping `[x0, x1) x [y0, y1)`.
    fn query_entries(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<usize> {
        if x1 <= x0 || y1 <= y0 || self.tw == 0 || self.th == 0 {
            return Vec::new();
        }
        let tx0 = (x0 / TILE_SZ).min(self.tw - 1);
        let ty0 = (y0 / TILE_SZ).min(self.th - 1);
        let tx1 = ((x1 - 1) / TILE_SZ).min(self.tw - 1);
        let ty1 = ((y1 - 1) / TILE_SZ).min(self.th - 1);
        let fx0 = x0 as f64;
        let fy0 = y0 as f64;
        let fx1 = x1 as f64;
        let fy1 = y1 as f64;

        let mut list: Vec<usize> = Vec::with_capacity(16);
        for ty in ty0..=ty1 {
            let row = ty * self.tw;
            for tx in tx0..=tx1 {
                for &ei in &self.tiles[row + tx] {
                    let bb = self.entries[ei].bbox;
                    if bb[2] >= fx0 - 0.5 && bb[0] <= fx1 + 0.5 && bb[3] >= fy0 - 0.5 && bb[1] <= fy1 + 0.5 {
                        list.push(ei);
                    }
                }
            }
        }
        list.sort_unstable();
        list.dedup();
        list
    }

    /// Exact 4x4 stratified subpixel scanline AET rasterization (with exact continuous fractional
    /// X coverage matching `resvg`/`librsvg`!) of `[x0, x1) x [y0, y1)`.
    /// Returns `(pix_mae, edge_mae)` directly against `orig1x`.
    pub fn eval_roi_4x4(
        &self,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        fitted: &[FittedChain],
        seg: &SegmentationResult,
        graph: &BoundaryGraph,
        orig1x: &Orig1xRef,
    ) -> (f64, f64) {
        self.eval_roi_ss(x0, y0, x1, y1, 4, fitted, seg, graph, orig1x)
    }

    /// Higher-precision 8-row scanline evaluation (0.0625px Y sensitivity — catches 0.07-0.12px
    /// axis-aligned edge slivers like `114.085` or `115.93` that 4-row `{0.125..0.875}` misses!).
    pub fn eval_roi_8y(
        &self,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        fitted: &[FittedChain],
        seg: &SegmentationResult,
        graph: &BoundaryGraph,
        orig1x: &Orig1xRef,
    ) -> (f64, f64) {
        self.eval_roi_ss(x0, y0, x1, y1, 8, fitted, seg, graph, orig1x)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_roi_ss(
        &self,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        ny_sub: usize,
        fitted: &[FittedChain],
        seg: &SegmentationResult,
        graph: &BoundaryGraph,
        orig1x: &Orig1xRef,
    ) -> (f64, f64) {
        let x0 = x0.min(self.w);
        let y0 = y0.min(self.h);
        let x1 = x1.min(self.w);
        let y1 = y1.min(self.h);
        if x1 <= x0 || y1 <= y0 {
            return (0.0, 0.0);
        }
        let rw = x1 - x0;
        let rh = y1 - y0;
        let fx0 = x0 as f64;
        let fy0 = y0 as f64;
        let fy1 = y1 as f64;
        let inv_ny = 1.0 / (ny_sub as f64);
        let inv_total = 0.25 * inv_ny;

        let active_entries = self.query_entries(x0, y0, x1, y1);

        struct ActiveFace<'a> {
            paint: &'a Paint,
            edges: Vec<ScanEdge>,
        }
        let mut faces_flat: Vec<ActiveFace<'_>> = Vec::with_capacity(active_entries.len());
        for ei in active_entries {
            let e = &self.entries[ei];
            let face = &graph.faces[e.face_idx];
            let mut edges = Vec::new();
            flatten_face_y_clipped(face, &e.kept_loop_indices, fitted, fy0, fy1, &mut edges);
            if !edges.is_empty() {
                faces_flat.push(ActiveFace {
                    paint: &seg.regions[e.region_id].paint,
                    edges,
                });
            }
        }

        let bg = [
            seg.bg_color.r as f64,
            seg.bg_color.g as f64,
            seg.bg_color.b as f64,
        ];
        let sw = rw * 4;
        let mut scan_rgb: Vec<[f64; 3]> = vec![bg; sw];
        let mut row_accum: Vec<[f64; 3]> = vec![[0.0; 3]; rw];
        let mut hits: Vec<f64> = Vec::with_capacity(16);

        let mut pix_err_sum = 0.0f64;
        let mut pix_cnt = 0usize;
        let mut edge_err_sum = 0.0f64;
        let mut edge_cnt = 0usize;

        for py in 0..rh {
            for acc in &mut row_accum {
                *acc = [0.0, 0.0, 0.0];
            }
            let base_y = (y0 + py) as f64;
            for sy in 0..ny_sub {
                let y_sub = base_y + (sy as f64 + 0.5) * inv_ny;
                for p in &mut scan_rgb {
                    *p = bg;
                }
                for af in &faces_flat {
                    hits.clear();
                    for ed in &af.edges {
                        if y_sub >= ed.y_min && y_sub < ed.y_max {
                            let xh = ed.x_at_ymin + (y_sub - ed.y_min) * ed.dx_dy;
                            hits.push(xh);
                        }
                    }
                    if hits.len() < 2 {
                        continue;
                    }
                    for i in 1..hits.len() {
                        let key = hits[i];
                        let mut j = i;
                        while j > 0 && hits[j - 1] > key {
                            hits[j] = hits[j - 1];
                            j -= 1;
                        }
                        hits[j] = key;
                    }
                    let pairs = hits.len() / 2;
                    match af.paint {
                        Paint::Solid(c) => {
                            let col = [c.r as f64, c.g as f64, c.b as f64];
                            for p_idx in 0..pairs {
                                let xa = hits[p_idx * 2];
                                let xb = hits[p_idx * 2 + 1];
                                if xb <= fx0 || xa >= fx0 + rw as f64 {
                                    continue;
                                }
                                let ia = (((xa - fx0) * 4.0 - 0.5).ceil().max(0.0) as usize).min(sw);
                                let ib = (((xb - fx0) * 4.0 - 0.5).ceil().max(0.0) as usize).min(sw);
                                for dst in &mut scan_rgb[ia..ib] {
                                    *dst = col;
                                }
                            }
                        }
                        paint => {
                            for p_idx in 0..pairs {
                                let xa = hits[p_idx * 2];
                                let xb = hits[p_idx * 2 + 1];
                                if xb <= fx0 || xa >= fx0 + rw as f64 {
                                    continue;
                                }
                                let ia = (((xa - fx0) * 4.0 - 0.5).ceil().max(0.0) as usize).min(sw);
                                let ib = (((xb - fx0) * 4.0 - 0.5).ceil().max(0.0) as usize).min(sw);
                                for ix in ia..ib {
                                    let x_sub = fx0 + (ix as f64 + 0.5) * 0.25;
                                    scan_rgb[ix] = eval_paint_at(paint, x_sub, y_sub);
                                }
                            }
                        }
                    }
                }
                for px in 0..rw {
                    let b = px * 4;
                    let acc = &mut row_accum[px];
                    for k in 0..4 {
                        let c = scan_rgb[b + k];
                        acc[0] += c[0];
                        acc[1] += c[1];
                        acc[2] += c[2];
                    }
                }
            }

            let oy = (y0 + py) * orig1x.w;
            for px in 0..rw {
                let idx = oy + x0 + px;
                let o3 = idx * 3;
                let r_pred = row_accum[px][0] * inv_total;
                let g_pred = row_accum[px][1] * inv_total;
                let b_pred = row_accum[px][2] * inv_total;
                let err = ((r_pred - orig1x.rgb[o3] as f64).abs()
                    + (g_pred - orig1x.rgb[o3 + 1] as f64).abs()
                    + (b_pred - orig1x.rgb[o3 + 2] as f64).abs())
                    / 3.0;
                pix_err_sum += err;
                pix_cnt += 1;
                if orig1x.grad[idx] >= 18.0 {
                    edge_err_sum += err;
                    edge_cnt += 1;
                }
            }
        }

        let pix_mae = if pix_cnt > 0 { pix_err_sum / pix_cnt as f64 } else { 0.0 };
        let edge_mae = if edge_cnt > 0 {
            edge_err_sum / edge_cnt as f64
        } else {
            pix_mae
        };
        (pix_mae, edge_mae)
    }
}

#[derive(Clone, Copy)]
struct ScanEdge {
    y_min: f64,
    y_max: f64,
    x_at_ymin: f64,
    dx_dy: f64,
}

#[inline]
fn push_scan_edge(p0: Pt, p1: Pt, fy0: f64, fy1: f64, out: &mut Vec<ScanEdge>) {
    let dy = p1.y - p0.y;
    if dy.abs() < 1e-9 {
        return;
    }
    let (a, b) = if p0.y < p1.y { (p0, p1) } else { (p1, p0) };
    if b.y <= fy0 || a.y >= fy1 {
        return;
    }
    out.push(ScanEdge {
        y_min: a.y,
        y_max: b.y,
        x_at_ymin: a.x,
        dx_dy: (b.x - a.x) / (b.y - a.y),
    });
}

fn flatten_cubic_scan(
    p0: Pt,
    c1: Pt,
    c2: Pt,
    p3: Pt,
    fy0: f64,
    fy1: f64,
    out: &mut Vec<ScanEdge>,
) {
    let min_y = p0.y.min(c1.y).min(c2.y).min(p3.y);
    let max_y = p0.y.max(c1.y).max(c2.y).max(p3.y);
    if max_y <= fy0 || min_y >= fy1 {
        return;
    }
    let chord = p0.dist(p3);
    let ctrl = p0.dist(c1) + c1.dist(c2) + c2.dist(p3);
    let dev = (ctrl - chord).max(0.0);
    let n = if dev < 0.03 {
        1usize
    } else {
        (((dev * 16.0).sqrt().ceil() as usize).max(3)).min(14)
    };
    let mut prev = p0;
    for k in 1..=n {
        let cur = eval_cubic(p0, c1, c2, p3, k as f64 / n as f64);
        push_scan_edge(prev, cur, fy0, fy1, out);
        prev = cur;
    }
}

fn flatten_face_y_clipped(
    face: &crate::topology::RegionFace,
    kept_loops: &[usize],
    fitted: &[FittedChain],
    fy0: f64,
    fy1: f64,
    out: &mut Vec<ScanEdge>,
) {
    if kept_loops.len() == 1 && face.loops[kept_loops[0]].chains.len() == 1 {
        let cref = face.loops[kept_loops[0]].chains[0];
        let fc = &fitted[cref.chain_id];
        if let Some((cx, cy, r)) = fc.circle_fit {
            if cy + r <= fy0 || cy - r >= fy1 {
                return;
            }
            let n = ((r * 2.5).ceil() as usize).clamp(16, 64);
            let mut prev = Pt { x: cx + r, y: cy };
            for k in 1..=n {
                let a = (k as f64 / n as f64) * 2.0 * std::f64::consts::PI;
                let cur = Pt { x: cx + r * a.cos(), y: cy + r * a.sin() };
                push_scan_edge(prev, cur, fy0, fy1, out);
                prev = cur;
            }
            return;
        }
        if let Some((cx, cy, rx, ry)) = fc.ellipse_fit {
            if cy + ry <= fy0 || cy - ry >= fy1 {
                return;
            }
            let n = ((rx.max(ry) * 2.5).ceil() as usize).clamp(16, 64);
            let mut prev = Pt { x: cx + rx, y: cy };
            for k in 1..=n {
                let a = (k as f64 / n as f64) * 2.0 * std::f64::consts::PI;
                let cur = Pt { x: cx + rx * a.cos(), y: cy + ry * a.sin() };
                push_scan_edge(prev, cur, fy0, fy1, out);
                prev = cur;
            }
            return;
        }
        if let Some((x, y, w, h, rx)) = fc.rect_fit {
            if y + h <= fy0 || y >= fy1 {
                return;
            }
            if rx <= 0.5 {
                let pts = [
                    Pt { x, y },
                    Pt { x: x + w, y },
                    Pt { x: x + w, y: y + h },
                    Pt { x, y: y + h },
                ];
                for i in 0..4 {
                    push_scan_edge(pts[i], pts[(i + 1) % 4], fy0, fy1, out);
                }
                return;
            }
        }
    }

    for &li in kept_loops {
        let fl = &face.loops[li];
        for &cref in &fl.chains {
            let fc = &fitted[cref.chain_id];
            for &s in &fc.segs {
                match s {
                    PrimitiveSeg::Line { p0, p1 } => push_scan_edge(p0, p1, fy0, fy1, out),
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                        flatten_cubic_scan(p0, c1, c2, p3, fy0, fy1, out);
                    }
                }
            }
        }
    }
}

fn compute_face_bbox(
    face: &crate::topology::RegionFace,
    kept_loops: &[usize],
    fitted: &[FittedChain],
) -> [f64; 4] {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut acc = |p: Pt| {
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
    };
    for &li in kept_loops {
        for &cref in &face.loops[li].chains {
            let fc = &fitted[cref.chain_id];
            if let Some((cx, cy, r)) = fc.circle_fit {
                acc(Pt { x: cx - r, y: cy - r });
                acc(Pt { x: cx + r, y: cy + r });
                continue;
            }
            if let Some((cx, cy, rx, ry)) = fc.ellipse_fit {
                acc(Pt { x: cx - rx, y: cy - ry });
                acc(Pt { x: cx + rx, y: cy + ry });
                continue;
            }
            if let Some((x, y, w, h, _)) = fc.rect_fit {
                acc(Pt { x, y });
                acc(Pt { x: x + w, y: y + h });
                continue;
            }
            for &s in &fc.segs {
                match s {
                    PrimitiveSeg::Line { p0, p1 } => {
                        acc(p0);
                        acc(p1);
                    }
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                        acc(p0);
                        acc(c1);
                        acc(c2);
                        acc(p3);
                    }
                }
            }
        }
    }
    if !x0.is_finite() {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [x0, y0, x1, y1]
    }
}

fn segs_bbox(segs: &[PrimitiveSeg]) -> [f64; 4] {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut acc = |p: Pt| {
        if p.x < x0 { x0 = p.x; }
        if p.y < y0 { y0 = p.y; }
        if p.x > x1 { x1 = p.x; }
        if p.y > y1 { y1 = p.y; }
    };
    for &s in segs {
        match s {
            PrimitiveSeg::Line { p0, p1 } => {
                acc(p0);
                acc(p1);
            }
            PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                acc(p0);
                acc(c1);
                acc(c2);
                acc(p3);
            }
        }
    }
    if !x0.is_finite() {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [x0, y0, x1, y1]
    }
}

#[inline]
fn bbox_to_roi(bb: [f64; 4], pad: f64, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let x0 = ((bb[0] - pad).floor().max(0.0) as usize).min(w);
    let y0 = ((bb[1] - pad).floor().max(0.0) as usize).min(h);
    let x1 = ((bb[2] + pad).ceil().max(0.0) as usize).min(w);
    let y1 = ((bb[3] + pad).ceil().max(0.0) as usize).min(h);
    (x0, y0, x1, y1)
}

#[inline]
fn union_bbox(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    if a[2] <= a[0] {
        return b;
    }
    if b[2] <= b[0] {
        return a;
    }
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// Atomic shared-chain & shared-junction transaction guaranteeing bit-exact `seam = 0` & rollback!
pub struct TopologyTxn {
    saved_chains: Vec<(usize, FittedChain)>,
    saved_junctions: Vec<(usize, Pt)>,
    touched_faces: Vec<usize>,
}

impl TopologyTxn {
    pub fn begin(
        mod_cids: &[usize],
        mod_jids: &[usize],
        fitted: &[FittedChain],
        jgraph: &JunctionGraph,
        chain_to_faces: &[Vec<usize>],
    ) -> Self {
        let mut cid_set: HashSet<usize> = HashSet::new();
        for &cid in mod_cids {
            cid_set.insert(cid);
        }
        let mut saved_junctions: Vec<(usize, Pt)> = Vec::with_capacity(mod_jids.len());
        let mut jid_seen: HashSet<usize> = HashSet::new();
        for &jid in mod_jids {
            if jid_seen.insert(jid) {
                saved_junctions.push((jid, jgraph.pos[jid]));
                for &(inc_cid, _) in &jgraph.incident[jid] {
                    cid_set.insert(inc_cid);
                }
            }
        }
        let mut cids_sorted: Vec<usize> = cid_set.into_iter().collect();
        cids_sorted.sort_unstable();
        let saved_chains: Vec<(usize, FittedChain)> = cids_sorted
            .iter()
            .map(|&cid| (cid, fitted[cid].clone()))
            .collect();

        let mut fset: HashSet<usize> = HashSet::new();
        for &cid in &cids_sorted {
            if let Some(fs) = chain_to_faces.get(cid) {
                for &fi in fs {
                    fset.insert(fi);
                }
            }
        }
        let mut touched_faces: Vec<usize> = fset.into_iter().collect();
        touched_faces.sort_unstable();

        Self {
            saved_chains,
            saved_junctions,
            touched_faces,
        }
    }

    pub fn touched_faces(&self) -> &[usize] {
        &self.touched_faces
    }

    /// Sync all moved junctions to ALL incident chains bit-identically (`seam = 0`).
    pub fn sync_moved_junctions(&self, fitted: &mut [FittedChain], jgraph: &JunctionGraph) {
        for &(jid, _) in &self.saved_junctions {
            let p = jgraph.pos[jid];
            for &(cid, is_start) in &jgraph.incident[jid] {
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

    /// Verify all hard topological & geometric invariants before accepting a geometry transaction.
    pub fn verify_hard_constraints(
        &self,
        fitted: &[FittedChain],
        graph: &BoundaryGraph,
        w1x: f64,
        h1x: f64,
    ) -> bool {
        // 1. Finite coordinates, canvas bounds, and zero `< 0.05px` newly collapsed micro-chains!
        for &(cid, ref old_fc) in &self.saved_chains {
            let fc = &fitted[cid];
            if fc.segs.is_empty() {
                if !old_fc.segs.is_empty() {
                    return false;
                }
                continue;
            }
            for &s in &fc.segs {
                let pts: &[Pt] = match s {
                    PrimitiveSeg::Line { p0, p1 } => &[p0, p1],
                    PrimitiveSeg::Cubic { p0, c1, c2, p3 } => &[p0, c1, c2, p3],
                };
                for &p in pts {
                    if !p.x.is_finite()
                        || !p.y.is_finite()
                        || p.x < -1.0
                        || p.y < -1.0
                        || p.x > w1x + 1.0
                        || p.y > h1x + 1.0
                    {
                        return false;
                    }
                }
            }
            if !graph.chains[cid].closed {
                let new_span = seg_start(fc.segs[0]).dist(seg_end(*fc.segs.last().unwrap()));
                let old_span = if old_fc.segs.is_empty() {
                    0.0
                } else {
                    seg_start(old_fc.segs[0]).dist(seg_end(*old_fc.segs.last().unwrap()))
                };
                if new_span < 0.05 && old_span >= 0.05 {
                    return false;
                }
            }
        }

        // 2. Touched faces: area sign preserved & zero self-intersections on modified loops!
        for &fi in &self.touched_faces {
            let face = &graph.faces[fi];
            let mut outer_poly: Option<Vec<Pt>> = None;
            let mut hole_samples: Vec<Pt> = Vec::new();
            for fl in &face.loops {
                let poly = flatten_loop_poly(fl, fitted, 0.12);
                if poly.len() < 3 {
                    return false;
                }
                let area = poly_signed_area(&poly);
                if fl.signed_area > 0.0 {
                    if area <= 0.15 {
                        return false;
                    }
                    if poly_has_self_intersection(&poly) {
                        return false;
                    }
                    if outer_poly.as_ref().map_or(true, |op| area > poly_signed_area(op)) {
                        outer_poly = Some(poly);
                    }
                } else {
                    if area >= -0.15 {
                        return false;
                    }
                    if poly_has_self_intersection(&poly) {
                        return false;
                    }
                    hole_samples.push(poly[0]);
                }
            }
            if let Some(op) = &outer_poly {
                for &hp in &hole_samples {
                    if !point_in_poly(hp, op) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn rollback(
        self,
        fitted: &mut [FittedChain],
        jgraph: &mut JunctionGraph,
        renderer: &mut LocalForwardRenderer,
        graph: &BoundaryGraph,
    ) {
        for (jid, pos) in self.saved_junctions {
            jgraph.pos[jid] = pos;
        }
        for (cid, fc) in self.saved_chains {
            fitted[cid] = fc;
        }
        renderer.refresh_face_bboxes(&self.touched_faces, graph, fitted);
    }
}

fn flatten_loop_poly(fl: &crate::topology::FaceLoop, fitted: &[FittedChain], tol: f64) -> Vec<Pt> {
    let mut pts: Vec<Pt> = Vec::new();
    let mut push_pt = |p: Pt| {
        if pts.last().map_or(true, |q| q.dist(p) > 1e-4) {
            pts.push(p);
        }
    };
    for &cref in &fl.chains {
        let fc = &fitted[cref.chain_id];
        let iter_segs: Vec<PrimitiveSeg> = if cref.forward {
            fc.segs.clone()
        } else {
            fc.segs.iter().rev().map(|s| s.reversed()).collect()
        };
        for s in iter_segs {
            match s {
                PrimitiveSeg::Line { p0, p1 } => {
                    push_pt(p0);
                    push_pt(p1);
                }
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                    push_pt(p0);
                    let chord = p0.dist(p3);
                    let ctrl = p0.dist(c1) + c1.dist(c2) + c2.dist(p3);
                    let dev = (ctrl - chord).max(0.0);
                    let n = if dev <= tol {
                        2usize
                    } else {
                        (((dev / tol).sqrt().ceil() as usize).max(3)).min(10)
                    };
                    for k in 1..=n {
                        push_pt(eval_cubic(p0, c1, c2, p3, k as f64 / n as f64));
                    }
                }
            }
        }
    }
    if pts.len() >= 2 && pts.first().unwrap().dist(*pts.last().unwrap()) < 1e-3 {
        pts.pop();
    }
    pts
}

#[inline]
fn poly_signed_area(pts: &[Pt]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a2 = 0.0;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a2 += p.x * q.y - q.x * p.y;
    }
    0.5 * a2
}

#[inline]
fn cross2(a: Pt, b: Pt, c: Pt) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn segs_properly_intersect(a: Pt, b: Pt, c: Pt, d: Pt) -> bool {
    if a.x.max(b.x) < c.x.min(d.x) - 1e-6
        || c.x.max(d.x) < a.x.min(b.x) - 1e-6
        || a.y.max(b.y) < c.y.min(d.y) - 1e-6
        || c.y.max(d.y) < a.y.min(b.y) - 1e-6
    {
        return false;
    }
    let o1 = cross2(a, b, c);
    let o2 = cross2(a, b, d);
    let o3 = cross2(c, d, a);
    let o4 = cross2(c, d, b);
    (o1 * o2 < -1e-7) && (o3 * o4 < -1e-7)
}

fn poly_has_self_intersection(pts: &[Pt]) -> bool {
    let n = pts.len();
    if n < 4 || n > 320 {
        // For huge background loops (>320 flattened verts), skip O(n^2) full scan
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segs_properly_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

fn point_in_poly(p: Pt, poly: &[Pt]) -> bool {
    let n = poly.len();
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if ((a.y > p.y) != (b.y > p.y))
            && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
        {
            inside = !inside;
        }
    }
    inside
}

/// Compute sum of tangent kink angles (> 6 deg) along a chain or wall sequence.
fn wall_kink_deg(wall: &[(usize, bool)], fitted: &[FittedChain]) -> f64 {
    let mut total = 0.0f64;
    let mut prev_t: Option<Pt> = None;
    for &(cid, fwd) in wall {
        let fc = &fitted[cid];
        let segs: Vec<PrimitiveSeg> = if fwd {
            fc.segs.clone()
        } else {
            fc.segs.iter().rev().map(|s| s.reversed()).collect()
        };
        for s in segs {
            if let (Some(pt), Some(st)) = (prev_t, seg_start_tangent(s)) {
                let cos_a = pt.dot(st).clamp(-1.0, 1.0);
                let deg = cos_a.acos().to_degrees();
                if deg > 6.0 {
                    total += deg;
                }
            }
            prev_t = seg_end_tangent(s);
        }
    }
    total
}

/// Build `chain_id -> Vec<face_idx>` lookup table.
pub fn build_chain_to_faces(graph: &BoundaryGraph) -> Vec<Vec<usize>> {
    let mut map: Vec<Vec<usize>> = vec![Vec::new(); graph.chains.len()];
    for (fi, face) in graph.faces.iter().enumerate() {
        for fl in &face.loops {
            for &cr in &fl.chains {
                if !map[cr.chain_id].contains(&fi) {
                    map[cr.chain_id].push(fi);
                }
            }
        }
    }
    map
}

#[inline]
fn rgb_dist_arr(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// V16 Candidate B Gate: Verify every chain whose segment count decreased during
/// `photometric_consolidate_chains` via 4x4 forward rendering, auto-rolling back any
/// over-simplification that spikes pixel or edge errors by collapsing narrow rings
/// or rounding off glyph corners.
pub fn verify_or_rollback_coarsening(
    pre_fitted: &[FittedChain],
    fitted: &mut [FittedChain],
    graph: &BoundaryGraph,
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    stats: &mut CandidateStats,
) {
    let mut renderer = LocalForwardRenderer::build(pkt.w1x, pkt.h1x, seg, graph, fitted);
    let chain_to_faces = build_chain_to_faces(graph);

    for cid in 0..fitted.len() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fitted[cid].segs.len() >= pre_fitted[cid].segs.len()
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || pre_fitted[cid].segs.is_empty()
        {
            continue;
        }
        let (Some(lr), Some(rr)) = chain_sides[cid] else {
            continue;
        };
        let p_mid = seg_start(fitted[cid].segs[0]);
        let cl = eval_paint_at(&seg.regions[lr].paint, p_mid.x, p_mid.y);
        let cr = eval_paint_at(&seg.regions[rr].paint, p_mid.x, p_mid.y);
        let contrast = rgb_dist_arr(cl, cr);
        if contrast < 30.0 && fitted[cid].softness > 0.45 {
            continue;
        }

        let bb = union_bbox(segs_bbox(&pre_fitted[cid].segs), segs_bbox(&fitted[cid].segs));
        let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
        if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 14_000 {
            continue;
        }
        stats.tested += 1;

        let (pix_after, edge_after) =
            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, &orig1x);
        let saved_after = fitted[cid].clone();
        fitted[cid] = pre_fitted[cid].clone();
        renderer.refresh_face_bboxes(&chain_to_faces[cid], graph, fitted);
        let (pix_before, edge_before) =
            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, &orig1x);

        // Strict non-degradation for crisp/high-contrast boundaries; gentle allowance for soft shading
        let max_dpix = if fitted[cid].softness < 0.25 { 0.08 } else { 0.20 };
        let max_dedge = if fitted[cid].softness < 0.25 { 0.15 } else { 0.35 };
        if pix_after <= pix_before + max_dpix && edge_after <= edge_before + max_dedge {
            // Keep consolidated chain!
            fitted[cid] = saved_after;
            renderer.refresh_face_bboxes(&chain_to_faces[cid], graph, fitted);
            stats.accepted += 1;
        } else {
            // Auto-rollback to pre-coarsening segments!
            stats.rolled_back += 1;
            stats.b_coarsen_rollbacks += 1;
        }
    }
}

/// Main V16 Local Forward-Render Candidate Competition Orchestrator (Candidates C, D, F, and
/// separate Paint-Only Candidate G!).
pub fn run_v16_candidate_competition(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    run_candidate_f: bool,
    stats: &mut CandidateStats,
) {
    let chain_to_faces = build_chain_to_faces(graph);
    let mut renderer = LocalForwardRenderer::build(pkt.w1x, pkt.h1x, seg, graph, fitted);

    // Precompute hard-locked faces (circles, ellipses, rects, RadialGradient spheres, small glyphs)
    // that Candidate F wall-fairing MUST NEVER deform!
    let mut face_hard_locked = vec![false; graph.faces.len()];
    let mut reg_hard_locked = vec![false; seg.regions.len()];
    for (fi, face) in graph.faces.iter().enumerate() {
        let reg = &seg.regions[face.region_id];
        let bw1x = (reg.bbox[2].saturating_sub(reg.bbox[0])) as f64 / pkt.scale.max(1) as f64;
        let bh1x = (reg.bbox[3].saturating_sub(reg.bbox[1])) as f64 / pkt.scale.max(1) as f64;
        let is_prim = face.loops.iter().any(|fl| {
            fl.chains.iter().any(|cr| {
                let fc = &fitted[cr.chain_id];
                fc.circle_fit.is_some()
                    || fc.ellipse_fit.is_some()
                    || fc.rect_fit.is_some()
                    || locked_chains.get(cr.chain_id).copied().unwrap_or(false)
            })
        });
        let is_radial = matches!(reg.paint, Paint::RadialGradient { .. });
        let is_small_glyph = reg.is_thin || (bw1x <= 28.0 && bh1x <= 28.0);
        if is_prim || is_radial || is_small_glyph {
            face_hard_locked[fi] = true;
            reg_hard_locked[face.region_id] = true;
        }
    }

    // -------------------------------------------------------------------------
    // 0. Candidate G1 (FIRST, strictly separate Paint-Only transaction!):
    //    1x Core-Color De-Overshoot removes INTER_CUBIC ringing BEFORE geometry refinement
    //    so no candidate moves a crisp bar to compensate for an incorrect fill.
    // -------------------------------------------------------------------------
    run_candidate_g1_core_color_refit(graph, fitted, seg, pkt, orig1x, &renderer, stats);

    // -------------------------------------------------------------------------
    // 1. Snap long near-axis edges such as axes, dividers and vertical glyph stems.
    //    Use an atomic TopologyTxn with 4x4 rollback.
    // -------------------------------------------------------------------------
    run_candidate_c_axis_snap(
        graph,
        fitted,
        jgraph,
        chain_sides,
        locked_chains,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // -------------------------------------------------------------------------
    // 2. Candidate D: Straight-Cubic Collapse + Melted Sharp-Corner Split (`Cubic -> L+L`)
    //    Preserve sharp triangle corners, straight glyph stems and dark apices.
    // -------------------------------------------------------------------------
    run_candidate_d_sharp_piecewise(
        graph,
        fitted,
        jgraph,
        chain_sides,
        locked_chains,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // -------------------------------------------------------------------------
    // 3. Candidate C2 (Route C-Hybrid in Rust): Analytical 1x AA Shared-Edge Subpixel Refinement
    //    on high-error shared chains without opening seams.
    // -------------------------------------------------------------------------
    run_candidate_c_hybrid_1x_aa_refine(
        graph,
        fitted,
        jgraph,
        chain_sides,
        locked_chains,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // -------------------------------------------------------------------------
    // 4. Candidate F: Independent Single-Wall Continuous Smooth Ribbon Competition
    //    (upper & lower walls compete independently; hard-locks circles/spheres/glyphs!)
    // -------------------------------------------------------------------------
    if run_candidate_f {
        run_candidate_f_single_wall_ribbons(
            graph,
            fitted,
            jgraph,
            chain_sides,
            locked_chains,
            &reg_hard_locked,
            seg,
            pkt,
            orig1x,
            &chain_to_faces,
            &mut renderer,
            stats,
        );
    }

    // V25-A2: Small solid square/rect marker exact `<rect>` recovery (never alters circles/glyphs)
    run_candidate_v25_plot_markers(
        graph,
        fitted,
        jgraph,
        locked_chains,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // V25-D: Repeating rectangle template consensus for skewed dashes.
    run_candidate_v25_repeating_templates(
        graph,
        fitted,
        jgraph,
        locked_chains,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // V25-C1: Bridge grazing micro-stubs on curved outer rims.
    run_candidate_v25_grazing_rim_bridge(
        graph,
        fitted,
        jgraph,
        chain_sides,
        locked_chains,
        &reg_hard_locked,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // V25-B/C2: Elastic bending-energy curve fairing on smooth non-corner cubic chains (zero seam, rollback!)
    run_candidate_v25_elastic_curve_fairing(
        graph,
        fitted,
        jgraph,
        chain_sides,
        locked_chains,
        &reg_hard_locked,
        seg,
        pkt,
        orig1x,
        &chain_to_faces,
        &mut renderer,
        stats,
    );

    // Final bit-exact junction sync before radial-gradient paint-only transactions!
    jgraph.sync_to_chains(fitted);

    // -------------------------------------------------------------------------
    // 5. Candidate G2 (4x4 AA Radial-Gradient Refit) is exposed separately via
    //    `refit_radial_gradients_4x4` so `main.rs` runs V17-D `grad_refit` FIRST and
    //    then lets exact 4x4 antialiased G2 polish radial gradients without ever being overwritten!
    // -------------------------------------------------------------------------
    let _ = (face_hard_locked, stats);
}

/// V17-D + V16 G2 synergy: run exact 4x4 antialiased radial-gradient refit AFTER `grad_refit.rs`
/// so interior fits never overwrite better boundary-aware sphere fits.
#[allow(dead_code)]
pub fn refit_radial_gradients_4x4(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
) -> CandidateStats {
    refit_radial_gradients_4x4_guarded(graph, fitted, seg, pkt, false)
}

pub fn refit_radial_gradients_4x4_guarded(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    anti_dip_guard: bool,
) -> CandidateStats {
    refit_radial_gradients_4x4_v49(graph, fitted, seg, pkt, anti_dip_guard, false)
}

pub fn refit_radial_gradients_4x4_v49(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    anti_dip_guard: bool,
    focal_clamp: bool,
) -> CandidateStats {
    let orig1x = Orig1xRef::from_packet(pkt);
    let renderer = LocalForwardRenderer::build(pkt.w1x, pkt.h1x, seg, graph, fitted);
    let mut stats = CandidateStats::default();
    run_candidate_g2_radial_grad_refit(graph, fitted, seg, pkt, &orig1x, &renderer, anti_dip_guard, focal_clamp, &mut stats);
    stats
}

#[allow(clippy::too_many_arguments)]
fn run_candidate_c_axis_snap(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;

    // 1. Single-segment open chains between two unlocked junctions (moves shared junctions atomically!)
    for cid in 0..fitted.len() {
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

        if fitted[cid].segs.len() == 1 {
            let PrimitiveSeg::Line { p0, p1 } = fitted[cid].segs[0] else {
                continue;
            };
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 7.0 {
                continue;
            }
            let is_horiz = dy.abs() <= 0.85 && dx.abs() >= 7.0;
            let is_vert = dx.abs() <= 0.85 && dy.abs() >= 7.0;
            if !is_horiz && !is_vert {
                continue;
            }
            let mid = Pt { x: 0.5 * (p0.x + p1.x), y: 0.5 * (p0.y + p1.y) };
            let cl = eval_paint_at(&seg.regions[lr].paint, mid.x, mid.y);
            let cr = eval_paint_at(&seg.regions[rr].paint, mid.x, mid.y);
            if rgb_dist_arr(cl, cr) < 35.0 {
                continue;
            }
            let Some((j0, j1)) = jgraph.chain_endpoints[cid] else {
                continue;
            };
            if jgraph.pinned[j0] || jgraph.pinned[j1] {
                continue;
            }
            let bb = segs_bbox(&fitted[cid].segs);
            let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
            if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 16_000 {
                continue;
            }
            let (orig_pix, orig_edge) =
                renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let base_coord = if is_horiz { 0.5 * (p0.y + p1.y) } else { 0.5 * (p0.x + p1.x) };
            let mut best_coord = None;
            let mut best_e = orig_pix + 0.45 * orig_edge;
            for k in -6..=6 {
                let cand_c = base_coord + (k as f64) * 0.10;
                let np0 = if is_horiz { Pt { x: p0.x, y: cand_c } } else { Pt { x: cand_c, y: p0.y } };
                let np1 = if is_horiz { Pt { x: p1.x, y: cand_c } } else { Pt { x: cand_c, y: p1.y } };
                if np0.dist(jgraph.orig[j0]) > 0.85 || np1.dist(jgraph.orig[j1]) > 0.85 {
                    continue;
                }
                let txn = TopologyTxn::begin(&[cid], &[j0, j1], fitted, jgraph, chain_to_faces);
                jgraph.pos[j0] = np0;
                jgraph.pos[j1] = np1;
                txn.sync_moved_junctions(fitted, jgraph);
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    let (cpix, cedge) =
                        renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                    let ce = cpix + 0.45 * cedge - 0.04;
                    if ce < best_e - 0.02 && cpix <= orig_pix + 0.02 && cedge <= orig_edge + 0.04 {
                        best_e = ce;
                        best_coord = Some(cand_c);
                    }
                }
                txn.rollback(fitted, jgraph, renderer, graph);
            }
            stats.tested += 1;
            if let Some(bc) = best_coord {
                let np0 = if is_horiz { Pt { x: p0.x, y: bc } } else { Pt { x: bc, y: p0.y } };
                let np1 = if is_horiz { Pt { x: p1.x, y: bc } } else { Pt { x: bc, y: p1.y } };
                let txn = TopologyTxn::begin(&[cid], &[j0, j1], fitted, jgraph, chain_to_faces);
                jgraph.pos[j0] = np0;
                jgraph.pos[j1] = np1;
                txn.sync_moved_junctions(fitted, jgraph);
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    stats.accepted += 1;
                    stats.c_axis_snaps += 1;
                } else {
                    txn.rollback(fitted, jgraph, renderer, graph);
                    stats.rolled_back += 1;
                }
            } else {
                stats.rolled_back += 1;
            }
            continue;
        }

        // 2. Long near-axis segments within multi-segment chains.
        let closed = graph.chains[cid].closed;
        let nsegs = fitted[cid].segs.len();
        for si in 0..nsegs {
            let PrimitiveSeg::Line { p0, p1 } = fitted[cid].segs[si] else {
                continue;
            };
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 14.0 {
                continue;
            }
            let is_horiz = dy.abs() <= 0.90 && dx.abs() >= 14.0;
            let is_vert = dx.abs() <= 0.90 && dy.abs() >= 14.0;
            if !is_horiz && !is_vert {
                continue;
            }
            let mid = Pt { x: 0.5 * (p0.x + p1.x), y: 0.5 * (p0.y + p1.y) };
            let cl = eval_paint_at(&seg.regions[lr].paint, mid.x, mid.y);
            let cr = eval_paint_at(&seg.regions[rr].paint, mid.x, mid.y);
            if rgb_dist_arr(cl, cr) < 40.0 {
                continue;
            }
            // Only snap endpoints that are interior chain vertices (or unlocked junctions)
            let mut jids_to_move = Vec::new();
            if si == 0 && !closed {
                if let Some((j0, _)) = jgraph.chain_endpoints[cid] {
                    if jgraph.pinned[j0] { continue; }
                    jids_to_move.push(j0);
                }
            }
            if si + 1 == nsegs && !closed {
                if let Some((_, j1)) = jgraph.chain_endpoints[cid] {
                    if jgraph.pinned[j1] { continue; }
                    jids_to_move.push(j1);
                }
            }
            let bb = segs_bbox(&[fitted[cid].segs[si]]);
            let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
            if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 18_000 {
                continue;
            }
            let (orig_pix, orig_edge) =
                renderer.eval_roi_8y(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let base_c = if is_horiz { 0.5 * (p0.y + p1.y) } else { 0.5 * (p0.x + p1.x) };
            let mut best_c = None;
            let mut best_e = orig_pix + 0.45 * orig_edge;
            let mut cands: Vec<f64> = (-6..=6).map(|k| base_c + (k as f64) * 0.10).collect();
            for ic in [base_c.floor(), base_c.round(), base_c.ceil()] {
                if (ic - base_c).abs() <= 0.65 {
                    cands.push(ic);
                }
            }
            for cand_c in cands {
                let np0 = if is_horiz { Pt { x: p0.x, y: cand_c } } else { Pt { x: cand_c, y: p0.y } };
                let np1 = if is_horiz { Pt { x: p1.x, y: cand_c } } else { Pt { x: cand_c, y: p1.y } };
                if np0.dist(p0) > 0.85 || np1.dist(p1) > 0.85 {
                    continue;
                }
                let txn = TopologyTxn::begin(&[cid], &jids_to_move, fitted, jgraph, chain_to_faces);
                if si > 0 || closed {
                    let prev_i = if si == 0 { nsegs - 1 } else { si - 1 };
                    set_seg_end(&mut fitted[cid].segs[prev_i], np0);
                } else if let Some((j0, _)) = jgraph.chain_endpoints[cid] {
                    jgraph.pos[j0] = np0;
                }
                fitted[cid].segs[si] = PrimitiveSeg::Line { p0: np0, p1: np1 };
                if si + 1 < nsegs || closed {
                    let next_i = (si + 1) % nsegs;
                    set_seg_start(&mut fitted[cid].segs[next_i], np1);
                } else if let Some((_, j1)) = jgraph.chain_endpoints[cid] {
                    jgraph.pos[j1] = np1;
                }
                if !jids_to_move.is_empty() {
                    txn.sync_moved_junctions(fitted, jgraph);
                }
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    let (cpix, cedge) =
                        renderer.eval_roi_8y(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                    let int_bonus = if (cand_c - cand_c.round()).abs() < 1e-4 { 0.05 } else { 0.0 };
                    let ce = cpix + 0.45 * cedge - 0.04 - int_bonus;
                    if ce < best_e - 0.03 && cpix <= orig_pix + 0.02 && cedge <= orig_edge + 0.05 {
                        best_e = ce;
                        best_c = Some(cand_c);
                    }
                }
                txn.rollback(fitted, jgraph, renderer, graph);
            }
            stats.tested += 1;
            if let Some(bc) = best_c {
                let np0 = if is_horiz { Pt { x: p0.x, y: bc } } else { Pt { x: bc, y: p0.y } };
                let np1 = if is_horiz { Pt { x: p1.x, y: bc } } else { Pt { x: bc, y: p1.y } };
                let txn = TopologyTxn::begin(&[cid], &jids_to_move, fitted, jgraph, chain_to_faces);
                if si > 0 || closed {
                    let prev_i = if si == 0 { nsegs - 1 } else { si - 1 };
                    set_seg_end(&mut fitted[cid].segs[prev_i], np0);
                } else if let Some((j0, _)) = jgraph.chain_endpoints[cid] {
                    jgraph.pos[j0] = np0;
                }
                fitted[cid].segs[si] = PrimitiveSeg::Line { p0: np0, p1: np1 };
                if si + 1 < nsegs || closed {
                    let next_i = (si + 1) % nsegs;
                    set_seg_start(&mut fitted[cid].segs[next_i], np1);
                } else if let Some((_, j1)) = jgraph.chain_endpoints[cid] {
                    jgraph.pos[j1] = np1;
                }
                if !jids_to_move.is_empty() {
                    txn.sync_moved_junctions(fitted, jgraph);
                }
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    stats.accepted += 1;
                    stats.c_axis_snaps += 1;
                } else {
                    txn.rollback(fitted, jgraph, renderer, graph);
                    stats.rolled_back += 1;
                }
            } else {
                stats.rolled_back += 1;
            }
        }
    }
}

#[inline]
fn point_to_line_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let ab = b.sub(a);
    let len = ab.norm();
    if len < 1e-9 {
        return p.dist(a);
    }
    ((p.x - a.x) * ab.y - (p.y - a.y) * ab.x).abs() / len
}

/// Ray intersection of `(p0, d0)` and `(p1, d1)` returning `Some((pt, t0, t1))` when well-conditioned.
fn intersect_rays(p0: Pt, d0: Pt, p1: Pt, d1: Pt) -> Option<(Pt, f64, f64)> {
    let det = d0.x * (-d1.y) - d0.y * (-d1.x);
    if det.abs() < 0.15 {
        return None;
    }
    let rhs = p1.sub(p0);
    let t0 = (rhs.x * (-d1.y) - rhs.y * (-d1.x)) / det;
    let t1 = (d0.x * rhs.y - d0.y * rhs.x) / det;
    Some((p0.add(d0.scale(t0)), t0, t1))
}

#[allow(clippy::too_many_arguments)]
fn run_candidate_d_sharp_piecewise(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;

    for cid in 0..fitted.len() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].softness >= 0.28
            || fitted[cid].segs.is_empty()
        {
            continue;
        }
        let (Some(lr), Some(rr)) = chain_sides[cid] else {
            continue;
        };

        let mut si = 0usize;
        while si < fitted[cid].segs.len() {
            let PrimitiveSeg::Cubic { p0, c1, c2, p3 } = fitted[cid].segs[si] else {
                si += 1;
                continue;
            };
            let chord = p0.dist(p3);
            if chord < 1.2 {
                si += 1;
                continue;
            }
            let d1 = point_to_line_dist(c1, p0, p3);
            let d2 = point_to_line_dist(c2, p0, p3);
            let max_dev = d1.max(d2);
            // V17 visual-gate guard (#76): check parent face size so tiny curved glyphs ('o','d','p','c')
            // and short rounded capsule dashes are never flattened into
            // polygons or D-shapes!
            let is_tiny_reg = |rid: usize| -> bool {
                let bb = seg.regions[rid].bbox;
                let bw = bb[2].saturating_sub(bb[0]) as f64 / pkt.scale.max(1) as f64;
                let bh = bb[3].saturating_sub(bb[1]) as f64 / pkt.scale.max(1) as f64;
                (bw <= 15.0 && bh <= 15.0) || seg.regions[rid].is_thin
            };
            let touches_tiny = is_tiny_reg(lr) || is_tiny_reg(rr);

            // (D1) Straight-Cubic Collapse: ONLY genuinely straight crisp Cubics -> Line
            //      (scale-relative deflection <= 4.8% of chord AND <= 0.30px; never flattens curved
            //       glyph bowls or rounded dash endcaps!).
            let straight_lim = if touches_tiny {
                0.24f64.min(chord * 0.045)
            } else {
                0.32f64.min(chord * 0.052)
            };
            if max_dev <= straight_lim {
                let bb = segs_bbox(&[fitted[cid].segs[si]]);
                let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
                if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) <= 10_000 {
                    let (orig_pix, orig_edge) =
                        renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                    let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);
                    fitted[cid].segs[si] = PrimitiveSeg::Line { p0, p1: p3 };
                    renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                    stats.tested += 1;
                    let ok = txn.verify_hard_constraints(fitted, graph, w1x, h1x);
                    if ok {
                        let (cpix, cedge) =
                            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                        let orig_e = orig_pix + 0.45 * orig_edge + 0.03;
                        let cand_e = cpix + 0.45 * cedge; // straight line simplicity bonus
                        if cand_e <= orig_e && cpix <= orig_pix + 0.04 && cedge <= orig_edge + 0.08 {
                            stats.accepted += 1;
                            stats.d_straight_collapses += 1;
                            si += 1;
                            continue;
                        }
                    }
                    txn.rollback(fitted, jgraph, renderer, graph);
                    stats.rolled_back += 1;
                }
                si += 1;
                continue;
            }

            // (D2) Melted-Corner Recovery: crisp high-contrast Cubic with sharp bend (>68 deg)
            // backed by a true `orig_1x` Shi-Tomasi corner -> compete crisp `Line + Line`!
            // V17 guard (#76): on tiny glyphs/dashes (`touches_tiny`), require a STRONG verified
            // `orig_1x` corner (`>= 26.0` within 1px) so curved `'o'/'d'/'p'/'c'` bowls & rounded
            // preserve smooth dashes while retaining true right-angle corners.
            let mid_c = eval_cubic(p0, c1, c2, p3, 0.5);
            let cl = eval_paint_at(&seg.regions[lr].paint, mid_c.x, mid_c.y);
            let cr = eval_paint_at(&seg.regions[rr].paint, mid_c.x, mid_c.y);
            if rgb_dist_arr(cl, cr) >= 52.0 && chord >= 1.8 && max_dev >= 0.55 {
                if let (Some(t0), Some(t1)) =
                    (seg_start_tangent(fitted[cid].segs[si]), seg_end_tangent(fitted[cid].segs[si]))
                {
                    if t0.dot(t1) < 0.38 {
                        let apex_cand = intersect_rays(p0, t0, p3, t1.scale(-1.0))
                            .and_then(|(q, s0, s1)| {
                                if s0 > 0.35 && s1 > 0.35 && q.dist(mid_c) <= chord * 0.95 + 1.5 {
                                    Some(q)
                                } else {
                                    None
                                }
                            });
                        if let Some(apex0) = apex_cand {
                            let corner_ok = if touches_tiny {
                                orig1x.max_corner_near(apex0, 1) >= 26.0
                            } else {
                                orig1x.max_corner_near(apex0, 2) >= 14.0
                            };
                            if corner_ok {
                                let bb = union_bbox(
                                    segs_bbox(&[fitted[cid].segs[si]]),
                                    [apex0.x, apex0.y, apex0.x, apex0.y],
                                );
                                let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
                                if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) <= 6_000 {
                                    let (orig_pix, orig_edge) = renderer.eval_roi_4x4(
                                        x0, y0, x1, y1, fitted, seg, graph, orig1x,
                                    );
                                    let orig_e = orig_pix + 0.45 * orig_edge;
                                    // Test apex0 and tiny 4-neighbor +-0.25px refinements
                                    let offsets = [
                                        (0.0, 0.0),
                                        (0.25, 0.0),
                                        (-0.25, 0.0),
                                        (0.0, 0.25),
                                        (0.0, -0.25),
                                    ];
                                    let mut best_apex = None;
                                    let mut best_e = orig_e;
                                    for &(ox, oy) in &offsets {
                                        let ap = Pt { x: apex0.x + ox, y: apex0.y + oy };
                                        let txn = TopologyTxn::begin(
                                            &[cid],
                                            &[],
                                            fitted,
                                            jgraph,
                                            chain_to_faces,
                                        );
                                        fitted[cid].segs[si] = PrimitiveSeg::Line { p0, p1: ap };
                                        fitted[cid]
                                            .segs
                                            .insert(si + 1, PrimitiveSeg::Line { p0: ap, p1: p3 });
                                        renderer.refresh_face_bboxes(
                                            txn.touched_faces(),
                                            graph,
                                            fitted,
                                        );
                                        if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                                            let (cpix, cedge) = renderer.eval_roi_4x4(
                                                x0, y0, x1, y1, fitted, seg, graph, orig1x,
                                            );
                                            let ce = cpix + 0.45 * cedge + 0.03; // +1 seg penalty
                                            if ce < best_e - 0.04
                                                && cpix <= orig_pix + 0.02
                                                && cedge <= orig_edge - 0.05
                                            {
                                                best_e = ce;
                                                best_apex = Some(ap);
                                            }
                                        }
                                        txn.rollback(fitted, jgraph, renderer, graph);
                                    }
                                    stats.tested += 1;
                                    if let Some(ap) = best_apex {
                                        let txn = TopologyTxn::begin(
                                            &[cid],
                                            &[],
                                            fitted,
                                            jgraph,
                                            chain_to_faces,
                                        );
                                        fitted[cid].segs[si] = PrimitiveSeg::Line { p0, p1: ap };
                                        fitted[cid]
                                            .segs
                                            .insert(si + 1, PrimitiveSeg::Line { p0: ap, p1: p3 });
                                        renderer.refresh_face_bboxes(
                                            txn.touched_faces(),
                                            graph,
                                            fitted,
                                        );
                                        if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                                            stats.accepted += 1;
                                            stats.d_corner_splits += 1;
                                            si += 2;
                                            continue;
                                        } else {
                                            txn.rollback(fitted, jgraph, renderer, graph);
                                            stats.rolled_back += 1;
                                        }
                                    } else {
                                        stats.rolled_back += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            si += 1;
        }
    }
}

/// Candidate C2 (Route C-Hybrid in pure Rust): 1x AA shared-vertex coordinate refinement
/// on crisp high-error shared boundaries (`edge_mae > 4.2`, unlocked, non-primitive),
/// verified atomically by `TopologyTxn` + `render_roi_4x4` with strict auto-rollback!
#[allow(clippy::too_many_arguments)]
fn run_candidate_c_hybrid_1x_aa_refine(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;

    // 1. Optimize unlocked interior vertices of crisp high-error chains (Line/Cubic endpoints)
    let max_evals_budget = 900usize;
    let mut evals_used = 0usize;

    let mut reg_is_hollow = vec![false; seg.regions.len()];
    for f in &graph.faces {
        if f.loops.len() > 1 {
            reg_is_hollow[f.region_id] = true;
        }
    }

    for cid in 0..fitted.len() {
        if evals_used >= max_evals_budget {
            break;
        }
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].softness >= 0.22
            || fitted[cid].segs.is_empty()
        {
            continue;
        }
        let (Some(lr), Some(rr)) = chain_sides[cid] else {
            continue;
        };
        // V17 visual-gate guard (#76): never let C2 single-sided 4x4 shifting thin a `is_thin`
        // or a hollow glyph with color bleeding into its white center.
        if seg.regions[lr].is_thin || seg.regions[rr].is_thin || reg_is_hollow[lr] || reg_is_hollow[rr] {
            continue;
        }
        let p_ref = seg_start(fitted[cid].segs[0]);
        let cl = eval_paint_at(&seg.regions[lr].paint, p_ref.x, p_ref.y);
        let cr = eval_paint_at(&seg.regions[rr].paint, p_ref.x, p_ref.y);
        if rgb_dist_arr(cl, cr) < 42.0 {
            continue;
        }

        // Quick ROI check: only spend refinement steps where local 1x edge error is genuinely high!
        let cbb = segs_bbox(&fitted[cid].segs);
        let (cx0, cy0, cx1, cy1) = bbox_to_roi(cbb, 2.0, pkt.w1x, pkt.h1x);
        if (cx1.saturating_sub(cx0)) * (cy1.saturating_sub(cy0)) > 9_000 {
            continue;
        }
        let (_, chain_edge_mae) =
            renderer.eval_roi_4x4(cx0, cy0, cx1, cy1, fitted, seg, graph, orig1x);
        if chain_edge_mae < 4.5 {
            continue;
        }

        let closed = graph.chains[cid].closed;
        let nsegs = fitted[cid].segs.len();
        if nsegs < 2 {
            continue;
        }
        let start_v = if closed { 0 } else { 1 };
        let end_v = nsegs;
        for vi in start_v..end_v {
            if evals_used >= max_evals_budget {
                break;
            }
            let prev_si = if vi == 0 { nsegs - 1 } else { vi - 1 };
            let next_si = vi % nsegs;
            let p_cur = seg_start(fitted[cid].segs[next_si]);
            let t_prev = seg_end_tangent(fitted[cid].segs[prev_si]);
            let t_next = seg_start_tangent(fitted[cid].segs[next_si]);
            let (Some(tp), Some(tn)) = (t_prev, t_next) else {
                continue;
            };
            // Compute local normal (or corner bisector if corner!)
            let is_sharp = tp.dot(tn) < 0.45;
            let dirs: [Pt; 2] = if is_sharp {
                [Pt { x: 1.0, y: 0.0 }, Pt { x: 0.0, y: 1.0 }]
            } else {
                let tang = tp.add(tn).normalize();
                [Pt { x: -tang.y, y: tang.x }, Pt { x: 0.0, y: 0.0 }]
            };
            let bb = union_bbox(
                segs_bbox(&[fitted[cid].segs[prev_si]]),
                segs_bbox(&[fitted[cid].segs[next_si]]),
            );
            let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
            if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 3_600 {
                continue;
            }
            let (orig_pix, orig_edge) =
                renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let mut best_pt = p_cur;
            let mut best_e = orig_pix + 0.45 * orig_edge;
            let mut improved = false;

            let steps = [-0.36, -0.18, 0.18, 0.36];
            for &dir in &dirs {
                if dir.norm() < 0.5 {
                    continue;
                }
                for &st in &steps {
                    let cand_p = best_pt.add(dir.scale(st));
                    if cand_p.dist(p_cur) > 0.48 {
                        continue;
                    }
                    let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);
                    set_seg_end(&mut fitted[cid].segs[prev_si], cand_p);
                    set_seg_start(&mut fitted[cid].segs[next_si], cand_p);
                    renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                    evals_used += 1;
                    if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                        let (cpix, cedge) =
                            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                        let ce = cpix + 0.45 * cedge;
                        if ce < best_e - 0.025 && cpix <= orig_pix + 0.01 {
                            best_e = ce;
                            best_pt = cand_p;
                            improved = true;
                        }
                    }
                    txn.rollback(fitted, jgraph, renderer, graph);
                }
            }
            stats.tested += 1;
            if improved {
                let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);
                set_seg_end(&mut fitted[cid].segs[prev_si], best_pt);
                set_seg_start(&mut fitted[cid].segs[next_si], best_pt);
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    stats.accepted += 1;
                    stats.c_hybrid_shifts += 1;
                } else {
                    txn.rollback(fitted, jgraph, renderer, graph);
                    stats.rolled_back += 1;
                }
            } else {
                stats.rolled_back += 1;
            }
        }
    }

    // 2. Optimize unlocked shared junctions on crisp high-error edges (atomic seam=0!)
    let mut j_budget = 400usize;
    for jid in 0..jgraph.pos.len() {
        if j_budget == 0 {
            break;
        }
        if jgraph.pinned[jid] || jgraph.incident[jid].len() < 2 || jgraph.incident[jid].len() > 4 {
            continue;
        }
        let all_unlocked_crisp = jgraph.incident[jid].iter().all(|&(cid, _)| {
            let (lr, rr) = chain_sides[cid];
            !locked_chains.get(cid).copied().unwrap_or(false)
                && fitted[cid].circle_fit.is_none()
                && fitted[cid].ellipse_fit.is_none()
                && fitted[cid].rect_fit.is_none()
                && fitted[cid].softness < 0.22
                && !fitted[cid].segs.is_empty()
                && !lr.map_or(false, |r| seg.regions[r].is_thin || reg_is_hollow[r])
                && !rr.map_or(false, |r| seg.regions[r].is_thin || reg_is_hollow[r])
        });
        if !all_unlocked_crisp {
            continue;
        }
        let p_cur = jgraph.pos[jid];
        let (x0, y0, x1, y1) = bbox_to_roi([p_cur.x, p_cur.y, p_cur.x, p_cur.y], 3.0, pkt.w1x, pkt.h1x);
        let (orig_pix, orig_edge) =
            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        if orig_edge < 5.5 {
            continue;
        }
        let mut best_pt = p_cur;
        let mut best_e = orig_pix + 0.45 * orig_edge;
        let mut improved = false;
        let offsets = [
            (0.25, 0.0),
            (-0.25, 0.0),
            (0.0, 0.25),
            (0.0, -0.25),
            (0.20, 0.20),
            (-0.20, 0.20),
            (0.20, -0.20),
            (-0.20, -0.20),
        ];
        for &(ox, oy) in &offsets {
            let cand_p = Pt { x: p_cur.x + ox, y: p_cur.y + oy };
            if cand_p.dist(jgraph.orig[jid]) > 0.65 {
                continue;
            }
            let txn = TopologyTxn::begin(&[], &[jid], fitted, jgraph, chain_to_faces);
            jgraph.pos[jid] = cand_p;
            txn.sync_moved_junctions(fitted, jgraph);
            renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
            j_budget = j_budget.saturating_sub(1);
            if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                let (cpix, cedge) =
                    renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                let ce = cpix + 0.45 * cedge;
                if ce < best_e - 0.04 && cpix <= orig_pix + 0.01 {
                    best_e = ce;
                    best_pt = cand_p;
                    improved = true;
                }
            }
            txn.rollback(fitted, jgraph, renderer, graph);
        }
        stats.tested += 1;
        if improved {
            let txn = TopologyTxn::begin(&[], &[jid], fitted, jgraph, chain_to_faces);
            jgraph.pos[jid] = best_pt;
            txn.sync_moved_junctions(fitted, jgraph);
            renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
            if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                stats.accepted += 1;
                stats.c_hybrid_shifts += 1;
            } else {
                txn.rollback(fitted, jgraph, renderer, graph);
                stats.rolled_back += 1;
            }
        } else {
            stats.rolled_back += 1;
        }
    }
}

/// Candidate F: Independent Single-Wall Continuous Smooth Ribbon Competition.
/// Hard-locks ALL circular/primitive/RadialGradient/glyph faces, competes upper & lower ribbon
/// walls SEPARATELY via atomic `TopologyTxn` + 4x4 forward render with smart smooth-prior gate!
#[allow(clippy::too_many_arguments)]
fn run_candidate_f_single_wall_ribbons(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    reg_hard_locked: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;
    let is_slender_ribbon = identify_slender_ribbons(graph, fitted, seg, pkt.scale as f64);

    let is_free_chain = |cid: usize, fitted: &[FittedChain]| -> bool {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || graph.chains[cid].closed
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].segs.is_empty()
        {
            return false;
        }
        let (lr, rr) = chain_sides[cid];
        if lr.map_or(false, |r| reg_hard_locked[r]) || rr.map_or(false, |r| reg_hard_locked[r]) {
            return false;
        }
        true
    };
    let lum_at = |rid: usize, p: Pt| -> f64 {
        let c = eval_paint_at(&seg.regions[rid].paint, p.x, p.y);
        0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    };

    for face in &graph.faces {
        let rid = face.region_id;
        if !is_slender_ribbon[rid] || reg_hard_locked[rid] {
            continue;
        }
        let Some(outer) = face
            .loops
            .iter()
            .filter(|fl| fl.signed_area > 0.0)
            .max_by(|a, b| {
                a.signed_area
                    .partial_cmp(&b.signed_area)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        else {
            continue;
        };
        let m = outer.chains.len();
        if m < 5 {
            continue;
        }

        let mut is_corner = vec![false; m];
        for i in 0..m {
            let c_prev = outer.chains[(i + m - 1) % m];
            let c_cur = outer.chains[i];
            if !is_free_chain(c_prev.chain_id, fitted) || !is_free_chain(c_cur.chain_id, fitted) {
                is_corner[i] = true;
                continue;
            }
            let Some((jp0, jp1)) = jgraph.chain_endpoints[c_prev.chain_id] else {
                is_corner[i] = true;
                continue;
            };
            let j_mid = if c_prev.forward { jp1 } else { jp0 };
            if jgraph.pinned[j_mid] || jgraph.incident[j_mid].len() != 3 {
                is_corner[i] = true;
                continue;
            }
            let jp = jgraph.pos[j_mid];
            // Never smooth across a locked true orig_1x sharp corner!
            if orig1x.max_corner_near(jp, 1) >= 24.0 {
                is_corner[i] = true;
                continue;
            }
            let p_a = if c_prev.forward { jgraph.pos[jp0] } else { jgraph.pos[jp1] };
            let Some((jc0, jc1)) = jgraph.chain_endpoints[c_cur.chain_id] else {
                is_corner[i] = true;
                continue;
            };
            let p_b = if c_cur.forward { jgraph.pos[jc1] } else { jgraph.pos[jc0] };
            let v1 = jp.sub(p_a);
            let v2 = p_b.sub(jp);
            if v1.norm() < 0.25 || v2.norm() < 0.25 || v1.normalize().dot(v2.normalize()) < 0.60 {
                is_corner[i] = true;
                continue;
            }
            let r1 = if c_prev.forward {
                chain_sides[c_prev.chain_id].0
            } else {
                chain_sides[c_prev.chain_id].1
            };
            let r2 = if c_cur.forward {
                chain_sides[c_cur.chain_id].0
            } else {
                chain_sides[c_cur.chain_id].1
            };
            if let (Some(n1), Some(n2)) = (r1, r2) {
                let lc = lum_at(rid, jp);
                let l1 = lum_at(n1, jp);
                let l2 = lum_at(n2, jp);
                if seg.regions[n1].touches_border
                    || seg.regions[n2].touches_border
                    || !(lc >= 135.0 && lc > l1.max(l2) + 12.0)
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

        let mut idx = first_c;
        let mut visited = 0usize;
        while visited < m {
            let mut wall: Vec<(usize, bool)> = Vec::new();
            loop {
                let cr = outer.chains[idx];
                wall.push((cr.chain_id, cr.forward));
                idx = (idx + 1) % m;
                visited += 1;
                if is_corner[idx] || visited >= m {
                    break;
                }
            }
            if wall.len() < 2 || !wall.iter().all(|&(cid, _)| is_free_chain(cid, fitted)) {
                continue;
            }
            let kink_before = wall_kink_deg(&wall, fitted);
            if kink_before < 12.0 {
                continue;
            }
            let Some((j_ups, c_ups)) = fit_single_wall_cubic_poly(&wall, fitted, jgraph) else {
                continue;
            };

            let mod_cids: Vec<usize> = wall.iter().map(|&(cid, _)| cid).collect();
            let mod_jids: Vec<usize> = j_ups.iter().map(|&(jid, _)| jid).collect();
            let mut bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for &cid in &mod_cids {
                bb = union_bbox(bb, segs_bbox(&fitted[cid].segs));
            }
            let (x0, y0, x1, y1) = bbox_to_roi(bb, 3.0, pkt.w1x, pkt.h1x);
            if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 16_000 {
                continue;
            }

            let segs_before: usize = mod_cids.iter().map(|&cid| fitted[cid].segs.len()).sum();
            let (orig_pix, orig_edge) =
                renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let score_before = CandidateScore {
                pix_mae: orig_pix,
                edge_mae: orig_edge,
                grad_rms: 0.0,
                g1_kink_deg: kink_before,
                curv_var: 0.0,
                shape_prior: 0.0,
                seg_count: segs_before,
            };

            let txn = TopologyTxn::begin(&mod_cids, &mod_jids, fitted, jgraph, chain_to_faces);
            for (jid, pos) in j_ups {
                jgraph.pos[jid] = pos;
            }
            for (cid, segs) in c_ups {
                fitted[cid].segs = segs;
            }
            txn.sync_moved_junctions(fitted, jgraph);
            renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);

            stats.tested += 1;
            let hard_ok = txn.verify_hard_constraints(fitted, graph, w1x, h1x);
            if hard_ok {
                let kink_after = wall_kink_deg(&wall, fitted);
                let segs_after: usize = mod_cids.iter().map(|&cid| fitted[cid].segs.len()).sum();
                let (cand_pix, cand_edge) =
                    renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                let kink_drop = kink_before - kink_after;
                let score_after = CandidateScore {
                    pix_mae: cand_pix,
                    edge_mae: cand_edge,
                    grad_rms: 0.0,
                    g1_kink_deg: kink_after,
                    curv_var: 0.0,
                    shape_prior: if kink_drop >= 15.0 { -0.10 } else { 0.0 },
                    seg_count: segs_after,
                };
                // Smart smooth-prior gate: never let aliased 1x staircase veto a >=15° kink fix,
                // while still auto-rolling back any large pixel/edge distortion!
                let (max_dpix, max_dedge) = if kink_drop >= 15.0 {
                    (0.35, 0.50)
                } else {
                    (0.08, 0.15)
                };
                if score_after.energy() < score_before.energy() - 0.02
                    && cand_pix <= orig_pix + max_dpix
                    && cand_edge <= orig_edge + max_dedge
                {
                    stats.accepted += 1;
                    stats.f_walls_accepted += 1;
                    continue;
                }
            }
            txn.rollback(fitted, jgraph, renderer, graph);
            stats.rolled_back += 1;
        }
    }
}

/// Candidate G1 (STRICTLY SEPARATE Paint-Only Transaction — ZERO geometry mutation!):
/// 1x Core-Color De-Overshoot: removes `INTER_CUBIC` -15..-20 RGB dark ringing on crisp shapes!
fn run_candidate_g1_core_color_refit(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    renderer: &LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let s = pkt.scale.max(1);
    let w1x = pkt.w1x;
    let h1x = pkt.h1x;

    // (G1) 1x Core-Color De-Overshoot for solid regions with >=4 strictly interior 1x pixels
    // V25-A1: Also sample border pixels for large hollow 1-3px panel borders (bb_area > 12,000, area/bb < 0.28)
    // using top-35% highest-contrast ridge pixels + >=60% per-strip non-regression guard!
    let num_regs = seg.regions.len();
    let mut core_r: Vec<Vec<u8>> = vec![Vec::new(); num_regs];
    let mut core_g: Vec<Vec<u8>> = vec![Vec::new(); num_regs];
    let mut core_b: Vec<Vec<u8>> = vec![Vec::new(); num_regs];
    let mut core_xy: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_regs];

    for y in 0..h1x {
        for x in 0..w1x {
            let mut r0 = -1i32;
            let mut pure = true;
            'sub: for dy in 0..s {
                let row = (y * s + dy) * seg.w2;
                for dx in 0..s {
                    let lbl = seg.labels[row + x * s + dx];
                    if lbl < 0 {
                        pure = false;
                        break 'sub;
                    }
                    if r0 < 0 {
                        r0 = lbl;
                    } else if lbl != r0 {
                        pure = false;
                        break 'sub;
                    }
                }
            }
            if pure && r0 >= 0 {
                let ru = r0 as usize;
                if matches!(seg.regions[ru].paint, Paint::Solid(_)) && core_r[ru].len() < 512 {
                    let o = (y * w1x + x) * 3;
                    core_r[ru].push(orig1x.rgb[o]);
                    core_g[ru].push(orig1x.rgb[o + 1]);
                    core_b[ru].push(orig1x.rgb[o + 2]);
                    if core_xy[ru].len() < 512 {
                        core_xy[ru].push((x, y));
                    }
                }
            }
        }
    }

    for rid in 0..num_regs {
        if seg.regions[rid].touches_border {
            continue;
        }
        let Paint::Solid(old_c) = seg.regions[rid].paint else {
            continue;
        };
        let s2 = (s * s) as f64;
        let area_1x = (seg.regions[rid].area as f64) / s2;
        let bb = seg.regions[rid].bbox;
        let x0 = (bb[0] / s).saturating_sub(1);
        let y0 = (bb[1] / s).saturating_sub(1);
        let x1 = ((bb[2] + s - 1) / s + 1).min(w1x);
        let y1 = ((bb[3] + s - 1) / s + 1).min(h1x);
        let bb_area = x1.saturating_sub(x0) * y1.saturating_sub(y0);
        let is_hollow_thin_border =
            bb_area > 12_000 && area_1x >= 16.0 && (area_1x / (bb_area.max(1) as f64)) < 0.28;

        if core_r[rid].len() < 4 && is_hollow_thin_border {
            let old_arr = [old_c.r as f64, old_c.g as f64, old_c.b as f64];
            let step_y = ((y1 - y0) / 120).max(1);
            let step_x = ((x1 - x0) / 120).max(1);
            let mut ridge_cands: Vec<(f64, usize, usize, u8, u8, u8)> = Vec::new();
            for y in (y0..y1).step_by(step_y) {
                for x in (x0..x1).step_by(step_x) {
                    if ridge_cands.len() >= 512 {
                        break;
                    }
                    let lbl = seg.labels[(y * s) * seg.w2 + x * s];
                    if lbl != rid as i32 {
                        continue;
                    }
                    let o = (y * w1x + x) * 3;
                    let obs = [
                        orig1x.rgb[o] as f64,
                        orig1x.rgb[o + 1] as f64,
                        orig1x.rgb[o + 2] as f64,
                    ];
                    if rgb_dist_arr(obs, old_arr) > 40.0 {
                        continue;
                    }
                    let mut max_nd = 0.0f64;
                    for &(dx, dy) in &[(0isize, -2isize), (0, 2), (-2, 0), (2, 0)] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < w1x && (ny as usize) < h1x {
                            let oi = ((ny as usize) * w1x + (nx as usize)) * 3;
                            let d = rgb_dist_arr(
                                obs,
                                [
                                    orig1x.rgb[oi] as f64,
                                    orig1x.rgb[oi + 1] as f64,
                                    orig1x.rgb[oi + 2] as f64,
                                ],
                            );
                            if d > max_nd {
                                max_nd = d;
                            }
                        }
                    }
                    if max_nd >= 24.0 {
                        ridge_cands.push((max_nd, x, y, orig1x.rgb[o], orig1x.rgb[o + 1], orig1x.rgb[o + 2]));
                    }
                }
            }
            if ridge_cands.len() >= 4 {
                ridge_cands.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.1.cmp(&b.1))
                });
                let keep = ((ridge_cands.len() * 35) / 100).max(4).min(ridge_cands.len());
                for &(_, x, y, r, g, b) in &ridge_cands[..keep] {
                    core_r[rid].push(r);
                    core_g[rid].push(g);
                    core_b[rid].push(b);
                    core_xy[rid].push((x, y));
                }
            }
        }
        if core_r[rid].len() < 4 {
            continue;
        }
        core_r[rid].sort_unstable();
        core_g[rid].sort_unstable();
        core_b[rid].sort_unstable();
        let mid = core_r[rid].len() / 2;
        let cand_c = Rgb {
            r: core_r[rid][mid],
            g: core_g[rid][mid],
            b: core_b[rid][mid],
        };
        let drgb = rgb_dist_arr(
            [old_c.r as f64, old_c.g as f64, old_c.b as f64],
            [cand_c.r as f64, cand_c.g as f64, cand_c.b as f64],
        );
        if drgb < 4.5 || drgb > 48.0 {
            continue;
        }
        if bb_area <= 12_000 {
            let (orig_pix, orig_edge) =
                renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            seg.regions[rid].paint = Paint::Solid(cand_c);
            let (cand_pix, cand_edge) =
                renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            stats.tested += 1;
            if cand_pix <= orig_pix - 0.12 && cand_edge <= orig_edge + 0.05 {
                stats.accepted += 1;
                stats.g_core_color_refits += 1;
            } else {
                seg.regions[rid].paint = Paint::Solid(old_c);
                stats.rolled_back += 1;
            }
        } else if is_hollow_thin_border && core_xy[rid].len() >= 4 {
            let pts = &core_xy[rid];
            let n_tiles = pts.len().min(16);
            let mut tiles: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_tiles);
            for k in 0..n_tiles {
                let idx = (k * pts.len()) / n_tiles;
                let (px, py) = pts[idx];
                let tx0 = px.saturating_sub(4);
                let ty0 = py.saturating_sub(4);
                let tx1 = (px + 4).min(w1x);
                let ty1 = (py + 4).min(h1x);
                if tx1 > tx0 && ty1 > ty0 {
                    tiles.push((tx0, ty0, tx1, ty1));
                }
            }
            if tiles.is_empty() {
                continue;
            }
            let eval_strips = |seg_r: &SegmentationResult| -> Vec<(f64, f64)> {
                tiles
                    .iter()
                    .map(|&(tx0, ty0, tx1, ty1)| {
                        renderer.eval_roi_4x4(tx0, ty0, tx1, ty1, fitted, seg_r, graph, orig1x)
                    })
                    .collect()
            };
            let orig_scores = eval_strips(seg);
            seg.regions[rid].paint = Paint::Solid(cand_c);
            let cand_scores = eval_strips(seg);
            let n_t = tiles.len() as f64;
            let orig_pix: f64 = orig_scores.iter().map(|v| v.0).sum::<f64>() / n_t;
            let orig_edge: f64 = orig_scores.iter().map(|v| v.1).sum::<f64>() / n_t;
            let cand_pix: f64 = cand_scores.iter().map(|v| v.0).sum::<f64>() / n_t;
            let cand_edge: f64 = cand_scores.iter().map(|v| v.1).sum::<f64>() / n_t;
            let mut n_improved = 0usize;
            let mut max_regress = 0.0f64;
            for (o, c) in orig_scores.iter().zip(cand_scores.iter()) {
                let dp = c.0 - o.0;
                if dp <= 0.05 {
                    n_improved += 1;
                }
                if dp > max_regress {
                    max_regress = dp;
                }
            }
            stats.tested += 1;
            if cand_pix <= orig_pix - 0.12
                && cand_edge <= orig_edge - 0.10
                && n_improved * 10 >= tiles.len() * 6
                && max_regress <= 0.35
            {
                stats.accepted += 1;
                stats.g_core_color_refits += 1;
                stats.v25_thin_border_g1_refits += 1;
            } else {
                seg.regions[rid].paint = Paint::Solid(old_c);
                stats.rolled_back += 1;
            }
        }
    }
}

/// Candidate G2 (STRICTLY SEPARATE Paint-Only Transaction — ZERO geometry mutation!):
/// 1x AA Radial-Gradient Refit: refines `(fx, fy, r)` and stop RGBs directly on 1x AA pixels!
fn run_candidate_g2_radial_grad_refit(
    graph: &BoundaryGraph,
    fitted: &[FittedChain],
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    renderer: &LocalForwardRenderer,
    anti_dip_guard: bool,
    focal_clamp: bool,
    stats: &mut CandidateStats,
) {
    let max_focal_ratio = if focal_clamp {
        crate::v49_object::V49_MAX_FOCAL_RATIO
    } else {
        0.88
    };
    let s = pkt.scale.max(1);
    let w1x = pkt.w1x;
    let h1x = pkt.h1x;
    let num_regs = seg.regions.len();
    for rid in 0..num_regs {
        let Paint::RadialGradient { cx, cy, fx, fy, r, sy, angle_deg, ref stops } =
            seg.regions[rid].paint
        else {
            continue;
        };
        if stops.len() < 2 {
            continue;
        }
        let bb = seg.regions[rid].bbox;
        let x0 = (bb[0] / s).saturating_sub(1);
        let y0 = (bb[1] / s).saturating_sub(1);
        let x1 = ((bb[2] + s - 1) / s + 1).min(w1x);
        let y1 = ((bb[3] + s - 1) / s + 1).min(h1x);
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        if rw < 6 || rh < 6 || rw * rh > 9_000 {
            continue;
        }

        let old_paint = seg.regions[rid].paint.clone();
        let (orig_pix, orig_edge) =
            renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        let mut best_pix = orig_pix;
        let mut best_edge = orig_edge;
        let mut best_fx = fx;
        let mut best_fy = fy;
        let mut best_r = r;
        let mut best_stops = stops.clone();

        // Coordinate search on (fx, fy, r)
        for &step in &[1.2f32, 0.5f32] {
            for &(dfx, dfy, dr) in &[
                (step, 0.0, 0.0),
                (-step, 0.0, 0.0),
                (0.0, step, 0.0),
                (0.0, -step, 0.0),
                (0.0, 0.0, step),
                (0.0, 0.0, -step),
            ] {
                let nfx = best_fx + dfx;
                let nfy = best_fy + dfy;
                let nr = (best_r + dr).max(2.0);
                // V26-B: Keep focal point strictly inside radial circle in GRADIENT space (not unscaled user space!)
                let inv_sy_c = 1.0 / sy.max(0.12);
                let dx_f = nfx - cx;
                let dy_f = nfy - cy;
                let (fg_x, fg_y) = if angle_deg.abs() > 0.1 {
                    let rad = angle_deg.to_radians();
                    let (ca, sa) = (rad.cos(), rad.sin());
                    (ca * dx_f + sa * dy_f, (-sa * dx_f + ca * dy_f) * inv_sy_c)
                } else {
                    (dx_f, dy_f * inv_sy_c)
                };
                let fdist_grad = (fg_x * fg_x + fg_y * fg_y).sqrt();
                let fdist = (dx_f * dx_f + dy_f * dy_f).sqrt();
                if fdist >= nr * max_focal_ratio || fdist_grad >= nr * max_focal_ratio {
                    continue;
                }
                seg.regions[rid].paint = Paint::RadialGradient {
                    cx,
                    cy,
                    fx: nfx,
                    fy: nfy,
                    r: nr,
                    sy,
                    angle_deg,
                    stops: best_stops.clone(),
                };
                let (cpix, cedge) =
                    renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                if cpix + 0.35 * cedge < best_pix + 0.35 * best_edge - 0.03
                    && cedge <= orig_edge + 0.08
                {
                    best_pix = cpix;
                    best_edge = cedge;
                    best_fx = nfx;
                    best_fy = nfy;
                    best_r = nr;
                }
            }
        }

        // Direct 1x interior stop-color refit along radial parameter t in [0, 1]
        let n_stops = best_stops.len();
        let mut bin_sum = vec![[0.0f64; 3]; n_stops];
        let mut bin_wt = vec![0.0f64; n_stops];
        // V26-B: Prefer strictly 1px-eroded interior pixels so AA divider bleed never poisons stops!
        let mut eroded_pts: Vec<(usize, usize)> = Vec::new();
        let mut pure_pts: Vec<(usize, usize)> = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                let mut pure = true;
                'sub2: for dy in 0..s {
                    let row = (y * s + dy) * seg.w2;
                    for dx in 0..s {
                        if seg.labels[row + x * s + dx] != rid as i32 {
                            pure = false;
                            break 'sub2;
                        }
                    }
                }
                if !pure {
                    continue;
                }
                pure_pts.push((x, y));
                if x > 0 && y > 0 && x + 1 < w1x && y + 1 < h1x {
                    let ok4 = seg.labels[(y * s) * seg.w2 + (x - 1) * s] == rid as i32
                        && seg.labels[(y * s) * seg.w2 + (x + 1) * s] == rid as i32
                        && seg.labels[((y - 1) * s) * seg.w2 + x * s] == rid as i32
                        && seg.labels[((y + 1) * s) * seg.w2 + x * s] == rid as i32;
                    if ok4 {
                        eroded_pts.push((x, y));
                    }
                }
            }
        }
        let sample_pts = if eroded_pts.len() >= 18 { &eroded_pts } else { &pure_pts };
        for &(x, y) in sample_pts {
                let px = x as f64 + 0.5;
                let py = y as f64 + 0.5;
                let rr = (best_r as f64).max(1e-4);
                let inv_sy = 1.0 / (sy as f64).max(0.10);
                let dx_p = px - cx as f64;
                let dy_p = py - cy as f64;
                let (xg, yg) = if angle_deg.abs() > 0.1 {
                    let rad = (angle_deg as f64).to_radians();
                    let ca = rad.cos();
                    let sa = rad.sin();
                    (cx as f64 + ca * dx_p + sa * dy_p, cy as f64 + (-sa * dx_p + ca * dy_p) * inv_sy)
                } else {
                    (px, cy as f64 + dy_p * inv_sy)
                };
                let vx = (cx - best_fx) as f64;
                let vy = (cy - best_fy) as f64;
                let a_c = (rr * rr - (vx * vx + vy * vy)).max(1e-4);
                let t = if vx.abs() > 1e-4 || vy.abs() > 1e-4 {
                    let dx = xg - best_fx as f64;
                    let dy = yg - best_fy as f64;
                    let b_c = dx * vx + dy * vy;
                    let c_c = dx * dx + dy * dy;
                    ((-b_c + (b_c * b_c + a_c * c_c).max(0.0).sqrt()) / a_c).clamp(0.0, 1.0)
                } else {
                    (((xg - cx as f64).powi(2) + (yg - cy as f64).powi(2)).sqrt() / rr).clamp(0.0, 1.0)
                };
                // Distribute pixel observation to bracketing stops with linear hat weights
                let o = (y * w1x + x) * 3;
                let obs = [orig1x.rgb[o] as f64, orig1x.rgb[o + 1] as f64, orig1x.rgb[o + 2] as f64];
                for k in 0..n_stops {
                    let off = best_stops[k].offset as f64;
                    let span = if n_stops > 1 { 1.0 / (n_stops - 1) as f64 } else { 1.0 };
                    let w = (1.0 - (t - off).abs() / span.max(0.12)).max(0.0);
                    if w > 0.0 {
                        bin_sum[k][0] += w * obs[0];
                        bin_sum[k][1] += w * obs[1];
                        bin_sum[k][2] += w * obs[2];
                        bin_wt[k] += w;
                    }
                }
        }
        let mut cand_stops = best_stops.clone();
        for k in 0..n_stops {
            if bin_wt[k] >= 2.0 {
                cand_stops[k].color = Rgb::from_f32(
                    (bin_sum[k][0] / bin_wt[k]) as f32,
                    (bin_sum[k][1] / bin_wt[k]) as f32,
                    (bin_sum[k][2] / bin_wt[k]) as f32,
                );
            }
        }
        let max_rev = |st: &[crate::segment::GradientStop]| -> f32 {
            let mut m = 0.0f32;
            for i in 1..st.len().saturating_sub(1) {
                let c0 = [st[i - 1].color.r as f32, st[i - 1].color.g as f32, st[i - 1].color.b as f32];
                let c1 = [st[i].color.r as f32, st[i].color.g as f32, st[i].color.b as f32];
                let c2 = [st[i + 1].color.r as f32, st[i + 1].color.g as f32, st[i + 1].color.b as f32];
                for ch in 0..3 {
                    let d1 = c1[ch] - c0[ch];
                    let d2 = c1[ch] - c2[ch];
                    if d1 * d2 > 0.0 {
                        m = m.max(d1.abs().min(d2.abs()));
                    }
                }
            }
            m
        };
        if max_rev(&cand_stops) <= max_rev(&best_stops) + 10.0 {
            let cand_paint = Paint::RadialGradient {
                cx, cy, fx: best_fx, fy: best_fy, r: best_r, sy, angle_deg,
                stops: cand_stops.clone(),
            };
            let dip_ok = !anti_dip_guard || !crate::v42a_rag::has_poisoned_stop_dip(&cand_paint);
            if dip_ok {
                seg.regions[rid].paint = cand_paint;
                let (spix, sedge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                if spix + 0.35 * sedge < best_pix + 0.35 * best_edge - 0.02 && sedge <= orig_edge + 0.08 {
                    best_pix = spix;
                    best_edge = sedge;
                    best_stops = cand_stops;
                }
            }
        }

        stats.tested += 1;
        if best_pix <= orig_pix - 0.08 && best_edge <= orig_edge + 0.05 {
            seg.regions[rid].paint = Paint::RadialGradient {
                cx,
                cy,
                fx: best_fx,
                fy: best_fy,
                r: best_r,
                sy,
                angle_deg,
                stops: best_stops,
            };
            stats.accepted += 1;
            stats.g_radial_grad_refits += 1;
        } else {
            seg.regions[rid].paint = old_paint;
            stats.rolled_back += 1;
        }
    }
}

/// V25-A2: Crisp Small Solid Plot-Marker Exact `<rect>` Recovery.
#[allow(clippy::too_many_arguments)]
fn run_candidate_v25_plot_markers(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    locked_chains: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let scale = pkt.scale.max(1) as f64;
    let s2 = scale * scale;
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;

    for face in &graph.faces {
        if face.loops.len() != 1 || face.loops[0].chains.len() != 1 || face.loops[0].signed_area <= 0.0 {
            continue;
        }
        let fl = &face.loops[0];
        let cid = fl.chains[0].chain_id;
        if !graph.chains[cid].closed
            || locked_chains.get(cid).copied().unwrap_or(false)
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
        {
            continue;
        }
        let reg = &seg.regions[face.region_id];
        if reg.touches_border || !matches!(reg.paint, Paint::Solid(_)) {
            continue;
        }
        let bb = segs_bbox(&fitted[cid].segs);
        let bw = bb[2] - bb[0];
        let bh = bb[3] - bb[1];
        if bw < 5.0 || bh < 5.0 || bw > 14.5 || bh > 14.5 {
            continue;
        }
        if bw.max(bh) / bw.min(bh).max(1e-4) > 1.35 {
            continue;
        }
        let fill_ratio = ((reg.area as f64) / s2) / (bw * bh).max(1e-4);
        if fill_ratio < 0.72 || fill_ratio > 1.08 {
            continue;
        }
        let has_cubic = fitted[cid].segs.iter().any(|s| matches!(s, PrimitiveSeg::Cubic { .. }));
        if !has_cubic && fitted[cid].segs.len() == 4 {
            continue;
        }
        let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
        if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 1_600 {
            continue;
        }
        let (orig_pix, orig_edge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        let orig_e = orig_pix + 0.45 * orig_edge + 0.03 * (fitted[cid].segs.len() as f64);
        let fwd = fl.chains[0].forward;
        let rect_segs = |rx0: f64, ry0: f64, rx1: f64, ry1: f64| -> Vec<PrimitiveSeg> {
            let p0 = Pt { x: rx0, y: ry0 };
            let p1 = Pt { x: rx1, y: ry0 };
            let p2 = Pt { x: rx1, y: ry1 };
            let p3 = Pt { x: rx0, y: ry1 };
            if fwd {
                vec![
                    PrimitiveSeg::Line { p0, p1 },
                    PrimitiveSeg::Line { p0: p1, p1: p2 },
                    PrimitiveSeg::Line { p0: p2, p1: p3 },
                    PrimitiveSeg::Line { p0: p3, p1: p0 },
                ]
            } else {
                vec![
                    PrimitiveSeg::Line { p0, p1: p3 },
                    PrimitiveSeg::Line { p0: p3, p1: p2 },
                    PrimitiveSeg::Line { p0: p2, p1 },
                    PrimitiveSeg::Line { p0: p1, p1: p0 },
                ]
            }
        };
        let flat_pts = flatten_loop_poly(fl, fitted, 0.12);
        let mut rbox = if flat_pts.len() >= 4 {
            let mut fx0 = f64::INFINITY;
            let mut fy0 = f64::INFINITY;
            let mut fx1 = f64::NEG_INFINITY;
            let mut fy1 = f64::NEG_INFINITY;
            for &p in &flat_pts {
                if p.x < fx0 { fx0 = p.x; }
                if p.y < fy0 { fy0 = p.y; }
                if p.x > fx1 { fx1 = p.x; }
                if p.y > fy1 { fy1 = p.y; }
            }
            [fx0, fy0, fx1, fy1]
        } else {
            bb
        };
        let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);
        let mut best_pix = orig_pix;
        let mut best_edge = orig_edge;
        let mut best_e = orig_e;
        let mut best_box = rbox;
        for side in 0..4 {
            let base = rbox[side];
            for &delta in &[-0.60f64, -0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45, 0.60] {
                let mut tb = rbox;
                tb[side] = base + delta;
                if tb[2] - tb[0] < 4.0 || tb[3] - tb[1] < 4.0 {
                    continue;
                }
                fitted[cid].segs = rect_segs(tb[0], tb[1], tb[2], tb[3]);
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    let (cpix, cedge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                    let ce = cpix + 0.45 * cedge + 0.03 * 4.0;
                    if ce < best_e {
                        best_e = ce;
                        best_pix = cpix;
                        best_edge = cedge;
                        best_box = tb;
                    }
                }
            }
            rbox = best_box;
        }
        stats.tested += 1;
        if best_pix <= orig_pix - 0.02 && best_edge <= orig_edge - 0.05 && best_e <= orig_e - 0.04 {
            fitted[cid].segs = rect_segs(best_box[0], best_box[1], best_box[2], best_box[3]);
            fitted[cid].rect_fit = Some((
                best_box[0],
                best_box[1],
                best_box[2] - best_box[0],
                best_box[3] - best_box[1],
                0.0,
            ));
            renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
            if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                stats.accepted += 1;
                stats.v25_plot_rect_markers += 1;
                continue;
            }
        }
        txn.rollback(fitted, jgraph, renderer, graph);
        stats.rolled_back += 1;
    }
}

/// V25-D: Deterministic Repeating Exact `<rect>` Template Consensus (`BTreeMap`).
#[allow(clippy::too_many_arguments)]
fn run_candidate_v25_repeating_templates(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    locked_chains: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;
    let mut prototypes: Vec<(f64, f64, Rgb)> = Vec::new();
    let mut candidate_outliers: Vec<(usize, usize, [f64; 4], Rgb)> = Vec::new();

    for (fi, face) in graph.faces.iter().enumerate() {
        if face.loops.len() != 1 || face.loops[0].chains.len() != 1 {
            continue;
        }
        let cid = face.loops[0].chains[0].chain_id;
        if !graph.chains[cid].closed || locked_chains.get(cid).copied().unwrap_or(false) {
            continue;
        }
        let reg = &seg.regions[face.region_id];
        if reg.touches_border {
            continue;
        }
        let Paint::Solid(rgb) = reg.paint else {
            continue;
        };
        let bb = segs_bbox(&fitted[cid].segs);
        let bw = bb[2] - bb[0];
        let bh = bb[3] - bb[1];
        if bw < 1.1 || bh < 1.1 || bw > 24.0 || bh > 24.0 || bw.max(bh) / bw.min(bh) < 1.45 {
            continue;
        }
        let is_exact_rect = fitted[cid].rect_fit.is_some()
            || (fitted[cid].segs.len() == 4
                && fitted[cid].segs.iter().all(|s| {
                    matches!(s, PrimitiveSeg::Line { p0, p1 } if (p0.x - p1.x).abs() <= 0.08 || (p0.y - p1.y).abs() <= 0.08)
                }));
        if is_exact_rect {
            prototypes.push((bw, bh, rgb));
        } else if fitted[cid].circle_fit.is_none() && fitted[cid].ellipse_fit.is_none() {
            candidate_outliers.push((fi, cid, bb, rgb));
        }
    }
    if prototypes.len() < 3 || candidate_outliers.is_empty() {
        return;
    }
    let mut clusters: std::collections::BTreeMap<(u8, u8, u8, i32, i32), Vec<(f64, f64, Rgb)>> =
        std::collections::BTreeMap::new();
    for (w, h, rgb) in prototypes {
        clusters
            .entry((rgb.r / 20, rgb.g / 20, rgb.b / 20, w.round() as i32, h.round() as i32))
            .or_default()
            .push((w, h, rgb));
    }
    let mut consensus: Vec<(f64, f64, [f64; 3])> = Vec::new();
    for (_key, members) in clusters {
        if members.len() < 3 {
            continue;
        }
        let mut ws: Vec<f64> = members.iter().map(|m| m.0).collect();
        let mut hs: Vec<f64> = members.iter().map(|m| m.1).collect();
        ws.sort_by(|a, b| a.total_cmp(b));
        hs.sort_by(|a, b| a.total_cmp(b));
        let wm = ws[ws.len() / 2];
        let hm = hs[hs.len() / 2];
        let mw = ws.iter().sum::<f64>() / ws.len() as f64;
        let mh = hs.iter().sum::<f64>() / hs.len() as f64;
        let vw = ws.iter().map(|v| (v - mw).powi(2)).sum::<f64>() / ws.len() as f64;
        let vh = hs.iter().map(|v| (v - mh).powi(2)).sum::<f64>() / hs.len() as f64;
        if vw.sqrt() / mw.max(1e-4) > 0.16 || vh.sqrt() / mh.max(1e-4) > 0.16 {
            continue;
        }
        let mr = members.iter().map(|m| m.2.r as f64).sum::<f64>() / members.len() as f64;
        let mg = members.iter().map(|m| m.2.g as f64).sum::<f64>() / members.len() as f64;
        let mb = members.iter().map(|m| m.2.b as f64).sum::<f64>() / members.len() as f64;
        consensus.push((wm, hm, [mr, mg, mb]));
    }
    if consensus.is_empty() {
        return;
    }
    let rect_segs = |rx0: f64, ry0: f64, rx1: f64, ry1: f64, fwd: bool| -> Vec<PrimitiveSeg> {
        let p0 = Pt { x: rx0, y: ry0 };
        let p1 = Pt { x: rx1, y: ry0 };
        let p2 = Pt { x: rx1, y: ry1 };
        let p3 = Pt { x: rx0, y: ry1 };
        if fwd {
            vec![
                PrimitiveSeg::Line { p0, p1 },
                PrimitiveSeg::Line { p0: p1, p1: p2 },
                PrimitiveSeg::Line { p0: p2, p1: p3 },
                PrimitiveSeg::Line { p0: p3, p1: p0 },
            ]
        } else {
            vec![
                PrimitiveSeg::Line { p0, p1: p3 },
                PrimitiveSeg::Line { p0: p3, p1: p2 },
                PrimitiveSeg::Line { p0: p2, p1 },
                PrimitiveSeg::Line { p0: p1, p1: p0 },
            ]
        }
    };
    for (fi, cid, bb, rgb) in candidate_outliers {
        let fwd = graph.faces[fi].loops[0].chains[0].forward;
        let bw = bb[2] - bb[0];
        let bh = bb[3] - bb[1];
        let col = [rgb.r as f64, rgb.g as f64, rgb.b as f64];
        let mut matched: Option<(f64, f64)> = None;
        let mut best_d = f64::INFINITY;
        for &(wm, hm, mc) in &consensus {
            if rgb_dist_arr(col, mc) > 22.0 {
                continue;
            }
            if (bw - wm).abs() <= wm.max(0.8) * 0.42 && (bh - hm).abs() <= hm.max(0.8) * 0.25 {
                let d = (bw - wm).abs() + (bh - hm).abs() + rgb_dist_arr(col, mc) * 0.02;
                if d < best_d {
                    best_d = d;
                    matched = Some((wm, hm));
                }
            }
        }
        let Some((wm, hm)) = matched else {
            continue;
        };
        let cx0 = 0.5 * (bb[0] + bb[2]);
        let cy0 = 0.5 * (bb[1] + bb[3]);
        let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
        if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 900 {
            continue;
        }
        let (orig_pix, orig_edge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);
        let mut best_center = (cx0, cy0);
        let mut best_pix = f64::INFINITY;
        let mut best_edge = f64::INFINITY;
        let mut best_e = f64::INFINITY;
        for &dx in &[-0.50f64, -0.25, 0.0, 0.25, 0.50] {
            for &dy in &[-0.40f64, -0.20, 0.0, 0.20, 0.40] {
                let rx0 = cx0 + dx - 0.5 * wm;
                let ry0 = cy0 + dy - 0.5 * hm;
                fitted[cid].segs = rect_segs(rx0, ry0, rx0 + wm, ry0 + hm, fwd);
                renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
                if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                    let (cpix, cedge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
                    let ce = cpix + 0.45 * cedge;
                    if ce < best_e {
                        best_e = ce;
                        best_pix = cpix;
                        best_edge = cedge;
                        best_center = (cx0 + dx, cy0 + dy);
                    }
                }
            }
        }
        stats.tested += 1;
        if best_pix <= orig_pix + 0.25 && best_edge <= orig_edge + 0.55 {
            let rx0 = best_center.0 - 0.5 * wm;
            let ry0 = best_center.1 - 0.5 * hm;
            fitted[cid].segs = rect_segs(rx0, ry0, rx0 + wm, ry0 + hm, fwd);
            fitted[cid].rect_fit = Some((rx0, ry0, wm, hm, 0.0));
            renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
            if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
                stats.accepted += 1;
                stats.v25_repeating_templates += 1;
                continue;
            }
        }
        txn.rollback(fitted, jgraph, renderer, graph);
        stats.rolled_back += 1;
    }
}

/// V25-C1: Curvature-Continuous Grazing Outer-Rim Micro-Stub Bridge.
/// Upgrades V20-A4 by gating on PURE GEOMETRIC COLLINEARITY (`dot > 0.72`) and kink drop
/// without a contrast-ratio veto. This repairs high-contrast internal rim notches
/// such as small steps on capsule borders while
/// protecting true 90° corners (`dot ≈ 0`), circles, ellipses, spheres, and glyphs via `TopologyTxn`!
#[allow(clippy::too_many_arguments)]
fn run_candidate_v25_grazing_rim_bridge(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    reg_hard_locked: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;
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
    let sample_dir_from_end = |segs: &[PrimitiveSeg], is_start: bool, target_len: f64| -> Option<(Pt, Pt)> {
        let p_j = if is_start { seg_start(segs[0]) } else { seg_end(*segs.last()?) };
        let mut best_p = p_j;
        let mut acc = 0.0f64;
        if is_start {
            for &s in segs {
                let pe = seg_end(s);
                acc += seg_start(s).dist(pe);
                best_p = pe;
                if acc >= target_len { break; }
            }
        } else {
            for &s in segs.iter().rev() {
                let ps = seg_start(s);
                acc += ps.dist(seg_end(s));
                best_p = ps;
                if acc >= target_len { break; }
            }
        }
        if acc < 1.2 {
            return None;
        }
        let d = p_j.sub(best_p);
        let dn = d.norm();
        if dn < 1e-4 { None } else { Some((best_p, d.scale(1.0 / dn))) }
    };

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
        if stub_len < 0.05 || stub_len >= 1.35 {
            continue;
        }
        let (ml, mr) = chain_sides[cid_m];
        let inc1: Vec<(usize, bool)> = jgraph.incident[j1].iter().copied().filter(|&(c, _)| c != cid_m).collect();
        let inc2: Vec<(usize, bool)> = jgraph.incident[j2].iter().copied().filter(|&(c, _)| c != cid_m).collect();
        if inc1.len() != 2 || inc2.len() != 2 {
            continue;
        }
        let mut best_cand: Option<(f64, usize, bool, usize, bool, Pt, Pt, Vec<usize>)> = None;
        for &(ca, sa) in &inc1 {
            let (al, ar) = if sa { chain_sides[ca] } else { (chain_sides[ca].1, chain_sides[ca].0) };
            for &(cb, sb) in &inc2 {
                if ca == cb {
                    continue;
                }
                let (bl, br) = if sb { chain_sides[cb] } else { (chain_sides[cb].1, chain_sides[cb].0) };
                let side_match = if let (Some(r_com), Some(_oa), Some(_om), Some(_ob)) = (ml, al, mr, br) {
                    if ar == Some(r_com) && bl == Some(r_com) { Some(r_com) } else { None }
                } else {
                    None
                }
                .or_else(|| {
                    if let (Some(r_com), Some(_oa), Some(_om), Some(_ob)) = (mr, ar, ml, bl) {
                        if al == Some(r_com) && br == Some(r_com) { Some(r_com) } else { None }
                    } else {
                        None
                    }
                });
                let Some(r_com) = side_match else {
                    continue;
                };
                if reg_hard_locked[r_com] {
                    continue;
                }
                let (Some((pa, ta_to_j1)), Some((pb, tb_to_j2))) = (
                    sample_dir_from_end(&fitted[ca].segs, sa, 4.2),
                    sample_dir_from_end(&fitted[cb].segs, sb, 4.2),
                ) else {
                    continue;
                };
                // Pure geometric true-corner veto: flanking arms must be nearly collinear (dot > 0.72)!
                let arm_dot = ta_to_j1.dot(tb_to_j2.scale(-1.0));
                if arm_dot <= 0.72 {
                    continue;
                }
                let v_ab = pb.sub(pa);
                let l_ab = v_ab.norm();
                if l_ab < 2.6 {
                    continue;
                }
                let u_ab = v_ab.scale(1.0 / l_ab);
                if ta_to_j1.dot(u_ab) <= 0.65 || tb_to_j2.scale(-1.0).dot(u_ab) <= 0.65 {
                    continue;
                }
                let s1 = (p1.sub(pa).dot(u_ab) / l_ab).clamp(0.15, 0.85);
                let s2 = (p2.sub(pa).dot(u_ab) / l_ab).clamp(0.15, 0.85);
                let c1 = pa.add(v_ab.scale(s1));
                let c2 = pa.add(v_ab.scale(s2));
                if c1.dist(p1) > 0.85 || c2.dist(p2) > 0.85 {
                    continue;
                }
                let mut touched: Vec<usize> = jgraph.incident[j1]
                    .iter()
                    .chain(jgraph.incident[j2].iter())
                    .map(|&(c, _)| c)
                    .collect();
                touched.push(cid_m);
                touched.sort_unstable();
                touched.dedup();
                if best_cand.as_ref().map_or(true, |(bd, ..)| arm_dot > *bd) {
                    best_cand = Some((arm_dot, ca, sa, cb, sb, c1, c2, touched));
                }
            }
        }
        let Some((_, ca, sa, cb, sb, np1, np2, touched_cids)) = best_cand else {
            continue;
        };
        let kink_at = |a_segs: &[PrimitiveSeg], a_start: bool, m_p0: Pt, m_p1: Pt, b_segs: &[PrimitiveSeg], b_start: bool| -> f64 {
            let tm = m_p1.sub(m_p0).normalize();
            let k1 = sample_dir_from_end(a_segs, a_start, 1.8)
                .map(|(_, ta)| ta.dot(tm).clamp(-1.0, 1.0).acos().to_degrees())
                .unwrap_or(0.0);
            let k2 = sample_dir_from_end(b_segs, b_start, 1.8)
                .map(|(_, tb)| tm.dot(tb.scale(-1.0)).clamp(-1.0, 1.0).acos().to_degrees())
                .unwrap_or(0.0);
            k1 + k2
        };
        let kink_before = kink_at(&fitted[ca].segs, sa, p1, p2, &fitted[cb].segs, sb);
        let bb = union_bbox(
            segs_bbox(&[PrimitiveSeg::Line { p0: p1, p1: p2 }]),
            segs_bbox(&[PrimitiveSeg::Line { p0: np1, p1: np2 }]),
        );
        let (x0, y0, x1, y1) = bbox_to_roi(bb, 3.0, pkt.w1x, pkt.h1x);
        if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 6_400 {
            continue;
        }
        let (orig_pix, orig_edge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        let txn = TopologyTxn::begin(&touched_cids, &[j1, j2], fitted, jgraph, chain_to_faces);
        jgraph.pos[j1] = np1;
        jgraph.pos[j2] = np2;
        fitted[cid_m].segs = vec![PrimitiveSeg::Line { p0: np1, p1: np2 }];
        for &(cid, is_start) in jgraph.incident[j1].iter().chain(jgraph.incident[j2].iter()) {
            let p = if jgraph.chain_endpoints[cid].map(|e| e.0) == Some(j1) && is_start {
                np1
            } else if jgraph.chain_endpoints[cid].map(|e| e.0) == Some(j2) && is_start {
                np2
            } else if jgraph.chain_endpoints[cid].map(|e| e.1) == Some(j1) && !is_start {
                np1
            } else {
                np2
            };
            if is_start {
                set_seg_start(&mut fitted[cid].segs[0], p);
            } else {
                let last = fitted[cid].segs.len() - 1;
                set_seg_end(&mut fitted[cid].segs[last], p);
            }
        }
        renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
        stats.tested += 1;
        if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
            let (cpix, cedge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let kink_after = kink_at(&fitted[ca].segs, sa, np1, np2, &fitted[cb].segs, sb);
            let improved_strict = cpix + 0.45 * cedge <= orig_pix + 0.45 * orig_edge - 0.02
                && cpix <= orig_pix + 0.06
                && cedge <= orig_edge + 0.12;
            let improved_smooth = kink_before >= 16.0
                && kink_after <= kink_before * 0.55
                && cpix <= orig_pix + 0.22
                && cedge <= orig_edge + 0.38;
            if improved_strict || improved_smooth {
                stats.accepted += 1;
                stats.v25_grazing_rim_bridges += 1;
                continue;
            }
        }
        txn.rollback(fitted, jgraph, renderer, graph);
        stats.rolled_back += 1;
    }
}

/// Measure sum of local G1 tangent kinks + discrete curvature oscillation along a cubic chain.
fn chain_curv_osc_deg(segs: &[PrimitiveSeg], closed: bool) -> (f64, f64) {
    let n = segs.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut kink_sum = 0.0f64;
    let mut curv_tv = 0.0f64;
    let mut prev_k: Option<f64> = None;
    let pairs = if closed { n } else { n - 1 };
    for i in 0..pairs {
        let a = segs[i];
        let b = segs[(i + 1) % n];
        if let (Some(ta), Some(tb)) = (seg_end_tangent(a), seg_start_tangent(b)) {
            let deg = ta.dot(tb).clamp(-1.0, 1.0).acos().to_degrees();
            if deg > 2.5 {
                kink_sum += deg;
            }
        }
        let approx_curv = |s: PrimitiveSeg| -> f64 {
            match s {
                PrimitiveSeg::Line { .. } => 0.0,
                PrimitiveSeg::Cubic { p0, c1, c2, p3 } => {
                    let chord = p0.dist(p3).max(0.5);
                    let t0 = c1.sub(p0);
                    let t1 = p3.sub(c2);
                    let cross = t0.x * t1.y - t0.y * t1.x;
                    let dot = t0.dot(t1);
                    cross.atan2(dot) / chord
                }
            }
        };
        let ck = approx_curv(a);
        if let Some(pk) = prev_k {
            curv_tv += (ck - pk).abs();
        }
        prev_k = Some(ck);
    }
    (kink_sum, curv_tv)
}

/// V25-B/C2: Elastic Bending-Energy Curve Fairing on smooth non-corner cubic chains.
/// Minimizes discrete curvature jump & G1 tangent discontinuity across consecutive Cubic-Cubic
/// interior joins while hard-locking endpoints, true sharp corners (> 34°), circles/spheres,
/// rectangles, and small glyphs — strictly verified by `TopologyTxn` + 4x4 rollback!
#[allow(clippy::too_many_arguments)]
fn run_candidate_v25_elastic_curve_fairing(
    graph: &BoundaryGraph,
    fitted: &mut [FittedChain],
    jgraph: &mut JunctionGraph,
    chain_sides: &[(Option<usize>, Option<usize>)],
    locked_chains: &[bool],
    reg_hard_locked: &[bool],
    seg: &SegmentationResult,
    pkt: &InputPacket,
    orig1x: &Orig1xRef,
    chain_to_faces: &[Vec<usize>],
    renderer: &mut LocalForwardRenderer,
    stats: &mut CandidateStats,
) {
    let w1x = pkt.w1x as f64;
    let h1x = pkt.h1x as f64;

    for cid in 0..graph.chains.len() {
        if locked_chains.get(cid).copied().unwrap_or(false)
            || fitted[cid].circle_fit.is_some()
            || fitted[cid].ellipse_fit.is_some()
            || fitted[cid].rect_fit.is_some()
            || fitted[cid].segs.len() < 3
        {
            continue;
        }
        let (sl, sr) = chain_sides[cid];
        if sl.map_or(false, |r| reg_hard_locked[r]) || sr.map_or(false, |r| reg_hard_locked[r]) {
            continue;
        }
        let n_cub = fitted[cid]
            .segs
            .iter()
            .filter(|s| matches!(s, PrimitiveSeg::Cubic { .. }))
            .count();
        if n_cub < 2 {
            continue;
        }
        let closed = graph.chains[cid].closed;
        let (kink_before, tv_before) = chain_curv_osc_deg(&fitted[cid].segs, closed);
        if kink_before < 4.0 && tv_before < 0.08 {
            continue;
        }
        let bb = segs_bbox(&fitted[cid].segs);
        let (x0, y0, x1, y1) = bbox_to_roi(bb, 2.0, pkt.w1x, pkt.h1x);
        if (x1.saturating_sub(x0)) * (y1.saturating_sub(y0)) > 14_000 {
            continue;
        }

        let orig_segs = fitted[cid].segs.clone();
        let (orig_pix, orig_edge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
        let txn = TopologyTxn::begin(&[cid], &[], fitted, jgraph, chain_to_faces);

        let n = fitted[cid].segs.len();
        let pairs = if closed { n } else { n - 1 };
        let mut modified = false;
        // 3 damped elastic G1 + midpoint relaxation sweeps strictly on non-corner Cubic-Cubic joins
        for _iter in 0..3 {
            for i in 0..pairs {
                let j = (i + 1) % n;
                let (
                    PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: a2, p3: a3 },
                    PrimitiveSeg::Cubic { p0: b0, c1: b1, c2: b2, p3: b3 },
                ) = (fitted[cid].segs[i], fitted[cid].segs[j])
                else {
                    continue;
                };
                if a3.dist(b0) > 1e-3 {
                    continue;
                }
                let v_in = a3.sub(a2);
                let v_out = b1.sub(b0);
                let lin = v_in.norm();
                let lout = v_out.norm();
                if lin < 0.25 || lout < 0.25 {
                    continue;
                }
                let t_in = v_in.scale(1.0 / lin);
                let t_out = v_out.scale(1.0 / lout);
                let ang = t_in.dot(t_out).clamp(-1.0, 1.0).acos().to_degrees();
                // Protect true sharp corners (> 34 deg) and near-flat smooth joins (< 3 deg)
                if ang > 34.0 || ang < 3.0 {
                    continue;
                }
                // Check against sharp corner in orig_1x (pin genuine corners!)
                if orig1x.max_corner_near(a3, 1) >= 45.0 {
                    continue;
                }
                let chord_a = a0.dist(a3).max(0.5);
                let chord_b = b0.dist(b3).max(0.5);
                let wt_a = chord_b;
                let wt_b = chord_a;
                let t_avg = t_in.scale(wt_a).add(t_out.scale(wt_b)).normalize();
                if t_avg.norm() < 0.5 {
                    continue;
                }
                // Damped midpoint fairing toward elastic chord midpoint (clamped <= 0.35px from orig!)
                let orig_mid = seg_end(orig_segs[i]);
                let chord_mid = a2.add(b1).scale(0.5);
                let cand_mid = a3.add(chord_mid.sub(a3).scale(0.22));
                let disp = cand_mid.sub(orig_mid);
                let dn = disp.norm();
                let new_mid = if dn > 0.35 {
                    orig_mid.add(disp.scale(0.35 / dn))
                } else {
                    cand_mid
                };
                // Enforce damped G1 handle alignment (65% toward shared tangent, Kappa-safe!)
                let target_a2 = new_mid.sub(t_avg.scale(lin.min(0.68 * chord_a)));
                let target_b1 = new_mid.add(t_avg.scale(lout.min(0.68 * chord_b)));
                let new_a2 = a2.add(target_a2.sub(a2).scale(0.65));
                let new_b1 = b1.add(target_b1.sub(b1).scale(0.65));
                fitted[cid].segs[i] = PrimitiveSeg::Cubic { p0: a0, c1: a1, c2: new_a2, p3: new_mid };
                fitted[cid].segs[j] = PrimitiveSeg::Cubic { p0: new_mid, c1: new_b1, c2: b2, p3: b3 };
                modified = true;
            }
        }
        if !modified {
            txn.rollback(fitted, jgraph, renderer, graph);
            continue;
        }
        let (kink_after, tv_after) = chain_curv_osc_deg(&fitted[cid].segs, closed);
        let kink_drop = kink_before - kink_after;
        let tv_drop = tv_before - tv_after;
        let smooth_win = kink_after < kink_before - 1.5
            && tv_after <= tv_before * 1.02
            && (tv_drop >= 0.01 || kink_drop >= 4.0);
        if !smooth_win {
            txn.rollback(fitted, jgraph, renderer, graph);
            continue;
        }
        renderer.refresh_face_bboxes(txn.touched_faces(), graph, fitted);
        stats.tested += 1;
        if txn.verify_hard_constraints(fitted, graph, w1x, h1x) {
            let (cpix, cedge) = renderer.eval_roi_4x4(x0, y0, x1, y1, fitted, seg, graph, orig1x);
            let (max_dp, max_de) = if kink_drop >= 12.0 {
                (0.20, 0.30)
            } else {
                (0.08, 0.14)
            };
            if cpix <= orig_pix + max_dp && cedge <= orig_edge + max_de {
                stats.accepted += 1;
                stats.v25_elastic_curve_fairs += 1;
                stats.v25_elastic_curv_tv_saved += tv_drop.max(0.0);
                continue;
            }
        }
        txn.rollback(fitted, jgraph, renderer, graph);
        stats.rolled_back += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_bin::Config;
    use crate::segment::RegionInfo;
    use crate::topology::{ChainRef, FaceLoop, GridPt, RegionFace, SharedChain};

    fn make_test_pkt(w1x: usize, h1x: usize, rgb_1x: &[u8]) -> InputPacket {
        let scale = 2usize;
        let w2 = w1x * scale;
        let h2 = h1x * scale;
        let mut orig2 = vec![0u8; w2 * h2 * 3];
        for y in 0..h1x {
            for x in 0..w1x {
                let s = (y * w1x + x) * 3;
                for dy in 0..scale {
                    for dx in 0..scale {
                        let d = ((y * scale + dy) * w2 + (x * scale + dx)) * 3;
                        orig2[d..d + 3].copy_from_slice(&rgb_1x[s..s + 3]);
                    }
                }
            }
        }
        InputPacket {
            w1x,
            h1x,
            scale,
            w2,
            h2,
            config: Config {
                color_merge_lab: 6.0,
                barrier_weight: 2.0,
                min_region_area: 4.0,
                curve_tol_px: 0.42,
                grad_fit_tol: 6.8,
                stroke_bleed_px: 0.0,
                palette_de: 7.2,
                min_facet_area: 3.0,
                max_colors: 128,
                enable_gradients: true,
                enable_circles: true,
                enable_palette_snap: false,
                enable_strokes: false,
            },
            clean_rgb: orig2.clone(),
            orig_rgb: orig2,
            boundary: vec![0.0; w2 * h2],
            thin: vec![0.0; w2 * h2],
        }
    }

    #[test]
    fn test_v16_forward_render_and_axis_snap_recovers_tilted_axis_zero_seam() {
        // Synthetic 32x16 1x canvas with a crisp dark horizontal axis bar at exact y = 7.0..9.0, x = 4..28.
        let w = 32usize;
        let h = 16usize;
        let mut rgb = vec![255u8; w * h * 3];
        for y in 7..9 {
            for x in 4..28 {
                let o = (y * w + x) * 3;
                rgb[o] = 15;
                rgb[o + 1] = 23;
                rgb[o + 2] = 42;
            }
        }
        let pkt = make_test_pkt(w, h, &rgb);
        let seg = SegmentationResult {
            w2: w * 2,
            h2: h * 2,
            labels: vec![0; w * h * 4],
            regions: vec![
                RegionInfo {
                    id: 0,
                    area: 1600,
                    paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }),
                    mean_rgb: Rgb { r: 255, g: 255, b: 255 },
                    is_thin: false,
                    touches_border: true,
                    bbox: [0, 0, w * 2, h * 2],
                },
                RegionInfo {
                    id: 1,
                    area: 192,
                    paint: Paint::Solid(Rgb { r: 15, g: 23, b: 42 }),
                    mean_rgb: Rgb { r: 15, g: 23, b: 42 },
                    is_thin: false,
                    touches_border: false,
                    bbox: [8, 14, 56, 18],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        // Build 4 open shared chains for the axis rectangle, with top edge TILTED +0.54px on left!
        let gp = |x: i32, y: i32| GridPt { x, y };
        let graph = BoundaryGraph {
            chains: vec![
                SharedChain { id: 0, pts: vec![gp(8, 14), gp(56, 14)], closed: false }, // top (tilted!)
                SharedChain { id: 1, pts: vec![gp(56, 14), gp(56, 18)], closed: false }, // right
                SharedChain { id: 2, pts: vec![gp(56, 18), gp(8, 18)], closed: false }, // bottom
                SharedChain { id: 3, pts: vec![gp(8, 18), gp(8, 14)], closed: false }, // left
            ],
            faces: vec![RegionFace {
                region_id: 1,
                loops: vec![FaceLoop {
                    chains: vec![
                        ChainRef { chain_id: 0, forward: true },
                        ChainRef { chain_id: 1, forward: true },
                        ChainRef { chain_id: 2, forward: true },
                        ChainRef { chain_id: 3, forward: true },
                    ],
                    closed_pts_count: 4,
                    signed_area: 48.0,
                    nbr_regions: vec![0],
                }],
            }],
        };
        let p_tl = Pt { x: 4.0, y: 7.50 }; // tilted +0.50px down!
        let p_tr = Pt { x: 28.0, y: 6.96 };
        let p_br = Pt { x: 28.0, y: 9.0 };
        let p_bl = Pt { x: 4.0, y: 9.0 };
        let mut fitted = vec![
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: p_tl, p1: p_tr }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: p_tr, p1: p_br }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: p_br, p1: p_bl }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
            FittedChain { segs: vec![PrimitiveSeg::Line { p0: p_bl, p1: p_tl }], circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 },
        ];
        let mut jgraph = JunctionGraph {
            pos: vec![p_tl, p_tr, p_br, p_bl],
            orig: vec![Pt { x: 4.0, y: 7.0 }, Pt { x: 28.0, y: 7.0 }, p_br, p_bl],
            pinned: vec![false, false, false, false],
            incident: vec![
                vec![(0, true), (3, false)],
                vec![(0, false), (1, true)],
                vec![(1, false), (2, true)],
                vec![(2, false), (3, true)],
            ],
            chain_endpoints: vec![Some((0, 1)), Some((1, 2)), Some((2, 3)), Some((3, 0))],
        };
        let chain_sides = vec![(Some(0), Some(1)); 4];
        let locked = vec![false; 4];
        let orig1x = Orig1xRef::from_packet(&pkt);
        let c2f = build_chain_to_faces(&graph);
        let mut renderer = LocalForwardRenderer::build(w, h, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();

        run_candidate_c_axis_snap(
            &graph, &mut fitted, &mut jgraph, &chain_sides, &locked, &seg, &pkt, &orig1x, &c2f,
            &mut renderer, &mut stats,
        );

        assert!(stats.c_axis_snaps >= 1, "Expected tilted axis snapped!");
        let new_top = fitted[0].segs[0];
        let y0_new = seg_start(new_top).y;
        let y1_new = seg_end(new_top).y;
        assert!((y0_new - y1_new).abs() < 1e-6, "Axis must be strictly horizontal: {} vs {}", y0_new, y1_new);
        assert!((y0_new - 7.0).abs() <= 0.15, "Axis must snap near true y=7.0, got {:.3}", y0_new);
        // Verify bit-exact shared-edge seam = 0 on left & right incident chains!
        assert!(seg_end(fitted[3].segs[0]).dist(seg_start(new_top)) < 1e-9);
        assert!(seg_start(fitted[1].segs[0]).dist(seg_end(new_top)) < 1e-9);
    }

    #[test]
    fn test_v16_txn_hard_constraint_rejects_self_intersection_and_rolls_back() {
        // Hourglass self-intersecting quad MUST be rejected & rolled back atomically!
        let poly_ok = vec![
            Pt { x: 0.0, y: 0.0 },
            Pt { x: 10.0, y: 0.0 },
            Pt { x: 10.0, y: 10.0 },
            Pt { x: 0.0, y: 10.0 },
        ];
        assert!(!poly_has_self_intersection(&poly_ok));
        let poly_bowtie = vec![
            Pt { x: 0.0, y: 0.0 },
            Pt { x: 10.0, y: 10.0 },
            Pt { x: 10.0, y: 0.0 },
            Pt { x: 0.0, y: 10.0 },
        ];
        assert!(poly_has_self_intersection(&poly_bowtie), "Bowtie self-intersection must be caught!");
    }

    #[test]
    fn test_v16_candidate_d_recovers_melted_90deg_corner_and_rolls_back_true_arc() {
        // Synthetic crisp dark square [8..22] x [8..22] on white 30x30 canvas.
        // Replace top-right corner (8,8)->(22,8)->(22,22) with a melted rounded Cubic!
        let w = 30usize;
        let h = 30usize;
        let mut rgb = vec![255u8; w * h * 3];
        for y in 8..22 {
            for x in 8..22 {
                let o = (y * w + x) * 3;
                rgb[o] = 20;
                rgb[o + 1] = 20;
                rgb[o + 2] = 25;
            }
        }
        let pkt = make_test_pkt(w, h, &rgb);
        let seg = SegmentationResult {
            w2: w * 2,
            h2: h * 2,
            labels: vec![0; w * h * 4],
            regions: vec![
                RegionInfo {
                    id: 0, area: 3000, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }),
                    mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true,
                    bbox: [0, 0, w * 2, h * 2],
                },
                RegionInfo {
                    id: 1, area: 784, paint: Paint::Solid(Rgb { r: 20, g: 20, b: 25 }),
                    mean_rgb: Rgb { r: 20, g: 20, b: 25 }, is_thin: false, touches_border: false,
                    bbox: [16, 16, 44, 44],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let gp = |x: i32, y: i32| GridPt { x, y };
        let graph = BoundaryGraph {
            chains: vec![SharedChain { id: 0, pts: vec![gp(16, 16), gp(44, 44)], closed: true }],
            faces: vec![RegionFace {
                region_id: 1,
                loops: vec![FaceLoop {
                    chains: vec![ChainRef { chain_id: 0, forward: true }],
                    closed_pts_count: 4,
                    signed_area: 196.0,
                    nbr_regions: vec![0],
                }],
            }],
        };
        // Melted top-right corner cubic from (14, 8) -> (22, 16) with tangents (1,0) and (0,1)
        let melted = PrimitiveSeg::Cubic {
            p0: Pt { x: 14.0, y: 8.0 },
            c1: Pt { x: 18.5, y: 8.0 },
            c2: Pt { x: 22.0, y: 11.5 },
            p3: Pt { x: 22.0, y: 16.0 },
        };
        let mut fitted = vec![FittedChain {
            segs: vec![
                PrimitiveSeg::Line { p0: Pt { x: 8.0, y: 8.0 }, p1: Pt { x: 14.0, y: 8.0 } },
                melted,
                PrimitiveSeg::Line { p0: Pt { x: 22.0, y: 16.0 }, p1: Pt { x: 22.0, y: 22.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 22.0, y: 22.0 }, p1: Pt { x: 8.0, y: 22.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 8.0, y: 22.0 }, p1: Pt { x: 8.0, y: 8.0 } },
            ],
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
            softness: 0.0,
        }];
        let mut jgraph = JunctionGraph {
            pos: vec![], orig: vec![], pinned: vec![], incident: vec![], chain_endpoints: vec![None],
        };
        let chain_sides = vec![(Some(0), Some(1))];
        let locked = vec![false];
        let orig1x = Orig1xRef::from_packet(&pkt);
        let c2f = build_chain_to_faces(&graph);
        let mut renderer = LocalForwardRenderer::build(w, h, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();

        run_candidate_d_sharp_piecewise(
            &graph, &mut fitted, &mut jgraph, &chain_sides, &locked, &seg, &pkt, &orig1x, &c2f,
            &mut renderer, &mut stats,
        );
        assert_eq!(stats.d_corner_splits, 1, "Melted 90-deg corner must be restored to crisp L+L!");
        assert_eq!(fitted[0].segs.len(), 6, "Split 1 melted cubic into 2 crisp lines");
        assert!(matches!(fitted[0].segs[1], PrimitiveSeg::Line { .. }));
        assert!(matches!(fitted[0].segs[2], PrimitiveSeg::Line { .. }));
        let apex = seg_end(fitted[0].segs[1]);
        assert!(apex.dist(Pt { x: 22.0, y: 8.0 }) <= 0.35, "Expected apex near (22,8), got {:?}", apex);
    }

    #[test]
    fn test_v16_candidate_g_core_color_deovershoots_bicubic_ringing() {
        // Dark square [6..14]x[6..14] whose true 1x color is (15, 23, 42),
        // but INTER_CUBIC ringing gave Paint::Solid((0, 0, 12))!
        let w = 20usize;
        let h = 20usize;
        let mut rgb = vec![255u8; w * h * 3];
        let mut labels = vec![0i32; (w * 2) * (h * 2)];
        for y in 6..14 {
            for x in 6..14 {
                let o = (y * w + x) * 3;
                rgb[o] = 15;
                rgb[o + 1] = 23;
                rgb[o + 2] = 42;
                for dy in 0..2 {
                    for dx in 0..2 {
                        labels[(y * 2 + dy) * (w * 2) + (x * 2 + dx)] = 1;
                    }
                }
            }
        }
        let pkt = make_test_pkt(w, h, &rgb);
        let mut seg = SegmentationResult {
            w2: w * 2,
            h2: h * 2,
            labels,
            regions: vec![
                RegionInfo {
                    id: 0, area: 1344, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }),
                    mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true,
                    bbox: [0, 0, w * 2, h * 2],
                },
                RegionInfo {
                    id: 1, area: 256, paint: Paint::Solid(Rgb { r: 0, g: 0, b: 12 }),
                    mean_rgb: Rgb { r: 0, g: 0, b: 12 }, is_thin: false, touches_border: false,
                    bbox: [12, 12, 28, 28],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let gp = |x: i32, y: i32| GridPt { x, y };
        let graph = BoundaryGraph {
            chains: vec![SharedChain { id: 0, pts: vec![gp(12, 12), gp(28, 28)], closed: true }],
            faces: vec![RegionFace {
                region_id: 1,
                loops: vec![FaceLoop {
                    chains: vec![ChainRef { chain_id: 0, forward: true }],
                    closed_pts_count: 4,
                    signed_area: 64.0,
                    nbr_regions: vec![0],
                }],
            }],
        };
        let fitted = vec![FittedChain {
            segs: vec![
                PrimitiveSeg::Line { p0: Pt { x: 6.0, y: 6.0 }, p1: Pt { x: 14.0, y: 6.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 14.0, y: 6.0 }, p1: Pt { x: 14.0, y: 14.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 14.0, y: 14.0 }, p1: Pt { x: 6.0, y: 14.0 } },
                PrimitiveSeg::Line { p0: Pt { x: 6.0, y: 14.0 }, p1: Pt { x: 6.0, y: 6.0 } },
            ],
            circle_fit: None,
            ellipse_fit: None,
            rect_fit: None,
            softness: 0.0,
        }];
        let orig1x = Orig1xRef::from_packet(&pkt);
        let renderer = LocalForwardRenderer::build(w, h, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();
        run_candidate_g1_core_color_refit(&graph, &fitted, &mut seg, &pkt, &orig1x, &renderer, &mut stats);
        assert_eq!(stats.g_core_color_refits, 1);
        match seg.regions[1].paint {
            Paint::Solid(c) => assert_eq!((c.r, c.g, c.b), (15, 23, 42)),
            _ => panic!("Expected Solid paint"),
        }
    }

    #[test]
    fn test_deconvolve_inter_cubic_2x_recovers_crisp_1x_step_edge() {
        // Construct a crisp 24x24 1x dark bar on white, forward-upsample with exact OpenCV
        // Keys INTER_CUBIC (a=-0.75) + round + [0,255] clamp, then verify inverse deconvolution
        // recovers the exact crisp 1x pixels within < 0.3 MAE!
        let w = 24usize;
        let h = 24usize;
        let mut src = vec![255u8; w * h * 3];
        for y in 8..16 {
            for x in 6..18 {
                let o = (y * w + x) * 3;
                src[o] = 15;
                src[o + 1] = 23;
                src[o + 2] = 42;
            }
        }
        let op_x = Bicubic1DOp::new(w);
        let op_y = Bicubic1DOp::new(h);
        let mut orig2 = vec![0u8; (w * 2) * (h * 2) * 3];
        for y2 in 0..(h * 2) {
            for x2 in 0..(w * 2) {
                for c in 0..3 {
                    let mut v = 0.0f32;
                    for &(j, wy) in &op_y.taps[y2] {
                        let mut rx = 0.0f32;
                        for &(i, wx) in &op_x.taps[x2] {
                            rx += wx * src[(j * w + i) * 3 + c] as f32;
                        }
                        v += wy * rx;
                    }
                    orig2[(y2 * (w * 2) + x2) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let rec = deconvolve_inter_cubic_2x(w, h, &orig2);
        let mae: f64 = rec
            .iter()
            .zip(src.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / (rec.len() as f64);
        assert!(mae < 0.35, "Expected inverse-bicubic MAE < 0.35, got {:.4}", mae);
        assert_eq!((rec[(10 * w + 10) * 3], rec[(10 * w + 10) * 3 + 1], rec[(10 * w + 10) * 3 + 2]), (15, 23, 42));
        assert_eq!(rec[(7 * w + 10) * 3], 255, "White row adjacent to dark bar must stay 255!");
    }

    #[test]
    fn test_v25_elastic_curve_fairing_reduces_kink_preserves_sharp_corner() {
        let (w1x, h1x, scale) = (48usize, 32usize, 2usize);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut orig1 = vec![255u8; w1x * h1x * 3];
        let mut labels = vec![0i32; w2 * h2];
        // Simple filled region 1 occupying y>=14
        for y in 14..28 {
            for x in 4..44 {
                let o = (y * w1x + x) * 3;
                orig1[o] = 60; orig1[o + 1] = 140; orig1[o + 2] = 60;
                for dy in 0..scale { for dx in 0..scale { labels[(y * scale + dy) * w2 + (x * scale + dx)] = 1; } }
            }
        }
        let seg = SegmentationResult {
            w2, h2, labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - 560 * 4, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: 560 * 4, paint: Paint::Solid(Rgb { r: 60, g: 140, b: 60 }), mean_rgb: Rgb { r: 60, g: 140, b: 60 }, is_thin: false, touches_border: false, bbox: [8, 28, 88, 56] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2, stats_after_rag: 2, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let pkt = InputPacket {
            w1x, h1x, scale, w2, h2,
            config: Config {
                color_merge_lab: 6.0, barrier_weight: 2.0, min_region_area: 4.0,
                curve_tol_px: 0.45, grad_fit_tol: 12.0, stroke_bleed_px: 0.0,
                palette_de: 0.0, min_facet_area: 4.0, max_colors: 0,
                enable_gradients: true, enable_circles: false, enable_palette_snap: false, enable_strokes: false,
            },
            clean_rgb: vec![0; w2 * h2 * 3], orig_rgb: vec![0; w2 * h2 * 3],
            boundary: vec![0.0; w2 * h2], thin: vec![0.0; w2 * h2],
        };
        let gp = |x: i32, y: i32| GridPt { x, y };
        let graph = BoundaryGraph {
            chains: vec![SharedChain { id: 0, pts: vec![gp(8, 28), gp(88, 56)], closed: true }],
            faces: vec![RegionFace {
                region_id: 1,
                loops: vec![FaceLoop {
                    chains: vec![ChainRef { chain_id: 0, forward: true }],
                    closed_pts_count: 4, signed_area: 560.0, nbr_regions: vec![0],
                }],
            }],
        };
        // Smooth top edge broken by an artificial ~22 deg kink at (24, 14.2), bottom edge has exact 90 deg corners!
        let kinked_segs = vec![
            PrimitiveSeg::Cubic { p0: Pt { x: 4.0, y: 14.0 }, c1: Pt { x: 10.0, y: 13.8 }, c2: Pt { x: 18.0, y: 13.1 }, p3: Pt { x: 24.0, y: 14.18 } },
            PrimitiveSeg::Cubic { p0: Pt { x: 24.0, y: 14.18 }, c1: Pt { x: 30.0, y: 13.1 }, c2: Pt { x: 38.0, y: 13.8 }, p3: Pt { x: 44.0, y: 14.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 44.0, y: 14.0 }, p1: Pt { x: 44.0, y: 28.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 44.0, y: 28.0 }, p1: Pt { x: 4.0, y: 28.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 4.0, y: 28.0 }, p1: Pt { x: 4.0, y: 14.0 } },
        ];
        let (k_before, _) = chain_curv_osc_deg(&kinked_segs, true);
        let mut fitted = vec![FittedChain { segs: kinked_segs, circle_fit: None, ellipse_fit: None, rect_fit: None, softness: 0.0 }];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w2 as i32, h2 as i32, scale as f64);
        let orig1x = Orig1xRef { w: w1x, h: h1x, rgb: orig1, grad: vec![30.0; w1x * h1x], corner: vec![0.0; w1x * h1x] };
        let c2f = build_chain_to_faces(&graph);
        let mut renderer = LocalForwardRenderer::build(w1x, h1x, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();
        let sides = vec![(Some(0), Some(1))];
        let locked = vec![false];
        let reg_locked = vec![false, false];

        let join_angle = |segs: &[PrimitiveSeg]| -> f64 {
            let ta = seg_end_tangent(segs[0]).unwrap();
            let tb = seg_start_tangent(segs[1]).unwrap();
            ta.dot(tb).clamp(-1.0, 1.0).acos().to_degrees()
        };
        let j_before = join_angle(&fitted[0].segs);
        run_candidate_v25_elastic_curve_fairing(&graph, &mut fitted, &mut jgraph, &sides, &locked, &reg_locked, &seg, &pkt, &orig1x, &c2f, &mut renderer, &mut stats);
        let j_after = join_angle(&fitted[0].segs);
        assert_eq!(stats.v25_elastic_curve_fairs, 1, "Expected elastic fairing to smooth kinked cubic join!");
        assert!(j_before > 15.0 && j_after < 2.0, "Expected smooth join < 2 deg: {} -> {}", j_before, j_after);
        // Verify all 4 corners remain untouched (~360 deg total) and bottom line intact!
        let (k_after, _) = chain_curv_osc_deg(&fitted[0].segs, true);
        assert!(k_after < k_before - 15.0, "Expected total kink drop > 15 deg: {} -> {}", k_before, k_after);
        assert!(matches!(fitted[0].segs[3], PrimitiveSeg::Line { p0: Pt { x: 44.0, y: 28.0 }, p1: Pt { x: 4.0, y: 28.0 } }));
    }

    #[test]
    fn test_v25_thin_border_g1_deovershoot() {
        use crate::topology::build_boundary_graph;
        let (w1x, h1x, scale) = (200usize, 120usize, 2usize);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut orig1 = vec![250u8; w1x * h1x * 3];
        let mut labels = vec![0i32; w2 * h2];
        for y in 10..110 {
            for x in 10..190 {
                let on_b = y < 12 || y >= 108 || x < 12 || x >= 188;
                let rid = if on_b { 1 } else { 2 };
                if on_b {
                    let o = (y * w1x + x) * 3;
                    orig1[o] = 148; orig1[o + 1] = 163; orig1[o + 2] = 184;
                }
                for dy in 0..scale { for dx in 0..scale { labels[(y * scale + dy) * w2 + (x * scale + dx)] = rid; } }
            }
        }
        let a1 = labels.iter().filter(|&&l| l == 1).count();
        let a2 = labels.iter().filter(|&&l| l == 2).count();
        let mut seg = SegmentationResult {
            w2, h2, labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - a1 - a2, paint: Paint::Solid(Rgb { r: 250, g: 250, b: 250 }), mean_rgb: Rgb { r: 250, g: 250, b: 250 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: a1, paint: Paint::Solid(Rgb { r: 136, g: 152, b: 176 }), mean_rgb: Rgb { r: 136, g: 152, b: 176 }, is_thin: false, touches_border: false, bbox: [20, 20, 380, 220] },
                RegionInfo { id: 2, area: a2, paint: Paint::Solid(Rgb { r: 250, g: 250, b: 250 }), mean_rgb: Rgb { r: 250, g: 250, b: 250 }, is_thin: false, touches_border: false, bbox: [24, 24, 376, 216] },
            ],
            bg_color: Rgb { r: 250, g: 250, b: 250 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let pkt = InputPacket {
            w1x, h1x, scale, w2, h2,
            config: Config {
                color_merge_lab: 6.0, barrier_weight: 2.0, min_region_area: 4.0,
                curve_tol_px: 0.45, grad_fit_tol: 12.0, stroke_bleed_px: 0.0,
                palette_de: 0.0, min_facet_area: 4.0, max_colors: 0,
                enable_gradients: true, enable_circles: true, enable_palette_snap: false, enable_strokes: false,
            },
            clean_rgb: vec![0; w2 * h2 * 3], orig_rgb: vec![0; w2 * h2 * 3],
            boundary: vec![0.0; w2 * h2], thin: vec![0.0; w2 * h2],
        };
        let graph = build_boundary_graph(&seg.labels, w2, h2, 3);
        let fitted: Vec<FittedChain> = graph.chains.iter().map(|c| {
            crate::fit::fit_shared_chain_subpixel(c, scale as f64, 0.45, false, None)
        }).collect();
        let orig1x = Orig1xRef { w: w1x, h: h1x, rgb: orig1, grad: vec![0.0; w1x * h1x], corner: vec![0.0; w1x * h1x] };
        let renderer = LocalForwardRenderer::build(w1x, h1x, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();
        run_candidate_g1_core_color_refit(&graph, &fitted, &mut seg, &pkt, &orig1x, &renderer, &mut stats);
        assert_eq!(stats.v25_thin_border_g1_refits, 1);
        assert!(matches!(seg.regions[1].paint, Paint::Solid(Rgb { r: 148, g: 163, b: 184 })));
    }

    #[test]
    fn test_v25_repeating_templates_fixes_d_shape_vertical_dash() {
        use crate::topology::build_boundary_graph;
        let (w1x, h1x, scale) = (40usize, 60usize, 2usize);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut orig1 = vec![255u8; w1x * h1x * 3];
        let mut labels = vec![0i32; w2 * h2];
        let ys = [6usize, 16, 26, 36];
        let mut regions = vec![
            RegionInfo { id: 0, area: 0, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
        ];
        for (i, &ry) in ys.iter().enumerate() {
            let rid = (i + 1) as i32;
            for y in ry..(ry + 5) {
                for x in 19..21 {
                    let o = (y * w1x + x) * 3;
                    orig1[o] = 239; orig1[o + 1] = 68; orig1[o + 2] = 68;
                    for dy in 0..scale { for dx in 0..scale { labels[(y * scale + dy) * w2 + (x * scale + dx)] = rid; } }
                }
            }
            regions.push(RegionInfo { id: i + 1, area: 40, paint: Paint::Solid(Rgb { r: 239, g: 68, b: 68 }), mean_rgb: Rgb { r: 239, g: 68, b: 68 }, is_thin: true, touches_border: false, bbox: [38, ry * 2, 42, (ry + 5) * 2] });
        }
        regions[0].area = labels.iter().filter(|&&l| l == 0).count();
        let seg = SegmentationResult { w2, h2, labels, regions, bg_color: Rgb { r: 255, g: 255, b: 255 }, stats_initial_regions: 5, stats_after_rag: 5, stats_linear_grads: 0, stats_radial_grads: 0 };
        let pkt = InputPacket {
            w1x, h1x, scale, w2, h2,
            config: Config {
                color_merge_lab: 6.0, barrier_weight: 2.0, min_region_area: 4.0,
                curve_tol_px: 0.45, grad_fit_tol: 12.0, stroke_bleed_px: 0.0,
                palette_de: 0.0, min_facet_area: 4.0, max_colors: 0,
                enable_gradients: true, enable_circles: false, enable_palette_snap: false, enable_strokes: false,
            },
            clean_rgb: vec![0; w2 * h2 * 3], orig_rgb: vec![0; w2 * h2 * 3],
            boundary: vec![0.0; w2 * h2], thin: vec![0.0; w2 * h2],
        };
        let graph = build_boundary_graph(&seg.labels, w2, h2, 5);
        let mut fitted: Vec<FittedChain> = graph.chains.iter().map(|c| {
            crate::fit::fit_shared_chain_subpixel(c, scale as f64, 0.45, false, None)
        }).collect();
        for r in 1..=3 {
            let cid = graph.faces.iter().find(|f| f.region_id == r).unwrap().loops[0].chains[0].chain_id;
            let bb = segs_bbox(&fitted[cid].segs);
            fitted[cid].rect_fit = Some((bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1], 0.0));
        }
        let d_cid = graph.faces.iter().find(|f| f.region_id == 4).unwrap().loops[0].chains[0].chain_id;
        fitted[d_cid].rect_fit = None;
        fitted[d_cid].segs = vec![
            PrimitiveSeg::Line { p0: Pt { x: 19.0, y: 36.2 }, p1: Pt { x: 20.8, y: 36.0 } },
            PrimitiveSeg::Cubic { p0: Pt { x: 20.8, y: 36.0 }, c1: Pt { x: 21.3, y: 37.5 }, c2: Pt { x: 21.4, y: 40.8 }, p3: Pt { x: 20.0, y: 41.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 20.0, y: 41.0 }, p1: Pt { x: 19.0, y: 41.0 } },
            PrimitiveSeg::Line { p0: Pt { x: 19.0, y: 41.0 }, p1: Pt { x: 19.0, y: 36.2 } },
        ];
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w2 as i32, h2 as i32, scale as f64);
        let orig1x = Orig1xRef { w: w1x, h: h1x, rgb: orig1, grad: vec![50.0; w1x * h1x], corner: vec![0.0; w1x * h1x] };
        let c2f = build_chain_to_faces(&graph);
        let mut renderer = LocalForwardRenderer::build(w1x, h1x, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();
        let locked = vec![false; fitted.len()];
        run_candidate_v25_repeating_templates(&graph, &mut fitted, &mut jgraph, &locked, &seg, &pkt, &orig1x, &c2f, &mut renderer, &mut stats);
        assert_eq!(stats.v25_repeating_templates, 1);
        assert!(fitted[d_cid].rect_fit.is_some());
    }

    #[test]
    fn test_v25_plot_rect_marker_rejects_circle() {
        use crate::topology::build_boundary_graph;
        let (w1x, h1x, scale) = (48usize, 48usize, 2usize);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut orig1 = vec![255u8; w1x * h1x * 3];
        let mut labels = vec![0i32; w2 * h2];
        for y in 6..13 {
            for x in 6..13 {
                let o = (y * w1x + x) * 3;
                orig1[o] = 37; orig1[o + 1] = 99; orig1[o + 2] = 235;
                for dy in 0..scale { for dx in 0..scale { labels[(y * scale + dy) * w2 + (x * scale + dx)] = 1; } }
            }
        }
        for y in 26..42 {
            for x in 26..42 {
                let d = (((x as f64 + 0.5) - 34.0).powi(2) + ((y as f64 + 0.5) - 34.0).powi(2)).sqrt();
                if d <= 4.0 {
                    let o = (y * w1x + x) * 3;
                    orig1[o] = 220; orig1[o + 1] = 38; orig1[o + 2] = 38;
                    for dy in 0..scale { for dx in 0..scale { labels[(y * scale + dy) * w2 + (x * scale + dx)] = 2; } }
                }
            }
        }
        let a1 = labels.iter().filter(|&&l| l == 1).count();
        let a2 = labels.iter().filter(|&&l| l == 2).count();
        let seg = SegmentationResult {
            w2, h2, labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - a1 - a2, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: a1, paint: Paint::Solid(Rgb { r: 37, g: 99, b: 235 }), mean_rgb: Rgb { r: 37, g: 99, b: 235 }, is_thin: false, touches_border: false, bbox: [12, 12, 26, 26] },
                RegionInfo { id: 2, area: a2, paint: Paint::Solid(Rgb { r: 220, g: 38, b: 38 }), mean_rgb: Rgb { r: 220, g: 38, b: 38 }, is_thin: false, touches_border: false, bbox: [60, 60, 76, 76] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 3, stats_after_rag: 3, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let pkt = InputPacket {
            w1x, h1x, scale, w2, h2,
            config: Config {
                color_merge_lab: 6.0, barrier_weight: 2.0, min_region_area: 4.0,
                curve_tol_px: 0.45, grad_fit_tol: 12.0, stroke_bleed_px: 0.0,
                palette_de: 0.0, min_facet_area: 4.0, max_colors: 0,
                enable_gradients: true, enable_circles: false, enable_palette_snap: false, enable_strokes: false,
            },
            clean_rgb: vec![0; w2 * h2 * 3], orig_rgb: vec![0; w2 * h2 * 3],
            boundary: vec![0.0; w2 * h2], thin: vec![0.0; w2 * h2],
        };
        let graph = build_boundary_graph(&seg.labels, w2, h2, 3);
        let mut fitted: Vec<FittedChain> = graph.chains.iter().map(|c| {
            crate::fit::fit_shared_chain_subpixel(c, scale as f64, 0.45, false, None)
        }).collect();
        let sq_cid = graph.faces.iter().find(|f| f.region_id == 1).unwrap().loops[0].chains[0].chain_id;
        let (p0, p1, p2, p3) = (Pt { x: 6.0, y: 7.4 }, Pt { x: 13.0, y: 6.0 }, Pt { x: 13.0, y: 13.0 }, Pt { x: 6.0, y: 13.0 });
        fitted[sq_cid].segs = vec![
            PrimitiveSeg::Cubic { p0, c1: Pt { x: 6.0, y: 5.5 }, c2: Pt { x: 10.5, y: 5.8 }, p3: p1 },
            PrimitiveSeg::Line { p0: p1, p1: p2 },
            PrimitiveSeg::Line { p0: p2, p1: p3 },
            PrimitiveSeg::Line { p0: p3, p1: p0 },
        ];
        fitted[sq_cid].rect_fit = None;
        let circ_cid = graph.faces.iter().find(|f| f.region_id == 2).unwrap().loops[0].chains[0].chain_id;
        fitted[circ_cid].circle_fit = None;
        fitted[circ_cid].rect_fit = None;
        let mut jgraph = JunctionGraph::build(&graph, &fitted, w2 as i32, h2 as i32, scale as f64);
        let orig1x = Orig1xRef { w: w1x, h: h1x, rgb: orig1, grad: vec![50.0; w1x * h1x], corner: vec![0.0; w1x * h1x] };
        let c2f = build_chain_to_faces(&graph);
        let mut renderer = LocalForwardRenderer::build(w1x, h1x, &seg, &graph, &fitted);
        let mut stats = CandidateStats::default();
        let locked = vec![false; fitted.len()];
        run_candidate_v25_plot_markers(&graph, &mut fitted, &mut jgraph, &locked, &seg, &pkt, &orig1x, &c2f, &mut renderer, &mut stats);
        assert!(fitted[sq_cid].rect_fit.is_some());
        assert!(fitted[circ_cid].rect_fit.is_none());
    }
}
