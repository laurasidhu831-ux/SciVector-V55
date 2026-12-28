//! V29 Multi-Scale Perceptual Shape Abstraction (`abstract_v29.rs`).
//!
//! Eliminates auto-trace visual clutter BEFORE stroke extraction, topology building, and
//! Bezier curve fitting — unpinning low-saliency micro-speck T-junctions so cell, vessel,
//! and pore contours stay sweeping and Illustrator-clean instead of chopped into short segments!
//!
//! Strict Scientific Structure Protection:
//!   - `Paint::RadialGradient` regions such as translucent spheres
//!     are HARD-LOCKED (never absorbed and never merged into linear/solid neighbors).
//!   - High-contrast compact pores (`compactness >= 0.48 && ΔE > pore_de_protect`) are PROTECTED
//!     (preserves trabecular bone pores and vesicles).
//!   - High-contrast thin vessels/membranes (`is_thin && ΔE > vessel_de_protect`) are PROTECTED.
//!   - High neural boundary saliency (`mean_boundary > b_max`) hard-stops merges across true edges.
//!
//! 100% deterministic: `BTreeMap`, `BTreeSet`, and `f64::total_cmp` only (zero `HashMap`/`HashSet`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use crate::color::{delta_e, Lab, LabLut, Rgb};
use crate::io_bin::InputPacket;
use crate::segment::{
    recompact_and_merge_same_color, smooth_soft_label_boundaries, Paint, SegmentationResult,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V29Mode {
    Off,
    A, // Conservative
    B, // Balanced Illustrator
    C, // Strong graphic abstraction
}

impl V29Mode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" | "false" => Some(Self::Off),
            "a" | "v29a" | "conservative" => Some(Self::A),
            "b" | "v29b" | "balanced" | "on" | "1" | "true" => Some(Self::B),
            "c" | "v29c" | "strong" => Some(Self::C),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::A => "a",
            Self::B => "b",
            Self::C => "c",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct V29Params {
    micro_area_1x: f64,
    micro_de_max: f64,
    micro_b_max: f64,
    dust_area_1x: f64,
    dust_de_max: f64,
    rag_max_area_1x: f64,
    rag_de_hard_max: f64,
    rag_cost_thresh: f64,
    rag_b_max: f64,
    grad_absorb_area_1x: f64,
    grad_absorb_de: f64,
    saliency_weight: f64,
    mdl_lambda: f64,
    pore_de_protect: f64,
    sphere_de_protect: f64,
    vessel_de_protect: f64,
    smooth_sweeps: usize,
    smooth_b_lim: f32,
}

impl V29Params {
    fn for_mode(mode: V29Mode) -> Self {
        match mode {
            V29Mode::Off | V29Mode::A => Self {
                micro_area_1x: 10.0,
                micro_de_max: 14.0,
                micro_b_max: 0.34,
                dust_area_1x: 3.5,
                dust_de_max: 20.0,
                rag_max_area_1x: 85.0,
                rag_de_hard_max: 9.5,
                rag_cost_thresh: 10.5,
                rag_b_max: 0.28,
                grad_absorb_area_1x: 12.0,
                grad_absorb_de: 11.5,
                saliency_weight: 1.6,
                mdl_lambda: 3.8,
                pore_de_protect: 17.5,
                sphere_de_protect: 16.0,
                vessel_de_protect: 15.0,
                smooth_sweeps: 2,
                smooth_b_lim: 0.30,
            },
            V29Mode::B => Self {
                micro_area_1x: 24.0,
                micro_de_max: 18.5,
                micro_b_max: 0.44,
                dust_area_1x: 6.5,
                dust_de_max: 24.0,
                rag_max_area_1x: 220.0,
                rag_de_hard_max: 12.5,
                rag_cost_thresh: 14.0,
                rag_b_max: 0.36,
                grad_absorb_area_1x: 26.0,
                grad_absorb_de: 15.0,
                saliency_weight: 1.5,
                mdl_lambda: 5.5,
                pore_de_protect: 21.0,
                sphere_de_protect: 19.0,
                vessel_de_protect: 18.0,
                smooth_sweeps: 4,
                smooth_b_lim: 0.36,
            },
            V29Mode::C => Self {
                micro_area_1x: 48.0,
                micro_de_max: 23.5,
                micro_b_max: 0.54,
                dust_area_1x: 11.0,
                dust_de_max: 28.0,
                rag_max_area_1x: 450.0,
                rag_de_hard_max: 16.5,
                rag_cost_thresh: 18.5,
                rag_b_max: 0.44,
                grad_absorb_area_1x: 52.0,
                grad_absorb_de: 19.0,
                saliency_weight: 1.35,
                mdl_lambda: 7.5,
                pore_de_protect: 25.0,
                sphere_de_protect: 22.0,
                vessel_de_protect: 21.0,
                smooth_sweeps: 6,
                smooth_b_lim: 0.42,
            },
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct V29Stats {
    pub regions_before: usize,
    pub regions_after: usize,
    pub micro_absorbed: usize,
    pub rag_merged: usize,
    pub grad_specks_absorbed: usize,
    pub radial_protected: usize,
    pub pores_protected: usize,
    pub vessels_protected: usize,
}

#[derive(Clone, Copy, Debug)]
struct EdgeStats {
    shared_len: usize,
    sum_b: f64,
}

#[derive(Clone, Copy)]
struct HeapMerge {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
}

impl PartialEq for HeapMerge {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.u == other.u
            && self.v == other.v
            && self.ver_u == other.ver_u
            && self.ver_v == other.ver_v
    }
}
impl Eq for HeapMerge {}

impl Ord for HeapMerge {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order by reversing comparison, with full deterministic tie-breaks!
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.ver_u.cmp(&self.ver_u))
            .then_with(|| other.ver_v.cmp(&self.ver_v))
    }
}
impl PartialOrd for HeapMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn pair_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn compute_region_graph(
    seg: &SegmentationResult,
    pkt: &InputPacket,
) -> (Vec<usize>, Vec<BTreeMap<usize, EdgeStats>>) {
    let w = seg.w2;
    let h = seg.h2;
    let n = seg.regions.len();
    let mut perim = vec![0usize; n];
    let mut adj: Vec<BTreeMap<usize, EdgeStats>> = vec![BTreeMap::new(); n];
    let bnd = &pkt.boundary;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let r = seg.labels[idx] as usize;
            if x + 1 < w {
                let b = seg.labels[idx + 1] as usize;
                if r != b {
                    let bs = 0.5 * (bnd[idx] as f64 + bnd[idx + 1] as f64);
                    perim[r] += 1;
                    perim[b] += 1;
                    let er = adj[r].entry(b).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
                    er.shared_len += 1;
                    er.sum_b += bs;
                    let eb = adj[b].entry(r).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
                    eb.shared_len += 1;
                    eb.sum_b += bs;
                }
            }
            if y + 1 < h {
                let b = seg.labels[idx + w] as usize;
                if r != b {
                    let bs = 0.5 * (bnd[idx] as f64 + bnd[idx + w] as f64);
                    perim[r] += 1;
                    perim[b] += 1;
                    let er = adj[r].entry(b).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
                    er.shared_len += 1;
                    er.sum_b += bs;
                    let eb = adj[b].entry(r).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
                    eb.shared_len += 1;
                    eb.sum_b += bs;
                }
            }
        }
    }
    (perim, adj)
}

#[inline]
fn compactness(area: usize, perim: usize) -> f64 {
    if perim == 0 || area == 0 {
        return 0.0;
    }
    let p = perim as f64;
    (4.0 * std::f64::consts::PI * (area as f64) / (p * p)).clamp(0.0, 1.0)
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

pub fn perceptual_shape_abstract(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    lut: &LabLut,
    mode: V29Mode,
) -> V29Stats {
    let mut stats = V29Stats {
        regions_before: seg.regions.len(),
        regions_after: seg.regions.len(),
        ..Default::default()
    };
    if mode == V29Mode::Off || seg.regions.len() < 2 || seg.w2 < 4 || seg.h2 < 4 {
        return stats;
    }
    let mut cfg = V29Params::for_mode(mode);
    // V34.1 TEM / greyscale micrograph auto-dampening: avoid posterizing fine greyscale
    // electron micrographs and prevent gradient-dip inflation.
    let n_reg = seg.regions.len();
    if n_reg >= 24 {
        let mut chromas: Vec<f64> = seg
            .regions
            .iter()
            .map(|r| {
                let l = lut.rgb_to_lab(r.mean_rgb.r, r.mean_rgb.g, r.mean_rgb.b);
                (l.a as f64 * l.a as f64 + l.b as f64 * l.b as f64).sqrt()
            })
            .collect();
        chromas.sort_by(|a, b| a.total_cmp(b));
        let p75 = chromas[(n_reg * 3) / 4];
        let p90 = chromas[(n_reg * 9) / 10];
        if p75 < 7.5 && p90 < 10.5 {
            cfg.micro_de_max = cfg.micro_de_max.min(6.0);
            cfg.dust_de_max = cfg.dust_de_max.min(5.5);
            cfg.rag_de_hard_max = cfg.rag_de_hard_max.min(4.5);
            cfg.rag_cost_thresh = cfg.rag_cost_thresh.min(6.0);
            cfg.grad_absorb_de = cfg.grad_absorb_de.min(5.0);
            cfg.smooth_sweeps = cfg.smooth_sweeps.min(1);
        }
    }
    let scale = pkt.scale.max(1) as f64;
    let s2 = scale * scale;
    let n = seg.regions.len();

    let (mut perim, mut adj) = compute_region_graph(seg, pkt);
    let mut alive = vec![true; n];
    let mut area: Vec<usize> = seg.regions.iter().map(|r| r.area).collect();
    let mut sum_rgb: Vec<[f64; 3]> = seg
        .regions
        .iter()
        .map(|r| {
            let a = r.area.max(1) as f64;
            [r.mean_rgb.r as f64 * a, r.mean_rgb.g as f64 * a, r.mean_rgb.b as f64 * a]
        })
        .collect();
    let mut lab: Vec<Lab> = seg
        .regions
        .iter()
        .map(|r| lut.rgb_to_lab(r.mean_rgb.r, r.mean_rgb.g, r.mean_rgb.b))
        .collect();
    let is_radial: Vec<bool> = seg
        .regions
        .iter()
        .map(|r| matches!(r.paint, Paint::RadialGradient { .. }))
        .collect();
    let is_linear: Vec<bool> = seg
        .regions
        .iter()
        .map(|r| matches!(r.paint, Paint::LinearGradient { .. }))
        .collect();
    let mut touches_border: Vec<bool> = seg.regions.iter().map(|r| r.touches_border).collect();
    let mut is_thin: Vec<bool> = seg
        .regions
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let p = perim[i].max(1) as f64;
            r.is_thin || ((2.0 * r.area as f64 / p) / scale) <= 2.4
        })
        .collect();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut ver = vec![0u32; n];

    stats.radial_protected = is_radial.iter().filter(|&&b| b).count();

    let merge_into = |dst: usize,
                      src: usize,
                      alive: &mut [bool],
                      area: &mut [usize],
                      perim: &mut [usize],
                      sum_rgb: &mut [[f64; 3]],
                      lab: &mut [Lab],
                      touches_border: &mut [bool],
                      is_thin: &mut [bool],
                      adj: &mut [BTreeMap<usize, EdgeStats>],
                      parent: &mut [usize],
                      ver: &mut [u32]| {
        if dst == src || !alive[dst] || !alive[src] {
            return;
        }
        let shared = adj[dst].remove(&src).map_or(0, |e| e.shared_len);
        adj[src].remove(&dst);
        area[dst] += area[src];
        perim[dst] = (perim[dst] + perim[src]).saturating_sub(2 * shared).max(1);
        sum_rgb[dst][0] += sum_rgb[src][0];
        sum_rgb[dst][1] += sum_rgb[src][1];
        sum_rgb[dst][2] += sum_rgb[src][2];
        let a_f = area[dst].max(1) as f64;
        lab[dst] = lut.rgb_f32_to_lab(
            (sum_rgb[dst][0] / a_f) as f32,
            (sum_rgb[dst][1] / a_f) as f32,
            (sum_rgb[dst][2] / a_f) as f32,
        );
        touches_border[dst] |= touches_border[src];
        is_thin[dst] &= is_thin[src];

        let src_nbrs: Vec<(usize, EdgeStats)> = std::mem::take(&mut adj[src]).into_iter().collect();
        for (nb, es) in src_nbrs {
            if !alive[nb] || nb == dst {
                continue;
            }
            adj[nb].remove(&src);
            let e_dn = adj[dst].entry(nb).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
            e_dn.shared_len += es.shared_len;
            e_dn.sum_b += es.sum_b;
            let e_nd = adj[nb].entry(dst).or_insert(EdgeStats { shared_len: 0, sum_b: 0.0 });
            e_nd.shared_len += es.shared_len;
            e_nd.sum_b += es.sum_b;
        }
        alive[src] = false;
        parent[src] = dst;
        ver[dst] += 1;
        ver[src] += 1;
    };

    // -------------------------------------------------------------------------
    // Stage 1: Micro-Fragment Absorption & Silhouette T-Junction Unpinning
    // Sort candidates deterministically by ascending area, then region index!
    // -------------------------------------------------------------------------
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&r| (area[r], r));

    for r in order {
        if !alive[r] || touches_border[r] || is_radial[r] || is_linear[r] {
            continue;
        }
        let a1x = (area[r] as f64) / s2;
        if a1x > cfg.micro_area_1x || adj[r].is_empty() {
            continue;
        }
        let comp = compactness(area[r], perim[r]);
        // Pick best eligible neighbor (prefer low cost = ΔE + saliency - shared fraction bonus)
        let mut best: Option<(f64, usize, f64, f64, bool)> = None;
        let p_tot = perim[r].max(1) as f64;
        for (&nb, &es) in &adj[r] {
            if !alive[nb] || is_radial[nb] {
                continue;
            }
            // Don't absorb into a smaller micro-speck unless same/larger
            if area[nb] < area[r] && !is_linear[nb] {
                continue;
            }
            let de = delta_e(lab[r], lab[nb]) as f64;
            let mean_b = es.sum_b / (es.shared_len.max(1) as f64);
            let sfrac = (es.shared_len as f64) / p_tot;
            let cost = de + cfg.saliency_weight * mean_b * 10.0 - 2.2 * sfrac;
            let is_lin = is_linear[nb];
            if best.as_ref().map_or(true, |(bc, bn, ..)| {
                cost.total_cmp(bc).then_with(|| nb.cmp(bn)) == Ordering::Less
            }) {
                best = Some((cost, nb, de, mean_b, is_lin));
            }
        }
        let Some((_cost, nb, de, mean_b, nb_is_linear)) = best else {
            continue;
        };

        // V37B: Detect tiny non-thin embedded chromatic micro-specks (`<= 4.2 px^2`,
        // smaller than trabecular bone micro-pores `6..192 px^2`, non-canvas parent,
        // soft edge saliency, moderate contrast). Notice we check `seg.regions[r].is_thin`
        // directly (NOT `is_thin[r]`, which is artificially true for ALL `<= 23 px^2` compact dots!).
        let a_r = area[r].max(1) as f64;
        let a_nb = area[nb].max(1) as f64;
        let rgb_c = {
            let dr = sum_rgb[r][0] / a_r - sum_rgb[nb][0] / a_nb;
            let dg = sum_rgb[r][1] / a_r - sum_rgb[nb][1] / a_nb;
            let db = sum_rgb[r][2] / a_r - sum_rgb[nb][2] / a_nb;
            (dr * dr + dg * dg + db * db).sqrt()
        };
        let nb_area_1x = a_nb / s2;
        let sfrac_best = (adj[r].get(&nb).map_or(0, |e| e.shared_len) as f64) / p_tot;
        let r_lum = (0.299 * sum_rgb[r][0] + 0.587 * sum_rgb[r][1] + 0.114 * sum_rgb[r][2]) / a_r;
        let nb_lum = (0.299 * sum_rgb[nb][0] + 0.587 * sum_rgb[nb][1] + 0.114 * sum_rgb[nb][2]) / a_nb;
        let sat_of = |s: [f64; 3], a: f64| -> f64 {
            let (rr, gg, bb) = (s[0] / a, s[1] / a, s[2] / a);
            let mx = rr.max(gg).max(bb);
            let mn = rr.min(gg).min(bb);
            if mx > 1.0 { (mx - mn) / mx } else { 0.0 }
        };
        let is_dark_ink_on_light_panel = sat_of(sum_rgb[r], a_r) <= 0.18
            && r_lum <= 115.0
            && nb_lum >= 200.0
            && sat_of(sum_rgb[nb], a_nb) <= 0.12;
        let is_embedded_organic_speck = !nb_is_linear
            && a1x <= 4.2
            && !seg.regions[r].is_thin
            && comp >= 0.28
            && !touches_border[nb]
            && nb_area_1x <= 12_000.0
            && (adj[r].len() == 1 || sfrac_best >= 0.60)
            && mean_b <= 0.50
            && de <= 42.0
            && rgb_c < 175.0
            && !is_dark_ink_on_light_panel;

        // Scientific Structure Protection Guards!
        // 1. High-contrast compact pores such as trabecular bone pores.
        if !is_embedded_organic_speck && comp >= 0.48 && de > cfg.pore_de_protect && a1x >= 2.2 {
            stats.pores_protected += 1;
            continue;
        }
        // 2. High-contrast distinct compact spheres/vesicles
        if !is_embedded_organic_speck && comp >= 0.56 && de > cfg.sphere_de_protect && a1x >= 3.0 {
            stats.pores_protected += 1;
            continue;
        }
        // 3. High-contrast thin vessels/membranes
        if !is_embedded_organic_speck && is_thin[r] && de > cfg.vessel_de_protect && a1x >= 3.0 {
            stats.vessels_protected += 1;
            continue;
        }
        // 4. V34.1 Tiny high-contrast punctuation/glyphs/hyphens/accents guard!
        //    Prevents absorbing `-`, `,`, `κ`, `ú`/`ó` accents or dark arrow ticks as "dust".
        if a1x >= 2.5 && (rgb_c >= 65.0 || de >= 16.0) && !is_embedded_organic_speck {
            stats.pores_protected += 1;
            continue;
        }

        let ok_micro = if nb_is_linear {
            a1x <= cfg.grad_absorb_area_1x && de <= cfg.grad_absorb_de && mean_b <= cfg.micro_b_max
        } else {
            let ok_weak = de <= cfg.micro_de_max && mean_b <= cfg.micro_b_max && rgb_c < 65.0;
            let ok_dust = a1x <= cfg.dust_area_1x && de <= cfg.dust_de_max.min(15.0) && rgb_c < 55.0;
            ok_weak || ok_dust || is_embedded_organic_speck
        };
        if ok_micro {
            merge_into(
                nb,
                r,
                &mut alive,
                &mut area,
                &mut perim,
                &mut sum_rgb,
                &mut lab,
                &mut touches_border,
                &mut is_thin,
                &mut adj,
                &mut parent,
                &mut ver,
            );
            stats.micro_absorbed += 1;
            if nb_is_linear {
                stats.grad_specks_absorbed += 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 2: Hierarchical Perceptual RAG Merging (ΔE + Saliency + MDL)
    // -------------------------------------------------------------------------
    let eval_pair = |u: usize,
                     v: usize,
                     es: EdgeStats,
                     area: &[usize],
                     perim: &[usize],
                     lab: &[Lab],
                     is_radial: &[bool],
                     is_linear: &[bool],
                     is_thin: &[bool]|
     -> Option<(f64, usize, usize)> {
        if is_radial[u] || is_radial[v] || (is_linear[u] && is_linear[v]) {
            return None;
        }
        let (dst, src) = if is_linear[u] {
            (u, v)
        } else if is_linear[v] {
            (v, u)
        } else if area[u] >= area[v] {
            (u, v)
        } else {
            (v, u)
        };
        let a_min_1x = (area[src] as f64) / s2;
        if a_min_1x > cfg.rag_max_area_1x {
            return None;
        }
        let mean_b = es.sum_b / (es.shared_len.max(1) as f64);
        if mean_b > cfg.rag_b_max {
            return None;
        }
        let de = delta_e(lab[dst], lab[src]) as f64;
        if is_linear[dst] {
            if a_min_1x > cfg.grad_absorb_area_1x || de > cfg.grad_absorb_de {
                return None;
            }
        } else if de > cfg.rag_de_hard_max {
            return None;
        }
        // Protect high-contrast compact pores, thin vessels & dark glyphs/diacritics!
        let comp_s = compactness(area[src], perim[src]);
        if comp_s >= 0.50 && de > cfg.pore_de_protect * 0.65 && a_min_1x >= 4.0 {
            return None;
        }
        if is_thin[src] && de > cfg.vessel_de_protect * 0.55 && a_min_1x >= 2.5 {
            return None;
        }
        if a_min_1x >= 2.5 && de >= 13.0 {
            return None;
        }
        let mdl_bonus = if a_min_1x < cfg.micro_area_1x * 2.5 {
            cfg.mdl_lambda * (1.0 - a_min_1x / (cfg.micro_area_1x * 2.5)).max(0.0)
        } else {
            0.0
        };
        let cost = de + cfg.saliency_weight * mean_b * 10.0 - mdl_bonus;
        if cost <= cfg.rag_cost_thresh {
            Some((cost, dst, src))
        } else {
            None
        }
    };

    let mut heap: BinaryHeap<HeapMerge> = BinaryHeap::new();
    for u in 0..n {
        if !alive[u] {
            continue;
        }
        for (&v, &es) in &adj[u] {
            if v <= u || !alive[v] {
                continue;
            }
            if let Some((cost, dst, src)) =
                eval_pair(u, v, es, &area, &perim, &lab, &is_radial, &is_linear, &is_thin)
            {
                let (ka, kb) = pair_key(dst, src);
                heap.push(HeapMerge { cost, u: ka, v: kb, ver_u: ver[ka], ver_v: ver[kb] });
            }
        }
    }

    while let Some(item) = heap.pop() {
        if !alive[item.u] || !alive[item.v] || ver[item.u] != item.ver_u || ver[item.v] != item.ver_v {
            continue;
        }
        let Some(&es) = adj[item.u].get(&item.v) else {
            continue;
        };
        let Some((_cur_cost, dst, src)) =
            eval_pair(item.u, item.v, es, &area, &perim, &lab, &is_radial, &is_linear, &is_thin)
        else {
            continue;
        };
        let dst_was_lin = is_linear[dst];
        merge_into(
            dst,
            src,
            &mut alive,
            &mut area,
            &mut perim,
            &mut sum_rgb,
            &mut lab,
            &mut touches_border,
            &mut is_thin,
            &mut adj,
            &mut parent,
            &mut ver,
        );
        stats.rag_merged += 1;
        if dst_was_lin {
            stats.grad_specks_absorbed += 1;
        }
        let nbrs: Vec<(usize, EdgeStats)> = adj[dst].iter().map(|(&k, &v)| (k, v)).collect();
        for (nb, e_dn) in nbrs {
            if !alive[nb] {
                continue;
            }
            if let Some((ncost, ndst, nsrc)) =
                eval_pair(dst, nb, e_dn, &area, &perim, &lab, &is_radial, &is_linear, &is_thin)
            {
                let (ka, kb) = pair_key(ndst, nsrc);
                heap.push(HeapMerge { cost: ncost, u: ka, v: kb, ver_u: ver[ka], ver_v: ver[kb] });
            }
        }
    }

    // Apply unioned labels + recompute region RGBs cleanly (preserving Linear/Radial paints!)
    let total_merged = stats.micro_absorbed + stats.rag_merged;
    if total_merged > 0 {
        for lbl in &mut seg.labels {
            let r = find_root(&mut parent, *lbl as usize);
            *lbl = r as i32;
        }
        // Update solid region mean/paint RGB from area-weighted union (never mutate Radial/Linear!)
        for r in 0..n {
            if alive[r] && area[r] > 0 {
                let a_f = area[r] as f64;
                let rgb = Rgb {
                    r: (sum_rgb[r][0] / a_f).round().clamp(0.0, 255.0) as u8,
                    g: (sum_rgb[r][1] / a_f).round().clamp(0.0, 255.0) as u8,
                    b: (sum_rgb[r][2] / a_f).round().clamp(0.0, 255.0) as u8,
                };
                seg.regions[r].area = area[r];
                seg.regions[r].mean_rgb = rgb;
                if matches!(seg.regions[r].paint, Paint::Solid(_)) {
                    seg.regions[r].paint = Paint::Solid(rgb);
                }
            }
        }
        recompact_and_merge_same_color(seg, pkt);
    }

    // Stage 3: Topology-preserving soft-boundary smoothing (shaves remaining fractal teeth!)
    if cfg.smooth_sweeps > 0 {
        smooth_soft_label_boundaries(seg, pkt, cfg.smooth_sweeps, cfg.smooth_b_lim, None);
    }

    stats.regions_after = seg.regions.len();
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_bin::Config;
    use crate::segment::RegionInfo;

    fn mk_pkt(w1x: usize, h1x: usize, boundary_val: f32) -> InputPacket {
        let scale = 2;
        let w2 = w1x * scale;
        let h2 = h1x * scale;
        InputPacket {
            w1x,
            h1x,
            scale,
            w2,
            h2,
            config: Config {
                color_merge_lab: 6.0,
                barrier_weight: 2.0,
                min_region_area: 2.0,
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
            clean_rgb: vec![235; w2 * h2 * 3],
            orig_rgb: vec![235; w2 * h2 * 3],
            boundary: vec![boundary_val; w2 * h2],
            thin: vec![0.0; w2 * h2],
        }
    }

    #[test]
    fn test_v29_absorbs_low_contrast_micro_specks_protects_high_contrast_pore() {
        let (w1x, h1x, scale) = (32, 32, 2);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut labels = vec![0i32; w2 * h2];
        // Region 1: faint low-contrast micro-speck (3x3 1x = 36 2x px, ΔE ≈ 4)
        for y in 6..12 {
            for x in 6..12 {
                labels[y * w2 + x] = 1;
            }
        }
        // Region 2: high-contrast dark compact pore (4x4 1x = 64 2x px = 16 1x px <= micro_area_1x=24, ΔE ≈ 70)
        for y in 36..44 {
            for x in 36..44 {
                labels[y * w2 + x] = 2;
            }
        }
        let mut seg = SegmentationResult {
            w2,
            h2,
            labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - 36 - 64, paint: Paint::Solid(Rgb { r: 240, g: 225, b: 220 }), mean_rgb: Rgb { r: 240, g: 225, b: 220 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: 36, paint: Paint::Solid(Rgb { r: 232, g: 218, b: 214 }), mean_rgb: Rgb { r: 232, g: 218, b: 214 }, is_thin: false, touches_border: false, bbox: [6, 6, 12, 12] },
                RegionInfo { id: 2, area: 64, paint: Paint::Solid(Rgb { r: 100, g: 50, b: 30 }), mean_rgb: Rgb { r: 100, g: 50, b: 30 }, is_thin: false, touches_border: false, bbox: [36, 36, 44, 44] },
            ],
            bg_color: Rgb { r: 240, g: 225, b: 220 },
            stats_initial_regions: 3,
            stats_after_rag: 3,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        let pkt = mk_pkt(w1x, h1x, 0.08);
        let lut = LabLut::new();
        let st = perceptual_shape_abstract(&mut seg, &pkt, &lut, V29Mode::B);
        assert!(st.micro_absorbed >= 1, "Low-contrast micro-speck must be absorbed!");
        assert!(st.pores_protected >= 1, "High-contrast dark pore must be protected!");
        assert_eq!(seg.regions.len(), 2, "Should leave background + dark pore (2 regions)!");
    }

    #[test]
    fn test_v29_never_merges_translucent_radial_sphere() {
        let (w1x, h1x, scale) = (32, 32, 2);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut labels = vec![0i32; w2 * h2];
        for y in 20..36 {
            for x in 20..36 {
                labels[y * w2 + x] = 1;
            }
        }
        let rad_paint = Paint::RadialGradient {
            cx: 14.0, cy: 14.0, fx: 13.0, fy: 14.0, r: 6.0, sy: 1.0, angle_deg: 0.0,
            stops: vec![
                crate::segment::GradientStop { offset: 0.0, color: Rgb { r: 127, g: 181, b: 222 } },
                crate::segment::GradientStop { offset: 1.0, color: Rgb { r: 108, g: 167, b: 205 } },
            ],
        };
        let mut seg = SegmentationResult {
            w2,
            h2,
            labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - 256, paint: Paint::Solid(Rgb { r: 112, g: 167, b: 221 }), mean_rgb: Rgb { r: 112, g: 167, b: 221 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: 256, paint: rad_paint, mean_rgb: Rgb { r: 118, g: 174, b: 214 }, is_thin: false, touches_border: false, bbox: [20, 20, 36, 36] },
            ],
            bg_color: Rgb { r: 112, g: 167, b: 221 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 1,
        };
        let pkt = mk_pkt(w1x, h1x, 0.05);
        let lut = LabLut::new();
        let st = perceptual_shape_abstract(&mut seg, &pkt, &lut, V29Mode::C);
        assert!(st.radial_protected == 1);
        assert_eq!(seg.regions.len(), 2, "Translucent radial sphere MUST survive V29C!");
        assert!(seg.regions.iter().any(|r| matches!(r.paint, Paint::RadialGradient { .. })));
    }

    #[test]
    fn test_v341_protects_tiny_high_contrast_hyphen_and_comma() {
        let (w1x, h1x, scale) = (32, 32, 2);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut labels = vec![0i32; w2 * h2];
        // Tiny dark hyphen: 4x1 in 1x = 8x2 in 2x = 16 px2 = 4.0 1x px2 (below dust_area_1x=11.0!)
        for y in 20..22 {
            for x in 20..28 {
                labels[y * w2 + x] = 1;
            }
        }
        let mut seg = SegmentationResult {
            w2,
            h2,
            labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - 16, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: 16, paint: Paint::Solid(Rgb { r: 90, g: 90, b: 90 }), mean_rgb: Rgb { r: 90, g: 90, b: 90 }, is_thin: true, touches_border: false, bbox: [20, 20, 28, 22] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        let pkt = mk_pkt(w1x, h1x, 0.25);
        let lut = LabLut::new();
        let st = perceptual_shape_abstract(&mut seg, &pkt, &lut, V29Mode::C);
        assert_eq!(st.micro_absorbed, 0, "Dark hyphen/punctuation must NEVER be absorbed!");
        assert_eq!(seg.regions.len(), 2);
    }

    #[test]
    fn test_v37b_absorbs_embedded_cell_micro_speck_preserves_bone_pore_and_panel_ink() {
        let (w1x, h1x, scale) = (64, 64, 2);
        let (w2, h2) = (w1x * scale, h1x * scale);
        let mut labels = vec![0i32; w2 * h2];
        // Region 1: non-canvas pale lilac cell (40x40 1x = 1600 px^2)
        for y in 20..100 {
            for x in 20..100 {
                labels[y * w2 + x] = 1;
            }
        }
        // Region 2: tiny embedded chromatic micro-speck inside cell (2x2 1x = 16 2x px = 4.0 1x px^2, dE ~ 33)
        for y in 40..44 {
            for x in 40..44 {
                labels[y * w2 + x] = 2;
            }
        }
        // Region 3: real trabecular bone pore inside cell (3x3 1x = 36 2x px = 9.0 1x px^2, dE ~ 55)
        for y in 70..76 {
            for x in 70..76 {
                labels[y * w2 + x] = 3;
            }
        }
        let mut seg = SegmentationResult {
            w2,
            h2,
            labels,
            regions: vec![
                RegionInfo { id: 0, area: w2 * h2 - 6400, paint: Paint::Solid(Rgb { r: 255, g: 255, b: 255 }), mean_rgb: Rgb { r: 255, g: 255, b: 255 }, is_thin: false, touches_border: true, bbox: [0, 0, w2, h2] },
                RegionInfo { id: 1, area: 6400 - 16 - 36, paint: Paint::Solid(Rgb { r: 241, g: 227, b: 235 }), mean_rgb: Rgb { r: 241, g: 227, b: 235 }, is_thin: false, touches_border: false, bbox: [20, 20, 100, 100] },
                RegionInfo { id: 2, area: 16, paint: Paint::Solid(Rgb { r: 182, g: 132, b: 138 }), mean_rgb: Rgb { r: 182, g: 132, b: 138 }, is_thin: false, touches_border: false, bbox: [40, 40, 44, 44] },
                RegionInfo { id: 3, area: 36, paint: Paint::Solid(Rgb { r: 140, g: 75, b: 48 }), mean_rgb: Rgb { r: 140, g: 75, b: 48 }, is_thin: false, touches_border: false, bbox: [70, 70, 76, 76] },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 4,
            stats_after_rag: 4,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        let pkt = mk_pkt(w1x, h1x, 0.25);
        let lut = LabLut::new();
        let st = perceptual_shape_abstract(&mut seg, &pkt, &lut, V29Mode::C);
        assert_eq!(st.micro_absorbed, 1, "Tiny embedded cell chromatic speck must be absorbed!");
        assert!(st.pores_protected >= 1, "9 px^2 trabecular bone pore must stay protected!");
        assert_eq!(seg.regions.len(), 3, "Expected canvas + cell + bone pore (3 regions)!");
    }
}
