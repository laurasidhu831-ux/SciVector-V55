//! V2 Barrier-constrained RAG segmentation with faint-pastel protection +
//! multi-pass AA fringe unmixing + residual micro-facet cleanup +
//! pre-quantization linear/radial gradient solver +
//! tiered perceptual palette consolidation & topological same-color fusion.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use crate::color::{delta_e, Lab, LabLut, Rgb};
use crate::io_bin::InputPacket;

/// Deterministic compact map backed by a sorted Vec for small degrees (<= 48)
/// and spilling to BTreeMap for hub regions. Halves+ heap usage and eliminates
/// millions of tiny BTreeMap node allocations during Pass 1-3 RAG merging.
#[derive(Clone)]
enum FastMap<V> {
    Small(Vec<(u32, V)>),
    Large(BTreeMap<u32, V>),
}

impl<V: Copy + Default> FastMap<V> {
    const SPILL_LEN: usize = 48;

    #[inline]
    fn new() -> Self {
        FastMap::Small(Vec::new())
    }

    #[inline]
    fn get(&self, key: u32) -> Option<&V> {
        match self {
            FastMap::Small(vec) => {
                if vec.len() <= 12 {
                    vec.iter().find(|&&(k, _)| k == key).map(|(_, v)| v)
                } else {
                    vec.binary_search_by_key(&key, |&(k, _)| k).ok().map(|i| &vec[i].1)
                }
            }
            FastMap::Large(map) => map.get(&key),
        }
    }

    #[inline]
    fn get_mut_or_insert_default(&mut self, key: u32) -> &mut V {
        let should_spill = match self {
            FastMap::Small(vec) => {
                vec.len() >= Self::SPILL_LEN
                    && vec.binary_search_by_key(&key, |&(k, _)| k).is_err()
            }
            FastMap::Large(_) => false,
        };
        if should_spill {
            if let FastMap::Small(vec) = self {
                let mut map = BTreeMap::new();
                for (k, v) in vec.drain(..) {
                    map.insert(k, v);
                }
                *self = FastMap::Large(map);
            }
        }
        match self {
            FastMap::Small(vec) => match vec.binary_search_by_key(&key, |&(k, _)| k) {
                Ok(i) => &mut vec[i].1,
                Err(pos) => {
                    vec.insert(pos, (key, V::default()));
                    &mut vec[pos].1
                }
            },
            FastMap::Large(map) => map.entry(key).or_default(),
        }
    }

    #[inline]
    fn remove(&mut self, key: u32) {
        match self {
            FastMap::Small(vec) => {
                if let Ok(i) = vec.binary_search_by_key(&key, |&(k, _)| k) {
                    vec.remove(i);
                }
            }
            FastMap::Large(map) => {
                map.remove(&key);
            }
        }
    }

    #[inline]
    fn take_into_vec(&mut self, out: &mut Vec<(u32, V)>) {
        out.clear();
        match self {
            FastMap::Small(vec) => {
                std::mem::swap(vec, out);
            }
            FastMap::Large(map) => {
                let old = std::mem::take(map);
                out.reserve(old.len());
                for (k, v) in old {
                    out.push((k, v));
                }
            }
        }
    }

    #[inline]
    fn for_each<F: FnMut(u32, V)>(&self, mut f: F) {
        match self {
            FastMap::Small(vec) => {
                for &(k, v) in vec {
                    f(k, v);
                }
            }
            FastMap::Large(map) => {
                for (&k, &v) in map {
                    f(k, v);
                }
            }
        }
    }

}

/// Bit-exact direct-mapped RGB -> Lab cache (16,384 entries, ~256 KB).
/// Eliminates redundant cbrt()/matrix work on flat scientific illustration fills.
struct LabCache {
    keys: Vec<u32>,
    vals: Vec<Lab>,
}

impl LabCache {
    const MASK: usize = 16383;

    fn new() -> Self {
        Self {
            keys: vec![u32::MAX; Self::MASK + 1],
            vals: vec![Lab::default(); Self::MASK + 1],
        }
    }

    #[inline]
    fn rgb_to_lab(&mut self, lut: &LabLut, r: u8, g: u8, b: u8) -> Lab {
        let key = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        let slot = ((key.wrapping_mul(0x9E37_79B1)) >> 18) as usize & Self::MASK;
        if self.keys[slot] == key {
            return self.vals[slot];
        }
        let lab = lut.rgb_to_lab(r, g, b);
        self.keys[slot] = key;
        self.vals[slot] = lab;
        lab
    }
}

/// Reusable scratch buffers for zero-allocation `fit_1d_stops` & `try_fit_gradient_ex`.
struct FitScratch {
    ts: Vec<f32>,
    rs: Vec<f32>,
    gs: Vec<f32>,
    bs: Vec<f32>,
    counts: [usize; 24],
    offsets: [usize; 25],
    cursor: [usize; 24],
}

impl FitScratch {
    fn new() -> Self {
        Self {
            ts: Vec::with_capacity(4096),
            rs: Vec::with_capacity(4096),
            gs: Vec::with_capacity(4096),
            bs: Vec::with_capacity(4096),
            counts: [0; 24],
            offsets: [0; 25],
            cursor: [0; 24],
        }
    }
}

#[inline]
fn solve_nxn_3rhs(
    mut a: [[f64; 8]; 8],
    mut br: [f64; 8],
    mut bg: [f64; 8],
    mut bb: [f64; 8],
    n: usize,
) -> Option<([f64; 8], [f64; 8], [f64; 8])> {
    for col in 0..n {
        let mut piv = col;
        let mut piv_abs = a[col][col].abs();
        for r in (col + 1)..n {
            let v = a[r][col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv = r;
            }
        }
        if piv_abs < 1e-10 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            br.swap(col, piv);
            bg.swap(col, piv);
            bb.swap(col, piv);
        }
        let inv_diag = 1.0 / a[col][col];
        for j in col..n {
            a[col][j] *= inv_diag;
        }
        br[col] *= inv_diag;
        bg[col] *= inv_diag;
        bb[col] *= inv_diag;
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                if f.abs() > 1e-15 {
                    for j in col..n {
                        a[r][j] -= f * a[col][j];
                    }
                    br[r] -= f * br[col];
                    bg[r] -= f * bg[col];
                    bb[r] -= f * bb[col];
                }
            }
        }
    }
    Some((br, bg, bb))
}


#[derive(Clone, Debug)]
pub struct GradientStop {
    pub offset: f32, // 0.0..=1.0
    pub color: Rgb,
}

#[derive(Clone, Debug)]
pub enum Paint {
    Solid(Rgb),
    LinearGradient {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        stops: Vec<GradientStop>,
    },
    RadialGradient {
        cx: f32,
        cy: f32,
        fx: f32,
        fy: f32,
        r: f32,
        sy: f32,        // 1.0 = circular; != 1.0 = elliptical scale around (cx, cy)
        angle_deg: f32, // 0.0 = axis-aligned; != 0.0 = rotated elliptical gradientTransform
        stops: Vec<GradientStop>,
    },
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct RegionInfo {
    pub id: usize,
    pub area: usize,
    pub paint: Paint,
    pub mean_rgb: Rgb,
    pub is_thin: bool,
    pub touches_border: bool,
    pub bbox: [usize; 4], // x0, y0, x1, y1 (inclusive-exclusive in 2x)
}

#[allow(dead_code)]
pub struct SegmentationResult {
    pub w2: usize,
    pub h2: usize,
    pub labels: Vec<i32>, // compacted 0..num_regions
    pub regions: Vec<RegionInfo>,
    pub bg_color: Rgb,
    pub stats_initial_regions: usize,
    pub stats_after_rag: usize,
    pub stats_linear_grads: usize,
    pub stats_radial_grads: usize,
}

#[derive(Clone)]
struct RawRegion {
    alive: bool,
    area: usize,
    sum_r: f64,
    sum_g: f64,
    sum_b: f64,
    sum_orig_r: f64,
    sum_orig_g: f64,
    sum_orig_b: f64,
    sum_thin: f64,
    touches_border: bool,
    version: u32,
    mean_lab: Lab,
}

impl RawRegion {
    #[inline]
    fn update_lab(&mut self, lut: &LabLut) {
        let inv = 1.0 / (self.area.max(1) as f64);
        self.mean_lab = lut.rgb_f32_to_lab(
            (self.sum_r * inv) as f32,
            (self.sum_g * inv) as f32,
            (self.sum_b * inv) as f32,
        );
    }

    #[inline]
    fn is_thin(&self) -> bool {
        (self.sum_thin / (self.area.max(1) as f64)) > 0.38
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    cost: f32,
    u: u32,
    v: u32,
    ver_u: u32,
    ver_v: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Deterministic min-heap ordering: lowest cost first, breaking exact ties
        // by canonical vertex IDs and versions so heap pop order never depends on history.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.ver_u.cmp(&self.ver_u))
            .then_with(|| other.ver_v.cmp(&self.ver_v))
    }
}

struct Dsu {
    parent: Vec<usize>,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) -> usize {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
        ra
    }
}

#[inline]
fn lab_chroma(c: Lab) -> f32 {
    (c.a * c.a + c.b * c.b).sqrt()
}

fn edge_merge_cost(
    ru: &RawRegion,
    rv: &RawRegion,
    shared_len: u32,
    sum_barrier: f32,
    barrier_weight: f32,
) -> f32 {
    let de = delta_e(ru.mean_lab, rv.mean_lab);
    let mean_b = sum_barrier / (shared_len.max(1) as f32);
    let min_area = ru.area.min(rv.area) as f32;
    let size_factor = (min_area / (min_area + 48.0)).powf(0.25);

    // Large-region faint-pastel container protection:
    // Prevents faint rounded pills/cards (dE 3.5-12 against white/pastel canvas)
    // and large areas of subtle shading such as cytoplasm gradients.
    // from over-merging, WITHOUT freezing small/narrow zero-barrier JPEG ringing halos!
    let large_pastel_guard = if min_area >= 220.0
        && shared_len >= 16
        && de >= 3.5
        && (mean_b >= 0.20 || min_area >= 3000.0 || (min_area >= 480.0 && de >= 5.2))
    {
        1.0 + 1.05 * ((min_area / 220.0).ln().clamp(0.0, 2.8))
    } else {
        1.0
    };

    // V38: Hard-protect large distinct pale pastel panels (e.g. blush #fdf1f1 vs pure-white
    // outer canvas #ffffff) from collapsing across narrow/low-barrier gaps into one giant
    // hybrid background region whose radial gradient then slices diagonally across corners!
    let cu = lab_chroma(ru.mean_lab);
    let cv = lab_chroma(rv.mean_lab);
    if min_area >= 2000.0
        && ru.mean_lab.l > 91.0
        && rv.mean_lab.l > 91.0
        && (cu - cv).abs() >= 2.5
        && de >= 3.8
        && (mean_b >= 0.08 || (ru.mean_lab.l.max(rv.mean_lab.l) >= 98.5 && (cu - cv).abs() >= 3.0))
    {
        return 1e6;
    }

    let thin_u = ru.is_thin();
    let thin_v = rv.is_thin();
    // When BOTH regions are thin strokes of SIMILAR color (de < 14), suppress the boundary
    // barrier so shallow-diagonal thin lines stay 1 continuous stroke; NEVER grant this
    // discount for large color jumps (de >= 14), which otherwise makes light-gray AA fringes
    // merge into black text letters instead of the white background!
    let same_stroke_pair = thin_u && thin_v && de < 14.0;
    let barrier_mult = if same_stroke_pair {
        1.0 + 0.20 * mean_b
    } else {
        1.0 + barrier_weight * mean_b
    };
    let thin_pen = if thin_u != thin_v {
        3.2
    } else if same_stroke_pair {
        0.78
    } else {
        1.0
    };
    de * barrier_mult * size_factor * thin_pen * large_pastel_guard
}

/// Re-compact `seg.labels` and union every 4-connected adjacent pair of Solid regions
/// that share the exact same `Rgb` fill color. Recomputes exact `seg.regions`.
pub fn recompact_and_merge_same_color(seg: &mut SegmentationResult, pkt: &InputPacket) {
    let w = seg.w2;
    let h = seg.h2;
    let num_r = seg.regions.len();
    if num_r == 0 {
        return;
    }

    let mut dsu = Dsu::new(num_r);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = seg.labels[idx] as usize;
            if x + 1 < w {
                let b = seg.labels[idx + 1] as usize;
                if a != b {
                    if let (Paint::Solid(ca), Paint::Solid(cb)) =
                        (&seg.regions[a].paint, &seg.regions[b].paint)
                    {
                        if ca == cb {
                            dsu.union(a, b);
                        }
                    }
                }
            }
            if y + 1 < h {
                let b = seg.labels[idx + w] as usize;
                if a != b {
                    if let (Paint::Solid(ca), Paint::Solid(cb)) =
                        (&seg.regions[a].paint, &seg.regions[b].paint)
                    {
                        if ca == cb {
                            dsu.union(a, b);
                        }
                    }
                }
            }
        }
    }

    let mut root_to_new = vec![-1i32; num_r];
    let mut new_roots: Vec<usize> = Vec::new();
    for lbl in &mut seg.labels {
        let r = dsu.find(*lbl as usize);
        if root_to_new[r] < 0 {
            root_to_new[r] = new_roots.len() as i32;
            new_roots.push(r);
        }
        *lbl = root_to_new[r];
    }

    let new_count = new_roots.len();
    let mut areas = vec![0usize; new_count];
    let mut sth = vec![0.0f64; new_count];
    let mut tborder = vec![false; new_count];
    let mut bboxes = vec![[w, h, 0usize, 0usize]; new_count];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let nr = seg.labels[idx] as usize;
            areas[nr] += 1;
            sth[nr] += pkt.thin[idx] as f64;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                tborder[nr] = true;
            }
            let bb = &mut bboxes[nr];
            if x < bb[0] { bb[0] = x; }
            if y < bb[1] { bb[1] = y; }
            if x + 1 > bb[2] { bb[2] = x + 1; }
            if y + 1 > bb[3] { bb[3] = y + 1; }
        }
    }

    let mut new_regions = Vec::with_capacity(new_count);
    for (nr, &old_root) in new_roots.iter().enumerate() {
        let old = &seg.regions[old_root];
        let inv = 1.0 / (areas[nr].max(1) as f64);
        new_regions.push(RegionInfo {
            id: nr,
            area: areas[nr],
            paint: old.paint.clone(),
            mean_rgb: old.mean_rgb,
            is_thin: (sth[nr] * inv) > 0.38,
            touches_border: tborder[nr],
            bbox: bboxes[nr],
        });
    }
    seg.regions = new_regions;
}

/// Split `labels` into strict 4-connected components (each region ID is a single connected blob).
fn relabel_connected_components(labels: &mut [i32], w: usize, h: usize) -> usize {
    let n = w * h;
    let mut cc = vec![-1i32; n];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(1024);
    let mut next_id = 0i32;

    for start in 0..n {
        if cc[start] >= 0 {
            continue;
        }
        let orig = labels[start];
        cc[start] = next_id;
        q.clear();
        q.push_back(start);
        while let Some(idx) = q.pop_front() {
            let x = idx % w;
            let y = idx / w;
            if x > 0 && cc[idx - 1] < 0 && labels[idx - 1] == orig {
                cc[idx - 1] = next_id;
                q.push_back(idx - 1);
            }
            if x + 1 < w && cc[idx + 1] < 0 && labels[idx + 1] == orig {
                cc[idx + 1] = next_id;
                q.push_back(idx + 1);
            }
            if y > 0 && cc[idx - w] < 0 && labels[idx - w] == orig {
                cc[idx - w] = next_id;
                q.push_back(idx - w);
            }
            if y + 1 < h && cc[idx + w] < 0 && labels[idx + w] == orig {
                cc[idx + w] = next_id;
                q.push_back(idx + w);
            }
        }
        next_id += 1;
    }
    labels.copy_from_slice(&cc);
    next_id as usize
}

#[allow(dead_code)]
pub fn segment_image(pkt: &InputPacket) -> SegmentationResult {
    segment_image_with_v42a(pkt, crate::v42a_rag::V42aFlags::default()).0
}

pub fn segment_image_with_v42a(
    pkt: &InputPacket,
    v42a: crate::v42a_rag::V42aFlags,
) -> (SegmentationResult, crate::v42a_rag::V42aStats) {
    let mut v49_stats = crate::v49_object::V49Stats::default();
    segment_image_with_v49(pkt, v42a, crate::v49_object::V49Flags::default(), &mut v49_stats)
}

pub fn segment_image_with_v49(
    pkt: &InputPacket,
    v42a: crate::v42a_rag::V42aFlags,
    v49: crate::v49_object::V49Flags,
    v49_stats: &mut crate::v49_object::V49Stats,
) -> (SegmentationResult, crate::v42a_rag::V42aStats) {
    let mut v42a_stats = crate::v42a_rag::V42aStats::default();
    let seg_focal_lim = v49.max_focal_ratio(0.85);
    let lut = LabLut::new();
    let w = pkt.w2;
    let h = pkt.h2;
    let n = w * h;

    // Precompute Lab for clean_rgb
    let mut lab_cache = LabCache::new();
    let mut pix_lab = vec![Lab::default(); n];
    for i in 0..n {
        let c = i * 3;
        pix_lab[i] = lab_cache.rgb_to_lab(&lut, pkt.clean_rgb[c], pkt.clean_rgb[c + 1], pkt.clean_rgb[c + 2]);
    }

    // Pass 1: Seed-anchored 4-connected initial atomic regions respecting hard edge & thin barriers.
    let mut labels = vec![-1i32; n];
    let mut regions: Vec<RawRegion> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(2048);

    let init_de = (pkt.config.color_merge_lab * 0.42).clamp(2.8, 5.5);
    let init_step_de = (pkt.config.color_merge_lab * 0.30).clamp(2.2, 4.2);

    for start in 0..n {
        if labels[start] >= 0 {
            continue;
        }
        let rid = regions.len() as i32;
        let seed_lab = pix_lab[start];
        let seed_thin = pkt.thin[start] > 0.50;
        let mut reg = RawRegion {
            alive: true,
            area: 0,
            sum_r: 0.0,
            sum_g: 0.0,
            sum_b: 0.0,
            sum_orig_r: 0.0,
            sum_orig_g: 0.0,
            sum_orig_b: 0.0,
            sum_thin: 0.0,
            touches_border: false,
            version: 0,
            mean_lab: seed_lab,
        };

        labels[start] = rid;
        queue.clear();
        queue.push_back(start);

        while let Some(idx) = queue.pop_front() {
            let x = idx % w;
            let y = idx / w;
            let c = idx * 3;
            reg.area += 1;
            reg.sum_r += pkt.clean_rgb[c] as f64;
            reg.sum_g += pkt.clean_rgb[c + 1] as f64;
            reg.sum_b += pkt.clean_rgb[c + 2] as f64;
            reg.sum_orig_r += pkt.orig_rgb[c] as f64;
            reg.sum_orig_g += pkt.orig_rgb[c + 1] as f64;
            reg.sum_orig_b += pkt.orig_rgb[c + 2] as f64;
            reg.sum_thin += pkt.thin[idx] as f64;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                reg.touches_border = true;
            }

            let cur_lab = pix_lab[idx];
            let cur_b = pkt.boundary[idx];

            let mut try_nbr = |nx: usize, ny: usize| {
                let nidx = ny * w + nx;
                if labels[nidx] >= 0 {
                    return;
                }
                let n_thin = pkt.thin[nidx] > 0.50;
                let n_lab = pix_lab[nidx];
                let step_de = delta_e(cur_lab, n_lab);
                if n_thin != seed_thin && step_de > 3.5 {
                    return;
                }
                let b_max = cur_b.max(pkt.boundary[nidx]);
                if (b_max > 0.52 && step_de > 2.0) || (b_max > 0.68 && step_de > 0.75) {
                    return;
                }
                // Protect distinct flat pale pastel background panels (e.g. #f1f9fe pale blue,
                // #fef4f5 pale pink vs #ffffff white, L > 92.5 on both sides, low edge barrier)
                // from being swallowed into one averaged canvas backdrop during Pass 1 flood-fill,
                // WITHOUT ever splitting high-contrast ink / thin-stroke anti-aliasing fringes!
                let flat_pastel = !seed_thin
                    && !n_thin
                    && b_max < 0.18
                    && seed_lab.l > 92.5
                    && n_lab.l > 92.5;
                let eff_step_de = if flat_pastel { init_step_de.min(2.6) } else { init_step_de };
                let eff_init_de = if flat_pastel { init_de.min(3.4) } else { init_de };
                if step_de > eff_step_de {
                    return;
                }
                if delta_e(seed_lab, n_lab) > eff_init_de {
                    return;
                }
                if flat_pastel && (lab_chroma(seed_lab) - lab_chroma(n_lab)).abs() > 2.2 {
                    return;
                }
                labels[nidx] = rid;
                queue.push_back(nidx);
            };

            if x > 0 { try_nbr(x - 1, y); }
            if x + 1 < w { try_nbr(x + 1, y); }
            if y > 0 { try_nbr(x, y - 1); }
            if y + 1 < h { try_nbr(x, y + 1); }
        }

        reg.update_lab(&lut);
        regions.push(reg);
    }

    let stats_initial_regions = regions.len();
    // Free Pass 1 scratch buffers immediately (saves ~150-200 MB on large 2x images!)
    drop(pix_lab);
    drop(queue);

    // Build Region Adjacency Graph with compact FastMap (sorted Vec spilling to BTreeMap > 48)
    let mut adj: Vec<FastMap<(u32, f32)>> = vec![FastMap::new(); regions.len()];
    let mut add_crack = |a: usize, b: usize, bv: f32| {
        if a == b {
            return;
        }
        let e1 = adj[a].get_mut_or_insert_default(b as u32);
        e1.0 += 1;
        e1.1 += bv;
        let e2 = adj[b].get_mut_or_insert_default(a as u32);
        e2.0 += 1;
        e2.1 += bv;
    };

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = labels[idx] as usize;
            let ba = pkt.boundary[idx];
            if x + 1 < w {
                let b = labels[idx + 1] as usize;
                if a != b {
                    add_crack(a, b, ba.max(pkt.boundary[idx + 1]));
                }
            }
            if y + 1 < h {
                let b = labels[idx + w] as usize;
                if a != b {
                    add_crack(a, b, ba.max(pkt.boundary[idx + w]));
                }
            }
        }
    }

    let mut dsu = Dsu::new(regions.len());

    let mut scratch_nbrs: Vec<(u32, (u32, f32))> = Vec::with_capacity(64);
    let mut scratch_changed: Vec<usize> = Vec::with_capacity(64);

    // Merge v into u in-place (zero RawRegion clone, reused scratch Vecs)
    let merge_regions = |u: usize,
                         v: usize,
                         regions: &mut Vec<RawRegion>,
                         adj: &mut Vec<FastMap<(u32, f32)>>,
                         dsu: &mut Dsu,
                         lut: &LabLut,
                         v_nbrs: &mut Vec<(u32, (u32, f32))>,
                         changed: &mut Vec<usize>|
     -> bool {
        dsu.union(u, v);
        let old_lab = regions[u].mean_lab;
        let rv_area = regions[v].area;
        let rv_sr = regions[v].sum_r;
        let rv_sg = regions[v].sum_g;
        let rv_sb = regions[v].sum_b;
        let rv_sor = regions[v].sum_orig_r;
        let rv_sog = regions[v].sum_orig_g;
        let rv_sob = regions[v].sum_orig_b;
        let rv_sthin = regions[v].sum_thin;
        let rv_tb = regions[v].touches_border;
        regions[v].alive = false;
        let ru = &mut regions[u];
        ru.area += rv_area;
        ru.sum_r += rv_sr;
        ru.sum_g += rv_sg;
        ru.sum_b += rv_sb;
        ru.sum_orig_r += rv_sor;
        ru.sum_orig_g += rv_sog;
        ru.sum_orig_b += rv_sob;
        ru.sum_thin += rv_sthin;
        ru.touches_border |= rv_tb;
        ru.update_lab(lut);
        let shifted = delta_e(old_lab, ru.mean_lab) >= 0.25;
        if shifted {
            ru.version += 1;
        }

        let u32_id = u as u32;
        let v32_id = v as u32;
        adj[u].remove(v32_id);
        adj[v].take_into_vec(v_nbrs);
        changed.clear();
        for &(nb32, (slen, sbar)) in v_nbrs.iter() {
            let nb = nb32 as usize;
            if nb == u || !regions[nb].alive {
                continue;
            }
            adj[nb].remove(v32_id);
            let e_u = adj[u].get_mut_or_insert_default(nb32);
            e_u.0 += slen;
            e_u.1 += sbar;
            let e_nb = adj[nb].get_mut_or_insert_default(u32_id);
            e_nb.0 += slen;
            e_nb.1 += sbar;
            changed.push(nb);
        }
        shifted
    };

    // Pass 2: Tiny aliasing speckle absorption (preserving thin lines and high-contrast micro-dots!)
    let min_area_px2 = (pkt.config.min_region_area * (pkt.scale * pkt.scale) as f32).max(4.0) as usize;
    let mut small_ids: Vec<u32> = (0..regions.len())
        .filter(|&i| regions[i].area < min_area_px2)
        .map(|i| i as u32)
        .collect();
    small_ids.sort_by_key(|&i| regions[i as usize].area);

    for rid in small_ids {
        let u = dsu.find(rid as usize);
        if !regions[u].alive || regions[u].area >= min_area_px2 {
            continue;
        }
        let is_thin = regions[u].is_thin();
        let u_lab = regions[u].mean_lab;
        let mut best_nb: Option<(usize, f32)> = None;
        adj[u].for_each(|nb32, (slen, sbar)| {
            let nb = nb32 as usize;
            if !regions[nb].alive {
                return;
            }
            let de = delta_e(u_lab, regions[nb].mean_lab);
            let mean_b = sbar / (slen.max(1) as f32);
            let score = de * (1.0 + 0.5 * mean_b);
            if best_nb.map_or(true, |(_, bs)| score < bs) {
                best_nb = Some((nb, score));
            }
        });
        if let Some((nb, score)) = best_nb {
            if (is_thin || regions[u].area >= 8) && score > 30.0 {
                continue;
            }
            let _ = merge_regions(
                nb,
                u,
                &mut regions,
                &mut adj,
                &mut dsu,
                &lut,
                &mut scratch_nbrs,
                &mut scratch_changed,
            );
        }
    }

    // Pass 3: Fast Priority-Queue Edge-Weighted Mumford-Shah RAG Merging
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
    for u in 0..regions.len() {
        if !regions[u].alive {
            continue;
        }
        let ru = &regions[u];
        let u_ver = ru.version;
        let u32_id = u as u32;
        adj[u].for_each(|v32, (slen, sbar)| {
            let v = v32 as usize;
            if u < v && regions[v].alive {
                let cost = edge_merge_cost(
                    ru,
                    &regions[v],
                    slen,
                    sbar,
                    pkt.config.barrier_weight,
                );
                if cost < pkt.config.color_merge_lab {
                    heap.push(HeapItem {
                        cost,
                        u: u32_id,
                        v: v32,
                        ver_u: u_ver,
                        ver_v: regions[v].version,
                    });
                }
            }
        });
    }

    while let Some(item) = heap.pop() {
        if item.cost >= pkt.config.color_merge_lab {
            break;
        }
        let u = dsu.find(item.u as usize);
        let v = dsu.find(item.v as usize);
        if u == v || !regions[u].alive || !regions[v].alive {
            continue;
        }
        if regions[u].version != item.ver_u || regions[v].version != item.ver_v {
            continue;
        }
        // Verify exact live edge cost (protects against stale unbumped-version entries)
        let Some(&(slen, sbar)) = adj[u].get(v as u32) else {
            continue;
        };
        let live_cost = edge_merge_cost(
            &regions[u],
            &regions[v],
            slen,
            sbar,
            pkt.config.barrier_weight,
        );
        if live_cost >= pkt.config.color_merge_lab {
            continue;
        }
        if (live_cost - item.cost).abs() > 0.35 && live_cost > item.cost {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            heap.push(HeapItem {
                cost: live_cost,
                u: a as u32,
                v: b as u32,
                ver_u: regions[a].version,
                ver_v: regions[b].version,
            });
            continue;
        }

        let (keep, drop_id) = if regions[u].area >= regions[v].area {
            (u, v)
        } else {
            (v, u)
        };
        let shifted = merge_regions(
            keep,
            drop_id,
            &mut regions,
            &mut adj,
            &mut dsu,
            &lut,
            &mut scratch_nbrs,
            &mut scratch_changed,
        );

        let keep_ref = &regions[keep];
        let keep_ver = keep_ref.version;
        let keep32 = keep as u32;
        if shifted {
            adj[keep].for_each(|nb32, (slen, sbar)| {
                let nb = nb32 as usize;
                if !regions[nb].alive {
                    return;
                }
                let cost = edge_merge_cost(
                    keep_ref,
                    &regions[nb],
                    slen,
                    sbar,
                    pkt.config.barrier_weight,
                );
                if cost < pkt.config.color_merge_lab {
                    let (a32, b32, va, vb) = if keep < nb {
                        (keep32, nb32, keep_ver, regions[nb].version)
                    } else {
                        (nb32, keep32, regions[nb].version, keep_ver)
                    };
                    heap.push(HeapItem {
                        cost,
                        u: a32,
                        v: b32,
                        ver_u: va,
                        ver_v: vb,
                    });
                }
            });
        } else {
            // Keep's mean Lab barely changed -> only re-score neighbors inherited/updated from drop!
            for &nb in &scratch_changed {
                if !regions[nb].alive {
                    continue;
                }
                if let Some(&(slen, sbar)) = adj[keep].get(nb as u32) {
                    let cost = edge_merge_cost(
                        keep_ref,
                        &regions[nb],
                        slen,
                        sbar,
                        pkt.config.barrier_weight,
                    );
                    if cost < pkt.config.color_merge_lab {
                        let nb32 = nb as u32;
                        let (a32, b32, va, vb) = if keep < nb {
                            (keep32, nb32, keep_ver, regions[nb].version)
                        } else {
                            (nb32, keep32, regions[nb].version, keep_ver)
                        };
                        heap.push(HeapItem {
                            cost,
                            u: a32,
                            v: b32,
                            ver_u: va,
                            ver_v: vb,
                        });
                    }
                }
            }
        }
    }

    // Relabel pixels after RAG & compact
    for lbl in &mut labels {
        *lbl = dsu.find(*lbl as usize) as i32;
    }
    let mut old_to_new = vec![-1i32; regions.len()];
    let mut comp_count = 0usize;
    for i in 0..regions.len() {
        if regions[i].alive {
            old_to_new[i] = comp_count as i32;
            comp_count += 1;
        }
    }
    for lbl in &mut labels {
        *lbl = old_to_new[*lbl as usize];
    }
    // Free massive Pass 1-3 RAG structures immediately!
    drop(adj);
    drop(regions);
    drop(dsu);
    drop(heap);
    drop(old_to_new);
    drop(scratch_nbrs);
    drop(scratch_changed);

    // Pass 3.5: Multi-pass Sub-pixel Linear-Blend Anti-Aliasing Fringe Unmixing (up to 4 passes).
    // Uses strict interior-core region colors (falling back to neural clean_rgb) so dark text
    // glyphs and thin lines never suffer AA-gray feedback bloating!
    for _aa_pass in 0..4 {
        let mut r_area = vec![0usize; comp_count];
        let mut r_int_rgb = vec![[0.0f64; 3]; comp_count];
        let mut r_int_cnt = vec![0usize; comp_count];
        let mut r_orig_rgb = vec![[0.0f64; 3]; comp_count];
        let mut r_clean_rgb = vec![[0.0f64; 3]; comp_count];
        let mut r_thin = vec![0.0f64; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let lbl = labels[idx];
                let r = lbl as usize;
                r_area[r] += 1;
                let c = idx * 3;
                r_orig_rgb[r][0] += pkt.orig_rgb[c] as f64;
                r_orig_rgb[r][1] += pkt.orig_rgb[c + 1] as f64;
                r_orig_rgb[r][2] += pkt.orig_rgb[c + 2] as f64;
                r_clean_rgb[r][0] += pkt.clean_rgb[c] as f64;
                r_clean_rgb[r][1] += pkt.clean_rgb[c + 1] as f64;
                r_clean_rgb[r][2] += pkt.clean_rgb[c + 2] as f64;
                r_thin[r] += pkt.thin[idx] as f64;
                let is_interior = x > 0
                    && x + 1 < w
                    && y > 0
                    && y + 1 < h
                    && labels[idx - 1] == lbl
                    && labels[idx + 1] == lbl
                    && labels[idx - w] == lbl
                    && labels[idx + w] == lbl
                    && pkt.boundary[idx] < 0.35;
                if is_interior {
                    r_int_rgb[r][0] += pkt.orig_rgb[c] as f64;
                    r_int_rgb[r][1] += pkt.orig_rgb[c + 1] as f64;
                    r_int_rgb[r][2] += pkt.orig_rgb[c + 2] as f64;
                    r_int_cnt[r] += 1;
                }
            }
        }
        // Only gather pixel indices for small regions (area <= 32000) eligible for AA unmixing!
        let mut r_pix: Vec<Vec<u32>> = vec![Vec::new(); comp_count];
        for (idx, &lbl) in labels.iter().enumerate() {
            let r = lbl as usize;
            if r_area[r] <= 32000 {
                r_pix[r].push(idx as u32);
            }
        }
        let mut mean_rgb = vec![[0.0f32; 3]; comp_count];
        let mut orig_mean_rgb = vec![[0.0f32; 3]; comp_count];
        let mut is_thin_r = vec![false; comp_count];
        for r in 0..comp_count {
            let cnt = r_area[r];
            if cnt > 0 {
                let inv_all = 1.0 / (cnt as f64);
                orig_mean_rgb[r] = [
                    (r_orig_rgb[r][0] * inv_all) as f32,
                    (r_orig_rgb[r][1] * inv_all) as f32,
                    (r_orig_rgb[r][2] * inv_all) as f32,
                ];
                if r_int_cnt[r] >= 2 {
                    let inv = 1.0 / (r_int_cnt[r] as f64);
                    mean_rgb[r] = [
                        (r_int_rgb[r][0] * inv) as f32,
                        (r_int_rgb[r][1] * inv) as f32,
                        (r_int_rgb[r][2] * inv) as f32,
                    ];
                } else {
                    mean_rgb[r] = [
                        (r_clean_rgb[r][0] * inv_all) as f32,
                        (r_clean_rgb[r][1] * inv_all) as f32,
                        (r_clean_rgb[r][2] * inv_all) as f32,
                    ];
                }
                is_thin_r[r] = (r_thin[r] * inv_all) > 0.42;
            }
        }
        let mut r_adj: Vec<FastMap<u32>> = vec![FastMap::new(); comp_count];
        let mut r_perim = vec![0u32; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let a = labels[idx] as usize;
                if x + 1 < w {
                    let b = labels[idx + 1] as usize;
                    if a != b {
                        *r_adj[a].get_mut_or_insert_default(b as u32) += 1;
                        *r_adj[b].get_mut_or_insert_default(a as u32) += 1;
                        r_perim[a] += 1;
                        r_perim[b] += 1;
                    }
                }
                if y + 1 < h {
                    let b = labels[idx + w] as usize;
                    if a != b {
                        *r_adj[a].get_mut_or_insert_default(b as u32) += 1;
                        *r_adj[b].get_mut_or_insert_default(a as u32) += 1;
                        r_perim[a] += 1;
                        r_perim[b] += 1;
                    }
                }
            }
        }

        let mut reassigned = 0usize;
        for u in 0..comp_count {
            let area = r_area[u];
            if area == 0 || area > 32000 {
                continue;
            }
            let perim = r_perim[u].max(1) as f32;
            let thickness_2x = (2.0 * (area as f32)) / perim;
            // Allow compact 2-4px arrow-tip/tail AA smudge lumps (area <= 320, thickness_2x <= 4.4),
            // medium ribbons (area <= 2400, thickness_2x <= 3.2), AND long crisp-border AA ribbons
            // (area <= 32000, thickness_2x <= 2.6, e.g. 2100px artboard border bicubic fringes)!
            let max_thick = if area <= 320 {
                4.4
            } else if area <= 2400 {
                3.2
            } else {
                2.6
            };
            if thickness_2x > max_thick {
                continue;
            }
            let mut nbrs: Vec<(usize, u32)> = Vec::new();
            r_adj[u].for_each(|nb32, len| {
                let nb = nb32 as usize;
                if r_area[nb] * 3 >= area * 2 || (area <= 320 && r_area[nb] >= 12) {
                    nbrs.push((nb, len));
                }
            });
            if nbrs.len() < 2 {
                continue;
            }
            nbrs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let (na, la) = nbrs[0];
            // Pick best contrasting partner nb among remaining neighbors (handles 3-way bridges
            // like bg + glyph1 + glyph2 where the 2nd & 3rd neighbors are both dark ink!)
            let (nb, lb) = if nbrs.len() >= 3 && area <= 240 && r_area[na] >= area * 2 {
                let ca0 = mean_rgb[na];
                let mut best_fg = nbrs[1];
                let mut fg_sum = 0u32;
                let mut best_score = -1.0f32;
                for &(cand, clen) in &nbrs[1..] {
                    let cc = mean_rgb[cand];
                    let d = ((cc[0] - ca0[0]).powi(2) + (cc[1] - ca0[1]).powi(2) + (cc[2] - ca0[2]).powi(2)).sqrt();
                    if d >= 28.0 {
                        fg_sum += clen;
                        let sc = (clen as f32) * d;
                        if sc > best_score {
                            best_score = sc;
                            best_fg = (cand, clen);
                        }
                    }
                }
                (best_fg.0, best_fg.1.max(fg_sum))
            } else {
                nbrs[1]
            };
            let ca = mean_rgb[na];
            // Check candidate fringe u in ORIGINAL RGB so 1px AA halos don't escape unmixing!
            let cu = orig_mean_rgb[u];
            // Narrow 1px AA shadows hugging colored borders can shift slightly in hue (e.g. cyan
            // fringe under a royal-blue border on a pale-cyan canvas), so allow perp <= 24 for narrow slivers.
            let perp_limit = if is_thin_r[u] && thickness_2x > 2.6 { 15.0 } else { 24.0 };

            // 1. Two-neighbor linear-blend unmixing: test primary pair (na, nb), plus (na, nc)
            //    if 3-way smudge is actually a 2-way blend of na & nc!
            let mut did_unmix = false;
            let mut pair_cands: Vec<(usize, u32, usize, u32)> = vec![(na, la, nb, lb)];
            if nbrs.len() >= 3 && area <= 420 {
                let (nc, lc) = nbrs[2];
                if nc != nb {
                    pair_cands.push((na, la, nc, lc));
                }
            }
            for (pa, pla, pb, plb) in pair_cands {
                if ((pla + plb) as f32) < 0.50 * perim || (plb as f32) < 0.12 * perim {
                    continue;
                }
                let cpa = mean_rgb[pa];
                let cpb = mean_rgb[pb];
                let dab = [cpb[0] - cpa[0], cpb[1] - cpa[1], cpb[2] - cpa[2]];
                let dab2 = dab[0] * dab[0] + dab[1] * dab[1] + dab[2] * dab[2];
                if dab2 < 22.0 * 22.0 {
                    continue;
                }
                let dau = [cu[0] - cpa[0], cu[1] - cpa[1], cu[2] - cpa[2]];
                let alpha = (dau[0] * dab[0] + dau[1] * dab[1] + dau[2] * dab[2]) / dab2;
                if alpha < 0.03 || alpha > 0.97 {
                    continue;
                }
                let proj = [
                    cpa[0] + alpha * dab[0],
                    cpa[1] + alpha * dab[1],
                    cpa[2] + alpha * dab[2],
                ];
                let perp = ((cu[0] - proj[0]).powi(2)
                    + (cu[1] - proj[1]).powi(2)
                    + (cu[2] - proj[2]).powi(2))
                .sqrt();
                if perp <= perp_limit {
                    if v49.pass35_cleft {
                        let lab_pa = lut.rgb_f32_to_lab(cpa[0], cpa[1], cpa[2]);
                        let lab_pb = lut.rgb_f32_to_lab(cpb[0], cpb[1], cpb[2]);
                        let lab_u = lut.rgb_f32_to_lab(cu[0], cu[1], cu[2]);
                        let lab_proj = lut.rgb_f32_to_lab(proj[0], proj[1], proj[2]);
                        let mut x0u = w;
                        let mut y0u = h;
                        let mut x1u = 0usize;
                        let mut y1u = 0usize;
                        for &idx32 in &r_pix[u] {
                            let idx = idx32 as usize;
                            let ux = idx % w;
                            let uy = idx / w;
                            if ux < x0u { x0u = ux; }
                            if uy < y0u { y0u = uy; }
                            if ux + 1 > x1u { x1u = ux + 1; }
                            if uy + 1 > y1u { y1u = uy + 1; }
                        }
                        let span_2x = x1u.saturating_sub(x0u).max(y1u.saturating_sub(y0u));
                        if crate::v49_object::is_pass35_protected_micro_feature(
                            lab_u,
                            lab_proj,
                            &[lab_pa, lab_pb],
                            area,
                            perim,
                            pla,
                            plb,
                            span_2x,
                            true,
                        ) {
                            v49_stats.pass35_clefts_protected += 1;
                            did_unmix = true;
                            break;
                        }
                    }
                    if v42a.pass35_gate
                        && crate::v42a_rag::is_pass35_protected_shading_band(
                            &r_pix[u],
                            area,
                            r_int_cnt[u],
                            thickness_2x,
                            cpa,
                            cpb,
                            cu,
                            pkt,
                            &lut,
                            w,
                            h,
                        )
                    {
                        v42a_stats.pass35_protected += 1;
                        did_unmix = true; // Protected real 3D shading/AO band -> skip 3-way fallback too!
                        break;
                    }
                    for &idx32 in &r_pix[u] {
                        let idx = idx32 as usize;
                        let c = idx * 3;
                        let pr = pkt.orig_rgb[c] as f32;
                        let pg = pkt.orig_rgb[c + 1] as f32;
                        let pb_v = pkt.orig_rgb[c + 2] as f32;
                        let da2 = (pr - cpa[0]).powi(2) + (pg - cpa[1]).powi(2) + (pb_v - cpa[2]).powi(2);
                        let db2 = (pr - cpb[0]).powi(2) + (pg - cpb[1]).powi(2) + (pb_v - cpb[2]).powi(2);
                        labels[idx] = if da2 <= db2 { pa as i32 } else { pb as i32 };
                    }
                    reassigned += 1;
                    did_unmix = true;
                    break;
                }
            }
            if did_unmix {
                continue;
            }

            // 2. Tri-Color Convex-Hull AA Unmixing at 3-way T-junctions (e.g. black arrow tip
            //    touching blue rounded-rect border over pale-blue card background, or curved arrow
            //    crossing cell membrane into cytoplasm):
            //    Always reachable even when 2-way alpha was out of [0.03, 0.97] or tip contact was tiny!
            if nbrs.len() >= 3 && area <= 420 && thickness_2x <= 4.4 {
                let (nb0, lb0) = nbrs[1];
                let (nc0, lc0) = nbrs[2];
                if ((la + lb0 + lc0) as f32) >= 0.68 * perim && (lc0 as f32) >= 0.08 * perim {
                    let cb0 = mean_rgb[nb0];
                    let cc0 = mean_rgb[nc0];
                    let v0 = [cb0[0] - ca[0], cb0[1] - ca[1], cb0[2] - ca[2]];
                    let v1 = [cc0[0] - ca[0], cc0[1] - ca[1], cc0[2] - ca[2]];
                    let v2 = [cu[0] - ca[0], cu[1] - ca[1], cu[2] - ca[2]];
                    let d00 = v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2];
                    let d01 = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2];
                    let d11 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2];
                    let d20 = v2[0] * v0[0] + v2[1] * v0[1] + v2[2] * v0[2];
                    let d21 = v2[0] * v1[0] + v2[1] * v1[1] + v2[2] * v1[2];
                    let denom = d00 * d11 - d01 * d01;
                    let max_side2 = d00.max(d11).max(
                        (cc0[0] - cb0[0]).powi(2) + (cc0[1] - cb0[1]).powi(2) + (cc0[2] - cb0[2]).powi(2),
                    );
                    if denom > 1e-2 && max_side2 >= 32.0 * 32.0 {
                        let wb = (d11 * d20 - d01 * d21) / denom;
                        let wc = (d00 * d21 - d01 * d20) / denom;
                        let wa = 1.0 - wb - wc;
                        if wa >= -0.06 && wb >= -0.06 && wc >= -0.06 {
                            let proj3 = [
                                wa * ca[0] + wb * cb0[0] + wc * cc0[0],
                                wa * ca[1] + wb * cb0[1] + wc * cc0[1],
                                wa * ca[2] + wb * cb0[2] + wc * cc0[2],
                            ];
                            let perp3 = ((cu[0] - proj3[0]).powi(2)
                                + (cu[1] - proj3[1]).powi(2)
                                + (cu[2] - proj3[2]).powi(2))
                            .sqrt();
                            let lim3 = if is_thin_r[u] { 16.0 } else { 24.0 };
                            if perp3 <= lim3 {
                                if v49.pass35_cleft {
                                    let lab_ca = lut.rgb_f32_to_lab(ca[0], ca[1], ca[2]);
                                    let lab_cb = lut.rgb_f32_to_lab(cb0[0], cb0[1], cb0[2]);
                                    let lab_cc = lut.rgb_f32_to_lab(cc0[0], cc0[1], cc0[2]);
                                    let lab_u = lut.rgb_f32_to_lab(cu[0], cu[1], cu[2]);
                                    let lab_p3 = lut.rgb_f32_to_lab(proj3[0], proj3[1], proj3[2]);
                                    if crate::v49_object::is_pass35_protected_micro_feature(
                                        lab_u,
                                        lab_p3,
                                        &[lab_ca, lab_cb, lab_cc],
                                        area,
                                        perim,
                                        la,
                                        lb0,
                                        0,
                                        false,
                                    ) {
                                        v49_stats.pass35_clefts_protected += 1;
                                        continue;
                                    }
                                }
                                if v42a.pass35_gate
                                    && crate::v42a_rag::is_pass35_protected_shading_band(
                                        &r_pix[u],
                                        area,
                                        r_int_cnt[u],
                                        thickness_2x,
                                        ca,
                                        cb0,
                                        cu,
                                        pkt,
                                        &lut,
                                        w,
                                        h,
                                    )
                                {
                                    v42a_stats.pass35_protected += 1;
                                    continue;
                                }
                                for &idx32 in &r_pix[u] {
                                    let idx = idx32 as usize;
                                    let c = idx * 3;
                                    let pr = pkt.orig_rgb[c] as f32;
                                    let pg = pkt.orig_rgb[c + 1] as f32;
                                    let pb_v = pkt.orig_rgb[c + 2] as f32;
                                    let da2 = (pr - ca[0]).powi(2) + (pg - ca[1]).powi(2) + (pb_v - ca[2]).powi(2);
                                    let db2 = (pr - cb0[0]).powi(2) + (pg - cb0[1]).powi(2) + (pb_v - cb0[2]).powi(2);
                                    let dc2 = (pr - cc0[0]).powi(2) + (pg - cc0[1]).powi(2) + (pb_v - cc0[2]).powi(2);
                                    labels[idx] = if da2 <= db2 && da2 <= dc2 {
                                        na as i32
                                    } else if db2 <= dc2 {
                                        nb0 as i32
                                    } else {
                                        nc0 as i32
                                    };
                                }
                                reassigned += 1;
                            }
                        }
                    }
                }
            }
        }
        if reassigned == 0 {
            break;
        }
    }

    // Pass 3.55: Topology-Preserving Border-Pixel Photometric Ownership Polish (2 passes).
    // Strictly targets high-contrast crisp AA skirts (||ca - cb|| >= 65, boundary >= 0.35)
    // on foreground letters/lines/icons (r_cnt[a] <= 4000, r_cnt[b] > r_cnt[a]) so it shaves
    // typography AA bloating cleanly back to the 50% contour WITHOUT ever chewing into soft
    // shaded gradients in transparent objects, cards and cells.
    for _bp_pass in 0..2 {
        let mut r_int = vec![[0.0f64; 3]; comp_count];
        let mut r_int_cnt = vec![0usize; comp_count];
        let mut r_cl = vec![[0.0f64; 3]; comp_count];
        let mut r_cnt = vec![0usize; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let lbl = labels[idx];
                let r = lbl as usize;
                let c = idx * 3;
                r_cnt[r] += 1;
                r_cl[r][0] += pkt.clean_rgb[c] as f64;
                r_cl[r][1] += pkt.clean_rgb[c + 1] as f64;
                r_cl[r][2] += pkt.clean_rgb[c + 2] as f64;
                if x > 0
                    && x + 1 < w
                    && y > 0
                    && y + 1 < h
                    && labels[idx - 1] == lbl
                    && labels[idx + 1] == lbl
                    && labels[idx - w] == lbl
                    && labels[idx + w] == lbl
                    && pkt.boundary[idx] < 0.40
                {
                    r_int[r][0] += pkt.orig_rgb[c] as f64;
                    r_int[r][1] += pkt.orig_rgb[c + 1] as f64;
                    r_int[r][2] += pkt.orig_rgb[c + 2] as f64;
                    r_int_cnt[r] += 1;
                }
            }
        }
        let mut core_rgb = vec![[0.0f32; 3]; comp_count];
        for r in 0..comp_count {
            if r_int_cnt[r] >= 2 {
                let inv = 1.0 / (r_int_cnt[r] as f64);
                core_rgb[r] = [
                    (r_int[r][0] * inv) as f32,
                    (r_int[r][1] * inv) as f32,
                    (r_int[r][2] * inv) as f32,
                ];
            } else if r_cnt[r] > 0 {
                let inv = 1.0 / (r_cnt[r] as f64);
                core_rgb[r] = [
                    (r_cl[r][0] * inv) as f32,
                    (r_cl[r][1] * inv) as f32,
                    (r_cl[r][2] * inv) as f32,
                ];
            }
        }

        let mut moved = 0usize;
        for y in 1..(h.saturating_sub(1)) {
            let row = y * w;
            for x in 1..(w.saturating_sub(1)) {
                let idx = row + x;
                let a_i32 = labels[idx];
                let a = a_i32 as usize;
                if r_cnt[a] <= 6 || r_cnt[a] > 4000 || pkt.boundary[idx] < 0.35 {
                    continue;
                }
                let n4 = [labels[idx - 1], labels[idx + 1], labels[idx - w], labels[idx + w]];
                let mut same4 = 0usize;
                let mut best_b: Option<(usize, f32)> = None;
                let c = idx * 3;
                let pr = pkt.orig_rgb[c] as f32;
                let pg = pkt.orig_rgb[c + 1] as f32;
                let pb = pkt.orig_rgb[c + 2] as f32;
                let ca = core_rgb[a];

                for &nl in &n4 {
                    if nl == a_i32 {
                        same4 += 1;
                        continue;
                    }
                    let b = nl as usize;
                    if r_cnt[b] <= r_cnt[a] {
                        continue;
                    }
                    let cb = core_rgb[b];
                    let dab = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
                    let dab2 = dab[0] * dab[0] + dab[1] * dab[1] + dab[2] * dab[2];
                    if dab2 < 65.0 * 65.0 {
                        continue;
                    }
                    let dap = [pr - ca[0], pg - ca[1], pb - ca[2]];
                    let alpha = (dap[0] * dab[0] + dap[1] * dab[1] + dap[2] * dab[2]) / dab2;
                    if alpha <= 0.58 || alpha > 1.08 {
                        continue;
                    }
                    let ac = alpha.clamp(0.0, 1.0);
                    let perp = ((pr - (ca[0] + ac * dab[0])).powi(2)
                        + (pg - (ca[1] + ac * dab[1])).powi(2)
                        + (pb - (ca[2] + ac * dab[2])).powi(2))
                    .sqrt();
                    if perp > 24.0 {
                        continue;
                    }
                    if best_b.map_or(true, |(_, ba)| alpha > ba) {
                        best_b = Some((b, alpha));
                    }
                }
                let Some((b, _)) = best_b else {
                    continue;
                };
                if same4 == 0 {
                    continue;
                }
                let ring = [
                    labels[idx - w] == a_i32,
                    labels[idx - w + 1] == a_i32,
                    labels[idx + 1] == a_i32,
                    labels[idx + w + 1] == a_i32,
                    labels[idx + w] == a_i32,
                    labels[idx + w - 1] == a_i32,
                    labels[idx - 1] == a_i32,
                    labels[idx - w - 1] == a_i32,
                ];
                let mut trans = 0u8;
                let mut ring_cnt = 0u8;
                for k in 0..8 {
                    if ring[k] {
                        ring_cnt += 1;
                    }
                    if !ring[k] && ring[(k + 1) & 7] {
                        trans += 1;
                    }
                }
                if trans == 1 && ring_cnt >= 3 {
                    labels[idx] = b as i32;
                    r_cnt[a] -= 1;
                    r_cnt[b] += 1;
                    moved += 1;
                }
            }
        }
        if moved == 0 {
            break;
        }
    }

    // Pass 3.6: Strict 4-Connected Component Relabel + Residual Micro-Facet / Edge-Crumb Cleanup
    comp_count = relabel_connected_components(&mut labels, w, h);
    {
        let mut c_area = vec![0usize; comp_count];
        let mut c_sr = vec![0.0f64; comp_count];
        let mut c_sg = vec![0.0f64; comp_count];
        let mut c_sb = vec![0.0f64; comp_count];
        let mut c_sth = vec![0.0f64; comp_count];
        for (idx, &lbl) in labels.iter().enumerate() {
            let r = lbl as usize;
            c_area[r] += 1;
            let c = idx * 3;
            c_sr[r] += pkt.orig_rgb[c] as f64;
            c_sg[r] += pkt.orig_rgb[c + 1] as f64;
            c_sb[r] += pkt.orig_rgb[c + 2] as f64;
            c_sth[r] += pkt.thin[idx] as f64;
        }
        let mut c_lab = vec![Lab::default(); comp_count];
        let mut c_thin = vec![false; comp_count];
        for r in 0..comp_count {
            let inv = 1.0 / (c_area[r].max(1) as f64);
            c_lab[r] = lut.rgb_f32_to_lab(
                (c_sr[r] * inv) as f32,
                (c_sg[r] * inv) as f32,
                (c_sb[r] * inv) as f32,
            );
            c_thin[r] = (c_sth[r] * inv) > 0.42;
        }

        let mut c_adj: Vec<FastMap<(u32, f32)>> = vec![FastMap::new(); comp_count];
        let mut c_perim = vec![0u32; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let a = labels[idx] as usize;
                let ba = pkt.boundary[idx];
                if x + 1 < w {
                    let b = labels[idx + 1] as usize;
                    if a != b {
                        let bv = ba.max(pkt.boundary[idx + 1]);
                        let e1 = c_adj[a].get_mut_or_insert_default(b as u32);
                        e1.0 += 1;
                        e1.1 += bv;
                        let e2 = c_adj[b].get_mut_or_insert_default(a as u32);
                        e2.0 += 1;
                        e2.1 += bv;
                        c_perim[a] += 1;
                        c_perim[b] += 1;
                    }
                }
                if y + 1 < h {
                    let b = labels[idx + w] as usize;
                    if a != b {
                        let bv = ba.max(pkt.boundary[idx + w]);
                        let e1 = c_adj[a].get_mut_or_insert_default(b as u32);
                        e1.0 += 1;
                        e1.1 += bv;
                        let e2 = c_adj[b].get_mut_or_insert_default(a as u32);
                        e2.0 += 1;
                        e2.1 += bv;
                        c_perim[a] += 1;
                        c_perim[b] += 1;
                    }
                }
            }
        }

        let min_facet_2x =
            (pkt.config.min_facet_area * (pkt.scale * pkt.scale) as f32).max(8.0) as usize;
        let mut facet_dsu = Dsu::new(comp_count);
        let mut order: Vec<usize> = (0..comp_count)
            .filter(|&r| c_area[r] < min_facet_2x * 6)
            .collect();
        order.sort_by_key(|&r| c_area[r]);

        for r in order {
            let u = facet_dsu.find(r);
            let area = c_area[u];
            if area == 0 {
                continue;
            }
            // Find lowest-dE adjacent larger/live neighbor
            let mut best_nb: Option<(usize, f32, u32, f32)> = None;
            let mut max_slen = 0u32;
            c_adj[u].for_each(|nb_raw32, (slen, sbar)| {
                let nb = facet_dsu.find(nb_raw32 as usize);
                if nb == u {
                    return;
                }
                if slen > max_slen {
                    max_slen = slen;
                }
                let de = delta_e(c_lab[u], c_lab[nb]);
                let mb = sbar / (slen.max(1) as f32);
                if best_nb.map_or(true, |(_, bde, _, _)| de < bde) {
                    best_nb = Some((nb, de, slen, mb));
                }
            });
            let Some((nb, best_de, _, best_mb)) = best_nb else {
                continue;
            };
            let perim = c_perim[u].max(1) as f32;
            let surrounded_by_one = (max_slen as f32) >= 0.82 * perim;
            // Strictly preserve genuine high-contrast isolated micro-dots / tissue pores!
            if surrounded_by_one && area >= 8 && best_de > 15.0 {
                continue;
            }
            // Strictly preserve vivid thin stroke fragments >= 10px with strong contrast
            if c_thin[u] && area >= 10 && best_de > 20.0 {
                continue;
            }
            // Absorb tiny facets, low-contrast edge crumbs, or soft low-contrast painterly micro-blotches
            let is_soft_blotch = !c_thin[u]
                && area < min_facet_2x * 6
                && best_de < 8.5
                && best_mb < 0.30
                && c_area[nb] >= area * 2;
            let is_edge_crumb = !surrounded_by_one
                && !c_thin[u]
                && area < min_facet_2x * 4
                && best_de < 11.5
                && best_mb < 0.36
                && c_area[nb] >= area * 3;
            if area < min_facet_2x
                || (area < min_facet_2x * 2 && best_de < 15.0)
                || is_soft_blotch
                || is_edge_crumb
            {
                facet_dsu.union(nb, u);
            }
        }

        let mut map = vec![-1i32; comp_count];
        let mut new_cnt = 0usize;
        for lbl in &mut labels {
            let root = facet_dsu.find(*lbl as usize);
            if map[root] < 0 {
                map[root] = new_cnt as i32;
                new_cnt += 1;
            }
            *lbl = map[root];
        }
        comp_count = new_cnt;
    }

    // Pass 3.65: Soft Ringing-Halo Suppression (eliminates JPEG/unsharp bright/pale halos
    // around dark strokes sitting inside pastel panels, e.g. #fdfdfe halo around black arrow on #e1f7fe card).
    {
        let mut h_area = vec![0usize; comp_count];
        let mut h_sr = vec![0.0f64; comp_count];
        let mut h_sg = vec![0.0f64; comp_count];
        let mut h_sb = vec![0.0f64; comp_count];
        let mut h_cr = vec![0.0f64; comp_count];
        let mut h_cg = vec![0.0f64; comp_count];
        let mut h_cb = vec![0.0f64; comp_count];
        let mut h_border = vec![false; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let r = labels[idx] as usize;
                h_area[r] += 1;
                let c = idx * 3;
                h_sr[r] += pkt.orig_rgb[c] as f64;
                h_sg[r] += pkt.orig_rgb[c + 1] as f64;
                h_sb[r] += pkt.orig_rgb[c + 2] as f64;
                h_cr[r] += pkt.clean_rgb[c] as f64;
                h_cg[r] += pkt.clean_rgb[c + 1] as f64;
                h_cb[r] += pkt.clean_rgb[c + 2] as f64;
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    h_border[r] = true;
                }
            }
        }
        let mut h_lab = vec![Lab::default(); comp_count];
        let mut h_clean_lab = vec![Lab::default(); comp_count];
        for r in 0..comp_count {
            let inv = 1.0 / (h_area[r].max(1) as f64);
            h_lab[r] = lut.rgb_f32_to_lab(
                (h_sr[r] * inv) as f32,
                (h_sg[r] * inv) as f32,
                (h_sb[r] * inv) as f32,
            );
            h_clean_lab[r] = lut.rgb_f32_to_lab(
                (h_cr[r] * inv) as f32,
                (h_cg[r] * inv) as f32,
                (h_cb[r] * inv) as f32,
            );
        }
        let mut h_adj: Vec<FastMap<(u32, f32)>> = vec![FastMap::new(); comp_count];
        let mut h_perim = vec![0u32; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let a = labels[idx] as usize;
                let ba = pkt.boundary[idx];
                if x + 1 < w {
                    let b = labels[idx + 1] as usize;
                    if a != b {
                        let bv = ba.max(pkt.boundary[idx + 1]);
                        let e1 = h_adj[a].get_mut_or_insert_default(b as u32);
                        e1.0 += 1;
                        e1.1 += bv;
                        let e2 = h_adj[b].get_mut_or_insert_default(a as u32);
                        e2.0 += 1;
                        e2.1 += bv;
                        h_perim[a] += 1;
                        h_perim[b] += 1;
                    }
                }
                if y + 1 < h {
                    let b = labels[idx + w] as usize;
                    if a != b {
                        let bv = ba.max(pkt.boundary[idx + w]);
                        let e1 = h_adj[a].get_mut_or_insert_default(b as u32);
                        e1.0 += 1;
                        e1.1 += bv;
                        let e2 = h_adj[b].get_mut_or_insert_default(a as u32);
                        e2.0 += 1;
                        e2.1 += bv;
                        h_perim[a] += 1;
                        h_perim[b] += 1;
                    }
                }
            }
        }
        let mut halo_dsu = Dsu::new(comp_count);
        let mut absorbed = 0usize;
        for u in 0..comp_count {
            let area = h_area[u];
            if area == 0 || area > 6500 || h_border[u] {
                continue;
            }
            let perim = h_perim[u].max(1) as f32;
            let thickness_2x = (2.0 * (area as f32)) / perim;
            if thickness_2x > 7.5 {
                continue;
            }
            let mut nbrs: Vec<(usize, u32, f32)> = Vec::new();
            h_adj[u].for_each(|nb32, (slen, sbar)| {
                nbrs.push((nb32 as usize, slen, sbar / (slen.max(1) as f32)));
            });
            if nbrs.is_empty() {
                continue;
            }
            nbrs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // Rule 0: Narrow near-identical ringing island 100% enclosed by one huge canvas `na`
            // (e.g., 0.5px unsharp-mask bright slit `de <= 6.0` floating inside a pastel canvas
            // right beside a card edge that later snaps to pure white in palette quantization).
            if nbrs.len() == 1 {
                let (na0, _, _) = nbrs[0];
                if area <= 400
                    && thickness_2x <= 3.0
                    && h_area[na0] >= area * 4
                    && delta_e(h_lab[u], h_lab[na0]) <= 6.0
                    && delta_e(h_clean_lab[u], h_lab[na0]) <= 6.5
                {
                    halo_dsu.union(na0, u);
                    absorbed += 1;
                }
                continue;
            }

            // Rule A: Bright unsharp-mask / JPEG overshoot ringing halo (e.g. #fdfdfe slit on
            // top of a pale-blue card or white halo hugging the exterior of a colored box border).
            // Picks the best light pastel canvas neighbor (L >= 86, area >= 2*u) even when a 1px
            // slit ties in perimeter with the card or spans multiple pre-Pass-4 background bands!
            let u_l_peak = h_lab[u].l.max(h_clean_lab[u].l);
            if thickness_2x <= 6.5 && u_l_peak >= 90.0 {
                let mut best_canvas: Option<(usize, u32)> = None;
                let mut light_perim = 0u32;
                for &(nb, lb, _) in &nbrs {
                    if h_lab[nb].l >= 86.0
                        && u_l_peak > h_lab[nb].l + 0.5
                        && delta_e(h_lab[u], h_lab[nb]) <= 12.5
                        && delta_e(h_clean_lab[u], h_lab[nb]) <= 13.5
                    {
                        light_perim += lb;
                        if h_area[nb] >= area * 2
                            && best_canvas.map_or(true, |(_, bl)| lb > bl)
                        {
                            best_canvas = Some((nb, lb));
                        }
                    }
                }
                if let Some((na_c, _)) = best_canvas {
                    if (light_perim as f32) >= 0.34 * perim {
                        let mut fg_len_b = 0u32;
                        for &(nb, lb, _) in &nbrs {
                            if nb == na_c {
                                continue;
                            }
                            let de_ab = delta_e(h_lab[na_c], h_lab[nb]);
                            if de_ab >= 10.0 && h_lab[nb].l < h_lab[na_c].l - 3.0 {
                                fg_len_b += lb;
                            }
                        }
                        if fg_len_b > 0 && ((light_perim + fg_len_b) as f32) >= 0.65 * perim {
                            halo_dsu.union(na_c, u);
                            absorbed += 1;
                            continue;
                        }
                    }
                }
            }

            let (na, la, mean_ba) = nbrs[0];
            if h_area[na] < area * 2 || (la as f32) < 0.40 * perim {
                continue;
            }
            // Rule B: Tight near-canvas ringing skirt hugging high-contrast borders/strokes
            // (e.g., 1-2px JPEG/sharpening white halo `de <= 6.8` from giant canvas wrapping
            // around a `>= 24 dE` colored box border where boundary_2x is elevated by the border).
            let de_ua = delta_e(h_lab[u], h_lab[na]);
            let de_ua_clean = delta_e(h_clean_lab[u], h_lab[na]);
            if area <= 2400
                && thickness_2x <= 4.5
                && h_area[na] >= area * 4
                && (la as f32) >= 0.42 * perim
                && de_ua <= 6.8
                && de_ua_clean <= 6.8
            {
                let mut fg_len_hi = 0u32;
                for &(nb, lb, _) in &nbrs[1..] {
                    if delta_e(h_lab[na], h_lab[nb]) >= 24.0
                        && delta_e(h_lab[u], h_lab[nb]) >= 20.0
                    {
                        fg_len_hi += lb;
                    }
                }
                if fg_len_hi > 0 && ((la + fg_len_hi) as f32) >= 0.82 * perim {
                    halo_dsu.union(na, u);
                    absorbed += 1;
                    continue;
                }
            }

            // Rule C: Soft non-edge halo into the enclosing card `na`, OR tiny arrow-tip/tail
            // contact ghost fringe hugging a strongly contrasting foreground.
            let is_soft_halo =
                area <= 4500 && h_area[na] >= area * 3 && mean_ba <= 0.24 && de_ua <= 8.5;
            let is_tail_tip_fringe = area <= 360
                && thickness_2x <= 4.2
                && mean_ba <= 0.44
                && de_ua <= 13.5
                && (la as f32) >= 0.44 * perim;
            if !is_soft_halo && !is_tail_tip_fringe {
                continue;
            }
            let mut has_fg = false;
            let mut fg_len = 0u32;
            let mut closer_to_na = true;
            for &(nb, lb, _) in &nbrs[1..] {
                let de_ab = delta_e(h_lab[na], h_lab[nb]);
                if de_ab >= 16.0 {
                    has_fg = true;
                    fg_len += lb;
                    if is_tail_tip_fringe && delta_e(h_lab[u], h_lab[nb]) < de_ua * 1.15 {
                        closer_to_na = false;
                    }
                }
            }
            if has_fg && closer_to_na && ((la + fg_len) as f32) >= 0.72 * perim {
                halo_dsu.union(na, u);
                absorbed += 1;
            }
        }
        if absorbed > 0 {
            let mut map = vec![-1i32; comp_count];
            let mut new_cnt = 0usize;
            for lbl in &mut labels {
                let root = halo_dsu.find(*lbl as usize);
                if map[root] < 0 {
                    map[root] = new_cnt as i32;
                    new_cnt += 1;
                }
                *lbl = map[root];
            }
            comp_count = new_cnt;
        }
    }

    // Pass 3.68: Same-Ink Thin-Stroke Phase Continuity Fusion.
    // Eliminates subpixel-phase splitting along 1-2px colored box borders & lines (e.g., horizontal
    // top/bottom border AA-diluted to #587ed6 breaking away from vertical #0b56db corners!).
    // Two adjacent thin regions that share a large background and have collinear ink-from-background
    // RGB vectors (cos >= 0.965, dE <= 28) are physically the same ink stroke -> fuse cleanly!
    {
        let mut s_area = vec![0usize; comp_count];
        let mut s_rgb = vec![[0.0f64; 3]; comp_count];
        for (idx, &lbl) in labels.iter().enumerate() {
            let r = lbl as usize;
            s_area[r] += 1;
            let c = idx * 3;
            s_rgb[r][0] += pkt.orig_rgb[c] as f64;
            s_rgb[r][1] += pkt.orig_rgb[c + 1] as f64;
            s_rgb[r][2] += pkt.orig_rgb[c + 2] as f64;
        }
        let mut s_mean = vec![[0.0f32; 3]; comp_count];
        let mut s_lab = vec![Lab::default(); comp_count];
        for r in 0..comp_count {
            let inv = 1.0 / (s_area[r].max(1) as f64);
            let mr = (s_rgb[r][0] * inv) as f32;
            let mg = (s_rgb[r][1] * inv) as f32;
            let mb = (s_rgb[r][2] * inv) as f32;
            s_mean[r] = [mr, mg, mb];
            s_lab[r] = lut.rgb_f32_to_lab(mr, mg, mb);
        }
        let mut s_adj: Vec<BTreeMap<usize, u32>> = vec![BTreeMap::new(); comp_count];
        let mut s_perim = vec![0u32; comp_count];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let a = labels[idx] as usize;
                if x + 1 < w {
                    let b = labels[idx + 1] as usize;
                    if a != b {
                        *s_adj[a].entry(b).or_insert(0) += 1;
                        *s_adj[b].entry(a).or_insert(0) += 1;
                        s_perim[a] += 1;
                        s_perim[b] += 1;
                    }
                }
                if y + 1 < h {
                    let b = labels[idx + w] as usize;
                    if a != b {
                        *s_adj[a].entry(b).or_insert(0) += 1;
                        *s_adj[b].entry(a).or_insert(0) += 1;
                        s_perim[a] += 1;
                        s_perim[b] += 1;
                    }
                }
            }
        }

        let is_thin_stroke = |r: usize| -> bool {
            let a = s_area[r];
            if a < 16 || a > 6000 {
                return false;
            }
            let p = s_perim[r].max(1) as f32;
            let thick = (2.0 * a as f32) / p;
            thick <= 4.5
        };

        let mut stroke_dsu = Dsu::new(comp_count);
        let mut fused = 0usize;
        for u in 0..comp_count {
            if !is_thin_stroke(u) {
                continue;
            }
            for (&v, &uv_len) in &s_adj[u] {
                if uv_len < 2 {
                    continue;
                }
                let v_is_thin = is_thin_stroke(v);
                if v_is_thin && v <= u {
                    continue;
                }
                // Allow either:
                //   (a) fusion of thin borders drawn with the same ink, or
                //   (b) fusion of an arrow shaft into its own
                //       same-color triangular arrowhead body, area <= 8000, tight dE / ink-vector match!).
                let v_is_head = !v_is_thin && s_area[v] >= 24 && s_area[v] <= 8000;
                if !v_is_thin && !v_is_head {
                    continue;
                }
                let de_uv = delta_e(s_lab[u], s_lab[v]);
                let max_de = if v_is_thin { 48.0 } else { 20.0 };
                if de_uv > max_de {
                    continue;
                }
                if v49.crossing_stroke
                    && v_is_thin
                    && !crate::v49_object::pass368_thin_hue_compatible(s_lab[u], s_lab[v], de_uv)
                {
                    v49_stats.pass368_hue_blocked += 1;
                    continue;
                }
                let min_a = s_area[u].min(s_area[v]);
                let max_a = s_area[u].max(s_area[v]);
                let pu = s_perim[u].max(1) as f32;
                let pv = s_perim[v].max(1) as f32;
                // Require a shared non-thin background neighbor `bg` so thin colored strokes of
                // the same ink fuse cleanly WITHOUT ever merging an outline into an inner gradient fill!
                let mut same_ink = false;
                for (&bg, &ub_len) in &s_adj[u] {
                    if bg == v || is_thin_stroke(bg) {
                        continue;
                    }
                    let req_bg = if v_is_thin { min_a * 2 } else { max_a * 2 };
                    if s_area[bg] < req_bg {
                        continue;
                    }
                    let Some(&vb_len) = s_adj[v].get(&bg) else {
                        continue;
                    };
                    if (ub_len as f32) < 0.20 * pu || (vb_len as f32) < 0.20 * pv {
                        continue;
                    }
                    let cbg = s_mean[bg];
                    let cu = s_mean[u];
                    let cv = s_mean[v];
                    let du = [cu[0] - cbg[0], cu[1] - cbg[1], cu[2] - cbg[2]];
                    let dv = [cv[0] - cbg[0], cv[1] - cbg[1], cv[2] - cbg[2]];
                    let nu = (du[0] * du[0] + du[1] * du[1] + du[2] * du[2]).sqrt();
                    let nv = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                    if nu < 40.0 || nv < 40.0 {
                        continue;
                    }
                    let cos_sim = (du[0] * dv[0] + du[1] * dv[1] + du[2] * dv[2]) / (nu * nv);
                    let ratio = nu.min(nv) / nu.max(nv);
                    let ok = if v_is_thin {
                        cos_sim >= 0.970 && ratio >= 0.35
                    } else {
                        // Strict match for shaft-to-arrowhead fusion: either nearly identical Lab (<= 13)
                        // or exact same ink vector (cos >= 0.985, ratio >= 0.55)
                        (de_uv <= 13.0 && cos_sim >= 0.960) || (cos_sim >= 0.985 && ratio >= 0.55)
                    };
                    if ok {
                        same_ink = true;
                        break;
                    }
                }
                if same_ink {
                    stroke_dsu.union(u, v);
                    fused += 1;
                }
            }
        }
        if fused > 0 {
            let mut map = vec![-1i32; comp_count];
            let mut new_cnt = 0usize;
            for lbl in &mut labels {
                let root = stroke_dsu.find(*lbl as usize);
                if map[root] < 0 {
                    map[root] = new_cnt as i32;
                    new_cnt += 1;
                }
                *lbl = map[root];
            }
            comp_count = new_cnt;
        }
    }

    let stats_after_rag = comp_count;

    // Gather pixel lists and region adjacency on compacted labels for Pass 4 (Gradient Solver)
    let mut reg_pixels: Vec<Vec<usize>> = vec![Vec::new(); comp_count];
    for (idx, &lbl) in labels.iter().enumerate() {
        reg_pixels[lbl as usize].push(idx);
    }

    let mut cadj: Vec<BTreeMap<usize, (u32, f32, f32)>> = vec![BTreeMap::new(); comp_count];
    let mut reg_thin = vec![false; comp_count];
    let mut reg_compact = vec![false; comp_count];
    for r in 0..comp_count {
        let mut sth = 0.0f64;
        let mut bx0 = w;
        let mut by0 = h;
        let mut bx1 = 0usize;
        let mut by1 = 0usize;
        for &idx in &reg_pixels[r] {
            sth += pkt.thin[idx] as f64;
            let x = idx % w;
            let y = idx / w;
            if x < bx0 { bx0 = x; }
            if y < by0 { by0 = y; }
            if x + 1 > bx1 { bx1 = x + 1; }
            if y + 1 > by1 { by1 = y + 1; }
        }
        let area = reg_pixels[r].len();
        let bw = (bx1.saturating_sub(bx0)).max(1) as f32;
        let bh = (by1.saturating_sub(by0)).max(1) as f32;
        let aspect = bw.min(bh) / bw.max(bh);
        let fill_ratio = (area as f32) / (bw * bh);
        // Compact circular or elliptical regions such as small shaded spheres.
        // must NOT be excluded from radial gradient clustering just because thin_2x fired on them!
        reg_compact[r] = area >= 36 && aspect >= 0.52 && fill_ratio >= 0.42;
        reg_thin[r] = !reg_compact[r] && (sth / (area.max(1) as f64)) > 0.38;
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = labels[idx] as usize;
            let ba = pkt.boundary[idx];
            let nbr_r = if x + 1 < w { labels[idx + 1] as usize } else { a };
            let nbr_d = if y + 1 < h { labels[idx + w] as usize } else { a };
            if nbr_r != a || nbr_d != a {
                let ca = idx * 3;
                let la_orig = lab_cache.rgb_to_lab(&lut, pkt.orig_rgb[ca], pkt.orig_rgb[ca + 1], pkt.orig_rgb[ca + 2]);
                if nbr_r != a {
                    let b = nbr_r;
                    let bv = ba.max(pkt.boundary[idx + 1]);
                    let cb = (idx + 1) * 3;
                    let lb_orig = lab_cache.rgb_to_lab(&lut, pkt.orig_rgb[cb], pkt.orig_rgb[cb + 1], pkt.orig_rgb[cb + 2]);
                    let sde = delta_e(la_orig, lb_orig);
                    let e1 = cadj[a].entry(b).or_insert((0, 0.0, 0.0));
                    e1.0 += 1;
                    e1.1 += bv;
                    e1.2 += sde;
                    let e2 = cadj[b].entry(a).or_insert((0, 0.0, 0.0));
                    e2.0 += 1;
                    e2.1 += bv;
                    e2.2 += sde;
                }
                if nbr_d != a {
                    let b = nbr_d;
                    let bv = ba.max(pkt.boundary[idx + w]);
                    let cb = (idx + w) * 3;
                    let lb_orig = lab_cache.rgb_to_lab(&lut, pkt.orig_rgb[cb], pkt.orig_rgb[cb + 1], pkt.orig_rgb[cb + 2]);
                    let sde = delta_e(la_orig, lb_orig);
                    let e1 = cadj[a].entry(b).or_insert((0, 0.0, 0.0));
                    e1.0 += 1;
                    e1.1 += bv;
                    e1.2 += sde;
                    let e2 = cadj[b].entry(a).or_insert((0, 0.0, 0.0));
                    e2.0 += 1;
                    e2.1 += bv;
                    e2.2 += sde;
                }
            }
        }
    }

    // Pass 4: Pre-Quantization Linear & Radial Gradient Field Detection & Band Union
    let mut paint_override: BTreeMap<usize, Paint> = BTreeMap::new();
    let mut grad_is_radial: BTreeMap<usize, bool> = BTreeMap::new();
    let mut grad_dsu = Dsu::new(comp_count);
    let mut stats_linear_grads = 0usize;
    let mut stats_radial_grads = 0usize;

    if pkt.config.enable_gradients {
        let mut c_lab = vec![Lab::default(); comp_count];
        for r in 0..comp_count {
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            for &idx in &reg_pixels[r] {
                let c = idx * 3;
                sr += pkt.orig_rgb[c] as f64;
                sg += pkt.orig_rgb[c + 1] as f64;
                sb += pkt.orig_rgb[c + 2] as f64;
            }
            let inv = 1.0 / (reg_pixels[r].len().max(1) as f64);
            c_lab[r] = lut.rgb_f32_to_lab(
                (sr * inv) as f32,
                (sg * inv) as f32,
                (sb * inv) as f32,
            );
        }

        let (reg_grad_thin_lock, unlocked_thin) = if v42a.shade_rag {
            let (lock, unl, cnt) = crate::v42a_rag::compute_grad_thin_lock_v42a(
                &reg_thin,
                &reg_pixels,
                &cadj,
                &c_lab,
                pkt,
                w,
                h,
            );
            v42a_stats.thin_unlocked = cnt;
            (lock, unl)
        } else {
            (reg_thin.clone(), vec![false; comp_count])
        };

        let mut visited = vec![false; comp_count];
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        for start in 0..comp_count {
            if visited[start] || reg_grad_thin_lock[start] {
                continue;
            }
            visited[start] = true;
            let mut comp = vec![start];
            let mut q = VecDeque::new();
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                for (&v, &(slen, sbar, ssde)) in &cadj[u] {
                    if visited[v] || reg_grad_thin_lock[v] || slen < 4 {
                        continue;
                    }
                    let mean_b = sbar / (slen as f32);
                    let mean_seam_de = ssde / (slen as f32);
                    let de = delta_e(c_lab[u], c_lab[v]);
                    // Protect large distinct flat panels from leaking into gradient clusters,
                    // while allowing steeper concentric shading rings + specular highlights on
                    // small shaded spheres and smooth-seam
                    // multi-band gradient splits (e.g., micro_03 blueArrow) to unite cleanly!
                    let min_a = reg_pixels[u].len().min(reg_pixels[v].len());
                    let max_a = reg_pixels[u].len().max(reg_pixels[v].len());
                    let is_small_sphere_pair = max_a <= 2400
                        && min_a <= 1200
                        && (reg_compact[u] || reg_compact[v]);
                    let is_specular_dot = is_small_sphere_pair
                        && min_a <= 160
                        && (c_lab[u].l > 70.0 || c_lab[v].l > 70.0);
                    let dl = (c_lab[u].l - c_lab[v].l).abs();
                    let is_luma_shading = min_a <= 3200
                        && max_a <= 16000
                        && slen >= 10
                        && de > 1.0
                        && (dl / de) >= 0.72;
                    let is_smooth_seam_band = slen >= 8
                        && mean_seam_de < 6.5
                        && de < 46.0
                        && ((min_a < 4000 && mean_b < 0.36) || (min_a >= 4000 && mean_b < 0.22));
                    let (b_lim, de_lim) = if min_a >= 4000 {
                        (0.20f32, 24.0f32)
                    } else if is_specular_dot {
                        (0.50f32, 46.0f32)
                    } else if is_small_sphere_pair {
                        (0.42f32, 36.0f32)
                    } else if is_luma_shading {
                        (0.34f32, 34.0f32)
                    } else {
                        (0.30f32, 24.0f32)
                    };
                    if (mean_b < b_lim && de < de_lim) || is_smooth_seam_band {
                        visited[v] = true;
                        comp.push(v);
                        q.push_back(v);
                    }
                }
            }
            clusters.push(comp);
        }

        let min_grad_area = 96 * (pkt.scale * pkt.scale) / 4; // >= 24 px^2 in 1x (catches 12-20px 3D spheres!)
        for cluster in clusters {
            let total_area: usize = cluster.iter().map(|&r| reg_pixels[r].len()).sum();
            if total_area < min_grad_area {
                continue;
            }
            let mut all_pix: Vec<usize> = Vec::with_capacity(total_area);
            for &r in &cluster {
                all_pix.extend_from_slice(&reg_pixels[r]);
            }
            let cluster_has_unlocked = v42a.shade_rag && cluster.iter().any(|&r| unlocked_thin[r]);
            if let Some((paint, is_radial)) = try_fit_gradient_v49(
                &all_pix,
                w,
                h,
                pkt.scale as f32,
                &pkt.orig_rgb,
                &pkt.boundary,
                &pkt.thin,
                pkt.config.grad_fit_tol,
                false,
                cluster_has_unlocked,
                seg_focal_lim,
            )
            .filter(|(p, _)| !cluster_has_unlocked || !crate::v42a_rag::has_poisoned_stop_dip(p))
            {
                let root = cluster[0];
                for &r in &cluster[1..] {
                    grad_dsu.union(root, r);
                }
                let root_f = grad_dsu.find(root);
                paint_override.insert(root_f, paint);
                grad_is_radial.insert(root_f, is_radial);
            } else if cluster.len() > 1 {
                // Multi-region cluster failed (e.g. an unrelated neighbor leaked in):
                // test individual members so genuine gradients are never lost, then Pass 4.5
                // greedily reunites ONLY verified-compatible gradient bands!
                for &r in &cluster {
                    if reg_pixels[r].len() < min_grad_area {
                        continue;
                    }
                    let is_unl = v42a.shade_rag && unlocked_thin[r];
                    if let Some((paint, is_radial)) = try_fit_gradient_v49(
                        &reg_pixels[r],
                        w,
                        h,
                        pkt.scale as f32,
                        &pkt.orig_rgb,
                        &pkt.boundary,
                        &pkt.thin,
                        pkt.config.grad_fit_tol,
                        false,
                        is_unl,
                        seg_focal_lim,
                    )
                    .filter(|(p, _)| !is_unl || !crate::v42a_rag::has_poisoned_stop_dip(p))
                    {
                        paint_override.insert(r, paint);
                        grad_is_radial.insert(r, is_radial);
                    }
                }
            }
        }

        // Pass 4.5: Verified Smooth-Seam & Parallel-Axis Gradient Band Reunification (up to 6 sweeps).
        // Unites adjacent gradient bands (e.g., split multi-stop gradient arrows or 3D cylinder
        // specular highlights) ONLY when their combined union fits a single analytical gradient!
        let mut root_pix: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for r in 0..comp_count {
            let rt = grad_dsu.find(r);
            root_pix.entry(rt).or_default().extend_from_slice(&reg_pixels[r]);
        }

        // V42A Mechanism 3: Curvature & Color-Gradient-Aware Hierarchical RAG Clustering
        if v42a.shade_rag {
            crate::v42a_rag::run_shading_aware_hierarchical_rag_with_focal(
                comp_count,
                &labels,
                &reg_pixels,
                &cadj,
                &reg_grad_thin_lock,
                &unlocked_thin,
                &reg_compact,
                &mut root_pix,
                &mut paint_override,
                &mut grad_is_radial,
                &mut grad_dsu.parent,
                pkt,
                &lut,
                w,
                h,
                seg_focal_lim,
                &mut v42a_stats,
            );
        }
        let lin_axis = |p: &Paint| -> Option<(f32, f32)> {
            if let Paint::LinearGradient { x1, y1, x2, y2, .. } = p {
                let dx = x2 - x1;
                let dy = y2 - y1;
                let len = (dx * dx + dy * dy).sqrt();
                if len > 1e-3 {
                    return Some((dx / len, dy / len));
                }
            }
            None
        };
        let mut root_ver_p45: Vec<u32> = vec![0; comp_count];
        let mut failed_p45_ver: std::collections::HashMap<(usize, usize), (u32, u32)> = std::collections::HashMap::new();
        for _sweep in 0..6 {
            let mut merged_any = false;
            // Collect deterministic candidate pairs (ra < rb) with smooth shared seam
            let mut pair_seam: BTreeMap<(usize, usize), (u32, f32, f32)> = BTreeMap::new();
            for u in 0..comp_count {
                if reg_grad_thin_lock[u] {
                    continue;
                }
                let ru = grad_dsu.find(u);
                for (&v, &(slen, sbar, ssde)) in &cadj[u] {
                    if reg_grad_thin_lock[v] {
                        continue;
                    }
                    let rv = grad_dsu.find(v);
                    if ru >= rv {
                        continue;
                    }
                    let e = pair_seam.entry((ru, rv)).or_insert((0, 0.0, 0.0));
                    e.0 += slen;
                    e.1 += sbar;
                    e.2 += ssde;
                }
            }
            let mut cands: Vec<(f32, usize, usize)> = Vec::new();
            for ((ru, rv), (slen, sbar, ssde)) in pair_seam {
                if slen < 8 {
                    continue;
                }
                let pu_opt = paint_override.get(&ru);
                let pv_opt = paint_override.get(&rv);
                if pu_opt.is_none() && pv_opt.is_none() {
                    continue;
                }
                let mean_b = sbar / (slen as f32);
                let mean_sde = ssde / (slen as f32);
                let both_grad = pu_opt.is_some() && pv_opt.is_some();
                let parallel_lin = match (pu_opt.and_then(lin_axis), pv_opt.and_then(lin_axis)) {
                    (Some((ax, ay)), Some((bx, by))) => (ax * bx + ay * by).abs() > 0.94,
                    _ => false,
                };
                let seam_ok = (mean_sde < 7.5 && mean_b < 0.42)
                    || (both_grad && mean_sde < 11.0 && mean_b < 0.48)
                    || (parallel_lin && mean_sde < 14.0 && mean_b < 0.68);
                if seam_ok {
                    cands.push((mean_sde + mean_b * 10.0, ru, rv));
                }
            }
            cands.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (_, ru_raw, rv_raw) in cands {
                let ru = grad_dsu.find(ru_raw);
                let rv = grad_dsu.find(rv_raw);
                if ru == rv {
                    continue;
                }
                let key = if ru < rv { (ru, rv) } else { (rv, ru) };
                let cur_ver = (root_ver_p45[key.0], root_ver_p45[key.1]);
                if failed_p45_ver.get(&key) == Some(&cur_ver) {
                    continue;
                }
                let Some(pu) = root_pix.get(&ru) else { continue; };
                let Some(pv) = root_pix.get(&rv) else { continue; };
                let mut combined = Vec::with_capacity(pu.len() + pv.len());
                combined.extend_from_slice(pu);
                combined.extend_from_slice(pv);
                if let Some((paint, is_radial)) = try_fit_gradient_v49(
                    &combined,
                    w,
                    h,
                    pkt.scale as f32,
                    &pkt.orig_rgb,
                    &pkt.boundary,
                    &pkt.thin,
                    pkt.config.grad_fit_tol * 0.90,
                    false,
                    false,
                    seg_focal_lim,
                ) {
                    let keep = grad_dsu.union(ru, rv);
                    let drop = if keep == ru { rv } else { ru };
                    paint_override.remove(&drop);
                    grad_is_radial.remove(&drop);
                    paint_override.insert(keep, paint);
                    grad_is_radial.insert(keep, is_radial);
                    root_pix.remove(&drop);
                    root_pix.insert(keep, combined);
                    root_ver_p45[keep] += 1;
                    root_ver_p45[drop] += 1;
                    merged_any = true;
                } else {
                    failed_p45_ver.insert(key, cur_ver);
                }
            }
            if !merged_any {
                break;
            }
        }

        // Pass 4.6 (V10): Isolated 3D Sphere-Object Gradient Unification.
        // Detects isolated circular foreground islands currently shattered into 2..12 shaded
        // crescents/highlights (e.g. 12-40px red/blue/pink/silver 3D nanospheres surrounded by a
        // uniform background) and unifies them into 1 single `<circle>` with an off-center focal
        // `<radialGradient>`. Strictly rejects badges with text (`P`, `QC`), bordered flat icons,
        // and multi-hue Janus spheres via circularity + single-hue + radial photometric R^2 gates!
        {
            let scale_f = pkt.scale as f32;
            let scale2 = (pkt.scale * pkt.scale) as usize;
            let bg_min_area = 400 * scale2;
            let min_sphere_area = 45 * scale2;
            let max_sphere_area = 2600 * scale2;

            // Precompute large/border background roots so `root_pix` can be mutated inside the loop
            let mut bg_roots: std::collections::HashSet<usize> = std::collections::HashSet::new();
            for (&rt, pix) in &root_pix {
                let tb = pix.iter().any(|&idx| {
                    let x = idx % w;
                    let y = idx / w;
                    x == 0 || y == 0 || x + 1 == w || y + 1 == h
                });
                if pix.len() >= bg_min_area || tb {
                    bg_roots.insert(rt);
                }
            }
            let is_bg_root = |rt: usize| -> bool { bg_roots.contains(&rt) };

            // Build root-level adjacency lengths from `cadj`
            let mut radj: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
            for u in 0..comp_count {
                let ru = grad_dsu.find(u);
                for (&v, &(slen, _, _)) in &cadj[u] {
                    let rv = grad_dsu.find(v);
                    if ru != rv {
                        *radj.entry(ru).or_default().entry(rv).or_insert(0) += slen;
                    }
                }
            }

            let mut isl_vis: BTreeMap<usize, bool> = BTreeMap::new();
            let all_roots: Vec<usize> = root_pix.keys().copied().collect();
            for start_rt in all_roots {
                if is_bg_root(start_rt) || isl_vis.get(&start_rt).copied().unwrap_or(false) {
                    continue;
                }
                let mut island: Vec<usize> = Vec::new();
                let mut q: VecDeque<usize> = VecDeque::new();
                isl_vis.insert(start_rt, true);
                q.push_back(start_rt);
                let mut too_big = false;
                let mut tot_area = 0usize;
                while let Some(u) = q.pop_front() {
                    island.push(u);
                    tot_area += root_pix.get(&u).map_or(0, |p| p.len());
                    if tot_area > max_sphere_area || island.len() > 14 {
                        too_big = true;
                    }
                    if let Some(nbrs) = radj.get(&u) {
                        for (&v, &slen) in nbrs {
                            if slen == 0 || is_bg_root(v) || isl_vis.get(&v).copied().unwrap_or(false) {
                                continue;
                            }
                            isl_vis.insert(v, true);
                            q.push_back(v);
                        }
                    }
                }
                if too_big || island.len() < 2 || tot_area < min_sphere_area {
                    continue;
                }
                // Check exterior boundary touches background roots (>= 92%)
                let isl_set: std::collections::HashSet<usize> = island.iter().copied().collect();
                let mut ext_tot = 0u32;
                let mut ext_bg = 0u32;
                for &u in &island {
                    if let Some(nbrs) = radj.get(&u) {
                        for (&v, &slen) in nbrs {
                            if !isl_set.contains(&v) {
                                ext_tot += slen;
                                if is_bg_root(v) {
                                    ext_bg += slen;
                                }
                            }
                        }
                    }
                }
                if ext_tot < 20 || (ext_bg as f32) < 0.92 * (ext_tot as f32) {
                    continue;
                }

                // Assemble combined pixels and test strict circular outer silhouette
                let mut comb: Vec<usize> = Vec::with_capacity(tot_area);
                let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
                for &u in &island {
                    if let Some(pix) = root_pix.get(&u) {
                        for &idx in pix {
                            comb.push(idx);
                            let px = idx % w;
                            let py = idx / w;
                            if px < x0 { x0 = px; }
                            if px > x1 { x1 = px; }
                            if py < y0 { y0 = py; }
                            if py > y1 { y1 = py; }
                        }
                    }
                }
                let bw = ((x1 - x0 + 1) as f32) / scale_f;
                let bh = ((y1 - y0 + 1) as f32) / scale_f;
                if bw < 8.0 || bh < 8.0 || bw.min(bh) / bw.max(bh) < 0.84 {
                    continue;
                }
                let cx = ((x0 + x1) as f32 * 0.5 + 0.5) / scale_f;
                let cy = ((y0 + y1) as f32 * 0.5 + 0.5) / scale_f;
                let r_est = 0.25 * (bw + bh);
                let area_1x = (comb.len() as f32) / (scale_f * scale_f);
                let fill_ratio = area_1x / (std::f32::consts::PI * r_est * r_est);
                if fill_ratio < 0.84 || fill_ratio > 1.12 {
                    continue;
                }

                // Measure outer perimeter radius uniformity, interior smoothness, & single-hue consistency
                let mut rad_errs: Vec<f32> = Vec::new();
                let mut sat_ab: Vec<(f32, f32)> = Vec::new();
                let mut sum_a = 0.0f32;
                let mut sum_b = 0.0f32;
                let mut inner_total = 0usize;
                let mut inner_sharp = 0usize;
                for &idx in &comb {
                    let px = idx % w;
                    let py = idx / w;
                    let fx = (px as f32 + 0.5) / scale_f;
                    let fy = (py as f32 + 0.5) / scale_f;
                    let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                    let on_ext = px == 0
                        || py == 0
                        || px + 1 == w
                        || py + 1 == h
                        || !isl_set.contains(&grad_dsu.find(labels[idx - 1] as usize))
                        || !isl_set.contains(&grad_dsu.find(labels[idx + 1] as usize))
                        || !isl_set.contains(&grad_dsu.find(labels[idx - w] as usize))
                        || !isl_set.contains(&grad_dsu.find(labels[idx + w] as usize));
                    if on_ext {
                        rad_errs.push((d - r_est).abs());
                    } else {
                        if d < 0.72 * r_est {
                            inner_total += 1;
                            if pkt.boundary[idx] >= 0.42 || pkt.thin[idx] >= 0.42 {
                                inner_sharp += 1;
                            }
                        }
                        if pkt.boundary[idx] < 0.40 {
                            let c = idx * 3;
                            let lb = lut.rgb_to_lab(pkt.orig_rgb[c], pkt.orig_rgb[c + 1], pkt.orig_rgb[c + 2]);
                            let ch = lab_chroma(lb);
                            if ch >= 14.0 {
                                sat_ab.push((lb.a / ch, lb.b / ch));
                                sum_a += lb.a / ch;
                                sum_b += lb.b / ch;
                            }
                        }
                    }
                }
                if rad_errs.len() < 16 {
                    continue;
                }
                // Interior smoothness gate: reject circular badges containing crisp text/glyphs (e.g. `P`, `QC`, `+`)!
                if inner_total >= 12 && (inner_sharp as f32) > 0.06 * (inner_total as f32) {
                    continue;
                }
                rad_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                let p90_rad = rad_errs[(rad_errs.len() * 9) / 10];
                if p90_rad > (0.09 * r_est).max(0.85) {
                    continue;
                }
                // Single-hue gate: reject multi-hue Janus spheres (e.g., half-blue / half-red)!
                if sat_ab.len() >= 16 {
                    let mn = (sum_a * sum_a + sum_b * sum_b).sqrt();
                    if mn < 1e-4 {
                        continue;
                    }
                    let ua = sum_a / mn;
                    let ub = sum_b / mn;
                    let aligned = sat_ab.iter().filter(|&&(a, b)| a * ua + b * ub >= 0.68).count();
                    if (aligned as f32) < 0.82 * (sat_ab.len() as f32) {
                        continue;
                    }
                }

                // Fit analytical radial gradient to the ENTIRE unified 3D sphere!
                let sphere_tol = pkt.config.grad_fit_tol.max(11.5);
                if let Some((paint, is_radial)) = try_fit_gradient_v49(
                    &comb,
                    w,
                    h,
                    scale_f,
                    &pkt.orig_rgb,
                    &pkt.boundary,
                    &pkt.thin,
                    sphere_tol,
                    true,
                    false,
                    seg_focal_lim,
                ) {
                    // 3D bright-specular-core gate: core stop must be the brightest part (rejects dark-center badges/bullseyes!)
                    let valid_3d_highlight = match &paint {
                        Paint::RadialGradient { stops, .. } if stops.len() >= 2 => {
                            let lum_of = |c: Rgb| -> f32 {
                                0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32
                            };
                            let l0 = lum_of(stops[0].color);
                            let l_last = lum_of(stops[stops.len() - 1].color);
                            let l_max = stops.iter().map(|s| lum_of(s.color)).fold(0.0f32, f32::max);
                            l0 >= l_last + 14.0 && l0 >= l_max - 6.0
                        }
                        _ => false,
                    };
                    if is_radial && valid_3d_highlight {
                        let mut keep = island[0];
                        for &u in &island[1..] {
                            keep = grad_dsu.union(keep, u);
                        }
                        for &u in &island {
                            if u != keep {
                                paint_override.remove(&u);
                                grad_is_radial.remove(&u);
                                root_pix.remove(&u);
                            }
                        }
                        paint_override.insert(keep, paint);
                        grad_is_radial.insert(keep, true);
                        root_pix.insert(keep, comb);
                    }
                }
            }

            // Pass 4.6b (V13): Facet-Embedded 3D Sphere Unification.
            // Recovers 3D shaded spheres embedded on small facets/bonds (where Pass 4.6's
            // `bg_min_area = 400*scale^2` exterior check aborts) by seeding from compact cores
            // and greedily absorbing same-hue / specular / dark-rim sub-regions ONLY when the
            // union strictly improves/preserves circularity and passes radial-gradient R^2!
            {
                let mut radj2: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
                let mut rperim: BTreeMap<usize, u32> = BTreeMap::new();
                for u in 0..comp_count {
                    let ru = grad_dsu.find(u);
                    for (&v, &(slen, _, _)) in &cadj[u] {
                        let rv = grad_dsu.find(v);
                        if ru != rv && slen > 0 {
                            *radj2.entry(ru).or_default().entry(rv).or_insert(0) += slen;
                            *rperim.entry(ru).or_insert(0) += slen;
                        }
                    }
                }
                let mut bg_roots2: std::collections::HashSet<usize> = std::collections::HashSet::new();
                let mut root_lab: BTreeMap<usize, Lab> = BTreeMap::new();
                for (&rt, pix) in &root_pix {
                    let tb = pix.iter().any(|&idx| {
                        let x = idx % w;
                        let y = idx / w;
                        x == 0 || y == 0 || x + 1 == w || y + 1 == h
                    });
                    if pix.len() >= bg_min_area || tb {
                        bg_roots2.insert(rt);
                    }
                    if !pix.is_empty() {
                        let mut sr = 0.0f64;
                        let mut sg = 0.0f64;
                        let mut sb = 0.0f64;
                        for &idx in pix {
                            let c = idx * 3;
                            sr += pkt.orig_rgb[c] as f64;
                            sg += pkt.orig_rgb[c + 1] as f64;
                            sb += pkt.orig_rgb[c + 2] as f64;
                        }
                        let inv = 1.0 / (pix.len() as f64);
                        let mr = (sr * inv).round().clamp(0.0, 255.0) as u8;
                        let mg = (sg * inv).round().clamp(0.0, 255.0) as u8;
                        let mb = (sb * inv).round().clamp(0.0, 255.0) as u8;
                        root_lab.insert(rt, lut.rgb_to_lab(mr, mg, mb));
                    }
                }

                let eval_circle_geom = |pix: &[usize]| -> (f32, f32, f32, f32, f32, f32, f32, f32, f32) {
                    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
                    for &idx in pix {
                        let px = idx % w;
                        let py = idx / w;
                        if px < x0 { x0 = px; }
                        if px > x1 { x1 = px; }
                        if py < y0 { y0 = py; }
                        if py > y1 { y1 = py; }
                    }
                    let bw_i = x1 - x0 + 1;
                    let bh_i = y1 - y0 + 1;
                    let bw = (bw_i as f32) / scale_f;
                    let bh = (bh_i as f32) / scale_f;
                    let aspect = bw.min(bh) / bw.max(bh).max(1e-4);
                    let cx = ((x0 + x1) as f32 * 0.5 + 0.5) / scale_f;
                    let cy = ((y0 + y1) as f32 * 0.5 + 0.5) / scale_f;
                    let r_est = 0.25 * (bw + bh);
                    let area_1x = (pix.len() as f32) / (scale_f * scale_f);
                    let fill = area_1x / (std::f32::consts::PI * r_est * r_est).max(1e-4);
                    // Measure outer silhouette via exact row/column extrema so unabsorbed internal
                    // specular holes (e.g. concentric highlight cores inside a 3D sphere) never
                    // masquerade as exterior perimeter deviations during greedy unification!
                    let mut row_min = vec![usize::MAX; bh_i];
                    let mut row_max = vec![0usize; bh_i];
                    let mut col_min = vec![usize::MAX; bw_i];
                    let mut col_max = vec![0usize; bw_i];
                    for &idx in pix {
                        let lx = (idx % w) - x0;
                        let ly = (idx / w) - y0;
                        if lx < row_min[ly] { row_min[ly] = lx; }
                        if lx > row_max[ly] { row_max[ly] = lx; }
                        if ly < col_min[lx] { col_min[lx] = ly; }
                        if ly > col_max[lx] { col_max[lx] = ly; }
                    }
                    let mut errs: Vec<f32> = Vec::new();
                    let mut sum_err = 0.0f32;
                    for &idx in pix {
                        let px = idx % w;
                        let py = idx / w;
                        let lx = px - x0;
                        let ly = py - y0;
                        if lx == row_min[ly]
                            || lx == row_max[ly]
                            || ly == col_min[lx]
                            || ly == col_max[lx]
                        {
                            let fx = (px as f32 + 0.5) / scale_f;
                            let fy = (py as f32 + 0.5) / scale_f;
                            let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                            let e = (d - r_est).abs();
                            errs.push(e);
                            sum_err += e;
                        }
                    }
                    let (mean_rel, p90) = if errs.is_empty() {
                        (1.0f32, 99.0f32)
                    } else {
                        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                        let mr = (sum_err / (errs.len() as f32)) / r_est.max(1.0);
                        let p90 = errs[(errs.len() * 9) / 10];
                        (mr, p90)
                    };
                    (bw, bh, aspect, cx, cy, r_est, fill, mean_rel, p90)
                };

                let mut seed_roots: Vec<(usize, usize)> = root_pix
                    .iter()
                    .filter(|(&rt, pix)| {
                        !bg_roots2.contains(&rt)
                            && pix.len() >= 24 * scale2
                            && pix.len() <= 950 * scale2
                    })
                    .map(|(&rt, pix)| (rt, pix.len()))
                    .collect();
                seed_roots.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                let mut used_46b: std::collections::HashSet<usize> = std::collections::HashSet::new();
                for (seed_rt, _) in seed_roots {
                    if used_46b.contains(&seed_rt) || !root_pix.contains_key(&seed_rt) {
                        continue;
                    }
                    let Some(&seed_lab) = root_lab.get(&seed_rt) else {
                        continue;
                    };
                    let mut members: Vec<usize> = vec![seed_rt];
                    let mut mset: std::collections::HashSet<usize> = std::collections::HashSet::new();
                    mset.insert(seed_rt);
                    let mut comb: Vec<usize> = root_pix[&seed_rt].clone();
                    let (sbw, sbh, sasp, _, _, _, sfill, smean, sp90) = eval_circle_geom(&comb);
                    if sbw.max(sbh) > 38.0 || sbw.min(sbh) < 5.0 || sasp < 0.50 {
                        continue;
                    }
                    let mut cur_score =
                        smean + 0.55 * (sfill - 1.0).abs() + 0.55 * (1.0 - sasp);
                    let mut cur_p90 = sp90;
                    let mut cur_fill = sfill;
                    let ch_s = lab_chroma(seed_lab);

                    for _step in 0..8 {
                        if members.len() >= 10 {
                            break;
                        }
                        // Collect candidate neighboring roots touching current `members`
                        let mut cand_shared: BTreeMap<usize, u32> = BTreeMap::new();
                        for &u in &members {
                            if let Some(nbrs) = radj2.get(&u) {
                                for (&v, &slen) in nbrs {
                                    if !mset.contains(&v)
                                        && !bg_roots2.contains(&v)
                                        && !used_46b.contains(&v)
                                        && root_pix.contains_key(&v)
                                    {
                                        *cand_shared.entry(v).or_insert(0) += slen;
                                    }
                                }
                            }
                        }
                        let mut best_v: Option<(usize, f32, f32, f32)> = None;
                        for (v, shared_len) in cand_shared {
                            let v_pix = &root_pix[&v];
                            if v_pix.len() as f32 >= 0.70 * (comb.len() as f32) {
                                continue;
                            }
                            let v_per = rperim.get(&v).copied().unwrap_or(1).max(1);
                            let touch_frac = (shared_len as f32) / (v_per as f32);
                            if touch_frac < 0.25 {
                                continue;
                            }
                            let Some(&v_lab) = root_lab.get(&v) else {
                                continue;
                            };
                            let ch_v = lab_chroma(v_lab);
                            let cos_hue = if ch_s >= 8.0 && ch_v >= 8.0 {
                                (seed_lab.a * v_lab.a + seed_lab.b * v_lab.b) / (ch_s * ch_v)
                            } else {
                                1.0
                            };
                            let same_hue = ch_s >= 8.0 && ch_v >= 8.0 && cos_hue >= 0.788;
                            let specular_hi = ch_v < 22.0 && v_lab.l > seed_lab.l + 4.0;
                            let dark_rim = (ch_v < 16.0 || (ch_s >= 8.0 && ch_v >= 8.0 && cos_hue >= 0.72))
                                && v_lab.l < seed_lab.l + 2.0;
                            if !(same_hue || specular_hi || dark_rim) {
                                continue;
                            }
                            if comb.len() + v_pix.len() > 1050 * scale2 {
                                continue;
                            }
                            let mut try_comb = Vec::with_capacity(comb.len() + v_pix.len());
                            try_comb.extend_from_slice(&comb);
                            try_comb.extend_from_slice(v_pix);
                            let (cbw, cbh, casp, _, _, cr, cfill, cmean, cp90) =
                                eval_circle_geom(&try_comb);
                            // During intermediate steps of greedy sphere assembly, a partial sphere
                            // with an unabsorbed rim-adjacent specular cavity (e.g. bright highlight
                            // near upper-left edge) can temporarily have cp90 > 1.15 while strictly
                            // improving circularity & fill toward a full circle. The strict final
                            // `p90_rad <= (0.10*r).max(0.85)` gate still enforces full circularity!
                            let p90_ok = cp90 <= (0.14 * cr).max(1.15)
                                || (cp90 <= cur_p90 + 0.25 && cfill > cur_fill + 0.03);
                            if cbw.max(cbh) > 38.0
                                || cfill < 0.62
                                || cfill > 1.15
                                || casp < 0.70
                                || !p90_ok
                            {
                                continue;
                            }
                            let cscore =
                                cmean + 0.55 * (cfill - 1.0).abs() + 0.55 * (1.0 - casp);
                            let improves =
                                cscore < cur_score - 0.005 || (touch_frac >= 0.45 && cscore <= cur_score + 0.03);
                            if improves {
                                if best_v.map_or(true, |(_, bs, _, _)| cscore < bs) {
                                    best_v = Some((v, cscore, cp90, cfill));
                                }
                            }
                        }
                        if let Some((bv, bsc, bp90, bfill)) = best_v {
                            members.push(bv);
                            mset.insert(bv);
                            comb.extend_from_slice(&root_pix[&bv]);
                            cur_score = bsc;
                            cur_p90 = bp90;
                            cur_fill = bfill;
                        } else {
                            break;
                        }
                    }

                    if members.len() < 2 {
                        continue;
                    }
                    let (mut bw, mut bh, mut aspect, mut cx, mut cy, mut r_est, mut fill_ratio, _, p90_rad) =
                        eval_circle_geom(&comb);
                    if bw < 7.0
                        || bh < 7.0
                        || bw > 38.0
                        || bh > 38.0
                        || aspect < 0.84
                        || fill_ratio < 0.84
                        || fill_ratio > 1.12
                        || p90_rad > (0.10 * r_est).max(0.85)
                    {
                        continue;
                    }

                    // V14 (WS3): Post-core dark-rim crescent absorption (at most 1 tight same-hue shadow
                    // crescent < 14% of sphere area hugging the rim, e.g., red O sphere dark shadow rim,
                    // before circular regularization snaps the unified contour to a true circle!).
                    {
                        let mut cand_rim: BTreeMap<usize, u32> = BTreeMap::new();
                        for &u in &members {
                            if let Some(nbrs) = radj2.get(&u) {
                                for (&v, &slen) in nbrs {
                                    if !mset.contains(&v)
                                        && !bg_roots2.contains(&v)
                                        && !used_46b.contains(&v)
                                        && root_pix.contains_key(&v)
                                    {
                                        *cand_rim.entry(v).or_insert(0) += slen;
                                    }
                                }
                            }
                        }
                        let mut best_rim: Option<(usize, f32)> = None;
                        for (v, shared_len) in cand_rim {
                            let v_pix = &root_pix[&v];
                            if (v_pix.len() as f32) > 0.14 * (comb.len() as f32) {
                                continue;
                            }
                            let v_per = rperim.get(&v).copied().unwrap_or(1).max(1);
                            if (shared_len as f32) / (v_per as f32) < 0.35 {
                                continue;
                            }
                            let Some(&v_lab) = root_lab.get(&v) else {
                                continue;
                            };
                            let ch_v = lab_chroma(v_lab);
                            let cos_hue = if ch_s >= 8.0 && ch_v >= 8.0 {
                                (seed_lab.a * v_lab.a + seed_lab.b * v_lab.b) / (ch_s * ch_v)
                            } else {
                                0.0
                            };
                            if !(cos_hue >= 0.78 && v_lab.l < seed_lab.l - 8.0) {
                                continue;
                            }
                            let mut try_comb = Vec::with_capacity(comb.len() + v_pix.len());
                            try_comb.extend_from_slice(&comb);
                            try_comb.extend_from_slice(v_pix);
                            let (cbw, cbh, casp, _, _, cr, cfill, _, cp90) =
                                eval_circle_geom(&try_comb);
                            if cbw <= 38.0
                                && cbh <= 38.0
                                && casp >= 0.84
                                && cfill >= 0.82
                                && cfill <= 1.14
                                && cp90 <= (0.18 * cr).max(1.30)
                            {
                                if best_rim.map_or(true, |(_, bp)| cp90 < bp) {
                                    best_rim = Some((v, cp90));
                                }
                            }
                        }
                        if let Some((rv, _)) = best_rim {
                            members.push(rv);
                            mset.insert(rv);
                            comb.extend_from_slice(&root_pix[&rv]);
                            let g = eval_circle_geom(&comb);
                            bw = g.0;
                            bh = g.1;
                            aspect = g.2;
                            cx = g.3;
                            cy = g.4;
                            r_est = g.5;
                            fill_ratio = g.6;
                        }
                    }
                    let _ = (bw, bh, aspect, fill_ratio);

                    // Interior smoothness + single-hue consistency gates (identical to Pass 4.6)
                    let mut sat_ab: Vec<(f32, f32)> = Vec::new();
                    let mut sum_a = 0.0f32;
                    let mut sum_b = 0.0f32;
                    let mut inner_total = 0usize;
                    let mut inner_sharp = 0usize;
                    for &idx in &comb {
                        let px = idx % w;
                        let py = idx / w;
                        let fx = (px as f32 + 0.5) / scale_f;
                        let fy = (py as f32 + 0.5) / scale_f;
                        let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                        if d < 0.72 * r_est {
                            inner_total += 1;
                            if pkt.boundary[idx] >= 0.42 || pkt.thin[idx] >= 0.42 {
                                inner_sharp += 1;
                            }
                        }
                        if pkt.boundary[idx] < 0.40 {
                            let c = idx * 3;
                            let lb = lut.rgb_to_lab(
                                pkt.orig_rgb[c],
                                pkt.orig_rgb[c + 1],
                                pkt.orig_rgb[c + 2],
                            );
                            let ch = lab_chroma(lb);
                            if ch >= 14.0 {
                                sat_ab.push((lb.a / ch, lb.b / ch));
                                sum_a += lb.a / ch;
                                sum_b += lb.b / ch;
                            }
                        }
                    }
                    if r_est >= 9.0
                        && inner_total >= 12
                        && (inner_sharp as f32) > 0.06 * (inner_total as f32)
                    {
                        continue;
                    }
                    if sat_ab.len() >= 16 {
                        let mn = (sum_a * sum_a + sum_b * sum_b).sqrt();
                        if mn < 1e-4 {
                            continue;
                        }
                        let ua = sum_a / mn;
                        let ub = sum_b / mn;
                        let aligned = sat_ab.iter().filter(|&&(a, b)| a * ua + b * ub >= 0.68).count();
                        if (aligned as f32) < 0.82 * (sat_ab.len() as f32) {
                            continue;
                        }
                    }

                    let sphere_tol = if r_est < 8.5 {
                        pkt.config.grad_fit_tol.max(15.5)
                    } else {
                        pkt.config.grad_fit_tol.max(12.5)
                    };
                    if let Some((paint, is_radial)) = try_fit_gradient_v49(
                        &comb,
                        w,
                        h,
                        scale_f,
                        &pkt.orig_rgb,
                        &pkt.boundary,
                        &pkt.thin,
                        sphere_tol,
                        true,
                        false,
                        seg_focal_lim,
                    ) {
                        let valid_3d_highlight = match &paint {
                            Paint::RadialGradient { stops, .. } if stops.len() >= 2 => {
                                let lum_of = |c: Rgb| -> f32 {
                                    0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32
                                };
                                let l0 = lum_of(stops[0].color);
                                let l_last = lum_of(stops[stops.len() - 1].color);
                                let l_max = stops.iter().map(|s| lum_of(s.color)).fold(0.0f32, f32::max);
                                l0 >= l_last + 12.0 && l0 >= l_max - 6.0
                            }
                            _ => false,
                        };
                        if is_radial && valid_3d_highlight {
                            let mut keep = members[0];
                            for &u in &members[1..] {
                                keep = grad_dsu.union(keep, u);
                            }
                            for &u in &members {
                                used_46b.insert(u);
                                if u != keep {
                                    paint_override.remove(&u);
                                    grad_is_radial.remove(&u);
                                    root_pix.remove(&u);
                                }
                            }
                            paint_override.insert(keep, paint);
                            grad_is_radial.insert(keep, true);
                            root_pix.insert(keep, comb);
                        }
                    }
                }
            }
        }

        for &is_rad in grad_is_radial.values() {
            if is_rad {
                stats_radial_grads += 1;
            } else {
                stats_linear_grads += 1;
            }
        }

        for lbl in &mut labels {
            *lbl = grad_dsu.find(*lbl as usize) as i32;
        }
    }

    // Compact labels after gradient merges
    let mut final_map = vec![-1i32; comp_count];
    let mut final_count = 0usize;
    for &lbl in &labels {
        let r = lbl as usize;
        if final_map[r] < 0 {
            final_map[r] = final_count as i32;
            final_count += 1;
        }
    }
    let mut final_paints: Vec<Option<Paint>> = vec![None; final_count];
    for (old_r, paint) in paint_override {
        let root = grad_dsu.find(old_r);
        let nr = final_map[root];
        if nr >= 0 {
            final_paints[nr as usize] = Some(paint);
        }
    }
    for lbl in &mut labels {
        *lbl = final_map[*lbl as usize];
    }

    // Pass 4.5: Post-Gradient High-Variance Solid Re-Splitting.
    // Whenever a non-gradient Solid region (where linear/radial gradient fitting failed, e.g. a
    // chain of 20 touching 3D carbon spheres merged into one flat #505050 slab!) still carries
    // massive internal luminance variance (interior solid_rmse >= 14.5 AND p90-p10 >= 42), split
    // it cleanly into 2-3 smooth luminance bands (dark shadow / midtone / highlight) so fine 3D
    // micro-sphere shading is faithfully preserved without ever touching gradients or flat fills!
    {
        let mut r_pix_post: Vec<Vec<usize>> = vec![Vec::new(); final_count];
        for (idx, &lbl) in labels.iter().enumerate() {
            r_pix_post[lbl as usize].push(idx);
        }
        let scale2 = (pkt.scale * pkt.scale) as usize;
        let min_area_2x = 120 * scale2;
        let mut next_lbl = final_count;
        let mut extra_paints: Vec<Option<Paint>> = Vec::new();
        let mut sub_bin = vec![255u8; n];
        let mut sub_smooth = vec![255u8; n];
        let mut vis = vec![0u32; n];
        let mut vis_stamp = 1u32;

        for r in 0..final_count {
            if final_paints[r].is_some() || r_pix_post[r].len() < min_area_2x {
                continue;
            }
            // Measure strictly interior (non-boundary) luminance spread on orig_rgb
            let mut int_rgb: Vec<[f32; 3]> = Vec::new();
            let mut int_lum: Vec<f32> = Vec::new();
            let r_i32 = r as i32;
            for &idx in &r_pix_post[r] {
                let x = idx % w;
                let y = idx / w;
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    continue;
                }
                if pkt.boundary[idx] > 0.32 {
                    continue;
                }
                if labels[idx - 1] != r_i32
                    || labels[idx + 1] != r_i32
                    || labels[idx - w] != r_i32
                    || labels[idx + w] != r_i32
                {
                    continue;
                }
                let c = idx * 3;
                let rv = pkt.orig_rgb[c] as f32;
                let gv = pkt.orig_rgb[c + 1] as f32;
                let bv = pkt.orig_rgb[c + 2] as f32;
                int_rgb.push([rv, gv, bv]);
                int_lum.push(0.299 * rv + 0.587 * gv + 0.114 * bv);
            }
            if int_lum.len() < 48 {
                continue;
            }
            let inv = 1.0 / (int_rgb.len() as f64);
            let mr = int_rgb.iter().map(|c| c[0] as f64).sum::<f64>() * inv;
            let mg = int_rgb.iter().map(|c| c[1] as f64).sum::<f64>() * inv;
            let mb = int_rgb.iter().map(|c| c[2] as f64).sum::<f64>() * inv;
            let sse: f64 = int_rgb
                .iter()
                .map(|c| {
                    let dr = c[0] as f64 - mr;
                    let dg = c[1] as f64 - mg;
                    let db = c[2] as f64 - mb;
                    (dr * dr + dg * dg + db * db) / 3.0
                })
                .sum();
            let solid_rmse = (sse * inv).sqrt() as f32;
            int_lum.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            let p10 = int_lum[int_lum.len() / 10];
            let p90 = int_lum[(int_lum.len() * 9) / 10];
            let lum_span = p90 - p10;
            if solid_rmse < 14.5 || lum_span < 42.0 {
                continue;
            }

            // 1D K-means on luminance (k=3 if span >= 72 else k=2)
            let k = if lum_span >= 72.0 { 3usize } else { 2usize };
            let mut centers: Vec<f32> = if k == 3 {
                vec![p10, 0.5 * (p10 + p90), p90]
            } else {
                vec![p10, p90]
            };
            for _it in 0..8 {
                let mut sums = vec![0.0f64; k];
                let mut cnts = vec![0usize; k];
                for &lv in &int_lum {
                    let mut best_c = 0usize;
                    let mut best_d = (lv - centers[0]).abs();
                    for ci in 1..k {
                        let d = (lv - centers[ci]).abs();
                        if d < best_d {
                            best_d = d;
                            best_c = ci;
                        }
                    }
                    sums[best_c] += lv as f64;
                    cnts[best_c] += 1;
                }
                for ci in 0..k {
                    if cnts[ci] > 0 {
                        centers[ci] = (sums[ci] / cnts[ci] as f64) as f32;
                    }
                }
            }
            // Verify clusters are meaningfully separated (>= 24 luminance apart)
            centers.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            if (centers[k - 1] - centers[0]) < 32.0 {
                continue;
            }

            // Assign each pixel in region `r` to nearest luminance cluster
            for &idx in &r_pix_post[r] {
                let c = idx * 3;
                let lv = 0.299 * (pkt.orig_rgb[c] as f32)
                    + 0.587 * (pkt.orig_rgb[c + 1] as f32)
                    + 0.114 * (pkt.orig_rgb[c + 2] as f32);
                let mut best_c = 0usize;
                let mut best_d = (lv - centers[0]).abs();
                for ci in 1..k {
                    let d = (lv - centers[ci]).abs();
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                sub_bin[idx] = best_c as u8;
            }
            // 1 pass of 3x3 majority smoothing strictly inside `r` to keep sub-band boundaries clean
            for &idx in &r_pix_post[r] {
                let x = idx % w;
                let y = idx / w;
                let mut votes = [0u8; 3];
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if labels[nidx] == r_i32 && sub_bin[nidx] < 3 {
                            votes[sub_bin[nidx] as usize] += 1;
                        }
                    }
                }
                let mut best_b = sub_bin[idx];
                let mut best_v = votes[best_b as usize];
                for ci in 0..k {
                    if votes[ci] > best_v {
                        best_v = votes[ci];
                        best_b = ci as u8;
                    }
                }
                sub_smooth[idx] = best_b;
            }
            for &idx in &r_pix_post[r] {
                sub_bin[idx] = sub_smooth[idx];
            }

            // Extract 4-connected components per bin inside `r` and absorb tiny (< 12px) speckles
            vis_stamp += 1;
            let mut comps: Vec<(u8, Vec<usize>)> = Vec::new();
            let mut q: VecDeque<usize> = VecDeque::new();
            for &start in &r_pix_post[r] {
                if vis[start] == vis_stamp {
                    continue;
                }
                let b0 = sub_bin[start];
                vis[start] = vis_stamp;
                q.clear();
                q.push_back(start);
                let mut cpix = Vec::new();
                while let Some(u) = q.pop_front() {
                    cpix.push(u);
                    let ux = u % w;
                    let uy = u / w;
                    let nbrs = [
                        if ux > 0 { Some(u - 1) } else { None },
                        if ux + 1 < w { Some(u + 1) } else { None },
                        if uy > 0 { Some(u - w) } else { None },
                        if uy + 1 < h { Some(u + w) } else { None },
                    ];
                    for nopt in nbrs {
                        if let Some(nu) = nopt {
                            if labels[nu] == r_i32 && vis[nu] != vis_stamp && sub_bin[nu] == b0 {
                                vis[nu] = vis_stamp;
                                q.push_back(nu);
                            }
                        }
                    }
                }
                comps.push((b0, cpix));
            }
            // Absorb tiny < 12px sub-speckles into adjacent bin inside `r`
            for (b0, cpix) in &comps {
                if cpix.len() < 12 {
                    let mut adj_votes = [0usize; 3];
                    for &u in cpix {
                        let ux = u % w;
                        let uy = u / w;
                        for nopt in [
                            if ux > 0 { Some(u - 1) } else { None },
                            if ux + 1 < w { Some(u + 1) } else { None },
                            if uy > 0 { Some(u - w) } else { None },
                            if uy + 1 < h { Some(u + w) } else { None },
                        ] {
                            if let Some(nu) = nopt {
                                if labels[nu] == r_i32 && sub_bin[nu] != *b0 && sub_bin[nu] < 3 {
                                    adj_votes[sub_bin[nu] as usize] += 1;
                                }
                            }
                        }
                    }
                    let mut best_nb = *b0;
                    let mut best_v = 0usize;
                    for ci in 0..k {
                        if adj_votes[ci] > best_v {
                            best_v = adj_votes[ci];
                            best_nb = ci as u8;
                        }
                    }
                    if best_nb != *b0 {
                        for &u in cpix {
                            sub_bin[u] = best_nb;
                        }
                    }
                }
            }

            // Re-extract clean 4-connected components and assign region IDs (first keeps `r`)
            vis_stamp += 1;
            let mut first_comp = true;
            for &start in &r_pix_post[r] {
                if vis[start] == vis_stamp {
                    continue;
                }
                let b0 = sub_bin[start];
                vis[start] = vis_stamp;
                q.clear();
                q.push_back(start);
                let mut cpix = Vec::new();
                while let Some(u) = q.pop_front() {
                    cpix.push(u);
                    let ux = u % w;
                    let uy = u / w;
                    for nopt in [
                        if ux > 0 { Some(u - 1) } else { None },
                        if ux + 1 < w { Some(u + 1) } else { None },
                        if uy > 0 { Some(u - w) } else { None },
                        if uy + 1 < h { Some(u + w) } else { None },
                    ] {
                        if let Some(nu) = nopt {
                            if labels[nu] == r_i32 && vis[nu] != vis_stamp && sub_bin[nu] == b0 {
                                vis[nu] = vis_stamp;
                                q.push_back(nu);
                            }
                        }
                    }
                }
                if first_comp {
                    first_comp = false;
                } else {
                    let nl = next_lbl as i32;
                    next_lbl += 1;
                    extra_paints.push(None);
                    for &u in &cpix {
                        labels[u] = nl;
                    }
                }
            }
            // Clear sub_bin markers for this region
            for &idx in &r_pix_post[r] {
                sub_bin[idx] = 255;
            }
        }
        if !extra_paints.is_empty() {
            final_count = next_lbl;
            final_paints.extend(extra_paints);
        }
    }

    // Build RegionInfo with Interior-Core + Contrast-Anchored Unbiased Color Sampling:
    // - Regions with >= 3 strict interior pixels: pure 4-connected interior orig_rgb.
    // - Thin 1px font stems / hairlines (< 3 strict interior pixels): find dominant surrounding
    //   background color from largest shared-border neighbor and average the top 30% pixels
    //   most contrasting from that background (0.30*orig + 0.70*clean) -> recovers true jet-black
    //   & vivid colored ink on 1px glyphs instead of washed-out AA gray!
    let mut areas = vec![0usize; final_count];
    let mut sr = vec![0.0f64; final_count];
    let mut sg = vec![0.0f64; final_count];
    let mut sb = vec![0.0f64; final_count];
    let mut int_sr = vec![0.0f64; final_count];
    let mut int_sg = vec![0.0f64; final_count];
    let mut int_sb = vec![0.0f64; final_count];
    let mut int_cnt = vec![0usize; final_count];
    let mut cl_sr = vec![0.0f64; final_count];
    let mut cl_sg = vec![0.0f64; final_count];
    let mut cl_sb = vec![0.0f64; final_count];
    let mut sth = vec![0.0f64; final_count];
    let mut tborder = vec![false; final_count];
    let mut bboxes = vec![[w, h, 0usize, 0usize]; final_count];
    let mut f_adj: Vec<BTreeMap<usize, u32>> = vec![BTreeMap::new(); final_count];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let lbl = labels[idx];
            let r = lbl as usize;
            let c = idx * 3;
            let or = pkt.orig_rgb[c] as f64;
            let og = pkt.orig_rgb[c + 1] as f64;
            let ob = pkt.orig_rgb[c + 2] as f64;
            areas[r] += 1;
            sr[r] += or;
            sg[r] += og;
            sb[r] += ob;
            cl_sr[r] += pkt.clean_rgb[c] as f64;
            cl_sg[r] += pkt.clean_rgb[c + 1] as f64;
            cl_sb[r] += pkt.clean_rgb[c + 2] as f64;
            sth[r] += pkt.thin[idx] as f64;
            let is_interior = x > 0
                && x + 1 < w
                && y > 0
                && y + 1 < h
                && labels[idx - 1] == lbl
                && labels[idx + 1] == lbl
                && labels[idx - w] == lbl
                && labels[idx + w] == lbl;
            if is_interior && pkt.boundary[idx] < 0.45 {
                int_sr[r] += or;
                int_sg[r] += og;
                int_sb[r] += ob;
                int_cnt[r] += 1;
            }
            if x + 1 < w {
                let nb = labels[idx + 1] as usize;
                if nb != r {
                    *f_adj[r].entry(nb).or_insert(0) += 1;
                    *f_adj[nb].entry(r).or_insert(0) += 1;
                }
            }
            if y + 1 < h {
                let nb = labels[idx + w] as usize;
                if nb != r {
                    *f_adj[r].entry(nb).or_insert(0) += 1;
                    *f_adj[nb].entry(r).or_insert(0) += 1;
                }
            }
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                tborder[r] = true;
            }
            let bb = &mut bboxes[r];
            if x < bb[0] { bb[0] = x; }
            if y < bb[1] { bb[1] = y; }
            if x + 1 > bb[2] { bb[2] = x + 1; }
            if y + 1 > bb[3] { bb[3] = y + 1; }
        }
    }

    // Gather pixel lists for thin/zero-interior regions needing contrast-anchored sampling
    // (including 1.5px-wide font stems where int_cnt is only 3..23 and still AA-diluted in orig_rgb!)
    let mut is_thin_final = vec![false; final_count];
    for r in 0..final_count {
        is_thin_final[r] = (sth[r] / (areas[r].max(1) as f64)) > 0.38;
    }
    let mut thin_pix: Vec<Vec<usize>> = vec![Vec::new(); final_count];
    for (idx, &lbl) in labels.iter().enumerate() {
        let r = lbl as usize;
        if int_cnt[r] < 3 || (is_thin_final[r] && int_cnt[r] < 24 && areas[r] <= 600) {
            thin_pix[r].push(idx);
        }
    }

    // Preliminary interior/clean colors for neighbor background lookup
    let mut approx_rgb = vec![[255.0f32; 3]; final_count];
    for r in 0..final_count {
        if int_cnt[r] >= 3 {
            let iinv = 1.0 / (int_cnt[r] as f64);
            approx_rgb[r] = [
                (int_sr[r] * iinv) as f32,
                (int_sg[r] * iinv) as f32,
                (int_sb[r] * iinv) as f32,
            ];
        } else {
            let inv = 1.0 / (areas[r].max(1) as f64);
            approx_rgb[r] = [
                (cl_sr[r] * inv) as f32,
                (cl_sg[r] * inv) as f32,
                (cl_sb[r] * inv) as f32,
            ];
        }
    }

    let mut final_regions: Vec<RegionInfo> = Vec::with_capacity(final_count);
    for r in 0..final_count {
        let inv = 1.0 / (areas[r].max(1) as f64);
        let use_contrast_core = !thin_pix[r].is_empty()
            && (int_cnt[r] < 3 || (is_thin_final[r] && int_cnt[r] < 24 && areas[r] <= 600));
        let mean_rgb = if !use_contrast_core && int_cnt[r] >= 3 {
            let iinv = 1.0 / (int_cnt[r] as f64);
            Rgb::from_f32(
                (int_sr[r] * iinv) as f32,
                (int_sg[r] * iinv) as f32,
                (int_sb[r] * iinv) as f32,
            )
        } else if !thin_pix[r].is_empty() {
            // Find dominant enclosing background color (largest shared-border neighbor)
            let bg_rgb = f_adj[r]
                .iter()
                .max_by_key(|&(&nb, &slen)| (slen, areas[nb]))
                .map(|(&nb, _)| approx_rgb[nb])
                .unwrap_or([255.0, 255.0, 255.0]);
            let mut scored: Vec<(f32, [f32; 3])> = Vec::with_capacity(thin_pix[r].len());
            for &idx in &thin_pix[r] {
                let c = idx * 3;
                let br = 0.30 * (pkt.orig_rgb[c] as f32) + 0.70 * (pkt.clean_rgb[c] as f32);
                let bg = 0.30 * (pkt.orig_rgb[c + 1] as f32) + 0.70 * (pkt.clean_rgb[c + 1] as f32);
                let bb = 0.30 * (pkt.orig_rgb[c + 2] as f32) + 0.70 * (pkt.clean_rgb[c + 2] as f32);
                let d2 = (br - bg_rgb[0]).powi(2)
                    + (bg - bg_rgb[1]).powi(2)
                    + (bb - bg_rgb[2]).powi(2);
                scored.push((d2, [br, bg, bb]));
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let take = ((scored.len() * 3 + 9) / 10).clamp(1, scored.len());
            let mut tr = 0.0f64;
            let mut tg = 0.0f64;
            let mut tb = 0.0f64;
            for &(_, rgb) in &scored[..take] {
                tr += rgb[0] as f64;
                tg += rgb[1] as f64;
                tb += rgb[2] as f64;
            }
            let tinv = 1.0 / (take as f64);
            Rgb::from_f32((tr * tinv) as f32, (tg * tinv) as f32, (tb * tinv) as f32)
        } else {
            Rgb::from_f32(
                ((0.35 * sr[r] + 0.65 * cl_sr[r]) * inv) as f32,
                ((0.35 * sg[r] + 0.65 * cl_sg[r]) * inv) as f32,
                ((0.35 * sb[r] + 0.65 * cl_sb[r]) * inv) as f32,
            )
        };
        let paint = final_paints[r].clone().unwrap_or(Paint::Solid(mean_rgb));
        final_regions.push(RegionInfo {
            id: r,
            area: areas[r],
            paint,
            mean_rgb,
            is_thin: (sth[r] * inv) > 0.38,
            touches_border: tborder[r],
            bbox: bboxes[r],
        });
    }

    // Pass 5: Tiered Area-Weighted Perceptual Palette Consolidation (preserves faint pastel panels!)
    if pkt.config.enable_palette_snap {
        if v42a.pal_exempt {
            let shaded_mask = crate::v42a_rag::compute_shaded_region_mask(
                &final_regions,
                &labels,
                pkt,
                &lut,
                w,
                h,
            );
            v42a_stats.pal_exempt_regions = shaded_mask.iter().filter(|&&b| b).count();
            crate::v42a_rag::consolidate_palette_tiered_v42a(
                &mut final_regions,
                &shaded_mask,
                &lut,
                pkt.config.palette_de,
                pkt.config.max_colors,
                pkt.scale,
            );
        } else {
            consolidate_palette_tiered(
                &mut final_regions,
                &lut,
                pkt.config.palette_de,
                pkt.config.max_colors,
                pkt.scale,
            );
        }
    }

    // Determine dominant canvas border color for zero-leak backdrop rect
    let mut border_counts: BTreeMap<Rgb, usize> = BTreeMap::new();
    for x in 0..w {
        for &y in &[0usize, h - 1] {
            let r = labels[y * w + x] as usize;
            *border_counts.entry(final_regions[r].mean_rgb).or_insert(0) += 1;
        }
    }
    for y in 0..h {
        for &x in &[0usize, w - 1] {
            let r = labels[y * w + x] as usize;
            *border_counts.entry(final_regions[r].mean_rgb).or_insert(0) += 1;
        }
    }
    let bg_color = border_counts
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(c, _)| c)
        .unwrap_or(Rgb { r: 255, g: 255, b: 255 });

    let mut result = SegmentationResult {
        w2: w,
        h2: h,
        labels,
        regions: final_regions,
        bg_color,
        stats_initial_regions,
        stats_after_rag,
        stats_linear_grads,
        stats_radial_grads,
    };

    // Pass 5.5: Topological Same-Color Merge (fuses newly-identical adjacent Solid regions!)
    if pkt.config.enable_palette_snap {
        recompact_and_merge_same_color(&mut result, pkt);
    }

    // Pass 5.5b (V14 WS4b): Ultra-Low-Contrast Thin-Sliver Absorption.
    // Absorbs noisy ultra-low-contrast thin ribbons (w <= 2.6px, DeltaE < 5.5, dRGB < 22)
    // flanked on BOTH sides by the exact same flat Solid color (e.g. faint back-wireframe
    // smudges drifting across flat crystal facets) -> spotless crystal facets!
    if absorb_ultra_low_contrast_thin_slivers(&mut result, &lut, pkt.scale as f64) > 0 {
        recompact_and_merge_same_color(&mut result, pkt);
    }

    // Pass 5.6: Topology-Preserving Soft-Boundary Majority Smoothing (3 sweeps).
    // Shaves 1-2px fractal teeth/peninsulas along low-barrier interior shading ramps & soft halos
    // (boundary < 0.28) while strictly preserving crisp ink/card edges, thin regions, and topology!
    smooth_soft_label_boundaries(&mut result, pkt, 3, 0.28, None);

    (result, v42a_stats)
}

/// V14 (WS4b): Absorb noisy ultra-low-contrast thin slivers (`w <= 2.6px`, `DeltaE < 5.5`,
/// `dRGB < 22`) flanked on BOTH sides by the exact same flat `Paint::Solid` color (e.g. faint
/// back-wireframe smudges across flat crystal facets). Strictly preserves higher-contrast lines,
/// gradients, and card borders separating two different colors!
pub fn absorb_ultra_low_contrast_thin_slivers(
    seg: &mut SegmentationResult,
    lut: &LabLut,
    scale: f64,
) -> usize {
    let w = seg.w2;
    let h = seg.h2;
    let num_r = seg.regions.len();
    if num_r < 2 || w < 3 || h < 3 {
        return 0;
    }
    let mut perim = vec![0usize; num_r];
    let mut adj: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); num_r];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let r = seg.labels[idx] as usize;
            if x + 1 < w {
                let b = seg.labels[idx + 1] as usize;
                if r != b {
                    perim[r] += 1;
                    perim[b] += 1;
                    *adj[r].entry(b).or_insert(0) += 1;
                    *adj[b].entry(r).or_insert(0) += 1;
                }
            }
            if y + 1 < h {
                let b = seg.labels[idx + w] as usize;
                if r != b {
                    perim[r] += 1;
                    perim[b] += 1;
                    *adj[r].entry(b).or_insert(0) += 1;
                    *adj[b].entry(r).or_insert(0) += 1;
                }
            }
        }
    }

    let scale2 = scale * scale;
    let mut remap: Vec<Option<i32>> = vec![None; num_r];
    let mut absorbed = 0usize;
    for r in 0..num_r {
        let reg = &seg.regions[r];
        if reg.touches_border || reg.area == 0 {
            continue;
        }
        let c_r = match reg.paint {
            Paint::Solid(c) => c,
            _ => continue,
        };
        let area_1x = (reg.area as f64) / scale2;
        if area_1x > 260.0 {
            continue;
        }
        let p = perim[r];
        if p < 8 {
            continue;
        }
        let w_1x = (2.0 * (reg.area as f64) / (p as f64)) / scale;
        if w_1x > 2.6 {
            continue;
        }
        // Group adjacent Solid neighbors by exact RGB color: (total_shared, count_regions, best_nbr, best_shared)
        let mut by_color: BTreeMap<Rgb, (usize, usize, usize, usize)> = BTreeMap::new();
        for (&nb, &slen) in &adj[r] {
            if let Paint::Solid(c_nb) = seg.regions[nb].paint {
                let entry = by_color.entry(c_nb).or_insert((0, 0, nb, 0));
                entry.0 += slen;
                entry.1 += 1;
                if slen > entry.3 {
                    entry.2 = nb;
                    entry.3 = slen;
                }
            }
        }
        let Some((&target_rgb, &(tot_shared, n_same_regs, best_nb, _))) =
            by_color.iter().max_by_key(|&(_, &(tot, _, _, _))| tot)
        else {
            continue;
        };
        let frac = (tot_shared as f64) / (p as f64);
        // Must be flanked on BOTH sides by the exact same Solid color (either >= 2 distinct
        // split regions of that color covering >= 60% of perimeter, or 1 enclosing region >= 75%).
        let flanked_both_sides = (n_same_regs >= 2 && frac >= 0.60) || frac >= 0.75;
        if !flanked_both_sides {
            continue;
        }
        let drgb = ((c_r.r as f32 - target_rgb.r as f32).powi(2)
            + (c_r.g as f32 - target_rgb.g as f32).powi(2)
            + (c_r.b as f32 - target_rgb.b as f32).powi(2))
        .sqrt();
        if drgb >= 22.0 {
            continue;
        }
        let de = delta_e(
            lut.rgb_to_lab(c_r.r, c_r.g, c_r.b),
            lut.rgb_to_lab(target_rgb.r, target_rgb.g, target_rgb.b),
        );
        if de < 6.8 {
            remap[r] = Some(best_nb as i32);
            absorbed += 1;
        }
    }

    if absorbed > 0 {
        for lbl in &mut seg.labels {
            let r = *lbl as usize;
            if let Some(target) = remap[r] {
                *lbl = target;
            }
        }
    }
    absorbed
}

/// Topology-preserving majority curvature smoothing strictly along low-barrier soft interior
/// shading boundaries (`pkt.boundary[idx] < b_max_lim`). Uses the exact 8-ring simple-point
/// invariant (`trans == 1 && ring_cnt in 2..=6`) so regions can never split or gain holes.
pub fn smooth_soft_label_boundaries(
    seg: &mut SegmentationResult,
    pkt: &InputPacket,
    sweeps: usize,
    b_max_lim: f32,
    only_near_hole: Option<&[i32]>,
) {
    let w = seg.w2;
    let h = seg.h2;
    if w < 3 || h < 3 || sweeps == 0 {
        return;
    }
    let scale = pkt.scale as f64;
    for _sweep in 0..sweeps {
        let mut changed = 0usize;
        for y in 1..(h - 1) {
            let row = y * w;
            for x in 1..(w - 1) {
                let idx = row + x;
                if pkt.boundary[idx] >= b_max_lim || pkt.thin[idx] >= 0.45 {
                    continue;
                }
                if let Some(ho) = only_near_hole {
                    let near = ho[idx] >= 0
                        || ho[idx - 1] >= 0
                        || ho[idx + 1] >= 0
                        || ho[idx - w] >= 0
                        || ho[idx + w] >= 0;
                    if !near {
                        continue;
                    }
                }
                let a_i32 = seg.labels[idx];
                if a_i32 < 0 {
                    continue;
                }
                let a = a_i32 as usize;
                if seg.regions[a].area < 40 {
                    continue;
                }
                let n8_idx = [
                    idx - w,
                    idx - w + 1,
                    idx + 1,
                    idx + w + 1,
                    idx + w,
                    idx + w - 1,
                    idx - 1,
                    idx - w - 1,
                ];
                let n8 = [
                    seg.labels[n8_idx[0]],
                    seg.labels[n8_idx[1]],
                    seg.labels[n8_idx[2]],
                    seg.labels[n8_idx[3]],
                    seg.labels[n8_idx[4]],
                    seg.labels[n8_idx[5]],
                    seg.labels[n8_idx[6]],
                    seg.labels[n8_idx[7]],
                ];
                // Quick reject interior pixels
                if n8[0] == a_i32 && n8[2] == a_i32 && n8[4] == a_i32 && n8[6] == a_i32 {
                    continue;
                }
                // Count dominant foreign label in 8-neighborhood and 4-neighborhood
                let mut best_b: i32 = -1;
                let mut best_c8 = 0u8;
                let mut best_c4 = 0u8;
                for &cand in &n8 {
                    if cand < 0 || cand == a_i32 || cand == best_b {
                        continue;
                    }
                    let mut c8 = 0u8;
                    let mut c4 = 0u8;
                    for (k, &v) in n8.iter().enumerate() {
                        if v == cand {
                            c8 += 1;
                            if (k & 1) == 0 {
                                c4 += 1;
                            }
                        }
                    }
                    if c8 > best_c8 || (c8 == best_c8 && c4 > best_c4) {
                        best_b = cand;
                        best_c8 = c8;
                        best_c4 = c4;
                    }
                }
                if best_b < 0 || best_c4 == 0 || (best_c8 < 5 && best_c4 < 3) {
                    continue;
                }
                let b = best_b as usize;
                if seg.regions[b].area < 40 {
                    continue;
                }
                // V14.1: Never let a flat Solid background region erode boundary pixels OUT of a
                // validated Paint::RadialGradient 3D sphere/organelle where its specular highlight
                // happens to match background luminance!
                if matches!(seg.regions[a].paint, Paint::RadialGradient { .. })
                    && matches!(seg.regions[b].paint, Paint::Solid(_))
                {
                    continue;
                }
                // Crisp-edge & T-junction guard: never flip a pixel adjacent to a crisp edge
                // or a 3-region triple-junction (preserves razor-clean outer silhouettes!).
                let mut near_crisp_or_tjunc = false;
                for k in 0..8 {
                    if pkt.boundary[n8_idx[k]] >= 0.38 || (n8[k] != a_i32 && n8[k] != best_b) {
                        near_crisp_or_tjunc = true;
                        break;
                    }
                }
                if near_crisp_or_tjunc {
                    continue;
                }
                // 8-ring simple-point check on `a`: never split `a` or punch a hole in `a`
                let mut trans = 0u8;
                let mut ring_a = 0u8;
                for k in 0..8 {
                    let cur_a = n8[k] == a_i32;
                    let nxt_a = n8[(k + 1) & 7] == a_i32;
                    if cur_a {
                        ring_a += 1;
                    }
                    if !cur_a && nxt_a {
                        trans += 1;
                    }
                }
                if trans != 1 || ring_a < 2 || ring_a > 6 {
                    continue;
                }
                // Soft color guard using exact local paint evaluation (handles gradients & solids!)
                let x1x = (x as f64 + 0.5) / scale;
                let y1x = (y as f64 + 0.5) / scale;
                let ca = crate::fit::eval_paint_at(&seg.regions[a].paint, x1x, y1x);
                let cb = crate::fit::eval_paint_at(&seg.regions[b].paint, x1x, y1x);
                let dab = ((ca[0] - cb[0]).powi(2)
                    + (ca[1] - cb[1]).powi(2)
                    + (ca[2] - cb[2]).powi(2))
                .sqrt();
                let dab_lim = if pkt.boundary[idx] < 0.12 && pkt.thin[idx] < 0.15 {
                    175.0
                } else {
                    105.0
                };
                if dab >= dab_lim {
                    continue;
                }
                let c = idx * 3;
                let obs = [
                    pkt.orig_rgb[c] as f64,
                    pkt.orig_rgb[c + 1] as f64,
                    pkt.orig_rgb[c + 2] as f64,
                ];
                let da = ((obs[0] - ca[0]).powi(2)
                    + (obs[1] - ca[1]).powi(2)
                    + (obs[2] - ca[2]).powi(2))
                .sqrt();
                let db = ((obs[0] - cb[0]).powi(2)
                    + (obs[1] - cb[1]).powi(2)
                    + (obs[2] - cb[2]).powi(2))
                .sqrt();
                if db > da + 28.0 {
                    continue;
                }
                seg.labels[idx] = best_b;
                seg.regions[a].area = seg.regions[a].area.saturating_sub(1);
                seg.regions[b].area += 1;
                let bb = &mut seg.regions[b].bbox;
                if x < bb[0] { bb[0] = x; }
                if y < bb[1] { bb[1] = y; }
                if x + 1 > bb[2] { bb[2] = x + 1; }
                if y + 1 > bb[3] { bb[3] = y + 1; }
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }
}

/// Tiered area-weighted perceptual palette consolidation with centroid refinement:
/// - Large panels/cards (>= 300 px^2 in 1x): tight 2.2 Lab snap + chroma-guard (NEVER bleaches pale pastel cards!)
/// - Medium elements (36..300 px^2 in 1x): tight ~4.2 Lab snap so 3D spheres & colored icons keep true hue
/// - Small details (< 36 px^2 in 1x): snap within `palette_de`
/// - Cluster RGB uses anchor color if dominant region >= 60% of cluster area, else exact area-weighted centroid!
fn consolidate_palette_tiered(
    regions: &mut [RegionInfo],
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
    }

    let mut palette: Vec<PalEntry> = Vec::new();
    let mut reg_to_pal: Vec<Option<usize>> = vec![None; regions.len()];

    for idx in order {
        let rgb = regions[idx].mean_rgb;
        let lab = lut.rgb_to_lab(rgb.r, rgb.g, rgb.b);
        let chroma = lab_chroma(lab);
        let area = regions[idx].area;
        let is_large = area >= large_area_2x;
        let max_de = if is_large {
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
            let de = delta_e(lab, pe.lab);
            if de > max_de {
                continue;
            }
            let pchroma = lab_chroma(pe.lab);
            let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
            // Protect medium/large pastel panels from bleaching to neutral white, while allowing
            // tiny (< 36px^2) AA-tinted glyph counters (e.g. #f4f5f3 inside 'a'/'e') to snap cleanly!
            if (is_large || (area >= med_area_2x && lab.l > 82.0))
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

    // Deduplicate refined palette entries that ended up nearly identical (dE <= 3.0)
    let mut pal_remap: Vec<usize> = (0..palette.len()).collect();
    let mut alive = vec![true; palette.len()];
    let mut alive_cnt = palette.len();
    for pi in (1..palette.len()).rev() {
        let lab = palette[pi].lab;
        let chroma = lab_chroma(lab);
        let mut best_ti: Option<(usize, f32)> = None;
        for ti in 0..pi {
            if !alive[ti] {
                continue;
            }
            let de = delta_e(lab, palette[ti].lab);
            if de > 3.0 {
                continue;
            }
            let tchroma = lab_chroma(palette[ti].lab);
            let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
            if lab.l > 82.0 && ((chroma > tint_thr && tchroma < 1.2) || (tchroma > tint_thr && chroma < 1.2)) {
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
            alive_cnt -= 1;
        }
    }

    // Enforce soft palette cap by merging smallest-total-area minor entries into nearest neighbor (dE <= 9.5)
    if max_colors > 0 && alive_cnt > max_colors {
        let mut minor_order: Vec<usize> = (0..palette.len())
            .filter(|&pi| alive[pi] && !palette[pi].has_large)
            .collect();
        minor_order.sort_by_key(|&pi| (palette[pi].total_area, pi));

        for pi in minor_order {
            if alive_cnt <= max_colors {
                break;
            }
            let lab = palette[pi].lab;
            let chroma = lab_chroma(lab);
            let mut best_target: Option<(usize, f32)> = None;
            for ti in 0..palette.len() {
                if ti == pi || !alive[ti] {
                    continue;
                }
                let de = delta_e(lab, palette[ti].lab);
                if de > 9.5 {
                    continue;
                }
                let tchroma = lab_chroma(palette[ti].lab);
                let tint_thr = if lab.l > 85.0 { 1.8f32 } else { 3.0f32 };
                if lab.l > 82.0 && ((chroma > tint_thr && tchroma < 1.2) || (tchroma > tint_thr && chroma < 1.2)) {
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
                alive_cnt -= 1;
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

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][j];
        }
        m[i][3] = b[i];
    }
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-10 {
            return None;
        }
        m.swap(col, piv);
        let diag = m[col][col];
        for j in col..4 {
            m[col][j] /= diag;
        }
        for r in 0..3 {
            if r != col {
                let f = m[r][col];
                for j in col..4 {
                    m[r][j] -= f * m[col][j];
                }
            }
        }
    }
    Some([m[0][3], m[1][3], m[2][3]])
}

pub(crate) fn eval_stops(stops: &[GradientStop], t: f32) -> [f32; 3] {
    let tc = t.clamp(0.0, 1.0);
    if stops.len() == 1 || tc <= stops[0].offset {
        let c = stops[0].color;
        return [c.r as f32, c.g as f32, c.b as f32];
    }
    for i in 0..(stops.len() - 1) {
        let a = &stops[i];
        let b = &stops[i + 1];
        if tc <= b.offset {
            let span = (b.offset - a.offset).max(1e-6);
            let w = (tc - a.offset) / span;
            return [
                a.color.r as f32 * (1.0 - w) + b.color.r as f32 * w,
                a.color.g as f32 * (1.0 - w) + b.color.g as f32 * w,
                a.color.b as f32 * (1.0 - w) + b.color.b as f32 * w,
            ];
        }
    }
    let c = stops.last().unwrap().color;
    [c.r as f32, c.g as f32, c.b as f32]
}

#[allow(dead_code)]
fn solve_nxn(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-10 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        for j in col..n {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                if f.abs() > 1e-15 {
                    for j in col..n {
                        a[r][j] -= f * a[col][j];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
    Some(b)
}

#[cfg(test)]
fn fit_1d_stops(samples: &[(f32, [f32; 3])], max_stops: usize) -> Vec<GradientStop> {
    let mut scratch = FitScratch::new();
    fit_1d_stops_with_scratch(samples, max_stops, &mut scratch)
}

fn fit_1d_stops_with_scratch(
    samples: &[(f32, [f32; 3])],
    max_stops: usize,
    sc: &mut FitScratch,
) -> Vec<GradientStop> {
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
    let inv_bin_span = (NBINS as f32) / bin_span;

    // Flat counting-sort binning: 0 heap allocations!
    sc.counts = [0; NBINS];
    for &(t, _) in samples {
        let tc = t.clamp(0.0, 1.0);
        let bi = (((tc - bin_min) * inv_bin_span).clamp(0.0, (NBINS - 1) as f32 + 0.9999)) as usize;
        let bi = bi.min(NBINS - 1);
        sc.counts[bi] += 1;
    }
    sc.offsets[0] = 0;
    for b in 0..NBINS {
        sc.offsets[b + 1] = sc.offsets[b] + sc.counts[b];
        sc.cursor[b] = sc.offsets[b];
    }
    let ns = samples.len();
    sc.ts.resize(ns, 0.0);
    sc.rs.resize(ns, 0.0);
    sc.gs.resize(ns, 0.0);
    sc.bs.resize(ns, 0.0);
    for &(t, rgb) in samples {
        let tc = t.clamp(0.0, 1.0);
        let bi = (((tc - bin_min) * inv_bin_span).clamp(0.0, (NBINS - 1) as f32 + 0.9999)) as usize;
        let bi = bi.min(NBINS - 1);
        let pos = sc.cursor[bi];
        sc.cursor[bi] = pos + 1;
        sc.ts[pos] = tc;
        sc.rs[pos] = rgb[0];
        sc.gs[pos] = rgb[1];
        sc.bs[pos] = rgb[2];
    }

    let mut pts_buf = [(0.0f32, [0.0f32; 3]); NBINS + 2];
    let mut n_pts = 0usize;
    let cmp_f32 = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(Ordering::Equal);
    for b in 0..NBINS {
        let lo = sc.offsets[b];
        let hi = sc.offsets[b + 1];
        if lo == hi {
            continue;
        }
        let mid = (hi - lo) / 2;
        let (_, &mut tm, _) = sc.ts[lo..hi].select_nth_unstable_by(mid, cmp_f32);
        let (_, &mut rm, _) = sc.rs[lo..hi].select_nth_unstable_by(mid, cmp_f32);
        let (_, &mut gm, _) = sc.gs[lo..hi].select_nth_unstable_by(mid, cmp_f32);
        let (_, &mut bm, _) = sc.bs[lo..hi].select_nth_unstable_by(mid, cmp_f32);
        pts_buf[n_pts] = (tm, [rm, gm, bm]);
        n_pts += 1;
    }
    if n_pts < 2 {
        let c = if n_pts == 1 {
            Rgb::from_f32(pts_buf[0].1[0], pts_buf[0].1[1], pts_buf[0].1[2])
        } else {
            Rgb { r: 128, g: 128, b: 128 }
        };
        return vec![
            GradientStop { offset: 0.0, color: c },
            GradientStop { offset: 1.0, color: c },
        ];
    }

    let target_start = if active_band { t_lo } else { 0.0 };
    let target_end = if active_band && t_hi < 0.92 { t_hi } else { 1.0 };
    let mut ext_buf = [(0.0f32, [0.0f32; 3]); NBINS + 2];
    let mut n_ext = 0usize;
    let m = n_pts;
    if pts_buf[0].0 > target_start + 0.005 {
        let j = 2.min(m - 1);
        let dt = (pts_buf[j].0 - pts_buf[0].0).max(0.02);
        let step = ((pts_buf[0].0 - target_start) / dt).min(2.5);
        let c0 = [
            (pts_buf[0].1[0] - step * (pts_buf[j].1[0] - pts_buf[0].1[0])).clamp(0.0, 255.0),
            (pts_buf[0].1[1] - step * (pts_buf[j].1[1] - pts_buf[0].1[1])).clamp(0.0, 255.0),
            (pts_buf[0].1[2] - step * (pts_buf[j].1[2] - pts_buf[0].1[2])).clamp(0.0, 255.0),
        ];
        ext_buf[n_ext] = (target_start, c0);
        n_ext += 1;
    }
    for k in 0..m {
        ext_buf[n_ext] = pts_buf[k];
        n_ext += 1;
    }
    if pts_buf[m - 1].0 < target_end - 0.005 {
        let j = m.saturating_sub(3);
        let dt = (pts_buf[m - 1].0 - pts_buf[j].0).max(0.02);
        let step = ((target_end - pts_buf[m - 1].0) / dt).min(2.5);
        let c1 = [
            (pts_buf[m - 1].1[0] + step * (pts_buf[m - 1].1[0] - pts_buf[j].1[0])).clamp(0.0, 255.0),
            (pts_buf[m - 1].1[1] + step * (pts_buf[m - 1].1[1] - pts_buf[j].1[1])).clamp(0.0, 255.0),
            (pts_buf[m - 1].1[2] + step * (pts_buf[m - 1].1[2] - pts_buf[j].1[2])).clamp(0.0, 255.0),
        ];
        ext_buf[n_ext] = (target_end, c1);
        n_ext += 1;
    }
    ext_buf[0].0 = target_start;
    ext_buf[n_ext - 1].0 = target_end;

    let mut keep_buf = [0usize; 8];
    keep_buf[0] = 0;
    keep_buf[1] = n_ext - 1;
    let mut nk = 2usize;
    let max_k = max_stops.min(8);
    while nk < max_k {
        keep_buf[..nk].sort_unstable();
        let mut best_idx = None;
        let mut best_err = 2.4f32;
        for wi in 0..(nk - 1) {
            let i0 = keep_buf[wi];
            let i1 = keep_buf[wi + 1];
            let (t0, c0) = ext_buf[i0];
            let (t1, c1) = ext_buf[i1];
            let inv_span = 1.0 / (t1 - t0).max(1e-6);
            for k in (i0 + 1)..i1 {
                let (tk, ck) = ext_buf[k];
                let u = (tk - t0) * inv_span;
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
            keep_buf[nk] = k;
            nk += 1;
        } else {
            break;
        }
    }
    keep_buf[..nk].sort_unstable();

    let mut knots = [0.0f32; 8];
    let mut init_cols = [[0.0f32; 3]; 8];
    for k in 0..nk {
        knots[k] = ext_buf[keep_buf[k]].0;
        init_cols[k] = ext_buf[keep_buf[k]].1;
    }

    if nk >= 2 && ns >= nk * 4 {
        let mut ata = [[0.0f64; 8]; 8];
        let mut atr = [0.0f64; 8];
        let mut atg = [0.0f64; 8];
        let mut atb = [0.0f64; 8];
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
        let reg = (ns as f64 * 0.003).max(0.5);
        for k in 0..nk {
            ata[k][k] += reg;
            atr[k] += reg * init_cols[k][0] as f64;
            atg[k] += reg * init_cols[k][1] as f64;
            atb[k] += reg * init_cols[k][2] as f64;
        }
        if let Some((sr, sg, sb)) = solve_nxn_3rhs(ata, atr, atg, atb, nk) {
            let mut refined: Vec<GradientStop> = Vec::with_capacity(nk);
            for k in 0..nk {
                refined.push(GradientStop {
                    offset: knots[k],
                    color: Rgb::from_f32(sr[k] as f32, sg[k] as f32, sb[k] as f32),
                });
            }
            while refined.len() > 2 {
                let mut worst_i = None;
                let mut min_dev = 0.85f32;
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
            return refined;
        }
    }

    (0..nk)
        .map(|k| GradientStop {
            offset: knots[k],
            color: Rgb::from_f32(init_cols[k][0], init_cols[k][1], init_cols[k][2]),
        })
        .collect()
}

#[allow(dead_code)]
fn try_fit_gradient(
    pixels: &[usize],
    w: usize,
    h: usize,
    scale: f32,
    orig_rgb: &[u8],
    boundary: &[f32],
    thin: &[f32],
    grad_fit_tol: f32,
) -> Option<(Paint, bool)> {
    try_fit_gradient_ex(pixels, w, h, scale, orig_rgb, boundary, thin, grad_fit_tol, false)
}

#[allow(dead_code)]
fn try_fit_gradient_ex(
    pixels: &[usize],
    w: usize,
    h: usize,
    scale: f32,
    orig_rgb: &[u8],
    boundary: &[f32],
    thin: &[f32],
    grad_fit_tol: f32,
    sphere_radial_only: bool,
) -> Option<(Paint, bool)> {
    try_fit_gradient_v42a(
        pixels,
        w,
        h,
        scale,
        orig_rgb,
        boundary,
        thin,
        grad_fit_tol,
        sphere_radial_only,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn try_fit_gradient_v42a(
    pixels: &[usize],
    w: usize,
    h: usize,
    scale: f32,
    orig_rgb: &[u8],
    boundary: &[f32],
    thin: &[f32],
    grad_fit_tol: f32,
    sphere_radial_only: bool,
    relax_thin: bool,
) -> Option<(Paint, bool)> {
    try_fit_gradient_v49(
        pixels,
        w,
        h,
        scale,
        orig_rgb,
        boundary,
        thin,
        grad_fit_tol,
        sphere_radial_only,
        relax_thin,
        0.85,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fit_gradient_v49(
    pixels: &[usize],
    w: usize,
    h: usize,
    scale: f32,
    orig_rgb: &[u8],
    boundary: &[f32],
    thin: &[f32],
    grad_fit_tol: f32,
    sphere_radial_only: bool,
    relax_thin: bool,
    max_focal_ratio: f32,
) -> Option<(Paint, bool)> {
    let stride = (pixels.len() / 4000).max(1);
    let mut interior: Vec<(f32, f32, [f32; 3])> = Vec::with_capacity(pixels.len() / stride + 1);
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for &idx in pixels.iter().step_by(stride) {
        let x = (idx % w) as f32 / scale;
        let y = (idx / w) as f32 / scale;
        if x < x0 { x0 = x; }
        if y < y0 { y0 = y; }
        if x > x1 { x1 = x; }
        if y > y1 { y1 = y; }
    }
    let bw_pre = (x1 - x0).max(1.0);
    let bh_pre = (y1 - y0).max(1.0);
    let aspect_pre = bw_pre.min(bh_pre) / bw_pre.max(bh_pre);
    let fill_pre = (pixels.len() as f32) / (scale * scale * bw_pre * bh_pre);
    let is_compact_sphere = sphere_radial_only
        || (aspect_pre > 0.55 && fill_pre > 0.45 && bw_pre.min(bh_pre) >= 8.0 && bw_pre.max(bh_pre) <= 36.0);
    let scx_pre = 0.5 * (x0 + x1);
    let scy_pre = 0.5 * (y0 + y1);
    let sr_pre = 0.25 * (bw_pre + bh_pre);

    for &idx in pixels.iter().step_by(stride) {
        let x = (idx % w) as f32 / scale;
        let y = (idx / w) as f32 / scale;
        if sphere_radial_only {
            // V14.1 (WS3): On pre-validated circular 3D spheres, unconditionally exclude the outer
            // ~1.15px rim-AA ring (`d > (sr_pre - 1.15).min(0.84 * sr_pre)`) so background-blended
            // rim pixels never inflate radial gradient RMSE on small glossy atoms!
            let d = ((x - scx_pre).powi(2) + (y - scy_pre).powi(2)).sqrt();
            let r_cut = (sr_pre - 1.15).max(sr_pre * 0.72).min(0.84 * sr_pre);
            if d > r_cut {
                continue;
            }
        } else {
            if relax_thin {
                if !is_compact_sphere && boundary[idx] > 0.44 {
                    continue;
                }
                if is_compact_sphere && boundary[idx] > 0.80 {
                    continue;
                }
            } else {
                if !is_compact_sphere && (boundary[idx] > 0.35 || thin[idx] > 0.45) {
                    continue;
                }
                if is_compact_sphere && boundary[idx] > 0.80 {
                    continue;
                }
            }
        }
        let c = idx * 3;
        interior.push((
            x,
            y,
            [
                orig_rgb[c] as f32,
                orig_rgb[c + 1] as f32,
                orig_rgb[c + 2] as f32,
            ],
        ));
    }
    if relax_thin && interior.len() < 24 && pixels.len() >= 48 {
        interior.clear();
        for &idx in pixels.iter().step_by(stride) {
            if boundary[idx] > 0.58 {
                continue;
            }
            let x = (idx % w) as f32 / scale;
            let y = (idx / w) as f32 / scale;
            let c = idx * 3;
            interior.push((
                x,
                y,
                [
                    orig_rgb[c] as f32,
                    orig_rgb[c + 1] as f32,
                    orig_rgb[c + 2] as f32,
                ],
            ));
        }
    }
    if interior.len() < 24 {
        return None;
    }

    let inv_n = 1.0 / (interior.len() as f64);
    let mut mr = 0.0f64;
    let mut mg = 0.0f64;
    let mut mb = 0.0f64;
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &(x, y, rgb) in &interior {
        mx += x as f64;
        my += y as f64;
        mr += rgb[0] as f64;
        mg += rgb[1] as f64;
        mb += rgb[2] as f64;
    }
    mx *= inv_n;
    my *= inv_n;
    mr *= inv_n;
    mg *= inv_n;
    mb *= inv_n;

    let mut solid_sse = 0.0f64;
    for &(_, _, rgb) in &interior {
        let dr = rgb[0] as f64 - mr;
        let dg = rgb[1] as f64 - mg;
        let db = rgb[2] as f64 - mb;
        solid_sse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    let solid_rmse = (solid_sse * inv_n).sqrt() as f32;
    let area_1x = (pixels.len() as f32) / (scale * scale);
    let min_solid_rmse = if area_1x >= 2500.0 {
        2.0f32
    } else if area_1x >= 600.0 {
        3.6f32
    } else {
        6.2f32
    };
    if solid_rmse < min_solid_rmse {
        return None;
    }

    // Candidate 1: Linear Gradient via OLS plane fit
    let mut a = [[0.0f64; 3]; 3];
    let mut br = [0.0f64; 3];
    let mut bg = [0.0f64; 3];
    let mut bb = [0.0f64; 3];
    for &(x, y, rgb) in &interior {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        a[0][0] += dx * dx;
        a[0][1] += dx * dy;
        a[0][2] += dx;
        a[1][1] += dy * dy;
        a[1][2] += dy;
        a[2][2] += 1.0;

        let rr = rgb[0] as f64;
        let gg = rgb[1] as f64;
        let bl = rgb[2] as f64;
        br[0] += dx * rr; br[1] += dy * rr; br[2] += rr;
        bg[0] += dx * gg; bg[1] += dy * gg; bg[2] += gg;
        bb[0] += dx * bl; bb[1] += dy * bl; bb[2] += bl;
    }
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let snap_cardinal = |mut th: f64| -> f64 {
        let deg = th.to_degrees();
        for &card in &[-180.0, -90.0, 0.0, 90.0, 180.0] {
            if (deg - card).abs() < 3.5 {
                th = card.to_radians();
                break;
            }
        }
        th
    };

    // Collect candidate linear gradient axes:
    //   1) OLS linear plane gradient axis (optimal for monotonic gradients)
    //   2) 2D Color Structure Tensor principal eigenvector (recovers symmetric/cylindrical
    //      dark -> specular-highlight -> dark gradients where linear OLS slope cancels to zero!)
    //   3) Geometric minor axis of elongated shapes (perpendicular to cylinder/tube spine)
    let mut cand_angles: Vec<f64> = Vec::with_capacity(4);
    if let (Some(cr), Some(cg), Some(cb)) = (solve_3x3(a, br), solve_3x3(a, bg), solve_3x3(a, bb)) {
        let j00 = cr[0] * cr[0] + cg[0] * cg[0] + cb[0] * cb[0];
        let j01 = cr[0] * cr[1] + cg[0] * cg[1] + cb[0] * cb[1];
        let j11 = cr[1] * cr[1] + cg[1] * cg[1] + cb[1] * cb[1];
        if j00 + j11 > 1e-8 {
            cand_angles.push(snap_cardinal(0.5 * (2.0 * j01).atan2(j00 - j11)));
        }
    }

    // 2D Color Structure Tensor over low-boundary interior pixels (step=2 in 2x = 1px in 1x)
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    let mut syy = 0.0f64;
    let st_step = (pixels.len() / 2000).max(1);
    for &idx in pixels.iter().step_by(st_step) {
        if relax_thin {
            if boundary[idx] > 0.48 {
                continue;
            }
        } else if boundary[idx] > 0.30 || thin[idx] > 0.45 {
            continue;
        }
        let px = idx % w;
        let py = idx / w;
        if px < 2 || px + 2 >= w || py < 2 || py + 2 >= h {
            continue;
        }
        let il = idx - 2;
        let ir = idx + 2;
        let it = idx - 2 * w;
        let ib = idx + 2 * w;
        if boundary[il] > 0.35 || boundary[ir] > 0.35 || boundary[it] > 0.35 || boundary[ib] > 0.35 {
            continue;
        }
        let gxr = orig_rgb[ir * 3] as f64 - orig_rgb[il * 3] as f64;
        let gxg = orig_rgb[ir * 3 + 1] as f64 - orig_rgb[il * 3 + 1] as f64;
        let gxb = orig_rgb[ir * 3 + 2] as f64 - orig_rgb[il * 3 + 2] as f64;
        let gyr = orig_rgb[ib * 3] as f64 - orig_rgb[it * 3] as f64;
        let gyg = orig_rgb[ib * 3 + 1] as f64 - orig_rgb[it * 3 + 1] as f64;
        let gyb = orig_rgb[ib * 3 + 2] as f64 - orig_rgb[it * 3 + 2] as f64;
        sxx += gxr * gxr + gxg * gxg + gxb * gxb;
        sxy += gxr * gyr + gxg * gyg + gxb * gyb;
        syy += gyr * gyr + gyg * gyg + gyb * gyb;
    }
    if sxx + syy > 1e-4 {
        let th_st = snap_cardinal(0.5 * (2.0 * sxy).atan2(sxx - syy));
        if cand_angles.iter().all(|&t| (t - th_st).abs().min((t - th_st).abs() - std::f64::consts::PI).abs() > 0.08) {
            cand_angles.push(th_st);
        }
    }
    // Geometric minor axis (perpendicular to elongated cylinder/tube spine)
    if a[0][0] + a[1][1] > 1e-4 {
        let major = 0.5 * (2.0 * a[0][1]).atan2(a[0][0] - a[1][1]);
        let minor = snap_cardinal(major + std::f64::consts::FRAC_PI_2);
        if cand_angles.iter().all(|&t| (t - minor).abs().min((t - minor).abs() - std::f64::consts::PI).abs() > 0.08) {
            cand_angles.push(minor);
        }
    }

    let mut fit_sc = FitScratch::new();
    let mut samples_buf: Vec<(f32, [f32; 3])> = Vec::with_capacity(interior.len());
    let mut best_linear: Option<(f32, Paint)> = None;
    for theta in cand_angles {
        let ux = theta.cos() as f32;
        let uy = theta.sin() as f32;

        // Full-extent projection across ALL region pixels (prevents 2px boundary pad clamping!)
        let mut smin = f32::INFINITY;
        let mut smax = f32::NEG_INFINITY;
        for &idx in pixels.iter().step_by(stride) {
            let x = (idx % w) as f32 / scale;
            let y = (idx / w) as f32 / scale;
            let s = x * ux + y * uy;
            if s < smin { smin = s; }
            if s > smax { smax = s; }
        }
        let span = smax - smin;
        if span > 4.0 {
            samples_buf.clear();
            let inv_span = 1.0 / span;
            for &(x, y, rgb) in &interior {
                samples_buf.push(((((x * ux + y * uy) - smin) * inv_span).clamp(0.0, 1.0), rgb));
            }
            let stops = fit_1d_stops_with_scratch(&samples_buf, 7, &mut fit_sc);
            let mut sse = 0.0f64;
            for &(t, rgb) in &samples_buf {
                let p = eval_stops(&stops, t);
                let dr = (rgb[0] - p[0]) as f64;
                let dg = (rgb[1] - p[1]) as f64;
                let db = (rgb[2] - p[2]) as f64;
                sse += (dr * dr + dg * dg + db * db) / 3.0;
            }
            let rmse = (sse * inv_n).sqrt() as f32;
            if best_linear.as_ref().map_or(true, |(br, _)| rmse < *br) {
                let cx = mx as f32;
                let cy = my as f32;
                let sc = cx * ux + cy * uy;
                let gx1 = cx + (smin - sc) * ux;
                let gy1 = cy + (smin - sc) * uy;
                let gx2 = cx + (smax - sc) * ux;
                let gy2 = cy + (smax - sc) * uy;
                best_linear = Some((
                    rmse,
                    Paint::LinearGradient {
                        x1: gx1,
                        y1: gy1,
                        x2: gx2,
                        y2: gy2,
                        stops,
                    },
                ));
            }
        }
    }

    // Candidate 2: Circular, Axis-Aligned Elliptical, Rotated Elliptical (2D PCA), and
    // External-Center Curved-Arc (Golgi/bent tube) Radial Gradients!
    let bw = (x1 - x0).max(1.0);
    let bh = (y1 - y0).max(1.0);
    let aspect = bw.min(bh) / bw.max(bh);
    let fill_ratio = (pixels.len() as f32) / (scale * scale * bw * bh);

    // 2D spatial PCA of interior pixels for rotated elliptical organelles/nanorods
    let tr_cov = a[0][0] + a[1][1];
    let diff_cov = a[0][0] - a[1][1];
    let rad_cov = (diff_cov * diff_cov + 4.0 * a[0][1] * a[0][1]).sqrt();
    let lam_max = 0.5 * (tr_cov + rad_cov);
    let lam_min = 0.5 * (tr_cov - rad_cov).max(0.0);
    let pca_aspect = ((lam_min / lam_max.max(1e-6)).sqrt()) as f32;
    let pca_angle_rad = 0.5 * (2.0 * a[0][1]).atan2(a[0][0] - a[1][1]);
    let pca_angle_deg = pca_angle_rad.to_degrees() as f32;

    let mut best_radial: Option<(f32, Paint)> = None;

    if (aspect > 0.18 || pca_aspect > 0.14) && fill_ratio > 0.14 && bw.min(bh) >= 7.0 {
        let mut lums: Vec<(f32, f32, f32)> = interior
            .iter()
            .map(|&(x, y, rgb)| (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2], x, y))
            .collect();
        lums.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        let k = (lums.len() / 22).clamp(3, 60);

        let high_cx = lums[lums.len() - k..].iter().map(|v| v.1).sum::<f32>() / (k as f32);
        let high_cy = lums[lums.len() - k..].iter().map(|v| v.2).sum::<f32>() / (k as f32);
        let low_cx = lums[..k].iter().map(|v| v.1).sum::<f32>() / (k as f32);
        let low_cy = lums[..k].iter().map(|v| v.2).sum::<f32>() / (k as f32);
        let mid_cx = 0.5 * (x0 + x1);
        let mid_cy = 0.5 * (y0 + y1);

        let mut eval_radial_cand = |ccx: f32, ccy: f32, ffx: f32, ffy: f32, r_use: f32, sy_use: f32, ang_deg: f32| -> (f32, Vec<GradientStop>) {
            let inv_sy = 1.0 / sy_use.max(0.10);
            let ang_r = ang_deg.to_radians();
            let ca = ang_r.cos();
            let sa = ang_r.sin();
            let to_grad = |px: f32, py: f32| -> (f32, f32) {
                let dx = px - ccx;
                let dy = py - ccy;
                if ang_deg.abs() > 0.1 {
                    let u = ca * dx + sa * dy;
                    let v = -sa * dx + ca * dy;
                    (ccx + u, ccy + v * inv_sy)
                } else {
                    (px, ccy + dy * inv_sy)
                }
            };
            let (ffx_g, ffy_g) = to_grad(ffx, ffy);
            let vx = ccx - ffx_g;
            let vy = ccy - ffy_g;
            let fdist = (vx * vx + vy * vy).sqrt();
            // Enforce strict SVG 1.1 focal stability: focal point strictly inside circle r_use
            let (vx_c, vy_c, ffx_c, ffy_gc) = if fdist > r_use * max_focal_ratio {
                let sc = (r_use * max_focal_ratio) / fdist;
                let nvx = vx * sc;
                let nvy = vy * sc;
                (nvx, nvy, ccx - nvx, ccy - nvy)
            } else {
                (vx, vy, ffx_g, ffy_g)
            };
            let use_focal = vx_c.abs() > 1e-3 || vy_c.abs() > 1e-3;
            let a_coef = (r_use * r_use - (vx_c * vx_c + vy_c * vy_c)).max(1e-4);
            samples_buf.clear();
            let inv_a = 1.0 / a_coef;
            let inv_r = 1.0 / r_use.max(1e-6);
            for &(x, y, rgb) in &interior {
                let (xg, yg) = to_grad(x, y);
                let t = if use_focal {
                    let dx = xg - ffx_c;
                    let dy = yg - ffy_gc;
                    let b_coef = dx * vx_c + dy * vy_c;
                    let c_coef = dx * dx + dy * dy;
                    let disc = (b_coef * b_coef + a_coef * c_coef).max(0.0).sqrt();
                    ((-b_coef + disc) * inv_a).clamp(0.0, 1.0)
                } else {
                    let d = ((xg - ccx) * (xg - ccx) + (yg - ccy) * (yg - ccy)).sqrt();
                    (d * inv_r).clamp(0.0, 1.0)
                };
                samples_buf.push((t, rgb));
            }
            let stops = fit_1d_stops_with_scratch(&samples_buf, 7, &mut fit_sc);
            let mut sse = 0.0f64;
            for &(t, rgb) in &samples_buf {
                let p = eval_stops(&stops, t);
                let dr = (rgb[0] - p[0]) as f64;
                let dg = (rgb[1] - p[1]) as f64;
                let db = (rgb[2] - p[2]) as f64;
                sse += (dr * dr + dg * dg + db * db) / 3.0;
            }
            ((sse * inv_n).sqrt() as f32, stops)
        };

        let mut mid_rmax = 1.0f32;
        for &idx in pixels.iter().step_by(stride) {
            let x = (idx % w) as f32 / scale;
            let y = (idx / w) as f32 / scale;
            let d = ((x - mid_cx).powi(2) + (y - mid_cy).powi(2)).sqrt();
            if d > mid_rmax {
                mid_rmax = d;
            }
        }
        let r_mid = mid_rmax * 1.01;
        let fdx = high_cx - mid_cx;
        let fdy = high_cy - mid_cy;
        let fd = (fdx * fdx + fdy * fdy).sqrt();
        let (clamped_fx, clamped_fy) = if fd > r_mid * 0.72 {
            let s = (r_mid * 0.72) / fd;
            (mid_cx + fdx * s, mid_cy + fdy * s)
        } else {
            (high_cx, high_cy)
        };

        // Build circular, axis-aligned elliptical, rotated elliptical (PCA), and curved-arc radial candidates
        let mut radial_cands: Vec<(f32, f32, f32, f32, f32, f32, f32)> = Vec::with_capacity(12);
        if aspect >= 0.45 && fill_ratio > 0.25 {
            let mut r_hi = 1.0f32;
            let mut r_lo = 1.0f32;
            for &(x, y, _) in &interior {
                let dh = ((x - high_cx).powi(2) + (y - high_cy).powi(2)).sqrt();
                let dl = ((x - low_cx).powi(2) + (y - low_cy).powi(2)).sqrt();
                if dh > r_hi { r_hi = dh; }
                if dl > r_lo { r_lo = dl; }
            }
            radial_cands.push((high_cx, high_cy, high_cx, high_cy, r_hi * 1.03, 1.0, 0.0));
            radial_cands.push((low_cx, low_cy, low_cx, low_cy, r_lo * 1.03, 1.0, 0.0));
            radial_cands.push((mid_cx, mid_cy, mid_cx, mid_cy, r_mid, 1.0, 0.0));
            radial_cands.push((mid_cx, mid_cy, clamped_fx, clamped_fy, r_mid, 1.0, 0.0));
        }
        if aspect < 0.88 && fill_ratio > 0.25 {
            let sy_ell = (bh / bw).clamp(0.15, 6.0);
            let inv_sy = 1.0 / sy_ell;
            let mut r_ell = 1.0f32;
            let mut r_ell_hi = 1.0f32;
            for &idx in pixels.iter().step_by(stride) {
                let x = (idx % w) as f32 / scale;
                let y = (idx / w) as f32 / scale;
                let d = ((x - mid_cx).powi(2) + ((y - mid_cy) * inv_sy).powi(2)).sqrt();
                if d > r_ell { r_ell = d; }
                let dh = ((x - high_cx).powi(2) + ((y - high_cy) * inv_sy).powi(2)).sqrt();
                if dh > r_ell_hi { r_ell_hi = dh; }
            }
            let r_ell = r_ell * 1.02;
            radial_cands.push((mid_cx, mid_cy, mid_cx, mid_cy, r_ell, sy_ell, 0.0));
            radial_cands.push((mid_cx, mid_cy, high_cx, high_cy, r_ell, sy_ell, 0.0));
            radial_cands.push((mid_cx, mid_cy, low_cx, low_cy, r_ell, sy_ell, 0.0));
            radial_cands.push((high_cx, high_cy, high_cx, high_cy, r_ell_hi * 1.02, sy_ell, 0.0));
        }
        // Rotated elliptical radial candidates via 2D PCA (for tilted 3D organelles/nanorods/mitochondria)
        let ang_mod = pca_angle_deg.abs();
        let is_non_cardinal = ang_mod > 5.0 && (90.0 - ang_mod).abs() > 5.0;
        if is_non_cardinal && pca_aspect < 0.88 && pca_aspect > 0.14 && fill_ratio > 0.18 {
            let pcx = mx as f32;
            let pcy = my as f32;
            let sy_rot = pca_aspect.clamp(0.15, 0.95);
            let inv_sy = 1.0 / sy_rot;
            let ca = pca_angle_rad.cos() as f32;
            let sa = pca_angle_rad.sin() as f32;
            let mut r_rot = 1.0f32;
            let mut r_rot_hi = 1.0f32;
            for &idx in pixels.iter().step_by(stride) {
                let x = (idx % w) as f32 / scale;
                let y = (idx / w) as f32 / scale;
                let dx = x - pcx;
                let dy = y - pcy;
                let u = ca * dx + sa * dy;
                let v = (-sa * dx + ca * dy) * inv_sy;
                let d = (u * u + v * v).sqrt();
                if d > r_rot { r_rot = d; }
                let dxh = x - high_cx;
                let dyh = y - high_cy;
                let uh = ca * dxh + sa * dyh;
                let vh = (-sa * dxh + ca * dyh) * inv_sy;
                let dh = (uh * uh + vh * vh).sqrt();
                if dh > r_rot_hi { r_rot_hi = dh; }
            }
            let r_rot = r_rot * 1.02;
            radial_cands.push((pcx, pcy, pcx, pcy, r_rot, sy_rot, pca_angle_deg));
            radial_cands.push((pcx, pcy, high_cx, high_cy, r_rot, sy_rot, pca_angle_deg));
            radial_cands.push((pcx, pcy, low_cx, low_cy, r_rot, sy_rot, pca_angle_deg));
            radial_cands.push((high_cx, high_cy, high_cx, high_cy, r_rot_hi * 1.02, sy_rot, pca_angle_deg));
        }
        // External-center curved-arc radial candidates via Kasa algebraic circle fit on iso-luminance ridges
        // (natively models thick C-shaped Golgi cisternae, bent tubes, and curved shaded membranes in SVG 1.1!)
        if area_1x >= 180.0 && fill_ratio < 0.72 && lums.len() >= 48 {
            let mut try_kasa_subset = |sub: &[(f32, f32, f32)]| {
                if sub.len() < 12 {
                    return;
                }
                let inv_s = 1.0 / (sub.len() as f64);
                let smx = sub.iter().map(|v| v.1 as f64).sum::<f64>() * inv_s;
                let smy = sub.iter().map(|v| v.2 as f64).sum::<f64>() * inv_s;
                let mut ka = [[0.0f64; 3]; 3];
                let mut kr = [0.0f64; 3];
                for &(_, x, y) in sub {
                    let dx = x as f64 - smx;
                    let dy = y as f64 - smy;
                    let r2 = dx * dx + dy * dy;
                    ka[0][0] += dx * dx;
                    ka[0][1] += dx * dy;
                    ka[1][1] += dy * dy;
                    ka[2][2] += 1.0;
                    kr[0] += dx * r2;
                    kr[1] += dy * r2;
                    kr[2] += r2;
                }
                ka[1][0] = ka[0][1];
                if let Some(sol) = solve_3x3(ka, kr) {
                    let acx = (smx + 0.5 * sol[0]) as f32;
                    let acy = (smy + 0.5 * sol[1]) as f32;
                    if !acx.is_finite() || !acy.is_finite() {
                        return;
                    }
                    let mut r_min_a = f32::INFINITY;
                    let mut r_max_a = 0.0f32;
                    let mut sux = 0.0f64;
                    let mut suy = 0.0f64;
                    for &idx in pixels.iter().step_by(stride) {
                        let dx = (idx % w) as f32 / scale - acx;
                        let dy = (idx / w) as f32 / scale - acy;
                        let d = (dx * dx + dy * dy).sqrt();
                        if d < r_min_a { r_min_a = d; }
                        if d > r_max_a { r_max_a = d; }
                        if d > 1e-3 {
                            sux += (dx / d) as f64;
                            suy += (dy / d) as f64;
                        }
                    }
                    let np = ((pixels.len() + stride - 1) / stride).max(1) as f64;
                    let mean_dir = ((sux / np).powi(2) + (suy / np).powi(2)).sqrt();
                    let max_dim = bw.max(bh);
                    let thick = r_max_a - r_min_a;
                    if r_max_a > 8.0
                        && r_max_a <= max_dim * 3.5
                        && r_min_a > r_max_a * 0.22
                        && thick >= 4.5
                        && thick <= r_max_a * 0.78
                        && mean_dir < 0.985
                    {
                        radial_cands.push((acx, acy, acx, acy, r_max_a * 1.01, 1.0, 0.0));
                    }
                }
            };
            let k_arc = (lums.len() / 5).clamp(16, 400);
            try_kasa_subset(&lums[lums.len() - k_arc..]); // bright specular ridge
            try_kasa_subset(&lums[..k_arc]);              // dark rim ridge
        }

        let mut best_params: Option<(f32, f32, f32, f32, f32, f32, f32, f32, Vec<GradientStop>)> = None;
        for &(ccx, ccy, ffx, ffy, r_use, sy_use, ang_deg) in &radial_cands {
            let (rmse, stops) = eval_radial_cand(ccx, ccy, ffx, ffy, r_use, sy_use, ang_deg);
            if best_params.as_ref().map_or(true, |bp| rmse < bp.0) {
                best_params = Some((rmse, ccx, ccy, ffx, ffy, r_use, sy_use, ang_deg, stops));
            }
        }

        // Fast 2-stage coordinate-descent refinement:
        // - Internal center (3D spheres / tilted ovals): refine focal (fx, fy) and radius r
        // - External center (curved Golgi / bent tube): refine concentric center of curvature (cx, cy) + r_max!
        if let Some((mut b_rmse, mut ccx, mut ccy, mut b_fx, mut b_fy, mut b_r, b_sy, b_ang, mut b_stops)) = best_params {
            let center_inside = ccx >= x0 && ccx <= x1 && ccy >= y0 && ccy <= y1;
            if center_inside && b_rmse < solid_rmse * 0.65 && b_r >= 6.0 {
                let ca = b_ang.to_radians().cos();
                let sa = b_ang.to_radians().sin();
                for &step_frac in &[0.14f32, 0.06f32] {
                    let df = b_r * step_frac;
                    let dfy = df * b_sy;
                    let dr = b_r * step_frac;
                    let trials = [
                        (b_fx + df * ca, b_fy + df * sa, b_r),
                        (b_fx - df * ca, b_fy - df * sa, b_r),
                        (b_fx - dfy * sa, b_fy + dfy * ca, b_r),
                        (b_fx + dfy * sa, b_fy - dfy * ca, b_r),
                        (b_fx, b_fy, b_r + dr),
                        (b_fx, b_fy, (b_r - dr).max(2.0)),
                    ];
                    for (tfx, tfy, tr) in trials {
                        let (rmse, stops) = eval_radial_cand(ccx, ccy, tfx, tfy, tr, b_sy, b_ang);
                        if rmse + 0.03 < b_rmse {
                            b_rmse = rmse;
                            b_fx = tfx;
                            b_fy = tfy;
                            b_r = tr;
                            b_stops = stops;
                        }
                    }
                }
            } else if !center_inside && (b_sy - 1.0).abs() < 0.05 && b_rmse < solid_rmse * 0.72 && b_r >= 10.0 {
                for &step_frac in &[0.08f32, 0.03f32] {
                    let dc = (b_r * step_frac).clamp(1.0, 12.0);
                    let trials = [(ccx + dc, ccy), (ccx - dc, ccy), (ccx, ccy + dc), (ccx, ccy - dc)];
                    for (tcx, tcy) in trials {
                        let mut tr_max = 1.0f32;
                        for &idx in pixels.iter().step_by(stride) {
                            let dx = (idx % w) as f32 / scale - tcx;
                            let dy = (idx / w) as f32 / scale - tcy;
                            let d = (dx * dx + dy * dy).sqrt();
                            if d > tr_max { tr_max = d; }
                        }
                        let tr = tr_max * 1.01;
                        let (rmse, stops) = eval_radial_cand(tcx, tcy, tcx, tcy, tr, 1.0, 0.0);
                        if rmse + 0.03 < b_rmse {
                            b_rmse = rmse;
                            ccx = tcx;
                            ccy = tcy;
                            b_fx = tcx;
                            b_fy = tcy;
                            b_r = tr;
                            b_stops = stops;
                        }
                    }
                }
            }
            // Convert user-space (b_fx, b_fy) to gradient-space (fx_g, fy_g) clamped strictly inside b_r
            let inv_sy = 1.0 / b_sy.max(0.10);
            let ca = b_ang.to_radians().cos();
            let sa = b_ang.to_radians().sin();
            let dx_f = b_fx - ccx;
            let dy_f = b_fy - ccy;
            let (mut fx_g, mut fy_g) = if b_ang.abs() > 0.1 {
                (ccx + ca * dx_f + sa * dy_f, ccy + (-sa * dx_f + ca * dy_f) * inv_sy)
            } else {
                (b_fx, ccy + dy_f * inv_sy)
            };
            let vdx = fx_g - ccx;
            let vdy = fy_g - ccy;
            let vd = (vdx * vdx + vdy * vdy).sqrt();
            if vd > b_r * max_focal_ratio {
                let sc = (b_r * max_focal_ratio) / vd;
                fx_g = ccx + vdx * sc;
                fy_g = ccy + vdy * sc;
            }
            best_radial = Some((
                b_rmse,
                Paint::RadialGradient {
                    cx: ccx,
                    cy: ccy,
                    fx: fx_g,
                    fy: fy_g,
                    r: b_r,
                    sy: b_sy,
                    angle_deg: b_ang,
                    stops: b_stops,
                },
            ));
        }
    }

    let chosen: Option<(f32, Paint, bool)> = if sphere_radial_only {
        // V14 (WS3): On pre-validated circular 3D spheres, bypass `rr < lr * 0.85` so off-center
        // specular highlights on small atoms (`r < 8.5px`) aren't stolen by LinearGradient!
        best_radial.map(|(rr, rp)| (rr, rp, true))
    } else {
        match (best_linear, best_radial) {
            (Some((lr, lp)), Some((rr, rp))) => {
                if rr < lr * 0.85 {
                    Some((rr, rp, true))
                } else {
                    Some((lr, lp, false))
                }
            }
            (Some((lr, lp)), None) => Some((lr, lp, false)),
            (None, Some((rr, rp))) => Some((rr, rp, true)),
            (None, None) => None,
        }
    };

    if let Some((rmse, paint, is_radial)) = chosen {
        // Check genuine visible stop span so flat JPEG/noise panels never turn into fake gradients
        let stops_ref = match &paint {
            Paint::LinearGradient { stops, .. } | Paint::RadialGradient { stops, .. } => stops,
            Paint::Solid(_) => &[][..],
        };
        let mut max_span_rgb = 0.0f32;
        for i in 0..stops_ref.len() {
            for j in (i + 1)..stops_ref.len() {
                let ca = stops_ref[i].color;
                let cb = stops_ref[j].color;
                let d = ((ca.r as f32 - cb.r as f32).powi(2)
                    + (ca.g as f32 - cb.g as f32).powi(2)
                    + (ca.b as f32 - cb.b as f32).powi(2))
                .sqrt();
                if d > max_span_rgb {
                    max_span_rgb = d;
                }
            }
        }
        let min_span = if area_1x < 120.0 { 24.0f32 } else { 12.0f32 };
        // V38: Reject steep-cliff white-cutout RadialGradients on huge background regions
        // (e.g., #fdf3f2 -> #fffefe in dt=0.042 faking a pastel-to-white panel border).
        let has_steep_white_cliff = is_radial
            && area_1x >= 100_000.0
            && stops_ref.windows(2).any(|w| {
                let dt = (w[1].offset - w[0].offset).abs();
                let d = ((w[0].color.r as f32 - w[1].color.r as f32).powi(2)
                    + (w[0].color.g as f32 - w[1].color.g as f32).powi(2)
                    + (w[0].color.b as f32 - w[1].color.b as f32).powi(2))
                .sqrt();
                let hi_lum = 0.299 * w[1].color.r as f32
                    + 0.587 * w[1].color.g as f32
                    + 0.114 * w[1].color.b as f32;
                let lo_lum = 0.299 * w[0].color.r as f32
                    + 0.587 * w[0].color.g as f32
                    + 0.114 * w[0].color.b as f32;
                dt <= 0.08 && d >= 8.0 && (hi_lum >= 251.0 || lo_lum >= 251.0)
            });
        let accepted = if has_steep_white_cliff {
            false
        } else if solid_rmse < 6.8 {
            // Low-amplitude large/medium panel gradient (e.g., subtle white -> pale-blue backgrounds
            // perforated by text/icon holes): allow slightly higher RMSE ratio on huge panels >= 2000px^2
            // when the RGB stop span is clearly visible (>= 10 RGB) so AA hole fringes don't veto true gradients!
            if !is_radial && area_1x >= 2000.0 && max_span_rgb >= 10.0 {
                rmse <= 2.8 && rmse <= solid_rmse * 0.65
            } else {
                max_span_rgb >= 8.0 && rmse <= 2.4 && rmse <= solid_rmse * 0.45
            }
        } else {
            let max_rel = if sphere_radial_only && sr_pre < 8.5 { 0.60 } else { 0.52 };
            max_span_rgb >= min_span && rmse <= grad_fit_tol && rmse <= solid_rmse * max_rel
        };
        if accepted {
            return Some((paint, is_radial));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsq_1d_stops_endpoint_extrapolation_and_cylinder() {
        // 1. Monotonic linear gradient sampled only on interior [0.06..0.94] -> must extrapolate 0% & 100% accurately!
        let mut samples = Vec::new();
        for i in 6..=94 {
            let t = i as f32 / 100.0;
            samples.push((t, [20.0 + 200.0 * t, 40.0 + 160.0 * t, 240.0 - 180.0 * t]));
        }
        let stops = fit_1d_stops(&samples, 5);
        assert!(stops.len() == 2, "pure linear gradient should prune to 2 stops, got {}", stops.len());
        assert!((stops[0].color.r as i32 - 20).abs() <= 4, "start r={}", stops[0].color.r);
        assert!((stops[1].color.r as i32 - 220).abs() <= 4, "end r={}", stops[1].color.r);

        // 2. Non-monotonic 3D cylindrical gradient (dark -> bright highlight at t=0.35 -> dark)
        let mut cyl = Vec::new();
        for i in 2..=98 {
            let t = i as f32 / 100.0;
            let v = if t <= 0.35 {
                40.0 + 200.0 * (t / 0.35)
            } else {
                240.0 - 200.0 * ((t - 0.35) / 0.65)
            };
            cyl.push((t, [v * 0.5, v * 0.8, v]));
        }
        let cstops = fit_1d_stops(&cyl, 6);
        assert!(cstops.len() >= 3, "cylindrical gradient needs >=3 stops, got {}", cstops.len());
        let peak = eval_stops(&cstops, 0.35);
        assert!((peak[2] - 240.0).abs() < 8.0, "cylinder specular peak missed: {:?}", peak);
    }

    #[test]
    fn test_lsq_1d_stops_curved_arc_active_band() {
        // Curved Golgi arc whose pixels occupy only t in [0.61..0.99] -> active band binning must
        // keep first stop near 0.61 (not 0.0!) and accurately capture the non-monotonic ridge!
        let mut samples = Vec::new();
        for i in 61..=99 {
            let t = i as f32 / 100.0;
            let u = (t - 0.61) / 0.38;
            let bump = (-((u - 0.40) / 0.30).powi(2)).exp();
            samples.push((t, [175.0 + 80.0 * bump, 95.0 + 140.0 * bump, 20.0 + 145.0 * bump]));
        }
        let stops = fit_1d_stops(&samples, 7);
        assert!(stops.len() >= 3, "curved arc ridge needs >=3 stops, got {}", stops.len());
        assert!(stops[0].offset >= 0.58 && stops[0].offset <= 0.64, "active band start drifted: {}", stops[0].offset);
        let peak = eval_stops(&stops, 0.61 + 0.40 * 0.38);
        assert!((peak[0] - 255.0).abs() < 8.0 && (peak[1] - 235.0).abs() < 10.0, "curved arc peak missed: {:?}", peak);
    }

    #[test]
    fn test_smooth_soft_label_boundaries_shaves_tooth_preserves_crisp_edge() {
        use crate::io_bin::Config;
        let w = 24usize;
        let h = 24usize;
        let n = w * h;
        let mut labels = vec![0i32; n];
        // Region 1 occupies right half (x >= 12), plus TWO 1px protrusions into left half:
        //   - (11, 6): soft boundary (boundary[idx] = 0.05) -> MUST be shaved to label 0!
        //   - (11, 16): crisp edge (boundary[idx] = 0.85) -> MUST be preserved as label 1!
        for y in 0..h {
            for x in 12..w {
                labels[y * w + x] = 1;
            }
        }
        labels[6 * w + 11] = 1;
        labels[16 * w + 11] = 1;

        let mut boundary = vec![0.05f32; n];
        for y in 14..=18 {
            for x in 10..=13 {
                boundary[y * w + x] = 0.85;
            }
        }
        let mut orig_rgb = vec![0u8; n * 3];
        for y in 0..h {
            for x in 0..w {
                let c = (y * w + x) * 3;
                // Soft shading blend near (11, 6) so both regions are close in color
                if x < 12 {
                    orig_rgb[c] = 120; orig_rgb[c + 1] = 180; orig_rgb[c + 2] = 240;
                } else {
                    orig_rgb[c] = 90; orig_rgb[c + 1] = 150; orig_rgb[c + 2] = 225;
                }
            }
        }
        let c_tooth = (6 * w + 11) * 3;
        orig_rgb[c_tooth] = 110; orig_rgb[c_tooth + 1] = 170; orig_rgb[c_tooth + 2] = 235;

        let pkt = InputPacket {
            w1x: 12,
            h1x: 12,
            scale: 2,
            w2: w,
            h2: h,
            config: Config {
                color_merge_lab: 6.0,
                barrier_weight: 2.0,
                min_region_area: 4.0,
                curve_tol_px: 0.45,
                grad_fit_tol: 12.0,
                stroke_bleed_px: 0.0,
                palette_de: 0.0,
                min_facet_area: 4.0,
                max_colors: 0,
                enable_gradients: true,
                enable_circles: true,
                enable_palette_snap: false,
                enable_strokes: true,
            },
            clean_rgb: orig_rgb.clone(),
            orig_rgb,
            boundary,
            thin: vec![0.0f32; n],
        };
        let mut seg = SegmentationResult {
            w2: w,
            h2: h,
            labels,
            regions: vec![
                RegionInfo {
                    id: 0, area: 286, paint: Paint::Solid(Rgb { r: 120, g: 180, b: 240 }),
                    mean_rgb: Rgb { r: 120, g: 180, b: 240 }, is_thin: false, touches_border: true,
                    bbox: [0, 0, 12, h],
                },
                RegionInfo {
                    id: 1, area: 290, paint: Paint::Solid(Rgb { r: 90, g: 150, b: 225 }),
                    mean_rgb: Rgb { r: 90, g: 150, b: 225 }, is_thin: false, touches_border: true,
                    bbox: [11, 0, w, h],
                },
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 2,
            stats_after_rag: 2,
            stats_linear_grads: 0,
            stats_radial_grads: 0,
        };
        smooth_soft_label_boundaries(&mut seg, &pkt, 2, 0.28, None);
        assert_eq!(seg.labels[6 * w + 11], 0, "Soft 1px fractal tooth should be shaved!");
        assert_eq!(seg.labels[16 * w + 11], 1, "Crisp edge pixel must NEVER be modified!");
    }

    #[test]
    fn test_absorb_ultra_low_contrast_thin_slivers_cleans_facet_preserves_contrast() {
        let lut = LabLut::new();
        let w = 40usize;
        let h = 40usize;
        let n = w * h;
        // Flat #81b1de crystal facet split horizontally by TWO 2px-wide ribbons:
        //  - Region 2 (y=12..15): #90bbe1 (dRGB=18, DeltaE=4.5) flanked by #81b1de above & below -> MUST ABSORB!
        //  - Region 3 (y=26..29): #b4d1e7 (dRGB=62, DeltaE=14.5) foreground bar -> MUST PRESERVE!
        let mut labels = vec![0i32; n];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if (12..16).contains(&y) && x >= 2 && x < 38 {
                    labels[idx] = 2;
                } else if y >= 16 && y < 26 {
                    labels[idx] = 1; // second facet piece of exact same #81b1de color!
                } else if (26..30).contains(&y) && x >= 2 && x < 38 {
                    labels[idx] = 3;
                } else if y >= 30 {
                    labels[idx] = 4; // third facet piece of exact same #81b1de color!
                }
            }
        }
        let mk_reg = |id: usize, area: usize, c: Rgb, tb: bool| RegionInfo {
            id, area, paint: Paint::Solid(c), mean_rgb: c, is_thin: false, touches_border: tb, bbox: [0, 0, w, h],
        };
        let facet = Rgb { r: 0x81, g: 0xb1, b: 0xde };
        let ghost = Rgb { r: 0x90, g: 0xbb, b: 0xe1 };
        let bar = Rgb { r: 0xb4, g: 0xd1, b: 0xe7 };
        let mut seg = SegmentationResult {
            w2: w, h2: h, labels,
            regions: vec![
                mk_reg(0, 480, facet, true),
                mk_reg(1, 400, facet, true),
                mk_reg(2, 144, ghost, false),
                mk_reg(3, 144, bar, false),
                mk_reg(4, 400, facet, true),
            ],
            bg_color: Rgb { r: 255, g: 255, b: 255 },
            stats_initial_regions: 5, stats_after_rag: 5, stats_linear_grads: 0, stats_radial_grads: 0,
        };
        let absorbed = absorb_ultra_low_contrast_thin_slivers(&mut seg, &lut, 2.0);
        assert_eq!(absorbed, 1, "Only the ultra-low-contrast ghost ribbon should be absorbed");
        assert!(seg.labels[13 * w + 20] != 2, "Ghost ribbon #90bbe1 should be merged into #81b1de facet");
        assert_eq!(seg.labels[27 * w + 20], 3, "Higher-contrast foreground bar #b4d1e7 must be preserved!");
    }

    #[test]
    fn test_heap_item_deterministic_total_order() {
        let a = HeapItem { cost: 1.5, u: 10, v: 20, ver_u: 1, ver_v: 1 };
        let b = HeapItem { cost: 1.5, u: 10, v: 21, ver_u: 1, ver_v: 1 };
        let c = HeapItem { cost: 1.5, u: 9, v: 99, ver_u: 0, ver_v: 0 };
        let d = HeapItem { cost: 1.5, u: 10, v: 20, ver_u: 1, ver_v: 2 };
        let cheap = HeapItem { cost: 0.5, u: 999, v: 999, ver_u: 9, ver_v: 9 };

        assert_ne!(a, b);
        assert_ne!(a, d);
        assert_eq!(a, a);
        // BinaryHeap pops the greatest item by Ord; verify strict deterministic ordering
        let mut h1 = BinaryHeap::from([b, d, a, cheap, c]);
        let mut h2 = BinaryHeap::from([c, a, cheap, d, b]);
        let o1: Vec<(u32, u32, u32, u32)> = std::iter::from_fn(|| h1.pop())
            .map(|x| (x.u, x.v, x.ver_u, x.ver_v))
            .collect();
        let o2: Vec<(u32, u32, u32, u32)> = std::iter::from_fn(|| h2.pop())
            .map(|x| (x.u, x.v, x.ver_u, x.ver_v))
            .collect();
        assert_eq!(o1, o2);
        assert_eq!(o1[0], (999, 999, 9, 9));
        assert_eq!(o1[1], (9, 99, 0, 0));
        assert_eq!(o1[2], (10, 20, 1, 1));
        assert_eq!(o1[3], (10, 20, 1, 2));
        assert_eq!(o1[4], (10, 21, 1, 1));
    }
}
