//! Crack-free planar BoundaryGraph and exact face assembly (outer loops + holes).
//!
//! Pixel (x, y) occupies [x, x+1] x [y, y+1] in the (W+1) x (H+1) corner grid.
//! Directed boundary half-edges keep `left_region` on the LEFT (standard CCW in screen Y-down
//! means signed area > 0 for clockwise / < 0 for counter-clockwise, handled consistently).
//! Every shared chain between two locked topological junctions (degree != 2) is extracted
//! and fitted ONCE so adjacent regions share bit-exact Bezier control points.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GridPt {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SharedChain {
    pub id: usize,
    pub pts: Vec<GridPt>,
    pub closed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ChainRef {
    pub chain_id: usize,
    pub forward: bool,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct FaceLoop {
    pub chains: Vec<ChainRef>,
    pub closed_pts_count: usize,
    pub signed_area: f64,
    pub nbr_regions: Vec<usize>, // distinct non-border neighbor region IDs touching this loop
}

#[derive(Clone, Debug)]
pub struct RegionFace {
    pub region_id: usize,
    pub loops: Vec<FaceLoop>,
}

pub struct BoundaryGraph {
    pub chains: Vec<SharedChain>,
    pub faces: Vec<RegionFace>,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct HalfEdge {
    u: GridPt,
    v: GridPt,
    dir: u8, // 0:E (+x), 1:S (+y), 2:W (-x), 3:N (-y)
    left: i32,
    right: i32,
}

fn canonical_undirected_edge(a: GridPt, b: GridPt) -> (GridPt, GridPt) {
    if a <= b { (a, b) } else { (b, a) }
}

pub fn build_boundary_graph(labels: &[i32], w: usize, h: usize, num_regions: usize) -> BoundaryGraph {
    let get = |x: i32, y: i32| -> i32 {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
            -1
        } else {
            labels[(y as usize) * w + (x as usize)]
        }
    };

    // Collect directed half-edges for every region (keeping region on the RIGHT in screen coords,
    // which traces outer boundary clockwise in Y-down and holes counter-clockwise).
    // Verify convention:
    //   Pixel (x, y) is at [x, x+1] x [y, y+1].
    //   Top edge:    (x, y) -> (x+1, y)   dir=0 (E), interior below (y), outside above (y-1)
    //   Right edge:  (x+1, y) -> (x+1, y+1) dir=1 (S), interior left (x), outside right (x+1)
    //   Bottom edge: (x+1, y+1) -> (x, y+1) dir=2 (W), interior above (y), outside below (y+1)
    //   Left edge:   (x, y+1) -> (x, y)   dir=3 (N), interior right (x), outside left (x-1)
    // With this convention, the region is ALWAYS on the RIGHT of the directed edge!
    // Outer loop has positive shoelace sum sum(x_i y_{i+1} - x_{i+1} y_i) > 0, holes have < 0.
    let mut reg_edges: Vec<Vec<HalfEdge>> = vec![Vec::new(); num_regions];
    let mut undirected_edges: HashSet<(GridPt, GridPt)> = HashSet::new();

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let r = get(x, y);
            if r < 0 {
                continue;
            }
            let ru = r as usize;

            // Top: neighbor (x, y-1)
            let nt = get(x, y - 1);
            if nt != r {
                let u = GridPt { x, y };
                let v = GridPt { x: x + 1, y };
                reg_edges[ru].push(HalfEdge { u, v, dir: 0, left: nt, right: r });
                undirected_edges.insert(canonical_undirected_edge(u, v));
            }
            // Right: neighbor (x+1, y)
            let nr = get(x + 1, y);
            if nr != r {
                let u = GridPt { x: x + 1, y };
                let v = GridPt { x: x + 1, y: y + 1 };
                reg_edges[ru].push(HalfEdge { u, v, dir: 1, left: nr, right: r });
                undirected_edges.insert(canonical_undirected_edge(u, v));
            }
            // Bottom: neighbor (x, y+1)
            let nb = get(x, y + 1);
            if nb != r {
                let u = GridPt { x: x + 1, y: y + 1 };
                let v = GridPt { x, y: y + 1 };
                reg_edges[ru].push(HalfEdge { u, v, dir: 2, left: nb, right: r });
                undirected_edges.insert(canonical_undirected_edge(u, v));
            }
            // Left: neighbor (x-1, y)
            let nl = get(x - 1, y);
            if nl != r {
                let u = GridPt { x, y: y + 1 };
                let v = GridPt { x, y };
                reg_edges[ru].push(HalfEdge { u, v, dir: 3, left: nl, right: r });
                undirected_edges.insert(canonical_undirected_edge(u, v));
            }
        }
    }

    // Compute undirected vertex degree across the global planar partition to locate junctions
    let mut deg: HashMap<GridPt, u8> = HashMap::with_capacity(undirected_edges.len());
    for &(a, b) in &undirected_edges {
        *deg.entry(a).or_insert(0) += 1;
        *deg.entry(b).or_insert(0) += 1;
    }

    // Canonical shared chain deduplication map:
    // Key = (first_pt, second_pt, last_pt, len) -> chain_id (checked exact match)
    let mut chains: Vec<SharedChain> = Vec::new();
    let mut chain_lookup: HashMap<(GridPt, GridPt, GridPt, usize), Vec<usize>> = HashMap::new();

    let mut intern_chain = |pts: Vec<GridPt>, closed: bool| -> ChainRef {
        // Canonicalize orientation so reverse chain finds the EXACT same SharedChain!
        if closed {
            // For closed loop (pts[0] == pts[last]), canonicalize by starting at min GridPt
            // and choosing lex-smaller direction.
            let m = pts.len() - 1; // unique vertices
            let mut min_i = 0usize;
            for i in 1..m {
                if pts[i] < pts[min_i] {
                    min_i = i;
                }
            }
            let next_pt = pts[(min_i + 1) % m];
            let prev_pt = pts[(min_i + m - 1) % m];
            let forward = next_pt <= prev_pt;
            let mut canon = Vec::with_capacity(m + 1);
            if forward {
                for k in 0..m {
                    canon.push(pts[(min_i + k) % m]);
                }
            } else {
                for k in 0..m {
                    canon.push(pts[(min_i + m - k) % m]);
                }
            }
            canon.push(canon[0]);
            let key = (canon[0], canon[1], canon[m - 1], canon.len());
            if let Some(cands) = chain_lookup.get(&key) {
                for &cid in cands {
                    if chains[cid].closed && chains[cid].pts == canon {
                        return ChainRef { chain_id: cid, forward };
                    }
                }
            }
            let cid = chains.len();
            chains.push(SharedChain { id: cid, pts: canon, closed: true });
            chain_lookup.entry(key).or_default().push(cid);
            ChainRef { chain_id: cid, forward }
        } else {
            // Open chain between two junctions: compare forward vs reversed lex order
            let rev_better = {
                let n = pts.len();
                let mut res = false;
                for i in 0..n {
                    let a = pts[i];
                    let b = pts[n - 1 - i];
                    if a != b {
                        res = b < a;
                        break;
                    }
                }
                res
            };
            let forward = !rev_better;
            let canon = if forward {
                pts
            } else {
                let mut r = pts;
                r.reverse();
                r
            };
            let key = (canon[0], canon[1], *canon.last().unwrap(), canon.len());
            if let Some(cands) = chain_lookup.get(&key) {
                for &cid in cands {
                    if !chains[cid].closed && chains[cid].pts == canon {
                        return ChainRef { chain_id: cid, forward };
                    }
                }
            }
            let cid = chains.len();
            chains.push(SharedChain { id: cid, pts: canon, closed: false });
            chain_lookup.entry(key).or_default().push(cid);
            ChainRef { chain_id: cid, forward }
        }
    };

    // Trace closed loops for every region independently using right-turn rule at pinches,
    // then split each loop at global junction vertices (deg != 2) into shared chains!
    let mut faces: Vec<RegionFace> = Vec::with_capacity(num_regions);

    for r in 0..num_regions {
        let edges = &reg_edges[r];
        if edges.is_empty() {
            continue;
        }
        let mut out_map: HashMap<GridPt, Vec<usize>> = HashMap::with_capacity(edges.len());
        for (ei, e) in edges.iter().enumerate() {
            out_map.entry(e.u).or_default().push(ei);
        }
        let mut used = vec![false; edges.len()];
        let mut face_loops: Vec<FaceLoop> = Vec::new();

        for start_ei in 0..edges.len() {
            if used[start_ei] {
                continue;
            }
            let mut loop_pts: Vec<GridPt> = Vec::new();
            let mut loop_nbrs: HashSet<usize> = HashSet::new();
            let mut cur_ei = start_ei;
            loop {
                used[cur_ei] = true;
                let e = edges[cur_ei];
                loop_pts.push(e.u);
                if e.left >= 0 {
                    loop_nbrs.insert(e.left as usize);
                }
                let next_pt = e.v;

                // Pick next outgoing unused edge from next_pt; if pinch (2 choices), pick sharpest right turn
                // (dir + 1) % 4 is right turn in E=0,S=1,W=2,N=3 (keeping region on right!).
                let cands = &out_map[&next_pt];
                let mut chosen = None;
                let pref_dirs = [(e.dir + 1) % 4, e.dir, (e.dir + 3) % 4, (e.dir + 2) % 4];
                'search: for &pd in &pref_dirs {
                    for &cei in cands {
                        if !used[cei] && edges[cei].dir == pd {
                            chosen = Some(cei);
                            break 'search;
                        }
                    }
                }
                if let Some(nei) = chosen {
                    cur_ei = nei;
                } else {
                    // Loop closed back to start_pt
                    break;
                }
            }

            if loop_pts.len() < 4 {
                continue;
            }
            // Compute shoelace signed area
            let mut area2 = 0.0f64;
            let m = loop_pts.len();
            for i in 0..m {
                let p0 = loop_pts[i];
                let p1 = loop_pts[(i + 1) % m];
                area2 += (p0.x as f64) * (p1.y as f64) - (p1.x as f64) * (p0.y as f64);
            }
            let signed_area = 0.5 * area2;

            // Find all global junction indices along this loop
            let junctions: Vec<usize> = (0..m)
                .filter(|&i| *deg.get(&loop_pts[i]).unwrap_or(&2) != 2)
                .collect();

            let mut loop_chains: Vec<ChainRef> = Vec::new();
            if junctions.is_empty() {
                let mut closed_pts = loop_pts;
                closed_pts.push(closed_pts[0]);
                loop_chains.push(intern_chain(closed_pts, true));
            } else {
                let nj = junctions.len();
                for ji in 0..nj {
                    let s = junctions[ji];
                    let t = junctions[(ji + 1) % nj];
                    let mut seg_pts = Vec::new();
                    let mut idx = s;
                    loop {
                        seg_pts.push(loop_pts[idx]);
                        if idx == t && seg_pts.len() > 1 {
                            break;
                        }
                        idx = (idx + 1) % m;
                    }
                    // If single junction on a loop (s == t), seg_pts forms a closed loop pinned at s
                    let is_single_pinned = nj == 1;
                    loop_chains.push(intern_chain(seg_pts, is_single_pinned && false));
                }
            }

            let mut nbr_regions: Vec<usize> = loop_nbrs.into_iter().collect();
            nbr_regions.sort_unstable();
            face_loops.push(FaceLoop {
                chains: loop_chains,
                closed_pts_count: m,
                signed_area,
                nbr_regions,
            });
        }

        if !face_loops.is_empty() {
            faces.push(RegionFace {
                region_id: r,
                loops: face_loops,
            });
        }
    }

    BoundaryGraph { chains, faces }
}
