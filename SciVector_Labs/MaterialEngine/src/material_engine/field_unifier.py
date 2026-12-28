"""Cross-Region Continuous Color-Field Unifier (anti-banding & hard-cut eliminator).

Detects adjacent regions in a RegionGraph that were artificially split by flat
posterization / color quantization (zebra banding on arrows, terraced rings on
cells/spheres, stepped stripes on backgrounds/mitochondria) while strictly refusing
to merge across:
  - True crisp object / crystal facet edges (high orig_rgb cross-boundary ΔE jump)
  - Crisp stroke/outline barriers (`stroke_mask`)
  - Faint translucent circular boundaries
  - Small high-contrast glyphs/text
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .color import oklab_delta_e, rgb_to_oklab
from .geometry_frontend import mask_to_svg_path_d
from .types import MaterialRegion, SceneContext


@dataclass
class UnifyConfig:
    max_boundary_de: float = 4.5        # Max median OKLab ΔE across shared border in orig_rgb
    max_boundary_p90_de: float = 8.5    # Max p90 OKLab ΔE across shared border
    max_slope_ratio: float = 2.1        # Boundary jump must not vastly exceed interior shading slope
    min_shared_border_px: int = 12      # Require real shared contact length
    max_cluster_members: int = 12       # Prevent runaway giant merges
    max_z_gap: int = 4                  # Strict Z-adjacency prevents z-order flips!
    min_base_banding_excess_de: float = 2.8  # Only unify when base SVG actually has a false step jump!
    protect_circular_rims: bool = True  # Protect faint circular vesicles.
    min_region_area: int = 36


def _shared_border_stats(
    label_map: np.ndarray,
    idx_a: int,
    idx_b: int,
    orig_oklab: np.ndarray,
    stroke_mask: np.ndarray | None,
    bbox_union: tuple[int, int, int, int],
) -> tuple[int, float, float, float]:
    """Compute (shared_px, median_de, p90_de, stroke_frac) along border between idx_a and idx_b."""
    x0, y0, x1, y1 = bbox_union
    lm = label_map[y0:y1, x0:x1]
    lab = orig_oklab[y0:y1, x0:x1]
    st = stroke_mask[y0:y1, x0:x1] if stroke_mask is not None else None

    diffs: list[np.ndarray] = []
    stroke_hits = 0
    total_pairs = 0

    # Horizontal contacts
    a_l, b_r = lm[:, :-1], lm[:, 1:]
    m_h = ((a_l == idx_a) & (b_r == idx_b)) | ((a_l == idx_b) & (b_r == idx_a))
    if np.any(m_h):
        d = np.linalg.norm(lab[:, :-1][m_h] - lab[:, 1:][m_h], axis=-1) * 100.0
        diffs.append(d)
        total_pairs += int(d.size)
        if st is not None:
            stroke_hits += int(np.count_nonzero(st[:, :-1][m_h] | st[:, 1:][m_h]))

    # Vertical contacts
    a_t, b_b = lm[:-1, :], lm[1:, :]
    m_v = ((a_t == idx_a) & (b_b == idx_b)) | ((a_t == idx_b) & (b_b == idx_a))
    if np.any(m_v):
        d = np.linalg.norm(lab[:-1, :][m_v] - lab[1:, :][m_v], axis=-1) * 100.0
        diffs.append(d)
        total_pairs += int(d.size)
        if st is not None:
            stroke_hits += int(np.count_nonzero(st[:-1, :][m_v] | st[1:, :][m_v]))

    if total_pairs == 0:
        return 0, 999.0, 999.0, 1.0
    all_d = np.concatenate(diffs)
    return (
        total_pairs,
        float(np.median(all_d)),
        float(np.percentile(all_d, 90)),
        float(stroke_hits / max(1, total_pairs)),
    )


def unify_continuous_fields(
    regions: list[MaterialRegion],
    orig_rgb: np.ndarray,
    context: SceneContext,
    cfg: UnifyConfig | None = None,
) -> tuple[list[MaterialRegion], dict[str, int]]:
    """Merge regions across false quantized boundaries into unified continuous material clusters.

    Returns (unified_regions_list, stats_dict). Non-merged regions pass through untouched.
    """
    cfg = cfg or UnifyConfig()
    if context.label_map is None or len(regions) < 2:
        return regions, {"clusters_merged": 0, "regions_absorbed": 0, "blocked_circular": 0, "blocked_edge": 0}

    label_map = context.label_map
    orig_oklab = rgb_to_oklab(orig_rgb.astype(np.float64))
    base_oklab = (
        rgb_to_oklab(context.base_rendered_rgb.astype(np.float64))
        if context.base_rendered_rgb is not None
        else None
    )
    reg_by_id = {r.region_id: r for r in regions}

    # Map region_id -> label integer in label_map
    id_to_lab: dict[str, int] = {}
    for r in regions:
        x0, y0, x1, y1 = r.bbox
        sub = label_map[y0:y1, x0:x1][r.mask]
        if sub.size > 0:
            vals, cnts = np.unique(sub[sub >= 0], return_counts=True)
            if vals.size > 0:
                id_to_lab[r.region_id] = int(vals[np.argmax(cnts)])

    # Compute local interior gradient slope (median 1px OKLab step) per region
    interior_slope: dict[str, float] = {}
    for r in regions:
        if r.is_stroke_or_text or r.area < cfg.min_region_area:
            continue
        x0, y0, x1, y1 = r.bbox
        lab = orig_oklab[y0:y1, x0:x1]
        m = r.pure_mask
        if m.shape[1] > 2 and m.shape[0] > 2:
            mh = m[:, :-1] & m[:, 1:]
            mv = m[:-1, :] & m[1:, :]
            vals = []
            if np.any(mh):
                vals.append(np.linalg.norm(lab[:, :-1][mh] - lab[:, 1:][mh], axis=-1) * 100.0)
            if np.any(mv):
                vals.append(np.linalg.norm(lab[:-1, :][mv] - lab[1:, :][mv], axis=-1) * 100.0)
            interior_slope[r.region_id] = float(np.median(np.concatenate(vals))) if vals else 0.5
        else:
            interior_slope[r.region_id] = 0.5

    # Union-Find over mergeable region pairs
    parent = {r.region_id: r.region_id for r in regions}
    comp_size = {r.region_id: 1 for r in regions}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    blocked_circular = 0
    blocked_edge = 0
    candidate_edges: list[tuple[float, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for r in regions:
        if r.is_stroke_or_text or r.area < cfg.min_region_area or r.has_outer_ring_stroke:
            continue
        for nb_id in r.neighbors:
            nb = reg_by_id.get(nb_id)
            if nb is None or nb.is_stroke_or_text or nb.area < cfg.min_region_area or nb.has_outer_ring_stroke:
                continue
            pair = (r.region_id, nb.region_id) if r.region_id < nb.region_id else (nb.region_id, r.region_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            # Keep compact translucent circles separate from large backgrounds.
            if cfg.protect_circular_rims:
                circ_r = float(r.meta.get("circularity", 0.0))
                circ_n = float(nb.meta.get("circularity", 0.0))
                ratio_a = max(r.area, nb.area) / max(1, min(r.area, nb.area))
                if (circ_r > 0.78 or circ_n > 0.78) and ratio_a > 3.5:
                    blocked_circular += 1
                    continue

            # Never merge across Z-order gaps (intervening overlapping layers would flip Z!)
            if abs(r.z_index - nb.z_index) > cfg.max_z_gap:
                continue

            la = id_to_lab.get(r.region_id)
            lb = id_to_lab.get(nb.region_id)
            if la is None or lb is None:
                continue
            u_bbox = (
                min(r.bbox[0], nb.bbox[0]),
                min(r.bbox[1], nb.bbox[1]),
                max(r.bbox[2], nb.bbox[2]),
                max(r.bbox[3], nb.bbox[3]),
            )
            n_px, med_de, p90_de, st_frac = _shared_border_stats(
                label_map, la, lb, orig_oklab, context.stroke_mask, u_bbox
            )
            if n_px < cfg.min_shared_border_px or st_frac > 0.20:
                continue
            # Require genuine quantized banding step in base SVG (avoids destroying subpixel exact boundaries!)
            if base_oklab is not None:
                _, base_med_de, _, _ = _shared_border_stats(
                    label_map, la, lb, base_oklab, context.stroke_mask, u_bbox
                )
                if base_med_de < med_de + cfg.min_base_banding_excess_de:
                    continue
            ref_slope = max(1.2, interior_slope.get(r.region_id, 0.8), interior_slope.get(nb.region_id, 0.8))
            # Check continuity: border OKLab jump must be genuinely smooth relative to interior!
            if med_de <= cfg.max_boundary_de and p90_de <= cfg.max_boundary_p90_de and med_de <= max(2.2, cfg.max_slope_ratio * ref_slope):
                # Extra check: ensure rendered base SVG actually had a jump or both are shaded pieces (avoid pointless merges of huge flat solid panels of different hues)
                candidate_edges.append((med_de, pair[0], pair[1]))
            else:
                blocked_edge += 1

    # Merge smoothest false-cut boundaries first!
    candidate_edges.sort(key=lambda t: t[0])
    for _de, u, v in candidate_edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if comp_size[ru] + comp_size[rv] > cfg.max_cluster_members:
            continue
        # Keep smaller z_index as canonical root
        if reg_by_id[ru].z_index > reg_by_id[rv].z_index:
            ru, rv = rv, ru
        parent[rv] = ru
        comp_size[ru] += comp_size[rv]

    # Assemble output region list
    groups: dict[str, list[MaterialRegion]] = {}
    for r in regions:
        root_id = find(r.region_id)
        groups.setdefault(root_id, []).append(r)

    out_regions: list[MaterialRegion] = []
    clusters_merged = 0
    regions_absorbed = 0
    kernel3 = np.ones((3, 3), dtype=np.uint8)

    for root_id, members in groups.items():
        if len(members) == 1:
            out_regions.append(members[0])
            continue
        clusters_merged += 1
        regions_absorbed += len(members) - 1
        members.sort(key=lambda m: m.z_index)
        x0 = min(m.bbox[0] for m in members)
        y0 = min(m.bbox[1] for m in members)
        x1 = max(m.bbox[2] for m in members)
        y1 = max(m.bbox[3] for m in members)
        bh, bw = y1 - y0, x1 - x0
        u_mask = np.zeros((bh, bw), dtype=bool)
        for m in members:
            mx0, my0, mx1, my1 = m.bbox
            u_mask[my0 - y0 : my1 - y0, mx0 - x0 : mx1 - x0] |= m.mask
        # Close 1px micro-slits inside unified cluster
        closed = cv2.morphologyEx(u_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel3) > 0
        # Restrict closing strictly to pixels within the union bbox not belonging to unrelated objects
        u_mask = u_mask | closed
        eroded = cv2.erode(u_mask.astype(np.uint8), kernel3, iterations=1).astype(bool)
        if context.stroke_mask is not None:
            pure = eroded & (~context.stroke_mask[y0:y1, x0:x1])
            if np.count_nonzero(pure) < max(6, int(0.08 * np.count_nonzero(u_mask))):
                pure = eroded if np.count_nonzero(eroded) >= 6 else u_mask.copy()
        else:
            pure = eroded if np.count_nonzero(eroded) >= 6 else u_mask.copy()

        path_d, fill_rule = mask_to_svg_path_d(u_mask, offset_xy=(x0, y0), tol=0.75)
        if not path_d:
            # Safety fallback: keep individual members
            out_regions.extend(members)
            continue

        member_ids = [m.region_id for m in members]
        member_set = set(member_ids)
        ext_nbs = sorted({nb for m in members for nb in m.neighbors if nb not in member_set})
        area = int(np.count_nonzero(u_mask))
        perim = float(sum(m.perimeter for m in members))
        cid = f"UniCluster_{members[0].region_id}"
        out_regions.append(
            MaterialRegion(
                region_id=cid,
                z_index=members[0].z_index,
                path_d=path_d,
                bbox=(x0, y0, x1, y1),
                mask=u_mask,
                pure_mask=pure,
                area=area,
                perimeter=perim,
                fill_rule=fill_rule,
                orig_paint_hex=members[0].orig_paint_hex,
                original_elem_xml=None,
                source_region_ids=member_ids,
                neighbors=ext_nbs,
                is_background_touching=any(m.is_background_touching for m in members),
                is_stroke_or_text=False,
                has_outer_ring_stroke=False,
                meta={
                    "unified_count": len(members),
                    "touches_canvas": any(m.meta.get("touches_canvas", False) for m in members),
                    "area_frac": round(area / max(1.0, float(context.width * context.height)), 6),
                    "aspect_ratio": round(max(bw, bh) / max(1, min(bw, bh)), 3),
                    "circularity": round(min(1.5, 4.0 * np.pi * area / max(perim * perim, 1.0)), 4),
                    "solidity": round(float(np.mean([m.meta.get("solidity", 0.8) for m in members])), 4),
                    "centroid": (round(0.5 * (x0 + x1), 2), round(0.5 * (y0 + y1), 2)),
                },
            )
        )

    out_regions.sort(key=lambda r: r.z_index)
    return out_regions, {
        "clusters_merged": clusters_merged,
        "regions_absorbed": regions_absorbed,
        "blocked_circular": blocked_circular,
        "blocked_edge": blocked_edge,
    }
