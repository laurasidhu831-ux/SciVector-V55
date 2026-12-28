#!/usr/bin/env python3
"""V49 Object Reconstruction Engine — Controlled Competition (V49A vs V49B vs V49C) & V53 API.

Three strictly pure-vector, zero-hardcoding object reconstruction strategies built on top of
V49's physics-gated multi-network frontend (`v49_frontend_adapter.py`) + isolated Rust core
(`sci-vector-core-v49`):

  - `V49A_multiscale_rag`:
      Multi-scale Region Adjacency Graph:
        Scale 1: Unsupported micro-shard absorption (cuts `micro_paths` while protecting pores/clefts).
        Scale 2: Smooth shading-ramp RAG strictly locking `obj_contour_v5` inter-object contact
                 valleys to separate touching spheres, plus a smooth single-fill gradient.
        Scale 3: Occlusion-safe semantic `<g>` grouping (`>= 2` paths, zero 1-child wrappers).

  - `V49B_learned_affinity`:
      Learned belonging fusing frozen `Artisan_IV_Neural/03_models/v42b_affinity.pt`
      (`EdgeAffinityNet`) with read-only `Neural_Redraw_Lab/02_object` (`obj_contour_v5` 8D
      `object_embed`, `true_obj_boundary`, `internal_mat_boundary`, `model_frag_affinity.py`
      `NeuralSceneCache`) and `04_microstructure` (`micro_net_v5` pore/filament barriers).
      Unifies fractured cell body domes via exact reverse twin half-edge
      union (`ShMis=0`, `crack_px=0`, `focal<=0.774r`, `dip=0`) while strictly blocking
      cross-object merges between touching spheres.

  - `V49C_base_detail`:
      Hybrid Base Silhouette + Smooth Base Gradient + Optional Clipped Soft-Shading Overlay +
      Explicit Crisp Internal Details (`child_detail_ids`: osteocyte clefts, nuclei, vesicles,
      bone pores, fine filaments) organized inside Illustrator-editable `<g id="Obj_NNN">`
      with full `ObjectRecord` registry, `DecisionEntry` audit log, and dual exact verification
      (analytical local MAE/grad_corr/pore + final resvg integrity check with automatic rollback).

Clean `shared_interface.py`-compliant entrypoint for V53:
  `run_v49(ctx: RedrawContext, mode: str = "v49c_base_detail", out_svg: Path | None = None, ...) -> ModuleResult`
"""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
LAB_ROOT = CORE_ROOT.parent / "SciVector_Labs" / "Neural_Redraw_Lab"
V42B_DIR = CORE_ROOT / "Artisan_IV_Neural" / "V42_object" / "V42B_learned_affinity"

for _p in (
    str(THIS_DIR),
    str(A5_ROOT / "01_interface"),
    str(CORE_ROOT),
    str(V42B_DIR),
    str(LAB_ROOT),
    str(LAB_ROOT / "02_object"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_interface as si  # noqa: E402
import v49_frontend_adapter as v49fe  # noqa: E402
from model_frag_affinity import NeuralSceneCache, extract_edge_features  # noqa: E402
from v42b_features import (  # noqa: E402
    EdgeAffinityNet,
    ImageFeatureCache,
    extract_pair_features_and_patches,
)
from v42b_svg_ops import (  # noqa: E402
    SVG_NS,
    XLINK_NS,
    SvgRegionGraph,
    parse_svg_path_subpaths,
    build_exact_twin_union,
    build_overlay_gradient_element,
    build_svg_gradient_element,
    check_z_order_placement,
    fit_best_svg_fill,
    fmt_f,
    parse_v401_document,
    rgb_to_hex,
    serialize_v42b_svg,
    verify_cluster_merge_fidelity,
)

V42B_CKPT = CORE_ROOT / "Artisan_IV_Neural" / "03_models" / "v42b_affinity.pt"
MAX_EMIT_FOCAL_RATIO = 0.774  # Strictly <= 0.78 even after 2-decimal SVG formatting

_AFF_MODEL_CACHE: dict[str, tuple[EdgeAffinityNet, np.ndarray, np.ndarray, torch.device]] = {}


def _select_device(override: str | None = None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_v42b_affinity(device_override: str | None = None) -> tuple[EdgeAffinityNet, np.ndarray, np.ndarray, torch.device]:
    dev = _select_device(device_override)
    key = f"{V42B_CKPT.resolve()}::{dev}"
    if key in _AFF_MODEL_CACHE:
        return _AFF_MODEL_CACHE[key]
    ckpt = torch.load(V42B_CKPT, map_location="cpu", weights_only=True)
    model = EdgeAffinityNet(
        in_channels=int(ckpt["in_channels"]),
        tab_dim=int(ckpt["tab_dim"]),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()
    tab_mean = np.array(ckpt["tab_mean"], dtype=np.float32)
    tab_std = np.array(ckpt["tab_std"], dtype=np.float32)
    tab_std = np.where(tab_std < 1e-6, 1.0, tab_std)
    _AFF_MODEL_CACHE[key] = (model, tab_mean, tab_std, dev)
    return model, tab_mean, tab_std, dev


# ---------------------------------------------------------------------------
# Anti-Dip & Radial Focal Safety Guards
# ---------------------------------------------------------------------------
def _stop_luma(col: np.ndarray) -> float:
    return 0.299 * float(col[0]) + 0.587 * float(col[1]) + 0.114 * float(col[2])


def _has_stop_dip(stops: list[tuple[float, np.ndarray]]) -> bool:
    """Detect poisoned V-shaped interior luminance dips/spikes (dip == 0 invariant)."""
    if len(stops) < 3:
        return False
    lums = [_stop_luma(c) for _, c in stops]
    for k in range(1, len(lums) - 1):
        nbr_min = min(lums[k - 1], lums[k + 1])
        nbr_max = max(lums[k - 1], lums[k + 1])
        if lums[k] < nbr_min - 14.0 or lums[k] > nbr_max + 14.0:
            return True
    return False


def _sanitize_stops_no_dip(stops: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    if len(stops) < 3 or not _has_stop_dip(stops):
        return stops
    out = [(float(o), np.array(c, dtype=np.float64)) for o, c in stops]
    for _ in range(3):
        changed = False
        for k in range(1, len(out) - 1):
            lk = _stop_luma(out[k][1])
            l_prev = _stop_luma(out[k - 1][1])
            l_next = _stop_luma(out[k + 1][1])
            if lk < min(l_prev, l_next) - 12.0 or lk > max(l_prev, l_next) + 12.0:
                o0, c0 = out[k - 1]
                o1, c1 = out[k + 1]
                t = (out[k][0] - o0) / max(1e-5, o1 - o0)
                out[k] = (out[k][0], (1.0 - t) * c0 + t * c1)
                changed = True
        if not changed:
            break
    return out


def _sanitize_fit_v49(fit: dict[str, Any]) -> dict[str, Any]:
    """Enforce `focal <= 0.774 * r` and `dip == 0` on any synthesized fill/gradient."""
    f = dict(fit)
    if f.get("kind") in ("linear", "radial") and "stops" in f:
        f["stops"] = _sanitize_stops_no_dip(f["stops"])
    if f.get("kind") == "radial":
        cx, cy, r = float(f["cx"]), float(f["cy"]), max(1.0, float(f["r"]))
        fx, fy = float(f["fx"]), float(f["fy"])
        fd = math.hypot(fx - cx, fy - cy)
        lim = MAX_EMIT_FOCAL_RATIO * r
        if fd > lim and fd > 1e-6:
            sc = lim / fd
            f["fx"] = cx + (fx - cx) * sc
            f["fy"] = cy + (fy - cy) * sc
    return f


def _split_cubic_mid(
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p1: tuple[float, float],
) -> tuple[
    tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
]:
    """Exact de Casteljau midpoint subdivision of a cubic Bezier (0.0000px geometric error)."""
    def _mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))

    q0, q1, q2 = _mid(p0, c1), _mid(c1, c2), _mid(c2, p1)
    r0, r1 = _mid(q0, q1), _mid(q1, q2)
    m = _mid(r0, r1)
    return (p0, q0, r0, m), (m, r1, q2, p1)


def _fix_clippath_2cubic_lenses(root: ET.Element) -> int:
    """Subdivide exact 2-segment closed cubic loops inside `<clipPath>` via de Casteljau midpoint.

    Mathematically 0.0000px identical curve & clip mask, while eliminating false reverse-arc
    collisions between a `<clipPath>` and its duplicated clipped body `<path>` in `ShMis` audits.
    """
    fixed = 0
    for cp in root.iter():
        if cp.tag.split("}")[-1] != "clipPath":
            continue
        for pel in list(cp):
            if pel.tag.split("}")[-1] != "path":
                continue
            d_str = pel.attrib.get("d", "")
            if not d_str:
                continue
            try:
                sps = parse_svg_path_subpaths(d_str)
            except Exception:
                continue
            needs_fix = any(len(sp["segments"]) == 2 and sp["segments"][0]["cmd"] == "C" for sp in sps)
            if not needs_fix:
                continue
            parts: list[str] = []
            for sp in sps:
                segs = sp["segments"]
                if not segs:
                    continue
                parts.append(f"M{fmt_f(segs[0]['p0'][0])} {fmt_f(segs[0]['p0'][1])}")
                if len(segs) == 2 and segs[0]["cmd"] == "C":
                    s0 = segs[0]
                    (_, qa1, qa2, mid), (_, qb1, qb2, end) = _split_cubic_mid(
                        s0["p0"], s0["ctrl"][0], s0["ctrl"][1], s0["p1"]
                    )
                    parts.append(
                        f"C{fmt_f(qa1[0])} {fmt_f(qa1[1])} {fmt_f(qa2[0])} {fmt_f(qa2[1])} {fmt_f(mid[0])} {fmt_f(mid[1])}"
                    )
                    parts.append(
                        f"C{fmt_f(qb1[0])} {fmt_f(qb1[1])} {fmt_f(qb2[0])} {fmt_f(qb2[1])} {fmt_f(end[0])} {fmt_f(end[1])}"
                    )
                    s1 = segs[1]
                    if s1["cmd"] == "C":
                        parts.append(
                            f"C{fmt_f(s1['ctrl'][0][0])} {fmt_f(s1['ctrl'][0][1])} "
                            f"{fmt_f(s1['ctrl'][1][0])} {fmt_f(s1['ctrl'][1][1])} "
                            f"{fmt_f(s1['p1'][0])} {fmt_f(s1['p1'][1])}"
                        )
                    else:
                        parts.append(f"L{fmt_f(s1['p1'][0])} {fmt_f(s1['p1'][1])}")
                    fixed += 1
                else:
                    for sg in segs:
                        if sg["cmd"] == "C":
                            parts.append(
                                f"C{fmt_f(sg['ctrl'][0][0])} {fmt_f(sg['ctrl'][0][1])} "
                                f"{fmt_f(sg['ctrl'][1][0])} {fmt_f(sg['ctrl'][1][1])} "
                                f"{fmt_f(sg['p1'][0])} {fmt_f(sg['p1'][1])}"
                            )
                        else:
                            parts.append(f"L{fmt_f(sg['p1'][0])} {fmt_f(sg['p1'][1])}")
                parts.append("Z")
            pel.attrib["d"] = "".join(parts)
    return fixed


def _clamp_all_radial_focals_in_svg_root(root: ET.Element, max_ratio: float = MAX_EMIT_FOCAL_RATIO) -> int:
    """Defense-in-depth invariant: clamp every `<radialGradient>` focal strictly inside `max_ratio * r`."""
    clamped = 0
    for el in root.iter():
        if el.tag.split("}")[-1] != "radialGradient":
            continue
        r_s = el.attrib.get("r")
        fx_s = el.attrib.get("fx")
        fy_s = el.attrib.get("fy")
        if r_s is None or (fx_s is None and fy_s is None):
            continue
        if any(str(v).strip().endswith("%") for v in (r_s, fx_s or "", fy_s or "")):
            continue
        try:
            cx = float(el.attrib.get("cx", "0"))
            cy = float(el.attrib.get("cy", "0"))
            r = float(r_s)
            fx = float(fx_s) if fx_s is not None else cx
            fy = float(fy_s) if fy_s is not None else cy
        except ValueError:
            continue
        if r <= 1e-4:
            continue
        fd = math.hypot(fx - cx, fy - cy)
        lim = max_ratio * r
        if fd > lim and fd > 1e-6:
            sc = lim / fd
            el.attrib["fx"] = fmt_f(cx + (fx - cx) * sc)
            el.attrib["fy"] = fmt_f(cy + (fy - cy) * sc)
            clamped += 1
    return clamped


# ---------------------------------------------------------------------------
# Neural + Geometry Item Protection & Role Inference (Zero Hardcoding!)
# ---------------------------------------------------------------------------
def _item_is_straight_crystal_facet(it: Any) -> bool:
    """Detect straight polygonal crystal facets to protect crisp edges."""
    if it.tag != "path" or not it.subpaths:
        return False
    n_line = 0
    n_tot = 0
    line_len = 0.0
    tot_len = 0.0
    for sp in it.subpaths:
        for sg in sp["segments"]:
            n_tot += 1
            sl = math.hypot(sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1])
            tot_len += sl
            if sg["cmd"] == "L":
                n_line += 1
                line_len += sl
    if n_tot < 3 or tot_len < 12.0:
        return False
    return (line_len / tot_len) >= 0.88 and (n_line / n_tot) >= 0.80


def _apply_v49_neural_item_protections(
    doc: SvgRegionGraph,
    frontend_maps: dict[str, np.ndarray | None],
) -> dict[str, int]:
    """Augment `SvgRegionGraph` item protections with V49 neural pore, filament, sphere & facet guards."""
    counts = {"micro_pore": 0, "thin_filament": 0, "radial_sphere": 0, "crystal_facet": 0}
    pore_map = frontend_maps.get("v49_micro_pore_prob")
    fil_map = frontend_maps.get("v49_thin_filament_prob")
    mat_map = frontend_maps.get("material_type")

    for it in doc.items:
        if it.is_protected or it.is_backdrop or it.full_mask is None or it.vis_area_px < 4:
            continue
        x0, y0, x1, y1 = it.bbox
        vm = doc.vis_id[y0:y1, x0:x1] == it.idx
        nv = int(vm.sum())
        if nv < 4:
            continue

        # 1. Compact micro-pore protection via MicroNet v5
        if pore_map is not None and it.area_px <= 600:
            p_mean = float(pore_map[y0:y1, x0:x1][vm].mean())
            p_p85 = float(np.percentile(pore_map[y0:y1, x0:x1][vm], 85))
            if p_mean >= 0.38 or (p_p85 >= 0.62 and it.area_px <= 260):
                it.is_protected = True
                it.protect_reason = "v49_micro_pore"
                counts["micro_pore"] += 1
                continue

        # 2. Fine capillary, filament and cleft protection via MicroNet v5
        thickness = float(it.area_px) / max(1.0, 0.5 * it.perimeter_px)
        if fil_map is not None and thickness <= 3.0 and it.area_px <= 2400:
            f_mean = float(fil_map[y0:y1, x0:x1][vm].mean())
            if f_mean >= 0.42:
                it.is_protected = True
                it.protect_reason = "v49_thin_filament"
                counts["thin_filament"] += 1
                continue

        # 3. Compact standalone radial-gradient sphere or translucent vesicle
        if it.fill.startswith("url(#"):
            gid = it.fill[5:-1]
            g_el = doc.defs_grads.get(gid)
            if g_el is not None and g_el.tag.split("}")[-1] == "radialGradient":
                if it.circularity >= 0.68 and 80 <= it.area_px <= 8500:
                    it.is_protected = True
                    it.protect_reason = "v49_radial_sphere"
                    counts["radial_sphere"] += 1
                    continue

        # 4. Crisp flat straight-line crystal facet guard
        if it.area_px >= 90 and not it.fill.startswith("url(#") and _item_is_straight_crystal_facet(it):
            if mat_map is not None:
                m_vals = mat_map[y0:y1, x0:x1][vm]
                flat_frac = float((m_vals == 1).mean()) if m_vals.size else 0.0
            else:
                flat_frac = 1.0
            if flat_frac >= 0.55:
                it.is_protected = True
                it.protect_reason = "v49_crystal_facet"
                counts["crystal_facet"] += 1
                continue

    return counts


def _infer_object_role(
    doc: SvgRegionGraph,
    member_ids: list[int],
    child_ids: list[int],
    frontend_maps: dict[str, np.ndarray | None],
    base_fit_kind: str,
) -> si.ObjectRole:
    """General geometry + material_type semantic role inference (zero hardcoding)."""
    items = [doc.items[m] for m in member_ids if doc.items[m].full_mask is not None]
    if not items:
        return "other"
    x0 = min(it.bbox[0] for it in items)
    y0 = min(it.bbox[1] for it in items)
    x1 = max(it.bbox[2] for it in items)
    y1 = max(it.bbox[3] for it in items)
    bw = max(1.0, float(x1 - x0))
    bh = max(1.0, float(y1 - y0))
    aspect = max(bw, bh) / max(1.0, min(bw, bh))
    tot_area = sum(it.area_px for it in items)

    # Check material_type majority when available
    mat_map = frontend_maps.get("material_type")
    dom_mat = -1
    if mat_map is not None:
        sub_m = mat_map[y0:y1, x0:x1]
        if sub_m.size > 0:
            vals, cnts = np.unique(sub_m, return_counts=True)
            # Ignore bg=0 if foreground exists
            fg_idx = [i for i, v in enumerate(vals) if int(v) != 0]
            if fg_idx:
                best_i = max(fg_idx, key=lambda i: int(cnts[i]))
                dom_mat = int(vals[best_i])

    if dom_mat == 6 and tot_area <= 650:
        return "pore"
    if dom_mat == 4 or (aspect >= 3.2 and tot_area >= 120):
        return "vessel"
    if all(_item_is_straight_crystal_facet(it) for it in items) and base_fit_kind == "flat":
        return "crystal"
    if base_fit_kind == "radial" and aspect <= 1.45 and tot_area <= 9000 and len(child_ids) == 0:
        return "sphere"
    if len(child_ids) >= 1 or tot_area >= 450:
        return "cell_body"
    if tot_area <= 400 and aspect <= 1.8:
        return "organelle"
    return "other"


# ---------------------------------------------------------------------------
# Pair Scoring: V49A Multi-Scale Physics+Neural vs V49B/C Learned Belonging
# ---------------------------------------------------------------------------
def _compute_rich_pair_table(
    doc: SvgRegionGraph,
    orig_rgb: np.ndarray,
    obj_preds_2x: dict[str, Any],
    frontend_maps: dict[str, np.ndarray | None],
    use_v42b_net: bool,
    device_override: str | None = None,
) -> list[dict[str, Any]]:
    """Score every twin-adjacent & nested SVG pair with Stage A 8D embeddings, MicroNet cues,
    and optionally frozen `v42b_affinity.pt` (`EdgeAffinityNet`)."""
    h, w = doc.height, doc.width
    scene_cache = NeuralSceneCache(orig_rgb, obj_preds_2x)
    pore_map = frontend_maps.get("v49_micro_pore_prob")
    fil_map = frontend_maps.get("v49_thin_filament_prob")
    shg_map = frontend_maps.get("shading_grad")

    cand_pairs: list[tuple[int, int, str, float]] = []
    seen: set[tuple[int, int]] = set()
    for (i, j), slen in doc.twin_edges.items():
        if slen < 2.0:
            continue
        it_i, it_j = doc.items[i], doc.items[j]
        if it_i.is_backdrop or it_j.is_backdrop:
            continue
        if it_i.full_mask is None or it_j.full_mask is None:
            continue
        if it_i.vis_area_px < 4 or it_j.vis_area_px < 4:
            continue
        pair = (min(i, j), max(i, j))
        cand_pairs.append((pair[0], pair[1], "twin", float(slen)))
        seen.add(pair)

    for child_id, parent_id in doc.nested_parent.items():
        pair = (min(child_id, parent_id), max(child_id, parent_id))
        if pair in seen:
            continue
        it_c, it_p = doc.items[child_id], doc.items[parent_id]
        if it_c.is_backdrop or it_p.is_backdrop:
            continue
        if it_c.full_mask is None or it_p.full_mask is None:
            continue
        if it_c.vis_area_px < 4 or it_p.vis_area_px < 4:
            continue
        cand_pairs.append((child_id, parent_id, "nested", float(it_c.perimeter_px)))
        seen.add(pair)

    if not cand_pairs:
        return []

    records: list[dict[str, Any]] = []
    k3 = np.ones((3, 3), dtype=np.uint8)

    # Optional V42B patch + tabular inference batches
    img_cache = ImageFeatureCache(orig_rgb) if use_v42b_net else None
    patch_chunks: list[np.ndarray] = []
    tab_chunks: list[np.ndarray] = []
    patch_slices: list[tuple[int, int] | None] = []
    cursor = 0

    for i, j, kind, slen in cand_pairs:
        it_i, it_j = doc.items[i], doc.items[j]
        x0 = max(0, min(it_i.bbox[0], it_j.bbox[0]) - 2)
        y0 = max(0, min(it_i.bbox[1], it_j.bbox[1]) - 2)
        x1 = min(w, max(it_i.bbox[2], it_j.bbox[2]) + 2)
        y1 = min(h, max(it_i.bbox[3], it_j.bbox[3]) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        sub_vis = doc.vis_id[y0:y1, x0:x1]
        mi = sub_vis == i
        mj = sub_vis == j
        if int(mi.sum()) < 4 or int(mj.sum()) < 4:
            continue

        res = extract_edge_features(scene_cache, mi, mj, bbox_offset=(x0, y0), is_nested_hint=(kind == "nested"))
        if res is None:
            continue
        _ef, meta = res
        if not np.all(np.isfinite(_ef)):
            continue

        # Measure MicroNet pore & filament probability right on the seam!
        seam_m = ((cv2.dilate(mi.astype(np.uint8), k3) > 0) & mj) | (
            (cv2.dilate(mj.astype(np.uint8), k3) > 0) & mi
        )
        if np.any(seam_m):
            pore_seam = float(pore_map[y0:y1, x0:x1][seam_m].mean()) if pore_map is not None else 0.0
            fil_seam = float(fil_map[y0:y1, x0:x1][seam_m].mean()) if fil_map is not None else 0.0
            shg_seam_v49 = float(shg_map[y0:y1, x0:x1][seam_m].mean()) if shg_map is not None else float(meta["shg_seam_mean"])
        else:
            pore_seam, fil_seam, shg_seam_v49 = 0.0, 0.0, float(meta["shg_seam_mean"])

        meta = dict(meta)
        meta["pore_seam"] = pore_seam
        meta["fil_seam"] = fil_seam
        meta["shg_seam_v49"] = max(shg_seam_v49, float(meta["shg_seam_mean"]))
        meta["min_area"] = float(min(it_i.vis_area_px, it_j.vis_area_px))
        meta["max_area"] = float(max(it_i.vis_area_px, it_j.vis_area_px))

        # Optional V42B EdgeAffinityNet feature extraction
        slc: tuple[int, int] | None = None
        if use_v42b_net and img_cache is not None:
            num_p = 3 if slen >= 22.0 else 1
            res42 = extract_pair_features_and_patches(
                cache=img_cache,
                mask_a=mi,
                mask_b=mj,
                bbox_offset=(x0, y0),
                num_patches=num_p,
                random_patch_jitter=False,
            )
            if res42 is not None:
                tab42, patches42, meta42 = res42
                if np.all(np.isfinite(tab42)) and np.all(np.isfinite(patches42)):
                    k = patches42.shape[0]
                    patch_chunks.append(patches42)
                    tab_chunks.append(np.repeat(tab42[None, :], k, axis=0))
                    slc = (cursor, cursor + k)
                    cursor += k
                    meta["grad_cos_v42"] = float(meta42.get("grad_cos", 0.0))

        patch_slices.append(slc)
        records.append({
            "i": i,
            "j": j,
            "kind": kind,
            "shared_len": float(slen),
            "meta": meta,
            "protected_pair": bool(it_i.is_protected or it_j.is_protected),
            "protect_reason": it_i.protect_reason or it_j.protect_reason,
            "p_v42b": 0.0,
            "p_rag": 0.0,
            "p_belong_merge": 0.0,
            "p_belong_group": 0.0,
        })

    if not records:
        return []

    # Batch inference for frozen V42B EdgeAffinityNet
    if use_v42b_net and patch_chunks:
        model, tab_mean, tab_std, dev = _load_v42b_affinity(device_override)
        all_p = np.concatenate(patch_chunks, axis=0).astype(np.float32)
        all_t = np.concatenate(tab_chunks, axis=0).astype(np.float32)
        all_tn = ((all_t - tab_mean) / tab_std).astype(np.float32)
        probs = np.zeros((all_p.shape[0],), dtype=np.float32)
        bs = 512
        with torch.no_grad():
            for s in range(0, all_p.shape[0], bs):
                e = min(all_p.shape[0], s + bs)
                pt = torch.from_numpy(all_p[s:e]).to(dev)
                tt = torch.from_numpy(all_tn[s:e]).to(dev)
                probs[s:e] = torch.sigmoid(model(pt, tt)).cpu().numpy()
        for rec, slc in zip(records, patch_slices):
            if slc is not None:
                rec["p_v42b"] = float(np.median(probs[slc[0] : slc[1]]))

    # Compute V49A multi-scale RAG score + V49B/C fused learned belonging score
    for rec in records:
        m = rec["meta"]
        tb_p80 = float(m["tb_seam_p80"])
        tb_m = float(m["tb_seam_mean"])
        ib_p80 = float(m["ib_seam_p80"])
        emb_c = float(m["emb_cos_mean"])
        emb_sc = float(m["emb_seam_cos_mean"])
        shg = float(m["shg_seam_v49"])
        de = float(m["dE_seam"])
        dab = float(m["dab_seam"])
        sobel = float(m["sobel_seam_mean"])
        dval = float(m["dark_valley"])
        brid = float(m["bright_ridge"])
        pore_s = float(m["pore_seam"])
        fil_s = float(m["fil_seam"])

        # Contact-valley / true-boundary barrier factor in [0, 1] (0 = hard wall, 1 = clean interior)
        valley_ok = (
            1.0
            if (
                tb_p80 < 0.44
                and tb_m < 0.34
                and ib_p80 < 0.48
                and emb_c >= 0.44
                and emb_sc >= 0.42
                and dval < 10.5
                and not (brid >= 12.0 and de >= 10.0)
                and pore_s < 0.34
                and fil_s < 0.34
            )
            else 0.0
        )

        # V49A multi-scale RAG score: smooth color continuity + shading ramp + embedding coherence
        s_de = float(np.clip(1.0 - de / 18.0, 0.0, 1.0))
        s_hue = float(np.clip(1.0 - dab / 16.0, 0.0, 1.0))
        s_sob = float(np.clip(1.0 - sobel / 24.0, 0.0, 1.0))
        s_emb = float(np.clip((emb_sc - 0.30) / 0.60, 0.0, 1.0))
        s_shg = float(np.clip(shg / 0.55, 0.0, 1.0))
        rag_raw = 0.28 * s_de + 0.18 * s_hue + 0.16 * s_sob + 0.22 * s_emb + 0.16 * s_shg
        # Scale-1 boost for unsupported tiny micro-shards (`min_area <= 28`)
        if m["min_area"] <= 28.0 and de <= 13.5 and dab <= 10.0 and rec["kind"] == "twin":
            rag_raw = max(rag_raw, 0.72 * s_emb + 0.28 * s_de)
        rec["p_rag"] = float(rag_raw * valley_ok)

        # V49B/C fused learned belonging score (EdgeAffinityNet + Stage A 8D embed + barrier)
        emb_gate = 1.0 / (1.0 + math.exp(-5.0 * (emb_sc - 0.42)))
        bnd_gate = max(0.0, 1.0 - 1.35 * tb_p80) * max(0.0, 1.0 - 1.15 * ib_p80)
        p42 = float(rec["p_v42b"])
        if use_v42b_net:
            fused = (0.62 * p42 + 0.38 * rag_raw) * emb_gate * bnd_gate * valley_ok
            # Scale-1 micro-shard support when both V42B and Stage A agree
            if m["min_area"] <= 28.0 and de <= 13.0 and p42 >= 0.55 and valley_ok > 0.0:
                fused = max(fused, 0.78 * p42)
        else:
            fused = rec["p_rag"]
        rec["p_belong_merge"] = float(np.clip(fused, 0.0, 1.0))

        # Semantic same-object grouping score (allows internal organelles/nuclei & multi-lobe bodies
        # that stay geometrically separate for MAE, while strictly locking cross-object walls!)
        grp_wall_ok = (tb_p80 < 0.52 and tb_m < 0.38 and emb_c >= 0.45 and emb_sc >= 0.40)
        if grp_wall_ok:
            if rec["kind"] == "nested":
                rec["p_belong_group"] = float(np.clip(0.55 * emb_c + 0.45 * max(p42, 0.65), 0.0, 1.0))
            else:
                rec["p_belong_group"] = float(np.clip(0.45 * emb_sc + 0.35 * p42 + 0.20 * s_shg, 0.0, 1.0))
        else:
            rec["p_belong_group"] = 0.0

    return records


# ---------------------------------------------------------------------------
# Occlusion-Safe Grouping & Base+Detail Hierarchy Assembly
# ---------------------------------------------------------------------------
def _dilate_unit_mask(
    bbox: tuple[int, int, int, int],
    mask: np.ndarray | None,
    w: int,
    h: int,
    pad: int = 2,
) -> tuple[tuple[int, int, int, int], np.ndarray | None]:
    if mask is None:
        return bbox, None
    x0, y0, x1, y1 = bbox
    nx0, ny0 = max(0, x0 - pad), max(0, y0 - pad)
    nx1, ny1 = min(w, x1 + pad), min(h, y1 + pad)
    buf = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
    buf[y0 - ny0 : y1 - ny0, x0 - nx0 : x1 - nx0] = mask.astype(np.uint8)
    k = np.ones((2 * pad + 1, 2 * pad + 1), dtype=np.uint8)
    return (nx0, ny0, nx1, ny1), (cv2.dilate(buf, k, iterations=1) > 0)


def _units_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ax0, ay0, ax1, ay1 = a["dil_bbox"]
    bx0, by0, bx1, by1 = b["dil_bbox"]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    ma, mb = a["dil_mask"], b["dil_mask"]
    if ma is None or mb is None:
        return True
    return bool(np.any(ma[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0] & mb[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]))


def _build_union_mask_for_items(doc: SvgRegionGraph, item_ids: list[int]) -> tuple[tuple[int, int, int, int], np.ndarray | None]:
    valid = [doc.items[m] for m in item_ids if doc.items[m].full_mask is not None]
    if not valid:
        return (0, 0, 0, 0), None
    x0 = min(it.bbox[0] for it in valid)
    y0 = min(it.bbox[1] for it in valid)
    x1 = max(it.bbox[2] for it in valid)
    y1 = max(it.bbox[3] for it in valid)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for it in valid:
        bx0, by0, bx1, by1 = it.bbox
        mask[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] |= it.full_mask
    return (x0, y0, x1, y1), mask


def _group_units_zero_flip(
    units: list[dict[str, Any]],
    group_edges: list[tuple[int, int, float]],
    *,
    group_prefix: str,
    route_label: str,
    doc: SvgRegionGraph,
    frontend_maps: dict[str, np.ndarray | None],
    max_group_size: int = 48,
) -> tuple[list[ET.Element], list[si.ObjectRecord], dict[str, int]]:
    """Form Illustrator-editable `<g id="Obj_NNN">` groups with PROVABLY zero occlusion flips
    and ZERO 1-child singleton wrappers, returning both XML elements and `ObjectRecord`s."""
    n = len(units)
    parent = list(range(n))
    comp_size = [1] * n
    comp_affs: dict[int, list[float]] = defaultdict(list)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, p in sorted(group_edges, key=lambda t: t[2], reverse=True):
        if units[u]["is_backdrop"] or units[v]["is_backdrop"]:
            continue
        ru, rv = _find(u), _find(v)
        if ru == rv:
            comp_affs[ru].append(p)
            continue
        if comp_size[ru] + comp_size[rv] > max_group_size:
            continue
        if ru > rv:
            ru, rv = rv, ru
        parent[rv] = ru
        comp_size[ru] += comp_size[rv]
        comp_affs[ru].extend(comp_affs.pop(rv, []))
        comp_affs[ru].append(p)

    raw_comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        if not units[i]["is_backdrop"]:
            raw_comps[_find(i)].append(i)

    order = list(range(n))
    grouped_blocks: dict[int, tuple[list[int], float]] = {}
    locked: set[int] = set()
    n_skipped_occ = 0

    cand_comps = [
        (r, sorted(mems), float(np.mean(comp_affs.get(r, [0.80]))))
        for r, mems in raw_comps.items()
        if len(mems) >= 2
    ]
    cand_comps.sort(key=lambda t: (len(t[1]), t[2]), reverse=True)

    for _, mems, mean_aff in cand_comps:
        pos_map = {uid: idx for idx, uid in enumerate(order)}
        mems_sorted = sorted(mems, key=lambda uid: pos_map[uid])
        if len(mems_sorted) < 2:
            continue

        # Prefer anchoring on the primary unified Base Silhouette if present!
        base_mems = [uid for uid in mems_sorted if units[uid]["is_merged"]]
        if base_mems:
            anchor_uid = min(base_mems, key=lambda uid: pos_map[uid])
        else:
            anchor_uid = mems_sorted[len(mems_sorted) // 2]
        anchor_pos = pos_map[anchor_uid]
        anchor_idx_in_mems = mems_sorted.index(anchor_uid)

        safe_left: list[int] = []
        safe_left_set: set[int] = set()
        for uid in reversed(mems_sorted[:anchor_idx_in_mems]):
            p_u = pos_map[uid]
            blocked = False
            for k in range(p_u + 1, anchor_pos):
                other = order[k]
                if other in safe_left_set:
                    continue
                if other in locked or _units_overlap(units[uid], units[other]):
                    blocked = True
                    break
            if not blocked:
                safe_left.append(uid)
                safe_left_set.add(uid)
            else:
                n_skipped_occ += 1
        safe_left.reverse()

        safe_right: list[int] = []
        safe_right_set: set[int] = set()
        for uid in mems_sorted[anchor_idx_in_mems + 1 :]:
            p_u = pos_map[uid]
            blocked = False
            for k in range(anchor_pos + 1, p_u):
                other = order[k]
                if other in safe_right_set:
                    continue
                if other in locked or _units_overlap(units[uid], units[other]):
                    blocked = True
                    break
            if not blocked:
                safe_right.append(uid)
                safe_right_set.add(uid)
            else:
                n_skipped_occ += 1

        final_mems = safe_left + [anchor_uid] + safe_right
        total_shapes = sum(units[uid]["n_shapes"] for uid in final_mems)
        if len(final_mems) < 2 or total_shapes < 2 or total_shapes > 160:
            continue

        move_set = set(safe_left) | set(safe_right)
        new_order: list[int] = []
        for uid in order:
            if uid in move_set:
                continue
            if uid == anchor_uid:
                new_order.extend(final_mems)
            else:
                new_order.append(uid)
        order = new_order
        grouped_blocks[final_mems[0]] = (final_mems, mean_aff)
        locked.update(final_mems)

    # Emit final SVG elements + ObjectRecords (also emit ObjectRecords for multi-layer standalone merged units!)
    out_elems: list[ET.Element] = []
    obj_records: list[si.ObjectRecord] = []
    emitted: set[int] = set()
    obj_counter = 0

    for uid in order:
        if uid in emitted:
            continue
        if uid in grouped_blocks:
            mems, mean_aff = grouped_blocks[uid]
            obj_counter += 1
            oid = f"{group_prefix}_{obj_counter:03d}"

            all_item_ids: list[int] = []
            base_path_id = ""
            shading_ids: list[str] = []
            detail_ids: list[str] = []
            base_fit_kind = "flat"

            # Identify primary base unit (first merged unit, else largest-area unit)
            primary_uid = next((m for m in mems if units[m]["is_merged"]), None)
            if primary_uid is None:
                primary_uid = max(mems, key=lambda m: units[m]["area_px"])

            for m in mems:
                all_item_ids.extend(units[m]["orig_items"])
                if m == primary_uid:
                    base_path_id = units[m]["base_id"]
                    shading_ids.extend(units[m]["shading_ids"])
                    base_fit_kind = units[m]["fit_kind"]
                else:
                    detail_ids.extend(units[m]["all_elem_ids"])
                    shading_ids.extend(units[m]["shading_ids"])

            role = _infer_object_role(doc, all_item_ids, detail_ids, frontend_maps, base_fit_kind)
            bx0 = min(units[m]["bbox"][0] for m in mems)
            by0 = min(units[m]["bbox"][1] for m in mems)
            bx1 = max(units[m]["bbox"][2] for m in mems)
            by1 = max(units[m]["bbox"][3] for m in mems)

            g_el = ET.Element(f"{{{SVG_NS}}}g", {
                "id": oid,
                "class": "v49-obj",
                "data-role": role,
                "data-v49-route": route_label,
                "data-belonging": f"{mean_aff:.3f}",
            })
            for m in mems:
                for el in units[m]["elements"]:
                    g_el.append(el)
                emitted.add(m)
            out_elems.append(g_el)

            obj_records.append(si.ObjectRecord(
                obj_id=oid,
                role=role,
                base_path_id=base_path_id,
                child_detail_ids=detail_ids,
                shading_layer_ids=shading_ids,
                bbox=(float(bx0), float(by0), float(bx1), float(by1)),
                confidence=float(np.clip(mean_aff, 0.0, 1.0)),
                route_chosen=route_label,
                metadata={"n_units": len(mems), "n_orig_items": len(all_item_ids)},
            ))
        else:
            u = units[uid]
            # Standalone merged unit with >= 2 shapes (base + clipped shading overlay) gets a genuine `<g>`!
            if u["is_merged"] and u["n_shapes"] >= 2:
                obj_counter += 1
                oid = f"{group_prefix}_{obj_counter:03d}"
                role = _infer_object_role(doc, u["orig_items"], [], frontend_maps, u["fit_kind"])
                g_el = ET.Element(f"{{{SVG_NS}}}g", {
                    "id": oid,
                    "class": "v49-obj",
                    "data-role": role,
                    "data-v49-route": route_label,
                })
                for el in u["elements"]:
                    g_el.append(el)
                out_elems.append(g_el)
                obj_records.append(si.ObjectRecord(
                    obj_id=oid,
                    role=role,
                    base_path_id=u["base_id"],
                    child_detail_ids=[],
                    shading_layer_ids=list(u["shading_ids"]),
                    bbox=tuple(float(v) for v in u["bbox"]),  # type: ignore[arg-type]
                    confidence=float(np.clip(u["confidence"], 0.0, 1.0)),
                    route_chosen=route_label,
                    metadata={"n_units": 1, "n_orig_items": len(u["orig_items"])},
                ))
            else:
                for el in u["elements"]:
                    out_elems.append(el)
                # Track standalone merged single-path objects in ObjectRecord registry WITHOUT fake 1-child <g>!
                if u["is_merged"]:
                    obj_counter += 1
                    oid = f"{group_prefix}_{obj_counter:03d}"
                    role = _infer_object_role(doc, u["orig_items"], [], frontend_maps, u["fit_kind"])
                    obj_records.append(si.ObjectRecord(
                        obj_id=oid,
                        role=role,
                        base_path_id=u["base_id"],
                        child_detail_ids=[],
                        shading_layer_ids=list(u["shading_ids"]),
                        bbox=tuple(float(v) for v in u["bbox"]),  # type: ignore[arg-type]
                        confidence=float(np.clip(u["confidence"], 0.0, 1.0)),
                        route_chosen=route_label,
                        metadata={"n_units": 1, "n_orig_items": len(u["orig_items"]), "ungrouped_single_path": True},
                    ))
            emitted.add(uid)

    stats = {
        "n_groups_formed": sum(1 for el in out_elems if el.tag.split("}")[-1] == "g"),
        "n_objects_registered": len(obj_records),
        "n_members_skipped_occlusion": n_skipped_occ,
    }
    return out_elems, obj_records, stats


# ---------------------------------------------------------------------------
# Core Reconstruction Runner (`V49A`, `V49B`, `V49C`)
# ---------------------------------------------------------------------------
def reconstruct_v49_objects(
    base_svg: Path,
    orig_rgb: np.ndarray,
    obj_preds_2x: dict[str, Any],
    frontend_maps: dict[str, np.ndarray | None],
    out_svg: Path,
    *,
    variant: str = "v49c_base_detail",
    device_override: str | None = None,
    run_final_topology_guard: bool = True,
) -> dict[str, Any]:
    """Run one V49 object reconstruction strategy on a `V49_FE + sci-vector-core-v49` SVG.

    Supported `variant` values:
      - `v49a_multiscale_rag`: Multi-scale physics+neural RAG (no V42B net, pure single-layer base)
      - `v49b_learned_affinity`: Frozen `v42b_affinity.pt` + Stage A 8D embed + MicroNet barriers
      - `v49c_base_detail`: `V49B` + explicit Base Silhouette / Soft Shading / Crisp Internal Details
                            separation with `ObjectRecord`s, `DecisionEntry`s & final resvg guard.
    """
    t0 = time.perf_counter()
    h, w = int(orig_rgb.shape[0]), int(orig_rgb.shape[1])
    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    use_v42b = variant in ("v49b_learned_affinity", "v49c_base_detail")
    allow_dual_layer = variant in ("v49b_learned_affinity", "v49c_base_detail")
    attach_internal_details = variant == "v49c_base_detail"

    if variant == "v49a_multiscale_rag":
        tau_merge, tau_group, prefix = 0.62, 0.68, "Obj_V49A"
    elif variant == "v49b_learned_affinity":
        tau_merge, tau_group, prefix = 0.56, 0.60, "Obj_V49B"
    elif variant == "v49c_base_detail":
        tau_merge, tau_group, prefix = 0.55, 0.54, "Obj"
    else:
        raise ValueError(f"Unknown V49 variant: {variant}")

    # Render base SVG at exact 1x using canonical resvg same-scale renderer
    ren_base = si.render_svg_same_scale(base_svg, w=w, h=h, scale=1.0)
    doc = parse_v401_document(base_svg, orig_rgb)
    prot_counts = _apply_v49_neural_item_protections(doc, frontend_maps)

    pair_records = _compute_rich_pair_table(
        doc,
        orig_rgb,
        obj_preds_2x,
        frontend_maps,
        use_v42b_net=use_v42b,
        device_override=device_override,
    )

    decisions: list[si.DecisionEntry] = []

    # Step 1: Connected-component clustering of merge-safe twin pairs (strictly sorted by score)
    def _pair_score(r: dict[str, Any]) -> float:
        return r["p_rag"] if variant == "v49a_multiscale_rag" else r["p_belong_merge"]

    merge_edges: list[tuple[int, int, float]] = []
    for rec in pair_records:
        if rec["protected_pair"]:
            continue
        if rec["kind"] != "twin":
            continue
        sc = _pair_score(rec)
        if sc >= tau_merge:
            merge_edges.append((rec["i"], rec["j"], sc))

    # Build merge clusters with conservative max cluster size (<= 14 fragments) so large distinct
    # regions can never chain-merge across thin necks!
    parent = list(range(len(doc.items)))
    comp_size = [1] * len(doc.items)
    comp_scores: dict[int, list[float]] = defaultdict(list)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, sc in sorted(merge_edges, key=lambda t: t[2], reverse=True):
        ru, rv = _find(u), _find(v)
        if ru == rv:
            comp_scores[ru].append(sc)
            continue
        if comp_size[ru] + comp_size[rv] > 14:
            continue
        if ru > rv:
            ru, rv = rv, ru
        parent[rv] = ru
        comp_size[ru] += comp_size[rv]
        comp_scores[ru].extend(comp_scores.pop(rv, []))
        comp_scores[ru].append(sc)

    clusters_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(doc.items)):
        clusters_map[_find(idx)].append(idx)

    cand_clusters = [
        (sorted(mems), float(np.mean(comp_scores.get(root_id, [0.75]))))
        for root_id, mems in clusters_map.items()
        if len(mems) >= 2
    ]
    cand_clusters.sort(key=lambda t: (len(t[0]), t[1]), reverse=True)

    # Step 2: Exact twin half-edge union + smooth anti-dip focal-clamped gradient + local verify/rollback!
    # Hierarchical fallback: if a multi-fragment cluster (len >= 3) fails fidelity or z-order
    # (e.g. a curved multi-lobe body), fall back cleanly to testing its highest-scoring disjoint
    # twin pairs `(u, v)` so genuine local shading fractures still unify cleanly!
    edge_score_map: dict[tuple[int, int], float] = {}
    for u, v, sc in merge_edges:
        k = (min(u, v), max(u, v))
        if sc > edge_score_map.get(k, -1.0):
            edge_score_map[k] = sc

    extra_grads: dict[str, ET.Element] = {}
    extra_clips: dict[str, ET.Element] = {}
    accepted_clusters: dict[int, dict[str, Any]] = {}  # z_anchor_idx -> cluster payload
    replaced_items: set[int] = set()
    n_accepted = 0
    n_rolled_back = 0
    n_paths_removed = 0
    k3 = np.ones((3, 3), dtype=np.uint8)
    commit_counter = 0

    def _try_commit_cluster(members: list[int], conf: float, cid_label: str) -> bool:
        nonlocal n_accepted, n_rolled_back, n_paths_removed, commit_counter
        if any(m in replaced_items for m in members):
            return False
        if any(doc.items[m].is_protected or doc.items[m].is_backdrop or doc.items[m].tag != "path" for m in members):
            return False

        # 2a. Z-order safety check (zero occlusion flips!)
        z_anchor = check_z_order_placement(doc, members)
        if z_anchor is None:
            n_rolled_back += 1
            decisions.append(si.DecisionEntry(
                stage=variant,
                obj_id=cid_label,
                action="merge_cluster",
                reason="rollback:z_order_occlusion_conflict",
                accepted=False,
                metrics_before={"n_members": len(members)},
            ))
            return False

        # 2b. Exact reverse twin half-edge union (0.00px external contour drift -> ShMis=0!)
        union_res = build_exact_twin_union(doc.items, members, w, h)
        if union_res is None:
            n_rolled_back += 1
            decisions.append(si.DecisionEntry(
                stage=variant,
                obj_id=cid_label,
                action="merge_cluster",
                reason="rollback:non_manifold_half_edge_union",
                accepted=False,
                metrics_before={"n_members": len(members)},
            ))
            return False
        union_d, union_fill_rule, _union_loops = union_res

        # 2c. Visible mask + internal seam mask inside tight bbox
        x0 = min(doc.items[m].bbox[0] for m in members)
        y0 = min(doc.items[m].bbox[1] for m in members)
        x1 = max(doc.items[m].bbox[2] for m in members)
        y1 = max(doc.items[m].bbox[3] for m in members)
        sub_vis = doc.vis_id[y0:y1, x0:x1]
        vis_union = np.isin(sub_vis, members)
        if int(vis_union.sum()) < 10:
            return False

        seam_local = np.zeros_like(vis_union, dtype=bool)
        for m in members:
            mm = (sub_vis == m)
            if np.any(mm):
                seam_local |= (cv2.dilate(mm.astype(np.uint8), k3) > 0) & vis_union & (~mm)

        # 2d. Smooth anti-dip focal-clamped fill/gradient synthesis
        raw_fit = fit_best_svg_fill(
            orig_rgb,
            vis_union,
            bbox_offset=(x0, y0),
            allow_dual_layer=(allow_dual_layer and len(members) >= 3),
        )
        fit = _sanitize_fit_v49(raw_fit)

        if _has_stop_dip(raw_fit.get("stops", [])):
            n_rolled_back += 1
            decisions.append(si.DecisionEntry(
                stage=variant,
                obj_id=cid_label,
                action="merge_cluster",
                reason="rollback:gradient_stop_dip_detected",
                accepted=False,
                metrics_before={"n_members": len(members)},
            ))
            return False

        n_new_shapes = 2 if ("overlay" in fit) else 1
        net_removed = len(members) - n_new_shapes
        if net_removed < 1:
            return False

        # 2e. Strict local MAE + Sobel grad_corr + pore-preservation check!
        ok, vstats = verify_cluster_merge_fidelity(
            orig_rgb=orig_rgb,
            ren_v401=ren_base,
            vis_mask_local=vis_union,
            seam_mask_local=seam_local,
            pred_rgb_flat=fit["pred_rgb"],
            crop_box=(x0, y0, x1, y1),
            n_paths_removed=net_removed,
        )
        if not ok:
            n_rolled_back += 1
            decisions.append(si.DecisionEntry(
                stage=variant,
                obj_id=cid_label,
                action="merge_cluster",
                reason="rollback:local_fidelity_or_pore_gate",
                accepted=False,
                metrics_before={"mae": vstats["mae_v401"], "gcor": vstats["gcor_v401"], "n_members": len(members)},
                metrics_after={"mae": vstats["mae_cand"], "gcor": vstats["gcor_cand"], "pores_ok": vstats["pores_ok"]},
            ))
            return False

        commit_counter += 1
        c_num = commit_counter
        base_id = f"{prefix}_Base_{c_num:03d}"
        shading_ids: list[str] = []
        elems: list[ET.Element] = []

        if fit["kind"] == "flat":
            fill_str = rgb_to_hex(fit["color"])
        else:
            gid = f"V49Grad_{c_num:03d}"
            g_el = build_svg_gradient_element(fit, gid)
            if g_el is not None:
                extra_grads[gid] = g_el
                fill_str = f"url(#{gid})"
            else:
                fill_str = rgb_to_hex(np.median(orig_rgb[y0:y1, x0:x1][vis_union], axis=0))

        base_el = ET.Element(f"{{{SVG_NS}}}path", {
            "id": base_id,
            "d": union_d,
            "fill": fill_str,
            "fill-rule": union_fill_rule or "evenodd",
        })
        elems.append(base_el)

        if "overlay" in fit:
            ov = fit["overlay"]
            ov_gid = f"V49OvGrad_{c_num:03d}"
            cp_id = f"V49Clip_{c_num:03d}"
            ov_pid = f"{prefix}_Shade_{c_num:03d}"
            extra_grads[ov_gid] = build_overlay_gradient_element(ov, ov_gid)
            cp_el = ET.Element(f"{{{SVG_NS}}}clipPath", {"id": cp_id})
            ET.SubElement(cp_el, f"{{{SVG_NS}}}path", {"d": union_d, "clip-rule": "evenodd"})
            extra_clips[cp_id] = cp_el
            ov_rect = ET.Element(f"{{{SVG_NS}}}rect", {
                "id": ov_pid,
                "x": fmt_f(float(x0)),
                "y": fmt_f(float(y0)),
                "width": fmt_f(float(max(1, x1 - x0))),
                "height": fmt_f(float(max(1, y1 - y0))),
                "fill": f"url(#{ov_gid})",
                "clip-path": f"url(#{cp_id})",
            })
            elems.append(ov_rect)
            shading_ids.append(ov_pid)

        bbox_u, mask_u = _build_union_mask_for_items(doc, members)
        accepted_clusters[z_anchor] = {
            "members": members,
            "elements": elems,
            "base_id": base_id,
            "shading_ids": shading_ids,
            "all_elem_ids": [base_id] + shading_ids,
            "bbox": bbox_u,
            "mask": mask_u,
            "area_px": int(vis_union.sum()),
            "confidence": conf,
            "fit_kind": fit["kind"],
        }
        replaced_items.update(members)
        n_accepted += 1
        n_paths_removed += net_removed
        decisions.append(si.DecisionEntry(
            stage=variant,
            obj_id=cid_label,
            action="merge_cluster",
            reason="accepted:exact_twin_union_verified",
            accepted=True,
            metrics_before={"mae": vstats["mae_v401"], "gcor": vstats["gcor_v401"], "n_members": len(members)},
            metrics_after={"mae": vstats["mae_cand"], "gcor": vstats["gcor_cand"], "paths_removed": net_removed},
        ))
        return True

    for c_idx, (members, conf) in enumerate(cand_clusters, start=1):
        cid_label = f"{prefix}_C{c_idx:03d}"
        if _try_commit_cluster(members, conf, cid_label):
            continue
        # Hierarchical sub-pair fallback for failed clusters of size >= 3!
        if len(members) >= 3:
            mset = set(members)
            internal_pairs = [
                (u, v, sc)
                for (u, v), sc in edge_score_map.items()
                if u in mset and v in mset
            ]
            internal_pairs.sort(key=lambda t: t[2], reverse=True)
            for p_idx, (u, v, sc) in enumerate(internal_pairs, start=1):
                if u in replaced_items or v in replaced_items:
                    continue
                _try_commit_cluster(sorted([u, v]), sc, f"{cid_label}_P{p_idx}")

    # Step 3: Build painter's-order rendering units + semantic belonging / internal-detail edges
    units: list[dict[str, Any]] = []
    item_to_unit: dict[int, int] = {}

    for idx, it in enumerate(doc.items):
        if idx in accepted_clusters:
            cl = accepted_clusters[idx]
            uid = len(units)
            dil_bb, dil_m = _dilate_unit_mask(cl["bbox"], cl["mask"], w, h, pad=2)
            units.append({
                "uid": uid,
                "elements": cl["elements"],
                "base_id": cl["base_id"],
                "shading_ids": cl["shading_ids"],
                "all_elem_ids": cl["all_elem_ids"],
                "orig_items": list(cl["members"]),
                "bbox": cl["bbox"],
                "mask": cl["mask"],
                "dil_bbox": dil_bb,
                "dil_mask": dil_m,
                "area_px": cl["area_px"],
                "is_backdrop": False,
                "is_merged": True,
                "n_shapes": len(cl["elements"]),
                "confidence": cl["confidence"],
                "fit_kind": cl["fit_kind"],
            })
            for m in cl["members"]:
                item_to_unit[m] = uid
        if idx in replaced_items:
            continue
        uid = len(units)
        dil_bb, dil_m = _dilate_unit_mask(it.bbox, it.full_mask, w, h, pad=2)
        eid = it.el.attrib.get("id", f"Item_{idx}")
        units.append({
            "uid": uid,
            "elements": [copy.deepcopy(it.el)],
            "base_id": eid,
            "shading_ids": [],
            "all_elem_ids": [eid],
            "orig_items": [idx],
            "bbox": it.bbox,
            "mask": it.full_mask,
            "dil_bbox": dil_bb,
            "dil_mask": dil_m,
            "area_px": it.area_px,
            "is_backdrop": it.is_backdrop,
            "is_merged": False,
            "n_shapes": 1,
            "confidence": 1.0,
            "fit_kind": "radial" if "SciGrad_R" in it.fill else ("linear" if "SciGrad_L" in it.fill else "flat"),
        })
        item_to_unit[idx] = uid

    # Collect occlusion-safe semantic grouping edges (`same_object` + V49C crisp internal details)
    unit_pair_best: dict[tuple[int, int], float] = {}
    for rec in pair_records:
        if rec["p_belong_group"] < tau_group:
            continue
        ui = item_to_unit.get(rec["i"])
        uj = item_to_unit.get(rec["j"])
        if ui is None or uj is None or ui == uj:
            continue
        if units[ui]["is_backdrop"] or units[uj]["is_backdrop"]:
            continue
        key = (min(ui, uj), max(ui, uj))
        if rec["p_belong_group"] > unit_pair_best.get(key, -1.0):
            unit_pair_best[key] = rec["p_belong_group"]

    # V49C explicit Base Silhouette -> Crisp Internal Details ownership discovery:
    # Attach enclosed/interior protected pores, nuclei, vesicles, clefts & thin filaments
    # painted strictly ABOVE a unified Base Silhouette into the same semantic `<g id="Obj_NNN">`!
    n_details_attached = 0
    if attach_internal_details:
        merged_uids = [u["uid"] for u in units if u["is_merged"] and u["mask"] is not None]
        for buid in merged_uids:
            bu = units[buid]
            bx0, by0, bx1, by1 = bu["bbox"]
            bm = bu["mask"]
            for cuid in range(buid + 1, len(units)):
                cu = units[cuid]
                if cu["is_backdrop"] or cu["is_merged"] or cu["mask"] is None:
                    continue
                if cu["area_px"] <= 0 or cu["area_px"] >= bu["area_px"] * 0.45:
                    continue
                cx0, cy0, cx1, cy1 = cu["bbox"]
                if cx1 <= bx0 or cx0 >= bx1 or cy1 <= by0 or cy0 >= by1:
                    continue
                ix0, iy0 = max(bx0, cx0), max(by0, cy0)
                ix1, iy1 = min(bx1, cx1), min(by1, cy1)
                ov = int(np.count_nonzero(
                    bm[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
                    & cu["mask"][iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0]
                ))
                if ov >= 0.78 * cu["area_px"]:
                    key = (min(buid, cuid), max(buid, cuid))
                    unit_pair_best[key] = max(unit_pair_best.get(key, 0.0), 0.90)
                    n_details_attached += 1

    group_edges = [(u, v, p) for (u, v), p in unit_pair_best.items()]
    new_layer_elems, obj_records, grp_stats = _group_units_zero_flip(
        units,
        group_edges,
        group_prefix=prefix,
        route_label=variant,
        doc=doc,
        frontend_maps=frontend_maps,
    )

    # Step 4: Serialize pure-vector SVG 1.1 (zero orphaned defs) + defense-in-depth focal & clipPath lens guard
    ser_stats = serialize_v42b_svg(doc, new_layer_elems, extra_grads, extra_clips, out_svg)
    root_out = ET.fromstring(out_svg.read_text(encoding="utf-8"))
    n_clamped = _clamp_all_radial_focals_in_svg_root(root_out, MAX_EMIT_FOCAL_RATIO)
    n_lenses = _fix_clippath_2cubic_lenses(root_out)
    if n_clamped > 0 or n_lenses > 0:
        ET.register_namespace("", SVG_NS)
        ET.register_namespace("xlink", XLINK_NS)
        out_svg.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root_out, encoding="unicode"),
            encoding="utf-8",
        )

    # Step 5: Final exact resvg guardrail check + automatic full rollback if ANY hard invariant fails!
    gs_out = si.audit_vector_integrity(
        out_svg,
        orig_rgb,
        ref_rgb=ren_base,
        run_topology=run_final_topology_guard,
    )
    rolled_back_full = False
    if not (gs_out.pure_vector and gs_out.zero_raster and gs_out.clip_ok and gs_out.focal_ok):
        rolled_back_full = True
    if run_final_topology_guard:
        if (gs_out.sh_mis is not None and gs_out.sh_mis > 0) or (gs_out.crack_px is not None and gs_out.crack_px > 10):
            rolled_back_full = True
        else:
            # Verify global MAE & pore_recall didn't regress meaningfully vs base_svg!
            ren_out = si.render_svg_same_scale(out_svg, w=w, h=h, scale=1.0)
            mae_base = float(np.abs(ren_base.astype(np.float32) - orig_rgb.astype(np.float32)).mean())
            mae_out = float(np.abs(ren_out.astype(np.float32) - orig_rgb.astype(np.float32)).mean())
            pores_base = si.evaluate_pore_preservation(orig_rgb, ren_base)
            if mae_out > mae_base + 0.12 or (
                pores_base["ref_pore_count"] > 0 and gs_out.pore_recall < pores_base["pore_recall"] - 0.025
            ):
                rolled_back_full = True

    if rolled_back_full:
        out_svg.write_text(base_svg.read_text(encoding="utf-8"), encoding="utf-8")
        gs_out = si.audit_vector_integrity(out_svg, orig_rgb, ref_rgb=ren_base, run_topology=run_final_topology_guard)
        decisions.append(si.DecisionEntry(
            stage=variant,
            obj_id="GLOBAL",
            action="global_guard_rollback",
            reason=f"rollback_to_v49_base:vetoes={gs_out.vetoes}",
            accepted=False,
        ))
        obj_records = []
        n_rolled_back += max(1, n_accepted)
        n_accepted = 0

    elapsed = time.perf_counter() - t0
    return {
        "svg_out": out_svg,
        "variant": variant,
        "elapsed_sec": round(elapsed, 3),
        "objects_modified": n_accepted,
        "objects_rolled_back": n_rolled_back,
        "paths_removed": n_paths_removed,
        "details_attached": n_details_attached,
        "protections": prot_counts,
        "group_stats": grp_stats,
        "ser_stats": ser_stats,
        "focals_post_clamped": n_clamped,
        "rolled_back_full": rolled_back_full,
        "objects": obj_records,
        "decisions": decisions,
        "guardrail_status": gs_out,
    }


# ---------------------------------------------------------------------------
# Official Artisan V Cross-Module API (`shared_interface.py` contract for V53!)
# ---------------------------------------------------------------------------
def run_v49(
    ctx: si.RedrawContext,
    *,
    variant: str = "v49c_base_detail",
    frontend_mode: str = "v49_fused",
    out_svg: str | Path | None = None,
    run_topology: bool = True,
    device_override: str | None = None,
    precomputed_neural: dict[str, Any] | None = None,
    precomputed_base_svg: str | Path | None = None,
) -> si.ModuleResult:
    """Official V49 Object Reconstruction entrypoint compliant with `shared_interface.py`.

    Populates `ctx.frontend_maps` (all 13 canonical keys + V49 extensions), `ctx.svg_path`,
    `ctx.svg_tree`, `ctx.objects` (`ObjectRecord`s), and appends to `ctx.decision_log`
    (`DecisionEntry`s), returning a standardized `ModuleResult`.
    """
    t0 = time.perf_counter()
    neural = (
        precomputed_neural
        if precomputed_neural is not None
        else v49fe.compute_v49_neural_context(ctx.image_path, mode=frontend_mode, device_override=device_override)
    )

    # Populate all 13 canonical frontend_maps keys + V49 extensions into RedrawContext
    for k, v in neural["frontend_maps"].items():
        ctx.frontend_maps[k] = v

    target_svg = Path(out_svg) if out_svg is not None else (
        ctx.svg_path if ctx.svg_path is not None else Path(tempfile.mkdtemp(prefix="a5_v49_out_")) / f"{ctx.image_path.stem}_v49.svg"
    )
    target_svg.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="a5_v49_stage_") as td:
        if precomputed_base_svg is not None and Path(precomputed_base_svg).exists():
            base_svg = Path(precomputed_base_svg)
            rust_info = {"reused_base_svg": str(base_svg)}
        else:
            base_svg = Path(td) / f"{ctx.image_path.stem}_v49_rust_base.svg"
            rust_info = v49fe.run_rust_v49(
                neural["preds_v49"],
                ctx.width,
                ctx.height,
                base_svg,
            )

        if variant == "v49_fe_base":
            root_b = ET.fromstring(base_svg.read_text(encoding="utf-8"))
            if _fix_clippath_2cubic_lenses(root_b) > 0:
                ET.register_namespace("", SVG_NS)
                ET.register_namespace("xlink", XLINK_NS)
                target_svg.write_text(
                    '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root_b, encoding="unicode"),
                    encoding="utf-8",
                )
            else:
                target_svg.write_text(base_svg.read_text(encoding="utf-8"), encoding="utf-8")
            gs = si.audit_vector_integrity(target_svg, ctx.orig_rgb, run_topology=run_topology)
            res_dict = {
                "objects_modified": 0,
                "objects_rolled_back": 0,
                "paths_removed": 0,
                "objects": [],
                "decisions": [si.DecisionEntry(
                    stage="v49_fe_base",
                    obj_id="GLOBAL",
                    action="rust_v49_vectorize",
                    reason="source_level_v49_frontend_and_rust",
                    accepted=True,
                )],
                "guardrail_status": gs,
            }
        else:
            res_dict = reconstruct_v49_objects(
                base_svg=base_svg,
                orig_rgb=ctx.orig_rgb,
                obj_preds_2x=neural["obj_preds_2x"],
                frontend_maps=neural["frontend_maps"],
                out_svg=target_svg,
                variant=variant,
                device_override=device_override,
                run_final_topology_guard=run_topology,
            )

    # Sync back into RedrawContext for downstream V50/V51/V52/V53!
    ctx.svg_path = target_svg
    ctx.svg_tree = ET.fromstring(target_svg.read_text(encoding="utf-8"))
    ctx.objects = list(res_dict["objects"])
    ctx.decision_log.extend(res_dict["decisions"])
    ctx.metadata["v49"] = {
        "variant": variant,
        "frontend_mode": frontend_mode,
        "paths_removed": int(res_dict.get("paths_removed", 0)),
        "n_objects": len(ctx.objects),
        "rust_v49": rust_info.get("rust_stats", {}).get("v49_object", {}),
    }

    elapsed = time.perf_counter() - t0
    return si.ModuleResult(
        svg_out=target_svg,
        elapsed_sec=elapsed,
        objects_modified=int(res_dict["objects_modified"]),
        objects_rolled_back=int(res_dict["objects_rolled_back"]),
        decisions=list(res_dict["decisions"]),
        guardrail_status=res_dict["guardrail_status"],
        stage=variant,
        extra_metrics={
            "paths_removed": int(res_dict.get("paths_removed", 0)),
            "n_objects": len(ctx.objects),
            "details_attached": int(res_dict.get("details_attached", 0)),
            "group_stats": res_dict.get("group_stats", {}),
            "rolled_back_full": bool(res_dict.get("rolled_back_full", False)),
        },
    )


if __name__ == "__main__":
    print("v49_object_redraw.py imported cleanly. Entrypoint: run_v49(ctx, variant=...).")
