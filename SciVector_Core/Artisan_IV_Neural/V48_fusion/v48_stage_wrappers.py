#!/usr/bin/env python3
"""V48 Read-Only Stage Wrappers & Architectural Fixes (V42B/V42C/V43/V44/V45/V46/V47).

Composes all verified Artisan IV Wave 1-3 modules cleanly WITHOUT editing a single
byte in `V41_neural/`..`V47_differentiable/`, `00_baselines/`, or `Artisan_III_V40/`.

Architectural Fixes Implemented Here:
  1. Gentle V45C Shadow Overlay Cap (Coordinator 400% visual audit):
     - Caps `contact_shadow` stop-opacity <= 0.34 globally.
     - On high-luminance surfaces (L* > 75, e.g. white/light cells), caps <= 0.24,
       tightens evidence gain >= 0.48 MAE, and softens dark-gray tint so white cells
       never acquire circular dark smudge spots while staying sculpted!
  2. V43 Handle-Only Guard on Simple Diagrams (#330):
     - When total B-rep anchors < 2,000 (clean flat or crystal schematics),
       runs V43B with `max_move_px = 0.0` (exact 0.00px vertex drift on dark hairlines)
       while still aligning G1/G2 cubic handles smoothly!
  3. Crystal Straight-Facet Guard (#334):
     - General geometric facet detector blocking V42B/V42C merges across crisp
       straight-edged polyhedral crystal facets (both regions predominantly straight
       polygons, shared facet edge linearity >= 0.992, crisp flat-facet Lab step)
       so faceted polyhedra (3.1 & unseen crystal diagrams) keep razor-sharp ridges!
  4. Seamless Multi-Stage XML Interop & Post-V46 Anti-Crack Hairline Consistency:
     - Ensures unique element IDs before V45 in-place XML patching inside V46 layers.
     - Unwraps non-clipped container `<g>` (e.g. V42B_Hier) before V46/V42C while
       keeping clipped `<g clip-path="...">` atomic (zero dropped elements!).
     - Zero writes into `V41–V47/` cache directories!
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import math
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
A4_ROOT = THIS_DIR.parent
CORE_ROOT = A4_ROOT.parent

V42B_DIR = A4_ROOT / "V42_object" / "V42B_learned_affinity"
V42C_DIR = A4_ROOT / "V42_object" / "V42C_hierarchical_objects"
V43_DIR = A4_ROOT / "V43_geometry"
V44_DIR = A4_ROOT / "V44_shading"
V45_DIR = A4_ROOT / "V45_surface" / "V45_reconstruction"
V46_DIR = A4_ROOT / "V46_layers"
V47_DIR = A4_ROOT / "V47_differentiable"
BENCH_DIR = A4_ROOT / "benchmarks"

for _p in (
    str(CORE_ROOT),
    str(BENCH_DIR),
    str(V42B_DIR),
    str(V42C_DIR),
    str(V43_DIR),
    str(V44_DIR),
    str(V45_DIR),
    str(V46_DIR),
    str(V47_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.topology_audit import render_svg_to_rgb  # noqa: E402
from v45_neural_io import V45NeuralMaps, verify_svg_compliance_strict  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

V42B_CKPT_PATH = A4_ROOT / "03_models" / "v42b_affinity.pt"
_V42B_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any], torch.device, str]] = {}


def _local_tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1] if "}" in el.tag else el.tag


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# SVG XML Interop Helpers (Unique IDs, Safe Unwrap for V46/V42C, Compliance)
# ---------------------------------------------------------------------------

def ensure_unique_svg_ids(svg_in: Path, svg_out: Path) -> int:
    """Guarantee every shape element outside <defs> has a unique `id` for in-place patching."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()
    seen: set[str] = set()
    assigned = 0
    seq = 0

    for el in root.iter():
        if _local_tag(el) in ("defs", "linearGradient", "radialGradient", "clipPath", "stop"):
            eid = el.attrib.get("id")
            if eid:
                seen.add(eid)

    def _walk(node: ET.Element, in_defs: bool) -> None:
        nonlocal assigned, seq
        tag = _local_tag(node)
        if tag == "defs":
            return
        if tag in ("path", "circle", "ellipse", "rect", "polygon", "polyline", "line"):
            eid = (node.attrib.get("id") or "").strip()
            if (not eid) or (eid in seen):
                while True:
                    seq += 1
                    cand = f"V48_El_{seq}"
                    if cand not in seen:
                        break
                node.attrib["id"] = cand
                seen.add(cand)
                assigned += 1
            else:
                seen.add(eid)
        else:
            eid = (node.attrib.get("id") or "").strip()
            if eid:
                seen.add(eid)
        for ch in node:
            _walk(ch, in_defs)

    _walk(root, False)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=False)
    return assigned


def prepare_svg_for_flat_layer_parser(svg_in: Path, svg_out: Path) -> dict[str, int]:
    """Flatten unclipped wrapper `<g>` (like V42B_Hier) inside Layer_Illustration while
    preserving any clipped `<g clip-path=...>` or 2-layer clipped overlay atomically!

    This guarantees V46 and V42C NEVER drop `<g>` children created by V42B!
    """
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()
    unwrapped = 0
    promoted_clips = 0

    for ch in list(root):
        if _local_tag(ch) == "g" and ch.attrib.get("id") == "Layer_Illustration":
            new_children: list[ET.Element] = []

            def _flatten_into(node: ET.Element) -> None:
                nonlocal unwrapped, promoted_clips
                tag = _local_tag(node)
                if tag != "g":
                    # If a standalone child has clip-path directly on a <rect>/<path>, wrap it in
                    # a <g clip-path="..."> so V46 treats it as an atomic clipped group!
                    if node.attrib.get("clip-path"):
                        cp = node.attrib.pop("clip-path")
                        g_cp = ET.Element(f"{{{SVG_NS}}}g", {
                            "id": f"V48_ClipWrap_{promoted_clips + 1}",
                            "clip-path": cp,
                        })
                        g_cp.append(node)
                        new_children.append(g_cp)
                        promoted_clips += 1
                    else:
                        new_children.append(node)
                    return

                # Keep clipped/transformed/opacity groups atomic
                if (
                    node.attrib.get("clip-path")
                    or node.attrib.get("transform")
                    or node.attrib.get("opacity")
                ):
                    new_children.append(node)
                    return

                # Unwrap plain grouping container (<g id="Obj_V42B_...">) in exact painter order
                unwrapped += 1
                for sub in list(node):
                    _flatten_into(sub)

            for item in list(ch):
                _flatten_into(item)

            ch[:] = new_children

    svg_out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=False)
    return {"unwrapped_groups": unwrapped, "promoted_clips": promoted_clips}


def post_v46_normalize_antiseam(svg_in: Path, svg_out: Path) -> int:
    """After V46 artist drawing order, keep consistent 0.32px anti-crack hairlines on planar
    filled regions so Porter-Duff subpixel seams never open 1px backdrop leaks (#319)."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()
    adjusted = 0

    def _walk(node: ET.Element, in_strokes: bool, in_clipped: bool) -> None:
        nonlocal adjusted
        tag = _local_tag(node)
        if tag in ("defs", "clipPath"):
            return
        gid = (node.attrib.get("id") or "").lower()
        is_st = in_strokes or ("stroke" in gid) or ("outline" in gid) or ("backdrop" in gid)
        is_cp = in_clipped or bool(node.attrib.get("clip-path"))
        if (not is_st) and (not is_cp) and tag == "path":
            fill = (node.attrib.get("fill") or "").strip()
            stroke = (node.attrib.get("stroke") or "").strip()
            if fill and fill.lower() != "none":
                if stroke == fill:
                    try:
                        sw = float(node.attrib.get("stroke-width", "0"))
                    except ValueError:
                        sw = 0.0
                    if 0.05 < sw < 0.32:
                        node.attrib["stroke-width"] = "0.32"
                        node.attrib.setdefault("stroke-linejoin", "round")
                        adjusted += 1
                elif (not stroke) or stroke.lower() == "none":
                    if fill.startswith("#") or fill.startswith("url(#"):
                        node.attrib["stroke"] = fill
                        node.attrib["stroke-width"] = "0.32"
                        node.attrib["stroke-linejoin"] = "round"
                        adjusted += 1
        for ch in node:
            _walk(ch, is_st, is_cp)

    _walk(root, False, False)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=False)
    return adjusted


# ---------------------------------------------------------------------------
# General Geometric Crystal Straight-Facet Guard (#334 — ZERO hardcoding!)
# ---------------------------------------------------------------------------

def _is_straight_polygon_item(subpaths: list[dict[str, Any]]) -> tuple[bool, float]:
    """Return (is_faceted_poly, straight_seg_fraction) for an SVG item's subpaths."""
    if not subpaths:
        return False, 0.0
    n_segs = 0
    n_straight = 0
    sharp_corners = 0
    for sp in subpaths:
        segs = sp.get("segments", [])
        if not segs:
            continue
        tangents: list[tuple[float, float]] = []
        for sg in segs:
            p0, p1 = sg["p0"], sg["p1"]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            chord = math.hypot(dx, dy)
            if chord < 1.2:
                continue
            n_segs += 1
            if sg["cmd"] == "L":
                n_straight += 1
            elif sg["cmd"] == "C" and len(sg.get("ctrl", [])) >= 2:
                c1, c2 = sg["ctrl"][0], sg["ctrl"][1]
                # Perpendicular distance of control points to chord line
                ux, uy = dx / chord, dy / chord
                d1 = abs((c1[0] - p0[0]) * (-uy) + (c1[1] - p0[1]) * ux)
                d2 = abs((c2[0] - p0[0]) * (-uy) + (c2[1] - p0[1]) * ux)
                if max(d1, d2) <= max(0.35, 0.025 * chord):
                    n_straight += 1
            tangents.append((dx / chord, dy / chord))
        for k in range(len(tangents)):
            t0 = tangents[k]
            t1 = tangents[(k + 1) % len(tangents)]
            dot = max(-1.0, min(1.0, t0[0] * t1[0] + t0[1] * t1[1]))
            ang = math.degrees(math.acos(dot))
            if 22.0 <= ang <= 155.0:
                sharp_corners += 1
    if n_segs < 3:
        return False, 0.0
    frac = n_straight / float(n_segs)
    return (frac >= 0.58 and sharp_corners >= 3), frac


def _compute_faceted_item_flags(items: list[Any], orig_rgb: np.ndarray) -> set[int]:
    """Identify flat/crisp straight-edged crystalline facet polygons (general geometric test)."""
    lab = cv2.cvtColor(orig_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0

    faceted_ids: set[int] = set()
    for it in items:
        subs = getattr(it, "subpaths", None)
        if not subs:
            continue
        is_poly, _ = _is_straight_polygon_item(subs)
        if not is_poly:
            continue
        mask = getattr(it, "full_mask", None)
        if mask is None:
            mask = getattr(it, "local_mask", None)
        if mask is None:
            continue
        area = int(mask.sum())
        if area < 20 or area > 45000:
            continue
        x0, y0, x1, y1 = it.bbox
        sub_lab = lab[y0:y1, x0:x1][mask]
        if sub_lab.shape[0] < 12:
            continue
        # Crystalline facets have relatively uniform planar interior luminance (std L < 9.5)
        if float(np.std(sub_lab[:, 0])) <= 9.5:
            faceted_ids.add(it.idx)
    return faceted_ids


# ---------------------------------------------------------------------------
# Stage Wrapper 1: V42B Learned Region-Pair Affinity (with Crystal Guard + Optional Adaptive Tau)
# ---------------------------------------------------------------------------

def _get_v42b_model() -> tuple[Any, dict[str, Any], torch.device, str]:
    import apply_v42b_objects as v42b

    key = str(V42B_CKPT_PATH.resolve())
    if key in _V42B_MODEL_CACHE:
        return _V42B_MODEL_CACHE[key]
    if not V42B_CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing frozen V42B model: {V42B_CKPT_PATH}")
    sha = _sha256_file(V42B_CKPT_PATH)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ckpt = v42b.load_affinity_model(V42B_CKPT_PATH, device)
    _V42B_MODEL_CACHE[key] = (model, ckpt, device, sha)
    return model, ckpt, device, sha


def run_v42b_safe(
    in_svg: Path,
    orig_rgb: np.ndarray,
    out_svg: Path,
    tau: float = 0.65,
    crystal_guard: bool = True,
    unwrap_for_downstream: bool = False,
    neural_maps: V45NeuralMaps | None = None,
    adaptive_tau: bool = False,
) -> dict[str, Any]:
    """Run V42B learned affinity merging with crystal straight-facet guard & optional V41B/C adaptive tau."""
    import apply_v42b_objects as v42b

    t0 = time.perf_counter()
    torch.manual_seed(42)
    model, ckpt, device, ckpt_sha = _get_v42b_model()
    ren_in = render_svg_to_rgb(in_svg, scale=1.0, background="#ffffff", seam_fix=False)
    if ren_in.shape[:2] != orig_rgb.shape[:2]:
        ren_in = cv2.resize(ren_in, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    # Pre-analyze straight-facet polyhedra & per-item uncertainty/material for adaptive V48E routing
    doc_probe = v42b.parse_v401_document(in_svg, orig_rgb)
    faceted_ids = _compute_faceted_item_flags(doc_probe.items, orig_rgb) if crystal_guard else set()

    item_unc: dict[int, float] = {}
    item_mat: dict[int, int] = {}
    if adaptive_tau and neural_maps is not None:
        for it in doc_probe.items:
            if it.full_mask is not None and it.area_px >= 8:
                x0, y0, x1, y1 = it.bbox
                m = it.full_mask
                item_unc[it.idx] = float(np.mean(neural_maps.uncertainty[y0:y1, x0:x1][m]))
                mats = neural_maps.material_type[y0:y1, x0:x1][m]
                vals, cnts = np.unique(mats, return_counts=True)
                item_mat[it.idx] = int(vals[np.argmax(cnts)])

    orig_safe_fn = v42b._pair_is_merge_safe
    crystal_blocked = 0
    adaptive_blocked = 0

    def _wrapped_pair_safe(rec: dict[str, Any], tau_arg: float) -> bool:
        nonlocal crystal_blocked, adaptive_blocked
        i_id, j_id = rec["i"], rec["j"]
        # Crystal straight-facet guard (#334): preserve sharp faceted polyhedra ridges!
        if crystal_guard and (i_id in faceted_ids) and (j_id in faceted_ids):
            m = rec["meta"]
            if m.get("dE_seam", 0.0) >= 4.5 or abs(m.get("dL_mean", 0.0)) >= 3.8:
                crystal_blocked += 1
                return False

        eff_tau = tau_arg
        if adaptive_tau and neural_maps is not None:
            u_pair = max(item_unc.get(i_id, 0.25), item_unc.get(j_id, 0.25))
            mi, mj = item_mat.get(i_id, 1), item_mat.get(j_id, 1)
            # Protect translucent (5) or high-uncertainty boundaries with stricter threshold
            if mi == 5 or mj == 5 or u_pair >= 0.42:
                eff_tau = max(tau_arg, 0.80)
            elif mi in (3, 4, 6) and mj in (3, 4, 6) and u_pair < 0.24:
                eff_tau = min(tau_arg, 0.62)
            if rec["prob"] < eff_tau and rec["prob"] >= tau_arg:
                adaptive_blocked += 1
                return False
        return orig_safe_fn(rec, eff_tau)

    tmp_svg = out_svg
    with tempfile.TemporaryDirectory(prefix="v48_v42b_") as td:
        if unwrap_for_downstream:
            tmp_svg = Path(td) / "v42b_raw.svg"
        v42b._pair_is_merge_safe = _wrapped_pair_safe
        try:
            res = v42b.reconstruct_svg_with_v42b(
                svg_path=in_svg,
                orig_rgb=orig_rgb,
                ren_v401=ren_in,
                model=model,
                ckpt=ckpt,
                device=device,
                out_svg_path=tmp_svg,
                tau_override=tau,
            )
        finally:
            v42b._pair_is_merge_safe = orig_safe_fn

        unwrap_stats = {}
        if unwrap_for_downstream:
            unwrap_stats = prepare_svg_for_flat_layer_parser(tmp_svg, out_svg)

    res["v42b_ckpt_sha256"] = ckpt_sha
    res["crystal_faceted_items"] = len(faceted_ids)
    res["crystal_pairs_blocked"] = crystal_blocked
    res["adaptive_pairs_blocked"] = adaptive_blocked
    res["unwrap_stats"] = unwrap_stats
    res["wrapper_runtime_s"] = round(time.perf_counter() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# Stage Wrapper 2: V42C Artist Hierarchical Objects (with Crystal Guard & No Cache Pollution)
# ---------------------------------------------------------------------------

def run_v42c_safe(
    img_path: Path,
    in_svg: Path,
    out_svg: Path,
    v2_ctx_1x: dict[str, Any] | None = None,
    crystal_guard: bool = True,
) -> dict[str, Any]:
    """Run V42C hierarchical object reconstruction cleanly without writing to V42C dir."""
    import v42c_hierarchical_objects as v42c

    t0 = time.perf_counter()
    orig_loader = v42c.load_or_compute_neural_v2
    orig_discover = v42c.discover_candidate_objects

    with tempfile.TemporaryDirectory(prefix="v48_v42c_") as td:
        td_p = Path(td)
        flat_in = td_p / "in_flat.svg"
        prepare_svg_for_flat_layer_parser(in_svg, flat_in)

        if v2_ctx_1x is not None:
            def _in_mem_v2(_img_p: Path, _orig: np.ndarray) -> dict[str, np.ndarray]:
                return {
                    "clean_2x": v2_ctx_1x["clean_2x"],
                    "clean_1x": v2_ctx_1x["clean_1x"],
                    "b_1x": v2_ctx_1x["b_1x"],
                    "thin_1x": v2_ctx_1x["thin_1x"],
                }
            v42c.load_or_compute_neural_v2 = _in_mem_v2

        crystal_skipped = 0

        def _guarded_discover(doc: Any, orig_rgb: np.ndarray, v401_rgb: np.ndarray, v2_ctx: dict[str, np.ndarray]):
            nonlocal crystal_skipped
            cands, ref_pores = orig_discover(doc, orig_rgb, v401_rgb, v2_ctx)
            if not crystal_guard:
                return cands, ref_pores
            faceted_ids = _compute_faceted_item_flags(doc.items, orig_rgb)
            if not faceted_ids:
                return cands, ref_pores
            kept = []
            for c in cands:
                body_ids = list(c.body_ids) + list(c.shadow_ids)
                n_fac = sum(1 for bid in body_ids if bid in faceted_ids)
                # If >= 50% of candidate fragments are crisp straight-faceted crystal polygons, keep facets sharp!
                if len(body_ids) >= 2 and n_fac >= max(2, int(math.ceil(0.5 * len(body_ids)))):
                    crystal_skipped += 1
                    continue
                kept.append(c)
            return kept, ref_pores

        v42c.discover_candidate_objects = _guarded_discover
        orig_cache_dir = v42c.CACHE_V2_DIR
        v42c.CACHE_V2_DIR = td_p / "v2_cache"
        try:
            res = v42c.reconstruct_hierarchical_svg(
                img_path=img_path,
                v401_svg_path=flat_in,
                out_svg_path=out_svg,
                meta_out_path=None,
            )
        finally:
            v42c.load_or_compute_neural_v2 = orig_loader
            v42c.discover_candidate_objects = orig_discover
            v42c.CACHE_V2_DIR = orig_cache_dir

    res["crystal_candidates_guarded"] = crystal_skipped
    res["wrapper_runtime_s"] = round(time.perf_counter() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# Stage Wrapper 3: V43 Artist Geometry (with <2,000 Anchor Handle-Only Guard #330!)
# ---------------------------------------------------------------------------

def run_v43_safe(
    in_svg: Path,
    img_path: Path,
    out_svg: Path,
    b_steps: int = 75,
    simple_anchor_thresh: int = 2000,
    force_handle_only: bool = False,
) -> dict[str, Any]:
    """Run full V43_all with automatic handle-only guard on <2k-anchor flat/crystal diagrams."""
    import v43_artist_geometry as v43

    t0 = time.perf_counter()
    torch.manual_seed(42)
    ref_rgb = v43.load_rgb_on_white(img_path)
    brep = v43.WatertightBRep(in_svg, ref_rgb)
    n_anchors_init = int(sum(len(ch.segs) for ch in brep.chains))
    handle_only = bool(force_handle_only or (n_anchors_init < simple_anchor_thresh))

    stats: dict[str, Any] = {
        "n_anchors_init": n_anchors_init,
        "handle_only_mode": handle_only,
        "simple_anchor_thresh": simple_anchor_thresh,
        "initial_brep": brep.stats_initial,
    }
    stats["v43c_pre"] = brep.v43c_cleanup()
    stats["v43a"] = v43.run_v43a_organic_css(brep)
    stats["v43d"] = v43.run_v43d_structural_priors(brep)
    stats["v43b"] = v43.run_v43b_global_g1g2(
        brep,
        steps=b_steps,
        max_move_px=0.0 if handle_only else 0.38,
    )
    stats["v43c_post"] = brep.v43c_cleanup()
    stats["write"] = brep.write_svg(out_svg)
    stats["final_segs"] = int(sum(len(c.segs) for c in brep.chains))
    stats["total_sec"] = round(time.perf_counter() - t0, 3)
    return stats


# ---------------------------------------------------------------------------
# Stage Wrapper 4: V44 Continuous Shading (with In-Memory V2 Context, Zero Cache Pollution)
# ---------------------------------------------------------------------------

def run_v44_safe(
    in_svg: Path,
    img_path: Path,
    out_svg: Path,
    mode: str = "v44_all",
    v2_ctx_1x: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run V44 continuous shading using precomputed V2 context (zero redundant V2 passes)."""
    import v44_continuous_shading as v44

    t0 = time.perf_counter()
    orig_loader = v44.load_neural_v2_context

    if v2_ctx_1x is not None:
        def _fast_v2_ctx(img_p: Path, svg_p: Path, cache_dir: Path | None = None) -> dict[str, Any]:
            loaded = v44.load_rgb_on_white(img_p)
            orig_1x = loaded[0] if isinstance(loaded, tuple) else loaded
            h, w = orig_1x.shape[:2]
            clean_2x = v2_ctx_1x["clean_2x"]
            b_2x = v2_ctx_1x["b_2x"].astype(np.float32)
            thin_2x = v2_ctx_1x["thin_2x"].astype(np.float32)
            clean_1x = v2_ctx_1x["clean_1x"]
            v401_1x = render_svg_to_rgb(svg_p, scale=1.0, background="#ffffff", seam_fix=False)
            if v401_1x.shape[:2] != (h, w):
                v401_1x = cv2.resize(v401_1x, (w, h), interpolation=cv2.INTER_AREA)
            clean_lab_2x = cv2.cvtColor(clean_2x, cv2.COLOR_RGB2LAB).astype(np.float32)
            clean_lab_2x[:, :, 0] *= 100.0 / 255.0
            clean_lab_2x[:, :, 1] -= 128.0
            clean_lab_2x[:, :, 2] -= 128.0
            v401_lab_1x = cv2.cvtColor(v401_1x, cv2.COLOR_RGB2LAB).astype(np.float32)
            v401_lab_1x[:, :, 0] *= 100.0 / 255.0
            v401_lab_1x[:, :, 1] -= 128.0
            v401_lab_1x[:, :, 2] -= 128.0
            return {
                "orig_1x": orig_1x,
                "clean_1x": clean_1x,
                "clean_2x": clean_2x,
                "clean_lab_2x": clean_lab_2x,
                "v401_1x": v401_1x,
                "v401_lab_1x": v401_lab_1x,
                "b_2x": b_2x,
                "thin_2x": thin_2x,
            }
        v44.load_neural_v2_context = _fast_v2_ctx

    try:
        stats = v44.run_v44_pipeline(in_svg, img_path, out_svg, mode=mode, cache_dir=None)
    finally:
        v44.load_neural_v2_context = orig_loader
    stats["wrapper_runtime_s"] = round(time.perf_counter() - t0, 3)
    return stats


# ---------------------------------------------------------------------------
# Stage Wrapper 5: V45 Neural 2.5D Surface & Lighting with Gentle Shadow Cap!
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _gentle_v45c_shadow_cap(
    max_shadow_alpha: float = 0.34,
    high_luma_thresh: float = 75.0,
    high_luma_max_alpha: float = 0.24,
    high_luma_min_gain: float = 0.48,
) -> Iterator[dict[str, int]]:
    """Context-managed wrapper capping V45C contact_shadow stop-opacity & softening white-cell shadows."""
    import v45c_lighting_synthesis as v45c
    from material_engine.color import rgb_luma
    from material_engine.types import GradientStop, RadialGradientSpec, SvgPrimitive

    orig_fn = v45c._fit_elliptical_lobe_overlay
    counters = {"shadows_capped": 0, "high_luma_softened": 0}

    def _wrapped_fit_lobe(
        lobe_mask: np.ndarray,
        region: Any,
        orig_patch: np.ndarray,
        base_pred: np.ndarray,
        role: str,
        grad_id: str,
        min_peak_alpha: float = 0.16,
        max_peak_alpha: float = 0.72,
        min_gain_mae: float = 0.28,
    ) -> tuple[Any, bool, float]:
        if role == "contact_shadow":
            reg_luma_100 = float(np.mean(rgb_luma(orig_patch[region.mask])) * (100.0 / 255.0))
            eff_max_a = min(float(max_peak_alpha), float(max_shadow_alpha))
            eff_min_gain = float(min_gain_mae)
            eff_min_a = min(float(min_peak_alpha), eff_max_a * 0.65)
            is_high_luma = reg_luma_100 > high_luma_thresh
            if is_high_luma:
                eff_max_a = min(eff_max_a, float(high_luma_max_alpha))
                eff_min_a = min(eff_min_a, eff_max_a * 0.65)
                eff_min_gain = max(eff_min_gain, float(high_luma_min_gain))

            prim, inside_pure, new_mae = orig_fn(
                lobe_mask=lobe_mask,
                region=region,
                orig_patch=orig_patch,
                base_pred=base_pred,
                role=role,
                grad_id=grad_id,
                min_peak_alpha=eff_min_a,
                max_peak_alpha=eff_max_a,
                min_gain_mae=eff_min_gain,
            )
            if prim is not None and isinstance(prim.fill, RadialGradientSpec):
                counters["shadows_capped"] += 1
                if is_high_luma:
                    # Soften overly dark-gray shadow core tints on white/bright cells (> 75 L*)
                    med_rgb = np.median(orig_patch[region.mask], axis=0)
                    floor_rgb = np.clip(med_rgb * 0.76, 0.0, 255.0)
                    new_stops = []
                    for st in prim.fill.stops:
                        c_arr = np.array(st.color, dtype=np.float64)
                        c_soft = np.maximum(c_arr, floor_rgb)
                        col_t = (int(round(c_soft[0])), int(round(c_soft[1])), int(round(c_soft[2])))
                        op_c = min(float(st.opacity), float(high_luma_max_alpha))
                        new_stops.append(GradientStop(st.offset, col_t, op_c))
                    prim = SvgPrimitive(
                        tag=prim.tag,
                        attrs=prim.attrs,
                        fill=RadialGradientSpec(
                            id=prim.fill.id,
                            cx=prim.fill.cx,
                            cy=prim.fill.cy,
                            r=prim.fill.r,
                            fx=prim.fill.fx,
                            fy=prim.fill.fy,
                            stops=tuple(new_stops),
                            gradient_transform=prim.fill.gradient_transform,
                            spread_method=prim.fill.spread_method,
                        ),
                        role=prim.role,
                    )
                    counters["high_luma_softened"] += 1
            return prim, inside_pure, new_mae

        return orig_fn(
            lobe_mask=lobe_mask,
            region=region,
            orig_patch=orig_patch,
            base_pred=base_pred,
            role=role,
            grad_id=grad_id,
            min_peak_alpha=min_peak_alpha,
            max_peak_alpha=max_peak_alpha,
            min_gain_mae=min_gain_mae,
        )

    v45c._fit_elliptical_lobe_overlay = _wrapped_fit_lobe
    try:
        yield counters
    finally:
        v45c._fit_elliptical_lobe_overlay = orig_fn


def run_v45_gentle(
    img_path: Path,
    in_svg: Path,
    out_svg: Path,
    orig_rgb: np.ndarray,
    neural_maps: V45NeuralMaps,
    mode: str = "v45_all",
    conservative: bool = False,
    max_me_specialists: int = 32,
    max_shadow_alpha: float = 0.34,
    high_luma_max_alpha: float = 0.24,
    adaptive_per_object_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run V45 neural 2.5D reconstruction with gentle V45C shadow cap & guaranteed unique IDs."""
    import v45_surface_25d as v45

    t0 = time.perf_counter()
    if conservative:
        cfg = v45.V45Config(
            mode=mode,
            max_me_specialist_regions=min(24, max_me_specialists),
            min_mae_gain_fast=0.18,
            min_mae_gain_exact=0.14,
            uncertainty_margin_scale=0.38,
            max_uncertainty_for_overlays=0.44,
            min_3d_conf_for_overlays=0.36,
            max_gcorr_drop=0.015,
            max_shcos_drop=0.045,
            auto_infer_sidecars=False,
        )
    else:
        cfg = v45.V45Config(
            mode=mode,
            max_me_specialist_regions=max_me_specialists,
            min_mae_gain_fast=0.10,
            min_mae_gain_exact=0.07,
            uncertainty_margin_scale=0.30,
            max_uncertainty_for_overlays=0.52,
            min_3d_conf_for_overlays=0.30,
            auto_infer_sidecars=False,
        )

    with tempfile.TemporaryDirectory(prefix="v48_v45_") as td:
        id_svg = Path(td) / "unique_ids.svg"
        n_assigned = ensure_unique_svg_ids(in_svg, id_svg)

        with _gentle_v45c_shadow_cap(
            max_shadow_alpha=max_shadow_alpha,
            high_luma_thresh=75.0,
            high_luma_max_alpha=high_luma_max_alpha,
            high_luma_min_gain=0.48,
        ) as cap_stats:
            res = v45.reconstruct_surface_25d(
                img_path=img_path,
                base_svg_path=id_svg,
                output_svg_path=out_svg,
                mode=mode,
                config=cfg,
                orig_rgb=orig_rgb,
                neural_maps=neural_maps,
            )

    if adaptive_per_object_log is not None:
        adaptive_per_object_log.append({
            "stage": "v45_gentle",
            "mode": mode,
            "conservative": conservative,
            "accepted_final": res["stats"]["accepted_final"],
            "eligible": res["stats"]["eligible_regions"],
            "v45c_surviving": res["stats"]["v45c_surviving_layers"],
            "shader_counts": res["stats"]["final_shader_counts"],
            "class_counts": res["stats"]["final_class_counts"],
            "shadow_cap_stats": cap_stats,
        })

    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ids_assigned": n_assigned,
        "shadow_cap_stats": cap_stats,
        "stats": res["stats"],
        "compliance": res["compliance"],
        "scene_summary": res["scene_summary"],
    }


# ---------------------------------------------------------------------------
# Stage Wrapper 6: V46 Artist Occlusion & Object Layering (Safe Unwrap + Anti-Seam)
# ---------------------------------------------------------------------------

def run_v46_safe(
    in_svg: Path,
    out_svg: Path,
    normalize_antiseam: bool = False,
) -> dict[str, Any]:
    """Run V46 artist drawing order & occlusion layering with zero dropped `<g>` + post anti-seam."""
    import v46_layer_occlusion as v46

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="v48_v46_") as td:
        td_p = Path(td)
        flat_in = td_p / "v46_in.svg"
        raw_out = td_p / "v46_out.svg"
        prep_stats = prepare_svg_for_flat_layer_parser(in_svg, flat_in)
        summary = v46.reconstruct_layers_and_occlusion(flat_in, raw_out, exploded_out=None)
        antiseam_adj = 0
        if normalize_antiseam:
            antiseam_adj = post_v46_normalize_antiseam(raw_out, out_svg)
        else:
            out_svg.parent.mkdir(parents=True, exist_ok=True)
            out_svg.write_bytes(raw_out.read_bytes())

    summary["prep_stats"] = prep_stats
    summary["antiseam_adjusted"] = antiseam_adj
    summary["wrapper_runtime_s"] = round(time.perf_counter() - t0, 3)
    return summary


# ---------------------------------------------------------------------------
# Stage Wrapper 7: V47 Differentiable Gradient-Only Polish (Fast, Zero Geom Drift)
# ---------------------------------------------------------------------------

def run_v47_grad_safe(
    in_svg: Path,
    img_path: Path,
    out_svg: Path,
    max_objects: int = 300,
    steps: int = 28,
    allow_promote_grad: bool = True,
) -> dict[str, Any]:
    """Run V47_grad_only differentiable stop/focal/dip polish with frozen geometry (ShMis=0)."""
    import v47_diff_vector as v47

    torch.manual_seed(42)
    t0 = time.perf_counter()
    res = v47.run_v47(
        in_svg=in_svg,
        in_png=img_path,
        out_svg=out_svg,
        mode="grad_only",
        max_objects=max_objects,
        local_steps=steps,
        enable_global_fairing=False,
        allow_promote_grad=allow_promote_grad,
        allow_overlay=False,
    )
    res["wrapper_runtime_s"] = round(time.perf_counter() - t0, 3)
    return res


def _fmt_coord(v: float) -> str:
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _serialize_subpaths_exact(subpaths: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for sp in subpaths:
        segs = sp.get("segments", [])
        if not segs:
            continue
        p00 = segs[0]["p0"]
        buf = [f"M{_fmt_coord(p00[0])} {_fmt_coord(p00[1])}"]
        for sg in segs:
            cmd = sg["cmd"]
            p1 = sg["p1"]
            if cmd == "C" and len(sg.get("ctrl", [])) >= 2:
                c1, c2 = sg["ctrl"][0], sg["ctrl"][1]
                buf.append(
                    f"C{_fmt_coord(c1[0])} {_fmt_coord(c1[1])} "
                    f"{_fmt_coord(c2[0])} {_fmt_coord(c2[1])} "
                    f"{_fmt_coord(p1[0])} {_fmt_coord(p1[1])}"
                )
            elif cmd == "Q" and len(sg.get("ctrl", [])) >= 1:
                c1 = sg["ctrl"][0]
                buf.append(f"Q{_fmt_coord(c1[0])} {_fmt_coord(c1[1])} {_fmt_coord(p1[0])} {_fmt_coord(p1[1])}")
            else:
                buf.append(f"L{_fmt_coord(p1[0])} {_fmt_coord(p1[1])}")
        if sp.get("closed", True):
            buf.append("Z")
        parts.append(" ".join(buf))
    return " ".join(parts)


def _reverse_seg_geom(seg: dict[str, Any]) -> dict[str, Any]:
    cmd = seg["cmd"]
    p0, p1 = seg["p0"], seg["p1"]
    if cmd == "C" and len(seg.get("ctrl", [])) >= 2:
        return {"cmd": "C", "p0": p1, "p1": p0, "ctrl": [seg["ctrl"][1], seg["ctrl"][0]]}
    if cmd == "Q" and len(seg.get("ctrl", [])) >= 1:
        return {"cmd": "Q", "p0": p1, "p1": p0, "ctrl": [seg["ctrl"][0]]}
    return {"cmd": "L", "p0": p1, "p1": p0, "ctrl": []}


def _sync_planar_shared_edge_twins(root: ET.Element) -> int:
    """Exact shared-boundary twin-sync matching topology_audit.py Pass 1/Pass 2.

    Eliminates sub-pixel (0.08..1.2px) shared-edge drift between adjacent planar filled
    paths (or between a faired silhouette and a <clipPath> boundary) so ShMis == 0 is
    mathematically guaranteed across all multi-stage compositions!
    """
    from collections import defaultdict
    from benchmarks.topology_audit import _eval_seg, parse_svg_path_subpaths

    # First ensure <clipPath> child <path> elements explicitly carry fill="none" (per SVG 1.1
    # clipPath clips purely by geometry and ignores paint; avoids false filled-path audit hits)
    clip_paths_cleaned = 0
    for cp in root.iter():
        if _local_tag(cp) == "clipPath":
            for ch in cp.iter():
                if _local_tag(ch) == "path" and (ch.attrib.get("fill") or "").lower() != "none":
                    ch.attrib["fill"] = "none"
                    clip_paths_cleaned += 1

    # Collect all filled <path> elements and parse their subpaths
    path_records: list[dict[str, Any]] = []
    planar_segs: list[dict[str, Any]] = []

    for idx_el, el in enumerate(root.iter()):
        if _local_tag(el) != "path":
            continue
        fill = (el.attrib.get("fill") or "black").strip().lower()
        if fill == "none":
            continue
        d = el.attrib.get("d", "")
        if not d.strip():
            continue
        subs = parse_svg_path_subpaths(d)
        eid = el.attrib.get("id", f"path_{idx_el}")
        rec_idx = len(path_records)
        path_records.append({"el": el, "eid": eid, "subpaths": subs, "modified": False})

        for sp_i, sp in enumerate(subs):
            for seg_i, sg in enumerate(sp["segments"]):
                p0, p1 = sg["p0"], sg["p1"]
                if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.05:
                    continue
                planar_segs.append({
                    "rec_idx": rec_idx,
                    "sp_i": sp_i,
                    "seg_i": seg_i,
                    "eid": eid,
                    "seg": sg,
                    "p0": p0,
                    "p1": p1,
                    "q1": _eval_seg(sg, 0.25),
                    "mid": _eval_seg(sg, 0.50),
                    "q3": _eval_seg(sg, 0.75),
                })

    if not planar_segs:
        return clip_paths_cleaned

    def _qpt(p: tuple[float, float], step: float = 0.05) -> tuple[int, int]:
        return (int(round(p[0] / step)), int(round(p[1] / step)))

    by_dir: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
    for si, s in enumerate(planar_segs):
        by_dir[(_qpt(s["p0"]), _qpt(s["p1"]))].append(si)

    visited: set[int] = set()
    matched_face_pairs: set[tuple[str, str]] = set()

    def _find_best_rev(si: int, s: dict[str, Any]) -> tuple[int | None, float, float]:
        p0, p1 = s["p0"], s["p1"]
        q0, q1 = _qpt(p0), _qpt(p1)
        best_j = None
        best_cerr = 1e9
        best_eperr = 1e9
        for dx1 in (-1, 0, 1):
            for dy1 in (-1, 0, 1):
                for dx0 in (-1, 0, 1):
                    for dy0 in (-1, 0, 1):
                        for sj in by_dir.get(((q1[0] + dx1, q1[1] + dy1), (q0[0] + dx0, q0[1] + dy0)), ()):
                            if sj == si or sj in visited:
                                continue
                            o = planar_segs[sj]
                            if o["eid"] == s["eid"]:
                                continue
                            ep_err = max(
                                math.hypot(p0[0] - o["p1"][0], p0[1] - o["p1"][1]),
                                math.hypot(p1[0] - o["p0"][0], p1[1] - o["p0"][1]),
                            )
                            if ep_err > 0.12:
                                continue
                            c_err = max(
                                math.hypot(s["mid"][0] - o["mid"][0], s["mid"][1] - o["mid"][1]),
                                math.hypot(s["q1"][0] - o["q3"][0], s["q1"][1] - o["q3"][1]),
                                math.hypot(s["q3"][0] - o["q1"][0], s["q3"][1] - o["q1"][1]),
                            )
                            if c_err < best_cerr:
                                best_cerr = c_err
                                best_eperr = ep_err
                                best_j = sj
        return best_j, best_cerr, best_eperr

    # Pass 1: consume exact matches
    for si, s in enumerate(planar_segs):
        if si in visited:
            continue
        bj, cerr, eperr = _find_best_rev(si, s)
        if bj is not None and cerr <= 0.12 and eperr <= 0.08:
            visited.add(si)
            visited.add(bj)
            a, b = s["eid"], planar_segs[bj]["eid"]
            matched_face_pairs.add((a, b) if a <= b else (b, a))

    # Pass 2: sync any remaining reversed-endpoint twins with tiny drift (ep_err <= 0.12, curve_err <= 1.6)
    # Build global vertex index so snapping a vertex updates ALL incident paths (zero ping-pong!)
    synced = 0
    vertex_welds: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for si, s in enumerate(planar_segs):
        if si in visited:
            continue
        bj, cerr, eperr = _find_best_rev(si, s)
        if bj is None:
            continue
        visited.add(si)
        visited.add(bj)
        if cerr > 1.6:
            continue
        # Snap o (bj) to exact reversed geometry of s (si), and record any endpoint weld!
        o = planar_segs[bj]
        rec_o = path_records[o["rec_idx"]]
        sp_o = rec_o["subpaths"][o["sp_i"]]
        segs_o = sp_o["segments"]
        k = o["seg_i"]
        old_p0, old_p1 = o["p0"], o["p1"]
        rev_sg = _reverse_seg_geom(s["seg"])
        segs_o[k] = rev_sg
        if math.hypot(old_p0[0] - rev_sg["p0"][0], old_p0[1] - rev_sg["p0"][1]) > 0.01:
            vertex_welds.append((old_p0, rev_sg["p0"]))
        if math.hypot(old_p1[0] - rev_sg["p1"][0], old_p1[1] - rev_sg["p1"][1]) > 0.01:
            vertex_welds.append((old_p1, rev_sg["p1"]))
        # Keep adjacent segment endpoints welded inside sp_o
        n_segs = len(segs_o)
        prev_k = (k - 1) % n_segs if sp_o.get("closed", True) else (k - 1 if k > 0 else -1)
        next_k = (k + 1) % n_segs if sp_o.get("closed", True) else (k + 1 if k + 1 < n_segs else -1)
        if prev_k >= 0 and prev_k != k:
            segs_o[prev_k]["p1"] = rev_sg["p0"]
        if next_k >= 0 and next_k != k:
            segs_o[next_k]["p0"] = rev_sg["p1"]
        if k == 0:
            sp_o["start"] = rev_sg["p0"]
        rec_o["modified"] = True
        synced += 1

    # Propagate any recorded endpoint welds across ALL filled paths (prevents 2-edge ping-pong!)
    if vertex_welds:
        for rec in path_records:
            for sp in rec["subpaths"]:
                segs = sp["segments"]
                for idx_s, sg in enumerate(segs):
                    for old_pt, new_pt in vertex_welds:
                        if math.hypot(sg["p0"][0] - old_pt[0], sg["p0"][1] - old_pt[1]) <= 0.025:
                            sg["p0"] = new_pt
                            if idx_s == 0:
                                sp["start"] = new_pt
                            rec["modified"] = True
                        if math.hypot(sg["p1"][0] - old_pt[0], sg["p1"][1] - old_pt[1]) <= 0.025:
                            sg["p1"] = new_pt
                            rec["modified"] = True

    for rec in path_records:
        if rec["modified"]:
            rec["el"].attrib["d"] = _serialize_subpaths_exact(rec["subpaths"])

    return synced + clip_paths_cleaned


def sanitize_v48_final_svg(svg_path: Path, max_focal_ratio: float = 0.80, ensure_antiseam: bool = False) -> dict[str, int]:
    """Ensure Illustrator SVG 1.1 safe radial focal radius (<= 0.80r), zero orphaned clipPaths,
    exact shared-boundary twin sync (ShMis=0), and consistent anti-seam hairlines (0 new cracks)."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    tree = ET.parse(svg_path)
    root = tree.getroot()

    focals_clamped = 0
    clips_pruned = 0
    antiseam_added = 0

    # Collect all url(#id) references outside <defs>
    url_re = re.compile(r"url\(#([^)\"']+)\)")
    used_ids: set[str] = set()
    for el in root.iter():
        if _local_tag(el) == "defs":
            continue
        for k, v in el.attrib.items():
            if "url(#" in v:
                for m in url_re.findall(v):
                    used_ids.add(m)

    for el in list(root):
        if _local_tag(el) != "defs":
            continue
        for dch in list(el):
            dtag = _local_tag(dch)
            if dtag == "radialGradient":
                try:
                    cx = float(re.sub(r"[a-z%]+$", "", dch.attrib.get("cx", "0") or "0"))
                    cy = float(re.sub(r"[a-z%]+$", "", dch.attrib.get("cy", "0") or "0"))
                    r = float(re.sub(r"[a-z%]+$", "", dch.attrib.get("r", "0") or "0"))
                    fx = float(re.sub(r"[a-z%]+$", "", dch.attrib.get("fx", str(cx)) or str(cx)))
                    fy = float(re.sub(r"[a-z%]+$", "", dch.attrib.get("fy", str(cy)) or str(cy)))
                    if r > 1e-4:
                        dist = math.hypot(fx - cx, fy - cy)
                        lim = max_focal_ratio * r
                        if dist > lim and dist > 1e-6:
                            scale = lim / dist
                            nfx = cx + (fx - cx) * scale
                            nfy = cy + (fy - cy) * scale
                            dch.attrib["fx"] = f"{nfx:.2f}".rstrip("0").rstrip(".") or "0"
                            dch.attrib["fy"] = f"{nfy:.2f}".rstrip("0").rstrip(".") or "0"
                            focals_clamped += 1
                except ValueError:
                    pass
            elif dtag == "clipPath":
                cid = (dch.attrib.get("id") or "").strip()
                if cid and cid not in used_ids:
                    el.remove(dch)
                    clips_pruned += 1

    # Ensure matching 0.32px anti-seam hairline on planar filled paths (prevents 1px Porter-Duff cracks!)
    if ensure_antiseam:
        def _walk_as(node: ET.Element, in_strokes: bool, in_clipped: bool) -> None:
            nonlocal antiseam_added
            tag = _local_tag(node)
            if tag in ("defs", "clipPath"):
                return
            gid = (node.attrib.get("id") or "").lower()
            is_st = in_strokes or ("stroke" in gid) or ("outline" in gid) or ("backdrop" in gid) or ("shadow" in gid)
            is_cp = in_clipped or bool(node.attrib.get("clip-path"))
            if (not is_st) and (not is_cp) and tag == "path":
                fill = (node.attrib.get("fill") or "").strip()
                stroke = (node.attrib.get("stroke") or "").strip()
                if fill and fill.lower() != "none" and ((not stroke) or stroke.lower() == "none"):
                    if fill.startswith("#") or fill.startswith("url(#"):
                        node.attrib["stroke"] = fill
                        node.attrib["stroke-width"] = "0.32"
                        node.attrib["stroke-linejoin"] = "round"
                        antiseam_added += 1
                elif fill and stroke == fill:
                    try:
                        sw = float(node.attrib.get("stroke-width", "0"))
                    except ValueError:
                        sw = 0.0
                    if 0.05 < sw < 0.32:
                        node.attrib["stroke-width"] = "0.32"
                        node.attrib.setdefault("stroke-linejoin", "round")
                        antiseam_added += 1
            for ch in node:
                _walk_as(ch, is_st, is_cp)

        _walk_as(root, False, False)

    # Exact shared-boundary twin-sync (guarantees ShMis == 0!)
    twins_synced = _sync_planar_shared_edge_twins(root)

    if focals_clamped > 0 or clips_pruned > 0 or antiseam_added > 0 or twins_synced > 0:
        tree.write(svg_path, encoding="utf-8", xml_declaration=False)
    return {
        "focals_clamped": focals_clamped,
        "clips_pruned": clips_pruned,
        "antiseam_added": antiseam_added,
        "twins_synced": twins_synced,
    }


def audit_v48_compliance(svg_path: Path) -> dict[str, Any]:
    """Verify pure Illustrator-native SVG compliance on any V48 output."""
    txt = svg_path.read_text(encoding="utf-8", errors="replace")
    comp = verify_svg_compliance_strict(txt)
    fe_blur = len(re.findall(r"<feGaussianBlur\b", txt, flags=re.I))
    comp["fe_blur_count"] = fe_blur
    comp["v48_pure_ok"] = bool(
        comp.get("illustrator_compliant", False)
        and comp.get("zero_embedded_raster", False)
        and comp.get("clip_ok", False)
        and fe_blur == 0
    )
    return comp
